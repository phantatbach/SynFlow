"""Supervise independent parser workers and record recoverable file failures."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import socket
import sys
import traceback
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Queue
from typing import Any

from tqdm import tqdm


def _worker_main(
    connection: Connection,
    gpu: int,
    initializer: Callable[..., None],
    init_args: tuple[Any, ...],
    dependency_progress: bool,
    parser: Callable[..., Any],
    parse_args: tuple[Any, ...],
) -> None:
    """Initialize once and process files until stopped or a file raises."""
    try:
        gpu_queue: Queue[int] = Queue()
        gpu_queue.put(gpu)
        args = (gpu_queue, Queue(), *init_args) if dependency_progress else (gpu_queue, *init_args)
        initializer(*args)
        if dependency_progress:
            sys.modules[parser.__module__].PROGRESS_QUEUE = None
        connection.send(("ready", None))
    except Exception:
        connection.send(("init_error", traceback.format_exc()))
        return
    while True:
        task = connection.recv()
        if task is None:
            return
        try:
            result = parser(task, *parse_args)
        except Exception:
            connection.send(("file_error", traceback.format_exc()))
            # A fresh process releases CUDA contexts, including poisoned contexts.
            return
        connection.send(("result", result))


def _stop_worker(process: Any, connection: Connection) -> None:
    """Release a worker without waiting indefinitely on model teardown."""
    if process.is_alive():
        try:
            connection.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
    process.join(timeout=1)
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()
    connection.close()
    process.close()


def run_resilient_tasks(
    tasks: Sequence[Any],
    worker_gpu_ids: list[int],
    initializer: Callable[..., None],
    init_args: tuple[Any, ...],
    parser: Callable[..., Any],
    parse_args: tuple[Any, ...],
    overwrite: bool,
    parser_name: str,
    *,
    dependency_progress: bool = False,
) -> None:
    """Continue after file exceptions and retry abrupt file crashes once.

    Logs are JSONL files in each output file's parent directory. Initialization
    failures are retried once per worker slot; if no slots remain, raise rather
    than mislabel unprocessed files as corrupt. Existing public outputs survive
    failed overwrites. Temporary outputs are removed only after their worker exits.
    """
    if not worker_gpu_ids:
        raise ValueError("At least one GPU worker is required")
    pending = deque(task for task in tasks if overwrite or not task.output_path.exists())
    skipped = len(tasks) - len(pending)
    failures = sentences = blocks = completed = 0
    crash_attempts: dict[Path, int] = {}
    init_failures = [0] * len(worker_gpu_ids)
    context = mp.get_context("spawn")
    workers: dict[int, dict[str, Any]] = {}

    def log_event(task: Any | None, gpu: int, pid: int | None, kind: str, detail: str) -> None:
        targets = [task.output_path.parent] if task is not None else sorted(
            {item.output_path.parent for item in tasks}, key=str
        )[:1]
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(), "parser": parser_name,
            "gpu": gpu, "pid": pid, "event": kind,
            "input": str(task.input_path) if task else None,
            "output": str(task.output_path) if task else None,
            "detail": detail,
        }
        for directory in targets:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f".{parser_name}_errors_{socket.gethostname()}_{os.getpid()}.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            tqdm.write(f"{kind}: {record['input'] or 'worker initialization'}; log: {path}")

    def start(slot: int) -> None:
        parent, child = context.Pipe()
        process = context.Process(
            target=_worker_main,
            args=(child, worker_gpu_ids[slot], initializer, init_args,
                  dependency_progress, parser, parse_args),
        )
        process.start()
        child.close()
        workers[slot] = {"process": process, "pipe": parent, "ready": False, "task": None}

    try:
        with tqdm(total=len(tasks), initial=skipped, desc="Files", unit="file") as progress:
            while pending or workers:
                for slot in range(len(worker_gpu_ids)):
                    if pending and slot not in workers and init_failures[slot] < 2:
                        start(slot)
                if pending and not workers:
                    raise RuntimeError(
                        f"All {parser_name} workers failed initialization; "
                        f"{len(pending)} files remain unprocessed. See error logs."
                    )
                for slot, state in list(workers.items()):
                    process, pipe = state["process"], state["pipe"]
                    event = None
                    try:
                        if pipe.poll(0.05):
                            event = pipe.recv()
                    except (EOFError, OSError):
                        pass
                    if event is not None:
                        kind, payload = event
                        if kind == "ready":
                            state["ready"] = True
                        elif kind == "result":
                            sentences += payload.sentence_count
                            blocks += getattr(payload, "block_count", 0)
                            skipped += int(payload.skipped)
                            completed += int(not payload.skipped)
                            state["task"] = None
                            progress.update(1)
                        else:
                            task = state["task"]
                            log_event(task, worker_gpu_ids[slot], process.pid, kind, payload)
                            if task is None:
                                init_failures[slot] += 1
                            else:
                                failures += 1
                                progress.update(1)
                            _stop_worker(process, pipe)
                            if task is not None:
                                task.output_path.with_name(f".{task.output_path.name}.tmp").unlink(missing_ok=True)
                            del workers[slot]
                            continue
                    elif process.exitcode is not None:
                        task = state["task"]
                        log_event(task, worker_gpu_ids[slot], process.pid, "worker_crash",
                                  f"exitcode={process.exitcode}")
                        _stop_worker(process, pipe)
                        del workers[slot]
                        if task is None:
                            init_failures[slot] += 1
                        else:
                            task.output_path.with_name(f".{task.output_path.name}.tmp").unlink(missing_ok=True)
                            attempts = crash_attempts.get(task.input_path, 0) + 1
                            crash_attempts[task.input_path] = attempts
                            if attempts <= 1:
                                pending.append(task)
                            else:
                                log_event(task, worker_gpu_ids[slot], None, "file_skipped",
                                          "Worker crashed twice while processing this file")
                                failures += 1
                                progress.update(1)
                        continue
                    if state["ready"] and state["task"] is None:
                        if pending:
                            task = pending.popleft()
                            state["task"] = task
                            try:
                                pipe.send(task)
                            except (BrokenPipeError, EOFError, OSError):
                                # Leave the assigned task attached for crash handling.
                                process.join(timeout=0.1)
                        else:
                            _stop_worker(process, pipe)
                            del workers[slot]
                progress.set_postfix(parsed=completed, failed=failures, skipped=skipped)
    finally:
        for state in workers.values():
            _stop_worker(state["process"], state["pipe"])
    print(f"Done. Files: {len(tasks)}, parsed: {completed}, skipped: {skipped}, "
          f"failed: {failures}, sentences parsed: {sentences}, frame blocks: {blocks}", flush=True)
