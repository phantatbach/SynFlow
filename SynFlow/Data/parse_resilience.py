"""Supervise parser workers with device-aware scheduling and CPU recovery."""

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

from .parse_execution import ExecutionConfig, WorkerSpec, build_worker_specs


def _is_gpu_failure(error: Exception) -> bool:
    """Recognize device/runtime errors without classifying all data errors as GPU failures."""
    if not isinstance(error, RuntimeError) and 'outofmemory' not in type(error).__name__.lower():
        return False
    message = str(error).lower()
    return ('outofmemory' in type(error).__name__.lower()
            or any(marker in message for marker in
                   ('cuda', 'cudnn', 'cublas', 'nccl', 'out of memory', 'hip error', 'gpu memory')))


def _worker_main(
    connection: Connection,
    spec: WorkerSpec,
    initializer: Callable[..., None],
    init_args: tuple[Any, ...],
    dependency_progress: bool,
    parser: Callable[..., Any],
    parse_args: tuple[Any, ...],
    init_batch_index: int | None,
) -> None:
    """Initialize once, reporting GPU errors separately from ordinary file errors."""
    try:
        if spec.threads is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                os.environ[name] = str(spec.threads)
            import torch

            torch.set_num_threads(spec.threads)
            torch.set_num_interop_threads(1)
        if init_batch_index is not None:
            values = list(init_args)
            values[init_batch_index] = spec.batch_size
            init_args = tuple(values)
        parse_args = (spec.batch_size, *parse_args[1:])
        gpu_queue: Queue[int] = Queue()
        gpu_queue.put(spec.device)
        args = (gpu_queue, Queue(), *init_args) if dependency_progress else (gpu_queue, *init_args)
        initializer(*args)
        if dependency_progress:
            sys.modules[parser.__module__].PROGRESS_QUEUE = None
        connection.send(('ready', None))
    except Exception:
        connection.send(('init_error', traceback.format_exc()))
        return
    while True:
        task = connection.recv()
        if task is None:
            return
        try:
            result = parser(task, *parse_args)
        except Exception as error:
            kind = 'gpu_error' if spec.device >= 0 and _is_gpu_failure(error) else 'file_error'
            connection.send((kind, traceback.format_exc()))
            # Restarting releases the entire model/runtime state after a failure.
            return
        connection.send(('result', result))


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


def _input_size(task: Any) -> int:
    try:
        return task.input_path.stat().st_size
    except OSError:
        # A missing input is still dispatched so the parser records a file error.
        return 0


def _pop_task(
    pending: deque[Any], cpu_retry: deque[Any], device: int,
    key: Callable[[Any], tuple[int, str]],
) -> Any | None:
    """GPU pops the largest regular file; CPU pops the smallest eligible file."""
    if device >= 0:
        return pending.popleft() if pending else None
    if pending and (not cpu_retry or key(pending[-1]) >= key(cpu_retry[-1])):
        return pending.pop()
    return cpu_retry.pop() if cpu_retry else None


def _insert_task(queue: deque[Any], task: Any, key: Callable[[Any], tuple[int, str]]) -> None:
    """Restore descending size order when reinserting a crashed task."""
    for index, other in enumerate(queue):
        if key(task) < key(other):
            queue.insert(index, task)
            return
    queue.append(task)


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
    execution: ExecutionConfig | None = None,
    init_batch_index: int | None = None,
) -> None:
    """Dispatch files by size, recheck outputs, and recover GPU failures on CPU.

    GPU failures are routed once to a CPU-only retry queue when fallback is
    enabled. Ordinary file exceptions are logged and skipped. CPU worker crashes
    get one process-crash retry when no further device fallback is possible.
    Initializers get two consecutive attempts per slot. If no worker can
    initialize, raise without marking all pending inputs as corrupt.
    """
    remaining = [task for task in tasks if overwrite or not task.output_path.exists()]
    skipped = len(tasks) - len(remaining)
    if not remaining:
        print(f'Done. Files: {len(tasks)}, skipped: {skipped}, failed: 0', flush=True)
        return
    sizes = {task.input_path: _input_size(task) for task in remaining}

    def key(task: Any) -> tuple[int, str]:
        return -sizes[task.input_path], str(task.input_path)

    pending = deque(sorted(remaining, key=key))
    cpu_retry: deque[Any] = deque()
    execution = execution or ExecutionConfig()
    fallback = execution.fallback_to_cpu
    specs = build_worker_specs(worker_gpu_ids, parse_args[0], execution)
    init_failures = [0] * len(specs)
    failures = sentences = blocks = completed = 0
    crash_attempts: dict[Path, int] = {}
    routed_to_cpu: set[Path] = set()
    context = mp.get_context('spawn')
    workers: dict[int, dict[str, Any]] = {}
    print('Workers: ' + ', '.join(
        f"{'cpu' if spec.device < 0 else 'cuda:' + str(spec.device)} "
        f"batch={spec.batch_size} threads={spec.threads or 'default'}" for spec in specs
    ), flush=True)

    def log_event(task: Any | None, device: int, pid: int | None, kind: str, detail: str) -> None:
        targets = [task.output_path.parent] if task is not None else sorted(
            {item.output_path.parent for item in tasks}, key=str
        )[:1]
        record = {
            'time': datetime.now(timezone.utc).isoformat(),
            'host': socket.gethostname(), 'parser': parser_name,
            'gpu': device if device >= 0 else None,
            'device': 'cpu' if device < 0 else f'cuda:{device}',
            'pid': pid, 'event': kind,
            'input': str(task.input_path) if task else None,
            'output': str(task.output_path) if task else None,
            'detail': detail,
        }
        for directory in targets:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'.{parser_name}_errors_{socket.gethostname()}_{os.getpid()}.jsonl'
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            tqdm.write(f"{kind}: {record['input'] or 'worker initialization'}; log: {path}")

    def enable_cpu() -> None:
        if any(spec.device < 0 for spec in specs):
            return
        for _ in range(execution.cpu_workers):
            specs.append(WorkerSpec(-1, execution.cpu_batch_size, execution.cpu_threads_per_worker))
            init_failures.append(0)
        log_event(None, -1, None, 'cpu_workers_enabled', 'GPU failure: enabling CPU fallback workers')

    def route_to_cpu(task: Any, device: int) -> bool:
        if not fallback or device < 0 or task.input_path in routed_to_cpu:
            return False
        enable_cpu()
        routed_to_cpu.add(task.input_path)
        _insert_task(cpu_retry, task, key)
        log_event(task, device, None, 'cpu_fallback', 'Retrying this file on CPU with CPU batch/thread settings')
        return True

    def start(slot: int) -> None:
        parent, child = context.Pipe()
        process = context.Process(
            target=_worker_main,
            args=(child, specs[slot], initializer, init_args,
                  dependency_progress, parser, parse_args, init_batch_index),
        )
        process.start()
        child.close()
        workers[slot] = {'process': process, 'pipe': parent, 'ready': False, 'task': None}

    def retire(slot: int) -> None:
        state = workers.pop(slot)
        _stop_worker(state['process'], state['pipe'])
        task = state['task']
        if task is not None:
            task.output_path.with_name(f'.{task.output_path.name}.tmp').unlink(missing_ok=True)

    try:
        with tqdm(total=len(tasks), initial=skipped, desc='Files', unit='file') as progress:
            while pending or cpu_retry or workers:
                for slot, spec in enumerate(specs):
                    eligible = bool(pending or (spec.device < 0 and cpu_retry))
                    if eligible and slot not in workers and init_failures[slot] < 2:
                        start(slot)
                if pending and not any(count < 2 for count in init_failures):
                    raise RuntimeError(
                        f'All {parser_name} workers failed initialization; '
                        f'{len(pending) + len(cpu_retry)} files remain unprocessed. See error logs.'
                    )
                if cpu_retry and not any(s.device < 0 and init_failures[i] < 2 for i, s in enumerate(specs)):
                    while cpu_retry:
                        task = cpu_retry.pop()
                        log_event(task, -1, None, 'file_skipped', 'No CPU fallback worker could initialize')
                        failures += 1
                        progress.update(1)
                for slot, state in list(workers.items()):
                    process, pipe = state['process'], state['pipe']
                    device = specs[slot].device
                    event = None
                    try:
                        if pipe.poll(0.05):
                            event = pipe.recv()
                    except (EOFError, OSError):
                        pass
                    if event is not None:
                        kind, payload = event
                        if kind == 'ready':
                            state['ready'] = True
                            init_failures[slot] = 0
                        elif kind == 'result':
                            sentences += payload.sentence_count
                            blocks += getattr(payload, 'block_count', 0)
                            skipped += int(payload.skipped)
                            completed += int(not payload.skipped)
                            state['task'] = None
                            progress.update(1)
                        else:
                            task = state['task']
                            log_event(task, device, process.pid, kind, payload)
                            retire(slot)
                            if task is None:
                                init_failures[slot] += 1
                                if device >= 0 and fallback:
                                    enable_cpu()
                            elif kind != 'gpu_error' or not route_to_cpu(task, device):
                                failures += 1
                                progress.update(1)
                            continue
                    elif process.exitcode is not None:
                        task = state['task']
                        log_event(task, device, process.pid, 'worker_crash', f'exitcode={process.exitcode}')
                        retire(slot)
                        if task is None:
                            init_failures[slot] += 1
                            if device >= 0 and fallback:
                                enable_cpu()
                        elif not route_to_cpu(task, device):
                            attempts = crash_attempts.get(task.input_path, 0) + 1
                            crash_attempts[task.input_path] = attempts
                            if attempts <= 1:
                                queue = cpu_retry if task.input_path in routed_to_cpu else pending
                                _insert_task(queue, task, key)
                            else:
                                log_event(task, device, None, 'file_skipped', 'Worker crashed twice on this file')
                                failures += 1
                                progress.update(1)
                        continue
                    if state['ready'] and state['task'] is None:
                        task = _pop_task(pending, cpu_retry, device, key)
                        # Outputs may have completed during model startup or after manifest creation.
                        while task is not None and not overwrite and task.output_path.exists():
                            skipped += 1
                            progress.update(1)
                            task = _pop_task(pending, cpu_retry, device, key)
                        if task is not None:
                            state['task'] = task
                            try:
                                pipe.send(task)
                            except (BrokenPipeError, EOFError, OSError):
                                # Keep ownership attached so crash handling can requeue exactly this file.
                                process.join(timeout=0.1)
                progress.set_postfix(parsed=completed, failed=failures, skipped=skipped)
                if not pending and not cpu_retry and not any(s['task'] is not None for s in workers.values()):
                    break
    finally:
        for slot in list(workers):
            retire(slot)
    print(f'Done. Files: {len(tasks)}, parsed: {completed}, skipped: {skipped}, '
          f'failed: {failures}, sentences parsed: {sentences}, frame blocks: {blocks}', flush=True)
