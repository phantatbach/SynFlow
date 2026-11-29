"""Parse SRL components with sentence-context lemmas from HanLP alone.

SRL spans use zero-based token offsets with exclusive ends. Each component's
lemma is assembled from the matching sentence lemma slice; no text matching or
Stanza pipeline is used. Output retains SynFlow's seven-column SRL format.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from .hanlp_stanza_srl import (
    DEFAULT_FILE_EXTENSIONS,
    ParseResult,
    ParseTask,
    build_hanlp_srl_pipeline,
    build_worker_gpu_ids,
    discover_tasks,
    fsync_parent,
    parse_gpu_ids,
    read_sentence_rows,
    sentence_id_base,
)
from .parse_resilience import run_resilient_tasks
from .parse_execution import ExecutionConfig

SRL_PIPELINE: Any | None = None
TOKEN_TASK: str = ""


def init_worker(gpu_queue: Any, hanlp_model_name: str) -> None:
    """Load only HanLP and verify its SRL, tokenization and lemma tasks."""
    global SRL_PIPELINE, TOKEN_TASK
    SRL_PIPELINE = build_hanlp_srl_pipeline(hanlp_model_name, gpu_queue.get())
    names = list(SRL_PIPELINE.tasks)
    token_tasks = [name for name in names if name == "tok" or name.startswith("tok/")]
    if len(token_tasks) != 1 or "lem" not in names or "srl" not in names:
        raise ValueError(f"Expected one tokenizer, lem and srl tasks; found {names}")
    TOKEN_TASK = token_tasks[0]


def clean_field(value: str) -> str:
    """Normalize whitespace so each component occupies one TSV field."""
    return " ".join(value.split()) or "-"


def format_frame_block(
    sentence_id: str,
    predicate_index: int,
    frame: list[Any],
    tokens: list[str],
    lemmas: list[str],
) -> str | None:
    """Serialize one SRL frame using token-aligned, contextual HanLP lemmas."""
    if len(tokens) != len(lemmas):
        raise ValueError("HanLP token and lemma counts differ")
    for span in frame:
        if (len(span) != 4 or not isinstance(span[2], int)
                or not isinstance(span[3], int)
                or not 0 <= span[2] < span[3] <= len(tokens)):
            raise ValueError(f"Invalid HanLP SRL span: {span!r}")
    ordered = sorted(frame, key=lambda span: span[2])
    predicates = [index for index, span in enumerate(ordered, 1) if span[1] == "PRED"]
    if not predicates:
        return None
    if len(predicates) != 1:
        raise ValueError("Expected exactly one predicate per SRL frame")
    lines = [f"<s id={sentence_id}_{predicate_index}>"]
    for component_id, span in enumerate(ordered, 1):
        text, relation, start, end = span
        component_lemmas: list[str] = []
        for token, token_lemma in zip(tokens[start:end], lemmas[start:end]):
            # HanLP can emit zero-width tokens. Keep offsets intact until slicing.
            if token == "" and token_lemma == "":
                continue
            if not isinstance(token_lemma, str) or not token_lemma:
                raise ValueError("Missing or invalid HanLP lemma in SRL span")
            component_lemmas.append(token_lemma)
        lemma = clean_field(" ".join(component_lemmas))
        head = 0 if relation == "PRED" else predicates[0]
        lines.append(
            f"{clean_field(str(text))}\t{lemma}\t-\t{component_id}\t{head}\t{relation}\t-"
        )
    lines.append("</s>")
    return "\n".join(lines)


def parse_file(task: ParseTask, hanlp_batch_size: int, overwrite: bool) -> ParseResult:
    """Batch sentences through HanLP and atomically publish one output file."""
    if task.output_path.exists() and not overwrite:
        return ParseResult(task.input_path, task.output_path, 0, skipped=True)
    if SRL_PIPELINE is None:
        raise RuntimeError("HanLP pipeline was not initialized")
    if hanlp_batch_size < 1:
        raise ValueError("hanlp_batch_size must be at least 1")
    rows = read_sentence_rows(task.input_path)
    task.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = task.output_path.with_name(f".{task.output_path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for start in range(0, len(rows), hanlp_batch_size):
                batch = rows[start:start + hanlp_batch_size]
                document = SRL_PIPELINE(
                    [sentence for _, sentence in batch], tasks=[TOKEN_TASK, "lem", "srl"]
                )
                for key in [TOKEN_TASK, "lem", "srl"]:
                    if key not in document or len(document[key]) != len(batch):
                        raise ValueError(f"Missing or misaligned HanLP batch output: {key}")
                for (line_number, sentence), tokens, lemmas, frames in zip(
                    batch, document[TOKEN_TASK], document["lem"], document["srl"]
                ):
                    try:
                        if len(tokens) != len(lemmas):
                            raise ValueError("HanLP token and lemma counts differ")
                        predicate_index = 0
                        for frame in frames:
                            block = format_frame_block(
                                sentence_id_base(task.input_path, line_number),
                                predicate_index + 1, frame, tokens, lemmas,
                            )
                            if block is not None:
                                predicate_index += 1
                                output.write(block + "\n")
                    except (ValueError, TypeError, IndexError) as error:
                        context = {
                            "input": str(task.input_path),
                            "line_number": int(line_number),
                            "sentence": sentence,
                            "tokens": tokens,
                            "lemmas": lemmas,
                            "srl_frames": frames,
                        }
                        raise ValueError(
                            f"{error}\nHanLP sentence context: "
                            + json.dumps(context, ensure_ascii=False, default=repr)
                        ) from error
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, task.output_path)
        fsync_parent(task.output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return ParseResult(task.input_path, task.output_path, len(rows), skipped=False)


def run_tasks(
    tasks: list[ParseTask],
    hanlp_batch_size: int,
    worker_gpu_ids: list[int],
    overwrite: bool,
    hanlp_model_name: str,
    execution: ExecutionConfig | None = None,
) -> None:
    """Run HanLP-only workers with file error logging and bounded crash retries."""
    if hanlp_batch_size < 1 or not hanlp_model_name.strip():
        raise ValueError("A positive batch size and a nonempty HanLP model are required")
    run_resilient_tasks(
        tasks=tasks, worker_gpu_ids=worker_gpu_ids, initializer=init_worker,
        init_args=(hanlp_model_name,), parser=parse_file,
        parse_args=(hanlp_batch_size, overwrite), overwrite=overwrite,
        parser_name="hanlp_srl",
        execution=execution,
    )


def hanlp_srl_parse_folder(
    input_root: str | Path,
    output_root: str | Path,
    *,
    hanlp_model_name: str,
    gpu: str = "0",
    workers_per_gpu: int = 1,
    hanlp_batch_size: int = 32,
    overwrite: bool = False,
    file_patterns: Sequence[str] = DEFAULT_FILE_EXTENSIONS,
    execution: ExecutionConfig | None = None,
) -> Path:
    """Parse a corpus with HanLP SRL and HanLP sentence-context lemmas."""
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root == input_root or input_root in output_root.parents:
        raise ValueError("Output must be separate from and outside the input tree")
    tasks = discover_tasks(input_root, output_root, file_patterns)
    if not tasks:
        raise FileNotFoundError(f"No matching input files in subfolders under {input_root}")
    run_tasks(
        tasks, hanlp_batch_size,
        ([] if execution is not None and execution.mode == "only_CPU"
         else build_worker_gpu_ids(parse_gpu_ids(gpu), workers_per_gpu)),
        overwrite, hanlp_model_name,
        execution=execution,
    )
    return output_root
