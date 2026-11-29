"""Exercise parser supervision with real spawned processes and fake models."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from SynFlow.Data.parse_execution import ExecutionConfig
from SynFlow.Data.parse_resilience import run_resilient_tasks
from SynFlow.Data.stanza_parse import ParseResult, ParseTask


def initialize(gpu_queue: Queue[int], fail: bool) -> None:
    """Simulate successful or broken model initialization."""
    gpu_queue.get()
    if fail:
        raise RuntimeError("model initialization failed")


def parse_fake(task: ParseTask, overwrite: bool) -> ParseResult:
    """Simulate atomic writes, an OOM exception, or an abruptly killed worker."""
    mode = task.input_path.read_text()
    temporary = task.output_path.with_name(f".{task.output_path.name}.tmp")
    temporary.write_text("partial")
    if mode == "error":
        raise RuntimeError("CUDA out of memory (synthetic)")
    if mode == "crash":
        os._exit(9)
    if mode == "crash_once":
        marker = task.input_path.with_suffix('.attempt')
        if not marker.exists():
            marker.touch()
            os._exit(9)
    temporary.replace(task.output_path)
    return ParseResult(task.input_path, task.output_path, 1, False)


class ResilienceTests(unittest.TestCase):
    """Verify continuation, bounded retry, logs, and parser integration."""

    def setUp(self) -> None:
        """Simulate two GPU slots without requiring access to real CUDA hardware."""
        self.cuda = patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=2)
        self.cuda.start()
        self.addCleanup(self.cuda.stop)

    def test_continue_after_oom_and_worker_death(self) -> None:
        """Unrelated files survive both recoverable errors and process death."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = []
            for index, mode in enumerate(['ok', 'error', 'crash', 'crash_once', 'ok']):
                source = root / f'{index}.txt'
                source.write_text(mode)
                tasks.append(ParseTask(source, root / f'{index}.out'))
            tasks[1].output_path.write_text('old valid output')
            run_resilient_tasks(tasks, [0, 1], initialize, (False,), parse_fake,
                                (True,), True, 'test', execution=ExecutionConfig(fallback_to_cpu=False))
            for index in [0, 3, 4]:
                self.assertEqual(tasks[index].output_path.read_text(), 'partial')
            self.assertEqual(tasks[1].output_path.read_text(), 'old valid output')
            self.assertFalse(tasks[2].output_path.exists())
            self.assertFalse(list(root.glob('.*.tmp')))
            records = [json.loads(line) for path in root.glob('*.jsonl')
                       for line in path.read_text().splitlines()]
            self.assertEqual(sum(item['event'] == 'worker_crash' for item in records), 3)
            self.assertTrue(any('CUDA out of memory' in item['detail'] for item in records))
            self.assertEqual(sum(item['event'] == 'file_skipped' for item in records), 1)

    def test_initialization_failure_is_bounded(self) -> None:
        """A broken installation must not silently mark the corpus as bad."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input.txt'
            source.write_text('ok')
            task = ParseTask(source, root / 'output.txt')
            with self.assertRaisesRegex(RuntimeError, 'remain unprocessed'):
                run_resilient_tasks([task], [0], initialize, (True,), parse_fake,
                                    (False,), False, 'test', execution=ExecutionConfig(fallback_to_cpu=False))
            self.assertFalse(task.output_path.exists())

    def test_completed_outputs_do_not_load_models(self) -> None:
        """Resume with nothing pending should not initialize any model."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'output.txt'
            output.write_text('done')
            run_resilient_tasks([ParseTask(root / 'missing.txt', output)], [0],
                                initialize, (True,), parse_fake, (False,), False, 'test', execution=ExecutionConfig(fallback_to_cpu=False))
            self.assertEqual(output.read_text(), 'done')

    def test_all_parser_entrypoints_use_supervisor(self) -> None:
        """Existing runner APIs retain their arguments and use resilient execution."""
        from SynFlow.Data import frame_stanza, hanlp_stanza_srl, stanza_parse
        cases = [
            (frame_stanza, dict(frame_batch_size=32, frame_model_name='base',
                               small_frame_model_name='small', use_small_fallback=True,
                               language='en', stanza_package='ewt', stanza_processors='tokenize,pos,lemma')),
            (hanlp_stanza_srl, dict(hanlp_batch_size=32, hanlp_model_name='fake',
                                   language='en', stanza_package='ewt', stanza_processors='tokenize,pos,lemma')),
            (stanza_parse, dict(batch_size=32, language='en', model='ewt',
                               processors='tokenize,pos,lemma,depparse', processor_models=None)),
        ]
        for module, kwargs in cases:
            with self.subTest(parser=module.__name__), patch.object(module, 'run_resilient_tasks') as run:
                module.run_tasks(tasks=[], worker_gpu_ids=[0], overwrite=False, **kwargs)
                self.assertIs(run.call_args.kwargs['parser'], module.parse_file)
                self.assertIs(run.call_args.kwargs['initializer'], module.init_worker)


if __name__ == '__main__':
    unittest.main()
