"""Test size-aware scheduling, CPU fallback and late output checks with fake models."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from SynFlow.Data.parse_execution import ExecutionConfig
from SynFlow.Data.parse_resilience import _is_gpu_failure, _pop_task, run_resilient_tasks
from SynFlow.Data.stanza_parse import ParseResult, ParseTask

DEVICE = 0
ROOT = Path('.')
MODE = ''


def initialize(queue: Queue[int], root: str, mode: str) -> None:
    """Fake GPU/CPU models with selectable initialization faults."""
    global DEVICE, ROOT, MODE
    DEVICE, ROOT, MODE = queue.get(), Path(root), mode
    with (ROOT / 'initializations.jsonl').open('a') as log:
        log.write(json.dumps({'device': DEVICE, 'pid': os.getpid()}) + '\n')
    if (mode in {'gpu_init_fail', 'all_init_fail'} and DEVICE >= 0) or (
        mode in {'cpu_init_fail', 'all_init_fail'} and DEVICE < 0
    ):
        raise RuntimeError('CUDA initialization failed' if DEVICE >= 0 else 'CPU initialization failed')
    if mode == 'late_output':
        (ROOT / '0.out').write_text('completed during startup')
    if mode == 'barrier':
        (ROOT / f'ready_{DEVICE}').touch()
        deadline = time.monotonic() + 20
        while len(list(ROOT.glob('ready_*'))) < 2:
            if time.monotonic() > deadline:
                raise RuntimeError('Test startup barrier timed out')
            time.sleep(0.02)


def parse_fake(task: ParseTask, batch_size: int) -> ParseResult:
    """Record attempts and simulate GPU faults without using a real GPU."""
    with (ROOT / 'attempts.jsonl').open('a') as log:
        log.write(json.dumps({'name': task.input_path.name, 'device': DEVICE}) + '\n')
    temporary = task.output_path.with_name(f'.{task.output_path.name}.tmp')
    temporary.write_text('incomplete')
    if DEVICE >= 0 and MODE in {'gpu_oom', 'cpu_init_fail'}:
        raise RuntimeError('CUDA out of memory (synthetic)')
    if DEVICE >= 0 and MODE == 'gpu_crash':
        os._exit(9)
    if MODE == 'bad_data':
        raise ValueError('Invalid span in sentence containing CUDA')
    time.sleep(0.05)
    temporary.write_text(json.dumps({'device': DEVICE, 'batch': batch_size}))
    temporary.replace(task.output_path)
    return ParseResult(task.input_path, task.output_path, 1, False)


class SchedulerTests(unittest.TestCase):
    """Exercise shared source behavior used by single- and multi-server entry points."""

    def make_tasks(self, root: Path, sizes: list[int]) -> list[ParseTask]:
        """Create input files with deliberately different sizes."""
        tasks = []
        for index, size in enumerate(sizes):
            source = root / f'{index}.txt'
            source.write_text('x' * size)
            tasks.append(ParseTask(source, root / f'{index}.out'))
        return tasks

    def run_job(self, root: Path, tasks: list[ParseTask], mode: str, config: ExecutionConfig) -> None:
        """Use real spawned processes with a mocked GPU availability probe."""
        with patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=1):
            run_resilient_tasks(tasks, [0], initialize, (str(root), mode), parse_fake,
                                (32,), False, 'test', execution=config)

    def test_two_ended_selection_including_cpu_only_retries(self) -> None:
        """CPU-only recovery work cannot be assigned to a GPU."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [100, 80, 50, 20, 60])
            key = lambda task: (-task.input_path.stat().st_size, str(task.input_path))
            pending, retries = deque(tasks[:4]), deque([tasks[4]])
            self.assertEqual(_pop_task(pending, retries, 0, key), tasks[0])
            self.assertEqual(_pop_task(pending, retries, -1, key), tasks[3])
            self.assertEqual(_pop_task(pending, retries, 0, key), tasks[1])
            self.assertEqual(_pop_task(pending, retries, -1, key), tasks[2])
            self.assertIsNone(_pop_task(pending, retries, 0, key))
            self.assertEqual(_pop_task(pending, retries, -1, key), tasks[4])

    def test_mixed_initial_assignments_and_no_duplicates(self) -> None:
        """Ready GPU/CPU workers take opposite ends and complete each file once."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [2, 200, 4, 400, 8, 800, 16, 1600])
            self.run_job(root, tasks, 'barrier', ExecutionConfig(
                mode='GPU_CPU', cpu_threads_per_worker=1, cpu_batch_size=3, gpu_batch_size=7,
            ))
            attempts = [json.loads(line) for line in (root / 'attempts.jsonl').read_text().splitlines()]
            gpu = [a for a in attempts if a['device'] == 0]
            cpu = [a for a in attempts if a['device'] == -1]
            self.assertEqual(gpu[0]['name'], '7.txt')
            self.assertEqual(cpu[0]['name'], '0.txt')
            self.assertEqual(len(attempts), len(tasks))
            self.assertEqual(len({a['name'] for a in attempts}), len(tasks))

    def test_gpu_oom_and_crash_retry_on_cpu(self) -> None:
        """Both device exceptions and process deaths recover with CPU settings."""
        for mode in ['gpu_oom', 'gpu_crash', 'gpu_init_fail']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                tasks = self.make_tasks(root, [100])
                self.run_job(root, tasks, mode, ExecutionConfig(cpu_threads_per_worker=1, cpu_batch_size=2))
                result = json.loads(tasks[0].output_path.read_text())
                self.assertEqual(result, {'device': -1, 'batch': 2})
                self.assertFalse(list(root.glob('.*.tmp')))
                records = [json.loads(line) for path in root.glob('*.jsonl')
                           if path.name.startswith('.test_errors') for line in path.read_text().splitlines()]
                self.assertTrue(any(item['event'] in {'cpu_fallback', 'cpu_workers_enabled'} for item in records))

    def test_data_errors_do_not_trigger_cpu_fallback(self) -> None:
        """Malformed input must not enable CPU recovery merely because it mentions CUDA."""
        self.assertFalse(_is_gpu_failure(ValueError('Invalid span in a CUDA sentence')))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            self.run_job(root, tasks, 'bad_data', ExecutionConfig(cpu_threads_per_worker=1))
            starts = [json.loads(line) for line in (root / 'initializations.jsonl').read_text().splitlines()]
            self.assertTrue(all(item['device'] == 0 for item in starts))
            self.assertFalse(tasks[0].output_path.exists())

    def test_fallback_can_be_disabled(self) -> None:
        """Strict GPU operation logs and skips an OOM without CPU allocation."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            self.run_job(root, tasks, 'gpu_oom', ExecutionConfig(fallback_to_cpu=False))
            self.assertFalse(tasks[0].output_path.exists())
            starts = [json.loads(line) for line in (root / 'initializations.jsonl').read_text().splitlines()]
            self.assertTrue(all(item['device'] == 0 for item in starts))

    def test_completed_during_worker_startup_is_skipped(self) -> None:
        """Recheck output existence immediately before dispatch, after initialization."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            self.run_job(root, tasks, 'late_output', ExecutionConfig())
            self.assertEqual(tasks[0].output_path.read_text(), 'completed during startup')
            self.assertFalse((root / 'attempts.jsonl').exists())

    def test_failed_cpu_fallback_is_bounded(self) -> None:
        """A broken CPU initializer cannot cause an endless recovery loop."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            self.run_job(root, tasks, 'cpu_init_fail', ExecutionConfig(cpu_threads_per_worker=1))
            self.assertFalse(tasks[0].output_path.exists())
            starts = [json.loads(line) for line in (root / 'initializations.jsonl').read_text().splitlines()]
            self.assertEqual(sum(item['device'] == -1 for item in starts), 2)

    def test_default_api_uses_cpu_fallback_without_explicit_config(self) -> None:
        """Source API defaults match the CLI fallback policy."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            with patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=1):
                run_resilient_tasks(tasks, [0], initialize, (str(root), 'gpu_oom'),
                                    parse_fake, (32,), False, 'test')
            self.assertEqual(json.loads(tasks[0].output_path.read_text())['device'], -1)

    def test_all_initialization_failures_leave_inputs_unprocessed(self) -> None:
        """Total model setup failure reports unprocessed inputs without publishing output."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = self.make_tasks(root, [10])
            with self.assertRaisesRegex(RuntimeError, 'remain unprocessed'):
                self.run_job(root, tasks, 'all_init_fail', ExecutionConfig(cpu_threads_per_worker=1))
            self.assertFalse(tasks[0].output_path.exists())


if __name__ == '__main__':
    unittest.main()
