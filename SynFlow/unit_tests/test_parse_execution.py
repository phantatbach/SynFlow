"""Check execution modes and dynamic CPU/GPU scheduling with fake models."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from SynFlow.Data.parse_execution import (
    ExecutionConfig, WorkerSpec, add_execution_arguments, build_worker_specs, execution_from_args,
)
from SynFlow.Data.parse_resilience import _worker_main, run_resilient_tasks
from SynFlow.Data.stanza_parse import ParseResult, ParseTask

DEVICE = 0


def initialize_test_worker(queue: Queue[int], barrier: str) -> None:
    """Synchronize fake model startup so both device types can receive work."""
    global DEVICE
    DEVICE = queue.get()
    import torch

    root = Path(barrier)
    (root / f'ready_{DEVICE}').touch()
    deadline = time.monotonic() + 20
    while len(list(root.glob('ready_*'))) < 2:
        if time.monotonic() > deadline:
            raise RuntimeError('Test startup barrier timed out')
        time.sleep(0.02)


def parse_test_file(task: ParseTask, batch_size: int) -> ParseResult:
    """Record the actual worker device, batch and CPU thread settings."""
    import torch

    time.sleep(0.05)
    task.output_path.write_text(json.dumps({
        'device': DEVICE, 'batch': batch_size, 'threads': torch.get_num_threads(),
        'omp': os.environ.get('OMP_NUM_THREADS'),
    }))
    return ParseResult(task.input_path, task.output_path, 1, False)


class ExecutionTests(unittest.TestCase):
    """Validate explicit modes, fallback policy, and independent worker params."""

    def test_cpu_does_not_probe_cuda(self) -> None:
        with patch('SynFlow.Data.parse_execution.cuda_device_count') as probe:
            specs = build_worker_specs([99], 32, ExecutionConfig(
                mode='only_CPU', cpu_workers=2, cpu_batch_size=3, cpu_threads_per_worker=2,
            ))
        probe.assert_not_called()
        self.assertEqual([(s.device, s.batch_size, s.threads) for s in specs], [(-1, 3, 2)] * 2)

    def test_modes_and_fallback(self) -> None:
        with patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=2):
            specs = build_worker_specs([0, 1], 32, ExecutionConfig(mode='GPU_CPU', gpu_batch_size=64))
            self.assertEqual([s.device for s in specs], [0, 1, -1])
            self.assertEqual([s.batch_size for s in specs], [64, 64, 4])
            with self.assertRaises(ValueError):
                build_worker_specs([2], 32, ExecutionConfig())
        with patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=0):
            with self.assertRaises(RuntimeError):
                build_worker_specs([0], 32, ExecutionConfig(fallback_to_cpu=False))
            for mode in ['only_GPU', 'GPU_CPU']:
                specs = build_worker_specs([0], 32, ExecutionConfig(mode=mode, fallback_to_cpu=True))
                self.assertEqual([s.device for s in specs], [-1])

    def test_cli_config_and_validation(self) -> None:
        parser = argparse.ArgumentParser()
        add_execution_arguments(parser)
        config = execution_from_args(parser.parse_args([
            '--GPU_CPU', '--cpu-workers', '2', '--cpu-batch-size', '3',
            '--cpu-threads-per-worker', '4', '--gpu-batch-size', '16', '--fallback-to-cpu',
        ]))
        self.assertEqual(config, ExecutionConfig('GPU_CPU', True, 16, 2, 4, 3))
        self.assertTrue(execution_from_args(parser.parse_args([])).fallback_to_cpu)
        self.assertFalse(execution_from_args(parser.parse_args(['--no-fallback-to-cpu'])).fallback_to_cpu)
        for kwargs in [{'mode': 'invalid'}, {'cpu_workers': 0}, {'cpu_batch_size': 0},
                       {'cpu_threads_per_worker': 0}, {'gpu_batch_size': 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExecutionConfig(**kwargs)

    def test_frame_initializer_and_parser_receive_device_batch(self) -> None:
        """Frame's internal model batch must match its worker's parse batch."""
        from unittest.mock import Mock

        connection = Mock()
        task = object()
        connection.recv.side_effect = [task, None]
        initialize = Mock()
        parse = Mock(return_value='result')
        _worker_main(connection, WorkerSpec(0, 7), initialize,
                     ('base', 'small', 32), False, parse, (32, False), 2)
        self.assertEqual(initialize.call_args.args[1:], ('base', 'small', 7))
        self.assertEqual(initialize.call_args.args[0].get(), 0)
        parse.assert_called_once_with(task, 7, False)

    def test_frame_cpu_initializes_all_models_without_gpu(self) -> None:
        """Both frame models and Stanza explicitly receive CPU mode."""
        from SynFlow.Data import frame_stanza

        queue: Queue[int] = Queue()
        queue.put(-1)
        with patch.dict(os.environ), \
                patch.object(frame_stanza, 'build_frame_pipeline') as frame, \
                patch.object(frame_stanza, 'build_stanza_lemma_pipeline') as stanza:
            frame_stanza.init_worker(queue, 'base', 'small', 4, True, 'en', 'ewt', 'tokenize,pos,lemma')
            self.assertEqual(frame.call_count, 2)
            self.assertTrue(all(not call.kwargs['use_gpu'] for call in frame.call_args_list))
            self.assertFalse(stanza.call_args.kwargs['use_gpu'])
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_cpu_builders_for_dependency_and_hanlp(self) -> None:
        """All other model factories receive their library's CPU settings."""
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        from SynFlow.Data import hanlp_stanza_srl, stanza_parse

        stanza = SimpleNamespace(Pipeline=Mock())
        core = SimpleNamespace(DownloadMethod=SimpleNamespace(REUSE_RESOURCES='reuse'))
        hanlp = SimpleNamespace(load=Mock())
        with patch.dict(sys.modules, {'stanza': stanza, 'stanza.pipeline.core': core, 'hanlp': hanlp}):
            stanza_parse.make_pipeline(-1, 'en', 'ewt', 'tokenize,pos,lemma', None)
            self.assertEqual(stanza.Pipeline.call_args.kwargs['device'], 'cpu')
            self.assertFalse(stanza.Pipeline.call_args.kwargs['use_gpu'])
            hanlp_stanza_srl.build_stanza_lemma_pipeline(-1, 'en', 'ewt', 'tokenize,pos,lemma')
            self.assertEqual(stanza.Pipeline.call_args.kwargs['device'], 'cpu')
            self.assertFalse(stanza.Pipeline.call_args.kwargs['use_gpu'])
            hanlp_stanza_srl.build_hanlp_srl_pipeline('fake-model', -1)
            hanlp.load.assert_called_once_with('fake-model', devices=-1)

    def test_mixed_workers_share_queue_without_duplicates(self) -> None:
        """Real spawned workers use per-device limits and complete each file once."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = []
            for index in range(12):
                source = root / f'{index}.txt'
                source.write_text('sentence')
                tasks.append(ParseTask(source, root / f'{index}.out'))
            with patch('SynFlow.Data.parse_execution.cuda_device_count', return_value=1):
                run_resilient_tasks(
                    tasks, [0], initialize_test_worker, (str(root),), parse_test_file,
                    (32,), False, 'test', execution=ExecutionConfig(
                        mode='GPU_CPU', gpu_batch_size=16,
                        cpu_workers=1, cpu_threads_per_worker=2, cpu_batch_size=3,
                    ),
                )
            outputs = [json.loads(task.output_path.read_text()) for task in tasks]
            self.assertEqual({item['device'] for item in outputs}, {0, -1})
            for item in outputs:
                self.assertEqual(item['batch'], 3 if item['device'] == -1 else 16)
                if item['device'] == -1:
                    self.assertEqual(item['threads'], 2)
                    self.assertEqual(item['omp'], '2')
            self.assertFalse(list(root.glob('*.jsonl')))


if __name__ == '__main__':
    unittest.main()
