"""Verify portable parser arguments without model downloads or corpus writes."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from SynFlow.Data.parse_manifest import create_manifest, write_manifest

SCRIPT = Path(__file__).resolve().parents[2] / 'SynFlow' / 'Data' / 'parse_cli.py'
spec = importlib.util.spec_from_file_location('portable_parse', SCRIPT)
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class ParseCLITests(unittest.TestCase):
    """Keep device/model routing consistent with the existing source APIs."""

    def test_frame_mixed_devices(self) -> None:
        args = ['parse', '--parser', 'frame', '--input-root', '/data/input',
                '--output-root', '/data/output', '--GPU_CPU', '--gpu', '0,1',
                '--gpu-batch-size', '16', '--cpu-workers', '2', '--cpu-batch-size', '4']
        with patch.object(sys, 'argv', args), patch('SynFlow.Data.frame_stanza_parse_folder') as run:
            cli.main()
        self.assertEqual(run.call_args.kwargs['gpu'], '0,1')
        self.assertEqual(run.call_args.kwargs['execution'].mode, 'GPU_CPU')
        self.assertEqual(run.call_args.kwargs['execution'].cpu_workers, 2)
        self.assertEqual(run.call_args.kwargs['input_root'], Path('/data/input'))
        self.assertFalse(run.call_args.kwargs['overwrite'])

    def test_hanlp_uses_own_lemmas(self) -> None:
        fake = SimpleNamespace(pretrained=SimpleNamespace(mtl=SimpleNamespace(
            EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE='model-url',
        )))
        with patch.object(sys, 'argv', ['parse', '--parser', 'hanlp', '--only_CPU']), \
                patch.dict(sys.modules, {'hanlp': fake}), \
                patch('SynFlow.Data.hanlp_srl_parse_folder') as run:
            cli.main()
        self.assertEqual(run.call_args.kwargs['hanlp_model_name'], 'model-url')
        self.assertEqual(run.call_args.kwargs['execution'].mode, 'only_CPU')
        self.assertNotIn('stanza_package', run.call_args.kwargs)

    def test_dependency_configuration(self) -> None:
        with patch.object(sys, 'argv', ['parse', '--parser', 'dependency', '--language', 'en',
                                      '--stanza-package', 'ewt', '--overwrite']), \
                patch('SynFlow.Data.stanza_parse_folder') as run:
            cli.main()
        self.assertEqual(run.call_args.kwargs['model'], 'ewt')
        self.assertTrue(run.call_args.kwargs['overwrite'])

    def test_output_cannot_be_inside_input(self) -> None:
        with patch.object(sys, 'argv', ['parse', '--parser', 'frame',
                                      '--input-root', '/data', '--output-root', '/data/out']):
            with self.assertRaisesRegex(ValueError, 'outside the input tree'):
                cli.main()

    def test_manifest_only_runs_assigned_files(self) -> None:
        from SynFlow.Data import frame_stanza, hanlp_srl, stanza_parse

        fake = SimpleNamespace(pretrained=SimpleNamespace(mtl=SimpleNamespace(
            EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE='model-url',
        )))
        for kind, module in [('frame', frame_stanza), ('hanlp', hanlp_srl), ('dependency', stanza_parse)]:
            with self.subTest(parser=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'input' / 'group').mkdir(parents=True)
                for index in range(4):
                    (root / 'input' / 'group' / f'{index}.txt').write_text('sentence')
                manifest = create_manifest(root / 'input', {'vast': .5, 'local': .5})
                plan = root / 'plan.json'
                write_manifest(manifest, plan)
                for entry in manifest.entries:
                    if entry.server == 'local':
                        (root / 'input' / entry.relative_path).unlink()
                argv = ['parse', '--parser', kind, '--manifest', str(plan), '--server', 'vast',
                        '--input-root', str(root / 'input'), '--output-root', str(root / 'out'),
                        '--only_CPU', '--cpu-workers', '2']
                with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'hanlp': fake}), \
                        patch.object(module, 'run_tasks') as run:
                    cli.main()
                self.assertEqual(len(run.call_args.kwargs['tasks']), 2)
                self.assertEqual(run.call_args.kwargs['worker_gpu_ids'], [])
                self.assertEqual(run.call_args.kwargs['execution'].cpu_workers, 2)
                with patch.object(sys, 'argv', argv + ['--dry-run']), \
                        patch.object(module, 'run_tasks') as run:
                    cli.main()
                    run.assert_not_called()

    def test_stanza_alias_and_single_server_without_manifest(self) -> None:
        """The folder entry point uses the same device policy without a manifest."""
        args = ['parse', '--parser', 'stanza', '--only_GPU',
                '--input-root', '/data/input', '--output-root', '/data/output']
        with patch.object(sys, 'argv', args), patch('SynFlow.Data.stanza_parse_folder') as run:
            cli.main()
        self.assertTrue(run.call_args.kwargs['execution'].fallback_to_cpu)
        self.assertEqual(run.call_args.kwargs['execution'].mode, 'only_GPU')


if __name__ == '__main__':
    unittest.main()
