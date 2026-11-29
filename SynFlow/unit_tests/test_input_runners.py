"""Verify dedicated parser runners combine file defaults with CLI overrides."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from SynFlow.Data.parse_manifest import create_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[2]


def load_runner(kind: str) -> ModuleType:
    """Import a runner without starting its parser."""
    path = ROOT / 'scripts' / 'parsing' / f'input_data_{kind}.py'
    spec = importlib.util.spec_from_file_location(f'input_runner_{kind}', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InputRunnerTests(unittest.TestCase):
    """Exercise all parser types without model initialization or corpus writes."""

    def setUp(self) -> None:
        """Provide a fake HanLP model constant for tests that select SRL."""
        fake = SimpleNamespace(pretrained=SimpleNamespace(mtl=SimpleNamespace(
            EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE='test-model-url',
        )))
        self.modules = patch.dict(sys.modules, {'hanlp': fake})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_file_defaults_single_server(self) -> None:
        """No manifest selects folder APIs using the dictionary inside each file."""
        for kind, function in [('frame', 'frame_stanza_parse_folder'),
                               ('hanlp', 'hanlp_srl_parse_folder'), ('stanza', 'stanza_parse_folder')]:
            runner = load_runner(kind)
            with self.subTest(kind=kind), patch.object(sys, 'argv', ['runner']), \
                    patch(f'SynFlow.Data.{function}') as parse:
                runner.main()
                kwargs = parse.call_args.kwargs
                self.assertEqual(kwargs['input_root'], runner.CONFIG['input_root'])
                self.assertEqual(kwargs['output_root'], runner.CONFIG['output_root'])
                self.assertEqual(kwargs['execution'].mode, runner.CONFIG['execution_mode'])
                self.assertEqual(kwargs['execution'].gpu_batch_size, runner.CONFIG['gpu_batch_size'])

    def test_cli_overrides_configuration_and_can_disable_manifest(self) -> None:
        """CLI can override paths, modes and boolean defaults, including clearing a manifest."""
        for kind, function in [('frame', 'frame_stanza_parse_folder'),
                               ('hanlp', 'hanlp_srl_parse_folder'), ('stanza', 'stanza_parse_folder')]:
            runner = load_runner(kind)
            overrides = dict(manifest=Path('/missing/file.json'), server='configured_server',
                             overwrite=True, dry_run=True, fallback_to_cpu=True)
            args = ['runner', '--no-manifest', '--input-root', '/new/input', '--output-root', '/new/output',
                    '--only_CPU', '--cpu-workers', '2', '--cpu-batch-size', '7',
                    '--no-overwrite', '--no-dry-run', '--no-fallback-to-cpu']
            with self.subTest(kind=kind), patch.dict(runner.CONFIG, overrides), \
                    patch.object(sys, 'argv', args), patch(f'SynFlow.Data.{function}') as parse:
                runner.main()
                kwargs = parse.call_args.kwargs
                self.assertEqual(kwargs['input_root'], Path('/new/input'))
                self.assertEqual(kwargs['output_root'], Path('/new/output'))
                self.assertFalse(kwargs['overwrite'])
                self.assertEqual(kwargs['execution'].mode, 'only_CPU')
                self.assertEqual(kwargs['execution'].cpu_workers, 2)
                self.assertEqual(kwargs['execution'].cpu_batch_size, 7)
                self.assertFalse(kwargs['execution'].fallback_to_cpu)

    def test_manifest_from_config_or_cli(self) -> None:
        """Both sources select exactly the assigned server subset on every runner."""
        from SynFlow.Data import frame_stanza, hanlp_srl, stanza_parse

        for kind, module in [('frame', frame_stanza), ('hanlp', hanlp_srl), ('stanza', stanza_parse)]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'input' / 'group').mkdir(parents=True)
                for index in range(4):
                    (root / 'input' / 'group' / f'{index}.txt').write_text('sentence')
                plan = root / 'manifest.json'
                write_manifest(create_manifest(root / 'input', {'A': .5, 'B': .5}), plan)
                runner = load_runner(kind)
                for source in ['config', 'cli']:
                    config = dict(input_root=root / 'input', output_root=root / 'output')
                    args = ['runner']
                    if source == 'config':
                        config.update(manifest=plan, server='A')
                    else:
                        args += ['--manifest', str(plan), '--server', 'A']
                    with patch.dict(runner.CONFIG, config), patch.object(sys, 'argv', args), \
                            patch.object(module, 'run_tasks') as parse:
                        runner.main()
                        self.assertEqual(len(parse.call_args.kwargs['tasks']), 2)

    def test_wrong_server_never_starts_worker(self) -> None:
        """Unknown labels must fail before parsing for all three entry points."""
        from SynFlow.Data import frame_stanza, hanlp_srl, stanza_parse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input' / 'group').mkdir(parents=True)
            (root / 'input' / 'group' / 'file.txt').write_text('sentence')
            plan = root / 'plan.json'
            write_manifest(create_manifest(root / 'input', {'A': 1.0}), plan)
            for kind, module in [('frame', frame_stanza), ('hanlp', hanlp_srl), ('stanza', stanza_parse)]:
                runner = load_runner(kind)
                with self.subTest(kind=kind), patch.object(sys, 'argv', ['runner', '--manifest', str(plan), '--server', 'D']), \
                        patch.object(module, 'run_tasks') as parse:
                    with self.assertRaisesRegex(ValueError, 'Valid servers: A'):
                        runner.main()
                    parse.assert_not_called()

    def test_frame_and_stanza_model_overrides(self) -> None:
        """Model settings in CONFIG can be changed through typed CLI options."""
        runner = load_runner('frame')
        args = ['runner', '--no-small-fallback', '--frame-model', 'small',
                '--stanza-package-json', '{"tokenize":"ewt","pos":"ewt","lemma":"ewt"}']
        with patch.object(sys, 'argv', args), patch('SynFlow.Data.frame_stanza_parse_folder') as parse:
            runner.main()
            self.assertEqual(parse.call_args.kwargs['frame_model_name'], 'small')
            self.assertFalse(parse.call_args.kwargs['use_small_fallback'])
            self.assertIsInstance(parse.call_args.kwargs['stanza_package'], dict)
        runner = load_runner('stanza')
        args = ['runner', '--stanza-processors', 'tokenize,pos,lemma',
                '--stanza-processor-models', '{"pos":"ewt","lemma":"ewt"}']
        with patch.object(sys, 'argv', args), patch('SynFlow.Data.stanza_parse_folder') as parse:
            runner.main()
            self.assertEqual(parse.call_args.kwargs['processors'], 'tokenize,pos,lemma')
            self.assertEqual(parse.call_args.kwargs['processor_models'], {'pos': 'ewt', 'lemma': 'ewt'})

    def test_single_server_preview_never_loads_models(self) -> None:
        """Dry-run can preview a folder as well as a manifest."""
        from SynFlow.Data import frame_stanza

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input' / 'group').mkdir(parents=True)
            (root / 'input' / 'group' / 'file.txt').write_text('sentence')
            runner = load_runner('frame')
            args = ['runner', '--input-root', str(root / 'input'), '--output-root', str(root / 'output'), '--dry-run']
            with patch.object(sys, 'argv', args), patch.object(frame_stanza, 'init_worker') as initialize:
                runner.main()
                initialize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
