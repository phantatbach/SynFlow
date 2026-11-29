"""Verify frame/HanLP runners consume manifests without repartitioning inputs."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from SynFlow.Data.parse_manifest import create_manifest, load_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[2]


def load_script(path: Path) -> ModuleType:
    """Import an entry point without running it."""
    spec = importlib.util.spec_from_file_location('manifest_runner_test', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MultiserverTests(unittest.TestCase):
    """Test arbitrary server names, partial remote data, and completed outputs."""

    def test_manifest_selection_and_resume(self) -> None:
        fake_hanlp = SimpleNamespace(pretrained=SimpleNamespace(mtl=SimpleNamespace(
            EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE='fake-model',
        )))
        for folder in ['frame_emb', 'srl_emb']:
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as directory:
                module = load_script(ROOT / 'case_studies' / folder / 'input_data_multiserver.py')
                root = Path(directory)
                inputs = root / 'input' / 'group'
                inputs.mkdir(parents=True)
                for index in range(10):
                    (inputs / f'{index:02}.txt').write_text('sentence\n')
                manifest = create_manifest(root / 'input', {'ampere': .4, 'vast': .3, 'watt': .2, 'volt': .1})
                plan = root / 'plan.json'
                write_manifest(manifest, plan)
                captures = {}
                for server in manifest.server_ratios:
                    local_input = root / 'input'
                    if server == 'vast':
                        local_input = root / 'uploaded_input'
                        for entry in manifest.entries:
                            if entry.server == 'vast':
                                target = local_input / entry.relative_path
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copyfile(root / 'input' / entry.relative_path, target)
                    args = ['runner', '--manifest', str(plan), '--server', server,
                            '--GPU_CPU', '--cpu-workers', '2', '--input-root', str(local_input),
                            '--output-root', str(root / 'out')]
                    with patch.object(sys, 'argv', args), patch.dict(sys.modules, {'hanlp': fake_hanlp}), \
                            patch.object(module, 'run_tasks') as run:
                        module.main()
                        captures[server] = run.call_args.kwargs
                self.assertEqual([len(captures[s]['tasks']) for s in ['ampere', 'vast', 'watt', 'volt']], [4, 3, 2, 1])
                self.assertEqual(captures['watt']['worker_gpu_ids'], [0, 1])
                self.assertEqual(captures['vast']['worker_gpu_ids'], [0])
                all_relative = [task.input_path.parent.name + '/' + task.input_path.name
                                for config in captures.values() for task in config['tasks']]
                self.assertEqual(len(all_relative), len(set(all_relative)))
                done = captures['vast']['tasks'][0]
                done.output_path.parent.mkdir(parents=True, exist_ok=True)
                done.output_path.touch()
                done.input_path.unlink()
                args = ['runner', '--manifest', str(plan), '--server', 'vast', '--only_CPU',
                        '--input-root', str(root / 'uploaded_input'), '--output-root', str(root / 'out')]
                with patch.object(sys, 'argv', args), patch.dict(sys.modules, {'hanlp': fake_hanlp}), \
                        patch.object(module, 'run_tasks') as run:
                    module.main()
                    self.assertEqual(len(run.call_args.kwargs['tasks']), 2)
                    self.assertEqual(run.call_args.kwargs['worker_gpu_ids'], [])

    def test_creator_excludes_completed_outputs_by_default(self) -> None:
        creator = load_script(ROOT / 'case_studies' / 'frame_emb' / 'create_parse_manifest.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input' / 'group').mkdir(parents=True)
            (root / 'out' / 'group').mkdir(parents=True)
            for name in ['done.txt', 'pending.txt']:
                (root / 'input' / 'group' / name).write_text('sentence')
            (root / 'out' / 'group' / 'done.txt').touch()
            plan = root / 'plan.json'
            archive = root / 'vast.tar.gz'
            with patch.object(creator, 'SERVER_RATIOS', {'vast': 1.0}), \
                    patch.object(sys, 'argv', ['create', '--input-root', str(root / 'input'),
                                             '--manifest', str(plan), '--exclude-output-root', str(root / 'out'),
                                             '--export-server', 'vast', '--archive', str(archive)]):
                creator.main()
            manifest = load_manifest(plan)
            self.assertEqual([entry.relative_path for entry in manifest.entries], ['group/pending.txt'])
            with tarfile.open(archive) as bundle:
                self.assertEqual(set(bundle.getnames()), {'manifest.json', 'input/group/pending.txt'})

    def test_creator_stanza_default_path_is_beside_script(self) -> None:
        creator = load_script(ROOT / 'case_studies' / 'frame_emb' / 'create_parse_manifest.py')
        self.assertEqual(creator.MANIFEST_DIRECTORY, Path(creator.__file__).resolve().parent)
        self.assertIn('stanza', creator.PARSED_OUTPUT_ROOTS)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input' / 'group').mkdir(parents=True)
            (root / 'parsed' / 'group').mkdir(parents=True)
            (root / 'input' / 'group' / 'done.txt').write_text('sentence')
            (root / 'input' / 'group' / 'pending.txt').write_text('sentence')
            (root / 'parsed' / 'group' / 'done.txt').touch()
            roots = dict(creator.PARSED_OUTPUT_ROOTS, stanza=root / 'parsed')
            with patch.object(creator, 'MANIFEST_DIRECTORY', root), \
                    patch.object(creator, 'PARSED_OUTPUT_ROOTS', roots), \
                    patch.object(sys, 'argv', ['create', '--parser', 'stanza', '--input-root', str(root / 'input')]):
                creator.main()
            manifest = load_manifest(root / 'stanza_manifest.json')
            self.assertEqual([entry.relative_path for entry in manifest.entries], ['group/pending.txt'])

    def test_unknown_server_is_rejected_before_gpu_or_model_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input' / 'group').mkdir(parents=True)
            (root / 'input' / 'group' / 'file.txt').write_text('sentence')
            plan = root / 'plan.json'
            write_manifest(create_manifest(root / 'input', {'A': .5, 'B': .3, 'C': .2}), plan)
            for folder in ['frame_emb', 'srl_emb']:
                module = load_script(ROOT / 'case_studies' / folder / 'input_data_multiserver.py')
                args = ['runner', '--manifest', str(plan), '--server', 'D',
                        '--input-root', str(root / 'missing_input'), '--output-root', str(root / 'out')]
                with self.subTest(folder=folder), patch.object(sys, 'argv', args), \
                        patch.object(module, 'parse_gpu_ids') as gpu, \
                        patch.object(module, 'run_tasks') as run:
                    with self.assertRaisesRegex(ValueError, "Server 'D'.*Valid servers: A, B, C"):
                        module.main()
                    gpu.assert_not_called()
                    run.assert_not_called()
                self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
