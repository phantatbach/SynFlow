"""Verify frozen assignment, partial uploads, resume and input integrity."""

from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from SynFlow.Data.parse_manifest import (
    ParseManifest, create_manifest, export_server, load_manifest, tasks_for_server, write_manifest,
)
from SynFlow.Data.stanza_parse import ParseTask


class ManifestTests(unittest.TestCase):
    """Check portable manifests without starting any model workers."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / 'original' / 'input'
        folder = self.input / 'group'
        folder.mkdir(parents=True)
        for index in range(10):
            (folder / f'{index:02}.txt').write_text('A sentence.\n')
        self.ratios = {'ampere': 0.4, 'vast': 0.3, 'watt': 0.2, 'volt': 0.1}

    def test_deterministic_disjoint_assignment(self) -> None:
        manifest = create_manifest(self.input, self.ratios)
        reversed_ratios = dict(reversed(list(self.ratios.items())))
        self.assertEqual(manifest, create_manifest(self.input, reversed_ratios))
        self.assertEqual(len({entry.relative_path for entry in manifest.entries}), 10)
        counts = {server: sum(e.server == server for e in manifest.entries) for server in self.ratios}
        self.assertEqual(counts, {'ampere': 4, 'vast': 3, 'watt': 2, 'volt': 1})
        path = self.root / 'plan.json'
        write_manifest(manifest, path)
        self.assertEqual(load_manifest(path), manifest)
        with self.assertRaises(FileExistsError):
            write_manifest(manifest, path)

    def test_reject_invalid_ratios(self) -> None:
        for ratios in [{'ampere': .5, 'vast': .3, 'watt': .2, 'volt': .1},
                       {'a': .8}, {'a': 1, 'b': 0}, {'a': -1, 'b': 2},
                       {'a': float('nan')}, {'a': float('inf')}, {'a': True}, {}, {'../a': 1}]:
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                create_manifest(self.input, ratios)
        create_manifest(self.input, {'a': .1, 'b': .2, 'c': .7})

    def test_exclude_completed_before_balancing(self) -> None:
        output = self.root / 'completed'
        (output / 'group').mkdir(parents=True)
        (output / 'group' / '00.txt').write_text('')  # Zero detected frames can be valid.
        (output / 'group' / '.01.txt.tmp').write_text('partial')
        manifest = create_manifest(self.input, self.ratios, exclude_output_root=output)
        paths = {entry.relative_path for entry in manifest.entries}
        self.assertEqual(len(paths), 9)
        self.assertNotIn('group/00.txt', paths)
        self.assertIn('group/01.txt', paths)

    def test_partial_upload_to_different_root(self) -> None:
        manifest = create_manifest(self.input, self.ratios)
        uploaded = self.root / 'vast_workspace' / 'input'
        expected = [entry for entry in manifest.entries if entry.server == 'vast']
        for entry in expected:
            target = uploaded / entry.relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.input / entry.relative_path, target)
        (uploaded / 'group' / 'unassigned.txt').write_text('extra file must be ignored')
        tasks = tasks_for_server(manifest, 'vast', uploaded, self.root / 'vast_output', ParseTask)
        self.assertEqual(len(tasks), 3)
        self.assertEqual([task.input_path.relative_to(uploaded).as_posix() for task in tasks],
                         [entry.relative_path for entry in expected])
        # Existing output skips validation of a previously uploaded input removed for space.
        tasks[0].output_path.parent.mkdir(parents=True)
        tasks[0].output_path.touch()
        tasks[0].input_path.unlink()
        self.assertEqual(len(tasks_for_server(manifest, 'vast', uploaded, self.root / 'vast_output', ParseTask)), 3)
        with self.assertRaises(FileNotFoundError):
            tasks_for_server(manifest, 'vast', uploaded, self.root / 'vast_output', ParseTask, overwrite=True)
        with self.assertRaises(ValueError):
            tasks_for_server(manifest, 'unknown', uploaded, self.root / 'vast_output', ParseTask)

    def test_content_and_path_validation(self) -> None:
        manifest = create_manifest(self.input, {'vast': 1.0})
        source = self.input / manifest.entries[0].relative_path
        source.write_text('X' * source.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'differs from manifest'):
            tasks_for_server(manifest, 'vast', self.input, self.root / 'out', ParseTask)
        for invalid in ['../escape.txt', '/absolute/file.txt', 'a/../escape.txt', 'one.txt']:
            path = self.root / 'bad.json'
            bad = replace(manifest.entries[0], relative_path=invalid)
            path.write_text(json.dumps({'format_version': 1, 'server_ratios': {'vast': 1},
                                        'entries': [bad.__dict__]}))
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                load_manifest(path)
        plan = self.root / 'duplicates.json'
        write_manifest(ParseManifest({'vast': 1.0}, (manifest.entries[0], manifest.entries[0])), plan)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_manifest(plan)

    def test_bundle_contains_only_assigned_files(self) -> None:
        plan = self.root / 'plan.json'
        manifest = create_manifest(self.input, self.ratios)
        write_manifest(manifest, plan)
        archive = self.root / 'vast.tar.gz'
        export_server(plan, 'vast', self.input, archive)
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            self.assertEqual(set(names), {'manifest.json'} | {
                'input/' + entry.relative_path for entry in manifest.entries if entry.server == 'vast'
            })
            self.assertTrue(all(not name.startswith('/') for name in names))
        with self.assertRaises(FileExistsError):
            export_server(plan, 'vast', self.input, archive)


if __name__ == '__main__':
    unittest.main()
