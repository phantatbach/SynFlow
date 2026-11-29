"""Exercise active-environment setup without installing any real packages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ServerSetupTests(unittest.TestCase):
    """Verify interpreter selection, installed-package protection and no venv."""

    def prepare(self, root: Path) -> Path:
        """Create a minimal repo and an installer-safe fake Python executable."""
        (root / 'scripts/requirement').mkdir(parents=True)
        shutil.copyfile(ROOT / 'scripts/requirement/setup_server.sh', root / 'scripts/requirement/setup_server.sh')
        fake = root / 'fake_python'
        fake.write_text('''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
args = sys.argv[1:]
record = {'args': args}
if args and args[0] == '-':
    script = sys.stdin.read()
    if os.environ.get('SYNFLOW_TEST_FAIL_METADATA'):
        sys.exit(7)
    # Test preservation against a synthetic preinstalled GPU stack.
    if os.environ.get('SYNFLOW_TEST_PACKAGES'):
        from importlib import metadata
        from types import SimpleNamespace
        packages = json.loads(os.environ['SYNFLOW_TEST_PACKAGES'])
        metadata.distributions = lambda: [SimpleNamespace(metadata={'Name': name}, version=version) for name, version in packages.items()]
    sys.argv = ['-', *args[1:]]
    exec(compile(script, '<setup metadata>', 'exec'))
elif args[:3] == ['-m', 'pip', 'install']:
    constraint = Path(args[args.index('-c') + 1])
    record['constraints'] = constraint.read_text()
    record['constraint_path'] = str(constraint)
    requirements = Path(args[args.index('-r') + 1])
    record['requirements'] = requirements.read_text()
    record['requirements_path'] = str(requirements)
    if os.environ.get('SYNFLOW_TEST_FAIL_INSTALL'):
        with open(os.environ['SYNFLOW_TEST_LOG'], 'a') as stream:
            stream.write(json.dumps(record) + '\\n')
        sys.exit(9)
with open(os.environ['SYNFLOW_TEST_LOG'], 'a') as stream:
    stream.write(json.dumps(record) + '\\n')
''')
        fake.chmod(0o755)
        return fake

    def test_install_into_selected_environment_and_recheck_on_rerun(self) -> None:
        """Each run lets pip inspect installed packages; no private venv or upgrade."""
        with tempfile.TemporaryDirectory(prefix='synflow setup ') as directory:
            root = Path(directory)
            fake = self.prepare(root)
            log = root / 'calls.jsonl'
            env = dict(os.environ, SYNFLOW_PYTHON=str(fake), SYNFLOW_TEST_LOG=str(log),
                       SYNFLOW_CACHE_DIR=str(root / 'cache'), HF_HOME=str(root / 'existing_hf'),
                       SYNFLOW_TEST_PACKAGES=json.dumps({'torch': '2.9.0+cu128', 'torchvision': '0.24.0+cu128', 'nvidia-cudnn-cu12': '9.10.0', 'pandas': '2.2.3'}))
            command = ['bash', str(root / 'scripts/requirement/setup_server.sh')]
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            records = [json.loads(line) for line in log.read_text().splitlines()]
            installs = [record for record in records if record['args'][:3] == ['-m', 'pip', 'install']]
            self.assertEqual(len(installs), 1)
            self.assertIn('torch==2.9.0+cu128', installs[0]['constraints'])
            self.assertIn('torchvision==0.24.0+cu128', installs[0]['constraints'])
            self.assertIn('nvidia-cudnn-cu12==9.10.0', installs[0]['constraints'])
            self.assertNotIn('pandas', installs[0]['constraints'])
            self.assertNotIn('--upgrade', installs[0]['args'])
            self.assertNotIn('--index-url', installs[0]['args'])
            self.assertIn('stanza>=1.10.1,<2', installs[0]['requirements'])
            self.assertIn('pandas', installs[0]['requirements'])
            self.assertFalse(Path(installs[0]['requirements_path']).exists())
            self.assertFalse(Path(installs[0]['constraint_path']).exists())
            self.assertFalse((root / '.venv').exists())
            self.assertTrue(all(record['args'][:2] != ['-m', 'venv'] for record in records))
            self.assertFalse((root / 'activate_synflow.sh').exists())
            self.assertFalse((root / 'cache').exists())
            self.assertTrue(all(record['args'][:2] != ['-m', 'pip'] or record['args'][2] == 'install' for record in records))
            self.assertFalse(any('download_models.py' in ' '.join(record['args']) or 'check_environment.py' in ' '.join(record['args']) for record in records))
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            records = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(sum(record['args'][:3] == ['-m', 'pip', 'install'] for record in records), 2)

    def test_default_uses_active_python(self) -> None:
        """PATH's python takes precedence over another system Python version."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = self.prepare(root)
            binary = root / 'bin'
            binary.mkdir()
            shutil.copyfile(fake, binary / 'python')
            (binary / 'python').chmod(0o755)
            log = root / 'calls.jsonl'
            env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'],
                       SYNFLOW_TEST_LOG=str(log), SYNFLOW_CACHE_DIR=str(root / 'cache'))
            env.pop('SYNFLOW_PYTHON', None)
            result = subprocess.run(['bash', str(root / 'scripts/requirement/setup_server.sh')],
                                    env=env, check=True, capture_output=True, text=True)
            self.assertIn('Installing into current environment:', result.stdout)
            self.assertTrue(log.exists())

    def test_failed_install_stops_before_config_and_model_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = self.prepare(root)
            log = root / 'calls.jsonl'
            env = dict(os.environ, SYNFLOW_PYTHON=str(fake), SYNFLOW_TEST_LOG=str(log),
                       SYNFLOW_TEST_FAIL_INSTALL='1', SYNFLOW_CACHE_DIR=str(root / 'cache'))
            result = subprocess.run(['bash', str(root / 'scripts/requirement/setup_server.sh')],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 9)
            self.assertFalse((root / 'activate_synflow.sh').exists())
            records = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertFalse(any('download_models.py' in ' '.join(record['args']) for record in records))
            install = next(record for record in records if 'constraint_path' in record)
            self.assertFalse(Path(install['constraint_path']).exists())


if __name__ == '__main__':
    unittest.main()
