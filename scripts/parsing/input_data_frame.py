"""Configure frame parsing for one server or a frozen manifest assignment."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from SynFlow.Data.parse_cli import main as run_parser

# Run: python scripts/parsing/input_data_frame.py
# Multi-server: add --manifest /path/plan.json --server vast.
# Every CLI option overrides CONFIG. --no-manifest forces folder parsing.
# Three modes: --only_GPU, --only_CPU, --GPU_CPU. See --help for all overrides.
CONFIG = {
    'input_root': Path('/path/to/input'),
    'output_root': Path('/path/to/output'),
    'manifest': None,  # None = single server; or Path('/path/manifest.json').
    'server': None,    # Must match a manifest label; ignored without a manifest.
    'overwrite': False,
    'dry_run': False,

    'execution_mode': 'only_GPU',  # only_GPU, only_CPU, GPU_CPU.
    'fallback_to_cpu': True,
    'gpu': '0',
    'gpu_workers_per_device': 1,
    'gpu_batch_size': 32,
    'cpu_workers': 1,
    'cpu_threads_per_worker': 8,
    'cpu_batch_size': 4,

    'frame_model': 'base',
    'small_frame_model': 'small',
    'small_fallback': True,
    'language': 'en',
    'stanza_package': {'tokenize': 'ewt', 'pos': 'ewt', 'lemma': 'ewt'},
    'stanza_processors': 'tokenize,pos,lemma',
}


def main() -> None:
    """Apply file configuration, then CLI overrides, using the common parser."""
    run_parser(CONFIG, parser_kind='frame')


if __name__ == '__main__':
    main()
