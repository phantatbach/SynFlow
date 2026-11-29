"""Configure file allocation once, then upload the manifest and assigned inputs.

Run: python scripts/parsing/create_parse_manifest.py
Optional bundle: python scripts/parsing/create_parse_manifest.py --manifest run_01.json \
    --export-server vast --archive /tmp/vast_input.tar.gz
The input_data_frame/hanlp/stanza runners read this manifest without repartitioning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Locate the repository whether this script lives at its root or in a case study.
for candidate in Path(__file__).resolve().parents:
    if (candidate / 'SynFlow' / 'Data' / 'parse_manifest.py').is_file():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from SynFlow.Data.parse_manifest import create_manifest, export_server, write_manifest

INPUT_ROOT = Path('/path/to/input')
PARSER_KIND = 'frame'  # 'frame', 'hanlp' or 'stanza'; selects completed outputs to exclude.
MANIFEST_DIRECTORY = Path(__file__).resolve().parent

# Edit these positive ratios before creating a NEW manifest. The sum MUST equal 1.
# Invalid totals raise an error; ratios are never normalized automatically.
SERVER_RATIOS = {'ampere': 0.2, 'vast': 0.4, 'watt': 0.2, 'volt': 0.2}

# Exclude completed output files BEFORE assigning work. A .tmp file is not complete.
EXCLUDE_PARSED = True
PARSED_OUTPUT_ROOTS = {
    'frame': Path('/path/to/output_frame'),
    'hanlp': Path('/path/to/output_hanlp'),
    'stanza': Path('/path/to/output_stanza'),
}


def main() -> None:
    """Create the configured assignment and optionally package one server's data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=INPUT_ROOT)
    parser.add_argument('--parser', choices=PARSED_OUTPUT_ROOTS, default=PARSER_KIND)
    parser.add_argument('--manifest', type=Path, help='New JSON file; default: <parser>_manifest.json beside this script.')
    parser.add_argument('--exclude-parsed', action=argparse.BooleanOptionalAction, default=EXCLUDE_PARSED)
    parser.add_argument('--exclude-output-root', type=Path, help='Override the selected parser output root.')
    parser.add_argument('--export-server', help='Optional server label to package for upload.')
    parser.add_argument('--archive', type=Path, help='New .tar.gz bundle with manifest.json and input/.')
    args = parser.parse_args()
    args.manifest = args.manifest or MANIFEST_DIRECTORY / f'{args.parser}_manifest.json'
    if not args.exclude_parsed and args.exclude_output_root is not None:
        parser.error('--exclude-output-root cannot be combined with --no-exclude-parsed')
    excluded_root = ((args.exclude_output_root or PARSED_OUTPUT_ROOTS[args.parser])
                     if args.exclude_parsed else None)
    if bool(args.export_server) != bool(args.archive):
        parser.error('--export-server and --archive must be supplied together')
    if args.export_server and args.export_server not in SERVER_RATIOS:
        parser.error('--export-server must be a key in SERVER_RATIOS')
    if args.archive and args.archive.exists():
        parser.error('Archive already exists; choose a new filename')
    if args.manifest.resolve().is_relative_to(args.input_root.resolve()):
        parser.error('Save the manifest outside the input tree')
    if args.manifest.exists():
        parser.error('Manifest already exists; choose a new filename for a new plan')
    print(f'Parser: {args.parser}; exclude completed outputs: {excluded_root}', flush=True)
    print('Reading pending inputs and computing SHA-256 fingerprints...', flush=True)
    try:
        manifest = create_manifest(args.input_root, SERVER_RATIOS,
                                   exclude_output_root=excluded_root)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    write_manifest(manifest, args.manifest)
    for server, weight in manifest.server_ratios.items():
        entries = [entry for entry in manifest.entries if entry.server == server]
        print(f'{server}: ratio={weight}, share={100 * weight:.2f}%, '
              f'{len(entries)} files, {sum(entry.size_bytes for entry in entries) / 1024**2:.2f} MiB')
    print(f'Manifest: {args.manifest}', flush=True)
    if args.archive:
        export_server(args.manifest, args.export_server, args.input_root, args.archive)
        print(f'Upload bundle: {args.archive}', flush=True)


if __name__ == '__main__':
    main()
