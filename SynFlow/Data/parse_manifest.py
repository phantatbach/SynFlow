"""Create frozen, portable file assignments and export per-server input bundles.

Manifests contain only relative paths, server labels, sizes and SHA-256 hashes.
Reading a manifest never redistributes files or scans unrelated local inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import TypeVar

T = TypeVar('T')
PATTERNS = ('*.txt', '*.conll', '*.conllu', '*.json')


@dataclass(frozen=True)
class ManifestEntry:
    """One input's immutable assignment and content fingerprint."""

    relative_path: str
    server: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ParseManifest:
    """A complete assignment plan independent of machine-specific root paths."""

    server_ratios: dict[str, float]
    entries: tuple[ManifestEntry, ...]


def validate_server(server: str) -> None:
    """Reject empty labels and characters unsafe for per-server lock filenames."""
    if not isinstance(server, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', server):
        raise ValueError(f'Invalid server label: {server!r}')


def _validate_ratios(weights: Mapping[str, float]) -> None:
    if not weights:
        raise ValueError('At least one server is required')
    for server, weight in weights.items():
        validate_server(server)
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f'Server ratio must be a positive finite number: {server}={weight}')
    total = sum(weights.values())
    if not math.isfinite(total) or not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f'Server ratios must sum to 1; got {total:.12g}')


def _validate_relative_path(value: str) -> None:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or len(path.parts) < 2
            or '..' in path.parts or '\\' in value or '\x00' in value
            or path.as_posix() != value):
        raise ValueError(f'Expected a canonical relative path inside a subfolder: {value!r}')


def _inside_root(root: Path, relative_path: str) -> Path:
    path = root / relative_path
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Path escapes its root through a symlink: {path}')
    return path


def file_sha256(path: Path) -> str:
    """Hash a file incrementally without loading it into RAM."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def create_manifest(
    input_root: Path,
    server_ratios: Mapping[str, float],
    *,
    exclude_output_root: Path | None = None,
    patterns: tuple[str, ...] = PATTERNS,
) -> ParseManifest:
    """Assign largest inputs first, balancing bytes relative to server weights.

    Existing outputs are excluded only when explicitly requested. Freeze inputs
    while creating and executing a manifest. Assignment is deterministic for the
    same input paths, contents and weights, regardless of CLI server ordering.
    """
    _validate_ratios(server_ratios)
    input_root = input_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    exclude = exclude_output_root.resolve() if exclude_output_root is not None else None
    if exclude is not None and (exclude == input_root or exclude.is_relative_to(input_root)):
        raise ValueError('Excluded output root must be outside the input tree')
    inputs: dict[str, Path] = {}
    for pattern in patterns:
        for path in input_root.rglob(pattern):
            relative = path.relative_to(input_root).as_posix()
            if not path.is_file() or len(PurePosixPath(relative).parts) < 2:
                continue
            _validate_relative_path(relative)
            _inside_root(input_root, relative)
            if exclude is None or not _inside_root(exclude, relative).is_file():
                inputs[relative] = path
    ordered = sorted(
        [(path.stat().st_size, relative, path) for relative, path in inputs.items()],
        key=lambda item: (-item[0], item[1]),
    )
    servers = sorted(server_ratios)
    sizes, counts = [0] * len(servers), [0] * len(servers)
    entries: list[ManifestEntry] = []
    for size, relative, path in ordered:
        index = min(range(len(servers)), key=lambda i: (
            sizes[i] / server_ratios[servers[i]],
            counts[i] / server_ratios[servers[i]], i,
        ))
        checksum = file_sha256(path)
        if path.stat().st_size != size:
            raise ValueError(f'Input changed while creating manifest: {path}')
        entries.append(ManifestEntry(relative, servers[index], size, checksum))
        sizes[index] += size
        counts[index] += 1
    return ParseManifest(dict(sorted(server_ratios.items())), tuple(entries))


def write_manifest(manifest: ParseManifest, path: Path) -> None:
    """Publish a new manifest atomically; never replace an existing plan."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'format_version': 1, 'server_ratios': manifest.server_ratios,
               'entries': [asdict(entry) for entry in manifest.entries]}
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_manifest(path: Path) -> ParseManifest:
    """Read and validate a plan, rejecting duplicate paths and invalid ownership."""
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or type(raw.get('format_version')) is not int or raw['format_version'] != 1:
        raise ValueError('Unsupported manifest format_version; expected 1')
    weights = raw.get('server_ratios')
    if not isinstance(weights, dict):
        raise ValueError('Missing server_ratios')
    _validate_ratios(weights)
    if not isinstance(raw.get('entries'), list):
        raise ValueError('Missing manifest entries')
    entries: list[ManifestEntry] = []
    seen: set[str] = set()
    for record in raw['entries']:
        if not isinstance(record, dict) or set(record) != {'relative_path', 'server', 'size_bytes', 'sha256'}:
            raise ValueError('Invalid manifest entry fields')
        entry = ManifestEntry(**record)
        if not isinstance(entry.relative_path, str):
            raise ValueError('relative_path must be a string')
        _validate_relative_path(entry.relative_path)
        if not isinstance(entry.server, str) or entry.server not in weights:
            raise ValueError(f'Unknown entry server: {entry.server!r}')
        if type(entry.size_bytes) is not int or entry.size_bytes < 0:
            raise ValueError('size_bytes must be a nonnegative integer')
        if not isinstance(entry.sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', entry.sha256):
            raise ValueError('Invalid SHA-256 fingerprint')
        if entry.relative_path in seen:
            raise ValueError(f'Duplicate manifest input: {entry.relative_path}')
        seen.add(entry.relative_path)
        entries.append(entry)
    return ParseManifest(weights, tuple(entries))


def validate_manifest_server(manifest: ParseManifest, server: str) -> None:
    """Reject unknown labels before checking data paths or starting workers."""
    if server not in manifest.server_ratios:
        allowed = ', '.join(sorted(manifest.server_ratios))
        raise ValueError(f"Server {server!r} is not present in the manifest. Valid servers: {allowed}")


def tasks_for_server(
    manifest: ParseManifest,
    server: str,
    input_root: Path,
    output_root: Path,
    task_type: Callable[[Path, Path], T],
    *,
    overwrite: bool = False,
) -> list[T]:
    """Resolve only this server's files and verify pending inputs before loading models.

    Completed outputs retain existing skip behavior. Their inputs need not be
    uploaded again. All pending inputs must match both size and SHA-256.
    """
    validate_manifest_server(manifest, server)
    input_root, output_root = input_root.resolve(), output_root.resolve()
    if output_root == input_root or output_root.is_relative_to(input_root):
        raise ValueError('Output must be separate from and outside the input tree')
    tasks: list[T] = []
    for entry in manifest.entries:
        if entry.server != server:
            continue
        source = _inside_root(input_root, entry.relative_path)
        output = _inside_root(output_root, entry.relative_path)
        if output.exists() and not output.is_file():
            raise ValueError(f'Expected an output file, found a directory: {output}')
        if overwrite or not output.exists():
            if not source.is_file():
                raise FileNotFoundError(f'Missing assigned input for {server}: {source}')
            if source.stat().st_size != entry.size_bytes or file_sha256(source) != entry.sha256:
                raise ValueError(f'Input differs from manifest: {source}')
        tasks.append(task_type(source, output))
    return tasks


def export_server(manifest_path: Path, server: str, input_root: Path, archive_path: Path) -> None:
    """Bundle the frozen manifest and this server's inputs, retaining relative paths."""
    manifest = load_manifest(manifest_path)
    input_root = input_root.resolve()
    # Validation uses an outside, nonexistent output root so every input is checked.
    with tempfile.TemporaryDirectory() as directory:
        tasks = tasks_for_server(manifest, server, input_root, Path(directory),
                                 lambda source, output: source)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with archive_path.open('xb') as stream:
            with tarfile.open(fileobj=stream, mode='w:gz', dereference=True) as archive:
                archive.add(manifest_path, arcname='manifest.json')
                for source in tasks:
                    archive.add(source, arcname='input/' + source.relative_to(input_root).as_posix(),
                                recursive=False)
    except FileExistsError:
        raise
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise


def main() -> None:
    """Create assignments before parsing, or export one server's upload bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create', help='Create a new frozen manifest.')
    create.add_argument('--input-root', type=Path, required=True)
    create.add_argument('--manifest', type=Path, required=True)
    create.add_argument('--servers', nargs='+', required=True, metavar='NAME=RATIO',
                        help='Positive ratios summing to 1, e.g. ampere=.5 vast=.5.')
    create.add_argument('--exclude-output-root', type=Path)
    export = commands.add_parser('export', help='Package assigned inputs and manifest for upload.')
    export.add_argument('--input-root', type=Path, required=True)
    export.add_argument('--manifest', type=Path, required=True)
    export.add_argument('--server', required=True)
    export.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'export':
        export_server(args.manifest, args.server, args.input_root, args.archive)
        print(f'Created upload bundle: {args.archive}', flush=True)
        return
    if args.manifest.resolve().is_relative_to(args.input_root.resolve()):
        parser.error('Save the manifest outside the input tree')
    if args.manifest.exists():
        parser.error('Manifest already exists; choose a new filename to preserve the old plan')
    weights: dict[str, float] = {}
    for item in args.servers:
        try:
            name, number = item.rsplit('=', 1)
            if name in weights:
                raise ValueError('Duplicate server')
            weights[name] = float(number)
        except ValueError:
            parser.error(f'Expected a unique NAME=NUMBER ratio: {item!r}')
    manifest = create_manifest(args.input_root, weights, exclude_output_root=args.exclude_output_root)
    write_manifest(manifest, args.manifest)
    for server in manifest.server_ratios:
        assigned = [entry for entry in manifest.entries if entry.server == server]
        print(f'{server}: {len(assigned)} files, {sum(e.size_bytes for e in assigned) / 1024**2:.2f} MiB')
    print(f'Manifest: {args.manifest}', flush=True)


if __name__ == '__main__':
    main()
