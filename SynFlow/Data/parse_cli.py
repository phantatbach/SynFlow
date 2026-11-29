#!/usr/bin/env python
"""Parse a corpus with portable paths and the shared SynFlow CPU/GPU settings."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from SynFlow.Data.parse_execution import add_execution_arguments, execution_from_args
from SynFlow.Data.parse_manifest import load_manifest, tasks_for_server, validate_manifest_server


def _processor_models(raw: str) -> dict[str, str]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not isinstance(value, dict) or not value or not all(
        isinstance(key, str) and isinstance(model, str) for key, model in value.items()
    ):
        raise argparse.ArgumentTypeError('Expected a nonempty JSON object mapping processor names to models')
    return value


def parse_args(
    defaults: Mapping[str, Any] | None = None, *, parser_kind: str | None = None,
) -> argparse.Namespace:
    """Read options with CLI taking precedence over a dedicated runner's defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    if parser_kind is None:
        parser.add_argument('--parser', choices=['frame', 'hanlp', 'stanza', 'dependency'], required=True)
    else:
        if parser_kind not in {'frame', 'hanlp', 'stanza', 'dependency'}:
            raise ValueError(f'Unknown parser kind: {parser_kind}')
        parser.set_defaults(parser=parser_kind)
    parser.add_argument('--input-root', type=Path, default=Path('/workspace/input'))
    parser.add_argument('--output-root', type=Path, default=Path('/workspace/output'))
    manifest = parser.add_mutually_exclusive_group()
    manifest.add_argument('--manifest', type=Path, help='Use fixed assignments; requires --server.')
    manifest.add_argument('--no-manifest', dest='manifest', action='store_const', const=None,
                          help='Force single-server folder parsing, overriding the file configuration.')
    parser.add_argument('--server', help='Manifest server label; ignored without a manifest.')
    parser.add_argument('--dry-run', action=argparse.BooleanOptionalAction, default=False, help='Validate/select files without loading models.')
    parser.add_argument('--gpu', default='0', help='CUDA IDs visible on this server.')
    if parser_kind in {None, 'frame'}:
        parser.add_argument('--frame-model', default='base')
        parser.add_argument('--small-frame-model', default='small')
        parser.add_argument('--small-fallback', action=argparse.BooleanOptionalAction, default=True)
    if parser_kind in {None, 'hanlp'}:
        parser.add_argument('--hanlp-model', default='EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE',
                            help='HanLP pretrained.mtl constant name, model path or URL.')
    if parser_kind != 'hanlp':
        parser.add_argument('--language', default='en')
        package = parser.add_mutually_exclusive_group()
        package.add_argument('--stanza-package', default='ewt')
        package.add_argument('--stanza-package-json', type=_processor_models, default=None)
        parser.add_argument('--stanza-processors', default=None)
        models = parser.add_mutually_exclusive_group()
        models.add_argument('--stanza-processor-models', type=_processor_models, default=None)
        models.add_argument('--no-stanza-processor-models', dest='stanza_processor_models',
                            action='store_const', const=None)
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False)
    add_execution_arguments(parser)
    parser.add_argument("--frame-batch-size", "--hanlp-batch-size", dest="gpu_batch_size",
                        type=int, default=argparse.SUPPRESS, help="Alias for --gpu-batch-size.")
    if defaults:
        parser.set_defaults(**dict(defaults))
    args = parser.parse_args()
    if args.parser == 'stanza':
        args.parser = 'dependency'
    if args.gpu_workers_per_device is not None and args.gpu_workers_per_device < 1:
        parser.error('gpu_workers_per_device must be at least 1')
    try:
        execution_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    args.input_root, args.output_root = Path(args.input_root), Path(args.output_root)
    args.manifest = Path(args.manifest) if args.manifest else None
    if args.manifest and not args.server:
        parser.error('--server is required when a manifest is configured')
    if not args.manifest:
        args.server = None
    if args.parser != 'hanlp':
        if args.stanza_package_json is not None:
            args.stanza_package = args.stanza_package_json
        if not args.stanza_processors:
            args.stanza_processors = ('tokenize,pos,lemma' if args.parser == 'frame'
                                      else 'tokenize,mwt,pos,lemma,depparse')
        if args.parser == 'dependency' and isinstance(args.stanza_package, dict):
            if args.stanza_processor_models is None:
                args.stanza_processor_models = args.stanza_package
            args.stanza_package = None
    return args


def preview_folder(args: argparse.Namespace) -> None:
    """Show single-server file selection without model loading or CUDA probing."""
    from SynFlow.Data import frame_stanza, hanlp_srl, stanza_parse

    module = {'frame': frame_stanza, 'hanlp': hanlp_srl, 'dependency': stanza_parse}[args.parser]
    tasks = module.discover_tasks(args.input_root.resolve(), args.output_root.resolve())
    if not tasks:
        raise FileNotFoundError(f'No input files in subfolders under {args.input_root}')
    pending = [task for task in tasks if args.overwrite or not task.output_path.exists()]
    print(f'Single server: files={len(tasks)}; pending={len(pending)}; '
          f'skipped={len(tasks) - len(pending)}; execution={execution_from_args(args)}', flush=True)


def run_manifest(args: argparse.Namespace) -> None:
    """Run only assigned files from a verified frozen manifest."""
    from SynFlow.Data import frame_stanza, hanlp_srl, stanza_parse

    module = {'frame': frame_stanza, 'hanlp': hanlp_srl, 'dependency': stanza_parse}[args.parser]
    manifest = load_manifest(args.manifest)
    validate_manifest_server(manifest, args.server)
    assigned = tasks_for_server(manifest, args.server, args.input_root, args.output_root,
                                module.ParseTask, overwrite=args.overwrite)
    pending = [task for task in assigned if args.overwrite or not task.output_path.exists()]
    print(f'Server: {args.server}; assigned: {len(assigned)}; pending: {len(pending)}', flush=True)
    if args.dry_run or not pending:
        return
    gpu_ids = [] if args.execution_mode == 'only_CPU' else module.parse_gpu_ids(args.gpu)
    options = dict(
        tasks=pending,
        worker_gpu_ids=[gpu for gpu in gpu_ids for _ in range(args.gpu_workers_per_device or 1)],
        overwrite=args.overwrite, execution=execution_from_args(args),
    )
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    label = {'frame': 'frame', 'hanlp': 'srl', 'dependency': 'dependency'}[args.parser]
    with (output_root / f'.{label}_parser_{args.server}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'A {args.server} runner already holds the output lock') from error
        if args.parser == 'frame':
            module.run_tasks(
                **options, frame_batch_size=args.gpu_batch_size or 32,
                frame_model_name=args.frame_model, small_frame_model_name=args.small_frame_model,
                use_small_fallback=args.small_fallback, language=args.language,
                stanza_package=args.stanza_package, stanza_processors=args.stanza_processors,
            )
        elif args.parser == 'hanlp':
            import hanlp

            model = getattr(hanlp.pretrained.mtl, str(args.hanlp_model), str(args.hanlp_model))
            module.run_tasks(**options, hanlp_batch_size=args.gpu_batch_size or 32, hanlp_model_name=model)
        else:
            module.run_tasks(
                **options, batch_size=args.gpu_batch_size or 128,
                language=args.language, model=args.stanza_package,
                processors=args.stanza_processors, processor_models=args.stanza_processor_models,
            )


def main(defaults: Mapping[str, Any] | None = None, *, parser_kind: str | None = None) -> None:
    """Run one parser using the same device API as the notebooks."""
    args = parse_args(defaults, parser_kind=parser_kind)
    input_root, output_root = args.input_root.resolve(), args.output_root.resolve()
    if output_root == input_root or input_root in output_root.parents:
        raise ValueError('Output must be separate from and outside the input tree')
    if args.manifest:
        run_manifest(args)
        return
    if args.dry_run:
        preview_folder(args)
        return
    common = dict(
        input_root=input_root, output_root=output_root, gpu=args.gpu,
        workers_per_gpu=args.gpu_workers_per_device or 1,
        overwrite=args.overwrite, execution=execution_from_args(args),
    )
    if args.parser == 'frame':
        from SynFlow.Data import frame_stanza_parse_folder

        frame_stanza_parse_folder(
            **common, frame_model_name=args.frame_model,
            small_frame_model_name=args.small_frame_model,
            use_small_fallback=args.small_fallback,
            language=args.language, stanza_package=args.stanza_package,
            stanza_processors=args.stanza_processors,
        )
    elif args.parser == 'hanlp':
        import hanlp
        from SynFlow.Data import hanlp_srl_parse_folder

        model = getattr(hanlp.pretrained.mtl, str(args.hanlp_model), str(args.hanlp_model))
        hanlp_srl_parse_folder(**common, hanlp_model_name=model)
    else:
        from SynFlow.Data import stanza_parse_folder

        stanza_parse_folder(
            **common, language=args.language, model=args.stanza_package,
            processors=args.stanza_processors, processor_models=args.stanza_processor_models,
        )


if __name__ == '__main__':
    main()
