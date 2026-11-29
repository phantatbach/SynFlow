# Install SynFlow packages into the current environment

Activate the Python/Conda environment you want to use (for example Vast's `(main)`),
then run:

```bash
cd /path/to/SynFlow
bash scripts/requirement/setup_server.sh
```

The script only installs packages. It does not create or activate a virtualenv,
enforce Python 3.11, download models, run import/inference checks, start parsing,
create model caches, or write an activation script. No model-profile argument
(`all`, `frame`, etc.) is accepted.

It uses `python` from the active PATH, falling back to `python3`. An explicit
interpreter can be selected with:

```bash
SYNFLOW_PYTHON=/path/to/python bash scripts/requirement/setup_server.sh
```

Runtime requirements are embedded in the single installer
`scripts/requirement/setup_server.sh`. Unlike the historical notebook snapshot in
`requirements.txt`, compatible analysis-package versions already installed are
kept. Pip installs missing packages or adjusts packages outside the parser API
compatibility bounds. Third-party packages must still support your Python version;
removing a version check cannot make an incompatible package installable.

Installed torch, torchvision, torchaudio, triton and NVIDIA runtime packages are
constrained to their current versions. There is no forced PyTorch version, CUDA
wheel index or pip upgrade. A dependency conflict with the protected GPU stack
fails rather than silently replacing it. If PyTorch is absent, parser dependencies
may install it as needed. System packages, build tools and NVIDIA drivers are not
installed by this script.

Every invocation lets pip inspect the current environment; old `.venv` directories
and installation stamps are not used. Any old `activate_synflow.sh` is not updated
or sourced. Activate your selected environment yourself before running SynFlow.

## Script layout

`scripts/parsing/` contains exactly four entry points:

```text
create_parse_manifest.py
input_data_frame.py
input_data_hanlp.py
input_data_stanza.py
```

The same files are available in `case_studies/frame_emb/` and
`case_studies/srl_emb/`, with local paths and settings preserved. From a case-study
folder, create a new manifest and then parse its assignment:

```bash
python -u create_parse_manifest.py --manifest frame_manifest_v2.json
python -u input_data_frame.py --manifest frame_manifest_v2.json --server ampere \
  --GPU_CPU --gpu 0,1,2,3 --gpu-batch-size 16 \
  --cpu-workers 8 --cpu-threads-per-worker 6 --cpu-batch-size 16
```

Configure `SERVER_RATIOS` before creation; the sum must equal 1. Existing manifest
files are not overwritten. By default the new manifest is saved beside its
creator script. Omitting `--manifest` when parsing selects single-server mode.
Shared dispatch and model/check helpers live in `SynFlow/Data/`.
`scripts/requirement/` contains only `setup_server.sh`.

## Three configurable input runners

Use a dedicated runner for each parser:

```bash
python scripts/parsing/input_data_frame.py
python scripts/parsing/input_data_hanlp.py
python scripts/parsing/input_data_stanza.py
```

Each file has an editable `CONFIG` dictionary at the top. It holds input/output
paths, model settings, manifest/server, execution mode and per-device resources.
Any CLI option overrides its corresponding file setting. Parser type is fixed by
the filename, so no `--parser` is needed.

`CONFIG['manifest'] = None` means single-server folder scanning. A configured
manifest selects fixed server assignments; `CONFIG['server']` must be a valid
manifest label. You can also select multi-server operation entirely through CLI:

```bash
python scripts/parsing/input_data_frame.py \
  --manifest /path/frame_manifest.json --server vast \
  --input-root /workspace/input --output-root /workspace/output_frame \
  --GPU_CPU --gpu 0,1 --gpu-batch-size 32 \
  --cpu-workers 2 --cpu-threads-per-worker 4 --cpu-batch-size 4
```

To override a manifest configured in the file and run on a local folder:

```bash
python scripts/parsing/input_data_frame.py --no-manifest \
  --input-root /path/input --output-root /path/output --only_CPU
```

Without a manifest, the server label is ignored. Boolean file settings can be
overridden in both directions: `--overwrite` / `--no-overwrite`, `--dry-run` /
`--no-dry-run`, `--fallback-to-cpu` / `--no-fallback-to-cpu`, and (frame only)
`--small-fallback` / `--no-small-fallback`. `--dry-run` supports both folder and
manifest previews, without loading models.

For Stanza, configure `stanza_processors`, `stanza_package`, and optionally
`stanza_processor_models`. JSON overrides are accepted with `--stanza-package-json`
and `--stanza-processor-models`; `--no-stanza-processor-models` clears a mapping.
Use `--help` on each runner for its supported model and resource options. All three
use `SynFlow/Data/parse_cli.py` and the shared source scheduler; no scheduling logic is
copied into the configuration files. The `frame_emb` and `srl_emb` case studies
use the same four-file layout; the old `input_data.py` and
`input_data_multiserver.py` entry points have been replaced.

## Shared parsing pipeline

For multiple servers, create a manifest first. Set the server ratios yourself;
they must sum to 1. With `EXCLUDE_PARSED=True`, the manifest creator removes inputs
with completed output before assigning the remainder. Each server then reads
its frozen assignment and checks its local output again. Pending inputs are
verified against manifest sizes/SHA-256 before model loading. A server label not
in the manifest is rejected.

For a single server, omit `--manifest` and `--server`: the parser scans the input
folder and skips existing output directly. Each dedicated parser runner supports
both single-server and manifest operation.

Both paths use the same source scheduler for frame, HanLP and Stanza:

- `--only_GPU`: normally GPU workers, with CPU recovery enabled by default.
- `--only_CPU`: CPU workers only; no CUDA availability probe.
- `--GPU_CPU`: both worker types share the remaining work. Files are sorted by
  input bytes; GPU takes the largest end and CPU the smallest end. This is an
  estimate of cost, not a fixed partition or a measured-runtime guarantee.

Outputs are checked again immediately before dispatch, including files completed
while workers were loading models. Existing final files (including valid empty
frame outputs) are skipped; `.tmp` files are not treated as complete. Use separate
output roots per parser and do not use `--overwrite` for ordinary resume.

When GPU initialization fails, CPU workers become available for remaining work.
CUDA/runtime/OOM exceptions and unexpected GPU process deaths route the affected
file to CPU, using CPU batch/thread settings. Those retries are not handed back
to GPU. Data errors are logged and skipped without automatic device fallback.
CPU exceptions are logged/skipped; abrupt CPU process crashes get one retry.
Initialization retries are bounded. A GPU failure recovered successfully on CPU
is not counted as a final failed file. Detailed GPU/CPU recovery events remain
in JSONL error logs. A file can still fail on CPU if RAM, data or model setup is bad.

Use `--no-fallback-to-cpu` for strict GPU operation. With CPU recovery disabled,
GPU file exceptions are skipped and abrupt GPU crashes get one bounded retry.
All callers, including notebooks, accept the same `ExecutionConfig` settings;
`cpu_workers`, `cpu_threads_per_worker` and `cpu_batch_size` also configure recovery
workers in GPU-only mode. CPU fallback starts lazily if no CPU workers were
initially selected. Once worker recovery is exhausted, remaining files are reported
rather than looping forever. A runner returning does not guarantee zero failed files.

Single-server example (no manifest):

```bash
python -u -m SynFlow.Data.parse_cli --parser stanza \
  --input-root /path/to/input --output-root /path/to/stanza_output \
  --GPU_CPU --gpu 0 --gpu-batch-size 32 \
  --cpu-workers 2 --cpu-threads-per-worker 4 --cpu-batch-size 4
```

## Run a manifest job

Upload the manifest and its assigned input files separately, preserving relative
paths. On Vast, use your selected Python environment in the terminal or screen:

```bash
cd /workspace/SynFlow
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -u -m SynFlow.Data.parse_cli --parser frame \
  --manifest /workspace/manifest.json --server vast \
  --input-root /workspace/input --output-root /workspace/output_frame \
  --only_GPU --gpu 0 --gpu-batch-size 32
```

Use `--parser hanlp` for HanLP-only SRL or `--parser stanza` (alias `dependency`) for Stanza.
Device options include `--only_CPU` and `--GPU_CPU`, with independent CPU worker,
thread and batch limits. Use `--dry-run` with a manifest to validate the assignment
without loading models. Server labels must match the manifest exactly.

Model preparation and parser execution are separate, manual steps. The optional
`SynFlow/Data/download_models.py` helper is not called by the installer. Download output
before destroying a rented instance.

## Create the manifest before distributing input

Configure `scripts/parsing/create_parse_manifest.py`:

```python
PARSER_KIND = 'frame'  # 'frame', 'hanlp', or 'stanza'
SERVER_RATIOS = {'ampere': 0.4, 'vast': 0.3, 'watt': 0.2, 'volt': 0.1}
EXCLUDE_PARSED = True
```

Ratios must be positive and sum to 1; invalid totals fail instead of normalizing.
Set `PARSED_OUTPUT_ROOTS` for the chosen parser. Completed final outputs are
excluded before assignment when `EXCLUDE_PARSED=True`; `.tmp` files are not.
Completed output content is not revalidated. The default manifest JSON is saved
beside the creator script, and existing plans are never overwritten.

```bash
python scripts/parsing/create_parse_manifest.py
```

With a manifest, runners never repartition their assigned inputs. Without a
manifest, the same runners scan their local input folders.
The manifest uses relative paths, sizes and SHA-256, so root paths can differ on
Vast. You can upload input directories directly with SCP/SFTP. An optional upload
bundle can still be exported with `python -m SynFlow.Data.parse_manifest export`.

Stop old jobs before changing a manifest. Run each server label on only one
machine: file locks cannot coordinate isolated disks on different instances.
Keep model settings consistent across all servers processing the same job.

## Validation

```bash
bash -n scripts/requirement/setup_server.sh
python -m unittest discover -s SynFlow/unit_tests -p 'test_server_setup.py' -v
```

Tests run the shell script against a fake installer, checking active-interpreter
selection, protected GPU constraints, failure handling, and absence of model/parser
execution. No package installation in a live environment is performed by these tests.
