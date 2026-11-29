#!/usr/bin/env bash
# Install SynFlow into the currently selected Python environment.
set -euo pipefail

if [[ "$#" -ne 0 ]]; then
    echo "Usage: bash scripts/requirement/setup_server.sh (package installation only; no model argument)" >&2
    exit 2
fi

if [[ -n "${SYNFLOW_PYTHON:-}" ]]; then
    PYTHON_BIN="$SYNFLOW_PYTHON"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
else
    PYTHON_BIN=python3
fi

# Protect the existing accelerator stack. Incompatible requirements fail instead
# of silently replacing a server's working PyTorch/CUDA installation.
CONSTRAINTS="$(mktemp)"
REQUIREMENTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS" "$REQUIREMENTS"' EXIT
"$PYTHON_BIN" - "$CONSTRAINTS" <<'PY'
import sys
from importlib import metadata
from pathlib import Path

print(f'Installing into current environment: {sys.executable}', flush=True)
print(f'Python: {sys.version.split()[0]}', flush=True)
protected = []
for package in metadata.distributions():
    name = (package.metadata.get('Name') or '').lower().replace('_', '-')
    if name in {'torch', 'torchvision', 'torchaudio', 'triton'} or name.startswith('nvidia-'):
        protected.append(f'{name}=={package.version}')
Path(sys.argv[1]).write_text('\n'.join(sorted(set(protected))) + '\n', encoding='utf-8')
for requirement in sorted(set(protected)):
    print(f'Preserving installed accelerator package: {requirement}', flush=True)
PY

# No --upgrade: pip retains installed packages satisfying these requirements.
cat > "$REQUIREMENTS" <<'REQUIREMENTS'
transformers>=4.48,<4.55
frame-semantic-transformer>=0.10,<0.11
hanlp>=2.1.3,<2.2
stanza>=1.10.1,<2
sentencepiece>=0.1.99
einops>=0.8
dash
gensim
igraph
ipykernel
ipython
jupyterlab
leidenalg
matplotlib
numpy
pandas
plotly
scikit-learn
scipy
seaborn
statsmodels
tqdm
umap-learn
REQUIREMENTS
"$PYTHON_BIN" -m pip install -c "$CONSTRAINTS" -r "$REQUIREMENTS"
echo 'SynFlow packages installed in the current environment. No models or parsers were run.'
