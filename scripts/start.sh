#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .venv/bin/activate || ! -f frontend/dist/index.html ]]; then
  echo "Run bash scripts/setup.sh first."
  exit 1
fi
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OLLAMA_HOST=http://127.0.0.1:11434
python - <<'PY'
from backend.assets import REPOS,ready
from backend.models import installed
from backend.config import read_settings
if not all(ready(k) for k in REPOS):
    raise SystemExit('Download missing models with make models')
names=installed()
if names is None:
    print('Ollama is offline. Open the Ollama app, then refresh the status indicator.')
elif read_settings().model not in names:
    print('Selected model missing. Pick a local model in Settings.')
PY
echo "Open http://127.0.0.1:8000 after startup. Stop with Ctrl+C."
exec python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
