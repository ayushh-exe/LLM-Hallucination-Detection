#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for exe in python3.11 node npm; do
  command -v "$exe" >/dev/null || { echo "Missing $exe. Install Python 3.11 and Node 22 LTS first."; exit 1; }
done
node -e "if(parseInt(process.versions.node)<20) {console.error('Use Node 22 LTS');process.exit(1)}"
echo "1/4  Creating an isolated Python environment"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
echo "2/4  Installing backend dependencies"
python -m pip install -r requirements.txt
python -m pip check
echo "3/4  Building the web application"
(cd frontend && npm ci --no-audit --no-fund && npm run build)
echo "4/4  Downloading three pinned model checkpoints"
export HF_HUB_DOWNLOAD_TIMEOUT=180
python -m backend.assets
python -m pytest -q
echo "Ready. Start Ollama, then run bash scripts/start.sh"
