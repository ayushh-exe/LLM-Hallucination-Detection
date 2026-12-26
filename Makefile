.PHONY: setup start models test smoke build dev-api dev-web
setup:
	bash scripts/setup.sh
start:
	bash scripts/start.sh
models:
	HF_HUB_DOWNLOAD_TIMEOUT=180 .venv/bin/python -m backend.assets
test:
	.venv/bin/python -m pytest -q
smoke:
	HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.smoke
build:
	cd frontend && npm run build
dev-api:
	HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn backend.main:app --reload --reload-dir backend --host 127.0.0.1
dev-web:
	cd frontend && npm run dev
