import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS = Path(os.getenv("MODEL_DIR", ROOT / "models"))
REPOS = {
    "embed": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "rank": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "nli": (
        "cross-encoder/nli-deberta-v3-base",
        "6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
    ),
}


def ready(name):
    files = [
        "model.safetensors",
        "tokenizer.json",
        "config.json",
        "tokenizer_config.json",
    ]
    if name == "embed":
        files.extend(["modules.json", "1_Pooling/config.json"])
    return all((MODELS / name / f).is_file() for f in files)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    from huggingface_hub import snapshot_download

    for key, (repo, revision) in REPOS.items():
        print("Preparing", repo, flush=True)
        snapshot_download(
            repo,
            revision=revision,
            local_dir=MODELS / key,
            allow_patterns=["*.json", "vocab.txt", "spm.model", "model.safetensors"],
            max_workers=3,
        )
        if not ready(key):
            raise SystemExit(
                f"Incomplete download for {repo}. Retry python -m backend.assets"
            )
