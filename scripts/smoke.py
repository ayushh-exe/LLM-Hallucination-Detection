"""Exercise real inference on the demo files in a disposable index."""

import tempfile
from pathlib import Path
from backend.assets import ROOT
from backend.config import read_settings
from backend.models import LocalModels, installed
from backend.pipeline import PipelineRunner
from backend.store import Store


def main():
    cfg = read_settings(True)
    if cfg.model not in (installed() or []):
        raise SystemExit("Start Ollama with llama3.2:1b installed")
    with tempfile.TemporaryDirectory() as path:
        m = LocalModels()
        s = Store(Path(path))
        for f in sorted((ROOT / "demo").glob("*.txt")):
            s.put(f.name, f.read_bytes(), cfg, m)
        r = PipelineRunner(s, m, cfg)
        q = "What does RAG combine?"
        result = r.run(q, emit=lambda e: print(e["label"], flush=True))
        print(result["answer"])
        if result["claim_extraction_status"] != "success":
            raise SystemExit("No scored claims. Inspect the returned answer and retry.")
        for c in result["claims"]:
            print(c["text"], c["verdict"], c["rule"])
        print("Out-of-scope gate:", r.run("What is the capital of Mars?")["abstained"])
        print("Model path complete. Inspect evidence manually for correctness.")


if __name__ == "__main__":
    main()
