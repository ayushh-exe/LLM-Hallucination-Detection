"""Re-score the supplied demo claims without generating new answers."""

import tempfile, json
from pathlib import Path
from statistics import mean
from backend.config import Settings
from backend.assets import ROOT
from backend.models import LocalModels
from backend.pipeline import PipelineRunner
from backend.store import Store
from backend.verify import verify


def main():
    sample = json.loads((ROOT / "experiments/local-run.json").read_text())
    cfg = Settings(**sample["settings"])
    with tempfile.TemporaryDirectory() as folder:
        models = LocalModels()
        index = Store(Path(folder))
        for path in sorted((ROOT / "demo").glob("*.txt")):
            index.put(path.name, path.read_bytes(), cfg, models)
        runner = PipelineRunner(index, models, cfg)
        scores = []
        for row in sample["rows"]:
            if row["mode"] != "verified" or not row["verdicts"]:
                continue
            claims = [{"text": t} for t, _ in row["verdicts"]]
            evidence, accepted = runner.retrieve(row["question"], "verified")
            if not accepted:
                raise ValueError(
                    "The replay corpus did not pass the same retrieval gate"
                )
            pair = [
                verify(
                    models,
                    cfg.model_copy(update={"filter_negative": flag}),
                    claims,
                    evidence,
                )["groundedness"]
                for flag in (False, True)
            ]
            print(row["question"], *pair, flush=True)
            scores.append(pair)
        print(
            "Mean groundedness, report and filtered:",
            *[mean(xs) for xs in zip(*scores)],
        )


if __name__ == "__main__":
    main()
