"""Run external QA data in a temporary, independent corpus. No data is fetched."""

import argparse, json, tempfile
from pathlib import Path
from backend.config import read_settings
from backend.evaluation import evaluate
from backend.models import LocalModels
from backend.pipeline import PipelineRunner
from backend.store import Store


def normalize(row):
    # HotpotQA's original array representation includes title/sentence pairs.
    if "supporting_facts" in row and "context" in row:
        gold = {title for title, index in row["supporting_facts"]}
        sources = [title + ".txt" for title in gold]
        passages = {
            title + ".txt": " ".join(sentences) for title, sentences in row["context"]
        }
        return dict(
            question=row["question"],
            answers=[row["answer"]],
            group="HotpotQA",
            sources=sources,
            split="test",
        ), passages
    question = {
        key: row[key] for key in ("question", "answers", "sources", "group", "split")
    }
    if "gold_text" in row:
        question["gold_text"] = row["gold_text"]
    for key in ("answers", "sources"):
        if not isinstance(question[key], list) or not question[key]:
            raise ValueError(f"Expected a non-empty {key} list")
    return question, row.get("passages", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument(
        "--split", choices=["validation", "test", "all"], default="test"
    )
    parser.add_argument("--out", type=Path, default=Path("data/external-run.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Output exists. Select another --out path.")
    items, passages = [], {}
    with args.dataset.open(encoding="utf-8") as f:
        entries = (
            (json.loads(line) for line in f if line.strip())
            if args.dataset.suffix == ".jsonl"
            else json.load(f)
        )
        for row in entries:
            item, docs = normalize(row)
            if args.split != "all" and args.split != item["split"]:
                continue
            for name, body in docs.items():
                if name in passages and body != passages[name]:
                    raise ValueError(f"Different texts with the same name: {name}")
                passages[name] = body
            items.append(item)
            if len(items) >= args.limit:
                break
    if not items:
        raise SystemExit("No matching records")
    with tempfile.TemporaryDirectory() as folder:
        cfg = read_settings()
        models = LocalModels()
        store = Store(Path(folder))
        if args.corpus:
            for p in sorted(args.corpus.iterdir()):
                if p.is_file() and p.suffix.lower() in [".txt", ".pdf", ".docx"]:
                    store.put(p.name, p.read_bytes(), cfg, models)
        for name, body in passages.items():
            store.put(name, body.encode(), cfg, models)
        out = evaluate(
            PipelineRunner(store, models, cfg),
            items,
            args.split,
            lambda x: print(x, flush=True),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
