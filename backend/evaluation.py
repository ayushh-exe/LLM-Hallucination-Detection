from collections import Counter
from statistics import mean
from itertools import product
import json, re, string
from .assets import ROOT
from .config import MODES
from .verify import decision, verify


def tokens(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def match(pred, gold):
    a, b = tokens(pred), tokens(gold)
    overlap = sum((Counter(a) & Counter(b)).values())
    return int(a == b), 2 * overlap / (len(a) + len(b)) if a and b else float(a == b)


def metrics(row, result):
    def hit(p):
        return p["name"] in row["sources"] and (
            not row.get("gold_text")
            or any(s.lower() in p["text"].lower() for s in row["gold_text"])
        )

    rank = next((p["rank"] for p in result["evidence"] if hit(p)), None)
    answers = [match(result["answer"], a) for a in row["answers"]]
    refs = result["citations"]
    return dict(
        recall=int(bool(rank)),
        mrr=1 / rank if rank else 0,
        em=max(x[0] for x in answers),
        f1=max(x[1] for x in answers),
        citation_precision=mean(int(hit(p)) for p in refs) if refs else None,
        groundedness=result["groundedness"],
        hallucination=result["hallucination"],
        latency_ms=result["latency_ms"],
        total_ms=result["total_ms"],
        abstention=int(result["abstained"]),
        failed=int(result["claim_extraction_status"] == "failed"),
    )


def summarize(rows):
    summary = {}
    for mode in MODES:
        values = [r["metrics"] for r in rows if r["mode"] == mode]
        if not values:
            continue
        summary[mode] = dict(
            n=len(values), scored=sum(x["groundedness"] is not None for x in values)
        )
        for k in values[0]:
            valid = [x[k] for x in values if x[k] is not None]
            summary[mode][k] = mean(valid) if valid else None
    return summary


def questions():
    return json.loads((ROOT / "benchmarks/demo.json").read_text())


def evaluate(runner, dataset, split, emit=lambda x: None, group="All"):
    items = [
        r
        for r in dataset
        if (split == "all" or r["split"] == split)
        and (group == "All" or group == r["group"])
    ]
    if not items:
        raise ValueError("No questions for that split and group.")
    names = {d["name"] for d in runner.store.docs.values()}
    if any(not names.intersection(q["sources"]) for q in items):
        raise ValueError("Missing benchmark sources. Load the demo documents first.")
    rows = []
    for row in items:
        for mode in MODES:
            emit(
                dict(
                    done=len(rows),
                    total=len(items) * 4,
                    mode=mode,
                    question=row["question"],
                )
            )
            result = runner.run(row["question"], mode, audit=True)
            rows.append(
                dict(
                    mode=mode,
                    question=row["question"],
                    reference=row["answers"],
                    group=row["group"],
                    split=row["split"],
                    answer=result["answer"],
                    post_hoc=result["post_hoc"],
                    metrics=metrics(row, result),
                    citations=[p["chunk_id"] for p in result["citations"]],
                    verdicts=[(c["text"], c["verdict"]) for c in result["claims"]],
                )
            )
    return dict(
        rows=rows,
        summary=summarize(rows),
        settings=runner.cfg.model_dump(),
        corpus=list(runner.store.docs.values()),
    )


def labelled(models, cfg, tune=False):
    """Controlled premise/claim pairs, separate from generated answer audits."""
    examples = json.loads((ROOT / "benchmarks/labels.json").read_text())

    def pairs(split):
        out = []
        for part, source, claim, gold in examples:
            if part != split:
                continue
            passage = dict(
                name=source,
                rank=1,
                text=(ROOT / "demo" / source).read_text().strip(),
                chunk_id=source,
            )
            signals = verify(models, cfg, [dict(text=claim)], [passage])["claims"][0][
                "signals"
            ]
            out.append((claim, gold, signals))
        return out

    def score(conf, examples):
        rows = [
            dict(text=q, gold=g, prediction=decision(x, conf)["verdict"])
            for q, g, x in examples
        ]
        return dict(
            accuracy=mean(int(r["gold"] == r["prediction"]) for r in rows), rows=rows
        )

    selected = cfg
    if tune:
        val = pairs("validation")
        grid = [cfg] + [
            cfg.model_copy(
                update=dict(
                    alpha=a,
                    beta=b,
                    gamma=round(1 - a - b, 4),
                    support=s,
                    contradiction=c,
                    min_evidence=m,
                )
            )
            for (a, b), s, c, m in product(
                [(0.2, 0.65), (0.1, 0.8), (0.3, 0.6)],
                [0.55, 0.6, 0.7, 0.8],
                [0.5, 0.65, 0.8],
                [0.2, 0.35],
            )
        ]
        selected = max(grid, key=lambda x: score(x, val)["accuracy"])
    test = pairs("test")
    return dict(
        settings=selected.model_dump(),
        validation=score(selected, val) if tune else None,
        baseline=score(cfg, test),
        test=score(selected, test),
    )
