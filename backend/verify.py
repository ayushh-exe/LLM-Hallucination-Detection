import re
from math import sqrt
from pydantic import Field, ValidationError
from .config import Strict


class ClaimExtractionError(ValueError):
    pass


class Proposition(Strict):
    sentence_id: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=1000)


class Extraction(Strict):
    claims: list[Proposition] = Field(min_length=1, max_length=40)


def sentences(text):
    """Half-open UTF-16 offsets match JavaScript String.slice, including emoji."""
    out = []
    start = 0
    for end in [m.start() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text)] + [
        len(text)
    ]:
        part = text[start:end].strip()
        if part:
            a = text.index(part, start)
            out.append(
                dict(
                    id=len(out) + 1,
                    text=part,
                    start=len(text[:a].encode("utf-16-le")) // 2,
                    end=len(text[: a + len(part)].encode("utf-16-le")) // 2,
                )
            )
        start = end
    return out


def extract(models, cfg, answer, question=""):
    spans = sentences(answer)
    prompt = (
        "Question for context: "
        + question
        + "\nAnswer to analyse:\n"
        + "\n".join(f"{s['id']}. {s['text']}" for s in spans)
        + "\nExtract the factual statements in the answer. For each statement, write its original sentence_id "
        "and its text as a short standalone fact. Keep all names, numbers and negations. "
        "Split independent facts. Do not repeat statements or add information."
    )
    schema = Extraction.model_json_schema()
    schema["$defs"]["Proposition"]["properties"]["sentence_id"]["maximum"] = len(spans)
    # A short answer fragment needs a single contextualised proposition. Avoid
    # giving small models spare list slots for invented definitions.
    compact = (
        len(spans) == 1
        and len(answer.split()) <= 9
        and not re.search(r"\b(and|but|while|whereas|also|which|who)\b|;", answer, re.I)
    )
    schema["properties"]["claims"]["maxItems"] = (
        1 if compact else min(40, max(3, len(spans) * 3))
    )
    raw = models.generate(cfg.model, prompt, schema, 0.0)
    try:
        items = Extraction.model_validate_json(raw or "").claims
    except ValidationError as e:
        raise ClaimExtractionError("Incomplete or invalid structured claims") from e
    if {c.sentence_id for c in items} != set(range(1, len(spans) + 1)):
        raise ClaimExtractionError("Sentence IDs are invalid or incomplete")
    return [
        dict(
            c.model_dump(),
            start=spans[c.sentence_id - 1]["start"],
            end=spans[c.sentence_id - 1]["end"],
        )
        for c in items
    ]


def decision(signals, cfg):
    """Section 4.8. Recompute V so saved signals can be used for grid search."""
    signals = [
        dict(
            x,
            score=cfg.alpha * x["cosine"]
            + cfg.beta * x["entailment"]
            + cfg.gamma * x["strength"],
        )
        for x in signals
    ]
    pro = sorted(
        (x for x in signals if min(x["entailment"], x["score"]) >= cfg.support),
        key=lambda x: -x["score"],
    )
    con = sorted(
        (
            x
            for x in signals
            if x["cosine"] >= cfg.min_evidence
            and x["contradiction"] >= cfg.contradiction
        ),
        key=lambda x: -x["contradiction"],
    )
    pair = next(
        ((p, c) for p in pro for c in con if p["chunk_id"] != c["chunk_id"]), None
    )
    best = max((x["entailment"] for x in signals), default=0.0)
    if pair:
        verdict, rule, confidence, triggers = (
            "CONTRADICTED",
            "conflicting_evidence",
            pair[1]["contradiction"],
            list(pair),
        )
    elif pro:
        verdict, rule, confidence, triggers = (
            "SUPPORTED",
            "entailment_and_composite",
            min(1.0, pro[0]["score"]),
            pro,
        )
    elif con and best < cfg.support:
        verdict, rule, confidence, triggers = (
            "CONTRADICTED",
            "relevant_contradiction",
            con[0]["contradiction"],
            con,
        )
    else:
        verdict, rule, confidence, triggers = (
            "UNSUPPORTED",
            "insufficient_evidence",
            1 - best,
            [],
        )
    return dict(
        verdict=verdict,
        rule=rule,
        confidence=confidence,
        conflicting_evidence=bool(pair),
        signals=signals,
        trigger_ids=list(dict.fromkeys(x["chunk_id"] for x in triggers)),
    )


def verify(models, cfg, claims, evidence):
    if cfg.filter_negative:
        evidence = [
            p for p in evidence if p.get("relevance", cfg.min_rerank) >= cfg.min_rerank
        ]
    units = [
        (p, s["text"])
        for p in evidence
        for s in (sentences(p["text"]) if cfg.sentence_nli else [{"text": p["text"]}])
    ]
    checked = []
    sources = {}
    if units:
        v = models.embed([c["text"] for c in claims])
        sim = v @ models.embed([t for _, t in units]).T
        probs = iter(models.nli([(t, c["text"]) for c in claims for _, t in units]))
    for i, c in enumerate(claims):
        signals = [
            dict(
                chunk_id=p["chunk_id"],
                premise=t,
                rank=p["rank"],
                strength=1 / sqrt(p["rank"]),
                cosine=float(sim[i, j].clip(-1, 1)),
                **next(probs),
            )
            for j, (p, t) in enumerate(units)
        ]
        d = decision(signals, cfg)
        refs = []
        for key in d["trigger_ids"]:
            if key not in sources:
                passage = next(p for p in evidence if p["chunk_id"] == key)
                sources[key] = dict(passage, citation=len(sources) + 1)
            refs.append(sources[key]["citation"])
        checked.append(dict(c, **d, citations=refs))
    g = (
        sum(c["verdict"] == "SUPPORTED" for c in checked) / len(checked)
        if checked
        else None
    )
    return dict(
        claims=checked,
        citations=list(sources.values()),
        groundedness=g,
        hallucination=None if g is None else 1 - g,
    )
