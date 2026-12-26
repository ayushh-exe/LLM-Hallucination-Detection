import pytest, json
from types import SimpleNamespace
from backend.models import labels
from backend.verify import decision, extract, ClaimExtractionError, sentences
from backend.pipeline import PipelineRunner, ABSTAIN
from backend.config import Settings
from backend.evaluation import match, questions, labelled


def signal(e=0.8, c=0, s=0.8, key="one"):
    return dict(
        chunk_id=key,
        cosine=s,
        strength=1,
        entailment=e,
        contradiction=c,
        neutral=1 - e - c,
    )


@pytest.mark.parametrize(
    "signals,rule",
    [
        ([], "insufficient_evidence"),
        ([signal()], "entailment_and_composite"),
        ([signal(0.60)], "entailment_and_composite"),
        ([signal(0.599)], "insufficient_evidence"),
        ([signal(0.6, s=0.1)], "insufficient_evidence"),
        ([signal(0.1, 0.50, 0.20)], "relevant_contradiction"),
        ([signal(0.1, 0.50, 0.199)], "insufficient_evidence"),
        ([signal(0.1, 0.49, 0.90)], "insufficient_evidence"),
        ([signal(), signal(0.1, 0.9, key="two")], "conflicting_evidence"),
        ([signal(), signal(0.1, 0.9)], "entailment_and_composite"),
        ([signal(0.60, s=0.01), signal(0, 1, key="two")], "insufficient_evidence"),
    ],
)
def test_rules(signals, rule, cfg):
    d = decision(signals, cfg)
    assert d["rule"] == rule
    assert 0 <= d["confidence"] <= 1
    if d["conflicting_evidence"]:
        assert d["trigger_ids"] == ["one", "two"] and d["verdict"] == "CONTRADICTED"


def test_score(cfg):
    assert decision([signal()], cfg)["confidence"] == pytest.approx(
        0.2 * 0.8 + 0.65 * 0.8 + 0.15
    )


def test_labels():
    assert (
        labels(
            SimpleNamespace(
                id2label={"0": "Neutral", 1: "Entailment", 2: "Contradiction"}
            )
        )[1]
        == "entailment"
    )
    with pytest.raises(RuntimeError):
        labels(SimpleNamespace(id2label={0: "LABEL_0"}))


def test_spans():
    a = "🚀 RAG.  Fact two!\nOne more."
    spans = sentences(a)
    assert len(spans) == 3 and spans[1]["start"] == 9
    for s in spans:
        assert (
            a.encode("utf-16-le")[2 * s["start"] : 2 * s["end"]].decode("utf-16-le")
            == s["text"]
        )


def answer(s):
    return json.dumps({"answer": s})


def props(*items):
    return json.dumps(
        {"claims": [{"sentence_id": i + 1, "text": t} for i, t in enumerate(items)]}
    )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "{}",
        '{"claims":[]}',
        "json",
        props("Only first"),
        '{"claims":[{"text":"Fact","sentence_id":3}]}',
        '{"claims":[{"text":"A","sentence_id":"1"}]}',
    ],
)
def test_strict(stub, cfg, bad):
    stub.outputs = [bad]
    with pytest.raises(ClaimExtractionError):
        extract(stub, cfg, "First. Second.")


@pytest.mark.parametrize("bad", [None, "", "{}", "bad", answer(None), answer(" ")])
def test_generation_abstain(store, stub, cfg, bad):
    stub.outputs = [bad]
    out = PipelineRunner(store, stub, cfg).run("why")
    assert out["abstained"] and out["answer"] == ABSTAIN and out["groundedness"] is None


def test_gate(store, stub, cfg):
    stub.logit = -0.1
    assert PipelineRunner(store, stub, cfg).run("q")["abstained"]
    assert not stub.calls


def test_invalid_extraction(store, stub, cfg):
    stub.outputs = [answer("RAG."), "{}"]
    r = PipelineRunner(store, stub, cfg).run("q", "corrected")
    assert (
        r["claim_extraction_status"] == "failed"
        and r["claims"] == []
        and r["groundedness"] is None
    )


@pytest.mark.parametrize(
    "mode,k", [("standard", 5), ("reranked", 10), ("verified", 10), ("corrected", 10)]
)
def test_modes(store, stub, cfg, mode, k):
    for i in range(12):
        store.put(f"{i}.txt", str(i).encode(), cfg, stub)
    calls = []

    def rank(q, ts):
        calls.append(len(ts))
        return list(range(len(ts)))

    stub.rank = rank
    stub.outputs = [answer("Answer."), props("Answer.")]
    r = PipelineRunner(store, stub, cfg).run("question", mode)
    assert calls == [k] and len(r["evidence"]) == 5
    assert bool(r["claims"]) == (mode in ["verified", "corrected"])


def test_dense_switch(store, stub, cfg):
    cfg.dense_only_standard = True
    stub.logit = -1
    assert PipelineRunner(store, stub, cfg).retrieve("a", "standard")[1]


def test_audit(store, stub, cfg):
    stub.outputs = [answer("Fact."), props("Fact.")]
    r = PipelineRunner(store, stub, cfg).run("q", "standard", audit=True)
    assert r["post_hoc"] and r["total_ms"] >= r["latency_ms"] and r["groundedness"] == 1


def test_correction(store, stub, cfg):
    stub.labels = ["entailment", "neutral", "entailment"]
    stub.outputs = [
        answer("Good. Bad."),
        props("Good.", "Bad."),
        answer("Good."),
        props("Good."),
    ]
    events = []
    r = PipelineRunner(store, stub, cfg).run("test", "corrected", events.append)
    assert [x["groundedness"] for x in r["revisions"]] == [0.5, 1.0]
    assert r["hallucination"] == 0 and r["diff"][-1]["kind"] == "delete"
    assert any(e["stage"] == 5 for e in events)
    assert stub.calls[0][1] == 0.1 and stub.calls[2][1] == 0
    assert "Bad." in stub.calls[2][0] and "RAG combines" in stub.calls[2][0]


def test_budget(store, stub, cfg):
    stub.labels = ["entailment", "neutral"] * 3
    stub.outputs = [answer("Yes. No."), props("Yes.", "No.")] * 3
    r = PipelineRunner(store, stub, cfg).run("q", "corrected")
    assert len(r["revisions"]) == 3 and len(stub.calls) == 6


def test_citation_dedup(store, stub, cfg):
    stub.outputs = [answer("One. Two."), props("One.", "Two.")]
    r = PipelineRunner(store, stub, cfg).run("q")
    assert len(r["citations"]) == 1 and all(c["citations"] == [1] for c in r["claims"])


def test_no_proof(store, stub, cfg):
    stub.labels = ["neutral"]
    stub.outputs = [answer("Maybe"), props("Maybe")]
    r = PipelineRunner(store, stub, cfg).run("q", "corrected")
    assert r["groundedness"] == 0 and not r["citations"] and len(stub.calls) == 2


@pytest.mark.parametrize(
    "a,b,val",
    [
        ("The Dog!", "dog", 1),
        ("A blue car", "blue sky", 0.5),
        ("No", "Yes", 0),
        ("", "", 1),
    ],
)
def test_metric(a, b, val):
    assert match(a, b)[1] == val


def test_dataset(cfg, stub):
    rows = questions()
    assert len(rows) == 12 and sum(r["split"] == "test" for r in rows) == 8
    assert [
        sum(r["group"].startswith(g) for r in rows)
        for g in ["Hotpot", "Natural", "Trivia"]
    ] == [5, 4, 3]
    assert len(labelled(stub, cfg, True)["test"]["rows"]) == 6


@pytest.mark.parametrize(
    "changes",
    [
        {"alpha": 1.0},
        {"overlap": 512},
        {"loops": 3},
        {"dense_k": 3},
        {"model": "remote:cloud"},
        {"support": 1.1},
    ],
)
def test_config(cfg, changes):
    with pytest.raises(ValueError):
        Settings(**{**cfg.model_dump(), **changes})


def test_filter(store, stub, cfg):
    from backend.verify import verify

    evidence = [dict(p, rank=1, relevance=-2) for p in store.rows]
    cfg.filter_negative = True
    r = verify(stub, cfg, [{"text": "RAG"}], evidence)
    assert not r["claims"][0]["signals"] and r["groundedness"] == 0


def test_sentence_nli(stub, cfg):
    from backend.verify import verify

    cfg.sentence_nli = True
    result = verify(
        stub, cfg, [{"text": "RAG"}], [dict(text="One. Two.", chunk_id="one", rank=1)]
    )
    assert len(result["claims"][0]["signals"]) == 2
    assert len(result["citations"]) == 1


def test_failed_revision(store, stub, cfg):
    stub.labels = ["entailment", "neutral"]
    stub.outputs = [
        answer("Good. Bad."),
        props("Good.", "Bad."),
        answer("Changed."),
        None,
    ]
    r = PipelineRunner(store, stub, cfg).run("q", "corrected")
    assert r["groundedness"] is None and r["answer"] == "Changed." and r["diff"]


def test_conflicting_citations(store, stub, cfg):
    store.put("other.txt", b"B", cfg, stub)
    stub.labels = ["contradiction", "entailment"]
    r = PipelineRunner(store, stub, cfg).run("RAG?", manual="Claim")
    assert r["claims"][0]["rule"] == "conflicting_evidence"
    assert r["claims"][0]["citations"] == [1, 2]


def test_no_correction_at_threshold(store, stub, cfg):
    stub.labels = ["entailment"] * 4 + ["neutral"]
    stub.outputs = [answer("A. B. C. D. E."), props("A", "B", "C", "D", "E")]
    r = PipelineRunner(store, stub, cfg).run("q", "corrected")
    assert r["groundedness"] == 0.8 and len(stub.calls) == 2


def test_retrieval_metrics():
    from backend.evaluation import metrics

    result = dict(
        evidence=[dict(name="wrong", rank=1), dict(name="gold", rank=2)],
        citations=[dict(name="gold"), dict(name="other")],
        answer="Paris",
        groundedness=0.5,
        hallucination=0.5,
        total_ms=10,
        latency_ms=5,
        abstained=False,
        claim_extraction_status="success",
    )
    m = metrics(dict(sources=["gold"], answers=["London", "Paris"]), result)
    assert (
        m["em"] == 1
        and m["recall"] == 1
        and m["mrr"] == 0.5
        and m["citation_precision"] == 0.5
    )
