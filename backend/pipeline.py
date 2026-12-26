from time import perf_counter
from difflib import SequenceMatcher
import json, re
from pydantic import ValidationError
from .config import Strict
from .verify import verify, extract, ClaimExtractionError

ABSTAIN = (
    "The provided passages do not contain enough evidence to answer this question."
)
STAGES = ["Retrieve", "Rerank", "Generate", "Extract", "Verify", "Correct"]


class Answer(Strict):
    answer: str | None


def diff(before, after):
    a, b = (re.findall(r"\S+|\s+", text) for text in (before, after))
    out = []
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            out.append(dict(kind="delete", text="".join(a[i:j])))
        if tag in ("replace", "insert", "equal"):
            out.append(
                dict(kind="equal" if tag == "equal" else "insert", text="".join(b[k:l]))
            )
    return out


class PipelineRunner:
    def __init__(self, store, models, cfg):
        self.store, self.models, self.cfg = store, models, cfg

    def retrieve(self, q, mode, step=lambda i: None):
        c = self.cfg
        step(0)
        if not self.store.rows:
            step(1)
            return [], False
        pool = self.store.search(
            self.models.embed([q]),
            c.rerank_k if mode == "standard" else c.dense_k,
            c.similarity,
        )
        step(1)
        rerank = not (mode == "standard" and c.dense_only_standard)
        if pool and rerank:
            for p, s in zip(pool, self.models.rank(q, [p["text"] for p in pool])):
                p["relevance"] = s
            pool.sort(key=lambda p: -p["relevance"])
        evidence = [dict(p, rank=i + 1) for i, p in enumerate(pool[: c.rerank_k])]
        return evidence, bool(
            evidence and (not rerank or evidence[0]["relevance"] >= c.min_rerank)
        )

    def generate(self, q, evidence, failures=None):
        prompt = "Use the following source passages to answer the question.\n"
        prompt += "\n".join(f"[{i}] {p['text']}" for i, p in enumerate(evidence, 1))
        if failures is not None:
            prompt += (
                "\nDiscard these unverified claims: "
                + json.dumps(failures)
                + ". Revise from the sources only."
            )
        prompt += (
            "\nQuestion: "
            + q
            + "\nGive a concise factual sentence in the answer field. Use only the sources. If unknown, use null. No citations."
        )
        raw = self.models.generate(
            self.cfg.model,
            prompt,
            Answer.model_json_schema(),
            self.cfg.temperature if failures is None else 0.0,
        )
        try:
            answer = Answer.model_validate_json(raw or "").answer
        except ValidationError:
            answer = None
        return prompt, answer or None

    def run(
        self, q, mode="verified", emit=lambda event: None, audit=False, manual=None
    ):
        start = perf_counter()
        last, at = None, start
        times = {}

        def step(i, iteration=0):
            nonlocal last, at
            now = perf_counter()
            if last is not None:
                times[last] = times.get(last, 0) + round((now - at) * 1000, 3)
            at = now
            last = STAGES[i] if i is not None else None
            if last:
                emit(dict(stage=i, label=last, iteration=iteration))

        evidence, accepted = self.retrieve(q, mode, step)
        result = dict(
            question=q,
            mode=mode,
            model=self.cfg.model,
            evidence=evidence,
            claims=[],
            citations=[],
            groundedness=None,
            hallucination=None,
            answer=ABSTAIN,
            abstained=True,
            prompt=None,
            claim_extraction_status="skipped",
            revisions=[],
            diff=[],
            post_hoc=False,
            settings=self.cfg.model_dump(),
        )

        def finish():
            step(None)
            result["stage_ms"] = times
            result["total_ms"] = round((perf_counter() - start) * 1000, 3)
            result.setdefault("latency_ms", result["total_ms"])
            return result

        if not accepted and manual is None:
            result["reason"] = "Retrieval gate"
            return finish()
        if manual is None:
            step(2)
            result["prompt"], answer = self.generate(q, evidence)
            if not answer:
                result["reason"] = "Null, invalid or truncated generation"
                return finish()
        else:
            answer = manual
            if not accepted:
                evidence = result["evidence"] = []
        result.update(answer=answer, abstained=False, original=answer)
        if mode in ("standard", "reranked"):
            if not audit:
                return finish()
            result.update(
                post_hoc=True, latency_ms=round((perf_counter() - start) * 1000, 3)
            )
        for iteration in range(1 + (self.cfg.loops if mode == "corrected" else 0)):
            step(3, iteration)
            try:
                props = (
                    extract(self.models, self.cfg, answer, q)
                    if manual is None
                    else [
                        dict(
                            text=answer,
                            sentence_id=1,
                            start=0,
                            end=len(answer.encode("utf-16-le")) // 2,
                        )
                    ]
                )
            except ClaimExtractionError as err:
                result.update(
                    claim_extraction_status="failed",
                    reason=str(err),
                    claims=[],
                    citations=[],
                    groundedness=None,
                    hallucination=None,
                    answer=answer,
                )
                break
            step(4, iteration)
            scores = verify(self.models, self.cfg, props, evidence)
            result.update(**scores, answer=answer, claim_extraction_status="success")
            result["revisions"].append(dict(answer=answer, **scores))
            if (
                mode != "corrected"
                or scores["groundedness"] >= self.cfg.grounding
                or iteration == self.cfg.loops
            ):
                break
            step(5, iteration + 1)
            good = {
                key
                for c in scores["claims"]
                if c["verdict"] == "SUPPORTED"
                for key in c["trigger_ids"]
            }
            bad = [c["text"] for c in scores["claims"] if c["verdict"] != "SUPPORTED"]
            verified = [p for p in evidence if p["chunk_id"] in good]
            if not verified:
                result["reason"] = "No verified passage available for correction"
                break
            prompt, revised = self.generate(q, verified, bad)
            result["revisions"][-1]["correction_prompt"] = prompt
            if not revised:
                result["reason"] = (
                    "Correction returned no answer. Last scored draft retained."
                )
                break
            answer = revised
        if result["original"] != result["answer"]:
            result["diff"] = diff(result["original"], result["answer"])
        return finish()
