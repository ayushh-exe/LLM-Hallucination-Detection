import { useState, useEffect } from "react";
import {
  ChevronRight,
  X,
  Download,
  FileText,
  ShieldCheck,
  Timer,
  AlertTriangle,
  ScanSearch,
} from "lucide-react";
import { Claim, Result, Passage, duration, names, pct, save } from "./api";

function Source({ p }: { p: Passage }) {
  return (
    <div className="source">
      <strong>
        <FileText size={15} /> {p.citation && "[" + p.citation + "] "}
        {p.name}
      </strong>
      <small>
        {p.relevance != null ? "Rerank " + p.relevance.toFixed(2) + " · " : ""}
        {p.page ? "Page " + p.page + " · " : ""}Chunk {p.number} · Rank {p.rank}
      </small>
      <p>{p.text}</p>
    </div>
  );
}
function Inspector({
  r,
  c,
  close,
}: {
  r: Result;
  c: Claim;
  close: () => void;
}) {
  const priority = (s: Claim["signals"][number]) =>
    c.trigger_ids.includes(s.chunk_id) ? 2 : 0;
  const strength = (s: Claim["signals"][number]) =>
    c.verdict === "CONTRADICTED" ? s.contradiction : s.score;
  const signals = [...c.signals].sort(
    (a, b) => priority(b) - priority(a) || strength(b) - strength(a),
  );
  const [idx, pick] = useState(0);
  const s = signals[idx];
  useEffect(() => {
    function on(e: KeyboardEvent) {
      if (e.key === "Escape") close();
    }
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [close]);
  return (
    <div className="shade" onClick={close}>
      <aside
        className="drawer"
        role="dialog"
        aria-label="Claim details"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row">
          <h2>Claim details</h2>
          <button autoFocus onClick={close} aria-label="Close details">
            <X />
          </button>
        </div>
        <div className="mt-6">
          <span className={"badge " + c.verdict}>{c.verdict}</span>{" "}
          <span className="sub">{pct(c.confidence)} confidence</span>
        </div>
        <h3 className="my-4">{c.text}</h3>
        <p className="sub">{c.rule.replaceAll("_", " ")}</p>
        {!s ? (
          <p>No relevant passages passed the retrieval gate.</p>
        ) : (
          <>
            <label className="block mt-6">
              Evidence pair
              <select
                className="field mt-2"
                value={idx}
                onChange={(e) => pick(+e.target.value)}
              >
                {signals.map((x, i) => (
                  <option key={i} value={i}>
                    #{x.rank} · {x.premise.slice(0, 42)}…
                  </option>
                ))}
              </select>
            </label>
            <div className="my-5">
              <Source p={r.evidence.find((p) => p.chunk_id === s.chunk_id)!} />
            </div>
            {r.settings.sentence_nli && <p>Sentence tested — {s.premise}</p>}
            <h3>NLI probabilities</h3>
            {(["entailment", "neutral", "contradiction"] as const).map(
              (key) => (
                <div className="my-3" key={key}>
                  <div className="row capitalize">
                    {key} <b>{pct(s[key])}</b>
                  </div>
                  <div className="track">
                    <div className={key} style={{ width: pct(s[key]) }} />
                  </div>
                </div>
              ),
            )}
            <div className="panel mt-6">
              <h3>Hybrid score · {s.score.toFixed(3)}</h3>
              {(["cosine", "entailment", "strength"] as const).map((x, i) => (
                <div className="row mt-3" key={x}>
                  <span>
                    {["Similarity", "Entailment", "Rank strength"][i]}
                  </span>
                  <code>
                    {r.settings[["alpha", "beta", "gamma"][i]]} ×{" "}
                    {s[x].toFixed(3)}
                  </code>
                </div>
              ))}
            </div>
            <p className="sub mt-3">
              Support requires both entailment and hybrid score ≥{" "}
              {r.settings.support}. Contradiction requires similarity ≥{" "}
              {r.settings.min_evidence} and contradiction probability ≥{" "}
              {r.settings.contradiction}.
            </p>
          </>
        )}
      </aside>
    </div>
  );
}
export function Report({ r }: { r: Result }) {
  const [selected, set] = useState<Claim>();
  const spans = [...new Set(r.claims.map((c) => c.start))].sort(
    (a, b) => a - b,
  );
  const severity = ["CONTRADICTED", "UNSUPPORTED", "SUPPORTED"];
  return (
    <section className="report">
      <div className="row mb-3">
        <span className="flex items-center gap-2 text-sm">
          <ShieldCheck size={17} />
          {names[r.mode]} {r.post_hoc ? "· post-hoc audit" : ""}
        </span>
        <button className="link" onClick={() => save(r, "verity-answer")}>
          <Download size={15} /> Export
        </button>
      </div>
      <div className="panel">
        <div className="metrics">
          {[
            ["Groundedness", pct(r.groundedness)],
            ["Hallucination", pct(r.hallucination)],
            ["Claims", r.claims.length],
            ["Total time", duration(r.total_ms)],
          ].map(([label, value]) => (
            <div key={label}>
              <small>{label}</small>
              <b>{value}</b>
            </div>
          ))}
        </div>
        <h3 className="mt-5">
          {r.abstained
            ? "Insufficient evidence"
            : r.claim_extraction_status === "failed"
              ? "Unverified answer"
              : r.revisions.length > 1
                ? "Revised answer"
                : "Answer"}
        </h3>
        <p className="answer">
          {!spans.length
            ? r.answer
            : spans.map((start, i) => {
                const group = r.claims
                  .filter((c) => c.start === start)
                  .sort(
                    (a, b) =>
                      severity.indexOf(a.verdict) - severity.indexOf(b.verdict),
                  );
                const c = group[0];
                return (
                  <span key={start}>
                    {r.answer.slice(
                      i
                        ? r.claims.find((x) => x.start === spans[i - 1])!.end
                        : 0,
                      start,
                    )}
                    <button
                      className={"mark " + c.verdict}
                      onClick={() => set(c)}
                    >
                      {r.answer.slice(start, c.end)}
                    </button>
                    {[...new Set(group.flatMap((x) => x.citations))].map(
                      (n) => (
                        <sup key={n}> [{n}]</sup>
                      ),
                    )}
                  </span>
                );
              })}
        </p>
        {r.claims.some((c) => c.rule === "conflicting_evidence") && (
          <div className="note mt-3">
            Conflicting evidence. Compare the supporting and contradicting
            passages in Claim details.{" "}
            {!r.settings.filter_negative &&
              "To test whether low relevance caused this verdict, enable the rerank threshold filter in Settings and run the query again."}
          </div>
        )}
        {r.reason && (
          <div className="note mt-3">
            <AlertTriangle size={16} />
            {r.reason}
          </div>
        )}
        {r.claim_extraction_status === "skipped" && !r.abstained && (
          <p className="sub">This mode does not verify claims.</p>
        )}
        {r.revisions.length > 1 && (
          <details open>
            <summary>
              Correction history · {r.revisions.length - 1} revision(s)
            </summary>
            {r.revisions.map((v, i) => (
              <p key={i} className="my-2">
                <b>
                  {i ? "Revision " + i : "Original"} ·{" "}
                  {pct(v.groundedness)}{" "}
                </b>
                {v.answer}
              </p>
            ))}
            <div>
              {r.diff.map((d, i) => (
                <span key={i} className={d.kind}>
                  {d.text}
                </span>
              ))}
            </div>
          </details>
        )}
        {!!r.claims.length && (
          <>
            <div className="row mt-6 mb-2">
              <h3>Claim breakdown</h3>
              <small>Click a claim to inspect</small>
            </div>
            {r.claims.map((c, i) => (
              <button key={i} onClick={() => set(c)} className="claim">
                <span className={"badge " + c.verdict}>{c.verdict}</span>
                <span>{c.text}</span>
                <ChevronRight size={17} />
              </button>
            ))}
          </>
        )}
        {!!r.citations.length && (
          <details open>
            <summary>
              <FileText size={16} /> Citations ({r.citations.length})
            </summary>
            {r.citations.map((p) => (
              <Source key={p.chunk_id} p={p} />
            ))}
          </details>
        )}
        <details>
          <summary>
            <ScanSearch size={16} /> Retrieved passages ({r.evidence.length})
          </summary>
          {r.evidence.map((p) => (
            <div key={p.chunk_id}>
              <Source p={p} />
              <small>
                Cosine {p.similarity.toFixed(3)} · Rerank{" "}
                {p.relevance?.toFixed(3) ?? "off"}
              </small>
            </div>
          ))}
        </details>
        <details>
          <summary>
            <Timer size={16} /> Stage timings
          </summary>
          {Object.entries(r.stage_ms).map(([k, t]) => (
            <div className="row py-1" key={k}>
              {k}
              <b>{duration(t)}</b>
            </div>
          ))}
        </details>
      </div>
      {selected && (
        <Inspector r={r} c={selected} close={() => set(undefined)} />
      )}
    </section>
  );
}
