import { useEffect, useState, useRef } from "react";
import {
  UploadCloud,
  FileText,
  RefreshCw,
  Trash2,
  Library,
  Play,
  Download,
  Save,
  CheckCircle2,
  CircleDashed,
  SlidersHorizontal,
  LoaderCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  CartesianGrid,
} from "recharts";
import {
  Doc,
  Models,
  api,
  stream,
  Progress,
  Result,
  names,
  Mode,
  duration,
  pct,
  save,
  modes,
} from "./api";
import { Report } from "./Report";

type Common = {
  busy: boolean;
  run: (task: () => Promise<void>) => void;
  refresh: () => Promise<void>;
  demo: () => void;
  docs: Doc[];
  models?: Models;
};
export function Documents({ docs, run, refresh, busy, demo }: Common) {
  const [over, set] = useState(false);
  function upload(files: FileList | null, id?: string) {
    if (!files?.length) return;
    const list = [...files];
    run(async () => {
      try {
        for (const f of list) {
          const body = new FormData();
          body.append("file", f);
          await api(
            "documents" + (id ? "/" + id : ""),
            body,
            id ? "PUT" : "POST",
          );
        }
      } finally {
        await refresh();
      }
    });
  }
  return (
    <>
      <h1>Documents</h1>
      <p className="subtitle">
        Build the local evidence collection used by all four modes.
      </p>
      <label
        className={"drop " + (over ? "over" : "")}
        onDragOver={(e) => {
          e.preventDefault();
          set(true);
        }}
        onDragLeave={() => set(false)}
        onDrop={(e) => {
          e.preventDefault();
          set(false);
          if (!busy) upload(e.dataTransfer.files);
        }}
      >
        <UploadCloud size={32} />
        <b>{busy ? "Working…" : "Drop files here or browse"}</b>
        <span>English PDF, DOCX or TXT · 50 MB per file</span>
        <input
          className="sr-only"
          multiple
          type="file"
          disabled={busy}
          accept=".txt,.pdf,.docx"
          onChange={(e) => {
            upload(e.target.files);
            e.target.value = "";
          }}
        />
      </label>
      <div className="row my-5">
        <h3>
          {docs.length} documents · {docs.reduce((s, d) => s + d.chunks, 0)}{" "}
          chunks
        </h3>
        <button className="secondary" disabled={busy} onClick={demo}>
          <Library size={16} />
          Load demo files
        </button>
      </div>
      <div className="panel">
        {!docs.length && (
          <p className="sub text-center">
            Your library is empty. Add your report or load the demo files.
          </p>
        )}
        {docs.map((d) => (
          <div key={d.id} className="doc">
            <FileText size={19} />
            <div className="flex-1 min-w-0">
              <b className="block truncate">{d.name}</b>
              <small>
                {d.chunks} chunks · {(d.size / 1024).toFixed(1)} KB
              </small>
            </div>
            <label className="icon" title="Replace file">
              <RefreshCw size={17} />
              <input
                aria-label="Replace file"
                className="sr-only"
                type="file"
                disabled={busy}
                accept=".txt,.pdf,.docx"
                onChange={(e) => {
                  upload(e.target.files, d.id);
                  e.target.value = "";
                }}
              />
            </label>
            <button
              className="icon"
              disabled={busy}
              title="Delete file"
              onClick={() => {
                if (confirm("Delete " + d.name + " from this index?"))
                  run(async () => {
                    await api("documents/" + d.id, undefined, "DELETE");
                    await refresh();
                  });
              }}
            >
              <Trash2 size={17} />
            </button>
          </div>
        ))}
      </div>
    </>
  );
}

export function Compare({ run, busy }: Common) {
  const [q, setQ] = useState("What are the three NLI labels?"),
    [audit, toggle] = useState(true),
    [data, set] = useState<Result[]>([]),
    [idx, pick] = useState(0);
  return (
    <>
      <h1>Compare modes</h1>
      <p className="subtitle">
        Run the same question through four pipelines, one at a time.
      </p>
      <div className="panel">
        <textarea
          className="field"
          aria-label="Question"
          rows={3}
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <div className="row mt-4">
          <label>
            <input
              type="checkbox"
              checked={audit}
              onChange={() => toggle(!audit)}
            />{" "}
            Audit baseline answers afterwards
          </label>
          <button
            className="primary"
            disabled={busy || !q.trim()}
            onClick={() =>
              run(async () => {
                set([]);
                pick(0);
                set(await api("compare?audit=" + audit, { question: q }));
              })
            }
          >
            <Play size={16} />
            {busy ? "Running…" : "Compare all"}
          </button>
        </div>
      </div>
      <p className="sub my-4">
        Standard retrieves a smaller pool. Both baselines skip live
        verification. Pipeline time excludes post-hoc auditing.
      </p>
      {!!data.length && (
        <>
          <div className="cards">
            {data.map((r, i) => (
              <button
                key={i}
                onClick={() => pick(i)}
                className={"panel " + (i === idx ? "chosen" : "")}
              >
                <b>{names[r.mode]}</b>
                <span>{pct(r.groundedness)}</span>
                <small>Groundedness {r.post_hoc ? "· audit" : ""}</small>
                <p>{duration(r.latency_ms)}</p>
              </button>
            ))}
          </div>
          <div className="row mt-5">
            <h3>{data[0].question}</h3>
            <button className="link" onClick={() => save(data, "comparison")}>
              Export all
            </button>
          </div>
          <Report key={idx} r={data[idx]} />
        </>
      )}
    </>
  );
}
type Stats = {
  recall: number;
  mrr: number;
  em: number;
  f1: number;
  groundedness: number | null;
  hallucination: number | null;
  citation_precision: number | null;
  latency_ms: number;
  scored: number;
  n: number;
  failed: number;
  abstention: number;
};
type Run = {
  id: string;
  summary: Record<Mode, Stats>;
  settings: { rerank_k: number };
  rows: { question: string; answer: string; mode: Mode; reference: string[] }[];
};
type Labels = {
  settings: Record<string, number>;
  test: {
    accuracy: number;
    rows: { text: string; prediction: string; gold: string }[];
  };
  validation: { accuracy: number };
  baseline: { accuracy: number };
};
type Question = { question: string; split: string; group: string };
export function Benchmarks({ run, busy, demo }: Common) {
  const [split, choose] = useState("all"),
    [group, select] = useState("All"),
    [items, list] = useState<Question[]>([]),
    [progress, step] = useState<Progress>(),
    [result, set] = useState<Run>(),
    [history, past] = useState<{ id: string; created: number }[]>([]),
    [labels, show] = useState<Labels>();
  const controller = useRef<AbortController>();
  const update = async () => past(await api("results"));
  useEffect(() => {
    run(async () => {
      list(await api("datasets"));
      await update();
    });
  }, []);
  const filtered = items.filter(
    (r) =>
      (group === "All" || r.group === group) &&
      (split === "all" || r.split === split),
  );
  const chart = result
    ? modes.map((m) => ({ ...result.summary[m], name: m }))
    : [];
  return (
    <>
      <h1>Evaluation & benchmarks</h1>
      <p className="subtitle">
        A new 12-question demonstration set with 8 test and 4 validation
        questions. Load the demo files first.
      </p>
      <div className="panel">
        <div className="row">
          <h3>Four-mode experiment</h3>
          <button className="link" onClick={demo} disabled={busy}>
            Load demo files
          </button>
        </div>
        <div className="row my-4">
          <select
            className="field"
            aria-label="Dataset"
            value={group}
            onChange={(e) => select(e.target.value)}
          >
            {["All", ...new Set(items.map((i) => i.group))].map((g) => (
              <option key={g}>{g}</option>
            ))}
          </select>
          <select
            className="field"
            aria-label="Split"
            value={split}
            onChange={(e) => choose(e.target.value)}
          >
            <option value="all">Both splits</option>
            <option value="test">Test</option>
            <option value="validation">Validation</option>
          </select>
          <button
            className="primary"
            disabled={busy || !filtered.length}
            onClick={() =>
              run(async () => {
                controller.current = new AbortController();
                set(undefined);
                step({ done: 0, total: filtered.length * 4 });
                try {
                  set(
                    await stream(
                      "evaluate/stream",
                      { split, group },
                      step,
                      controller.current.signal,
                    ),
                  );
                  await update();
                } finally {
                  step(undefined);
                }
              })
            }
          >
            <Play size={15} />
            Run {filtered.length * 4} queries
          </button>
        </div>
        {progress && (
          <>
            <progress value={progress.done} max={progress.total} />
            <div className="row">
              <span>
                {progress.done}/{progress.total} · {progress.mode} ·{" "}
                {progress.question}
              </span>
              <button
                className="link"
                onClick={() => controller.current?.abort()}
              >
                Stop
              </button>
            </div>
          </>
        )}
        <details>
          <summary>Review {filtered.length} questions</summary>
          {filtered.map((x) => (
            <p className="my-2" key={x.question}>
              {x.question} <small>{x.split}</small>
            </p>
          ))}
        </details>
        {history.length > 0 && (
          <select
            className="field mt-4"
            aria-label="Previous results"
            value={result?.id || ""}
            onChange={(e) => {
              const id = e.target.value;
              if (id) run(async () => set(await api("results/" + id)));
            }}
          >
            <option value="">Previous runs</option>
            {history.map((x) => (
              <option key={x.id} value={x.id}>
                {new Date(x.created * 1000).toLocaleString()}
              </option>
            ))}
          </select>
        )}
      </div>
      {result && (
        <div className="panel mt-5">
          <div className="row">
            <h3>Experiment results</h3>
            <button className="link" onClick={() => save(result, "experiment")}>
              <Download size={15} /> JSON
            </button>
            <a
              className="link"
              href={"/api/results/" + result.id + "?format=csv"}
            >
              CSV
            </a>
          </div>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart
              data={chart}
              margin={{ top: 24, right: 8, left: -20, bottom: 4 }}
            >
              <CartesianGrid vertical={false} strokeDasharray="4 6" />
              <XAxis dataKey="name" fontSize={11} />
              <YAxis domain={[0, 1]} fontSize={11} />
              <Tooltip />
              <Legend />
              <Bar dataKey="recall" fill="#8bb5e0" />
              <Bar dataKey="f1" fill="#1b897a" />
              <Bar dataKey="groundedness" fill="#e7ae5d" />
            </BarChart>
          </ResponsiveContainer>
          <div className="overflow-auto">
            <table>
              <thead>
                <tr>
                  {[
                    "Mode",
                    "Recall@" + result.settings.rerank_k,
                    "MRR",
                    "EM",
                    "F1",
                    "G",
                    "H",
                    "Citations",
                    "Scored",
                    "Latency",
                    "Abstain",
                    "Failed",
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {modes.map((m) => {
                  const x = result.summary[m];
                  return (
                    <tr key={m}>
                      <td>{m}</td>
                      <td>{pct(x.recall)}</td>
                      <td>{x.mrr.toFixed(3)}</td>
                      {[
                        x.em,
                        x.f1,
                        x.groundedness,
                        x.hallucination,
                        x.citation_precision,
                      ].map((n, i) => (
                        <td key={i}>{pct(n)}</td>
                      ))}
                      <td>
                        {x.scored}/{x.n}
                      </td>
                      <td>{duration(x.latency_ms)}</td>
                      <td>{pct(x.abstention)}</td>
                      <td>{pct(x.failed)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <small>
            G and H average scored answers only. Baselines use post-hoc audits.
            Citations measure gold source precision. A dash means no
            observations.
          </small>
          <details>
            <summary>Responses</summary>
            {result.rows.map((r, i) => (
              <div className="source" key={i}>
                <b>
                  {r.mode} · {r.question}
                </b>
                <p>{r.answer}</p>
                <small>Reference · {r.reference.join(" / ")}</small>
              </div>
            ))}
          </details>
        </div>
      )}
      <div className="panel mt-5">
        <h3>Claim classification</h3>
        <p className="sub my-3">
          Tune weights and thresholds on six labelled pairs. Check the selected
          configuration on six held-out pairs. Your settings stay unchanged.
        </p>
        <button
          className="secondary"
          disabled={busy}
          onClick={() =>
            run(async () => show(await api("labels?tune=true", {})))
          }
        >
          <SlidersHorizontal size={16} /> Tune and test
        </button>
        {labels && (
          <>
            <p className="my-3">
              Validation {pct(labels.validation.accuracy)} · Test{" "}
              {pct(labels.test.accuracy)} · Default test{" "}
              {pct(labels.baseline.accuracy)}
            </p>
            <button
              className="link"
              onClick={() => save(labels, "label-results")}
            >
              Export tuned settings and results
            </button>
            {labels.test.rows.map((x) => (
              <div className="source" key={x.text}>
                {x.text}
                <small>
                  Gold {x.gold} · Predicted {x.prediction}
                </small>
              </div>
            ))}
          </>
        )}
      </div>
    </>
  );
}

const fields: Record<string, string> = {
  chunk_size: "Chunk size",
  overlap: "Chunk overlap",
  dense_k: "Dense top K",
  rerank_k: "Rerank top K",
  similarity: "Minimum cosine",
  min_rerank: "Minimum rerank logit",
  temperature: "Temperature",
  alpha: "α · Similarity weight",
  beta: "β · Entailment weight",
  gamma: "γ · Rank weight",
  support: "Support threshold",
  contradiction: "Contradiction threshold",
  min_evidence: "Minimum evidence",
  grounding: "Groundedness target",
  loops: "Correction loops",
};
const switches: Record<string, string> = {
  dense_only_standard: "Disable reranking for the Standard baseline",
  sentence_nli: "Verify individual sentences within passages",
  filter_negative:
    "Exclude passages below the rerank threshold during verification",
};
type Settings = Record<string, number | string | boolean>;
export function Preferences({ run, busy, refresh, models }: Common) {
  const [cfg, set] = useState<Settings>(),
    [saved, ok] = useState(false);
  useEffect(() => {
    run(async () => set(await api("settings")));
  }, []);
  function change(k: string, v: string | boolean | number) {
    ok(false);
    set({ ...cfg, [k]: v });
  }
  if (!cfg) return <LoaderCircle className="spin" />;
  return (
    <>
      <h1>Settings</h1>
      <p className="subtitle">
        Manage local models and the verification rules used in new queries.
      </p>
      <div className="panel">
        <div className="row">
          <h3>Ollama model</h3>
          <button className="link" onClick={() => run(refresh)}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
        <select
          className="field my-4"
          value={String(cfg.model)}
          onChange={(e) => change("model", e.target.value)}
        >
          {[...new Set([String(cfg.model), ...(models?.models || [])])].map(
            (m) => (
              <option key={m}>{m}</option>
            ),
          )}
        </select>
        {Object.values(models?.encoders || {}).map((e) => (
          <div
            className="flex items-center gap-2 py-1 text-sm break-all"
            key={e.repo}
          >
            {e.ready ? (
              <CheckCircle2 size={15} color="#098875" />
            ) : (
              <CircleDashed size={15} />
            )}
            {e.repo}
          </div>
        ))}
      </div>
      <div className="panel my-5">
        <h3>Pipeline parameters</h3>
        <p className="sub my-3">
          Chunk changes apply to new or replaced files. The three weights must
          total 1.
        </p>
        <div className="grid sm:grid-cols-3 grid-cols-2 gap-4">
          {Object.keys(fields).map((k) => (
            <label key={k}>
              {fields[k]}
              <input
                className="field mt-1"
                type="number"
                step="any"
                value={cfg[k] as number}
                onChange={(e) =>
                  change(k, e.target.value === "" ? "" : +e.target.value)
                }
              />
            </label>
          ))}
        </div>
        <h3 className="mt-6 mb-3">Experimental options</h3>
        {Object.entries(switches).map(([k, v]) => (
          <label key={k} className="block py-2">
            <input
              type="checkbox"
              checked={!!cfg[k]}
              onChange={() => change(k, !cfg[k])}
            />{" "}
            {v}
          </label>
        ))}
      </div>
      <div className="row">
        <button
          className="secondary"
          onClick={() =>
            run(async () => {
              set(await api("settings/defaults"));
              ok(false);
            })
          }
        >
          Restore defaults
        </button>
        <button
          className="primary"
          disabled={busy}
          onClick={() =>
            run(async () => {
              set(await api("settings", cfg, "PUT"));
              await refresh();
              ok(true);
            })
          }
        >
          <Save size={16} />
          {saved ? "Saved" : "Save changes"}
        </button>
      </div>
    </>
  );
}
