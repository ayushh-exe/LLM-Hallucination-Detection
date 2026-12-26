import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  MessageSquareText,
  Library,
  Columns2,
  ChartNoAxesCombined,
  Settings,
  ArrowUp,
  Plus,
  LockKeyhole,
  Cpu,
  ShieldCheck,
  Braces,
  FileQuestion,
  CornerDownRight,
  ArrowUpRight,
  Menu,
  X,
  Check,
  Layers,
  LoaderCircle,
  Square,
  Paperclip,
  PanelLeftClose,
  PanelLeftOpen,
  CircleHelp,
  Database,
  ScanSearch,
} from "lucide-react";
import "@fontsource-variable/dm-sans";
import "./styles.css";
import { Logo, Waves, Emblem } from "./Artwork";
import { Documents, Compare, Benchmarks, Preferences } from "./Pages";
import { Report } from "./Report";
import {
  Models,
  Doc,
  Mode,
  Result,
  Progress,
  api,
  stream,
  modes,
  names,
} from "./api";

const pages = [
  "Chat & verify",
  "Documents",
  "Compare modes",
  "Evaluation & benchmarks",
  "Settings",
];
const icons = [
  MessageSquareText,
  Library,
  Columns2,
  ChartNoAxesCombined,
  Settings,
];
const starters = [
  {
    icon: Braces,
    label: "Explain a concept",
    text: "What does RAG combine?",
    claim: "RAG combines document retrieval with text generation.",
  },
  {
    icon: Layers,
    label: "Find a detail",
    text: "How many dimensions do BGE-small-en-v1.5 embeddings have?",
    claim: "BGE-small-en-v1.5 produces 512-dimensional vectors.",
  },
  {
    icon: FileQuestion,
    label: "Test abstention",
    text: "What is the capital of Mars?",
    claim: "Mars has a capital city.",
  },
];
const stages = [
  "Retrieve",
  "Rerank",
  "Generate",
  "Extract",
  "Verify",
  "Correct",
];
function App() {
  const [help, tips] = useState(false);
  const [page, navigate] = useState(0),
    [mobile, open] = useState(false),
    [collapsed, collapse] = useState(false);
  const [docs, files] = useState<Doc[]>([]),
    [models, status] = useState<Models>(),
    [error, warn] = useState(""),
    [busy, loading] = useState(false);
  const [q, type] = useState(""),
    [mode, choose] = useState<Mode>("verified"),
    [manual, check] = useState(false),
    [progress, step] = useState<Progress>();
  const [result, show] = useState<Result>(),
    [recent, remember] = useState<Result[]>([]),
    [pending, ask] = useState("");
  const input = useRef<HTMLTextAreaElement>(null),
    controller = useRef<AbortController>();
  const ready =
    models?.models.includes(models.selected) &&
    Object.values(models.encoders).every((e) => e.ready);
  async function refresh() {
    const [data, info] = await Promise.all([
      api<Doc[]>("documents"),
      api<Models>("models"),
    ]);
    files(data);
    status(info);
  }
  async function run(fn: () => Promise<void>) {
    loading(true);
    warn("");
    try {
      await fn();
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        warn((e as Error).message);
        window.scrollTo({ top: 0 });
      }
    } finally {
      loading(false);
    }
  }
  useEffect(() => {
    run(refresh);
  }, []);
  function demo() {
    run(async () => {
      files(await api("demo", {}));
    });
  }
  function go(i: number) {
    if (busy && page !== i) return;
    navigate(i);
    open(false);
    warn("");
    window.scrollTo({ top: 0 });
  }
  function reset() {
    show(undefined);
    type("");
    ask("");
    step(undefined);
    go(0);
  }
  function send() {
    if (!q.trim() || busy) return;
    if (!docs.length) {
      warn("Add at least one document or load the demo files below.");
      return;
    }
    run(async () => {
      window.scrollTo({ top: 0 });
      const query = q.trim();
      show(undefined);
      ask(query);
      step({ stage: 0 });
      controller.current = new AbortController();
      try {
        const r = manual
          ? await api<Result>("verify", { claim: query })
          : await stream<Result>(
              "query/stream",
              { question: query, mode },
              step,
              controller.current.signal,
            );
        show(r);
        remember((prev) => [r, ...prev].slice(0, 8));
        type("");
      } finally {
        step(undefined);
        ask("");
      }
    });
  }
  const props = { busy, run, docs, refresh, models, demo };
  const active = !!pending || !!result;
  const Page = [Documents, Compare, Benchmarks, Preferences][page - 1];
  return (
    <div
      className={
        (collapsed ? "compact " : "") + (mobile ? "mobile " : "") + "app"
      }
    >
      {mobile && (
        <button
          className="cover"
          aria-label="Hide menu"
          onClick={() => open(false)}
        />
      )}
      <aside className="sidebar">
        <div className="brand">
          <Logo />
          Verity
          <button
            className="ml-auto"
            title="Collapse menu"
            onClick={() => (mobile ? open(false) : collapse(true))}
          >
            {mobile ? <X size={19} /> : <PanelLeftClose size={18} />}
          </button>
        </div>
        <button className="new" disabled={busy} onClick={reset}>
          <Plus size={18} />
          New query
        </button>
        <div className="kicker">Workspace</div>
        <nav>
          {pages.map((name, i) => {
            const Icon = icons[i];
            return (
              <button
                disabled={busy && page !== i}
                key={name}
                className={i === page ? "selected" : ""}
                onClick={() => go(i)}
              >
                <Icon size={18} />
                {name}
                {i === 1 && <span>{docs.length}</span>}
              </button>
            );
          })}
        </nav>
        {!!recent.length && (
          <div className="recents">
            <div className="kicker">Recent queries</div>
            {recent.map((x, i) => (
              <button
                disabled={busy}
                className="truncate"
                key={i}
                onClick={() => {
                  go(0);
                  show(x);
                  type("");
                }}
              >
                {x.question}
              </button>
            ))}
          </div>
        )}
        <div className="sidebarBottom">
          <div className="local">
            <div className="row">
              <Cpu size={19} />
              <i className={ready ? "dot" : "dot off"} />
            </div>
            <b>{models?.selected || "Checking runtime"}</b>
            <small>{ready ? "Local models ready" : "Check model status"}</small>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <LockKeyhole size={13} /> Local processing only
          </div>
        </div>
      </aside>
      <main>
        <header>
          <button
            aria-label="Toggle menu"
            className="toggle"
            onClick={() =>
              window.innerWidth < 850 ? open(true) : collapse(false)
            }
          >
            {collapsed ? <PanelLeftOpen size={20} /> : <Menu size={20} />}
          </button>
          <span className="crumb">
            Workspace <Chevron />
          </span>
          <b>{pages[page]}</b>
          <button
            className="status"
            title="Refresh model status"
            disabled={busy}
            onClick={() => run(refresh)}
          >
            <i className={models?.online ? "dot" : "dot off"} />
            {models?.online
              ? "Ollama connected"
              : models
                ? "Ollama offline"
                : "Connecting"}
          </button>
          <button
            className="help"
            aria-label="Help"
            title="Help"
            onClick={() => tips(!help)}
          >
            <CircleHelp size={18} />
          </button>
        </header>
        {help && (
          <div className="panel mx-auto my-3 max-w-2xl">
            <div className="row">
              <h3>How to verify an answer</h3>
              <button onClick={() => tips(false)} aria-label="Close help">
                <X size={16} />
              </button>
            </div>
            <p className="mt-3">
              Load the demo files or add your own documents. Choose Verified RAG
              to check each claim. Click a highlighted sentence to inspect the
              evidence. Green means supported, yellow means unsupported and red
              means contradicted. Review conflicting sources before drawing
              conclusions.
            </p>
            <p className="mt-3">
              Standard and Reranked skip verification in chat. Self-correcting
              can revise an answer up to twice. Each new question runs
              independently.
            </p>
          </div>
        )}
        {busy && <div className="busyline" />}
        {error && (
          <div className="error" role="alert">
            <span>{error}</span>
            <button onClick={() => warn("")}>
              <X size={16} />
            </button>
          </div>
        )}
        {page === 0 ? (
          <div className={"chat " + (active ? "active" : "")}>
            {!active && (
              <>
                <Waves />
                <div className="intro">
                  <Emblem />
                  <h1>
                    What would you like to <em>verify?</em>
                  </h1>
                  <p>
                    Ask your documents a question or check a claim against the
                    evidence.
                  </p>
                </div>
              </>
            )}
            <div className="content">
              {active && (
                <div className="asked">{pending || result?.question}</div>
              )}
              {progress && (
                <div className="panel mb-5" role="status">
                  <div className="row">
                    <h3 className="flex items-center gap-2">
                      <LoaderCircle size={18} className="spin" />
                      {manual
                        ? "Checking claim"
                        : progress.label || "Preparing models"}
                      {progress.iteration
                        ? " · Revision " + progress.iteration
                        : ""}
                    </h3>
                    {!manual && (
                      <button
                        className="link"
                        onClick={() => controller.current?.abort()}
                      >
                        <Square size={13} />
                        Stop
                      </button>
                    )}
                  </div>
                  {!manual && (
                    <div className="steps">
                      {stages.map((label, i) => (
                        <div
                          key={i}
                          className={
                            i <= (progress.stage ?? 0) ? "reached" : ""
                          }
                        >
                          <span>
                            {i < (progress.stage ?? 0) ? (
                              <Check size={14} />
                            ) : (
                              i + 1
                            )}
                          </span>
                          {label}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {result && (
                <Report
                  key={recent.indexOf(result) + "-" + recent.length}
                  r={result}
                />
              )}
              <div className="composer">
                <div className="switch">
                  {["Ask documents", "Check a claim"].map((x, i) => (
                    <button
                      disabled={busy}
                      key={i}
                      className={manual === !!i ? "current" : ""}
                      onClick={() => {
                        check(!!i);
                        type("");
                        input.current?.focus();
                      }}
                    >
                      {i ? (
                        <ShieldCheck size={16} />
                      ) : (
                        <MessageSquareText size={16} />
                      )}
                      {x}
                    </button>
                  ))}
                </div>
                <textarea
                  ref={input}
                  rows={2}
                  maxLength={manual ? 1000 : 1200}
                  value={q}
                  onChange={(e) => type(e.target.value)}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      send();
                    }
                  }}
                  aria-label={manual ? "Claim" : "Question"}
                  placeholder={
                    manual
                      ? "Enter one factual statement to verify…"
                      : "Ask a question about your documents…"
                  }
                />
                <div className="tools">
                  <button
                    className="attach"
                    title="Manage documents"
                    disabled={busy}
                    onClick={() => go(1)}
                  >
                    <Paperclip size={17} />
                    <span>
                      {docs.length ? docs.length + " files" : "Add files"}
                    </span>
                  </button>
                  {manual ? (
                    <span className="sub">Single claim · NLI</span>
                  ) : (
                    <label className="model">
                      <ShieldCheck size={16} />
                      <select
                        aria-label="Pipeline mode"
                        disabled={busy}
                        value={mode}
                        onChange={(e) => choose(e.target.value as Mode)}
                      >
                        {modes.map((m) => (
                          <option key={m} value={m}>
                            {names[m]}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  <button
                    className="send"
                    title="Submit query"
                    aria-label="Submit query"
                    disabled={busy || !q.trim()}
                    onClick={send}
                  >
                    <ArrowUp size={22} />
                  </button>
                </div>
              </div>
              {!docs.length && (
                <div className="row onboard">
                  <span className="flex items-center gap-2">
                    <Database size={16} /> No documents indexed
                  </span>
                  <button className="link" onClick={demo} disabled={busy}>
                    {busy ? "Preparing…" : "Load demo files"}
                    <ArrowUpRight size={15} />
                  </button>
                </div>
              )}
              {models && !ready && (
                <div className="note mt-4">
                  Check that Ollama is running and all three encoders are
                  downloaded.{" "}
                  <button className="link" onClick={() => go(4)}>
                    Settings
                  </button>
                </div>
              )}
              {!active && (
                <>
                  <div className="try">
                    <CornerDownRight size={15} />
                    Try a demo {manual ? "claim" : "question"}
                  </div>
                  <div className="examples">
                    {starters.map(({ icon: Icon, ...x }) => (
                      <button
                        key={x.text}
                        disabled={busy}
                        onClick={() => {
                          type(manual ? x.claim : x.text);
                          input.current?.focus();
                        }}
                      >
                        <div className="row">
                          <Icon size={19} />
                          <ArrowUpRight size={15} />
                        </div>
                        <b>{x.label}</b>
                        <p>{manual ? x.claim : x.text}</p>
                      </button>
                    ))}
                  </div>
                </>
              )}
              <div className="foot">
                <ScanSearch size={15} /> Verification checks your sources.
                Review citations before relying on an answer.
              </div>
            </div>
          </div>
        ) : (
          <div className="page">
            <Page {...props} />
          </div>
        )}
      </main>
    </div>
  );
}
function Chevron() {
  return <span className="mx-3 text-gray-300">/</span>;
}
createRoot(document.getElementById("root")!).render(<App />);
