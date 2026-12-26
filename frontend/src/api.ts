export const modes = ["standard", "reranked", "verified", "corrected"] as const;
export type Mode = (typeof modes)[number];
export const names: Record<Mode, string> = {
  standard: "Standard RAG",
  reranked: "Reranked RAG",
  verified: "Verified RAG",
  corrected: "Self-correcting RAG",
};
export const pct = (n: number | null) =>
  n == null ? "—" : (100 * n).toFixed(1).replace(/\.0$/, "") + "%";
export const duration = (ms: number) =>
  ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : ms.toFixed(1) + " ms";
export type Doc = { id: string; name: string; size: number; chunks: number };
export type Models = {
  online: boolean;
  selected: string;
  models: string[];
  encoders: Record<string, { repo: string; ready: boolean }>;
};
export type Passage = {
  name: string;
  text: string;
  page: number | null;
  number: number;
  chunk_id: string;
  rank: number;
  similarity: number;
  relevance?: number;
  citation?: number;
};
export type Signal = {
  chunk_id: string;
  rank: number;
  cosine: number;
  strength: number;
  premise: string;
  score: number;
  entailment: number;
  neutral: number;
  contradiction: number;
};
export type Claim = {
  text: string;
  verdict: string;
  confidence: number;
  rule: string;
  signals: Signal[];
  citations: number[];
  start: number;
  end: number;
  trigger_ids: string[];
};
export type Result = {
  question: string;
  mode: Mode;
  model: string;
  answer: string;
  evidence: Passage[];
  citations: Passage[];
  claims: Claim[];
  groundedness: number | null;
  hallucination: number | null;
  total_ms: number;
  latency_ms: number;
  claim_extraction_status: string;
  reason?: string;
  abstained: boolean;
  post_hoc: boolean;
  stage_ms: Record<string, number>;
  diff: { kind: string; text: string }[];
  revisions: { answer: string; groundedness: number }[];
  settings: Record<string, number>;
};
export type Progress = {
  label?: string;
  stage?: number;
  iteration?: number;
  done?: number;
  total?: number;
  question?: string;
  mode?: Mode;
};
export function save(obj: unknown, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" }),
  );
  link.download = name + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
async function request(
  url: string,
  body?: unknown,
  method?: string,
  signal?: AbortSignal,
) {
  const file = body instanceof FormData;
  const r = await fetch("/api/" + url, {
    method: method ?? (body === undefined ? "GET" : "POST"),
    body: file ? body : JSON.stringify(body),
    headers: file ? {} : { "Content-Type": "application/json" },
    signal,
  });
  if (!r.ok) {
    const e = await r.json().catch(() => ({ detail: r.statusText }));
    throw Error(
      Array.isArray(e.detail)
        ? e.detail.map((x: { msg: string }) => x.msg).join(" · ")
        : e.detail || r.statusText,
    );
  }
  return r;
}
export async function api<T>(
  url: string,
  body?: unknown,
  method?: string,
): Promise<T> {
  return (await request(url, body, method)).json();
}
export async function stream<T>(
  url: string,
  body: unknown,
  progress: (p: Progress) => void,
  signal: AbortSignal,
): Promise<T> {
  const r = await request(url, body, "POST", signal);
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) throw Error("Connection closed before the result arrived.");
      buffer += value;
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop()!;
      for (const frame of frames) {
        const type = frame.match(/^event: (.+)/m)?.[1];
        const raw = frame.match(/^data: (.+)/m)?.[1];
        if (!type || !raw) continue;
        const data = JSON.parse(raw);
        if (type === "failure") throw Error(data.detail);
        if (type === "result") return data;
        progress(data);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}
