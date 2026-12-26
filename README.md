<div align="center">

# Verity

**Claim-level hallucination detection for local RAG**

Ask a question. Inspect each claim. Trace the verdict back to the passage that produced it.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-087F69?logo=fastapi&logoColor=white)](backend/main.py)
[![React and TypeScript](https://img.shields.io/badge/React-TypeScript-2563A5?logo=react&logoColor=white)](frontend/src)
[![Local inference](https://img.shields.io/badge/Ollama-Local%20inference-183638?logo=ollama&logoColor=white)](backend/models.py)
[![FAISS](https://img.shields.io/badge/FAISS-384%20dimensions-6554A4)](backend/store.py)

[Quick start](#quick-start) · [Architecture](#architecture) · [Verification](#verification) · [Results](#results) · [API](#api) · [Development](#development)

</div>

Verity is a local research application that checks a language model’s answers against your documents. It retrieves passages, generates an answer with Ollama, breaks the answer into factual claims and checks each claim using natural language inference (NLI). You can inspect the evidence, compare four retrieval-augmented generation (RAG) pipelines and see what changed after a correction.

## One answer, two verdicts

> **Question** — What does RAG combine?  
> **Answer** — Document retrieval with text generation.

The [source document](demo/rag.txt) explicitly supports this answer. In a [recorded experiment](experiments/local-run.json), the same extracted claim received different verdicts as the evidence changed.

| Run | What the verifier saw | Verdict |
| --- | --- | --- |
| Standard RAG, audited after generation | A supporting passage from the smaller candidate pool | 🟢 **Supported** |
| Verified RAG | Supporting evidence plus a second passage the model judged contradictory | 🔴 **Contradicted** |
| Replay with low-relevance passages excluded | The same claim checked against a narrower evidence set | 🟢 **Supported** |

The wording never changed. The verifier's decision did. In **Claim details**, you can inspect each passage alongside its relevance score, NLI probabilities and decision rule. That makes it possible to investigate whether the generator, the retriever or the verifier made the mistake.

## Quick start

You need **Python 3.11**, **Node.js 20+** with npm, **Git** and [Ollama](https://ollama.com/download). The commands below use Bash on macOS or Linux. Start Ollama first. On macOS, opening the desktop app is sufficient.

```bash
git clone https://github.com/ayushh-exe/LLM-Hallucination-Detection.git
cd LLM-Hallucination-Detection

ollama pull llama3.2:1b
bash scripts/setup.sh
bash scripts/start.sh
```

Open **[Verity on localhost](http://127.0.0.1:8000)**. On subsequent launches, run only `bash scripts/start.sh` with Ollama running.

The [setup script](scripts/setup.sh) creates a virtual environment, installs dependencies, builds the React app, downloads three pinned model checkpoints and runs the backend tests. The initial setup requires internet access. Once the models are available, document processing and inference run locally without a hosted LLM API key.

### Try it with the demo corpus

1. In **Chat & verify**, select **Load demo files**. This indexes 12 short documents.
2. Choose **Verified RAG** and ask **What are the three NLI labels?** Compare the answer with [the source](demo/nli.txt).
3. Click a highlighted sentence or a row in **Claim breakdown**. Select different evidence pairs to compare entailment, neutrality and contradiction.
4. Switch to **Check a claim** and enter **BGE-small-en-v1.5 produces 512-dimensional vectors.** The [reference passage](demo/encoder.txt) specifies 384 dimensions. This checks the verifier independently of answer generation.
5. Ask **What is the capital of Mars?** in question mode to test whether the system abstains when the demo corpus lacks an answer.

<details>
<summary><strong>Running on port 8001, troubleshooting and Docker</strong></summary>

If another app uses port 8000, start Verity from the project root with the following command and open [localhost on port 8001](http://127.0.0.1:8001).

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --workers 1
```

| Symptom | What to check |
| --- | --- |
| Port 11434 is in use | Run `ollama list`. If it returns your models, the Ollama service is already running. |
| Browser shows a 404 at the root | Check the port and confirm `frontend/dist/index.html` exists. Run `make build` and restart the backend. |
| A model download was interrupted | Run `make models` with internet access, then restart. |
| No text found in a PDF | Run OCR on the scanned document before uploading. |
| Correct text gets a conflicting verdict | Inspect both citations. Try the relevance filter in Settings and rerun the same question. |

**Docker Desktop** — Populate `models/` first, keep Ollama running on the host and start `docker compose up --build`. The [Compose configuration](compose.yaml) mounts local models read-only and reaches Ollama through `host.docker.internal:11434`. Stop the native API before starting the container against the same index.

</details>

## Architecture

The Python [PipelineRunner](backend/pipeline.py) controls retrieval, model calls, validation, timing and correction. FastAPI streams stage updates to React using Server-Sent Events (SSE).

```mermaid
flowchart TD
    D["PDF · DOCX · TXT"] --> I["Split text and embed with BGE"]
    I --> F["FAISS index and source metadata"]
    Q["Question"] --> R["Dense retrieval · up to 10 chunks"]
    F --> R
    R --> K["MiniLM reranking · keep up to 5"]
    K --> G{"Enough evidence?"}
    G -->|No| A["Abstain"]
    G -->|Yes| L["Generate with Ollama"]
    L --> E["Extract and validate claims"]
    E --> V["Score each claim against the evidence"]
    V --> C{"Eligible for correction?"}
    C -->|Yes| T["Revise from verified passages"]
    T --> E
    C -->|No| O["Show verdicts, citations and timings"]
```

| Component | Implementation | Role |
| --- | --- | --- |
| Document processing | pypdf, python-docx, LangChain text splitters | Read English PDF, DOCX and UTF-8 TXT files up to 50 MiB each. Preserve physical PDF page numbers. |
| Retrieval | [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), FAISS, SQLite | Embed 512-character chunks with up to 64 characters of overlap. Persist normalized 384-dimensional vectors and source metadata. |
| Reranking | [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Score query–passage pairs and stop generation when evidence is too weak. |
| Generation | Ollama, `llama3.2:1b`, Pydantic | Generate an answer, extract claims with sentence IDs and optionally revise a draft. |
| Verification | [NLI DeBERTa-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base), PyTorch | Estimate whether each passage entails, contradicts or is neutral toward a claim. |
| Interface | React, TypeScript, Vite, Tailwind CSS, Recharts | Stream progress, highlight claims, inspect citations, compare runs and export results. |

**Local storage.** The app stores document text and vectors in `data/index.sqlite`, settings in `data/settings.yaml` and completed evaluation runs in `data/results/`. These files are unencrypted. Keep them out of version control and review exported answers before sharing them.

## Verification

For each claim, Verity treats a retrieved passage as the **premise** and the claim as the **hypothesis**. It combines cosine similarity, the probability of entailment and the passage's one-based rank.

$$
V(c,e) = 0.20\,S(c,e) + 0.65\,P(\mathrm{entailment} \mid e,c) + \frac{0.15}{\sqrt{\mathrm{rank}(e)}}
$$

A passage qualifies as supporting evidence when **both** entailment and the hybrid score reach 0.60. Contradicting evidence requires cosine similarity of at least 0.20 and contradiction probability of at least 0.50. The [verifier](backend/verify.py) applies the following rules in order.

| Priority | Evidence | Verdict |
| --- | --- | --- |
| 1 | One passage supports the claim and a different passage contradicts it | 🔴 **Contradicted** with both citations and a conflict flag |
| 2 | At least one passage supports the claim | 🟢 **Supported** |
| 3 | A relevant passage contradicts the claim and maximum entailment is below 0.60 | 🔴 **Contradicted** |
| 4 | No earlier rule applies | 🟡 **Unsupported** |

**Groundedness** is the fraction of scored claims marked supported. The displayed **hallucination rate** counts unsupported and contradicted claims together. For example, two supported claims and one unsupported claim give 66.7% groundedness and 33.3% hallucination. If no claims are scored, both metrics are undefined.

> [!IMPORTANT]
> **Unsupported means the verifier found insufficient support.** A correct statement can still receive this label. Check the source passage before interpreting a high hallucination rate as evidence that an answer is false.

### Four modes, one question

| Mode | Candidate pool → evidence | Verification | Revision |
| --- | --- | --- | --- |
| Standard RAG | 5 → 5 | Optional post-hoc audit | None |
| Reranked RAG | 10 → 5 | Optional post-hoc audit | None |
| Verified RAG | 10 → 5 | In the pipeline | None |
| Self-correcting RAG | 10 → 5 | After each draft | Up to two revisions |

By default, **Standard RAG also reranks** its five candidates. The first two modes therefore compare candidate pool sizes. To isolate the effect of reranking, enable `dense_only_standard` in Settings.

In self-correcting mode, groundedness below 0.80 triggers revision only if at least one verified passage is available. The model receives the rejected claims and verified passages, then the system checks the revised answer again. The UI retains earlier drafts and displays word-level changes.

<details>
<summary><strong>Retrieval thresholds, extraction failures and experimental settings</strong></summary>

- **Retrieval gate.** FAISS uses exact inner-product search on normalized vectors. Candidates below cosine 0.30 are discarded. In reranked modes, a best logit below 0.0 triggers abstention before generation.
- **Generation.** The default temperature is 0.1. Null, malformed or truncated generations return an insufficient-evidence message. Corrections use temperature 0.0.
- **Extraction.** UTF-16 offsets map claims back to the browser's text spans. Invalid JSON or incomplete sentence-ID coverage sets `claim_extraction_status` to `failed` and leaves the draft unscored.
- **Sentence-level NLI.** Enable `sentence_nli` to test individual sentences within a passage. This changes the NLI inputs and may increase inference time.
- **Relevance filter.** Enable `filter_negative` to exclude passages below `min_rerank` during verification. With the default gate alone, a single strong passage can admit several weak ones.

See [config.yaml](config.yaml) for defaults. Settings saved through the UI take precedence. Changes to chunk size or overlap apply when a document is added or replaced.

</details>

## Results

### Original project study

The December 2026 progress report evaluated **12 curated questions** on a MacBook Air M2 with 8 GiB of unified memory. The corpus contained 13 documents and 238 chunks, including duplicate test files. The team wrote five HotpotQA-style, four Natural Questions-style and three TriviaQA-style questions. None came from the official benchmark splits.

| Configuration | Recall@5 ↑ | Token F1 ↑ | Groundedness ↑ | Mean latency ↓ |
| --- | ---: | ---: | ---: | ---: |
| Standard RAG | 0.9167 | 0.5477 | 0.2000 | 1.60 s |
| Reranked RAG | 1.0000 | **0.6056** | 0.3833 | **1.10 s** |
| Verified RAG | 1.0000 | 0.5639 | 0.3833 | 3.50 s |
| Self-correcting RAG | 1.0000 | 0.2972 | **0.4037** | 16.07 s |

*Source — Project MP2026CSE57, progress report dated 11 December 2026, Table 5.1, page 19. Each configuration ran once per question. Baseline groundedness came from post-hoc audits. The groundedness means cover the 10 questions with scored claims.*

**What changed?** The larger retrieval pool found the gold evidence for one additional question. Compared with Verified RAG, self-correction gained 2.04 percentage points of groundedness but took about 4.6 times as long and reduced token F1. On this small sample, the most grounded mode also had the lowest answer overlap with the references.

### Reproduce a separate experiment from this repository

The [bundled run](experiments/local-run.json) uses a different 12-document corpus and a Linux CPU. Its 48 runs cover [12 demo questions](benchmarks/demo.json) across four modes. Keep these measurements separate from the Mac study above.

In the saved Verified RAG run, retrieval found a gold source for all 12 questions. The verifier still marked **zero of 11 scored answers** as fully supported. One query abstained. Replaying those same extracted claims with the relevance filter enabled raised mean groundedness from **0.0000 to 0.6364**. This isolates a change in verifier behavior. It does not establish an improvement in factual accuracy.

```bash
# Re-score the saved claims without generating new answers
.venv/bin/python -m scripts.replay

# Generate fresh answers for all four modes in a disposable index
.venv/bin/python -m scripts.benchmark benchmarks/demo.json \
  --corpus demo --split all --limit 12 --out data/demo-run-01.json
```

Use a new output filename for each run. The CLI refuses to overwrite previous results. In the browser, **Evaluation & benchmarks** also supports split selection, charts, run history and CSV or JSON export.

<details>
<summary><strong>How to interpret the metrics</strong></summary>

- **Recall@K** counts questions for which at least one reference source appears in the first K results. **MRR** averages the reciprocal rank of the first matching source.
- **Exact Match and token F1** compare normalized answers against reference aliases. A longer correct explanation can score poorly on a short-answer task.
- **Citation precision** checks whether cited passages match reference sources. A matching filename alone cannot establish that the passage entails a claim.
- **Latency** excludes post-hoc auditing for baseline comparisons. The exported `total_ms` also includes the audit.
- **Tune and test** searches verification weights and thresholds using six labelled validation pairs, then checks six held-out pairs from [labels.json](benchmarks/labels.json). These controlled examples are separate from generated-answer evaluation.

</details>

## API

With the server running, open the [interactive API](http://127.0.0.1:8000/docs) or [OpenAPI schema](http://127.0.0.1:8000/openapi.json). To stream a verified answer from the terminal, run the following after loading the demo files.

```bash
BASE_URL=http://127.0.0.1:8000
curl -N "$BASE_URL/api/query/stream" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does RAG combine?","mode":"verified"}'
```

The stream emits `progress` events followed by `result` or `failure`. For a single JSON response, use `/api/query` with the same body.

| Task | Endpoint |
| --- | --- |
| Check the service and installed models | `GET /api/health` · `GET /api/models` |
| Upload or list documents | `POST /api/documents` with multipart field `file` · `GET /api/documents` |
| Replace or delete a document | `PUT /api/documents/{doc_id}` · `DELETE /api/documents/{doc_id}` |
| Inspect retrieval or check one claim | `POST /api/retrieve` · `POST /api/verify` |
| Compare all four modes with baseline audits | `POST /api/compare?audit=true` |
| Run an evaluation or export results | `POST /api/evaluate/stream` · `GET /api/results/{run_id}?format=csv` |

## Development

Run commands from the repository root after setup. Use separate terminals for the two development servers and stop the production server first.

| Command | Purpose |
| --- | --- |
| `make dev-api` | Start FastAPI with automatic reload on port 8000 |
| `make dev-web` | Start Vite with the API proxy |
| `make test` | Run the offline pytest suite with deterministic model substitutes |
| `make smoke` | Exercise the real encoders and Ollama on a temporary demo index |
| `make build` | Type-check and rebuild the production frontend |

The project includes **84 automated tests** covering ingestion, retrieval, scoring rules, correction, API behavior and evaluation. Run the smoke test separately to exercise the actual models.

### Code map

| Where to look | What to inspect |
| --- | --- |
| [Store](backend/store.py) · [Models](backend/models.py) · [Assets](backend/assets.py) | Chunking, vector persistence, inference and checkpoint revisions |
| [Pipeline](backend/pipeline.py) · [Verifier](backend/verify.py) | Prompts, evidence selection, verdict rules, citations and correction |
| [API](backend/main.py) · [Evaluation](backend/evaluation.py) | Streaming, experiment orchestration and metric definitions |
| [Frontend](frontend/src) · [Claim inspector](frontend/src/Report.tsx) | React screens, answer highlights and evidence inspection |
| [Tests](tests) · [Scripts](scripts) | Regression tests, installation, smoke tests and benchmark tools |

### Known limitations and next steps

- **Lists can lose claims.** The current schema allows at most three claims for a non-compact single sentence. A long skills list may receive a score that covers only part of the answer. List-aware extraction and item-level highlighting are priorities.
- **Relevant text can still be misclassified.** Dense multi-topic passages and short fragments can yield false contradictions or neutral verdicts. Compare the full passage with the sentence-level option.
- **Correction inherits verifier errors.** A wrong verdict can cause the model to discard a correct fact. Inspect the original and revised drafts together.
- **Evaluation needs broader coverage.** The next study should use larger public QA samples, independently annotated generated claims and human checks of citation support.

---

## Project team

**Evidence-Grounded Retrieval-Augmented Generation with Claim-Level Hallucination Detection using Ollama-Based Large Language Models and Natural Language Inference**

B.Tech. in Computer Science and Engineering · Graphic Era Deemed to be University, Dehradun · 2026–27

**Team MP2026CSE57** · Nandan Garg · Pranav Bansal · Ayush Juyal · Avish Pradhan  
**Faculty guide** · Dr. Shailendra Narayan Singh, Professor
