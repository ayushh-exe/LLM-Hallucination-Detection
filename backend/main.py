import asyncio, csv, json, io
from uuid import uuid4, UUID
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, Request, HTTPException
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import Field
from typing import Literal
from .assets import REPOS, DATA, ROOT, ready
from .config import Strict, Settings, Mode, MODES, read_settings, save_settings
from .pipeline import PipelineRunner
from .store import Store, MAX_BYTES
from .models import LocalModels, installed
from .evaluation import evaluate, questions, labelled

app = FastAPI(title="Verity · LLM Hallucination Detection", version="1.0")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
store = Store(DATA)
models = LocalModels()
worker = ThreadPoolExecutor(max_workers=1)
results = DATA / "results"
results.mkdir(parents=True, exist_ok=True)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in {"GET", "HEAD"} and request.headers.get("origin"):
        from urllib.parse import urlsplit

        if urlsplit(request.headers["origin"]).hostname not in {
            "localhost",
            "127.0.0.1",
        }:
            return JSONResponse({"detail": "Local requests only"}, 403)
    return await call_next(request)


class Query(Strict):
    question: str = Field(min_length=1, max_length=1200)
    mode: Mode = "verified"


class Manual(Strict):
    claim: str = Field(min_length=1, max_length=1000)
    question: str = Field(default="", max_length=1200)


class Evaluation(Strict):
    split: Literal["all", "validation", "test"] = "all"
    group: str = "All"


def runner():
    return PipelineRunner(store, models, read_settings())


def message(exc):
    return str(exc)[:600] or type(exc).__name__


async def work(fn):
    try:
        return await asyncio.get_running_loop().run_in_executor(worker, fn)
    except KeyError as e:
        raise HTTPException(404, message(e)) from e
    except ValueError as e:
        raise HTTPException(400, message(e)) from e
    except Exception as e:
        raise HTTPException(503, message(e)) from e


def stream(fn):
    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        import threading

        stopped = threading.Event()

        def emit(payload):
            if stopped.is_set():
                raise InterruptedError("Client disconnected")
            loop.call_soon_threadsafe(queue.put_nowait, ("progress", payload))

        def task():
            try:
                out = ("result", fn(emit))
            except Exception as exc:
                out = ("failure", dict(detail=message(exc)))
            if not stopped.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, out)

        future = loop.run_in_executor(worker, task)
        try:
            while True:
                kind, data = await queue.get()
                yield dict(
                    event=kind,
                    data=json.dumps(data, ensure_ascii=False, allow_nan=False),
                )
                if kind != "progress":
                    break
        finally:
            stopped.set()
            future.cancel()

    return EventSourceResponse(events(), ping=10, headers={"X-Accel-Buffering": "no"})


@app.get("/api/health")
def health():
    return dict(status="ok", documents=len(store.docs), chunks=len(store.rows))


@app.get("/api/models")
def model_info():
    names = installed()
    return dict(
        online=names is not None,
        models=names or [],
        selected=read_settings().model,
        encoders={
            key: dict(repo=value[0], ready=ready(key)) for key, value in REPOS.items()
        },
    )


@app.get("/api/settings")
def settings():
    return read_settings()


@app.get("/api/settings/defaults")
def defaults():
    return read_settings(True)


@app.put("/api/settings")
async def update(cfg: Settings):
    await work(lambda: save_settings(cfg))
    return cfg


@app.get("/api/documents")
def docs():
    return list(store.docs.values())


async def put(file, doc_id=None):
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Files must be at most 50 MB.")
    return await work(
        lambda: store.put(file.filename, raw, read_settings(), models, doc_id)
    )


@app.post("/api/documents")
async def upload(file: UploadFile):
    return await put(file)


@app.put("/api/documents/{doc_id}")
async def replace(doc_id: str, file: UploadFile):
    return await put(file, doc_id)


@app.delete("/api/documents/{doc_id}")
async def remove(doc_id: str):
    await work(lambda: store.delete(doc_id))
    return dict(deleted=doc_id)


@app.post("/api/demo")
async def seed():
    def load():
        import hashlib

        cfg = read_settings()
        for p in sorted((ROOT / "demo").glob("*.txt")):
            raw = p.read_bytes()
            if not any(d["digest"] == hashlib.sha256(raw).hexdigest() for d in docs()):
                store.put(p.name, raw, cfg, models)
        return docs()

    return await work(load)


@app.post("/api/retrieve")
async def retrieve(q: Query):
    passages, accepted = await work(lambda: runner().retrieve(q.question, q.mode))
    return dict(evidence=passages, accepted=accepted)


@app.post("/api/query")
async def query(q: Query):
    return await work(lambda: runner().run(q.question, q.mode))


@app.post("/api/query/stream")
async def query_stream(q: Query):
    return stream(lambda emit: runner().run(q.question, q.mode, emit))


@app.post("/api/verify")
async def manual(q: Manual):
    return await work(lambda: runner().run(q.question or q.claim, manual=q.claim))


@app.post("/api/compare")
async def compare(q: Query, audit: bool = False):
    def execute():
        r = runner()
        return [r.run(q.question, m, audit=audit) for m in MODES]

    return await work(execute)


@app.get("/api/datasets")
def datasets():
    return questions()


def experiment(q, emit):
    out = evaluate(runner(), questions(), q.split, emit, q.group)
    out["id"] = str(uuid4())
    tmp = results / (out["id"] + ".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(tmp.with_suffix(".json"))
    return out


@app.post("/api/evaluate")
async def run_experiment(q: Evaluation):
    return await work(lambda: experiment(q, lambda x: None))


@app.post("/api/evaluate/stream")
async def eval_stream(q: Evaluation):
    return stream(lambda emit: experiment(q, emit))


@app.post("/api/labels")
async def test_labels(tune: bool = False):
    return await work(lambda: labelled(models, read_settings(), tune))


@app.get("/api/results")
def history():
    return [
        dict(id=p.stem, created=p.stat().st_mtime)
        for p in sorted(results.glob("*.json"), key=lambda p: -p.stat().st_mtime)
    ]


@app.get("/api/results/{run_id}")
def export(run_id: UUID, format: Literal["csv", "json"] = "json"):
    path = results / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(404, "Run not found")
    data = json.loads(path.read_text())
    if format == "json":
        return data
    buf = io.StringIO()
    writer = None
    for row in data["rows"]:
        flat = {**row, **row["metrics"]}
        del flat["metrics"]
        if writer is None:
            writer = csv.DictWriter(buf, fieldnames=list(flat))
            writer.writeheader()
        writer.writerow(
            {
                k: (
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "-", "+", "@"))
                    else v
                )
                for k, v in flat.items()
            }
        )
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
    )


build = ROOT / "frontend/dist"
if build.is_dir():
    app.mount("/", StaticFiles(directory=build, html=True), name="app")
