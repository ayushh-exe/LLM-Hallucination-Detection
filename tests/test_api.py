from io import BytesIO
import pytest
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject
from backend.store import Store, chunks, MAX_BYTES
from backend import main


@pytest.fixture
def client(tmp_path, monkeypatch, stub):
    # Each TestClient starts an independent loop. Isolate the SSE shutdown event.
    from sse_starlette.sse import AppStatus

    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    monkeypatch.setattr(main, "store", Store(tmp_path))
    monkeypatch.setattr(main, "models", stub)
    monkeypatch.setattr(main, "results", tmp_path)
    monkeypatch.setattr(main, "installed", lambda: ["llama3.2:1b"])
    with TestClient(main.app) as client:
        yield client


def upload(
    client, filename="test.txt", content=b"RAG combines retrieval with generation."
):
    return client.post("/api/documents", files={"file": (filename, content)})


def test_persistence(tmp_path, store, stub, cfg):
    before = Store(tmp_path)
    assert before.index.ntotal == 1
    doc = next(iter(before.docs))
    info = before.put("new.txt", b"replacement", cfg, stub, doc)
    assert info["id"] == doc and Store(tmp_path).rows[0]["text"] == "replacement"
    before.delete(doc)
    assert Store(tmp_path).index.ntotal == 0


def test_compaction(store, stub, cfg):
    other = store.put("b.txt", b"Other", cfg, stub)
    store.delete(next(iter(store.docs)))
    assert store.search(stub.embed(["x"]), 5, 0.3)[0]["doc_id"] == other["id"]


def test_chunking(cfg):
    rows = chunks("a.txt", b"x" * 1200, cfg)
    assert [len(x["text"]) for x in rows] == [512, 512, 304]
    assert all(x["page"] is None for x in rows)


def test_pdf(cfg):
    pdf = PdfWriter()
    for body in (b"Page one", b"Page two"):
        p = pdf.add_blank_page(600, 800)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        p[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 700 Td (" + body + b") Tj ET")
        p[NameObject("/Contents")] = pdf._add_object(stream)
    buf = BytesIO()
    pdf.write(buf)
    r = chunks("doc.pdf", buf.getvalue(), cfg)
    assert [(x["page"], x["text"]) for x in r] == [(1, "Page one"), (2, "Page two")]


def test_docx(cfg):
    doc = Document()
    doc.add_paragraph("A paragraph.")
    doc.add_table(1, 1).cell(0, 0).text = "A table."
    b = BytesIO()
    doc.save(b)
    row = chunks("test.docx", b.getvalue(), cfg)[0]
    assert (
        "A table." in row["text"]
        and "A paragraph." in row["text"]
        and row["page"] is None
    )


@pytest.mark.parametrize(
    "name,raw",
    [
        ("a.txt", b" "),
        ("a.txt", b""),
        ("a.txt", b"\xff"),
        ("a.exe", b"data"),
        ("a.docx", b"bad"),
        ("a.pdf", b"not PDF"),
    ],
)
def test_invalid(client, name, raw):
    assert upload(client, name, raw).status_code == 400


def test_oversize(cfg):
    with pytest.raises(ValueError):
        chunks("x.txt", b"a" * (MAX_BYTES + 1), cfg)


def test_crud(client):
    doc = upload(client).json()
    assert client.get("/api/documents").json() == [doc]
    assert upload(client).status_code == 400
    path = "/api/documents/" + doc["id"]
    assert client.put(path, files={"file": ("b.txt", b"New")}).json()["id"] == doc["id"]
    assert client.delete(path).status_code == 200
    assert client.delete(path).status_code == 404
    assert client.get("/api/health").json()["chunks"] == 0


def test_demo(client):
    for _ in range(2):
        assert len(client.post("/api/demo").json()) == 12


def test_invalid_query(client):
    assert client.post("/api/query", json={"question": " "}).status_code == 422
    assert (
        client.post("/api/query", json={"question": "q", "mode": "bad"}).status_code
        == 422
    )


def test_empty(client):
    assert client.post("/api/query", json={"question": "q"}).json()["abstained"]


def test_models(client):
    assert client.get("/api/models").json()["models"] == ["llama3.2:1b"]


def test_settings(client):
    cfg = client.get("/api/settings/defaults").json()
    assert client.put("/api/settings", json=cfg).json() == cfg
    assert client.put("/api/settings", json={**cfg, "gamma": 0.99}).status_code == 422


def test_retrieve(client):
    upload(client)
    r = client.post("/api/retrieve", json={"question": "RAG?"}).json()
    assert r["accepted"] and r["evidence"][0]["name"] == "test.txt"


def test_manual(client):
    upload(client)
    assert (
        client.post(
            "/api/verify", json={"claim": "RAG combines retrieval with generation."}
        ).json()["groundedness"]
        == 1
    )


def test_origin(client):
    assert (
        client.post(
            "/api/demo", headers={"Origin": "https://other.invalid"}
        ).status_code
        == 403
    )


pair = ['{"answer":"Fact."}', '{"claims":[{"sentence_id":1,"text":"Fact."}]}']


def test_stream(client, stub):
    upload(client)
    stub.outputs = pair.copy()
    r = client.post("/api/query/stream", json={"question": "q"})
    assert r.text.count("event: progress") == 5 and "event: result" in r.text


def test_stream_error(client, stub):
    upload(client)
    assert (
        "event: failure"
        in client.post("/api/query/stream", json={"question": "q"}).text
    )


def test_compare(client, stub):
    upload(client)
    stub.outputs = pair * 4
    r = client.post("/api/compare?audit=true", json={"question": "RAG?"}).json()
    assert [x["post_hoc"] for x in r] == [True, True, False, False]


def test_bench(client, stub):
    assert client.post("/api/evaluate", json={}).status_code == 400
    client.post("/api/demo")
    stub.outputs = pair * 48
    r = client.post("/api/evaluate", json={}).json()
    assert len(r["rows"]) == 48
    assert client.get("/api/results").json()[0]["id"] == r["id"]
    path = "/api/results/" + r["id"]
    assert client.get(path).json() == r
    assert "latency_ms" in client.get(path + "?format=csv").text


def test_experiment_stream(client, stub):
    client.post("/api/demo")
    stub.outputs = pair * 48
    r = client.post("/api/evaluate/stream", json={"split": "validation"})
    assert r.text.count("event: progress") == 16 and "event: result" in r.text


def test_labels_api(client):
    assert "test" in client.post("/api/labels?tune=true").json()
