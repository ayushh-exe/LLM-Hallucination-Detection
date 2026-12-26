"""One transactional snapshot keeps FAISS row numbers and source metadata aligned."""

import json, sqlite3, hashlib
from contextlib import closing
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from docx import Document
from pypdf import PdfReader

MAX_BYTES = 50 * 1024**2


def chunks(name, raw, cfg):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Choose a non-empty file up to 50 MB.")
    ext = Path(name).suffix.lower()
    if ext not in {".pdf", ".txt", ".docx"}:
        raise ValueError("Only PDF, DOCX and TXT are supported.")
    try:
        if ext == ".pdf":
            pages = [
                (i, p.extract_text() or "")
                for i, p in enumerate(PdfReader(BytesIO(raw)).pages, 1)
            ]
        elif ext == ".docx":
            with ZipFile(BytesIO(raw)) as archive:
                if sum(m.file_size for m in archive.infolist()) > 200 * 1024**2:
                    raise ValueError("Expanded DOCX too large")
            doc = Document(BytesIO(raw))
            text = [p.text for p in doc.paragraphs]
            text += [
                " | ".join(c.text for c in row.cells)
                for t in doc.tables
                for row in t.rows
            ]
            pages = [(None, "\n".join(text))]
        else:
            pages = [(None, raw.decode("utf-8-sig"))]
    except Exception as e:
        raise ValueError(
            "Unreadable file. Use a text PDF, valid DOCX or UTF-8 TXT."
        ) from e
    split = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size, chunk_overlap=cfg.overlap
    )
    rows = [
        {"page": page, "text": part}
        for page, text in pages
        for part in split.split_text(text)
    ]
    if not rows:
        raise ValueError("No readable text. Scanned PDFs require OCR first.")
    return rows


class Store:
    def __init__(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        self.path = folder / "index.sqlite"
        self.index = faiss.IndexFlatIP(384)
        self.docs, self.rows = {}, []
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY, docs TEXT, rows TEXT, vectors BLOB)"
            )
            rec = db.execute(
                "SELECT docs,rows,vectors FROM snapshot WHERE id=1"
            ).fetchone()
            if rec:
                self.docs, self.rows = json.loads(rec[0]), json.loads(rec[1])
                self.index = faiss.deserialize_index(
                    np.frombuffer(rec[2], dtype="uint8").copy()
                )
                if self.index.ntotal != len(self.rows):
                    raise RuntimeError("Index/metadata mismatch")

    def commit(self, docs, rows, index):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO snapshot VALUES (1,?,?,?)",
                (
                    json.dumps(docs),
                    json.dumps(rows),
                    faiss.serialize_index(index).tobytes(),
                ),
            )
        self.docs, self.rows, self.index = docs, rows, index

    def compact(self, doc_id):
        if doc_id not in self.docs:
            raise KeyError("Unknown document")
        tombstones = {i for i, r in enumerate(self.rows) if r["doc_id"] == doc_id}
        keep = [i for i in range(len(self.rows)) if i not in tombstones]
        index = faiss.IndexFlatIP(384)
        if keep:
            index.add(self.index.reconstruct_n(0, self.index.ntotal)[keep])
        return [self.rows[i] for i in keep], index

    def delete(self, doc_id):
        rows, index = self.compact(doc_id)
        self.commit({k: v for k, v in self.docs.items() if k != doc_id}, rows, index)

    def put(self, name, raw, cfg, models, replace=None):
        name = Path(name or "file").name
        digest = hashlib.sha256(raw).hexdigest()
        if replace and replace not in self.docs:
            raise KeyError("Unknown document")
        for k, v in self.docs.items():
            if k != replace and v["digest"] == digest:
                raise ValueError("Already indexed as " + v["name"])
        new = chunks(name, raw, cfg)
        vecs = models.embed([p["text"] for p in new])
        doc_id = replace or uuid4().hex
        for i, r in enumerate(new):
            r.update(
                doc_id=doc_id,
                name=name,
                chunk_id=f"{doc_id}:{digest[:12]}:{i + 1}",
                number=i + 1,
            )
        rows, index = (
            self.compact(replace)
            if replace
            else (list(self.rows), faiss.clone_index(self.index))
        )
        index.add(vecs)
        info = dict(
            id=doc_id,
            name=name,
            size=len(raw),
            chunks=len(new),
            digest=digest,
            chunk_size=cfg.chunk_size,
            overlap=cfg.overlap,
        )
        self.commit({**self.docs, doc_id: info}, rows + new, index)
        return info

    def search(self, vec, k, minimum):
        if not self.rows:
            return []
        scores, ids = self.index.search(vec, min(k, len(self.rows)))
        return [
            dict(self.rows[i], similarity=float(s))
            for s, i in zip(scores[0], ids[0])
            if i >= 0 and s >= minimum
        ]
