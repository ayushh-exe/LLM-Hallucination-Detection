import os, tempfile
import numpy as np
import pytest

_here = tempfile.TemporaryDirectory()
os.environ["DATA_DIR"] = _here.name
from backend.config import read_settings
from backend.store import Store


class Stub:
    def __init__(self):
        self.outputs = []
        self.calls = []
        self.logit = 3
        self.labels = []

    def embed(self, texts):
        a = np.zeros((len(texts), 384), dtype="float32")
        a[:, 0] = 1
        return a

    def rank(self, q, texts):
        return [self.logit] * len(texts)

    def nli(self, pairs):
        for _ in pairs:
            kind = self.labels.pop(0) if self.labels else "entailment"
            yield {
                k: float(k == kind) for k in ["entailment", "neutral", "contradiction"]
            }

    def generate(self, model, prompt, schema, temperature):
        self.calls.append((prompt, temperature))
        return self.outputs.pop(0)


@pytest.fixture
def cfg():
    return read_settings(True)


@pytest.fixture
def stub():
    return Stub()


@pytest.fixture
def store(tmp_path, stub, cfg):
    s = Store(tmp_path)
    s.put("a.txt", b"RAG combines retrieval and generation.", cfg, stub)
    return s
