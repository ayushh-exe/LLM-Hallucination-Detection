from typing import Literal, Annotated
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .assets import ROOT, DATA

Mode = Literal["standard", "reranked", "verified", "corrected"]
MODES = ("standard", "reranked", "verified", "corrected")
Unit = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Settings(Strict):
    model: str = Field(min_length=1, max_length=140, pattern=r"^[\w./:-]+$")
    chunk_size: int = Field(ge=128, le=1024)
    overlap: int = Field(ge=0)
    dense_k: int = Field(ge=1, le=50)
    rerank_k: int = Field(ge=1, le=10)
    similarity: Unit
    min_rerank: float
    temperature: Unit
    alpha: Unit
    beta: Unit
    gamma: Unit
    support: Unit
    contradiction: Unit
    min_evidence: Unit
    grounding: Unit
    loops: int = Field(ge=0, le=2)
    dense_only_standard: bool
    sentence_nli: bool
    filter_negative: bool

    @model_validator(mode="after")
    def check(self):
        if abs(self.alpha + self.beta + self.gamma - 1) > 1e-6:
            raise ValueError("Weights must total 1")
        if self.overlap >= self.chunk_size or self.dense_k < self.rerank_k:
            raise ValueError(
                "Overlap must be smaller than chunk size. Dense K must be at least rerank K."
            )
        if (
            "cloud" in self.model.lower()
            or self.model.startswith((".", "/"))
            or ".." in self.model
        ):
            raise ValueError("Choose a local model.")
        return self


def read_settings(defaults=False):
    file = DATA / "settings.yaml"
    if defaults or not file.exists():
        file = ROOT / "config.yaml"
    return Settings(**yaml.safe_load(file.read_text()))


def save_settings(settings):
    DATA.mkdir(parents=True, exist_ok=True)
    temp = DATA / ".settings.tmp"
    temp.write_text(yaml.safe_dump(settings.model_dump()))
    temp.replace(DATA / "settings.yaml")
