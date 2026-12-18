"""Public schemas and read-only summaries for CEDO's local HTTP service."""
import json
import math
from collections import Counter, deque
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cedo.config import local_root


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Turn(StrictInput):
    scope: Literal["company", "general", "unclear"]
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=2000)


class ChatRequest(StrictInput):
    question: str = Field(min_length=1, max_length=1000, examples=["How do I request annual leave?"])
    history: list[Turn] = Field(default_factory=list, max_length=4, examples=[[]])

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Blank question")
        return value


class Citation(BaseModel):
    source_label: str
    title: str
    location: str
    filename: str
    version: str
    document_id: str
    supporting_passage: str


class ChatResponse(BaseModel):
    request_id: str
    status: str
    scope: Literal["company", "general", "unclear"] | None = None
    answer: str
    citations: list[Citation]


class Error(BaseModel):
    code: str
    error: str


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = "1.0.0"


class IndexStatus(BaseModel):
    status: str
    documents: int
    chunks: int
    compatible: bool | None = None


class Document(BaseModel):
    document_id: str
    title: str
    filename: str
    version: str
    authoritative: bool = True
    chunks: int = 0


class Inventory(BaseModel):
    documents: list[Document]


def inventory(store):
    """Read metadata only, under the same publication lock as index status."""
    docs = {}
    with store.lock:
        collection = store.active()
        if collection is not None:
            for meta in collection.get(include=["metadatas"])["metadatas"]:
                key = meta["document_id"]
                if key not in docs:
                    docs[key] = Document.model_validate(meta)
                docs[key].chunks += 1
    return Inventory(documents=[docs[k] for k in sorted(docs)])


class Metrics(BaseModel):
    requests: int
    status_counts: dict[str, int]
    mean_seconds: float | None
    p95_seconds: float | None
    model_errors: int
    prompt_tokens: int
    completion_tokens: int
    incomplete_usage: int


def metrics(root):
    """Aggregate the last 1,000 complete records, including rotated query logs."""
    logs = local_root(root) / "logs"
    window = deque(maxlen=1000)
    counters = ("model_errors", "prompt_tokens", "completion_tokens")
    for suffix in (".2", ".1", ""):
        try:
            with (logs / ("queries.jsonl" + suffix)).open("rb") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        duration = row["duration_seconds"]
                        status = row["status"]
                        if (not isinstance(status, str) or type(duration) not in (int, float)
                                or not math.isfinite(duration) or duration < 0):
                            continue
                        values = [row.get(k, 0) for k in counters]
                        if any(type(v) is not int or v < 0 for v in values):
                            continue
                        window.append((duration, status, *values, bool(row.get("usage_incomplete"))))
                    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                        continue
        except FileNotFoundError:
            continue
    durations = sorted(r[0] for r in window)
    return Metrics(requests=len(window), status_counts=Counter(r[1] for r in window),
                   mean_seconds=round(mean(durations), 4) if window else None,
                   p95_seconds=durations[math.ceil(.95 * len(window)) - 1] if window else None,
                   model_errors=sum(r[2] for r in window), prompt_tokens=sum(r[3] for r in window),
                   completion_tokens=sum(r[4] for r in window), incomplete_usage=sum(r[5] for r in window))
