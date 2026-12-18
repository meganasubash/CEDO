"""Content-free request logs and task-local model accounting."""
from contextvars import ContextVar
from functools import wraps
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from time import perf_counter
from uuid import uuid4

from filelock import FileLock
from cedo.config import local_root

_current = ContextVar("cedo_request", default=None)


_verified = ContextVar("cedo_verified", default=None)


def once_per_request(check):
    """Reuse a deterministic verification only for identical inputs in one turn."""
    @wraps(check)
    def wrapper(self, source, claim):
        cache = _verified.get()
        if cache is None:
            return check(self, source, claim)
        key = (self, source, claim)
        if key not in cache:
            cache[key] = check(self, source, claim)
        else:
            _current.get()["verification_reuses"] += 1
        return cache[key]
    return wrapper


def model_request(send, payload):
    trace = _current.get()
    if trace is None:
        return send(payload)
    start = perf_counter()
    trace["model_calls"] += 1
    try:
        data = send(payload)
    except Exception:
        trace["model_errors"] += 1
        raise
    finally:
        trace["model_seconds"] += perf_counter() - start
    for name in ("load_duration", "prompt_eval_duration", "eval_duration"):
        if isinstance(data.get(name), int):
            trace[name + "_ns"] += data[name]
    for field, key in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")):
        if type(data.get(key)) is int:
            trace[field] += data[key]
        else:
            trace["usage_incomplete"] = True
    return data


def record_retrieval(seconds, matches):
    trace = _current.get()
    if trace is not None:
        trace["retrieval_seconds"] = round(seconds, 4)
        trace["candidates"] = [
            {k: m.get(k) for k in ("distance", "rerank_score")} for m in matches
        ]


def _write(root, trace):
    directory = local_root(root) / "logs"
    directory.mkdir(exist_ok=True)
    path = directory / "queries.jsonl"
    with FileLock(str(path) + ".lock", timeout=1):
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        try:
            handler.emit(logging.LogRecord("cedo.query", logging.INFO, "", 0,
                                          json.dumps(trace, allow_nan=False), (), None))
        finally:
            handler.close()


def observed(root, operation, *, channel="chat"):
    start = perf_counter()
    trace = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), request_id=uuid4().hex,
                 channel=channel, status="exception", scope=None, citations=0, model_calls=0,
                 load_duration_ns=0, prompt_eval_duration_ns=0, eval_duration_ns=0, verification_reuses=0,
                 model_errors=0, model_seconds=0., prompt_tokens=0, completion_tokens=0,
                 usage_incomplete=False, retrieval_seconds=None, candidates=[])
    token = _current.set(trace)
    verification_token = _verified.set({})
    try:
        result = operation()
        result["request_id"] = trace["request_id"]
        trace.update(status=result["status"], scope=result.get("scope"),
                     citations=len(result.get("citations", [])))
        result["telemetry"] = trace
        return result
    finally:
        _verified.reset(verification_token)
        _current.reset(token)
        trace["duration_seconds"] = round(perf_counter() - start, 4)
        trace["model_seconds"] = round(trace["model_seconds"], 4)
        try:
            _write(root, trace)
        except (OSError, ValueError, TypeError, TimeoutError):
            logging.getLogger(__name__).warning("Local query metrics unavailable.")
