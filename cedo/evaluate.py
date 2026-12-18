"""Run frozen synthetic cases sequentially. No expected answers enter Chat."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
import json
from time import perf_counter

from cedo.config import REPO, local_root


def load_cases(split):
    cases = []
    for name in (("dev", "test") if split == "all" else (split,)):
        cases.extend(json.loads((REPO / "evaluation" / f"{name}.json").read_text(encoding="utf-8")))
    return cases


def collect(cases, directory, retrieval_only=False):
    from cedo.chat import Chat
    from cedo.retrieval import Retriever
    directory.mkdir(parents=True, exist_ok=True)
    backend = Retriever(expand=True, rewrite=False) if retrieval_only else Chat()
    for case in cases:
        name = case["case_id"]
        target = directory / f"{name}.json"
        if target.exists():
            continue
        start = perf_counter()
        try:
            if retrieval_only:
                search = backend.search(case["question"])
                result = dict(status=search["status"], retrieved_chunks=[
                    {**m["metadata"], "distance": m["distance"], "rerank_score": m["rerank_score"]}
                    for m in search["matches"]])
            else:
                result = backend.answer(case["question"])
        except Exception as exc:
            result = {"status": "exception", "failure_type": type(exc).__name__}
        elapsed = round(perf_counter()-start, 3)
        row = dict(case_id=name, result=result, elapsed=elapsed)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(target)
        print(name, result["status"], elapsed, flush=True)


def run_id(cases, mode):
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode())
    files = [REPO/"data/manifest.json", *sorted((REPO/"cedo").glob("*.py")),
             *sorted((REPO/"prompts").glob("*.txt"))]
    for file in files:
        if file.name not in {"scoring.py", "evaluate.py", "audit.py"}:
            digest.update(file.read_bytes())
    for setting in ("CEDO_MODEL", "CEDO_REWRITE", "CEDO_HYBRID", "CEDO_TIMEOUT_SECONDS", "CEDO_THREADS", "CEDO_BATCH"):
        digest.update(f"{setting}={os.getenv(setting)}".encode())
    pointer = local_root() / ("storage" if local_root() == REPO else "index") / "active.json"
    if pointer.exists():
        digest.update(pointer.read_bytes())
    return {"mode": mode, "fingerprint": digest.hexdigest(), "cases": [c["case_id"] for c in cases]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "all", "fresh", "validation"], default="dev")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", help="Resume a matching run by directory name")
    parser.add_argument("--report-only", action="store_true", help="Score completed cases from --resume without generation")
    args = parser.parse_args()
    if args.report_only and not args.resume:
        parser.error("Specify --resume RUN_NAME to report existing results")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive.")
    cases = load_cases(args.split)[:args.limit]
    mode = "retrieval" if args.retrieval_only else "chat"
    meta = run_id(cases, mode)
    base = local_root() / "reports" / "evaluation"
    name = args.resume or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + mode
    folder = (base / name).resolve()
    if folder.parent != base.resolve():
        parser.error("Invalid run name")
    marker = folder / "run.json"
    if args.resume:
        if not marker.exists() or json.loads(marker.read_text()) != meta:
            parser.error("Run missing or configuration changed. Start a new run.")
    else:
        folder.mkdir(parents=True)
        marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, flush=True)
    if not args.report_only:
        collect(cases, folder, args.retrieval_only)
    from cedo.scoring import report
    report(folder, cases, mode)


if __name__ == "__main__":
    main()
