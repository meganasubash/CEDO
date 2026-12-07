"""Reusable, all-or-nothing corpus ingestion into persistent local embeddings."""

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import time

from cedo.chunking import chunk_document
from cedo.config import BATCH_SIZE, embedding_signature, local_root
from cedo.documents import load_manifest, parse_document
from cedo.embeddings import Embedder
from cedo.store import Store


def save_report(root, report):
    destination = local_root(root) / "reports"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "ingestion_latest.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination / "ingestion_latest.json")
    logdir = local_root(root) / "logs"
    logdir.mkdir(exist_ok=True)
    handler = RotatingFileHandler(logdir / "ingestion.jsonl", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    # Counts/status only in logs: no source text, prompts, secrets, or exception bodies.
    summary = {key: report[key] for key in ["timestamp_utc", "operation", "status", "files_processed",
               "chunks_stored", "chunks_embedded", "skipped_duplicates", "duration_seconds"]}
    summary["failure_count"] = len(report["failures"])
    record = logging.LogRecord("cedo.ingestion", logging.INFO, "", 0, json.dumps(summary), (), None)
    try:
        handler.emit(record)
    finally:
        handler.close()


def ingest(manifest, root=None, rebuild=False):
    start = time.perf_counter()
    root = local_root(root)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "operation": "rebuild" if rebuild else "ingest", "status": "failed",
              "files_processed": 0, "skipped_superseded": 0, "skipped_future": 0,
              "skipped_duplicates": 0, "chunks_embedded": 0, "chunks_stored": 0,
              "failures": [], "warnings": []}
    store = Store(root)
    with store.lock:
        staging = None
        published = False
        try:
            old = store.active()
            if old:
                report["chunks_stored"] = old.count()
                if not rebuild and old.metadata.get("signature") != embedding_signature():
                    raise ValueError("Embedding/chunk configuration changed. Run rebuild before using this index.")
            source_dir, docs = load_manifest(manifest)
            embedder = Embedder(root)
            desired = []
            per_file_ids = []
            for doc in docs:
                if doc["status"] == "superseded":
                    report["skipped_superseded"] += 1
                    continue
                if doc["effective_date"] > datetime.now().date().isoformat():
                    report["skipped_future"] += 1
                    continue
                try:
                    passages, digest = parse_document(source_dir, doc)
                    chunks = chunk_document(doc, passages, digest, embedder.tokenizer)
                    desired.extend(chunks)
                    per_file_ids.append({chunk["id"] for chunk in chunks})
                    report["files_processed"] += 1
                    if doc.get("sha256") and doc["sha256"] != digest:
                        report["warnings"].append(f"{doc['filename']}: content changed from manifest hash; actual bytes indexed.")
                except Exception as exc:
                    report["failures"].append({"file": doc["filename"], "error": str(exc)})
            if report["failures"]:
                raise ValueError("Source validation failed; previous index preserved.")
            # An unchanged ingest never starts ONNX inference or writes a replacement collection.
            existing = old.get(include=["metadatas"]) if old and not rebuild else {"ids": []}
            existing_ids = set(existing["ids"])
            desired_ids = {item["id"] for item in desired}
            if len(desired_ids) != len(desired):
                raise ValueError("Duplicate generated chunk IDs.")
            report["skipped_duplicates"] = sum(ids <= existing_ids for ids in per_file_ids)
            if old is not None and not rebuild and existing_ids == desired_ids:
                report["status"] = "unchanged"
            else:
                staging = store.create_staging()
                for offset in range(0, len(desired), BATCH_SIZE):
                    batch = desired[offset:offset + BATCH_SIZE]
                    reusable = [c["id"] for c in batch if c["id"] in existing_ids]
                    cached = old.get(ids=reusable, include=["embeddings"]) if reusable else {"ids": [], "embeddings": []}
                    vectors = dict(zip(cached["ids"], cached["embeddings"]))
                    fresh = [c for c in batch if c["id"] not in vectors]
                    if fresh:
                        vectors.update(zip([c["id"] for c in fresh], embedder.encode([c["text"] for c in fresh])))
                        report["chunks_embedded"] += len(fresh)
                    staging.add(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                                metadatas=[c["metadata"] for c in batch],
                                embeddings=[list(vectors[c["id"]]) for c in batch])
                if staging.count() != len(desired):
                    raise ValueError("Staged chunk count does not match expected count.")
                store.publish(staging)
                published = True
                report["status"] = "ready" if desired else "empty"
            report["chunks_stored"] = len(desired)
            active_name = staging.name if published else old.name
            try:
                store.remove_inactive(active_name)
            except Exception as exc:
                report["warnings"].append(f"Active index is valid; inactive collection cleanup failed: {exc}")
        except Exception as exc:
            report["failures"].append({"error": str(exc)})
            if staging is not None and not published:
                store.client.delete_collection(staging.name)
        report["duration_seconds"] = round(time.perf_counter() - start, 3)
        save_report(root, report)
    return report
