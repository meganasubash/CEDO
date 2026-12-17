"""Versioned local Chroma collections with an atomic active-index pointer."""

import json
import os
import re
import uuid

from filelock import FileLock

from cedo.config import REPO, embedding_signature, local_root


class Store:
    def __init__(self, root=None):
        import chromadb
        from chromadb.config import Settings
        runtime = local_root(root)
        self.directory = runtime / ("storage" if runtime == REPO else "index")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pointer = self.directory / "active.json"
        self.lock = FileLock(str(self.directory / "ingestion.lock"), timeout=5)
        self.client = chromadb.PersistentClient(path=str(self.directory / "chroma-0.6"),
                                                settings=Settings(anonymized_telemetry=False))

    def active(self):
        if not self.pointer.exists():
            return None
        name = json.loads(self.pointer.read_text(encoding="utf-8"))["collection"]
        if not re.fullmatch(r"cedo_[a-f0-9]{32}", name):
            raise ValueError("Invalid active-index pointer.")
        return self.client.get_collection(name, embedding_function=None)

    def create_staging(self):
        return self.client.create_collection("cedo_" + uuid.uuid4().hex, embedding_function=None,
                                             metadata={"signature": embedding_signature(),
                                                       "hnsw:space": "cosine", "hnsw:num_threads": 1})

    def publish(self, collection):
        temporary = self.directory / "active.json.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump({"collection": collection.name, "signature": embedding_signature()}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.pointer)

    def remove_inactive(self, active_name):
        # Restrict cleanup to this application's collection namespace; no filesystem deletion.
        for name in self.client.list_collections():
            if re.fullmatch(r"cedo_[a-f0-9]{32}", name) and name != active_name:
                self.client.delete_collection(name)

    def status(self):
        with self.lock:
            active = self.active()
            if active is None:
                return {"status": "empty", "documents": 0, "chunks": 0, "path": str(self.directory)}
            data = active.get(include=["metadatas"])
            return {"status": "ready" if active.count() else "empty", "chunks": active.count(),
                    "documents": len({m['document_id'] for m in data['metadatas']}),
                    "path": str(self.directory), "signature": active.metadata["signature"],
                    "compatible": active.metadata["signature"] == embedding_signature()}
