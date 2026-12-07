"""Retrieve inspectable evidence, without generating answers or claiming sufficiency."""

from datetime import date
import math
import time

from cedo.config import embedding_signature, local_root
from cedo.embeddings import Embedder
from cedo.store import Store

DEFAULT_TOP_K = 5
DEFAULT_MAX_DISTANCE = 0.73  # Development-calibrated candidate filter, not an answerability score.
MAX_QUESTION_CHARS = 1000


class Retriever:
    def __init__(self, root=None):
        self.root = local_root(root)
        self.store = Store(self.root)
        self.embedder = None

    def search(self, question, top_k=DEFAULT_TOP_K, max_distance=DEFAULT_MAX_DISTANCE):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must contain text.")
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError("Question exceeds 1000 characters.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer from 1 to 20.")
        if isinstance(max_distance, bool) or not isinstance(max_distance, (int, float)) or not math.isfinite(max_distance) or not 0 <= max_distance <= 2:
            raise ValueError("max_distance must be finite and between 0 and 2.")
        start = time.perf_counter()
        result = {"status": "empty_index", "top_k": top_k, "max_distance": max_distance,
                  "score_type": "cosine_distance_lower_is_better", "matches": [],
                  "answerability": "not_assessed", "generation_called": False}
        with self.store.lock:
            collection = self.store.active()
            if collection is None:
                result["duration_seconds"] = round(time.perf_counter() - start, 4)
                return result
            if collection.metadata.get("signature") != embedding_signature():
                raise ValueError("Index embedding configuration differs from this runtime; rebuild required.")
            stored = collection.get(include=["metadatas"])
            eligible = [identifier for identifier, metadata in zip(stored["ids"], stored["metadatas"])
                        if metadata["status"] == "current" and metadata["effective_date"] <= date.today().isoformat()]
            if not eligible:
                result["duration_seconds"] = round(time.perf_counter() - start, 4)
                return result
            if self.embedder is None:
                self.embedder = Embedder(self.root)
            if len(self.embedder.tokenizer.encode(question).ids) > 256:
                raise ValueError("Question exceeds the embedding model's 256-token limit.")
            vector = self.embedder.encode([question])[0]
            found = collection.query(query_embeddings=[vector], n_results=min(top_k, len(eligible)),
                                     where={"chunk_id": {"$in": eligible}},
                                     include=["documents", "metadatas", "distances"])
            for identifier, text, metadata, distance in zip(found["ids"][0], found["documents"][0],
                                                            found["metadatas"][0], found["distances"][0]):
                if not math.isfinite(distance):
                    raise ValueError("Vector store returned an invalid distance.")
                if distance <= max_distance:
                    result["matches"].append({"source_label": f"S{len(result['matches']) + 1}",
                                              "chunk_id": identifier, "distance": float(distance),
                                              "text": text, "metadata": metadata})
            result["status"] = "evidence_candidates" if result["matches"] else "no_matching_evidence"
            result["candidates_examined"] = len(found["ids"][0])
            result["filtered_by_distance"] = len(found["ids"][0]) - len(result["matches"])
        result["duration_seconds"] = round(time.perf_counter() - start, 4)
        return result
