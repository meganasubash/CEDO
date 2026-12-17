"""Retrieve inspectable evidence, without generating answers or claiming sufficiency."""

from datetime import date
from itertools import zip_longest
import math
import os
import time

from cedo.config import embedding_signature, local_root
from cedo.embeddings import Embedder
from cedo.store import Store
from cedo.hybrid import BM25, fuse
from cedo.reranking import Reranker
from cedo.rewriting import rewrite_query
from cedo.guardrails import safe_source, risk

DEFAULT_TOP_K = 5
DEFAULT_MAX_DISTANCE = 2.0
CANDIDATE_COUNT = 15
MIN_RERANK_SCORE = -10.5
# Rewritten queries can drift. Require a stronger leading match on retry.
MIN_REWRITE_SCORE = -8.0
MAX_QUESTION_CHARS = 1000


def body_lines(match):
    meta = match["metadata"]
    lines = match["text"].split("\n", 2)[-1].splitlines()
    if meta.get("page"):
        # A PDF can repeat its title between a banner and a metadata line.
        # Dropping just the title would splice disjoint excerpts together.
        for i, line in enumerate(lines[:4]):
            if (line.strip() == meta["title"] and i + 1 < len(lines)
                    and meta.get("document_id") and meta.get("effective_date")
                    and meta["document_id"] in lines[i + 1]
                    and meta["effective_date"] in lines[i + 1]):
                lines = lines[i + 2:]
                break
        return [line.strip() for line in lines if line.strip()]
    lines = [line.strip() for line in lines if line.strip() and line.strip() != meta["title"]]
    if meta.get("section") == meta["title"] and not meta.get("record_id"):
        # Identify a leading block of key/value metadata by its actual values.
        # Keep any prose following the block, even under an identical title.
        values = {str(v).strip() for v in meta.values()}
        for start in (0, 1):
            end = start
            while end < len(lines):
                key, sep, value = lines[end].partition(":")
                if not key or not sep or value.strip() not in values:
                    break
                end += 1
            if end - start >= 3:
                return lines[:start] + lines[end:] if end < len(lines) else []
    return lines


def has_content(match):
    return bool(body_lines(match))


class Retriever:
    def __init__(self, root=None, *, hybrid=None, rewrite=None, expand=False):
        self.root = local_root(root)
        self.store = Store(self.root)
        self.embedder = None
        self.reranker = None
        self.hybrid = os.getenv("CEDO_HYBRID", "0") == "1" if hybrid is None else hybrid
        self.rewrite = os.getenv("CEDO_REWRITE", "0") == "1" if rewrite is None else rewrite
        self.keyword_index = None
        self.snapshot = None
        self.expand = expand
        self.index_key = None
        self.eligible = []
        self.by_document = {}

    def search(self, question, top_k=DEFAULT_TOP_K, max_distance=DEFAULT_MAX_DISTANCE):
        start = time.perf_counter()
        result = self._search(question, top_k, max_distance)
        if risk(question) or not self.rewrite or result["status"] != "no_matching_evidence":
            return result

        # The first search has released the index lock before Ollama runs.
        alternative, status = rewrite_query(question.strip())
        if alternative and len(self.embedder.tokenizer.encode(alternative).ids) <= 256:
            retry = self._search(alternative, top_k, max_distance)
            if retry["matches"] and retry["matches"][0]["rerank_score"] >= MIN_REWRITE_SCORE:
                result = retry
            else:
                status = "no_strong_match"
            result["search_query"] = alternative
        elif alternative:
            status = "too_long"
        result["generation_called"] = True
        result["rewrite_status"] = status
        result["duration_seconds"] = round(time.perf_counter() - start, 4)
        return result

    def search_parts(self, question, searches, *, top_k, max_distance):
        """Keep original matches and interleave unique hits from each subquery."""
        start = time.perf_counter()
        result = self._search(question, top_k, max_distance)
        if result["status"] == "empty_index":
            return result
        groups = [result["matches"]]
        for part in searches[:3]:
            if len(self.embedder.tokenizer.encode(part).ids) > 256:
                continue
            other = self._search(part, top_k, max_distance)
            if other.get("snapshot_id") != result.get("snapshot_id"):
                return self.search(question, top_k, max_distance)
            groups.append(other["matches"])
        # Scores from different questions are not comparable. Verify newly
        # introduced passages against the original intent before merging them.
        original = {hit["chunk_id"]: hit for hit in groups[0]}
        extra = {hit["chunk_id"]: dict(hit) for group in groups[1:] for hit in group
                 if hit["chunk_id"] not in original}
        if extra and self.reranker is not None:
            floor = MIN_RERANK_SCORE if original else MIN_REWRITE_SCORE
            for hit in self.reranker.rank(question, list(extra.values())):
                if hit["rerank_score"] >= floor:
                    original[hit["chunk_id"]] = hit
            groups[1:] = [[original[m["chunk_id"]] for m in group if m["chunk_id"] in original]
                          for group in groups[1:]]
        merged = {}
        for row in zip_longest(*groups):
            for match in row:
                if match and len(merged) < top_k:
                    merged.setdefault(match["chunk_id"], match)
        if not merged and self.rewrite:
            return self.search(question, top_k, max_distance)
        leaders = {group[0]["chunk_id"] for group in groups if group}
        result["matches"] = [dict(hit, source_label=f"S{i}", search_leader=hit["chunk_id"] in leaders)
                             for i, hit in enumerate(merged.values(), 1)]
        result["status"] = "evidence_candidates" if merged else "no_matching_evidence"
        result["duration_seconds"] = round(time.perf_counter() - start, 4)
        return result

    def _search(self, question, top_k, max_distance):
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
                  "score_type": "rerank_score_higher_is_better", "matches": [],
                  "answerability": "not_assessed", "generation_called": False}
        with self.store.lock:
            collection = self.store.active()
            if collection is None:
                result["duration_seconds"] = round(time.perf_counter() - start, 4)
                return result
            if collection.metadata.get("signature") != embedding_signature():
                raise ValueError("Index embedding configuration differs from this runtime; rebuild required.")
            result["snapshot_id"] = collection.name
            # Published collections are immutable. Refresh once per new
            # snapshot or date, not once per subquestion.
            today = date.today().isoformat()
            key = (collection.name, today)
            if key != self.index_key:
                stored = collection.get(include=["metadatas"])
                eligible, by_document = [], {}
                for identifier, meta in zip(stored["ids"], stored["metadatas"]):
                    if meta["status"] != "current" or meta["effective_date"] > today:
                        continue
                    if not meta.get("authoritative", True):
                        continue
                    eligible.append(identifier)
                    if meta.get("document_id") and not meta.get("record_id"):
                        by_document.setdefault(meta["document_id"], []).append(identifier)
                self.eligible, self.by_document, self.index_key = eligible, by_document, key
            eligible = self.eligible
            if not eligible:
                result["duration_seconds"] = round(time.perf_counter() - start, 4)
                return result
            if self.embedder is None:
                self.embedder = Embedder(self.root)
            if len(self.embedder.tokenizer.encode(question).ids) > 256:
                raise ValueError("Question exceeds the embedding model's 256-token limit.")
            vector = self.embedder.encode([question])[0]
            limit = max(CANDIDATE_COUNT, top_k)

            def query(ids):
                return collection.query(query_embeddings=[vector], n_results=min(limit, len(ids)),
                                        where={"chunk_id": {"$in": ids}},
                                        include=["documents", "metadatas", "distances"])

            found = query(eligible)
            vector_ids = found["ids"][0]
            pools = [found]
            if self.hybrid:
                snapshot = self.index_key
                if self.snapshot != snapshot:
                    data = collection.get(ids=eligible, include=["documents"])
                    self.keyword_index = BM25(zip(data["ids"], data["documents"]))
                    self.snapshot = snapshot
                keyword_ids = self.keyword_index.search(question, limit)
                extra = [key for key in keyword_ids if key not in vector_ids]
                if extra:
                    # Collect real cosine distances for lexical-only hits as well.
                    pools.append(query(extra))
            if self.expand and top_k >= 3:
                # Look up sibling sections of the nearest prose documents in the
                # same snapshot. Only reranked evidence may anchor an answer.
                docs = list(dict.fromkeys(m["document_id"] for m in found["metadatas"][0]
                            if m.get("authoritative", True) and not m.get("record_id")))[:3]
                seen = set(vector_ids)
                siblings = [key for doc in docs for key in self.by_document.get(doc, []) if key not in seen]
                if siblings:
                    pools.append(query(siblings))
        available = {}
        for pool in pools:
            for identifier, text, metadata, distance in zip(pool["ids"][0], pool["documents"][0],
                                                            pool["metadatas"][0], pool["distances"][0]):
                if not math.isfinite(distance):
                    raise ValueError("Vector store returned an invalid distance.")
                if distance <= max_distance:
                    available[identifier] = {"chunk_id": identifier, "distance": float(distance),
                                             "text": text, "metadata": metadata}
        result["filtered_by_distance"] = sum(len(pool["ids"][0]) for pool in pools) - len(available)
        if self.hybrid:
            fused = fuse([key for key in vector_ids if key in available],
                         [key for key in keyword_ids if key in available], limit)
            for key, score in fused:
                available[key]["rrf_score"] = score
            available = {key: available[key] for key, _ in fused}
        result["retrieval_mode"] = "hybrid" if self.hybrid else "semantic"
        candidates = [m for m in available.values() if safe_source(m) and has_content(m)]
        result["matches"] = []
        if candidates:
            if self.reranker is None:
                self.reranker = Reranker(self.root)
            ranked = self.reranker.rank(question, candidates)
            selected = [m for m in ranked[:top_k] if m["rerank_score"] >= MIN_RERANK_SCORE]
            # Reserve one slot for context from a dominant document when available.
            if selected and len(ranked) > 1 and top_k >= 3 and ranked[0]["rerank_score"] - ranked[1]["rerank_score"] > 1.5:
                best = ranked[0]["metadata"]
                if not best.get("record_id"):
                    related = next((m for m in ranked[1:]
                                    if m["metadata"]["document_id"] == best["document_id"]), None)
                    if related and related not in selected:
                        selected = selected[:top_k - 1] + [related]
            if self.expand and selected and not selected[0]["metadata"].get("record_id"):
                doc = selected[0]["metadata"]["document_id"]
                siblings = [m for m in ranked[1:] if m["metadata"]["document_id"] == doc]
                for sibling in siblings:
                    if len(selected) >= top_k:
                        break
                    if sibling not in selected:
                        selected.append(sibling)
            for index, match in enumerate(selected, 1):
                match["source_label"] = f"S{index}"
            result["matches"] = selected
        result["status"] = "evidence_candidates" if result["matches"] else "no_matching_evidence"
        result["candidates_examined"] = len(available) if self.expand else len(found["ids"][0])
        result["duration_seconds"] = round(time.perf_counter() - start, 4)
        return result
