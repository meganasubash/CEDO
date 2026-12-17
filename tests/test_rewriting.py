import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cedo.generation import ModelServiceError
from cedo.retrieval import Retriever
from cedo.rewriting import rewrite_query


class RewriteTests(unittest.TestCase):
    @patch("cedo.rewriting.OllamaGenerator")
    def test_rejects_altered_numbers_and_negation(self, model):
        for first, second in [("P-102 storage", "P-101 storage"), ("cannot connect", "connect"),
                              ("no coverage", "coverage"), ("T-PRI response", "T-PRE response")]:
            model.return_value.generate.return_value = SimpleNamespace(text=json.dumps({"query":second}))
            self.assertEqual(rewrite_query(first), (None, "changed_constraints"))

    @patch("cedo.rewriting.OllamaGenerator")
    def test_failure_does_not_invent_query(self, model):
        model.return_value.generate.side_effect = ModelServiceError("offline")
        self.assertEqual(rewrite_query("example"), (None, "unavailable"))

    @patch("cedo.retrieval.rewrite_query")
    def test_skips_existing_matches_and_empty_index(self, rewrite):
        retriever = Retriever(rewrite=True)
        for status in ["evidence_candidates", "empty_index"]:
            with patch.object(retriever, "_search", return_value={"status":status}):
                self.assertEqual(retriever.search("sample")["status"], status)
        rewrite.assert_not_called()

    @patch("cedo.retrieval.rewrite_query", return_value=("corrected query", "rewritten"))
    def test_single_retry_preserves_filters(self, rewrite):
        retriever = Retriever(rewrite=True)
        retriever.embedder = Mock()
        retriever.embedder.tokenizer.encode.return_value.ids = [1]
        for score in [-10, 1]:
            original = dict(status="no_matching_evidence", matches=[])
            retry = dict(status="evidence_candidates", matches=[{"rerank_score":score}])
            with patch.object(retriever, "_search", side_effect=[original,retry]) as search:
                result = retriever.search("misspelt", top_k=3, max_distance=.8)
                self.assertEqual(bool(result["matches"]), score == 1)
                self.assertEqual(search.call_count, 2)
                search.assert_called_with("corrected query", 3, .8)
