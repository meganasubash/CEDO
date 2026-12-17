import unittest
from unittest.mock import patch
from cedo.hybrid import BM25, fuse
from cedo.retrieval import Retriever


class HybridTests(unittest.TestCase):
    def test_identifier_and_field_names(self):
        index = BM25([("a", "P-101 max_users"), ("b", "P-102 storage_gb")])
        self.assertEqual(index.search("p-102", 2), ["b"])
        self.assertEqual(index.search("max users", 2), ["a"])
        self.assertEqual(index.search("unseen", 2), [])

    def test_overlap_and_lexical_only(self):
        combined = fuse(["a", "b", "c"], ["d", "b"], 3)
        self.assertEqual([key for key, score in combined], ["b", "a", "d"])
        self.assertAlmostEqual(combined[0][1], 2/62)

    def test_hybrid_snapshot_and_filters(self):
        retriever = Retriever(hybrid=True)
        result = retriever.search("What is the storage for P-102?")
        self.assertEqual(result["retrieval_mode"], "hybrid")
        self.assertIn("P-102", [m["metadata"].get("record_id") for m in result["matches"]])
        self.assertTrue(all("rrf_score" in m for m in result["matches"]))
        original = retriever.keyword_index
        self.assertFalse(retriever.search("P-102", max_distance=0)["matches"])
        self.assertIs(original, retriever.keyword_index)
        retriever.snapshot = None
        retriever.search("P-102")
        self.assertIsNot(original, retriever.keyword_index)

    def test_opt_in(self):
        with patch.dict("os.environ", {"CEDO_HYBRID": "1"}):
            self.assertTrue(Retriever().hybrid)
            self.assertFalse(Retriever(hybrid=False).hybrid)
