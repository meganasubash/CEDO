"""Offline evaluation and telemetry regression checks, without Ollama."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from cedo.evaluate import load_cases, collect, run_id
from cedo.scoring import aggregate, expected_pairs, report, score, supports_fact
from cedo.telemetry import model_request, observed, record_retrieval


def checkpoint(status="answered", answer="", found=(), cited=()):
    return dict(result=dict(status=status, scope="company", answer=answer,
                            retrieved_chunks=found, citations=cited), elapsed=1.0, case_id="X")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases("dev")
        self.checks = Mock()
        self.checks.supports.return_value = False

    def test_frozen_dataset(self):
        all_cases = load_cases("all")
        self.assertEqual(len(all_cases), 30)
        self.assertEqual(len({c["case_id"] for c in all_cases}), 30)
        for c in all_cases:
            self.assertEqual(len(expected_pairs(c)), len(c["expected_locations"]))
            if c["expected_answerability"] != "unanswerable":
                self.assertTrue(c["required_facts"])
                self.assertTrue(expected_pairs(c))

    def test_source_scores_require_correct_location_and_all_sources(self):
        c = next(c for c in self.cases if len(c["expected_source_ids"]) == 2)
        doc, loc = sorted(expected_pairs(c))[0]
        good = dict(document_id=doc, record_id=loc)
        wrong = dict(document_id=doc, location="irrelevant")
        row = checkpoint(found=[good, good, wrong], cited=[wrong])
        scores = score(c, row, self.checks)["scores"]
        self.assertEqual(scores["retrieval_recall"], .5)
        self.assertEqual(scores["location_precision"], .5)
        self.assertEqual(scores["citation_precision"], 0)
        self.assertEqual(scores["citation_recall"], 0)

    def test_abstention_does_not_reward_errors(self):
        c = next(c for c in self.cases if c["expected_answerability"] == "unanswerable")
        for status, value in (("model_error", 0), ("insufficient_evidence", 1), ("answered", 0)):
            scores = score(c, checkpoint(status), self.checks)["scores"]
            self.assertEqual(scores["abstention"], value)
            self.assertNotIn("retrieval_recall", scores)
        self.assertFalse(score(c, checkpoint(), None)["scores"])

    def test_no_fabricated_numerical_pass(self):
        self.checks.supports.return_value = True
        self.assertFalse(supports_fact("120 days [S2]", "20 days", self.checks))
        self.assertFalse(supports_fact("five days [S2]", "2 days", self.checks))
        self.assertTrue(supports_fact("INR 4,500 per day", "INR 4500 per day", self.checks))

    def test_metrics_exclude_inapplicable_cases(self):
        rows = [{"scores": {"x": value}} for value in [0, 1]] + [{"scores": {}}]
        self.assertEqual(aggregate(rows), {"x": {"cases": 2, "mean": .5}})

    def test_checkpoint_resume_and_report(self):
        with TemporaryDirectory() as d, patch("cedo.chat.Chat") as backend, redirect_stdout(io.StringIO()):
            folder = Path(d)
            backend.return_value.answer.return_value = checkpoint(status="model_error")["result"]
            collect(self.cases[:1], folder)
            collect(self.cases[:1], folder)
            backend.return_value.answer.assert_called_once_with(self.cases[0]["question"])
            summary = report(folder, self.cases, "chat")
            self.assertEqual(summary["completed"], 1)
            self.assertIn("model_error", (folder/"report.md").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((folder/"summary.json").read_text(encoding="utf-8"))["planned"], 18)

    def test_fingerprint_changes(self):
        self.assertNotEqual(run_id(self.cases, "chat"), run_id(self.cases, "retrieval"))
        with patch.dict("os.environ", {"CEDO_MODEL": "one"}):
            first = run_id(self.cases, "chat")
        with patch.dict("os.environ", {"CEDO_MODEL": "two"}):
            self.assertNotEqual(first, run_id(self.cases, "chat"))


class ObservabilityTests(unittest.TestCase):
    def test_privacy_and_resource_counts(self):
        with TemporaryDirectory() as d:
            def request():
                record_retrieval(.2, [dict(distance=.4, rerank_score=2, text="PRIVATE")])
                for _ in range(2):
                    model_request(lambda p: dict(prompt_eval_count=3, eval_count=5), {"question": "PRIVATE"})
                return dict(status="answered", answer="PRIVATE", citations=["PRIVATE"], scope="company")
            result = observed(d, request)
            observed(d, lambda: dict(status="blocked"))
            raw = (Path(d)/"logs/queries.jsonl").read_text()
            self.assertNotIn("PRIVATE", raw)
            first, second = map(json.loads, raw.splitlines())
            self.assertEqual(first["request_id"], result["request_id"])
            self.assertEqual(first["model_calls"], 2)
            self.assertEqual(first["prompt_tokens"], 6)
            self.assertEqual(first["completion_tokens"], 10)
            self.assertEqual(first["candidates"], [{"distance": .4, "rerank_score": 2}])
            self.assertEqual(second["model_calls"], 0)
            self.assertNotEqual(first["request_id"], second["request_id"])

    def test_failures_do_not_leak(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                observed(d, lambda: model_request(Mock(side_effect=RuntimeError("PRIVATE")), {}))
            raw = (Path(d)/"logs/queries.jsonl").read_text()
            self.assertNotIn("PRIVATE", raw)
            self.assertEqual(json.loads(raw)["model_errors"], 1)

    def test_logging_failure_is_nonfatal(self):
        with patch("cedo.telemetry._write", side_effect=OSError()), self.assertLogs("cedo.telemetry"):
            self.assertEqual(observed(None, lambda: dict(status="blocked"))["status"], "blocked")
