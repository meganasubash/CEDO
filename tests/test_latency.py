"""Latency controls must not alter context, citations or safety decision scope."""
import os
import unittest
from unittest.mock import Mock, patch

from cedo.generation import OllamaGenerator
from cedo.telemetry import observed
from cedo.verification import EvidenceChecks


class LatencyTests(unittest.TestCase):
    @patch.dict(os.environ, {"CEDO_THREADS": "6", "CEDO_BATCH": "256"})
    @patch("cedo.telemetry._write")
    def test_cpu_options_and_stage_times(self, write):
        generator = OllamaGenerator()
        generator._request = Mock(return_value={
            "message": {"content": "Done"}, "done": True, "load_duration": 10,
            "eval_duration": 20, "prompt_eval_duration": 30,
        })

        def run():
            generator.generate("Brief reply", "A question", max_tokens=128)
            return {"status": "answered"}

        metrics = observed(None, run)["telemetry"]
        opts = generator._request.call_args.args[0]["options"]
        self.assertEqual((opts["num_thread"], opts["num_batch"]), (6, 256))
        self.assertEqual((opts["num_ctx"], opts["num_predict"]), (8192, 128))
        self.assertEqual(metrics["eval_duration_ns"], 20)
        self.assertEqual(metrics["load_duration_ns"], 10)
        self.assertEqual(metrics["prompt_eval_duration_ns"], 30)

    def test_invalid_settings(self):
        for name, value in (("CEDO_THREADS", "0"), ("CEDO_BATCH", "513")):
            with patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                OllamaGenerator()

    @patch("cedo.telemetry._write")
    def test_verification_results_expire_between_questions(self, write):
        checks = EvidenceChecks(None)
        checks.verifier.predict = Mock(return_value=(None, None))

        def run():
            for claim in ("claim one", "claim two"):
                self.assertFalse(checks._entails("a private source", claim))
                self.assertFalse(checks._entails("a private source", claim))
            return {"status": "insufficient_evidence"}

        for i in range(2):
            result = observed(None, run)
            self.assertEqual(result["telemetry"]["verification_reuses"], 2)
            self.assertEqual(checks.verifier.predict.call_count, 2 * (i + 1))
            self.assertNotIn("private source", str(result))
