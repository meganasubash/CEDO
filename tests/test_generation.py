import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from cedo.generation import ModelServiceError, OllamaGenerator


class GenerationFailureTests(unittest.TestCase):
    def test_unavailable_service_is_not_a_knowledge_refusal(self):
        adapter = OllamaGenerator()
        with patch.object(adapter.opener, "open", side_effect=URLError("offline")):
            with self.assertRaisesRegex(ModelServiceError, "unavailable"):
                adapter.generate("system", "question")

    def test_truncated_answer_is_rejected(self):
        adapter = OllamaGenerator()
        response = {"message": {"content": "partial answer"},
                    "done": True, "done_reason": "length"}
        with patch.object(adapter.opener, "open", side_effect=[io.BytesIO(json.dumps(response).encode()) for _ in range(2)]):
            with self.assertRaisesRegex(ModelServiceError, "could not complete"):
                adapter.generate("system", "question")

    def test_output_limit_retry_uses_larger_budget_and_complete_result(self):
        adapter = OllamaGenerator()
        replies = [dict(done=True, done_reason=reason, message={"content": content},
                        eval_count=5, prompt_eval_count=10)
                   for reason, content in [("length", "unfinished"), ("stop", "complete")]]
        with patch.object(adapter.opener, "open", side_effect=[
                io.BytesIO(json.dumps(reply).encode()) for reply in replies]) as mock:
            result = adapter.generate("system", "question", response_schema={"type": "object"})
        self.assertEqual(result.text, "complete")
        self.assertEqual(result.completion_tokens, 10)
        first, retry = [json.loads(call.args[0].data) for call in mock.call_args_list]
        self.assertEqual(first["format"], retry["format"])
        self.assertGreater(retry["options"]["num_predict"], first["options"]["num_predict"])

    def test_malformed_response_is_rejected(self):
        adapter = OllamaGenerator()
        with patch.object(adapter.opener, "open", return_value=io.BytesIO(b"not JSON")):
            with self.assertRaisesRegex(ModelServiceError, "invalid JSON"):
                adapter.generate("system", "question")


if __name__ == "__main__":
    unittest.main()
