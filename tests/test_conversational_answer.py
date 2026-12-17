import json
import unittest
from unittest.mock import Mock
from cedo.conversation import synthesize_answer
from cedo.generation import ModelServiceError


class ConversationalAnswers(unittest.TestCase):
    def render(self, reply, source="Submit at least 5 working days before leave."):
        self.result={"answer_mode":"extractive"}
        fallback=source+" [S1]\n\nThe evidence supports only part of your question. Missing information for: pay."
        call=Mock()
        if isinstance(reply,Exception):
            call.side_effect=reply
        else:
            call.return_value=json.dumps({"S1.1":reply})
        return synthesize_answer(call,"When?",[dict(source_label="S1",id="S1.1",text=source)],self.result,fallback)

    def test_keeps_citation_and_partial_coverage(self):
        answer=self.render("Please apply at least 5 working days before your leave starts.")
        self.assertEqual(self.result["answer_mode"],"conversational")
        self.assertIn("[S1]",answer)
        self.assertTrue(answer.endswith("pay."))

    def test_changed_deadline_unit_or_citation_falls_back(self):
        for reply in ["Apply at least 3 working days before leave.", "Apply at least 5 days before leave.",
                      "Apply at least 5 working days before leave. [S9]"]:
            self.assertTrue(self.render(reply).startswith("Submit at least 5 working days"))

    def test_wrong_url_falls_back(self):
        answer=self.render("Visit https://example.com/reset.","Open https://identity.example.com/reset.")
        self.assertIn("identity.example.com",answer)

    def test_unavailable_writer_preserves_evidence(self):
        self.assertTrue(self.render(ModelServiceError("timeout")).startswith("Submit at least 5 working days"))
