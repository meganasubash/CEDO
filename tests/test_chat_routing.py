import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from cedo.chat import Chat


def plan(scope):
    return SimpleNamespace(text=json.dumps(dict(scope=scope, follow=False, standalone="", searches=[])))


class ChatRoutingTests(unittest.TestCase):
    def setUp(self):
        self.chat = Chat()
        self.chat._company = Mock()
        self.chat.generator = Mock()
        self.search = self.chat._company.answer
        self.search.return_value = dict(status="insufficient_evidence", citations=[])

    def test_greeting_skips_search(self):
        self.chat.generator.generate.side_effect = [plan("social"),SimpleNamespace(text="Welcome",model="local")]
        self.assertEqual(self.chat.answer("Hi!")["scope"], "general")
        self.search.assert_not_called()

    def test_greeting_with_question_searches_before_classification(self):
        self.search.return_value = dict(status="answered", citations=["S1"], answer="Use the reset portal.")
        self.chat.generator.generate.return_value = SimpleNamespace(text='{"supported":true}')
        reply = self.chat.answer("Hi, how do I reset my password?")
        self.assertEqual(reply["citations"], ["S1"])
        self.search.assert_called_once()
        self.chat.generator.generate.assert_called_once()

    def test_vacation_uses_original_question(self):
        self.search.return_value = dict(status="partial_answer", citations=["S1"], answer="Submit a request.")
        self.chat.generator.generate.return_value = SimpleNamespace(text='{"supported":true}')
        question = "How do I apply for vacation?"
        self.assertEqual(self.chat.answer(question)["status"], "partial_answer")
        self.assertEqual(self.search.call_args.args, (question,))
        self.assertEqual(self.search.call_args.kwargs, {})

    def test_general_fallback(self):
        self.chat.generator.generate.side_effect = [
            plan("general"),
            SimpleNamespace(text='{"independent":true}'),
            SimpleNamespace(text="Start with HTML.", model="local")]
        result = self.chat.answer("How do I build a website?")
        self.search.assert_called_once()
        self.assertEqual(result["answer"], "Start with HTML.")
        self.assertEqual(result["citations"], [])

    def test_company_fallback(self):
        self.chat.generator.generate.return_value = plan("company")
        result = self.chat.answer("Does our company cover home internet?")
        self.assertIn("verify", result["answer"])
        self.assertEqual(result["citations"], [])

    def test_search_failure_is_visible(self):
        self.search.return_value = dict(status="retrieval_error", citations=[])
        self.assertEqual(self.chat.answer("How do I apply?")["status"], "retrieval_error")
        self.chat.generator.generate.assert_called_once()

    def test_missing_company_evidence_does_not_generate_unverified_steps(self):
        self.chat.generator.generate.return_value = plan("company")
        result = self.chat.answer("Does our company reimburse home internet?")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])
        self.chat.generator.generate.assert_called_once()

    def test_strong_match_cannot_fall_back_to_unsupported_general_answer(self):
        self.chat.generator.generate.return_value = plan("general")
        self.search.return_value=dict(status="insufficient_evidence",company_context=True,citations=[])
        result=self.chat.answer("What is the guaranteed response time?")
        self.assertEqual(result["scope"],"company")
        self.chat.generator.generate.assert_called_once()

    def test_no_local_information_cannot_be_guessed(self):
        self.chat.generator.generate.side_effect = [plan("general"), SimpleNamespace(text='{"independent":false}')]
        reply = self.chat.answer("What is the rate at our studio?")
        self.assertEqual(reply["status"],"insufficient_evidence")
        self.assertEqual(reply["citations"],[])
