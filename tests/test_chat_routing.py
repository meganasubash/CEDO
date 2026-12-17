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
        self.chat.generator.generate.side_effect = [plan("social"), SimpleNamespace(text='{"intent":"courtesy"}'), SimpleNamespace(text="Welcome",model="local")]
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

    def test_social_with_search_hint_requires_confirmation(self):
        mixed = SimpleNamespace(text=json.dumps(dict(
            scope="social", follow=True, standalone="", searches=["acknowledgement"])))
        self.chat.generator.generate.side_effect = [
            mixed, SimpleNamespace(text='{"intent":"courtesy"}'),
            SimpleNamespace(text="You're welcome.", model="local")]
        reply = self.chat.answer("Much appreciated!", history=[dict(scope="company", question="Where?", answer="Here.")])
        self.search.assert_not_called()
        self.assertEqual(reply["scope"], "general")
        self.assertIn("intent_v1", reply["prompt_versions"])

    def test_mixed_request_keeps_retrieval(self):
        mixed = SimpleNamespace(text=json.dumps(dict(
            scope="social", follow=False, standalone="", searches=["equipment request"])))
        self.chat.generator.generate.side_effect = [mixed, SimpleNamespace(text='{"intent":"request"}')]
        self.search.return_value = dict(status="answered", citations=["S1"], answer="Request equipment.")
        q = "Morning! Can I get a monitor?"
        self.assertEqual(self.chat.answer(q)["scope"], "company")
        self.search.assert_called_once_with(q, searches=["equipment request"])

    def test_invalid_conflict_check_still_searches(self):
        mixed = SimpleNamespace(text=json.dumps(dict(
            scope="social", follow=False, standalone="", searches=["travel"])))
        self.chat.generator.generate.side_effect = [mixed, SimpleNamespace(text="invalid")]
        self.assertEqual(self.chat.answer("Can we travel?")["status"], "clarify")
        self.search.assert_called_once_with("Can we travel?")

    def test_empty_followup_rewrite_preserves_search_hint(self):
        self.chat.generator.generate.return_value = SimpleNamespace(text=json.dumps(dict(
            scope="company", follow=True, standalone="", searches=["meal allowance limit"])))
        self.chat.answer("How much?", history=[dict(scope="company", question="Are meals covered?", answer="Yes.")])
        self.search.assert_called_once_with("How much?", searches=["meal allowance limit"])

    def test_uncertain_public_fallback_clarifies(self):
        self.search.return_value.update(retrieved_chunks=["candidate"])
        self.chat.generator.generate.side_effect = [
            plan("general"), SimpleNamespace(text='{"category":"uncertain"}')]
        self.assertEqual(self.chat.answer("Which version should I use?")["status"], "clarify")
        self.search.assert_called_once()
