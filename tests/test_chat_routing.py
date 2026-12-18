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

    def test_professional_writing_after_company_discussion(self):
        self.chat._company.checks.supports.return_value = True
        question = "How can I write a courteous note to a supervisor?"
        history = [dict(scope="company", question="What is the policy?", answer="Use the guide.")]
        self.search.return_value.update(retrieved_chunks=[{"document_id": "A"}], company_context=False)
        self.chat.generator.generate.side_effect = [
            plan("company"),
            SimpleNamespace(text=json.dumps(dict(task="Write a note", type="writing", source="general"))),
            SimpleNamespace(text="Start with a clear subject and a short greeting.", model="local")]
        result = self.chat.answer(question, history=history)
        self.assertEqual((result["scope"], result["status"]), ("general", "answered"))
        self.assertFalse(result["citations"])
        self.search.assert_called_once_with(question)
        self.assertNotIn("Use the guide.", self.chat.generator.generate.call_args.args[1])

    def test_private_dependency_overrides_general_plan(self):
        self.search.return_value.update(retrieved_chunks=[{"document_id": "A"}])
        self.chat._company.checks.supports.return_value = True
        for kind, source in [("writing", "organization"), ("internal", "general")]:
            self.chat.generator.generate.side_effect = [
                plan("general"), SimpleNamespace(text=json.dumps(dict(task="Task", type=kind, source=source)))]
            result = self.chat.answer("Write a notice based on the organization's rules.")
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertFalse(result["citations"])

    def test_unavailable_grounded_writing_never_invents_a_policy(self):
        self.chat.generator.generate.return_value = plan("company")
        result = self.chat.answer("Prepare a memo using the reimbursement policy.")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["scope"], "company")
        self.chat.generator.generate.assert_called_once()

    def test_general_writer_cannot_add_fake_citations(self):
        self.search.return_value.update(retrieved_chunks=[{"document_id": "A"}])
        self.chat.generator.generate.side_effect = [
            plan("general"),
            SimpleNamespace(text=json.dumps(dict(category="public_knowledge"))),
            SimpleNamespace(text="The answer is here. [S7]", model="local")]
        self.assertEqual(self.chat.answer("How can I speak more clearly?")["status"], "blocked")

    def test_grounded_writing_preserves_citations_and_rejects_invented_numbers(self):
        self.chat._company.checks.supports.return_value = True
        for draft in ("Please review my request.", "I am entitled to 300 days."):
            self.search.return_value = dict(status="answered", citations=["S1"], answer="Apply online. [S1]",
                                            retrieved_chunks=["candidate"])
            self.chat.generator.generate.side_effect = [
                plan("company"), SimpleNamespace(text=json.dumps(dict(kind="draft", draft=draft)))]
            result = self.chat.answer("Compose a request using our policy.")
            self.assertEqual(result["citations"], ["S1"])
            self.assertTrue(result["answer"].startswith("Apply online. [S1]"))
            self.assertEqual(draft in result["answer"], "300" not in draft)

    def test_company_procedure_is_not_a_writing_task(self):
        self.chat._company.checks.supports.return_value = False
        self.search.return_value.update(retrieved_chunks=["candidate"])
        self.chat.generator.generate.side_effect = [
            plan("general"), SimpleNamespace(text='{"category":"workplace"}')]
        result = self.chat.answer("How do I apply for vacation?")
        self.assertEqual(result["scope"], "company")
        self.assertNotIn("independent_v4", result["prompt_versions"])
