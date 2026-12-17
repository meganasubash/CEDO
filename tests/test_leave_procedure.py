import unittest
from cedo.retrieval import Retriever
from cedo.conversation import preserves_details


class LeaveProcedureTests(unittest.TestCase):
    def test_annual_request_variants(self):
        retriever = Retriever()
        for question in ["How do I avail my vacation?", "How do I apply for vacation?"]:
            result = retriever.search(question)
            self.assertEqual(result["matches"][0]["metadata"]["section"], "Approval")

    def test_rejects_generic_or_optional_approval(self):
        source = "The line manager must approve the request before leave begins."
        self.assertFalse(preserves_details(source, "Check with your line manager before leave."))
        self.assertFalse(preserves_details(source, "Your line manager may approve it before leave."))
        self.assertTrue(preserves_details(source, "Your line manager must approve it before you leave."))
