import unittest
from unittest.mock import Mock
from cedo.answering import Answerer
from test_answering import FakeGenerator


class PassageChecks(unittest.TestCase):
    def answer(self, choice, score):
        matches = []
        for label, section, value in [("S1", "Repair", -6), ("S2", "Reporting", score)]:
            matches.append(dict(source_label=label, chunk_id=label, distance=.8,
                                rerank_score=value, text=f"Policy\\n{section}\\nRead the {section} instructions.",
                                metadata=dict(title="Policy", document_id="DOC", section=section, location=section)))
        retriever = Mock()
        retriever.search.return_value = dict(status="evidence_candidates", duration_seconds=.1, matches=matches)
        return Answerer(retriever=retriever, generator=FakeGenerator([{"choice":choice}])).answer("What can I do?")

    def test_auxiliary_section_stays_conditional(self):
        result = self.answer("S2", -11)
        self.assertEqual(result["coverage"], "related_only")
        self.assertEqual(result["status"], "partial_answer")
        self.assertIn("[S2]", result["answer"])
        self.assertNotIn("[S1]", result["answer"])

    def test_disagreement_abstains(self):
        self.assertEqual(self.answer("S2", -6.5)["status"], "insufficient_evidence")

    def test_no_match_abstains(self):
        self.assertEqual(self.answer("NONE", -11)["citations"], [])

    def test_agreement_identifies_passage(self):
        self.assertEqual(self.answer("S1", -11)["coverage"], "passage_match")
