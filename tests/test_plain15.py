import unittest
from unittest.mock import Mock
from cedo.plain_language import faithful_draft, without_heading
from cedo.grounded import compose

class PlainLanguage(unittest.TestCase):
    def setUp(self):
        self.checks = Mock()
        self.checks.supports.return_value = True
        self.page = "Guide\npage 1\n1.1 Hours\nDoors open at 9 AM.\n1.2 Access\nA pass is required."
    def test_heading_requires_layout(self):
        self.assertEqual(without_heading("1.1 Hours Doors open at 9 AM.", self.page), "Doors open at 9 AM.")
        original = "1.1 Hours Doors open at 9 AM."
        self.assertEqual(without_heading(original, original), original)
    def test_decimal_preserved(self):
        for q in ["2.5 Litres per container.", "3.1 Kilometres to the stop."]:
            self.assertEqual(without_heading(q, self.page), q)
    def test_reject_novel_values(self):
        for proposal in ["Doors open at 8 AM.", "Call a@example.com.", "See [S4]."]:
            self.assertFalse(faithful_draft("Doors open at 9 AM.", proposal, self.checks))
        self.checks.supports.assert_not_called()
    def test_missing_condition(self):
        self.assertFalse(faithful_draft("You must bring your badge.", "Bring a badge.", self.checks))
    def test_bidirectional(self):
        self.checks.supports.side_effect = [True, False]
        self.assertFalse(faithful_draft("Bring a pass and photo ID.", "Bring a pass.", self.checks))
        self.assertEqual(self.checks.supports.call_count,2)
    def test_accepted_draft(self):
        self.assertTrue(faithful_draft("Visitors need passes.", "You need a pass to visit.", self.checks))
    def test_single_generation_and_unedited_citation(self):
        m = dict(chunk_id="c",text=self.page,source_label="S1",rerank_score=2,
                 metadata=dict(title="Guide",page=1,location="page 1",chunk_id="c"))
        ranker=Mock()
        ranker.rank.side_effect=lambda q,x:[dict(p,rerank_score=2) for p in x]
        call=Mock(return_value="1.1 Hours Doors open at 9 AM.")
        result={}
        answer=compose("What are the hours?",[m],ranker,self.checks,call,result)
        call.assert_called_once()
        self.assertEqual(result["citations"][0]["supporting_passage"],self.page)
        self.assertEqual(answer,"Doors open at 9 AM. [S1]")
        self.assertEqual(result["answer_mode"],"extractive")
