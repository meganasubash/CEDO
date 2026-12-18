"""Answer quality checks with independent, synthetic sources."""
import json
import unittest
from unittest.mock import Mock

from cedo.conversation import record_excerpt, synthesize_answer
from cedo.grounded import compose


class AnswerQuality(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="R1", source_label="S1", record=True,
                        text="site: Haven\ncapacity: 84\nfloor: 3")
        self.checks = Mock()
        self.checks.supports.return_value = True

    def test_verified_short_record(self):
        reply = "Haven has a capacity of 84."
        call = Mock(return_value=json.dumps({"R1": reply}))
        result = {}
        question = "How many people fit at Haven?"
        answer = synthesize_answer(call, question, [self.row], result, "fallback",
                                   checks=self.checks, refine=True)
        self.assertEqual(answer, reply + " [S1]")
        self.assertEqual(call.call_args.args[1]["question"], question)
        self.assertEqual(result["projected_records"], ["R1"])
        self.assertEqual(self.checks.supports.call_count, 3)

    def test_quantity_cannot_be_invented_or_partially_matched(self):
        for reply in ("Haven seats 8.", "Haven seats 840.", "Haven seats 84 on 9 levels."):
            self.assertIsNone(record_excerpt(self.row, reply, self.checks))

    def test_complete_row_and_both_directions_must_agree(self):
        for failure in range(3):
            self.checks.supports.side_effect = [i != failure for i in range(3)]
            self.assertIsNone(record_excerpt(self.row, "Haven seats 84.", self.checks))

    def test_unverified_short_record_falls_back_to_fields(self):
        self.checks.supports.return_value = False
        call = Mock(return_value=json.dumps({"R1": "Haven has 84 floors."}))
        result = {}
        answer = synthesize_answer(call, "Floors?", [self.row], result, "fallback",
                                   checks=self.checks, refine=True)
        self.assertIn("floor: 3", answer)
        self.assertNotIn("84 floors", answer)

    def test_later_subquestion_survives_context_limit(self):
        matches = [dict(source_label=f"S{i}", chunk_id=str(i), rerank_score=1,
                        metadata=dict(title="Guide", location=str(i)),
                        text=f"Guide\nPage {i}\nItem {i} is available.")
                   for i in range(1, 7)]
        def rank(query, candidates):
            order = reversed(candidates) if query == "last" else candidates
            return [dict(c, rerank_score=10-i) for i, c in enumerate(order)]
        ranker = Mock()
        ranker.rank.side_effect = rank
        call = Mock(return_value="Item 1 is available. Item 6 is available.")
        result = {}
        answer = compose("Which items?", matches, ranker, self.checks, call, result,
                         searches=["first", "last"])
        self.assertEqual(len(call.call_args.args[1]["references"]), 4)
        self.assertIn("[S1]", answer)
        self.assertIn("[S6]", answer)

    def test_duplicate_step_keeps_the_qualifying_sentence(self):
        text = "When the light turns green, open the inner door."
        matches = [dict(source_label="S1", chunk_id="1", rerank_score=1,
                        metadata=dict(title="Guide", location="Hall"),
                        text="Guide\nHall\n" + text)]
        ranker = Mock()
        ranker.rank.side_effect = lambda q, items: [dict(i, rerank_score=1) for i in items]
        call = Mock(return_value=text + " Open the inner door.")
        answer = compose("How do I enter?", matches, ranker, self.checks, call, {})
        self.assertEqual(answer, text + " [S1]")

    def test_join_preserves_shared_values(self):
        records = [self.row, dict(id="R2", source_label="S2", record=True,
                                  text="site: Haven\nzone: North")]
        call = Mock(return_value=json.dumps({"R1": "Capacity is 84.", "R2": "North."}))
        result = {}
        answer = synthesize_answer(call, "Zone and capacity?", records, result, "fallback",
                                   checks=self.checks, refine=True)
        self.assertEqual(answer.count("site: Haven"), 2)
        self.assertNotIn("projected_records", result)

    def test_weak_conflicting_decision_stays_unanswered(self):
        from cedo.evidence import assess
        call = Mock(return_value=json.dumps({"coverage": "none", "ids": ["R1"]}))
        ranker = Mock()
        ranker.rank.side_effect = lambda q, items: [dict(i, rerank_score=1) for i in items]
        self.checks.span.return_value = (-4, "")
        result = {"repair_attempts": 0}
        gate = assess(call, self.checks, ranker, "What is the height?", [],
                      [dict(self.row, rerank_score=1)], [self.row], {"S1": "Hall"}, result)
        self.assertEqual(gate["coverage"], "none")
        self.assertFalse(gate["evidence_ids"])
        self.assertTrue(result["company_context"])
        call.assert_called_once()
