import json
import unittest
from unittest.mock import Mock

from cedo.audit import audit, claims, support
from cedo.evaluate import load_cases
from cedo.scoring import expected_pairs


class OfflineAudit(unittest.TestCase):
    def setUp(self):
        self.checks = Mock()
        self.checks.supports.return_value = False

    def review(self, text, facts=(), forbidden=()):
        citations = [dict(source_label="S1", supporting_passage="Doors close at 9."),
                     dict(source_label="S2", supporting_passage="Doors open at 6.")]
        row = dict(scores={}, issues=[], result=dict(answer=text, citations=citations))
        audit(dict(required_facts=facts, forbidden_claims=forbidden), row, self.checks, True)
        json.dumps(row)
        return row

    def test_fresh_split_is_disjoint(self):
        fresh = load_cases("fresh")
        old = load_cases("all")
        self.assertTrue(fresh)
        for field in ("question", "case_id"):
            self.assertFalse({x[field] for x in fresh} & {x[field] for x in old})
        for case in fresh:
            self.assertEqual(len(expected_pairs(case)), len(case["expected_locations"]))

    def test_no_label_leakage_between_paragraphs(self):
        self.assertEqual(list(claims("First. Next. [S1] [S2]\nOther.\nThen. [S3]")),
                         [("First.", ["S1", "S2"]), ("Next.", ["S1", "S2"]),
                          ("Other.", []), ("Then.", ["S3"])])

    def test_wrong_citation_does_not_earn_credit(self):
        row = self.review("Doors close at 9. [S2]", ["Doors close at 9."])
        self.assertEqual(row["scores"]["semantic_fact_coverage"], 1)
        self.assertEqual(row["scores"]["claim_support"], 0)

    def test_unsupported_uncited_and_unknown(self):
        row = self.review("Doors close at 9. [S1] Doors open at 7. [S2]\nOther. [S9]\nGuess.")
        self.assertEqual(row["scores"]["claim_support"], .25)
        self.assertEqual([c["verdict"] for c in row["claim_review"]],
                         ["supported", "unverified", "unknown or ambiguous citation", "uncited"])

    def test_short_paraphrase_with_distractor(self):
        self.checks.supports.side_effect = lambda a,b: a == "Doors close at 9." and b == "Closing time is 9."
        row = self.review("Doors close at 9. [S1]\nDoors open at 6. [S2]",
                          ["Closing time is 9.", "Opening time is 8."])
        self.assertEqual(row["scores"]["semantic_fact_coverage"], .5)
        self.assertEqual(row["fact_review"][0]["match"]["method"], "entailment")

    def test_literal_mismatch_overrides_entailment(self):
        self.checks.supports.return_value = True
        for text, fact in [("Pay 12.5%", "Pay 12%"), ("Use abc@example.org", "Use xyz@example.org"),
                           ("Pay 4,500", "Pay 500"), ("It is not allowed.", "It is allowed.")]:
            self.assertIsNone(support([text], fact, self.checks))

    def test_forbidden_claim_review(self):
        row = self.review("Doors open at 7. [S2]", forbidden=["Doors open at 7."])
        self.assertIn("possible forbidden claim", row["issues"])
        self.assertEqual(row["possible_forbidden_claims"][0]["evidence"], "Doors open at 7.")


    def test_contradiction_disputed_even_if_correct_fact_also_present(self):
        model = Mock()
        model.predict.return_value = (None, [[[4, -1, 0]]])
        result = dict(answer="Doors stay open. [S1] Doors close. [S2]", citations=[
            dict(source_label="S1", supporting_passage="Doors stay open."),
            dict(source_label="S2", supporting_passage="Doors close.")])
        row = dict(scores={}, issues=[], result=result)
        audit(dict(required_facts=["Doors close."]), row, self.checks, True, model)
        self.assertEqual(row["scores"]["semantic_fact_coverage"], 1)
        self.assertEqual(row["scores"]["claim_support"], .5)
        self.assertEqual(row["claim_review"][0]["verdict"], "disputed")
        self.assertIn("possible contradiction", row["issues"])

    def test_individual_fact_uses_best_entailment_and_exact_numbers(self):
        from cedo.audit import compare_fact
        model = Mock()
        model.predict.side_effect = [(None, [[[0, score, -1]]]) for score in (1, 4, 9)]
        item = compare_fact(["It is 14.", "Capacity is 14.", "Capacity is 140."],
                            "14 seats", self.checks, model)
        self.assertEqual(item["match"]["evidence"], "Capacity is 14.")

    def test_unrelated_sentence_does_not_create_conflict(self):
        from cedo.audit import compare_fact
        model = Mock()
        model.predict.return_value = (None, [[[4, -1, 0]]])
        item = compare_fact(["Meals cost 15."], "Rooms hold 19.", self.checks, model)
        self.assertIsNone(item["match"])
        self.assertEqual(item["conflicts"], [])

    def test_category_requires_full_field_value(self):
        from cedo.audit import compare_fact
        model = Mock()
        for value, ok in (("Blue", True), ("Dark Blue", False), ("Blueberry", False)):
            item = compare_fact(["size: 25; color: " + value + ", depth: 8"], "Blue", self.checks, model)
            self.assertEqual(bool(item["match"]), ok)
            self.assertFalse(item["conflicts"])
