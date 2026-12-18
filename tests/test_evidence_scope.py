"""Synthetic checks for competing subjects and complementary evidence."""
import json
import unittest
from unittest.mock import Mock

from cedo.answering import conflicting_claims
from cedo.grounded import compose, select_scope
from cedo.verification import EvidenceChecks


class EvidenceScopeTests(unittest.TestCase):
    def setUp(self):
        self.matches = [
            dict(chunk_id=k, source_label="S" + k, rerank_score=-1,
                 text=title + "\nRules\n" + text,
                 metadata=dict(document_id=k, title=title, location="Rules"))
            for k, title, text in [("1", "Museum", "Entry is free."),
                                   ("2", "Theatre", "Entry costs 12 coins.")]]
        self.ranker = Mock()
        self.ranker.rank.side_effect = lambda q, items: [dict(p, rerank_score=-1) for p in items]
        self.result = {}

    def run_writer(self, ids, draft):
        self.call = Mock(side_effect=[json.dumps({"subject": "admission", "ids": ids}), draft])
        return compose("What is the admission price?", self.matches, self.ranker,
                       Mock(), self.call, self.result)

    def test_competing_subject_removed_before_writing(self):
        answer = self.run_writer(["P2"], "Entry costs 12 coins.")
        self.assertIn("[S2]", answer)
        self.assertNotIn("Museum", str(self.call.call_args.args[1]))
        self.assertEqual(self.result["context_sources"], {"P2": "S2"})

    def test_complementary_sources_preserved(self):
        answer = self.run_writer(["P1", "P2"], "Entry is free. Entry costs 12 coins.")
        self.assertIn("[S1]", answer)
        self.assertIn("[S2]", answer)

    def test_no_scope_no_generation(self):
        self.assertIsNone(self.run_writer([], "Invented."))
        self.assertTrue(self.result["company_context"])
        self.call.assert_called_once()

    def test_untrusted_selection_cannot_invent_labels(self):
        for raw in ("oops", "null", '{"ids":["P1","P1"]}', '{"ids":["P9"]}', '{"ids":[{}]}'):
            self.assertEqual(select_scope("Q", {"P1": {"display": "Source"}},
                                          Mock(return_value=raw), []), {})

    def test_conflict_requires_strong_bidirectional_agreement(self):
        checks = EvidenceChecks.__new__(EvidenceChecks)
        checks.verifier = Mock()
        text = "The hall is open. [S1]\n\nThe hall is closed. [S2]"
        for score, expected in ((6, True), (0, False), (1, False)):
            checks.verifier.predict.side_effect = [(None, [[[6, 0, 0]]]), (None, [[[score, 0, 0]]])]
            self.assertEqual(conflicting_claims(text, checks), expected)

    def test_never_cross_compare_uncited_disclaimer(self):
        checks = Mock()
        self.assertFalse(conflicting_claims("The hall is open. [S1]\nThe hall is closed.", checks))
        checks.conflicts.assert_not_called()


    def test_conflicting_output_withheld_with_no_citations(self):
        from cedo.answering import Answerer
        from cedo.generation import GenerationResult
        retriever = Mock()
        retriever.search.return_value = dict(status="evidence_candidates", duration_seconds=0,
            matches=[dict(m, distance=.4) for m in self.matches])
        retriever.reranker = self.ranker
        checks = Mock(spec=EvidenceChecks)
        checks.conflicts.return_value = True
        model = Mock(model="local")
        model.generate.side_effect = [
            GenerationResult(json.dumps({"subject":"entry", "ids":["P1","P2"]}), "local", .1, 1, 1),
            GenerationResult("Entry is free. Entry costs 12 coins.", "local", .1, 1, 1)]
        result = Answerer(retriever=retriever, generator=model, direct=True, checks=checks).answer(
            "How much is entry?")
        self.assertEqual(result["citation_validation"], "conflicting_claims")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["company_context"])
        self.assertNotIn("coins", result["answer"])

    def test_comparison_recovery_requires_exact_answers_from_both_sources(self):
        from cedo.grounded import recover_parts
        candidates = {"P" + m["chunk_id"]: dict(match=m, display=m["text"],
                       text=m["text"].splitlines()[-1]) for m in self.matches}
        for second, ok in (("Entry costs 12 coins.", True), ("Entry costs 17 coins.", False),
                           ("", False), ("Entry is free.", False)):
            call = Mock(side_effect=[json.dumps({"subject": "admission", "ids": list(candidates)}),
                json.dumps({"P1": "Entry is free.", "P2": second})])
            chosen, answer = recover_parts("Compare costs", candidates, {"P1": candidates["P1"]}, call, [], self.ranker)
            self.assertEqual(bool(answer), ok)
            self.assertEqual(len(chosen), 2 if ok else 0)

    def test_comparison_recovery_cannot_replace_original_subject(self):
        from cedo.grounded import recover_parts
        candidates = {"P" + m["chunk_id"]: dict(match=m, display=m["text"]) for m in self.matches}
        call = Mock(return_value='{"ids":["P2"]}')
        self.assertEqual(recover_parts("Compare", candidates, {"P1": candidates["P1"]}, call, [], self.ranker), ({}, ""))
        call.assert_called_once()

    def test_comparison_refuses_lower_ranked_substitution(self):
        from cedo.grounded import recover_parts
        candidates = {"P" + m["chunk_id"]: dict(match=m, display=m["text"],
                       text=m["text"].splitlines()[-1] + " Lunch is optional.") for m in self.matches}
        call = Mock(side_effect=[json.dumps({"subject": "entry", "ids": list(candidates)}),
            json.dumps({"P1": "Entry is free.", "P2": "Lunch is optional."})])
        result = recover_parts("Compare costs", candidates, {"P1": candidates["P1"]}, call, [], self.ranker)
        self.assertEqual(result, ({}, ""))
