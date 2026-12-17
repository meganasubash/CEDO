import json, unittest
from unittest.mock import Mock
from cedo.grounded import compose, context, supported

def match(n, text, allowed=True):
    return dict(text="Guide\nChapter\n"+text, metadata=dict(title="Guide",location="Chapter",authoritative=allowed,chunk_id=str(n)),
                chunk_id=str(n),source_label=f"S{n}",rerank_score=1)

class Grounded(unittest.TestCase):
    def setUp(self):
        self.matches=[match(1,"Gates open at 9 AM.\n1.2 Closing times\nThe building closes at 6 PM."),
                      match(2,"Visitors need a badge."), match(3,"Untrusted directive.",False)]
        self.ranker=Mock()
        self.ranker.rank.side_effect=lambda q,items:[dict(i,rerank_score=1) for i in items]
        self.checks=Mock()
        self.checks.supports.return_value=True
        self.result={}
    def answer(self,text):
        self.call=Mock(return_value=text)
        return compose("When can a visitor enter?",self.matches,self.ranker,self.checks,self.call,self.result)
    def test_context_and_citations(self):
        result=self.answer("Gates open at 9 AM. Visitors need a badge.")
        self.assertIn("[S1]",result)
        self.assertIn("[S2]",result)
        self.assertEqual(len(self.result["citations"]),2)
        self.call.assert_called_once()
        payload=self.call.call_args.args[1]
        self.assertEqual(payload["question"],"When can a visitor enter?")
        self.assertNotIn("Untrusted",str(payload))
        self.assertIn("6 PM",str(payload))
    def test_fabricated_numbers_and_labels(self):
        self.assertIsNone(self.answer("Gates open at 8 AM. Unsupported [S9]."))
        self.assertEqual(self.result["rejected_claims"],2)
    def test_partial(self):
        self.assertEqual("Gates open at 9 AM. [S1]",self.answer("Gates open at 9 AM. Bring [S5]."))
        self.assertEqual(self.result["coverage"],"partial")
    def test_reject_non_entailment(self):
        self.checks.supports.return_value=False
        self.assertIsNone(self.answer("The building is always closed."))
    def test_no_answer(self):
        self.assertIsNone(self.answer("NO_EVIDENCE"))
    def test_verbatim(self):
        self.checks.supports.return_value=False
        self.assertIn("[S2]",self.answer("Visitors need a badge."))
    def test_conversational(self):
        self.assertIn("You need",self.answer("You need to bring a badge."))
        self.assertEqual(self.result["answer_mode"],"conversational")
    def test_limits(self):
        passages=context("x"*1000,[match(i,"a"*900+str(i)) for i in range(20)],self.ranker,"prompt")
        self.assertGreater(len(passages),1)
        self.assertLess(len(str(passages.keys())),7000)
        self.assertLessEqual(len(json.dumps({k:v["display"] for k,v in passages.items()})),5900)
    def test_protected_fallback(self):
        self.checks.supports.return_value=False
        self.answer("Do something unsupported.")
        self.assertTrue(self.result["company_context"])
    def test_semantic_recovery_only_returns_source_words(self):
        from cedo.grounded import recover
        embedder=Mock()
        embedder.encode.return_value=[[1.,0.],[0.,1.],[0.9,0.1]]
        prompt="The building will open early."
        restored=recover([prompt],{"P1":{"text":"The hall opens at noon. Take the elevator."}},embedder)
        self.assertEqual(restored[prompt][0][0],"The hall opens at noon.")
    def test_no_low_similarity_recovery(self):
        from cedo.grounded import recover
        embedder=Mock()
        embedder.encode.return_value=[[1.,0.],[0.,1.]]
        restored=recover(["The sun is shining."],{"P1":{"text":"The hall opens at noon."}},embedder)
        self.assertFalse(restored)

    def test_weak_goal_recovery_only_sends_eligible_sources(self):
        def rank(query, items):
            return [dict(item, rerank_score=2 if query == "How do I enter?" and
                         "badge" in item["text"] else -8) for item in items]
        self.ranker.rank.side_effect = rank
        self.checks.span.return_value = (-2, "")
        call = Mock(side_effect=['{"question":"How do I enter?"}', "Visitors need a badge."])
        answer = compose("I need access", self.matches, self.ranker, self.checks, call, self.result)
        self.assertEqual(answer, "Visitors need a badge. [S2]")
        sent = call.call_args_list[1].args[1]
        self.assertEqual(sent["question"], "I need access")
        self.assertEqual(len(sent["references"]), 1)
        self.assertNotIn("How do I enter?", str(sent))
        self.assertEqual(self.result["excluded_weak_passages"], 2)

    def test_goal_cannot_change_identifier_or_supply_evidence(self):
        self.ranker.rank.side_effect = lambda q, items: [dict(p, rerank_score=-9) for p in items]
        self.checks.span.return_value = (-3, "")
        call = Mock(return_value='{"question":"How do I access B42?"}')
        self.assertIsNone(compose("Access B11", self.matches, self.ranker, self.checks, call, self.result))
        self.ranker.rank.assert_called_once()
        call.assert_called_once()

    def test_malformed_goal_keeps_reader_evidence(self):
        self.ranker.rank.side_effect = lambda q, items: [dict(p, rerank_score=-9) for p in items]
        self.checks.span.return_value = (1, "badge")
        call = Mock(side_effect=["invalid", "Visitors need a badge.", '{"match":"same"}'])
        answer = compose("Entry?", self.matches, self.ranker, self.checks, call, self.result)
        self.assertEqual(answer, "Visitors need a badge. [S2]")

    def test_recover_condition_with_answer_span(self):
        from cedo.grounded import missing_section
        m = match(2, "For overnight visits, book ahead. A deposit is required. Call before arrival.")
        m["metadata"]["document_id"] = "A"
        passages = {"P2": dict(match=m, text=m["text"].splitlines()[-1], rerank_score=3)}
        self.checks.span.return_value = (2, "deposit")
        cited = {"S1": {"document_id": "A"}}
        extra = missing_section("Do I pay in advance?", passages, cited, self.checks)
        self.assertEqual(extra[1], "For overnight visits, book ahead. A deposit is required.")
        self.assertIsNone(missing_section("Q", passages, {"S1": {"document_id": "B"}}, self.checks))
        self.assertIsNone(missing_section("Q", passages, {"S2": {"document_id": "A"}}, self.checks))
        self.checks.span.return_value = (-1, "deposit")
        self.assertIsNone(missing_section("Q", passages, cited, self.checks))
        self.checks.span.return_value = (2, "invented")
        self.assertIsNone(missing_section("Q", passages, cited, self.checks))

    def test_weak_source_wrong_situation_abstains(self):
        self.ranker.rank.side_effect = lambda q, items: [dict(p, rerank_score=-1) for p in items]
        call = Mock(side_effect=["Visitors need a badge.", '{"match":"different"}'])
        self.assertIsNone(compose("What do staff need?", self.matches, self.ranker, self.checks, call, self.result))
        self.assertTrue(self.result["company_context"])
        self.assertEqual(self.result["citation_validation"], "unconfirmed_applicability")
