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
