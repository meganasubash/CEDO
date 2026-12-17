import unittest
from unittest.mock import Mock
from cedo.grounded import eligible_passages, supported, compose, recover

class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.checks = Mock()
        self.checks.span.return_value = (-3, "")
        self.ranker = Mock()
        self.weak = {"P1": dict(text="One statement.", rerank_score=-9)}

    def test_unrelated_quote_rejected(self):
        self.assertFalse(eligible_passages("Question", self.weak, self.checks, self.ranker, ()))

    def test_reader_rescues_weak_match(self):
        self.checks.span.return_value = (3, "statement")
        self.assertEqual(eligible_passages("Question", self.weak, self.checks, self.ranker, ()), self.weak)

    def test_distinct_parts_rescue(self):
        self.ranker.rank.return_value = [dict(key="P1", rerank_score=1)]
        self.assertEqual(eligible_passages("Question", self.weak, self.checks, self.ranker,
                                         ["first", "second"]), self.weak)

    def test_quoted_phrase_must_be_present(self):
        self.checks.supports.return_value = True
        self.assertFalse(supported(self.checks, {"text": "Choose a slot."}, 'Click "Buy now".'))

    def test_unsupported_relation(self):
        self.checks.supports.side_effect = [True, False, False]
        self.assertFalse(supported(self.checks, {"text": "Alex calls Kim. Pat calls Lee."}, "Alex calls Lee."))

    def test_multi_sentence_fallback(self):
        match = dict(chunk_id="x", source_label="S1", text="Policy\nHours\nThe desk opens at noon. Bring a pass.",
                     metadata=dict(title="Policy",location="Hours",chunk_id="x"), rerank_score=3)
        self.ranker.rank.side_effect=lambda q,x:[dict(a,rerank_score=2) for a in x]
        self.checks.supports.side_effect=lambda text,claim: "noon" in text and "pass" in text
        result={}
        response=compose("How do I enter?",[match],self.ranker,self.checks,
                         lambda *args:"Bring your pass at noon.",result)
        self.assertIn("The desk opens at noon. Bring a pass.",response)
        self.assertEqual(result["restored_quotes"],2)
        self.assertEqual(len(result["citations"]),1)


    def test_decimal_quantities_remain_verbatim(self):
        from cedo.grounded import source_sentences
        data = {"p": {"text": "1.5 Litres per container."}, "q": {"text": "2.5 Litres in the other size."}}
        self.assertEqual(list(source_sentences(data)), ["1.5 Litres per container.", "2.5 Litres in the other size."])
