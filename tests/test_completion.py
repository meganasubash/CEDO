import json
import unittest
from unittest.mock import Mock
from cedo.evidence import complete_evidence
from cedo.conversation import synthesize_answer, paragraphs_by_source
from cedo.generation import ModelServiceError

class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.units=[dict(id='A',source_label='S1',text='The workshop opens at noon.'),
                    dict(id='B',source_label='S1',text='Registration is required.'),
                    dict(id='C',source_label='S2',text='Tickets cost 7 credits.')]
        self.result={'prompt_versions':[],'evidence_scores':{'S1':1,'S2':2}}
        self.gate={'coverage':'full','evidence_ids':['A'],'missing_question_spans':[]}
        self.ranker=Mock()
        self.ranker.rank.side_effect=lambda q,units:[dict(u,rerank_score=2) for u in units]
    def run_check(self,decision):
        call=Mock()
        if isinstance(decision,Exception):call.side_effect=decision
        else:call.return_value=json.dumps(decision)
        complete_evidence(call,self.ranker,'When does it open and what do tickets cost?',self.gate,
            self.units,{'S1':'Hours','S2':'Tickets'},self.result)
        return call
    def test_second_fact_and_other_source(self):
        call=self.run_check(dict(gap='what do tickets cost',additional_ids=['C'],complete=True))
        self.assertEqual(set(call.call_args.args[1]['additional']),{'B','C'})
        self.assertEqual(self.gate['evidence_ids'],['A','C'])
    def test_reject_invalid_ids_and_unasked_gap(self):
        for key,gap in [('X','tickets'),('C','parking')]:
            self.run_check(dict(gap=gap,additional_ids=[key],complete=True))
            self.assertEqual(self.gate['evidence_ids'],['A'])
    def test_unavailable_review_preserves_evidence(self):
        self.run_check(ModelServiceError('unavailable'))
        self.assertEqual(self.gate['evidence_ids'],['A'])
    def test_no_promoting_refusals(self):
        self.gate.update(coverage='none',evidence_ids=[])
        self.run_check({}).assert_not_called()
    def test_separate_source_paragraphs(self):
        grouped=paragraphs_by_source(self.units)
        self.assertEqual([u['source_label'] for u in grouped],['S1','S2'])
        self.assertIn('Registration',grouped[0]['text'])
        self.assertNotIn('Registration',self.units[0]['text'])
    def test_drop_one_fact_restores_whole_paragraph(self):
        checks=Mock()
        checks.supports.side_effect=[True,False]
        output=synthesize_answer(lambda *args:json.dumps({'A':'We open at noon.','C':'Tickets cost 7 credits.'}),
            'Details?',self.units,self.result,'',checks=checks)
        self.assertIn('Registration is required. [S1]',output)
        self.assertIn('7 credits. [S2]',output)
    def test_full_passage_confirms_new_source(self):
        checks=Mock()
        checks.span.return_value=(4,'7 credits')
        call=Mock(return_value=json.dumps(dict(gap='what do tickets cost',additional_ids=['C'],complete=True)))
        matches=[dict(source_label='S2',text='Guide. Tickets cost 7 credits.')]
        complete_evidence(call,self.ranker,'When does it open and what do tickets cost?',self.gate,
            self.units,{'S1':'Hours','S2':'Tickets'},self.result,checks,matches)
        checks.span.assert_called_once_with('what do tickets cost',matches[0]['text'])
        self.assertEqual(self.gate['evidence_ids'],['A','C'])
    def test_unconfirmed_source_rejected(self):
        checks=Mock()
        checks.span.return_value=(-4,'')
        self.ranker.rank.side_effect=lambda q,units:[dict(u,rerank_score=-6) for u in units]
        call=Mock(return_value=json.dumps(dict(gap='what do tickets cost',additional_ids=['C'],complete=True)))
        complete_evidence(call,self.ranker,'When does it open and what do tickets cost?',self.gate,
            self.units,{'S1':'Hours','S2':'Tickets'},self.result,checks,[dict(source_label='S2',text='Guide.')])
        self.assertEqual(self.gate['evidence_ids'],['A'])
        self.assertEqual(self.gate['coverage'],'partial')
    def test_sentence_retry_bound_to_original_sources(self):
        checks=Mock()
        checks.supports.return_value=True
        call=Mock(side_effect=[json.dumps({'A':'Open at 9 am.'}),
            json.dumps({'A':'The workshop opens at noon.','B':'Registration is required.'})])
        answer=synthesize_answer(call,'When?',self.units[:2],self.result,'',checks=checks,refine=True)
        self.assertEqual(call.call_count,2)
        self.assertIn('Registration is required.',answer)
        self.assertEqual(answer.count('[S1]'),1)
        self.assertNotIn('9 am',answer)
    def test_review_can_recover_same_source(self):
        call=Mock(return_value=json.dumps(dict(gap='must I register',additional_ids=['B'],complete=True)))
        complete_evidence(call,self.ranker,'When does it open and must I register?',self.gate,
            self.units,{'S1':'Hours','S2':'Tickets'},self.result)
        self.assertEqual(self.gate['evidence_ids'],['A','B'])
    def test_masked_numeric_context(self):
        from cedo.verification import EvidenceChecks
        v=EvidenceChecks(None)
        v._entails=Mock(side_effect=[True,False])
        self.assertFalse(v.supports("Allow 3 weeks after inspection.", "Allow 3 weeks after delivery."))
        self.assertEqual(v._entails.call_count,2)
        self.assertNotIn('3 weeks',v._entails.call_args.args[0])
    def test_real_event_mismatch(self):
        from cedo.verification import EvidenceChecks
        v=EvidenceChecks(None)
        self.assertFalse(v.supports('Finance pays approved complete claims within 10 working days of approval.',
            'Finance processes and approves complete claims in 10 working days after they are submitted.'))
