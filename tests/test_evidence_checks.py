import unittest,json
from unittest.mock import Mock
from cedo.answering import make_units,OutputValidationError
from cedo.evidence import assess,shortlist
from cedo.conversation import synthesize_answer
from cedo.verification import EvidenceChecks

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.checks=Mock()
        self.checks.span.return_value=(3,'violet')
        self.hits=[dict(source_label='S1',text='Guide\npage 2\nPage banner\nGuide\nX31 | 2025-06-11\nUse violet. Check the surface.',
                        metadata=dict(title='Guide',page=2,document_id='X31',effective_date='2025-06-11'),
                        rerank_score=1)]
        self.units=make_units(self.hits)
        self.ranker=Mock()
        self.ranker.rank.side_effect=lambda q,items:[dict(m,rerank_score=1) for m in items]
    def test_header_boundary(self):
        self.assertEqual([u['text'] for u in self.units],['Use violet.','Check the surface.'])
    def test_page_without_metadata(self):
        self.hits[0]['text']='Guide\npage 2\nKeep this sentence.\nGuide\nAnd this.'
        self.assertIn('Keep this sentence.',[u['text'] for u in make_units(self.hits)])
    def gate(self,*answers):
        call=Mock(side_effect=[json.dumps(x) for x in answers])
        return assess(call,self.checks,self.ranker,'Which shade?',[],self.hits,self.units,{'S1':'Guide'}, {'repair_attempts':0})
    def test_conflicting_situation(self):
        self.hits[0]['rerank_score']=-1
        g=self.gate(dict(coverage='full',ids=['E1']),dict(request='A',source_situation='B',match='different'))
        self.assertEqual(g['coverage'],'none')
        self.assertEqual(g['evidence_ids'],[])
    def test_unknown_id(self):
        with self.assertRaises(OutputValidationError):self.gate(dict(coverage='full',ids=['X9']))
    def test_clarification(self):
        self.assertEqual(self.gate(dict(coverage='unclear',ids=[]))['coverage'],'unclear')
    def test_partial(self):
        self.assertEqual(self.gate(dict(coverage='partial',ids=['E1']))['coverage'],'partial')
    def test_reject_omitted_condition(self):
        self.checks.supports.side_effect=[True,False]
        result={}
        answer=synthesize_answer(lambda *a:'{"E1":"Try violet."}','Which shade?',self.units[:1],result,'',checks=self.checks)
        self.assertEqual(result['unsupported_rewrites'],['E1'])
        self.assertEqual(answer,'Use violet. [S1]')
    def test_real_pair_models(self):
        c=EvidenceChecks(None)
        self.assertFalse(c.supports('The wall is green.', 'The wall is red.'))
        self.assertTrue(c.supports('The wall is green.', 'The wall is green.'))
        self.assertGreater(c.span('What color is the wall?', 'The wall is green.')[0],0)
        self.assertFalse(c.supports('green '*650,'green'))
    def test_conflict_cannot_fall_back_to_general(self):
        g=self.gate(dict(coverage='none',ids=['E1']),dict(request='A',source_situation='B',match='different'))
        self.assertEqual(g['coverage'],'none')
        self.assertEqual(g['evidence_ids'],[])
    def test_conflict_requires_independent_support(self):
        g=self.gate(dict(coverage='none',ids=['E1']),dict(request='A',source_situation='A',match='same'))
        self.assertEqual(g['coverage'],'partial')
        self.assertEqual(g['evidence_ids'],['E1'])
    def test_empty_full_has_no_evidence(self):
        self.assertEqual(self.gate(dict(coverage='full',ids=[]))['coverage'],'none')
    def test_other_section_is_reviewed(self):
        self.hits.append(dict(self.hits[0],source_label='S2'))
        self.units=make_units(self.hits)
        call=Mock(side_effect=[json.dumps(dict(coverage='full',ids=['E1'])),json.dumps(dict(additional_ids=['E3']))])
        gate=assess(call,self.checks,self.ranker,'Which shade?',[],self.hits,self.units,{'S1':'Guide','S2':'Other'}, {})
        self.assertEqual(gate['evidence_ids'],['E1','E3'])
