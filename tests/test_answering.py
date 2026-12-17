import json, os, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.dont_write_bytecode=True
from cedo.answering import Answerer, validate_gate, validate_selection, OutputValidationError
from cedo.generation import GenerationResult, ModelServiceError

class FakeRetriever:
    def __init__(self, authoritative=True, empty=False): self.authoritative=authoritative; self.empty=empty
    def search(self, question, **kwargs):
        return {'status':'empty_index' if self.empty else 'evidence_candidates','duration_seconds':.01,
                'matches':[] if self.empty else [{'source_label':'S1','chunk_id':'chunk1','distance':.2,
                  'text':'Policy\nEntitlement\nFull-time employees receive 22 days per year.',
                  'metadata':{'document_id':'POLICY','title':'Policy','filename':'policy.md','version':'2',
                              'section':'Entitlement','location':'Entitlement','authoritative':self.authoritative}}]}

class FakeGenerator:
    model='test-double'
    def __init__(self, outputs): self.outputs=iter(outputs); self.calls=0
    def generate(self,*args,**kwargs):
        self.calls+=1
        value=next(self.outputs)
        if isinstance(value,Exception): raise value
        return GenerationResult(json.dumps(value) if isinstance(value,dict) else value,self.model,.01,10,10)

FULL={'coverage':'full','evidence_ids':['E1'],'missing_question_spans':[]}
ANSWER={'unit_ids':['E1']}

class AnsweringChecks(unittest.TestCase):
    def run_answer(self, outputs, question='What is the annual leave entitlement?', **kwargs):
        g=FakeGenerator(outputs)
        return Answerer(retriever=FakeRetriever(**kwargs),generator=g).answer(question),g

    def test_01_exact_excerpt_and_application_citation(self):
        result,g=self.run_answer([FULL,ANSWER])
        self.assertEqual(result['status'],'answered')
        self.assertEqual(result['answer'],'Full-time employees receive 22 days per year. [S1]')
        self.assertEqual(result['citations'][0]['filename'],'policy.md')
        self.assertEqual(result['model_calls'],2)

    def test_02_gate_refusal_stops_generation(self):
        r,g=self.run_answer([{'coverage':'none','evidence_ids':[],'missing_question_spans':[]}])
        self.assertEqual(r['status'],'insufficient_evidence'); self.assertEqual(g.calls,1)

    def test_03_partial_requires_question_span(self):
        r,g=self.run_answer([{'coverage':'partial','evidence_ids':['E1'],'missing_question_spans':['salary']},ANSWER],
                            question='What are the leave entitlement and salary?')
        self.assertEqual(r['status'],'partial_answer'); self.assertIn('Missing information for: salary',r['answer'])

    def test_04_unknown_id_repaired_once(self):
        r,g=self.run_answer([FULL,{'unit_ids':['E999']},ANSWER])
        self.assertEqual(r['status'],'answered'); self.assertEqual(g.calls,3); self.assertEqual(r['repair_attempts'],1)

    def test_05_no_unverified_factual_output(self):
        bad={'unit_ids':['E999'],'invented_answer':'Employees get 999 days.'}
        r,g=self.run_answer([FULL,bad,bad])
        self.assertEqual(r['status'],'unverified_answer'); self.assertNotIn('999',r['answer']); self.assertEqual(r['citations'],[])
        self.assertEqual(g.calls,3)

    def test_06_repair_budget_shared_across_stages(self):
        r,g=self.run_answer(['bad json',FULL,{'unit_ids':['E999']}])
        self.assertEqual(r['status'],'unverified_answer'); self.assertEqual(g.calls,3)

    def test_07_service_failure_is_not_refusal(self):
        r,g=self.run_answer([ModelServiceError('local service unavailable')])
        self.assertEqual(r['status'],'model_error'); self.assertEqual(r['citations'],[])

    def test_08_empty_or_non_authoritative_evidence_never_calls_model(self):
        for options,status in [({'empty':True},'empty_index'),({'authoritative':False},'insufficient_evidence')]:
            r,g=self.run_answer([],**options); self.assertEqual(r['status'],status); self.assertEqual(g.calls,0)

    def test_09_malformed_coverage_and_missing_spans_rejected(self):
        units=[{'id':'E1','source_label':'S1','text':'evidence'}]
        for gate in [dict(FULL,coverage=[]),dict(FULL,coverage='partial',missing_question_spans=['invented fact']),dict(FULL,evidence_ids=['E2'])]:
            with self.assertRaises(OutputValidationError): validate_gate(json.dumps(gate),units,'question')

    def test_10_missing_sources_and_wrong_csv_join_rejected(self):
        units=[{'id':'E1','source_label':'S1','text':'product_id: P1\nsupport_tier: Priority'},
               {'id':'E2','source_label':'S2','text':'support_tier: Premium\nresponse_time_hours: 2'}]
        gate=dict(FULL,evidence_ids=['E1','E2'])
        with self.assertRaises(OutputValidationError): validate_selection(json.dumps({'unit_ids':['E1']}),gate,units)
        with self.assertRaises(OutputValidationError): validate_selection(json.dumps({'unit_ids':['E1','E2']}),gate,units)

    def test_11_csv_dependency_added_from_retrieved_records(self):
        from cedo.answering import focus_records
        units=[{'id':'E1','source_label':'S1','text':'tier_id: T1\nsupport_tier: Priority\nresponse_time_hours: 8'},
               {'id':'E2','source_label':'S2','text':'product_id: P1\nproduct_name: Beacon Flow\nsupport_tier: Priority'},
               {'id':'E3','source_label':'S3','text':'support_tier: Premium\nresponse_time_hours: 2'}]
        q="What is Beacon Flow's response target?"
        focused,required=focus_records(units,q)
        self.assertEqual({u['id'] for u in focused},{'E1','E2'})
        self.assertEqual(required,['E2'])
        gate=validate_gate(json.dumps(FULL),focused,q)
        self.assertEqual(set(gate['evidence_ids']),{'E1','E2'})
        self.assertEqual(len(validate_selection(json.dumps({'unit_ids':['E2','E1']}),gate,focused)),2)

    def test_12_unsupported_details_are_explicit(self):
        q="Where are the tickets and prices?"
        units=[dict(id="E1",text="Tickets are at the counter.")]
        gate=dict(FULL,coverage="partial",missing_question_spans=["prices"])
        self.assertEqual(validate_gate(json.dumps(gate),units,q)["missing_question_spans"],["prices"])
        with self.assertRaises(OutputValidationError):
            validate_gate(json.dumps(dict(gate,missing_question_spans=["imaginary"])),units,q)

    def test_13_source_embedded_unknown_citation_is_rejected(self):
        class AmbiguousSource(FakeRetriever):
            def search(self,*args,**kwargs):
                value=super().search(*args,**kwargs)
                value['matches'][0]['text']='Policy\nEntitlement\nEmployees get 22 days [S999].'
                return value
        result=Answerer(retriever=AmbiguousSource(),generator=FakeGenerator([FULL,ANSWER])).answer('What is the entitlement?')
        self.assertEqual(result['status'],'unverified_answer')
        self.assertEqual(result['citations'],[])
        self.assertNotIn('22 days',result['answer'])
    def test_14_compound_question_cannot_silently_drop_a_facet(self):
        units=[{'id':'E1','source_label':'S1','text':'Domestic hotel cap is INR 4500 per night.'},
               {'id':'E2','source_label':'S2','text':'Business travel meals are reimbursed up to INR 900 per person per day.'}]
        q='What are the domestic hotel and meal caps?'
        with self.assertRaises(OutputValidationError):
            validate_selection(json.dumps(ANSWER),dict(FULL,evidence_ids=["E1","E2"]),units)
        both=dict(FULL,evidence_ids=['E1','E2'])
        self.assertEqual(validate_gate(json.dumps(both),units,q)['coverage'],'full')
if __name__=='__main__': unittest.main(verbosity=2)
