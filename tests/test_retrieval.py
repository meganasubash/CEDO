import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import Mock, patch
sys.dont_write_bytecode=True
REPO=Path(__file__).resolve().parents[1]

sys.path.insert(0,str(REPO))
from cedo.retrieval import Retriever
from cedo.config import embedding_signature, local_root

class RetrievalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever=Retriever()
        cls.output = local_root() / 'reports'
        cls.output.mkdir(parents=True, exist_ok=True)

    def test_01_live_development_coverage_without_generation(self):
        cases=json.loads((REPO/'evaluation/dev.json').read_text())
        active=self.retriever.store.active()
        original_ids=set(active.get(include=[])['ids'])
        observed=[]
        with patch('cedo.generation.OllamaGenerator.generate',side_effect=AssertionError('Retrieval must not generate')):
            for c in cases:
                result=self.retriever.search(c['question'])
                with self.subTest(case=c['case_id']):
                    self.assertEqual(result['answerability'],'not_assessed')
                    self.assertFalse(result['generation_called'])
                    self.assertEqual(result['candidates_examined'],15)
                    self.assertLessEqual(len(result['matches']),5)
                    found = {(m['metadata']['document_id'], m['metadata'].get('record_id') or m['metadata']['location'])
                             for m in result['matches']}
                    for doc, loc in zip(c['expected_source_ids'], c['expected_locations'], strict=True):
                        loc = loc.split('.pdf ')[-1].split('.csv record ')[-1].split(' line ')[0]
                        self.assertIn((doc,loc), found)
                    self.assertTrue(all('rerank_score' in m for m in result['matches']))
                    self.assertTrue(all(m['metadata']['authoritative'] for m in result['matches']))
                    self.assertNotIn('HR-LEAVE-V1',{m['metadata']['document_id'] for m in result['matches']})
                    self.assertEqual([m['source_label'] for m in result['matches']],
                                     [f'S{i+1}' for i in range(len(result['matches']))])
                observed.append({'case_id':c['case_id'],'retrieval':result})
        self.assertEqual(original_ids,set(active.get(include=[])['ids']))
        (self.output/'reranked_verified_dev.json').write_text(json.dumps(observed,indent=2))

    def test_02_input_limits(self):
        for question in [None,'','   ','a'*1001,'x '*260]:
            with self.subTest(question_type=type(question).__name__), self.assertRaises(ValueError):
                self.retriever.search(question)
        for value in [0,21,True,1.5]:
            with self.assertRaises(ValueError): self.retriever.search('policy',top_k=value)
        for value in [-.1,2.1,float('nan'),float('inf'),True,'x']:
            with self.assertRaises(ValueError): self.retriever.search('policy',max_distance=value)

    def test_03_empty_index_needs_no_model(self):
        temporary=Path(tempfile.mkdtemp(prefix='retrieval-empty-'))
        r=Retriever(temporary)
        self.assertEqual(r.search('policy')['status'],'empty_index')
        self.assertIsNone(r.embedder)

    def test_04_incompatible_index_fails(self):
        collection=Mock(metadata={'signature':'wrong-model'})
        with patch.object(self.retriever.store,'active',return_value=collection):
            with self.assertRaisesRegex(ValueError,'rebuild'):
                self.retriever.search('policy')
        collection.query.assert_not_called()

    def test_05_superseded_and_future_sources_excluded(self):
        collection=Mock(metadata={'signature':embedding_signature()})
        collection.get.return_value={'ids':['old','future'],'metadatas':[
            {'status':'superseded','effective_date':'2026-01-01'},
            {'status':'current','effective_date':'9999-01-01'}]}
        with patch.object(self.retriever.store,'active',return_value=collection):
            self.assertEqual(self.retriever.search('policy')['status'],'empty_index')
        collection.query.assert_not_called()

    def test_06_database_failure_is_not_no_evidence(self):
        collection=Mock(metadata={'signature':embedding_signature()})
        collection.get.return_value={'ids':['a'],'metadatas':[{'status':'current','effective_date':'2026-01-01'}]}
        collection.query.side_effect=RuntimeError('simulated database failure')
        with patch.object(self.retriever.store,'active',return_value=collection):
            with self.assertRaisesRegex(RuntimeError,'database failure'):
                self.retriever.search('policy')

if __name__=='__main__': unittest.main(verbosity=2)
