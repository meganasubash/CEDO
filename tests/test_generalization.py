import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from cedo.planning import plan_question
from cedo.answering import make_units,focus_records,validate_selection,OutputValidationError
from cedo.retrieval import Retriever


class GeneralizationChecks(unittest.TestCase):
    def plan(self,q,history=(),**options):
        generator=Mock()
        plan=dict(scope='general',follow=False,standalone='',searches=[])
        plan.update(options)
        generator.generate.return_value=SimpleNamespace(text=json.dumps(plan))
        return plan_question(generator,q,history)

    def test_novel_numbers_removed(self):
        self.assertEqual(self.plan('Find R22',searches=['Find R99','R22 status','R22 status'])[2],['R22 status'])

    def test_follow_up_retains_scope(self):
        question,scope,_=self.plan('What about Sundays?',[dict(scope='company',question='Where is reception?')],
            follow=True,standalone='Where is reception on Sundays?')
        self.assertEqual(scope,'company')
        self.assertIn('reception',question)

    def test_invalid_follow_up_does_not_replace_question(self):
        question,scope,_=self.plan('How about B20?',[dict(scope='company',question='Describe B10')],
            follow=True,standalone='Describe B10')
        self.assertEqual(question,'How about B20?')
        self.assertEqual(scope,'unclear')

    def test_original_plus_distinct_parts(self):
        r=Retriever.__new__(Retriever)
        r.reranker=None
        r.embedder=Mock()
        r.embedder.tokenizer.encode.return_value.ids=[10]
        def hits(*keys):
            return dict(status='evidence_candidates',snapshot_id='a',matches=[dict(chunk_id=k) for k in keys])
        r._search=Mock(side_effect=[hits('a','b','c'),hits('b','d'),hits('e','f')])
        found=r.search_parts('original',['first','second'],top_k=4,max_distance=.6)
        self.assertEqual([x["chunk_id"] for x in found["matches"]],['a','b','e','d'])
        self.assertEqual([x["source_label"] for x in found["matches"]],['S1','S2','S3','S4'])
        self.assertEqual([x.args for x in r._search.call_args_list],[(s,4,.6) for s in ['original','first','second']])

    def test_concurrent_reindex_does_not_mix_sources(self):
        r=Retriever.__new__(Retriever)
        r.reranker=None
        r.embedder=Mock()
        r.embedder.tokenizer.encode.return_value.ids=[10]
        r._search=Mock(side_effect=[dict(status='ok',snapshot_id='a',matches=[]),dict(snapshot_id='b')])
        r.search=Mock(return_value='fresh')
        self.assertEqual(r.search_parts('original',['other'],top_k=5,max_distance=.9),'fresh')

    def test_new_table_columns(self):
        data=['flora: Lotus\nzone_code: Z6','zone_code: Z2\nkeeper: Alex','zone_code: Z6\nkeeper: Sam']
        rows=[dict(id=str(i),source_label=f'S{i}',record=True,text=t) for i,t in enumerate(data)]
        focused,named=focus_records(rows,'Who tends the Lotus?')
        self.assertEqual(named,['0'])
        self.assertEqual(focused,[rows[0],rows[2]])
        with self.assertRaises(OutputValidationError):
            validate_selection('{"unit_ids":["0","1"]}',dict(evidence_ids=['0','1']),rows)

    def test_matching_section_and_title_can_have_content(self):
        meta=dict(title='Stone',section='Stone',document_id='A')
        u=make_units([dict(source_label='S1',text='Stone\nStone\nMade from granite.',metadata=meta)])
        self.assertEqual(u[0]['text'],'Made from granite.')

    def test_writer_swapping_claims_cannot_misattribute_sources(self):
        from cedo.conversation import synthesize_answer
        encoder=Mock()
        encoder.encode.return_value=[[1,0],[0,1],[0,1],[1,0]]
        selected=[dict(id="S1.1",source_label="S1",text="Use the west door."),
                  dict(id="S2.1",source_label="S2",text="Store coats downstairs.")]
        call=Mock(return_value=json.dumps({"S1.1":"Leave coats downstairs.","S2.1":"Use the west door."}))
        result={}
        reply=synthesize_answer(call,"Where?",selected,result,"fallback",encoder)
        self.assertEqual(reply,"Use the west door. [S1]\n\nStore coats downstairs. [S2]")
        self.assertEqual(result["misaligned_ids"],["S1.1","S2.1"])

    def test_missed_semantic_leader_can_be_restored(self):
        from cedo.answering import review_parts
        call=Mock(return_value='{"additional_ids":["B"]}')
        gate=dict(evidence_ids=["A"])
        units=[dict(id=x,text=x,source_label=x) for x in "ABC"]
        matches=[dict(source_label=x,search_leader=x!="C") for x in "ABC"]
        review_parts(call,"Question",gate,units,matches,dict(prompt_versions=[]))
        self.assertEqual(gate["evidence_ids"],["A","B"])
        self.assertNotIn("C",call.call_args.args[1]["remaining"])

    def test_expansion_cannot_import_unrelated_high_scoring_hit(self):
        r=Retriever.__new__(Retriever)
        r.embedder=Mock()
        r.embedder.tokenizer.encode.return_value.ids=[1]
        r.reranker=Mock()
        r.reranker.rank.return_value=[dict(chunk_id="distractor",rerank_score=-12)]
        r._search=Mock(side_effect=[dict(status="evidence_candidates",snapshot_id="a",matches=[dict(chunk_id="original",rerank_score=3)]),
                                     dict(snapshot_id="a",matches=[dict(chunk_id="distractor",rerank_score=9)])])
        items=r.search_parts("intent",["expansion"],top_k=5,max_distance=2)["matches"]
        self.assertEqual([m["chunk_id"] for m in items],["original"])
        self.assertEqual(r.reranker.rank.call_args.args[0],"intent")
