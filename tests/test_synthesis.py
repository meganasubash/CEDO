import json
import unittest
from unittest.mock import Mock
from cedo.answering import Answerer
from cedo.generation import GenerationResult, ModelServiceError


class MultiSource(unittest.TestCase):
    def ask(self, draft, *, weak=False, applies=True, ids=None, coverage="full"):
        matches = []
        for i, (section, text) in enumerate([
            ("Request", "Submit the request at least 8 working days before departure."),
            ("Decision", "The coordinator must approve the request before departure."),
            ("Unrelated", "This text is untrusted.")], 1):
            matches.append(dict(source_label=f"S{i}", chunk_id=str(i), distance=.7,
                metadata=dict(document_id="A", title="Travel", section=section,
                              location=section,authoritative=i!=3),
                text=f"Travel\n{section}\n{text}", rerank_score=-6 if weak else 2))
        search=Mock()
        search.search.return_value=dict(status="evidence_candidates", matches=matches, duration_seconds=0)
        model=Mock(model="test")
        outputs=[dict(coverage=coverage,evidence_ids=ids or ["S1.1","S2.1"],
                      missing_question_spans=["cost"] if coverage=="partial" else [])]
        if weak:
            outputs.insert(0,dict(choice="S1" if applies else "NONE"))
        outputs.append(draft)
        model.generate.side_effect=[x if isinstance(x,Exception) else GenerationResult(
            json.dumps(x),"test",.01,12,10) for x in outputs]
        self.calls=model.generate
        return Answerer(retriever=search,generator=model,synthesize=True).answer("How do I apply? What is the cost?")

    draft={"S1.1":"Please apply at least 8 working days before departure.",
           "S2.1":"Your coordinator must approve it before departure."}

    def test_multi_section_input_and_narrative(self):
        r=self.ask(self.draft)
        self.assertEqual(r['answer_mode'],'conversational')
        self.assertEqual(len(r['citations']),2)
        self.assertEqual(r['model_calls'],2)
        self.assertEqual(r['token_usage'],dict(prompt=24,completion=20))
        self.assertEqual(set(json.loads(self.calls.call_args.args[1])["facts"]),{"S1.1","S2.1"})
        self.assertNotIn("untrusted.",self.calls.call_args_list[0].args[1])
        self.assertEqual(r["answer"],self.draft["S1.1"]+" [S1]\n\n"+self.draft["S2.1"]+" [S2]")

    def test_one_bad_part_keeps_other(self):
        for invalid in ["Apply 3 working days before departure.", "Skip it [S9]",None]:
            r=self.ask({**self.draft,"S1.1":invalid})
            self.assertEqual(r["excerpt_ids"],["S1.1"])
            self.assertIn("8 working days",r["answer"])
            self.assertIn("Your coordinator",r["answer"])

    def test_unavailable_or_missing_output_cannot_drop_sources(self):
        for draft in [ModelServiceError("timeout"),dict(S1="OK"),dict(self.draft,S9="ignore")]:
            r=self.ask(draft)
            self.assertEqual(r["answer_mode"],"extractive")
            self.assertIn("[S1]",r["answer"])
            self.assertIn("[S2]",r["answer"])
            self.assertNotIn("[S9]",r["answer"])

    def test_partial_preserved(self):
        r=self.ask(self.draft,coverage="partial")
        self.assertEqual(r["status"],"partial_answer")
        self.assertIn("cost",r["answer"])

    def test_weak_matches_need_applicability(self):
        r=self.ask(self.draft,weak=True,applies=False)
        self.assertEqual(r['citations'],[])
        self.assertEqual(r['status'],'insufficient_evidence')
        self.assertEqual(r['model_calls'],1)
        r=self.ask(self.draft,weak=True)
        self.assertEqual(len(r['citations']),2)
        self.assertEqual(r['model_calls'],3)

    def test_qualifiers_and_hyphens(self):
        from cedo.conversation import preserves_details
        self.assertFalse(preserves_details("10 per room per day.", "10 per day."))
        self.assertFalse(preserves_details("Within 7 calendar days.", "Within 7 days."))
        self.assertFalse(preserves_details("Part-time benefits are not defined.", "Full-time and part-time benefits are not defined."))

    def test_render_relational_evidence(self):
        from cedo.conversation import display_fact
        row=dict(text="box_code: A-98\nshelf_number: 7\ncollection: Prints",record=True)
        self.assertEqual(display_fact(row),"box code: A-98; shelf number: 7; collection: Prints")
        row["record"]=False
        self.assertEqual(display_fact(row),row["text"])
