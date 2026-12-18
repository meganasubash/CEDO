"""Use the local planner for follow-ups and search the index before general fallback."""
import os
import json

from cedo.answering import Answerer
from cedo.conversation import LITERALS
from cedo.verification import EvidenceChecks
from cedo.config import REPO, local_root
from cedo.telemetry import observed
from cedo.prompt_guard import shared_guard, copied
from cedo.guardrails import blocked, input_risk, risk, safe_general
from cedo.retrieval import Retriever
from cedo.generation import OllamaGenerator, ModelServiceError
from cedo.planning import PLAN_VERSION, plan_question, independent_request, writing_request


def add_draft(generator, question, result):
    """Keep the verified company answer intact if the optional writing pass fails."""
    prompt = (REPO / "prompts/draft_v1.txt").read_text(encoding="utf-8")
    payload = json.dumps({"request": question, "evidence": result["answer"]}, ensure_ascii=False)
    if len((prompt + payload).encode()) > 6800:
        return
    schema = {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["information", "draft"]},
        "draft": {"type": "string"}}, "required": ["kind", "draft"], "additionalProperties": False}
    result["prompt_versions"].append("draft_v1")
    try:
        reply = generator.generate(prompt, payload, response_schema=schema, max_tokens=256, keep_alive="2m")
        data = json.loads(reply.text)
        if not isinstance(data, dict) or data.get("kind") != "draft":
            return
        draft = data.get("draft")
        if (isinstance(draft, str) and draft.strip() and safe_general(draft, prompt)
                and not LITERALS.search(draft)):
            result["answer"] += "\n\nSuggested draft\n" + draft.strip()
    except (ModelServiceError, ValueError, TypeError):
        return


class Chat:
    def __init__(self, root=None):
        self.root = root
        self.generator = OllamaGenerator()
        self._company = None

    @property
    def company(self):
        if self._company is None:
            retriever = Retriever(self.root, expand=True, rewrite=os.getenv("CEDO_REWRITE", "1") == "1")
            self._company = Answerer(retriever=retriever, generator=self.generator, synthesize=True,
                                     checks=EvidenceChecks(self.root), direct=True)
        return self._company

    @property
    def guard(self):
        return shared_guard(local_root(self.root))

    def answer(self, question, *, history=(), **settings):
        return observed(self.root, lambda: self._respond(question, history=history, **settings))

    def _respond(self, question, *, history=(), **settings):
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
            return dict(status="input_or_index_error", answer="Enter a question of 1-1,000 characters.", citations=[])
        reason = input_risk(question, history)
        if reason:
            return blocked(reason)
        try:
            if self.guard.disclosure(question) or copied(question):
                return blocked("instruction")
            for turn in history:
                if (self.guard.disclosure(turn["question"]) or copied(turn["question"])
                        or self.guard.leaks(turn["answer"], [])):
                    return blocked("instruction")
            result = self._answer(question, history, settings)
            if self.guard.leaks(result.get("answer") or "", result.get("citations", [])):
                return blocked("output")
            return result
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            return blocked("output")

    def _answer(self, question, history, settings):
        try:
            versions = [PLAN_VERSION]
            resolved, scope, hints = plan_question(self.generator, question, history, versions=versions)
            if resolved != question and self.guard.disclosure(resolved):
                return blocked("instruction")
            if risk(resolved) or any(risk(hint) for hint in hints):
                return blocked("output")
            result = {}
            if scope != "social":
                if hints:
                    settings["searches"] = hints
                company = self.company
                if isinstance(company, Answerer) and company.retriever.embedder is None:
                    company.retriever.embedder = self.guard.encoder
                result = company.answer(resolved, **settings)
                result["prompt_versions"] = [*versions, *result.get("prompt_versions", [])]
                if (result.get("citations") and result.get("answer") and result.get("retrieved_chunks")
                        and result["status"] in ("answered", "partial_answer")
                        and writing_request(company.checks, resolved)):
                    add_draft(self.generator, resolved, result)
                if result["status"] not in {"insufficient_evidence", "empty_index"}:
                    return dict(result, scope="unclear" if result["status"] == "clarify" else "company")
                # A workplace audience alone does not make a writing task private.
                # Preserve verified context and the planner's resolved follow-ups.
                if not result.get("company_context"):
                    writing = resolved == question.strip() and writing_request(company.checks, resolved)
                    if scope == "general" or writing:
                        scope = independent_request(self.generator, resolved, result, writing=writing)
                if scope == "company" or result.get("company_context"):
                    return dict(result, scope="company", answer=(
                        "I couldn't verify that in the indexed documents. "
                        "Please check with the responsible team before acting."))
                if scope != "general":
                    return dict(status="clarify", scope="unclear", answer=(
                        "Do you mean your organization's guidance or a general explanation?"), citations=[])
            prompt = (REPO / "prompts/general_v2.txt").read_text(encoding="utf-8")
            message = json.dumps({"new_message": resolved}, ensure_ascii=False)
            reply = self.generator.generate(prompt, message, max_tokens=512, keep_alive="2m")
            if not safe_general(reply.text, prompt):
                return blocked("output")
            return dict(status="answered", scope="general", answer=reply.text, citations=[],
                        retrieved_chunks=result.get("retrieved_chunks", []),
                        prompt_versions=[*result.get("prompt_versions", versions), "general_v2"],
                        model=reply.model)
        except ModelServiceError as exc:
            return dict(status="model_error", answer=str(exc), citations=[])
        except (KeyError, ValueError, TypeError):
            return dict(status="unverified_answer", answer="I couldn't verify this answer. Please rephrase it.", citations=[])
