"""Search for supporting evidence before choosing a conversational fallback."""
import json
import re
from pathlib import Path

from cedo.answering import Answerer
from cedo.conversation import conversational_answer
from cedo.generation import OllamaGenerator, ModelServiceError

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
COMPANY = re.compile(r"\b(northstar|our (?:company|team|office|website|policy|employees)|at work|annual leave|leave policy|expense claims?|travel approval|reimbursement policy|aurora desk|beacon flow|cedar vault|P-10[123])\b", re.I)


LEAVE = r"(?:vacation(?: days?)?|paid time off|time off|days? off|PTO|(?:annual |sick |parental |paid )?leave)"
LEAVE_REQUEST = re.compile(
    rf"\b(?:apply(?:ing)? for|request(?:ing)?|submit(?:ting)?|approve[sd]?|book(?:ing)?|schedule|cancel)"
    rf"\s+(?:(?:a|an|my|some|paid|more|extra)\s+){{0,2}}{LEAVE}\b"
    rf"|\b{LEAVE}\s+(?:request|balance|entitlement|approval|allowance|policy|form)s?\b"
    rf"|\b(?:take|taking)\s+(?:my\s+|some\s+)?(?:time off|PTO|(?:annual |sick |paid )?leave|a day off)\b",
    re.I,
)
GENERAL_FRAMING = re.compile(r"\b(?:in general|generally speaking|at most companies|typically at companies)\b", re.I)


def workplace_request(question):
    return bool(LEAVE_REQUEST.search(question) and not GENERAL_FRAMING.search(question))


class Chat:
    def __init__(self, root=None):
        self.root = root
        self.generator = OllamaGenerator()
        self._company = None

    @property
    def company(self):
        if self._company is None:
            self._company = Answerer(self.root, generator=self.generator)
        return self._company

    def supports_answer(self, question, result):
        excerpts = result["answer"].split("\n\nThe evidence supports only part", 1)[0]
        # Expense rules for one item cannot establish coverage for a different item.
        item = re.search(r"\breimburse(?:ment for)?\s+([\w -]+?)[?!.]*$", question, re.I)
        if item:
            terms = set(re.findall(r"\w+", item[1].lower())) - {"a", "an", "the", "me", "for", "my", "our", "costs", "expenses"}
            if terms and terms.isdisjoint(re.findall(r"\w+", excerpts.lower())):
                return False
        return True

    def answer(self, question, *, history=(), **settings):
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
            return dict(status="input_or_index_error", answer="Enter a question of 1–1,000 characters.", citations=[])
        if re.fullmatch(r"\s*(?:hi|hello|hey|good morning|good afternoon|good evening)[!.?\s]*", question, re.I):
            return dict(status="answered", scope="general", answer="Hi! How can I help?", citations=[])
        scope = "company"
        try:
            context = list(history)
            follow = False
            direct_request = workplace_request(question)
            if context and re.search(r"\b(those|these|them|that answer|the previous|you mentioned|you said)\b|^(tell me more|go on|continue|explain that)\b", question, re.I):
                # Resolve explicit backward references even when the small scope model misses them.
                follow = True
                payload = json.dumps({"previous_turns":context,"new_message":question}, ensure_ascii=False)
                if context[-1]["scope"] == "company":
                    question = f"{question} (Regarding: {context[-1]['question']})"[:1000]
            elif context and not direct_request:
                schema = {"type":"object","properties":{"follow":{"type":"boolean"},"question":{"type":"string"}},"required":["follow","question"],"additionalProperties":False}
                payload = json.dumps({"previous_turns":context,"new_message":question}, ensure_ascii=False)
                rewrite = self.generator.generate((PROMPTS/"followup_v1.txt").read_text(encoding="utf-8"), payload,
                    response_schema=schema, max_tokens=200, keep_alive="2m")
                decision = json.loads(rewrite.text)
                follow = decision["follow"] is True
                if follow:
                    resolved = decision["question"]
                    if not isinstance(resolved,str) or not 0 < len(resolved.strip()) <= 1000:
                        raise ValueError("Invalid follow-up")
                    question = resolved.strip()
            inherit_company = follow and context[-1]["scope"] == "company"
            lookup = question
            if workplace_request(question):
                lookup += " (Annual leave request and approval procedure.)"
            result = self.company.answer(question, lookup=lookup[:1000], **settings)
            if result["status"] in {"answered", "partial_answer"} and not self.supports_answer(question, result):
                result.update(status="insufficient_evidence", coverage="none", citations=[],
                              missing_question_spans=[], answer=None)
            if result["status"] in {"answered", "partial_answer"}:
                result = conversational_answer(self.generator, question, result)
            if result["status"] not in {"insufficient_evidence", "empty_index"}:
                return dict(result, scope="company")
            if not (inherit_company or direct_request or workplace_request(question) or COMPANY.search(question)):
                schema = {"type":"object","properties":{"scope":{"type":"string","enum":["general","company","unclear"]}},"required":["scope"],"additionalProperties":False}
                reply = self.generator.generate((PROMPTS/"scope_v1.txt").read_text(encoding="utf-8"),
                    json.dumps({"question": question}), response_schema=schema, max_tokens=32, keep_alive="2m")
                scope = json.loads(reply.text)["scope"]
            if scope == "company":
                if result["status"] == "empty_index":
                    return dict(result, scope="company")
                if re.search(r"\breimburs", question, re.I):
                    return dict(result, scope="company", answer=(
                        "I could not verify a company-specific answer in the indexed documents.\n\n"
                        "General guidance: Before submitting a claim, ask your expense approver "
                        "whether this item is eligible and which receipts to provide."))
                guidance = self.generator.generate(
                    "Give one or two practical general next steps for this workplace question. "
                    "The company-specific answer is unknown. Never assert an internal policy, "
                    "entitlement, contact detail, portal, or approval process.",
                    question, max_tokens=160, keep_alive="2m")
                return dict(result, scope="company", answer=(
                    "I could not verify a company-specific answer in the indexed documents.\n\n"
                    "General guidance: " + guidance.text))
            if scope != "general":
                return dict(status="clarify", scope="unclear", answer="Is this about Northstar Demo Systems, or would you like a general explanation? Please include the topic in your next question.", citations=[])
            reply = self.generator.generate((PROMPTS/"general_v1.txt").read_text(encoding="utf-8"),
                                            payload if follow else question, max_tokens=512, keep_alive="2m")
            return dict(status="answered", scope="general", answer=reply.text, citations=[], model=reply.model)
        except ModelServiceError as exc:
            return dict(status="model_error", answer=str(exc), citations=[])
        except (KeyError, ValueError, TypeError):
            return dict(status="unverified_answer", answer="I could not verify how to handle this question. Please rephrase it.", citations=[])
