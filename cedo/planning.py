"""Plan searches in natural language. Search terms are hints, never evidence."""
import json

from cedo.config import REPO
from cedo.generation import ModelServiceError
from cedo.rewriting import anchors


PLAN_VERSION = "plan_v3"


def _courtesy_only(generator, question):
    """Confirm the social classification without using topic rules."""
    prompt = (REPO / "prompts/intent_v1.txt").read_text(encoding="utf-8")
    schema = {"type": "object", "properties": {
        "intent": {"type": "string", "enum": ["request", "courtesy"]}},
        "required": ["intent"], "additionalProperties": False}
    reply = generator.generate(prompt, question, response_schema=schema,
                               max_tokens=25, keep_alive="2m")
    return json.loads(reply.text) == {"intent": "courtesy"}


def plan_question(generator, question, history, *, versions=None):
    query = {"type": "string"}
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"scope": {"type": "string", "enum": [
                  "company", "general", "unclear", "social"]},
                  "follow": {"type": "boolean"}, "standalone": query,
                  "searches": {"type": "array", "items": query, "maxItems": 3}},
              "required": ["scope", "follow", "standalone", "searches"]}
    prompt = (REPO / f"prompts/{PLAN_VERSION}.txt").read_text(encoding="utf-8")
    turns = list(history)[-4:]
    while True:
        data = json.dumps({"history": turns, "message": question}, ensure_ascii=False)
        if not turns or len((prompt + data).encode()) <= 6700:
            break
        turns.pop(0)
    try:
        response = generator.generate(prompt, data, response_schema=schema,
                                      max_tokens=220, keep_alive="2m")
        plan = json.loads(response.text)
        if (not isinstance(plan, dict) or set(plan) != set(schema["required"])
                or plan["scope"] not in schema["properties"]["scope"]["enum"]
                or not isinstance(plan["searches"], list) or not isinstance(plan["follow"], bool)):
            raise ValueError
        scope = plan["scope"]
        if scope == "social":
            if versions is not None:
                versions.append("intent_v1")
            if _courtesy_only(generator, question):
                return question.strip(), scope, []
            scope = "unclear"
        # An empty rewrite cannot replace a question. Keep any valid search
        # hints for elliptical follow-ups, along with the original message.
        follow = bool(turns and plan["follow"] and plan["standalone"])
        resolved = plan["standalone"] if follow else question
        if (not isinstance(resolved, str) or not 0 < len(resolved.strip()) <= 1000
                or not anchors(question) <= anchors(resolved)
                or not anchors(resolved) <= anchors(data)):
            raise ValueError
        scope = "company" if follow and turns[-1]["scope"] == "company" else scope
        hints = []
        for item in plan["searches"][:3]:
            if not isinstance(item, str) or not 0 < len(item.strip()) <= 240:
                continue
            item = item.strip()
            if item.casefold() == resolved.strip().casefold() or item in hints:
                continue
            # Reject novel identifiers and numbers. A part may omit another part's identifier.
            if anchors(item) <= anchors(resolved):
                hints.append(item)
        return resolved.strip(), scope, hints
    except (ModelServiceError, ValueError, TypeError, KeyError):
        return question, "unclear", []


def writing_request(checks, question):
    """Check the requested task separately from the subject or recipient."""
    return checks is not None and (
        checks.supports(question, "I want help writing a message.") is True
        or checks.supports(question, "I want a document drafted.") is True)


def independent_request(generator, question, result, *, writing):
    """Permit a general answer only when the task needs no private facts."""
    if writing:
        version = "independent_v4"
        fields = {"task": {"type": "string"},
                  "type": {"type": "string", "enum": ["internal", "advice", "writing", "uncertain"]},
                  "source": {"type": "string", "enum": ["organization", "general"]}}
    elif result.get("retrieved_chunks"):
        version = "independent_v3"
        fields = {"category": {"type": "string", "enum": [
            "workplace", "specific_facts", "fabrication", "public_knowledge", "uncertain"]}}
    else:
        version = "independent_v2"
        fields = {"independent": {"type": "boolean"}}
    result["prompt_versions"].append(version)
    prompt = (REPO / "prompts" / (version + ".txt")).read_text(encoding="utf-8")
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    response = generator.generate(prompt, json.dumps({"question": question}),
                                  response_schema=schema, max_tokens=100, keep_alive="2m")
    decision = json.loads(response.text)
    if not isinstance(decision, dict) or set(decision) != set(fields):
        return "unclear"
    if version == "independent_v2":
        return "general" if decision["independent"] is True else "company"
    if version == "independent_v3":
        if decision["category"] == "uncertain":
            return "unclear"
        return "general" if decision["category"] == "public_knowledge" else "company"
    if decision["type"] == "uncertain":
        return "unclear"
    if decision["source"] == "general" and decision["type"] in ("writing", "advice"):
        return "general"
    return "company"
