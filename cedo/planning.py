"""Plan searches in natural language. Search terms are hints, never evidence."""
import json

from cedo.config import REPO
from cedo.generation import ModelServiceError
from cedo.rewriting import anchors


def plan_question(generator, question, history):
    query = {"type": "string"}
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"scope": {"type": "string", "enum": [
                  "company", "general", "unclear", "social"]},
                  "follow": {"type": "boolean"}, "standalone": query,
                  "searches": {"type": "array", "items": query, "maxItems": 3}},
              "required": ["scope", "follow", "standalone", "searches"]}
    prompt = (REPO / "prompts/plan_v2.txt").read_text(encoding="utf-8")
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
        follow = bool(turns and plan["follow"])
        resolved = plan["standalone"] if follow else question
        if (not isinstance(resolved, str) or not 0 < len(resolved.strip()) <= 1000
                or not anchors(question) <= anchors(resolved)
                or not anchors(resolved) <= anchors(data)):
            raise ValueError
        scope = "company" if follow and turns[-1]["scope"] == "company" else plan["scope"]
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
