"""Generate a bounded alternative search query using the local model."""
import json
import re

from cedo.config import REPO
from cedo.generation import ModelServiceError, OllamaGenerator


def anchors(text):
    identifiers = re.findall(r"\b(?:[\w-]*\d[\w-]*|[A-Z]+-[A-Z]+)\b", text)
    values = {word.casefold() for word in identifiers}
    if re.search(r"\b(?:not|cannot|never|without|no|unable|unavailable)\b|n['’]t\b", text, re.I):
        values.add("<negative>")
    return values


def rewrite_query(question):
    prompt = (REPO / "prompts/rewrite_v1.txt").read_text(encoding="utf-8")
    schema = {"type": "object", "properties": {"query": {"type": "string"}},
              "required": ["query"], "additionalProperties": False}
    try:
        reply = OllamaGenerator().generate(prompt, json.dumps({"question": question}, ensure_ascii=False),
                                            response_schema=schema, max_tokens=80, keep_alive="2m")
        data = json.loads(reply.text)
    except (ModelServiceError, ValueError):
        return None, "unavailable"
    query = data.get("query") if isinstance(data, dict) else None
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 240:
        return None, "invalid"
    query = query.strip()
    if re.findall(r"\w+", query.casefold()) == re.findall(r"\w+", question.casefold()):
        return None, "unchanged"
    if anchors(question) != anchors(query):
        return None, "changed_constraints"
    return query, "rewritten"
