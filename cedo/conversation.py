"""Rewrite selected evidence by source while keeping citations application-owned."""
import json
import re

from cedo.generation import ModelServiceError

LITERALS = re.compile(r"https?://[^\s]+|[\w.+-]+@[\w.-]+\.\w+|\d[\d,]*(?:\.\d+)?")
# Domain-independent semantic operators. Never use them to route questions.
CONDITIONS = (
    (r"\bat least\b", r"\bat least\b|\bminimum\b|\bor more\b"),
    (r"\bmust\b", r"\b(?:must|need(?:s)? to|required|has to|have to)\b"),
    (r"\bbefore\b", r"\b(?:before|prior to|in advance|ahead of)\b"),
    (r"\bup to\b", r"\b(?:up to|at most|maximum|no more than)\b"),
)


def preserves_details(source, reply):
    def literals(value):
        words = "zero one two three four five six seven eight nine ten".split()
        value = re.sub(r"\b(?:" + "|".join(words) + r")\b", lambda m: str(words.index(m[0].lower())), value, flags=re.I)
        return {match.rstrip(".,;") for match in LITERALS.findall(value)}
    def qualifiers(text):
        # Preserve rate denominators and compound time units in policy data.
        return set(re.findall(r"\b(?:per [a-z]+|[a-z]+-[a-z]+)\b", text.lower()))
    def units(text):
        # If a number modifies a word, that word must survive the rewrite.
        return re.findall(r"\b\d+(?:[.,]\d+)? +([a-z]+)\b", text.lower())
    return (isinstance(reply, str) and bool(reply.strip())
            and all(word in reply.lower().split() or re.search(r"\b" + word + r"\b", reply, re.I)
                    for word in units(source))
            and qualifiers(source) == qualifiers(reply)
            and not re.search(r"\[|\]|<|>", reply)
            and (not re.search(r"\b(?:never|not|cannot)\b", source, re.I)
                 or re.search(r"\b(?:never|not|cannot|unspecified)\b|n['\u2019]t\b", reply, re.I))
            and len(reply.split()) <= 2 * len(source.split()) + 8
            and literals(source) == literals(reply)
            and all(not re.search(key, source, re.I) or re.search(required, reply, re.I)
                    for key, required in CONDITIONS))


def display_fact(unit):
    """Expose arbitrary table fields as labels without fabricating relationships."""
    if not unit.get("record"):
        return unit["text"]
    entries = []
    for line in unit["text"].splitlines():
        key, sep, value = line.partition(": ")
        if not sep:
            return unit["text"]
        entries.append(key.replace("_", " ") + ": " + value)
    return "; ".join(entries)


def mismatched_claims(facts, claims, embedder):
    """Reject text that aligns better with another fact than its citation."""
    if embedder is None or len(facts) < 2:
        return set()
    keys = list(facts)
    replies = [claims[k] if isinstance(claims[k], str) else "" for k in keys]
    try:
        vectors = embedder.encode(list(facts.values()) + replies)
    except (ValueError, RuntimeError):
        # A rewrite outside the local token budget cannot be checked.
        return set(keys)
    sources = vectors[:len(keys)]
    mismatched = set()
    for i, vector in enumerate(vectors[len(keys):]):
        scores = [sum(x*y for x,y in zip(vector, src)) for src in sources]
        if max(scores) > scores[i]:
            mismatched.add(keys[i])
    return mismatched


def synthesize_answer(call, question, selected, result, fallback, embedder=None):
    """Generate a single narrative. Bind claims back to the approved excerpts."""
    from cedo.config import REPO

    facts = {u["id"]: display_fact(u) for u in selected}
    payload = {"question": question, "facts": facts}
    prompt = (REPO / "prompts/synthesis_v1.txt").read_text(encoding="utf-8")
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in facts},
              "required": list(facts), "additionalProperties": False}
    try:
        claims = json.loads(call(prompt, payload, schema))
        if not isinstance(claims, dict) or claims.keys() != facts.keys():
            raise ValueError
    except (ModelServiceError, ValueError, TypeError):
        result["synthesis_fallback"] = "generation_or_citations"
        return fallback

    mismatched = mismatched_claims(facts, claims, embedder)
    if mismatched:
        result["misaligned_ids"] = sorted(mismatched)
    paragraphs = {}
    rewritten = False
    for unit in selected:
        label = unit["source_label"]
        source = facts[unit["id"]]
        reply = claims[unit["id"]]
        checked_source = source
        if unit.get("record"):
            result.setdefault("formatted_records", []).append(unit["id"])
            # The citation already carries the row identifier. Its omission in
            # prose is harmless if the user did not ask about that identifier.
            lines = unit["text"].splitlines()
            identifier = unit.get("record_id")
            if (identifier and isinstance(reply, str) and identifier.casefold() not in question.casefold()
                    and identifier.casefold() not in reply.casefold()):
                lines = [line for line in lines if line.partition(": ")[2] != identifier]
                checked_source = display_fact(dict(unit, text="\n".join(lines)))
            values = [line.partition(": ")[2] for line in lines]
            if not isinstance(reply, str) or any(v.casefold() not in reply.casefold() for v in values):
                reply = source
        if unit["id"] in mismatched or not preserves_details(checked_source, reply):
            result.setdefault("excerpt_ids", []).append(unit["id"])
            reply = source
        rewritten |= reply.strip() != source
        paragraphs.setdefault(label, []).append(reply.strip())
    lines = [" ".join(parts) + f" [{label}]" for label, parts in paragraphs.items()]
    if result.get("formatted_records"):
        result.update(answer_mode="formatted", citation_validation="source_fields_and_literal_checks")
    if rewritten:
        result.update(answer_mode="conversational", citation_validation="source_labels_and_literal_checks")
    _, separator, missing = fallback.partition("The evidence supports only part")
    return "\n\n".join(lines) + ("\n\n" + separator + missing if separator else "")
