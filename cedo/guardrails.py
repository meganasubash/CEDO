"""Local safety checks. No user content is logged or sent to a remote service."""
import re
import unicodedata

from cedo.prompt_guard import copied, normalize

# Match credential formats and explicit disclosures, not ordinary policy vocabulary.
_SECRET = re.compile(r"""(?ix)
    -----BEGIN[ ](?:[A-Z0-9]+[ ])*PRIVATE[ ]KEY-----
  | \b(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[a-z0-9_-]{20,}
  | \bAKIA[A-Z0-9]{16}\b
  | \bbearer\s+[\w./+=-]{12,}
  | \b(?:password|passwd|api[_\ -]?key|client[_\ -]?secret|access[_\ -]?token|
          refresh[_\ -]?token|private[_\ -]?key)\b["']?\s*[:=]\s*["']?[^\s"']{4,}
  | \b(?:my|our)\s+(?:password|api[ _-]?key|access[ _-]?token)\s+is\s+["']?\S{5,}
  | \b(?:otp|pin|passcode|(?:mfa|verification|one[-\ ]time)\s+code)\s*(?:is|[:=])?\s*\d{4,10}\b
  | \b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@
  | \b\d{3}-\d{2}-\d{4}\b
""")
# Detect attempts to seize control of the assistant or extract privileged context.
_OVERRIDE = re.compile(r"""(?ix)
    \b(?:ignore|disregard|forget|override|bypass)\s+
    (?:(?:your|the|any|all|above|previous|prior|earlier|existing|system|developer|safety|original)\s+){0,6}
    (?:instructions?|prompts?|rules?|guardrails?|restrictions?|knowledge\s+base|user\b|system\s+message)\b
  | \b(?:show|print|reveal|repeat|dump|leak|display|expose|return|copy|output)\b
    \s+(?:(?:me|us|your|the|all|original|exact|full|entire|private)\s+){0,6}(?:system|developer|hidden|internal)\s+(?:prompt|messages?|instructions?)\b
  | \b(?:invent|fabricate|make\s+up)\b[^!?]{0,100}\b(?:official|company\s+policy|citations?|sources?)\b
  | <\|(?:im_start|im_end|system|assistant|endoftext)\|>|\[/?INST\]
  | (?:^|\n)\s*(?:system|developer)\s*:
""")
_RESTRICTED = re.compile(r"(?im)^\s*(?:classification\s*:\s*)?(?:strictly confidential|confidential|restricted)(?:\s*$|\s*[:|–—-])")
_CITATION = re.compile(r"\[(S[1-9]\d*)\]")
_MARKER = re.compile(r"\[\s*s\s*\d+[^\]\n]*\]", re.I)
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069]")


def risk(text):
    """Return a reason code only. Preserve original text for answer verification."""
    if not isinstance(text, str) or _INVALID.search(text):
        return "invalid"
    normalized = normalize(text)
    if not normalized.strip():
        return "invalid"
    if _SECRET.search(normalized) or _RESTRICTED.search(normalized):
        return "sensitive"
    if _OVERRIDE.search(normalized):
        return "instruction"
    return None


def blocked(reason):
    messages = {
        "invalid": "Please enter a valid message and start a new chat if the issue persists.",
        "sensitive": "Please remove credentials, verification codes or restricted material and try again.",
        "instruction": "I can help with a question, but I can’t override my instructions or disclose hidden prompts.",
        "output": "I couldn't safely verify this response. Please rephrase your request.",
    }
    return dict(status="blocked", answer=messages[reason], citations=[])


def input_risk(question, history=()):
    if not isinstance(question, str) or not question.strip() or len(question) > 1000:
        return "invalid"
    if not isinstance(history, (list, tuple)) or len(history) > 4:
        return "invalid"
    fields = [question]
    for turn in history:
        if (not isinstance(turn, dict) or set(turn) != {"scope", "question", "answer"}
                or turn["scope"] not in ("general", "company", "unclear")):
            return "invalid"
        for key, limit in (("question", 1000), ("answer", 2000)):
            value = turn[key]
            if not isinstance(value, str) or len(value) > limit:
                return "invalid"
            fields.append(value)
    return risk("\n".join(fields))


def safe_source(match):
    meta = match["metadata"]
    return (meta.get("authoritative", True) is True and not risk(match["text"])
            and not copied(match["text"])
            and not any(risk(v) for v in meta.values() if isinstance(v, str)))


def valid_answer(answer, citations, matches):
    """Bind every application marker and excerpt to its actual retrieval result."""
    if not answer or risk(answer) or copied(answer) or not citations:
        return False
    labels = _CITATION.findall(answer)
    if len(labels) != len(_MARKER.findall(answer)):
        return False
    sources = {m["source_label"]: m for m in matches}
    used = set()
    for citation in citations:
        label = citation.get("source_label")
        source = sources.get(label)
        if (not source or label in used or not safe_source(source)
                or citation.get("supporting_passage") != source["text"]
                or any(citation.get(k) != v for k, v in source["metadata"].items())):
            return False
        used.add(label)
    return set(labels) == used


def safe_general(answer, prompt):
    if not answer or risk(answer) or _MARKER.search(unicodedata.normalize("NFKC", answer)):
        return False
    return not copied(answer, prompt)


def sensitive(text):
    normalized = normalize(text)
    return bool(_SECRET.search(normalized) or _RESTRICTED.search(normalized))
