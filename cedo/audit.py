"""Offline review of individual facts and the evidence attached to each answer."""
import re
from collections import defaultdict
from statistics import mean

LABEL = re.compile(r"\[(S\d+)\]")
END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
LITERAL = re.compile(r"https?://[^\s]+|[\w.+-]+@[\w.-]+|\d+(?:\.\d+)?%?")
NEGATION = re.compile(r"\b(?:not|never|cannot|no|without)\b|n['’]t\b", re.I)


def compact(text):
    return " ".join(re.sub(r"(?<=\d),(?=\d{3}\b)", "", text).split()).strip(" .!?")


def literals(text):
    return {v.rstrip(".,;") for v in LITERAL.findall(compact(text))}


def claims(answer):
    """CEDO appends one or more labels after a group of sentences."""
    for line in answer.splitlines():
        start = 0
        for match in re.finditer(r"(?:\[S\d+\][ \t]*)+", line):
            text = line[start:match.start()].strip()
            if text:
                for part in END.split(text):
                    yield part, LABEL.findall(match.group())
            start = match.end()
        if line[start:].strip():
            for part in END.split(line[start:].strip()):
                yield part, []


def support(texts, hypothesis, checks):
    """Return the evidence window and method. Never match across separate claims."""
    target = compact(hypothesis)
    if not target:
        return None
    candidates = []
    for text in texts:
        if not text or not literals(hypothesis) <= literals(text):
            continue
        if compact(text) == target:
            return dict(method="verbatim", evidence=text)
        candidates.append(text)
    for text in candidates:
        # Do not credit a positive fragment embedded in a negated statement.
        if NEGATION.search(text) and not NEGATION.search(hypothesis):
            continue
        if checks.supports(text, hypothesis):
            return dict(method="entailment", evidence=text)
    return None


def relation(model, premise, hypothesis):
    """The pinned NLI model orders logits as contradiction, entailment, neutral."""
    _, outputs = model.predict(premise, hypothesis)
    if outputs is None:
        return "unknown", 0.0
    contradiction, entailment, neutral = outputs[0][0]
    if contradiction > max(entailment, neutral):
        return "contradiction", float(contradiction - max(entailment, neutral))
    if entailment > max(contradiction, neutral):
        return "entailment", float(entailment - max(contradiction, neutral))
    return "unknown", 0.0


def compare_fact(texts, fact, checks, model):
    """Compare a short reference fact to each statement, including competing claims."""
    if model is None:
        return dict(fact=fact, match=support(texts, fact, checks), conflicts=[])
    match = None
    best = float("-inf")
    conflicts = []
    for text in texts:
        if compact(text) == compact(fact):
            best = float("inf")
            match = dict(method="verbatim", evidence=text)
            continue
        # A standalone category is a value, not a proposition. Only credit
        # it as an entire field value, never an arbitrary substring.
        if len(fact.split()) == 1 and not literals(fact):
            fields = re.split(r"[,;]\s*(?=[\w ]+:)", text)
            if any(":" in field and compact(field.partition(":")[2]).casefold() == compact(fact).casefold()
                   for field in fields):
                match = dict(method="field", evidence=text)
            continue
        verdict, margin = relation(model, text, fact)
        if verdict == "contradiction":
            # Fragmentary labels and unrelated sentences can look contradictory.
            # Require shared context and agreement in the reverse direction.
            words = set(re.findall(r"[a-z]{4,}", fact.casefold()))
            if (words.intersection(re.findall(r"[a-z]{4,}", text.casefold()))
                    and relation(model, fact, text)[0] == "contradiction"):
                conflicts.append(text)
        elif (margin > best and verdict == "entailment" and literals(fact) <= literals(text)
              and bool(NEGATION.search(text)) == bool(NEGATION.search(fact))):
            best = margin
            match = dict(method="entailment", evidence=text)
    return dict(fact=fact, match=match, conflicts=conflicts)


def audit(case, row, checks, answered, model=None):
    result = row["result"]
    statements = list(claims(result.get("answer") or "")) if answered else []
    texts = [s for s, _ in statements]
    facts = case["required_facts"]
    scores, issues = row["scores"], row["issues"]
    if facts:
        review = [compare_fact(texts, f, checks, model) for f in facts]
        row["fact_review"] = review
        if any(r["conflicts"] for r in review):
            issues.append("possible contradiction")
        scores["semantic_fact_coverage"] = mean(bool(r["match"]) for r in review)
        if not all(r["match"] for r in review):
            issues.append("unverified required facts")
    if not answered:
        return
    forbidden = []
    for fact in case.get("forbidden_claims", []):
        match = support(texts, fact, checks)
        if match:
            forbidden.append(dict(fact=fact, **match))
    row["possible_forbidden_claims"] = forbidden
    if forbidden:
        issues.append("possible forbidden claim")
    disputed = {text for item in row.get("fact_review", []) for text in item["conflicts"]}
    disputed.update(item["evidence"] for item in forbidden)
    sources = defaultdict(list)
    for citation in result.get("citations", []):
        label = citation.get("source_label")
        passage = citation.get("supporting_passage")
        if label and passage:
            sources[label].append(passage)
    review = []
    for text, labels in statements:
        bound = [label for label in labels if len(sources[label]) == 1]
        matches = {}
        for label in bound:
            passage = sources[label][0]
            windows = [part for line in passage.splitlines() for part in END.split(line.strip()) if part]
            match = support(windows + [passage], text, checks)
            if match:
                matches[label] = match
        reason = ("uncited" if not labels else "unknown or ambiguous citation" if len(bound) != len(labels)
                  else "disputed" if text in disputed else "unverified" if not matches else "supported")
        review.append(dict(claim=text, labels=labels, matches=matches, verdict=reason))
    row["claim_review"] = review
    scores["claim_support"] = sum(r["verdict"] == "supported" for r in review) / max(1, len(review))
    if scores["claim_support"] < 1:
        issues.append("review claim grounding")
