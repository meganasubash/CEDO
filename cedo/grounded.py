"""Question-aware synthesis over bounded, independently verifiable passages."""
import json
import re

from cedo.config import REPO
from cedo.rewriting import anchors
from cedo.generation import ModelServiceError
from cedo.conversation import LITERALS
from cedo.retrieval import body_lines
from cedo.plain_language import faithful_draft, without_heading

WEAK_SCORE = -4


def sections(match):
    """Keep conditions with their section, including wrapped PDF sentences."""
    lines = body_lines(match)
    if match["metadata"].get("record_id"):
        yield "\n".join(lines)
        return
    group = []
    for line in lines:
        if group and re.match(r"^(?:#{1,6}\s+|\d+(?:\.\d+)+\s+[A-Z])", line):
            yield " ".join(group)
            group = []
        group.append(line)
    if group:
        yield " ".join(group)


def context(question, matches, ranker, prompt):
    candidates = []
    seen = set()
    for m in matches:
        if not m["metadata"].get("authoritative", True):
            continue
        for text in sections(m):
            if (m["metadata"].get("page") and not re.search(r"[.!?]", text)
                    and re.match(r"^\d+\s+", text)):
                continue
            if not text or text in seen or " ".join(text.split()) not in " ".join(m["text"].split()):
                continue
            seen.add(text)
            candidates.append(dict(text=text, match=m))
    if not candidates:
        return {}
    ranked = ranker.rank(question, candidates)
    # Reserve space for the strongest section of each retrieved chunk.
    leaders = {}
    for item in ranked:
        leaders.setdefault(item["match"]["chunk_id"], item)
    ordered = list(leaders.values()) + [c for c in ranked if c is not leaders[c["match"]["chunk_id"]]]
    chosen = {}
    budget = 6900 - len((prompt + json.dumps({"question": question, "passages": {}},
                                             ensure_ascii=False)).encode())
    for item in ordered:
        meta = item["match"]["metadata"]
        label = f"P{len(chosen) + 1}"
        display = meta["title"] + " / " + meta["location"] + "\n" + item["text"]
        size = len(json.dumps({label: display}, ensure_ascii=False).encode()) + 2
        if size <= budget:
            chosen[label] = dict(item, display=display)
            budget -= size
    return dict(sorted(chosen.items(), key=lambda pair: -pair[1]["rerank_score"]))


def eligible_passages(question, passages, checks, ranker, searches):
    """Check applicability to the original question before accepting claims or quotes.

    Reuse the weak-match band from the evidence selector. An independent
    reader can rescue a weak match if it extracts an answer from the passage.
    """
    # For compound questions, allow a strong independent match to a
    # planned subquery. The hint never becomes source text.
    complementary = set()
    if len(searches) > 1:
        for hint in searches[:3]:
            ranked = ranker.rank(hint, [dict(p, key=k) for k, p in passages.items()])
            if ranked and ranked[0]["rerank_score"] > 0:
                complementary.add(ranked[0]["key"])
    accepted = {}
    for key, passage in passages.items():
        if key in complementary:
            accepted[key] = passage
            continue
        if passage["rerank_score"] < WEAK_SCORE:
            margin, span = checks.span(question, passage["text"])
            if margin <= 0 or not span.strip():
                continue
        accepted[key] = passage
    # Keep the primary hit, then reserve space for distinct subquestion hits.
    primary = next(iter(accepted), None)
    return {k: accepted[k] for k in sorted(accepted, key=lambda k: (k != primary, k not in complementary))}


def supported(checks, passage, answer):
    if not isinstance(answer, str) or not answer.strip() or re.search(r"[\[\]<>]", answer):
        return False

    def literals(text):
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        return {s.rstrip(".,").casefold() for s in LITERALS.findall(text)}

    # Summaries may omit extraneous quantities but may never introduce them.
    text = passage["text"]
    # Never let the verifier silently approve invented UI labels or quotes.
    for quoted in re.findall(r'["“]([^"”]+)["”]', answer):
        if quoted.strip().casefold() not in text.casefold():
            return False
    if not literals(answer) <= literals(text):
        return False
    # A whole source sentence can be verified directly, including identifiers
    # and links that a statistical entailment model can misclassify.
    if answer in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) or answer == text:
        return True
    if not checks.supports(text, answer):
        return False
    # A long passage may mention all the actors in a claim but associate
    # them with different actions. Check a single supporting sentence too.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    if len(parts) == 1:
        return True
    return any(literals(answer) <= literals(part) and checks.supports(part, answer)
               for part in parts)


def source_sentences(passages):
    """Keep contiguous source sentences for conservative quote recovery."""
    options = {}
    for passage in passages.values():
        body = passage["text"]
        for line in re.split(r"(?<=[.!?])\s+(?=[A-Z])", body):
            if line.endswith((".", "?", "!")) and not re.search(r"[\[\]<>]", line):
                options.setdefault(line, passage)
    return options


def recover(rejected, passages, embedder):
    """Use cosine similarity to find quotes, never to validate a generated claim."""
    options = source_sentences(passages)
    if not rejected or embedder is None or not options:
        return {}
    import numpy as np
    try:
        matrix = np.asarray(embedder.encode([*options, *rejected]))
    except ValueError:
        return {}
    similarities = matrix[len(options):] @ matrix[:len(options)].T
    recovered = {}
    texts = list(options)
    for claim, scores in zip(rejected, similarities):
        if re.search(r"[\[\]<>]", claim):
            continue
        # Strong semantic agreement or shared literal anchors are required.
        # Composite statements can point to different source sentences.
        anchors = set(LITERALS.findall(claim))
        # When a draft combines several quantities, do not append a
        # second passage solely because it mentions an address. It may
        # assign that address to a different action or deadline.
        quantities = {v for v in anchors if v[0].isdigit()}
        remaining = quantities or anchors
        for index in scores.argsort()[::-1]:
            text = texts[index]
            shared = remaining.intersection(LITERALS.findall(text))
            if quantities and anchors != quantities and not shared:
                continue
            if scores[index] < 0.65 and not (shared and scores[index] >= 0.45):
                continue
            if claim in recovered and not shared:
                continue
            recovered.setdefault(claim, []).append((text, options[text]))
            remaining.difference_update(shared)
            if not remaining or len(recovered[claim]) == 3:
                break
    return recovered


def adjacent_quotes(decisions, passages, checks):
    # A summary may compress consecutive conditions. If a single sentence
    # cannot support it, prefer quoting the verified pair over the paraphrase.
    pairs = {}
    for reply, source in decisions.items():
        if source is not None or re.search(r'[\[\]<>"“”]', reply):
            continue
        for p in passages.values():
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", p["text"])
            if len(parts) < 2 or not checks.supports(p["text"], reply):
                continue
            for left, right in zip(parts, parts[1:]):
                pair = left + " " + right
                if not set(LITERALS.findall(reply)) <= set(LITERALS.findall(pair)):
                    continue
                if (pair.endswith((".", "!", "?")) and not re.search(r"[\[\]<>]", pair)
                        and checks.supports(pair, reply)):
                    pairs[reply] = [(left, p), (right, p)]
                    break
            if reply in pairs:
                break
    return pairs


def goal_scores(question, passages, ranker, call, versions):
    """Use a reformulation only to rescore weak evidence, never as a source."""
    prompt = (REPO / "prompts/goal_v1.txt").read_text(encoding="utf-8")
    schema = {"type": "object", "properties": {"question": {"type": "string"}},
              "required": ["question"], "additionalProperties": False}
    versions.append("goal_v1")
    try:
        goal = json.loads(call(prompt, question, schema))["question"]
        if (not isinstance(goal, str) or not 0 < len(goal.strip()) <= 240
                or anchors(goal) != anchors(question) or goal.strip() == question.strip()):
            return {}
    except (ValueError, TypeError, KeyError, ModelServiceError):
        return {}
    ranked = ranker.rank(goal, [dict(p, key=k, text=p["display"]) for k, p in passages.items()])
    return {p["key"]: p["rerank_score"] for p in ranked if p["rerank_score"] > 0}


def recover_parts(question, candidates, selected, call, versions, ranker):
    """Retry an incomplete comparison with verbatim evidence from distinct sources."""
    pool = {}
    for key, passage in candidates.items():
        doc = passage["match"]["metadata"].get("document_id")
        if doc and doc not in pool:
            pool[doc] = key
    if len(pool) < 2:
        return {}, ""
    leaders = {k: candidates[k] for k in list(pool.values())[:4]}
    if not selected.keys() & leaders.keys():
        return {}, ""
    chosen = select_scope(question, leaders, call, versions)
    if len(chosen) < 2 or not selected.keys() & chosen.keys():
        return {}, ""
    prompt = (REPO / "prompts/parts_v1.txt").read_text(encoding="utf-8")
    options = {}
    for key, passage in chosen.items():
        sentences = source_sentences({key: passage})
        if not sentences:
            return {}, ""
        # Require agreement between independent sentence ranking and model selection.
        ranked = ranker.rank(question, [dict(text=t) for t in sentences])
        options[key] = [item["text"] for item in ranked]
    payload = {"question": question, "sources": {
        k: {"title": chosen[k]["match"]["metadata"]["title"], "sentences": lines}
        for k, lines in options.items()}}
    if len((prompt + json.dumps(payload, ensure_ascii=False)).encode()) > 6900:
        return {}, ""
    schema = {"type": "object", "properties": {
        k: {"type": "string", "enum": ["", *lines]} for k, lines in options.items()},
        "required": list(chosen), "additionalProperties": False}
    versions.append("parts_v1")
    try:
        answers = json.loads(call(prompt, payload, schema))
        if (not isinstance(answers, dict) or answers.keys() != chosen.keys()
                or any(answers[k] != options[k][0] for k in chosen)):
            return {}, ""
        return chosen, "\n".join(answers[k] for k in chosen)
    except (ValueError, TypeError):
        return {}, ""


def select_scope(question, passages, call, versions):
    """Resolve competing weak matches before the writer can mix their rules."""
    versions.append("scope_v1")
    prompt = (REPO / "prompts/scope_v1.txt").read_text(encoding="utf-8")
    schema = {"type": "object", "properties": {
        "subject": {"type": "string"},
        "ids": {"type": "array", "items": {"type": "string", "enum": list(passages)},
                "maxItems": len(passages)}},
        "required": ["subject", "ids"], "additionalProperties": False}
    payload = {"question": question, "sources": {k: p["display"] for k, p in passages.items()}}
    try:
        decision = json.loads(call(prompt, payload, schema))
        keys = decision["ids"]
        if (not isinstance(keys, list) or any(k not in passages for k in keys)
                or len(keys) != len(set(keys))):
            return {}
        return {k: p for k, p in passages.items() if k in keys}
    except (ValueError, TypeError, KeyError):
        return {}


def situation_matches(question, sources, call, versions):
    """A supported claim can still apply to the wrong situation."""
    prompt = (REPO / "prompts/applicability_v2.txt").read_text(encoding="utf-8")
    versions.append("applicability_v2")
    schema = {"type": "object", "properties": {
        "request": {"type": "string"}, "source_situation": {"type": "string"},
        "match": {"type": "string", "enum": ["different", "unclear", "same"]}},
        "required": ["request", "source_situation", "match"], "additionalProperties": False}
    payload = {"question": question, "evidence": sources}
    try:
        decision = json.loads(call(prompt, payload, schema))
        return isinstance(decision, dict) and decision.get("match") == "same"
    except (ValueError, TypeError):
        return False


def missing_section(question, passages, citations, checks):
    """Recover one bounded source excerpt when a partial draft missed a section."""
    documents = {c.get("document_id") for c in citations.values()} - {None}
    for passage in passages.values():
        match = passage["match"]
        meta = match["metadata"]
        if (match["source_label"] in citations or meta.get("document_id") not in documents
                or passage["rerank_score"] <= 0 or not meta.get("authoritative", True)):
            continue
        text = passage["text"]
        if meta.get("page"):
            text = without_heading(text, match["text"])
        if not text or re.search(r"[\[\]<>]", text):
            continue
        margin, span = checks.span(question, text)
        if margin <= 0 or not span.strip() or span not in text:
            continue
        # Preserve the lead-in to the answer so qualifications stay attached.
        for end in re.finditer(r"[.!?](?=\s+[A-Z]|$)", text):
            excerpt = text[:end.end()]
            if span in excerpt:
                if len(excerpt) <= 400:
                    return match, excerpt
                break
    return None


def compose(question, matches, ranker, checks, call, result, embedder=None, searches=()):
    """Write once, then bind each sentence to a supporting passage."""
    prompt = (REPO / "prompts/grounded_v2.txt").read_text(encoding="utf-8")
    passages = context(question, matches, ranker, prompt)
    result.update(prompt_versions=[], coverage="none", answer_mode="abstained",
                  company_context=any(m.get("rerank_score", 0) > 0 for m in matches),
                  context_sources={k: v["match"]["source_label"] for k, v in passages.items()})
    if not passages:
        return None
    offered = len(passages)
    scores = {}
    if all(p["rerank_score"] < WEAK_SCORE for p in passages.values()):
        scores = goal_scores(question, passages, ranker, call, result["prompt_versions"])
    accepted = eligible_passages(question, passages, checks, ranker, searches)
    candidates = passages
    priority = sorted(scores, key=scores.get, reverse=True) + list(accepted)
    passages = {k: passages[k] for k in list(dict.fromkeys(priority))[:4]}
    result["excluded_weak_passages"] = offered - len(set(priority))
    result["trimmed_passages"] = len(set(priority)) - len(passages)
    documents = {p["match"]["metadata"].get("document_id") for p in passages.values()}
    scoped = len(documents) > 1 and not scores and all(p["rerank_score"] <= 0 for p in passages.values())
    if scoped:
        passages = select_scope(question, passages, call, result["prompt_versions"])
        if not passages:
            result.update(company_context=True, citation_validation="unconfirmed_applicability")
    result["context_sources"] = {k: v["match"]["source_label"] for k, v in passages.items()}
    if not passages:
        return None
    payload = {"references": [v["display"] for v in passages.values()], "question": question}
    if scoped:
        prompt = (REPO / "prompts/scoped_writer_v1.txt").read_text(encoding="utf-8")
    result["prompt_versions"].append("scoped_writer_v1" if scoped else "grounded_v2")
    draft = call(prompt, payload, None).strip()
    recovered_parts = False
    if draft.upper().startswith("NO_EVIDENCE") and len(passages) == 1 and not scoped:
        retry, draft = recover_parts(question, candidates, passages, call, result["prompt_versions"], ranker)
        if retry:
            passages = retry
            recovered_parts = True
            result["context_sources"] = {k: v["match"]["source_label"] for k, v in passages.items()}
    if not draft or draft.upper().startswith("NO_EVIDENCE"):
        return None
    citations = {}
    used = set()
    lines = []
    decisions = {}
    changed = False
    sentences = re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", draft)
    for sentence in dict.fromkeys(sentences):
        reply = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", sentence).strip()
        if not reply:
            continue
        # Prefer literal matches. Only label paraphrases after entailment checks.
        options = sorted(passages.values(), key=lambda p: reply not in p["text"])
        source = next((p for p in options if supported(checks, p, reply)), None)
        decisions[reply] = source
    pairs = adjacent_quotes(decisions, passages, checks)
    pending = [reply for reply, source in decisions.items() if source is None and reply not in pairs]
    quotes = recover(pending, passages, embedder)
    rejected = len(pending) - len(quotes)
    quotes.update(pairs)
    result.update(removed_headings=0, retained_drafts=0)
    seen = set()
    for statement, verified in decisions.items():
        items = [(statement, verified)] if verified else quotes.get(statement, [])
        for reply, source in items:
            m = source["match"]
            copied = reply in source["text"]
            if copied and m["metadata"].get("page"):
                clean = without_heading(reply, m["text"])
                result["removed_headings"] += int(clean != reply)
                reply = clean
            # A recovered sentence may already contain the next drafted step.
            if (lines and lines[-1][0] == m["source_label"] and len(reply.split()) >= 4
                    and lines[-1][1][-1].casefold().endswith(" " + reply.casefold())):
                continue
            if reply in seen:
                continue
            seen.add(reply)
            # Multiple sentences can carry distinct conditions or come from
            # different sources. Never replace those with one generated claim.
            if not verified and len(items) == 1 and faithful_draft(reply, statement, checks):
                result["retained_drafts"] += 1
                reply = statement
                copied = False
            changed |= not copied
            used.add(id(source))
            label = m["source_label"]
            citations[label] = dict(m["metadata"], source_label=label, supporting_passage=m["text"])
            if lines and lines[-1][0] == label:
                lines[-1][1].append(reply)
            else:
                lines.append((label, [reply]))
    result["restored_quotes"] = sum(map(len, quotes.values())) - result["retained_drafts"]
    result["rejected_claims"] = rejected
    if not lines:
        # Never replace a failed grounding check with an uncited guess.
        result["company_context"] = True
        result["citation_validation"] = "failed"
        return None
    cited = {k: p for k, p in passages.items() if id(p) in used}
    if recovered_parts and (len(cited) != len(passages) or rejected):
        result.update(company_context=True, citation_validation="incomplete_comparison")
        return None
    if (not recovered_parts and not scoped and not any(k in scores or p["rerank_score"] > 0 for k, p in cited.items())
            and not situation_matches(question, [p["display"] for p in cited.values()],
                                      call, result["prompt_versions"])):
        result.update(company_context=True, citation_validation="unconfirmed_applicability")
        return None
    if rejected:
        extra = missing_section(question, passages, citations, checks)
        if extra:
            match, excerpt = extra
            label = match["source_label"]
            lines.append((label, [excerpt]))
            citations[label] = dict(match["metadata"], source_label=label, supporting_passage=match["text"])
            result["supplemented_section"] = True
    result.update(coverage="partial" if rejected else "full", citations=list(citations.values()),
                  citation_validation="passage_entailment_and_literals",
                  answer_mode="conversational" if changed else "extractive")
    paragraphs = [" ".join(parts) + f" [{label}]" for label, parts in lines]
    return "\n\n".join(paragraphs)
