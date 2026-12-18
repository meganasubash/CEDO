"""Build a bounded set of complementary evidence for the original question."""
import json
from cedo.config import REPO
from cedo.answering import (OutputValidationError, checked_ids, fields, linked,
                            parse_object, review_parts)


def shortlist(checks, ranker, question, searches, matches, units):
    # Generated searches may recover complementary passages, but cannot by
    # themselves establish that an unrelated source answers the original.
    pool = [m for m in matches if any(u["source_label"] == m["source_label"] for u in units)]
    if not pool:
        return [], {}, set()
    scores = {}
    spans = {}
    for m in pool:
        key = m["source_label"]
        margin, span = checks.span(question, m["text"])
        scores[key] = margin + m["rerank_score"]
        spans[key] = span
    best = max(scores.values())
    # Logit margins are ranking signals, not probabilities. Use a relative
    # band for near ties and an absolute floor to abstain on uniformly poor hits.
    chosen = {k for k, score in scores.items() if score >= max(-12, best - 4)}
    for query in searches[:3]:
        ranked = ranker.rank(query, [dict(m) for m in pool])
        hit = ranked[0]
        key = hit["source_label"]
        if hit["rerank_score"] > 0 and scores[key] >= -14:
            chosen.add(key)
    # Page-level similarity can hide the most relevant sentence. Recover
    # strong individual statements even if the surrounding text scores poorly.
    ranked_units = ranker.rank(question, [dict(u) for u in units])
    direct = {u["id"] for u in ranked_units if u["rerank_score"] >= max(0, ranked_units[0]["rerank_score"] - 4)}
    chosen.update(u["source_label"] for u in units if u["id"] in direct)

    # Preserve linked tables and adjacent conditions of selected short sections.
    tables = [fields(u) for u in units if u["record"] and u["source_label"] in chosen]
    for unit in units:
        if unit["record"] and any(linked(fields(unit), row) for row in tables):
            chosen.add(unit["source_label"])
    selected = []
    for key in sorted(chosen, key=lambda k: (-scores[k], k)):
        group = [u for u in units if u["source_label"] == key]
        span = " ".join(spans[key].split())
        # Put the probable answer first while retaining neighboring facts.
        if span:
            group.sort(key=lambda u: span not in " ".join(u["text"].split()))
        # Use individual evidence scores to separate topics on long pages.
        if len(group) > 3 and any(u["id"] in direct for u in group):
            group = [u for u in group if u["id"] in direct or
                     (span and span in " ".join(u["text"].split()))]
        selected.extend(group)
    # Only independently relevant statements or linked records get a
    # second review. The model still decides whether they fill a real gap.
    direct.update(u["id"] for u in selected if u["record"] and tables)
    return selected, {k: round(v, 2) for k, v in scores.items() if v != float("-inf")}, direct


def assess(call, checks, ranker, question, searches, matches, units, labels, result):
    units, scores, direct = shortlist(checks, ranker, question, searches, matches, units)
    result["evidence_scores"] = scores
    # When evidence is ambiguous, don't turn retrieved workplace material
    # into an invitation to guess from model knowledge.
    result["company_context"] = any(m["rerank_score"] > 0 for m in matches)
    result["prompt_versions"] = []
    gate = dict(coverage="none", evidence_ids=[], missing_question_spans=[])
    if not units:
        return gate
    prompt = (REPO / "prompts/evidence_gate_v4.txt").read_text(encoding="utf-8")
    result["prompt_versions"].append("evidence_gate_v4")
    sections = {}
    payload = {"question": question, "sources": sections}
    allowed = {}
    for u in units:
        label = u["source_label"]
        section = sections.setdefault(label, {"context": labels[label], "facts": {}})
        section["facts"][u["id"]] = u["text"]
        if len((prompt + json.dumps(payload, ensure_ascii=False)).encode()) > 6500:
            del section["facts"][u["id"]]
            if not section["facts"]:
                del sections[label]
            continue
        allowed[u["id"]] = u
    if not allowed:
        raise OutputValidationError("No evidence fits in the model context.")
    schema = {"type": "object", "properties": {
        "coverage": {"type": "string", "enum": ["none", "unclear", "partial", "full"]},
        "ids": {"type": "array", "items": {"type": "string", "enum": list(allowed)},
                "maxItems": min(10, len(allowed))}},
        "required": ["coverage", "ids"], "additionalProperties": False}
    choice = parse_object(call(prompt, payload, schema), schema["required"])
    coverage = choice["coverage"]
    if coverage not in schema["properties"]["coverage"]["enum"]:
        raise OutputValidationError("Invalid coverage.")
    ids = checked_ids(choice["ids"], allowed, 10)
    if coverage == "unclear":
        gate["coverage"] = coverage
        return gate
    conflict = (coverage == "none" and bool(ids)) or (coverage != "none" and not ids)
    if conflict:
        # A contradiction is not permission to switch to generic advice.
        # Recheck the proposed evidence independently and fail closed.
        result["company_context"] = True
        result["repair_attempts"] += 1
        if not ids:
            return gate
    if ids:
        chosen = {allowed[key]["source_label"] for key in ids}
        # A contradictory refusal needs independent evidence before a second
        # model decision can promote a related passage to a partial answer.
        if conflict and not any(scores.get(label, float("-inf")) > 0 for label in chosen):
            result["coverage_review"] = "unsupported_conflict"
            return gate
        if conflict or not any(m["rerank_score"] > 0 for m in matches if m["source_label"] in chosen):
            prompt = (REPO / "prompts/applicability_v1.txt").read_text(encoding="utf-8")
            result["prompt_versions"].append("applicability_v1")
            schema = {"type": "object", "properties": {
                "request": {"type": "string"}, "source_situation": {"type": "string"},
                "match": {"type": "string", "enum": ["different", "unclear", "same"]}},
                "required": ["request", "source_situation", "match"], "additionalProperties": False}
            pair = {"question": question, "evidence": [allowed[key]["text"] for key in ids]}
            decision = parse_object(call(prompt, pair, schema), schema["required"])["match"]
            if decision != "same":
                result["company_context"] = True
                if decision == "unclear":
                    gate["coverage"] = "unclear"
                return gate
        gate.update(coverage="partial" if conflict else coverage, evidence_ids=ids)
        candidates = [u for u in allowed.values() if u["id"] in direct or u["id"] in ids]
        review_parts(call, question, gate, candidates, matches, result, leaders_only=False)
    return gate


def complete_evidence(call, ranker, question, gate, units, labels, result, checks=None, matches=()):
    """Look for unanswered parts even inside a source already cited."""
    from cedo.generation import ModelServiceError

    selected = set(gate["evidence_ids"])
    if not selected or len(selected) >= 10:
        return
    current = [u for u in units if u["id"] in selected]
    cited = {u["source_label"] for u in current}
    # Keep table joins under the existing shared-field and ID checks.
    pool = [dict(u) for u in units if u["id"] not in selected and not u.get("record")]
    if not pool and gate["coverage"] == "full":
        return
    ranked = ranker.rank(question, pool) if pool else []
    prompt = (REPO / "prompts/coverage_v2.txt").read_text(encoding="utf-8")
    options = {}
    payload = {"question": question, "selected": [u["text"] for u in current],
               "additional": options}
    for unit in ranked:
        label = unit["source_label"]
        if label not in cited and label not in result["evidence_scores"]:
            continue
        options[unit["id"]] = [labels[label], unit["text"]]
        if len((prompt + json.dumps(payload, ensure_ascii=False)).encode()) > 6500:
            del options[unit["id"]]
        if len(options) == 6:
            break
    if not options and gate["coverage"] == "full":
        return
    limit = min(10 - len(selected), len(options))
    fields = {"gap": {"type": "string"}}
    if options:
        fields["additional_ids"] = {"type": "array", "maxItems": limit,
                                    "items": {"type": "string", "enum": list(options)}}
    fields["complete"] = {"type": "boolean"}
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    result["prompt_versions"].append("coverage_v2")
    try:
        decision = parse_object(call(prompt, payload, schema), fields)
        extra = checked_ids(decision.get("additional_ids", []), options, limit)
        gap = decision["gap"]
        if not isinstance(gap, str) or not isinstance(decision["complete"], bool):
            raise OutputValidationError("Invalid coverage review.")
    except (ModelServiceError, OutputValidationError):
        result["coverage_review"] = "unavailable"
        return
    gap = gap.strip().strip("?.")
    located = bool(gap and gap.casefold() in question.casefold())
    # A restatement of the entire question is not a specific omission.
    specific = located and gap.casefold() != question.strip().rstrip("?.").casefold()
    prior = list(extra)
    extra = []
    if specific and prior:
        # Score the missing part independently of the original compound question.
        # Require agreement with a source selected by the coverage review.
        by_id = {u["id"]: u for u in ranked if u["id"] in options}
        # Compare complete passages, so section headings and conditions
        # stay attached to otherwise ambiguous individual sentences.
        passages = [dict(m) for m in matches if m["source_label"] in result["evidence_scores"]]
        if not passages:
            passages = [dict(source_label=u["source_label"], text=u["text"]) for u in ranked]
        leaders = ranker.rank(gap, passages)
        strongest = leaders[0]["source_label"]
        for label in dict.fromkeys(by_id[k]["source_label"] for k in prior):
            passage = next((m for m in leaders if m["source_label"] == label), None)
            if passage is None:
                continue
            group = [u for u in units if u["source_label"] == label]
            supported = [k for k in prior if by_id[k]["source_label"] == label]
            if label not in cited and label != strongest and passage["rerank_score"] <= 0:
                continue
            if checks is not None:
                margin, span = checks.span(gap, passage["text"])
                span = " ".join(span.split())
                aligned = [u["id"] for u in group if span and span in " ".join(u["text"].split())]
                if margin > 0 and len(aligned) == 1:
                    # Keep only offsets traceable to an eligible sentence.
                    supported = [k for k in aligned if k not in selected]
                elif label not in cited and margin <= 0 and passage["rerank_score"] <= 0:
                    continue
            extra.extend(supported)
        extra = extra[:limit]
        gate["evidence_ids"].extend(extra)
        result["additional_evidence_ids"] = extra
    if decision["complete"] and (not gap or extra):
        gate["coverage"] = "full"
    elif specific and not extra:
        gate["coverage"] = "partial"
        # The proposed gap is a search hint, not a verified absence.
        result["unresolved_review"] = True
    result["coverage_review"] = "checked"
