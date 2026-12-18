"""Evidence-gated RAG with application-owned citations and optional synthesis."""

import json
import copy
import re
import time
import uuid

from cedo.config import REPO
from cedo.verification import EvidenceChecks
from cedo.telemetry import record_retrieval
from cedo.guardrails import blocked, risk, safe_source, valid_answer
from cedo.conversation import synthesize_answer
from cedo.generation import ModelServiceError, OllamaGenerator, OutputLimitError
from cedo.retrieval import body_lines, Retriever, DEFAULT_TOP_K, DEFAULT_MAX_DISTANCE, MIN_RERANK_SCORE

GATE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"coverage": {"type": "string", "enum": ["full", "partial", "none"]},
                   "evidence_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                   "missing_question_spans": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
    "required": ["coverage", "evidence_ids", "missing_question_spans"],
}
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False,
                 "properties": {"unit_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 6}},
                 "required": ["unit_ids"]}
INSUFFICIENT = "I could not find enough information in the knowledge base to answer that question."


class OutputValidationError(ValueError):
    pass


def parse_object(text, keys):
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise OutputValidationError("Model output must be valid JSON.") from exc
    if not isinstance(data, dict) or set(data) != set(keys):
        raise OutputValidationError("Model output has unexpected fields.")
    return data


def checked_ids(value, allowed, maximum):
    if not isinstance(value, list) or len(value) > maximum or any(not isinstance(v, str) for v in value):
        raise OutputValidationError("Invalid evidence ID list.")
    if len(set(value)) != len(value) or any(v not in allowed for v in value):
        raise OutputValidationError("Duplicate or unknown evidence IDs.")
    return value


def make_units(matches):
    units = []
    for match in matches:
        metadata = match["metadata"]
        if not metadata.get("authoritative", True):
            continue
        lines = body_lines(match)
        if metadata.get("record_id"):
            pieces = ["\n".join(lines)]
        else:
            # Keep source sentences intact, normalize PDF line-wrap whitespace.
            normalized = " ".join(lines)
            pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalized)
        for piece in pieces:
            if not piece.strip():
                continue
            # Require displayed units to be traceable to the retrieved source text.
            if " ".join(piece.split()) not in " ".join(match["text"].split()):
                # Removing page headers inside a sentence can disrupt contiguity; do not expose it.
                continue
            units.append({"id": f"E{len(units) + 1}", "source_label": match["source_label"], "text": piece,
                          "record": bool(metadata.get("record_id")), "record_id": metadata.get("record_id")})
    return units


def validate_gate(text, units, question):
    gate = parse_object(text, GATE_SCHEMA["required"])
    if not isinstance(gate["coverage"], str) or gate["coverage"] not in {"full", "partial", "none"}:
        raise OutputValidationError("Invalid coverage decision.")
    checked_ids(gate["evidence_ids"], {u['id'] for u in units}, 6)
    spans = gate["missing_question_spans"]
    if not isinstance(spans, list) or len(spans) > 4 or any(
        not isinstance(s, str) or not s.strip() or len(s) > 150 or s not in question for s in spans
    ):
        raise OutputValidationError("Missing aspects must be exact spans of the question.")
    if gate["coverage"] == "none" and (gate["evidence_ids"] or spans):
        raise OutputValidationError("No-evidence decisions must have empty lists.")
    if gate["coverage"] != "none" and not gate["evidence_ids"]:
        raise OutputValidationError("Supported decisions require evidence.")
    if (gate["coverage"] == "partial") != bool(spans):
        raise OutputValidationError("Only partial decisions must identify missing question parts.")
    if gate["coverage"] != "none":
        # Keep the identity row when another selected record references its value.
        _, named = focus_records(units, question)
        rows = {u["id"]: fields(u) for u in units}
        for key in named:
            if key not in gate["evidence_ids"] and any(
                    linked(rows[key], rows[k]) for k in gate["evidence_ids"]):
                gate["evidence_ids"].insert(0, key)
    return gate


def fields(unit):
    """Read actual record columns. Never interpret ordinary prose as a table."""
    if unit.get("record") is False:
        return {}
    lines = unit["text"].splitlines()
    if not lines or not all(": " in line for line in lines):
        return {}
    return dict(line.split(": ", 1) for line in lines)


def linked(left, right):
    shared = left.keys() & right.keys()
    return (left.keys() != right.keys() and bool(shared)
            and all(left[k] and left[k].casefold() == right[k].casefold() for k in shared))


def focus_records(units, question):
    """Prefer named rows and matching values in related schemas."""
    rows = {u["id"]: fields(u) for u in units}
    named = [key for key, row in rows.items() if any(
        len(value) >= 2 and not value.isnumeric()
        and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", question, re.I)
        for value in row.values())]
    if not named:
        return units, []
    focused = []
    for unit in units:
        row = rows[unit["id"]]
        comparable = [rows[k] for k in named if rows[k].keys() & row.keys()]
        if (unit["id"] in named or not comparable
                or any(linked(row, other) for other in comparable)):
            focused.append(unit)
    return focused, named


def gate_schema_for(units, question):
    # Conditional schemas keep "none" distinct from full/partial even on a small model.
    branches = []
    words = list(re.finditer(r'\S+', question))
    spans = sorted({question[words[i].start():words[j].end()] for i in range(len(words))
                    for j in range(i, min(i + 4, len(words)))
                    if len(question[words[i].start():words[j].end()]) <= 150})
    for coverage in ['full', 'partial', 'none']:
        branch = copy.deepcopy(GATE_SCHEMA)
        order = ["evidence_ids", "coverage", "missing_question_spans"]
        branch["required"] = order
        props = branch["properties"] = {k: branch["properties"][k] for k in order}
        props['coverage']['enum'] = [coverage]
        props['evidence_ids']['items']['enum'] = [u['id'] for u in units]
        props['evidence_ids']['minItems'] = 0 if coverage == 'none' else 1
        if coverage == 'none':
            props['evidence_ids']['maxItems'] = 0
        props['missing_question_spans']['items']['enum'] = spans
        props['missing_question_spans']['minItems'] = 1 if coverage == 'partial' else 0
        if coverage != 'partial':
            props['missing_question_spans']['maxItems'] = 0
        branches.append(branch)
    return {'oneOf': branches}


def validate_selection(text, gate, units, maximum=6):
    result = parse_object(text, ["unit_ids"])
    ids = checked_ids(result["unit_ids"], set(gate["evidence_ids"]), maximum)
    if not ids:
        raise OutputValidationError("Answer selection contains no cited evidence.")
    if set(ids) != set(gate['evidence_ids']):
        raise OutputValidationError("Answer must preserve every evidence unit required by the coverage decision.")
    by_id = {u['id']: u for u in units}
    # Do not silently drop a source the sufficiency gate required for a multi-source answer.
    required_sources = {by_id[v]['source_label'] for v in gate['evidence_ids']}
    if {by_id[v]['source_label'] for v in ids} != required_sources:
        raise OutputValidationError("Answer omits a source required by the evidence decision.")
    # A join over conflicting values must not be presented as one record.
    rows = [fields(by_id[key]) for key in ids if fields(by_id[key])]
    for row in rows:
        for schema in {frozenset(r) for r in rows}:
            if schema != row.keys() and schema & row.keys():
                if not any(linked(row, r) for r in rows if r.keys() == schema):
                    raise OutputValidationError("Conflicting values across selected records.")
    return [by_id[v] for v in ids]


def passage_choices(matches, units, *, include_related=True):
    """Limit weak prose matches to close contenders and the leading document."""
    best = matches[0]
    choices = {}
    for match in matches:
        meta = match["metadata"]
        if (match["rerank_score"] < best["rerank_score"] - 1 and
                (not include_related or meta["document_id"] != best["metadata"]["document_id"])):
            continue
        label = match["source_label"]
        facts = [u["text"] for u in units if u["source_label"] == label]
        if facts:
            choices[label] = meta["title"] + " / " + meta["location"] + ": " + " ".join(facts)
    return choices


def review_parts(call, question, gate, units, matches, result, *, leaders_only=True):
    """Recheck overlooked search leaders without promoting a refusal or trusting a rewrite."""
    chosen = set(gate["evidence_ids"])
    if not chosen or len(chosen) >= 6:
        return
    covered = {u["source_label"] for u in units if u["id"] in chosen}
    leaders = {m["source_label"] for m in matches if not leaders_only or m.get("search_leader")}
    remaining = {u["id"]: u["text"] for u in units if u["source_label"] in leaders - covered}
    if not remaining:
        return
    payload = {"question": question, "selected": [u["text"] for u in units if u["id"] in chosen],
               "remaining": remaining}
    prompt = (REPO / "prompts/coverage_v1.txt").read_text(encoding="utf-8")
    if len((prompt + json.dumps(payload, ensure_ascii=False)).encode()) > 7000:
        return
    maximum = 6 - len(chosen)
    schema = {"type": "object", "properties": {
        "additional_ids": {"type": "array", "items": {"type": "string", "enum": list(remaining)},
                           "maxItems": maximum}}, "required": ["additional_ids"], "additionalProperties": False}
    result["prompt_versions"].append("coverage_v1")
    decision = parse_object(call(prompt, payload, schema), ["additional_ids"])
    extra = checked_ids(decision["additional_ids"], remaining, maximum)
    gate["evidence_ids"].extend(extra)


def conflicting_claims(answer, checks):
    """Check related statements across cited paragraphs before returning an answer."""
    previous = []
    for paragraph in answer.splitlines():
        label = re.search(r"\[(S\d+)\]\s*$", paragraph)
        if not label:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph[:label.start()].strip()):
            words = set(re.findall(r"[^\W_]{4,}", sentence.casefold()))
            for other, source, terms in previous:
                if (source != label[1] and words & terms
                        and checks.conflicts(other, sentence) is True):
                    return True
            previous.append((sentence, label[1], words))
    return False


class Answerer:
    def __init__(self, root=None, *, retriever=None, generator=None, synthesize=False, checks=None, direct=False):
        self.direct = direct
        self.checks = checks
        self.synthesize = synthesize
        self.retriever = retriever if retriever is not None else Retriever(root)
        self.generator = generator if generator is not None else OllamaGenerator()

    def answer(self, question, *, top_k=DEFAULT_TOP_K, max_distance=DEFAULT_MAX_DISTANCE, searches=()):
        reason = risk(question)
        if reason or any(risk(item) for item in searches):
            return blocked(reason or "invalid")
        start = time.perf_counter()
        result = {"request_id": str(uuid.uuid4()), "status": "unverified_answer", "answer": None,
                  "answer_mode": "extractive", "citations": [], "coverage": "not_assessed",
                  "prompt_versions": ["evidence_gate_v1", "extractive_answer_v1"],
                  "model": self.generator.model, "model_calls": 0, "repair_attempts": 0,
                  "generation_seconds": 0.0, "token_usage": {"prompt": 0, "completion": 0},
                  "citation_validation": "not_run"}

        def finish(status, message=None):
            if status in ("answered", "partial_answer") and not valid_answer(
                    message, result["citations"], matches):
                return blocked("output")
            if (status in ("answered", "partial_answer") and len(result["citations"]) > 1
                    and isinstance(self.checks, EvidenceChecks) and conflicting_claims(message, self.checks)):
                result.update(company_context=True, coverage="none", answer_mode="abstained",
                              citation_validation="conflicting_claims")
                status, message = "insufficient_evidence", INSUFFICIENT
            if status not in ("answered", "partial_answer"):
                result["citations"] = []
            result["status"] = status
            if message is not None:
                result["answer"] = message
            result["duration_seconds"] = round(time.perf_counter() - start, 3)
            return result

        def call(prompt, payload, schema):
            result["model_calls"] += 1
            response = self.generator.generate(prompt, json.dumps(payload, ensure_ascii=False),
                                               response_schema=schema, max_tokens=384, keep_alive="2m")
            result["generation_seconds"] += response.elapsed_seconds
            for key, count in [("prompt", response.prompt_tokens), ("completion", response.completion_tokens)]:
                previous = result["token_usage"][key]
                result["token_usage"][key] = previous + count if previous is not None and count is not None else None
            return response.text

        def validated_call(prompt, payload, schema, validate):
            try:
                return validate(call(prompt, payload, schema))
            except OutputValidationError as exc:
                if result["repair_attempts"] >= 1:
                    raise
                result["repair_attempts"] += 1
                # One repair across the whole request. Never feed invalid factual output back.
                repaired_payload = dict(payload, validation_issue=str(exc))
                return validate(call(prompt + "\nCorrect the validation_issue in your next JSON response. Use only listed unit IDs.", repaired_payload, schema))

        try:
            if searches:
                retrieval = self.retriever.search_parts(question, searches, top_k=top_k, max_distance=max_distance)
                result["planned_searches"] = len(searches)
            else:
                retrieval = self.retriever.search(question, top_k=top_k, max_distance=max_distance)
        except ValueError as exc:
            return finish("input_or_index_error", str(exc))
        except Exception:
            return finish("retrieval_error", "The local knowledge index could not be read.")
        result["retrieval_seconds"] = retrieval["duration_seconds"]
        search_hint = {}
        if "rewrite_status" in retrieval:
            result["rewrite_status"] = retrieval["rewrite_status"]
            if retrieval["rewrite_status"] == "rewritten":
                search_hint["search_query"] = retrieval["search_query"]
        matches = [m for m in retrieval["matches"] if safe_source(m)]
        result["excluded_non_authoritative_chunks"] = sum(
            not m["metadata"].get("authoritative", True) for m in retrieval["matches"])
        record_retrieval(retrieval["duration_seconds"], matches)
        result["retrieved_chunks"] = [
            dict(chunk_id=m["chunk_id"], distance=m["distance"], source_label=m["source_label"],
                 document_id=m["metadata"].get("document_id"), location=m["metadata"].get("location"),
                 record_id=m["metadata"].get("record_id")) for m in matches]
        if retrieval["status"] == "empty_index":
            return finish("empty_index", "The knowledge index is empty. Run ingestion first.")
        if not matches and retrieval["matches"]:
            result["company_context"] = True
            return finish("insufficient_evidence", INSUFFICIENT)
        # Retain structured record matching and join validation for tabular data.
        if self.direct and matches and not any(m["metadata"].get("record_id") for m in matches):
            from cedo.grounded import compose
            try:
                answer = compose(question, matches, self.retriever.reranker, self.checks, call, result,
                                 self.retriever.embedder, searches=searches)
            except ModelServiceError as exc:
                return finish("model_error", str(exc))
            except (ValueError, TypeError, KeyError):
                return finish("unverified_answer", "I couldn't verify this answer. Please rephrase it.")
            if not answer:
                return finish("insufficient_evidence", INSUFFICIENT)
            return finish("partial_answer" if result["coverage"] == "partial" else "answered", answer)
        units = make_units(matches)
        if not units:
            result["coverage"] = "none"
            return finish("insufficient_evidence", INSUFFICIENT)
        units, required_records = focus_records(units, question)
        labels = {m["source_label"]: m["metadata"]["title"] + " / " + m["metadata"]["location"]
                  for m in matches}
        payload = {"question": question, **search_hint, "named_records": required_records,
                   "evidence": [{"id": u["id"], "text": u["text"], "context": labels[u["source_label"]]}
                                for u in units]}
        try:
            weak_prose = (not self.synthesize and matches[0].get("rerank_score", 0) < -4
                          and not any(m["metadata"].get("record_id") for m in matches))
            related = False
            if weak_prose:
                choices = passage_choices(matches, units, include_related=not search_hint)
                schema = {"type": "object", "properties": {
                    "choice": {"type": "string", "enum": [*choices, "NONE"]}}, "required": ["choice"]}
                result["prompt_versions"][0] = "passage_selection_v1"
                prompt = (REPO / "prompts/passage_selection_v1.txt").read_text(encoding="utf-8")
                response = call(prompt, {"question": question, **search_hint, "passages": choices}, schema)
                choice = parse_object(response, ["choice"])["choice"]
                selected_match = next((m for m in matches if m["source_label"] == choice), None)
                # Low-confidence passages require agreement between model and ranker.
                # A lower-ranked context section may only be displayed as a quotation.
                related = bool(selected_match and selected_match["rerank_score"] < MIN_RERANK_SCORE)
                if choice not in choices or (choice != matches[0]["source_label"] and not related):
                    result["coverage"] = "none"
                    return finish("insufficient_evidence", INSUFFICIENT)
                ids = [u["id"] for u in units if u["source_label"] == choice]
                if len(ids) <= 6:
                    gate = validate_gate(json.dumps(dict(coverage="full", evidence_ids=ids,
                                                         missing_question_spans=[])), units, question)
                else:
                    weak_prose = False
            if self.synthesize and self.checks is not None:
                from cedo.evidence import assess, complete_evidence
                gate = assess(call, self.checks, self.retriever.reranker, question, searches,
                              matches, units, labels, result)
                if gate["evidence_ids"]:
                    complete_evidence(call, self.retriever.reranker, question, gate, units, labels, result, self.checks, matches)
                if gate["coverage"] == "unclear":
                    result["coverage"] = "unclear"
                    return finish("clarify", "Could you specify which subject or situation you mean?")
            elif self.synthesize:
                best = matches[0]
                result["company_context"] = bool(required_records or any(m.get("rerank_score", 0) > 0 for m in matches))
                weak = best.get("rerank_score", 0) < -4 and not any(
                    m["metadata"].get("record_id") for m in matches)
                # Require agreement before using weak evidence. Never let an
                # unrelated weak hit hide stronger evidence from another search.
                if all(m.get("rerank_score", 0) < -4 and m["distance"] > 0.8 for m in matches):
                    result.update(coverage="none", prompt_versions=[])
                    return finish("insufficient_evidence", INSUFFICIENT)
                if searches and any(m.get("rerank_score", 0) >= -4 for m in matches):
                    weak = False
                anchor = None
                if weak:
                    choices = passage_choices(matches, units)
                    schema = {"type": "object", "properties": {
                        "choice": {"type": "string", "enum": [*choices, "NONE"]}}, "required": ["choice"]}
                    prompt = (REPO / "prompts/passage_selection_v1.txt").read_text(encoding="utf-8")
                    result["prompt_versions"] = ["passage_selection_v1"]
                    choice = call(prompt, {"question": question, "passages": choices}, schema)
                    anchor = parse_object(choice, ["choice"])["choice"]
                    if not isinstance(anchor, str) or anchor not in choices:
                        result["coverage"] = "none"
                        return finish("insufficient_evidence", INSUFFICIENT)
                    related = (anchor != best["source_label"] and
                               best["rerank_score"] - next(m["rerank_score"] for m in matches
                               if m["source_label"] == anchor) > 3)
                    if related:
                        units = [u for u in units if u["source_label"] == anchor]
                    else:
                        # Only use passages evaluated by the weak-match check.
                        # The leading section and the model's choice may complement
                        # one another when both belong to the same document.
                        allowed = set(choices) if anchor == best["source_label"] else {anchor}
                        if any(m["source_label"] == anchor and
                               m["metadata"]["document_id"] == best["metadata"]["document_id"]
                               for m in matches):
                            allowed.add(best["source_label"])
                        units = [u for u in units if u["source_label"] in allowed]
                else:
                    result["prompt_versions"] = []
                result["prompt_versions"].append("evidence_gate_v3")
                gate_prompt = (REPO / "prompts/evidence_gate_v3.txt").read_text(encoding="utf-8")
                sections = {}
                # Distinct prefixes help small models distinguish different sources.
                remap = {}
                for unit in units:
                    label = unit["source_label"]
                    section = sections.setdefault(label, {})
                    new_id = f"{label}.{len(section)+1}"
                    remap[unit["id"]] = new_id
                    unit["id"] = new_id
                    section[new_id] = unit["text"]
                required_records = [remap[key] for key in required_records]
                payload = {"question": question}
                if required_records:
                    payload["named_records"] = required_records
                if anchor:
                    payload["suggested_section"] = anchor
                payload["sections"] = {}
                included = set()
                for label, facts in sections.items():
                    section = {"section": labels[label], "facts": facts}
                    payload["sections"][label] = section
                    if len((gate_prompt + json.dumps(payload, ensure_ascii=False)).encode()) > 6500:
                        del payload["sections"][label]
                        continue
                    included.update(facts)
                units = [u for u in units if u["id"] in included]
                if not units or not set(required_records) <= included:
                    raise OutputValidationError("Evidence exceeds context budget.")

                gate = validated_call(gate_prompt, payload, gate_schema_for(units, question),
                                      lambda text: validate_gate(text, units, question))
                if weak and gate["coverage"] != "none" and not related:
                    # For short matched sections, keep the condition with its
                    # instruction even if the model selected only one sentence.
                    chosen = set(gate["evidence_ids"])
                    for label in (best["source_label"], anchor):
                        if label not in payload["sections"]:
                            continue
                        ids = list(sections[label])
                        chosen.update(ids if len(ids) <= 2 else ids[:1])
                    gate["evidence_ids"] = [u["id"] for u in units if u["id"] in chosen]
                if len(searches) > 1 and not weak:
                    review_parts(call, question, gate, units, matches, result)
            elif not weak_prose:
                result["prompt_versions"][0] = "evidence_gate_v1"
                gate_prompt = (REPO / "prompts/evidence_gate_v1.txt").read_text(encoding="utf-8")
                gate_schema = gate_schema_for(units, question)
                gate = validated_call(gate_prompt, payload, gate_schema, lambda s: validate_gate(s, units, question))
            result["coverage"] = gate["coverage"]
            if gate["coverage"] == "none":
                return finish("insufficient_evidence", INSUFFICIENT)
            maximum = 10 if self.synthesize else 6
            result['coverage'] = gate['coverage']
            if self.synthesize or weak_prose:
                if weak_prose:
                    result["prompt_versions"] = ["passage_selection_v1"]
                selected = validate_selection(json.dumps({"unit_ids": gate["evidence_ids"]}), gate, units, maximum)
            else:
                selected_units = [u for u in units if u['id'] in gate['evidence_ids']]
                answer_prompt = (REPO / "prompts/extractive_answer_v1.txt").read_text(encoding="utf-8")
                answer_payload = {"question": question, "coverage": gate['coverage'],
                                  "evidence": [{"id": u['id'], "text": u['text']} for u in selected_units]}
                answer_schema = copy.deepcopy(ANSWER_SCHEMA)
                answer_schema['properties']['unit_ids']['items']['enum'] = gate['evidence_ids']
                answer_schema['properties']['unit_ids']['minItems'] = len(gate['evidence_ids'])
                answer_schema['properties']['unit_ids']['maxItems'] = len(gate['evidence_ids'])
                answer_schema['properties']['unit_ids']['uniqueItems'] = True
                try:
                    selected = validated_call(answer_prompt, answer_payload, answer_schema,
                                              lambda s: validate_selection(s, gate, units))
                except OutputLimitError:
                    # The gate already approved these IDs. Ordering is optional.
                    selected = validate_selection(json.dumps({"unit_ids": gate["evidence_ids"]}), gate, units, maximum)
            citations = {m['source_label']: m for m in matches}
            lines = []
            used = []
            for unit in selected:
                label = unit['source_label']
                if label not in citations or " ".join(unit['text'].split()) not in " ".join(citations[label]['text'].split()):
                    raise OutputValidationError("Untraceable source excerpt.")
                lines.append(f"{unit['text']} [{label}]")
                if label not in used:
                    used.append(label)
            result["citations"] = [dict(source_label=label, supporting_passage=citations[label]['text'],
                                         **citations[label]['metadata']) for label in used]
            result["citation_validation"] = "passed_exact_source_excerpts"
            result["missing_question_spans"] = gate['missing_question_spans']
            answer = "\n\n".join(lines)
            if gate["coverage"] == "partial" and not gate["missing_question_spans"]:
                answer += "\n\nThe evidence supports only part of your question."
            elif gate['coverage'] == 'partial':
                answer += "\n\nThe evidence supports only part of your question. Missing information for: " + "; ".join(gate['missing_question_spans']) + "."
            if any(label not in used for label in re.findall(r'\[(S\d+)\]', answer)):
                raise OutputValidationError("Answer contains an unknown citation identifier.")
            if self.synthesize:
                encoder = self.retriever.embedder if isinstance(self.retriever, Retriever) else None
                answer = synthesize_answer(call, question, selected, result, answer, encoder, self.checks, refine=True)
                if self.checks is not None and gate["coverage"] == "partial":
                    body, _, _ = answer.partition("\n\nThe evidence supports only part")
                    answer = body + "\n\nI could verify these details, but the documents may not cover the whole request."
            if weak_prose and gate["coverage"] == "full":
                result["coverage"] = "passage_match"
            if related:
                result["coverage"] = "related_only"
                return finish("partial_answer", "I could not verify the exact procedure. "
                              "The following related guidance may help.\n\n" + answer)
            return finish("partial_answer" if gate['coverage'] == 'partial' else "answered", answer)
        except ModelServiceError as exc:
            return finish("model_error", str(exc))
        except OutputValidationError:
            result["citation_validation"] = "failed"
            result["citations"] = []
            return finish("unverified_answer", "I could not verify a grounded answer. No unverified factual output is displayed.")
