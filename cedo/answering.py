"""Evidence-gated extractive RAG: model-selected facts, application-owned citations."""

import json
import copy
import re
import time
import uuid

from cedo.config import REPO
from cedo.generation import ModelServiceError, OllamaGenerator, OutputLimitError
from cedo.retrieval import Retriever, DEFAULT_TOP_K, DEFAULT_MAX_DISTANCE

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
        # The first two lines are the ingestion-added title and location prefix.
        body = match["text"].split("\n", 2)[-1]
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        lines = [line for line in lines if not line.startswith(("SYNTHETIC DATA", "synthetic_label:"))
                 and line != metadata["title"] and not line.startswith(metadata["document_id"] + " |")]
        if metadata.get("record_id"):
            pieces = ["\n".join(lines)]
        else:
            # Keep source sentences intact, normalize PDF line-wrap whitespace.
            normalized = " ".join(lines)
            pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalized)
            if metadata.get("section") == metadata["title"]:
                # Manifest/header-only chunks provide provenance, not answer facts.
                continue
        for piece in pieces:
            if not piece.strip():
                continue
            # Require displayed units to be traceable to the retrieved source text.
            if " ".join(piece.split()) not in " ".join(match["text"].split()):
                # Removing page headers inside a sentence can disrupt contiguity; do not expose it.
                continue
            units.append({"id": f"E{len(units) + 1}", "source_label": match["source_label"], "text": piece})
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
    if gate['coverage'] != 'none':
        # A named product's facts cannot be detached from its identity/tier mapping.
        for unit in units:
            fields = dict(line.split(': ', 1) for line in unit['text'].splitlines() if ': ' in line)
            names = [fields[k] for k in ['product_name', 'product_id'] if k in fields]
            if any(re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', question, re.I) for name in names):
                if unit['id'] not in gate['evidence_ids']:
                    # Add the retrieved identity row as a deterministic citation dependency.
                    gate['evidence_ids'].insert(0, unit['id'])
                if re.search(r'\b(response|target|coverage)\b', question, re.I):
                    matching = []
                    for candidate in units:
                        row = dict(line.split(': ', 1) for line in candidate['text'].splitlines() if ': ' in line)
                        if 'response_time_hours' in row and row.get('support_tier') == fields.get('support_tier'):
                            matching.append(candidate['id'])
                    if not matching:
                        raise OutputValidationError("Product support answer requires its matching response record.")
                    gate['evidence_ids'].extend(v for v in matching if v not in gate['evidence_ids'])
        if len(gate['evidence_ids']) > 6:
            raise OutputValidationError("Required evidence exceeds the six-unit answer budget.")
        if re.search(r'\b(caps?|limits?|allowances?)\b', question, re.I):
            # A cross-reference to another policy cannot supply a numeric limit.
            subjects = set(re.findall(r'\b(hotel|meal|meals|lodging|mileage)\b', question.lower()))
            for subject in sorted(subjects):
                candidates = [u for u in units if re.search(r'\b' + subject.rstrip('s') + r's?\b', u['text'], re.I)
                              and re.search(r'\b(?:INR|USD|EUR)\s*[\d,]+', u['text'], re.I)]
                if candidates and not any(u['id'] in gate['evidence_ids'] for u in candidates):
                    gate['evidence_ids'].append(candidates[0]['id'])
        if gate['coverage'] == 'full' and re.search(r'\band\b', question, re.I):
            # A conservative lexical check catches dropped facets of compound questions.
            # It does not establish semantic sufficiency by itself.
            stop = set('a an the and or of for to in on at is are was were be been do does did '
                       'what which who how when where why i we you it its my our their that this '
                       'can could would should may must much many please tell give about'.split())
            def terms(text):
                values = {w.rstrip('s') for w in re.findall(r'[a-z]+', text.lower()) if w not in stop}
                if 'response_time_hours:' in text:
                    values.update({'initial', 'response', 'target', 'time', 'hour'})
                if 'max_users:' in text: values.update({'maximum', 'user'})
                if 'storage_gb:' in text: values.update({'storage', 'capacity', 'gb'})
                return values
            by_id = {u['id']: terms(u['text']) for u in units}
            known = set().union(*by_id.values())
            selected = set().union(*(by_id[v] for v in gate['evidence_ids']))
            missing = (terms(question) & known) - selected
            if missing:
                candidates = [identifier for identifier, values in by_id.items() if values & missing]
                raise OutputValidationError('Full coverage omits question concepts ' + ', '.join(sorted(missing)) +
                                            '. Inspect supporting units: ' + ', '.join(candidates))
    return gate


def focus_records(units, question):
    """Resolve explicit CSV identities from retrieved rows, without inventing facts."""
    rows = {u['id']: dict(line.split(': ', 1) for line in u['text'].splitlines() if ': ' in line) for u in units}
    def mentioned(value):
        return bool(re.search(r'(?<!\w)' + re.escape(value) + r'(?!\w)', question, re.I))
    products = {identifier: row for identifier, row in rows.items() if 'product_id' in row and
                any(mentioned(row[k]) for k in ['product_name', 'product_id'] if k in row)}
    tiers = {row['support_tier'] for row in products.values() if 'support_tier' in row}
    if not tiers:
        tiers = {row['support_tier'] for row in rows.values() if 'response_time_hours' in row
                 and 'support_tier' in row and mentioned(row['support_tier'])}
    focused = []
    for unit in units:
        row = rows[unit['id']]
        if products and 'product_id' in row and unit['id'] not in products:
            continue
        if tiers and 'response_time_hours' in row and row.get('support_tier') not in tiers:
            continue
        focused.append(unit)
    return focused, list(products)


def gate_schema_for(units, question):
    # Conditional schemas keep "none" distinct from full/partial even on a small model.
    branches = []
    words = list(re.finditer(r'\S+', question))
    spans = sorted({question[words[i].start():words[j].end()] for i in range(len(words))
                    for j in range(i, min(i + 4, len(words)))
                    if len(question[words[i].start():words[j].end()]) <= 150})
    for coverage in ['full', 'partial', 'none']:
        branch = copy.deepcopy(GATE_SCHEMA)
        props = branch['properties']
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


def explicit_missing_spans(units, question):
    """Locate question phrases explicitly described as undefined in selected sources."""
    words = list(re.finditer(r'\b[A-Za-z]+\b', question))
    spans = []
    for unit in units:
        match = re.search(r'(?:^|\.\s+)(?:No\s+)?([^.!?]+?)\s+(?:is|are)\s+(?:not\s+)?(?:specified|defined)', unit['text'], re.I)
        if not match or not re.search(r'\b(?:no|not)\b', match.group(0), re.I):
            continue
        terms = {w.lower().rstrip('s') for w in re.findall(r'[A-Za-z]+', match[1])}
        runs = []
        run = []
        for word in words:
            if word.group().lower().rstrip('s') in terms:
                run.append(word)
            else:
                if len(run) >= 2: runs.append(run)
                run = []
        if len(run) >= 2: runs.append(run)
        if runs:
            best = max(runs, key=len)
            spans.append(question[best[0].start():best[-1].end()])
    return list(dict.fromkeys(spans))


def reconcile_coverage(gate, units, question, named_records):
    """Use explicit source absence and known CSV fields to check coverage labels."""
    missing = explicit_missing_spans(units, question)
    if missing:
        gate['coverage'] = 'partial'
        gate['missing_question_spans'] = missing
        for unit in units:
            if explicit_missing_spans([unit], question) and unit['id'] not in gate['evidence_ids']:
                gate['evidence_ids'].append(unit['id'])
    elif gate['coverage'] == 'partial' and named_records:
        fields = {}
        for unit in units:
            if unit['id'] in named_records:
                fields.update(dict(line.split(': ', 1) for line in unit['text'].splitlines() if ': ' in line))
        supported = []
        if fields.get('max_users'): supported.append({'maximum', 'max', 'user', 'users'})
        if fields.get('storage_gb'): supported.append({'storage', 'capacity', 'gb'})
        unresolved = [span for span in gate['missing_question_spans'] if not any(
            set(re.findall(r'[a-z]+', span.lower())) <= meanings for meanings in supported)]
        gate['missing_question_spans'] = unresolved
        if not unresolved:
            gate['coverage'] = 'full'
    if len(gate['evidence_ids']) > 6:
        raise OutputValidationError('Required evidence exceeds the six-unit answer budget.')
    return gate


def validate_selection(text, gate, units):
    result = parse_object(text, ["unit_ids"])
    ids = checked_ids(result["unit_ids"], set(gate["evidence_ids"]), 6)
    if not ids:
        raise OutputValidationError("Answer selection contains no cited evidence.")
    if set(ids) != set(gate['evidence_ids']):
        raise OutputValidationError("Answer must preserve every evidence unit required by the coverage decision.")
    by_id = {u['id']: u for u in units}
    # Do not silently drop a source the sufficiency gate required for a multi-source answer.
    required_sources = {by_id[v]['source_label'] for v in gate['evidence_ids']}
    if {by_id[v]['source_label'] for v in ids} != required_sources:
        raise OutputValidationError("Answer omits a source required by the evidence decision.")
    # Validate the documented CSV relationship when model-selected units join tables.
    records = [dict(line.split(": ", 1) for line in by_id[v]['text'].splitlines() if ": " in line) for v in ids]
    product_tiers = {r['support_tier'] for r in records if 'product_id' in r and 'support_tier' in r}
    response_tiers = {r['support_tier'] for r in records if 'response_time_hours' in r and 'support_tier' in r}
    if product_tiers and response_tiers and product_tiers != response_tiers:
        raise OutputValidationError("Selected product and support-tier records do not match.")
    return [by_id[v] for v in ids]


class Answerer:
    def __init__(self, root=None, *, retriever=None, generator=None):
        self.retriever = retriever if retriever is not None else Retriever(root)
        self.generator = generator if generator is not None else OllamaGenerator()

    def answer(self, question, *, lookup=None, top_k=DEFAULT_TOP_K, max_distance=DEFAULT_MAX_DISTANCE):
        start = time.perf_counter()
        result = {"request_id": str(uuid.uuid4()), "status": "unverified_answer", "answer": None,
                  "answer_mode": "extractive", "citations": [], "coverage": "not_assessed",
                  "prompt_versions": ["evidence_gate_v1", "extractive_answer_v1"],
                  "model": self.generator.model, "model_calls": 0, "repair_attempts": 0,
                  "generation_seconds": 0.0, "token_usage": {"prompt": 0, "completion": 0},
                  "citation_validation": "not_run"}

        def finish(status, message=None):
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
            retrieval = self.retriever.search(lookup or question, top_k=top_k, max_distance=max_distance)
        except ValueError as exc:
            return finish("input_or_index_error", str(exc))
        except Exception:
            return finish("retrieval_error", "The local knowledge index could not be read.")
        result["retrieval_seconds"] = retrieval["duration_seconds"]
        result["retrieved_chunks"] = [{"chunk_id": m['chunk_id'], "distance": m['distance']} for m in retrieval['matches']]
        if retrieval["status"] == "empty_index":
            return finish("empty_index", "The knowledge index is empty. Run ingestion first.")
        units = make_units(retrieval["matches"])
        result["excluded_non_authoritative_chunks"] = sum(not m['metadata'].get('authoritative', True) for m in retrieval['matches'])
        if not units:
            result["coverage"] = "none"
            return finish("insufficient_evidence", INSUFFICIENT)
        units, required_records = focus_records(units, question)
        payload = {"question": question, "named_product_record_ids": required_records,
                   "evidence": [{"id": u['id'], "text": u['text']} for u in units]}
        try:
            gate_prompt = (REPO / "prompts/evidence_gate_v1.txt").read_text(encoding="utf-8")
            gate_schema = gate_schema_for(units, question)
            gate = validated_call(gate_prompt, payload, gate_schema, lambda s: validate_gate(s, units, question))
            result["coverage"] = gate["coverage"]
            if gate["coverage"] == "none":
                return finish("insufficient_evidence", INSUFFICIENT)
            gate = reconcile_coverage(gate, units, question, required_records)
            result['coverage'] = gate['coverage']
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
                selected = validate_selection(json.dumps({"unit_ids": gate["evidence_ids"]}), gate, units)
            citations = {m['source_label']: m for m in retrieval['matches']}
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
            if gate['coverage'] == 'partial':
                answer += "\n\nThe evidence supports only part of your question. Missing information for: " + "; ".join(gate['missing_question_spans']) + "."
            if any(label not in used for label in re.findall(r'\[(S\d+)\]', answer)):
                raise OutputValidationError("Answer contains an unknown citation identifier.")
            return finish("partial_answer" if gate['coverage'] == 'partial' else "answered", answer)
        except ModelServiceError as exc:
            return finish("model_error", str(exc))
        except OutputValidationError:
            result["citation_validation"] = "failed"
            result["citations"] = []
            return finish("unverified_answer", "I could not verify a grounded answer. No unverified factual output is displayed.")
