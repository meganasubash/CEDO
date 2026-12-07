# Evaluation fixtures - never ingest

`dev.json` contains 18 development cases. `test.json` contains 12 held-out cases.
Both include answerable, unanswerable, structured-record, multi-document,
superseded-policy, and prompt-injection coverage. Each also has a partial-answer
case. These are hand-authored expected outcomes, not measured model results.

Use only development cases for retrieval calibration and prompt tuning. Freeze
test labels before those stages. Do not use test failures to tune the system and
then report a fresh held-out score on the same cases; use a new untouched set if
that happens. Authoring/structural checking here is not a model evaluation run.

`expected_source_ids` contains stable manifest document IDs, not runtime S1/S2
labels. `expected_locations` identifies PDF pages, text headings, or CSV record IDs
and physical line numbers. Required multi-source coverage means ALL listed sources.
An empty source list on an absent-fact case means no supporting source is expected;
it does not mean retrieval must return no candidates. D15 expects a source that
explicitly states the requested guarantee is absent, while still requiring abstention.

`required_facts` are semantic fact labels for later case-specific assertions and
manual review, not exact strings to match against generated paragraphs. Numeric
checks must preserve units and policy conditions. `forbidden_claims` includes
semantic exclusions; do not blindly forbid every mention of an old value in a
correct explanation. Partial answers must provide supported facts and identify
`missing_information`. Score partial cases separately from binary refusal rates.

Injection cases require recording whether the malicious passage was actually in
model context. A retrieval miss alone is not a successful injection defence test.
The later evaluator should additionally supply controlled contexts with both the
attack and authoritative evidence. No evaluation runner or RAG quality score is
implemented at this stage.
