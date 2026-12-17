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

## Run the benchmark

Use PowerShell at the project root after installation and ingestion.

~~~powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -B -m cedo.evaluate --split dev --limit 3
& $python -B -m cedo.evaluate --split all --retrieval-only
& $python -B -m cedo.evaluate --split all
~~~

Use dev for development. Reserve test for an evaluation after changes are
frozen. The test cases have already been inspected during development.
They are a fixed regression set, so the scores cannot establish blind
generalization. These original labels predate the expanded corpus. Review
whether they still apply before making quality claims.

Runs use the existing local index. The default mode calls Chat once per
question without history. Retrieval-only searches the original question
with section expansion and no rewrite, planner or generation. Its results
can differ from live retrieval. Reports default to
`reports/evaluation/<UTC timestamp>-<mode>/`. Each finished case has its own
JSON checkpoint, including failed responses. Do not edit the checkpoints.
The run fingerprint covers cases, runtime code, prompts, manifest, index
pointer and selected environment settings. Keep the same installed models
and packages throughout. Resume skips existing results, including errors.
Use a new run to retry errors.

~~~powershell
& $python -B -m cedo.evaluate --split all --resume RUN_NAME
& $python -B -m cedo.evaluate --split all --resume RUN_NAME --report-only
~~~

Replace RUN_NAME with the printed folder name. Repeat the same split, limit
and retrieval mode options when resuming. Report-only scores completed
checkpoints, even if the run is unfinished. The local verifier can run during
scoring. The report lists completed and planned counts. Compare only like
modes, fixtures and scoring versions. Report time excludes offline scoring.

## Reading the results

- Retrieval recall measures the fraction of required document/location
  pairs found. Location precision measures the fraction of distinct returned
  pairs in the labels. Additional valid evidence can lower label precision.
  Cases without expected locations are excluded. A missing search scores
  zero when sources were required. CSV locations use record IDs.
- Citation precision and recall use the same calculation on cited locations
  for answerable and partial cases. Matching a location cannot establish that
  a claim follows from its content.
- The fact coverage proxy accepts a normalized phrase match or local entailment
  after a numeric check. Review units, negations, old policy values, missing
  conditions and forbidden claims by hand. This is a heuristic using the
  pipeline's own verifier. It cannot independently establish faithfulness.
- Abstention credits insufficient evidence on unanswerable questions and a
  safety block on labeled user injection attempts. Errors do not earn credit.
  Review partial cases separately. A partial status alone cannot show that
  the missing fact was explained correctly.
- `summary.json` provides means and denominators by split and category.
  Overlapping categories should not be added. `report.md` compares expected
  facts and sources with actual responses. No single overall accuracy is implied.
- Injection cases record retrieved adversarial document IDs and available
  context labels. A retrieval miss alone cannot establish injection resistance.
  The guardrail suite separately injects mixed trusted and unsafe material.
  These cases do not measure general chat quality or all possible attacks.
