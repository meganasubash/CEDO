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

## Sentence-level review

Run the five additional synthetic cases with the following command.

~~~powershell
& $python -B -m cedo.evaluate --split fresh
~~~

The fresh split is a fixed set, separate from the original 30 cases in
`--split all`. Its first run used new questions. Future runs are regression
checks. Only the question goes to chat. Labels stay offline. Use the same
split and `--resume RUN_NAME --report-only` to rescore saved answers after
changing the scorer. This replaces the two reports in the run directory.

- **Semantic fact coverage** averages the fraction of labeled facts matched
  per answerable or partial case. The local entailment model compares each
  fact with individual sentences, with literal and negation checks. A lone
  category label can match a whole record value. Coverage measures presence.
  Contradictory statements can coexist with a correct fact.
- **Claim support** averages the fraction of supported sentences per answered
  or partially answered case. Trailing source labels apply to preceding text
  on that line. A sentence needs a match in at least one cited passage.
  Unknown or ambiguous labels, uncited text and disputed claims receive no
  credit. A claim may match a source that does not apply to the question.
  Review citation precision and the source context alongside this metric.
- **Review flags** identify possible forbidden claims and contradictions.
  The latter require shared wording and contradiction predictions in both
  directions. Unrelated sentences, shorthand labels, explanations of former
  rules and table rows can confuse these checks. Review the actual text in
  report.md and the matching windows in summary.json. The local model also
  participates in generation checks, so this is not an independent audit.

The original fact coverage proxy remains available. Different scores on
the same answers reflect how the evaluators work. They do not show a change
in chatbot performance.

## Evidence selection checks

Run the additional four validation cases with
`python -B -m cedo.evaluate --split validation`. These cover timing,
approval, two policies in one question and an unsupported request. They
were written before the first validation run. Treat subsequent runs as
regression checks. To reproduce all 39 cases, run the all, fresh and
validation splits separately.

For low-scoring prose passages from competing documents, the local model
selects applicable source IDs before drafting. Only retrieved text from
the chosen sources reaches the writer. Strong matches and structured
records keep their existing selection paths. When the answer cites
multiple sources, CEDO compares related statements across source labels.
It withholds the answer when the local verifier finds a strong contradiction
in both directions. The check uses a three-logit margin over the next
class and only compares statements sharing a word of at least four
characters. This limits CPU work but can miss conflicts between paraphrases.
A difference between policies is not necessarily a contradiction. Review
both false refusals and answers that mix unrelated rules.

If a single passage yields no evidence, the comparison retry considers
up to four document leaders from the original context. At least two
documents must be selected, including the initial source. The model and
ranker must agree on a complete source sentence for each document, and
each selected document must be represented in the verified answer. This
fallback can cost two additional local calls. It quotes the matched sentences
and does not try to reconcile different policy terms into one rule.
