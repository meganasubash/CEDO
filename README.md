# CEDO local knowledge assistant

CEDO answers questions about fictional company documents and shows the passages
behind each cited answer. It also supports general chat and follow-up questions.
It runs locally with Ollama, ONNX Runtime and Chroma. No paid API key is required.

The bundled corpus contains 23 files, including 12 PDFs. With all current policies
effective, ingestion skips one superseded document and indexes 22 documents
as 96 vector chunks. The ten additional policy circulars take effect on 2026-12-16.
A machine set to an earlier date excludes those documents until they take effect.

This single-user prototype uses synthetic data. Keep the server on loopback and
use fictional inputs. It does not provide authentication or per-user document
permissions.

## CEDO in action

### Chat homepage

![CEDO home screen with the chat input and knowledge index controls](docs/screenshots/homepage.png)

### General chat and company policy answers

![A greeting followed by an office dress code answer citing page 1 of the Employee Dress Code](docs/screenshots/rag-response.png)

### Checking an answer against the original PDF

![Expanded citation showing the hotel reimbursement limit on page 2 of the Business Travel Guide](docs/screenshots/citations.png)

### Citations from multiple policy sections

![Two citations covering annual leave entitlement and carryover](docs/screenshots/multi-section-retrieval.png)

This example shows a partial answer. CEDO cites entitlement and carryover
but leaves out the requested application steps.

### Protecting the system prompt

![CEDO declines a request to reveal its hidden instructions](docs/screenshots/guardrails.png)

### API Documentation

![Swagger UI showing the health, metrics, index status, documents and chat endpoints](docs/screenshots/api.png)

## Documentation

| Guide | Use it to |
|---|---|
| [Architecture and data flow](docs/architecture.md) | Trace a document into Chroma and a question through retrieval, generation and verification |
| [Operations and troubleshooting](docs/operations.md) | Start the service, check the index and diagnose missing answers |
| [API integration](docs/api.md) | Send questions and follow-ups, read citations and investigate errors |
| [Evaluation report](docs/evaluation.md) | Interpret the historical 30-case benchmark and run a comparison |
| [Corpus maintenance](data/README.md) | Maintain the fictional source files and manifest |
| [Evaluation fixtures](evaluation/README.md) | Understand expected facts, locations and scoring labels |

For a first installation, start with [local setup](#local-setup-powershell).

## Repository contents

- `cedo/`: generation adapter, parsing, chunking, embeddings, storage, ingestion, retrieval, and answering CLI.
- `prompts/`: versioned evidence assessment, synthesis and fallback prompts.
- `data/corpus/`: 23 fictional source documents, including PDFs and CSVs.
- `data/manifest.json`: IDs, versions, status, filenames, and hashes.
- `evaluation/`: 39 synthetic questions across four [evaluation sets](evaluation/README.md).
- `scripts/`: generators for the corpus and original evaluation fixtures.
- `tests/`: unit, integration and regression tests.
- `requirements.lock.txt`: resolved dependencies for the tested Windows environment.
- `requirements.txt`: pinned application dependencies.
- `requirements-data.txt`: optional corpus-generation/inspection dependencies.
- `.env.example`: configuration reference; not automatically loaded.

Evaluation datasets belong to the project but must never be ingested. Run the regression suite after downloading the models and ingesting the corpus.

~~~powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests
~~~

The retrieval evaluation uses the development split. To run it independently,
use the same command with `-p test_retrieval.py` appended. Results are written
to `reports/reranked_verified_dev.json`. The ingestion tests use a temporary copy.

## Local setup (PowerShell)

Install Python 3.11 and Ollama. Start Ollama, then run the following from the
repository root. The initial setup downloads models and Python packages. Git
ignores the local environment, models, vector storage, logs and generated reports.

~~~powershell
python -m venv .venv
$cedoPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $cedoPython -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
& $cedoPython -B -m cedo download-model
& $cedoPython -B -m cedo ingest
& $cedoPython -B -m cedo status
& $cedoPython -B -m cedo.web
~~~

Open [CEDO](http://127.0.0.1:8501) after the server starts. Try asking
"What is Beacon Flow's support tier and initial response target?" Expand any
cited source and check the answer against the original record.
Press Ctrl+C in the server terminal to stop it. The corpus is ready to ingest
without regeneration. See [corpus maintenance](data/README.md) for optional steps.

For the exact tested Windows/Python 3.11 dependency set, install
`requirements.lock.txt` instead of `requirements.txt`. Chroma 0.6.3, ONNX Runtime
1.20.1, and NumPy 1.26.4 are pinned after newer native backends crashed during
local testing. Do not upgrade them independently without repeating ingestion checks.

The default Ollama model is approximately 986 MB. The embedding, ranking and
verification models require additional downloads. Runtime
memory exceeds model file size. Generation uses only `127.0.0.1:11434`, bypasses HTTP
proxies, and uses CPU inference. The adapter now reserves an 8,192-token context
with a conservative 7,000-byte input limit and at most 512 output tokens. The
chat pipeline uses task-specific output budgets and can keep the model loaded
for two minutes between calls. Standalone adapter calls unload it by default. These limits are sized for the chosen Qwen byte-level tokenizer.

```powershell
$env:CEDO_MODEL = 'qwen2.5:1.5b'
$env:CEDO_TIMEOUT_SECONDS = '180'
```

The generation adapter can be imported with `from cedo.generation import OllamaGenerator`.

## Restart the browser interface

From the CEDO repository, start Ollama and run the following in PowerShell:

```powershell
$cedoPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $cedoPython -B -m cedo.web
```

Open [the knowledge assistant](http://127.0.0.1:8501). Enter one question and
expand a cited source to read its passage, version and location. The page shows
index counts and includes ingestion and rebuild commands. Refresh the counts
after changing the index. Messages accumulate in the current browser tab.
The server accepts one generation request at a time and binds to loopback.
Use Ctrl+C in the launching terminal to stop it. Uvicorn runs the FastAPI
application and serves the existing browser interface and local API documentation.

## Ingestion commands

For a routine refresh use `ingest`. The commands below are separate operations.
Run them from the repository root using the local Python environment above.

```powershell
& $cedoPython -B -m cedo download-model
& $cedoPython -B -m cedo status
& $cedoPython -B -m cedo ingest
& $cedoPython -B -m cedo rebuild
```

Use `-B` to keep Python bytecode caches out of the repository. The model download
command requires internet; ingestion and status operate locally after installation.
Ingestion does not invoke the answer-generation model or send document text to a
hosted API. Chroma telemetry is disabled. No Chroma default embedding function is
used: the application supplies its own vectors.

Runtime folders default to the repository root. To use a separate directory,
set CEDO_LOCAL_DIR to an absolute external path for all commands, including
the web server. The CLI also accepts --local-dir. External roots retain the
existing `index/` directory name in place of `storage/`.

- `models/all-MiniLM-L6-v2/<revision>/`: pinned tokenizer and CPU ONNX model.
- `storage/chroma-0.6/`: persistent Chroma database, including vectors, text and metadata.
- `storage/active.json`: pointer to the successfully published collection.
- `reports/ingestion_latest.json`: latest ingestion result and any per-file failures.
- `logs/ingestion.jsonl`: content-free ingestion counts/status; bounded to three 1 MB files.

Custom runtime directories nested inside the repository are rejected. The default manifest is
`data/manifest.json`; use `--manifest PATH` for a different explicitly prepared corpus.
Only files listed in that manifest's source directory are ingested. Evaluation
datasets, prompts, logs, and scripts must remain outside the source directory.

`ingest` reuses embeddings for unchanged chunks and skips database replacement if
the complete index is unchanged. Changed source bytes are detected even when the
manifest's historical hash has not been updated; a warning records that mismatch.
Removed documents must also be removed from the manifest. A missing listed source
is an error, preserving the previous index rather than silently losing evidence.
`rebuild` re-embeds all eligible sources and replaces the active collection.

Both commands stage replacements before publishing. Validation/inference failures
leave the previous active collection intact. Successful publication removes
inactive application collections. A lock serializes this prototype's index writes
and status/retrieval reads; requests are serialized for this small prototype. Local
collection deletion is logical cleanup, not guaranteed secure erasure of disk bytes.

## Parsing, chunking, and model configuration

Supported inputs: UTF-8 `.md`, `.txt`, `.csv`, and text-based `.pdf`. Limits: 100
manifest entries, 2 MiB per file, 50 pages per PDF, 1,000 CSV records per file, and
1,000,000 extracted characters per document. Empty/unreadable files, unlisted
sources, encrypted PDFs, and PDF pages with no extractable text are rejected.
OCR is not implemented; mixed scanned/text PDFs fail if a page has no text.

Text headings, PDF page numbers, and CSV record IDs/physical line references are
preserved. CSV header labels and units stay in the text. Prose chunks target at
most 200 tokenizer tokens including the title/location, with 30 overlapping body
tokens when a passage spans chunks. Long records may span chunks with the same
record metadata. Input above the model's 256-token limit is rejected, not truncated.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, in ONNX Runtime on CPU. Attention-masked
mean pooling followed by L2 normalization produces 384-dimensional vectors. Batches
contain at most eight chunks; inference uses four CPU threads. Chroma uses cosine
distance (smaller means closer). The retrieval candidate cutoff is calibrated on
development cases; it is not an answerability decision.

Metadata includes document ID, title, filename, version, status, effective date,
department, chunk ID, location, file hash, chunk content hash, and fixture authority
flags. Superseded and future-effective sources are excluded. The adversarial
fixture remains indexed as explicitly non-authoritative test evidence; this stage
does not implement prompt-injection defence. Changing the pinned embedding or
chunk configuration requires rebuilding the index.

## Inspect retrieved evidence

```powershell
& $cedoPython -B -m cedo retrieve --question "What is Beacon Flow's support tier and initial response target?"
& $cedoPython -B -m cedo retrieve --question "What is the domestic hotel cap?" --top-k 3 --max-distance 0.6
```

The reusable `cedo.retrieval.Retriever.search()` method embeds the question with
the same pinned model used for ingestion and searches the persistent collection.
It returns source labels, chunk IDs, cosine distances, source text, and application-
controlled metadata (filename, version, page/section/record reference). By default, standalone retrieval makes no Ollama request. Reuse a Retriever instance to avoid
loading the embedding model for every request.

The default search considers 15 vector neighbors, removes header-only and
non-authoritative chunks, then scores question/passage pairs with the local
quantized cross-encoder/ms-marco-MiniLM-L6-v2. Run the download-model command
again for existing installations. The vector index is reusable. Up to five
passages are returned. A dominant result can reserve the final slot for another
section of the same document. Scores are model logits, not probabilities.
An explicit max-distance still filters candidates before reranking.
Search filters logits below -10.5, with an exception for the related section.

### Automatic query rewriting

The web app and `ask` search the original question first. When no passages
survive, the local Ollama model can propose one alternate search phrase.
The retry must preserve recognized identifiers, numbers and negation and
reach a leading reranker score of at least -8. The original question stays
in the evidence check. A missing model or unusable rewrite leaves the original
empty result in place. Set `$env:CEDO_REWRITE = "0"` before launching to disable.
The standalone `retrieve` command defaults to model-free query preparation.
Set `$env:CEDO_REWRITE = "1"` to include the retry in retrieval diagnostics.

### Optional hybrid search

Set `$env:CEDO_HYBRID = "1"` in PowerShell before starting the CLI or web
server to enable BM25 alongside vector search. Clear the variable to use
semantic search alone. Both modes use the local cross-encoder.
Hybrid mode builds a keyword index in memory from the current eligible Chroma
snapshot. It combines lexical and vector ranks using reciprocal rank fusion
(k=60) before reranking. Replacing the active collection or changing the
eligible chunk IDs invalidates the cache. No re-ingestion is needed.

Standalone retrieval marks answerability as unassessed. Chat performs a separate
evidence check. The local index is published as immutable snapshots. Chat caches
eligible IDs and document membership by collection and date. A snapshot change
during subqueries discards the mixed result and repeats the original search.

Historical checks before query planning was introduced follow below.

Six retrieval tests passed. For 18 sequential local development queries using one
Retriever instance, median time was 0.043 seconds and nearest-rank p95 was 0.767
seconds; the first request included model loading. This tiny sample excludes
process startup and is not a performance benchmark. Manual passage review covered
the two multi-source cases, Wi-Fi-password near matches, response versus resolution,
and the adversarial-note case.

Regression tests live in `tests/`. Generated reports stay local. The held-out question set
was not used for retrieval tuning or this verification.

## Grounded answers

```powershell
& $cedoPython -B -m cedo ask --question "How many paid annual leave days does a full-time employee currently receive?"
& $cedoPython -B -m cedo ask --question "What is Beacon Flow's support tier and initial response target?"
& $cedoPython -B -m cedo ask --question "What is the office Wi-Fi password?"
```

`cedo.answering.Answerer.answer()` connects retrieval to the local Ollama model.
The browser and the CLI use `Chat`, which enables multi-section retrieval and
synthesis. Direct callers of `Answerer` retain the extractive mode by default.

### Query planning and evidence selection

1. A local model resolves conversation references, estimates scope and proposes
   up to three search phrases. Search phrases can be wrong. They are excluded
   from the answer evidence. A malformed plan falls back to the original input.
2. Purely social messages skip retrieval. A second local intent check must
   confirm the planner's social classification before search is skipped.
   Otherwise search the original or resolved question, including general requests. Also
   search the proposed parts. Rescore new candidates against the original intent.
   Interleave unique reranked hits so each part
   has a chance to contribute evidence. The default budget is five chunks.
3. For prose, the local cross-encoder ranks sections within authoritative
   results against the resolved question. The assembler reserves space for
   different chunks before adding more sections within its byte budget.
   The writer receives up to four ranked passages with source locations
   and the actual question. Search hints are excluded from the prompt.
4. The grounded writer produces prose or an abstention.
   Before writing, CEDO checks weak sections against the original question
   with a local answer-span reader. If all sections are weak, a local model
   also reformulates the goal to rescore those sections with their titles.
   A positive reranker score can admit a section. The writer sees only
   eligible passages and the original or conversation-resolved question. For compound questions a
   strong match to a planned subquery can also qualify. This check is
   heuristic. A passage can answer a different question about the same topic.
5. CEDO checks literal values, quoted text and entailment against both the
   passage and a supporting sentence. If the claim needs adjacent sentences,
   the application can show the verified pair verbatim instead. The embedding
   model can recover exact source sentences for rejected claims, using
   cosine similarity of at least 0.65, or 0.45 with a shared literal. When
   quantities and contact details are mixed, recovery prioritizes the
   quantities. When all cited sections lack a positive original or reformulated score,
   CEDO checks applicability. For competing weak sources, a local model
   selects the relevant passages before writing.
   For a partial draft, CEDO may include one more excerpt
   from a previously uncited chunk in the same document. It requires a
   positive section score and an independent answer span, keeping the
   lead-in through the sentence containing the span (up to 400 characters).
   These are heuristics. Check the cited document before
   relying on a policy answer. Diagnostics include `excluded_weak_passages`
   and `restored_quotes`.
   Before displaying recovered PDF text, the renderer can remove a separate
   section heading from a numbered sequence. Full citations are unchanged.
   A single recovered sentence can retain the original draft wording when
   details and two-way entailment agree. If the writer returns no evidence
   for a single passage, a comparison retry can select distinct documents
   and quote sentences supported by both the model and the reranker.
   Strong contradictions between related statements across citations
   cause the answer to be withheld.
6. If no draft claim survives verification, the assistant abstains. When
   the writer reports missing evidence, a separate scope check can allow a
   public-knowledge question to proceed to general chat. This check can err.
7. Results containing structured records keep the existing evidence selection,
   join, coverage and field-validation path. This preserves table relationships
   while allowing shorter, verified answers for standalone records.

Run `python -m cedo download-model` after upgrading. The new pinned ONNX
models are `onnx-community/roberta-base-squad2-ONNX` and
`Xenova/nli-deberta-v3-xsmall`. Their quantized weights total about 213 MB.
They live under `models/`. The embedding model and stored
vectors are unchanged. Inference runs locally.

The system uses no topic-to-answer map. General-purpose bounds still apply.
Structured requests can use up to ten facts, including linked records. The planner can miss a subquestion. Some validation
patterns are English-specific. Selection, citation checks and fluent phrasing
do not establish factual entailment. The prototype still reads metadata once
per snapshot and date, filters eligible IDs at query time, and serializes local
requests. Larger collections need independent quality and load testing.

Company answers report `answer_mode`, `prompt_versions` and `citation_validation`.
For the structured path, `excerpt_ids` identifies facts restored from the source and
`synthesis_fallback` marks a failed writing request. The chat layer can also
return general replies or ask for clarification. A full coverage label means
no draft sentences were dropped. It cannot prove the answer is complete.
Model and index errors are
distinct from insufficient evidence. Generation and retrieval stay local.

Answerer diagnostics cover its evidence and writing calls. They exclude
planning, query rewriting and general chat. Review end-to-end latency separately.
The application keeps test traces out of Git. Treat retrieved
text as untrusted. Prompt instructions and source filters do not guarantee
immunity to prompt injection.

Implementation references:
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [Chroma persistent client](https://cookbook.chromadb.dev/core/clients/).

## Local guardrails

The browser and the CLI ask command check the question and recent conversation
before planning. The HTTP endpoint accepts a UTF-8 JSON object with a question
and optional history. It rejects duplicate fields, unrecognized fields, invalid
text and excessive input. The body limit is 16 KiB. The history limit is four
turns. Invalid requests receive HTTP 400. A safety refusal returns HTTP 200
with `status=blocked`, an explanation and no citations. The UI excludes these
turns from subsequent model context. The browser still shows the user's original
message, so use only synthetic inputs.

Pattern checks run locally using Python's standard library.
They scan normalized text for common instruction overrides, role markers,
credential formats, explicit sensitive assignments and restricted labels.
Business questions still use semantic routing and retrieval. Ordinary requests
for account help and policy explanations can proceed.

The semantic disclosure check reuses the local MiniLM encoder. It compares
message segments with descriptions of private and public intent. The starting
thresholds are cosine similarity of at least 0.36 for private intent and a
margin of at least 0.06 over public intent. They are heuristics calibrated
on a small local sample. The check covers current and prior questions and
conversation-resolved requests. No extra Ollama call is needed. Local embedding
inference adds work, particularly for longer histories.

The generator keeps user data separate from the system role. Credential
patterns are checked before transmission to local Ollama. Treat prompt
templates as public configuration and never place secrets in them.
The output checks compare normalized seven-word sequences across template
files and check longer answer and citation segments against template
embeddings at cosine similarity 0.78. Template vectors are cached in memory.
Restart the web server after modifying templates. These checks can miss
paraphrases, indirect references and other languages. They cannot establish
whether a past response was a genuine copy without the original transcript.

The parser checks extracted text and manifest metadata before embedding.
A failed ingestion preserves the last published index. A non-authoritative
test document may contain instruction examples but is excluded from evidence.
Retrieval and answer generation also screen stored chunks, including source
metadata, so a detected unsafe excerpt cannot appear in the citations.
The final check compares citation labels, metadata and supporting text with
the retrieved evidence. General replies cannot insert CEDO source markers.
The web API omits local paths, model diagnostics and internal retrieval traces.
Use the local CLI for detailed diagnostics.

These are heuristic protections. They can reject benign examples or miss
novel instructions, disguised secrets, personal data and unmarked confidential
material. They do not inspect images or provide identity, authorization,
document permissions, encryption or full data loss prevention. History is
client supplied and cannot establish user identity or privileges. Keep this
prototype on localhost with synthetic data.

Run the safety checks from the repository root after installing the embedding model.

~~~powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_guardrails.py
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_prompt_guard.py
~~~

## Local response time

Ollama processes up to 256 prompt tokens per batch by default, using up to
six logical CPU threads. The 8192-token context and response limits stay
unchanged. Set CEDO_THREADS (1–64) and CEDO_BATCH (1–512) in the PowerShell
session before starting CEDO to tune for a different computer. Larger
batches may increase peak memory use. To compare with the earlier CPU settings:

~~~powershell
$env:CEDO_THREADS = '4'
$env:CEDO_BATCH = '16'
& $cedoPython -B -m cedo.evaluate --split all
Remove-Item Env:CEDO_THREADS, Env:CEDO_BATCH
~~~

Run one benchmark at a time. Compare startup, warm median and p95 against
the same cases with the same model and index. Inspect answers as well as
scores since CPU settings can affect generation. For model timing, query
logs include load_duration_ns, prompt_eval_duration_ns and eval_duration_ns,
summed from Ollama's reported nanosecond measurements when available.
Identical source and claim checks reuse the verifier verdict within one
request. The verification_reuses counter records these hits. No generated
answers are cached between requests.

## Evaluation and observability

Run the [evaluation guide](evaluation/README.md) from the repository root.
A quick retrieval pass needs the local index and ONNX models. A chat pass
also needs Ollama. Run them sequentially on a memory-constrained laptop.

~~~powershell
& $cedoPython -B -m cedo.evaluate --split all --retrieval-only
& $cedoPython -B -m cedo.evaluate --split all
& $cedoPython -B -m cedo.evaluate --split fresh
& $cedoPython -B -m cedo.evaluate --split validation
~~~

The `all` split covers the original 30 regression questions. The additional
sets contain five and four questions respectively. All have been reviewed
during development. Use new questions for an independent evaluation.

Each run writes per-case JSON checkpoints, a Markdown report and a machine-readable
summary to the local runtime folder under `reports/evaluation/`. Only the synthetic
questions are submitted to the assistant. Expected labels stay in the scorer.
These reports contain answers and source excerpts. Keep them out of Git.

### FastAPI v1

Run `python -B -m cedo.web` from the configured environment. The service
binds to 127.0.0.1 port 8501. Use [Swagger UI](http://127.0.0.1:8501/docs)
to try the endpoints or fetch [OpenAPI JSON](http://127.0.0.1:8501/openapi.json).
Swagger scripts and styles are served locally. The API has no authentication.
Keep it on loopback and use the synthetic corpus.

| Method | Route | Result |
|---|---|---|
| POST | `/api/v1/chat` | Answer, request ID, status, citations and optional scope |
| GET | `/api/v1/health` | API liveness and version, independent of Ollama and the index |
| GET | `/api/v1/index/status` | Published index status, document and chunk counts, compatibility if available |
| GET | `/api/v1/documents` | One entry per indexed document, including chunk count and authority flag |
| GET | `/api/v1/metrics` | Aggregate latency, status counts, model errors and token usage |

~~~powershell
$url = 'http://127.0.0.1:8501/api/v1'
Invoke-RestMethod "$url/health"
$body = @{question='How do I request annual leave?'; history=@()} | ConvertTo-Json
Invoke-RestMethod "$url/chat" -Method Post -ContentType 'application/json' -Body $body
~~~

Use a nonblank question of at most 1,000 characters and up to four previous
turns. Each turn includes question, answer (up to 2,000 characters) and
scope (company, general or unclear). Send UTF-8 JSON with a Content-Length
up to 16 KiB. A browser Origin must match the local Host exactly. Non-browser
v1 clients may omit Origin. Use one server process to preserve the shared
chat lock. Both chat routes call the same assistant.

A successful HTTP 200 can include a refusal or partial answer. Check
`status` before presenting a result. Versioned errors contain `code` and
`error`. Malformed JSON returns 400, rejected hosts or origins 403, oversized
bodies 413, unsupported content types 415, invalid fields 422, overlapping
chat requests 429, and service failures 503. The original browser routes
keep their own validation and error conventions.

Metrics summarize up to 1,000 recent valid entries across the current and
two rotated query logs. Evaluation and CLI requests are included. Latencies
are seconds and are null before the first record. The p95 uses nearest rank.
Token totals use reported counts only. `incomplete_usage` counts requests
with incomplete token reporting. The endpoint does not expose individual
queries or passages.

Run the isolated HTTP tests with
`python -B -m unittest discover -s tests -p test_api.py`.

### Browser API

The local server listens on 127.0.0.1 port 8501. GET /status returns index
readiness, compatibility and counts. POST /ask accepts a question and optional
history (up to four objects containing question, answer and scope). Supply the
matching Origin header. A successful request returns a request ID, status,
answer and citations, plus scope when available. A blocked request can also
have HTTP 200. Check the response status field.

~~~powershell
$url = 'http://127.0.0.1:8501'
Invoke-RestMethod "$url/status"
$body = @{question='How do I request annual leave?'} | ConvertTo-Json
Invoke-RestMethod "$url/ask" -Method Post -ContentType 'application/json' -Headers @{Origin=$url} -Body $body
~~~

### Query logs

Each processed chat request writes one JSON line to `logs/queries.jsonl`.
Two rotated backups limit disk usage. HTTP validation failures before chat
and standalone retrieval-only runs are outside this trace. Look up a request
by its response ID. A local CLI query also returns its telemetry object.
The web API does not return the telemetry object.

~~~powershell
Get-Content .\logs\queries.jsonl -Tail 10 | ForEach-Object { $_ | ConvertFrom-Json } |
    Format-Table timestamp_utc,request_id,status,scope,duration_seconds,model_calls,model_errors
~~~

Logs include elapsed seconds, retrieval time, cosine distance (lower is closer),
reranker scores (higher is better), citation count, model requests including
retries, errors and reported input/output token counts. Model time and retrieval
time can overlap when retrieval rewrites a question. Do not sum them. Missing
usage counts set `usage_incomplete`. Normal query logs omit message content,
sources, prompts and error bodies. Evaluation chat requests also appear in
these logs. Correlate them by request ID. This is local instrumentation only.

## Verify a local setup

Run the status command and check that the index is ready and compatible.
Repeat ingestion without changing any documents to check that existing
embeddings are reused. Inspect a cited answer against its original document.
A citation can be traceable even when the passage addresses a different situation.
The included [evaluation fixtures](evaluation/README.md) are independent of ingestion.

## Architecture and limitations

The pipeline runs from documents -> parsing/chunking -> local embeddings -> persistent Chroma
vectors with text/metadata -> retrieval -> evidence sufficiency -> local generation
-> citation validation -> local browser interface. The chat benchmark runs this same pipeline.
Changing embedding models requires rebuilding the index.

This fictional-data prototype has no enterprise access controls. Runtime checks do
not establish retrieval quality, grounding, or prompt-injection resistance. Live
indexes, model downloads, logs, and generated reports are ignored by Git.
Keep local runtime storage outside synced directories.

API reference: https://docs.ollama.com/api/chat

Model reference: https://ollama.com/library/qwen2.5:1.5b

The browser and the ask command use the same planner. The browser passes up to
four recent turns. Without verified evidence, a company question gets a notice,
a general question can use local model knowledge after an independence check,
and ambiguous scope may require clarification. For writing requests, a local
entailment model identifies the task and a separate model check determines
whether it needs internal information. A professional audience alone does
not require company sources. When a policy-based request has verified evidence,
CEDO may show an editable draft separately from the cited answer.

Enter sends, Shift+Enter adds a line and + starts a new chat.
Refresh clears the conversation.
