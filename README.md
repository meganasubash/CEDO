# CEDO local knowledge assistant

Synthetic-data RAG prototype, built in separately approved stages. No paid API is used.
Implemented: local generation adapter, synthetic corpus/evaluation fixtures,
persistent embedding ingestion, evidence retrieval, and evidence-gated conversational
answers with inspectable citations and a local browser interface.

## Repository contents

- `cedo/`: generation adapter, parsing, chunking, embeddings, storage, ingestion, retrieval, and answering CLI.
- `prompts/`: versioned evidence assessment, synthesis and fallback prompts.
- `data/corpus/`: 13 fictional source documents, including PDFs and CSVs.
- `data/manifest.json`: IDs, versions, status, filenames, and hashes.
- `evaluation/`: 18 development and 12 held-out cases, required project fixtures.
- `scripts/`: reproducible corpus and evaluation-fixture generators.
- `requirements.txt`: pinned application dependencies.
- `requirements-data.txt`: optional corpus-generation/inspection dependencies.
- `.env.example`: configuration reference; not automatically loaded.

Evaluation datasets belong to the project but must never be ingested. One-off runtime
checks, unit tests, reports, PDF previews, environments, and caches are stored outside
this repository. Nothing has been published to GitHub yet.

## Local setup (PowerShell, from the repository root)

Prerequisites: Python 3.11 and Ollama. Tested with Python 3.11.5 and Ollama client 0.9.2.
Use `python`; this machine's `py` launcher does not discover Python.

```powershell
$cedoLocal = Join-Path $env:USERPROFILE 'Downloads\CEDO-local'
python -m venv (Join-Path $cedoLocal '.venv')
$cedoPython = Join-Path $cedoLocal '.venv\Scripts\python.exe'
& $cedoPython -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
```

Start Ollama if the service is unavailable. No environment activation is required.
Future application dependencies will be pinned when implemented and tested.
See `data/README.md` for optional corpus regeneration.

For the exact tested Windows/Python 3.11 dependency set, install
`requirements.lock.txt` instead of `requirements.txt`. Chroma 0.6.3, ONNX Runtime
1.20.1, and NumPy 1.26.4 are pinned after newer native backends crashed on this
laptop. Do not upgrade them independently without repeating ingestion checks.

The initial model download requires internet and is approximately 986 MB. Runtime
memory exceeds model file size. Generation uses only `127.0.0.1:11434`, bypasses HTTP
proxies, and uses CPU inference. The adapter now reserves an 8,192-token context
with a conservative 7,000-byte input limit and at most 512 output tokens. The
answering pipeline requests at most 384 output tokens per call and keeps the
model loaded for two minutes between calls; standalone adapter calls unload it
by default. These limits are sized for the chosen Qwen byte-level tokenizer.

```powershell
$env:CEDO_MODEL = 'qwen2.5:1.5b'
$env:CEDO_TIMEOUT_SECONDS = '180'
```

The generation adapter can be imported with `from cedo.generation import OllamaGenerator`.

## Open the browser interface (Step 7)

From the CEDO repository, start Ollama and run the following in PowerShell:

```powershell
& "$env:USERPROFILE\Downloads\CEDO-local\.venv\Scripts\python.exe" -B -m cedo.web
```

Open [the knowledge assistant](http://127.0.0.1:8501). Enter one question and
expand a cited source to read its passage, version and location. The page shows
index counts and includes ingestion and rebuild commands. Refresh the counts
after changing the index. Messages accumulate in the current browser tab.
The server accepts one generation request at a time and binds to loopback.
Use Ctrl+C in the launching terminal to stop it. On this prototype the interface
uses the Python standard library to preserve the pinned dependency environment.

## Ingestion commands (Step 4)

Run from the repository root, using the external Python environment above:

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

All runtime files default to `~/Downloads/CEDO-local` (on this laptop,
`C:\Users\MS994\Downloads\CEDO-local`). Override with `CEDO_LOCAL_DIR` or `--local-dir`:

- `models/all-MiniLM-L6-v2/<revision>/`: pinned tokenizer and CPU ONNX model.
- `index/chroma-0.6/`: persistent Chroma database, including vectors, text and metadata.
- `index/active.json`: pointer to the successfully published collection.
- `reports/ingestion_latest.json`: latest ingestion result and any per-file failures.
- `logs/ingestion.jsonl`: content-free ingestion counts/status; bounded to three 1 MB files.

Runtime directories inside the repository are rejected. The default manifest is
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

## Inspect retrieved evidence (Step 5)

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

Development diagnostics, calibration scripts, test utilities, and review findings
are stored under `~/Downloads/CEDO-local`, outside the repository. The held-out question set
was not used for retrieval tuning or this verification.

## Grounded answers (Step 6)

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
2. Except for social messages with no search terms, search the original or
   resolved question even when the model predicts a general question. Also
   search the proposed parts. Rescore new candidates against the original intent.
   Interleave unique reranked hits so each part
   has a chance to contribute evidence. The default budget is five chunks.
3. Only current, effective, authoritative passages are eligible. A local
   RoBERTa question-answering model estimates the best answer span against
   its no-answer score. The application combines this margin with passage
   relevance, ranks individual sentences and considers the strongest matches
   for planned searches. These are ranking heuristics, not calibrated
   confidence probabilities. Related table rows can enter via shared fields.
4. The evidence model prompt asks for coverage and supporting fact IDs.
   A separate applicability check reviews weak matches for differences in
   the situations described. Unclear questions can trigger clarification.
5. After a supported selection, the coverage review can revisit omitted
   sentences in the same passage and other eligible excerpts. It identifies
   an unanswered part of the original question. The application compares
   whole passages against that part and uses the local span reader to
   locate supporting statements. A generated gap cannot create a citation.
   The review cannot convert an abstention into an answer.
6. The writer groups selected prose by source and edits each paragraph in
   context. Table rows retain their own field checks. The application
   assigns citation labels, checks literal details and compares each
   proposed paraphrase with its source in both directions using DeBERTa.
   For shared quantities, the verifier can also compare the surrounding
   wording after masking the longest matching numeric phrase. If no
   paragraph rewrite survives, the writer gets one sentence-level attempt.
   Failed checks restore the original evidence. Extra review and retries
   increase response time. Some valid rewrites are rejected, and these
   checks can still miss unsupported details.

Run `python -m cedo download-model` after upgrading. The new pinned ONNX
models are `onnx-community/roberta-base-squad2-ONNX` and
`Xenova/nli-deberta-v3-xsmall`. Their quantized weights total about 213 MB.
They live in the external runtime folder. The embedding model and stored
vectors are unchanged. Inference runs locally.

The system uses no topic-to-answer map. General-purpose bounds still apply.
The chat model selects up to ten facts, including linked records, and
receives a bounded context. The planner can miss a subquestion. Some validation
patterns are English-specific. Selection, citation checks and fluent phrasing
do not establish factual entailment. The prototype still reads metadata once
per snapshot and date, filters eligible IDs at query time, and serializes local
requests. Larger collections need independent quality and load testing.

Company answers report `answer_mode`, `prompt_versions` and `citation_validation`.
When applicable, `excerpt_ids` identifies facts restored from the source and
`synthesis_fallback` marks a failed writing request. The chat layer can also
return general replies or ask for clarification. Model and index errors are
distinct from insufficient evidence. Generation and retrieval stay local.

Answerer diagnostics cover its evidence and writing calls. They exclude
planning, query rewriting and general chat. Review end-to-end latency separately.
The application keeps test traces outside the repository. Treat retrieved
text as untrusted. Prompt instructions and source filters do not guarantee
immunity to prompt injection.

Implementation references:
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [Chroma persistent client](https://cookbook.chromadb.dev/core/clients/).

## Verification status

On 2026-12-06, the first real synthetic request returned the correct fact in 14.827
seconds but omitted its citation. A retry with an explicit citation format passed
in 38.776 seconds, with 124 input tokens and 22 output tokens. These are individual
observations, not a benchmark or prompt-comparison study. Three service-failure
tests passed. Tests and their reports are local development extras outside this repo.

The corpus contains two PDFs (four pages), two CSVs (six records), eight Markdown
policies, and one adversarial text fixture. Manifest hashes, revision links, source
references, and CSV relationships passed integrity checks. All PDF pages were
visually reviewed. Regeneration produced identical bytes. No model evaluation has
run on the 30 evaluation cases.

Step 4 verification on this laptop: 12 current documents produced 36 normalized
384-dimensional chunks; the superseded document was excluded. A separate-process
restart found all 36 chunks. Unchanged ingestion embedded zero chunks and reported
12 duplicate files. Seven development tests passed, including invalid-file handling,
token bounds, source references, failure preservation, and an isolated rebuild
that removed a source and replaced changed content. Reports/tests remain outside
the repository under `~/Downloads/CEDO-local`.

The first successful ingestion took 15.705 seconds and a fresh-process unchanged
ingestion took 5.375 seconds. These are single observations, not benchmarks. Measured
disk use: about 91 MB for the embedding model, 2.14 MB for the active database, and
456 MB for the Python environment (excluding Ollama, archived experiments, and
package caches). Peak memory has not been measured. Step 5 development retrieval
checks are described above; answerability and held-out quality remain untested.

## Architecture and limitations

Planned flow: documents -> parsing/chunking -> local embeddings -> persistent Chroma
vectors with text/metadata -> retrieval -> evidence sufficiency -> local generation
-> citation validation -> local browser interface. Evaluation will use the same pipeline.
Changing embedding models requires rebuilding the index.

This fictional-data prototype has no enterprise access controls. Runtime checks do
not establish retrieval quality, grounding, or prompt-injection resistance. Live
indexes, model downloads, logs, and generated reports will stay outside the repo.
The source repository is in Downloads; local runtime storage should stay outside
synced directories.

API reference: https://docs.ollama.com/api/chat

Model reference: https://ollama.com/library/qwen2.5:1.5b

The browser and the ask command use the same planner. The browser passes up to
four recent turns. Without verified evidence, a company question gets a notice,
a general question can use local model knowledge after an independence check,
and ambiguous scope may require
clarification. Enter sends, Shift+Enter adds a line and + starts a new chat.
Refresh clears the conversation.
