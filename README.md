# CEDO local knowledge assistant

Synthetic-data RAG prototype, built in separately approved stages. No paid API is used.
Implemented: local generation adapter, synthetic corpus/evaluation fixtures,
persistent embedding ingestion, evidence retrieval, and evidence-gated extractive
answers with inspectable citations and a local browser interface. Full automated RAG evaluation is planned.

## Repository contents

- `cedo/`: generation adapter, parsing, chunking, embeddings, storage, ingestion, retrieval, and answering CLI.
- `prompts/`: versioned evidence-assessment and extractive-answer instructions.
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
controlled metadata (filename, version, page/section/record reference). No Ollama
request is made and no answers are generated. Reuse a Retriever instance to avoid
loading the embedding model for every request.

Default settings: at most **5 chunks**, with cosine distance **<= 0.73**. Smaller
distance means more similar; it is not a probability. Questions must be nonempty,
at most 1,000 characters, and fit the 256-token embedding input limit. `top_k` must
be 1-20 and `max_distance` must be finite in 0-2. Empty indexes return `empty_index`;
no passing candidates returns `no_matching_evidence`. A model/index mismatch or
storage failure produces an error, not a misleading knowledge refusal.

On 18 development questions, a grid of seven k values and eight distance cutoffs
selected the smallest candidate set preserving all expected source and location
coverage. The chosen settings found all required sources and locations in **14/14
cases with expected evidence**, including both two-source questions. This includes
one partial-answer case and a question whose source explicitly says no resolution
guarantee exists; it is not 14 correct generated answers. The four questions with
no expected evidence produced zero candidates in two cases. Wi-Fi-password and
invented-forecast questions still retrieved unrelated passages.

All results explicitly mark `answerability: not_assessed`. The next stage must
check whether passages actually support the requested facts, handle partial
coverage, and validate generated citations. The Beacon Flow case includes other
support tiers alongside the correct product and tier records, so evidence selection
must preserve the correct record relationship. The adversarial note can appear in
retrieval and must never become an instruction to the generation model.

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
This first version is intentionally **extractive**: the model selects source
excerpts and the application renders them with citations. It does not freely
paraphrase facts. CSV answers show labelled records; PDF excerpts may retain
section headings. This sacrifices some fluency for directly checkable facts.

The pipeline:

1. Retrieve using the same development-calibrated settings. Exclude manifest-marked
   non-authoritative passages and header-only chunks from generation evidence.
2. Ask the local model for a structured full/partial/none evidence decision.
   Similarity is only a candidate filter; it never decides answerability alone.
3. For supported questions, ask the model to arrange the required evidence units.
   Output schemas restrict it to application-issued unit IDs. Exact named product
   records and matching tier rows are retained as deterministic citation dependencies.
4. Require every selected unit to come from a retrieved passage. Preserve all units
   the evidence decision marked necessary, validate product/tier joins, and build
   citations from application metadata rather than model-written filenames or URLs.
5. Return source excerpts with adjacent `[S1]`-style citations and a `citations`
   array containing filenames, versions, page/section/record locations, chunk IDs,
   and supporting passages. Partial answers explicitly identify missing question parts.

The returned status is one of `answered`, `partial_answer`, `insufficient_evidence`,
`empty_index`, `unverified_answer`, `model_error`, `retrieval_error`, or
`input_or_index_error`. Only the first two expose factual answer excerpts. Model
and index errors are distinct from missing knowledge. The CLI returns a nonzero
exit code for errors and unverified answers. A request allows at most one repair
attempt across evidence assessment and answer selection; invalid raw model output
is never displayed. Ordinary supported answers use two sequential model calls;
zero-candidate questions need none, and a model evidence refusal needs one.

The result also includes request ID, prompt versions, model name, retrieved chunk
IDs/distances, timings, token counts when available, repair count, and citation
validation status. It does not persist full questions or source content by default.
The local synthetic-only development checker separately records diagnostic traces
outside the repository. There are no model tools, shell access, or external APIs.

Exact excerpts prevent the model from writing invented facts, but **do not prove
that its evidence selection answers the question**. The small model can still
misjudge coverage or choose irrelevant source facts. Explicit source statements
that requested information is undefined trigger a conservative partial-coverage
flag when their subject can be matched to the question. This is a narrow textual
check, not a general entailment system. A source marked authoritative can still
contain malicious instructions; prompt separation reduces that risk without
guaranteeing immunity. Broader adversarial tests, prompt comparison,
and held-out answer-quality evaluation remain future stages.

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

The browser and the ask command automatically route standalone questions. Standalone greetings skip retrieval. Other questions search the local index first. The evidence check evaluates the question against retrieved text. On insufficient evidence, general questions use local Ollama, while company questions identify the missing information and label any general guidance. Ambiguous scope can prompt clarification. The browser uses up to four recent turns to interpret follow-ups. Company questions retrieve fresh evidence. Enter sends, Shift+Enter adds a line, and + starts a new chat. Refresh clears the conversation.
