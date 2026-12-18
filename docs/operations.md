# Running and troubleshooting CEDO

[Project home](../README.md) · [Architecture](architecture.md) · [API](api.md) · [Evaluation](evaluation.md)

Use PowerShell from the repository root. Keep the service on the local machine and use the bundled fictional documents. For a new installation, follow [local setup](../README.md#local-setup-powershell). It covers Python, packages, the Ollama model, ONNX model downloads and first ingestion.

## Start an existing installation

Start the Ollama desktop application. If the service is not running, use `ollama serve` in a separate terminal. Confirm the configured model appears in the list.

```powershell
$cedoPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
ollama list
& $cedoPython -B -m cedo status
& $cedoPython -B -m cedo.web
```

Open [chat](http://127.0.0.1:8501/) or [interactive API documentation](http://127.0.0.1:8501/docs). Stop the server with Ctrl+C in its terminal. Use a second terminal for checks and set `$cedoPython` there too.

## Check each dependency

| Check | What it establishes | Next action if it fails |
|---|---|---|
| [Health](http://127.0.0.1:8501/api/v1/health) | FastAPI responds | Inspect startup output and check port 8501 |
| [Index status](http://127.0.0.1:8501/api/v1/index/status) | An active collection is readable and its embedding configuration can be checked | Verify the runtime root and inspect the ingestion report |
| [Documents](http://127.0.0.1:8501/api/v1/documents) | Expected IDs, versions and chunk counts are present | Check manifest status, effective dates and authority |
| `ollama list` | Ollama can list locally installed models | Start Ollama and check `CEDO_MODEL` against the installed tag |
| [Chat request](api.md#send-a-question) | A complete request can run | Inspect response status, cited evidence and timing |

The fully effective bundled corpus has 23 source files. One superseded file is excluded, leaving 22 indexed documents and 96 chunks in the reference setup. Earlier dates can yield fewer eligible policies. A ready index alone does not prove that answers are correct.

## Diagnose a missing answer

Ask the same question at two levels.

```powershell
$q = "What is Beacon Flow's support tier and initial response target?"
& $cedoPython -B -m cedo retrieve --question $q
& $cedoPython -B -m cedo ask --question $q
```

1. If the source is absent from the inventory, check its manifest entry and ingestion report. A model change cannot recover an unindexed record.
2. If the document exists but the passage is missing, inspect the chunk location, distance and reranker score. Standalone retrieval normally omits chat planning and model rewrites, so candidate lists can differ.
3. If the passage is present but the answer is missing, inspect coverage of the question, applicable version, evidence checks and final scope. A high similarity score alone cannot justify a claim.
4. If a general question was refused, try the same message in a new conversation to isolate history effects. Workplace topics can still be classified as company-specific.
5. For a slow response, compare model calls, retrieval time and end-to-end time in [request telemetry](api.md#inspect-a-request). Model time can overlap retrieval.

## Maintain the index

Follow [corpus maintenance](../data/README.md) when changing fictional data. Keep test questions outside the corpus. Use the same runtime root for the CLI and web server. Stop the server before planned maintenance to simplify verification.

```powershell
& $cedoPython -B -m cedo ingest
& $cedoPython -B -m cedo status
```

Read `reports/ingestion_latest.json` under the runtime root. Check rejected files and the active count before restarting. If ingestion fails, correct the source or manifest and repeat. Text-free scanned pages require extraction outside this project. Use `rebuild` after an incompatible embedding or chunking change. To restore an earlier corpus, restore its matching manifest and source versions together, then ingest and verify.

## Configuration

Set variables before launching a process. [.env.example](../.env.example) is a reference. CEDO does not automatically read it.

| Variable | Default behavior |
|---|---|
| `CEDO_LOCAL_DIR` | Runtime files live under the repository root. An external directory uses `index/` in place of `storage/`. Changing roots requires models and an index at the new location. |
| `CEDO_MODEL` | `qwen2.5:1.5b` through local Ollama |
| `CEDO_TIMEOUT_SECONDS` | 180 seconds per model request. A chat turn may make multiple requests. |
| `CEDO_HYBRID` | Set to `1` to combine lexical and vector search |
| `CEDO_REWRITE` | Chat retries eligible empty searches by default. Set to `0` to disable or `1` to include the retry in retrieval diagnostics. |
| `CEDO_THREADS` and `CEDO_BATCH` | CPU generation tuning. Change one setting at a time and compare speed and quality on the same cases. |

Keep model caches, vector storage, logs, raw reports and environment files out of Git. A local report can contain the original passages. Avoid placing the runtime directory in shared or synced storage.
