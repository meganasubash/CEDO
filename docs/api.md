# FastAPI integration guide

[Project home](../README.md) · [Architecture](architecture.md) · [Operations](operations.md) · [Evaluation](evaluation.md)

[Start CEDO](operations.md#start-an-existing-installation) and open [Swagger UI](http://127.0.0.1:8501/docs). The [OpenAPI schema](http://127.0.0.1:8501/openapi.json) describes the versioned HTTP contract. The service listens on loopback and has no authentication.

## Send a question

Run the following in a separate PowerShell terminal.

```powershell
$base = 'http://127.0.0.1:8501/api/v1'
Invoke-RestMethod "$base/health" | Format-List
Invoke-RestMethod "$base/index/status" | Format-List

$question = "What is Beacon Flow's support tier and initial response target?"
$body = @{question=$question; history=@()} | ConvertTo-Json -Depth 5
$response = Invoke-RestMethod "$base/chat" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 600
$response | Format-List request_id, status, scope, answer
$response.citations | Format-List document_id, version, location, supporting_passage
```

### Check the evidence

For the bundled example, verify the answer against three sources.

| Source | What to check |
|---|---|
| Product catalog, record `P-102` | Beacon Flow uses the Priority support tier. |
| Support tier targets, record `T-PRI` | Priority has an initial response target of eight business hours. |
| Support guide, page 2 | The initial response acknowledges the request and starts triage. It does not promise a resolution time. |

The answer should connect the product to its tier and preserve the business-hours condition. Citation labels and ordering may vary. During a local documentation check against commit `9234da5`, this request returned all three sources and took about 145 seconds. That single observation illustrates why clients need to allow for multiple model calls. It is not a latency benchmark.

### Continue the conversation

A client supplies the prior turns it wants CEDO to consider. For a follow-up, retain the earlier question, answer and scope. The next example uses the actual response from the first request.

```powershell
if ($response.status -in @('answered','partial_answer') -and $response.scope -and $response.answer.Length -le 2000) {
    $previous = @{question=$question; answer=$response.answer; scope=$response.scope}
    $follow = @{question='Which support tier did you mention?'; history=@($previous)} | ConvertTo-Json -Depth 5
    Invoke-RestMethod "$base/chat" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($follow)) -TimeoutSec 600
}
```

In the same local check, the follow-up returned HTTP 200 with `status` set to `insufficient_evidence` and no citations. The planner can lose the subject of a follow-up even when the previous answer is supplied. When that happens, show the limitation and let the user restate the question with the product name.

### Request limits

- Send `POST /api/v1/chat` with a nonblank `question` of up to 1,000 characters. Omit `history` or include up to four turns in chronological order.
- Each turn requires `question`, `answer` and `scope`. Previous questions allow 1,000 characters and answers allow 2,000. Scope accepts `company`, `general` or `unclear`. Extra fields are rejected.
- Use UTF-8 JSON with a known content length of at most 16 KiB. The server can trim older history to fit its planning budget. Browser origins must match the local host and port. Non-browser v1 clients may omit Origin.

### Interpret the result

Check the HTTP status first. For HTTP 200, check the JSON `status` before using the answer.

| Result | Client behavior |
|---|---|
| `answered` | Display the answer and any citations. General replies can have none. |
| `partial_answer` | Mark the response as partial and preserve the cited passages. |
| `clarify` | Show the clarifying question and let the user supply context. |
| `insufficient_evidence`, `empty_index` or `unverified_answer` | Show the limitation and avoid presenting an unverified company fact. |
| `blocked` | Display the refusal. Do not retry automatically. |

A response includes `request_id`, `status`, `answer` and `citations`. The `scope` field can be absent. A citation contains `source_label`, `title`, `location`, `filename`, `version`, `document_id` and `supporting_passage`. Render generated text and passages as untrusted text.

### HTTP errors

The v1 error body has `code` and `error` fields. Correct malformed JSON (400), host or origin mismatch (403), oversized body (413), unsupported content type (415) or invalid fields (422) before retrying. A 429 means another generation is running. Wait for it to finish. For 503, check model availability and index readiness. A request can involve several model calls.

## Inspect a request

| Read-only endpoint | Use |
|---|---|
| `GET /api/v1/health` | Check process liveness |
| `GET /api/v1/index/status` | Check publication and embedding compatibility |
| `GET /api/v1/documents` | Inspect indexed metadata and chunk counts |
| `GET /api/v1/metrics` | Inspect status counts, latency, model errors and reported token totals |

```powershell
Invoke-RestMethod "$base/metrics" | Format-List
$runtime = if ($env:CEDO_LOCAL_DIR) { $env:CEDO_LOCAL_DIR } else { (Get-Location).Path }
Get-ChildItem (Join-Path $runtime 'logs') -Filter 'queries.jsonl*' -File |
    Where-Object Name -Match '^queries\.jsonl(\.[12])?$' |
    Get-Content | ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object request_id -EQ $response.request_id |
    Select-Object status, scope, duration_seconds, retrieval_seconds, model_seconds, model_calls, citations
```

The API summarizes up to 1,000 recent valid records including CLI and evaluation activity. There is no user-only traffic filter. Counts and latencies cannot establish answer accuracy. Request logs rotate, so older IDs may no longer be available. See [schemas](../cedo/api.py), [HTTP handlers](../cedo/web.py) and [contract tests](../tests/test_api.py) for implementation details.
