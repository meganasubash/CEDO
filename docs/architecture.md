# CEDO architecture

[Project home](../README.md) · [Operations](operations.md) · [API](api.md) · [Evaluation](evaluation.md)

CEDO is a single-user knowledge assistant for a fictional company. Two operations share a persistent index. An operator publishes documents from the command line. The chat service reads the published index and uses a local model to answer questions.

## System boundaries

```mermaid
flowchart LR
    subgraph Inputs["Versioned project files"]
        C["Corpus and manifest"]
        P["Prompt templates"]
        F["Evaluation cases"]
    end
    subgraph Local["Local machine"]
        I["Ingestion CLI"]
        E["MiniLM encoder"]
        V[("Chroma collection")]
        B["Browser or API client"]
        A["FastAPI on 127.0.0.1:8501"]
        H["Chat orchestrator"]
        R["Retriever and reranker"]
        G["Evidence checks and writer"]
        O["Ollama on 127.0.0.1:11434"]
        T[("Request metrics")]
        X["Evaluation runner"]
        S[("Local reports")]
    end
    C --> I --> E --> V
    B <--> A <--> H
    H --> R
    R -->|Embed question| E
    R -->|Search| V
    R -->|Ranked passages| G
    G -->|Checked answer| H
    P --> H
    P --> G
    H <--> O
    G <--> O
    H --> T
    F --> X
    X -->|Chat cases| H
    X -->|Retrieval cases| R
    X --> S
```

The encoder supplies vectors to the caller. Only ingestion writes document vectors to Chroma. The evaluation runner sends each question through the selected path and scores the result separately. Expected answers never enter the index or chat prompt.

## Publishing the knowledge base

| Stage | Operation | What survives |
|---|---|---|
| Eligibility | Read the [manifest](../data/manifest.json), check files, versions and effective dates | Document ID, authority, version and file identity |
| Extraction | Parse text PDFs, Markdown, plain text and CSV | Page, section or record location and original wording |
| Chunking | Aim for 200 tokens including context, with 30 overlapping body tokens for split prose | Chunk ID, text, location and content hash |
| Encoding | Pool and normalize MiniLM token representations on CPU | One 384-dimensional vector per chunk |
| Publication | Stage and validate the collection before updating the active pointer | Vectors, text and metadata in local storage |

`ingest` reuses unchanged embeddings. `rebuild` recomputes eligible embeddings. A failed staging operation leaves the previous published collection available. A successful replacement can remove old collections. Keep the source documents and manifest under version control for the synthetic corpus.

**Why keep text with vectors?** A vector supports similarity search. The generator needs the corresponding passage, and the reader needs a location to check it. The browser receives citations assembled from source metadata. A label such as `[S1]` is local to one answer. Use document ID, version and location for comparisons across runs.

## How chat chooses an answer

```mermaid
flowchart TD
    Q["Question and up to four prior turns"] --> A{"Input checks pass?"}
    A -->|No| B["Blocked"]
    A -->|Yes| P["Resolve references and estimate intent"]
    P --> S{"Confirmed social only?"}
    S -->|Yes| L["General model"]
    S -->|No| R["Retrieve and rerank evidence"]
    R --> G["Assess evidence and verify generated claims"]
    G --> V{"Outcome"}
    V -->|Verified or partial| C["Cited answer and optional separate draft"]
    V -->|Insufficient or empty| D{"Company context present?"}
    V -->|Clarification or error| E["Return that outcome"]
    D -->|Yes| U["Cannot verify company answer"]
    D -->|No| W{"General plan or eligible writing task?"}
    W -->|Yes| I{"Independent of internal facts?"}
    W -->|No| N["Company refusal or clarification"]
    I -->|Yes| L
    I -->|No or uncertain| N
    C --> Z["Final output checks"]
    L --> Z
    N --> Z
    E --> Z
    U --> Z
    Z --> Y["Response or safety refusal"]
```

1. **Plan.** [Chat](../cedo/chat.py) checks the message and recent history. The [planner](../cedo/planning.py) can resolve a follow-up and propose up to three search phrases. A second intent check confirms a purely social message. Search hints help find passages and cannot serve as evidence.
2. **Search.** [Retrieval](../cedo/retrieval.py) encodes the question with the ingestion model. Smaller cosine distance means closer vectors. By default CEDO considers 15 neighbors, excludes ineligible material and reranks question–passage pairs with a local cross-encoder. Higher reranker scores indicate stronger matches. They are uncalibrated scores.
3. **Combine.** Search can interleave results from subquestions within a default five-chunk budget. Optional BM25 uses reciprocal rank fusion before reranking. A constrained rewrite can retry an empty search. The original intent still governs verification.
4. **Write and verify.** For prose, the [grounded writer](../cedo/grounded.py) can use up to four selected passages. Local span and entailment models help check relevance and support. Verified source wording can replace rejected generated text. Structured records use a separate [evidence selection path](../cedo/answering.py) to retain linked facts, labels and units.
5. **Decide on fallback.** A weak result can still carry company context. A general answer requires an independence check when eligible. An additional writing-intent check can recognize a self-contained drafting task. A verified policy answer may include a separately labeled draft. A draft is editable text, not another policy source.

### Where the design can fail

A workplace subject can trigger company routing even when the user wants general coaching. A relevant passage can rank highly and still fail verification. Multiple good candidates can also compete for limited prompt space. These are different problems. Compare the [retrieval and chat diagnostics](operations.md#diagnose-a-missing-answer) before changing the index or prompts.

## Trust and deployment boundaries

- [FastAPI](../cedo/web.py) binds to loopback and serializes chat generation. Request validation and local origin checks do not establish user identity.
- [Guardrails](../cedo/guardrails.py) and [prompt checks](../cedo/prompt_guard.py) screen requests and outputs. Source authority filters and claim checks reduce risk. They cannot guarantee immunity to injection or inaccurate generation.
- The vector store contains readable source text. Evaluation checkpoints may include generated answers and retrieved material. [Query telemetry](../cedo/telemetry.py) records timings and counts without raw conversations.
- Before using real internal data, add authenticated identities, enforce document permissions before retrieval and citation display, and test that unauthorized passages cannot reach prompts, logs or responses. Define retention, recovery, concurrency and latency requirements before expanding beyond one user.
