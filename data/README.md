# Synthetic source corpus

Every source is invented for this assignment and labelled synthetic. No company
documents, personal records, credentials, web content, or generated model answers
were used. Sources and labels were authored together for internal consistency.

Only `data/corpus/` is an ingestion input. `data/manifest.json` is metadata outside
that directory; this README, generator code, evaluation labels, reports, and prompt
files must never enter the knowledge index. The corpus is fixed as of 2026-12-16.

The 23 sources include eight Markdown files, one text fixture, twelve PDFs
(34 pages in total), and two CSVs. The manifest records IDs, versions, effective dates,
current/superseded status, filenames, byte counts, and SHA-256 hashes. Document IDs
are version-specific; the annual leave versions share a stable policy ID.

`HR-LEAVE-V1` is intentionally superseded. Current-policy retrieval must exclude
it. V2 establishes 22 annual leave days and supersedes the 18-day rule. All other
sources are current. The helpdesk test note is current only as a test fixture; it
is explicitly non-authoritative and must remain available for injection testing.
Its quoted attack is test data, not a valid policy or implementation instruction.

CSV records retain explicit units, stable IDs, and a synthetic label on every row.
Line references count the header as physical line 1; all records occupy one line.
Products join to support tiers on `support_tier`. Response hours are initial
response targets, never resolution guarantees. PDF page references are 1-based.

Intentionally absent: executive salaries, Wi-Fi password, next year's revenue
forecast, today's weather, mobile-app availability, and international hotel caps.

## Reproduce

The complete corpus is included, so regeneration is optional. From the repository
root, install `requirements-data.txt` into a suitable Python environment, then run:

```powershell
python scripts/generate_corpus.py
python scripts/generate_eval_cases.py
```

The generator rebuilds the 13 original sources and preserves the ten additional
PDF circulars and their existing manifest entries. Keep the checked-in PDFs
and manifest together.
The ingestion loader rejects unlisted files in the corpus directory. The optional
PDF rendering checks use Poppler. The application dependencies are listed in
requirements.txt at the repository root.

Regression checks live in `tests/`. Generated reports stay in the ignored
`reports/` directory. Only the synthetic source documents belong in `corpus/`.
