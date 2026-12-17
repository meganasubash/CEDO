"""Bounded, source-aware parsing. No embedding, model, or database calls."""

import csv
from dataclasses import dataclass
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re

from pypdf import PdfReader

from cedo.guardrails import risk
from cedo.config import MAX_FILE_BYTES, MAX_FILES, MAX_PDF_PAGES, MAX_CSV_ROWS, MAX_EXTRACTED_CHARS


@dataclass
class Passage:
    text: str
    location: str
    extra: dict


def load_manifest(path):
    path = Path(path).resolve()
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Manifest exceeds 2 MiB.")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    docs = data.get("documents")
    if not isinstance(docs, list) or len(docs) > MAX_FILES:
        raise ValueError("Manifest must contain a documents list of at most 100 files.")
    source_dir = (path.parent / data.get("source_directory", "corpus")).resolve()
    if not source_dir.is_relative_to(path.parent) or not source_dir.is_dir():
        raise ValueError("Source directory must exist within the manifest directory.")
    ids, names = set(), set()
    for doc in docs:
        for key in ["document_id", "title", "department", "filename", "version", "effective_date", "status"]:
            if not isinstance(doc.get(key), str) or not doc[key].strip() or len(doc[key]) > 300:
                raise ValueError(f"Invalid manifest field: {key}")
        if not isinstance(doc.get("authoritative", True), bool):
            raise ValueError("Authoritative flag must be a boolean.")
        if any(risk(value) for value in doc.values() if isinstance(value, str)):
            raise ValueError("Unsafe source metadata.")
        date.fromisoformat(doc["effective_date"])
        if doc["status"] not in {"current", "superseded"}:
            raise ValueError("Document status must be current or superseded.")
        if doc["document_id"] in ids or doc["filename"] in names:
            raise ValueError("Duplicate document ID or filename in manifest.")
        if Path(doc["filename"]).name != doc["filename"] or "\\" in doc["filename"]:
            raise ValueError("Manifest filenames must be simple filenames, not paths.")
        ids.add(doc["document_id"])
        names.add(doc["filename"])
    extras = sorted(p.name for p in source_dir.iterdir() if p.name not in names)
    if extras:
        raise ValueError(f"Unlisted files/directories in corpus: {', '.join(extras)}")
    return source_dir, docs


def clean(text):
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()).strip()


def parse_document(source_dir, doc):
    path = (source_dir / doc["filename"]).resolve()
    if path.parent != source_dir or not path.is_file():
        raise ValueError("Missing source or source points outside corpus. Update the manifest when removing a source.")
    suffix = path.suffix.lower()
    if suffix not in {".md", ".txt", ".pdf", ".csv"}:
        raise ValueError(f"Unsupported file type: {suffix or '(none)'}")
    if not 0 < path.stat().st_size <= MAX_FILE_BYTES:
        raise ValueError("File is empty or exceeds the 2 MiB limit.")
    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("File exceeds 2 MiB.")
    digest = hashlib.sha256(raw).hexdigest()
    passages = []
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are unsupported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError("PDF exceeds 50 pages.")
        for number, page in enumerate(reader.pages, 1):
            text = clean(page.extract_text() or "")
            if not text:
                raise ValueError(f"PDF page {number} has no extractable text; scanned pages require OCR (out of scope).")
            passages.append(Passage(text, f"page {number}", {"page": number}))
    elif suffix == ".csv":
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        fields = next(reader, None)
        id_column = doc.get("record_id_column")
        if not fields or len(set(fields)) != len(fields) or any(not f.strip() for f in fields) or id_column not in fields:
            raise ValueError("CSV needs unique named columns and a valid record_id_column in the manifest.")
        seen = set()
        end_line = reader.line_num
        number = 0
        for values in reader:
            start_line = end_line + 1
            end_line = reader.line_num
            if not values:
                continue
            number += 1
            if number > MAX_CSV_ROWS:
                raise ValueError("CSV exceeds 1000 records.")
            if len(values) != len(fields):
                raise ValueError(f"Malformed CSV record at line {start_line}.")
            row = dict(zip(fields, values))
            record = row[id_column].strip()
            if not record or record in seen:
                raise ValueError(f"Empty or duplicate CSV record ID at line {start_line}.")
            seen.add(record)
            text = "\n".join(f"{key}: {value}" for key, value in row.items())
            passages.append(Passage(clean(text), f"record {record}, lines {start_line}-{end_line}",
                                    {"record_id": record, "row_start": start_line, "row_end": end_line}))
    else:
        text = clean(raw.decode("utf-8-sig"))
        heading, lines = "Document header", []
        for line in text.splitlines():
            match = re.match(r"^#{1,6}\s+(.+)$", line)
            if match:
                if clean("\n".join(lines)):
                    passages.append(Passage(clean("\n".join(lines)), heading, {"section": heading}))
                heading, lines = match.group(1), []
            else:
                lines.append(line)
        if clean("\n".join(lines)):
            passages.append(Passage(clean("\n".join(lines)), heading, {"section": heading}))
    if not passages or sum(len(p.text) for p in passages) > MAX_EXTRACTED_CHARS:
        raise ValueError("No usable text, or extracted text exceeds 1,000,000 characters.")
    # Scan before chunking so overlapping windows cannot split a disclosure.
    for passage in passages:
        reason = risk(passage.location + "\n" + passage.text)
        if reason and (reason != "instruction" or doc.get("authoritative", True)):
            raise ValueError("Source failed safety checks. Review it before indexing.")
    return passages, digest
