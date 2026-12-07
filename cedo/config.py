"""Paths and bounded settings shared by ingestion and later retrieval."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Verified immutable Hugging Face revision, pinned for ingestion and retrieval.
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK_TOKENS = 200
OVERLAP_TOKENS = 30
BATCH_SIZE = 8
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_FILES = 100
MAX_PDF_PAGES = 50
MAX_CSV_ROWS = 1000
MAX_EXTRACTED_CHARS = 1_000_000
PIPELINE_VERSION = "ingestion-v1"


def local_root(value=None):
    path = Path(value or os.getenv("CEDO_LOCAL_DIR", REPO.parent / "CEDO-local")).expanduser().resolve()
    if path == REPO or path.is_relative_to(REPO):
        raise ValueError("Local runtime storage must be outside the CEDO repository.")
    return path


def model_dir(value=None):
    return local_root(value) / "models" / "all-MiniLM-L6-v2" / MODEL_REVISION


def embedding_signature():
    return f"{MODEL_ID}@{MODEL_REVISION}:onnx-mean-l2-384:{PIPELINE_VERSION}:{CHUNK_TOKENS}:{OVERLAP_TOKENS}"
