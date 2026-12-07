"""Token-aware chunks retaining exact source substrings and citation locations."""

import hashlib
import json

from cedo.config import CHUNK_TOKENS, OVERLAP_TOKENS, embedding_signature


def chunk_document(doc, passages, file_hash, tokenizer):
    chunks = []
    for passage in passages:
        prefix = f"{doc['title']}\n{passage.location}\n"
        budget = CHUNK_TOKENS - len(tokenizer.encode(prefix).ids) - 2
        if budget <= OVERLAP_TOKENS:
            raise ValueError("Source title/location leaves too little space for a chunk.")
        tokens = tokenizer.encode(passage.text, add_special_tokens=False)
        if not tokens.ids:
            continue
        start = 0
        while start < len(tokens.ids):
            end = min(start + budget, len(tokens.ids))
            # Use offsets rather than token decoding, preserving punctuation, units and case.
            text = prefix + passage.text[tokens.offsets[start][0]:tokens.offsets[end - 1][1]]
            if len(tokenizer.encode(text).ids) > CHUNK_TOKENS:
                raise ValueError("Token boundary mismatch; chunk would exceed the configured limit.")
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            metadata = {key: doc[key] for key in ["document_id", "title", "filename", "version",
                                                  "status", "department", "effective_date"]}
            metadata.update(location=passage.location, file_hash=file_hash, content_hash=content_hash,
                            authoritative=doc.get("authoritative", True),
                            adversarial_fixture=doc.get("adversarial_fixture", False),
                            token_start=start, token_end=end, **passage.extra)
            identity = json.dumps([embedding_signature(), metadata, len(chunks)], sort_keys=True)
            chunk_id = hashlib.sha256(identity.encode()).hexdigest()
            metadata["chunk_id"] = chunk_id
            chunks.append({"id": chunk_id, "text": text, "metadata": metadata})
            if end == len(tokens.ids):
                break
            start = end - OVERLAP_TOKENS
    if not chunks:
        raise ValueError("Document produced no chunks.")
    return chunks
