"""MiniLM ONNX CPU inference: attention-masked mean pooling and L2 normalization."""

import os

from cedo.config import MODEL_ID, MODEL_REVISION, model_dir, BATCH_SIZE

FILES = ["onnx/model.onnx", "tokenizer.json", "config.json", "tokenizer_config.json",
         "special_tokens_map.json", "1_Pooling/config.json"]


def download_model(root):
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download
    destination = model_dir(root)
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=str(destination),
                      allow_patterns=FILES, token=False, max_workers=2)
    if not all((destination / name).is_file() for name in FILES):
        raise ValueError("Model download incomplete.")
    return {"model": MODEL_ID, "revision": MODEL_REVISION, "path": str(destination),
            "bytes": sum((destination / name).stat().st_size for name in FILES)}


class Embedder:
    def __init__(self, root):
        from tokenizers import Tokenizer
        self.directory = model_dir(root)
        if not all((self.directory / name).is_file() for name in FILES):
            raise ValueError("Embedding model is not installed. Run python -m cedo download-model first.")
        self.tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.session = None

    def encode(self, texts):
        import numpy as np
        import onnxruntime as ort
        if self.session is None:
            settings = ort.SessionOptions()
            settings.intra_op_num_threads = 4
            settings.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(self.directory / "onnx/model.onnx"),
                                                sess_options=settings, providers=["CPUExecutionProvider"])
        results = []
        for offset in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer.encode_batch(texts[offset:offset + BATCH_SIZE])
            if any(len(item.ids) > 256 for item in batch):
                raise ValueError("Embedding input exceeds 256 tokens; refusing silent truncation.")
            width = max(len(item.ids) for item in batch)
            ids = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for index, item in enumerate(batch):
                ids[index, :len(item.ids)] = item.ids
                mask[index, :len(item.ids)] = item.attention_mask
                types[index, :len(item.ids)] = item.type_ids
            available = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            output = self.session.run(None, {i.name: available[i.name] for i in self.session.get_inputs()})[0]
            if output.shape != (len(batch), width, 384):
                raise ValueError(f"Unexpected embedding model output shape: {output.shape}")
            pooled = (output * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(pooled).all() or (norms <= 0).any():
                raise ValueError("Embedding model produced invalid vectors.")
            results.extend((pooled / norms).astype(np.float32).tolist())
        return results
