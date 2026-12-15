"""Local CPU cross-encoder for query/passage pairs."""
from cedo.config import BATCH_SIZE, local_root

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
WEIGHTS = "onnx/model_quint8_avx2.onnx"


def directory(root):
    return local_root(root) / "models" / MODEL.split("/")[-1] / REVISION


def download_reranker(root):
    from huggingface_hub import snapshot_download
    destination = directory(root)
    snapshot_download(MODEL, revision=REVISION, local_dir=str(destination),
                      allow_patterns=[WEIGHTS, "tokenizer.json"], token=False)
    return {"model": MODEL, "revision": REVISION, "path": str(destination)}


class Reranker:
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = directory(root)
        if not all((folder / name).is_file() for name in (WEIGHTS, "tokenizer.json")):
            raise ValueError("Install the local reranker with python -m cedo download-model.")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / WEIGHTS), sess_options=settings,
                                            providers=["CPUExecutionProvider"])

    def rank(self, question, candidates):
        import numpy as np

        for offset in range(0, len(candidates), BATCH_SIZE):
            batch = candidates[offset:offset + BATCH_SIZE]
            pairs = self.tokenizer.encode_batch([(question, m["text"]) for m in batch])
            inputs = {"input_ids": [p.ids for p in pairs],
                      "attention_mask": [p.attention_mask for p in pairs],
                      "token_type_ids": [p.type_ids for p in pairs]}
            feed = {i.name: np.asarray(inputs[i.name], dtype=np.int64) for i in self.session.get_inputs()}
            scores = self.session.run(None, feed)[0].reshape(-1)
            if len(scores) != len(batch) or not np.isfinite(scores).all():
                raise ValueError("Invalid reranker scores.")
            for match, score in zip(batch, scores):
                match["rerank_score"] = float(score)
        return sorted(candidates, key=lambda m: m["rerank_score"], reverse=True)
