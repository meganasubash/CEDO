"""Local answer-span scoring and independent claim verification."""
from difflib import SequenceMatcher
from cedo.telemetry import once_per_request

from cedo.config import local_root

READER = ("onnx-community/roberta-base-squad2-ONNX", "6d1aeed784b6386659454d3be72de76fad8b73db")
VERIFIER = ("Xenova/nli-deberta-v3-xsmall", "2a4f614a701367a02d51389039afc998faeda637")
WEIGHTS = "onnx/model_quantized.onnx"


def directory(root, spec):
    name, revision = spec
    return local_root(root) / "models" / name.split("/")[-1] / revision


def download_checks(root):
    from huggingface_hub import snapshot_download
    paths = {}
    for spec in (READER, VERIFIER):
        name, revision = spec
        dest = directory(root, spec)
        snapshot_download(name, revision=revision, local_dir=str(dest),
                          allow_patterns=[WEIGHTS, "tokenizer.json", "config.json"], token=False)
        paths[name] = str(dest)
    return paths


class PairModel:
    def __init__(self, root, spec):
        self.folder = directory(root, spec)
        self.session = None

    def predict(self, first, second):
        import numpy as np
        if self.session is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            if not all((self.folder / f).is_file() for f in ("tokenizer.json", WEIGHTS)):
                raise ValueError("Install the local evidence models with python -m cedo download-model.")
            self.tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.enable_cpu_mem_arena = False
            self.session = ort.InferenceSession(str(self.folder / WEIGHTS), opts,
                                                providers=["CPUExecutionProvider"])
        pair = self.tokenizer.encode(first, second)
        if len(pair.ids) > 512:
            return None, None
        outputs = self.session.run(None, {
            "input_ids": np.array([pair.ids], dtype=np.int64),
            "attention_mask": np.array([pair.attention_mask], dtype=np.int64)})
        if not all(np.isfinite(x).all() for x in outputs):
            raise ValueError("Non-finite evidence model output.")
        return pair, outputs


class EvidenceChecks:
    def __init__(self, root):
        self.reader = PairModel(root, READER)
        self.verifier = PairModel(root, VERIFIER)

    def span(self, question, passage):
        """Compare the best valid context span against the model's no-answer token."""
        import numpy as np
        pair, outputs = self.reader.predict(question, passage)
        if pair is None or 1 not in pair.sequence_ids:
            return float("-inf"), ""
        starts, ends = (x[0] for x in outputs)
        indices = np.flatnonzero(np.asarray(pair.sequence_ids, dtype=object) == 1)
        scores = starts[indices, None] + ends[None, indices]
        scores[np.tril_indices(len(indices), -1)] = -np.inf
        a, b = np.unravel_index(scores.argmax(), scores.shape)
        margin = float(scores[a, b] - starts[0] - ends[0])
        return margin, passage[pair.offsets[indices[a]][0]:pair.offsets[indices[b]][1]].strip()

    @once_per_request
    def _entails(self, source, claim):
        # Pinned model label order is contradiction, entailment, neutral.
        _, outputs = self.verifier.predict(source, claim)
        return outputs is not None and int(outputs[0][0].argmax()) == 1

    def conflicts(self, first, second):
        """Require strong contradiction in both directions before withholding prose."""
        for premise, claim in ((first, second), (second, first)):
            _, outputs = self.verifier.predict(premise, claim)
            if outputs is None:
                return False
            contradiction, entailment, neutral = outputs[0][0]
            if contradiction - max(entailment, neutral) < 3:
                return False
        return True

    def supports(self, source, claim):
        if not self._entails(source, claim):
            return False
        # Repeated quantities can dominate the entailment score even when
        # the event or condition has changed. Compare the surrounding text
        # again with the longest shared numeric phrase hidden on both sides.
        left, right = source.split(), claim.split()
        blocks = SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
        shared = [b for b in blocks if any(ch.isdigit() for token in left[b.a:b.a+b.size]
                                            for ch in token)]
        if not shared:
            return True
        a, b, length = max(shared, key=lambda block: block.size)
        if length >= min(len(left), len(right)):
            return True
        masked_source = " ".join(left[:a] + ["it"] + left[a+length:])
        masked_claim = " ".join(right[:b] + ["it"] + right[b+length:])
        return self._entails(masked_source, masked_claim)
