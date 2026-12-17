"""Check the portable project layout without changing the live index."""

import hashlib
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cedo.config import REPO, local_root, model_dir


class LayoutTests(unittest.TestCase):
    @patch.dict(os.environ, {"CEDO_LOCAL_DIR": ""})
    def test_default_runtime(self):
        self.assertEqual(local_root(), REPO)
        self.assertEqual(local_root(REPO), REPO)
        self.assertTrue(model_dir().is_relative_to(REPO / "models"))
        with self.assertRaises(ValueError):
            local_root(REPO / "data" / "corpus")

    def test_external_override(self):
        with TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"CEDO_LOCAL_DIR": directory}):
                self.assertEqual(str(local_root()), os.path.realpath(directory))
                self.assertEqual(local_root(REPO), REPO)

    def test_synthetic_corpus_integrity(self):
        data = REPO / "data"
        records = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["documents"]
        corpus = data / "corpus"
        self.assertEqual({p.name for p in corpus.iterdir()}, {r["filename"] for r in records})
        self.assertEqual(len(records), len({r["document_id"] for r in records}))
        for record in records:
            with self.subTest(document=record["document_id"]):
                self.assertIs(record["synthetic"], True)
                content = (corpus / record["filename"]).read_bytes()
                self.assertEqual(len(content), record["size_bytes"])
                self.assertEqual(hashlib.sha256(content).hexdigest(), record["sha256"])
