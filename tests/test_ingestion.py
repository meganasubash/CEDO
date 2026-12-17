"""Ingestion checks using an isolated copy of the corpus."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pypdf import PdfWriter
from cedo.documents import parse_document, load_manifest, Passage
from cedo.chunking import chunk_document
from cedo.embeddings import Embedder
from cedo.ingestion import ingest
from cedo.store import Store


class IngestionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cedo.config import local_root
        cls.output = local_root() / 'reports'
        cls.output.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix='step4-'))
        cls.fixture = cls.work / 'data'
        shutil.copytree(REPO / 'data', cls.fixture)
        cls.manifest = cls.fixture / 'manifest.json'
        cls.source = cls.fixture / 'corpus'
        cls.runtime = cls.work / 'runtime'
        cls.embedder = Embedder(local_root())
        cls.records = json.loads(cls.manifest.read_text())['documents']
        cls.current_count = sum(d['status'] == 'current' for d in cls.records)

    def test_01_persistence_duplicates_and_safe_rebuild(self):
        with patch('cedo.ingestion.Embedder', return_value=self.embedder):
            first = ingest(self.manifest, self.runtime)
            self.assertEqual(first['status'], 'ready', first)
            self.assertEqual(first['files_processed'], self.current_count)
            self.assertEqual(first['skipped_superseded'], 1)
            self.assertEqual(first['chunks_embedded'], first['chunks_stored'])
            store = Store(self.runtime)
            active = store.active()
            original = active.get(include=['metadatas', 'embeddings', 'documents'])
            self.assertNotIn('HR-LEAVE-V1', {m['document_id'] for m in original['metadatas']})
            self.assertTrue(all(m['status'] == 'current' for m in original['metadatas']))
            self.assertTrue(any(m.get('page') == 2 for m in original['metadatas']))
            self.assertTrue(any(m.get('record_id') == 'P-102' and m.get('row_start') == 3 for m in original['metadatas']))
            import numpy as np
            self.assertEqual(original['embeddings'].shape[1], 384)
            self.assertTrue(np.allclose(np.linalg.norm(original['embeddings'], axis=1), 1, atol=1e-5))
            with patch.object(self.embedder, 'encode', side_effect=AssertionError('Unchanged corpus must not embed')):
                second = ingest(self.manifest, self.runtime)
            self.assertEqual(second['status'], 'unchanged', second)
            self.assertEqual(second['skipped_duplicates'], self.current_count)
            self.assertEqual(second['chunks_embedded'], 0)
            self.assertEqual(Store(self.runtime).active().name, active.name)
            # Failed validation preserves the published collection.
            target = self.source / 'remote_work.md'
            target.write_bytes(b'\xff\xfe')
            failure = ingest(self.manifest, self.runtime, rebuild=True)
            self.assertEqual(failure['status'], 'failed')
            self.assertEqual(Store(self.runtime).active().name, active.name)
            shutil.copyfile(REPO / 'data/corpus/remote_work.md', target)
            # Change content and force inference failure: no partial replacement.
            target.write_text(target.read_text().replace('2 days', '3 days'))
            with patch.object(self.embedder, 'encode', side_effect=RuntimeError('simulated embedding failure')):
                failure = ingest(self.manifest, self.runtime)
            self.assertEqual(failure['status'], 'failed')
            self.assertEqual(Store(self.runtime).active().name, active.name)
            # Remove a source and its manifest entry; rebuild must drop stale chunks.
            manifest = json.loads(self.manifest.read_text())
            manifest['documents'] = [d for d in manifest['documents'] if d['document_id'] != 'IT-LAPTOP']
            self.manifest.write_text(json.dumps(manifest))
            (self.source / 'laptop_requests.md').unlink()
            rebuilt = ingest(self.manifest, self.runtime, rebuild=True)
            self.assertEqual(rebuilt['status'], 'ready', rebuilt)
            self.assertEqual(rebuilt['files_processed'], self.current_count - 1)
            current = Store(self.runtime).active().get(include=['metadatas', 'documents'])
            self.assertNotIn('IT-LAPTOP', {m['document_id'] for m in current['metadatas']})
            updated = [t for t, m in zip(current['documents'], current['metadatas']) if m['document_id'] == 'HR-REMOTE']
            self.assertTrue(any('3 days' in t for t in updated))
            self.assertFalse(any('2 days' in t for t in updated))
            self.assertEqual(len(Store(self.runtime).client.list_collections()), 1)
            (self.output / 'step4_integration.json').write_text(json.dumps({
                'initial': first, 'duplicate': second, 'rebuild': rebuilt,
                'validation_failure_preserved_index': True,
                'inference_failure_preserved_index': True,
                'metadata_and_normalized_384_vectors': True,
                'isolated_fixture_directory': str(self.work)}, indent=2))

    def test_02_parser_rejections(self):
        directory = self.work / 'invalid'
        directory.mkdir()
        base = {'document_id': 'CHECK', 'title': 'Synthetic check'}
        fixtures = [('bad.exe', b'unsupported', 'Unsupported'),
                    ('large.txt', b'x' * (2 * 1024 * 1024 + 1), '2 MiB'),
                    ('broken.pdf', b'%PDF-1.7\ngarbage', None),
                    ('bad.csv', b'id,id\n1,2\n', 'unique'),
                    ('duplicate.csv', b'id,value\n1,a\n1,b\n', 'duplicate')]
        for filename, contents, message in fixtures:
            (directory / filename).write_bytes(contents)
            with self.subTest(filename=filename), self.assertRaises(Exception):
                parse_document(directory, dict(base, filename=filename, record_id_column='id'))
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        with (directory / 'scan.pdf').open('wb') as handle:
            writer.write(handle)
        with self.assertRaisesRegex(ValueError, 'OCR'):
            parse_document(directory, dict(base, filename='scan.pdf'))

    def test_03_chunk_bounds_and_overlap(self):
        doc = next(d for d in self.records if d['document_id'] == 'HR-REMOTE')
        text = 'INR 900 per person per day; retain every policy condition. ' * 100
        chunks = chunk_document(doc, [Passage(text, 'Limits', {'section': 'Limits'})], 'hash', self.embedder.tokenizer)
        self.assertGreater(len(chunks), 2)
        for item in chunks:
            self.assertLessEqual(len(self.embedder.tokenizer.encode(item['text']).ids), 200)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous['metadata']['token_end'] - current['metadata']['token_start'], 30)

    def test_04_manifest_path_escape_rejected(self):
        path = self.work / 'invalid-manifest.json'
        path.write_text(json.dumps({'source_directory': '../', 'documents': []}))
        with self.assertRaisesRegex(ValueError, 'within'):
            load_manifest(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
