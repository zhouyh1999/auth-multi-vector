import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artifact import common
from artifact.audit import audit, check_accounting
from artifact.data import catalog
from artifact.run import plan_for


class ArtifactTests(unittest.TestCase):
    def test_accounting_checks_individual_costs_before_adding_them(self):
        row = dict(digest_wall_ms=1, request_encode_ms=0, server_wall_ms=4, client_wall_ms=2,
                   orchestration_ms=0, transaction_wall_ms=7, request_bytes=12500,
                   response_bytes=25000, wire_parts={'table': 24000, 'metadata': 1000},
                   modeled_transfer_ms=1, modeled_e2e_ms=8)
        check_accounting(row)
        for changes in (
            dict(server_wall_ms=-1, client_wall_ms=7),
            dict(server_wall_ms=float('inf'), transaction_wall_ms=float('inf'), modeled_e2e_ms=float('inf')),
            dict(client_wall_ms=float('nan')),
            dict(wire_parts={'table': 25001, 'metadata': -1}),
            dict(request_bytes=12500.5, response_bytes=24999.5, wire_parts={'table': 24999.5}),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_accounting(dict(row, **changes))

    def test_sample_manifest_and_raw_ranking(self):
        import numpy as np
        source, manifest = catalog('sample')
        common.check_files(source, manifest)
        query = np.floor(np.load(source/'queries.npy')[0].astype(np.float64)*32767).astype(np.int64)
        docs = np.floor(np.load(source/'raw.npy').astype(np.float64)*32767).astype(np.int64)
        offsets = np.fromfile(source/'token-offsets.u64',dtype='<u8')
        scores = sorted((int(32*32767**2 - (query @ docs[a:b].T).max(axis=1).sum()),i)
                        for i,(a,b) in enumerate(zip(offsets,offsets[1:])))
        self.assertEqual(common.read(source/'expected.json')['ranking'],
                         [dict(doc_id=i,distance=s) for s,i in scores[:3]])

    def test_prefix_coverage(self):
        ids = plan_for('lotte','full')['ids']
        prefix = plan_for('lotte','prefix512')
        self.assertEqual(prefix['ids'], ids[:512])
        self.assertEqual(len(set(ids)), 2931)
        self.assertEqual(prefix['stages'], [3])
        self.assertEqual(prefix['policies'], list(common.CODES))
        new = plan_for('lotte', 'unified-prefix512')
        self.assertEqual(new, dict(prefix, label='unified-prefix512', policies=list(common.UNIFIED_CODES),
                                   heights={'10':[1,1,1], '11':[1,1,1], '15':[8,8,128], '16':[8,8,128]}))

    def test_linked_output_is_rejected_before_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, 'ROOT', Path(tmp)):
            root = Path(tmp)
            work = root/'artifacts/data'
            work.mkdir(parents=True)
            other = root/'old'
            other.write_text('original')
            (work/'link').symlink_to(other)
            with self.assertRaises(ValueError): common.output('artifacts/data','artifacts')
            (work/'link').unlink()
            os.link(other, work/'hard')
            with self.assertRaises(ValueError): common.output('artifacts/data','artifacts')
            with self.assertRaises(ValueError): common.output('artifacts/../old','artifacts')
            self.assertEqual(other.read_text(), 'original')

    def test_manifest_rejects_same_size_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'vector'
            path.write_bytes(b'1234')
            record = {'vector': {'size':4, 'sha256':common.digest(path)}}
            path.write_bytes(b'1243')
            with self.assertRaisesRegex(ValueError,'integrity'): common.check_files(root,record)

