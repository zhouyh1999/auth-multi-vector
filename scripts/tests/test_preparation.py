"""Exercise owner checkpoint reuse and byte-level reproducibility with the release tools."""
import json
import tempfile
import unittest
import sys
import subprocess
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artifact.common import CONFIG, ROOT, UNIFIED_METHODS, binary, digest, environment, execute, read
from artifact.data import has_layout_catalog, prepare, publish_bundles, reference
from artifact.run import benchmark, plan_for


class OwnerPreparationTests(unittest.TestCase):
    def verified_full_queries(self, work):
        plan = dict(plan_for('sample', 'unified-sample'), stages=[3])
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as results:
            with patch.dict(CONFIG['paths'], results=str(Path(results).relative_to(ROOT))):
                run = benchmark('sample', work, plan)
            rows = [json.loads(line) for line in (run/'records/q0000.jsonl').read_bytes().splitlines()]
        self.assertCountEqual([row['policy'] for row in rows], UNIFIED_METHODS)
        for row in rows:
            self.assertTrue(row['verified'] and row['reference_parity'])
        return rows

    def test_full_query_with_no_selected_entry(self):
        import numpy as np
        environment('sample')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as data:
            work = Path(data)
            prepare('sample', work)
            # This query selects the sample's four clusters that have no graph entry.
            queries_file = work / 'inputs/queries.npy'
            queries = np.zeros_like(np.load(queries_file))
            queries[:, :, 2] = 0.5
            np.save(queries_file, queries)
            execute('gem-reference', work)
            native = read(work / 'native-reference.jsonl')
            self.assertEqual(native['candidate_ids'], [])
            self.assertEqual(native['ranking'], [])

            for row in self.verified_full_queries(work):
                with self.subTest(method=row['policy']):
                    self.assertEqual(row['execution_digest'], native['execution_digest'])
                    phases = row['server_phases']
                    self.assertEqual((phases['selected_clusters'], phases['candidates'], phases['ranked']), (4, 0, 0))
                    if row['policy'] == 'block_postings':
                        self.assertGreater(row['wire_parts']['cluster_postings_bytes'], 0)

    def test_fresh_preparation_and_checkpoint_integrity(self):
        environment('sample')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            roots = [Path(tmp)/name for name in ('first', 'second')]
            for work in roots:
                work.mkdir()
                prepare('sample',work)
                reference('sample',work)
            a,b = roots
            names = ['inputs/trusted.json','native-reference.jsonl']
            for subdir in ('public','bundles','native-material'):
                names.extend(str(p.relative_to(a)) for p in (a/subdir).rglob('*') if p.is_file())
            self.assertEqual({p:digest(a/p) for p in names}, {p:digest(b/p) for p in names})
            # Resume after a signed layout or its content-addressed tree was only partly copied.
            bundles = a / 'bundles'
            pins = (bundles / 'block_base.pins').read_bytes()
            self.assertEqual(pins[32:64], pins[64:96])
            joined = bundles / f'codebook-{pins[32:64].hex()}.bin'
            self.assertEqual((bundles/'block_postings.pins').read_bytes()[32:96],pins[32:96])
            # A split-book v1 cache, a missing file and a torn content-addressed file all recover.
            (bundles/'block_base.pins').write_bytes(pins[:64]+bytes(32)+pins[96:])
            self.assertFalse(has_layout_catalog(bundles, 'block_base'))
            publish_bundles(a, reuse_catalog=True)
            self.assertEqual((bundles/'block_base.pins').read_bytes(),pins)
            joined.unlink()
            self.assertFalse(has_layout_catalog(bundles, 'block_postings'))
            publish_bundles(a, reuse_catalog=True)
            joined.write_bytes(b'truncated')
            publish_bundles(a, reuse_catalog=True)
            self.assertEqual(digest(joined), digest(b / joined.relative_to(a)))
            tree = bundles / f'document-{pins[96:128].hex()}.tree'
            tree.unlink()
            self.assertFalse(has_layout_catalog(bundles, 'block_base'))
            publish_bundles(a, reuse_catalog=True)
            self.assertEqual(digest(tree), digest(b / tree.relative_to(a)))
            self.assertTrue(has_layout_catalog(bundles, 'block_base'))

            posting_pins = (bundles / 'block_postings.pins').read_bytes()
            directory = bundles / 'cluster-postings-v1.directory'
            lists = bundles / f'cluster-postings-{posting_pins[128:].hex()}.bin'
            for missing in (directory, lists):
                with self.subTest(missing=missing.name):
                    missing.unlink()
                    self.assertFalse(has_layout_catalog(bundles, 'block_postings'))
                    publish_bundles(a, reuse_catalog=True)
                    self.assertTrue(has_layout_catalog(bundles, 'block_postings'))
                    self.assertEqual((bundles / 'block_postings.pins').read_bytes(), posting_pins)
                    self.assertEqual(digest(missing), digest(b / missing.relative_to(a)))
                    self.verified_full_queries(a)

            # A source with changed bytes must not accept the completed shard marker.
            raw = a/'inputs/raw.npy'
            changed = bytearray(raw.read_bytes())
            changed[-1] ^= 1
            raw.write_bytes(changed)
            stale_input = subprocess.run([binary('population-owner'), a, 'row'], capture_output=True)
            self.assertNotEqual(stale_input.returncode, 0)
            self.assertIn(b'completed material shard', stale_input.stderr)

            file = b/'native-material/0000000/points-1.bin'
            original = bytearray(file.read_bytes())
            original[0] ^= 1
            file.write_bytes(original)
            rejected = subprocess.run([binary('population-owner'), b, 'row'], capture_output=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn(b'completed material shard', rejected.stderr)

            # Simulate a stopped writer: partial output exists but no final receipt.
            (file.parent/'row.done').unlink()
            file.write_bytes(b'partial')
            subprocess.run([binary('population-owner'), b, 'row'], check=True, capture_output=True)
            self.assertEqual(file.read_bytes(), (a/'native-material/0000000/points-1.bin').read_bytes())
            self.assertEqual((file.parent/'row.done').read_bytes(),
                             (a/'native-material/0000000/row.done').read_bytes())

