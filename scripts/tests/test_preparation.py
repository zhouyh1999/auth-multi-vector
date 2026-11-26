"""Exercise owner checkpoint reuse and byte-level reproducibility with the release tools."""
import json
import os
import shutil
import tempfile
import unittest
import sys
import subprocess
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artifact.common import CONFIG, METHODS, ROOT, SCOPES, UNIFIED_METHODS, binary, digest, environment, execute, read
from artifact.data import has_layout_catalog, prepare, publish_bundles, reference, seal_msmarco, validate
from artifact.msmarco import restore_msmarco
from artifact.run import benchmark, plan_for


class OwnerPreparationTests(unittest.TestCase):
    def test_publication_requires_one_signed_source(self):
        import numpy as np
        environment('sample')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            root = Path(tmp)
            work, other = root/'first', root/'second'
            for path in (work, other):
                path.mkdir()
            prepare('sample', work)
            fixture = shutil.copytree(ROOT/CONFIG['sample']['inputs'], root/'fixture')
            raw = fixture/'raw.npy'
            coords = np.load(raw)
            coords.flat[0] = 0.5 if coords.flat[0] == 0 else 0
            np.save(raw, coords)
            files = read(fixture/'files.json')
            files[raw.name] = {'size': raw.stat().st_size, 'sha256': digest(raw)}
            (fixture/'files.json').write_text(json.dumps(files))
            with patch.dict(CONFIG['sample'], inputs=str(fixture.relative_to(ROOT))):
                prepare('sample', other)
            bundles, alternate = work/'bundles', other/'bundles'
            self.assertEqual((bundles/'anchors.bin').read_bytes(), (alternate/'anchors.bin').read_bytes())
            public = work/'public'
            before = {p.name:digest(p) for p in public.iterdir()}
            for name in ('raw_unified', 'raw'):
                pins = (alternate/f'{name}.pins').read_bytes()
                self.assertNotEqual(pins[:32], (bundles/f'{name}.pins').read_bytes()[:32])
                if name == 'raw_unified':
                    tree = f'document-{pins[96:128].hex()}.tree'
                    shutil.copyfile(alternate/tree, bundles/tree)
                saved = {}
                for ext in ('bin','pins'):
                    path = bundles/f'{name}.{ext}'
                    saved[path] = path.read_bytes()
                    shutil.copyfile(alternate/path.name, path)
                rejected = subprocess.run([binary('first-visit'), 'publish', bundles, public], capture_output=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(b'mixed source snapshots', rejected.stderr)
                self.assertEqual({p.name:digest(p) for p in public.iterdir()}, before)
                for path, contents in saved.items():
                    path.write_bytes(contents)

            # All methods agree with one another, but the entire cache belongs to the other input.
            bundles.rename(root/'original-bundles')
            shutil.copytree(alternate, bundles)
            execute('first-visit', 'publish', bundles, root/'detached')
            inode = public.stat().st_ino
            rejected = subprocess.run([binary('first-visit'), 'publish-dataset', work], capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b'different dataset snapshot', rejected.stderr)
            self.assertEqual(public.stat().st_ino, inode)
            self.assertEqual({p.name:digest(p) for p in public.iterdir()}, before)
            publish_bundles(work, reuse_catalog=True)
            self.assertEqual({p.name:digest(p) for p in public.iterdir()}, before)
            reference('sample', work)
            self.verified_full_queries(work)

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
            for file in (tree, lists):
                original = file.read_bytes()
                for damage in (original[:len(original)//2],
                               original[:len(original)//2] + bytes([original[len(original)//2] ^ 1])
                               + original[len(original)//2 + 1:]):
                    with self.subTest(file=file.name, size=len(damage)):
                        file.write_bytes(damage)
                        rejected = subprocess.run([binary('first-visit'), 'publish', bundles, a/'public'],
                                                  capture_output=True)
                        self.assertNotEqual(rejected.returncode, 0)
                        publish_bundles(a, reuse_catalog=True)
                        self.assertEqual(file.read_bytes(), original)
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

    def test_legacy_sample_checkpoint_migration(self):
        environment('sample')
        # Input digests recorded by the original 128-dimensional sample preparer.
        legacy = {'block': '63077d3d021e56d0e3549b86e349abef54dbd6c7b6c106ef2ea1588c4dd6577b',
                  'row': '8d3b27072ca0b64cfff0d8fa2b64a0c1318ebf19b2bf784da671471bb7e9c96e'}
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            work = Path(tmp)
            prepare('sample', work)
            for mode, old_digest in legacy.items():
                path = work/f'native-material/0000000/{mode}.done'
                current = path.read_bytes()
                receipt = json.loads(current)
                self.assertNotEqual(receipt['input'], old_digest)
                receipt['input'] = old_digest
                path.write_text(json.dumps(receipt))
                name = next(iter(receipt['files']))
                material = path.parent/name
                original = material.read_bytes()
                material.write_bytes(original[:-1])
                rejected = subprocess.run([binary('population-owner'), work, mode], capture_output=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertEqual(read(path)['input'], old_digest)
                material.write_bytes(original)
                execute('population-owner', work, mode)
                self.assertEqual(path.read_bytes(), current)

    def test_failed_publication_preserves_previous_set(self):
        environment('sample')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            work = Path(tmp)
            prepare('sample', work)
            public, bundles = work/'public', work/'bundles'
            first, last = public/'block_base.all.bin', bundles/'block_postings.bin'
            expected, complete = first.read_bytes(), last.read_bytes()
            notes = public/'notes'
            notes.mkdir()
            (notes/'comment').write_text('retain')
            inode = public.stat().st_ino
            execute('first-visit', 'publish', bundles, public)
            self.assertEqual(public.stat().st_ino, inode)
            first.write_bytes(b'previous publication')
            rejected = subprocess.run([binary('first-visit'), 'publish', bundles, public], capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual((notes/'comment').read_text(), 'retain')
            self.assertEqual(public.stat().st_ino, inode)
            notes.rename(work/'notes')
            (public/'annotation.txt').write_text('keep')
            before = {p.name:p.read_bytes() for p in public.iterdir()}
            old_directory = public.stat().st_ino
            last.write_bytes(complete[:-1])
            rejected = subprocess.run([binary('first-visit'), 'publish', bundles, public], capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual({p.name:p.read_bytes() for p in public.iterdir()}, before)
            self.assertEqual(public.stat().st_ino, old_directory)
            last.write_bytes(complete)
            # All four manifests can be absent in a partial copy even when their pins survived.
            for method in UNIFIED_METHODS:
                (bundles/f'{method}.bin').rename(work/f'{method}.saved')
            rejected = subprocess.run([binary('first-visit'), 'publish', bundles, public], capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual({p.name:p.read_bytes() for p in public.iterdir()}, before)
            for method in UNIFIED_METHODS:
                (work/f'{method}.saved').rename(bundles/f'{method}.bin')
            execute('first-visit', 'publish', bundles, public)
            self.assertNotEqual(public.stat().st_ino, old_directory)
            self.assertEqual(first.read_bytes(), expected)
            self.assertEqual((public/'annotation.txt').read_text(), 'keep')

    def test_missing_all_unified_manifests_and_pins(self):
        environment('sample')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            work = Path(tmp)
            prepare('sample', work)
            bundles, public = work/'bundles', work/'public'
            before = {p.name:digest(p) for p in public.iterdir()}
            self.assertEqual(len(before), 33)
            inode = public.stat().st_ino
            for method in UNIFIED_METHODS:
                for ext in ('bin','pins'):
                    name = f'{method}.{ext}'
                    (bundles/name).rename(work/name)
            legacy = work/'legacy'
            legacy.mkdir()
            for name in ['anchors.bin'] + [f'{m}.{ext}' for m in METHODS for ext in ('bin','pins')]:
                shutil.copyfile(bundles/name, legacy/name)
            for source in (bundles, legacy):
                with self.subTest(source=source.name):
                    rejected = subprocess.run([binary('first-visit'), 'publish', source, public], capture_output=True)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertEqual(public.stat().st_ino, inode)
                    self.assertEqual({p.name:digest(p) for p in public.iterdir()}, before)
            historical = work/'legacy-public'
            execute('first-visit', 'publish', legacy, historical)
            self.assertEqual({p.name for p in historical.iterdir()},
                             {'anchors.bin'} | {f'{m}.{s}.bin' for m in METHODS for s in SCOPES})
            for method in UNIFIED_METHODS:
                for ext in ('bin','pins'):
                    name = f'{method}.{ext}'
                    (work/name).rename(bundles/name)
            execute('first-visit', 'publish', bundles, public)
            self.assertEqual(public.stat().st_ino, inode)


@unittest.skipUnless(os.environ.get('AUTH_GEM_MSMARCO_FIXTURE'), 'set AUTH_GEM_MSMARCO_FIXTURE to a sealed MS MARCO 128D release')
class PopulationReleaseTests(unittest.TestCase):
    def setUp(self):
        environment('msmarco128')
        self.source = Path(os.environ['AUTH_GEM_MSMARCO_FIXTURE']).resolve(strict=True)
        self.assertEqual(read(self.source/'inputs/runner.json')['dataset'], 'msmarco128')
        tmp = tempfile.TemporaryDirectory(dir=ROOT/'artifacts')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def copy_release(self, name, *, published):
        target = self.root/name
        target.mkdir()
        paths = ['inputs', 'bundles', 'native-material', 'input-bindings.json']
        if published:
            paths += ['public', 'release-files.json']
        subprocess.run(['cp', '-a', '--reflink=auto', '--', *(self.source/p for p in paths), target], check=True)
        return target

    def test_truncated_snapshot_and_signed_tree_cannot_be_sealed(self):
        work = self.copy_release('damaged', published=True)
        manifest = work/'release-files.json'
        saved = manifest.read_bytes()
        before = {p.name:digest(p) for p in (work/'public').iterdir() if p.is_file()}
        pins = (work/'bundles/block_base.pins').read_bytes()
        for name in ('inputs/offline.compact', f'bundles/document-{pins[96:128].hex()}.tree'):
            with self.subTest(material=name):
                path = work/name
                with path.open('r+b') as material:
                    material.truncate(path.stat().st_size // 2)
                manifest.unlink()
                with self.assertRaises(subprocess.CalledProcessError):
                    seal_msmarco(work)
                self.assertFalse(manifest.exists())
                manifest.write_bytes(saved)
                with self.assertRaises(subprocess.CalledProcessError):
                    seal_msmarco(work)
                self.assertEqual(manifest.read_bytes(), saved)
                with self.assertRaises(subprocess.CalledProcessError):
                    validate('msmarco128', work)
                self.assertEqual(manifest.read_bytes(), saved)
                self.assertEqual({p.name:digest(p) for p in (work/'public').iterdir() if p.is_file()}, before)
                subprocess.run(['cp','--reflink=auto','--', self.source/name, path], check=True)
        execute('first-visit', 'check-population', work)

    def test_restore_signed_publication_with_notes(self):
        backup = self.copy_release('backup', published=True)
        target = self.copy_release('restored', published=False)
        note = Path('public/notes/README.txt')
        (backup/note).parent.mkdir(exist_ok=True)
        (backup/note).write_text('archived release notes\n')
        execute('first-visit', 'publish', backup/'bundles', backup/'public')
        seal_msmarco(backup)
        release = read(backup/'release-files.json')
        self.assertIn(note.as_posix(), release)
        self.assertFalse((target/'public').exists())
        self.assertFalse((target/'release-files.json').exists())
        restore_msmarco(target, backup)
        signed = ['anchors.bin'] + [f'{m}.{s}.bin' for m in UNIFIED_METHODS for s in SCOPES]
        expected = {name:release['public/'+name]['sha256'] for name in signed}
        def installed():
            return {name:digest(target/'public'/name) for name in signed}
        self.assertEqual(installed(), expected)
        self.assertEqual((target/note).read_bytes(), (backup/note).read_bytes())
        manifest = (target/'release-files.json').read_bytes()
        self.assertEqual(read(target/'release-files.json'), release)
        unrelated = target/'public/notes/local.txt'
        unrelated.write_text('local')
        unrelated.parent.chmod(0o700)
        inode = (target/'public').stat().st_ino
        restore_msmarco(target, backup)
        self.assertEqual((target/'public').stat().st_ino, inode)
        (target/note).unlink()
        restore_msmarco(target, backup)
        self.assertEqual((target/note).read_bytes(), (backup/note).read_bytes())
        self.assertEqual(unrelated.parent.stat().st_mode & 0o777, 0o700)
        inode = (target/'public').stat().st_ino
        (target/note).write_text('different local notes')
        with self.assertRaisesRegex(ValueError, 'public/notes/README.txt'):
            restore_msmarco(target, backup)
        self.assertEqual((target/'public').stat().st_ino, inode)
        self.assertEqual((target/'release-files.json').read_bytes(), manifest)
        self.assertEqual(installed(), expected)
        self.assertEqual((target/note).read_text(), 'different local notes')
        self.assertEqual(unrelated.read_text(), 'local')

