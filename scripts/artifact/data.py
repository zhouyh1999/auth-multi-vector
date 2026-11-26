"""Materialize immutable data inputs and publish owner-authenticated bundles."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

from .common import CONFIG, METHODS, SCOPES, UNIFIED_METHODS, check_files, digest, execute, packet_names, read, require, within, write

# Fixed-width bincode fields of the signed v1 directory: version, source, counts, postings root.
POSTINGS_DIRECTORY_HEADER = struct.Struct('<I32sII32s')


def catalog(dataset):
    source = within(CONFIG[dataset]['inputs'])
    return source, read(source / 'files.json')


def validate(dataset, work):
    if dataset in ('msmarco128','msmarco1024'):
        files = read(work / 'input-bindings.json')
        require(files == read(work / 'inputs/input-bindings.json'), 'input manifests disagree')
        if (work / 'release-files.json').exists():
            release = read(work / 'release-files.json')
            check_msmarco_public_names(work/'public')
            validate_msmarco_catalog(work, release)
            check_files(work, release)
        check_files(work / 'inputs', files)
        return
    source, files = catalog(dataset)
    check_files(work if dataset == 'lotte' else source, files)


def import_lotte(source, work):
    _, files = catalog('lotte')
    source = source.resolve(strict=True)
    require(not source.is_relative_to(work) and not work.is_relative_to(source), 'overlapping import')
    for name in files:
        target = work / name
        require(target.resolve() == target and target.is_relative_to(work)
                and Path(name).parts[0] in ('inputs','native-material'), f'invalid import destination: {name}')
    for name, identity in files.items():
        target = work / name
        if target.exists():
            check_files(work, {name: identity})
            continue
        original = source / name
        require(original.is_file(), f'missing import file: {original}')
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + '.importing')
        shutil.copyfile(original, tmp)
        require(tmp.stat().st_size == identity['size'] and digest(tmp) == identity['sha256'], name)
        tmp.replace(target)


def sample_inputs(work):
    source, files = catalog('sample')
    inputs = work / 'inputs'
    binding = work / 'input-bindings.json'
    if binding.exists():
        require(read(binding) == files, 'sample input changed since preparation')
    for name in ['inputs', 'imported', 'owner-private', 'checkpoints/raw', 'checkpoints/compact',
                 'snapshots/raw/client', 'snapshots/raw/server', 'snapshots/compact/client',
                 'snapshots/compact/server']:
        (work / name).mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copyfile(source / name, inputs / name)
    write(binding, files)
    shutil.copyfile(binding, inputs / binding.name)
    key = work / 'owner-private/owner.key'
    if not key.exists():
        with open(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as stream:
            stream.write(bytes([17]) * 32)
    require(key.read_bytes() == bytes([17]) * 32, 'sample owner identity')
    execute('gem-prepare', work)
    for src, dst in [('server/offline.compact', 'offline.compact'), ('client/trusted.json', 'trusted.json')]:
        shutil.copyfile(work / 'snapshots/compact' / src, inputs / dst)
    for layout in ('block', 'row'):
        execute('population-owner', work, layout)


def has_layout_catalog(bundles, method):
    # Cheap preflight. The publisher validates the stored trees and lists against their signed roots.
    release = bundles / f'{method}.bin'
    pins = bundles / f'{method}.pins'
    if not release.is_file() or not pins.is_file():
        return False
    roots = pins.read_bytes()
    expected = 160 if method == 'block_postings' else 128
    if len(roots) != expected or not (bundles / f'document-{roots[96:128].hex()}.tree').is_file():
        return False
    if method in ('block_base', 'block_postings'):
        joint = roots[32:64]
        if joint != roots[64:96] or not (bundles / f'codebook-{joint.hex()}.bin').is_file():
            return False
    if method != 'block_postings':
        return True
    posting_root = roots[128:160]
    directory = bundles / 'cluster-postings-v1.directory'
    if not directory.is_file() or not (bundles / f'cluster-postings-{posting_root.hex()}.bin').is_file():
        return False
    with directory.open('rb') as stream:
        header = stream.read(POSTINGS_DIRECTORY_HEADER.size)
    if len(header) != POSTINGS_DIRECTORY_HEADER.size:
        return False
    version, source, _, _, root = POSTINGS_DIRECTORY_HEADER.unpack(header)
    return version == 1 and source == roots[:32] and root == posting_root


def publish_bundles(work, *, reuse_catalog=False):
    bundles = work / 'bundles'
    bundles.mkdir(exist_ok=True)
    if reuse_catalog and all(has_layout_catalog(bundles, name) for name in UNIFIED_METHODS):
        try:
            execute('first-visit', 'publish-dataset', work)
            return
        except subprocess.CalledProcessError:
            # A partially copied release can have all filenames but fail its signature or material digest.
            pass
    execute('bundle-owner', work, bundles)
    execute('first-visit', 'publish-dataset', work)


def prepare(dataset, work):
    validate(dataset, work)
    if dataset in ('msmarco128','msmarco1024'):
        if (work / 'release-files.json').is_file():
            require(all(has_layout_catalog(work / 'bundles', m) for m in UNIFIED_METHODS), 'incomplete MS MARCO release')
            return
        execute('gem-prepare', work)
        for src,dst in [('server/offline.compact','offline.compact'), ('client/trusted.json','trusted.json')]:
            target = work / 'inputs' / dst
            tmp = target.with_suffix('.installing')
            shutil.copyfile(work / 'snapshots/compact' / src, tmp)
            tmp.replace(target)
        for layout in ('block','row'):
            execute('population-owner', work, layout)
        publish_bundles(work, reuse_catalog=True)
        seal_msmarco(work)
        return
    if dataset == 'sample':
        sample_inputs(work)
    publish_bundles(work)
    if dataset == 'lotte':
        fixture = within(CONFIG['paths']['fixtures'])
        for f in (fixture / 'public').iterdir():
            current = work / 'public' / f.name
            if f.name == 'block_fast.all.bin':
                # The original source and three stage manifests precede the new directory pin.
                packet = current.read_bytes()
                require(len(packet) == f.stat().st_size + 32 and packet[:-32] == f.read_bytes(),
                        'block publication does not extend the frozen manifests')
            else:
                require(digest(f) == digest(current), f'publication mismatch: {f.name}')
        shutil.copyfile(fixture / 'native-reference.jsonl', work / 'native-reference.jsonl')


def check_msmarco_public_names(public):
    # A loose legacy packet would also be visible to origin even if absent from the catalog.
    legacy = packet_names(METHODS)
    current = {'anchors.bin'} | packet_names(UNIFIED_METHODS)
    for entry in public.iterdir():
        require(entry.name not in legacy, f'reserved public filename: {entry.name}')
        if entry.name in current:
            require(entry.is_file() and not entry.is_symlink(), f'invalid public packet: {entry.name}')


def seal_msmarco(work):
    check_msmarco_public_names(work/'public')
    require(all(has_layout_catalog(work / 'bundles', m) for m in UNIFIED_METHODS), 'incomplete layout')
    execute('first-visit', 'check-population', work)
    outputs = [work / 'inputs/offline.compact', work / 'inputs/trusted.json']
    for name in ('native-material','bundles','public'):
        outputs.extend(p for p in (work/name).rglob('*') if p.is_file())
    catalog = {str(p.relative_to(work)): {'size': p.stat().st_size, 'sha256': digest(p)} for p in sorted(outputs)}
    validate_msmarco_catalog(work, catalog, material_checked=True)
    write(work / 'release-files.json', catalog)


def check_msmarco_inventory(catalog):
    required = {'inputs/trusted.json', 'inputs/offline.compact', 'bundles/anchors.bin',
                'public/anchors.bin', 'bundles/cluster-postings-v1.directory'}
    allowed_public = {'anchors.bin'} | packet_names(UNIFIED_METHODS)
    reserved = allowed_public | packet_names(METHODS)
    for name in catalog:
        path = Path(name)
        require(path.as_posix() == name and not path.is_absolute() and '..' not in path.parts
                and (name in ('inputs/trusted.json','inputs/offline.compact')
                     or (len(path.parts) >= 2 and path.parts[0] in ('native-material','bundles','public'))),
                f'invalid release path {name}')
        if path.parts[0] == 'public' and path.parts[1] in reserved:
            require(len(path.parts) == 2 and path.name in allowed_public, f'reserved public filename: {name}')
    required.update(f'native-material/global-h{h}-r{r}.{ext}' for h,r in ((1,0), (1,1), (128,1))
                    for ext in ('auth','tree'))
    required.update(f'bundles/{m}.{ext}' for m in METHODS + UNIFIED_METHODS for ext in ('bin','pins'))
    require(required <= catalog.keys(), f'missing release material: {sorted(required - catalog.keys())}')
    require(catalog['public/anchors.bin'] == catalog['bundles/anchors.bin'], 'published anchors differ')
    for m in UNIFIED_METHODS:
        require(all(catalog.get(f'public/{m}.{s}.bin') == catalog[f'bundles/{m}.bin'] for s in SCOPES),
                f'incomplete or different public layout: {m}')


def validate_msmarco_catalog(work, catalog, *, material_checked=False):
    import numpy as np
    check_msmarco_inventory(catalog)
    if not material_checked:
        execute('first-visit', 'check-population', work)
    config = read(work/'inputs/runner.json')
    dim = config['dimension']
    offsets = np.fromfile(work/'inputs/token-offsets.u64', dtype='<u8')
    lengths = np.diff(offsets)
    require(len(lengths) == config['documents'] and offsets[-1] == config['tokens'], 'release document coverage')
    for shard in config['shards']:
        start, end = shard['doc_start'], shard['doc_end']
        rows = int(offsets[end] - offsets[start])
        blocks = int(((lengths[start:end]+127)//128).sum())
        folder = f'native-material/{start:07}'
        sizes = {'points-1.bin': 32*rows, 'points-128.bin': 32*blocks, 'fixed-i16.bin': 2*dim*rows}
        sizes.update({f'leaves-{layout}.bin': 32*(end-start) for layout in ('1','128','raw')})
        receipts = {}
        for marker in ('row.done','block.done'):
            require(f'{folder}/{marker}' in catalog, 'missing shard receipt')
            info = read(work/folder/marker)['files']
            row_outputs = {'points-1.bin', 'leaves-1.bin'}
            expected = row_outputs if marker == 'row.done' else sizes.keys() - row_outputs
            require(info.keys() == expected, f'shard receipt outputs {start}/{marker}')
            receipts.update(info)
        require(sizes.keys() == receipts.keys(), f'shard coverage {start}')
        for name, size in sizes.items():
            require(catalog[f'{folder}/{name}'] == {'size':size, 'sha256':receipts[name]}, f'shard material {start}/{name}')
    pins = [(work/'bundles'/f'{name}.pins').read_bytes() for name in UNIFIED_METHODS]
    source = bytes(read(work/'inputs/trusted.json')['expected_manifest_digest'])
    require(all(p[:32] == source for p in pins) and len({p[96:128] for p in pins}) == 4
            and pins[2][32:96] == pins[3][32:96], 'source identity or shared Block codebook')
    materials = {f'bundles/document-{p[96:128].hex()}.tree' for p in pins}
    materials.update(f'bundles/book-rows-{root.hex()}.bin' for root in (pins[1][32:64], pins[1][64:96]))
    materials.update((f'bundles/codebook-{pins[2][32:64].hex()}.bin',
                      f'bundles/cluster-postings-{pins[3][128:].hex()}.bin'))
    require(materials <= catalog.keys(), f'missing catalog files: {sorted(materials - catalog.keys())}')


def reference(dataset, work, plan=None):
    if dataset in ('msmarco128','msmarco1024'):
        from .run import plan_for
        ids = plan_for(dataset, plan or 'unified-smoke')['ids']
        execute('gem-reference', work, '--ids', ','.join(map(str,ids)))
        return
    execute('gem-reference', work, *(['--compare-frozen'] if dataset == 'lotte' else []))
    if dataset == 'sample':
        row = read(work / 'native-reference.jsonl')
        expected = read(within(CONFIG['sample']['inputs']) / 'expected.json')
        for hit in row['ranking']:
            hit['distance'] = int(hit['distance'])
        require(all(row[key] == value for key, value in expected.items()), 'sample ranking or candidates')
    else:
        frozen = within(CONFIG['paths']['fixtures']) / 'native-reference.jsonl'
        from itertools import zip_longest
        with (work / 'recomputed-reference.jsonl').open('rb') as actual, frozen.open('rb') as golden:
            count = 0
            for output, original in zip_longest(actual,golden):
                require(output and original, 'reference coverage')
                a,g = json.loads(output),json.loads(original)
                require(all(a[k] == v for k,v in g.items()), f"native mismatch at query {g['query_id']}")
                count += 1
            require(count == 2931, 'frozen query coverage')
