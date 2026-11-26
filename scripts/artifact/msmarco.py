"""Import the two pinned Wave16 MS MARCO indexes and align real queries by passage-task query ID."""
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import struct
import tempfile
import numpy as np

from .common import UNIFIED_METHODS, check_files, digest, execute, packet_names, read, require, write

PROFILES = {
    'msmarco128': (128, 67_162_608, 300, '4e1b6b6df0f9098a144c2ff4202343b6b01c61ad6d981290a93306c0a3c9cdf9'),
    'msmarco1024': (1024, 82_870_265, 255, '3ec7a74ec836c069d4a82d2e2949b9805c0846cac0146679b0ad373f02036230'),
}


def identity(path):
    return {'size': path.stat().st_size, 'sha256': digest(path)}


def import_msmarco(dataset, work, graph, vectors, query_map, *, public_only=False):
    dim, tokens, doc_limit, graph_hash = PROFILES[dataset]
    docs = 1_000_000
    require(all(path is not None for path in (graph, vectors, query_map)),
            'import needs --graph INDEX --vectors DATASET_ROOT --query-map query-row-mapping.json')
    inputs = work / 'inputs'
    inputs.mkdir(exist_ok=True)
    files = {}

    def install(source, name, expected=None):
        target = inputs / name
        info = identity(source)
        require(expected is None or info['sha256'] == expected, f'unexpected source: {source}')
        if target.exists():
            check_files(inputs, {name: info})
        else:
            tmp = target.with_suffix(target.suffix + '.importing')
            shutil.copyfile(source, tmp)
            require(identity(tmp) == info, f'copy changed: {name}')
            tmp.replace(target)
        files[name] = info
        return target

    def generated(name, data):
        target = inputs / name
        if target.exists():
            require(target.read_bytes() == data, f'existing input changed: {name}')
        else:
            tmp = target.with_suffix(target.suffix + '.importing')
            tmp.write_bytes(data)
            tmp.replace(target)
        files[name] = identity(target)

    install(graph, 'index.v3', graph_hash)
    mapping = read(install(query_map, 'query-row-mapping.json'))
    require(len(mapping) == 6980 and all(row['colbert_query_row'] == i for i, row in enumerate(mapping))
            and len({int(row['original_query_id']) for row in mapping}) == len(mapping), 'query mapping')
    ordering = hashlib.sha256()
    for row in mapping:
        ordering.update(struct.pack('<QII', int(row['original_query_id']), row['colbert_query_row'], row['bge_query_row']))
    require(ordering.hexdigest() == '3e2cbd2ff15221104ba128373429cfa447bd94bebbf245e2afd6c4399416c14b',
            'frozen query ID order')
    if dim == 128:
        qpath = install(vectors / 'qdata/qembs.npy', 'queries.npy',
                        '4e0817b541ee8af37a179a8d207421475430ca3d45f3f09944c772a2c3941428')
        q = np.load(qpath, mmap_mode='r')
        require(q.shape == (6980, 32, dim) and q.dtype == '<f4', 'ColBERT query shape')
        rows = [(int(r['original_query_id']), i, 32) for i, r in enumerate(mapping)]
    else:
        qpath = install(vectors / 'gem/query_vectors.npy', 'queries.npy',
                        '263ef3f2a567da2750c0bbdd955c75bef5189d1b80c15892c517549012302aed')
        q = np.load(qpath, mmap_mode='r')
        off = np.load(install(vectors / 'gem/query_offsets.npy', 'query-offsets.npy'))
        lengths = np.load(vectors / 'gem/query_lengths.npy')
        require(q.ndim == 2 and q.shape[1] == dim and q.dtype == '<f2' and len(off) == 6981
                and off[0] == 0 and off[-1] == q.shape[0] and np.array_equal(np.diff(off), lengths)
                and lengths.min() == 3 and lengths.max() == 39, 'BGE query shape')
        with install(vectors / 'gem/query_ids.tsv', 'query-ids.tsv').open() as f:
            ids = list(csv.DictReader(f, delimiter='\t'))
        require(len(ids) == len(mapping) and sorted(r['bge_query_row'] for r in mapping) == list(range(6980)),
                'BGE query mapping coverage')
        rows = []
        for r in mapping:
            i = r['bge_query_row']
            qid = int(r['original_query_id'])
            require(int(ids[i]['query_row']) == i and int(ids[i]['original_query_id']) == qid,
                    'original query ID mismatch')
            rows.append((qid, i, int(lengths[i])))
    generated('query-rows.json', json.dumps(rows).encode())
    shards, length_arrays = [], []
    first = total = i = 0
    while first < docs:
        if dim == 128:
            folder = vectors / 'docdata'
            raw = folder / f'encoding{i}_float16.npy'
            lens = np.load(folder / f'doclens{i}.npy')
        else:
            folder = vectors / 'document' / f'shard-{i}'
            raw = folder / 'vectors.npy'
            lens = np.load(folder / 'doclens.npy')
            with (folder / 'ids.jsonl').open() as f:
                count = 0
                for count, line in enumerate(f, 1):
                    row = json.loads(line)
                    require(int(row['id']) == first + count - 1 and count <= len(lens)
                            and row['vectors'] == lens[count-1], 'BGE document identity')
                require(count == len(lens), 'BGE shard IDs')
        require(lens.ndim == 1 and lens.size and np.issubdtype(lens.dtype, np.integer)
                and 0 < lens.min() and lens.max() <= doc_limit and first + len(lens) <= docs,
                'document length range')
        name = f'raw-{i:04}.npy'
        matrix = np.load(install(raw, name), mmap_mode='r')
        count = int(lens.sum())
        require(matrix.shape == (count, dim) and matrix.dtype == '<f2' and matrix.flags.c_contiguous,
                'document vector shape')
        shards.append(dict(doc_start=first, doc_end=first+len(lens), token_start=total, raw_offset=matrix.offset,
                           raw_path=name, codes_path='index.v3'))
        length_arrays.append(lens.astype('<u8', copy=False))
        first += len(lens)
        total += count
        i += 1
        print(f'{dataset} imported shard {i}: {first}/{docs} documents', flush=True)
    require(total == tokens, 'corpus token count')
    offsets = np.zeros(docs + 1, dtype='<u8')
    np.cumsum(np.concatenate(length_arrays), out=offsets[1:])
    generated('token-offsets.u64', offsets.tobytes())
    cfg = dict(dataset=dataset, documents=docs, tokens=tokens, dimension=dim, max_doc_tokens=doc_limit,
               queries=len(rows), fine='index.v3', coarse='index.v3', queries_npy='queries.npy',
               graph_dir='.', graph_origin='local-wave16', degree_cap=48, query_ids='query-rows.json', shards=shards)
    generated('runner.json', json.dumps(cfg, indent=2).encode())
    for dest in (inputs / 'input-bindings.json', work / 'input-bindings.json'):
        if dest.exists():
            require(read(dest) == files, 'input binding changed')
        else:
            write(dest, files)
    for subdir in ('imported', 'owner-private', 'checkpoints/raw', 'snapshots/raw/client', 'snapshots/raw/server',
                   'snapshots/compact/client', 'snapshots/compact/server'):
        (work / subdir).mkdir(parents=True, exist_ok=True)
    key = work / 'owner-private/owner.key'
    if not public_only and not key.is_file():
        require(not (work / 'snapshots/raw/client/trusted.json').exists() and not any((work/'checkpoints/raw').iterdir()),
                'restore the original owner key')
        with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as f:
            f.write(secrets.token_bytes(32))
            f.flush()
            os.fsync(f.fileno())


def stage_references(work, source, view, metadata):
    refs = source / 'native-reference.jsonl'
    if not refs.is_file():
        return
    trusted = bytes(read(view/'inputs/trusted.json')['expected_manifest_digest']).hex()
    existing = work/'native-reference.jsonl'
    rows = {}
    for path in ([existing] if existing.is_file() else []) + [refs]:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                q = row['query_id']
                require(type(q) is int and 0 <= q < 6980 and row['snapshot'] == trusted, 'reference identity')
                require(q not in rows or rows[q] == row, 'conflicting native references')
                rows[q] = row
    (metadata/'native-queries').mkdir()
    with (metadata/'native-reference.jsonl').open('w') as out:
        for q, row in sorted(rows.items()):
            write(metadata/f'native-queries/q{q:04}.json', row)
            out.write(json.dumps(row, separators=(',',':'))+'\n')


def restore_msmarco(work, source):
    """Validate the proposed release in isolation before installing any part of it."""
    from .data import check_msmarco_inventory, validate_msmarco_catalog
    require(not source.is_relative_to(work) and not work.is_relative_to(source), 'overlapping release restore')
    require(read(source/'input-bindings.json') == read(work/'input-bindings.json') ==
            read(work/'inputs/input-bindings.json'), 'release belongs to different inputs')
    files = read(source/'release-files.json')
    check_msmarco_inventory(files)
    managed = {'anchors.bin'} | packet_names(UNIFIED_METHODS)
    # Missing materials use same-device staging for atomic install. The validation view
    # references already verified files in place, including large preseeded shards.
    with tempfile.TemporaryDirectory(dir=work, prefix='.restore-') as tmp, tempfile.TemporaryDirectory() as view_dir:
        stage, view = Path(tmp), Path(view_dir)
        extra, metadata = stage/'extra', stage/'metadata'
        extra.mkdir()
        metadata.mkdir()
        (view/'inputs').mkdir()
        for name in ('runner.json','input-bindings.json','token-offsets.u64'):
            (view/'inputs'/name).symlink_to(work/'inputs'/name)
        pending = {}
        for name, info in files.items():
            target = work/name
            require(target.resolve() == target, f'invalid restore destination {name}')
            if name.startswith('public/'):
                relative = name.removeprefix('public/')
                if relative in managed:
                    check_files(source if (source/name).exists() else work, {name: info})
                else:
                    origin = work if target.exists() else source
                    check_files(origin, {name: info})
                    staged = extra/relative
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin/name, staged)
                    require(identity(staged) == info, f'restored public file digest {name}')
                continue
            if target.exists():
                check_files(work, {name: info})
                material = target
            else:
                original = source/name
                require(original.resolve() == original and original.is_file(), f'missing restore source {name}')
                material = stage/'materials'/name
                material.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, material)
                require(identity(material) == info, f'restored file digest {name}')
                pending[target] = material
            link = view/name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(material)
        validate_msmarco_catalog(view, files)
        stage_references(work, source, view, metadata)
        write(metadata/'release-files.json', files)

        # The artifact CLI holds its dataset lock. Keep exact undo records for the
        # short install phase. The publisher exchanges the live public directory last.
        with ExitStack() as undo:
            for new in metadata.rglob('*'):
                if new.is_file():
                    target = work/new.relative_to(metadata)
                    require(target.resolve() == target, f'invalid metadata destination {target}')
                    if target.exists():
                        require(target.is_file(), f'invalid metadata file {target}')
                        if new.read_bytes() == target.read_bytes():
                            continue
                    pending[target] = new
            for target, staged in pending.items():
                missing = []
                parent = target.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                for folder in reversed(missing):
                    folder.mkdir()
                    undo.callback(folder.rmdir)
                if target.exists():
                    saved = stage/'original'/target.relative_to(work)
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, saved)
                    staged.replace(target)
                    undo.callback(os.replace, saved, target)
                else:
                    staged.replace(target)
                    undo.callback(target.unlink)
            execute('first-visit', 'publish-dataset', work, extra)
            undo.pop_all()
