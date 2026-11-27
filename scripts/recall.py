#!/usr/bin/env python3
"""Measure query-only GEM recall against the project's exact MaxSim Top-400 files."""
import argparse
import csv
import json
import random
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np

from artifact.common import CONFIG, ROOT, binary, digest, environment, output, read, require, write


def integers(value):
    try:
        return tuple(int(part) for part in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected comma-separated integers') from exc


def settings_for(k, requested):
    if requested is None:
        proposed = [(t, 1024, 1024) for t in (2, 4, 8, 16)]
        proposed += [(4, ef, 1024) for ef in (2048, 4096)]
        proposed += [(4, 2048, r) for r in (256, 512, 2048) if r >= k]
        requested = proposed
    require(len(set(requested)) == len(requested), 'duplicate setting')
    settings = []
    for values in requested:
        require(len(values) == 3, 'each --setting needs T,EF,RERANK')
        t, ef, rerank = values
        require(0 < t <= 2**32-1 and 0 < k <= rerank <= ef <= 2**32-1,
                'expected T > 0 and K <= RERANK <= EF for every setting')
        settings.append(dict(cluster_top_t=t, ef_search=ef, rerank_k=rerank, k=k))
    return settings


def select_rows(args, count):
    if args.rows is not None:
        require(args.rows and len(set(args.rows)) == len(args.rows)
                and all(0 <= row < count for row in args.rows), 'invalid or duplicate query rows')
        return 'rows', list(args.rows)
    if args.all or args.prefix is not None:
        size = count if args.all else args.prefix
        require(0 < size <= count, 'invalid prefix size')
        return ('all' if args.all else 'prefix'), list(range(size))
    size = min(256, count) if args.sample is None else args.sample
    require(0 < size <= count, 'invalid sample size')
    return 'sample', sorted(random.Random(args.seed).sample(range(count), size))


def ground_truth(path, dataset, work, cfg, k):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].item())
        rows, ids, encoder, documents = (archive[key] for key in
                                        ('query_rows', 'query_ids', 'encoder_rows', 'document_ids'))
    n = cfg['queries']
    canonical = np.arange(n)
    require(cfg['dataset'] == dataset and meta['dataset'] == ('lotte128' if dataset == 'lotte' else dataset)
            and meta['documents'] == cfg['documents'] and meta['queries'] == n, 'GT corpus mismatch')
    require(all(np.issubdtype(col.dtype, np.integer) for col in (rows, ids, encoder, documents))
            and np.array_equal(rows, canonical) and ids.shape == encoder.shape == (n,)
            and len(np.unique(ids)) == len(np.unique(encoder)) == n, 'invalid GT query identities')
    if dataset == 'lotte':
        expected_ids, expected_encoder = canonical, canonical
    else:
        mapping = np.asarray(read(work / 'inputs/query-rows.json'))
        require(mapping.shape == (n, 3), 'invalid GEM query mapping')
        expected_ids, expected_encoder = mapping[:, 0], mapping[:, 1]
    require(np.array_equal(ids, expected_ids) and np.array_equal(encoder, expected_encoder),
            'GT original query IDs or encoder rows differ from GEM inputs')
    require(documents.shape == (n, meta['k']) and 0 < k <= meta['k']
            and np.all((documents >= 0) & (documents < cfg['documents'])), 'invalid GT document IDs or K')
    require(not np.any(np.diff(np.sort(documents, axis=1), axis=1) == 0), 'duplicate GT document IDs')
    return ids, encoder, documents


def score_row(record, gold, k, corpus_size, rerank_k):
    ids = record['document_ids']
    candidates = record['candidate_count']
    require(type(candidates) is int and 0 <= candidates <= min(rerank_k, corpus_size)
            and len(ids) == min(k, candidates) and len(set(ids)) == len(ids)
            and all(type(doc) is int and 0 <= doc < corpus_size for doc in ids), 'invalid GEM ranking')
    return {at: len(truth.intersection(ids[:at])) for at, truth in gold.items()}


def evaluate(args):
    dataset = 'lotte' if args.dataset == 'lotte128' else args.dataset
    work = (args.work or (ROOT / CONFIG[dataset]['work'])).resolve(strict=True)
    gt = args.gt.resolve(strict=True)
    cfg = read(work / 'inputs/runner.json')
    require(1 <= args.k <= 400, 'K must be between 1 and 400')
    cutoffs = sorted({k for k in (10, 50, 100, args.k) if k <= args.k}) if args.at is None else sorted(args.at)
    require(cutoffs and len(set(cutoffs)) == len(cutoffs) and 0 < cutoffs[0] <= cutoffs[-1] <= args.k,
            'recall cutoffs must be unique and between 1 and K')
    settings = settings_for(args.k, args.setting)
    selection, rows = select_rows(args, cfg['queries'])
    ids, encoder, documents = ground_truth(gt, dataset, work, cfg, args.k)
    environment(dataset)
    executable = binary('gem-recall')
    run = output(Path(CONFIG['paths']['results']) / dataset / ('recall-' + uuid.uuid4().hex), 'results')
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.recall-', dir=run.parent) as tmp:
        stage = Path(tmp) / 'run'
        stage.mkdir()
        plan = dict(dataset=dataset, query_rows=rows, settings=settings, recall_at=cutoffs, selection=selection,
                    gt_sha256=digest(gt), binary_sha256=digest(executable))
        if selection == 'sample':
            plan['seed'] = args.seed
        write(stage / 'plan.json', plan)
        totals = [[0] * len(cutoffs) for _ in settings]
        with subprocess.Popen([executable, work, stage / 'plan.json'], stdout=subprocess.PIPE, text=True) as process:
            try:
                first = process.stdout.readline()
                require(first, 'GEM did not return an index identity')
                identity = json.loads(first)
                require(all(identity[key] == cfg[key] for key in ('dataset', 'queries', 'documents', 'dimension')),
                        'GEM index identity differs from GT inputs')
                write(stage / 'index.json', identity)
                with (stage / 'per-query.jsonl').open('w', encoding='utf-8') as out:
                    for row in rows:
                        gold = {at: set(documents[row, :at]) for at in cutoffs}
                        for i, setting in enumerate(settings):
                            line = process.stdout.readline()
                            require(line, f'missing GEM result for query row {row}, setting {i}')
                            record = json.loads(line)
                            require((record['query_row'], record['setting']) == (row, i), 'GEM result coverage')
                            hits = score_row(record, gold, args.k, cfg['documents'], setting['rerank_k'])
                            record.update(original_query_id=int(ids[row]), encoder_row=int(encoder[row]), hits_at=hits)
                            out.write(json.dumps(record, separators=(',', ':')) + '\n')
                            for j, at in enumerate(cutoffs):
                                totals[i][j] += hits[at]
                require(not process.stdout.readline() and process.wait() == 0, 'GEM sweep did not finish cleanly')
            except BaseException:
                process.kill()
                raise
        with (stage / 'summary.csv').open('w', newline='', encoding='utf-8') as out:
            writer = csv.DictWriter(out, fieldnames=['setting', 'cluster_top_t', 'ef_search', 'rerank_k', 'k',
                                                     'recall_at', 'queries', 'hits', 'mean_recall'])
            writer.writeheader()
            for i, setting in enumerate(settings):
                for at, hits in zip(cutoffs, totals[i]):
                    writer.writerow(dict(setting, setting=i, recall_at=at, queries=len(rows),
                                         hits=hits, mean_recall=hits / (at * len(rows))))
        stage.rename(run)
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('lotte', 'lotte128', 'msmarco128', 'msmarco1024'), required=True)
    p.add_argument('--gt', type=Path, required=True, help='exact Top-400 NPZ for this dataset')
    p.add_argument('--work', type=Path, help='read-only prepared dataset with inputs/ (default from config.toml)')
    p.add_argument('--k', type=int, default=100, help='number of documents returned')
    p.add_argument('--at', type=integers, help='recall cutoffs, e.g. 10,50,100')
    p.add_argument('--setting', action='append', type=integers, metavar='T,EF,RERANK',
                   help='repeat for each search setting; otherwise use the documented sweep')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--rows', type=integers, help='comma-separated canonical query row numbers')
    group.add_argument('--sample', type=int, help='sample without replacement (default 256)')
    group.add_argument('--prefix', type=int, help='first N canonical query rows')
    group.add_argument('--all', action='store_true', help='all canonical query rows')
    p.add_argument('--seed', type=int, default=42, help='seed for random query selection')
    args = p.parse_args()
    try:
        print(evaluate(args))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f'{p.prog}: {exc}\n')


if __name__ == '__main__':
    main()
