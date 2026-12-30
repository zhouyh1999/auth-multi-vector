"""Write a deterministic overlapping-cluster fixture and separate query plans."""
import argparse
import json
from pathlib import Path

import numpy as np


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def make(root):
    rng = np.random.default_rng(20261229)
    n, d, width, queries = 64, 8, 8, 24
    source = root / "source"
    source.mkdir(parents=True)
    reachable = [i for i in range(n) if i % 11 != 3]
    excluded = sorted(set(range(n)) - set(reachable))
    entries = [0, 0, 2, 4, 5, 6, 7]
    rows, memberships, codes, lengths = [], [], [], []
    for i in range(n):
        members = set(rng.choice(7, 2 + i % 3, replace=False).tolist())
        members.update(j for j, ep in enumerate(entries) if ep == i)
        memberships.append(sorted(members))
        domain = reachable if i in reachable else excluded
        next_id = domain[(domain.index(i) + 1) % len(domain)]
        candidates = sorted(set(domain) - {i, next_id})
        rows.append([next_id] + rng.choice(candidates, 4, replace=False).tolist() + [next_id])
        lengths.append(1 + i % 7)
        codes.extend(rng.integers(0, 15, size=lengths[-1]))
    def vectors(m):
        a = rng.normal(size=(m, d))
        return a / np.linalg.norm(a, axis=1, keepdims=True)
    np.save(source / "coarse.npy", vectors(8).astype("<f4"))
    np.save(source / "fine.npy", vectors(15).astype("<f2"))
    np.save(source / "codes.npy", np.array(codes, dtype="<i4"))
    np.save(source / "raw.npy", vectors(sum(lengths)).astype("<f2"))
    np.cumsum([0] + lengths, dtype="<u8").tofile(source / "token-offsets.u64")
    np.cumsum([0] + list(map(len, memberships)), dtype="<u8").tofile(source / "membership-offsets.u64")
    np.asarray(sum(memberships, []), dtype="<u4").tofile(source / "memberships.u32")
    np.asarray(entries + [2**32 - 1], dtype="<u4").tofile(source / "entries.u32")
    np.asarray(list(map(len, rows)), dtype="<u4").tofile(source / "degree.u32")
    np.asarray([row + [0] * (width - len(row)) for row in rows], dtype="<u4").tofile(source / "adjacency.u32")
    save(source / "runner.json", dict(dataset="synthetic", documents=n, dimension=d, tokens=sum(lengths),
                                      max_doc_tokens=max(lengths), queries=queries, degree_cap=width))
    requests = []
    for j in range(queries):
        length = 1 + j % 4
        requests.append(dict(query_id=100 + j, dimension=d, token_count=length,
                             coordinates=vectors(length).flatten().tolist() if j else [0.] * d,
                             params=dict(k=3, rerank_k=6, ef_search=9, cluster_top_t=2)))
    save(root / "queries.json", requests)
    base = dict(snapshot=str(root / "snapshot"), pins=str(root / "pins.json"), threads=4)
    save(root / "publish.json", dict(**base, source=str(source), build=dict(controls=True,
         batch_size=7, cut_policy="Exact", codebook_height=16, document_height=4, alpha=1/3, **{"lambda": .5})))
    save(root / "run.json", dict(**base, queries=str(root / "queries.json"),
         report=str(root / "requests.jsonl"), repeat=1, expected_count=queries, audit_all=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
