"""Validate a gem-integrated JSONL report, then average repeats within each query."""
import argparse
import json
from collections import defaultdict
from math import ceil
from statistics import fmean


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stats(values):
    values = sorted(values)
    return {"mean": fmean(values), "p50": values[ceil(len(values) * .50) - 1],
            "p95": values[ceil(len(values) * .95) - 1], "min": values[0], "max": values[-1]}


def summarize(rows):
    signatures, snapshots, expected = {}, {}, None
    samples = defaultdict(dict)
    for n, row in enumerate(rows, start=1):
        require(row["ok"], f"failed request at row {n}: {row.get('error')}")
        q, layout, visit, repeat = (row[k] for k in ("query_id", "layout", "visit", "repeat"))
        result = row["result"]
        graph, proof = result["graph"], result["graph"]["proj"]
        wire = result["wire_bytes"]
        require(sum(wire.values()) == result["vo_bytes"], f"wire byte count at row {n}")
        require(graph["ads_hash_bytes"] == graph["hash_count"] * 32, f"digest count at row {n}")
        require(proof["top"] + proof["hidden_roots"] + sum(proof["fork_by_depth"])
                == graph["hash_count"] == proof["unfolded_h"] - proof["fold_credit"],
                f"fold accounting at row {n}")
        signature = (row["query_digest"], result["trace_digest"], result["fixed_cover_digest"],
                     result["ranked_integer_orig"], result["top_k"])
        require(signatures.setdefault(q, signature) == signature, f"query {q} changed across trials")
        require(snapshots.setdefault(layout, row["pin"]) == row["pin"], "mixed snapshots")
        conditions = (row["archive"], row["threads"], row["build"]["codebook_block_height"],
                      row["build"]["rerank_spec"], row["trial_count"], row["query_count"],
                      sorted(row["layout_set"]))
        if expected is None:
            expected = conditions
        require(expected == conditions, "different data, resources or trial plans")
        bucket = samples[layout, visit, q]
        require(repeat not in bucket, "duplicate trial")
        bucket[repeat] = {
            "vo_bytes": result["vo_bytes"], "graph_bytes": graph["total_bytes"],
            "postings_bytes": graph["postings_bytes"], "hashes": graph["hash_count"],
            "fixed_cover_hashes": proof["fixed_cover_h"], "fold_credit": proof["fold_credit"],
            "joint_wire_bytes": wire["joint_block"], "document_wire_bytes": wire["document_block"],
            "prove_ms": result["prove_ns"] / 1e6, "verify_ms": result["verify_ns"] / 1e6,
            "encode_ms": result["encode_ns"] / 1e6, "decode_ms": result["decode_ns"] / 1e6,
        }
    require(expected is not None, "empty report")
    repeats, count, layouts = expected[-3:]
    require(len(signatures) == count and sorted(snapshots) == layouts, "incomplete queries or layouts")
    require(len(samples) == len(layouts) * 2 * count, "incomplete visit pairs")
    first_group = next(iter(samples.values()))
    metrics = list(next(iter(first_group.values())))
    means = {}
    for layout in layouts:
        for visit in ("cold", "warm"):
            for q in sorted(signatures):
                bucket = samples[layout, visit, q]
                require(sorted(bucket) == list(range(repeats)), f"incomplete repeats {q}")
                means[layout, visit, q] = {k: fmean(v[k] for v in bucket.values()) for k in metrics}
    summary = {"queries": count, "trials_per_query": repeats, "archive": expected[0],
               "requests": len(samples) * repeats, "layouts": {}, "paired_ep_minus_control": {}}
    for layout in layouts:
        for visit in ("cold", "warm"):
            name = f"{layout}/{visit}"
            summary["layouts"][name] = {
                k: stats(means[layout, visit, q][k] for q in signatures) for k in metrics
            }
            if "ep" in layouts and layout != "ep":
                summary["paired_ep_minus_control"][name] = {
                    k: stats(means["ep", visit, q][k] - means[layout, visit, q][k] for q in signatures)
                    for k in metrics
                }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl")
    parser.add_argument("summary")
    args = parser.parse_args()
    with open(args.jsonl, encoding="utf-8") as src:
        summary = summarize(json.loads(line) for line in src)
    with open(args.summary, "x", encoding="utf-8") as dst:
        json.dump(summary, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(f"Queries {summary['queries']}, verified requests {summary['requests']}")
