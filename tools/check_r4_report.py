"""Regression cases for an R4 four-layout report. No input files are modified."""
import json
import sys
from pathlib import Path

from summarize_integrated import summarize


def audit(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    result = summarize(rows)
    if set(result["layouts"]) != {f"{k}/{v}" for k in ("ep", "uniform", "w09", "docid")
                                  for v in ("warm", "cold")}:
        raise ValueError("need a full four-layout report")
    rejected = {}

    def reject(name, trial, expected):
        try:
            summarize(trial)
        except ValueError as err:
            if expected not in str(err):
                raise
            rejected[name] = str(err)
            return
        raise AssertionError(f"accepted {name}")

    def change(label, fields, value, error, once=False):
        # Hold the whole layout constant internally. This catches scripts
        # which only compare repeats and miss cross-layout differences.
        trial = []
        changed = False
        for row in rows:
            if row["layout"] == label and not (once and changed):
                row = json.loads(json.dumps(row))
                obj = row
                for key in fields[:-1]:
                    obj = obj[key]
                obj[fields[-1]] = value
                changed = True
            trial.append(row)
        reject(label + "." + ".".join(fields), trial, error)

    reject("missing", rows[1:], "incomplete")
    reject("duplicate", rows + rows[:1], "duplicate trial")
    reject("failed", [dict(rows[0], ok=False)] + rows[1:], "failed request")
    for key, altered in (("alpha", .21), ("tolerance", 1e-9), ("max_iterations", 9000)):
        change("uniform", ["build", "cluster_layout", "Ppr", key], altered,
               "different PPR parameters")
    for label, weight in (("uniform", .25), ("ep", 0.)):
        change(label, ["build", "cluster_layout", "Ppr", "lambda"], weight, "lambda")
    change("docid", ["build", "cluster_layout"], "W09", "label")
    change("w09", ["build", "cluster_layout"], "DocId", "label")
    change("ep", ["build", "cluster_layout"], "DocId", "label")
    policy = result["builds"]["ep"]["cut_policy"]
    change("uniform", ["build", "cut_policy"], "Hybrid" if policy == "Exact" else "Exact",
           "different data")
    change("ep", ["pin"], "other", "mixed snapshots", once=True)
    change("uniform", ["protocol_version"], 3, "R4 protocol")
    change("ep", ["threads"], 999, "different data")
    change("uniform", ["params", "ef_search"], 99, "changed across trials")
    change("ep", ["result", "graph", "proj", "known_credit"], 9999, "fold credits")
    for segment in ("joint_block", "document_block"):
        change("ep", ["result", segment, "total_wire_bytes"], 0, "segment lengths")
    return {"accepted": result["requests"], "rejected": rejected}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
