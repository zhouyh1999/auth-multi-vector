"""Recheck the paired v1/v2 LoTTE evidence with Python's standard library."""
import argparse
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("block_base", "block_postings")
METRICS = ("measured_e2e_ms", "server_wall_ms", "client_wall_ms", "measured_tcp_ms",
           "transaction_wall_ms", "modeled_e2e_ms", "response_bytes")


def check_git_sources(revision, registry):
    listing = subprocess.check_output(["git", "-C", ROOT, "ls-tree", "-r", revision, "--", "crates", "scripts"])
    files = {}
    for line in listing.decode().splitlines():
        entry, name = line.split("\t")
        if name.endswith((".rs", ".py")):
            files[name] = entry.split()[2]
    assert set(files) == set(registry), "benchmarked source inventory"
    data = subprocess.check_output(["git", "-C", ROOT, "cat-file", "--batch"],
                                   input=("\n".join(files.values())+"\n").encode())
    blobs = BytesIO(data)
    for name, oid in files.items():
        entry, kind, length = blobs.readline().split()
        assert entry.decode() == oid and kind == b"blob"
        assert hashlib.sha256(blobs.read(int(length))).hexdigest() == registry[name], name
        assert blobs.read(1) == b"\n"
    return len(files)


def audit_calibration(archive, ids):
    pilots = json.loads(gzip.decompress(archive.read("height-calibration.json.gz")))
    means = {}
    queries = pilots["initial"]["queries"]
    assert len(set(queries)) == 8 and set(queries) <= set(ids)
    for name, heights in [("initial", [8, 16, 32, 64]), ("refined", [2, 4, 6, 8, 12, 16])]:
        batch = pilots[name]
        assert batch["queries"] == queries
        receipts = {r["id"]: r for r in batch["receipts"]}
        cells = {}
        for r in batch["rows"]:
            key = (r["variant"], r["query_id"], r["round"])
            assert key not in cells and r["verified"] and r["reference_parity"]
            assert r["pilot_scope"] == "books" and r["group"] == "calibration"
            receipt = receipts.pop(r["digest"]["id"])
            assert receipt["tls"] == "TLSv1.3" and not receipt["reused"] and r["digest"]["receipt_checked"]
            cells[key] = r["modeled_e2e_ms"]
        assert not receipts and len(cells) == len(heights) * len(queries) * 3
        means[name] = {h: statistics.mean(cells[h, q, repeat] for q in queries for repeat in range(3))
                       for h in heights}
        assert min(heights, key=means[name].get) == batch["selection"]["height"] == 8
    return means, queries


def summarize_pairs(pairs, ids, tuning_queries, historical_rows, method):
    assert len(pairs) == len(ids) == 512
    first = pairs[ids[0]]
    wire_deltas = {key: first["new"]["wire_parts"][key] - value
                   for key, value in first["old"]["wire_parts"].items()}
    assert wire_deltas["row_or_block_commitment_bytes"] == (32768 // 8 - 32768 // 32) * 32
    assert wire_deltas["similarity_table_bytes"] == wire_deltas["merkle_or_other_auth_path_bytes"] == 0
    assert wire_deltas.get("cluster_postings_bytes", 0) == 0
    assert sum(wire_deltas.values()) == 93259

    for pair in pairs.values():
        old, new = pair["old"], pair["new"]
        assert old["request_bytes"] == new["request_bytes"]
        assert old["wire_parts"].keys() == new["wire_parts"].keys() == wire_deltas.keys()
        assert all(new["wire_parts"][k] - old["wire_parts"][k] == v for k, v in wire_deltas.items())
        for key in ("candidates", "ranked", "selected_clusters", "opened_documents",
                    "membership_documents", "scored_documents"):
            assert old["server_phases"][key] == new["server_phases"][key]

    means = {side: {k: statistics.mean(pairs[q][side][k] for q in ids) for k in METRICS}
             for side in ("old", "new")}
    delta = [pairs[q]["old"]["measured_e2e_ms"] - pairs[q]["new"]["measured_e2e_ms"] for q in ids]
    held_out = [d for q, d in zip(ids, delta) if q not in tuning_queries]
    rng = random.Random(20261125)
    draws = sorted(sum(rng.choices(delta, k=len(ids))) / len(ids) for _ in range(5000))
    p95 = {}
    for side in ("old", "new"):
        observations = [pairs[q][side]["measured_e2e_ms"] for q in ids]
        p95[side] = statistics.quantiles(observations, n=100, method="inclusive")[94]
    mean_saved = statistics.mean(delta)
    return {
        "means": means,
        "mean_saved_ms": mean_saved,
        "percent_saved": 100 * mean_saved / means["old"]["measured_e2e_ms"],
        "wins": sum(v > 0 for v in delta),
        "ties": delta.count(0),
        "paired_95_ms": [draws[124], draws[4874]],
        "added_response_bytes": sum(wire_deltas.values()),
        "wire_deltas_bytes": wire_deltas,
        "previously_published_modeled_ms": statistics.mean(historical_rows[q, method]["modeled_e2e_ms"] for q in ids),
        "p95_ms": p95,
        "excluding_eight_tuning_queries": {
            "queries": len(held_out),
            "mean_saved_ms": statistics.mean(held_out),
            "wins": sum(d > 0 for d in held_out),
        },
    }


def verify_previous_publication(archive, history, ids):
    payload = archive.read("previous-prefix512.zip")
    assert hashlib.sha256(payload).hexdigest() == history["archive_sha256"]
    extracted = {(row["query_id"], row["method"]): row for row in history["rows"]}
    assert len(extracted) == len(ids) * len(METHODS)
    with zipfile.ZipFile(BytesIO(payload)) as previous:
        assert json.loads(previous.read("records/identity.json")) == history["identity"]
        assert json.loads(previous.read("plan.json"))["ids"] == ids
        for q in ids:
            records = {row["method"]: row for row in map(json.loads, previous.read(f"records/q{q:04}.jsonl").splitlines())}
            for method in METHODS:
                row = records[method]
                subset = extracted[q, method]
                assert subset == {k: row[k] for k in subset}
        for method in METHODS:
            for suffix in (".pins", ".all.bin"):
                filename = method + suffix
                assert previous.read("publication/" + filename) == archive.read("old/public/" + filename)
    return extracted


def audit(packet):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions enabled")
    with zipfile.ZipFile(packet) as z:
        assert z.testzip() is None, "damaged archive"
        read = lambda n: json.loads(z.read(n))
        lines = lambda n: list(map(json.loads, z.read(n).splitlines()))
        refs = {r["query_id"]: r for r in lines("native-reference.jsonl")}
        ids = json.loads((ROOT/"tests/fixtures/lotte/full-plan.json").read_bytes())["ids"][:512]
        assert len(set(ids)) == 512 and set(ids) == set(refs)
        frozen = (ROOT / "tests/fixtures/lotte/native-reference.jsonl").read_bytes()
        native_identity = hashlib.sha256(frozen).hexdigest()
        golden = {r["query_id"]: r for r in map(json.loads, frozen.splitlines())}
        assert all(refs[q] == golden[q] for q in ids)
        independent = read("checks/independent-native.json")
        assert independent["reference_sha256"] == hashlib.sha256((ROOT / "results/native/lotte-reference.jsonl.gz").read_bytes()).hexdigest()
        assert independent["result"]["native_queries"] == 2931
        assert independent["result"]["runs"] == [{"plan": "unified-prefix512", "queries": 512, "matched_records": 1024}] * 2
        calibration, tuning_queries = audit_calibration(z, ids)
        order = read("order.json")
        orders = Counter(tuple(row) for row in order)
        assert len(orders) == 24 and max(orders.values())-min(orders.values()) == 1
        assert all(sum(row.index(i)<row.index(j) for row in order)==256 for i in range(4) for j in range(i+1,4))
        history = read("history.json")
        old_rows = verify_previous_publication(z, history, ids)
        host = read("host.json")
        methods = {m:{} for m in METHODS}
        manifests = {}
        ids_tls = set()
        source_counts = {}
        for side_index, side in enumerate(("old","new")):
            get = lambda n: z.read(f"{side}/{n}")
            plan = json.loads(get("plan.json"))
            ident = json.loads(get("records/identity.json"))
            assert ident["plan"] == hashlib.sha256(get("plan.json")).hexdigest()
            assert ident["native_reference"] == native_identity
            assert ident["certificate_sha256"] == hashlib.sha256(get("client-runtime/source.pem")).hexdigest()
            assert ident["owner_keys_sha256"] == hashlib.sha256(get("public/anchors.bin")).hexdigest()
            assert all(ident[k]==history["identity"][k] for k in
                       ("native_reference","source","owner_keys_sha256","owner_documents","threads","cpu_affinity","network_mbps","rtt_ms","client_trust"))
            assert ident["threads"] == 16 and ident["owner_documents"] == 2_428_854
            assert plan["ids"] == ids and plan["policies"] == [15,16] and plan["stages"] == [3]
            assert (plan["warmups"],plan["repeats"]) == (0,1)
            assert json.loads(get("records/status.json")) == {"completed":512,"state":"complete","total":512}
            source_counts[side]=check_git_sources(host[side+"_commit"],json.loads(get("unmodified-source.json")))
            receipts={r["id"]:r for r in lines(f"{side}/origin/origin-receipts.jsonl")}
            assert len(receipts)==1024
            for m in (*METHODS,"raw_unified","vida_per_token_unified"):
                manifests[side,m] = (get(f"public/{m}.pins"),hashlib.sha256(get(f"public/{m}.all.bin")).hexdigest())
            for index, q in enumerate(ids):
                rows = lines(f"{side}/records/q{q:04}.jsonl")
                assert len(rows)==2 and {r["method"] for r in rows}==set(METHODS)
                for r in rows:
                    m=r["method"]
                    ref=refs[q]
                    assert r["query_id"]==q and r["policy"]==m and r["round"]==0 and not r["warmup"]
                    assert r["scope"]=="query_e2e" and r["stage"]=="all" and r["verified"] and r["reference_parity"]
                    assert r["execution_digest"]==ref["execution_digest"]==old_rows[q,m]["execution_digest"]
                    ph=r["server_phases"]
                    assert ph["candidates"]==ref["candidates"]==1024 and ph["ranked"]==ref["result_count"]==100
                    assert r["real_rows"]==ref["rerank_tokens"]
                    assert r["position"]==order[index].index(2*side_index+METHODS.index(m))
                    assert r["cpu_affinity"] == "0-15" and r["threads"] == 16
                    assert r["layout"] == ([8,32,128] if side=="old" else [8,8,128])
                    assert r["stage_methods"]==[15+METHODS.index(m)]*3
                    pins, manifest=manifests[side,m]
                    assert r["new_index_pin"]==pins[:32].hex()==ref["snapshot"]
                    assert r["new_stage_pins"]==[pins[k:k+32].hex() for k in (32,64,96)]
                    assert (pins[32:64]==pins[64:96])==(side=="new")
                    postings=m=="block_postings"
                    assert len(pins)==(160 if postings else 128) and ph["cluster_postings"]==postings
                    assert r["new_cluster_pin"]==(pins[128:].hex() if postings else None)
                    bill=r["wire_parts"]
                    assert ("cluster_postings_bytes" in bill)==postings and sum(bill.values())==r["response_bytes"]
                    assert bill["similarity_table_bytes"] == 4 * 32 * (4096 + 32768 + ref["rerank_tokens"])
                    assert bill["projection_or_direct_opening_bytes"]==128*32*(3 if side=="old" else 2)
                    if side=="new":
                        assert ph["codebook_openings"]==ph["codebook_projections"]==1 and ph["codebook_rows"]==4096+32768
                    else:
                        assert (r["response_bytes"],r["request_bytes"])==(old_rows[q,m]["response_bytes"],old_rows[q,m]["request_bytes"])
                    d=r["digest"]
                    assert d["id"] not in ids_tls
                    ids_tls.add(d["id"])
                    receipt=receipts.pop(d["id"])
                    assert r["digest_fetches"]==1 and d["receipt_checked"] and d["origin_verified"] and not d["session_reused"]
                    assert d["body_sha256"]==manifest and d["tls"]=="TLSv1.3" and d["layout_manifests"]==1
                    assert (receipt["method"],receipt["stage"],receipt["tls"],receipt["reused"],receipt["payload_bytes"])==(m,"all","TLSv1.3",False,d["payload_bytes"])
                    assert (r["received_request_bytes"],r["received_reply_bytes"])==(r["request_bytes"],r["response_bytes"])
                    assert abs(r["modeled_transfer_ms"]-(r["request_bytes"]+r["response_bytes"])/37500)<1e-6
                    assert abs(r["modeled_e2e_ms"] - r["transaction_wall_ms"] - r["modeled_transfer_ms"]) < 1e-6
                    assert abs(r["measured_e2e_ms"]-r["transaction_wall_ms"]-r["measured_tcp_ms"])<1e-6
                    assert r["measured_tcp_ms"]>=r["modeled_transfer_ms"]-.01
                    methods[m].setdefault(q,{})[side]=r
            assert not receipts
        for m in METHODS:
            a,b=manifests["old",m],manifests["new",m]
            assert a[0][96:]==b[0][96:] and a[0][:32]==b[0][:32] and a[1]!=b[1]
        assert manifests["new",METHODS[0]][0][32:96]==manifests["new",METHODS[1]][0][32:96]
        for m in ("raw_unified","vida_per_token_unified"):
            assert manifests["old",m]==manifests["new",m]
        assert len(ids_tls)==2048
        samples=lines("socket.jsonl")
        assert samples
        checks={t:read(f"checks/{t}-audit.json") for t in ("smoke","sample")}
        catalog=read("checks/validate-data.json")
        assert catalog["passed"] and catalog["catalog_files"]==900
        assert catalog["catalog_sha256"]==hashlib.sha256((ROOT/"dataset/lotte/files.json").read_bytes()).hexdigest()
        assert checks["sample"]["matched_receipts"]==16 and checks["smoke"]["matched_receipts"]==32
        plan_review=read("checks/plan-review.json")
        metadata = read("checks/plan-sources.json")
        for filename, expected_hash in metadata["files"].items():
            original = subprocess.check_output(["git", "-C", ROOT, "show", f"{metadata['commit']}:{filename}"])
            assert hashlib.sha256(original).hexdigest() == expected_hash
        assert plan_review["heights"]=={"10":[1,1,1],"11":[1,1,1],"15":[8,8,128],"16":[8,8,128]}
        assert plan_review["previous_metadata"]=={"sample":checks["sample"],"lotte":checks["smoke"]}
        assert plan_review["fresh_metadata"]["matched_receipts"]==16
        assert b"Ran 6 tests" in z.read("checks/plan-review.log")
        rejected={r["layout"]:len(r["rejected"]) for r in read("checks/sample-rejections.json")["layouts"]}
        assert rejected["block_base"]==23 and rejected["block_postings"]==25
        rust=re.findall(rb"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;",z.read("checks/rust-tests.log"))
        assert rust
        counts=list(map(sum,zip(*(tuple(map(int,row)) for row in rust))))
        extended=sum(sum(map(int,re.findall(rb"test result: ok\. (\d+) passed;",z.read(f"checks/{pkg}-extended.log")))) for pkg in ("gem-auth-scheme-v3","gem-matrix-proof"))
        assert counts[1]==0 and extended==3 and b"Ran 6 tests" in z.read("checks/regression.log")
        for name in ("v2-client-v1-release","v1-client-v2-release","v2-client-v1-response","v1-client-v2-response"):
            assert re.search(rb"unified (layout binding|request layout)",z.read(f"checks/{name}.log"))
        crossed = read("checks/cross-layouts.json")
        assert len(crossed) == 8
        for side, foreign in (("old", "new"), ("new", "old")):
            for method in METHODS:
                for suffix, reason in ((".all.bin", "unified layout binding"), (".response", "response coverage")):
                    filename = method + suffix
                    case = crossed[side + "/" + filename]
                    incoming = z.read(f"checks/cross-fixtures/{foreign}/{filename}")
                    assert case["exit"] != 0 and case["reason"] == reason
                    assert case["sha256"] == hashlib.sha256(incoming).hexdigest()
                    assert incoming != z.read(f"checks/cross-fixtures/{side}/{filename}")

    comparison = {m: summarize_pairs(pairs, ids, tuning_queries, old_rows, m)
                  for m, pairs in methods.items()}
    return dict(queries=512,transactions=2048,matched_tls_receipts=len(ids_tls),host=host,source_files_verified=source_counts,
                other_runner_samples=sum(bool(x["other"]) for x in samples),total_socket_samples=len(samples),sample_rejections=rejected,
                cargo_default=counts,extended_passed=extended,python_tests=6,sample_requests=16,lotte_smoke_requests=32,
                fresh_v2_plan_requests=plan_review["fresh_metadata"]["matched_receipts"],
                per_layout_cross_version_rejections=len(crossed),
                plan_metadata_commit=metadata["commit"],
                height_calibration_mean_ms=calibration,
                lotte_input_files_verified=catalog["catalog_files"],
                input_archive_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),comparison=comparison)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=json.dumps(audit(args.packet),indent=2)+"\n"
    if args.output:
        args.output.write_bytes(result.encode())
    else:
        print(result,end="")
