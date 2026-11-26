"""Verify exact coverage and one-to-one correspondence with fresh origin receipts."""
import itertools
import json
import math
from .common import CODES, CONFIG, METHODS, UNIFIED_CODES, UNIFIED_METHODS, SCOPES, binary, digest, packet_names, read, require, within, write
from .run import plan_for


def check_accounting(row):
    parts = ('digest_wall_ms', 'request_encode_ms', 'server_wall_ms', 'client_wall_ms', 'orchestration_ms')
    totals = ('transaction_wall_ms', 'modeled_transfer_ms', 'modeled_e2e_ms')
    require(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                for k in parts + totals), 'invalid duration')
    bill = row['wire_parts']
    require(all(type(row[k]) is int and row[k] > 0 for k in ('request_bytes', 'response_bytes'))
            and all(type(n) is int and n >= 0 for n in bill.values()), 'invalid byte count')
    wall = sum(row[k] for k in parts)
    transfer = (row['request_bytes'] + row['response_bytes']) / 37500
    require(sum(bill.values()) == row['response_bytes'] and math.isclose(transfer, row['modeled_transfer_ms'])
            and math.isclose(wall, row['transaction_wall_ms']) and math.isclose(wall + transfer, row['modeled_e2e_ms']),
            'accounting')


def audit(dataset, work, run, *, recorded_binary=None):
    # Archived measurements can be inspected using only the shipped trust and native fixtures.
    plan = read(run / 'plan.json')
    unified = plan['label'].startswith('unified-')
    methods, codes = (UNIFIED_METHODS, UNIFIED_CODES) if unified else (METHODS, CODES)
    if recorded_binary is None:
        expected_binary = digest(binary('first-visit'))
        anchors = work / 'bundles/anchors.bin'
        pins = {m: (work / 'bundles' / (m + '.pins')).read_bytes() for m in methods}
    else:
        expected_binary = recorded_binary
        anchors = work / 'public/anchors.bin'
        published = read(work / 'publication.json')['methods']
        pins = {m: bytes.fromhex(published[m]['index'] + ''.join(published[m]['stages'])) for m in methods}
    require(all(len(value) == (160 if method == 'block_postings' else 128)
                for method, value in pins.items()), 'pin set')

    expected_plan = plan_for(dataset, plan['label'])
    if unified:
        # Earlier unified runners inherited the frozen height map for policies 0/1/2/5.
        # Their actual per-request heights are still checked below against the published pins.
        legacy_heights = plan_for(dataset, plan['label'].removeprefix('unified-'))['heights']
        if plan['heights'] == legacy_heights:
            expected_plan['heights'] = legacy_heights
    require(plan == expected_plan, 'plan order or policy changed')
    records = run / 'records'
    ident = read(records / 'identity.json')
    require(ident['binary'] == expected_binary and ident['plan'] == digest(run / 'plan.json'),
            'binary or plan identity changed')
    ms = dataset in ('msmarco128', 'msmarco1024')
    plan_refs = 'native_reference_scope' in ident
    if plan_refs:
        require(ms and ident['native_reference_scope'] == 'plan', 'unknown reference scope')
    refs = (records if plan_refs else work) / 'native-reference.jsonl'
    require(ident['native_reference'] == digest(refs) and ident['certificate_sha256'] ==
            digest(run / 'client-runtime/source.pem') and ident['owner_keys_sha256'] ==
            digest(anchors), 'reference or trust identity changed')
    lines = refs.read_bytes().splitlines()
    native = {r['query_id']: r for r in map(json.loads, lines)}
    require(len(native) == len(lines), 'duplicate native reference')
    if plan_refs:
        require(set(native) == set(plan['ids']), 'run reference coverage')
    if ms:
        mapping = read(work / 'inputs/query-rows.json')
        require(set(plan['ids']) <= set(native) <= set(range(len(mapping))), 'MS MARCO native reference coverage')
    else:
        require(set(native) == set(range(2931 if dataset == 'lotte' else 1)), 'native reference coverage')
    require(ident['threads'] == CONFIG[dataset]['threads'] and ident['network_mbps'] == 300 and
            ident['rtt_ms'] == 0 and ident['sample'] == len(plan['ids']) and
            ident['client_trust'] == 'fresh_tls_signed_manifests', 'runtime profile')
    receipts = {}
    for line in (run / 'origin/origin-receipts.jsonl').read_bytes().splitlines():
        r = json.loads(line)
        require(r['id'] not in receipts and r['tls'] == 'TLSv1.3' and not r['reused'], 'duplicate or reused TLS session')
        receipts[r['id']] = r
    count = full = warm = 0
    require({p.name for p in records.glob('q*.jsonl')} == {f'q{i:04}.jsonl' for i in plan['ids']}, 'query files')
    packets = {}
    for name in packet_names([methods[codes.index(code)] for code in plan['policies']],
                             [SCOPES[i] for i in plan['stages']]):
        path = work / 'public' / name
        require(path.is_file() and not path.is_symlink(), f'missing or invalid public packet: {name}')
        packets[name] = (path.stat().st_size, digest(path))
    cluster_pin = None
    if recorded_binary is None and not unified:
        cluster_pin = ((work / 'public/block_fast.all.bin').read_bytes()[-32:].hex()
                       if (work / 'bundles/cluster-postings-v1.directory').is_file() else None)
    for q in plan['ids']:
        missing = set(itertools.product(plan['policies'], plan['stages'], range(plan['warmups'] + plan['repeats'])))
        answers = {}
        for line in (records / f'q{q:04}.jsonl').read_bytes().splitlines():
            r = json.loads(line)
            m, stage = r['policy'], r['stage']
            code, idx = codes[methods.index(m)], SCOPES.index(stage)
            cell = (code, idx, r['round'])
            require(cell in missing and r['query_id'] == q and r['verified'] and r['reference_parity'], 'request coverage')
            missing.remove(cell)
            method_pins = pins[m]
            joint = code in (15,16) and method_pins[32:64] == method_pins[64:96]
            if recorded_binary is None and code in (15,16):
                require(joint, 'expected one signed codebook for both Block stages')
            layout = [8,8,128] if joint else [8,32,128] if code in (5,15,16) else [1,1,1]
            require(r['layout'] == layout and r['stage_methods'] == [code]*3 and r['digest_fetches'] == 1, 'route')
            require(r['cache_policy'] == 'first_visit' and r['threads'] == ident['threads'] and
                    r['cpu_affinity'] == ident['cpu_affinity'] and r['owner_documents'] == ident['owner_documents'],
                    'per-request runtime identity')
            d = r['digest']
            receipt = receipts.pop(d['id'])
            require((receipt['method'], receipt['stage'], receipt['payload_bytes']) == (m,stage,d['payload_bytes'])
                    and d['tls'] == 'TLSv1.3' and not d['session_reused'] and d['origin_verified'] and d['receipt_checked']
                    and d['stage_manifests'] == (0 if unified else 3 if idx == 3 else 1) and d.get('layout_manifests',0) == int(unified) and d['source_manifests'] == 1, 'receipt')
            require(packets[f'{m}.{stage}.bin'] == (d['payload_bytes'], d['body_sha256']), 'publication bytes')
            require(r['new_index_pin'] == method_pins[:32].hex() == native[q]['snapshot'] == ident['source'] and r['new_stage_pins'] ==
                    [method_pins[32+i*32:64+i*32].hex() if idx in (3,i) else '00'*32 for i in range(3)], 'fetched pins')
            tokens = native[q].get('query_tokens', 32)
            if ms:
                require(r['original_query_id'] == mapping[q][0] and r['query_tokens'] == tokens == mapping[q][2], 'real query identity')
            bill = r['wire_parts']
            if joint:
                phase = r['server_phases']
                require(phase['codebook_openings'] == phase['codebook_projections'] == int(idx != 2),
                        'joined codebook proof coverage')
                rerank_rows = r['real_rows'] if idx >= 2 else 0
                require(bill['similarity_table_bytes'] == 4*tokens*(phase['codebook_rows']+rerank_rows),
                        'joined codebook and rerank table sizes')
            if recorded_binary is None:
                postings = idx == 3 and (code == 16 or (code == 5 and cluster_pin is not None))
                expected_cluster = method_pins[128:].hex() if code == 16 else cluster_pin
                require(r['new_cluster_pin'] == (expected_cluster if postings else None)
                        and ('cluster_postings_bytes' in bill) == postings, 'cluster proof route')
                if postings:
                    phase = r['server_phases']
                    require(phase['cluster_postings'] and bill['cluster_postings_bytes'] > 0
                            and phase['opened_documents'] == phase['scored_documents'] <= phase['membership_documents'],
                            'cluster proof disclosure')
            check_accounting(r)
            require(r['warmup'] == (r['round'] < plan['warmups']), 'round classification')
            if idx == 3:
                require(r['execution_digest'] == native[q]['execution_digest'] and
                        r['server_phases']['candidates'] == native[q]['candidates'] and
                        r['server_phases']['ranked'] == native[q]['result_count'], 'complete search')
                full += not r['warmup']
            else:
                if 'stage_digests' in native[q]:
                    require(r['execution_digest'] == native[q]['stage_digests'][idx], 'native stage matrix')
                require(r['height'] == layout[idx] and answers.setdefault(idx, r['execution_digest']) == r['execution_digest'],
                        'authenticated matrix comparison')
                if not joint:
                    require(bill['similarity_table_bytes'] == (0 if code in (0,10) else 4*tokens*r['real_rows']), 'table encoding')
                if code in (1,2,11):
                    proofs = tokens if code in (1,11) else 1
                    require(bill['ipa_argument_bytes'] == (64 * (native[q].get('dimension', 128).bit_length()-1) + 96)*proofs and bill['aggregated_claim_bytes'] == 32*proofs, 'IPA count')
                if code in (5,15,16):
                    require(bill['projection_or_direct_opening_bytes'] > 0 and bill['ipa_argument_bytes'] > 0, 'block proof')
            warm += r['warmup']
            count += 1
        require(not missing, 'missing requests')
    require(not receipts and read(records/'status.json')['state'] == 'complete', 'orphan receipt or incomplete run')
    summary = dict(binary=ident['binary'], plan=ident['plan'], queries=len(plan['ids']), requests=count,
                   full=full, warmup=warm, formal=count-warm, matched_receipts=count)
    if recorded_binary is None:
        write(run/'audit.json', summary)
    return summary
