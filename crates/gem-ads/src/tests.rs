//! Comprehensive unit, integration, Reachable-Only, and tamper-rejection tests for `gem-ads`.

use std::collections::BTreeMap;

use gem_core::{CompactQueryV3, QueryV3, SearchParamsV3, compact_coordinates_v1};
use gem_search::SearchAccessV3;
use gem_search::compact::{
    FixedMetricTablesV3, fixed_similarity_table_v3, replay_fixed_search_v3,
};

use crate::hash::{Hash, synthetic_rerank_digest};
use crate::partition::{
    PartitionMode, UndirGraph, compute_order, compute_w09_weights, midpoint_cut_weight,
};
use crate::payload::parse_ads_payload;
use crate::reachable::{ReachableGraph, ReachableInput, RelabeledGraph};
use crate::schemes::{AdsIndex, AdsScheme, verify_ads_proof, verify_ads_vo};

/// Build a realistic multi-cluster directed GEM graph containing:
/// - 48 reachable docs across 8 clusters (including 1 empty cluster & 1 singleton cluster)
/// - 7 globally unreachable docs (isolated + cycle + in-only island) to verify Reachable-Only rule
/// - An intra-cluster disconnected doc that IS globally reachable via a cross-cluster bridge (`CamMest` check)
/// - Strictly asymmetric directed edges to verify zero reverse-edge leakage
fn make_test_graph_input() -> ReachableInput {
    let n_reach_expected = 48usize;
    let n_unreach = 7usize;
    let n_orig = n_reach_expected + n_unreach; // 55
    let nc = 8usize;

    let mut postings = vec![Vec::<u32>::new(); nc];
    let mut adj = vec![Vec::<u32>::new(); n_orig];
    let mut codes = vec![Vec::<u32>::new(); n_orig];
    let mut token_counts = vec![0u16; n_orig];
    let mut rerank_digests = vec![[0u8; 32]; n_orig];

    // Assign fine codes (2 communities: 0..24 use codes 0..16, 24..48 use codes 16..32, plus shared hub codes)
    for u in 0..n_orig {
        let base = if u < 24 {
            (u % 12) as u32
        } else if u < 48 {
            16 + ((u - 24) % 12) as u32
        } else {
            32 + (u - 48) as u32
        };
        codes[u] = vec![base, base + 1, base + 2, (u % 4) as u32];
        token_counts[u] = 4;
        rerank_digests[u] = synthetic_rerank_digest(u as u32, 4);
    }

    // Cluster memberships:
    // Cluster 0: docs 0..14 (entry = 0)
    // Cluster 1: docs 8..24 (entry = 10)
    // Cluster 2: docs 18..34 (entry = 20)
    // Cluster 3: docs 24..40 (entry = 26)
    // Cluster 4: docs 32..47 (entry = 34) + ALSO doc 47 which has NO incoming edge from cluster 4,
    //            only reached via cross-cluster bridge 15 -> 47!
    // Cluster 5: singleton [5] (entry = 5)
    // Cluster 6: empty [] (entry = None)
    // Cluster 7: docs 0..6 plus unreachable docs 48..55 (entry = 1) -> unreachable docs MUST be stripped!
    for u in 0..14u32 {
        postings[0].push(u);
    }
    for u in 8..24u32 {
        postings[1].push(u);
    }
    for u in 18..34u32 {
        postings[2].push(u);
    }
    for u in 24..40u32 {
        postings[3].push(u);
    }
    for u in 32..48u32 {
        postings[4].push(u);
    }
    postings[5].push(5);
    // Cluster 6 intentionally empty.
    for u in 0..6u32 {
        postings[7].push(u);
    }
    for u in 48..55u32 {
        postings[7].push(u); // Unreachable docs in posting list!
    }

    let cluster_entries = vec![
        Some(0),
        Some(10),
        Some(20),
        Some(26),
        Some(34),
        Some(5),
        None,
        Some(1),
    ];

    // Directed edges inside community 0 (0..24) — asymmetric directed paths + local rings
    for u in 0..24usize {
        let n1 = ((u + 1) % 24) as u32;
        let n2 = ((u + 3) % 24) as u32;
        adj[u].push(n1);
        if u % 2 == 0 {
            adj[u].push(n2);
        }
    }
    // Directed edges inside community 1 (24..47, deliberately excluding 47 from intra-cluster 4 edges!)
    for u in 24..47usize {
        let next = if u == 46 { 24 } else { u + 1 };
        adj[u].push(next as u32);
        if u % 3 == 0 {
            let jump = 24 + ((u - 24 + 5) % 23);
            if jump != u {
                adj[u].push(jump as u32);
            }
        }
    }
    // Sparse cross-community bridges, including 15 -> 47 (makes doc 47 globally reachable even
    // though it is disconnected inside cluster 4's induced subgraph!).
    adj[15].push(47);
    adj[47].push(35);
    adj[22].push(25);
    adj[30].push(4);

    // Unreachable islands 48..55:
    // - 48 <-> 49 (unreachable 2-cycle)
    // - 50 -> 51 -> 52 (unreachable chain with outgoing edge to reachable doc 2 — STILL unreachable!)
    // - 53, 54 isolated
    adj[48].push(49);
    adj[49].push(48);
    adj[50].push(51);
    adj[51].push(52);
    adj[52].push(2);

    ReachableInput {
        n_orig,
        nc,
        cluster_entries,
        postings,
        token_counts,
        codes,
        adj,
        rerank_digests,
    }
}

#[test]
fn reachable_only_rule_excludes_unreachable_and_enforces_zero_fallback_roots() {
    let input = make_test_graph_input();
    let rg = ReachableGraph::build(&input).expect("build ReachableGraph");
    assert_eq!(rg.n_orig, 55);
    assert_eq!(rg.n_reach, 48);
    assert_eq!(rg.n_excluded, 7);
    assert_eq!(rg.n_real_eps, 7); // 7 unique non-None entries (cluster 6 is None)

    // Verify all unreachable docs 48..55 are strictly excluded from V_reach and from cluster 7 postings!
    for u in 48..55u32 {
        assert!(!rg.is_orig_reachable(u));
    }
    assert_eq!(rg.postings[7].len(), 6); // Only 0..6 retained; 48..55 stripped.

    // Out-edge closure check: every neighbor of every reachable doc is in 0..n_reach.
    for u in 0..rg.n_reach {
        for &v in &rg.adj[u] {
            assert!((v as usize) < rg.n_reach);
        }
    }

    // Virtual-EP MeST must have 0 fallback roots and roots.len() == n_real_eps!
    let rel = RelabeledGraph::from_reachable_identity(&rg).unwrap();
    let vep_idx = AdsIndex::build(AdsScheme::VirtualEpMest, &rel).unwrap();
    let vstats = vep_idx.virtual_ep_stats.as_ref().unwrap();
    assert_eq!(vstats.n_real_seeds, 7);
    assert_eq!(vstats.n_fallback_roots, 0);
    assert_eq!(vstats.n_reachable, 48);
    assert_eq!(vep_idx.stats.mest_n_roots, Some(7));
    assert_eq!(vep_idx.stats.mest_fallback_roots, Some(0));

    // Single-Root MeST must also build strictly over V_reach (48 docs, 0 unreachable).
    let sr_idx = AdsIndex::build(AdsScheme::SingleRootMest, &rel).unwrap();
    assert_eq!(sr_idx.stats.n_reach, 48);
    assert_eq!(sr_idx.stats.n_excluded, 7);
}

#[test]
fn w09_weights_and_recursive_bisection_improve_cut_and_preserve_directed_adj() {
    let input = make_test_graph_input();
    let rg = ReachableGraph::build(&input).unwrap();
    let ug = UndirGraph::from_reachable(&rg);
    let weights = compute_w09_weights(&rg, &ug);
    assert_eq!(weights.len(), ug.num_edges());
    let mean_w = weights.iter().map(|&w| w as f64).sum::<f64>() / weights.len() as f64;
    assert!(
        (mean_w - 10_000.0).abs() < 250.0,
        "quantized W09 mean {} should be ~10000",
        mean_w
    );

    let ord_bis = compute_order(
        &rg,
        &PartitionMode::BuiltinW09Bisection {
            seed: 42,
            leaf_threshold: 4,
        },
    )
    .unwrap();
    let ord_rand = compute_order(&rg, &PartitionMode::Random { seed: 7 }).unwrap();
    let (cut_bis, tot) = midpoint_cut_weight(&ug, &weights, &ord_bis);
    let (cut_rand, _) = midpoint_cut_weight(&ug, &weights, &ord_rand);
    assert!(
        cut_bis < cut_rand,
        "W09 bisection cut {}/{} should beat random cut {}/{}",
        cut_bis,
        tot,
        cut_rand,
        tot
    );

    // Relabeling MUST preserve exact original directed adjacency (no reverse-edge leakage!).
    let rel = RelabeledGraph::from_reachable_with_order(&rg, &ord_bis).unwrap();
    let new_15 = rel.orig_to_new[15];
    let new_47 = rel.orig_to_new[47];
    assert!(rel.adj[new_15 as usize].contains(&new_47));
    assert!(
        !rel.adj[new_47 as usize].contains(&new_15),
        "asymmetric directed edge 15->47 must NOT gain reverse edge 47->15!"
    );
}

#[test]
fn all_eight_ads_schemes_roundtrip_with_real_gem_replay_and_tamper_rejection() {
    let input = make_test_graph_input();
    let rg = ReachableGraph::build(&input).unwrap();
    let order = compute_order(&rg, &PartitionMode::default()).unwrap();
    let rel = RelabeledGraph::from_reachable_with_order(&rg, &order).unwrap();

    // Build deterministic unit-norm-like coarse (8 x 4) and fine (36 x 4) centroids in compact i16 space.
    let dim = 4u16;
    let fine_count = 36usize;
    let mut coarse_f32 = vec![0.0f32; rel.nc * dim as usize];
    for c in 0..rel.nc {
        let ang = (c as f32) * 0.4;
        coarse_f32[c * 4] = ang.cos() * 0.5;
        coarse_f32[c * 4 + 1] = ang.sin() * 0.5;
        coarse_f32[c * 4 + 2] = 0.2;
        coarse_f32[c * 4 + 3] = 0.1;
    }
    let mut fine_f32 = vec![0.0f32; fine_count * dim as usize];
    for f in 0..fine_count {
        let ang = (f as f32) * 0.17;
        fine_f32[f * 4] = ang.cos() * 0.6;
        fine_f32[f * 4 + 1] = ang.sin() * 0.6;
        fine_f32[f * 4 + 2] = ((f % 5) as f32) * 0.05;
        fine_f32[f * 4 + 3] = 0.1;
    }
    let coarse_i16 = compact_coordinates_v1(&coarse_f32).unwrap();
    let fine_i16 = compact_coordinates_v1(&fine_f32).unwrap();

    let query = CompactQueryV3::new(QueryV3 {
        query_id: 99,
        dimension: dim,
        token_count: 2,
        coordinates: vec![0.45, 0.20, 0.15, 0.10, 0.10, 0.45, 0.20, 0.10],
        params: SearchParamsV3 {
            k: 4,
            rerank_k: 6,
            cluster_top_t: 4,
            ef_search: 8,
        },
    })
    .unwrap();

    let coarse_scores = fixed_similarity_table_v3(&query, &coarse_i16).unwrap();
    let fine_scores = fixed_similarity_table_v3(&query, &fine_i16).unwrap();
    let tables = FixedMetricTablesV3::from_complete_tables(
        &coarse_scores,
        fine_scores,
        fine_count,
        &query,
        &rel.cluster_entries,
    )
    .unwrap();

    // Run canonical deterministic GEM search directly on RelabeledGraph!
    let exec = replay_fixed_search_v3(&rel, &rel.cluster_entries, &query, &tables).unwrap();
    let sel = tables.selected_clusters();
    let (v_s, v_w, v_r) = RelabeledGraph::derive_sw_sets(&exec.component_usage);
    assert!(!v_s.is_empty());
    assert!(!v_w.is_empty());
    assert!(!v_r.is_empty());

    let r_digests_for_r: BTreeMap<u32, Hash> = v_r
        .iter()
        .map(|&u| (u, rel.rerank_digests[u as usize]))
        .collect();

    for scheme in AdsScheme::ALL {
        let idx = AdsIndex::build(scheme, &rel).unwrap();
        let (vo, p_bill) = idx.prove(&rel, sel, &v_s, &v_w, &v_r).unwrap();
        assert_eq!(p_bill.total_bytes, vo.len());
        if let Some(lb) = p_bill.lb_hash_count {
            assert!(
                p_bill.hash_count >= lb,
                "{}: hash_count {} < lb {}",
                scheme.name(),
                p_bill.hash_count,
                lb
            );
        }

        // Phase 1: Parse payload & replay GEM search on untrusted view -> must match server trace bit-exact!
        let parsed = parse_ads_payload(&vo, sel, rel.n_reach).unwrap();
        let client_exec =
            replay_fixed_search_v3(&parsed, &rel.cluster_entries, &query, &tables).unwrap();
        assert_eq!(
            client_exec.component_usage, exec.component_usage,
            "{}: replay usage mismatch",
            scheme.name()
        );
        let (c_s, c_w, c_r) = RelabeledGraph::derive_sw_sets(&client_exec.component_usage);
        assert_eq!(c_s, v_s);
        assert_eq!(c_w, v_w);
        assert_eq!(c_r, v_r);

        // Phase 2: Cryptographic ADS verification against trusted root.
        let (verified_view, v_bill) = verify_ads_proof(
            scheme,
            rel.n_reach,
            &rel.cluster_entries,
            idx.root,
            sel,
            parsed,
            &c_s,
            &c_w,
            &r_digests_for_r,
            &vo,
        )
        .unwrap_or_else(|e| panic!("{} verification failed: {}", scheme.name(), e));
        assert_eq!(v_bill.hash_count, p_bill.hash_count, "{}", scheme.name());
        for &u in &v_w {
            assert_eq!(verified_view.rerank_digest(u), Some(rel.rerank_digests[u as usize]));
            assert_eq!(verified_view.adjacency(u).unwrap(), rel.adj[u as usize].as_slice());
        }

        // Tamper test 1: Wrong trusted root must be rejected.
        let mut bad_root = idx.root;
        bad_root[0] ^= 0x01;
        assert!(
            verify_ads_vo(
                scheme,
                rel.n_reach,
                &rel.cluster_entries,
                bad_root,
                sel,
                &v_s,
                &v_w,
                &r_digests_for_r,
                &vo,
            )
            .is_err(),
            "{}: bad root accepted",
            scheme.name()
        );

        // Tamper test 2: Tampered verified R digest (simulating rerank mismatch!) must be rejected.
        let mut bad_r = r_digests_for_r.clone();
        let first_r = *bad_r.keys().next().unwrap();
        bad_r.get_mut(&first_r).unwrap()[15] ^= 0x80;
        assert!(
            verify_ads_vo(
                scheme,
                rel.n_reach,
                &rel.cluster_entries,
                idx.root,
                sel,
                &v_s,
                &v_w,
                &bad_r,
                &vo,
            )
            .is_err(),
            "{}: tampered R digest accepted",
            scheme.name()
        );

        // Tamper test 3: Trailing byte must be rejected.
        let mut trailing = vo.clone();
        trailing.push(0);
        assert!(
            verify_ads_vo(
                scheme,
                rel.n_reach,
                &rel.cluster_entries,
                idx.root,
                sel,
                &v_s,
                &v_w,
                &r_digests_for_r,
                &trailing,
            )
            .is_err(),
            "{}: trailing byte accepted",
            scheme.name()
        );

        // Tamper test 4: Truncated VO must be rejected.
        let trunc = &vo[..vo.len() - 1];
        assert!(
            verify_ads_vo(
                scheme,
                rel.n_reach,
                &rel.cluster_entries,
                idx.root,
                sel,
                &v_s,
                &v_w,
                &r_digests_for_r,
                trunc,
            )
            .is_err(),
            "{}: truncated VO accepted",
            scheme.name()
        );

        // Tamper test 5: Bit-flip across every section (postings, codes, adj, rerank, meta, hashes).
        let sample_offsets: Vec<usize> = [
            0usize,
            p_bill.postings_bytes / 2,
            p_bill.postings_bytes + 1,
            p_bill.postings_bytes + p_bill.codes_bytes + 1,
            p_bill.postings_bytes + p_bill.codes_bytes + p_bill.adj_bytes,
            vo.len().saturating_sub(p_bill.ads_hash_bytes + p_bill.meta_bytes.max(1)),
            vo.len().saturating_sub(p_bill.ads_hash_bytes),
            vo.len().saturating_sub(17),
            vo.len() - 1,
        ]
        .into_iter()
        .filter(|&o| o < vo.len())
        .collect();
        for off in sample_offsets {
            let mut mutated = vo.clone();
            mutated[off] ^= 0x01;
            let res = verify_ads_vo(
                scheme,
                rel.n_reach,
                &rel.cluster_entries,
                idx.root,
                sel,
                &v_s,
                &v_w,
                &r_digests_for_r,
                &mutated,
            );
            assert!(
                res.is_err(),
                "{}: bit-flip at offset {}/{} was NOT rejected!",
                scheme.name(),
                off,
                vo.len()
            );
        }
    }
}

#[test]
fn all_eight_schemes_handle_empty_selected_clusters_and_bridge_reached_nodes() {
    let input = make_test_graph_input();
    let rg = ReachableGraph::build(&input).unwrap();
    let rel = RelabeledGraph::from_reachable_identity(&rg).unwrap();

    // Case A: Only empty cluster 6 selected -> S = [], W = [], R = []
    let empty_r = BTreeMap::new();
    for scheme in AdsScheme::ALL {
        let idx = AdsIndex::build(scheme, &rel).unwrap();
        let (vo, _) = idx.prove(&rel, &[6], &[], &[], &[]).unwrap();
        let (view, _) = verify_ads_vo(
            scheme,
            rel.n_reach,
            &rel.cluster_entries,
            idx.root,
            &[6],
            &[],
            &[],
            &empty_r,
            &vo,
        )
        .unwrap_or_else(|e| panic!("{} failed on empty cluster: {}", scheme.name(), e));
        assert!(view.scored_docs().is_empty());
    }

    // Case B: Bridge-reached doc 47 (disconnected inside cluster 4's induced subgraph!)
    // + singleton cluster 5 (doc 5, all-known!) + unexpanded entry point (doc 26 in S \ W).
    let d15 = rel.orig_to_new[15];
    let d47 = rel.orig_to_new[47];
    let d5 = rel.orig_to_new[5];
    let d26 = rel.orig_to_new[26];
    let sel = [1u32, 3, 4, 5, 6];
    let mut v_s = vec![d5, d15, d26, d47];
    v_s.sort_unstable();
    let mut v_w = vec![d5, d15, d47]; // d26 is in S \ W and not a neighbor of {5, 15, 47}!
    v_w.sort_unstable();
    let v_r = vec![d47];
    let mut r_map = BTreeMap::new();
    r_map.insert(d47, rel.rerank_digests[d47 as usize]);

    for scheme in AdsScheme::ALL {
        let idx = AdsIndex::build(scheme, &rel).unwrap();
        let (vo, _) = idx.prove(&rel, &sel, &v_s, &v_w, &v_r).unwrap();
        let (view, _) = verify_ads_vo(
            scheme,
            rel.n_reach,
            &rel.cluster_entries,
            idx.root,
            &sel,
            &v_s,
            &v_w,
            &r_map,
            &vo,
        )
        .unwrap_or_else(|e| panic!("{} failed on bridge+unexpanded case: {}", scheme.name(), e));
        assert_eq!(view.scored_docs(), v_s.as_slice());
        assert_eq!(view.opened_w_docs(), v_w.as_slice());
    }
}

#[test]
fn exhaustive_meta_bit_flips_and_large_non_power_of_two_mht_parity() {
    use crate::hash::sha256_bytes;
    use crate::mht::CompactMht;
    use crate::partition::{load_u32_order_file, write_metis_graph, write_u32_order_file};

    // 1. Verify CompactMht::build_parallel == CompactMht::build bit-exact for non-power-of-two m = 5003.
    let m = 5003usize;
    let leaves: Vec<Hash> = (0..m)
        .map(|i| sha256_bytes(&(i as u64).to_le_bytes()))
        .collect();
    let serial = CompactMht::build(m, |i| leaves[i]);
    let parallel = CompactMht::build_parallel(m, |i| leaves[i]);
    assert_eq!(serial.root, parallel.root);
    assert_eq!(serial.internal, parallel.internal);

    // 2. Build a 300-doc multi-community graph, test ExternalOrderFile & write_metis_graph,
    //    and flip EVERY SINGLE BIT of the meta section in ProjFold, ProjDirectFold, and CamSplit!
    let n_orig = 300usize;
    let nc = 20usize;
    let mut postings = vec![Vec::<u32>::new(); nc];
    let mut adj = vec![Vec::<u32>::new(); n_orig];
    let mut codes = vec![Vec::<u32>::new(); n_orig];
    let mut token_counts = vec![4u16; n_orig];
    let mut rerank_digests = vec![[0u8; 32]; n_orig];
    let mut cluster_entries = vec![None; nc];

    for u in 0..n_orig {
        let comm = u / 15; // 20 communities of 15 docs
        postings[comm].push(u as u32);
        // Overlapping membership in adjacent cluster
        postings[(comm + 1) % nc].push(u as u32);
        if u % 15 == 0 {
            cluster_entries[comm] = Some(u as u32);
        }
        let cbase = (comm * 4) as u32;
        codes[u] = vec![cbase, cbase + 1, cbase + 2, (u % 8) as u32];
        token_counts[u] = 4;
        rerank_digests[u] = synthetic_rerank_digest(u as u32, 4);
        // Intra-community ring + sparse cross-community link
        let base = comm * 15;
        let local = u - base;
        adj[u].push((base + (local + 1) % 15) as u32);
        adj[u].push((base + (local + 3) % 15) as u32);
        if local % 5 == 0 {
            adj[u].push((((comm + 1) % nc) * 15 + (local % 15)) as u32);
        }
    }

    let input = ReachableInput {
        n_orig,
        nc,
        cluster_entries,
        postings,
        token_counts,
        codes,
        adj,
        rerank_digests,
    };
    let rg = ReachableGraph::build(&input).unwrap();
    assert_eq!(rg.n_reach, 300);

    let ug = UndirGraph::from_reachable(&rg);
    let w09 = compute_w09_weights(&rg, &ug);
    let order = compute_order(&rg, &PartitionMode::default()).unwrap();

    // Round-trip order file + METIS export in temp dir.
    let tmp = std::env::temp_dir().join("gem_ads_test_artifacts");
    std::fs::create_dir_all(&tmp).unwrap();
    let ord_path = tmp.join("test.order.u32");
    let metis_path = tmp.join("test.metis.graph");
    write_u32_order_file(&ord_path, &order).unwrap();
    write_metis_graph(&metis_path, &ug, &w09).unwrap();
    let reloaded = load_u32_order_file(&ord_path, rg.n_reach).unwrap();
    assert_eq!(reloaded, order);
    let ext_order = compute_order(&rg, &PartitionMode::ExternalOrderFile(ord_path.clone())).unwrap();
    assert_eq!(ext_order, order);
    let _ = std::fs::remove_dir_all(&tmp);

    let rel = RelabeledGraph::from_reachable_with_order(&rg, &order).unwrap();
    // Query touches 6 overlapping clusters, ~40 scored docs, ~25 W docs, ~10 R docs
    let sel = [0u32, 1, 2, 3, 4, 5];
    let mut s_set = std::collections::BTreeSet::new();
    let mut w_set = std::collections::BTreeSet::new();
    for &c in &sel {
        for (i, &u) in rel.postings[c as usize].iter().enumerate() {
            if i % 2 == 0 {
                s_set.insert(u);
                if i % 4 == 0 {
                    w_set.insert(u);
                }
            }
        }
    }
    let v_s: Vec<u32> = s_set.into_iter().collect();
    let v_w: Vec<u32> = w_set.into_iter().collect();
    let v_r: Vec<u32> = v_w.iter().copied().step_by(2).collect();
    let r_map: BTreeMap<u32, Hash> = v_r
        .iter()
        .map(|&u| (u, rel.rerank_digests[u as usize]))
        .collect();

    for scheme in [AdsScheme::ProjFold, AdsScheme::ProjDirectFold, AdsScheme::CamSplit] {
        let idx = AdsIndex::build(scheme, &rel).unwrap();
        let (vo, bill) = idx.prove(&rel, &sel, &v_s, &v_w, &v_r).unwrap();
        verify_ads_vo(
            scheme,
            rel.n_reach,
            &rel.cluster_entries,
            idx.root,
            &sel,
            &v_s,
            &v_w,
            &r_map,
            &vo,
        )
        .unwrap();
        assert!(
            bill.meta_bytes > 0,
            "{} should have non-empty meta",
            scheme.name()
        );

        let meta_start = vo.len() - bill.ads_hash_bytes - bill.meta_bytes;
        let meta_end = meta_start + bill.meta_bytes;
        for byte_idx in meta_start..meta_end {
            for bit in 0..8u8 {
                let mut mutated = vo.clone();
                mutated[byte_idx] ^= 1u8 << bit;
                let ok = verify_ads_vo(
                    scheme,
                    rel.n_reach,
                    &rel.cluster_entries,
                    idx.root,
                    &sel,
                    &v_s,
                    &v_w,
                    &r_map,
                    &mutated,
                )
                .is_ok();
                assert!(
                    !ok,
                    "{}: meta bit flip at byte {} bit {} was NOT rejected!",
                    scheme.name(),
                    byte_idx - meta_start,
                    bit
                );
            }
        }
    }
}

#[test]
fn independent_slots_preserve_duplicate_directed_rows_and_reject_bad_wire() {
    let input = ReachableInput {
        n_orig: 4,
        nc: 3,
        cluster_entries: vec![Some(0), Some(0), None],
        postings: vec![vec![0, 1, 2, 3], vec![0, 2], vec![]],
        token_counts: vec![1; 4],
        codes: vec![vec![0], vec![1], vec![2], vec![3]],
        adj: vec![vec![2, 2, 2, 2], vec![], vec![3], vec![]],
        rerank_digests: vec![[1; 32]; 4],
    };
    let g = ReachableGraph::build(&input).unwrap();
    assert_eq!(g.n_real_eps, 1);
    assert_eq!(g.reach_to_orig, [0, 2, 3]);
    let rel = RelabeledGraph::from_reachable_identity(&g).unwrap();
    assert!(
        rel.clone()
            .with_leaf_orders(vec![vec![0, 1, 2], vec![1, 1], vec![]])
            .is_err()
    );
    let rel = rel
        .with_leaf_orders(vec![vec![0, 1, 2], vec![1, 0], vec![]])
        .unwrap();
    let ads = AdsIndex::build(AdsScheme::ProjFold, &rel).unwrap();
    let (sel, s, w) = (&[0, 1][..], &[0, 1, 2][..], &[0, 1][..]);
    assert!(ads.prove(&rel, sel, &[u32::MAX], &[], &[]).is_err());
    let (vo, bill) = ads.prove(&rel, sel, s, w, &[]).unwrap();
    let verify = |wire: &[u8]| {
        verify_ads_vo(
            AdsScheme::ProjFold,
            3,
            &rel.cluster_entries,
            ads.root,
            sel,
            s,
            w,
            &BTreeMap::new(),
            wire,
        )
    };
    let (view, _) = verify(&vo).unwrap();
    assert_eq!(view.postings_for_cluster(1).unwrap(), [1, 0]);
    assert!(view.entry_member(0, 1).unwrap());
    assert_eq!(view.adjacency(0).unwrap(), [1, 1, 1, 1]);
    let mut wire = vo.clone();
    wire[3] = 4; // [0,1] also valid membership, wrong committed order
    assert!(verify(&wire).is_err());
    for corrupt in [0u8, 3, 0x81] {
        // duplicate, out of range, high padding
        let mut wire = vo.clone();
        wire[3] = corrupt;
        assert!(parse_ads_payload(&wire, sel, 3).is_err());
    }
    let mut wire = vo.clone();
    wire[bill.postings_bytes + bill.codes_bytes + 3] = 0; // alter first directed neighbor
    assert!(verify(&wire).is_err());
    for i in 0..vo.len() {
        assert!(verify(&vo[..i]).is_err());
    }
}

#[test]
fn cluster_layout_is_deterministic_and_covers_each_reachable_member_only() {
    let g = ReachableGraph::build(&make_test_graph_input()).unwrap();
    for mode in [
        crate::ClusterLayout::DocId,
        crate::ClusterLayout::W09,
        crate::ClusterLayout::ppr(0.2, 0.),
        crate::ClusterLayout::ppr(0.2, 0.5),
    ] {
        let rows = crate::build_layout(&g, mode).unwrap();
        assert_eq!(rows, crate::build_layout(&g, mode).unwrap());
        assert!(rows[4].contains(&47) && rows[6].is_empty());
        let rel = RelabeledGraph::from_reachable_identity(&g)
            .unwrap()
            .with_leaf_orders(rows)
            .unwrap();
        assert_eq!(g.adj, rel.adj);
        let idx = AdsIndex::build(AdsScheme::ProjFold, &rel).unwrap();
        let sel: Vec<_> = (0..8).collect();
        for step in 1..=8 {
            let s: Vec<_> = (0..48).step_by(step).collect();
            let w: Vec<_> = s.iter().copied().step_by(2).collect();
            let (vo, bill) = idx.prove(&rel, &sel, &s, &w, &[]).unwrap();
            let (_, checked) = verify_ads_vo(
                AdsScheme::ProjFold,
                48,
                &rel.cluster_entries,
                idx.root,
                &sel,
                &s,
                &w,
                &BTreeMap::new(),
                &vo,
            )
            .unwrap();
            let h = bill.proj.unwrap();
            assert_eq!(
                checked.hash_count,
                h.hidden_roots + h.top + h.fork_by_depth.iter().sum::<usize>()
            );
            assert_eq!(h.unfolded_h, checked.hash_count + h.fold_credit);
            assert_eq!(h.fold_credit, h.padding_credit + h.known_credit);
        }
    }
}

#[test]
fn exact_cut_matches_enumeration_and_lexicographic_ties() {
    use crate::{CutPolicy, layout::capacity_cut};
    assert_eq!(CutPolicy::default(), CutPolicy::Exact);
    for n in 2usize..=13 {
        let a = n.next_power_of_two() / 2;
        for seed in 0..9 {
            let mut edges = vec![];
            for i in 0..n {
                for j in i + 1..n {
                    // Includes disconnected graphs, zero weights, and repeated costs.
                    let w = ((i * 7 + j * 31 + i * j * seed) % (seed + 1)) as f64;
                    if w > 0. {
                        edges.push((i, j, w));
                    }
                }
            }
            let mut expected = (vec![], f64::INFINITY);
            for mask in 0..(1usize << n) {
                if mask.count_ones() as usize != a {
                    continue;
                }
                let bits: Vec<_> = (0..n).map(|u| mask & (1 << u) != 0).collect();
                let value: f64 = edges
                    .iter()
                    .filter(|&&(u, v, _)| bits[u] != bits[v])
                    .map(|e| e.2)
                    .sum();
                if value < expected.1 || (value == expected.1 && bits > expected.0) {
                    expected = (bits, value);
                }
            }
            for policy in [CutPolicy::Exact, CutPolicy::Hybrid] {
                assert_eq!(capacity_cut(n, &edges, policy).unwrap(), expected);
            }
        }
    }
    // No fixed-width mask or size cut-off in Exact. One right slot, minimal
    // weighted degree at vertex zero (the ID prefix would put 64 on the right).
    let edges: Vec<_> = (0..64).map(|i| (i, i + 1, (i + 1) as f64)).collect();
    for mode in [CutPolicy::Exact, CutPolicy::Hybrid] {
        let (left, cost) = capacity_cut(65, &edges, mode).unwrap();
        assert_eq!(cost, 1.);
        assert!(!left[0] && left[1..].iter().all(|&x| x));
    }
    assert!(capacity_cut(3, &[(0, 2, 1.), (0, 1, 1.)], CutPolicy::Exact).is_err());
    assert!(capacity_cut(3, &[(0, 2, f64::NAN)], CutPolicy::Exact).is_err());
}

#[test]
fn r4_headers_bind_each_entry_even_when_leaf_order_is_unchanged() {
    let g = ReachableGraph::build(&make_test_graph_input()).unwrap();
    let mut rel = RelabeledGraph::from_reachable_identity(&g).unwrap();
    let idx = AdsIndex::build(AdsScheme::ProjFold, &rel).unwrap();
    let (vo, _) = idx.prove(&rel, &[0], &[0], &[0], &[]).unwrap();
    let verify = |entries: &[Option<u32>]| {
        verify_ads_vo(
            AdsScheme::ProjFold,
            g.n_reach,
            entries,
            idx.root,
            &[0],
            &[0],
            &[0],
            &BTreeMap::new(),
            &vo,
        )
    };
    assert!(verify(&rel.cluster_entries).is_ok());
    rel.cluster_entries[0] = Some(1);
    assert!(verify(&rel.cluster_entries).is_err());
    assert_ne!(
        idx.root,
        AdsIndex::build(AdsScheme::ProjFold, &rel).unwrap().root
    );
    rel.cluster_entries[0] = None;
    assert!(AdsIndex::build(AdsScheme::ProjFold, &rel).is_err());
    rel.cluster_entries[0] = Some(0);
    rel.cluster_entries[6] = Some(1);
    assert!(AdsIndex::build(AdsScheme::ProjFold, &rel).is_err());
}

#[test]
fn top_and_local_tree_domains_are_distinct_in_parallel_and_serial_builds() {
    use crate::mht::CompactMht;
    for n in [3usize, 5003] {
        let leaf = |i: usize| synthetic_rerank_digest(i as u32, 3);
        let local = CompactMht::build(n, leaf);
        let top = CompactMht::build_parallel_in(true, n, leaf);
        assert_ne!(local.root, top.root);
        let slots = [0, 1, n as u32 - 1];
        let pairs: Vec<_> = slots.iter().map(|&i| (i, leaf(i as usize))).collect();
        let mut proof = vec![];
        top.prove_slots(&slots, leaf, &mut vec![], &mut vec![], &mut proof);
        let mut pos = 0;
        let root = CompactMht::verify_slots_in(
            true,
            n,
            &pairs,
            &proof,
            &mut pos,
            &mut vec![],
            &mut vec![],
        )
        .unwrap();
        assert_eq!(root, top.root);
        assert_eq!(pos, proof.len());
    }
}
