//! Unified ADS schemes built over `RelabeledGraph`:
//! 1. `ProjFold` (primary): 1-tree cluster-projected neighbor aggregation + folded known-subtree compression
//! 2. `ProjDirectFold`: single-hash direct-tail variant of `ProjFold`
//! 3. `CamSplit`: 2-tree per cluster (S-tree + W-tree joined) with Fold optimization
//! 4. `CamDual`: 1-tree per cluster with per-node inner neighbor sub-MHT `T_u`
//! 5. `GlobalSplit`: global postings MHT + global S-MHT + global W-MHT
//! 6. `VirtualEpMest`: Reachable-Only Virtual-Root MeST (0 fallback roots) + global postings MHT
//! 7. `SingleRootMest`: Reachable-Only Single-Root MeST + global postings MHT
//! 8. `CamMest`: per-cluster local Reachable-Only MeST (`P_c ∩ V_reach`) + top cluster MHT

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{AdsError, AdsResult};
use crate::fold::{
    FoldDemand, FoldForest, FoldOffer, FoldSolverScratch, build_hid_from_known, emit_fold_tree,
    fill_need_bottom_up, max_known_ancestor, read_fold_tree, recompute_all_known,
};
use crate::hash::{
    BitReader, BitWriter, Hash, NIL, TAG_CAM_MEST_ROOT, TAG_CLUSTER_ROOT, TAG_DUAL_LEAF,
    TAG_DUAL_TAIL, TAG_GLOBAL_ROOT, TAG_GLOBAL_SPLIT_JOIN, TAG_MEST_FLAT_JOIN, TAG_MEST_FLAT_TAIL,
    TAG_MEST_LEAF, TAG_PROJ_LEAF, TAG_PROJ_TAIL, TAG_SELF_TAIL, TAG_SPLIT_JOIN, get_hash,
    get_varint, hash_cluster_header, hash_dual_nleaf, hash_flat_nbrs, hash_node, hash_proj_b,
    hash_proj_direct_tail, leaf_mest_flat, put_hash, put_varint, sha256_bytes,
};
use crate::mest::{PtrTree, VirtualEpStats, compute_directed_affinity_weights, verify_ptr_mest};
use crate::mht::CompactMht;
use crate::payload::{
    AdsBill, ParsedAdsPayload, VerifiedGraphView, encode_ads_payload, make_bill,
    merge_and_check_rerank_digests, parse_ads_payload,
};
use crate::reachable::RelabeledGraph;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdsScheme {
    ProjFold,
    ProjDirectFold,
    CamSplit,
    CamDual,
    GlobalSplit,
    VirtualEpMest,
    SingleRootMest,
    CamMest,
}

impl AdsScheme {
    pub const ALL: [AdsScheme; 8] = [
        AdsScheme::ProjFold,
        AdsScheme::ProjDirectFold,
        AdsScheme::CamSplit,
        AdsScheme::CamDual,
        AdsScheme::GlobalSplit,
        AdsScheme::VirtualEpMest,
        AdsScheme::SingleRootMest,
        AdsScheme::CamMest,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::ProjFold => "Proj-Fold",
            Self::ProjDirectFold => "Proj-Direct-Fold",
            Self::CamSplit => "CAM-Split-Fold",
            Self::CamDual => "CAM-Dual",
            Self::GlobalSplit => "Global-Split",
            Self::VirtualEpMest => "Virtual-EP-MeST",
            Self::SingleRootMest => "Single-Root-MeST",
            Self::CamMest => "CAM-MeST",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "proj-fold" | "proj_fold" | "projfold" => Some(Self::ProjFold),
            "proj-direct-fold" | "proj_direct_fold" | "projdirectfold" => {
                Some(Self::ProjDirectFold)
            }
            "cam-split" | "cam_split" | "cam-split-fold" | "camsplit" => Some(Self::CamSplit),
            "cam-dual" | "cam_dual" | "camdual" => Some(Self::CamDual),
            "global-split" | "global_split" | "globalsplit" => Some(Self::GlobalSplit),
            "virtual-ep-mest" | "virtual_ep_mest" | "virtualepmest" => Some(Self::VirtualEpMest),
            "single-root-mest" | "single_root_mest" | "singlerootmest" => {
                Some(Self::SingleRootMest)
            }
            "cam-mest" | "cam_mest" | "cammest" => Some(Self::CamMest),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdsBuildStats {
    pub scheme: AdsScheme,
    pub n_orig: usize,
    pub n_reach: usize,
    pub n_excluded: usize,
    pub n_real_eps: usize,
    pub nc: usize,
    pub build_secs: f64,
    pub estimated_ads_bytes: usize,
    pub mest_n_roots: Option<usize>,
    pub mest_fallback_roots: Option<usize>,
}

/// Unified ADS index supporting all 8 schemes under one root commitment & proving interface.
pub struct AdsIndex {
    pub scheme: AdsScheme,
    pub root: Hash,
    pub stats: AdsBuildStats,
    pub virtual_ep_stats: Option<VirtualEpStats>,
    inner: AdsIndexInner,
}

enum AdsIndexInner {
    Proj(ProjIndex),
    CamSplit(CamSplitIndex),
    CamDual(CamDualIndex),
    GlobalSplit(GlobalSplitIndex),
    GlobalMest(GlobalMestIndex),
    CamMest(CamMestIndex),
}

impl AdsIndex {
    pub fn build(scheme: AdsScheme, graph: &RelabeledGraph) -> AdsResult<Self> {
        if matches!(scheme, AdsScheme::ProjFold | AdsScheme::ProjDirectFold)
            && (graph.cluster_entries.len() != graph.postings.len()
                || graph.cluster_entries.iter().zip(&graph.postings).any(
                    |(entry, pl)| match entry {
                        Some(u) => !pl.contains(u),
                        None => !pl.is_empty(),
                    },
                ))
        {
            return Err(AdsError::InvalidInput("entry and posting disagree".into()));
        }
        let t0 = Instant::now();
        let (root, inner, est_bytes, mest_n_roots, mest_fb, vep_stats) = match scheme {
            AdsScheme::ProjFold => {
                let idx = ProjIndex::build(graph, false);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::Proj(idx), mem, None, None, None)
            }
            AdsScheme::ProjDirectFold => {
                let idx = ProjIndex::build(graph, true);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::Proj(idx), mem, None, None, None)
            }
            AdsScheme::CamSplit => {
                let idx = CamSplitIndex::build(graph);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::CamSplit(idx), mem, None, None, None)
            }
            AdsScheme::CamDual => {
                let idx = CamDualIndex::build(graph);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::CamDual(idx), mem, None, None, None)
            }
            AdsScheme::GlobalSplit => {
                let idx = GlobalSplitIndex::build(graph);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::GlobalSplit(idx), mem, None, None, None)
            }
            AdsScheme::VirtualEpMest => {
                let (idx, vstats) = GlobalMestIndex::build_virtual_ep(graph)?;
                let r = idx.root;
                let mem = idx.estimated_bytes();
                let nr = idx.mest.n_roots;
                let fb = vstats.n_fallback_roots;
                (
                    r,
                    AdsIndexInner::GlobalMest(idx),
                    mem,
                    Some(nr),
                    Some(fb),
                    Some(vstats),
                )
            }
            AdsScheme::SingleRootMest => {
                let idx = GlobalMestIndex::build_single_root(graph);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                let nr = idx.mest.n_roots;
                (
                    r,
                    AdsIndexInner::GlobalMest(idx),
                    mem,
                    Some(nr),
                    Some(0),
                    None,
                )
            }
            AdsScheme::CamMest => {
                let idx = CamMestIndex::build(graph);
                let r = idx.root;
                let mem = idx.estimated_bytes();
                (r, AdsIndexInner::CamMest(idx), mem, None, Some(0), None)
            }
        };

        let stats = AdsBuildStats {
            scheme,
            n_orig: graph.n_orig,
            n_reach: graph.n_reach,
            n_excluded: graph.n_excluded,
            n_real_eps: graph.n_real_eps,
            nc: graph.nc,
            build_secs: graph.hash_build_secs + t0.elapsed().as_secs_f64(),
            estimated_ads_bytes: est_bytes,
            mest_n_roots,
            mest_fallback_roots: mest_fb,
        };

        Ok(Self {
            scheme,
            root,
            stats,
            virtual_ep_stats: vep_stats,
            inner,
        })
    }

    /// Generate a canonical ADS Verification Object for `(selected_clusters, v_s, v_w, v_r)`.
    /// All input slices must be strictly sorted ascending in `new_id` space, with `v_r ⊆ v_w ⊆ v_s`.
    pub fn prove(
        &self,
        graph: &RelabeledGraph,
        selected_clusters: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        v_r: &[u32],
    ) -> AdsResult<(Vec<u8>, AdsBill)> {
        let t_start = Instant::now();
        let mut vo = Vec::with_capacity(4096);
        let offsets = encode_ads_payload(graph, selected_clusters, v_s, v_w, v_r, &mut vo)?;

        let mut proj = None;
        let (b_meta, hash_count, lb_hash) = match &self.inner {
            AdsIndexInner::Proj(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo, &mut proj)?
            }
            AdsIndexInner::CamSplit(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo)?
            }
            AdsIndexInner::CamDual(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo)?
            }
            AdsIndexInner::GlobalSplit(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo)?
            }
            AdsIndexInner::GlobalMest(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo)?
            }
            AdsIndexInner::CamMest(idx) => {
                idx.prove(graph, selected_clusters, v_s, v_w, &mut vo)?
            }
        };

        let mut bill = make_bill(
            offsets,
            b_meta,
            vo.len(),
            hash_count,
            lb_hash,
            Some(t_start),
            None,
        );
        bill.proj = proj;
        Ok((vo, bill))
    }
}

/// Phase 2 of ADS verification: cryptographically authenticate `parsed` (previously decoded by
/// `parse_ads_payload` and replayed through `replay_fixed_search_v3`) against `trusted_root`.
#[allow(clippy::too_many_arguments)]
pub fn verify_ads_proof(
    scheme: AdsScheme,
    n_reach: usize,
    entries: &[Option<u32>],
    trusted_root: Hash,
    selected_clusters: &[u32],
    parsed: ParsedAdsPayload,
    expected_s: &[u32],
    expected_w: &[u32],
    rerank_digests_for_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
) -> AdsResult<(VerifiedGraphView, AdsBill)> {
    let t_start = Instant::now();
    let nc = entries.len();
    if parsed.selected_clusters.as_slice() != selected_clusters
        || selected_clusters.iter().any(|&c| c as usize >= nc)
    {
        return Err(AdsError::VerificationFailed(
            "selected_clusters mismatch between parsed payload and verifier".into(),
        ));
    }
    let combined_r =
        merge_and_check_rerank_digests(&parsed, expected_s, expected_w, rerank_digests_for_r)?;

    let mut pos = parsed.ads_tail_offset;
    let (got_root, b_meta, hash_count) = match scheme {
        AdsScheme::ProjFold => verify_proj(
            false,
            n_reach,
            entries,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::ProjDirectFold => verify_proj(
            true,
            n_reach,
            entries,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::CamSplit => verify_cam_split(
            n_reach,
            nc,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::CamDual => verify_cam_dual(
            n_reach,
            nc,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::GlobalSplit => verify_global_split(
            n_reach,
            nc,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::VirtualEpMest | AdsScheme::SingleRootMest => verify_global_mest(
            n_reach,
            nc,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
        AdsScheme::CamMest => verify_cam_mest(
            n_reach,
            nc,
            selected_clusters,
            &parsed,
            &combined_r,
            vo,
            &mut pos,
        )?,
    };

    if got_root != trusted_root {
        return Err(AdsError::VerificationFailed(format!(
            "{} root mismatch",
            scheme.name()
        )));
    }
    if pos != vo.len() {
        return Err(AdsError::MalformedProof(format!(
            "{} trailing bytes: consumed {} of {}",
            scheme.name(),
            pos,
            vo.len()
        )));
    }

    let bill = make_bill(
        parsed.section_offsets,
        b_meta,
        vo.len(),
        hash_count,
        None,
        None,
        Some(t_start),
    );
    Ok((VerifiedGraphView::from_verified(parsed, combined_r), bill))
}

/// Convenience one-shot verifier (calls `parse_ads_payload` then `verify_ads_proof`).
#[allow(clippy::too_many_arguments)]
pub fn verify_ads_vo(
    scheme: AdsScheme,
    n_reach: usize,
    entries: &[Option<u32>],
    trusted_root: Hash,
    selected_clusters: &[u32],
    expected_s: &[u32],
    expected_w: &[u32],
    rerank_digests_for_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
) -> AdsResult<(VerifiedGraphView, AdsBill)> {
    let parsed = parse_ads_payload(vo, selected_clusters, n_reach)?;
    verify_ads_proof(
        scheme,
        n_reach,
        entries,
        trusted_root,
        selected_clusters,
        parsed,
        expected_s,
        expected_w,
        rerank_digests_for_r,
        vo,
    )
}

// =========================================================================
// Shared Helper: Cluster Occurrence Scan & Density Ranking
// =========================================================================

struct ClusterScan {
    cl_lens: Vec<usize>,
    hit_s: Vec<u32>,
    hit_w: Vec<u32>,
    s_hits_ci: Vec<Vec<(u32, u32)>>,
    w_hits_ci: Vec<Vec<(u32, u32)>>,
    occ_cnt: Vec<u32>,
}

fn scan_selected_clusters<'a, F>(
    ns: usize,
    n_reach: usize,
    is_s: &[bool],
    is_w: &[bool],
    posting_of: F,
) -> ClusterScan
where
    F: Fn(usize) -> &'a [u32],
{
    let mut cl_lens = Vec::with_capacity(ns);
    let mut hit_s = Vec::with_capacity(ns);
    let mut hit_w = Vec::with_capacity(ns);
    let mut s_hits_ci = Vec::with_capacity(ns);
    let mut w_hits_ci = Vec::with_capacity(ns);
    let mut occ_cnt = vec![0u32; n_reach];

    for ci in 0..ns {
        let pl = posting_of(ci);
        cl_lens.push(pl.len());
        let mut sh = Vec::new();
        let mut wh = Vec::new();
        for (sl, &u) in pl.iter().enumerate() {
            let ui = u as usize;
            if is_s[ui] {
                sh.push((sl as u32, u));
                occ_cnt[ui] += 1;
                if is_w[ui] {
                    wh.push((sl as u32, u));
                }
            }
        }
        hit_s.push(sh.len() as u32);
        hit_w.push(wh.len() as u32);
        s_hits_ci.push(sh);
        w_hits_ci.push(wh);
    }

    ClusterScan {
        cl_lens,
        hit_s,
        hit_w,
        s_hits_ci,
        w_hits_ci,
        occ_cnt,
    }
}

fn self_tails_vec(graph: &RelabeledGraph) -> Vec<Hash> {
    (0..graph.n_reach)
        .into_par_iter()
        .map(|u| hash_node(TAG_SELF_TAIL, &graph.a_h[u], &graph.rerank_digests[u]))
        .collect()
}

// =========================================================================
// 1 & 2. PROJ-FOLD & PROJ-DIRECT-FOLD
// =========================================================================

struct ProjIndex {
    direct: bool,
    leaves: Vec<Vec<Hash>>,
    tails: Vec<Vec<Hash>>,
    trees: Vec<CompactMht>,
    cl_roots: Vec<Hash>,
    top_tree: CompactMht,
    root: Hash,
}

impl ProjIndex {
    fn build(graph: &RelabeledGraph, direct: bool) -> Self {
        let n = graph.n_reach;
        let nc = graph.nc;
        let self_tails = if direct {
            Vec::new()
        } else {
            self_tails_vec(graph)
        };

        let per_cluster: Vec<(Vec<Hash>, Vec<Hash>, CompactMht, Hash)> = (0..nc)
            .into_par_iter()
            .map_init(
                || (vec![0u32; n], 0u32, Vec::with_capacity(2048), Vec::with_capacity(64)),
                |(in_c, ep, sha_sc, qbuf), c| {
                    let pl = &graph.postings[c];
                    let m = pl.len();
                    if m == 0 {
                        return (
                            Vec::new(),
                            Vec::new(),
                            CompactMht::build(0, |_| NIL),
                            hash_cluster_header(
                                c as u32,
                                graph.cluster_entries[c],
                                &graph.p_h[c],
                                &NIL,
                            ),
                        );
                    }
                    *ep = ep.wrapping_add(1);
                    if *ep == 0 {
                        in_c.fill(0);
                        *ep = 1;
                    }
                    let tag = *ep;
                    for &u in pl {
                        in_c[u as usize] = tag;
                    }

                    let mut leaves = Vec::with_capacity(m);
                    let mut tails = Vec::with_capacity(m);
                    for &u in pl {
                        let ui = u as usize;
                        let tail = if !direct {
                            let bh = hash_proj_b(
                                c as u32,
                                u,
                                &graph.adj[ui],
                                in_c,
                                tag,
                                &graph.s_h,
                                sha_sc,
                                qbuf,
                            );
                            hash_node(TAG_PROJ_TAIL, &self_tails[ui], &bh)
                        } else {
                            hash_proj_direct_tail(
                                c as u32,
                                u,
                                &graph.a_h[ui],
                                &graph.rerank_digests[ui],
                                &graph.adj[ui],
                                in_c,
                                tag,
                                &graph.s_h,
                                sha_sc,
                                qbuf,
                            )
                        };
                        let leaf = hash_node(TAG_PROJ_LEAF, &graph.s_h[ui], &tail);
                        tails.push(tail);
                        leaves.push(leaf);
                    }
                    let mt = CompactMht::build(m, |sl| leaves[sl]);
                    let rc = hash_cluster_header(
                        c as u32,
                        graph.cluster_entries[c],
                        &graph.p_h[c],
                        &mt.root,
                    );
                    (leaves, tails, mt, rc)
                },
            )
            .collect();

        let mut leaves = Vec::with_capacity(nc);
        let mut tails = Vec::with_capacity(nc);
        let mut trees = Vec::with_capacity(nc);
        let mut cl_roots = Vec::with_capacity(nc);
        for (l, t, mt, rc) in per_cluster {
            leaves.push(l);
            tails.push(t);
            trees.push(mt);
            cl_roots.push(rc);
        }

        let top_tree = CompactMht::build_parallel_in(true, nc, |c| cl_roots[c]);
        let root = top_tree.root;
        Self {
            direct,
            leaves,
            tails,
            trees,
            cl_roots,
            top_tree,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        let sum_mc: usize = self.leaves.iter().map(Vec::len).sum();
        let np_int: usize = self.trees.iter().map(CompactMht::nonpad_internal_count).sum();
        let top_np = self.top_tree.nonpad_internal_count();
        (2 * sum_mc + np_int + self.cl_roots.len() + top_np) * 32
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
        counts: &mut Option<crate::payload::ProjCounts>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let n = graph.n_reach;
        let ns = sel.len();
        let mut is_s = vec![false; n];
        let mut is_w = vec![false; n];
        for &u in v_s {
            is_s[u as usize] = true;
        }
        for &u in v_w {
            is_w[u as usize] = true;
        }

        let scan = scan_selected_clusters(ns, n, &is_s, &is_w, |ci| {
            &graph.postings[sel[ci] as usize]
        });

        // Analyze W occurrences: determine unblocked (known) slots and covered S\W neighbors.
        let mut cl_tag = vec![0u32; n];
        let mut q_seen = vec![0u32; n];
        let mut ep = 0u32;

        let mut known_slots_ci = vec![Vec::<u32>::new(); ns];
        let mut offers = Vec::<FoldOffer>::new();
        let mut doc_offers: Vec<Vec<u32>> = vec![Vec::new(); n];

        for ci in 0..ns {
            if scan.hit_w[ci] == 0 {
                continue;
            }
            let c = sel[ci] as usize;
            let pl = &graph.postings[c];
            ep += 1;
            let cl_ep = ep;
            for &u in pl {
                cl_tag[u as usize] = cl_ep;
            }
            for &(sl, u) in &scan.w_hits_ci[ci] {
                let ui = u as usize;
                ep += 1;
                let qs_ep = ep;
                let mut blocked = false;
                let mut miss_cnt = 0u32;
                let mut qsw = Vec::new();
                for &v in &graph.adj[ui] {
                    let vi = v as usize;
                    if cl_tag[vi] == cl_ep {
                        if !is_s[vi] {
                            blocked = true;
                            if self.direct {
                                if q_seen[vi] != qs_ep {
                                    q_seen[vi] = qs_ep;
                                    miss_cnt += 1;
                                }
                            } else {
                                break;
                            }
                        } else if !is_w[vi] && q_seen[vi] != qs_ep {
                            q_seen[vi] = qs_ep;
                            qsw.push(v);
                        }
                    }
                }
                if !blocked {
                    known_slots_ci[ci].push(sl);
                }
                let oid = offers.len() as u32;
                let extra_cost = if blocked && self.direct {
                    (miss_cnt - 1) as i32
                } else {
                    0
                };
                let fanout = if blocked { 1 } else { 1 + qsw.len() as u32 };
                offers.push(FoldOffer {
                    tree_id: ci as u32,
                    slot: sl,
                    extra_cost,
                    fanout,
                    ci: ci as u32,
                });
                doc_offers[ui].push(oid);
                if !blocked {
                    for &v in &qsw {
                        doc_offers[v as usize].push(oid);
                    }
                }
            }
        }

        // Direct S \ W occurrence offers
        for ci in 0..ns {
            for &(sl, u) in &scan.s_hits_ci[ci] {
                let ui = u as usize;
                if is_w[ui] {
                    continue;
                }
                let oid = offers.len() as u32;
                offers.push(FoldOffer {
                    tree_id: ci as u32,
                    slot: sl,
                    extra_cost: 0,
                    fanout: 1,
                    ci: ci as u32,
                });
                doc_offers[ui].push(oid);
            }
        }

        let mut demands = Vec::with_capacity(v_s.len());
        let mut dem_offers = Vec::new();
        for &u in v_s {
            let ui = u as usize;
            if doc_offers[ui].is_empty() {
                return Err(AdsError::InvalidInput(format!(
                    "ProjFold: scored doc {} does not belong to any selected cluster",
                    u
                )));
            }
            let off = dem_offers.len() as u32;
            dem_offers.extend_from_slice(&doc_offers[ui]);
            demands.push(FoldDemand {
                is_w: is_w[ui],
                sort_id: u,
                off,
                len: doc_offers[ui].len() as u32,
            });
        }

        let has_any_offer: Vec<bool> = (0..ns).map(|ci| scan.hit_s[ci] > 0).collect();
        let mut forest = FoldForest::new();
        forest.init(false, &scan.cl_lens, &has_any_offer, |ci, cb| {
            for &sl in &known_slots_ci[ci] {
                cb(sl as usize);
            }
        });

        let mut solver = FoldSolverScratch::new();
        let pred_fold_h = solver.solve(&forest, &offers, &demands, &dem_offers);
        let lb_cl = if !self.direct {
            Some(solver.compute_dual_lb(&forest, &offers, &demands, &dem_offers))
        } else {
            None
        };

        let mut raw_need_ci = vec![Vec::<u32>::new(); ns];
        let mut forced_ci = vec![Vec::<u32>::new(); ns];
        for (oid, &rc) in solver.offer_ref.iter().enumerate() {
            if rc > 0 {
                let of = offers[oid];
                let ci = of.ci as usize;
                raw_need_ci[ci].push(of.slot);
                let u = graph.postings[sel[ci] as usize][of.slot as usize];
                if is_w[u as usize] && scan.occ_cnt[u as usize] == 1 {
                    forced_ci[ci].push(of.slot);
                }
            }
        }

        let mut kept_meta_ci = vec![Vec::<u32>::new(); ns];
        let mut need_ci = vec![Vec::<u32>::new(); ns];
        let mut hid_buf = Vec::new();
        let mut need_buf = Vec::new();
        let mut forced_buf = Vec::new();
        let mut seen_k = Vec::new();

        for ci in 0..ns {
            let ml = scan.cl_lens[ci];
            if ml == 0 || raw_need_ci[ci].is_empty() {
                continue;
            }
            raw_need_ci[ci].sort_unstable();
            forced_ci[ci].sort_unstable();
            let pl = &graph.postings[sel[ci] as usize];
            if known_slots_ci[ci].is_empty() {
                for &sl in &raw_need_ci[ci] {
                    let u = pl[sl as usize];
                    if !(is_w[u as usize] && scan.occ_cnt[u as usize] == 1) {
                        kept_meta_ci[ci].push(sl);
                    }
                    need_ci[ci].push(sl);
                }
                continue;
            }
            let wl = ml.next_power_of_two();
            hid_buf.resize(2 * wl, 0);
            need_buf.resize(2 * wl, 0);
            forced_buf.resize(2 * wl, 0);
            seen_k.resize(2 * wl, 0);
            build_hid_from_known(ml, wl, &known_slots_ci[ci], &mut hid_buf);
            fill_need_bottom_up(wl, &raw_need_ci[ci], &mut need_buf);
            fill_need_bottom_up(wl, &forced_ci[ci], &mut forced_buf);
            seen_k[..2 * wl].fill(0);

            for &sl in &raw_need_ci[ci] {
                let u = pl[sl as usize];
                if is_w[u as usize] && scan.occ_cnt[u as usize] == 1 {
                    need_ci[ci].push(sl);
                    continue;
                }
                if hid_buf[wl + sl as usize] != 0 {
                    kept_meta_ci[ci].push(sl);
                    need_ci[ci].push(sl);
                    continue;
                }
                let k = max_known_ancestor(wl, sl as usize, &hid_buf);
                if k == 1 || forced_buf[k] != 0 || need_buf[k ^ 1] != 0 || seen_k[k] != 0 {
                    // Canonical redundant bit stripped.
                } else {
                    seen_k[k] = 1;
                    kept_meta_ci[ci].push(sl);
                    need_ci[ci].push(sl);
                }
            }
        }

        // Pack canonical meta bitmap.
        let mut bits = BitWriter::new();
        for ci in 0..ns {
            let kept = &kept_meta_ci[ci];
            let mut ki = 0usize;
            for &(sl, u) in &scan.s_hits_ci[ci] {
                let ui = u as usize;
                let emit_bit = if is_w[ui] {
                    scan.occ_cnt[ui] >= 2
                } else {
                    true
                };
                if emit_bit {
                    let is_one = ki < kept.len() && kept[ki] == sl;
                    if is_one {
                        ki += 1;
                    }
                    bits.push(is_one);
                }
            }
            debug_assert_eq!(ki, kept.len());
        }
        bits.flush_to(vo);
        let b_meta = vo.len();

        // Emit Fold hashes.
        let mut outer_h = 0usize;
        let mut inner_h = 0usize;
        let mut tail_h = 0usize;
        let mut idle_h = 0usize;
        let mut sha_sc = Vec::with_capacity(2048);
        let mut qbuf = Vec::with_capacity(64);
        let mut miss_v = Vec::with_capacity(64);

        for ci in 0..ns {
            let c = sel[ci] as usize;
            let ml = scan.cl_lens[ci];
            if ml == 0 {
                continue;
            }
            if known_slots_ci[ci].len() == ml {
                // All-known cluster -> 0 hashes.
                continue;
            }
            if need_ci[ci].is_empty() {
                put_hash(vo, &self.trees[c].root);
                idle_h += 1;
                continue;
            }
            let wl = ml.next_power_of_two();
            hid_buf.resize(2 * wl, 0);
            need_buf.resize(2 * wl, 0);
            build_hid_from_known(ml, wl, &known_slots_ci[ci], &mut hid_buf);
            fill_need_bottom_up(wl, &need_ci[ci], &mut need_buf);

            let pl = &graph.postings[c];
            let has_blocked_need = scan.hit_w[ci] > known_slots_ci[ci].len() as u32
                && need_ci[ci].iter().any(|&sl| {
                    is_w[pl[sl as usize] as usize] && hid_buf[wl + sl as usize] != 0
                });
            let cl_ep = if has_blocked_need {
                ep += 1;
                for &u in pl {
                    cl_tag[u as usize] = ep;
                }
                ep
            } else {
                0
            };

            let leaves_c = &self.leaves[c];
            let tails_c = &self.tails[c];
            let direct = self.direct;
            emit_fold_tree(
                &self.trees[c],
                &hid_buf,
                &need_buf,
                vo,
                &mut outer_h,
                &mut idle_h,
                &|sl| leaves_c[sl],
                &mut |sl, vo_out| {
                    let u = pl[sl];
                    let ui = u as usize;
                    if is_w[ui] {
                        if !direct {
                            let bh = hash_proj_b(
                                c as u32,
                                u,
                                &graph.adj[ui],
                                &cl_tag,
                                cl_ep,
                                &graph.s_h,
                                &mut sha_sc,
                                &mut qbuf,
                            );
                            put_hash(vo_out, &bh);
                            inner_h += 1;
                        } else {
                            miss_v.clear();
                            for &v in &graph.adj[ui] {
                                let vi = v as usize;
                                if cl_tag[vi] == cl_ep && !is_s[vi] && !miss_v.contains(&v) {
                                    miss_v.push(v);
                                    put_hash(vo_out, &graph.s_h[vi]);
                                    inner_h += 1;
                                }
                            }
                        }
                    } else {
                        put_hash(vo_out, &tails_c[sl]);
                        tail_h += 1;
                    }
                },
            );
        }

        let act_cl = outer_h + inner_h + tail_h + idle_h;
        debug_assert_eq!(
            act_cl, pred_fold_h,
            "ProjFold Eq.(1) roots+forks identity violated: actual {} != pred {}",
            act_cl, pred_fold_h
        );
        if act_cl != pred_fold_h {
            return Err(AdsError::InvalidInput(format!(
                "ProjFold roots+forks identity mismatch: {} != {}",
                act_cl, pred_fold_h
            )));
        }

        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        let top_h = self
            .top_tree
            .prove_slots(sel, |c| self.cl_roots[c], &mut cur, &mut nxt, vo);
        let total_h = act_cl + top_h;
        debug_assert_eq!(vo.len() - b_meta, total_h * 32);
        if !self.direct {
            // Count a second, fixed cover without changing the proof. Prefer a
            // W group, then the smallest (cluster, logical ID) for each demand.
            let identify = |o: &FoldOffer| {
                let c = sel[o.ci as usize];
                let u = graph.postings[c as usize][o.slot as usize];
                (!is_w[u as usize], c, u)
            };
            let mut fixed = BTreeSet::new();
            let mut fixed_forks = BTreeSet::new();
            for &u in v_s {
                let offer = doc_offers[u as usize]
                    .iter()
                    .map(|&id| &offers[id as usize])
                    .min_by_key(|o| identify(o))
                    .expect("checked nonempty offers");
                let (_, c, id) = identify(offer);
                if !fixed.insert((c, id)) {
                    continue;
                }
                let ci = offer.ci as usize;
                let mut k = (forest.w[ci] + offer.slot as usize) / 2;
                while k > 0 {
                    let f = forest.fork_base[ci] as usize + k;
                    if forest.is_fork[f] != 0 {
                        fixed_forks.insert(f);
                    }
                    k /= 2;
                }
            }
            let mut fork_by_depth = Vec::new();
            let mut unfolded_h = top_h;
            let mut padding_credit = 0;
            let mut raw_cover = Vec::new();
            for ci in 0..ns {
                let m = forest.m[ci];
                if m == 0 {
                    continue;
                }
                unfolded_h += 1;
                if !forest.active_tree[ci] {
                    continue;
                }
                let w = forest.w[ci];
                let mut paths = BTreeSet::new();
                for &slot in &raw_need_ci[ci] {
                    raw_cover.push((sel[ci], graph.postings[sel[ci] as usize][slot as usize]));
                    let mut k = (w + slot as usize) / 2;
                    while k > 0 && paths.insert(k) {
                        k /= 2;
                    }
                }
                for k in paths {
                    unfolded_h += 1;
                    if !crate::mht::is_nonpad_node(2 * k + 1, m, w) {
                        padding_credit += 1;
                    }
                    if forest.is_fork[forest.fork_base[ci] as usize + k] != 0 {
                        let depth = k.ilog2() as usize;
                        if fork_by_depth.len() <= depth {
                            fork_by_depth.resize(depth + 1, 0);
                        }
                        fork_by_depth[depth] += 1;
                    }
                }
                unfolded_h -= raw_need_ci[ci]
                    .iter()
                    .filter(|sl| known_slots_ci[ci].binary_search(sl).is_ok())
                    .count();
            }
            if top_h + forest.base_hashes + fork_by_depth.iter().sum::<usize>() != total_h
                || unfolded_h < total_h + padding_credit
            {
                return Err(AdsError::InvalidInput(
                    "inconsistent Proj-Fold accounting".into(),
                ));
            }
            *counts = Some(crate::payload::ProjCounts {
                top: top_h,
                siblings: outer_h,
                idle_roots: idle_h,
                neighbor_groups: inner_h,
                self_tails: tail_h,
                hidden_roots: forest.base_hashes,
                fork_by_depth,
                unfolded_h,
                raw_cover,
                padding_credit,
                known_credit: unfolded_h - total_h - padding_credit,
                fold_credit: unfolded_h - total_h,
                fixed_cover_h: top_h + forest.base_hashes + fixed_forks.len(),
                fixed_cover: fixed.into_iter().collect(),
            });
        }
        Ok((b_meta, total_h, lb_cl.map(|lb| lb + top_h)))
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_proj(
    direct: bool,
    n_reach: usize,
    entries: &[Option<u32>],
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let ns = sel.len();
    let mut is_s = vec![false; n_reach];
    let mut is_w = vec![false; n_reach];
    let mut s_arr = vec![NIL; n_reach];
    let mut a_arr = vec![NIL; n_reach];
    let mut r_arr = vec![NIL; n_reach];
    let mut self_tail = vec![NIL; n_reach];

    for (&u, &h) in &parsed.s_h {
        is_s[u as usize] = true;
        s_arr[u as usize] = h;
    }
    for (&u, &h) in &parsed.a_h {
        let ui = u as usize;
        is_w[ui] = true;
        a_arr[ui] = h;
        let ru = combined_r[&u];
        r_arr[ui] = ru;
        if !direct {
            self_tail[ui] = hash_node(TAG_SELF_TAIL, &h, &ru);
        }
    }

    let scan = scan_selected_clusters(ns, n_reach, &is_s, &is_w, |ci| &parsed.postings[ci]);
    for &u in &parsed.v_s {
        if scan.occ_cnt[u as usize] == 0 {
            return Err(AdsError::VerificationFailed(
                "S doc missing from selected clusters".into(),
            ));
        }
    }

    // Count total meta bits and unpack strictly.
    let mut total_bits = 0usize;
    for ci in 0..ns {
        for &(_, u) in &scan.s_hits_ci[ci] {
            let ui = u as usize;
            if !is_w[ui] || scan.occ_cnt[ui] >= 2 {
                total_bits += 1;
            }
        }
    }
    let mut br = BitReader::new(vo, pos, total_bits)?;
    let mut need_ci = vec![Vec::<u32>::new(); ns];
    let mut forced_ci = vec![Vec::<u32>::new(); ns];
    let mut meta_one_ci = vec![Vec::<u32>::new(); ns];

    for ci in 0..ns {
        for &(sl, u) in &scan.s_hits_ci[ci] {
            let ui = u as usize;
            if is_w[ui] && scan.occ_cnt[ui] == 1 {
                forced_ci[ci].push(sl);
                need_ci[ci].push(sl);
            } else if br.next_bit()? {
                meta_one_ci[ci].push(sl);
                need_ci[ci].push(sl);
            }
        }
    }
    br.finish()?;
    let b_meta = *pos;

    let mut cl_tag = vec![0u32; n_reach];
    let mut ep = 0u32;
    let mut asg_seen = vec![false; n_reach];
    let mut opn_seen = vec![false; n_reach];
    let mut asg_cnt = 0usize;
    let mut opn_cnt = 0usize;
    let mut top_pairs = Vec::with_capacity(ns);
    let mut hid_buf = Vec::new();
    let mut need_buf = Vec::new();
    let mut forced_buf = Vec::new();
    let mut seen_k = Vec::new();
    let mut sha_sc = Vec::with_capacity(2048);
    let mut qbuf = Vec::with_capacity(64);
    let mut miss_kv: Vec<(u32, Hash)> = Vec::with_capacity(64);

    for ci in 0..ns {
        let c = sel[ci];
        let ml = scan.cl_lens[ci];
        let entry = entries[c as usize];
        if !match entry {
            Some(id) => parsed.postings[ci].contains(&id),
            None => ml == 0,
        } {
            return Err(AdsError::VerificationFailed(
                "invalid cluster entry or empty cluster".into(),
            ));
        }
        let header = |root: &Hash| hash_cluster_header(c, entry, &parsed.p_h[ci], root);
        if ml == 0 {
            top_pairs.push((c, header(&NIL)));
            continue;
        }
        let need_empty = need_ci[ci].is_empty();
        if need_empty && (scan.hit_w[ci] as usize) < ml {
            let trc = get_hash(vo, pos)?;
            top_pairs.push((c, header(&trc)));
            continue;
        }
        let wl = ml.next_power_of_two();
        let cl_ep = if scan.hit_w[ci] > 0 {
            ep += 1;
            for &u in &parsed.postings[ci] {
                cl_tag[u as usize] = ep;
            }
            ep
        } else {
            0
        };
        hid_buf.resize(2 * wl, 0);
        hid_buf[wl..wl + ml].fill(1);
        hid_buf[wl + ml..2 * wl].fill(0);
        let mut known_cnt = 0usize;
        for &(sl, u) in &scan.w_hits_ci[ci] {
            let adj = &parsed.adj[&u];
            let mut blocked = false;
            for &v in adj {
                let vi = v as usize;
                if cl_tag[vi] == cl_ep && !is_s[vi] {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                hid_buf[wl + sl as usize] = 0;
                known_cnt += 1;
            }
        }

        if need_empty {
            if known_cnt < ml {
                let trc = get_hash(vo, pos)?;
                top_pairs.push((c, header(&trc)));
                continue;
            }
            let pl = &parsed.postings[ci];
            let trc = recompute_all_known(ml, wl, 1, 0, wl, &mut |sl| {
                let u = pl[sl];
                let ui = u as usize;
                let adj = &parsed.adj[&u];
                let tail = if !direct {
                    let bh = hash_proj_b(c, u, adj, &cl_tag, cl_ep, &s_arr, &mut sha_sc, &mut qbuf);
                    hash_node(TAG_PROJ_TAIL, &self_tail[ui], &bh)
                } else {
                    hash_proj_direct_tail(
                        c,
                        u,
                        &a_arr[ui],
                        &r_arr[ui],
                        adj,
                        &cl_tag,
                        cl_ep,
                        &s_arr,
                        &mut sha_sc,
                        &mut qbuf,
                    )
                };
                if !opn_seen[ui] {
                    opn_seen[ui] = true;
                    opn_cnt += 1;
                }
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                for &v in &qbuf {
                    let vi = v as usize;
                    if !asg_seen[vi] {
                        asg_seen[vi] = true;
                        asg_cnt += 1;
                    }
                }
                hash_node(TAG_PROJ_LEAF, &s_arr[ui], &tail)
            });
            top_pairs.push((c, header(&trc)));
            continue;
        }

        for k in (1..wl).rev() {
            hid_buf[k] = hid_buf[k << 1] | hid_buf[(k << 1) | 1];
        }
        need_buf.resize(2 * wl, 0);
        fill_need_bottom_up(wl, &need_ci[ci], &mut need_buf);

        // Canonicality check for meta 1-bits on known leaves (guarantees 100% meta tamper rejection).
        if known_cnt > 0 && !meta_one_ci[ci].is_empty() {
            forced_buf.resize(2 * wl, 0);
            seen_k.resize(2 * wl, 0);
            fill_need_bottom_up(wl, &forced_ci[ci], &mut forced_buf);
            seen_k[..2 * wl].fill(0);
            for &sl in &meta_one_ci[ci] {
                if hid_buf[wl + sl as usize] == 0 {
                    let k = max_known_ancestor(wl, sl as usize, &hid_buf);
                    if k == 1 || forced_buf[k] != 0 || need_buf[k ^ 1] != 0 || seen_k[k] != 0 {
                        return Err(AdsError::MalformedProof(
                            "noncanonical proj-fold meta bit".into(),
                        ));
                    }
                    seen_k[k] = 1;
                }
            }
        }

        let pl = &parsed.postings[ci];
        let trc = read_fold_tree(ml, wl, &hid_buf, &need_buf, vo, pos, &mut |sl, is_known, b, p| {
            let u = pl[sl];
            let ui = u as usize;
            if is_known {
                let adj = &parsed.adj[&u];
                let tail = if !direct {
                    let bh = hash_proj_b(c, u, adj, &cl_tag, cl_ep, &s_arr, &mut sha_sc, &mut qbuf);
                    hash_node(TAG_PROJ_TAIL, &self_tail[ui], &bh)
                } else {
                    hash_proj_direct_tail(
                        c,
                        u,
                        &a_arr[ui],
                        &r_arr[ui],
                        adj,
                        &cl_tag,
                        cl_ep,
                        &s_arr,
                        &mut sha_sc,
                        &mut qbuf,
                    )
                };
                if !opn_seen[ui] {
                    opn_seen[ui] = true;
                    opn_cnt += 1;
                }
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                for &v in &qbuf {
                    let vi = v as usize;
                    if !asg_seen[vi] {
                        asg_seen[vi] = true;
                        asg_cnt += 1;
                    }
                }
                Ok(hash_node(TAG_PROJ_LEAF, &s_arr[ui], &tail))
            } else if is_w[ui] {
                if !opn_seen[ui] {
                    opn_seen[ui] = true;
                    opn_cnt += 1;
                }
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                if !direct {
                    let bh = get_hash(b, p)?;
                    let tail = hash_node(TAG_PROJ_TAIL, &self_tail[ui], &bh);
                    Ok(hash_node(TAG_PROJ_LEAF, &s_arr[ui], &tail))
                } else {
                    let adj = &parsed.adj[&u];
                    qbuf.clear();
                    miss_kv.clear();
                    for &v in adj {
                        let vi = v as usize;
                        if cl_tag[vi] == cl_ep {
                            qbuf.push(v);
                            if !is_s[vi] && !miss_kv.iter().any(|&(mv, _)| mv == v) {
                                let sh = get_hash(b, p)?;
                                miss_kv.push((v, sh));
                            }
                        }
                    }
                    sha_sc.clear();
                    sha_sc.extend_from_slice(b"gem.v2.projd.v1");
                    sha_sc.extend_from_slice(&c.to_le_bytes());
                    sha_sc.extend_from_slice(&u.to_le_bytes());
                    sha_sc.extend_from_slice(&a_arr[ui]);
                    sha_sc.extend_from_slice(&r_arr[ui]);
                    sha_sc.extend_from_slice(&(qbuf.len() as u32).to_le_bytes());
                    for &v in &qbuf {
                        let vi = v as usize;
                        if is_s[vi] {
                            sha_sc.extend_from_slice(&s_arr[vi]);
                        } else {
                            let sh = miss_kv.iter().find(|&&(mv, _)| mv == v).unwrap().1;
                            sha_sc.extend_from_slice(&sh);
                        }
                    }
                    let tail = sha256_bytes(&sha_sc);
                    Ok(hash_node(TAG_PROJ_LEAF, &s_arr[ui], &tail))
                }
            } else if is_s[ui] {
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                let tail = get_hash(b, p)?;
                Ok(hash_node(TAG_PROJ_LEAF, &s_arr[ui], &tail))
            } else {
                Err(AdsError::VerificationFailed(
                    "ProjFold hidden opened leaf not in S".into(),
                ))
            }
        })?;
        top_pairs.push((c, header(&trc)));
    }

    if asg_cnt != parsed.v_s.len() || opn_cnt != parsed.v_w.len() {
        return Err(AdsError::VerificationFailed(format!(
            "ProjFold incomplete coverage: S {}/{}, W {}/{}",
            asg_cnt,
            parsed.v_s.len(),
            opn_cnt,
            parsed.v_w.len()
        )));
    }

    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();
    let got_root = CompactMht::verify_slots_in(
        true,
        entries.len(),
        &top_pairs,
        vo,
        pos,
        &mut cur_p,
        &mut nxt_p,
    )?;
    let hash_bytes = *pos - b_meta;
    if !hash_bytes.is_multiple_of(32) {
        return Err(AdsError::MalformedProof("unaligned hash section".into()));
    }
    Ok((got_root, b_meta, hash_bytes / 32))
}

// =========================================================================
// 3. CAM-SPLIT-FOLD (2-tree per cluster: S-tree + W-tree joined, Folded)
// =========================================================================

struct CamSplitIndex {
    self_tails: Vec<Hash>,
    score_trees: Vec<CompactMht>,
    adj_trees: Vec<CompactMht>,
    tree_roots: Vec<Hash>,
    cl_roots: Vec<Hash>,
    top_tree: CompactMht,
    root: Hash,
}

impl CamSplitIndex {
    fn build(graph: &RelabeledGraph) -> Self {
        let nc = graph.nc;
        let self_tails = self_tails_vec(graph);

        let per_c: Vec<(CompactMht, CompactMht, Hash, Hash)> = (0..nc)
            .into_par_iter()
            .map(|c| {
                let pl = &graph.postings[c];
                let m = pl.len();
                if m == 0 {
                    return (
                        CompactMht::build(0, |_| NIL),
                        CompactMht::build(0, |_| NIL),
                        NIL,
                        NIL,
                    );
                }
                let st = CompactMht::build(m, |sl| graph.s_h[pl[sl] as usize]);
                let at = CompactMht::build(m, |sl| self_tails[pl[sl] as usize]);
                let trc = hash_node(TAG_SPLIT_JOIN, &st.root, &at.root);
                let rc = hash_node(TAG_CLUSTER_ROOT, &graph.p_h[c], &trc);
                (st, at, trc, rc)
            })
            .collect();

        let mut score_trees = Vec::with_capacity(nc);
        let mut adj_trees = Vec::with_capacity(nc);
        let mut tree_roots = Vec::with_capacity(nc);
        let mut cl_roots = Vec::with_capacity(nc);
        for (st, at, trc, rc) in per_c {
            score_trees.push(st);
            adj_trees.push(at);
            tree_roots.push(trc);
            cl_roots.push(rc);
        }
        let top_tree = CompactMht::build_parallel(nc, |c| cl_roots[c]);
        let root = top_tree.root;
        Self {
            self_tails,
            score_trees,
            adj_trees,
            tree_roots,
            cl_roots,
            top_tree,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        let np_s: usize = self
            .score_trees
            .iter()
            .map(CompactMht::nonpad_internal_count)
            .sum();
        let np_a: usize = self
            .adj_trees
            .iter()
            .map(CompactMht::nonpad_internal_count)
            .sum();
        let top_np = self.top_tree.nonpad_internal_count();
        (2 * self.self_tails.len() + np_s + np_a + 2 * self.cl_roots.len() + top_np) * 32
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let n = graph.n_reach;
        let ns = sel.len();
        let mut is_s = vec![false; n];
        let mut is_w = vec![false; n];
        for &u in v_s {
            is_s[u as usize] = true;
        }
        for &u in v_w {
            is_w[u as usize] = true;
        }

        let scan = scan_selected_clusters(ns, n, &is_s, &is_w, |ci| {
            &graph.postings[sel[ci] as usize]
        });

        let mut lens = Vec::with_capacity(2 * ns);
        let mut has_any = Vec::with_capacity(2 * ns);
        for ci in 0..ns {
            lens.push(scan.cl_lens[ci]);
            lens.push(scan.cl_lens[ci]);
            has_any.push(scan.hit_s[ci] > 0);
            has_any.push(scan.hit_w[ci] > 0);
        }

        let mut forest = FoldForest::new();
        forest.init(true, &lens, &has_any, |ti, cb| {
            let ci = ti >> 1;
            if (ti & 1) == 0 {
                for &(sl, _) in &scan.s_hits_ci[ci] {
                    cb(sl as usize);
                }
            } else {
                for &(sl, _) in &scan.w_hits_ci[ci] {
                    cb(sl as usize);
                }
            }
        });

        let mut offers = Vec::new();
        let mut s_doc_off: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut w_doc_off: Vec<Vec<u32>> = vec![Vec::new(); n];
        for ci in 0..ns {
            for &(sl, u) in &scan.s_hits_ci[ci] {
                let oid = offers.len() as u32;
                offers.push(FoldOffer {
                    tree_id: (2 * ci) as u32,
                    slot: sl,
                    extra_cost: 0,
                    fanout: 1,
                    ci: ci as u32,
                });
                s_doc_off[u as usize].push(oid);
            }
            for &(sl, u) in &scan.w_hits_ci[ci] {
                let oid = offers.len() as u32;
                offers.push(FoldOffer {
                    tree_id: (2 * ci + 1) as u32,
                    slot: sl,
                    extra_cost: 0,
                    fanout: 1,
                    ci: ci as u32,
                });
                w_doc_off[u as usize].push(oid);
            }
        }

        let mut demands = Vec::with_capacity(v_s.len() + v_w.len());
        let mut dem_offers = Vec::new();
        for &u in v_s {
            let ui = u as usize;
            if s_doc_off[ui].is_empty() {
                return Err(AdsError::InvalidInput("CamSplit S doc uncovered".into()));
            }
            let off = dem_offers.len() as u32;
            dem_offers.extend_from_slice(&s_doc_off[ui]);
            demands.push(FoldDemand {
                is_w: false,
                sort_id: u,
                off,
                len: s_doc_off[ui].len() as u32,
            });
        }
        for &u in v_w {
            let ui = u as usize;
            if w_doc_off[ui].is_empty() {
                return Err(AdsError::InvalidInput("CamSplit W doc uncovered".into()));
            }
            let off = dem_offers.len() as u32;
            dem_offers.extend_from_slice(&w_doc_off[ui]);
            demands.push(FoldDemand {
                is_w: true,
                sort_id: u,
                off,
                len: w_doc_off[ui].len() as u32,
            });
        }

        let mut solver = FoldSolverScratch::new();
        let pred_fold_h = solver.solve(&forest, &offers, &demands, &dem_offers);
        let lb_cl = solver.compute_dual_lb(&forest, &offers, &demands, &dem_offers);

        let mut raw_s = vec![Vec::<u32>::new(); ns];
        let mut raw_w = vec![Vec::<u32>::new(); ns];
        let mut forced_s = vec![Vec::<u32>::new(); ns];
        let mut forced_w = vec![Vec::<u32>::new(); ns];
        for (oid, &rc) in solver.offer_ref.iter().enumerate() {
            if rc > 0 {
                let of = offers[oid];
                let ci = of.ci as usize;
                let u = graph.postings[sel[ci] as usize][of.slot as usize];
                if (of.tree_id & 1) == 0 {
                    raw_s[ci].push(of.slot);
                    if scan.occ_cnt[u as usize] == 1 {
                        forced_s[ci].push(of.slot);
                    }
                } else {
                    raw_w[ci].push(of.slot);
                    if scan.occ_cnt[u as usize] == 1 {
                        forced_w[ci].push(of.slot);
                    }
                }
            }
        }

        let mut kept_s = vec![Vec::<u32>::new(); ns];
        let mut kept_w = vec![Vec::<u32>::new(); ns];
        let mut need_s = vec![Vec::<u32>::new(); ns];
        let mut need_w = vec![Vec::<u32>::new(); ns];

        strip_known_redundant_bits(
            ns,
            &scan.cl_lens,
            &scan.s_hits_ci,
            &scan.occ_cnt,
            &mut raw_s,
            &mut forced_s,
            &mut kept_s,
            &mut need_s,
        );
        strip_known_redundant_bits(
            ns,
            &scan.cl_lens,
            &scan.w_hits_ci,
            &scan.occ_cnt,
            &mut raw_w,
            &mut forced_w,
            &mut kept_w,
            &mut need_w,
        );

        // Pack canonical meta bits (S hits with occ >= 2, then W hits with occ >= 2).
        let mut bits = BitWriter::new();
        for ci in 0..ns {
            let ks = &kept_s[ci];
            let mut ki = 0usize;
            for &(sl, u) in &scan.s_hits_ci[ci] {
                if scan.occ_cnt[u as usize] >= 2 {
                    let is_one = ki < ks.len() && ks[ki] == sl;
                    if is_one {
                        ki += 1;
                    }
                    bits.push(is_one);
                }
            }
            debug_assert_eq!(ki, ks.len());
            let kw = &kept_w[ci];
            let mut wi = 0usize;
            for &(sl, u) in &scan.w_hits_ci[ci] {
                if scan.occ_cnt[u as usize] >= 2 {
                    let is_one = wi < kw.len() && kw[wi] == sl;
                    if is_one {
                        wi += 1;
                    }
                    bits.push(is_one);
                }
            }
            debug_assert_eq!(wi, kw.len());
        }
        bits.flush_to(vo);
        let b_meta = vo.len();

        let mut outer_h = 0usize;
        let mut idle_h = 0usize;
        let mut hid_buf = Vec::new();
        let mut need_buf = Vec::new();

        for ci in 0..ns {
            let c = sel[ci] as usize;
            let ml = scan.cl_lens[ci];
            if ml == 0 {
                continue;
            }
            let hid_s_root = (scan.hit_s[ci] as usize) < ml;
            let hid_w_root = (scan.hit_w[ci] as usize) < ml;
            let ns_empty = need_s[ci].is_empty();
            let nw_empty = need_w[ci].is_empty();

            if !hid_s_root && !hid_w_root {
                continue;
            }
            if ns_empty && nw_empty && hid_s_root && hid_w_root {
                put_hash(vo, &self.tree_roots[c]);
                idle_h += 1;
                continue;
            }

            let pl = &graph.postings[c];
            let wl = ml.next_power_of_two();
            hid_buf.resize(2 * wl, 0);
            need_buf.resize(2 * wl, 0);

            // Emit S-tree
            if hid_s_root {
                if ns_empty {
                    put_hash(vo, &self.score_trees[c].root);
                    idle_h += 1;
                } else {
                    let known: Vec<u32> = scan.s_hits_ci[ci].iter().map(|x| x.0).collect();
                    build_hid_from_known(ml, wl, &known, &mut hid_buf);
                    fill_need_bottom_up(wl, &need_s[ci], &mut need_buf);
                    emit_fold_tree(
                        &self.score_trees[c],
                        &hid_buf,
                        &need_buf,
                        vo,
                        &mut outer_h,
                        &mut idle_h,
                        &|sl| graph.s_h[pl[sl] as usize],
                        &mut |_, _| unreachable!("CamSplit S-tree has no hidden needed leaves"),
                    );
                }
            }

            // Emit W-tree
            if hid_w_root {
                if nw_empty {
                    put_hash(vo, &self.adj_trees[c].root);
                    idle_h += 1;
                } else {
                    let known: Vec<u32> = scan.w_hits_ci[ci].iter().map(|x| x.0).collect();
                    build_hid_from_known(ml, wl, &known, &mut hid_buf);
                    fill_need_bottom_up(wl, &need_w[ci], &mut need_buf);
                    emit_fold_tree(
                        &self.adj_trees[c],
                        &hid_buf,
                        &need_buf,
                        vo,
                        &mut outer_h,
                        &mut idle_h,
                        &|sl| self.self_tails[pl[sl] as usize],
                        &mut |_, _| unreachable!("CamSplit W-tree has no hidden needed leaves"),
                    );
                }
            }
        }

        let act_cl = outer_h + idle_h;
        debug_assert_eq!(act_cl, pred_fold_h);
        if act_cl != pred_fold_h {
            return Err(AdsError::InvalidInput(format!(
                "CamSplit roots+forks identity mismatch: {} != {}",
                act_cl, pred_fold_h
            )));
        }

        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        let top_h = self
            .top_tree
            .prove_slots(sel, |c| self.cl_roots[c], &mut cur, &mut nxt, vo);
        let total_h = act_cl + top_h;
        debug_assert_eq!(vo.len() - b_meta, total_h * 32);
        Ok((b_meta, total_h, Some(lb_cl + top_h)))
    }
}

#[allow(clippy::too_many_arguments)]
fn strip_known_redundant_bits(
    ns: usize,
    cl_lens: &[usize],
    hits_ci: &[Vec<(u32, u32)>],
    occ_cnt: &[u32],
    raw_ci: &mut [Vec<u32>],
    forced_ci: &mut [Vec<u32>],
    kept_ci: &mut [Vec<u32>],
    need_ci: &mut [Vec<u32>],
) {
    let mut hid_buf = Vec::new();
    let mut need_buf = Vec::new();
    let mut forced_buf = Vec::new();
    let mut seen_k = Vec::new();

    for ci in 0..ns {
        let ml = cl_lens[ci];
        if ml == 0 || raw_ci[ci].is_empty() {
            continue;
        }
        raw_ci[ci].sort_unstable();
        forced_ci[ci].sort_unstable();
        let wl = ml.next_power_of_two();
        hid_buf.resize(2 * wl, 0);
        need_buf.resize(2 * wl, 0);
        forced_buf.resize(2 * wl, 0);
        seen_k.resize(2 * wl, 0);

        let known: Vec<u32> = hits_ci[ci].iter().map(|x| x.0).collect();
        build_hid_from_known(ml, wl, &known, &mut hid_buf);
        fill_need_bottom_up(wl, &raw_ci[ci], &mut need_buf);
        fill_need_bottom_up(wl, &forced_ci[ci], &mut forced_buf);
        seen_k[..2 * wl].fill(0);

        // Quick slot -> doc_id map via binary search on hits_ci[ci]
        for &sl in &raw_ci[ci] {
            let idx = hits_ci[ci]
                .binary_search_by_key(&sl, |x| x.0)
                .expect("slot must be a hit");
            let u = hits_ci[ci][idx].1;
            if occ_cnt[u as usize] == 1 {
                need_ci[ci].push(sl);
                continue;
            }
            let k = max_known_ancestor(wl, sl as usize, &hid_buf);
            if k == 1 || forced_buf[k] != 0 || need_buf[k ^ 1] != 0 || seen_k[k] != 0 {
                // Canonical redundant bit stripped.
            } else {
                seen_k[k] = 1;
                kept_ci[ci].push(sl);
                need_ci[ci].push(sl);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_cam_split(
    n_reach: usize,
    nc: usize,
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let ns = sel.len();
    let mut is_s = vec![false; n_reach];
    let mut is_w = vec![false; n_reach];
    let mut s_arr = vec![NIL; n_reach];
    let mut self_tail = vec![NIL; n_reach];
    for (&u, &h) in &parsed.s_h {
        is_s[u as usize] = true;
        s_arr[u as usize] = h;
    }
    for (&u, &h) in &parsed.a_h {
        let ui = u as usize;
        is_w[ui] = true;
        self_tail[ui] = hash_node(TAG_SELF_TAIL, &h, &combined_r[&u]);
    }

    let scan = scan_selected_clusters(ns, n_reach, &is_s, &is_w, |ci| &parsed.postings[ci]);

    let mut total_bits = 0usize;
    for ci in 0..ns {
        for &(_, u) in &scan.s_hits_ci[ci] {
            if scan.occ_cnt[u as usize] >= 2 {
                total_bits += 1;
            }
        }
        for &(_, u) in &scan.w_hits_ci[ci] {
            if scan.occ_cnt[u as usize] >= 2 {
                total_bits += 1;
            }
        }
    }
    let mut br = BitReader::new(vo, pos, total_bits)?;
    let mut need_s = vec![Vec::<u32>::new(); ns];
    let mut need_w = vec![Vec::<u32>::new(); ns];
    let mut forced_s = vec![Vec::<u32>::new(); ns];
    let mut forced_w = vec![Vec::<u32>::new(); ns];
    let mut meta_one_s = vec![Vec::<u32>::new(); ns];
    let mut meta_one_w = vec![Vec::<u32>::new(); ns];

    for ci in 0..ns {
        for &(sl, u) in &scan.s_hits_ci[ci] {
            if scan.occ_cnt[u as usize] == 1 {
                forced_s[ci].push(sl);
                need_s[ci].push(sl);
            } else if br.next_bit()? {
                meta_one_s[ci].push(sl);
                need_s[ci].push(sl);
            }
        }
        for &(sl, u) in &scan.w_hits_ci[ci] {
            if scan.occ_cnt[u as usize] == 1 {
                forced_w[ci].push(sl);
                need_w[ci].push(sl);
            } else if br.next_bit()? {
                meta_one_w[ci].push(sl);
                need_w[ci].push(sl);
            }
        }
    }
    br.finish()?;
    let b_meta = *pos;

    let mut asg_seen = vec![false; n_reach];
    let mut opn_seen = vec![false; n_reach];
    let mut asg_cnt = 0usize;
    let mut opn_cnt = 0usize;
    let mut top_pairs = Vec::with_capacity(ns);
    let mut hid_buf = Vec::new();
    let mut need_buf = Vec::new();
    let mut forced_buf = Vec::new();
    let mut seen_k = Vec::new();

    for ci in 0..ns {
        let c = sel[ci];
        let ml = scan.cl_lens[ci];
        if ml == 0 {
            top_pairs.push((c, NIL));
            continue;
        }
        let pl = &parsed.postings[ci];
        let wl = ml.next_power_of_two();
        let hid_s_root = (scan.hit_s[ci] as usize) < ml;
        let hid_w_root = (scan.hit_w[ci] as usize) < ml;
        let ns_empty = need_s[ci].is_empty();
        let nw_empty = need_w[ci].is_empty();

        if ns_empty && nw_empty && hid_s_root && hid_w_root {
            let trc = get_hash(vo, pos)?;
            top_pairs.push((c, hash_node(TAG_CLUSTER_ROOT, &parsed.p_h[ci], &trc)));
            continue;
        }

        hid_buf.resize(2 * wl, 0);
        need_buf.resize(2 * wl, 0);
        forced_buf.resize(2 * wl, 0);
        seen_k.resize(2 * wl, 0);

        // Verify S-tree
        let sr = if !hid_s_root {
            if !meta_one_s[ci].is_empty() {
                return Err(AdsError::MalformedProof(
                    "noncanonical CamSplit S meta bit on all-known tree".into(),
                ));
            }
            recompute_all_known(ml, wl, 1, 0, wl, &mut |sl| {
                let ui = pl[sl] as usize;
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                s_arr[ui]
            })
        } else if ns_empty {
            get_hash(vo, pos)?
        } else {
            let known: Vec<u32> = scan.s_hits_ci[ci].iter().map(|x| x.0).collect();
            build_hid_from_known(ml, wl, &known, &mut hid_buf);
            fill_need_bottom_up(wl, &need_s[ci], &mut need_buf);
            if !meta_one_s[ci].is_empty() {
                fill_need_bottom_up(wl, &forced_s[ci], &mut forced_buf);
                seen_k[..2 * wl].fill(0);
                for &sl in &meta_one_s[ci] {
                    let k = max_known_ancestor(wl, sl as usize, &hid_buf);
                    if k == 1 || forced_buf[k] != 0 || need_buf[k ^ 1] != 0 || seen_k[k] != 0 {
                        return Err(AdsError::MalformedProof(
                            "noncanonical CamSplit S meta bit".into(),
                        ));
                    }
                    seen_k[k] = 1;
                }
            }
            read_fold_tree(ml, wl, &hid_buf, &need_buf, vo, pos, &mut |sl, is_known, _, _| {
                if !is_known {
                    return Err(AdsError::VerificationFailed(
                        "CamSplit S-tree hidden leaf requested".into(),
                    ));
                }
                let ui = pl[sl] as usize;
                if !asg_seen[ui] {
                    asg_seen[ui] = true;
                    asg_cnt += 1;
                }
                Ok(s_arr[ui])
            })?
        };

        // Verify W-tree
        let wr = if !hid_w_root {
            if !meta_one_w[ci].is_empty() {
                return Err(AdsError::MalformedProof(
                    "noncanonical CamSplit W meta bit on all-known tree".into(),
                ));
            }
            recompute_all_known(ml, wl, 1, 0, wl, &mut |sl| {
                let ui = pl[sl] as usize;
                if !opn_seen[ui] {
                    opn_seen[ui] = true;
                    opn_cnt += 1;
                }
                self_tail[ui]
            })
        } else if nw_empty {
            get_hash(vo, pos)?
        } else {
            let known: Vec<u32> = scan.w_hits_ci[ci].iter().map(|x| x.0).collect();
            build_hid_from_known(ml, wl, &known, &mut hid_buf);
            fill_need_bottom_up(wl, &need_w[ci], &mut need_buf);
            if !meta_one_w[ci].is_empty() {
                fill_need_bottom_up(wl, &forced_w[ci], &mut forced_buf);
                seen_k[..2 * wl].fill(0);
                for &sl in &meta_one_w[ci] {
                    let k = max_known_ancestor(wl, sl as usize, &hid_buf);
                    if k == 1 || forced_buf[k] != 0 || need_buf[k ^ 1] != 0 || seen_k[k] != 0 {
                        return Err(AdsError::MalformedProof(
                            "noncanonical CamSplit W meta bit".into(),
                        ));
                    }
                    seen_k[k] = 1;
                }
            }
            read_fold_tree(ml, wl, &hid_buf, &need_buf, vo, pos, &mut |sl, is_known, _, _| {
                if !is_known {
                    return Err(AdsError::VerificationFailed(
                        "CamSplit W-tree hidden leaf requested".into(),
                    ));
                }
                let ui = pl[sl] as usize;
                if !opn_seen[ui] {
                    opn_seen[ui] = true;
                    opn_cnt += 1;
                }
                Ok(self_tail[ui])
            })?
        };

        let trc = hash_node(TAG_SPLIT_JOIN, &sr, &wr);
        top_pairs.push((c, hash_node(TAG_CLUSTER_ROOT, &parsed.p_h[ci], &trc)));
    }

    if asg_cnt != parsed.v_s.len() || opn_cnt != parsed.v_w.len() {
        return Err(AdsError::VerificationFailed(format!(
            "CamSplit incomplete coverage: S {}/{}, W {}/{}",
            asg_cnt,
            parsed.v_s.len(),
            opn_cnt,
            parsed.v_w.len()
        )));
    }

    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();
    let got_root = CompactMht::verify_slots(nc, &top_pairs, vo, pos, &mut cur_p, &mut nxt_p)?;
    let hash_bytes = *pos - b_meta;
    Ok((got_root, b_meta, hash_bytes / 32))
}

// =========================================================================
// 4. CAM-DUAL (1-tree per cluster + per-node inner neighbor sub-MHT T_u)
// =========================================================================

struct CamDualIndex {
    uniq_adj: Vec<Vec<u32>>,
    inner_trees: Vec<CompactMht>,
    dual_tails: Vec<Hash>,
    dual_leaves: Vec<Hash>,
    cl_trees: Vec<CompactMht>,
    cl_roots: Vec<Hash>,
    top_tree: CompactMht,
    root: Hash,
}

impl CamDualIndex {
    fn build(graph: &RelabeledGraph) -> Self {
        let n = graph.n_reach;
        let nc = graph.nc;
        let self_tails = self_tails_vec(graph);

        let per_doc: Vec<(Vec<u32>, CompactMht, Hash, Hash)> = (0..n)
            .into_par_iter()
            .map(|u| {
                let mut uq = graph.adj[u].clone();
                uq.sort_unstable();
                uq.dedup();
                let tu = CompactMht::build(uq.len(), |sl| {
                    let v = uq[sl];
                    hash_dual_nleaf(v, &graph.s_h[v as usize])
                });
                let tail = hash_node(TAG_DUAL_TAIL, &self_tails[u], &tu.root);
                let leaf = hash_node(TAG_DUAL_LEAF, &graph.s_h[u], &tail);
                (uq, tu, tail, leaf)
            })
            .collect();

        let mut uniq_adj = Vec::with_capacity(n);
        let mut inner_trees = Vec::with_capacity(n);
        let mut dual_tails = Vec::with_capacity(n);
        let mut dual_leaves = Vec::with_capacity(n);
        for (uq, tu, tail, leaf) in per_doc {
            uniq_adj.push(uq);
            inner_trees.push(tu);
            dual_tails.push(tail);
            dual_leaves.push(leaf);
        }

        let per_c: Vec<(CompactMht, Hash)> = (0..nc)
            .into_par_iter()
            .map(|c| {
                let pl = &graph.postings[c];
                if pl.is_empty() {
                    return (CompactMht::build(0, |_| NIL), NIL);
                }
                let mt = CompactMht::build(pl.len(), |sl| dual_leaves[pl[sl] as usize]);
                let rc = hash_node(TAG_CLUSTER_ROOT, &graph.p_h[c], &mt.root);
                (mt, rc)
            })
            .collect();

        let mut cl_trees = Vec::with_capacity(nc);
        let mut cl_roots = Vec::with_capacity(nc);
        for (mt, rc) in per_c {
            cl_trees.push(mt);
            cl_roots.push(rc);
        }

        let top_tree = CompactMht::build_parallel(nc, |c| cl_roots[c]);
        let root = top_tree.root;
        Self {
            uniq_adj,
            inner_trees,
            dual_tails,
            dual_leaves,
            cl_trees,
            cl_roots,
            top_tree,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        let inner_np: usize = self
            .inner_trees
            .iter()
            .map(CompactMht::nonpad_internal_count)
            .sum();
        let cl_np: usize = self
            .cl_trees
            .iter()
            .map(CompactMht::nonpad_internal_count)
            .sum();
        (2 * self.dual_leaves.len() + inner_np + cl_np + self.cl_roots.len() + self.top_tree.nonpad_internal_count()) * 32
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let n = graph.n_reach;
        let ns = sel.len();
        let (open_rows_ci, inner_slots_by_w) =
            plan_cam_dual_routing(n, sel, v_s, v_w, |ci| &graph.postings[sel[ci] as usize], |u| {
                &self.uniq_adj[u as usize]
            })?;

        let b_meta = vo.len();
        let mut total_h = 0usize;
        let mut cur = Vec::new();
        let mut nxt = Vec::new();

        for ci in 0..ns {
            let c = sel[ci] as usize;
            let ml = graph.postings[c].len();
            if ml == 0 {
                continue;
            }
            if open_rows_ci[ci].is_empty() {
                put_hash(vo, &self.cl_trees[c].root);
                total_h += 1;
                continue;
            }
            let mut slots = Vec::with_capacity(open_rows_ci[ci].len());
            for &(sl, u, is_w_open) in &open_rows_ci[ci] {
                slots.push(sl);
                let ui = u as usize;
                if is_w_open {
                    let islots = &inner_slots_by_w[&u];
                    if islots.is_empty() {
                        if !self.uniq_adj[ui].is_empty() {
                            put_hash(vo, &self.inner_trees[ui].root);
                            total_h += 1;
                        }
                    } else {
                        let uq = &self.uniq_adj[ui];
                        total_h += self.inner_trees[ui].prove_slots(
                            islots,
                            |k| {
                                let v = uq[k];
                                hash_dual_nleaf(v, &graph.s_h[v as usize])
                            },
                            &mut cur,
                            &mut nxt,
                            vo,
                        );
                    }
                } else {
                    put_hash(vo, &self.dual_tails[ui]);
                    total_h += 1;
                }
            }
            let pl = &graph.postings[c];
            total_h += self.cl_trees[c].prove_slots(
                &slots,
                |sl| self.dual_leaves[pl[sl] as usize],
                &mut cur,
                &mut nxt,
                vo,
            );
        }

        total_h += self
            .top_tree
            .prove_slots(sel, |c| self.cl_roots[c], &mut cur, &mut nxt, vo);
        debug_assert_eq!(vo.len() - b_meta, total_h * 32);
        Ok((b_meta, total_h, None))
    }
}

/// Deterministic zero-meta density router shared identically by `CamDual` prover & verifier.
fn plan_cam_dual_routing<'a, FP, FA>(
    n_reach: usize,
    sel: &[u32],
    v_s: &[u32],
    v_w: &[u32],
    posting_of: FP,
    uniq_adj_of: FA,
) -> AdsResult<(Vec<Vec<(u32, u32, bool)>>, BTreeMap<u32, Vec<u32>>)>
where
    FP: Fn(usize) -> &'a [u32],
    FA: Fn(u32) -> &'a [u32],
{
    let ns = sel.len();
    let mut is_s = vec![false; n_reach];
    let mut is_w = vec![false; n_reach];
    for &u in v_s {
        is_s[u as usize] = true;
    }
    for &u in v_w {
        is_w[u as usize] = true;
    }
    let scan = scan_selected_clusters(ns, n_reach, &is_s, &is_w, &posting_of);

    // Best density cluster per doc in S: maximize (hit_s / cl_len), tie-break min cid.
    let mut best_ci = vec![u32::MAX; n_reach];
    let mut best_sl = vec![0u32; n_reach];
    let mut best_dens = vec![0u64; n_reach];
    for ci in 0..ns {
        if scan.hit_s[ci] == 0 {
            continue;
        }
        let db = ((scan.hit_s[ci] as f64) / (scan.cl_lens[ci] as f64)).to_bits();
        let cid = sel[ci];
        for &(sl, u) in &scan.s_hits_ci[ci] {
            let ui = u as usize;
            if best_ci[ui] == u32::MAX
                || db > best_dens[ui]
                || (db == best_dens[ui] && cid < sel[best_ci[ui] as usize])
            {
                best_ci[ui] = ci as u32;
                best_sl[ui] = sl;
                best_dens[ui] = db;
            }
        }
    }

    let mut open_rows_ci = vec![Vec::<(u32, u32, bool)>::new(); ns];
    let mut covered = vec![false; n_reach];
    let mut inner_slots_by_w = BTreeMap::new();

    // Open every u in W once in its best density cluster, greedily covering S \ W via T_u.
    for &u in v_w {
        let ui = u as usize;
        let bci = best_ci[ui];
        if bci == u32::MAX {
            return Err(AdsError::VerificationFailed(
                "CamDual W doc missing from selected clusters".into(),
            ));
        }
        open_rows_ci[bci as usize].push((best_sl[ui], u, true));
        covered[ui] = true;
    }
    for &u in v_w {
        let uq = uniq_adj_of(u);
        let mut islots = Vec::new();
        for (k, &v) in uq.iter().enumerate() {
            let vi = v as usize;
            if is_s[vi] && !covered[vi] {
                covered[vi] = true;
                islots.push(k as u32);
            }
        }
        inner_slots_by_w.insert(u, islots);
    }

    // Any remaining uncovered S \ W (e.g. unexpanded entry point) opens directly in best cluster.
    for &u in v_s {
        let ui = u as usize;
        if !covered[ui] {
            let bci = best_ci[ui];
            if bci == u32::MAX {
                return Err(AdsError::VerificationFailed(
                    "CamDual S\\W doc missing from selected clusters".into(),
                ));
            }
            open_rows_ci[bci as usize].push((best_sl[ui], u, false));
            covered[ui] = true;
        }
    }

    for rows in &mut open_rows_ci {
        rows.sort_unstable_by_key(|x| x.0);
    }
    Ok((open_rows_ci, inner_slots_by_w))
}

#[allow(clippy::too_many_arguments)]
fn verify_cam_dual(
    n_reach: usize,
    nc: usize,
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let ns = sel.len();
    let mut uniq_adj_map = BTreeMap::new();
    for (&u, adj) in &parsed.adj {
        let mut uq = adj.clone();
        uq.sort_unstable();
        uq.dedup();
        uniq_adj_map.insert(u, uq);
    }

    let (open_rows_ci, inner_slots_by_w) = plan_cam_dual_routing(
        n_reach,
        sel,
        &parsed.v_s,
        &parsed.v_w,
        |ci| &parsed.postings[ci],
        |u| uniq_adj_map[&u].as_slice(),
    )?;

    let b_meta = *pos;
    let mut top_pairs = Vec::with_capacity(ns);
    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();

    for ci in 0..ns {
        let c = sel[ci];
        let ml = parsed.postings[ci].len();
        if ml == 0 {
            top_pairs.push((c, NIL));
            continue;
        }
        if open_rows_ci[ci].is_empty() {
            let trc = get_hash(vo, pos)?;
            top_pairs.push((c, hash_node(TAG_CLUSTER_ROOT, &parsed.p_h[ci], &trc)));
            continue;
        }
        let mut pairs = Vec::with_capacity(open_rows_ci[ci].len());
        for &(sl, u, is_w_open) in &open_rows_ci[ci] {
            let su = parsed.s_h[&u];
            let tail = if is_w_open {
                let uq = &uniq_adj_map[&u];
                let islots = &inner_slots_by_w[&u];
                let tu_root = if uq.is_empty() {
                    NIL
                } else if islots.is_empty() {
                    get_hash(vo, pos)?
                } else {
                    let ipairs: Vec<(u32, Hash)> = islots
                        .iter()
                        .map(|&k| {
                            let v = uq[k as usize];
                            (k, hash_dual_nleaf(v, &parsed.s_h[&v]))
                        })
                        .collect();
                    CompactMht::verify_slots(uq.len(), &ipairs, vo, pos, &mut cur_p, &mut nxt_p)?
                };
                let self_tail = hash_node(TAG_SELF_TAIL, &parsed.a_h[&u], &combined_r[&u]);
                hash_node(TAG_DUAL_TAIL, &self_tail, &tu_root)
            } else {
                get_hash(vo, pos)?
            };
            pairs.push((sl, hash_node(TAG_DUAL_LEAF, &su, &tail)));
        }
        let trc = CompactMht::verify_slots(ml, &pairs, vo, pos, &mut cur_p, &mut nxt_p)?;
        top_pairs.push((c, hash_node(TAG_CLUSTER_ROOT, &parsed.p_h[ci], &trc)));
    }

    let got_root = CompactMht::verify_slots(nc, &top_pairs, vo, pos, &mut cur_p, &mut nxt_p)?;
    let hash_bytes = *pos - b_meta;
    Ok((got_root, b_meta, hash_bytes / 32))
}

// =========================================================================
// 5. GLOBAL-SPLIT (Global postings MHT + Global S-MHT + Global W-MHT)
// =========================================================================

struct GlobalSplitIndex {
    self_tails: Vec<Hash>,
    post_tree: CompactMht,
    score_tree: CompactMht,
    adj_tree: CompactMht,
    root: Hash,
}

impl GlobalSplitIndex {
    fn build(graph: &RelabeledGraph) -> Self {
        let self_tails = self_tails_vec(graph);
        let post_tree = CompactMht::build_parallel(graph.nc, |c| graph.p_h[c]);
        let score_tree = CompactMht::build_parallel(graph.n_reach, |u| graph.s_h[u]);
        let adj_tree = CompactMht::build_parallel(graph.n_reach, |u| self_tails[u]);
        let doc_root = hash_node(TAG_GLOBAL_SPLIT_JOIN, &score_tree.root, &adj_tree.root);
        let root = hash_node(TAG_GLOBAL_ROOT, &post_tree.root, &doc_root);
        Self {
            self_tails,
            post_tree,
            score_tree,
            adj_tree,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        (2 * self.self_tails.len()
            + self.post_tree.nonpad_internal_count()
            + self.score_tree.nonpad_internal_count()
            + self.adj_tree.nonpad_internal_count())
            * 32
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let b_meta = vo.len();
        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        let mut total_h = 0usize;

        total_h += self
            .post_tree
            .prove_slots(sel, |c| graph.p_h[c], &mut cur, &mut nxt, vo);

        if v_s.is_empty() {
            put_hash(vo, &self.score_tree.root);
            total_h += 1;
        } else {
            total_h += self
                .score_tree
                .prove_slots(v_s, |u| graph.s_h[u], &mut cur, &mut nxt, vo);
        }

        if v_w.is_empty() {
            put_hash(vo, &self.adj_tree.root);
            total_h += 1;
        } else {
            total_h += self
                .adj_tree
                .prove_slots(v_w, |u| self.self_tails[u], &mut cur, &mut nxt, vo);
        }

        debug_assert_eq!(vo.len() - b_meta, total_h * 32);
        Ok((b_meta, total_h, None))
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_global_split(
    n_reach: usize,
    nc: usize,
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let b_meta = *pos;
    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();

    let post_pairs: Vec<(u32, Hash)> = sel
        .iter()
        .enumerate()
        .map(|(ci, &c)| (c, parsed.p_h[ci]))
        .collect();
    let post_root = CompactMht::verify_slots(nc, &post_pairs, vo, pos, &mut cur_p, &mut nxt_p)?;

    let s_root = if parsed.v_s.is_empty() {
        get_hash(vo, pos)?
    } else {
        let s_pairs: Vec<(u32, Hash)> = parsed.v_s.iter().map(|&u| (u, parsed.s_h[&u])).collect();
        CompactMht::verify_slots(n_reach, &s_pairs, vo, pos, &mut cur_p, &mut nxt_p)?
    };

    let w_root = if parsed.v_w.is_empty() {
        get_hash(vo, pos)?
    } else {
        let w_pairs: Vec<(u32, Hash)> = parsed
            .v_w
            .iter()
            .map(|&u| {
                let st = hash_node(TAG_SELF_TAIL, &parsed.a_h[&u], &combined_r[&u]);
                (u, st)
            })
            .collect();
        CompactMht::verify_slots(n_reach, &w_pairs, vo, pos, &mut cur_p, &mut nxt_p)?
    };

    let doc_root = hash_node(TAG_GLOBAL_SPLIT_JOIN, &s_root, &w_root);
    let got_root = hash_node(TAG_GLOBAL_ROOT, &post_root, &doc_root);
    let hash_bytes = *pos - b_meta;
    Ok((got_root, b_meta, hash_bytes / 32))
}

// =========================================================================
// 6 & 7. VIRTUAL-EP-MEST (0 FALLBACK ROOTS) & SINGLE-ROOT-MEST (REACHABLE-ONLY)
// =========================================================================

struct GlobalMestIndex {
    post_tree: CompactMht,
    mest: PtrTree,
    /// Per-doc flat tail `H(TAG_MEST_FLAT_JOIN, a_u, H(TAG_MEST_FLAT_TAIL, r_u, h_flat_u))`
    /// used when an uncovered `u in S \ W` (e.g. unexpanded entry point) must be opened directly.
    flat_tails: Vec<Hash>,
    root: Hash,
}

impl GlobalMestIndex {
    fn compute_flat_leaves(graph: &RelabeledGraph) -> (Vec<Hash>, Vec<Hash>) {
        let n = graph.n_reach;
        (0..n)
            .into_par_iter()
            .map_init(
                || (Vec::with_capacity(2048), Vec::with_capacity(64), Vec::with_capacity(64)),
                |(sc, uq, ps), u| {
                    uq.clear();
                    uq.extend_from_slice(&graph.adj[u]);
                    uq.sort_unstable();
                    uq.dedup();
                    ps.clear();
                    for &v in uq.iter() {
                        ps.push((v, graph.s_h[v as usize]));
                    }
                    let hf = hash_flat_nbrs(u as u32, ps, sc);
                    let tail = hash_node(
                        TAG_MEST_FLAT_JOIN,
                        &graph.a_h[u],
                        &hash_node(TAG_MEST_FLAT_TAIL, &graph.rerank_digests[u], &hf),
                    );
                    let leaf = hash_node(TAG_MEST_LEAF, &graph.s_h[u], &tail);
                    (leaf, tail)
                },
            )
            .unzip()
    }

    fn build_virtual_ep(graph: &RelabeledGraph) -> AdsResult<(Self, VirtualEpStats)> {
        let post_tree = CompactMht::build_parallel(graph.nc, |c| graph.p_h[c]);
        let (leaves, flat_tails) = Self::compute_flat_leaves(graph);
        let edge_w = compute_directed_affinity_weights(graph);
        let (mest, stats) = PtrTree::build_virtual_ep(graph, &edge_w, &leaves)?;
        let root = hash_node(TAG_GLOBAL_ROOT, &post_tree.root, &mest.root_hash);
        Ok((
            Self {
                post_tree,
                mest,
                flat_tails,
                root,
            },
            stats,
        ))
    }

    fn build_single_root(graph: &RelabeledGraph) -> Self {
        let post_tree = CompactMht::build_parallel(graph.nc, |c| graph.p_h[c]);
        let (leaves, flat_tails) = Self::compute_flat_leaves(graph);
        let edge_w = compute_directed_affinity_weights(graph);
        let mest = PtrTree::build_single_root(graph, &edge_w, &leaves);
        let root = hash_node(TAG_GLOBAL_ROOT, &post_tree.root, &mest.root_hash);
        Self {
            post_tree,
            mest,
            flat_tails,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        (self.post_tree.nonpad_internal_count() + self.mest.node_count() + self.flat_tails.len())
            * 32
            + self.mest.node_count() * 12
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let n = graph.n_reach;
        let mut is_s = vec![false; n];
        for &u in v_s {
            is_s[u as usize] = true;
        }
        let mut covered_s = vec![false; n];
        let mut unscored_nbrs = BTreeSet::new();
        for &u in v_w {
            covered_s[u as usize] = true;
            for &v in &graph.adj[u as usize] {
                if is_s[v as usize] {
                    covered_s[v as usize] = true;
                } else {
                    unscored_nbrs.insert(v);
                }
            }
        }
        let uncovered_s: Vec<u32> = v_s
            .iter()
            .copied()
            .filter(|&u| !covered_s[u as usize])
            .collect();

        // Write unscored neighbor hashes needed by flat_nbrs of v_w, plus direct tails for uncovered_s.
        let mut extra_hashes = 0usize;
        put_varint(vo, unscored_nbrs.len() as u32);
        let mut prev = 0u32;
        for (i, &w) in unscored_nbrs.iter().enumerate() {
            let delta = if i == 0 { w } else { w - prev - 1 };
            put_varint(vo, delta);
            prev = w;
            put_hash(vo, &graph.s_h[w as usize]);
            extra_hashes += 1;
        }
        for &u in &uncovered_s {
            put_hash(vo, &self.flat_tails[u as usize]);
            extra_hashes += 1;
        }

        let mut open_docs: Vec<u32> = Vec::with_capacity(v_w.len() + uncovered_s.len());
        open_docs.extend_from_slice(v_w);
        open_docs.extend_from_slice(&uncovered_s);
        open_docs.sort_unstable();

        let b_meta_before_mest = vo.len();
        let mut mark = vec![0u32; self.mest.node_count()];
        let mut mep = 0u32;
        let (mest_meta_b, mest_h) = self.mest.prove_docs(&open_docs, &mut mark, &mut mep, vo)?;

        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        let post_h = self
            .post_tree
            .prove_slots(sel, |c| graph.p_h[c], &mut cur, &mut nxt, vo);

        let total_h = extra_hashes + mest_h + post_h;
        // Report meta_bytes as non-hash framing bytes inside the tail.
        let b_meta = vo.len() - total_h * 32;
        let _ = (b_meta_before_mest, mest_meta_b);
        Ok((b_meta, total_h, None))
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_global_mest(
    n_reach: usize,
    nc: usize,
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let mut is_s = vec![false; n_reach];
    for &u in &parsed.v_s {
        is_s[u as usize] = true;
    }

    // Read unscored neighbor s_w hashes.
    let nu = get_varint(vo, pos)? as usize;
    if nu > n_reach {
        return Err(AdsError::MalformedProof("MeST unscored count oob".into()));
    }
    let mut unscored_map = BTreeMap::new();
    let mut prev = 0u32;
    for i in 0..nu {
        let delta = get_varint(vo, pos)?;
        let w = if i == 0 {
            delta
        } else {
            prev.checked_add(1)
                .and_then(|x| x.checked_add(delta))
                .ok_or_else(|| AdsError::MalformedProof("MeST unscored id overflow".into()))?
        };
        if (w as usize) >= n_reach || is_s[w as usize] {
            return Err(AdsError::MalformedProof(
                "MeST unscored neighbor out of range or overlaps S".into(),
            ));
        }
        prev = w;
        unscored_map.insert(w, get_hash(vo, pos)?);
    }

    // Deterministically compute expected leaf hashes for W and identify uncovered S\W docs.
    let mut covered_s = vec![false; n_reach];
    let mut leaf_map = BTreeMap::new();
    let mut sc = Vec::with_capacity(2048);
    let mut uq = Vec::with_capacity(64);
    let mut ps = Vec::with_capacity(64);

    for &u in &parsed.v_w {
        covered_s[u as usize] = true;
        uq.clear();
        uq.extend_from_slice(&parsed.adj[&u]);
        uq.sort_unstable();
        uq.dedup();
        ps.clear();
        for &v in &uq {
            if is_s[v as usize] {
                covered_s[v as usize] = true;
                ps.push((v, parsed.s_h[&v]));
            } else {
                let &sv = unscored_map.get(&v).ok_or_else(|| {
                    AdsError::VerificationFailed("MeST missing unscored neighbor s_v".into())
                })?;
                ps.push((v, sv));
            }
        }
        let hf = hash_flat_nbrs(u, &ps, &mut sc);
        let lh = leaf_mest_flat(&parsed.s_h[&u], &parsed.a_h[&u], &combined_r[&u], &hf);
        leaf_map.insert(u, lh);
    }

    let uncovered_s: Vec<u32> = parsed
        .v_s
        .iter()
        .copied()
        .filter(|&u| !covered_s[u as usize])
        .collect();
    for &u in &uncovered_s {
        let tail = get_hash(vo, pos)?;
        leaf_map.insert(u, hash_node(TAG_MEST_LEAF, &parsed.s_h[&u], &tail));
    }

    let mut expected_open: Vec<u32> = Vec::with_capacity(parsed.v_w.len() + uncovered_s.len());
    expected_open.extend_from_slice(&parsed.v_w);
    expected_open.extend_from_slice(&uncovered_s);
    expected_open.sort_unstable();

    let (mest_root, mest_h) = verify_ptr_mest(vo, pos, &expected_open, |d| {
        leaf_map
            .get(&d)
            .copied()
            .ok_or_else(|| AdsError::VerificationFailed("MeST missing opened leaf".into()))
    })?;

    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();
    let post_pairs: Vec<(u32, Hash)> = sel
        .iter()
        .enumerate()
        .map(|(ci, &c)| (c, parsed.p_h[ci]))
        .collect();
    let post_before = *pos;
    let post_root = CompactMht::verify_slots(nc, &post_pairs, vo, pos, &mut cur_p, &mut nxt_p)?;
    let post_h = (*pos - post_before) / 32;

    let got_root = hash_node(TAG_GLOBAL_ROOT, &post_root, &mest_root);
    let total_h = nu + uncovered_s.len() + mest_h + post_h;
    let b_meta = (*pos).saturating_sub(total_h * 32);
    Ok((got_root, b_meta, total_h))
}

// =========================================================================
// 8. CAM-MEST (Per-Cluster Reachable-Only Local MeST + Top Cluster MHT)
// =========================================================================

struct CamMestIndex {
    tails: Vec<Vec<Hash>>,
    local_trees: Vec<PtrTree>,
    cl_roots: Vec<Hash>,
    top_tree: CompactMht,
    root: Hash,
}

impl CamMestIndex {
    fn build(graph: &RelabeledGraph) -> Self {
        let n = graph.n_reach;
        let nc = graph.nc;
        let self_tails = self_tails_vec(graph);
        let edge_w = compute_directed_affinity_weights(graph);

        let per_c: Vec<(Vec<Hash>, PtrTree, Hash)> = (0..nc)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![0u32; n],
                        0u32,
                        vec![u32::MAX; n],
                        Vec::with_capacity(2048),
                        Vec::with_capacity(64),
                    )
                },
                |(in_c, ep, g2l, sha_sc, qbuf), c| {
                    let pl = &graph.postings[c];
                    let m = pl.len();
                    if m == 0 {
                        return (
                            Vec::new(),
                            PtrTree::build_cluster_local(&[], None, graph, &edge_w, &[], g2l),
                            NIL,
                        );
                    }
                    *ep = ep.wrapping_add(1);
                    if *ep == 0 {
                        in_c.fill(0);
                        *ep = 1;
                    }
                    let tag = *ep;
                    for &u in pl {
                        in_c[u as usize] = tag;
                    }
                    let mut leaves = Vec::with_capacity(m);
                    let mut tails = Vec::with_capacity(m);
                    for &u in pl {
                        let ui = u as usize;
                        let bh = hash_proj_b(
                            c as u32,
                            u,
                            &graph.adj[ui],
                            in_c,
                            tag,
                            &graph.s_h,
                            sha_sc,
                            qbuf,
                        );
                        let tail = hash_node(TAG_PROJ_TAIL, &self_tails[ui], &bh);
                        let leaf = hash_node(TAG_PROJ_LEAF, &graph.s_h[ui], &tail);
                        tails.push(tail);
                        leaves.push(leaf);
                    }
                    let lt = PtrTree::build_cluster_local(
                        pl,
                        graph.cluster_entries[c],
                        graph,
                        &edge_w,
                        &leaves,
                        g2l,
                    );
                    let rc = hash_node(TAG_CAM_MEST_ROOT, &graph.p_h[c], &lt.root_hash);
                    (tails, lt, rc)
                },
            )
            .collect();

        let mut tails = Vec::with_capacity(nc);
        let mut local_trees = Vec::with_capacity(nc);
        let mut cl_roots = Vec::with_capacity(nc);
        for (t, lt, rc) in per_c {
            tails.push(t);
            local_trees.push(lt);
            cl_roots.push(rc);
        }
        let top_tree = CompactMht::build_parallel(nc, |c| cl_roots[c]);
        let root = top_tree.root;
        Self {
            tails,
            local_trees,
            cl_roots,
            top_tree,
            root,
        }
    }

    fn estimated_bytes(&self) -> usize {
        let lt_nodes: usize = self.local_trees.iter().map(PtrTree::node_count).sum();
        let sum_mc: usize = self.tails.iter().map(Vec::len).sum();
        (lt_nodes + sum_mc + self.cl_roots.len() + self.top_tree.nonpad_internal_count()) * 32
            + lt_nodes * 12
    }

    fn prove(
        &self,
        graph: &RelabeledGraph,
        sel: &[u32],
        v_s: &[u32],
        v_w: &[u32],
        vo: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize, Option<usize>)> {
        let n = graph.n_reach;
        let ns = sel.len();
        let open_rows_ci = plan_cam_mest_routing(
            n,
            sel,
            v_s,
            v_w,
            |ci| &graph.postings[sel[ci] as usize],
            |u| &graph.adj[u as usize],
        )?;

        let mut is_s = vec![false; n];
        for &u in v_s {
            is_s[u as usize] = true;
        }
        let mut cl_tag = vec![0u32; n];
        let mut ep = 0u32;
        let mut sha_sc = Vec::with_capacity(2048);
        let mut qbuf = Vec::with_capacity(64);
        let mut mark = Vec::new();
        let mut mep = 0u32;
        let mut total_h = 0usize;

        for ci in 0..ns {
            let c = sel[ci] as usize;
            let pl = &graph.postings[c];
            if pl.is_empty() {
                continue;
            }
            if open_rows_ci[ci].is_empty() {
                put_hash(vo, &self.local_trees[c].root_hash);
                total_h += 1;
                continue;
            }
            ep += 1;
            let cl_ep = ep;
            for &u in pl {
                cl_tag[u as usize] = cl_ep;
            }
            let mut slots = Vec::with_capacity(open_rows_ci[ci].len());
            for &(sl, u, is_w_open) in &open_rows_ci[ci] {
                slots.push(sl);
                let ui = u as usize;
                if is_w_open {
                    let blocked = graph.adj[ui]
                        .iter()
                        .any(|&v| cl_tag[v as usize] == cl_ep && !is_s[v as usize]);
                    if blocked {
                        let bh = hash_proj_b(
                            c as u32,
                            u,
                            &graph.adj[ui],
                            &cl_tag,
                            cl_ep,
                            &graph.s_h,
                            &mut sha_sc,
                            &mut qbuf,
                        );
                        put_hash(vo, &bh);
                        total_h += 1;
                    }
                } else {
                    put_hash(vo, &self.tails[c][sl as usize]);
                    total_h += 1;
                }
            }
            let lt = &self.local_trees[c];
            if mark.len() < lt.node_count() {
                mark.resize(lt.node_count(), 0);
            }
            let (_, lt_h) = lt.prove_docs(&slots, &mut mark, &mut mep, vo)?;
            total_h += lt_h;
        }

        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        total_h += self
            .top_tree
            .prove_slots(sel, |c| self.cl_roots[c], &mut cur, &mut nxt, vo);
        let b_meta = vo.len().saturating_sub(total_h * 32);
        Ok((b_meta, total_h, None))
    }
}

/// Deterministic zero-meta router shared identically by `CamMest` prover & verifier.
fn plan_cam_mest_routing<'a, FP, FA>(
    n_reach: usize,
    sel: &[u32],
    v_s: &[u32],
    v_w: &[u32],
    posting_of: FP,
    adj_of: FA,
) -> AdsResult<Vec<Vec<(u32, u32, bool)>>>
where
    FP: Fn(usize) -> &'a [u32],
    FA: Fn(u32) -> &'a [u32],
{
    let ns = sel.len();
    let mut is_s = vec![false; n_reach];
    let mut is_w = vec![false; n_reach];
    for &u in v_s {
        is_s[u as usize] = true;
    }
    for &u in v_w {
        is_w[u as usize] = true;
    }
    let scan = scan_selected_clusters(ns, n_reach, &is_s, &is_w, &posting_of);

    let mut best_ci = vec![u32::MAX; n_reach];
    let mut best_sl = vec![0u32; n_reach];
    let mut best_dens = vec![0u64; n_reach];
    for ci in 0..ns {
        if scan.hit_s[ci] == 0 {
            continue;
        }
        let db = ((scan.hit_s[ci] as f64) / (scan.cl_lens[ci] as f64)).to_bits();
        let cid = sel[ci];
        for &(sl, u) in &scan.s_hits_ci[ci] {
            let ui = u as usize;
            if best_ci[ui] == u32::MAX
                || db > best_dens[ui]
                || (db == best_dens[ui] && cid < sel[best_ci[ui] as usize])
            {
                best_ci[ui] = ci as u32;
                best_sl[ui] = sl;
                best_dens[ui] = db;
            }
        }
    }

    let mut open_rows_ci = vec![Vec::<(u32, u32, bool)>::new(); ns];
    let mut covered = vec![false; n_reach];
    let mut cl_tag = vec![0u32; n_reach];

    // Place every u in W in its highest-density cluster; if unblocked in that cluster, cover Q_c(u).
    for &u in v_w {
        let ui = u as usize;
        let bci = best_ci[ui];
        if bci == u32::MAX {
            return Err(AdsError::VerificationFailed(
                "CamMest W doc missing from selected clusters".into(),
            ));
        }
        open_rows_ci[bci as usize].push((best_sl[ui], u, true));
        covered[ui] = true;
    }
    for ci in 0..ns {
        if open_rows_ci[ci].is_empty() {
            continue;
        }
        let pl = posting_of(ci);
        let tag = (ci as u32) + 1;
        for &u in pl {
            cl_tag[u as usize] = tag;
        }
        for &(_, u, _) in &open_rows_ci[ci] {
            let adj = adj_of(u);
            let blocked = adj
                .iter()
                .any(|&v| cl_tag[v as usize] == tag && !is_s[v as usize]);
            if !blocked {
                for &v in adj {
                    if cl_tag[v as usize] == tag {
                        covered[v as usize] = true;
                    }
                }
            }
        }
    }

    // Any remaining uncovered S \ W opens directly in its highest-density cluster.
    for &u in v_s {
        let ui = u as usize;
        if !covered[ui] {
            let bci = best_ci[ui];
            if bci == u32::MAX {
                return Err(AdsError::VerificationFailed(
                    "CamMest S\\W doc missing from selected clusters".into(),
                ));
            }
            open_rows_ci[bci as usize].push((best_sl[ui], u, false));
            covered[ui] = true;
        }
    }

    for rows in &mut open_rows_ci {
        rows.sort_unstable_by_key(|x| x.0);
    }
    Ok(open_rows_ci)
}

#[allow(clippy::too_many_arguments)]
fn verify_cam_mest(
    n_reach: usize,
    nc: usize,
    sel: &[u32],
    parsed: &ParsedAdsPayload,
    combined_r: &BTreeMap<u32, Hash>,
    vo: &[u8],
    pos: &mut usize,
) -> AdsResult<(Hash, usize, usize)> {
    let ns = sel.len();
    let open_rows_ci = plan_cam_mest_routing(
        n_reach,
        sel,
        &parsed.v_s,
        &parsed.v_w,
        |ci| &parsed.postings[ci],
        |u| parsed.adj[&u].as_slice(),
    )?;

    let mut is_s = vec![false; n_reach];
    let mut s_arr = vec![NIL; n_reach];
    for (&u, &h) in &parsed.s_h {
        is_s[u as usize] = true;
        s_arr[u as usize] = h;
    }

    let mut cl_tag = vec![0u32; n_reach];
    let mut ep = 0u32;
    let mut sha_sc = Vec::with_capacity(2048);
    let mut qbuf = Vec::with_capacity(64);
    let mut top_pairs = Vec::with_capacity(ns);
    let mut total_h = 0usize;

    for ci in 0..ns {
        let c = sel[ci];
        let pl = &parsed.postings[ci];
        if pl.is_empty() {
            top_pairs.push((c, NIL));
            continue;
        }
        if open_rows_ci[ci].is_empty() {
            let lr = get_hash(vo, pos)?;
            total_h += 1;
            top_pairs.push((c, hash_node(TAG_CAM_MEST_ROOT, &parsed.p_h[ci], &lr)));
            continue;
        }
        ep += 1;
        let cl_ep = ep;
        for &u in pl {
            cl_tag[u as usize] = cl_ep;
        }

        let mut expected_slots = Vec::with_capacity(open_rows_ci[ci].len());
        let mut leaf_by_slot = BTreeMap::new();
        for &(sl, u, is_w_open) in &open_rows_ci[ci] {
            expected_slots.push(sl);
            let su = parsed.s_h[&u];
            let tail = if is_w_open {
                let adj = &parsed.adj[&u];
                let blocked = adj
                    .iter()
                    .any(|&v| cl_tag[v as usize] == cl_ep && !is_s[v as usize]);
                let bh = if blocked {
                    total_h += 1;
                    get_hash(vo, pos)?
                } else {
                    hash_proj_b(c, u, adj, &cl_tag, cl_ep, &s_arr, &mut sha_sc, &mut qbuf)
                };
                let self_tail = hash_node(TAG_SELF_TAIL, &parsed.a_h[&u], &combined_r[&u]);
                hash_node(TAG_PROJ_TAIL, &self_tail, &bh)
            } else {
                total_h += 1;
                get_hash(vo, pos)?
            };
            leaf_by_slot.insert(sl, hash_node(TAG_PROJ_LEAF, &su, &tail));
        }

        let (lr, lt_h) = verify_ptr_mest(vo, pos, &expected_slots, |sl| {
            leaf_by_slot
                .get(&sl)
                .copied()
                .ok_or_else(|| AdsError::VerificationFailed("CamMest missing slot leaf".into()))
        })?;
        total_h += lt_h;
        top_pairs.push((c, hash_node(TAG_CAM_MEST_ROOT, &parsed.p_h[ci], &lr)));
    }

    let mut cur_p = Vec::new();
    let mut nxt_p = Vec::new();
    let top_before = *pos;
    let got_root = CompactMht::verify_slots(nc, &top_pairs, vo, pos, &mut cur_p, &mut nxt_p)?;
    total_h += (*pos - top_before) / 32;
    let b_meta = (*pos).saturating_sub(total_h * 32);
    Ok((got_root, b_meta, total_h))
}
