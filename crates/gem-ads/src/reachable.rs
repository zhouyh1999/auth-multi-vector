//! Strict Reachable-Only ADS preprocessing (`AGENTS.md` §1) and physical relabeling (0 B client map).

use std::collections::BTreeSet;
use std::time::Instant;

use gem_core::{GemError, Result as CoreResult};
use gem_search::{SearchAccessV3, SearchIndexV3};
use rayon::prelude::*;

use crate::error::{AdsError, AdsResult};
use crate::hash::{Hash, hash_adj, hash_posting, hash_score, synthetic_rerank_digest};

/// Raw graph input prior to Reachable-Only filtering and offline relabeling.
#[derive(Clone, Debug)]
pub struct ReachableInput {
    pub n_orig: usize,
    pub nc: usize,
    /// Fixed deterministic entry document ID (in `0..n_orig`) per coarse cluster `c`.
    pub cluster_entries: Vec<Option<u32>>,
    /// Coarse cluster posting lists `P_c` (document IDs in `0..n_orig`).
    pub postings: Vec<Vec<u32>>,
    /// Per-document token counts (indexed by original `doc_id`).
    pub token_counts: Vec<u16>,
    /// Per-document fine compact codes (may contain duplicates; deduplicated for QCH/W09).
    pub codes: Vec<Vec<u32>>,
    /// Original directed adjacency lists (exact neighbor order preserved).
    pub adj: Vec<Vec<u32>>,
    /// Per-document rerank commitment `r_u` (indexed by original `doc_id`).
    pub rerank_digests: Vec<Hash>,
}

impl ReachableInput {
    /// Construct from a `gem_search::SearchIndexV3` plus optional real dual-binding `r_u` digests.
    pub fn from_search_index(
        index: &SearchIndexV3,
        rerank_digests: Option<&[Hash]>,
    ) -> AdsResult<Self> {
        let n_orig = index.documents.len();
        let nc = index.cluster_entries.len();
        if let Some(rd) = rerank_digests {
            if rd.len() != n_orig {
                return Err(AdsError::InvalidInput(format!(
                    "rerank_digests len {} != n_orig {}",
                    rd.len(),
                    n_orig
                )));
            }
        }

        let mut postings = vec![Vec::<u32>::new(); nc];
        let mut token_counts = Vec::with_capacity(n_orig);
        let mut codes = Vec::with_capacity(n_orig);
        let mut adj = Vec::with_capacity(n_orig);
        let mut digests = Vec::with_capacity(n_orig);

        for (expected_id, doc) in index.documents.iter().enumerate() {
            if doc.doc_id as usize != expected_id {
                return Err(AdsError::InvalidInput(format!(
                    "non-canonical SearchDocumentV3 doc_id {} at slot {}",
                    doc.doc_id, expected_id
                )));
            }
            for &c in &doc.cluster_ids {
                if (c as usize) >= nc {
                    return Err(AdsError::InvalidInput(format!(
                        "doc {} cluster_id {} >= nc {}",
                        doc.doc_id, c, nc
                    )));
                }
                postings[c as usize].push(doc.doc_id);
            }
            token_counts.push(doc.token_count);
            codes.push(doc.compact_codes.clone());
            adj.push(doc.adjacency.clone());
            digests.push(match rerank_digests {
                Some(rd) => rd[expected_id],
                None => synthetic_rerank_digest(doc.doc_id, doc.token_count),
            });
        }
        for pl in &mut postings {
            pl.sort_unstable();
            pl.dedup();
        }
        Ok(Self {
            n_orig,
            nc,
            cluster_entries: index.cluster_entries.clone(),
            postings,
            token_counts,
            codes,
            adj,
            rerank_digests: digests,
        })
    }
}

/// Strictly Reachable-Only directed graph `G[V_reach]` prior to offline permutation.
///
/// Guarantees (enforced at construction):
/// 1. `V_reach = Reachable_directed(Real_EPs)` where `Real_EPs = dedup(cluster_entries.flatten())`.
/// 2. **Out-edge closure**: every directed edge `(u -> v)` with `u in V_reach` has `v in V_reach`.
/// 3. **Consistent postings**: every posting list is filtered to `P_c ∩ V_reach`, strictly sorted.
/// 4. Every non-empty `cluster_entries[c]` is in `V_reach` and belongs to `P_c ∩ V_reach`.
#[derive(Clone, Debug)]
pub struct ReachableGraph {
    pub n_orig: usize,
    pub n_reach: usize,
    pub n_excluded: usize,
    pub n_real_eps: usize,
    pub nc: usize,
    /// `reach_to_orig[r]` = original document ID in `0..n_orig`.
    pub reach_to_orig: Vec<u32>,
    /// `orig_to_reach[orig_id]` = compact reachable ID in `0..n_reach`, or `u32::MAX` if unreachable.
    pub orig_to_reach: Vec<u32>,
    /// Reachable-only entry doc ID per cluster (in `0..n_reach`).
    pub cluster_entries: Vec<Option<u32>>,
    /// Deduplicated real entry points in `0..n_reach`, preserving first-seen cluster order.
    pub real_eps: Vec<u32>,
    /// Filtered posting lists `P_c ∩ V_reach` (strictly sorted ascending in `0..n_reach`).
    pub postings: Vec<Vec<u32>>,
    pub token_counts: Vec<u16>,
    /// Strictly sorted deduplicated fine codes per reachable doc.
    pub unique_codes: Vec<Vec<u32>>,
    /// Original directed adjacency lists remapped to `0..n_reach`, preserving exact neighbor order.
    pub adj: Vec<Vec<u32>>,
    pub rerank_digests: Vec<Hash>,
}

impl ReachableGraph {
    pub fn build(input: &ReachableInput) -> AdsResult<Self> {
        let n_orig = input.n_orig;
        let nc = input.nc;
        if input.cluster_entries.len() != nc || input.postings.len() != nc {
            return Err(AdsError::InvalidInput(
                "cluster_entries/postings length mismatch".into(),
            ));
        }
        if input.token_counts.len() != n_orig
            || input.codes.len() != n_orig
            || input.adj.len() != n_orig
            || input.rerank_digests.len() != n_orig
        {
            return Err(AdsError::InvalidInput(
                "per-document array length mismatch".into(),
            ));
        }

        // 1. Collect deduplicated Real_EPs in cluster order and run directed BFS.
        let mut reachable = vec![false; n_orig];
        let mut queue = Vec::with_capacity(n_orig);
        let mut real_eps_orig = Vec::new();
        for (c, entry_opt) in input.cluster_entries.iter().enumerate() {
            if let Some(ep) = *entry_opt {
                let epi = ep as usize;
                if epi >= n_orig {
                    return Err(AdsError::InvalidInput(format!(
                        "cluster {} entry {} >= n_orig {}",
                        c, ep, n_orig
                    )));
                }
                if !reachable[epi] {
                    reachable[epi] = true;
                    real_eps_orig.push(ep);
                    queue.push(ep);
                }
            }
        }
        let n_real_eps = real_eps_orig.len();

        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &v in &input.adj[u] {
                let vi = v as usize;
                if vi >= n_orig {
                    return Err(AdsError::InvalidInput(format!(
                        "doc {} directed neighbor {} >= n_orig {}",
                        u, v, n_orig
                    )));
                }
                if !reachable[vi] {
                    reachable[vi] = true;
                    queue.push(v);
                }
            }
        }

        // Compact reachable documents in ascending original doc_id order so DocId mode is canonical.
        let mut reach_to_orig = Vec::with_capacity(queue.len());
        let mut orig_to_reach = vec![u32::MAX; n_orig];
        for (orig_id, &is_r) in reachable.iter().enumerate() {
            if is_r {
                let rid = reach_to_orig.len() as u32;
                orig_to_reach[orig_id] = rid;
                reach_to_orig.push(orig_id as u32);
            }
        }
        let n_reach = reach_to_orig.len();
        let n_excluded = n_orig - n_reach;

        // 2. Remap cluster_entries and real_eps.
        let mut cluster_entries = Vec::with_capacity(nc);
        for &entry_opt in &input.cluster_entries {
            cluster_entries.push(entry_opt.map(|ep| {
                let rid = orig_to_reach[ep as usize];
                debug_assert_ne!(rid, u32::MAX);
                rid
            }));
        }
        let real_eps: Vec<u32> = real_eps_orig
            .into_iter()
            .map(|ep| {
                let rid = orig_to_reach[ep as usize];
                debug_assert_ne!(rid, u32::MAX);
                rid
            })
            .collect();

        // 3. Filter posting lists strictly to P_c ∩ V_reach.
        let mut postings = Vec::with_capacity(nc);
        for (c, pl) in input.postings.iter().enumerate() {
            let mut filtered = Vec::with_capacity(pl.len());
            for &orig_u in pl {
                let ui = orig_u as usize;
                if ui >= n_orig {
                    return Err(AdsError::InvalidInput(format!(
                        "cluster {} posting doc {} >= n_orig {}",
                        c, orig_u, n_orig
                    )));
                }
                let rid = orig_to_reach[ui];
                if rid != u32::MAX {
                    filtered.push(rid);
                }
            }
            filtered.sort_unstable();
            filtered.dedup();
            // Verify entry belongs to P_c ∩ V_reach if entry is present.
            if let Some(ep_r) = cluster_entries[c] {
                if filtered.binary_search(&ep_r).is_err() {
                    return Err(AdsError::InvalidInput(format!(
                        "cluster {} entry (orig {}) not present in its posting list",
                        c, reach_to_orig[ep_r as usize]
                    )));
                }
            }
            postings.push(filtered);
        }

        // 4. Remap per-document metadata, deduplicated fine codes, and directed adjacency lists.
        // Assert out-edge closure strictly.
        let mut token_counts = Vec::with_capacity(n_reach);
        let mut unique_codes = Vec::with_capacity(n_reach);
        let mut adj = Vec::with_capacity(n_reach);
        let mut rerank_digests = Vec::with_capacity(n_reach);

        for &orig_u in &reach_to_orig {
            let ui = orig_u as usize;
            token_counts.push(input.token_counts[ui]);

            let mut uq = input.codes[ui].clone();
            uq.sort_unstable();
            uq.dedup();
            if uq.is_empty() {
                return Err(AdsError::InvalidInput(format!(
                    "reachable doc {} has empty fine codes",
                    orig_u
                )));
            }
            unique_codes.push(uq);

            let mut mapped_adj = Vec::with_capacity(input.adj[ui].len());
            for &orig_v in &input.adj[ui] {
                let rv = orig_to_reach[orig_v as usize];
                if rv == u32::MAX {
                    return Err(AdsError::ReachableOnlyViolation(format!(
                        "out-edge closure violated: reachable doc {} -> unreachable doc {}",
                        orig_u, orig_v
                    )));
                }
                mapped_adj.push(rv);
            }
            adj.push(mapped_adj);
            rerank_digests.push(input.rerank_digests[ui]);
        }

        Ok(Self {
            n_orig,
            n_reach,
            n_excluded,
            n_real_eps,
            nc,
            reach_to_orig,
            orig_to_reach,
            cluster_entries,
            real_eps,
            postings,
            token_counts,
            unique_codes,
            adj,
            rerank_digests,
        })
    }

    /// Check whether an original doc ID is inside `V_reach`.
    #[inline(always)]
    pub fn is_orig_reachable(&self, orig_doc_id: u32) -> bool {
        self.orig_to_reach
            .get(orig_doc_id as usize)
            .is_some_and(|&r| r != u32::MAX)
    }
}

/// Physically relabeled Reachable-Only graph in `new_id in [0, n_reach)` space (0 B client map).
///
/// Implements `gem_search::SearchAccessV3` directly so deterministic GEM search executes natively
/// over `new_id` with exact original directed adjacency lists.
#[derive(Clone, Debug)]
pub struct RelabeledGraph {
    pub n_orig: usize,
    pub n_reach: usize,
    pub n_excluded: usize,
    pub n_real_eps: usize,
    pub nc: usize,
    /// `new_to_orig[new_id]` = original doc ID in `0..n_orig`.
    pub new_to_orig: Vec<u32>,
    /// `orig_to_new[orig_id]` = `new_id` in `0..n_reach`, or `u32::MAX` if unreachable.
    pub orig_to_new: Vec<u32>,
    /// Entry `new_id` per coarse cluster `c`.
    pub cluster_entries: Vec<Option<u32>>,
    /// Deduplicated real entry points in `new_id` space.
    pub real_eps: Vec<u32>,
    /// Filtered posting lists `P_c ∩ V_reach`, in committed leaf order.
    pub postings: Vec<Vec<u32>>,
    /// Per-doc sorted coarse cluster memberships (for `SearchAccessV3::membership` & MeST affinity).
    pub doc_clusters: Vec<Vec<u32>>,
    pub token_counts: Vec<u16>,
    /// Strictly sorted deduplicated fine codes per `new_id`.
    pub unique_codes: Vec<Vec<u32>>,
    /// Original **directed** adjacency lists in `new_id` space (exact original order preserved!).
    pub adj: Vec<Vec<u32>>,
    /// Dual-binding rerank digest `r_u` per `new_id`.
    pub rerank_digests: Vec<Hash>,
    /// Precomputed leaf/component hashes: `s_h[u]`, `a_h[u]`, `p_h[c]`.
    pub s_h: Vec<Hash>,
    pub a_h: Vec<Hash>,
    pub p_h: Vec<Hash>,
    pub hash_build_secs: f64,
}

impl RelabeledGraph {
    /// Apply offline permutation `order` (`order[new_id] = reach_id`, bijection over `0..n_reach`)
    /// to construct the physically relabeled graph and precompute `s_h`, `a_h`, `p_h` in parallel.
    pub fn from_reachable_with_order(rg: &ReachableGraph, order: &[u32]) -> AdsResult<Self> {
        let n = rg.n_reach;
        if order.len() != n {
            return Err(AdsError::InvalidOrder(format!(
                "order length {} != n_reach {}",
                order.len(),
                n
            )));
        }
        let mut reach_to_new = vec![u32::MAX; n];
        for (new_id, &rid) in order.iter().enumerate() {
            let ri = rid as usize;
            if ri >= n {
                return Err(AdsError::InvalidOrder(format!(
                    "order[{}] = {} >= n_reach {}",
                    new_id, rid, n
                )));
            }
            if reach_to_new[ri] != u32::MAX {
                return Err(AdsError::InvalidOrder(format!(
                    "duplicate reach_id {} in order",
                    rid
                )));
            }
            reach_to_new[ri] = new_id as u32;
        }

        let mut new_to_orig = Vec::with_capacity(n);
        let mut orig_to_new = vec![u32::MAX; rg.n_orig];
        for (new_id, &rid) in order.iter().enumerate() {
            let orig = rg.reach_to_orig[rid as usize];
            new_to_orig.push(orig);
            orig_to_new[orig as usize] = new_id as u32;
        }

        let cluster_entries: Vec<Option<u32>> = rg
            .cluster_entries
            .iter()
            .map(|opt| opt.map(|rid| reach_to_new[rid as usize]))
            .collect();

        let real_eps: Vec<u32> = rg
            .real_eps
            .iter()
            .map(|&rid| reach_to_new[rid as usize])
            .collect();

        let postings: Vec<Vec<u32>> = rg
            .postings
            .par_iter()
            .map(|pl| {
                let mut mapped: Vec<u32> =
                    pl.iter().map(|&rid| reach_to_new[rid as usize]).collect();
                mapped.sort_unstable();
                mapped
            })
            .collect();

        let mut doc_clusters = vec![Vec::<u32>::new(); n];
        for (c, pl) in postings.iter().enumerate() {
            for &u in pl {
                doc_clusters[u as usize].push(c as u32);
            }
        }

        let mut token_counts = Vec::with_capacity(n);
        let mut unique_codes = Vec::with_capacity(n);
        let mut adj: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut rerank_digests = Vec::with_capacity(n);
        for &rid in order {
            let ri = rid as usize;
            token_counts.push(rg.token_counts[ri]);
            unique_codes.push(rg.unique_codes[ri].clone());
            adj.push(
                rg.adj[ri]
                    .iter()
                    .map(|&rv| reach_to_new[rv as usize])
                    .collect(),
            );
            rerank_digests.push(rg.rerank_digests[ri]);
        }

        let t0 = Instant::now();
        let (s_h, a_h): (Vec<Hash>, Vec<Hash>) = (0..n)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(1024),
                |sc, u| {
                    let sh = hash_score(u as u32, &unique_codes[u], sc);
                    let ah = hash_adj(u as u32, &adj[u], sc);
                    (sh, ah)
                },
            )
            .unzip();

        let p_h: Vec<Hash> = postings
            .par_iter()
            .enumerate()
            .map_init(
                || Vec::with_capacity(2048),
                |sc, (c, pl)| hash_posting(c as u32, pl, sc),
            )
            .collect();
        let hash_build_secs = t0.elapsed().as_secs_f64();

        Ok(Self {
            n_orig: rg.n_orig,
            n_reach: n,
            n_excluded: rg.n_excluded,
            n_real_eps: rg.n_real_eps,
            nc: rg.nc,
            new_to_orig,
            orig_to_new,
            cluster_entries,
            real_eps,
            postings,
            doc_clusters,
            token_counts,
            unique_codes,
            adj,
            rerank_digests,
            s_h,
            a_h,
            p_h,
            hash_build_secs,
        })
    }

    /// Change only ADS slots. The search IDs, directed rows and membership index stay fixed.
    pub fn with_leaf_orders(mut self, orders: Vec<Vec<u32>>) -> AdsResult<Self> {
        if orders.len() != self.nc {
            return Err(AdsError::InvalidOrder("wrong cluster count".into()));
        }
        self.p_h = orders
            .par_iter()
            .enumerate()
            .map(|(c, row)| {
                let mut members = row.clone();
                members.sort_unstable();
                let mut expected = self.postings[c].clone();
                expected.sort_unstable();
                if members != expected {
                    return Err(AdsError::InvalidOrder(format!(
                        "invalid leaf permutation in cluster {c}"
                    )));
                }
                Ok(hash_posting(c as u32, row, &mut Vec::new()))
            })
            .collect::<AdsResult<_>>()?;
        self.postings = orders;
        Ok(self)
    }

    /// Convenience helper for identity (DocId) ordering over `ReachableGraph`.
    pub fn from_reachable_identity(rg: &ReachableGraph) -> AdsResult<Self> {
        let order: Vec<u32> = (0..rg.n_reach as u32).collect();
        Self::from_reachable_with_order(rg, &order)
    }

    /// Collect sorted deduplicated union `W = X^exp ∪ R` from a `ComponentUsageV3`.
    pub fn derive_sw_sets(
        usage: &gem_search::ComponentUsageV3,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let s: Vec<u32> = usage.codes.iter().copied().collect();
        let r: Vec<u32> = usage.raw.iter().copied().collect();
        let mut w_set: BTreeSet<u32> = usage.adjacency.iter().copied().collect();
        w_set.extend(usage.raw.iter().copied());
        let w: Vec<u32> = w_set.into_iter().collect();
        (s, w, r)
    }
}

impl SearchAccessV3 for RelabeledGraph {
    fn metadata(&self, id: u32) -> CoreResult<u16> {
        self.token_counts
            .get(id as usize)
            .copied()
            .ok_or(GemError::InvalidManifest)
    }

    fn membership(&self, id: u32) -> CoreResult<&[u32]> {
        self.doc_clusters
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(GemError::InvalidManifest)
    }

    fn entry_member(&self, id: u32, cluster: u32) -> CoreResult<bool> {
        if cluster as usize >= self.nc {
            return Err(GemError::InvalidManifest);
        }
        Ok(self.membership(id)?.binary_search(&cluster).is_ok())
    }

    fn neighbor_member(&self, id: u32, selected: &[u32]) -> CoreResult<bool> {
        let mem = self.membership(id)?;
        let (mut i, mut j) = (0usize, 0usize);
        while i < mem.len() && j < selected.len() {
            match mem[i].cmp(&selected[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => return Ok(true),
            }
        }
        Ok(false)
    }

    fn codes(&self, id: u32) -> CoreResult<&[u32]> {
        self.unique_codes
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(GemError::InvalidManifest)
    }

    fn adjacency(&self, id: u32) -> CoreResult<&[u32]> {
        self.adj
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(GemError::InvalidManifest)
    }
}
