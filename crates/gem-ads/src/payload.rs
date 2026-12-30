//! Canonical ADS VO payload codec, untrusted replay view, verified graph view, and billing metrics.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use gem_core::{GemError, Result as CoreResult};
use gem_search::SearchAccessV3;
use serde::{Deserialize, Serialize};

use crate::error::{AdsError, AdsResult};
use crate::hash::{
    BitReader, BitWriter, Hash, get_hash, get_varint, get_zigzag, hash_adj, hash_posting,
    hash_score, put_hash, put_varint, put_zigzag,
};
use crate::reachable::RelabeledGraph;

fn posting_width(n: usize) -> usize {
    (usize::BITS - n.saturating_sub(1).leading_zeros()).clamp(1, 32) as usize
}

/// Server-side counts only. Diagnostics never enter the wire payload.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProjCounts {
    pub top: usize,
    pub siblings: usize,
    pub idle_roots: usize,
    pub neighbor_groups: usize,
    pub self_tails: usize,
    pub hidden_roots: usize,
    pub fork_by_depth: Vec<usize>,
    /// Eq. (23) plus actual top proof, before ANY local sibling discounts.
    pub unfolded_h: usize,
    /// Requested (cluster, logical document) pairs before bitmap canonicalization.
    pub raw_cover: Vec<(u32, u32)>,
    pub padding_credit: usize,
    pub known_credit: usize,
    /// Total discount, including the public padding.
    pub fold_credit: usize,
    /// Layout-independent offer choice, counted on this layout. No extra VO is sent.
    pub fixed_cover_h: usize,
    pub fixed_cover: Vec<(u32, u32)>,
}

/// Detailed byte, hash, and latency accounting for a single ADS proof & verification.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AdsBill {
    pub proj: Option<ProjCounts>,
    pub postings_bytes: usize,
    pub codes_bytes: usize,
    pub adj_bytes: usize,
    pub rerank_digest_bytes: usize,
    pub meta_bytes: usize,
    pub ads_hash_bytes: usize,
    pub total_bytes: usize,
    pub hash_count: usize,
    pub lb_hash_count: Option<usize>,
    pub prove_ns: u64,
    pub verify_ns: u64,
}

/// Parsed (initially untrusted) ADS payload implementing `SearchAccessV3` so the verifier can run
/// deterministic `replay_fixed_search_v3` before checking the ADS root commitment.
#[derive(Clone, Debug)]
pub struct ParsedAdsPayload {
    pub selected_clusters: Vec<u32>,
    /// Selected posting lists aligned 1-to-1 with `selected_clusters` in committed leaf order.
    pub postings: Vec<Vec<u32>>,
    /// Cluster ID -> index inside `postings`.
    pub cluster_pos: BTreeMap<u32, usize>,
    /// Precomputed posting list hashes `p_h[ci]`.
    pub p_h: Vec<Hash>,
    /// Union of all docs in `selected_clusters`'s postings (for fast membership check).
    pub in_selected_union: BTreeSet<u32>,
    /// Claimed scored doc IDs `S` (strictly sorted).
    pub v_s: Vec<u32>,
    /// `S` doc -> fine compact codes (strictly sorted unique codes).
    pub codes: BTreeMap<u32, Vec<u32>>,
    /// `S` doc -> `s_u = hash_score(u, codes[u])`.
    pub s_h: BTreeMap<u32, Hash>,
    /// Claimed expanded+reranked doc IDs `W` (strictly sorted, `W ⊆ S`).
    pub v_w: Vec<u32>,
    /// `W` doc -> original directed adjacency list (order preserved).
    pub adj: BTreeMap<u32, Vec<u32>>,
    /// `W` doc -> `a_u = hash_adj(u, adj[u])`.
    pub a_h: BTreeMap<u32, Hash>,
    /// `W \ R` doc -> 32-byte `r_u` digest carried inside the ADS payload.
    pub payload_rerank_digests: BTreeMap<u32, Hash>,
    /// Byte offset where the ADS proof tail (meta + hashes) begins inside `vo`.
    pub ads_tail_offset: usize,
    /// Exact payload byte boundaries: `[0, b_post, b_codes, b_adj, b_rerank]`.
    pub section_offsets: [usize; 5],
}

impl SearchAccessV3 for ParsedAdsPayload {
    fn metadata(&self, id: u32) -> CoreResult<u16> {
        let codes = self.codes.get(&id).ok_or(GemError::InvalidMerkleProof)?;
        u16::try_from(codes.len()).map_err(|_| GemError::InvalidTokenCount)
    }

    fn membership(&self, _id: u32) -> CoreResult<&[u32]> {
        Err(GemError::InvalidManifest)
    }

    fn entry_member(&self, id: u32, cluster: u32) -> CoreResult<bool> {
        let &ci = self
            .cluster_pos
            .get(&cluster)
            .ok_or(GemError::InvalidMerkleProof)?;
        Ok(self.postings[ci].contains(&id))
    }

    fn neighbor_member(&self, id: u32, selected: &[u32]) -> CoreResult<bool> {
        if selected == self.selected_clusters.as_slice() {
            return Ok(self.in_selected_union.contains(&id));
        }
        for &c in selected {
            let &ci = self
                .cluster_pos
                .get(&c)
                .ok_or(GemError::InvalidMerkleProof)?;
            if self.postings[ci].contains(&id) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn codes(&self, id: u32) -> CoreResult<&[u32]> {
        self.codes
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(GemError::InvalidMerkleProof)
    }

    fn adjacency(&self, id: u32) -> CoreResult<&[u32]> {
        self.adj
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(GemError::InvalidMerkleProof)
    }
}

/// Cryptographically verified graph view produced ONLY after `verify_ads_proof` succeeds.
/// Implements `gem_search::SearchAccessV3`.
#[derive(Clone, Debug)]
pub struct VerifiedGraphView {
    inner: ParsedAdsPayload,
    /// Full verified `r_u` map for all `u in W` (combining payload `W \ R` and verified `R`).
    pub verified_rerank_digests: BTreeMap<u32, Hash>,
}

impl VerifiedGraphView {
    pub(crate) fn from_verified(
        inner: ParsedAdsPayload,
        verified_rerank_digests: BTreeMap<u32, Hash>,
    ) -> Self {
        Self {
            inner,
            verified_rerank_digests,
        }
    }

    pub fn selected_clusters(&self) -> &[u32] {
        &self.inner.selected_clusters
    }

    pub fn postings_for_cluster(&self, cid: u32) -> Option<&[u32]> {
        self.inner
            .cluster_pos
            .get(&cid)
            .map(|&ci| self.inner.postings[ci].as_slice())
    }

    pub fn scored_docs(&self) -> &[u32] {
        &self.inner.v_s
    }

    pub fn opened_w_docs(&self) -> &[u32] {
        &self.inner.v_w
    }

    pub fn rerank_digest(&self, new_doc_id: u32) -> Option<Hash> {
        self.verified_rerank_digests.get(&new_doc_id).copied()
    }
}

impl SearchAccessV3 for VerifiedGraphView {
    fn metadata(&self, id: u32) -> CoreResult<u16> {
        self.inner.metadata(id)
    }

    fn membership(&self, id: u32) -> CoreResult<&[u32]> {
        self.inner.membership(id)
    }

    fn entry_member(&self, id: u32, cluster: u32) -> CoreResult<bool> {
        self.inner.entry_member(id, cluster)
    }

    fn neighbor_member(&self, id: u32, selected: &[u32]) -> CoreResult<bool> {
        self.inner.neighbor_member(id, selected)
    }

    fn codes(&self, id: u32) -> CoreResult<&[u32]> {
        self.inner.codes(id)
    }

    fn adjacency(&self, id: u32) -> CoreResult<&[u32]> {
        self.inner.adjacency(id)
    }
}

/// Encode the canonical 4-section ADS payload:
///   0. Selected postings `P_c` (length, then packed fixed-width logical IDs)
///   1. Fine compact codes for `v_s` (delta-varint)
///   2. Original directed adjacency lists for `v_w` (source-relative ZigZag varint)
///   3. Rerank digests `r_u` for `v_w \ v_r` (32 B each; `v_r` digests come from rerank VO)
///
/// Returns `[0, b_post, b_codes, b_adj, b_rerank]`.
pub fn encode_ads_payload(
    graph: &RelabeledGraph,
    selected_clusters: &[u32],
    v_s: &[u32],
    v_w: &[u32],
    v_r: &[u32],
    vo: &mut Vec<u8>,
) -> AdsResult<[usize; 5]> {
    if !selected_clusters.windows(2).all(|w| w[0] < w[1]) {
        return Err(AdsError::InvalidInput(
            "selected_clusters must be strictly sorted".into(),
        ));
    }
    if !v_s.windows(2).all(|w| w[0] < w[1])
        || !v_w.windows(2).all(|w| w[0] < w[1])
        || !v_r.windows(2).all(|w| w[0] < w[1])
    {
        return Err(AdsError::InvalidInput(
            "v_s, v_w, v_r must be strictly sorted".into(),
        ));
    }

    if v_s.iter().any(|&u| {
        !graph
            .new_to_orig
            .get(u as usize)
            .is_some_and(|&orig| graph.orig_to_new.get(orig as usize) == Some(&u) && u != u32::MAX)
    }) || v_w.iter().any(|u| v_s.binary_search(u).is_err())
        || v_r.iter().any(|u| v_w.binary_search(u).is_err())
    {
        return Err(AdsError::InvalidInput(
            "invalid reachable ID or S/W/R inclusion".into(),
        ));
    }
    let b0 = vo.len();

    // Section 0: Postings
    for &c in selected_clusters {
        let ci = c as usize;
        if ci >= graph.nc {
            return Err(AdsError::InvalidInput(format!(
                "selected cluster {} >= nc {}",
                c, graph.nc
            )));
        }
        let pl = &graph.postings[ci];
        put_varint(vo, pl.len() as u32);
        let width = posting_width(graph.n_reach);
        let mut bits = BitWriter::new();
        for &u in pl {
            for i in 0..width {
                bits.push((u >> i) & 1 != 0);
            }
        }
        bits.flush_to(vo);
    }
    let b_post = vo.len();

    // Section 1: Fine compact codes for S
    put_varint(vo, v_s.len() as u32);
    let mut prev_u = 0u32;
    for (i, &u) in v_s.iter().enumerate() {
        let ui = u as usize;
        if ui >= graph.n_reach {
            return Err(AdsError::ReachableOnlyViolation(format!(
                "v_s doc {} >= n_reach {}",
                u, graph.n_reach
            )));
        }
        let delta_u = if i == 0 { u } else { u - prev_u - 1 };
        put_varint(vo, delta_u);
        prev_u = u;

        let codes = &graph.unique_codes[ui];
        put_varint(vo, codes.len() as u32);
        let mut prev_c = 0u32;
        for (j, &code) in codes.iter().enumerate() {
            let delta_c = if j == 0 { code } else { code - prev_c - 1 };
            put_varint(vo, delta_c);
            prev_c = code;
        }
    }
    let b_codes = vo.len();

    // Section 2: Original directed adjacency lists for W
    put_varint(vo, v_w.len() as u32);
    let mut prev_w = 0u32;
    for (i, &u) in v_w.iter().enumerate() {
        let ui = u as usize;
        if ui >= graph.n_reach {
            return Err(AdsError::ReachableOnlyViolation(format!(
                "v_w doc {} >= n_reach {}",
                u, graph.n_reach
            )));
        }
        let delta_w = if i == 0 { u } else { u - prev_w - 1 };
        put_varint(vo, delta_w);
        prev_w = u;

        let adj = &graph.adj[ui];
        put_varint(vo, adj.len() as u32);
        for &v in adj {
            put_zigzag(vo, v as i64 - u as i64);
        }
    }
    let b_adj = vo.len();

    // Section 3: Rerank digests for W \ R
    let w_minus_r: Vec<u32> = v_w
        .iter()
        .copied()
        .filter(|u| v_r.binary_search(u).is_err())
        .collect();
    put_varint(vo, w_minus_r.len() as u32);
    let mut prev_d = 0u32;
    for (i, &u) in w_minus_r.iter().enumerate() {
        let delta_d = if i == 0 { u } else { u - prev_d - 1 };
        put_varint(vo, delta_d);
        prev_d = u;
        put_hash(vo, &graph.rerank_digests[u as usize]);
    }
    let b_rerank = vo.len();

    Ok([b0, b_post, b_codes, b_adj, b_rerank])
}

/// Phase 1 of ADS verification: strictly parse the 4 payload sections and precompute `p_h`, `s_h`,
/// `a_h` so the caller can replay `replay_fixed_search_v3` before Phase 2 cryptographic verification.
pub fn parse_ads_payload(
    vo: &[u8],
    selected_clusters: &[u32],
    n_reach: usize,
) -> AdsResult<ParsedAdsPayload> {
    if !selected_clusters.windows(2).all(|w| w[0] < w[1]) {
        return Err(AdsError::InvalidInput(
            "selected_clusters must be strictly sorted".into(),
        ));
    }

    let mut pos = 0usize;
    let b0 = pos;
    let mut scratch = Vec::with_capacity(2048);

    // Section 0: Postings
    let mut postings = Vec::with_capacity(selected_clusters.len());
    let mut cluster_pos = BTreeMap::new();
    let mut p_h = Vec::with_capacity(selected_clusters.len());
    let mut in_selected_union = BTreeSet::new();

    for (ci, &c) in selected_clusters.iter().enumerate() {
        let len = get_varint(vo, &mut pos)? as usize;
        if len > n_reach {
            return Err(AdsError::MalformedProof(format!(
                "posting list length {} > n_reach {}",
                len, n_reach
            )));
        }
        let width = posting_width(n_reach);
        let mut bits = BitReader::new(vo, &mut pos, len * width)?;
        let mut pl = Vec::with_capacity(len);
        let mut seen = BTreeSet::new();
        for _ in 0..len {
            let mut u = 0u32;
            for i in 0..width {
                u |= (bits.next_bit()? as u32) << i;
            }
            if u as usize >= n_reach || !seen.insert(u) {
                return Err(AdsError::MalformedProof(
                    "invalid or duplicate leaf ID".into(),
                ));
            }
            pl.push(u);
            in_selected_union.insert(u);
        }
        bits.finish()?;
        p_h.push(hash_posting(c, &pl, &mut scratch));
        postings.push(pl);
        cluster_pos.insert(c, ci);
    }
    let b_post = pos;

    // Section 1: Fine compact codes for S
    let ns = get_varint(vo, &mut pos)? as usize;
    if ns > n_reach {
        return Err(AdsError::MalformedProof(format!(
            "v_s len {} > n_reach {}",
            ns, n_reach
        )));
    }
    let mut v_s = Vec::with_capacity(ns);
    let mut codes = BTreeMap::new();
    let mut s_h = BTreeMap::new();
    let mut prev_u = 0u32;
    for i in 0..ns {
        let delta_u = get_varint(vo, &mut pos)?;
        let u = if i == 0 {
            delta_u
        } else {
            prev_u
                .checked_add(1)
                .and_then(|x| x.checked_add(delta_u))
                .ok_or_else(|| AdsError::MalformedProof("v_s doc_id overflow".into()))?
        };
        if (u as usize) >= n_reach {
            return Err(AdsError::MalformedProof(format!(
                "v_s doc_id {} >= n_reach {}",
                u, n_reach
            )));
        }
        if !in_selected_union.contains(&u) {
            return Err(AdsError::VerificationFailed(format!(
                "scored doc {} not present in any selected cluster posting list",
                u
            )));
        }
        prev_u = u;

        let clen = get_varint(vo, &mut pos)? as usize;
        if clen == 0 || clen > 65535 {
            return Err(AdsError::MalformedProof(format!(
                "invalid fine code count {} for doc {}",
                clen, u
            )));
        }
        let mut cvec = Vec::with_capacity(clen);
        let mut prev_c = 0u32;
        for j in 0..clen {
            let dc = get_varint(vo, &mut pos)?;
            let code = if j == 0 {
                dc
            } else {
                prev_c
                    .checked_add(1)
                    .and_then(|x| x.checked_add(dc))
                    .ok_or_else(|| AdsError::MalformedProof("fine code overflow".into()))?
            };
            prev_c = code;
            cvec.push(code);
        }
        let sh = hash_score(u, &cvec, &mut scratch);
        v_s.push(u);
        codes.insert(u, cvec);
        s_h.insert(u, sh);
    }
    let b_codes = pos;

    // Section 2: Directed adjacency for W
    let nw = get_varint(vo, &mut pos)? as usize;
    if nw > ns {
        return Err(AdsError::MalformedProof(format!(
            "v_w len {} > v_s len {}",
            nw, ns
        )));
    }
    let mut v_w = Vec::with_capacity(nw);
    let mut adj = BTreeMap::new();
    let mut a_h = BTreeMap::new();
    let mut prev_w = 0u32;
    for i in 0..nw {
        let delta_w = get_varint(vo, &mut pos)?;
        let u = if i == 0 {
            delta_w
        } else {
            prev_w
                .checked_add(1)
                .and_then(|x| x.checked_add(delta_w))
                .ok_or_else(|| AdsError::MalformedProof("v_w doc_id overflow".into()))?
        };
        if (u as usize) >= n_reach || !s_h.contains_key(&u) {
            return Err(AdsError::MalformedProof(format!(
                "v_w doc {} not in S or out of range",
                u
            )));
        }
        prev_w = u;

        let deg = get_varint(vo, &mut pos)? as usize;
        // Published rows may contain the same directed edge more than once.
        if deg > vo.len() - pos {
            return Err(AdsError::MalformedProof("truncated adjacency".into()));
        }
        let mut nbrs = Vec::with_capacity(deg);
        for _ in 0..deg {
            let diff = get_zigzag(vo, &mut pos)?;
            let v_i64 = (u as i64)
                .checked_add(diff)
                .ok_or_else(|| AdsError::MalformedProof("adj neighbor overflow".into()))?;
            if v_i64 < 0 || (v_i64 as usize) >= n_reach {
                return Err(AdsError::MalformedProof(format!(
                    "adj neighbor {} out of range 0..{}",
                    v_i64, n_reach
                )));
            }
            nbrs.push(v_i64 as u32);
        }
        let ah = hash_adj(u, &nbrs, &mut scratch);
        v_w.push(u);
        adj.insert(u, nbrs);
        a_h.insert(u, ah);
    }
    let b_adj = pos;

    // Section 3: Rerank digests for W \ R
    let nd = get_varint(vo, &mut pos)? as usize;
    if nd > nw {
        return Err(AdsError::MalformedProof(format!(
            "rerank digest count {} > v_w len {}",
            nd, nw
        )));
    }
    let mut payload_rerank_digests = BTreeMap::new();
    let mut prev_d = 0u32;
    for i in 0..nd {
        let delta_d = get_varint(vo, &mut pos)?;
        let u = if i == 0 {
            delta_d
        } else {
            prev_d
                .checked_add(1)
                .and_then(|x| x.checked_add(delta_d))
                .ok_or_else(|| AdsError::MalformedProof("rerank digest doc_id overflow".into()))?
        };
        if !a_h.contains_key(&u) {
            return Err(AdsError::MalformedProof(format!(
                "rerank digest doc {} not in W",
                u
            )));
        }
        prev_d = u;
        let r = get_hash(vo, &mut pos)?;
        payload_rerank_digests.insert(u, r);
    }
    let b_rerank = pos;

    Ok(ParsedAdsPayload {
        selected_clusters: selected_clusters.to_vec(),
        postings,
        cluster_pos,
        p_h,
        in_selected_union,
        v_s,
        codes,
        s_h,
        v_w,
        adj,
        a_h,
        payload_rerank_digests,
        ads_tail_offset: b_rerank,
        section_offsets: [b0, b_post, b_codes, b_adj, b_rerank],
    })
}

pub(crate) fn merge_and_check_rerank_digests(
    parsed: &ParsedAdsPayload,
    expected_s: &[u32],
    expected_w: &[u32],
    rerank_digests_for_r: &BTreeMap<u32, Hash>,
) -> AdsResult<BTreeMap<u32, Hash>> {
    if parsed.v_s.as_slice() != expected_s {
        return Err(AdsError::VerificationFailed(format!(
            "claimed S (len {}) != expected replay S (len {})",
            parsed.v_s.len(),
            expected_s.len()
        )));
    }
    if parsed.v_w.as_slice() != expected_w {
        return Err(AdsError::VerificationFailed(format!(
            "claimed W (len {}) != expected replay W (len {})",
            parsed.v_w.len(),
            expected_w.len()
        )));
    }
    let mut combined = BTreeMap::new();
    for (&u, &h) in &parsed.payload_rerank_digests {
        if rerank_digests_for_r.contains_key(&u) {
            return Err(AdsError::VerificationFailed(format!(
                "doc {} supplied in both ADS payload rerank_digests and verified R",
                u
            )));
        }
        combined.insert(u, h);
    }
    for (&u, &h) in rerank_digests_for_r {
        if !parsed.a_h.contains_key(&u) {
            return Err(AdsError::VerificationFailed(format!(
                "verified R doc {} missing from W",
                u
            )));
        }
        combined.insert(u, h);
    }
    if combined.len() != expected_w.len() {
        return Err(AdsError::VerificationFailed(format!(
            "combined rerank digests len {} != W len {}",
            combined.len(),
            expected_w.len()
        )));
    }
    Ok(combined)
}

pub(crate) fn make_bill(
    offsets: [usize; 5],
    b_meta: usize,
    end: usize,
    hash_count: usize,
    lb_hash_count: Option<usize>,
    prove_start: Option<Instant>,
    verify_start: Option<Instant>,
) -> AdsBill {
    AdsBill {
        proj: None,
        postings_bytes: offsets[1] - offsets[0],
        codes_bytes: offsets[2] - offsets[1],
        adj_bytes: offsets[3] - offsets[2],
        rerank_digest_bytes: offsets[4] - offsets[3],
        meta_bytes: b_meta - offsets[4],
        ads_hash_bytes: end - b_meta,
        total_bytes: end - offsets[0],
        hash_count,
        lb_hash_count,
        prove_ns: prove_start.map_or(0, |t| t.elapsed().as_nanos() as u64),
        verify_ns: verify_start.map_or(0, |t| t.elapsed().as_nanos() as u64),
    }
}
