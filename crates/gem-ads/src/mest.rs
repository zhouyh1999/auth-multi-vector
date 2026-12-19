//! Strict Reachable-Only Merkle Spanning Trees (`AGENTS.md` §1):
//! - `VirtualEpMest`: multi-source affinity-weighted BFS strictly from deduplicated `Real_EPs`
//!   (**0 fallback roots**, `roots.len() == n_real_eps`).
//! - `SingleRootMest`: affinity-weighted BFS strictly over `V_reach`.
//! - `CamMest`: per-cluster local MeST over `P_c ∩ V_reach`, preserving intra-cluster
//!   disconnected nodes that remain globally reachable via cross-cluster bridges.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::error::{AdsError, AdsResult};
use crate::hash::{Hash, NIL, TAG_MEST_NODE, get_hash, get_varint, hash_node, put_hash, put_varint};
use crate::reachable::RelabeledGraph;

#[inline(always)]
fn count_shared_idf(a: &[u32], b: &[u32], idf: &[f32]) -> f32 {
    let (mut i, mut j, mut s) = (0usize, 0usize, 0.0f32);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                s += idf[a[i] as usize];
                i += 1;
                j += 1;
            }
        }
    }
    s
}

#[inline(always)]
fn jaccard_u32(a: &[u32], b: &[u32]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0u32);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let uni = (a.len() + b.len()) as u32 - inter;
    if uni == 0 {
        0.0
    } else {
        inter as f32 / uni as f32
    }
}

/// Compute directed-edge affinity weights `(1 + 0.12*s_idf^2)*(1 + 4*jac)*100` for MeST BFS.
pub fn compute_directed_affinity_weights(graph: &RelabeledGraph) -> Vec<Vec<u32>> {
    let n = graph.n_reach;
    let nc = graph.nc;
    let n_f = (n.max(1) as f32) + 1.0;
    let cl_idf: Vec<f32> = (0..nc)
        .map(|c| (n_f / (graph.postings[c].len() as f32 + 1.0)).ln() + 1.0)
        .collect();

    (0..n)
        .into_par_iter()
        .map(|u| {
            let mu = &graph.doc_clusters[u];
            let cu = &graph.unique_codes[u];
            graph.adj[u]
                .iter()
                .map(|&v| {
                    let vi = v as usize;
                    if vi < n && vi != u {
                        let s_idf = count_shared_idf(mu, &graph.doc_clusters[vi], &cl_idf);
                        let jac = jaccard_u32(cu, &graph.unique_codes[vi]);
                        ((1.0 + 0.12 * s_idf * s_idf) * (1.0 + 4.0 * jac) * 100.0)
                            .round()
                            .max(1.0) as u32
                    } else {
                        1
                    }
                })
                .collect()
        })
        .collect()
}

/// Diagnostics for Reachable-Only Virtual-EP MeST (guaranteed 0 fallback roots).
#[derive(Clone, Debug)]
pub struct VirtualEpStats {
    pub n_real_seeds: usize,
    pub n_fallback_roots: usize,
    pub n_reachable: usize,
    pub avg_subtree_size: f64,
    pub mean_depth: f64,
    pub max_depth: usize,
}

/// Pointer-based binary Merkle Spanning Tree (`PtrTree`).
#[derive(Clone, Debug)]
pub struct PtrTree {
    pub root: u32,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub parent: Vec<u32>,
    pub hash: Vec<Hash>,
    /// `leaf_to_node[local_id]` = tree node index, or `u32::MAX` if absent.
    pub leaf_to_node: Vec<u32>,
    pub root_hash: Hash,
    pub n_roots: usize,
}

fn balance_nodes(
    items: &[u32],
    left: &mut Vec<u32>,
    right: &mut Vec<u32>,
    parent: &mut Vec<u32>,
    hash: &mut Vec<Hash>,
) -> u32 {
    if items.len() == 1 {
        return items[0];
    }
    let mid = items.len() / 2;
    let l = balance_nodes(&items[..mid], left, right, parent, hash);
    let r = balance_nodes(&items[mid..], left, right, parent, hash);
    let id = left.len() as u32;
    left.push(l);
    right.push(r);
    parent.push(u32::MAX);
    let h = hash_node(TAG_MEST_NODE, &hash[l as usize], &hash[r as usize]);
    hash.push(h);
    parent[l as usize] = id;
    parent[r as usize] = id;
    id
}

fn assemble_ptr_tree(
    n: usize,
    order: &[u32],
    children: &[Vec<u32>],
    roots: &[u32],
    leaf_h: &[Hash],
) -> PtrTree {
    if order.is_empty() || roots.is_empty() {
        return PtrTree {
            root: u32::MAX,
            left: Vec::new(),
            right: Vec::new(),
            parent: Vec::new(),
            hash: Vec::new(),
            leaf_to_node: vec![u32::MAX; n],
            root_hash: NIL,
            n_roots: 0,
        };
    }

    let cap = 2 * order.len() + roots.len() + 4;
    let mut left = Vec::with_capacity(cap);
    let mut right = Vec::with_capacity(cap);
    let mut parent = Vec::with_capacity(cap);
    let mut hash = Vec::with_capacity(cap);
    let mut l2n = vec![u32::MAX; n];
    let mut sub_node = vec![u32::MAX; n];

    for &u in order.iter().rev() {
        let ui = u as usize;
        let lu = left.len() as u32;
        left.push(u32::MAX);
        right.push(u32::MAX);
        parent.push(u32::MAX);
        hash.push(leaf_h[ui]);
        l2n[ui] = lu;
        if children[ui].is_empty() {
            sub_node[ui] = lu;
        } else {
            let kids: Vec<u32> = children[ui]
                .iter()
                .map(|&c| sub_node[c as usize])
                .collect();
            let kr = balance_nodes(&kids, &mut left, &mut right, &mut parent, &mut hash);
            let id = left.len() as u32;
            left.push(lu);
            right.push(kr);
            parent.push(u32::MAX);
            let h = hash_node(TAG_MEST_NODE, &hash[lu as usize], &hash[kr as usize]);
            hash.push(h);
            parent[lu as usize] = id;
            parent[kr as usize] = id;
            sub_node[ui] = id;
        }
    }

    let rns: Vec<u32> = roots.iter().map(|&r| sub_node[r as usize]).collect();
    let root = balance_nodes(&rns, &mut left, &mut right, &mut parent, &mut hash);
    let root_hash = hash[root as usize];

    PtrTree {
        root,
        left,
        right,
        parent,
        hash,
        leaf_to_node: l2n,
        root_hash,
        n_roots: roots.len(),
    }
}

impl PtrTree {
    /// Strict Reachable-Only Virtual-Root MeST (`AGENTS.md` §1.2.1):
    /// Multi-source affinity-weighted BFS strictly from deduplicated `graph.real_eps`.
    /// Asserts **0 fallback roots** (`roots.len() == graph.real_eps.len()`).
    pub fn build_virtual_ep(
        graph: &RelabeledGraph,
        edge_w: &[Vec<u32>],
        leaf_h: &[Hash],
    ) -> AdsResult<(Self, VirtualEpStats)> {
        let n = graph.n_reach;
        assert_eq!(leaf_h.len(), n);
        if n == 0 {
            let tree = assemble_ptr_tree(0, &[], &[], &[], &[]);
            return Ok((
                tree,
                VirtualEpStats {
                    n_real_seeds: 0,
                    n_fallback_roots: 0,
                    n_reachable: 0,
                    avg_subtree_size: 0.0,
                    mean_depth: 0.0,
                    max_depth: 0,
                },
            ));
        }

        let mut visited = vec![false; n];
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut order = Vec::with_capacity(n);
        let mut roots = Vec::with_capacity(graph.real_eps.len());
        let mut cur = Vec::with_capacity(graph.real_eps.len());

        for &s in &graph.real_eps {
            let si = s as usize;
            if si < n && !visited[si] {
                visited[si] = true;
                roots.push(s);
                order.push(s);
                cur.push(s);
            }
        }
        let n_real_seeds = roots.len();

        let mut best_par = vec![u32::MAX; n];
        let mut best_w = vec![0u32; n];
        let mut touched = Vec::new();

        while !cur.is_empty() {
            touched.clear();
            for &u in &cur {
                let ui = u as usize;
                for (ei, &v) in graph.adj[ui].iter().enumerate() {
                    let vi = v as usize;
                    if vi >= n || visited[vi] {
                        continue;
                    }
                    let wt = edge_w[ui][ei];
                    if best_par[vi] == u32::MAX {
                        touched.push(v);
                        best_par[vi] = u;
                        best_w[vi] = wt;
                    } else if wt > best_w[vi] || (wt == best_w[vi] && u < best_par[vi]) {
                        best_par[vi] = u;
                        best_w[vi] = wt;
                    }
                }
            }
            cur.clear();
            for &v in &touched {
                let vi = v as usize;
                visited[vi] = true;
                let p = best_par[vi];
                children[p as usize].push(v);
                order.push(v);
                cur.push(v);
                best_par[vi] = u32::MAX;
                best_w[vi] = 0;
            }
        }

        // Hard invariant (AGENTS.md §1.2.1): 0 fallback roots, every node in RelabeledGraph visited.
        if roots.len() != n_real_seeds || order.len() != n {
            return Err(AdsError::ReachableOnlyViolation(format!(
                "VirtualEpMest expected {} reachable docs from {} real EPs, reached {} with {} roots",
                n,
                n_real_seeds,
                order.len(),
                roots.len()
            )));
        }

        let tree = assemble_ptr_tree(n, &order, &children, &roots, leaf_h);

        let mut sum_d = 0usize;
        let mut max_d = 0usize;
        for &u in &order {
            let mut cur_n = tree.leaf_to_node[u as usize];
            assert_ne!(cur_n, u32::MAX);
            let mut d = 0usize;
            while tree.parent[cur_n as usize] != u32::MAX {
                cur_n = tree.parent[cur_n as usize];
                d += 1;
            }
            sum_d += d;
            max_d = max_d.max(d);
        }

        let stats = VirtualEpStats {
            n_real_seeds,
            n_fallback_roots: 0,
            n_reachable: n,
            avg_subtree_size: n as f64 / n_real_seeds.max(1) as f64,
            mean_depth: sum_d as f64 / n.max(1) as f64,
            max_depth: max_d,
        };
        Ok((tree, stats))
    }

    /// Strict Reachable-Only Single-Root MeST (`AGENTS.md` §1.2.2):
    /// Selects the highest-out-degree reachable node as primary root and runs affinity-weighted
    /// BFS strictly over `V_reach` (any remaining directed components strictly inside `V_reach`
    /// are attached at the top balanced binary tree).
    pub fn build_single_root(
        graph: &RelabeledGraph,
        edge_w: &[Vec<u32>],
        leaf_h: &[Hash],
    ) -> Self {
        let n = graph.n_reach;
        assert_eq!(leaf_h.len(), n);
        if n == 0 {
            return assemble_ptr_tree(0, &[], &[], &[], &[]);
        }

        let mut best_u = 0usize;
        let mut best_deg = 0usize;
        for u in 0..n {
            let d = graph.adj[u].len();
            if d > best_deg {
                best_deg = d;
                best_u = u;
            }
        }

        let mut visited = vec![false; n];
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut order = Vec::with_capacity(n);
        let mut roots = Vec::new();
        let mut cur = Vec::new();
        let mut best_par = vec![u32::MAX; n];
        let mut best_w = vec![0u32; n];
        let mut touched = Vec::new();

        for start in std::iter::once(best_u).chain(0..n) {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            roots.push(start as u32);
            order.push(start as u32);
            cur.push(start as u32);
            while !cur.is_empty() {
                touched.clear();
                for &u in &cur {
                    let ui = u as usize;
                    for (ei, &v) in graph.adj[ui].iter().enumerate() {
                        let vi = v as usize;
                        if vi >= n || visited[vi] {
                            continue;
                        }
                        let wt = edge_w[ui][ei];
                        if best_par[vi] == u32::MAX {
                            touched.push(v);
                            best_par[vi] = u;
                            best_w[vi] = wt;
                        } else if wt > best_w[vi] || (wt == best_w[vi] && u < best_par[vi]) {
                            best_par[vi] = u;
                            best_w[vi] = wt;
                        }
                    }
                }
                cur.clear();
                for &v in &touched {
                    let vi = v as usize;
                    visited[vi] = true;
                    let p = best_par[vi];
                    children[p as usize].push(v);
                    order.push(v);
                    cur.push(v);
                    best_par[vi] = u32::MAX;
                    best_w[vi] = 0;
                }
            }
        }

        assert_eq!(order.len(), n);
        assemble_ptr_tree(n, &order, &children, &roots, leaf_h)
    }

    /// Build a Reachable-Only cluster-local MeST over `pl = P_c ∩ V_reach` (`AGENTS.md` §1.2.3).
    /// Starts affinity-weighted BFS from `entry_slot` (if `cluster_entries[c]` is in `pl`), and
    /// retains intra-cluster disconnected nodes in `pl` as secondary local roots (since they are
    /// globally reachable via cross-cluster bridges).
    pub fn build_cluster_local(
        pl: &[u32],
        entry_doc: Option<u32>,
        graph: &RelabeledGraph,
        edge_w: &[Vec<u32>],
        local_leaf_h: &[Hash],
        global_to_local: &mut [u32],
    ) -> Self {
        let m = pl.len();
        assert_eq!(local_leaf_h.len(), m);
        if m == 0 {
            return assemble_ptr_tree(0, &[], &[], &[], &[]);
        }
        for (sl, &u) in pl.iter().enumerate() {
            global_to_local[u as usize] = sl as u32;
        }

        let entry_slot = entry_doc.and_then(|ep| {
            let sl = global_to_local[ep as usize];
            if sl == u32::MAX {
                None
            } else {
                Some(sl as usize)
            }
        });

        let mut visited = vec![false; m];
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut order = Vec::with_capacity(m);
        let mut roots = Vec::new();
        let mut cur = Vec::new();
        let mut best_par = vec![u32::MAX; m];
        let mut best_w = vec![0u32; m];
        let mut touched = Vec::new();

        let start_iter = entry_slot.into_iter().chain(0..m);
        for start_sl in start_iter {
            if visited[start_sl] {
                continue;
            }
            visited[start_sl] = true;
            roots.push(start_sl as u32);
            order.push(start_sl as u32);
            cur.push(start_sl as u32);
            while !cur.is_empty() {
                touched.clear();
                for &u_sl in &cur {
                    let u_glob = pl[u_sl as usize] as usize;
                    for (ei, &v_glob) in graph.adj[u_glob].iter().enumerate() {
                        let v_sl = global_to_local[v_glob as usize];
                        if v_sl == u32::MAX {
                            continue;
                        }
                        let vsi = v_sl as usize;
                        if visited[vsi] {
                            continue;
                        }
                        let wt = edge_w[u_glob][ei];
                        if best_par[vsi] == u32::MAX {
                            touched.push(v_sl);
                            best_par[vsi] = u_sl;
                            best_w[vsi] = wt;
                        } else if wt > best_w[vsi] || (wt == best_w[vsi] && u_sl < best_par[vsi]) {
                            best_par[vsi] = u_sl;
                            best_w[vsi] = wt;
                        }
                    }
                }
                cur.clear();
                for &v_sl in &touched {
                    let vsi = v_sl as usize;
                    visited[vsi] = true;
                    let p = best_par[vsi];
                    children[p as usize].push(v_sl);
                    order.push(v_sl);
                    cur.push(v_sl);
                    best_par[vsi] = u32::MAX;
                    best_w[vsi] = 0;
                }
            }
        }

        for &u in pl {
            global_to_local[u as usize] = u32::MAX;
        }
        assert_eq!(order.len(), m);
        assemble_ptr_tree(m, &order, &children, &roots, local_leaf_h)
    }

    /// Emit compact 2-bit-tag multiproof for `docs` (local IDs in `0..leaf_to_node.len()`).
    /// Returns `(meta_bytes, hash_count)`.
    pub fn prove_docs(
        &self,
        docs: &[u32],
        mark: &mut [u32],
        ep: &mut u32,
        buf: &mut Vec<u8>,
    ) -> AdsResult<(usize, usize)> {
        if self.root == u32::MAX {
            if !docs.is_empty() {
                return Err(AdsError::ReachableOnlyViolation(
                    "attempted to prove docs in empty PtrTree".into(),
                ));
            }
            return Ok((0, 0));
        }

        *ep = ep.wrapping_add(1);
        if *ep == 0 {
            mark.fill(0);
            *ep = 1;
        }
        let e = *ep;

        let mut rev_leaf: HashMap<u32, u32> = HashMap::with_capacity(docs.len() * 2);
        for &d in docs {
            let di = d as usize;
            if di >= self.leaf_to_node.len() {
                return Err(AdsError::ReachableOnlyViolation(format!(
                    "doc {} out of PtrTree range {}",
                    d,
                    self.leaf_to_node.len()
                )));
            }
            let mut cur = self.leaf_to_node[di];
            if cur == u32::MAX {
                return Err(AdsError::ReachableOnlyViolation(format!(
                    "REACHABLE-ONLY VIOLATION: query attempted to prove excluded doc {}",
                    d
                )));
            }
            rev_leaf.insert(cur, d);
            while cur != u32::MAX && mark[cur as usize] != e {
                mark[cur as usize] = e;
                cur = self.parent[cur as usize];
            }
        }

        let mut tags = Vec::new();
        let mut sibs = Vec::new();
        let mut leaf_order = Vec::new();
        let mut st = vec![self.root];
        while let Some(u) = st.pop() {
            if mark[u as usize] != e {
                tags.push(0u8);
                sibs.push(self.hash[u as usize]);
            } else if self.left[u as usize] == u32::MAX {
                tags.push(1u8);
                leaf_order.push(rev_leaf[&u]);
            } else {
                tags.push(2u8);
                st.push(self.right[u as usize]);
                st.push(self.left[u as usize]);
            }
        }

        let b0 = buf.len();
        put_varint(buf, tags.len() as u32);
        let (mut cb, mut sh) = (0u8, 0u8);
        for t in tags {
            cb |= t << sh;
            sh += 2;
            if sh == 8 {
                buf.push(cb);
                cb = 0;
                sh = 0;
            }
        }
        if sh > 0 {
            buf.push(cb);
        }
        put_varint(buf, leaf_order.len() as u32);
        for &d in &leaf_order {
            put_varint(buf, d);
        }
        put_varint(buf, sibs.len() as u32);
        let meta_bytes = buf.len() - b0;
        let n_sibs = sibs.len();
        for h in &sibs {
            put_hash(buf, h);
        }
        Ok((meta_bytes, n_sibs))
    }

    pub fn node_count(&self) -> usize {
        self.hash.len()
    }
}

/// Verify a 2-bit-tag `PtrTree` multiproof.
/// `expected_sorted` must be strictly sorted ascending local IDs; `leaf_hash_of(id)` returns the
/// expected leaf hash for any `id` in `expected_sorted`.
pub fn verify_ptr_mest<F>(
    buf: &[u8],
    pos: &mut usize,
    expected_sorted: &[u32],
    leaf_hash_of: F,
) -> AdsResult<(Hash, usize)>
where
    F: Fn(u32) -> AdsResult<Hash>,
{
    let n_tags = get_varint(buf, pos)? as usize;
    if n_tags == 0 {
        return Err(AdsError::MalformedProof("PtrTree multiproof has 0 tags".into()));
    }
    let tb_len = n_tags.div_ceil(4);
    if *pos + tb_len > buf.len() {
        return Err(AdsError::MalformedProof("PtrTree tags eof".into()));
    }
    let tb = &buf[*pos..*pos + tb_len];
    *pos += tb_len;
    if !n_tags.is_multiple_of(4) && (tb[tb_len - 1] >> (2 * (n_tags & 3))) != 0 {
        return Err(AdsError::MalformedProof("PtrTree nonzero tag padding".into()));
    }

    let nl = get_varint(buf, pos)? as usize;
    if nl != expected_sorted.len() {
        return Err(AdsError::MalformedProof(format!(
            "PtrTree opened leaf count {} != expected {}",
            nl,
            expected_sorted.len()
        )));
    }
    let mut lids = Vec::with_capacity(nl);
    for _ in 0..nl {
        lids.push(get_varint(buf, pos)?);
    }
    let mut sorted = lids.clone();
    sorted.sort_unstable();
    if sorted != expected_sorted {
        return Err(AdsError::VerificationFailed(
            "PtrTree opened leaf set mismatch".into(),
        ));
    }

    let ns = get_varint(buf, pos)? as usize;
    if ns > (buf.len() - *pos) / 32 {
        return Err(AdsError::MalformedProof("PtrTree sibling count oob".into()));
    }
    let mut sibs = Vec::with_capacity(ns);
    for _ in 0..ns {
        sibs.push(get_hash(buf, pos)?);
    }

    enum Frame {
        WaitLeft,
        WaitRight(Hash),
    }

    let mut st: Vec<Frame> = Vec::with_capacity(64);
    let mut lp = 0usize;
    let mut sp = 0usize;
    let mut root_val: Option<Hash> = None;

    for ti in 0..n_tags {
        if root_val.is_some() {
            return Err(AdsError::MalformedProof(
                "PtrTree trailing tags after root".into(),
            ));
        }
        let tag = (tb[ti >> 2] >> ((ti & 3) * 2)) & 3;
        let mut val = match tag {
            2 => {
                st.push(Frame::WaitLeft);
                None
            }
            0 => {
                if sp >= sibs.len() {
                    return Err(AdsError::MalformedProof("PtrTree sibling underrun".into()));
                }
                let h = sibs[sp];
                sp += 1;
                Some(h)
            }
            1 => {
                if lp >= lids.len() {
                    return Err(AdsError::MalformedProof("PtrTree leaf underrun".into()));
                }
                let d = lids[lp];
                lp += 1;
                Some(leaf_hash_of(d)?)
            }
            _ => return Err(AdsError::MalformedProof("PtrTree invalid tag 3".into())),
        };
        while let Some(h) = val {
            match st.pop() {
                None => {
                    root_val = Some(h);
                    val = None;
                }
                Some(Frame::WaitLeft) => {
                    st.push(Frame::WaitRight(h));
                    val = None;
                }
                Some(Frame::WaitRight(lh)) => {
                    val = Some(hash_node(TAG_MEST_NODE, &lh, &h));
                }
            }
        }
    }

    if lp != lids.len() || sp != sibs.len() || !st.is_empty() {
        return Err(AdsError::MalformedProof(
            "PtrTree unconsumed leaves, siblings, or stack".into(),
        ));
    }
    let root = root_val.ok_or_else(|| AdsError::MalformedProof("PtrTree missing root".into()))?;
    Ok((root, ns))
}
