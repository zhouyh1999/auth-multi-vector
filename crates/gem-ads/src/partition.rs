//! Offline undirected graph support, exact `W09_Fine_IDF_Jac` semantic edge weights,
//! and pluggable recursive-bisection / external ordering (`METIS`, `KaMinPar`, `.u32` file).
//!
//! Boundary invariant (`AGENTS.md` §2): undirectedness and semantic edge weights are used
//! EXCLUSIVELY offline to compute the physical permutation `order` (`new_id -> reach_id`).
//! ADS leaves and VOs always store and authenticate the original directed adjacency lists.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{AdsError, AdsResult};
use crate::reachable::ReachableGraph;

/// Undirected simple graph derived from the directed `ReachableGraph` strictly for offline ordering.
#[derive(Clone, Debug)]
pub struct UndirGraph {
    pub n: usize,
    /// Undirected edges `e in 0..m_u`: endpoints `ue_a[e] < ue_b[e]`.
    pub ue_a: Vec<u32>,
    pub ue_b: Vec<u32>,
    /// True if directed arc `ue_a[e] -> ue_b[e]` exists.
    pub has_ab: Vec<bool>,
    /// True if directed arc `ue_b[e] -> ue_a[e]` exists.
    pub has_ba: Vec<bool>,
    /// Undirected CSR adjacency: `u_off[u]..u_off[u+1]` gives neighbors `u_nbr` and edge IDs `u_eid`.
    pub u_off: Vec<usize>,
    pub u_nbr: Vec<u32>,
    pub u_eid: Vec<u32>,
}

impl UndirGraph {
    pub fn from_reachable(rg: &ReachableGraph) -> Self {
        let n = rg.n_reach;
        // Collect all directed arcs (a < b, dir_is_ab).
        let mut arcs: Vec<(u32, u32, u8)> = Vec::new();
        for (u, nbrs) in rg.adj.iter().enumerate() {
            let uu = u as u32;
            for &v in nbrs {
                if v == uu {
                    continue;
                }
                if uu < v {
                    arcs.push((uu, v, 1));
                } else {
                    arcs.push((v, uu, 2));
                }
            }
        }
        arcs.par_sort_unstable();

        let mut ue_a = Vec::new();
        let mut ue_b = Vec::new();
        let mut has_ab = Vec::new();
        let mut has_ba = Vec::new();
        let mut deg = vec![0usize; n];

        let mut i = 0usize;
        while i < arcs.len() {
            let (a, b, mut mask) = arcs[i];
            i += 1;
            while i < arcs.len() && arcs[i].0 == a && arcs[i].1 == b {
                mask |= arcs[i].2;
                i += 1;
            }
            ue_a.push(a);
            ue_b.push(b);
            has_ab.push((mask & 1) != 0);
            has_ba.push((mask & 2) != 0);
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }

        let mut u_off = vec![0usize; n + 1];
        for u in 0..n {
            u_off[u + 1] = u_off[u] + deg[u];
        }
        let nnz = u_off[n];
        let mut u_nbr = vec![0u32; nnz];
        let mut u_eid = vec![0u32; nnz];
        let mut cur = u_off[..n].to_vec();
        for (eid, (&a, &b)) in ue_a.iter().zip(&ue_b).enumerate() {
            let pa = cur[a as usize];
            cur[a as usize] += 1;
            u_nbr[pa] = b;
            u_eid[pa] = eid as u32;

            let pb = cur[b as usize];
            cur[b as usize] += 1;
            u_nbr[pb] = a;
            u_eid[pb] = eid as u32;
        }

        Self {
            n,
            ue_a,
            ue_b,
            has_ab,
            has_ba,
            u_off,
            u_nbr,
            u_eid,
        }
    }

    pub fn num_edges(&self) -> usize {
        self.ue_a.len()
    }
}

/// Exact `W09_Fine_IDF_Jac` undirected edge weights:
///   `w_raw(e) = m_dir(e) * (eps_f + J_IDF(a, b))`
/// where:
///   - `m_dir(e) = 2.0` if both `a->b` and `b->a` exist, else `1.0`,
///   - `fine_idf[f] = ln((N + 1) / (df[f] + 1)) + 1.0`,
///   - `eps_f = max(0.001, 1.0 / n_nonzero_codes)`,
///   - `J_IDF(a, b) = sum_{f in F_a ∩ F_b} idf[f] / (sum_{f in F_a ∪ F_b} idf[f])`,
/// quantized to `u32` integers with mean 10,000 clamped to `[1, 10_000_000]`.
pub fn compute_w09_weights(rg: &ReachableGraph, ug: &UndirGraph) -> Vec<u32> {
    let n = rg.n_reach;
    let m_u = ug.num_edges();
    if m_u == 0 {
        return Vec::new();
    }

    let max_code = rg
        .unique_codes
        .iter()
        .flat_map(|v| v.iter().copied())
        .max()
        .unwrap_or(0) as usize;

    let mut df = vec![0u32; max_code + 1];
    for codes in &rg.unique_codes {
        for &c in codes {
            df[c as usize] += 1;
        }
    }
    let n_nonzero_codes = df.iter().filter(|&&d| d > 0).count().max(1);
    let eps_f = (1.0f64 / n_nonzero_codes as f64).max(0.001);
    let n_p1 = (n + 1) as f64;
    let fine_idf: Vec<f64> = df
        .iter()
        .map(|&d| (n_p1 / (d as f64 + 1.0)).ln() + 1.0)
        .collect();

    let doc_idf_sum: Vec<f64> = rg
        .unique_codes
        .par_iter()
        .map(|codes| {
            let s: f64 = codes.iter().map(|&c| fine_idf[c as usize]).sum();
            s.max(1e-6)
        })
        .collect();

    let raw: Vec<f64> = (0..m_u)
        .into_par_iter()
        .map(|e| {
            let a = ug.ue_a[e] as usize;
            let b = ug.ue_b[e] as usize;
            let ca = &rg.unique_codes[a];
            let cb = &rg.unique_codes[b];
            let (mut i, mut j, mut ov) = (0usize, 0usize, 0.0f64);
            while i < ca.len() && j < cb.len() {
                match ca[i].cmp(&cb[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        ov += fine_idf[ca[i] as usize];
                        i += 1;
                        j += 1;
                    }
                }
            }
            let denom = (doc_idf_sum[a] + doc_idf_sum[b] - ov).max(1e-12);
            let j_idf = (ov / denom).clamp(0.0, 1.0);
            let m_dir = if ug.has_ab[e] && ug.has_ba[e] {
                2.0
            } else {
                1.0
            };
            m_dir * (eps_f + j_idf)
        })
        .collect();

    quantize_weights(&raw)
}

/// Quantize positive floating-point edge weights to positive `u32` integers with mean 10,000,
/// clamped to `[1, 10_000_000]`.
pub fn quantize_weights(raw: &[f64]) -> Vec<u32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let sum: f64 = raw.iter().copied().sum();
    let mean = (sum / raw.len() as f64).max(1e-12);
    let scale = 10_000.0 / mean;
    raw.par_iter()
        .map(|&x| (x * scale).round().clamp(1.0, 10_000_000.0) as u32)
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExternalPartitionerKind {
    /// Invokes `part_metis <graph.metis> <out_order.u32> <seed>` (recursive bisection binary).
    PartMetis,
    /// Invokes `part_kaminpar <graph.metis> <out_order.u32> <seed> <threads>`.
    PartKaMinPar,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartitionMode {
    /// Identity ordering (`0..n_reach` in ascending original doc_id order).
    DocId,
    /// Deterministic pseudo-random permutation (ablation baseline).
    Random { seed: u64 },
    /// Built-in pure-Rust W09-weighted recursive bisection with FM gain refinement.
    BuiltinW09Bisection { seed: u64, leaf_threshold: usize },
    /// Load precomputed `.u32` permutation file (`order[new_id] = reach_id`).
    ExternalOrderFile(PathBuf),
    /// Run an external METIS / KaMinPar binary on the W09-weighted undirected graph.
    ExternalW09Partitioner {
        bin_path: PathBuf,
        kind: ExternalPartitionerKind,
        seed: u64,
        threads: usize,
        work_dir: PathBuf,
    },
}

impl Default for PartitionMode {
    fn default() -> Self {
        Self::BuiltinW09Bisection {
            seed: 42,
            leaf_threshold: 8,
        }
    }
}

/// Compute a bijection `order` (`order[new_id] = reach_id`) over `0..rg.n_reach`.
pub fn compute_order(rg: &ReachableGraph, mode: &PartitionMode) -> AdsResult<Vec<u32>> {
    let n = rg.n_reach;
    if n == 0 {
        return Ok(Vec::new());
    }
    let order = match mode {
        PartitionMode::DocId => (0..n as u32).collect(),
        PartitionMode::Random { seed } => {
            let mut ord: Vec<u32> = (0..n as u32).collect();
            let mut state = (*seed).wrapping_add(0x9E37_79B9_7F4A_7C15);
            for i in (1..n).rev() {
                state = splitmix64(state);
                let j = (state as usize) % (i + 1);
                ord.swap(i, j);
            }
            ord
        }
        PartitionMode::BuiltinW09Bisection {
            seed,
            leaf_threshold,
        } => {
            let ug = UndirGraph::from_reachable(rg);
            let weights = compute_w09_weights(rg, &ug);
            builtin_weighted_recursive_bisection(&ug, &weights, *seed, (*leaf_threshold).max(2))
        }
        PartitionMode::ExternalOrderFile(path) => load_u32_order_file(path, n)?,
        PartitionMode::ExternalW09Partitioner {
            bin_path,
            kind,
            seed,
            threads,
            work_dir,
        } => {
            let ug = UndirGraph::from_reachable(rg);
            let weights = compute_w09_weights(rg, &ug);
            run_external_partitioner(&ug, &weights, bin_path, *kind, *seed, *threads, work_dir)?
        }
    };
    validate_bijection(&order, n)?;
    Ok(order)
}

pub fn validate_bijection(order: &[u32], n: usize) -> AdsResult<()> {
    if order.len() != n {
        return Err(AdsError::InvalidOrder(format!(
            "order length {} != {}",
            order.len(),
            n
        )));
    }
    let mut seen = vec![false; n];
    for (idx, &v) in order.iter().enumerate() {
        let vi = v as usize;
        if vi >= n {
            return Err(AdsError::InvalidOrder(format!(
                "order[{}] = {} out of range 0..{}",
                idx, v, n
            )));
        }
        if seen[vi] {
            return Err(AdsError::InvalidOrder(format!(
                "duplicate value {} in order",
                v
            )));
        }
        seen[vi] = true;
    }
    Ok(())
}

pub fn load_u32_order_file(path: &Path, expected_n: usize) -> AdsResult<Vec<u32>> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() != expected_n * 4 {
        return Err(AdsError::InvalidOrder(format!(
            "order file {:?} has {} bytes, expected {} ({} u32s)",
            path,
            raw.len(),
            expected_n * 4,
            expected_n
        )));
    }
    let order: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    validate_bijection(&order, expected_n)?;
    Ok(order)
}

pub fn write_u32_order_file(path: &Path, order: &[u32]) -> AdsResult<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for &x in order {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

/// Write an undirected edge-weighted graph in standard 1-indexed METIS `.graph` format (`fmt = 001`).
pub fn write_metis_graph(path: &Path, ug: &UndirGraph, weights: &[u32]) -> AdsResult<()> {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path)?);
    writeln!(w, "{} {} 001", ug.n, ug.num_edges())?;
    for u in 0..ug.n {
        let lo = ug.u_off[u];
        let hi = ug.u_off[u + 1];
        for j in lo..hi {
            if j > lo {
                write!(w, " ")?;
            }
            let v1 = ug.u_nbr[j] + 1;
            let wt = weights[ug.u_eid[j] as usize].max(1);
            write!(w, "{} {}", v1, wt)?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

fn run_external_partitioner(
    ug: &UndirGraph,
    weights: &[u32],
    bin_path: &Path,
    kind: ExternalPartitionerKind,
    seed: u64,
    threads: usize,
    work_dir: &Path,
) -> AdsResult<Vec<u32>> {
    std::fs::create_dir_all(work_dir)?;
    let graph_path = work_dir.join("w09.metis.graph");
    let order_path = work_dir.join("w09.order.u32");
    write_metis_graph(&graph_path, ug, weights)?;

    let mut cmd = Command::new(bin_path);
    match kind {
        ExternalPartitionerKind::PartMetis => {
            cmd.arg(&graph_path)
                .arg(&order_path)
                .arg(seed.to_string());
        }
        ExternalPartitionerKind::PartKaMinPar => {
            cmd.arg(&graph_path)
                .arg(&order_path)
                .arg(seed.to_string())
                .arg(threads.max(1).to_string());
        }
    }
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(AdsError::InvalidOrder(format!(
            "external partitioner {:?} failed ({}): {}",
            bin_path,
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    load_u32_order_file(&order_path, ug.n)
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Pure-Rust weighted recursive bisection (BFS pseudo-peripheral seeded bisection +
/// multi-pass Fiduccia-Mattheyses gain refinement) terminating at `|V| <= leaf_threshold`.
pub fn builtin_weighted_recursive_bisection(
    ug: &UndirGraph,
    weights: &[u32],
    seed: u64,
    leaf_threshold: usize,
) -> Vec<u32> {
    let n = ug.n;
    if n <= 1 {
        return (0..n as u32).collect();
    }

    // Reusable per-vertex scratch indexed by global vertex ID.
    let mut local_idx = vec![u32::MAX; n];
    let mut order = Vec::with_capacity(n);
    let initial: Vec<u32> = (0..n as u32).collect();
    let mut rng_state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);

    // Explicit stack to avoid stack overflow on unbalanced graphs.
    let mut stack: Vec<Vec<u32>> = vec![initial];
    let mut q = VecDeque::new();

    while let Some(verts) = stack.pop() {
        let m = verts.len();
        if m <= leaf_threshold {
            order.extend_from_slice(&verts);
            continue;
        }
        // Map global vertex IDs -> local 0..m.
        for (li, &u) in verts.iter().enumerate() {
            local_idx[u as usize] = li as u32;
        }

        // Build compact induced weighted subgraph adjacency in local indices.
        let mut adj: Vec<Vec<(u32, i64)>> = vec![Vec::new(); m];
        let mut wdeg = vec![0i64; m];
        for (li, &u) in verts.iter().enumerate() {
            let uu = u as usize;
            for j in ug.u_off[uu]..ug.u_off[uu + 1] {
                let v = ug.u_nbr[j] as usize;
                let lj = local_idx[v];
                if lj != u32::MAX {
                    let wt = weights[ug.u_eid[j] as usize] as i64;
                    adj[li].push((lj, wt));
                    wdeg[li] += wt;
                }
            }
        }
        for &u in &verts {
            local_idx[u as usize] = u32::MAX;
        }

        // 1. Seeded heavy-BFS initial bisection (2-hop pseudo-peripheral seed).
        rng_state = splitmix64(rng_state);
        let start0 = (rng_state as usize) % m;
        let seed_a = farthest_bfs_node(&adj, start0, &mut q);
        let target_left = m / 2;

        let mut side = vec![1u8; m];
        let mut left_cnt = 0usize;
        let mut visited = vec![false; m];
        q.clear();
        let mut scan_ptr = 0usize;
        let mut cur_seed = seed_a;

        while left_cnt < target_left {
            if !visited[cur_seed] {
                visited[cur_seed] = true;
                q.push_back(cur_seed);
            }
            while let Some(u) = q.pop_front() {
                if side[u] == 1 {
                    side[u] = 0;
                    left_cnt += 1;
                    if left_cnt >= target_left {
                        break;
                    }
                }
                // Traverse neighbors in descending edge-weight order for cohesive growth.
                let mut nbrs: Vec<(u32, i64)> = adj[u].clone();
                nbrs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (v, _) in nbrs {
                    let vi = v as usize;
                    if !visited[vi] {
                        visited[vi] = true;
                        q.push_back(vi);
                    }
                }
            }
            if left_cnt >= target_left {
                break;
            }
            while scan_ptr < m && visited[scan_ptr] {
                scan_ptr += 1;
            }
            if scan_ptr >= m {
                break;
            }
            cur_seed = scan_ptr;
        }

        // 2. Multi-pass greedy FM/KL boundary refinement preserving exact balance (±1).
        let max_side = (m + 1) / 2 + ((m / 32).min(4));
        let mut d_gain = vec![0i64; m];
        for u in 0..m {
            let su = side[u];
            let mut ext = 0i64;
            let mut int = 0i64;
            for &(v, wt) in &adj[u] {
                if side[v as usize] == su {
                    int += wt;
                } else {
                    ext += wt;
                }
            }
            d_gain[u] = ext - int;
        }

        let mut left_sz = side.iter().filter(|&&s| s == 0).count();
        let mut right_sz = m - left_sz;
        let max_passes = if m <= 2048 { 6 } else { 3 };
        let mut locked = vec![false; m];
        let mut move_seq: Vec<(usize, i64)> = Vec::with_capacity(m);

        for _pass in 0..max_passes {
            locked.fill(false);
            move_seq.clear();
            let mut best_prefix = 0usize;
            let mut best_cum = 0i64;
            let mut cum = 0i64;

            // Collect boundary vertices with positive or near-positive gain.
            let mut cands: Vec<usize> = (0..m).filter(|&u| d_gain[u] > 0).collect();
            if cands.is_empty() {
                break;
            }
            cands.sort_unstable_by(|&a, &b| d_gain[b].cmp(&d_gain[a]).then_with(|| a.cmp(&b)));

            let limit_moves = cands.len().min(m / 2 + 1);
            for &u in cands.iter().take(limit_moves) {
                if locked[u] {
                    continue;
                }
                let su = side[u];
                let can_move = if su == 0 {
                    right_sz + 1 <= max_side && left_sz > 1
                } else {
                    left_sz + 1 <= max_side && right_sz > 1
                };
                if !can_move {
                    continue;
                }
                let g = d_gain[u];
                if g <= 0 {
                    continue;
                }
                locked[u] = true;
                side[u] = 1 - su;
                if su == 0 {
                    left_sz -= 1;
                    right_sz += 1;
                } else {
                    right_sz -= 1;
                    left_sz += 1;
                }
                cum += g;
                d_gain[u] = -g;
                for &(v, wt) in &adj[u] {
                    let vi = v as usize;
                    if side[vi] == side[u] {
                        d_gain[vi] -= 2 * wt;
                    } else {
                        d_gain[vi] += 2 * wt;
                    }
                }
                move_seq.push((u, g));
                if cum > best_cum {
                    best_cum = cum;
                    best_prefix = move_seq.len();
                }
            }

            // Roll back suffix after best_prefix.
            for &(u, _) in move_seq[best_prefix..].iter().rev() {
                let su = side[u];
                side[u] = 1 - su;
                if su == 0 {
                    left_sz -= 1;
                    right_sz += 1;
                } else {
                    right_sz -= 1;
                    left_sz += 1;
                }
                d_gain[u] = -d_gain[u];
                for &(v, wt) in &adj[u] {
                    let vi = v as usize;
                    if side[vi] == side[u] {
                        d_gain[vi] -= 2 * wt;
                    } else {
                        d_gain[vi] += 2 * wt;
                    }
                }
            }
            if best_cum <= 0 {
                break;
            }
        }

        let mut left = Vec::with_capacity(left_sz);
        let mut right = Vec::with_capacity(right_sz);
        for (li, &u) in verts.iter().enumerate() {
            if side[li] == 0 {
                left.push(u);
            } else {
                right.push(u);
            }
        }
        // Fallback guarantee against degenerate empty side.
        if left.is_empty() || right.is_empty() {
            let mid = verts.len() / 2;
            left = verts[..mid].to_vec();
            right = verts[mid..].to_vec();
        }
        // Push right first so left is emitted before right in DFS order.
        stack.push(right);
        stack.push(left);
    }

    order
}

fn farthest_bfs_node(adj: &[Vec<(u32, i64)>], start: usize, q: &mut VecDeque<usize>) -> usize {
    let m = adj.len();
    let mut vis = vec![false; m];
    q.clear();
    vis[start] = true;
    q.push_back(start);
    let mut last = start;
    while let Some(u) = q.pop_front() {
        last = u;
        for &(v, _) in &adj[u] {
            let vi = v as usize;
            if !vis[vi] {
                vis[vi] = true;
                q.push_back(vi);
            }
        }
    }
    last
}

/// Compute weighted cut ratio `cut_weight / total_weight` at a midpoint split of `order`
/// (diagnostic helper to validate partitioning quality in tests).
pub fn midpoint_cut_weight(ug: &UndirGraph, weights: &[u32], order: &[u32]) -> (u128, u128) {
    let n = ug.n;
    let mut pos = vec![0usize; n];
    for (p, &u) in order.iter().enumerate() {
        pos[u as usize] = p;
    }
    let mid = n / 2;
    let mut cut = 0u128;
    let mut tot = 0u128;
    for e in 0..ug.num_edges() {
        let wt = weights[e] as u128;
        tot += wt;
        let la = pos[ug.ue_a[e] as usize] < mid;
        let lb = pos[ug.ue_b[e] as usize] < mid;
        if la != lb {
            cut += wt;
        }
    }
    (cut, tot)
}
