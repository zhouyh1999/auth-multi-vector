//! Offline, per-cluster leaf layout. All local indices refer to the ascending
//! reachable posting. A document can have different slots in different clusters.
use crate::{AdsError, AdsResult, ReachableGraph};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BinaryHeap, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClusterLayout {
    DocId,
    W09,
    /// lambda=0 gives the uniform restart control.
    Ppr {
        alpha: f64,
        lambda: f64,
        tolerance: f64,
        max_iterations: usize,
    },
}
impl ClusterLayout {
    pub fn ppr(alpha: f64, lambda: f64) -> Self {
        Self::Ppr {
            alpha,
            lambda,
            tolerance: 1e-13,
            max_iterations: 4096,
        }
    }
    fn validate(self) -> AdsResult<()> {
        if let Self::Ppr {
            alpha,
            lambda,
            tolerance,
            max_iterations,
        } = self
        {
            if !(0.0 < alpha
                && alpha < 1.0
                && (0.0..1.0).contains(&lambda)
                && tolerance > 0.0
                && tolerance < 1.0
                && max_iterations > 0)
            {
                return Err(AdsError::InvalidInput("invalid PPR parameters".into()));
            }
        }
        Ok(())
    }
}

/// Exact never times out into an approximate answer. Large runs may opt in
/// to Hybrid, which still solves every induced block up to 32 members exactly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CutPolicy {
    #[default]
    Exact,
    Hybrid,
}
type Edge = (usize, usize, f64);
#[derive(Debug)]
pub struct ClusterModel {
    pub members: Vec<u32>,
    pub restart: Vec<f64>,
    pub stationary: Vec<f64>,
    pub transitions: Vec<Vec<(usize, f64)>>,
    /// Local ascending member positions, one record per unordered edge.
    pub edges: Vec<Edge>,
    pub order: Vec<u32>,
    pub root_cut: f64,
    pub iterations: usize,
    pub residual: f64,
}

struct Semantic {
    idf: HashMap<u32, f64>,
    masses: Vec<f64>,
    eps: f64,
}
impl Semantic {
    fn new(g: &ReachableGraph) -> Self {
        let mut idf = HashMap::new();
        for row in &g.unique_codes {
            for &z in row {
                *idf.entry(z).or_insert(0.0) += 1.0;
            }
        }
        let eps = (1.0 / idf.len().max(1) as f64).max(0.001);
        for df in idf.values_mut() {
            *df = 1.0 + ((g.n_reach as f64 + 1.0) / (*df + 1.0)).ln();
        }
        let masses = g
            .unique_codes
            .par_iter()
            .map(|r| r.iter().map(|z| idf[z]).sum())
            .collect();
        Self { idf, masses, eps }
    }
    fn strength(&self, g: &ReachableGraph, u: usize, v: usize) -> f64 {
        let (a, b) = (&g.unique_codes[u], &g.unique_codes[v]);
        let (mut i, mut j, mut shared) = (0, 0, 0.0);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    shared += self.idf[&a[i]];
                    i += 1;
                    j += 1;
                }
            }
        }
        self.eps + shared / (self.masses[u] + self.masses[v] - shared).max(f64::EPSILON)
    }
}

pub fn build_layout(g: &ReachableGraph, mode: ClusterLayout) -> AdsResult<Vec<Vec<u32>>> {
    build_layout_with_policy(g, mode, CutPolicy::Exact)
}

pub fn build_layout_with_policy(
    g: &ReachableGraph,
    mode: ClusterLayout,
    policy: CutPolicy,
) -> AdsResult<Vec<Vec<u32>>> {
    mode.validate()?;
    if mode == ClusterLayout::DocId {
        return Ok(g.postings.clone());
    }
    let semantic = Semantic::new(g);
    (0..g.nc)
        .into_par_iter()
        .map(|c| Ok(model(g, c, mode, &semantic, policy)?.order))
        .collect()
}
/// Inspect one cluster without retaining all clusters' probability vectors in a publication.
pub fn inspect_cluster(
    g: &ReachableGraph,
    c: usize,
    mode: ClusterLayout,
) -> AdsResult<ClusterModel> {
    inspect_cluster_with_policy(g, c, mode, CutPolicy::Exact)
}

pub fn inspect_cluster_with_policy(
    g: &ReachableGraph,
    c: usize,
    mode: ClusterLayout,
    policy: CutPolicy,
) -> AdsResult<ClusterModel> {
    mode.validate()?;
    model(g, c, mode, &Semantic::new(g), policy)
}

fn model(
    g: &ReachableGraph,
    c: usize,
    mode: ClusterLayout,
    sem: &Semantic,
    policy: CutPolicy,
) -> AdsResult<ClusterModel> {
    let members = g
        .postings
        .get(c)
        .ok_or_else(|| AdsError::InvalidInput("unknown cluster".into()))?;
    let n = members.len();
    let mut out = ClusterModel {
        members: members.clone(),
        restart: vec![],
        stationary: vec![],
        transitions: vec![],
        edges: vec![],
        order: members.clone(),
        root_cut: 0.,
        iterations: 0,
        residual: 0.,
    };
    if n == 0 || mode == ClusterLayout::DocId {
        return Ok(out);
    }
    let mut weights = BTreeMap::new();
    for (i, &u) in members.iter().enumerate() {
        let mut ids: Vec<_> = g.adj[u as usize]
            .iter()
            .filter(|&&v| v != u)
            .filter_map(|v| members.binary_search(v).ok())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut row = Vec::with_capacity(ids.len());
        let mut total = 0.0;
        for j in ids {
            let w = sem.strength(g, u as usize, members[j] as usize);
            row.push((j, w));
            total += w;
            if mode == ClusterLayout::W09 {
                *weights.entry((i.min(j), i.max(j))).or_insert(0.0) += w;
            }
        }
        for (_, w) in &mut row {
            *w /= total;
        }
        out.transitions.push(row);
    }
    if let ClusterLayout::Ppr {
        alpha,
        lambda,
        tolerance,
        max_iterations,
    } = mode
    {
        let entry = g.cluster_entries[c]
            .and_then(|u| members.binary_search(&u).ok())
            .ok_or_else(|| {
                AdsError::InvalidInput(format!("missing EP for nonempty cluster {c}"))
            })?;
        out.restart = vec![(1. - lambda) / n as f64; n];
        out.restart[entry] += lambda;
        let mut pi = out.restart.clone();
        let mut next = vec![0.; n];
        let beta = 1. - alpha;
        for it in 1..=max_iterations {
            let dangling: f64 = out
                .transitions
                .iter()
                .zip(&pi)
                .filter(|(r, _)| r.is_empty())
                .map(|(_, p)| *p)
                .sum();
            for (x, r) in next.iter_mut().zip(&out.restart) {
                *x = (alpha + beta * dangling) * r;
            }
            for (i, row) in out.transitions.iter().enumerate() {
                for &(j, p) in row {
                    next[j] += beta * pi[i] * p;
                }
            }
            out.iterations = it;
            out.residual = pi.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
            std::mem::swap(&mut pi, &mut next);
            if out.residual <= tolerance {
                break;
            }
        }
        if !out.residual.is_finite()
            || out.residual > tolerance
            || (pi.iter().sum::<f64>() - 1.).abs() > 1e-9
            || pi.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(AdsError::InvalidInput(format!(
                "PPR failed to converge in cluster {c}"
            )));
        }
        for (i, row) in out.transitions.iter().enumerate() {
            for &(j, p) in row {
                *weights.entry((i.min(j), i.max(j))).or_insert(0.0) += pi[i] * p;
            }
        }
        out.stationary = pi;
    }
    out.edges = weights.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    out.order.clear();
    out.root_cut = split(members, &out.edges, &mut out.order, policy);
    Ok(out)
}

fn cost(left: &[bool], edges: &[Edge]) -> f64 {
    edges
        .iter()
        .filter(|&&(u, v, _)| left[u] != left[v])
        .map(|e| e.2)
        .sum()
}

// A deterministic, capacity-constrained heuristic. Grow the smaller side by
// minimum marginal cut cost. Keep the best of this and the ID-order cut.
// Heap priorities are finite, ordered f64 bits; generation numbers discard stale entries.
fn grow(n: usize, a: usize, edges: &[Edge]) -> Vec<bool> {
    let mut adj = vec![vec![]; n];
    let mut gain = vec![0.0; n];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
        gain[u] -= w;
        gain[v] -= w;
    }
    let priority = |x: f64| {
        let b = x.to_bits();
        if x.is_sign_negative() {
            !b
        } else {
            b ^ (1 << 63)
        }
    };
    let mut heap = BinaryHeap::new();
    let mut generation = vec![0usize; n];
    for (i, &x) in gain.iter().enumerate() {
        heap.push((priority(x), i, 0));
    }
    let mut left = vec![true; n];
    let mut count = 0;
    while count < n - a {
        let (_, u, revision) = heap.pop().expect("every unchosen vertex has a live key");
        if !left[u] || revision != generation[u] {
            continue;
        }
        left[u] = false;
        count += 1;
        for &(v, w) in &adj[u] {
            if left[v] {
                gain[v] += 2. * w;
                generation[v] += 1;
                heap.push((priority(gain[v]), v, generation[v]));
            }
        }
    }
    if a == n - a && !left[0] {
        for x in &mut left {
            *x = !*x;
        }
    }
    left
}

fn prefer(trial: &[bool], best: &mut Vec<bool>, w: &mut f64, edges: &[Edge]) {
    let value = cost(trial, edges);
    if value < *w || (value == *w && trial > best.as_slice()) {
        best.copy_from_slice(trial);
        *w = value;
    }
}

// Improve an incumbent by exchanges that preserve both capacities. The
// pair correction removes the twice-counted gain on their mutual edge.
fn refine(left: &mut [bool], edges: &[Edge]) {
    let n = left.len();
    for _ in 0..12 {
        let mut gain = vec![0.; n];
        for &(u, v, w) in edges {
            let delta = if left[u] == left[v] { -w } else { w };
            gain[u] += delta;
            gain[v] += delta;
        }
        let end = |side| {
            let mut ids: Vec<_> = (0..n).filter(|&i| left[i] == side).collect();
            ids.sort_unstable_by(|&i, &j| gain[j].total_cmp(&gain[i]).then(i.cmp(&j)));
            ids.truncate(32);
            ids
        };
        let (l, r) = (end(true), end(false));
        let mut exchange = None;
        let mut best_gain = 0.;
        for &u in &l {
            for &v in &r {
                let pair = (u.min(v), u.max(v));
                let correction = edges
                    .binary_search_by_key(&pair, |&(a, b, _)| (a, b))
                    .map_or(0., |i| 2. * edges[i].2);
                let net = gain[u] + gain[v] - correction;
                if net > best_gain {
                    exchange = Some((u, v));
                    best_gain = net;
                }
            }
        }
        let Some((u, v)) = exchange else { break };
        let old = cost(left, edges);
        left.swap(u, v);
        if cost(left, edges) >= old {
            left.swap(u, v);
            break;
        }
    }
}

// Depth-first branch and bound. Only crossings with BOTH endpoints fixed
// are charged in the bound. This is a subsequence of the complete sum, in
// the same order, with nonnegative terms. Strict '>' preserves equal-cost
// alternatives for the ID tie break. No bit-mask limit or recursive stack.
fn exact(n: usize, a: usize, edges: &[Edge], best: &mut Vec<bool>, value: &mut f64) {
    let mut degree = vec![0.; n];
    for &(u, v, w) in edges {
        degree[u] += w;
        degree[v] += w;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| degree[j].total_cmp(&degree[i]).then(i.cmp(&j)));
    let mut rank = vec![0; n];
    for (i, &u) in order.iter().enumerate() {
        rank[u] = i;
    }
    let mut trial = vec![false; n];
    let mut stack = vec![(0usize, 0usize, true), (0, 0, false)];
    while let Some((depth, count, side)) = stack.pop() {
        let u = order[depth];
        if a == n - a && u == 0 && !side {
            continue;
        }
        trial[u] = side;
        let used = count + usize::from(side);
        let rest = n - depth - 1;
        if used > a || used + rest < a {
            continue;
        }
        if used == a || used + rest == a {
            for &i in &order[depth + 1..] {
                trial[i] = used < a;
            }
            prefer(&trial, best, value, edges);
            continue;
        }
        let mut bound = 0.;
        for &(i, j, w) in edges {
            if rank[i] <= depth && rank[j] <= depth && trial[i] != trial[j] {
                bound += w;
                if bound > *value {
                    break;
                }
            }
        }
        if bound <= *value {
            let preferred = best[order[depth + 1]];
            stack.push((depth + 1, used, !preferred));
            stack.push((depth + 1, used, preferred));
        }
    }
}

fn solve(n: usize, a: usize, edges: &[Edge], policy: CutPolicy) -> (Vec<bool>, f64) {
    let mut left: Vec<_> = (0..n).map(|i| i < a).collect();
    let mut best = cost(&left, edges);
    // ID prefix is the lexicographically preferred solution at zero cost.
    if best == 0. {
        return (left, best);
    }
    let mut trial = grow(n, a, edges);
    prefer(&trial, &mut left, &mut best, edges);
    refine(&mut trial, edges);
    if a == n - a && !trial[0] {
        for bit in &mut trial {
            *bit = !*bit;
        }
    }
    prefer(&trial, &mut left, &mut best, edges);
    if policy == CutPolicy::Exact || n <= 32 {
        exact(n, a, edges, &mut left, &mut best);
    }
    (left, best)
}

/// Replay a single Eq. (39) decision on a fixed induced graph, with vertices
/// in ascending ID order. Useful when comparing cuts across layout revisions.
pub fn capacity_cut(
    n: usize,
    edges: &[(usize, usize, f64)],
    policy: CutPolicy,
) -> AdsResult<(Vec<bool>, f64)> {
    if n < 2
        || n > u32::MAX as usize
        || edges
            .iter()
            .any(|&(u, v, w)| u >= v || v >= n || !w.is_finite() || w < 0.)
        || !edges
            .windows(2)
            .all(|e| (e[0].0, e[0].1) < (e[1].0, e[1].1))
    {
        return Err(AdsError::InvalidInput("invalid ordered cut graph".into()));
    }
    Ok(solve(n, n.next_power_of_two() / 2, edges, policy))
}

fn split(ids: &[u32], edges: &[Edge], out: &mut Vec<u32>, policy: CutPolicy) -> f64 {
    let n = ids.len();
    if n <= 1 || edges.is_empty() {
        out.extend_from_slice(ids);
        return 0.;
    }
    let a = n.next_power_of_two() / 2;
    let (left, best) = solve(n, a, edges, policy);
    let mut pos = vec![0; n];
    let mut parts = [Vec::with_capacity(a), Vec::with_capacity(n - a)];
    let mut induced = [vec![], vec![]];
    for (i, &id) in ids.iter().enumerate() {
        let p = &mut parts[usize::from(!left[i])];
        pos[i] = p.len();
        p.push(id);
    }
    for &(u, v, w) in edges {
        if left[u] == left[v] {
            induced[usize::from(!left[u])].push((pos[u], pos[v], w));
        }
    }
    for i in 0..2 {
        split(&parts[i], &induced[i], out, policy);
    }
    best
}
