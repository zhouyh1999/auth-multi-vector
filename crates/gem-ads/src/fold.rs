//! Shared Fold forest, exact roots+forks cover solver (greedy + 2 reverse refinement sweeps +
//! disjoint-charge dual lower bound), and folded MHT emitter/reader primitives.

use crate::error::AdsResult;
use crate::hash::{Hash, NIL, get_hash, hash_tree_node, put_hash};
use crate::mht::CompactMht;

#[derive(Clone, Copy, Debug)]
pub struct FoldOffer {
    pub tree_id: u32,
    pub slot: u32,
    pub extra_cost: i32,
    pub fanout: u32,
    pub ci: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct FoldDemand {
    pub is_w: bool,
    pub sort_id: u32,
    pub off: u32,
    pub len: u32,
}

/// Flattened representation of `hid` and `fork` flags across all selected trees.
#[derive(Default)]
pub struct FoldForest {
    pub has_join: bool,
    pub n_trees: usize,
    pub m: Vec<usize>,
    pub w: Vec<usize>,
    pub active_tree: Vec<bool>,
    pub hid_root: Vec<bool>,
    pub join_is_fork: Vec<bool>,
    pub join_fork_id: Vec<u32>,
    pub fork_base: Vec<u32>,
    pub is_fork: Vec<u8>,
    pub total_forks_cap: usize,
    pub base_hashes: usize,
    pub n_all_known_clusters: usize,
    tmp_hid: Vec<u8>,
}

impl FoldForest {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn init<F>(
        &mut self,
        has_join: bool,
        lens: &[usize],
        has_any_offer: &[bool],
        mut for_each_known: F,
    ) where
        F: FnMut(usize, &mut dyn FnMut(usize)),
    {
        self.has_join = has_join;
        self.n_trees = lens.len();
        self.m.clear();
        self.w.clear();
        self.active_tree.clear();
        self.hid_root.clear();
        self.fork_base.clear();
        self.is_fork.clear();
        self.join_is_fork.clear();
        self.join_fork_id.clear();

        let mut fcap = 0usize;
        for (ti, &ml) in lens.iter().enumerate() {
            let wl = if ml == 0 { 0 } else { ml.next_power_of_two() };
            self.m.push(ml);
            self.w.push(wl);
            if ml == 0 {
                self.active_tree.push(false);
                self.hid_root.push(false);
                self.fork_base.push(0);
                continue;
            }
            if !has_any_offer[ti] {
                self.active_tree.push(false);
                self.hid_root.push(true);
                self.fork_base.push(0);
                continue;
            }
            self.active_tree.push(true);
            let fb = fcap;
            self.fork_base.push(fb as u32);
            fcap += wl;
            self.is_fork.resize(fcap, 0);

            if self.tmp_hid.len() < 2 * wl {
                self.tmp_hid.resize(2 * wl, 0);
            }
            let th = &mut self.tmp_hid[..2 * wl];
            th[wl..wl + ml].fill(1);
            th[wl + ml..2 * wl].fill(0);
            for_each_known(ti, &mut |sl| {
                th[wl + sl] = 0;
            });
            for k in (1..wl).rev() {
                let l = th[k << 1];
                let r = th[(k << 1) | 1];
                th[k] = l | r;
                self.is_fork[fb + k] = l & r;
            }
            self.hid_root.push(th[1] != 0);
        }

        let mut base = 0usize;
        let mut ak = 0usize;
        if has_join {
            let nc = lens.len() / 2;
            for ci in 0..nc {
                if lens[2 * ci] == 0 {
                    self.join_is_fork.push(false);
                    self.join_fork_id.push(u32::MAX);
                    continue;
                }
                let hs = self.hid_root[2 * ci];
                let hw = self.hid_root[2 * ci + 1];
                if hs || hw {
                    base += 1;
                } else {
                    ak += 1;
                }
                if hs && hw {
                    let jid = fcap as u32;
                    fcap += 1;
                    self.is_fork.push(1);
                    self.join_is_fork.push(true);
                    self.join_fork_id.push(jid);
                } else {
                    self.join_is_fork.push(false);
                    self.join_fork_id.push(u32::MAX);
                }
            }
        } else {
            for ti in 0..lens.len() {
                if lens[ti] == 0 {
                    continue;
                }
                if self.hid_root[ti] {
                    base += 1;
                } else {
                    ak += 1;
                }
            }
        }
        self.total_forks_cap = fcap;
        self.base_hashes = base;
        self.n_all_known_clusters = ak;
    }
}

#[derive(Default)]
pub struct FoldSolverScratch {
    pub order: Vec<usize>,
    pub chosen: Vec<u32>,
    pub offer_ref: Vec<u32>,
    pub fork_ref: Vec<u32>,
    pub fork_touched: Vec<usize>,
    pub active_forks: usize,
    pub active_extra: i64,
    pub dual_used: Vec<u32>,
    pub dual_touched: Vec<usize>,
    pub dual_path_buf: Vec<u32>,
}

impl FoldSolverScratch {
    pub fn new() -> Self {
        Self {
            dual_path_buf: Vec::with_capacity(64),
            ..Self::default()
        }
    }

    #[inline(always)]
    fn marginal(&self, forest: &FoldForest, offers: &[FoldOffer], oid: usize) -> i32 {
        if self.offer_ref[oid] > 0 {
            return 0;
        }
        let of = offers[oid];
        let mut m = of.extra_cost;
        let ti = of.tree_id as usize;
        let wl = forest.w[ti];
        let fb = forest.fork_base[ti] as usize;
        let mut k = (wl + of.slot as usize) >> 1;
        while k >= 1 {
            let fid = fb + k;
            if forest.is_fork[fid] != 0 && self.fork_ref[fid] == 0 {
                m += 1;
            }
            k >>= 1;
        }
        if forest.has_join {
            let jid = forest.join_fork_id[ti >> 1];
            if jid != u32::MAX && self.fork_ref[jid as usize] == 0 {
                m += 1;
            }
        }
        m
    }

    #[inline(always)]
    fn add_offer(&mut self, forest: &FoldForest, offers: &[FoldOffer], oid: usize) {
        let prev = self.offer_ref[oid];
        self.offer_ref[oid] = prev + 1;
        if prev > 0 {
            return;
        }
        let of = offers[oid];
        self.active_extra += of.extra_cost as i64;
        let ti = of.tree_id as usize;
        let wl = forest.w[ti];
        let fb = forest.fork_base[ti] as usize;
        let mut k = (wl + of.slot as usize) >> 1;
        while k >= 1 {
            let fid = fb + k;
            if forest.is_fork[fid] != 0 {
                if self.fork_ref[fid] == 0 {
                    self.fork_touched.push(fid);
                    self.active_forks += 1;
                }
                self.fork_ref[fid] += 1;
            }
            k >>= 1;
        }
        if forest.has_join {
            let jid = forest.join_fork_id[ti >> 1];
            if jid != u32::MAX {
                let fid = jid as usize;
                if self.fork_ref[fid] == 0 {
                    self.fork_touched.push(fid);
                    self.active_forks += 1;
                }
                self.fork_ref[fid] += 1;
            }
        }
    }

    #[inline(always)]
    fn remove_offer(&mut self, forest: &FoldForest, offers: &[FoldOffer], oid: usize) {
        let prev = self.offer_ref[oid];
        debug_assert!(prev > 0);
        self.offer_ref[oid] = prev - 1;
        if prev > 1 {
            return;
        }
        let of = offers[oid];
        self.active_extra -= of.extra_cost as i64;
        let ti = of.tree_id as usize;
        let wl = forest.w[ti];
        let fb = forest.fork_base[ti] as usize;
        let mut k = (wl + of.slot as usize) >> 1;
        while k >= 1 {
            let fid = fb + k;
            if forest.is_fork[fid] != 0 {
                self.fork_ref[fid] -= 1;
                if self.fork_ref[fid] == 0 {
                    self.active_forks -= 1;
                }
            }
            k >>= 1;
        }
        if forest.has_join {
            let jid = forest.join_fork_id[ti >> 1];
            if jid != u32::MAX {
                let fid = jid as usize;
                self.fork_ref[fid] -= 1;
                if self.fork_ref[fid] == 0 {
                    self.active_forks -= 1;
                }
            }
        }
    }

    /// Greedy + 2 reverse-order local-refinement sweeps.
    /// Returns exact predicted cluster-level hash count `base_hashes + active_forks + active_extra`.
    pub fn solve(
        &mut self,
        forest: &FoldForest,
        offers: &[FoldOffer],
        demands: &[FoldDemand],
        dem_offers: &[u32],
    ) -> usize {
        for &fid in &self.fork_touched {
            self.fork_ref[fid] = 0;
        }
        self.fork_touched.clear();
        if self.fork_ref.len() < forest.total_forks_cap {
            self.fork_ref.resize(forest.total_forks_cap, 0);
        }
        self.offer_ref.clear();
        self.offer_ref.resize(offers.len(), 0);
        self.active_forks = 0;
        self.active_extra = 0;

        let nd = demands.len();
        self.order.clear();
        self.order.extend(0..nd);
        self.order.sort_unstable_by_key(|&di| {
            let d = demands[di];
            (d.len, !d.is_w, d.sort_id)
        });
        self.chosen.clear();
        self.chosen.resize(nd, u32::MAX);

        for oi in 0..nd {
            let di = self.order[oi];
            let d = demands[di];
            debug_assert!(d.len > 0);
            let s0 = d.off as usize;
            let s1 = s0 + d.len as usize;
            if d.len == 1 {
                let oid = dem_offers[s0] as usize;
                self.chosen[di] = oid as u32;
                self.add_offer(forest, offers, oid);
                continue;
            }
            let mut best_oid = dem_offers[s0] as usize;
            let mut best_m = i32::MAX;
            let mut best_fan = 0u32;
            for &oid_u in &dem_offers[s0..s1] {
                let oid = oid_u as usize;
                let m = self.marginal(forest, offers, oid);
                let fan = offers[oid].fanout;
                if m < best_m || (m == best_m && fan > best_fan) {
                    best_m = m;
                    best_fan = fan;
                    best_oid = oid;
                }
            }
            self.chosen[di] = best_oid as u32;
            self.add_offer(forest, offers, best_oid);
        }

        for _sweep in 0..2 {
            let mut improved = false;
            for oi in (0..nd).rev() {
                let di = self.order[oi];
                let d = demands[di];
                if d.len <= 1 {
                    continue;
                }
                let cur_oid = self.chosen[di] as usize;
                self.remove_offer(forest, offers, cur_oid);
                let cur_m = self.marginal(forest, offers, cur_oid);
                let mut best_oid = cur_oid;
                let mut best_m = cur_m;
                let s0 = d.off as usize;
                let s1 = s0 + d.len as usize;
                for &oid_u in &dem_offers[s0..s1] {
                    let oid = oid_u as usize;
                    if oid == cur_oid {
                        continue;
                    }
                    let m = self.marginal(forest, offers, oid);
                    if m < best_m {
                        best_m = m;
                        best_oid = oid;
                    }
                }
                if best_oid != cur_oid {
                    improved = true;
                    self.chosen[di] = best_oid as u32;
                }
                self.add_offer(forest, offers, best_oid);
            }
            if !improved {
                break;
            }
        }

        ((forest.base_hashes as i64) + (self.active_forks as i64) + self.active_extra) as usize
    }

    /// Valid disjoint-charge dual lower bound (max of deep-first and shallow-first passes).
    pub fn compute_dual_lb(
        &mut self,
        forest: &FoldForest,
        offers: &[FoldOffer],
        demands: &[FoldDemand],
        dem_offers: &[u32],
    ) -> usize {
        if self.dual_used.len() < forest.total_forks_cap {
            self.dual_used.resize(forest.total_forks_cap, 0);
        }
        let lb_deep = self.dual_lb_pass(forest, offers, demands, dem_offers, false);
        let lb_shallow = self.dual_lb_pass(forest, offers, demands, dem_offers, true);
        lb_deep.max(lb_shallow)
    }

    fn dual_lb_pass(
        &mut self,
        forest: &FoldForest,
        offers: &[FoldOffer],
        demands: &[FoldDemand],
        dem_offers: &[u32],
        shallow_first: bool,
    ) -> usize {
        for &fid in &self.dual_touched {
            self.dual_used[fid] = 0;
        }
        self.dual_touched.clear();
        let mut lb = forest.base_hashes;
        let nd = self.order.len();
        for oi in 0..nd {
            let di = self.order[oi];
            let d = demands[di];
            let s0 = d.off as usize;
            let s1 = s0 + d.len as usize;
            let tag = (oi as u32) + 1;

            let mut r = usize::MAX;
            for &oid_u in &dem_offers[s0..s1] {
                let of = offers[oid_u as usize];
                let ti = of.tree_id as usize;
                let wl = forest.w[ti];
                let fb = forest.fork_base[ti] as usize;
                let mut avail = 0usize;
                let mut k = (wl + of.slot as usize) >> 1;
                while k >= 1 {
                    let fid = fb + k;
                    if forest.is_fork[fid] != 0 && self.dual_used[fid] == 0 {
                        avail += 1;
                    }
                    k >>= 1;
                }
                if forest.has_join {
                    let jid = forest.join_fork_id[ti >> 1];
                    if jid != u32::MAX && self.dual_used[jid as usize] == 0 {
                        avail += 1;
                    }
                }
                if avail < r {
                    r = avail;
                    if r == 0 {
                        break;
                    }
                }
            }
            if r == 0 || r == usize::MAX {
                continue;
            }
            lb += r;
            for &oid_u in &dem_offers[s0..s1] {
                let of = offers[oid_u as usize];
                let ti = of.tree_id as usize;
                let wl = forest.w[ti];
                let fb = forest.fork_base[ti] as usize;
                self.dual_path_buf.clear();
                let mut already = 0usize;
                let mut k = (wl + of.slot as usize) >> 1;
                while k >= 1 {
                    let fid = fb + k;
                    if forest.is_fork[fid] != 0 {
                        let u = self.dual_used[fid];
                        if u == tag {
                            already += 1;
                        } else if u == 0 {
                            self.dual_path_buf.push(fid as u32);
                        }
                    }
                    k >>= 1;
                }
                if forest.has_join {
                    let jid = forest.join_fork_id[ti >> 1];
                    if jid != u32::MAX {
                        let fid = jid as usize;
                        let u = self.dual_used[fid];
                        if u == tag {
                            already += 1;
                        } else if u == 0 {
                            self.dual_path_buf.push(jid);
                        }
                    }
                }
                if already < r {
                    let mut need = r - already;
                    if shallow_first {
                        for &fid_u in self.dual_path_buf.iter().rev() {
                            if need == 0 {
                                break;
                            }
                            let fid = fid_u as usize;
                            self.dual_used[fid] = tag;
                            self.dual_touched.push(fid);
                            need -= 1;
                        }
                    } else {
                        for &fid_u in &self.dual_path_buf {
                            if need == 0 {
                                break;
                            }
                            let fid = fid_u as usize;
                            self.dual_used[fid] = tag;
                            self.dual_touched.push(fid);
                            need -= 1;
                        }
                    }
                }
            }
        }
        lb
    }
}

pub fn build_hid_from_known(m: usize, w: usize, known_slots: &[u32], hid: &mut [u8]) {
    hid[w..w + m].fill(1);
    hid[w + m..2 * w].fill(0);
    for &sl in known_slots {
        hid[w + sl as usize] = 0;
    }
    for k in (1..w).rev() {
        hid[k] = hid[k << 1] | hid[(k << 1) | 1];
    }
}

pub fn fill_need_bottom_up(w: usize, slots: &[u32], need: &mut [u8]) {
    need[..2 * w].fill(0);
    for &sl in slots {
        let mut k = w + sl as usize;
        while k >= 1 && need[k] == 0 {
            need[k] = 1;
            k >>= 1;
        }
    }
}

#[inline(always)]
pub fn max_known_ancestor(w: usize, slot: usize, hid: &[u8]) -> usize {
    let mut k = w + slot;
    debug_assert_eq!(hid[k], 0);
    while k > 1 && hid[k >> 1] == 0 {
        k >>= 1;
    }
    k
}

#[allow(clippy::too_many_arguments)]
pub fn emit_fold_tree<FL, FU>(
    mt: &CompactMht,
    hid: &[u8],
    need: &[u8],
    vo: &mut Vec<u8>,
    outer_cnt: &mut usize,
    idle_cnt: &mut usize,
    leaf_at: &FL,
    emit_hidden_leaf: &mut FU,
) where
    FL: Fn(usize) -> Hash,
    FU: FnMut(usize, &mut Vec<u8>),
{
    #[allow(clippy::too_many_arguments)]
    fn rec<FL, FU>(
        mt: &CompactMht,
        k: usize,
        hid: &[u8],
        need: &[u8],
        vo: &mut Vec<u8>,
        outer_cnt: &mut usize,
        idle_cnt: &mut usize,
        leaf_at: &FL,
        emit_hidden_leaf: &mut FU,
    ) where
        FL: Fn(usize) -> Hash,
        FU: FnMut(usize, &mut Vec<u8>),
    {
        if hid[k] == 0 {
            return;
        }
        if need[k] == 0 {
            let h = if k >= mt.w {
                leaf_at(k - mt.w)
            } else {
                mt.internal[k]
            };
            put_hash(vo, &h);
            if k == 1 {
                *idle_cnt += 1;
            } else {
                *outer_cnt += 1;
            }
            return;
        }
        if k >= mt.w {
            emit_hidden_leaf(k - mt.w, vo);
            return;
        }
        rec(
            mt,
            k << 1,
            hid,
            need,
            vo,
            outer_cnt,
            idle_cnt,
            leaf_at,
            emit_hidden_leaf,
        );
        rec(
            mt,
            (k << 1) | 1,
            hid,
            need,
            vo,
            outer_cnt,
            idle_cnt,
            leaf_at,
            emit_hidden_leaf,
        );
    }
    if mt.m == 0 {
        return;
    }
    rec(
        mt,
        1,
        hid,
        need,
        vo,
        outer_cnt,
        idle_cnt,
        leaf_at,
        emit_hidden_leaf,
    );
}

pub fn recompute_all_known<FK>(
    m: usize,
    w: usize,
    k: usize,
    lo: usize,
    span: usize,
    known_leaf_and_mark: &mut FK,
) -> Hash
where
    FK: FnMut(usize) -> Hash,
{
    if lo >= m {
        return NIL;
    }
    if k >= w {
        return known_leaf_and_mark(k - w);
    }
    let half = span >> 1;
    let lh = recompute_all_known(m, w, k << 1, lo, half, known_leaf_and_mark);
    let rh = recompute_all_known(m, w, (k << 1) | 1, lo + half, half, known_leaf_and_mark);
    hash_tree_node(false, k as u32, &lh, &rh)
}

pub fn read_fold_tree<F>(
    m: usize,
    w: usize,
    hid: &[u8],
    need: &[u8],
    buf: &[u8],
    pos: &mut usize,
    leaf_fn: &mut F,
) -> AdsResult<Hash>
where
    F: FnMut(usize, bool, &[u8], &mut usize) -> AdsResult<Hash>,
{
    #[allow(clippy::too_many_arguments)]
    fn rec_known<F>(
        m: usize,
        w: usize,
        k: usize,
        lo: usize,
        span: usize,
        buf: &[u8],
        pos: &mut usize,
        leaf_fn: &mut F,
    ) -> AdsResult<Hash>
    where
        F: FnMut(usize, bool, &[u8], &mut usize) -> AdsResult<Hash>,
    {
        if lo >= m {
            return Ok(NIL);
        }
        if k >= w {
            return leaf_fn(k - w, true, buf, pos);
        }
        let half = span >> 1;
        let lh = rec_known(m, w, k << 1, lo, half, buf, pos, leaf_fn)?;
        let rh = rec_known(m, w, (k << 1) | 1, lo + half, half, buf, pos, leaf_fn)?;
        Ok(hash_tree_node(false, k as u32, &lh, &rh))
    }

    #[allow(clippy::too_many_arguments)]
    fn rec<F>(
        m: usize,
        w: usize,
        k: usize,
        lo: usize,
        span: usize,
        hid: &[u8],
        need: &[u8],
        buf: &[u8],
        pos: &mut usize,
        leaf_fn: &mut F,
    ) -> AdsResult<Hash>
    where
        F: FnMut(usize, bool, &[u8], &mut usize) -> AdsResult<Hash>,
    {
        if hid[k] == 0 {
            return rec_known(m, w, k, lo, span, buf, pos, leaf_fn);
        }
        if need[k] == 0 {
            return get_hash(buf, pos);
        }
        if k >= w {
            return leaf_fn(k - w, false, buf, pos);
        }
        let half = span >> 1;
        let lh = rec(m, w, k << 1, lo, half, hid, need, buf, pos, leaf_fn)?;
        let rh = rec(
            m,
            w,
            (k << 1) | 1,
            lo + half,
            half,
            hid,
            need,
            buf,
            pos,
            leaf_fn,
        )?;
        Ok(hash_tree_node(false, k as u32, &lh, &rh))
    }

    if m == 0 {
        return Ok(NIL);
    }
    rec(m, w, 1, 0, w, hid, need, buf, pos, leaf_fn)
}
