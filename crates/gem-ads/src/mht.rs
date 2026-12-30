//! Compact internal-only binary Merkle Hash Tree (shared-leaf, skips all-padding `NIL` siblings).

use rayon::prelude::*;

use crate::error::{AdsError, AdsResult};
use crate::hash::{Hash, NIL, get_hash, hash_tree_node, put_hash};

/// Check whether node `k` in a 1-indexed binary heap of width `w = m.next_power_of_two()`
/// covers at least one non-padding leaf in `0..m`.
#[inline(always)]
pub fn is_nonpad_node(k: usize, m: usize, w: usize) -> bool {
    if m == 0 || k == 0 {
        return false;
    }
    if k >= w {
        return (k - w) < m;
    }
    let msb = usize::BITS - 1 - k.leading_zeros();
    let lvl_base = 1usize << msb;
    let span = w >> msb;
    (k - lvl_base) * span < m
}

/// Internal-only binary MHT storing nodes `1..w` (leaves are supplied via closure to avoid
/// duplicating leaf arrays across trees).
#[derive(Clone, Debug)]
pub struct CompactMht {
    pub m: usize,
    pub w: usize,
    pub h: usize,
    /// `internal[k]` holds node `k` for `1 <= k < w`; `internal[0]` is unused (`NIL`).
    /// For `m == 0`, `w == 0, h == 0, root == NIL`.
    /// For `m == 1`, `w == 1, h == 0, root == leaf(0)`.
    pub internal: Vec<Hash>,
    pub root: Hash,
}

impl CompactMht {
    pub fn build<F: Fn(usize) -> Hash>(m: usize, leaf_fn: F) -> Self {
        Self::build_in(false, m, leaf_fn)
    }

    fn build_in<F: Fn(usize) -> Hash>(top: bool, m: usize, leaf_fn: F) -> Self {
        if m == 0 {
            return Self {
                m: 0,
                w: 0,
                h: 0,
                internal: Vec::new(),
                root: NIL,
            };
        }
        if m == 1 {
            return Self {
                m: 1,
                w: 1,
                h: 0,
                internal: Vec::new(),
                root: leaf_fn(0),
            };
        }
        let w = m.next_power_of_two();
        let h = w.trailing_zeros() as usize;
        let mut internal = vec![NIL; w];
        let half = w >> 1;
        for i in 0..half {
            let l_idx = 2 * i;
            if l_idx >= m {
                break;
            }
            let lh = leaf_fn(l_idx);
            let rh = if l_idx + 1 < m {
                leaf_fn(l_idx + 1)
            } else {
                NIL
            };
            internal[half + i] = hash_tree_node(top, (half + i) as u32, &lh, &rh);
        }
        for k in (1..half).rev() {
            if is_nonpad_node(k, m, w) {
                let lh = internal[k << 1];
                let rh = internal[(k << 1) | 1];
                internal[k] = hash_tree_node(top, k as u32, &lh, &rh);
            }
        }
        let root = internal[1];
        Self {
            m,
            w,
            h,
            internal,
            root,
        }
    }

    pub fn build_parallel<F: Fn(usize) -> Hash + Sync>(m: usize, leaf_fn: F) -> Self {
        Self::build_parallel_in(false, m, leaf_fn)
    }

    pub(crate) fn build_parallel_in<F: Fn(usize) -> Hash + Sync>(
        top: bool,
        m: usize,
        leaf_fn: F,
    ) -> Self {
        if m <= 4096 {
            return Self::build_in(top, m, leaf_fn);
        }
        let w = m.next_power_of_two();
        let h = w.trailing_zeros() as usize;
        let mut internal = vec![NIL; w];
        let half = w >> 1;

        // Bottom internal level computed in parallel.
        internal[half..w]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, slot)| {
                let l_idx = 2 * i;
                if l_idx < m {
                    let lh = leaf_fn(l_idx);
                    let rh = if l_idx + 1 < m {
                        leaf_fn(l_idx + 1)
                    } else {
                        NIL
                    };
                    *slot = hash_tree_node(top, (half + i) as u32, &lh, &rh);
                }
            });

        // Level-by-level parallel reduction for large upper levels, then serial near root.
        let mut level_start = half >> 1;
        while level_start >= 1 {
            if level_start >= 256 {
                let (upper, lower) = internal.split_at_mut(level_start << 1);
                let cur_level = &mut upper[level_start..];
                cur_level.par_iter_mut().enumerate().for_each(|(i, slot)| {
                    let k = level_start + i;
                    if is_nonpad_node(k, m, w) {
                        let lh = lower[2 * i];
                        let rh = lower[2 * i + 1];
                        *slot = hash_tree_node(top, k as u32, &lh, &rh);
                    }
                });
            } else {
                for k in level_start..(level_start << 1) {
                    if is_nonpad_node(k, m, w) {
                        let lh = internal[k << 1];
                        let rh = internal[(k << 1) | 1];
                        internal[k] = hash_tree_node(top, k as u32, &lh, &rh);
                    }
                }
            }
            level_start >>= 1;
        }
        let root = internal[1];
        Self {
            m,
            w,
            h,
            internal,
            root,
        }
    }

    pub fn nonpad_internal_count(&self) -> usize {
        if self.m <= 1 {
            return 0;
        }
        (1..self.w)
            .filter(|&k| is_nonpad_node(k, self.m, self.w))
            .count()
    }

    /// Emit compact multiproof sibling hashes for strictly sorted `slots` in `0..self.m`.
    /// All-padding `NIL` siblings are deterministically reconstructed by the verifier and omitted.
    /// Returns the number of 32-byte sibling hashes emitted.
    pub fn prove_slots<F: Fn(usize) -> Hash>(
        &self,
        slots: &[u32],
        leaf_fn: F,
        cur: &mut Vec<u32>,
        nxt: &mut Vec<u32>,
        vo: &mut Vec<u8>,
    ) -> usize {
        if slots.is_empty() || self.m <= 1 {
            return 0;
        }
        cur.clear();
        let wu = self.w as u32;
        for &sl in slots {
            debug_assert!((sl as usize) < self.m);
            cur.push(wu + sl);
        }
        let mut emitted = 0usize;
        for _ in 0..self.h {
            nxt.clear();
            let mut i = 0usize;
            let len = cur.len();
            while i < len {
                let idx = cur[i];
                if (idx & 1) == 0 && i + 1 < len && cur[i + 1] == idx + 1 {
                    i += 2;
                } else {
                    let sib = (idx ^ 1) as usize;
                    if is_nonpad_node(sib, self.m, self.w) {
                        let sh = if sib >= self.w {
                            leaf_fn(sib - self.w)
                        } else {
                            self.internal[sib]
                        };
                        put_hash(vo, &sh);
                        emitted += 1;
                    }
                    i += 1;
                }
                nxt.push(idx >> 1);
            }
            std::mem::swap(cur, nxt);
        }
        emitted
    }

    /// Verify a compact multiproof for strictly sorted `(slot, leaf_hash)` pairs in `0..m`.
    pub fn verify_slots(
        m: usize,
        pairs: &[(u32, Hash)],
        buf: &[u8],
        pos: &mut usize,
        cur: &mut Vec<(u32, Hash)>,
        nxt: &mut Vec<(u32, Hash)>,
    ) -> AdsResult<Hash> {
        Self::verify_slots_in(false, m, pairs, buf, pos, cur, nxt)
    }

    pub(crate) fn verify_slots_in(
        top: bool,
        m: usize,
        pairs: &[(u32, Hash)],
        buf: &[u8],
        pos: &mut usize,
        cur: &mut Vec<(u32, Hash)>,
        nxt: &mut Vec<(u32, Hash)>,
    ) -> AdsResult<Hash> {
        if m == 0 {
            if !pairs.is_empty() {
                return Err(AdsError::MalformedProof(
                    "non-empty openings for empty tree".into(),
                ));
            }
            return Ok(NIL);
        }
        if pairs.is_empty() {
            return Err(AdsError::MalformedProof(
                "empty openings for non-empty tree".into(),
            ));
        }
        if (pairs.last().unwrap().0 as usize) >= m
            || !pairs.windows(2).all(|p| p[0].0 < p[1].0)
        {
            return Err(AdsError::MalformedProof(
                "unsorted, duplicate, or out-of-range MHT slots".into(),
            ));
        }
        if m == 1 {
            return Ok(pairs[0].1);
        }
        let w = m.next_power_of_two();
        let h = w.trailing_zeros() as usize;
        cur.clear();
        let wu = w as u32;
        for &(sl, lh) in pairs {
            cur.push((wu + sl, lh));
        }
        for _ in 0..h {
            nxt.clear();
            let mut i = 0usize;
            let len = cur.len();
            while i < len {
                let (idx, lh) = cur[i];
                let p = idx >> 1;
                let ph = if (idx & 1) == 0 && i + 1 < len && cur[i + 1].0 == idx + 1 {
                    let rh = cur[i + 1].1;
                    i += 2;
                    hash_tree_node(top, p, &lh, &rh)
                } else {
                    let sib = (idx ^ 1) as usize;
                    let sh = if is_nonpad_node(sib, m, w) {
                        get_hash(buf, pos)?
                    } else {
                        NIL
                    };
                    i += 1;
                    if (idx & 1) == 0 {
                        hash_tree_node(top, p, &lh, &sh)
                    } else {
                        hash_tree_node(top, p, &sh, &lh)
                    }
                };
                nxt.push((p, ph));
            }
            std::mem::swap(cur, nxt);
        }
        if cur.len() != 1 || cur[0].0 != 1 {
            return Err(AdsError::MalformedProof(
                "MHT reduction did not converge to root".into(),
            ));
        }
        Ok(cur[0].1)
    }
}
