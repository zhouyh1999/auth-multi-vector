//! Deterministic orthogonal 3-round randomized FWHT rotator pinned by `seed`, `rounds`, and `sign_digest`.

use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::error::{QuantError, QuantResult};

#[inline(always)]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[inline(always)]
pub fn hash_domain(domain: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((domain.len() as u32).to_le_bytes());
    h.update(domain);
    h.update(payload);
    h.finalize().into()
}

/// Deterministic `rounds`-round randomized Fast Walsh-Hadamard Transform orthogonal rotation.
/// Uses exact IEEE-754 `f64` butterfly steps without FMA contraction so client & server match bit-exact.
#[derive(Clone, Debug)]
pub struct FwhtRotator {
    pub seed: [u8; 32],
    pub d: usize,
    pub rounds: usize,
    pub signs: Vec<Vec<f64>>,
    pub sign_digest: [u8; 32],
}

impl FwhtRotator {
    pub fn new(seed: [u8; 32], d: usize, rounds: usize) -> QuantResult<Self> {
        if !d.is_power_of_two() || d < 2 {
            return Err(QuantError::InvalidSpec(format!(
                "FWHT dimension {} must be power-of-two >= 2",
                d
            )));
        }
        if rounds == 0 || rounds > 16 {
            return Err(QuantError::InvalidSpec(format!(
                "FWHT rounds {} out of range 1..=16",
                rounds
            )));
        }
        let mut signs = Vec::with_capacity(rounds);
        let mut all_bits = Vec::new();
        for r in 0..rounds {
            let mut row = Vec::with_capacity(d);
            let mut ctr = 0u32;
            while row.len() < d {
                let mut msg = [0u8; 40];
                msg[..32].copy_from_slice(&seed);
                msg[32..36].copy_from_slice(&(r as u32).to_le_bytes());
                msg[36..40].copy_from_slice(&ctr.to_le_bytes());
                let h = sha256_bytes(&msg);
                for &byte in &h {
                    all_bits.push(byte);
                    for bit in 0..8 {
                        if row.len() < d {
                            row.push(if ((byte >> bit) & 1) == 0 { 1.0 } else { -1.0 });
                        }
                    }
                }
                ctr += 1;
            }
            signs.push(row);
        }
        let sign_digest = sha256_bytes(&all_bits);
        Ok(Self {
            seed,
            d,
            rounds,
            signs,
            sign_digest,
        })
    }

    /// Apply orthogonal FWHT rotation `src -> dst` (`src.len() == dst.len() == self.d`).
    pub fn rotate_vec(&self, src: &[f64], dst: &mut [f64]) {
        let d = self.d;
        debug_assert_eq!(src.len(), d);
        debug_assert_eq!(dst.len(), d);
        dst.copy_from_slice(src);
        let inv_sqrt_d = 1.0 / (d as f64).sqrt();
        for r in 0..self.rounds {
            let s = &self.signs[r];
            for j in 0..d {
                dst[j] *= s[j];
            }
            let mut h = 1usize;
            while h < d {
                let step = h * 2;
                let mut i = 0;
                while i < d {
                    for j in 0..h {
                        let a = dst[i + j];
                        let b = dst[i + j + h];
                        dst[i + j] = a + b;
                        dst[i + j + h] = a - b;
                    }
                    i += step;
                }
                h = step;
            }
            for j in 0..d {
                dst[j] *= inv_sqrt_d;
            }
        }
    }

    pub fn rotate_f32_matrix(&self, mat: &[f32], rows: usize) -> Vec<f64> {
        let d = self.d;
        let mut out = vec![0.0f64; rows * d];
        out.par_chunks_mut(d).enumerate().for_each(|(i, dst)| {
            let mut tmp = vec![0.0f64; d];
            for j in 0..d {
                tmp[j] = f64::from(mat[i * d + j]);
            }
            self.rotate_vec(&tmp, dst);
        });
        out
    }

    pub fn rotate_f16_matrix(&self, mat: &[u16], rows: usize) -> Vec<f64> {
        let d = self.d;
        let mut out = vec![0.0f64; rows * d];
        out.par_chunks_mut(d).enumerate().for_each(|(i, dst)| {
            let mut tmp = vec![0.0f64; d];
            for j in 0..d {
                tmp[j] = f64::from(f16::from_bits(mat[i * d + j]).to_f32());
            }
            self.rotate_vec(&tmp, dst);
        });
        out
    }
}
