//! Quantized MaxSim carriers (`Q0..Q3` + MARS progressive 5->9-bit), query quantization,
//! bit packing, dual-binding ADS rerank leaf commitments `r_u`, and canonical MaxSim scoring.

use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use gem_core::{Hash, RawDocumentV3};
use gem_matrix_proof::{
    canonical_point_v1, commit_scalars_v1, prepare_projection_generators_v1, scalar_i64_v1,
};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{QuantError, QuantResult};
use crate::fwht::{FwhtRotator, hash_domain, sha256_bytes};

/// Exact 16-level Lloyd-Max centroids for N(0, 1) (verified MSE = 0.009501).
pub const LLOYD_MAX_16: [f64; 16] = [
    -2.733085, -2.069599, -1.618652, -1.256810, -0.942866, -0.657201, -0.388356, -0.128507,
    0.128507, 0.388356, 0.657201, 0.942866, 1.256810, 1.618652, 2.069599, 2.733085,
];

pub const LLOYD_MAX_16_BOUNDS: [f64; 15] = [
    -2.401342, -1.8441255, -1.437731, -1.099838, -0.8000335, -0.5227785, -0.2584315, 0.0,
    0.2584315, 0.5227785, 0.8000335, 1.099838, 1.437731, 1.8441255, 2.401342,
];

/// Recommended TQ4 fixed-point scale `S_c = 185.0` (overflow-free with `q_i8` and `q_i10` at 1024d).
pub const TQ4_I10_SCALE: f64 = 185.0;

pub const NIL_HASH: Hash = [0u8; 32];

/// Exact 16-entry TQ4 Lloyd-Max integer LUT at `S_c = 185.0`.
pub fn tq4_i10_lut() -> [i16; 16] {
    let mut lut = [0i16; 16];
    for k in 0..16 {
        lut[k] = (LLOYD_MAX_16[k] * TQ4_I10_SCALE).round() as i16;
    }
    lut
}

pub fn tq4_lut_digest(lut: &[i16; 16]) -> Hash {
    let mut b = [0u8; 32];
    for (i, &v) in lut.iter().enumerate() {
        b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    sha256_bytes(&b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CarrierKind {
    Q0Fp16,
    Q1Rsq8Sym,
    Q1Rsq8Asym,
    Q2aRaBitQ5Packed,
    Q2aRaBitQ5Aligned,
    Q2bRaBitQ9Packed,
    Q3Tq4LutI10,
}

impl CarrierKind {
    pub const ALL: [CarrierKind; 7] = [
        CarrierKind::Q0Fp16,
        CarrierKind::Q1Rsq8Sym,
        CarrierKind::Q1Rsq8Asym,
        CarrierKind::Q2aRaBitQ5Packed,
        CarrierKind::Q2aRaBitQ5Aligned,
        CarrierKind::Q2bRaBitQ9Packed,
        CarrierKind::Q3Tq4LutI10,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Q0Fp16 => "Q0_FP16",
            Self::Q1Rsq8Sym => "Q1_RSQ8_sym",
            Self::Q1Rsq8Asym => "Q1_RSQ8_asym",
            Self::Q2aRaBitQ5Packed => "Q2a_RaBitQ5_pack",
            Self::Q2aRaBitQ5Aligned => "Q2a_RaBitQ5_byte",
            Self::Q2bRaBitQ9Packed => "Q2b_RaBitQ9_pack",
            Self::Q3Tq4LutI10 => "Q3_TQ4_i10",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "q0" | "fp16" | "q0_fp16" => Some(Self::Q0Fp16),
            "q1" | "rsq8" | "rsq8_sym" | "q1_rsq8_sym" => Some(Self::Q1Rsq8Sym),
            "rsq8_asym" | "q1_rsq8_asym" => Some(Self::Q1Rsq8Asym),
            "q2a" | "rabitq5" | "rabitq5_pack" | "q2a_rabitq5_pack" => Some(Self::Q2aRaBitQ5Packed),
            "rabitq5_byte" | "q2a_rabitq5_byte" => Some(Self::Q2aRaBitQ5Aligned),
            "q2b" | "rabitq9" | "rabitq9_pack" | "q2b_rabitq9_pack" => {
                Some(Self::Q2bRaBitQ9Packed)
            }
            "q3" | "tq4" | "tq4_i10" | "q3_tq4_i10" => Some(Self::Q3Tq4LutI10),
            _ => None,
        }
    }

    pub fn uses_rotation(self) -> bool {
        !matches!(self, Self::Q0Fp16)
    }

    pub fn supports_mars_progressive(self) -> bool {
        matches!(
            self,
            Self::Q2aRaBitQ5Packed | Self::Q2aRaBitQ5Aligned | Self::Q2bRaBitQ9Packed
        )
    }

    /// Raw packed code bytes per token (excluding per-token scale/zero-point metadata).
    pub fn raw_code_bytes_per_tok(self, d: usize) -> usize {
        match self {
            Self::Q0Fp16 => d * 2,
            Self::Q1Rsq8Sym | Self::Q1Rsq8Asym | Self::Q2aRaBitQ5Aligned => d,
            Self::Q2aRaBitQ5Packed => d * 5 / 8,
            Self::Q2bRaBitQ9Packed => d * 9 / 8,
            Self::Q3Tq4LutI10 => d / 2,
        }
    }

    /// Per-token scalar metadata bytes (alpha/z/f/norm; excluding optional MARS err5).
    pub fn meta_bytes_per_tok(self, mars_enabled: bool) -> usize {
        match self {
            Self::Q0Fp16 => 0,
            Self::Q1Rsq8Asym => 8,
            Self::Q2aRaBitQ5Packed | Self::Q2aRaBitQ5Aligned | Self::Q2bRaBitQ9Packed
                if mars_enabled =>
            {
                8 // f5 + err5
            }
            Self::Q1Rsq8Sym
            | Self::Q2aRaBitQ5Packed
            | Self::Q2aRaBitQ5Aligned
            | Self::Q2bRaBitQ9Packed
            | Self::Q3Tq4LutI10 => 4,
        }
    }

    pub fn global_lut_scale(self, d: usize) -> f64 {
        match self {
            Self::Q0Fp16 => 1.0 / 32767.0,
            Self::Q3Tq4LutI10 => 1.0 / ((d as f64).sqrt() * TQ4_I10_SCALE),
            _ => 1.0,
        }
    }

    pub fn rabitq_constants(self) -> (f64, f64) {
        match self {
            Self::Q2aRaBitQ5Packed | Self::Q2aRaBitQ5Aligned => (16.0, -248.0),
            Self::Q2bRaBitQ9Packed => (1.0, -255.5),
            _ => (1.0, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueryPrecision {
    /// Exact GEM contract: `floor(32767 * q)` (`Q0Fp16` default).
    I16Fixed32767,
    /// Query-uniform 10-bit: `round(q' / (qmax / 511))`.
    I10Uniform,
    /// Production-matched 8-bit: `round(q' / (qmax / 127))` (default for all quantized carriers).
    I8Uniform,
}

impl QueryPrecision {
    pub fn name(self) -> &'static str {
        match self {
            Self::I16Fixed32767 => "q_i16",
            Self::I10Uniform => "q_i10",
            Self::I8Uniform => "q_i8",
        }
    }

    pub fn recommended_for(carrier: CarrierKind) -> Self {
        match carrier {
            CarrierKind::Q0Fp16 => Self::I16Fixed32767,
            _ => Self::I8Uniform,
        }
    }
}

/// Recommended block height `h` controlling single-block element area `h * d <= 16384`:
/// `d >= 1024 => h = 16`, `d = 128 => h = 32`, tiny test `d` => clamped power-of-two.
pub fn recommended_block_height(d: usize) -> usize {
    if d >= 512 {
        16
    } else if d >= 128 {
        32
    } else if d >= 16 {
        16
    } else {
        4
    }
}

/// Cryptographically signed manifest specification binding ALL quantization parameters
/// (Security Binding #1: `rotation_spec`, `query_quant_spec`, `lut_digest`, `block_height`, `mars_z_sigma`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizedSpec {
    pub carrier: CarrierKind,
    pub query_precision: QueryPrecision,
    pub d: usize,
    pub block_height: usize,
    pub fwht_seed: [u8; 32],
    pub fwht_rounds: usize,
    pub fwht_sign_digest: [u8; 32],
    pub lut_digest: Hash,
    pub mars_enabled: bool,
    /// IEEE-754 `f64` bits for deterministic MARS §6.3 `z_sigma` threshold (when `mars_enabled`).
    pub mars_z_sigma_bits: u64,
}

impl QuantizedSpec {
    pub fn new(
        carrier: CarrierKind,
        d: usize,
        block_height: Option<usize>,
        query_precision: Option<QueryPrecision>,
        fwht_seed: [u8; 32],
        mars_enabled: bool,
        mars_z_sigma: f64,
    ) -> QuantResult<Self> {
        let h = block_height.unwrap_or_else(|| recommended_block_height(d));
        let qp = query_precision.unwrap_or_else(|| QueryPrecision::recommended_for(carrier));
        let (fwht_rounds, fwht_sign_digest) = if carrier.uses_rotation() {
            let rot = FwhtRotator::new(fwht_seed, d, 3)?;
            (3usize, rot.sign_digest)
        } else {
            (0usize, NIL_HASH)
        };
        let lut_digest = match carrier {
            CarrierKind::Q3Tq4LutI10 => tq4_lut_digest(&tq4_i10_lut()),
            _ => NIL_HASH,
        };
        let spec = Self {
            carrier,
            query_precision: qp,
            d,
            block_height: h,
            fwht_seed,
            fwht_rounds,
            fwht_sign_digest,
            lut_digest,
            mars_enabled,
            mars_z_sigma_bits: mars_z_sigma.to_bits(),
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> QuantResult<()> {
        if !self.d.is_power_of_two() || self.d < 2 {
            return Err(QuantError::InvalidSpec(format!(
                "dimension d={} must be power-of-two >= 2",
                self.d
            )));
        }
        if !self.block_height.is_power_of_two()
            || self.block_height == 0
            || self.block_height * self.d < 2
        {
            return Err(QuantError::InvalidSpec(format!(
                "block_height h={} must be power-of-two with h*d >= 2",
                self.block_height
            )));
        }
        if matches!(
            self.carrier,
            CarrierKind::Q2aRaBitQ5Packed | CarrierKind::Q2bRaBitQ9Packed
        ) && !self.d.is_multiple_of(8)
        {
            return Err(QuantError::InvalidSpec(format!(
                "{} requires d % 8 == 0, got d={}",
                self.carrier.name(),
                self.d
            )));
        }
        if self.carrier == CarrierKind::Q3Tq4LutI10 {
            let expected_lut = tq4_lut_digest(&tq4_i10_lut());
            if self.lut_digest != expected_lut {
                return Err(QuantError::InvalidSpec(
                    "TQ4 lut_digest does not match canonical S_c=185 Lloyd-Max LUT".into(),
                ));
            }
            if self.query_precision == QueryPrecision::I16Fixed32767 && self.d >= 128 {
                return Err(QuantError::InvalidSpec(
                    "TQ4_i10 with q_i16 is unsafe (near/at i32 overflow); use q_i8 or q_i10".into(),
                ));
            }
        } else if self.lut_digest != NIL_HASH {
            return Err(QuantError::InvalidSpec(
                "non-LUT carrier must have NIL lut_digest".into(),
            ));
        }

        if self.carrier.uses_rotation() {
            let rot = FwhtRotator::new(self.fwht_seed, self.d, self.fwht_rounds)?;
            if rot.sign_digest != self.fwht_sign_digest {
                return Err(QuantError::InvalidSpec(
                    "FWHT sign_digest mismatch with fwht_seed/rounds".into(),
                ));
            }
        } else if self.fwht_rounds != 0 || self.fwht_sign_digest != NIL_HASH {
            return Err(QuantError::InvalidSpec(
                "non-rotated carrier must have fwht_rounds=0 and NIL sign_digest".into(),
            ));
        }

        if self.mars_enabled {
            if !self.carrier.supports_mars_progressive() {
                return Err(QuantError::InvalidSpec(format!(
                    "carrier {} does not support MARS progressive 5->9-bit",
                    self.carrier.name()
                )));
            }
            let z = f64::from_bits(self.mars_z_sigma_bits);
            if !z.is_finite() || z < 0.0 {
                return Err(QuantError::InvalidSpec(
                    "invalid non-finite or negative mars_z_sigma".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn rotator(&self) -> QuantResult<Option<FwhtRotator>> {
        if self.carrier.uses_rotation() {
            Ok(Some(FwhtRotator::new(
                self.fwht_seed,
                self.d,
                self.fwht_rounds,
            )?))
        } else {
            Ok(None)
        }
    }

    pub fn mars_z_sigma(&self) -> f64 {
        f64::from_bits(self.mars_z_sigma_bits)
    }

    /// Canonical SHA-256 digest of the entire `QuantizedSpec` for manifest & IPA statement binding.
    pub fn spec_digest(&self) -> Hash {
        let mut buf = Vec::with_capacity(140);
        buf.extend_from_slice(self.carrier.name().as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.query_precision.name().as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(self.d as u32).to_le_bytes());
        buf.extend_from_slice(&(self.block_height as u32).to_le_bytes());
        buf.extend_from_slice(&self.fwht_seed);
        buf.extend_from_slice(&(self.fwht_rounds as u32).to_le_bytes());
        buf.extend_from_slice(&self.fwht_sign_digest);
        buf.extend_from_slice(&self.lut_digest);
        buf.push(u8::from(self.mars_enabled));
        buf.extend_from_slice(&self.mars_z_sigma_bits.to_le_bytes());
        hash_domain(b"gem.v2.quant-spec.v1", &buf)
    }
}

/// Quantized query ready for both Raw SIMD and Block IPA verification.
#[derive(Clone, Debug)]
pub struct QuantizedQuery {
    pub request_digest: Option<Hash>,
    pub requested_k: Option<usize>,
    pub precision: QueryPrecision,
    pub m: usize,
    pub d: usize,
    pub coords_i16: Vec<i16>,
    pub coords_i8: Vec<i8>,
    pub coords_i32: Vec<i32>,
    pub row_sums: Vec<i64>,
    pub scale: f64,
    pub rotated_f64: Vec<f64>,
}

pub fn quantize_query(q_f32: &[f32], m: usize, spec: &QuantizedSpec) -> QuantResult<QuantizedQuery> {
    spec.validate()?;
    let d = spec.d;
    if m == 0 || q_f32.len() != m * d {
        return Err(QuantError::InvalidSpec(format!(
            "query length {} != m={} * d={}",
            q_f32.len(),
            m,
            d
        )));
    }
    if q_f32.iter().any(|x| !x.is_finite()) {
        return Err(QuantError::InvalidMetadata("non-finite query coordinate".into()));
    }
    let rot = spec.rotator()?;
    let q_f64: Vec<f64> = if let Some(ref r) = rot {
        r.rotate_f32_matrix(q_f32, m)
    } else {
        q_f32.iter().map(|&x| f64::from(x)).collect()
    };

    let (scale, coords_i16) = match spec.query_precision {
        QueryPrecision::I16Fixed32767 => {
            let mut c = Vec::with_capacity(m * d);
            for &x in &q_f64 {
                if !x.is_finite() || x.abs() > 1.05 {
                    return Err(QuantError::InvalidMetadata(format!(
                        "query coordinate {} out of [-1.05, 1.05] for q_i16",
                        x
                    )));
                }
                c.push((x * 32767.0).floor().clamp(-32767.0, 32767.0) as i16);
            }
            (1.0 / 32767.0, c)
        }
        QueryPrecision::I10Uniform | QueryPrecision::I8Uniform => {
            let max_int = match spec.query_precision {
                QueryPrecision::I10Uniform => 511.0,
                QueryPrecision::I8Uniform => 127.0,
                _ => unreachable!(),
            };
            let qmax = q_f64.iter().fold(0.0f64, |a, &b| a.max(b.abs())).max(1e-12);
            let sc = qmax / max_int;
            let c: Vec<i16> = q_f64
                .iter()
                .map(|&x| (x / sc).round().clamp(-max_int, max_int) as i16)
                .collect();
            (sc, c)
        }
    };
    let coords_i8 = if spec.query_precision == QueryPrecision::I8Uniform {
        coords_i16.iter().map(|&v| v as i8).collect()
    } else {
        Vec::new()
    };
    let coords_i32: Vec<i32> = coords_i16.iter().map(|&v| i32::from(v)).collect();
    let row_sums: Vec<i64> = (0..m)
        .map(|i| {
            coords_i16[i * d..(i + 1) * d]
                .iter()
                .map(|&v| i64::from(v))
                .sum()
        })
        .collect();

    Ok(QuantizedQuery {
        request_digest: None,
        requested_k: None,
        precision: spec.query_precision,
        m,
        d,
        coords_i16,
        coords_i8,
        coords_i32,
        row_sums,
        scale,
        rotated_f64: q_f64,
    })
}

// =========================================================================
// Exact Bit Packing Helpers
// =========================================================================

pub fn pack_u5(src: &[u8]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(8));
    let mut out = Vec::with_capacity(src.len() * 5 / 8);
    for c in src.chunks_exact(8) {
        let mut bits: u64 = 0;
        for (i, &v) in c.iter().enumerate() {
            debug_assert!(v < 32);
            bits |= u64::from(v) << (i * 5);
        }
        out.extend_from_slice(&bits.to_le_bytes()[..5]);
    }
    out
}

#[inline]
pub fn unpack_u5_row(packed: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(packed.len() * 8, dst.len() * 5);
    for (p, out) in packed.chunks_exact(5).zip(dst.chunks_exact_mut(8)) {
        let bits = u64::from(p[0])
            | (u64::from(p[1]) << 8)
            | (u64::from(p[2]) << 16)
            | (u64::from(p[3]) << 24)
            | (u64::from(p[4]) << 32);
        out[0] = (bits & 31) as u8;
        out[1] = ((bits >> 5) & 31) as u8;
        out[2] = ((bits >> 10) & 31) as u8;
        out[3] = ((bits >> 15) & 31) as u8;
        out[4] = ((bits >> 20) & 31) as u8;
        out[5] = ((bits >> 25) & 31) as u8;
        out[6] = ((bits >> 30) & 31) as u8;
        out[7] = ((bits >> 35) & 31) as u8;
    }
}

pub fn pack_u4(src: &[u8]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(src.len() / 2);
    for c in src.chunks_exact(2) {
        debug_assert!(c[0] < 16 && c[1] < 16);
        out.push(c[0] | (c[1] << 4));
    }
    out
}

#[inline]
pub fn unpack_u4_row(packed: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(packed.len() * 2, dst.len());
    for (&b, out) in packed.iter().zip(dst.chunks_exact_mut(2)) {
        out[0] = b & 0x0f;
        out[1] = b >> 4;
    }
}

// =========================================================================
// Dual-Binding Rerank Leaf Commitment `r_u` (Zero-Rebuild Adaptive Block/Raw/MARS)
// =========================================================================

pub fn hash_raw_payload(orig_doc_id: u32, token_count: u16, raw_payload: &[u8]) -> Hash {
    let mut buf = Vec::with_capacity(12 + raw_payload.len());
    buf.extend_from_slice(&orig_doc_id.to_le_bytes());
    buf.extend_from_slice(&token_count.to_le_bytes());
    buf.extend_from_slice(&(raw_payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(raw_payload);
    hash_domain(b"gem.v2.rerank.raw.v1", &buf)
}

pub fn hash_block_commitments(
    domain: &[u8],
    orig_doc_id: u32,
    token_count: u16,
    h: usize,
    commits: &[[u8; 32]],
) -> Hash {
    let mut buf = Vec::with_capacity(14 + commits.len() * 32);
    buf.extend_from_slice(&orig_doc_id.to_le_bytes());
    buf.extend_from_slice(&token_count.to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&(commits.len() as u32).to_le_bytes());
    for c in commits {
        buf.extend_from_slice(c);
    }
    hash_domain(domain, &buf)
}

pub fn hash_u32_meta(domain: &[u8], vals: &[u32]) -> Hash {
    let mut buf = Vec::with_capacity(4 + vals.len() * 4);
    buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    hash_domain(domain, &buf)
}

pub fn hash_low_side(low_commits_hash: Hash, low_meta_hash: Hash) -> Hash {
    let mut buf = [0u8; 64];
    buf[0..32].copy_from_slice(&low_commits_hash);
    buf[32..64].copy_from_slice(&low_meta_hash);
    hash_domain(b"gem.v2.rerank.lowside.v1", &buf)
}

pub fn hash_block_side(
    block_commits_hash: Hash,
    low_side_hash: Hash,
    meta1_hash: Hash,
    meta2_hash: Hash,
) -> Hash {
    let mut buf = [0u8; 128];
    buf[0..32].copy_from_slice(&block_commits_hash);
    buf[32..64].copy_from_slice(&low_side_hash);
    buf[64..96].copy_from_slice(&meta1_hash);
    buf[96..128].copy_from_slice(&meta2_hash);
    hash_domain(b"gem.v2.rerank.blkside.v1", &buf)
}

/// Dual-binding rerank commitment `r_u` embedded inside every `gem-ads` document leaf.
/// Binds BOTH Raw payload AND Block commitments + MARS low-plane commitments + per-token metadata
/// so the server can switch between Block, Raw, and MARS Joint Single-IPA per query with ZERO rebuild!
pub fn compute_dual_rerank_digest(
    spec: &QuantizedSpec,
    orig_doc_id: u32,
    token_count: u16,
    raw_payload_hash: Hash,
    block_side_hash: Hash,
) -> Hash {
    // Eq. (9). The block side binds the ordered commitments and the raw
    // side preserves compatibility with the comparison modes.
    let mut buf = Vec::with_capacity(110);
    buf.extend_from_slice(&orig_doc_id.to_le_bytes());
    buf.extend_from_slice(&token_count.to_le_bytes());
    buf.extend_from_slice(&(spec.d as u32).to_le_bytes());
    buf.extend_from_slice(&(spec.block_height as u32).to_le_bytes());
    buf.extend_from_slice(&spec.spec_digest());
    buf.extend_from_slice(&raw_payload_hash);
    buf.extend_from_slice(&block_side_hash);
    hash_domain(b"gem.v2.rerank.dual.v4", &buf)
}

/// Witness storage per document (zero-expansion `Tq4Packed` for TQ4!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DocWitness {
    I16(Vec<i16>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Tq4Packed { packed: Vec<u8>, lut: [i16; 16] },
}

/// Precomputed offline quantized & committed representation of a single corpus document.
#[derive(Clone, Serialize, Deserialize)]
pub struct QuantizedDoc {
    pub orig_doc_id: u32,
    pub token_count: u16,
    /// Exact raw bytes transmitted in Raw mode (packed codes + per-token metadata).
    pub raw_payload: Vec<u8>,
    pub raw_payload_hash: Hash,
    /// Primary witness for Block mode (`I16`, `I8`, `U8`, or zero-expansion `Tq4Packed`).
    pub witness: DocWitness,
    /// Precomputed Ristretto block commitments (length `ceil(token_count / h)`).
    pub block_commitments: Vec<[u8; 32]>,
    pub block_points: Vec<RistrettoPoint>,
    pub block_commitments_hash: Hash,
    /// Per-token metadata `meta1` (`alpha_t`, `f_t`, or `norm_t` as IEEE-754 `u32` bits).
    pub meta1_bits: Vec<u32>,
    /// Per-token metadata `meta2` (`z_t` for `Q1Rsq8Asym`, or `err5_t` for MARS).
    pub meta2_bits: Vec<u32>,
    pub meta1_hash: Hash,
    pub meta2_hash: Hash,
    /// Optional MARS progressive 4-bit low plane (only populated when `spec.mars_enabled`).
    pub low_l4_u8: Option<Vec<u8>>,
    pub low_l4_packed: Option<Vec<u8>>,
    pub low_f9_bits: Option<Vec<u32>>,
    pub low_block_commitments: Option<Vec<[u8; 32]>>,
    pub low_block_points: Option<Vec<RistrettoPoint>>,
    pub low_side_hash: Hash,
    pub block_side_hash: Hash,
    /// Final 32-byte `r_u` digest committed inside `gem-ads`.
    pub dual_rerank_digest: Hash,
}

/// Complete offline quantized corpus indexed by original `orig_doc_id in 0..n_docs`
/// (or sparse committed subset for fast 1M-doc end-to-end benchmarks).
#[derive(Clone)]
pub struct QuantizedCorpus {
    pub spec: QuantizedSpec,
    pub docs: Vec<QuantizedDoc>,
    /// Optional sparse lookup `orig_doc_id -> index in docs` when only a subset of docs is committed.
    pub sparse_index: Option<std::collections::BTreeMap<u32, usize>>,
    /// Convenience flat vector `rerank_digests[orig_doc_id]` (`len == n_orig`) to pass directly into `gem-ads`.
    pub rerank_digests: Vec<Hash>,
}

impl QuantizedCorpus {
    #[inline]
    pub fn get_doc(&self, orig_doc_id: u32) -> Option<&QuantizedDoc> {
        match &self.sparse_index {
            Some(map) => map.get(&orig_doc_id).and_then(|&idx| self.docs.get(idx)),
            None => self.docs.get(orig_doc_id as usize),
        }
    }

    /// Quantize and commit all documents in parallel from canonical `RawDocumentV3` (FP16 bits).
    pub fn build_from_fp16(spec: QuantizedSpec, raw_docs: &[RawDocumentV3]) -> QuantResult<Self> {
        let docs = Self::commit_batch(&spec, 0, raw_docs)?;
        let rerank_digests = docs.iter().map(|d| d.dual_rerank_digest).collect();
        Ok(Self {
            spec,
            docs,
            sparse_index: None,
            rerank_digests,
        })
    }

    /// Commit a contiguous batch while retaining the original IDs in every binding.
    pub fn commit_batch(
        spec: &QuantizedSpec,
        first: usize,
        raw_docs: &[RawDocumentV3],
    ) -> QuantResult<Vec<QuantizedDoc>> {
        spec.validate()?;
        let d = spec.d;
        let h = spec.block_height;
        prepare_projection_generators_v1(h * d)?;
        let rot = spec.rotator()?;
        let lut_tq4 = tq4_i10_lut();

        let docs: Vec<QuantizedDoc> = raw_docs
            .par_iter()
            .enumerate()
            .map(|(idx, doc)| {
                if doc.doc_id as usize != first + idx {
                    return Err(QuantError::InvalidSpec(format!(
                        "non-canonical RawDocumentV3 doc_id {} at index {}",
                        doc.doc_id, first + idx
                    )));
                }
                if usize::from(doc.dimension) != d || doc.token_count == 0 {
                    return Err(QuantError::InvalidSpec(format!(
                        "doc {} dimension {} != spec d={} or empty tokens",
                        doc.doc_id, doc.dimension, d
                    )));
                }
                let n_tok = usize::from(doc.token_count);
                if doc.coordinate_bits.len() != n_tok * d {
                    return Err(QuantError::InvalidSpec(format!(
                        "doc {} coordinate_bits len {} != {}",
                        doc.doc_id,
                        doc.coordinate_bits.len(),
                        n_tok * d
                    )));
                }
                quantize_and_commit_single_doc(
                    doc.doc_id,
                    doc.token_count,
                    &doc.coordinate_bits,
                    spec,
                    rot.as_ref(),
                    &lut_tq4,
                )
            })
            .collect::<QuantResult<Vec<_>>>()?;

        Ok(docs)
    }

    /// Quantize and commit a real subset of documents inside a full `n_orig`-document corpus,
    /// populating real dual-binding `r_u` for every doc in `subset_docs` and keeping
    /// `fallback_digests[orig_id]` for untouched docs. Every query touching only docs in
    /// `subset_docs` runs 100% real end-to-end cryptographic proofs over the full `n_orig` ADS!
    pub fn build_sparse_subset_from_fp16(
        spec: QuantizedSpec,
        n_orig: usize,
        subset_docs: &[RawDocumentV3],
        fallback_digests: &[Hash],
    ) -> QuantResult<Self> {
        spec.validate()?;
        if fallback_digests.len() != n_orig {
            return Err(QuantError::InvalidSpec(format!(
                "fallback_digests len {} != n_orig {}",
                fallback_digests.len(),
                n_orig
            )));
        }
        let d = spec.d;
        let h = spec.block_height;
        prepare_projection_generators_v1(h * d)?;
        let rot = spec.rotator()?;
        let lut_tq4 = tq4_i10_lut();

        let docs: Vec<QuantizedDoc> = subset_docs
            .par_iter()
            .map(|doc| {
                if (doc.doc_id as usize) >= n_orig {
                    return Err(QuantError::InvalidSpec(format!(
                        "subset doc_id {} >= n_orig {}",
                        doc.doc_id, n_orig
                    )));
                }
                if usize::from(doc.dimension) != d || doc.token_count == 0 {
                    return Err(QuantError::InvalidSpec(format!(
                        "doc {} dimension {} != spec d={} or empty tokens",
                        doc.doc_id, doc.dimension, d
                    )));
                }
                let n_tok = usize::from(doc.token_count);
                if doc.coordinate_bits.len() != n_tok * d {
                    return Err(QuantError::InvalidSpec(format!(
                        "doc {} coordinate_bits len {} != {}",
                        doc.doc_id,
                        doc.coordinate_bits.len(),
                        n_tok * d
                    )));
                }
                quantize_and_commit_single_doc(
                    doc.doc_id,
                    doc.token_count,
                    &doc.coordinate_bits,
                    &spec,
                    rot.as_ref(),
                    &lut_tq4,
                )
            })
            .collect::<QuantResult<Vec<_>>>()?;

        let mut rerank_digests = fallback_digests.to_vec();
        let mut sparse_index = std::collections::BTreeMap::new();
        for (idx, doc) in docs.iter().enumerate() {
            if sparse_index.insert(doc.orig_doc_id, idx).is_some() {
                return Err(QuantError::InvalidSpec(format!(
                    "duplicate doc_id {} in sparse subset",
                    doc.orig_doc_id
                )));
            }
            rerank_digests[doc.orig_doc_id as usize] = doc.dual_rerank_digest;
        }
        Ok(Self {
            spec,
            docs,
            sparse_index: Some(sparse_index),
            rerank_digests,
        })
    }

    /// Quantize and commit from `f32` document rows (convenience for unit tests & float inputs).
    pub fn build_from_f32(
        spec: QuantizedSpec,
        docs_f32: &[(u32, u16, Vec<f32>)],
    ) -> QuantResult<Self> {
        let raw_docs: Vec<RawDocumentV3> = docs_f32
            .iter()
            .map(|(id, tc, coords)| RawDocumentV3 {
                doc_id: *id,
                token_count: *tc,
                dimension: spec.d as u16,
                coordinate_bits: coords.iter().map(|&x| f16::from_f32(x).to_bits()).collect(),
            })
            .collect();
        Self::build_from_fp16(spec, &raw_docs)
    }
}

fn commit_doc_witness_blocks(
    witness: &DocWitness,
    n_tok: usize,
    h: usize,
    d: usize,
) -> QuantResult<(Vec<[u8; 32]>, Vec<RistrettoPoint>)> {
    let nb = n_tok.div_ceil(h);
    let mut commits = Vec::with_capacity(nb);
    let mut points = Vec::with_capacity(nb);
    let mut scalars = vec![Scalar::ZERO; h * d];
    let mut row_u4 = vec![0u8; d];

    for b in 0..nb {
        scalars.fill(Scalar::ZERO);
        let t0 = b * h;
        let len = h.min(n_tok - t0);
        let count = len * d;
        let base = t0 * d;
        match witness {
            DocWitness::I16(data) => {
                for i in 0..count {
                    scalars[i] = scalar_i64_v1(i64::from(data[base + i]));
                }
            }
            DocWitness::I8(data) => {
                for i in 0..count {
                    scalars[i] = scalar_i64_v1(i64::from(data[base + i]));
                }
            }
            DocWitness::U8(data) => {
                for i in 0..count {
                    scalars[i] = scalar_i64_v1(i64::from(data[base + i]));
                }
            }
            DocWitness::Tq4Packed { packed, lut } => {
                for r in 0..len {
                    let tok = t0 + r;
                    unpack_u4_row(&packed[tok * (d / 2)..(tok + 1) * (d / 2)], &mut row_u4);
                    for j in 0..d {
                        scalars[r * d + j] = scalar_i64_v1(i64::from(lut[row_u4[j] as usize]));
                    }
                }
            }
        }
        let c = commit_scalars_v1(&scalars)?;
        let pt = canonical_point_v1(c)?;
        commits.push(c);
        points.push(pt);
    }
    Ok((commits, points))
}

fn quantize_and_commit_single_doc(
    orig_doc_id: u32,
    token_count: u16,
    f16_bits: &[u16],
    spec: &QuantizedSpec,
    rot: Option<&FwhtRotator>,
    lut_tq4: &[i16; 16],
) -> QuantResult<QuantizedDoc> {
    let d = spec.d;
    let h = spec.block_height;
    let n_tok = usize::from(token_count);

    let rotated: Vec<f64> = if let Some(r) = rot {
        let mut out = vec![0.0f64; n_tok * d];
        let mut tmp = vec![0.0f64; d];
        for t in 0..n_tok {
            for j in 0..d {
                let x = f64::from(f16::from_bits(f16_bits[t * d + j]).to_f32());
                if !x.is_finite() {
                    return Err(QuantError::InvalidMetadata(format!(
                        "non-finite fp16 in doc {}",
                        orig_doc_id
                    )));
                }
                tmp[j] = x;
            }
            r.rotate_vec(&tmp, &mut out[t * d..(t + 1) * d]);
        }
        out
    } else {
        Vec::new()
    };

    let mut meta1_bits = Vec::new();
    let mut meta2_bits = Vec::new();
    let mut raw_payload = Vec::new();
    let mut low_l4_u8 = None;
    let mut low_l4_packed = None;
    let mut low_f9_bits = None;
    let mut low_block_commitments = None;
    let mut low_block_points = None;

    let witness = match spec.carrier {
        CarrierKind::Q0Fp16 => {
            let mut coords = Vec::with_capacity(n_tok * d);
            raw_payload.reserve(n_tok * d * 2);
            for &bits in f16_bits {
                let x = f64::from(f16::from_bits(bits).to_f32());
                if !x.is_finite() {
                    return Err(QuantError::InvalidMetadata("non-finite Q0 fp16".into()));
                }
                let q = (x * 32767.0).floor().clamp(-32767.0, 32767.0) as i16;
                coords.push(q);
                raw_payload.extend_from_slice(&q.to_le_bytes());
            }
            DocWitness::I16(coords)
        }
        CarrierKind::Q1Rsq8Sym => {
            let mut codes = vec![0i8; n_tok * d];
            meta1_bits.reserve(n_tok);
            for t in 0..n_tok {
                let row = &rotated[t * d..(t + 1) * d];
                let max_abs = row.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
                let alpha = if max_abs > 0.0 {
                    (max_abs / 127.0) as f32
                } else {
                    1.0f32
                };
                meta1_bits.push(alpha.to_bits());
                let inv = 1.0 / f64::from(alpha);
                for j in 0..d {
                    codes[t * d + j] = (row[j] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
            raw_payload.reserve(n_tok * (d + 4));
            for &c in &codes {
                raw_payload.push(c as u8);
            }
            for &a in &meta1_bits {
                raw_payload.extend_from_slice(&a.to_le_bytes());
            }
            DocWitness::I8(codes)
        }
        CarrierKind::Q1Rsq8Asym => {
            let mut codes = vec![0u8; n_tok * d];
            meta1_bits.reserve(n_tok);
            meta2_bits.reserve(n_tok);
            for t in 0..n_tok {
                let row = &rotated[t * d..(t + 1) * d];
                let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
                for &v in row {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let z = mn as f32;
                let span = mx - f64::from(z);
                let alpha = if span > 0.0 {
                    (span / 255.0) as f32
                } else {
                    1.0f32
                };
                meta1_bits.push(alpha.to_bits());
                meta2_bits.push(z.to_bits());
                let inv = 1.0 / f64::from(alpha);
                let z64 = f64::from(z);
                for j in 0..d {
                    codes[t * d + j] = ((row[j] - z64) * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
            raw_payload.reserve(n_tok * (d + 8));
            raw_payload.extend_from_slice(&codes);
            for t in 0..n_tok {
                raw_payload.extend_from_slice(&meta1_bits[t].to_le_bytes());
                raw_payload.extend_from_slice(&meta2_bits[t].to_le_bytes());
            }
            DocWitness::U8(codes)
        }
        CarrierKind::Q2aRaBitQ5Packed
        | CarrierKind::Q2aRaBitQ5Aligned
        | CarrierKind::Q2bRaBitQ9Packed => {
            let mut c9_all = vec![0i16; n_tok * d];
            let mut h5_all = vec![0u8; n_tok * d];
            let mut l4_all = vec![0u8; n_tok * d];
            let mut f9_vec = vec![0u32; n_tok];
            let mut f5_vec = vec![0u32; n_tok];
            let mut err5_vec = vec![0u32; n_tok];

            for t in 0..n_tok {
                let row = &rotated[t * d..(t + 1) * d];
                let norm_sq: f64 = row.iter().map(|&x| x * x).sum();
                let max_abs = row.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
                let delta = if max_abs > 0.0 { max_abs / 255.5 } else { 1.0 };
                let mut dot9 = 0.0f64;
                let mut dot5 = 0.0f64;
                for j in 0..d {
                    let c9 = (row[j] / delta + 256.0).floor().clamp(0.0, 511.0) as u16;
                    let h5 = (c9 >> 4) as u8;
                    let l4 = (c9 & 15) as u8;
                    c9_all[t * d + j] = c9 as i16;
                    h5_all[t * d + j] = h5;
                    l4_all[t * d + j] = l4;
                    dot9 += (f64::from(c9) - 255.5) * row[j];
                    dot5 += (16.0 * f64::from(h5) - 248.0) * row[j];
                }
                let f9 = if dot9.abs() > 1e-12 {
                    (norm_sq / dot9).max(0.0) as f32
                } else {
                    0.0f32
                };
                let f5 = if dot5.abs() > 1e-12 {
                    (norm_sq / dot5).max(0.0) as f32
                } else {
                    0.0f32
                };
                let mut err_sq = 0.0f64;
                for j in 0..d {
                    let recon = f64::from(f5) * (16.0 * f64::from(h5_all[t * d + j]) - 248.0);
                    let diff = row[j] - recon;
                    err_sq += diff * diff;
                }
                f9_vec[t] = f9.to_bits();
                f5_vec[t] = f5.to_bits();
                err5_vec[t] = (err_sq.sqrt() as f32).to_bits();
            }

            if spec.mars_enabled {
                let l4_packed = pack_u4(&l4_all);
                let low_w = DocWitness::U8(l4_all.clone());
                let (lc, lp) = commit_doc_witness_blocks(&low_w, n_tok, h, d)?;
                low_l4_u8 = Some(l4_all.clone());
                low_l4_packed = Some(l4_packed);
                low_f9_bits = Some(f9_vec.clone());
                low_block_commitments = Some(lc);
                low_block_points = Some(lp);
            }

            match spec.carrier {
                CarrierKind::Q2aRaBitQ5Packed => {
                    raw_payload = pack_u5(&h5_all);
                    for &f in &f5_vec {
                        raw_payload.extend_from_slice(&f.to_le_bytes());
                    }
                    if spec.mars_enabled {
                        for &e in &err5_vec {
                            raw_payload.extend_from_slice(&e.to_le_bytes());
                        }
                        meta2_bits = err5_vec;
                    }
                    meta1_bits = f5_vec;
                    DocWitness::U8(h5_all)
                }
                CarrierKind::Q2aRaBitQ5Aligned => {
                    raw_payload.extend_from_slice(&h5_all);
                    for &f in &f5_vec {
                        raw_payload.extend_from_slice(&f.to_le_bytes());
                    }
                    if spec.mars_enabled {
                        for &e in &err5_vec {
                            raw_payload.extend_from_slice(&e.to_le_bytes());
                        }
                        meta2_bits = err5_vec;
                    }
                    meta1_bits = f5_vec;
                    DocWitness::U8(h5_all)
                }
                CarrierKind::Q2bRaBitQ9Packed => {
                    raw_payload = pack_u5(&h5_all);
                    raw_payload.extend_from_slice(&pack_u4(&l4_all));
                    for &f in &f9_vec {
                        raw_payload.extend_from_slice(&f.to_le_bytes());
                    }
                    if spec.mars_enabled {
                        // When MARS progressive is enabled on Q2b, primary witness is H5 and low is L4.
                        for &e in &err5_vec {
                            raw_payload.extend_from_slice(&e.to_le_bytes());
                        }
                        meta1_bits = f5_vec;
                        meta2_bits = err5_vec;
                        DocWitness::U8(h5_all)
                    } else {
                        meta1_bits = f9_vec;
                        DocWitness::I16(c9_all)
                    }
                }
                _ => unreachable!(),
            }
        }
        CarrierKind::Q3Tq4LutI10 => {
            let sqrt_d = (d as f64).sqrt();
            let mut codes_u4 = vec![0u8; n_tok * d];
            meta1_bits.reserve(n_tok);
            for t in 0..n_tok {
                let row = &rotated[t * d..(t + 1) * d];
                let norm = row.iter().map(|&x| x * x).sum::<f64>().sqrt();
                meta1_bits.push((norm as f32).to_bits());
                let factor = if norm > 1e-12 { sqrt_d / norm } else { 0.0 };
                for j in 0..d {
                    let z = row[j] * factor;
                    let mut lo = 0usize;
                    let mut hi = 15usize;
                    while lo < hi {
                        let mid = (lo + hi) >> 1;
                        if z >= LLOYD_MAX_16_BOUNDS[mid] {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    codes_u4[t * d + j] = lo as u8;
                }
            }
            let packed = pack_u4(&codes_u4);
            raw_payload.reserve(packed.len() + n_tok * 4);
            raw_payload.extend_from_slice(&packed);
            for &nm in &meta1_bits {
                raw_payload.extend_from_slice(&nm.to_le_bytes());
            }
            DocWitness::Tq4Packed {
                packed,
                lut: *lut_tq4,
            }
        }
    };

    let (block_commitments, block_points) = commit_doc_witness_blocks(&witness, n_tok, h, d)?;
    let raw_payload_hash = hash_raw_payload(orig_doc_id, token_count, &raw_payload);
    let block_commitments_hash = hash_block_commitments(
        b"gem.v2.rerank.blk.v1",
        orig_doc_id,
        token_count,
        h,
        &block_commitments,
    );
    let meta1_hash = hash_u32_meta(b"gem.v2.rerank.m1.v1", &meta1_bits);
    let meta2_hash = hash_u32_meta(b"gem.v2.rerank.m2.v1", &meta2_bits);
    let low_side_hash = if let (Some(lc), Some(lf9)) = (&low_block_commitments, &low_f9_bits) {
        let lch = hash_block_commitments(b"gem.v2.rerank.lblk.v1", orig_doc_id, token_count, h, lc);
        let lmh = hash_u32_meta(b"gem.v2.rerank.lm.v1", lf9);
        hash_low_side(lch, lmh)
    } else {
        NIL_HASH
    };
    let block_side_hash = hash_block_side(
        block_commitments_hash,
        low_side_hash,
        meta1_hash,
        meta2_hash,
    );
    let dual_rerank_digest = compute_dual_rerank_digest(
        spec,
        orig_doc_id,
        token_count,
        raw_payload_hash,
        block_side_hash,
    );

    Ok(QuantizedDoc {
        orig_doc_id,
        token_count,
        raw_payload,
        raw_payload_hash,
        witness,
        block_commitments,
        block_points,
        block_commitments_hash,
        meta1_bits,
        meta2_bits,
        meta1_hash,
        meta2_hash,
        low_l4_u8,
        low_l4_packed,
        low_f9_bits,
        low_block_commitments,
        low_block_points,
        low_side_hash,
        block_side_hash,
        dual_rerank_digest,
    })
}

/// Validate per-token `meta1` (scales: finite & non-negative) and `meta2` (zero-points / error norms).
pub fn validate_token_metadata(
    carrier: CarrierKind,
    mars_enabled: bool,
    n_tok: usize,
    meta1_bits: &[u32],
    meta2_bits: &[u32],
) -> QuantResult<()> {
    match carrier {
        CarrierKind::Q0Fp16 => {
            if !meta1_bits.is_empty() || !meta2_bits.is_empty() {
                return Err(QuantError::InvalidMetadata(
                    "Q0Fp16 must not carry token metadata".into(),
                ));
            }
        }
        CarrierKind::Q1Rsq8Asym => {
            if meta1_bits.len() != n_tok || meta2_bits.len() != n_tok {
                return Err(QuantError::InvalidMetadata(
                    "Q1Rsq8Asym metadata length mismatch".into(),
                ));
            }
            for &b in meta1_bits {
                let v = f32::from_bits(b);
                if !v.is_finite() || v < 0.0 {
                    return Err(QuantError::InvalidMetadata(format!(
                        "invalid scale metadata {}",
                        v
                    )));
                }
            }
            for &b in meta2_bits {
                let v = f32::from_bits(b);
                if !v.is_finite() {
                    return Err(QuantError::InvalidMetadata(format!(
                        "non-finite zero-point metadata {}",
                        v
                    )));
                }
            }
        }
        _ => {
            if meta1_bits.len() != n_tok {
                return Err(QuantError::InvalidMetadata(
                    "meta1 length mismatch".into(),
                ));
            }
            for &b in meta1_bits {
                let v = f32::from_bits(b);
                if !v.is_finite() || v < 0.0 {
                    return Err(QuantError::InvalidMetadata(format!(
                        "invalid scale metadata {}",
                        v
                    )));
                }
            }
            if mars_enabled {
                if meta2_bits.len() != n_tok {
                    return Err(QuantError::InvalidMetadata(
                        "MARS err5 meta2 length mismatch".into(),
                    ));
                }
                for &b in meta2_bits {
                    let v = f32::from_bits(b);
                    if !v.is_finite() || v < 0.0 {
                        return Err(QuantError::InvalidMetadata(format!(
                            "invalid MARS err5 metadata {}",
                            v
                        )));
                    }
                }
            } else if !meta2_bits.is_empty() {
                return Err(QuantError::InvalidMetadata(
                    "unexpected non-empty meta2".into(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn q0_integer_ranking(
    table: &[i32],
    m: usize,
    new_doc_ids: &[u32],
    orig_doc_ids: &[u32],
    doc_offsets: &[usize],
) -> Vec<(u32, u32, i64)> {
    let n_tok = *doc_offsets.last().unwrap_or(&0);
    let mut exact: Vec<_> = (0..new_doc_ids.len())
        .map(|i| {
            let sum: i64 = (0..m)
                .map(|j| {
                    let row = &table[j * n_tok + doc_offsets[i]..j * n_tok + doc_offsets[i + 1]];
                    i64::from(*row.iter().max().expect("checked nonempty document"))
                })
                .sum();
            (new_doc_ids[i], orig_doc_ids[i], sum)
        })
        .collect();
    exact.sort_unstable_by_key(|&(u, orig, s)| (std::cmp::Reverse(s), orig, u));
    exact
}

/// Canonical deterministic MaxSim reconstruction from query-major integer dot table `Y` (`m * total_tokens`)
/// and authenticated per-token metadata. Strictly initializes `best = f64::NEG_INFINITY` (zero-padding isolated).
#[allow(clippy::too_many_arguments)]
pub fn compute_maxsim_from_table(
    table: &[i32],
    q: &QuantizedQuery,
    spec: &QuantizedSpec,
    new_doc_ids: &[u32],
    orig_doc_ids: &[u32],
    doc_lens: &[usize],
    doc_offsets: &[usize],
    meta1_bits: &[u32],
    meta2_bits: &[u32],
) -> QuantResult<Vec<(u32, u32, f64)>> {
    let m = q.m;
    let n_docs = new_doc_ids.len();
    let n_tok = *doc_offsets.last().unwrap_or(&0);
    if orig_doc_ids.len() != n_docs
        || doc_lens.len() != n_docs
        || doc_offsets.len() != n_docs + 1
        || doc_offsets[0] != 0
        || doc_offsets
            .windows(2)
            .zip(doc_lens)
            .any(|(w, &len)| len == 0 || w[1].checked_sub(w[0]) != Some(len))
        || m.checked_mul(n_tok) != Some(table.len())
        || m > u16::MAX as usize
    {
        return Err(QuantError::MalformedVo(
            "score table length mismatch".into(),
        ));
    }
    validate_token_metadata(spec.carrier, spec.mars_enabled, n_tok, meta1_bits, meta2_bits)?;

    let q_scale = q.scale * spec.carrier.global_lut_scale(spec.d);
    // At most u16::MAX signed i32 row maxima. Rank before converting to display units.
    if spec.carrier == CarrierKind::Q0Fp16 {
        let exact = q0_integer_ranking(table, m, new_doc_ids, orig_doc_ids, doc_offsets);
        return Ok(exact
            .into_iter()
            .map(|(u, orig, s)| (u, orig, s as f64 * q_scale))
            .collect());
    }
    let (hm, oc) = if spec.mars_enabled {
        (16.0, -248.0)
    } else {
        spec.carrier.rabitq_constants()
    };

    let mut scores: Vec<(u32, u32, f64)> = (0..n_docs)
        .into_par_iter()
        .map(|di| {
            let t0 = doc_offsets[di];
            let t1 = doc_offsets[di + 1];
            let mut sum = 0.0f64;
            for qi in 0..m {
                let row = &table[qi * n_tok + t0..qi * n_tok + t1];
                let sum_q = q.row_sums[qi] as f64;
                let mut best = f64::NEG_INFINITY;
                match spec.carrier {
                    CarrierKind::Q0Fp16 => unreachable!("handled above"),
                    CarrierKind::Q1Rsq8Sym | CarrierKind::Q3Tq4LutI10 => {
                        for (k, &y) in row.iter().enumerate() {
                            let alpha = f64::from(f32::from_bits(meta1_bits[t0 + k]));
                            let s = (y as f64) * alpha * q_scale;
                            if s > best {
                                best = s;
                            }
                        }
                    }
                    CarrierKind::Q1Rsq8Asym => {
                        for (k, &y) in row.iter().enumerate() {
                            let alpha = f64::from(f32::from_bits(meta1_bits[t0 + k]));
                            let zp = f64::from(f32::from_bits(meta2_bits[t0 + k]));
                            let s = ((y as f64) * alpha + zp * sum_q) * q_scale;
                            if s > best {
                                best = s;
                            }
                        }
                    }
                    CarrierKind::Q2aRaBitQ5Packed
                    | CarrierKind::Q2aRaBitQ5Aligned
                    | CarrierKind::Q2bRaBitQ9Packed => {
                        for (k, &y) in row.iter().enumerate() {
                            let ft = f64::from(f32::from_bits(meta1_bits[t0 + k]));
                            let s = ft * (hm * (y as f64) + oc * sum_q) * q_scale;
                            if s > best {
                                best = s;
                            }
                        }
                    }
                }
                sum += best;
            }
            (new_doc_ids[di], orig_doc_ids[di], sum)
        })
        .collect();

    // Canonical ordering: score descending, tie-break by orig_doc_id ascending, then new_doc_id.
    scores.sort_unstable_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(scores)
}
