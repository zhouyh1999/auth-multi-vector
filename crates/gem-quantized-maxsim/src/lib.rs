//! Quantized Multi-Vector MaxSim Authentication (`gem-quantized-maxsim`) for GEM v2.
//!
//! Provides:
//! - Deterministic orthogonal 3-round FWHT rotator (`FwhtRotator`)
//! - Quantized carriers: `Q0Fp16`, `Q1Rsq8Sym`, `Q1Rsq8Asym`, `Q2aRaBitQ5Packed`,
//!   `Q2aRaBitQ5Aligned`, `Q2bRaBitQ9Packed`, `Q3Tq4LutI10` (`S_c=185` Lloyd-Max with zero-expansion
//!   online Nibble LUT folding), plus MARS §6.3 progressive 5->9-bit `Joint Single-IPA`
//! - Precision-matched query quantization (`q_i16`, `q_i10`, `q_i8`)
//! - Dual-binding ADS rerank leaf commitments `r_u` enabling zero-rebuild per-query Adaptive
//!   Block vs Raw switching
//! - Runtime-dispatched x86-64 AVX2 + bit-exact portable `i64` scalar SIMD matvec kernels
//! - Pure-Rust lossless score-table codecs (`RawI32`, `PackedI16OrI32`, `ZigzagVarint`, `PredictedVarint`)
//! - 4-coefficient closed-form Cost-Aware Adaptive Verification selector

pub mod adaptive;
pub mod block_proto;
pub mod carrier;
pub mod codec;
pub mod error;
pub mod fwht;
pub mod simd;

pub use adaptive::{
    AdaptiveDecision, RerankExecMode, RerankPolicy, prove_rerank, select_rerank_mode,
    verify_rerank_vo,
};
pub use block_proto::{
    BlockDocOpening, BlockRerankVo, MarsJointRerankVo, MarsRefinedOpening, RawDocOpening,
    RawRerankVo, RerankBill, RerankOutcome, RerankVo, prove_block_rerank, prove_mars_joint_rerank,
    prove_raw_rerank, verify_block_rerank, verify_mars_joint_rerank, verify_raw_rerank,
};
pub use carrier::{
    CarrierKind, DocWitness, QuantizedCorpus, QuantizedDoc, QuantizedQuery, QuantizedSpec,
    QueryPrecision, compute_dual_rerank_digest, quantize_query, recommended_block_height,
    tq4_i10_lut, tq4_lut_digest,
};
pub use codec::{TableCodec, decode_score_table, encode_score_table, token_parents};
pub use error::{QuantError, QuantResult};
pub use fwht::FwhtRotator;
pub use simd::verify_avx2_vs_scalar_exact;

#[cfg(test)]
mod tests;
