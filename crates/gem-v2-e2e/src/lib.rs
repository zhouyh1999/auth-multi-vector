#![forbid(unsafe_code)]

//! Unified End-to-End GEM v2 Authentication Protocol (`gem-v2-e2e`).
//!
//! The integrated protocol is selected by `V2BuildConfig::integrated`,
//! `V2QueryConfig::integrated` and `V2Client::verify_integrated`.
//! See `publication` for signed, query-independent disk snapshots.
//!
//! Also includes the legacy comparison paths:
//! - Ed25519-signed `V2SignedManifest` + `V2FirstVisitBundle`
//! - Dual-binding Joint Codebook (`JointBlockIpa` single IPA + `Raw`)
//! - Strict Reachable-Only `W09` + 8 unified Graph ADS schemes (`gem-ads`)
//! - Deterministic `gem_search::compact::replay_fixed_search_v3` client replay
//! - Quantized MaxSim (`Q0..Q3`, TQ4 online Nibble LUT, MARS Joint Single-IPA) + Cost-Aware
//!   Adaptive Block/Raw switching (`gem-quantized-maxsim`)

pub mod codebook;
pub mod manifest;
pub mod protocol;
pub mod publication;
pub mod sample;

pub use codebook::{
    CodebookAuthMode, CodebookBill, DEFAULT_CODEBOOK_BLOCK_HEIGHT, V2CodebookIndex, V2CodebookVo,
    verify_codebook_vo,
};
pub use manifest::{V2_PROTOCOL_VERSION, V2Manifest, V2SignedManifest, hash_cluster_entries};
pub use protocol::{
    SnapshotPin, V2BuildConfig, V2Client, V2FirstVisitBundle, V2OwnerIndex, V2QueryConfig, V2QueryReceipt,
    V2QueryVo, V2Server, V2ServerMetrics, V2TrustedClientState,
};
pub use sample::{SampleDataset, SampleExpected, load_sample_dataset};

#[cfg(test)]
mod tests;
