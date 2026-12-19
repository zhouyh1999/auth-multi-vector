//! Error types for `gem-ads`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AdsError {
    #[error("invalid graph or manifest: {0}")]
    InvalidInput(String),
    #[error("reachable-only violation: {0}")]
    ReachableOnlyViolation(String),
    #[error("invalid permutation or ordering: {0}")]
    InvalidOrder(String),
    #[error("malformed ADS proof or payload: {0}")]
    MalformedProof(String),
    #[error("cryptographic verification failed: {0}")]
    VerificationFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("core error: {0}")]
    Core(#[from] gem_core::GemError),
}

pub type AdsResult<T> = std::result::Result<T, AdsError>;

impl From<AdsError> for gem_core::GemError {
    fn from(err: AdsError) -> Self {
        match err {
            AdsError::Core(e) => e,
            AdsError::InvalidInput(_)
            | AdsError::ReachableOnlyViolation(_)
            | AdsError::InvalidOrder(_) => gem_core::GemError::InvalidManifest,
            AdsError::MalformedProof(_) | AdsError::VerificationFailed(_) => {
                gem_core::GemError::InvalidMerkleProof
            }
            AdsError::Io(_) => gem_core::GemError::InvalidManifest,
        }
    }
}
