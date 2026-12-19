//! Error types for `gem-quantized-maxsim`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantError {
    #[error("invalid quantization spec or dimensions: {0}")]
    InvalidSpec(String),
    #[error("invalid metadata (non-finite or negative scale): {0}")]
    InvalidMetadata(String),
    #[error("malformed rerank VO or score codec error: {0}")]
    MalformedVo(String),
    #[error("cryptographic rerank verification failed: {0}")]
    VerificationFailed(String),
    #[error("core error: {0}")]
    Core(#[from] gem_core::GemError),
}

pub type QuantResult<T> = std::result::Result<T, QuantError>;

impl From<QuantError> for gem_core::GemError {
    fn from(err: QuantError) -> Self {
        match err {
            QuantError::Core(e) => e,
            QuantError::InvalidSpec(_) => gem_core::GemError::InvalidManifest,
            QuantError::InvalidMetadata(_) => gem_core::GemError::InvalidScale,
            QuantError::MalformedVo(s) | QuantError::VerificationFailed(s) => {
                gem_core::GemError::InvalidMatrixProof(s)
            }
        }
    }
}
