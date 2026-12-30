//! Ed25519-signed GEM v2 owner manifest binding ADS scheme/root, deterministic entries,
//! joint codebook root, and quantized rerank specification.

use anyhow::{Context, Result, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use gem_ads::AdsScheme;
use gem_core::Hash;
use gem_quantized_maxsim::QuantizedSpec;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const V2_PROTOCOL_VERSION: u16 = 4; // cluster headers, distinct tree domains, explicit metric profile

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V2Manifest {
    pub protocol_version: u16,
    pub full_corpus: bool,
    pub config_digest: Hash,
    /// Digest of the published index + complete corpus archive, if persisted.
    pub archive_digest: Option<Hash>,
    pub dimension: u16,
    pub n_orig: u32,
    pub n_reach: u32,
    pub n_excluded: u32,
    pub n_real_eps: u32,
    pub coarse_count: u32,
    pub fine_count: u32,
    pub ads_scheme: AdsScheme,
    pub ads_root: Hash,
    pub entries_digest: Hash,
    pub codebook_root: Hash,
    pub codebook_block_height: u32,
    pub rerank_spec: QuantizedSpec,
}

impl V2Manifest {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.protocol_version == V2_PROTOCOL_VERSION,
            "unsupported v2 protocol version {}",
            self.protocol_version
        );
        ensure!(
            usize::from(self.dimension) == self.rerank_spec.d,
            "manifest dimension {} != rerank_spec d {}",
            self.dimension,
            self.rerank_spec.d
        );
        ensure!(
            self.n_reach.checked_add(self.n_excluded) == Some(self.n_orig),
            "invalid reachability counts: {} + {} != {}",
            self.n_reach,
            self.n_excluded,
            self.n_orig
        );
        ensure!(
            self.coarse_count > 0 && self.fine_count > 0,
            "codebook counts must be positive"
        );
        ensure!(
            self.codebook_block_height > 0 && self.codebook_block_height.is_power_of_two(),
            "codebook_block_height must be power of two"
        );
        self.rerank_spec.validate()?;
        Ok(())
    }

    /// Both proof stages bind the same snapshot and the entire client's request.
    pub fn request_digest(&self, q: &gem_core::QueryV3) -> Result<Hash> {
        let mut h = Sha256::new();
        h.update(b"gem.v2.request.v4");
        h.update(self.signing_digest()?);
        h.update(bincode::serialize(q)?);
        Ok(h.finalize().into())
    }

    pub fn signing_digest(&self) -> Result<Hash> {
        let bytes = bincode::serialize(self).context("serialize V2Manifest")?;
        let mut h = Sha256::new();
        h.update(b"gem.v2.manifest.v4");
        h.update((bytes.len() as u32).to_le_bytes());
        h.update(&bytes);
        Ok(h.finalize().into())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V2SignedManifest {
    pub manifest: V2Manifest,
    pub owner_public_key: [u8; 32],
    pub signature: Vec<u8>,
}

impl V2SignedManifest {
    pub fn sign(manifest: V2Manifest, signing_key: &SigningKey) -> Result<Self> {
        manifest.validate()?;
        let digest = manifest.signing_digest()?;
        let sig = signing_key.sign(&digest);
        Ok(Self {
            manifest,
            owner_public_key: signing_key.verifying_key().to_bytes(),
            signature: sig.to_bytes().to_vec(),
        })
    }

    pub fn verify(&self, expected_owner_pk: &[u8; 32]) -> Result<()> {
        ensure!(
            &self.owner_public_key == expected_owner_pk,
            "manifest owner_public_key mismatch"
        );
        self.manifest.validate()?;
        let vk = VerifyingKey::from_bytes(&self.owner_public_key)
            .map_err(|e| anyhow::anyhow!("invalid Ed25519 public key: {e}"))?;
        let sig_arr: [u8; 64] = self
            .signature
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid Ed25519 signature length"))?;
        let sig = Signature::from_bytes(&sig_arr);
        let digest = self.manifest.signing_digest()?;
        vk.verify(&digest, &sig)
            .map_err(|_| anyhow::anyhow!("V2SignedManifest Ed25519 verification failed"))?;
        Ok(())
    }
}

/// Canonical SHA-256 digest of deterministic fixed per-cluster entries (`cluster_entries[0..nc]`).
pub fn hash_cluster_entries(entries: &[Option<u32>]) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.v2.entries.v1");
    h.update((entries.len() as u32).to_le_bytes());
    for entry in entries {
        match entry {
            Some(id) => {
                h.update([1u8]);
                h.update(id.to_le_bytes());
            }
            None => {
                h.update([0u8]);
                h.update(u32::MAX.to_le_bytes());
            }
        }
    }
    h.finalize().into()
}
