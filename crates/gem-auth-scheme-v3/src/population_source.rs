//! A signed raw-index source for independently signed population layouts.
//! The legacy whole-matrix scheme has its own schema and verifier. These
//! manifests bind the original codebook digests; actual IPA roots are in each layout.
use super::*;
use gem_auth_v3::{PublicModeV3, SignedManifestV3};
use gem_core::{GemError, Result};

const FIXED_QUERY: u16 = 10;
const VARIABLE_QUERY: u16 = 11;

/// In schemas 10/11 the digest slots identify canonical source data. The four
/// signed layouts carry their own commitment and document-tree roots.
pub fn population_manifest(
    source: SignedManifestV3,
    entries: gem_core::Hash,
    variable: bool,
) -> SchemeManifestV3 {
    let m = &source.manifest;
    let mut result = SchemeManifestV3::new(
        source.clone(),
        m.document_root,
        m.raw_digest,
        m.max_doc_tokens,
        [m.coarse_digest, m.fine_digest],
        entries,
    );
    result.authentication_schema = if variable {
        VARIABLE_QUERY
    } else {
        FIXED_QUERY
    };
    result
}

pub fn is_population_source(m: &SchemeManifestV3) -> bool {
    matches!(m.authentication_schema, FIXED_QUERY | VARIABLE_QUERY)
}

pub fn validate_population_source(t: &TrustedSchemeSnapshotV3) -> Result<()> {
    let m = &t.signed.manifest;
    if !is_population_source(m) {
        return validate_trusted_scheme_snapshot_v3(t);
    }
    super::snapshot::validate_signatures(t)?;
    let mut expected = population_manifest(
        m.source.clone(),
        m.entries_digest,
        m.authentication_schema == VARIABLE_QUERY,
    );
    if !gem_matrix_proof::supported_spring_source_hash_v1(&m.spring_source_hash) {
        return Err(GemError::InvalidManifest);
    }
    expected
        .spring_source_hash
        .clone_from(&m.spring_source_hash);
    if m != &expected {
        return Err(GemError::InvalidManifest);
    }
    Ok(())
}

pub fn validate_population_request(
    t: &TrustedSchemeSnapshotV3,
    r: &SchemeRequestV3,
) -> Result<numeric::FixedQueryV3> {
    let m = &t.signed.manifest;
    if !is_population_source(m) {
        return validate_scheme_request_v3(t, r);
    }
    validate_population_source(t)?;
    let base = m.source();
    r.query.validate(base.dimension)?;
    let length = r.query.token_count;
    let valid_length = if m.authentication_schema == VARIABLE_QUERY {
        (1..=base.query_tokens).contains(&length)
    } else {
        length == base.query_tokens
    };
    if r.manifest_digest != t.expected_manifest_digest
        || r.query.params != base.params
        || r.backend != SchemeBackendV3::FixedRawFp16
        || r.public_mode != PublicModeV3::Cold
        || !valid_length
    {
        return Err(GemError::InvalidManifest);
    }
    numeric::FixedQueryV3::new(r.query.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};
    #[test]
    fn variable_query_bounds_are_owner_signed_and_fixed_releases_stay_fixed() {
        let (raw, mut query) = super::super::tests::raw_fixture(2);
        let key = SigningKey::from_bytes(&[42; 32]);
        let entries = scheme_entries_digest_v3(&raw.public.entries).unwrap();
        let source = |variable| {
            let manifest = population_manifest(raw.trusted.signed.clone(), entries, variable);
            let digest = scheme_manifest_digest_v3(&manifest).unwrap();
            TrustedSchemeSnapshotV3 {
                owner_public_key: key.verifying_key().to_bytes(),
                expected_manifest_digest: digest,
                signed: SignedSchemeManifestV3 {
                    manifest,
                    signature: key.sign(&digest).to_bytes().to_vec(),
                },
            }
        };
        let variable = source(true);
        let fixed = source(false);
        let request = |t: &TrustedSchemeSnapshotV3, q: &gem_core::QueryV3| SchemeRequestV3 {
            manifest_digest: t.expected_manifest_digest,
            query: q.clone(),
            backend: SchemeBackendV3::FixedRawFp16,
            public_mode: PublicModeV3::Cold,
        };
        assert!(validate_trusted_scheme_snapshot_v3(&variable).is_err());
        assert!(validate_population_request(&fixed, &request(&fixed, &query)).is_ok());
        query.token_count = 1;
        query.coordinates.truncate(usize::from(query.dimension));
        assert!(validate_population_request(&variable, &request(&variable, &query)).is_ok());
        assert!(validate_population_request(&fixed, &request(&fixed, &query)).is_err());
        query.token_count = 3;
        query
            .coordinates
            .resize(3 * usize::from(query.dimension), 0.);
        assert!(validate_population_request(&variable, &request(&variable, &query)).is_err());
    }
}
