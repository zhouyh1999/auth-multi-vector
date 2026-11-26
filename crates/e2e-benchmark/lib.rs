pub use gem_cli::full_snapshot as offline;
use serde::Deserialize;
#[derive(Deserialize)]
pub struct Envelope {
    pub version: u32,
    pub input_binding: gem_core::Hash,
    pub corpus: offline::PublishedConfig,
    pub prepared: gem_auth_scheme_multi::compact::PreparedSchemeSnapshotV3,
}

/// The owner, release checker and service all consume this same on-disk envelope.
pub fn load_bound_snapshot(
    root: &std::path::Path,
    cfg: &offline::PublishedConfig,
) -> anyhow::Result<Envelope> {
    let input = root.join("inputs");
    let envelope: Envelope = offline::load_offline(&input.join("offline.compact"))?;
    let trusted: gem_auth_scheme_multi::compact::TrustedSchemeSnapshotV3 =
        serde_json::from_slice(&std::fs::read(input.join("trusted.json"))?)?;
    anyhow::ensure!(
        envelope.version == 1
            && envelope.input_binding == gem_core::sha256_file(input.join("input-bindings.json"))?,
        "offline input binding"
    );
    anyhow::ensure!(
        envelope.prepared.trusted == trusted && envelope.corpus.dataset == cfg.dataset,
        "offline snapshot identity"
    );
    if offline::is_msmarco(&cfg.dataset) {
        anyhow::ensure!(&envelope.corpus == cfg, "offline corpus configuration");
    }
    Ok(envelope)
}

pub fn material_owner_key(
    work: &std::path::Path,
    trusted: &gem_auth_scheme_multi::compact::TrustedSchemeSnapshotV3,
) -> anyhow::Result<ed25519_dalek::SigningKey> {
    if gem_auth_scheme_original::compact::is_population_source(&trusted.signed.manifest) {
        let key = offline::owner_key(work)?;
        anyhow::ensure!(key.verifying_key().to_bytes() == trusted.owner_public_key);
        Ok(key)
    } else {
        Ok(ed25519_dalek::SigningKey::from_bytes(&[19; 32]))
    }
}

/// Wire query IDs are the positions in the common, original-ID-aligned query order.
pub fn corpus_queries(
    input: &std::path::Path,
    cfg: &offline::PublishedConfig,
    base: &gem_auth_v3::ManifestV3,
) -> anyhow::Result<Vec<gem_core::QueryV3>> {
    use anyhow::ensure;
    ensure!(cfg.dimension == base.dimension);
    if cfg.dataset != "msmarco1024" {
        return Ok(gem_search::import_queries(
            input.join("queries.npy"),
            base.dimension,
            base.query_tokens,
            base.params.clone(),
        )?);
    }
    let (header, bits) = gem_core::read_npy_f16_bits(input.join("queries.npy"))?;
    let (_, offsets) = gem_core::read_npy_i64(input.join("query-offsets.npy"))?;
    let rows: Vec<(u64, usize, u16)> =
        serde_json::from_reader(std::fs::File::open(input.join("query-rows.json"))?)?;
    let dim = usize::from(base.dimension);
    ensure!(
        rows.len() == cfg.queries
            && offsets.len() == rows.len() + 1
            && offsets[0] == 0
            && header.shape
                == [
                    u64::try_from(*offsets.last().unwrap())?,
                    u64::from(base.dimension)
                ]
            && rows
                .iter()
                .map(|r| r.1)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == rows.len()
    );
    rows.iter()
        .enumerate()
        .map(|(id, &(_, row, n))| {
            ensure!(
                row < rows.len()
                    && (1..=base.query_tokens).contains(&n)
                    && offsets[row + 1].checked_sub(offsets[row]) == Some(i64::from(n))
            );
            let begin = usize::try_from(offsets[row])?
                .checked_mul(dim)
                .ok_or_else(|| anyhow::anyhow!("query offset"))?;
            let end = begin
                .checked_add(usize::from(n) * dim)
                .ok_or_else(|| anyhow::anyhow!("query extent"))?;
            let chunk = bits
                .get(begin..end)
                .ok_or_else(|| anyhow::anyhow!("query extent"))?;
            let query = gem_core::QueryV3 {
                query_id: id as u64,
                dimension: base.dimension,
                token_count: n,
                coordinates: gem_auth_v3::decode_fp16_v3(chunk)?,
                params: base.params.clone(),
            };
            query.validate(base.dimension)?;
            Ok(query)
        })
        .collect()
}

/// The standalone executables share the same write boundary as the Python runner.
/// Resolve before creating any output. The workspace root is the launch directory.
pub fn workspace_output(path: &std::path::Path) -> anyhow::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let root = std::env::current_dir()?.canonicalize()?;
    anyhow::ensure!(
        root.join("config.toml").is_file()
            && root.join("crates/authentication/Cargo.toml").is_file(),
        "start in auth-gem"
    );
    let absolute = root.join(path);
    anyhow::ensure!(
        !absolute
            .components()
            .any(|c| c == std::path::Component::ParentDir)
            && ["artifacts", "results"]
                .iter()
                .any(|p| absolute.starts_with(root.join(p)) && absolute != root.join(p)),
        "invalid output {}",
        path.display()
    );
    for ancestor in absolute.ancestors().take_while(|p| *p != root) {
        if let Ok(meta) = std::fs::symlink_metadata(ancestor) {
            anyhow::ensure!(!meta.is_symlink(), "linked output");
        }
    }
    if absolute.exists() {
        for entry in walkdir::WalkDir::new(absolute) {
            let entry = entry?;
            anyhow::ensure!(
                !entry.file_type().is_symlink()
                    && (!entry.file_type().is_file() || entry.metadata()?.nlink() == 1),
                "linked file {}",
                entry.path().display()
            );
        }
    }
    Ok(())
}
