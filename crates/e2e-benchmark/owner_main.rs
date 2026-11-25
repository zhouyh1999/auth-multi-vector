use anyhow::{Context, Result, ensure};
use gem_auth_scheme_multi::compact as scheme;
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    ensure!(
        (args.len() == 3 || (args.len() == 4 && args[3] == "--shards-only"))
            && matches!(args[2].as_str(), "block" | "row"),
        "usage: population-owner CAMPAIGN block|row [--shards-only]"
    );
    let root = Path::new(&args[1]);
    gem_lotte_auth_pilot::workspace_output(root)?;
    let rows = args[2] == "row";
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(format!(".population-{}.lock", args[2])))?;
    lock.lock()?;
    let input = root.join("inputs");
    let cfg = gem_lotte_auth_pilot::offline::config(root)?;
    let dim = usize::from(cfg.dimension);
    let binding = if gem_lotte_auth_pilot::offline::is_msmarco(&cfg.dataset) {
        let manifest: serde_json::Value =
            serde_json::from_reader(fs::File::open(input.join("input-bindings.json"))?)?;
        for name in ["runner.json", "token-offsets.u64"] {
            ensure!(
                manifest[name]["sha256"] == hex::encode(gem_core::sha256_file(input.join(name))?),
                "input binding for {name}"
            );
        }
        Some(manifest)
    } else {
        None
    };
    let offsets = fs::read(input.join("token-offsets.u64"))?
        .chunks_exact(8)
        .map(|v| u64::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    ensure!(offsets.len() == cfg.documents + 1 && (1..=4096).contains(&cfg.dimension));
    ensure!(offsets.first() == Some(&0) && offsets.last() == Some(&cfg.tokens));
    rayon::ThreadPoolBuilder::new().build_global()?;
    let output = root.join("native-material");
    fs::create_dir_all(&output)?;
    let mut shards = vec![];
    let mut cursor = 0;
    let basis = scheme::PopulationBasis::new(if rows { 1 } else { 128 }, dim)?;
    for (i, entry) in cfg.shards.iter().enumerate() {
        ensure!(entry.doc_start == cursor && entry.doc_end <= cfg.documents);
        let shard = scheme::PopulationShard {
            doc_start: entry.doc_start,
            doc_end: entry.doc_end,
            token_start: entry.token_start,
            raw_offset: usize::try_from(entry.raw_offset)?,
        };
        let file = input.join(Path::new(&entry.raw_path).file_name().context("raw name")?);
        ensure!(file.is_file(), "missing shard {}", file.display());
        let start = Instant::now();
        let expected: Option<gem_core::Hash> = binding
            .as_ref()
            .map(|m| -> Result<_> {
                let name = entry.raw_path.to_str().context("raw filename")?;
                let mut hash = [0u8; 32];
                hex::decode_to_slice(
                    m[name]["sha256"].as_str().context("bound raw shard")?,
                    &mut hash,
                )?;
                Ok(hash)
            })
            .transpose()?;
        scheme::population_prepare_bound_shard(
            &output,
            &file,
            shard,
            &offsets,
            usize::from(cfg.max_doc_tokens),
            &basis,
            expected,
        )?;
        println!(
            "{} {}/{} documents={} seconds={:.2}",
            args[2],
            i + 1,
            cfg.shards.len(),
            entry.doc_end,
            start.elapsed().as_secs_f64()
        );
        cursor = entry.doc_end;
        shards.push(shard);
    }
    ensure!(cursor == cfg.documents);
    if args.len() == 4 {
        return Ok(());
    }
    let src: scheme::TrustedSchemeSnapshotV3 =
        serde_json::from_slice(&fs::read(input.join("trusted.json"))?)?;
    scheme::validate_trusted_scheme_snapshot_v3(&src)?;
    if binding.is_some() {
        let envelope: gem_lotte_auth_pilot::Envelope =
            gem_lotte_auth_pilot::offline::load_offline(&input.join("offline.compact"))?;
        ensure!(
            envelope.version == 1
                && envelope.prepared.trusted == src
                && envelope.input_binding
                    == gem_core::sha256_file(input.join("input-bindings.json"))?,
            "signed population source"
        );
    }
    let key = gem_lotte_auth_pilot::material_owner_key(root, &src)?;
    let base = src.signed.manifest.source();
    ensure!(
        cfg.documents == base.document_count as usize
            && cfg.tokens == base.token_count
            && cfg.dimension == base.dimension
            && cfg.max_doc_tokens == base.max_doc_tokens
    );
    if rows {
        scheme::population_sign_owner_with_key(
            &output,
            &shards,
            src.expected_manifest_digest,
            1,
            1,
            dim,
            &key,
        )?;
    } else {
        scheme::population_sign_owner_with_key(
            &output,
            &shards,
            src.expected_manifest_digest,
            1,
            0,
            dim,
            &key,
        )?;
        scheme::population_sign_owner_with_key(
            &output,
            &shards,
            src.expected_manifest_digest,
            128,
            1,
            dim,
            &key,
        )?;
    }
    println!("complete {}", args[2]);
    Ok(())
}
