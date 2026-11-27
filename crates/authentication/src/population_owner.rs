use super::*;

// Offline native material. Every root covers document IDs 0 through N-1.
pub(super) use std::io::{BufWriter as PopWriter, Write as PopWrite};
pub(super) use std::path::{Path as PopPath, PathBuf as PopPathBuf};
pub(super) use std::sync::Arc as PopArc;
pub(super) const POP_HEIGHT: usize = 128;
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PopulationShard {
    pub doc_start: usize,
    pub doc_end: usize,
    pub token_start: u64,
    pub raw_offset: usize,
}
pub(super) fn pop_shard_file(root: &PopPath, start: usize, name: &str) -> PopPathBuf {
    root.join(format!("{start:07}")).join(name)
}
pub(super) fn pop_material(id: u32, rows: usize, raw: Vec<i16>, points: Vec<Hash>) -> EMaterial {
    EMaterial {
        id,
        rows,
        raw,
        fp16: vec![],
        fp32: vec![],
        points,
    }
}
/// Offline commitment to public signed i16 coordinates on the exact IPA basis.
/// Row commitments repeatedly use a small basis. For document blocks, use just
/// two magnitude bytes per coordinate and leave padded zero positions implicit.
pub struct PopulationBasis {
    generators: PopArc<Vec<PopPoint>>,
    row_multiples: Option<Vec<Vec<PopPoint>>>,
    width: usize,
    height: usize,
    dimension: usize,
}
impl PopulationBasis {
    pub fn new(height: usize, dimension: usize) -> anyhow::Result<Self> {
        use curve25519_dalek::traits::Identity;
        let width = height
            .checked_mul(dimension)
            .ok_or_else(|| anyhow::anyhow!("block width"))?;
        anyhow::ensure!(width > 0 && dimension <= 4096);
        let generators = gem_matrix_proof::generators_v1(width)?;
        let row_multiples = (height == 1).then(|| {
            generators
                .par_iter()
                .map(|g| {
                    let mut table = Vec::with_capacity(385);
                    let mut point = PopPoint::identity();
                    for _ in 0..256 {
                        table.push(point);
                        point += g;
                    }
                    let step = point;
                    point = PopPoint::identity();
                    for _ in 0..129 {
                        table.push(point);
                        point += step;
                    }
                    table
                })
                .collect()
        });
        Ok(Self {
            generators,
            row_multiples,
            width,
            height,
            dimension,
        })
    }
    pub fn commit(&self, values: &[i16]) -> Hash {
        use curve25519_dalek::traits::Identity;
        assert!(values.len() <= self.width);
        let mut result = PopPoint::identity();
        if let Some(tables) = &self.row_multiples {
            for (&v, table) in values.iter().zip(tables) {
                let a = usize::from(v.unsigned_abs());
                let p = table[a & 255] + table[256 + (a >> 8)];
                if v < 0 {
                    result -= p;
                } else {
                    result += p;
                }
            }
        } else {
            let mut low = [PopPoint::identity(); 256];
            let mut high = [PopPoint::identity(); 129];
            for (&v, g) in values.iter().zip(self.generators.iter()) {
                let a = usize::from(v.unsigned_abs());
                if v < 0 {
                    low[a & 255] -= g;
                    high[a >> 8] -= g;
                } else if v > 0 {
                    low[a & 255] += g;
                    high[a >> 8] += g;
                }
            }
            let sum = |buckets: &[PopPoint]| {
                let mut running = PopPoint::identity();
                let mut weighted = PopPoint::identity();
                for p in buckets[1..].iter().rev() {
                    running += p;
                    weighted += running;
                }
                weighted
            };
            result = sum(&high);
            for _ in 0..8 {
                result = result + result;
            }
            result += sum(&low);
        }
        result.compress().to_bytes()
    }
}
#[cfg(test)]
mod basis_tests {
    use super::*;
    #[test]
    fn short_signed_coordinates_match_the_ipa_commitment() {
        for (h, d) in [(1, 128), (1, 1024), (128, 8)] {
            let basis = PopulationBasis::new(h, d).unwrap();
            for used in [1, h * d - 3, h * d] {
                let mut values: Vec<_> = (0..used)
                    .map(|i| [i16::MIN, -32767, -256, -1, 0, 1, 255, 256, 32767][i % 9])
                    .collect();
                let point = basis.commit(&values);
                values.resize(h * d, 0);
                assert_eq!(point, numeric::commit_matrix(&values).unwrap());
            }
        }
    }
}
pub(super) fn pop_atomic_write(path: &PopPath, bytes: &[u8]) -> anyhow::Result<()> {
    let tmp = path.with_extension("pending");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    std::fs::rename(tmp, path)?;
    Ok(())
}
/// Original LoTTE owner entry point.
pub fn population_prepare_shard(
    root: &PopPath,
    path: &PopPath,
    s: PopulationShard,
    offsets: &[u64],
    row_catalog: bool,
) -> anyhow::Result<()> {
    let basis = PopulationBasis::new(if row_catalog { 1 } else { POP_HEIGHT }, 128)?;
    population_prepare_bound_shard(root, path, s, offsets, 180, &basis, None)
}
fn checkpoint_binding(
    file_digest: Hash,
    shard: &PopulationShard,
    h: usize,
    dimension: usize,
    max_doc_tokens: usize,
    bounds: &[u64],
) -> anyhow::Result<Hash> {
    let domain = b"auth-gem.population.checkpoint.v1";
    if dimension == 128 && max_doc_tokens == 180 {
        Ok(gem_core::hash_serialized(
            domain,
            &(file_digest, shard, h, bounds),
        )?)
    } else {
        Ok(gem_core::hash_serialized(
            domain,
            &(file_digest, shard, h, dimension, max_doc_tokens, bounds),
        )?)
    }
}

/// Verify the source binding of each checkpoint and its document leaves against
/// the signed rerank trees, including the checkpoint outputs actually used by queries.
pub(super) fn check_population_shards(
    data: &PopPath,
    trusted: &TrustedSchemeSnapshotV3,
    stage_key: [u8; 32],
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use gem_cli::full_snapshot as offline;
    let cfg = offline::config(data)?;
    let input = data.join("inputs");
    let native = data.join("native-material");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(input.join("input-bindings.json"))?)?;
    for name in ["runner.json", "token-offsets.u64"] {
        ensure!(
            manifest[name]["sha256"] == hex::encode(gem_core::sha256_file(input.join(name))?),
            "input binding for {name}"
        );
    }
    let offsets = offline::u64s(&input.join("token-offsets.u64"))?;
    let count = trusted.signed.manifest.source().document_count;
    ensure!(
        cfg.documents == count as usize
            && offsets.len() == cfg.documents + 1
            && offsets.first() == Some(&0)
            && offsets.last() == Some(&cfg.tokens),
        "native offset coverage"
    );
    let mut cursor = 0;
    for entry in &cfg.shards {
        ensure!(
            entry.doc_start == cursor
                && entry.doc_end > cursor
                && entry.doc_end <= cfg.documents
                && offsets[cursor] == entry.token_start,
            "native shard coverage"
        );
        let shard = PopulationShard {
            doc_start: cursor,
            doc_end: entry.doc_end,
            token_start: entry.token_start,
            raw_offset: entry.raw_offset.try_into()?,
        };
        let name = entry.raw_path.to_str().context("raw shard name")?;
        let mut raw = [0; 32];
        hex::decode_to_slice(
            manifest[name]["sha256"]
                .as_str()
                .context("bound raw shard")?,
            &mut raw,
        )?;
        let bounds = &offsets[cursor..=entry.doc_end];
        ensure!(
            bounds.windows(2).all(|w| w[1]
                .checked_sub(w[0])
                .is_some_and(|n| (1..=u64::from(cfg.max_doc_tokens)).contains(&n))),
            "native document length"
        );
        for (h, marker) in [(1, "row.done"), (POP_HEIGHT, "block.done")] {
            let binding = checkpoint_binding(
                raw,
                &shard,
                h,
                cfg.dimension.into(),
                cfg.max_doc_tokens.into(),
                bounds,
            )?;
            let receipt: serde_json::Value =
                serde_json::from_slice(&std::fs::read(pop_shard_file(&native, cursor, marker))?)?;
            ensure!(
                receipt["input"] == hex::encode(binding),
                "native checkpoint input mismatch: {cursor}/{marker}"
            );
            let tokens = bounds.last().unwrap() - bounds[0];
            let blocks: u64 = bounds
                .windows(2)
                .map(|w| (w[1] - w[0]).div_ceil(h as u64))
                .sum();
            let leaf_bytes = 32 * (entry.doc_end - cursor) as u64;
            let mut outputs = vec![
                (
                    format!("points-{h}.bin"),
                    blocks.checked_mul(32).context("point file size")?,
                ),
                (format!("leaves-{h}.bin"), leaf_bytes),
            ];
            if h == POP_HEIGHT {
                outputs.push((
                    "fixed-i16.bin".into(),
                    tokens
                        .checked_mul(2 * u64::from(cfg.dimension))
                        .context("fixed file size")?,
                ));
                outputs.push(("leaves-raw.bin".into(), leaf_bytes));
            }
            let files = receipt["files"]
                .as_object()
                .context("native checkpoint outputs")?;
            ensure!(
                files.len() == outputs.len(),
                "native checkpoint output count: {cursor}/{marker}"
            );
            for (name, size) in outputs {
                let path = pop_shard_file(&native, cursor, &name);
                ensure!(
                    std::fs::metadata(&path)?.len() == size
                        && files.get(&name).and_then(|v| v.as_str())
                            == Some(hex::encode(gem_core::sha256_file(&path)?).as_str()),
                    "native checkpoint output mismatch: {cursor}/{name}"
                );
            }
        }
        cursor = entry.doc_end;
    }
    ensure!(cursor == cfg.documents, "incomplete native shards");
    for (h, repr, name) in [
        (1, 0, "leaves-raw.bin"),
        (1, 1, "leaves-1.bin"),
        (POP_HEIGHT, 1, "leaves-128.bin"),
    ] {
        let prefix = native.join(format!("global-h{h}-r{repr}"));
        let auth: EAuth = e_decode(&std::fs::read(prefix.with_extension("auth"))?)?;
        e_auth(&auth, stage_key)?;
        let m = &auth.manifest;
        ensure!(
            m.source == trusted.expected_manifest_digest
                && m.stage == 2
                && m.h == h
                && m.representation == repr
                && m.leaf_count == count,
            "native rerank manifest"
        );
        let tree: gem_auth_v3::DocumentTreeV3 =
            e_decode(&std::fs::read(prefix.with_extension("tree"))?)?;
        tree.validate_levels(count, m.root)?;
        for entry in &cfg.shards {
            let leaves = std::fs::read(pop_shard_file(&native, entry.doc_start, name))?;
            ensure!(
                leaves == tree.levels[0][entry.doc_start..entry.doc_end].as_flattened(),
                "native leaves differ from signed tree: {}/{name}",
                entry.doc_start
            );
        }
    }
    Ok(())
}

pub fn population_prepare_bound_shard(
    root: &PopPath,
    path: &PopPath,
    s: PopulationShard,
    offsets: &[u64],
    max_doc_tokens: usize,
    basis: &PopulationBasis,
    expected: Option<Hash>,
) -> anyhow::Result<()> {
    let dimension = basis.dimension;
    let h = basis.height;
    anyhow::ensure!(h == 1 || h == POP_HEIGHT);
    let row_catalog = h == 1;
    anyhow::ensure!(
        dimension > 0 && max_doc_tokens > 0 && s.doc_start < s.doc_end && s.doc_end < offsets.len()
    );
    let dir = root.join(format!("{:07}", s.doc_start));
    std::fs::create_dir_all(&dir)?;
    let marker = dir.join(if row_catalog {
        "row.done"
    } else {
        "block.done"
    });
    let file_digest = gem_core::sha256_file(path)?;
    anyhow::ensure!(
        expected.is_none_or(|hash| hash == file_digest),
        "source shard digest {}",
        path.display()
    );
    let binding = checkpoint_binding(
        file_digest,
        &s,
        h,
        dimension,
        max_doc_tokens,
        &offsets[s.doc_start..=s.doc_end],
    )?;
    let mut outputs = vec![format!("points-{h}.bin"), format!("leaves-{h}.bin")];
    if !row_catalog {
        outputs.extend(["fixed-i16.bin".to_owned(), "leaves-raw.bin".to_owned()]);
    }
    let receipt = || -> anyhow::Result<_> {
        let hashes = outputs
            .iter()
            .map(|f| Ok((f, hex::encode(gem_core::sha256_file(dir.join(f))?))))
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
        Ok(serde_json::json!({"input":hex::encode(binding),"files":hashes}))
    };
    if marker.is_file() {
        let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&marker)?)?;
        let current = receipt()?;
        if saved != current {
            // Pre-MS MARCO checkpoints always used 128 coordinates and omitted the length cap.
            let bounds = &offsets[s.doc_start..=s.doc_end];
            let legacy = gem_core::hash_serialized(
                b"auth-gem.population.checkpoint.v1",
                &(file_digest, s, h, bounds),
            )?;
            let mut old_format = current.clone();
            old_format["input"] = hex::encode(legacy).into();
            anyhow::ensure!(
                dimension == 128
                    && saved == old_format
                    && bounds[0] == s.token_start
                    && bounds.windows(2).all(|w| w[1]
                        .checked_sub(w[0])
                        .is_some_and(|n| (1..=max_doc_tokens as u64).contains(&n))),
                "completed material shard does not match input and output hashes"
            );
            pop_atomic_write(&marker, &serde_json::to_vec(&current)?)?;
        }
        return Ok(());
    }
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(offsets[s.doc_start] == s.token_start && s.doc_end > s.doc_start);
    let expected = (offsets[s.doc_end] - s.token_start) as usize * dimension * 2;
    anyhow::ensure!(
        bytes.len() == s.raw_offset + expected,
        "shard payload length"
    );
    anyhow::ensure!(basis.width == h * dimension);
    let coords = &bytes[s.raw_offset..];
    let mut points = PopWriter::new(std::fs::File::create(dir.join(format!("points-{h}.bin")))?);
    let mut leaves = PopWriter::new(std::fs::File::create(dir.join(format!("leaves-{h}.bin")))?);
    let mut raw = if row_catalog {
        None
    } else {
        Some((
            PopWriter::with_capacity(2 << 20, std::fs::File::create(dir.join("fixed-i16.bin"))?),
            PopWriter::new(std::fs::File::create(dir.join("leaves-raw.bin"))?),
        ))
    };
    for first in (s.doc_start..s.doc_end).step_by(1024) {
        let last = (first + 1024).min(s.doc_end);
        let results = (first..last)
            .into_par_iter()
            .map(|id| -> anyhow::Result<_> {
                let n = (offsets[id + 1] - offsets[id]) as usize;
                anyhow::ensure!(
                    (1..=max_doc_tokens).contains(&n),
                    "unexpected source document length"
                );
                let offset = (offsets[id] - s.token_start) as usize * dimension * 2;
                let source = &coords[offset..offset + n * dimension * 2];
                let bits = source
                    .chunks_exact(2)
                    .map(|v| u16::from_le_bytes([v[0], v[1]]))
                    .collect::<Vec<_>>();
                let fixed = fixed_fp16_v1(&bits)?;
                let material = pop_material(
                    id as u32,
                    n,
                    vec![],
                    fixed
                        .chunks(basis.width)
                        .map(|part| basis.commit(part))
                        .collect(),
                );
                let leaf = e_leaf(&material)?;
                let raw = if row_catalog {
                    None
                } else {
                    let mat = pop_material(id as u32, n, fixed, vec![]);
                    let raw_leaf = e_leaf(&mat)?;
                    let packed = mat
                        .raw
                        .into_iter()
                        .flat_map(i16::to_le_bytes)
                        .collect::<Vec<_>>();
                    Some((raw_leaf, packed))
                };
                Ok((leaf, material.points, raw))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        for (leaf, blocks, coords) in results {
            leaves.write_all(&leaf)?;
            points.write_all(blocks.as_flattened())?;
            if let (Some((writer, hashes)), Some((raw_leaf, pack))) = (&mut raw, coords) {
                writer.write_all(&pack)?;
                hashes.write_all(&raw_leaf)?;
            }
        }
    }
    points.flush()?;
    leaves.flush()?;
    points.get_ref().sync_all()?;
    leaves.get_ref().sync_all()?;
    if let Some((writer, hashes)) = &mut raw {
        writer.flush()?;
        hashes.flush()?;
        writer.get_ref().sync_all()?;
        hashes.get_ref().sync_all()?;
    }
    pop_atomic_write(&marker, &serde_json::to_vec(&receipt()?)?)
}
pub(super) fn pop_read_points(path: &PopPath) -> anyhow::Result<Vec<Hash>> {
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(bytes.len() % 32 == 0);
    Ok(bytes
        .chunks_exact(32)
        .map(|c| c.try_into().unwrap())
        .collect())
}
pub fn population_sign_owner(
    root: &PopPath,
    shards: &[PopulationShard],
    source: Hash,
    h: usize,
    repr: u8,
) -> anyhow::Result<()> {
    population_sign_owner_with_key(
        root,
        shards,
        source,
        h,
        repr,
        128,
        &SigningKey::from_bytes(&[19; 32]),
    )
}
pub fn population_sign_owner_with_key(
    root: &PopPath,
    shards: &[PopulationShard],
    source: Hash,
    h: usize,
    repr: u8,
    dimension: usize,
    key: &SigningKey,
) -> anyhow::Result<()> {
    let name = if repr == 0 {
        "leaves-raw.bin".to_string()
    } else {
        format!("leaves-{h}.bin")
    };
    let mut leaves = vec![];
    for s in shards {
        anyhow::ensure!(leaves.len() == s.doc_start);
        leaves.extend(pop_read_points(&pop_shard_file(root, s.doc_start, &name))?);
        anyhow::ensure!(leaves.len() == s.doc_end);
    }
    let tree = gem_auth_v3::DocumentTreeV3::build(&leaves)?;
    let manifest = EManifest {
        version: E_VERSION,
        source,
        profile: numeric::PROFILE_ID.into(),
        generator: gem_matrix_proof::GENERATOR_ID_V1.into(),
        stage: 2,
        h,
        dimension,
        leaf_count: tree.document_count,
        root: tree.root()?,
        representation: repr,
    };
    let auth = EAuth {
        signature: key.sign(&e_encode(&manifest)?).to_bytes().to_vec(),
        manifest,
    };
    let summary = serde_json::json!({"documents":tree.document_count,"height":h,"representation":repr,
        "root":hex::encode(auth.manifest.root),"source":hex::encode(source)});
    let prefix = root.join(format!("global-h{h}-r{repr}"));
    pop_atomic_write(&prefix.with_extension("auth"), &e_encode(&auth)?)?;
    pop_atomic_write(&prefix.with_extension("tree"), &e_encode(&tree)?)?;
    pop_atomic_write(
        &prefix.with_extension("json"),
        &serde_json::to_vec(&summary)?,
    )?;
    Ok(())
}
