use super::*;
use anyhow::{Context, ensure};
use std::path::{Path, PathBuf};

pub(super) const CODEBOOK_HEIGHT: usize = 8;
pub(super) const CODEBOOK_STAGE: u8 = ProjectionStageV1::Codebook as u8;

pub(super) fn book_rows(source: &TrustedSchemeSnapshotV3) -> [usize; 2] {
    let m = source.signed.manifest.source();
    [m.coarse_count as usize, m.fine_count as usize]
}

fn material_file(dir: &Path, root: Hash) -> PathBuf {
    dir.join(format!("codebook-{}.bin", hex::encode(root)))
}

// The source snapshot fixes both row counts. Every token's row begins with all
// coarse scores, followed by all fine scores, regardless of block boundaries.
pub(super) fn split_book_scores(
    table: &[Similarity],
    [coarse, fine]: [usize; 2],
    tokens: usize,
) -> anyhow::Result<[Vec<Similarity>; 2]> {
    let width = coarse.checked_add(fine).context("codebook row count")?;
    ensure!(
        coarse > 0 && fine > 0 && tokens > 0 && width.checked_mul(tokens) == Some(table.len()),
        "joined score table shape"
    );
    let mut first = Vec::with_capacity(tokens * coarse);
    let mut second = Vec::with_capacity(tokens * fine);
    for row in table.chunks_exact(width) {
        first.extend_from_slice(&row[..coarse]);
        second.extend_from_slice(&row[coarse..]);
    }
    Ok([first, second])
}

pub(super) fn publish_joined_codebook(
    source: &PreparedSchemeSnapshotV3,
    out: &Path,
    key: [u8; 32],
) -> anyhow::Result<Hash> {
    let (raw, stages): (TrustedSchemeSnapshotV3, [EAuth; 3]) =
        e_decode(&std::fs::read(out.join("raw.bin"))?)?;
    ensure!(
        raw == source.trusted,
        "raw and joined codebook snapshots differ"
    );
    let sizes = book_rows(&raw);
    let dimension = usize::from(raw.signed.manifest.source().dimension);
    let parts = [&source.coarse_fixed, &source.fine_fixed];
    for (i, coords) in parts.iter().enumerate() {
        let auth = &stages[i];
        e_auth(auth, key)?;
        let m = &auth.manifest;
        ensure!(
            m.source == raw.expected_manifest_digest
                && m.stage as usize == i
                && m.dimension == dimension
                && m.representation == 0
                && m.h == 1
                && m.leaf_count == 1
                && sizes[i] > 0
                && sizes[i].checked_mul(dimension) == Some(coords.len())
                && e_leaf(&pop_material(0, sizes[i], coords.to_vec(), vec![]))? == m.root,
            "joined codebook input does not match signed Raw material"
        );
    }
    let coordinates = [parts[0].as_slice(), parts[1].as_slice()].concat();
    let width = CODEBOOK_HEIGHT * dimension;
    gem_matrix_proof::prepare_projection_generators_v1(width)?;
    let points = coordinates
        .par_chunks(width)
        .map(|chunk| {
            if chunk.len() == width {
                return numeric::commit_matrix(chunk);
            }
            let mut padded = chunk.to_vec();
            padded.resize(width, 0);
            numeric::commit_matrix(&padded)
        })
        .collect::<Result<Vec<_>>>()?;
    let material = pop_material(0, coordinates.len() / dimension, vec![], points);
    let root = e_leaf(&material)?;
    gem_cli::full_snapshot::atomic_bytes(&material_file(out, root), &e_encode(&material)?)?;
    Ok(root)
}

fn read_material(dir: &Path, root: Hash, sizes: [usize; 2]) -> anyhow::Result<EMaterial> {
    let n = sizes[0]
        .checked_add(sizes[1])
        .context("codebook row count")?;
    let material: EMaterial = e_decode(&std::fs::read(material_file(dir, root))?)?;
    ensure!(
        e_leaf(&material)? == root
            && material.id == 0
            && material.rows == n
            && material.points.len() == n.div_ceil(CODEBOOK_HEIGHT)
            && material.raw.is_empty()
            && material.fp16.is_empty()
            && material.fp32.is_empty(),
        "joined codebook material"
    );
    Ok(material)
}

pub(super) fn check_joined_material(
    dir: &Path,
    root: Hash,
    sizes: [usize; 2],
) -> anyhow::Result<()> {
    read_material(dir, root, sizes)?;
    Ok(())
}

pub(super) fn open_joined_codebook(
    dir: &Path,
    root: Hash,
    source: &PreparedSchemeSnapshotV3,
    request: &SchemeRequestV3,
) -> anyhow::Result<EServer> {
    let sizes = book_rows(&source.trusted);
    let dimension = usize::from(source.trusted.signed.manifest.source().dimension);
    let material = read_material(dir, root, sizes)?;
    let n = material.rows;
    ensure!(
        sizes[0].checked_mul(dimension) == Some(source.coarse_fixed.len())
            && sizes[1].checked_mul(dimension) == Some(source.fine_fixed.len()),
        "joined codebook material"
    );
    let (name, stage) = e_stage(CODEBOOK_STAGE)?;
    let work = FairWork {
        name,
        stage,
        request: request.clone(),
        documents: vec![[source.coarse_fixed.as_slice(), source.fine_fixed.as_slice()].concat()],
        matrices: vec![(0, n, vec![])],
        source: source.trusted.expected_manifest_digest,
        global_rows: n,
    };
    let points = decode_points(&material.points)?;
    let case = e_case(
        &work,
        CODEBOOK_HEIGHT,
        material.points.clone(),
        points,
        root,
    )?;
    let mut server = pop_empty_server(work);
    server.materials.insert(
        (CODEBOOK_HEIGHT, e_repr(BLOCK_POWER_METHOD)),
        vec![material],
    );
    server.cases.insert(CODEBOOK_HEIGHT, case);
    Ok(server)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_each_token_at_the_signed_boundary() {
        // The coarse/fine boundary crosses an eight-row commitment block.
        let scores: Vec<_> = (0..22).collect();
        let [a, b] = split_book_scores(&scores, [3, 8], 2).unwrap();
        assert_eq!(a, [0, 1, 2, 11, 12, 13]);
        assert_eq!(b, [3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 19, 20, 21]);
        assert!(split_book_scores(&scores[..21], [3, 8], 2).is_err());
        assert!(split_book_scores(&scores, [usize::MAX, 8], 2).is_err());
        let large = vec![0; 70_000];
        assert_eq!(
            split_book_scores(&large, [40_000, 30_000], 1).unwrap()[1].len(),
            30_000
        );
    }
}
