//! Dual-binding Joint Codebook authentication (`JointBlockIpa` single Spring IPA over
//! `[C_coarse; C_fine]` at `h_cb = 8`, plus `Raw` fallback) over the exact GEM compact `i16` contract.

use std::time::Instant;

use anyhow::{Result, ensure};
use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use gem_core::{CompactQueryV3, Hash, compact_coordinates_v1};
use gem_matrix_proof::{
    ProjectionArgumentV1, ProjectionContextV1, ProjectionStageV1, canonical_point_v1,
    commit_scalars_v1, prepare_projection_generators_v1, prove_projection_with_profile_v1,
    scalar_i64_v1, verify_aggregated_freivalds_v1, verify_projection_with_profile_v1,
};
use gem_quantized_maxsim::{
    DocWitness, TableCodec,
    block_proto::{
        BlockRef, TableBlock, aggregate_commitments_fast, derive_power_weights,
        fold_doc_witnesses_power, fold_table_power,
    },
    decode_score_table, encode_score_table, token_parents,
};
use gem_search::compact::{FixedMetricTablesV3, fixed_similarity_table_v3};
use rand::rngs::OsRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::manifest::V2Manifest;

pub const DEFAULT_CODEBOOK_BLOCK_HEIGHT: usize = 8;
const CODEBOOK_PROFILE: &str = "gem.v2.joint-codebook.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodebookAuthMode {
    /// Single Spring IPA jointly authenticating coarse + fine similarity tables (`h_cb = 8`).
    JointBlockIpa,
    /// Transmit raw fixed-point `i16` coarse & fine centroids (client computes dots locally).
    Raw,
}

impl Default for CodebookAuthMode {
    fn default() -> Self {
        Self::JointBlockIpa
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CodebookBill {
    pub mode: String,
    pub table_bytes: usize,
    pub commitments_inline_bytes: usize,
    pub ipa_bytes: usize,
    pub raw_centroids_bytes: usize,
    /// Byte subtotal for the table, proof, and supplied binding material.
    pub material_bytes: usize,
    /// Serialized V2CodebookVo, including framing and variant tag.
    pub total_wire_bytes: usize,
    pub prove_ns: u64,
    pub verify_ns: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum V2CodebookVo {
    JointBlockIpa {
        codec: TableCodec,
        encoded_table: Vec<u8>,
        projection: ProjectionArgumentV1,
        /// Included on cold first-visit; omitted (`None`) when client holds cached commitments.
        inline_commitments: Option<Vec<[u8; 32]>>,
        raw_codebook_hash: Hash,
    },
    Raw {
        coarse_i16: Vec<i16>,
        fine_i16: Vec<i16>,
        commits_hash: Hash,
    },
}

pub struct V2CodebookIndex {
    pub coarse_count: usize,
    pub fine_count: usize,
    pub d: usize,
    pub h_cb: usize,
    pub coarse_i16: Vec<i16>,
    pub fine_i16: Vec<i16>,
    pub joined_witness: DocWitness,
    pub commitments: Vec<[u8; 32]>,
    pub points: Vec<RistrettoPoint>,
    pub raw_hash: Hash,
    pub commits_hash: Hash,
    pub root: Hash,
}

fn hash_raw_codebook(nc: usize, nf: usize, d: usize, coarse: &[i16], fine: &[i16]) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.v2.cb.raw.v1");
    h.update((nc as u32).to_le_bytes());
    h.update((nf as u32).to_le_bytes());
    h.update((d as u32).to_le_bytes());
    for &x in coarse {
        h.update(x.to_le_bytes());
    }
    for &x in fine {
        h.update(x.to_le_bytes());
    }
    h.finalize().into()
}

pub fn hash_codebook_commitments(
    nc: usize,
    nf: usize,
    d: usize,
    h_cb: usize,
    commits: &[[u8; 32]],
) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.v2.cb.commits.v1");
    h.update((nc as u32).to_le_bytes());
    h.update((nf as u32).to_le_bytes());
    h.update((d as u32).to_le_bytes());
    h.update((h_cb as u32).to_le_bytes());
    h.update((commits.len() as u32).to_le_bytes());
    for c in commits {
        h.update(c);
    }
    h.finalize().into()
}

pub fn compute_codebook_root(
    nc: usize,
    nf: usize,
    d: usize,
    h_cb: usize,
    raw_hash: Hash,
    commits_hash: Hash,
) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.v2.cb.root.v4");
    // Fixed codeword order in Eq. (9), including blocks straddling the boundary.
    h.update(b"coarse-then-fine");
    h.update((nc as u32).to_le_bytes());
    h.update((nf as u32).to_le_bytes());
    h.update((d as u32).to_le_bytes());
    h.update((h_cb as u32).to_le_bytes());
    h.update(raw_hash);
    h.update(commits_hash);
    h.finalize().into()
}

fn codebook_statement_binding(
    request: Hash,
    codebook_root: Hash,
    q: &CompactQueryV3,
    nc: usize,
    nf: usize,
    h_cb: usize,
    joined_table: &[i32],
) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.v2.cb.stmt.v4");
    h.update(request);
    h.update(codebook_root);
    h.update((nc as u32).to_le_bytes());
    h.update((nf as u32).to_le_bytes());
    h.update((h_cb as u32).to_le_bytes());
    h.update((q.source.token_count as u32).to_le_bytes());
    h.update((q.source.dimension as u32).to_le_bytes());
    for &c in &q.coordinates {
        h.update(c.to_le_bytes());
    }
    for &y in joined_table {
        h.update(y.to_le_bytes());
    }
    h.finalize().into()
}

fn split_joined_scores(
    joined: &[i32],
    nc: usize,
    nf: usize,
    m: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let width = nc + nf;
    ensure!(joined.len() == m * width, "joined codebook table shape mismatch");
    let mut coarse = Vec::with_capacity(m * nc);
    let mut fine = Vec::with_capacity(m * nf);
    for row in joined.chunks_exact(width) {
        coarse.extend_from_slice(&row[..nc]);
        fine.extend_from_slice(&row[nc..]);
    }
    Ok((coarse, fine))
}

impl V2CodebookIndex {
    pub fn build(
        coarse_f32: &[f32],
        fine_f32: &[f32],
        d: usize,
        h_cb: usize,
    ) -> Result<Self> {
        ensure!(
            d > 0
                && coarse_f32.len().is_multiple_of(d)
                && fine_f32.len().is_multiple_of(d)
                && !coarse_f32.is_empty()
                && !fine_f32.is_empty(),
            "invalid coarse/fine centroid dimensions"
        );
        ensure!(
            h_cb > 0 && h_cb.is_power_of_two() && (h_cb * d).is_power_of_two(),
            "h_cb * d must be power of two"
        );
        let coarse_i16 = compact_coordinates_v1(coarse_f32)?;
        let fine_i16 = compact_coordinates_v1(fine_f32)?;

        Self::build_from_i16(coarse_i16, fine_i16, d, h_cb)
    }

    pub fn build_from_i16(
        coarse_i16: Vec<i16>,
        fine_i16: Vec<i16>,
        d: usize,
        h_cb: usize,
    ) -> Result<Self> {
        let nc = coarse_i16.len() / d;
        let nf = fine_i16.len() / d;
        let total_rows = nc + nf;
        let mut joined = Vec::with_capacity(total_rows * d);
        joined.extend_from_slice(&coarse_i16);
        joined.extend_from_slice(&fine_i16);

        let block_elems = h_cb * d;
        prepare_projection_generators_v1(block_elems)?;
        let n_blocks = total_rows.div_ceil(h_cb);
        let commitments: Vec<[u8; 32]> = (0..n_blocks)
            .into_par_iter()
            .map(|b| -> Result<[u8; 32]> {
                let row0 = b * h_cb;
                let len = h_cb.min(total_rows - row0);
                let mut scalars = vec![Scalar::ZERO; block_elems];
                let src = &joined[row0 * d..(row0 + len) * d];
                for (dst, &v) in scalars.iter_mut().zip(src) {
                    *dst = scalar_i64_v1(i64::from(v));
                }
                Ok(commit_scalars_v1(&scalars)?)
            })
            .collect::<Result<Vec<_>>>()?;

        let points: Vec<RistrettoPoint> = commitments
            .par_iter()
            .map(|&c| Ok(canonical_point_v1(c)?))
            .collect::<Result<Vec<_>>>()?;

        let raw_hash = hash_raw_codebook(nc, nf, d, &coarse_i16, &fine_i16);
        let commits_hash = hash_codebook_commitments(nc, nf, d, h_cb, &commitments);
        let root = compute_codebook_root(nc, nf, d, h_cb, raw_hash, commits_hash);

        Ok(Self {
            coarse_count: nc,
            fine_count: nf,
            d,
            h_cb,
            coarse_i16,
            fine_i16,
            joined_witness: DocWitness::I16(joined),
            commitments,
            points,
            raw_hash,
            commits_hash,
            root,
        })
    }

    pub fn prove(
        &self,
        manifest: &V2Manifest,
        q: &CompactQueryV3,
        entries: &[Option<u32>],
        mode: CodebookAuthMode,
        inline_commitments: bool,
        codec: TableCodec,
    ) -> Result<(V2CodebookVo, FixedMetricTablesV3, CodebookBill)> {
        let t0 = Instant::now();
        let m = usize::from(q.source.token_count);
        let coarse_scores = fixed_similarity_table_v3(q, &self.coarse_i16)?;
        let fine_scores = fixed_similarity_table_v3(q, &self.fine_i16)?;
        let tables = FixedMetricTablesV3::from_complete_tables(
            &coarse_scores,
            fine_scores.clone(),
            self.fine_count,
            q,
            entries,
        )?;

        match mode {
            CodebookAuthMode::Raw => {
                let raw_bytes = (self.coarse_i16.len() + self.fine_i16.len()) * 2;
                let vo = V2CodebookVo::Raw {
                    coarse_i16: self.coarse_i16.clone(),
                    fine_i16: self.fine_i16.clone(),
                    commits_hash: self.commits_hash,
                };
                let bill = CodebookBill {
                    mode: "Raw".into(),
                    raw_centroids_bytes: raw_bytes,
                    material_bytes: raw_bytes + 32,
                    total_wire_bytes: bincode::serialized_size(&vo)? as usize,
                    prove_ns: t0.elapsed().as_nanos() as u64,
                    ..CodebookBill::default()
                };
                Ok((vo, tables, bill))
            }
            CodebookAuthMode::JointBlockIpa => {
                let total_rows = self.coarse_count + self.fine_count;
                let mut joined_table = Vec::with_capacity(m * total_rows);
                for qi in 0..m {
                    joined_table.extend_from_slice(
                        &coarse_scores[qi * self.coarse_count..(qi + 1) * self.coarse_count],
                    );
                    joined_table.extend_from_slice(
                        &fine_scores[qi * self.fine_count..(qi + 1) * self.fine_count],
                    );
                }

                let n_blocks = total_rows.div_ceil(self.h_cb);
                let mut blocks = Vec::with_capacity(n_blocks);
                for b in 0..n_blocks {
                    let row0 = b * self.h_cb;
                    let len = self.h_cb.min(total_rows - row0);
                    blocks.push(BlockRef {
                        witness: &self.joined_witness,
                        doc_tok_offset: row0,
                        len,
                        global_tok_offset: row0,
                    });
                }

                let binding = codebook_statement_binding(
                    manifest.request_digest(&q.source)?,
                    self.root,
                    q,
                    self.coarse_count,
                    self.fine_count,
                    self.h_cb,
                    &joined_table,
                );
                let weights = derive_power_weights(CODEBOOK_PROFILE, binding, n_blocks)?;
                let agg_commit = aggregate_commitments_fast(&self.points, &weights)?;
                let agg_witness = fold_doc_witnesses_power(&blocks, self.h_cb, self.d, &weights);

                prepare_projection_generators_v1(self.h_cb * self.d)?;
                let ctx = ProjectionContextV1 {
                    binding,
                    stage: ProjectionStageV1::Codebook,
                    rows: self.h_cb,
                    columns: self.d,
                    commitment: agg_commit,
                };
                let (proj, _) =
                    prove_projection_with_profile_v1(CODEBOOK_PROFILE, &ctx, &agg_witness, &mut OsRng)?;

                let q_i32: Vec<i32> = q.coordinates.iter().map(|&x| i32::from(x)).collect();
                let parents = token_parents(&q_i32, m, self.d);
                let encoded_table = encode_score_table(&joined_table, m, &parents, codec)?;

                let table_bytes = encoded_table.len();
                let ipa_bytes = proj.projection.len() * 32 + proj.argument.len();
                let commits_bytes = if inline_commitments {
                    self.commitments.len() * 32
                } else {
                    0
                };
                let vo = V2CodebookVo::JointBlockIpa {
                    codec,
                    encoded_table,
                    projection: proj,
                    inline_commitments: if inline_commitments {
                        Some(self.commitments.clone())
                    } else {
                        None
                    },
                    raw_codebook_hash: self.raw_hash,
                };
                let bill = CodebookBill {
                    mode: "JointBlockIpa".into(),
                    table_bytes,
                    commitments_inline_bytes: commits_bytes,
                    ipa_bytes,
                    raw_centroids_bytes: 0,
                    material_bytes: table_bytes + commits_bytes + ipa_bytes + 32,
                    total_wire_bytes: bincode::serialized_size(&vo)? as usize,
                    prove_ns: t0.elapsed().as_nanos() as u64,
                    verify_ns: 0,
                };
                Ok((vo, tables, bill))
            }
        }
    }
}

/// Verify a `V2CodebookVo` against the Ed25519-authenticated `V2Manifest` and return verified
/// `FixedMetricTablesV3` (yielding deterministically authenticated `selected_clusters` & QCH scores).
pub fn verify_codebook_vo(
    manifest: &V2Manifest,
    q: &CompactQueryV3,
    entries: &[Option<u32>],
    vo: &V2CodebookVo,
    cached_commitments: Option<&[[u8; 32]]>,
) -> Result<(FixedMetricTablesV3, CodebookBill)> {
    let t0 = Instant::now();
    let d = usize::from(manifest.dimension);
    let nc = manifest.coarse_count as usize;
    let nf = manifest.fine_count as usize;
    let h_cb = manifest.codebook_block_height as usize;
    let m = usize::from(q.source.token_count);

    match vo {
        V2CodebookVo::Raw {
            coarse_i16,
            fine_i16,
            commits_hash,
        } => {
            ensure!(
                coarse_i16.len() == nc * d && fine_i16.len() == nf * d,
                "raw codebook centroid shape mismatch"
            );
            let rh = hash_raw_codebook(nc, nf, d, coarse_i16, fine_i16);
            let got_root = compute_codebook_root(nc, nf, d, h_cb, rh, *commits_hash);
            ensure!(
                got_root == manifest.codebook_root,
                "Raw codebook root mismatch"
            );
            let coarse_scores = fixed_similarity_table_v3(q, coarse_i16)?;
            let fine_scores = fixed_similarity_table_v3(q, fine_i16)?;
            let tables = FixedMetricTablesV3::from_complete_tables(
                &coarse_scores,
                fine_scores,
                nf,
                q,
                entries,
            )?;
            let raw_bytes = (coarse_i16.len() + fine_i16.len()) * 2;
            let bill = CodebookBill {
                mode: "Raw".into(),
                raw_centroids_bytes: raw_bytes,
                material_bytes: raw_bytes + 32,
                total_wire_bytes: bincode::serialized_size(&vo)? as usize,
                verify_ns: t0.elapsed().as_nanos() as u64,
                ..CodebookBill::default()
            };
            Ok((tables, bill))
        }
        V2CodebookVo::JointBlockIpa {
            codec,
            encoded_table,
            projection,
            inline_commitments,
            raw_codebook_hash,
        } => {
            let commits: &[[u8; 32]] = match (inline_commitments.as_deref(), cached_commitments) {
                (Some(c), _) => c,
                (None, Some(c)) => c,
                (None, None) => anyhow::bail!(
                    "JointBlockIpa missing codebook commitments (neither inline nor cached)"
                ),
            };
            let total_rows = nc + nf;
            let n_blocks = total_rows.div_ceil(h_cb);
            ensure!(
                commits.len() == n_blocks,
                "codebook commitment count {} != expected {}",
                commits.len(),
                n_blocks
            );

            let ch = hash_codebook_commitments(nc, nf, d, h_cb, commits);
            let got_root = compute_codebook_root(nc, nf, d, h_cb, *raw_codebook_hash, ch);
            ensure!(
                got_root == manifest.codebook_root,
                "JointBlockIpa codebook root mismatch"
            );

            let q_i32: Vec<i32> = q.coordinates.iter().map(|&x| i32::from(x)).collect();
            let parents = token_parents(&q_i32, m, d);
            let joined_table = decode_score_table(encoded_table, m, total_rows, &parents, *codec)?;

            let mut table_blocks = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let row0 = b * h_cb;
                let len = h_cb.min(total_rows - row0);
                table_blocks.push(TableBlock {
                    len,
                    global_tok_offset: row0,
                });
            }

            prepare_projection_generators_v1(h_cb * d)?;
            let points: Vec<RistrettoPoint> = commits
                .par_iter()
                .map(|&c| Ok(canonical_point_v1(c)?))
                .collect::<Result<Vec<_>>>()?;

            let binding = codebook_statement_binding(
                manifest.request_digest(&q.source)?,
                manifest.codebook_root,
                q,
                nc,
                nf,
                h_cb,
                &joined_table,
            );
            let weights = derive_power_weights(CODEBOOK_PROFILE, binding, n_blocks)?;
            let agg_commit = aggregate_commitments_fast(&points, &weights)?;
            let agg_table =
                fold_table_power(&joined_table, m, total_rows, &table_blocks, h_cb, &weights);

            let ctx = ProjectionContextV1 {
                binding,
                stage: ProjectionStageV1::Codebook,
                rows: h_cb,
                columns: d,
                commitment: agg_commit,
            };
            let (vp, _) = verify_projection_with_profile_v1(CODEBOOK_PROFILE, &ctx, projection)?;
            verify_aggregated_freivalds_v1(&q.coordinates, &agg_table, d, &vp)?;

            let (coarse_scores, fine_scores) = split_joined_scores(&joined_table, nc, nf, m)?;
            let tables = FixedMetricTablesV3::from_complete_tables(
                &coarse_scores,
                fine_scores,
                nf,
                q,
                entries,
            )?;

            let table_bytes = encoded_table.len();
            let ipa_bytes = projection.projection.len() * 32 + projection.argument.len();
            let commits_bytes = inline_commitments.as_ref().map_or(0, |c| c.len() * 32);
            let bill = CodebookBill {
                mode: "JointBlockIpa".into(),
                table_bytes,
                commitments_inline_bytes: commits_bytes,
                ipa_bytes,
                raw_centroids_bytes: 0,
                material_bytes: table_bytes + commits_bytes + ipa_bytes + 32,
                total_wire_bytes: bincode::serialized_size(&vo)? as usize,
                prove_ns: 0,
                verify_ns: t0.elapsed().as_nanos() as u64,
            };
            Ok((tables, bill))
        }
    }
}
