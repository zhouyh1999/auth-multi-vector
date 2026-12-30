//! Block power-aggregation protocol (`BLOCK_POWER_METHOD` + Spring Non-ZK Projection +
//! Ristretto IPA), zero-expansion online Nibble LUT folding for TQ4, Raw verification,
//! and MARS §6.3 progressive 5->9-bit Joint Single-IPA.

use std::collections::BTreeMap;
use std::time::Instant;

use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::VartimeMultiscalarMul;
use gem_core::Hash;
use gem_matrix_proof::{
    ProjectionArgumentV1, ProjectionContextV1, ProjectionStageV1, canonical_point_v1,
    challenge_scalar_v1, prepare_projection_generators_v1, prove_projection_with_profile_v1,
    verify_aggregated_freivalds_v1, verify_projection_with_profile_v1,
};
use merlin::Transcript;
use rand::rngs::OsRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::carrier::{
    DocWitness, NIL_HASH, QuantizedCorpus, QuantizedDoc, QuantizedQuery, QuantizedSpec,
    compute_dual_rerank_digest, compute_maxsim_from_table, hash_block_commitments,
    hash_block_side, hash_low_side, hash_raw_payload, hash_u32_meta, validate_token_metadata,
};
use crate::codec::{TableCodec, decode_score_table, encode_score_table, token_parents};
use crate::error::{QuantError, QuantResult};
use crate::fwht::hash_domain;
use crate::simd::{
    compute_low_plane_table_simd, compute_table_for_docs_simd, raw_client_maxsim_simd,
};

#[derive(Clone, Copy, Debug)]
pub struct BlockRef<'a> {
    pub witness: &'a DocWitness,
    pub doc_tok_offset: usize, // token offset inside `witness`
    pub len: usize,            // real rows in this block (1..=h)
    pub global_tok_offset: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TableBlock {
    pub len: usize,
    pub global_tok_offset: usize,
}

/// Verified rerank output + dual-binding `r_u` map (`new_doc_id -> r_u`) to authenticate against `gem-ads`.
#[derive(Clone, Debug)]
pub struct RerankOutcome {
    /// Full ranked candidates `(new_doc_id, orig_doc_id, score)` sorted descending by score.
    pub ranked: Vec<(u32, u32, f64)>,
    /// Top-`k` results `(new_doc_id, orig_doc_id, score)`.
    pub top_k: Vec<(u32, u32, f64)>,
    /// Verified dual-binding `r_u` commitments keyed by `new_doc_id` (passed to `gem_ads::verify_ads_proof`).
    pub rerank_digests: BTreeMap<u32, Hash>,
    pub bill: RerankBill,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RerankBill {
    pub mode_name: String,
    pub n_docs: usize,
    pub total_tokens: usize,
    pub n_blocks: usize,
    pub refined_docs: usize,
    pub table_bytes: usize,
    pub meta_bytes: usize,
    pub commitments_bytes: usize,
    pub ipa_bytes: usize,
    pub raw_payload_bytes: usize,
    pub side_digest_bytes: usize,
    /// Named materials, excluding framing and answer fields.
    pub material_bytes: usize,
    /// Serialized RerankVo including the enum tag and all variable-length fields.
    pub total_wire_bytes: usize,
    pub prove_ns: u64,
    pub verify_ns: u64,
}

// =========================================================================
// Wire VO Structs (Raw, Block, MARS Joint Single-IPA)
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RawDocOpening {
    pub new_doc_id: u32,
    pub orig_doc_id: u32,
    pub token_count: u16,
    pub raw_payload: Vec<u8>,
    /// 32-byte `block_side_hash` so the verifier reconstructs the dual-binding `r_u`.
    pub block_side_hash: Hash,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RawRerankVo {
    pub docs: Vec<RawDocOpening>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockDocOpening {
    pub new_doc_id: u32,
    pub orig_doc_id: u32,
    pub token_count: u16,
    pub block_commitments: Vec<[u8; 32]>,
    pub meta1_bits: Vec<u32>,
    pub meta2_bits: Vec<u32>,
    pub raw_payload_hash: Hash,
    pub low_side_hash: Hash,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockRerankVo {
    /// Original IDs and signed integer MaxSim sums, checked against the proved table.
    pub claimed_top_k: Vec<(u32, i64)>,
    pub codec: TableCodec,
    pub docs: Vec<BlockDocOpening>,
    pub encoded_table: Vec<u8>,
    pub projection: Option<ProjectionArgumentV1>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MarsRefinedOpening {
    /// Index into `MarsJointRerankVo::docs`.
    pub cand_index: u32,
    pub low_block_commitments: Vec<[u8; 32]>,
    pub low_f9_bits: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MarsJointRerankVo {
    pub codec: TableCodec,
    /// High-plane openings for all `u in R` (for refined docs `low_side_hash` is recomputed!).
    pub docs: Vec<BlockDocOpening>,
    /// Low-plane openings strictly for the deterministic MARS §6.3 shared-winner refined subset.
    pub refined: Vec<MarsRefinedOpening>,
    pub encoded_high_table: Vec<u8>,
    pub encoded_low_table: Vec<u8>,
    pub joint_projection: Option<ProjectionArgumentV1>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RerankVo {
    Raw(RawRerankVo),
    Block(BlockRerankVo),
    MarsJoint(MarsJointRerankVo),
}

// =========================================================================
// Borrowed equivalent of RerankVo so the three direct APIs also account
// for the outer discriminant without copying large tables.
#[derive(Serialize)]
enum WireRef<'a> {
    Raw(&'a RawRerankVo),
    Block(&'a BlockRerankVo),
    MarsJoint(&'a MarsJointRerankVo),
}
impl WireRef<'_> {
    fn bytes(self) -> QuantResult<usize> {
        bincode::serialized_size(&self)
            .map(|n| n as usize)
            .map_err(|e| QuantError::MalformedVo(e.to_string()))
    }
}

// Exact `power_aggregation.rs` Arithmetic Kernels + Zero-Expansion TQ4 Folding
// =========================================================================

fn reduce_signed_digits<T: Copy + Into<i128>, const N: usize>(coeffs: &[T; N]) -> Scalar {
    let bytes = 32 / N;
    let mut encoded = [0u8; 64];
    let mut carry = 0i128;
    for (word, &k) in encoded[..32].chunks_exact_mut(bytes).zip(coeffs) {
        let x = k.into() + carry;
        word.copy_from_slice(&x.to_le_bytes()[..bytes]);
        carry = x >> (bytes * 8);
    }
    encoded[32..40].copy_from_slice(
        &i64::try_from(carry)
            .expect("bounded high limb")
            .to_le_bytes(),
    );
    if carry < 0 {
        let mut one = true;
        for b in &mut encoded[..40] {
            let (v, c) = (!*b).overflowing_add(u8::from(one));
            *b = v;
            one = c;
        }
        -Scalar::from_bytes_mod_order_wide(&encoded)
    } else {
        Scalar::from_bytes_mod_order_wide(&encoded)
    }
}

fn wide_digits(ws: &[Scalar]) -> Vec<[u64; 4]> {
    ws.iter()
        .map(|w| {
            std::array::from_fn(|i| {
                u64::from_le_bytes(w.as_bytes()[8 * i..8 * i + 8].try_into().unwrap())
            })
        })
        .collect()
}

fn narrow_digits<const N: usize>(ws: &[Scalar]) -> Vec<[u32; N]> {
    let bytes = 32 / N;
    ws.iter()
        .map(|w| {
            std::array::from_fn(|i| {
                let mut a = [0u8; 4];
                a[..bytes].copy_from_slice(&w.as_bytes()[bytes * i..bytes * (i + 1)]);
                u32::from_le_bytes(a)
            })
        })
        .collect()
}

pub fn geometric_sequence(z: Scalar, n: usize) -> Vec<Scalar> {
    if n < 512 || rayon::current_num_threads() <= 1 {
        let mut out = Vec::with_capacity(n);
        let mut w = Scalar::ONE;
        for _ in 0..n {
            out.push(w);
            w *= z;
        }
        return out;
    }
    let mut out = vec![Scalar::ZERO; n];
    const CHUNK: usize = 128;
    let jump = (0..CHUNK.ilog2()).fold(z, |x, _| x * x);
    let mut starts = vec![Scalar::ONE; n.div_ceil(CHUNK)];
    let mut first = Scalar::ONE;
    for s in &mut starts {
        *s = first;
        first *= jump;
    }
    out.par_chunks_mut(CHUNK)
        .zip(starts)
        .for_each(|(chunk, start)| {
            let mut cur = start;
            for dst in chunk {
                *dst = cur;
                cur *= z;
            }
        });
    out
}

pub fn derive_power_weights(profile: &str, binding: Hash, count: usize) -> QuantResult<Vec<Scalar>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == 1 {
        return Ok(vec![Scalar::ONE]);
    }
    let mut t = Transcript::new(b"gem.block-power-aggregation.v1");
    t.append_message(b"profile", profile.as_bytes());
    t.append_message(b"statement-digest", &binding);
    t.append_u64(b"document-count", count as u64);
    let z = loop {
        let c = challenge_scalar_v1(&mut t, b"block-power");
        if c != Scalar::ZERO {
            break c;
        }
        t.append_message(b"zero-retry", b"block-power");
    };
    Ok(geometric_sequence(z, count))
}

pub fn aggregate_commitments_fast(points: &[RistrettoPoint], ws: &[Scalar]) -> QuantResult<[u8; 32]> {
    if points.len() != ws.len() || points.is_empty() {
        return Err(QuantError::MalformedVo(
            "aggregate_commitments_fast length mismatch or empty".into(),
        ));
    }
    if points.len() == 1 {
        return Ok(points[0].compress().to_bytes());
    }
    let chunk = if ws.len() < 4096 || rayon::current_num_threads() <= 1 {
        ws.len()
    } else {
        ws.len()
            .div_ceil(rayon::current_num_threads() * 2)
            .max(1024)
    };
    Ok(ws
        .par_chunks(chunk)
        .zip(points.par_chunks(chunk))
        .map(|(a, g)| RistrettoPoint::vartime_multiscalar_mul(a.iter(), g.iter()))
        .reduce(RistrettoPoint::default, |a, b| a + b)
        .compress()
        .to_bytes())
}

pub fn fold_table_power(
    table: &[i32],
    m: usize,
    total_tokens: usize,
    blocks: &[TableBlock],
    h: usize,
    ws: &[Scalar],
) -> Vec<Scalar> {
    let digits = wide_digits(ws);
    let mut out = vec![Scalar::ZERO; m * h];
    out.par_chunks_mut(h).enumerate().for_each(|(qi, dst_row)| {
        let mut acc = vec![[0i128; 4]; h];
        let q_off = qi * total_tokens;
        for (b, dig) in blocks.iter().zip(&digits) {
            let slice = &table[q_off + b.global_tok_offset..q_off + b.global_tok_offset + b.len];
            for (sum, &val) in acc.iter_mut().zip(slice) {
                let x = i128::from(val);
                sum[0] += x * i128::from(dig[0]);
                sum[1] += x * i128::from(dig[1]);
                sum[2] += x * i128::from(dig[2]);
                sum[3] += x * i128::from(dig[3]);
            }
        }
        for (dst, coeffs) in dst_row.iter_mut().zip(acc) {
            *dst = reduce_signed_digits(&coeffs);
        }
    });
    out
}

/// Exact radix witness folding supporting all integer representations PLUS **zero-expansion online
/// Nibble LUT folding** for `DocWitness::Tq4Packed`!
pub fn fold_doc_witnesses_power(
    blocks: &[BlockRef<'_>],
    h: usize,
    d: usize,
    ws: &[Scalar],
) -> Vec<Scalar> {
    let digits = narrow_digits::<8>(ws);
    let mut out = vec![Scalar::ZERO; h * d];
    let tile = out
        .len()
        .div_ceil(rayon::current_num_threads() * 3)
        .clamp(1, 128);

    out.par_chunks_mut(tile)
        .enumerate()
        .for_each(|(ti, dst_tile)| {
            let start = ti * tile;
            let tlen = dst_tile.len();
            for (b_chunk, d_chunk) in blocks.chunks(32768).zip(digits.chunks(32768)) {
                let mut acc = vec![[0i64; 8]; tlen];
                for (b, dig) in b_chunk.iter().zip(d_chunk) {
                    let row_len = b.len * d;
                    if start >= row_len {
                        continue;
                    }
                    let end = (start + tlen).min(row_len);
                    let base_elem = b.doc_tok_offset * d;
                    match b.witness {
                        DocWitness::I16(data) => {
                            let src = &data[base_elem + start..base_elem + end];
                            for (s, &v) in acc.iter_mut().zip(src) {
                                let x = i64::from(v);
                                for k in 0..8 {
                                    s[k] += x * i64::from(dig[k]);
                                }
                            }
                        }
                        DocWitness::I8(data) => {
                            let src = &data[base_elem + start..base_elem + end];
                            for (s, &v) in acc.iter_mut().zip(src) {
                                let x = i64::from(v);
                                for k in 0..8 {
                                    s[k] += x * i64::from(dig[k]);
                                }
                            }
                        }
                        DocWitness::U8(data) => {
                            let src = &data[base_elem + start..base_elem + end];
                            for (s, &v) in acc.iter_mut().zip(src) {
                                let x = i64::from(v);
                                for k in 0..8 {
                                    s[k] += x * i64::from(dig[k]);
                                }
                            }
                        }
                        DocWitness::Tq4Packed { packed, lut } => {
                            // Zero-expansion on-the-fly nibble LUT folding!
                            for idx in start..end {
                                let elem = base_elem + idx;
                                let byte = packed[elem >> 1];
                                let nib = if (elem & 1) == 0 {
                                    byte & 0x0f
                                } else {
                                    byte >> 4
                                };
                                let x = i64::from(lut[nib as usize]);
                                let s = &mut acc[idx - start];
                                for k in 0..8 {
                                    s[k] += x * i64::from(dig[k]);
                                }
                            }
                        }
                    }
                }
                for (dst, coeffs) in dst_tile.iter_mut().zip(acc) {
                    *dst += reduce_signed_digits(&coeffs);
                }
            }
        });
    out
}

/// Cryptographic statement binding covering manifest spec digest, query, candidate IDs/lengths,
/// block commitments, and integer score table `Y`.
#[allow(clippy::too_many_arguments)]
pub fn compute_statement_binding(
    spec: &QuantizedSpec,
    profile_tag: &str,
    q: &QuantizedQuery,
    doc_ids: &[u32],
    doc_lens: &[usize],
    commitments: &[[u8; 32]],
    table: &[i32],
) -> Hash {
    let spec_digest = spec.spec_digest();
    let mut buf = Vec::with_capacity(
        128 + q.coords_i16.len() * 2 + doc_ids.len() * 8 + commitments.len() * 32 + table.len() * 4,
    );
    if let Some(request) = q.request_digest {
        buf.extend_from_slice(b"gem.v2.block.request.v4");
        buf.extend_from_slice(&request);
    }
    buf.extend_from_slice(&spec_digest);
    buf.extend_from_slice(&(profile_tag.len() as u32).to_le_bytes());
    buf.extend_from_slice(profile_tag.as_bytes());
    buf.extend_from_slice(&spec.fwht_seed);
    buf.extend_from_slice(&spec.lut_digest);
    buf.extend_from_slice(&(q.precision as u8).to_le_bytes());
    buf.extend_from_slice(&(q.m as u32).to_le_bytes());
    buf.extend_from_slice(&(q.d as u32).to_le_bytes());
    buf.extend_from_slice(&(spec.block_height as u32).to_le_bytes());
    for &c in &q.coords_i16 {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&(doc_ids.len() as u32).to_le_bytes());
    for (&id, &len) in doc_ids.iter().zip(doc_lens) {
        buf.extend_from_slice(&id.to_le_bytes());
        buf.extend_from_slice(&(len as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(commitments.len() as u32).to_le_bytes());
    for c in commitments {
        buf.extend_from_slice(c);
    }
    for &y in table {
        buf.extend_from_slice(&y.to_le_bytes());
    }
    hash_domain(b"gem.v2.quant-statement.v1", &buf)
}

// =========================================================================
// 1. RAW MODE PROVER & VERIFIER
// =========================================================================

/// Prove Raw reranking for strictly sorted candidate `(new_doc_id, orig_doc_id)` pairs.
pub fn prove_raw_rerank(
    corpus: &QuantizedCorpus,
    candidates: &[(u32, u32)],
) -> QuantResult<(RawRerankVo, RerankBill)> {
    let t0 = Instant::now();
    let mut docs = Vec::with_capacity(candidates.len());
    let mut raw_payload_bytes = 0usize;
    let mut total_tokens = 0usize;

    for &(new_id, orig_id) in candidates {
        let doc = corpus.get_doc(orig_id).ok_or_else(|| {
            QuantError::InvalidSpec(format!("orig_doc_id {} missing from corpus", orig_id))
        })?;
        raw_payload_bytes += doc.raw_payload.len();
        total_tokens += usize::from(doc.token_count);
        docs.push(RawDocOpening {
            new_doc_id: new_id,
            orig_doc_id: orig_id,
            token_count: doc.token_count,
            raw_payload: doc.raw_payload.clone(),
            block_side_hash: doc.block_side_hash,
        });
    }

    let side_digest_bytes = docs.len() * 32;
    let vo = RawRerankVo { docs };
    let bill = RerankBill {
        mode_name: "Raw".into(),
        n_docs: vo.docs.len(),
        total_tokens,
        n_blocks: 0,
        refined_docs: 0,
        table_bytes: 0,
        meta_bytes: 0,
        commitments_bytes: 0,
        ipa_bytes: 0,
        raw_payload_bytes,
        side_digest_bytes,
        material_bytes: raw_payload_bytes + side_digest_bytes,
        total_wire_bytes: WireRef::Raw(&vo).bytes()?,
        prove_ns: t0.elapsed().as_nanos() as u64,
        verify_ns: 0,
    };
    Ok((vo, bill))
}

pub fn verify_raw_rerank(
    spec: &QuantizedSpec,
    q: &QuantizedQuery,
    expected_new_ids: &[u32],
    top_k: usize,
    vo: &RawRerankVo,
) -> QuantResult<RerankOutcome> {
    let t0 = Instant::now();
    spec.validate()?;
    if vo.docs.len() != expected_new_ids.len() {
        return Err(QuantError::VerificationFailed(format!(
            "RawRerankVo doc count {} != expected {}",
            vo.docs.len(),
            expected_new_ids.len()
        )));
    }
    if vo.docs.is_empty() {
        return Ok(RerankOutcome {
            ranked: Vec::new(),
            top_k: Vec::new(),
            rerank_digests: BTreeMap::new(),
            bill: RerankBill {
                mode_name: "Raw".into(),
                total_wire_bytes: WireRef::Raw(vo).bytes()?,
                verify_ns: t0.elapsed().as_nanos() as u64,
                ..RerankBill::default()
            },
        });
    }

    let mut new_ids = Vec::with_capacity(vo.docs.len());
    let mut orig_ids = Vec::with_capacity(vo.docs.len());
    let mut doc_lens = Vec::with_capacity(vo.docs.len());
    let mut payloads: Vec<&[u8]> = Vec::with_capacity(vo.docs.len());
    let mut raw_payload_bytes = 0usize;
    let mut total_tokens = 0usize;

    for (i, d) in vo.docs.iter().enumerate() {
        if d.new_doc_id != expected_new_ids[i] {
            return Err(QuantError::VerificationFailed(format!(
                "RawRerankVo doc {} id {} != expected {}",
                i, d.new_doc_id, expected_new_ids[i]
            )));
        }
        if d.token_count == 0 {
            return Err(QuantError::MalformedVo("zero token_count in RawRerankVo".into()));
        }
        new_ids.push(d.new_doc_id);
        orig_ids.push(d.orig_doc_id);
        doc_lens.push(usize::from(d.token_count));
        payloads.push(&d.raw_payload);
        raw_payload_bytes += d.raw_payload.len();
        total_tokens += usize::from(d.token_count);
    }

    // Recompute dual-binding `r_u` in parallel for every candidate doc.
    let digests_vec: Vec<(u32, Hash)> = vo
        .docs
        .par_iter()
        .map(|d| {
            let rh = hash_raw_payload(d.orig_doc_id, d.token_count, &d.raw_payload);
            let du = compute_dual_rerank_digest(
                spec,
                d.orig_doc_id,
                d.token_count,
                rh,
                d.block_side_hash,
            );
            (d.new_doc_id, du)
        })
        .collect();
    let rerank_digests: BTreeMap<u32, Hash> = digests_vec.into_iter().collect();

    let ranked = raw_client_maxsim_simd(q, spec, &new_ids, &orig_ids, &doc_lens, &payloads)?;
    let top = ranked.iter().take(top_k).copied().collect();

    let side_digest_bytes = vo.docs.len() * 32;
    let bill = RerankBill {
        mode_name: "Raw".into(),
        n_docs: vo.docs.len(),
        total_tokens,
        n_blocks: 0,
        refined_docs: 0,
        table_bytes: 0,
        meta_bytes: 0,
        commitments_bytes: 0,
        ipa_bytes: 0,
        raw_payload_bytes,
        side_digest_bytes,
        material_bytes: raw_payload_bytes + side_digest_bytes,
        total_wire_bytes: WireRef::Raw(vo).bytes()?,
        prove_ns: 0,
        verify_ns: t0.elapsed().as_nanos() as u64,
    };
    Ok(RerankOutcome {
        ranked,
        top_k: top,
        rerank_digests,
        bill,
    })
}

// =========================================================================
// 2. BLOCK MODE PROVER & VERIFIER
// =========================================================================

fn q0_answer(q: &QuantizedQuery, docs: &[BlockDocOpening], table: &[i32]) -> Vec<(u32, i64)> {
    let Some(k) = q.requested_k else {
        return vec![];
    };
    let mut offsets = vec![0];
    let mut ids = Vec::with_capacity(docs.len());
    let mut orig = Vec::with_capacity(docs.len());
    for doc in docs {
        offsets.push(offsets.last().unwrap() + doc.token_count as usize);
        ids.push(doc.new_doc_id);
        orig.push(doc.orig_doc_id);
    }
    crate::carrier::q0_integer_ranking(table, q.m, &ids, &orig, &offsets)
        .into_iter()
        .take(k)
        .map(|(_, id, score)| (id, score))
        .collect()
}

pub fn prove_block_rerank(
    corpus: &QuantizedCorpus,
    q: &QuantizedQuery,
    candidates: &[(u32, u32)],
    codec: TableCodec,
) -> QuantResult<(BlockRerankVo, RerankBill)> {
    let t0 = Instant::now();
    let spec = &corpus.spec;
    let h = spec.block_height;
    let d = spec.d;

    if candidates.is_empty() {
        let vo = BlockRerankVo {
            claimed_top_k: vec![],
            codec,
            docs: Vec::new(),
            encoded_table: Vec::new(),
            projection: None,
        };
        let bill = RerankBill {
            mode_name: "Block".into(),
            total_wire_bytes: WireRef::Block(&vo).bytes()?,
            prove_ns: t0.elapsed().as_nanos() as u64,
            ..RerankBill::default()
        };
        return Ok((vo, bill));
    }

    let doc_refs: Vec<&QuantizedDoc> = candidates
        .iter()
        .map(|&(_, orig_id)| {
            corpus.get_doc(orig_id).ok_or_else(|| {
                QuantError::InvalidSpec(format!("orig_doc_id {} missing from corpus", orig_id))
            })
        })
        .collect::<QuantResult<Vec<_>>>()?;

    let table = compute_table_for_docs_simd(q, spec, &doc_refs)?;

    let mut openings = Vec::with_capacity(candidates.len());
    let mut doc_ids = Vec::with_capacity(candidates.len());
    let mut doc_lens = Vec::with_capacity(candidates.len());
    let mut all_commits = Vec::new();
    let mut all_points = Vec::new();
    let mut block_refs = Vec::new();
    let mut total_tokens = 0usize;
    let mut meta_bytes = 0usize;

    for (&(new_id, orig_id), doc) in candidates.iter().zip(&doc_refs) {
        let n_tok = usize::from(doc.token_count);
        doc_ids.push(orig_id);
        doc_lens.push(n_tok);

        let mut off = 0usize;
        while off < n_tok {
            let len = h.min(n_tok - off);
            block_refs.push(BlockRef {
                witness: &doc.witness,
                doc_tok_offset: off,
                len,
                global_tok_offset: total_tokens + off,
            });
            off += len;
        }
        all_commits.extend_from_slice(&doc.block_commitments);
        all_points.extend_from_slice(&doc.block_points);
        total_tokens += n_tok;
        meta_bytes += (doc.meta1_bits.len() + doc.meta2_bits.len()) * 4;

        openings.push(BlockDocOpening {
            new_doc_id: new_id,
            orig_doc_id: orig_id,
            token_count: doc.token_count,
            block_commitments: doc.block_commitments.clone(),
            meta1_bits: doc.meta1_bits.clone(),
            meta2_bits: doc.meta2_bits.clone(),
            raw_payload_hash: doc.raw_payload_hash,
            low_side_hash: doc.low_side_hash,
        });
    }

    let profile = spec.carrier.name();
    let binding =
        compute_statement_binding(spec, profile, q, &doc_ids, &doc_lens, &all_commits, &table);
    let weights = derive_power_weights(profile, binding, block_refs.len())?;
    let agg_commit = aggregate_commitments_fast(&all_points, &weights)?;
    let agg_witness = fold_doc_witnesses_power(&block_refs, h, d, &weights);

    prepare_projection_generators_v1(h * d)?;
    let ctx = ProjectionContextV1 {
        binding,
        stage: ProjectionStageV1::Reranking,
        rows: h,
        columns: d,
        commitment: agg_commit,
    };
    let (proj, _) = prove_projection_with_profile_v1(profile, &ctx, &agg_witness, &mut OsRng)?;

    let parents = token_parents(&q.coords_i32, q.m, d);
    let encoded_table = encode_score_table(&table, q.m, &parents, codec)?;

    let table_bytes = encoded_table.len();
    let commitments_bytes = all_commits.len() * 32;
    let ipa_bytes = proj.projection.len() * 32 + proj.argument.len();
    let side_digest_bytes = openings.len() * 64;

    let vo = BlockRerankVo {
        claimed_top_k: q0_answer(q, &openings, &table),
        codec,
        docs: openings,
        encoded_table,
        projection: Some(proj),
    };
    let bill = RerankBill {
        mode_name: "Block".into(),
        n_docs: candidates.len(),
        total_tokens,
        n_blocks: all_commits.len(),
        refined_docs: 0,
        table_bytes,
        meta_bytes,
        commitments_bytes,
        ipa_bytes,
        raw_payload_bytes: 0,
        side_digest_bytes,
        material_bytes: table_bytes
            + meta_bytes
            + commitments_bytes
            + ipa_bytes
            + side_digest_bytes,
        total_wire_bytes: WireRef::Block(&vo).bytes()?,
        prove_ns: t0.elapsed().as_nanos() as u64,
        verify_ns: 0,
    };
    Ok((vo, bill))
}

pub fn verify_block_rerank(
    spec: &QuantizedSpec,
    q: &QuantizedQuery,
    expected_new_ids: &[u32],
    top_k: usize,
    vo: &BlockRerankVo,
) -> QuantResult<RerankOutcome> {
    let t0 = Instant::now();
    spec.validate()?;
    let h = spec.block_height;
    let d = spec.d;

    if vo.docs.len() != expected_new_ids.len() {
        return Err(QuantError::VerificationFailed(format!(
            "BlockRerankVo doc count {} != expected {}",
            vo.docs.len(),
            expected_new_ids.len()
        )));
    }
    if vo.docs.is_empty() {
        if vo.projection.is_some() || !vo.encoded_table.is_empty() || !vo.claimed_top_k.is_empty() {
            return Err(QuantError::MalformedVo(
                "non-empty proof for empty candidate set".into(),
            ));
        }
        return Ok(RerankOutcome {
            ranked: Vec::new(),
            top_k: Vec::new(),
            rerank_digests: BTreeMap::new(),
            bill: RerankBill {
                mode_name: "Block".into(),
                total_wire_bytes: WireRef::Block(vo).bytes()?,
                verify_ns: t0.elapsed().as_nanos() as u64,
                ..RerankBill::default()
            },
        });
    }

    let proj = vo
        .projection
        .as_ref()
        .ok_or_else(|| QuantError::MalformedVo("missing Block IPA projection".into()))?;

    let mut new_ids = Vec::with_capacity(vo.docs.len());
    let mut orig_ids = Vec::with_capacity(vo.docs.len());
    let mut doc_lens = Vec::with_capacity(vo.docs.len());
    let mut doc_offsets = Vec::with_capacity(vo.docs.len() + 1);
    doc_offsets.push(0usize);
    let mut all_commits = Vec::new();
    let mut table_blocks = Vec::new();
    let mut all_meta1 = Vec::new();
    let mut all_meta2 = Vec::new();

    for (i, doc) in vo.docs.iter().enumerate() {
        if doc.new_doc_id != expected_new_ids[i] {
            return Err(QuantError::VerificationFailed(format!(
                "BlockRerankVo doc {} id {} != expected {}",
                i, doc.new_doc_id, expected_new_ids[i]
            )));
        }
        let n_tok = usize::from(doc.token_count);
        if n_tok == 0 {
            return Err(QuantError::MalformedVo("zero token_count in BlockRerankVo".into()));
        }
        let expected_blocks = n_tok.div_ceil(h);
        if doc.block_commitments.len() != expected_blocks {
            return Err(QuantError::MalformedVo(format!(
                "doc {} block_commitments len {} != expected {}",
                doc.orig_doc_id,
                doc.block_commitments.len(),
                expected_blocks
            )));
        }
        validate_token_metadata(
            spec.carrier,
            spec.mars_enabled,
            n_tok,
            &doc.meta1_bits,
            &doc.meta2_bits,
        )?;
        let base = *doc_offsets.last().unwrap();
        let mut off = 0usize;
        while off < n_tok {
            let len = h.min(n_tok - off);
            table_blocks.push(TableBlock {
                len,
                global_tok_offset: base + off,
            });
            off += len;
        }
        new_ids.push(doc.new_doc_id);
        orig_ids.push(doc.orig_doc_id);
        doc_lens.push(n_tok);
        doc_offsets.push(base + n_tok);
        all_commits.extend_from_slice(&doc.block_commitments);
        all_meta1.extend_from_slice(&doc.meta1_bits);
        all_meta2.extend_from_slice(&doc.meta2_bits);
    }

    let total_tokens = *doc_offsets.last().unwrap();
    let parents = token_parents(&q.coords_i32, q.m, d);
    let table = decode_score_table(&vo.encoded_table, q.m, total_tokens, &parents, vo.codec)?;

    // Recompute dual-binding `r_u` per doc (binds block commitments + metadata + raw_payload_hash).
    let digests_vec: Vec<(u32, Hash)> = vo
        .docs
        .par_iter()
        .map(|doc| {
            let bch = hash_block_commitments(
                b"gem.v2.rerank.blk.v1",
                doc.orig_doc_id,
                doc.token_count,
                h,
                &doc.block_commitments,
            );
            let m1h = hash_u32_meta(b"gem.v2.rerank.m1.v1", &doc.meta1_bits);
            let m2h = hash_u32_meta(b"gem.v2.rerank.m2.v1", &doc.meta2_bits);
            let bsh = hash_block_side(bch, doc.low_side_hash, m1h, m2h);
            let du = compute_dual_rerank_digest(
                spec,
                doc.orig_doc_id,
                doc.token_count,
                doc.raw_payload_hash,
                bsh,
            );
            (doc.new_doc_id, du)
        })
        .collect();
    let rerank_digests: BTreeMap<u32, Hash> = digests_vec.into_iter().collect();

    // Verify Block Power Aggregation + Spring IPA + Aggregated Freivalds!
    prepare_projection_generators_v1(h * d)?;
    let points: Vec<RistrettoPoint> = all_commits
        .par_iter()
        .map(|&c| Ok(canonical_point_v1(c)?))
        .collect::<QuantResult<Vec<_>>>()?;

    let profile = spec.carrier.name();
    let binding =
        compute_statement_binding(spec, profile, q, &orig_ids, &doc_lens, &all_commits, &table);
    let weights = derive_power_weights(profile, binding, table_blocks.len())?;
    let agg_commit = aggregate_commitments_fast(&points, &weights)?;
    let agg_table = fold_table_power(&table, q.m, total_tokens, &table_blocks, h, &weights);

    let ctx = ProjectionContextV1 {
        binding,
        stage: ProjectionStageV1::Reranking,
        rows: h,
        columns: d,
        commitment: agg_commit,
    };
    let (verified_proj, _) = verify_projection_with_profile_v1(profile, &ctx, proj)?;
    verify_aggregated_freivalds_v1(&q.coords_i16, &agg_table, d, &verified_proj)?;

    if q.requested_k.is_some_and(|k| k != top_k)
        || vo.claimed_top_k != q0_answer(q, &vo.docs, &table)
    {
        return Err(QuantError::VerificationFailed(
            "incorrect ordered Q0 results".into(),
        ));
    }
    let ranked = compute_maxsim_from_table(
        &table,
        q,
        spec,
        &new_ids,
        &orig_ids,
        &doc_lens,
        &doc_offsets,
        &all_meta1,
        &all_meta2,
    )?;
    let top = ranked.iter().take(top_k).copied().collect();

    let table_bytes = vo.encoded_table.len();
    let meta_bytes = (all_meta1.len() + all_meta2.len()) * 4;
    let commitments_bytes = all_commits.len() * 32;
    let ipa_bytes = proj.projection.len() * 32 + proj.argument.len();
    let side_digest_bytes = vo.docs.len() * 64;

    let bill = RerankBill {
        mode_name: "Block".into(),
        n_docs: vo.docs.len(),
        total_tokens,
        n_blocks: all_commits.len(),
        refined_docs: 0,
        table_bytes,
        meta_bytes,
        commitments_bytes,
        ipa_bytes,
        raw_payload_bytes: 0,
        side_digest_bytes,
        material_bytes: table_bytes
            + meta_bytes
            + commitments_bytes
            + ipa_bytes
            + side_digest_bytes,
        total_wire_bytes: WireRef::Block(vo).bytes()?,
        prove_ns: 0,
        verify_ns: t0.elapsed().as_nanos() as u64,
    };

    Ok(RerankOutcome {
        ranked,
        top_k: top,
        rerank_digests,
        bill,
    })
}

// =========================================================================
// 3. MARS §6.3 PROGRESSIVE 5->9-BIT JOINT SINGLE-IPA PROVER & VERIFIER
// =========================================================================

/// Deterministic MARS §6.3 shared-winner variance refinement predicate (replayed identically
/// by both server and verifier from authenticated `Y_high`, `f5`, `err5`, and query Gram matrix).
#[allow(clippy::too_many_arguments)]
pub fn mars_select_shared_winner_refinement(
    y_high: &[i32],
    q: &QuantizedQuery,
    doc_lens: &[usize],
    doc_offsets: &[usize],
    f5_bits: &[u32],
    err5_bits: &[u32],
    top_k: usize,
    z_sigma: f64,
) -> QuantResult<(Vec<usize>, Vec<f64>)> {
    let m = q.m;
    let d = q.d;
    let n_docs = doc_lens.len();
    let n_tok = *doc_offsets.last().unwrap_or(&0);
    if n_docs == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if y_high.len() != m * n_tok || f5_bits.len() != n_tok || err5_bits.len() != n_tok {
        return Err(QuantError::MalformedVo(
            "MARS refinement input length mismatch".into(),
        ));
    }

    // Query Gram matrix G[i, j] = <q'_i, q'_j>
    let mut gram = vec![0.0f64; m * m];
    for i in 0..m {
        for j in i..m {
            let mut dot = 0.0f64;
            for k in 0..d {
                dot += q.rotated_f64[i * d + k] * q.rotated_f64[j * d + k];
            }
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
    }

    let mut scores5 = vec![0.0f64; n_docs];
    let mut stds = vec![0.0f64; n_docs];
    let inv_d = 1.0 / (d as f64);

    for di in 0..n_docs {
        let t0 = doc_offsets[di];
        let len = doc_lens[di];
        let mut winners = vec![0usize; m];
        let mut s_doc = 0.0f64;
        for qi in 0..m {
            let row = &y_high[qi * n_tok + t0..qi * n_tok + t0 + len];
            let sum_q = q.row_sums[qi] as f64;
            let mut best = f64::NEG_INFINITY;
            let mut best_t = 0usize;
            for k in 0..len {
                let f5 = f64::from(f32::from_bits(f5_bits[t0 + k]));
                let s = f5 * (16.0 * (row[k] as f64) - 248.0 * sum_q) * q.scale;
                // Strictly deterministic smallest-index tie-break (`>` not `>=`).
                if s > best {
                    best = s;
                    best_t = k;
                }
            }
            winners[qi] = best_t;
            s_doc += best;
        }

        let mut var_doc = 0.0f64;
        let mut visited = vec![false; m];
        for i in 0..m {
            if visited[i] {
                continue;
            }
            let wt = winners[i];
            let mut group = Vec::new();
            for j in i..m {
                if winners[j] == wt {
                    visited[j] = true;
                    group.push(j);
                }
            }
            let mut norm_sq_group = 0.0f64;
            for &a in &group {
                for &b in &group {
                    norm_sq_group += gram[a * m + b];
                }
            }
            let e_norm = f64::from(f32::from_bits(err5_bits[t0 + wt]));
            var_doc += (e_norm * e_norm * inv_d) * norm_sq_group.max(0.0);
        }
        scores5[di] = s_doc;
        stds[di] = var_doc.sqrt();
    }

    let mut lb: Vec<f64> = (0..n_docs)
        .map(|i| scores5[i] - z_sigma * stds[i])
        .collect();
    lb.sort_unstable_by(|a, b| b.total_cmp(a));
    let k_idx = top_k.max(1).min(n_docs) - 1;
    let tau = lb[k_idx];

    let mut refined = Vec::new();
    for di in 0..n_docs {
        if scores5[di] + z_sigma * stds[di] >= tau {
            refined.push(di);
        }
    }
    Ok((refined, scores5))
}

#[allow(clippy::too_many_arguments)]
fn compute_mars_final_ranking(
    y_high: &[i32],
    y_low: &[i32],
    q: &QuantizedQuery,
    new_ids: &[u32],
    orig_ids: &[u32],
    doc_lens: &[usize],
    doc_offsets: &[usize],
    scores5: &[f64],
    refined_indices: &[usize],
    refined_offsets: &[usize],
    refined_f9_bits: &[&[u32]],
) -> Vec<(u32, u32, f64)> {
    let m = q.m;
    let n_tok = *doc_offsets.last().unwrap_or(&0);
    let ref_tok = *refined_offsets.last().unwrap_or(&0);
    let mut final_scores: Vec<(u32, u32, f64)> = (0..new_ids.len())
        .map(|di| (new_ids[di], orig_ids[di], scores5[di]))
        .collect();

    for (ri, &di) in refined_indices.iter().enumerate() {
        let t0_h = doc_offsets[di];
        let t0_l = refined_offsets[ri];
        let len = doc_lens[di];
        let f9_slice = refined_f9_bits[ri];
        let mut sum = 0.0f64;
        for qi in 0..m {
            let row_h = &y_high[qi * n_tok + t0_h..qi * n_tok + t0_h + len];
            let row_l = &y_low[qi * ref_tok + t0_l..qi * ref_tok + t0_l + len];
            let sum_q = q.row_sums[qi] as f64;
            let mut best = f64::NEG_INFINITY;
            for k in 0..len {
                let ft = f64::from(f32::from_bits(f9_slice[k]));
                let s = ft
                    * (16.0 * (row_h[k] as f64) + (row_l[k] as f64) - 255.5 * sum_q)
                    * q.scale;
                if s > best {
                    best = s;
                }
            }
            sum += best;
        }
        final_scores[di].2 = sum;
    }

    final_scores.sort_unstable_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    final_scores
}

const MARS_JOINT_PROFILE: &str = "MARS_joint_5p4";

pub fn prove_mars_joint_rerank(
    corpus: &QuantizedCorpus,
    q: &QuantizedQuery,
    candidates: &[(u32, u32)],
    top_k: usize,
    codec: TableCodec,
) -> QuantResult<(MarsJointRerankVo, RerankBill)> {
    let t0 = Instant::now();
    let spec = &corpus.spec;
    if !spec.mars_enabled {
        return Err(QuantError::InvalidSpec(
            "prove_mars_joint_rerank requires spec.mars_enabled == true".into(),
        ));
    }
    let h = spec.block_height;
    let d = spec.d;

    if candidates.is_empty() {
        let vo = MarsJointRerankVo {
            codec,
            docs: Vec::new(),
            refined: Vec::new(),
            encoded_high_table: Vec::new(),
            encoded_low_table: Vec::new(),
            joint_projection: None,
        };
        let total_wire_bytes = WireRef::MarsJoint(&vo).bytes()?;
        return Ok((
            vo,
            RerankBill {
                mode_name: "MarsJoint".into(),
                total_wire_bytes,
                prove_ns: t0.elapsed().as_nanos() as u64,
                ..RerankBill::default()
            },
        ));
    }

    let doc_refs: Vec<&QuantizedDoc> = candidates
        .iter()
        .map(|&(_, orig_id)| {
            corpus.get_doc(orig_id).ok_or_else(|| {
                QuantError::InvalidSpec(format!("orig_doc_id {} missing from corpus", orig_id))
            })
        })
        .collect::<QuantResult<Vec<_>>>()?;

    let y_high = compute_table_for_docs_simd(q, spec, &doc_refs)?;

    let mut doc_lens = Vec::with_capacity(doc_refs.len());
    let mut doc_offsets = Vec::with_capacity(doc_refs.len() + 1);
    doc_offsets.push(0usize);
    let mut f5_all = Vec::new();
    let mut err5_all = Vec::new();
    for doc in &doc_refs {
        let len = usize::from(doc.token_count);
        doc_lens.push(len);
        doc_offsets.push(doc_offsets.last().unwrap() + len);
        f5_all.extend_from_slice(&doc.meta1_bits);
        err5_all.extend_from_slice(&doc.meta2_bits);
    }
    let n_tok = *doc_offsets.last().unwrap();

    let (refined_indices, _) = mars_select_shared_winner_refinement(
        &y_high,
        q,
        &doc_lens,
        &doc_offsets,
        &f5_all,
        &err5_all,
        top_k,
        spec.mars_z_sigma(),
    )?;

    // Low-plane score table for refined subset.
    let mut l4_packed_slices = Vec::with_capacity(refined_indices.len());
    let mut ref_lens = Vec::with_capacity(refined_indices.len());
    let mut ref_offsets = Vec::with_capacity(refined_indices.len() + 1);
    ref_offsets.push(0usize);
    for &di in &refined_indices {
        let doc = doc_refs[di];
        l4_packed_slices.push(
            doc.low_l4_packed
                .as_deref()
                .ok_or_else(|| QuantError::InvalidSpec("missing low_l4_packed".into()))?,
        );
        let len = usize::from(doc.token_count);
        ref_lens.push(len);
        ref_offsets.push(ref_offsets.last().unwrap() + len);
    }
    let ref_tok = *ref_offsets.last().unwrap();
    let y_low = compute_low_plane_table_simd(q, &l4_packed_slices, &ref_lens);

    // Build joint witness blocks = [H5 blocks for all docs] ++ [L4 blocks for refined docs].
    let mut openings = Vec::with_capacity(candidates.len());
    let mut refined_openings = Vec::with_capacity(refined_indices.len());
    let mut joint_doc_ids = Vec::with_capacity(candidates.len() + refined_indices.len());
    let mut joint_doc_lens = Vec::with_capacity(candidates.len() + refined_indices.len());
    let mut joint_commits = Vec::new();
    let mut joint_points = Vec::new();
    let mut high_blocks = Vec::new();
    let mut low_witnesses_owned: Vec<DocWitness> = Vec::with_capacity(refined_indices.len());
    let mut is_refined = vec![false; candidates.len()];
    for &di in &refined_indices {
        is_refined[di] = true;
    }

    let mut meta_bytes = 0usize;
    for (di, (&(new_id, orig_id), doc)) in candidates.iter().zip(&doc_refs).enumerate() {
        let len = usize::from(doc.token_count);
        joint_doc_ids.push(orig_id);
        joint_doc_lens.push(len);
        let mut off = 0usize;
        while off < len {
            let blen = h.min(len - off);
            high_blocks.push(BlockRef {
                witness: &doc.witness,
                doc_tok_offset: off,
                len: blen,
                global_tok_offset: doc_offsets[di] + off,
            });
            off += blen;
        }
        joint_commits.extend_from_slice(&doc.block_commitments);
        joint_points.extend_from_slice(&doc.block_points);
        meta_bytes += (doc.meta1_bits.len() + doc.meta2_bits.len()) * 4;

        openings.push(BlockDocOpening {
            new_doc_id: new_id,
            orig_doc_id: orig_id,
            token_count: doc.token_count,
            block_commitments: doc.block_commitments.clone(),
            meta1_bits: doc.meta1_bits.clone(),
            meta2_bits: doc.meta2_bits.clone(),
            raw_payload_hash: doc.raw_payload_hash,
            // Refined docs send full low opening so verifier recomputes low_side_hash!
            low_side_hash: if is_refined[di] {
                NIL_HASH
            } else {
                doc.low_side_hash
            },
        });
    }

    for &di in &refined_indices {
        let doc = doc_refs[di];
        let l4 = doc
            .low_l4_u8
            .as_ref()
            .ok_or_else(|| QuantError::InvalidSpec("missing low_l4_u8".into()))?;
        let lc = doc
            .low_block_commitments
            .as_ref()
            .ok_or_else(|| QuantError::InvalidSpec("missing low_block_commitments".into()))?;
        let lp = doc
            .low_block_points
            .as_ref()
            .ok_or_else(|| QuantError::InvalidSpec("missing low_block_points".into()))?;
        let lf9 = doc
            .low_f9_bits
            .as_ref()
            .ok_or_else(|| QuantError::InvalidSpec("missing low_f9_bits".into()))?;
        low_witnesses_owned.push(DocWitness::U8(l4.clone()));
        joint_doc_ids.push(doc.orig_doc_id);
        joint_doc_lens.push(usize::from(doc.token_count));
        joint_commits.extend_from_slice(lc);
        joint_points.extend_from_slice(lp);
        meta_bytes += lf9.len() * 4;
        refined_openings.push(MarsRefinedOpening {
            cand_index: di as u32,
            low_block_commitments: lc.clone(),
            low_f9_bits: lf9.clone(),
        });
    }

    let mut joint_blocks = high_blocks;
    for (ri, &di) in refined_indices.iter().enumerate() {
        let len = usize::from(doc_refs[di].token_count);
        let mut off = 0usize;
        while off < len {
            let blen = h.min(len - off);
            joint_blocks.push(BlockRef {
                witness: &low_witnesses_owned[ri],
                doc_tok_offset: off,
                len: blen,
                global_tok_offset: n_tok + ref_offsets[ri] + off,
            });
            off += blen;
        }
    }

    // Concatenate Y_high and Y_low query-major into Y_joint of width (n_tok + ref_tok).
    let joint_width = n_tok + ref_tok;
    let mut y_joint = vec![0i32; q.m * joint_width];
    for qi in 0..q.m {
        y_joint[qi * joint_width..qi * joint_width + n_tok]
            .copy_from_slice(&y_high[qi * n_tok..(qi + 1) * n_tok]);
        if ref_tok > 0 {
            y_joint[qi * joint_width + n_tok..(qi + 1) * joint_width]
                .copy_from_slice(&y_low[qi * ref_tok..(qi + 1) * ref_tok]);
        }
    }

    let binding = compute_statement_binding(
        spec,
        MARS_JOINT_PROFILE,
        q,
        &joint_doc_ids,
        &joint_doc_lens,
        &joint_commits,
        &y_joint,
    );
    let weights = derive_power_weights(MARS_JOINT_PROFILE, binding, joint_blocks.len())?;
    let agg_commit = aggregate_commitments_fast(&joint_points, &weights)?;
    let agg_witness = fold_doc_witnesses_power(&joint_blocks, h, d, &weights);

    prepare_projection_generators_v1(h * d)?;
    let ctx = ProjectionContextV1 {
        binding,
        stage: ProjectionStageV1::Reranking,
        rows: h,
        columns: d,
        commitment: agg_commit,
    };
    let (proj, _) =
        prove_projection_with_profile_v1(MARS_JOINT_PROFILE, &ctx, &agg_witness, &mut OsRng)?;

    let parents = token_parents(&q.coords_i32, q.m, d);
    let encoded_high_table = encode_score_table(&y_high, q.m, &parents, codec)?;
    let encoded_low_table = if ref_tok > 0 {
        encode_score_table(&y_low, q.m, &parents, codec)?
    } else {
        Vec::new()
    };

    let table_bytes = encoded_high_table.len() + encoded_low_table.len();
    let commitments_bytes = joint_commits.len() * 32;
    let ipa_bytes = proj.projection.len() * 32 + proj.argument.len();
    let side_digest_bytes = openings.len() * 64;

    let vo = MarsJointRerankVo {
        codec,
        docs: openings,
        refined: refined_openings,
        encoded_high_table,
        encoded_low_table,
        joint_projection: Some(proj),
    };
    let bill = RerankBill {
        mode_name: "MarsJoint".into(),
        n_docs: candidates.len(),
        total_tokens: n_tok,
        n_blocks: joint_commits.len(),
        refined_docs: refined_indices.len(),
        table_bytes,
        meta_bytes,
        commitments_bytes,
        ipa_bytes,
        raw_payload_bytes: 0,
        side_digest_bytes,
        material_bytes: table_bytes
            + meta_bytes
            + commitments_bytes
            + ipa_bytes
            + side_digest_bytes,
        total_wire_bytes: WireRef::MarsJoint(&vo).bytes()?,
        prove_ns: t0.elapsed().as_nanos() as u64,
        verify_ns: 0,
    };
    Ok((vo, bill))
}

pub fn verify_mars_joint_rerank(
    spec: &QuantizedSpec,
    q: &QuantizedQuery,
    expected_new_ids: &[u32],
    top_k: usize,
    vo: &MarsJointRerankVo,
) -> QuantResult<RerankOutcome> {
    let t0 = Instant::now();
    spec.validate()?;
    if !spec.mars_enabled {
        return Err(QuantError::InvalidSpec(
            "verify_mars_joint_rerank requires spec.mars_enabled == true".into(),
        ));
    }
    let h = spec.block_height;
    let d = spec.d;

    if vo.docs.len() != expected_new_ids.len() {
        return Err(QuantError::VerificationFailed(
            "MarsJointRerankVo doc count mismatch".into(),
        ));
    }
    if vo.docs.is_empty() {
        return Ok(RerankOutcome {
            ranked: Vec::new(),
            top_k: Vec::new(),
            rerank_digests: BTreeMap::new(),
            bill: RerankBill {
                mode_name: "MarsJoint".into(),
                total_wire_bytes: WireRef::MarsJoint(vo).bytes()?,
                verify_ns: t0.elapsed().as_nanos() as u64,
                ..RerankBill::default()
            },
        });
    }

    let proj = vo
        .joint_projection
        .as_ref()
        .ok_or_else(|| QuantError::MalformedVo("missing MARS joint IPA".into()))?;

    let mut new_ids = Vec::with_capacity(vo.docs.len());
    let mut orig_ids = Vec::with_capacity(vo.docs.len());
    let mut doc_lens = Vec::with_capacity(vo.docs.len());
    let mut doc_offsets = Vec::with_capacity(vo.docs.len() + 1);
    doc_offsets.push(0usize);
    let mut f5_all = Vec::new();
    let mut err5_all = Vec::new();
    let mut joint_doc_ids = Vec::with_capacity(vo.docs.len() + vo.refined.len());
    let mut joint_doc_lens = Vec::with_capacity(vo.docs.len() + vo.refined.len());
    let mut joint_commits = Vec::new();
    let mut joint_table_blocks = Vec::new();

    for (i, doc) in vo.docs.iter().enumerate() {
        if doc.new_doc_id != expected_new_ids[i] {
            return Err(QuantError::VerificationFailed(
                "MarsJointRerankVo doc id mismatch".into(),
            ));
        }
        let len = usize::from(doc.token_count);
        if len == 0 || doc.block_commitments.len() != len.div_ceil(h) {
            return Err(QuantError::MalformedVo(
                "invalid MARS high-plane doc opening".into(),
            ));
        }
        validate_token_metadata(spec.carrier, true, len, &doc.meta1_bits, &doc.meta2_bits)?;
        let base = *doc_offsets.last().unwrap();
        let mut off = 0usize;
        while off < len {
            let blen = h.min(len - off);
            joint_table_blocks.push(TableBlock {
                len: blen,
                global_tok_offset: base + off,
            });
            off += blen;
        }
        new_ids.push(doc.new_doc_id);
        orig_ids.push(doc.orig_doc_id);
        doc_lens.push(len);
        doc_offsets.push(base + len);
        f5_all.extend_from_slice(&doc.meta1_bits);
        err5_all.extend_from_slice(&doc.meta2_bits);
        joint_doc_ids.push(doc.orig_doc_id);
        joint_doc_lens.push(len);
        joint_commits.extend_from_slice(&doc.block_commitments);
    }
    let n_tok = *doc_offsets.last().unwrap();

    // Decode high-plane score table and deterministically replay MARS §6.3 shared-winner predicate!
    let parents = token_parents(&q.coords_i32, q.m, d);
    let y_high =
        decode_score_table(&vo.encoded_high_table, q.m, n_tok, &parents, vo.codec)?;

    let (expected_refined, scores5) = mars_select_shared_winner_refinement(
        &y_high,
        q,
        &doc_lens,
        &doc_offsets,
        &f5_all,
        &err5_all,
        top_k,
        spec.mars_z_sigma(),
    )?;

    let claimed_refined: Vec<usize> = vo.refined.iter().map(|r| r.cand_index as usize).collect();
    if claimed_refined != expected_refined {
        return Err(QuantError::VerificationFailed(format!(
            "MARS §6.3 shared-winner refinement set mismatch: claimed {} docs vs expected {} docs",
            claimed_refined.len(),
            expected_refined.len()
        )));
    }

    // Validate refined low-plane openings and assemble joint blocks.
    let mut ref_offsets = Vec::with_capacity(vo.refined.len() + 1);
    ref_offsets.push(0usize);
    let mut ref_f9_slices: Vec<&[u32]> = Vec::with_capacity(vo.refined.len());
    let mut refined_low_side_by_di: BTreeMap<usize, Hash> = BTreeMap::new();
    let mut ref_meta_bytes = 0usize;

    for r in &vo.refined {
        let di = r.cand_index as usize;
        let doc = &vo.docs[di];
        let len = usize::from(doc.token_count);
        if r.low_block_commitments.len() != len.div_ceil(h) || r.low_f9_bits.len() != len {
            return Err(QuantError::MalformedVo(
                "invalid MARS refined low opening lengths".into(),
            ));
        }
        for &b in &r.low_f9_bits {
            let v = f32::from_bits(b);
            if !v.is_finite() || v < 0.0 {
                return Err(QuantError::InvalidMetadata("invalid MARS f9 metadata".into()));
            }
        }
        let base_l = *ref_offsets.last().unwrap();
        let mut off = 0usize;
        while off < len {
            let blen = h.min(len - off);
            joint_table_blocks.push(TableBlock {
                len: blen,
                global_tok_offset: n_tok + base_l + off,
            });
            off += blen;
        }
        ref_offsets.push(base_l + len);
        ref_f9_slices.push(&r.low_f9_bits);
        ref_meta_bytes += len * 4;
        joint_doc_ids.push(doc.orig_doc_id);
        joint_doc_lens.push(len);
        joint_commits.extend_from_slice(&r.low_block_commitments);

        let lch = hash_block_commitments(
            b"gem.v2.rerank.lblk.v1",
            doc.orig_doc_id,
            doc.token_count,
            h,
            &r.low_block_commitments,
        );
        let lmh = hash_u32_meta(b"gem.v2.rerank.lm.v1", &r.low_f9_bits);
        refined_low_side_by_di.insert(di, hash_low_side(lch, lmh));
    }
    let ref_tok = *ref_offsets.last().unwrap();
    let y_low = if ref_tok > 0 {
        decode_score_table(&vo.encoded_low_table, q.m, ref_tok, &parents, vo.codec)?
    } else {
        if !vo.encoded_low_table.is_empty() {
            return Err(QuantError::MalformedVo(
                "non-empty low table for 0 refined docs".into(),
            ));
        }
        Vec::new()
    };

    // Recompute dual-binding `r_u` for every candidate doc (combining high + low commitments!).
    let digests_vec: Vec<(u32, Hash)> = vo
        .docs
        .par_iter()
        .enumerate()
        .map(|(di, doc)| {
            let bch = hash_block_commitments(
                b"gem.v2.rerank.blk.v1",
                doc.orig_doc_id,
                doc.token_count,
                h,
                &doc.block_commitments,
            );
            let m1h = hash_u32_meta(b"gem.v2.rerank.m1.v1", &doc.meta1_bits);
            let m2h = hash_u32_meta(b"gem.v2.rerank.m2.v1", &doc.meta2_bits);
            let lsh = refined_low_side_by_di
                .get(&di)
                .copied()
                .unwrap_or(doc.low_side_hash);
            let bsh = hash_block_side(bch, lsh, m1h, m2h);
            let du = compute_dual_rerank_digest(
                spec,
                doc.orig_doc_id,
                doc.token_count,
                doc.raw_payload_hash,
                bsh,
            );
            (doc.new_doc_id, du)
        })
        .collect();
    let rerank_digests: BTreeMap<u32, Hash> = digests_vec.into_iter().collect();

    // Verify Joint Single-IPA!
    let joint_width = n_tok + ref_tok;
    let mut y_joint = vec![0i32; q.m * joint_width];
    for qi in 0..q.m {
        y_joint[qi * joint_width..qi * joint_width + n_tok]
            .copy_from_slice(&y_high[qi * n_tok..(qi + 1) * n_tok]);
        if ref_tok > 0 {
            y_joint[qi * joint_width + n_tok..(qi + 1) * joint_width]
                .copy_from_slice(&y_low[qi * ref_tok..(qi + 1) * ref_tok]);
        }
    }

    prepare_projection_generators_v1(h * d)?;
    let points: Vec<RistrettoPoint> = joint_commits
        .par_iter()
        .map(|&c| Ok(canonical_point_v1(c)?))
        .collect::<QuantResult<Vec<_>>>()?;

    let binding = compute_statement_binding(
        spec,
        MARS_JOINT_PROFILE,
        q,
        &joint_doc_ids,
        &joint_doc_lens,
        &joint_commits,
        &y_joint,
    );
    let weights = derive_power_weights(MARS_JOINT_PROFILE, binding, joint_table_blocks.len())?;
    let agg_commit = aggregate_commitments_fast(&points, &weights)?;
    let agg_table =
        fold_table_power(&y_joint, q.m, joint_width, &joint_table_blocks, h, &weights);

    let ctx = ProjectionContextV1 {
        binding,
        stage: ProjectionStageV1::Reranking,
        rows: h,
        columns: d,
        commitment: agg_commit,
    };
    let (verified_proj, _) = verify_projection_with_profile_v1(MARS_JOINT_PROFILE, &ctx, proj)?;
    verify_aggregated_freivalds_v1(&q.coords_i16, &agg_table, d, &verified_proj)?;

    let ranked = compute_mars_final_ranking(
        &y_high,
        &y_low,
        q,
        &new_ids,
        &orig_ids,
        &doc_lens,
        &doc_offsets,
        &scores5,
        &expected_refined,
        &ref_offsets,
        &ref_f9_slices,
    );
    let top = ranked.iter().take(top_k).copied().collect();

    let table_bytes = vo.encoded_high_table.len() + vo.encoded_low_table.len();
    let meta_bytes = (f5_all.len() + err5_all.len()) * 4 + ref_meta_bytes;
    let commitments_bytes = joint_commits.len() * 32;
    let ipa_bytes = proj.projection.len() * 32 + proj.argument.len();
    let side_digest_bytes = vo.docs.len() * 64;

    let bill = RerankBill {
        mode_name: "MarsJoint".into(),
        n_docs: vo.docs.len(),
        total_tokens: n_tok,
        n_blocks: joint_commits.len(),
        refined_docs: vo.refined.len(),
        table_bytes,
        meta_bytes,
        commitments_bytes,
        ipa_bytes,
        raw_payload_bytes: 0,
        side_digest_bytes,
        material_bytes: table_bytes
            + meta_bytes
            + commitments_bytes
            + ipa_bytes
            + side_digest_bytes,
        total_wire_bytes: WireRef::MarsJoint(vo).bytes()?,
        prove_ns: 0,
        verify_ns: t0.elapsed().as_nanos() as u64,
    };

    Ok(RerankOutcome {
        ranked,
        top_k: top,
        rerank_digests,
        bill,
    })
}
