//! Comprehensive bit-exact parity, TQ4 online LUT folding, MARS Joint Single-IPA,
//! adaptive selector, and 12-attack cryptographic tampering tests for `gem-quantized-maxsim`.

use std::collections::BTreeMap;

use curve25519_dalek::scalar::Scalar;
use gem_core::Hash;
use gem_matrix_proof::{
    ProjectionContextV1, ProjectionStageV1, canonical_point_v1, commit_scalars_v1,
    prepare_projection_generators_v1, prove_projection_with_profile_v1, scalar_i64_v1,
};
use rand::rngs::OsRng;

use crate::adaptive::{RerankExecMode, RerankPolicy, prove_rerank, select_rerank_mode, verify_rerank_vo};
use crate::block_proto::{
    BlockRef, aggregate_commitments_fast, compute_statement_binding, derive_power_weights,
    fold_doc_witnesses_power, prove_block_rerank, prove_mars_joint_rerank, prove_raw_rerank,
    verify_block_rerank, verify_mars_joint_rerank, verify_raw_rerank,
};
use crate::carrier::{
    CarrierKind, DocWitness, QuantizedCorpus, QuantizedSpec, QueryPrecision, quantize_query,
    tq4_i10_lut, unpack_u4_row,
};
use crate::codec::TableCodec;
use crate::fwht::FwhtRotator;
use crate::simd::verify_avx2_vs_scalar_exact;

fn make_unit_docs_f32(n_docs: usize, d: usize) -> Vec<(u32, u16, Vec<f32>)> {
    let mut out = Vec::with_capacity(n_docs);
    for doc_id in 0..n_docs {
        // Variable non-power-of-two token counts (e.g., 5..19) to exercise tail zero-padding!
        let tc = (5 + (doc_id * 7) % 15) as u16;
        let mut coords = Vec::with_capacity(usize::from(tc) * d);
        for t in 0..usize::from(tc) {
            let mut row = vec![0.0f32; d];
            let mut norm_sq = 0.0f64;
            for j in 0..d {
                let phase = ((doc_id * 131 + t * 37 + j * 17) as f64) * 0.13;
                let v = (phase.sin() * 0.7 + (phase * 0.37).cos() * 0.3) as f32;
                row[j] = v;
                norm_sq += f64::from(v) * f64::from(v);
            }
            let inv = (1.0 / norm_sq.sqrt().max(1e-9)) as f32;
            for x in &mut row {
                *x *= inv;
            }
            coords.extend_from_slice(&row);
        }
        out.push((doc_id as u32, tc, coords));
    }
    out
}

fn make_unit_query_f32(m: usize, d: usize) -> Vec<f32> {
    let mut coords = Vec::with_capacity(m * d);
    for qi in 0..m {
        let mut row = vec![0.0f32; d];
        let mut norm_sq = 0.0f64;
        for j in 0..d {
            let phase = ((qi * 53 + j * 19 + 7) as f64) * 0.11;
            let v = (phase.cos() * 0.8 - (phase * 0.41).sin() * 0.2) as f32;
            row[j] = v;
            norm_sq += f64::from(v) * f64::from(v);
        }
        let inv = (1.0 / norm_sq.sqrt().max(1e-9)) as f32;
        for x in &mut row {
            *x *= inv;
        }
        coords.extend_from_slice(&row);
    }
    coords
}

#[test]
fn avx2_kernels_and_fwht_orthogonality_are_exact() {
    verify_avx2_vs_scalar_exact().expect("AVX2 vs scalar mismatch");

    let d = 128usize;
    let rot = FwhtRotator::new([0x5Au8; 32], d, 3).unwrap();
    let x: Vec<f64> = (0..d).map(|j| ((j as f64) * 0.19).sin()).collect();
    let y: Vec<f64> = (0..d).map(|j| ((j as f64) * 0.31).cos()).collect();
    let mut rx = vec![0.0; d];
    let mut ry = vec![0.0; d];
    rot.rotate_vec(&x, &mut rx);
    rot.rotate_vec(&y, &mut ry);

    let dot_orig: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
    let dot_rot: f64 = rx.iter().zip(&ry).map(|(a, b)| a * b).sum();
    assert!((dot_orig - dot_rot).abs() < 1e-11, "FWHT dot drift: {} vs {}", dot_orig, dot_rot);

    let nx: f64 = x.iter().map(|a| a * a).sum();
    let nrx: f64 = rx.iter().map(|a| a * a).sum();
    assert!((nx - nrx).abs() < 1e-11, "FWHT norm drift: {} vs {}", nx, nrx);
}

#[test]
fn all_seven_carriers_raw_block_bit_exact_and_dual_binding_identical() {
    let d = 32usize;
    let h = 8usize;
    let m = 6usize;
    let docs_f32 = make_unit_docs_f32(10, d);
    let q_f32 = make_unit_query_f32(m, d);
    // Simulate relabeled new_doc_id -> orig_doc_id mapping (strictly ascending new_doc_id).
    let candidates: Vec<(u32, u32)> = vec![(0, 4), (2, 1), (3, 7), (5, 0), (8, 9), (9, 3)];
    let expected_new_ids: Vec<u32> = candidates.iter().map(|x| x.0).collect();

    for carrier in CarrierKind::ALL {
        let spec = QuantizedSpec::new(carrier, d, Some(h), None, [0x42u8; 32], false, 0.0).unwrap();
        let corpus = QuantizedCorpus::build_from_f32(spec.clone(), &docs_f32).unwrap();
        let q = quantize_query(&q_f32, m, &spec).unwrap();

        let (raw_vo, _) = prove_raw_rerank(&corpus, &candidates).unwrap();
        let raw_out = verify_raw_rerank(&spec, &q, &expected_new_ids, 4, &raw_vo).unwrap();

        for codec in [
            TableCodec::RawI32,
            TableCodec::PackedI16OrI32,
            TableCodec::ZigzagVarint,
            TableCodec::PredictedVarint,
        ] {
            let (blk_vo, _) = prove_block_rerank(&corpus, &q, &candidates, codec).unwrap();
            let blk_out = verify_block_rerank(&spec, &q, &expected_new_ids, 4, &blk_vo).unwrap();

            assert_eq!(raw_out.ranked.len(), blk_out.ranked.len());
            for (r, b) in raw_out.ranked.iter().zip(&blk_out.ranked) {
                assert_eq!(r.0, b.0, "{} new_id mismatch", carrier.name());
                assert_eq!(r.1, b.1, "{} orig_id mismatch", carrier.name());
                assert_eq!(
                    r.2.to_bits(),
                    b.2.to_bits(),
                    "{} ({:?}) Raw vs Block score NOT bit-exact: {} vs {}",
                    carrier.name(),
                    codec,
                    r.2,
                    b.2
                );
            }
            // Dual-binding r_u digests MUST match corpus digests AND match across Raw and Block!
            assert_eq!(raw_out.rerank_digests, blk_out.rerank_digests);
            for &(new_id, orig_id) in &candidates {
                assert_eq!(
                    blk_out.rerank_digests[&new_id],
                    corpus.rerank_digests[orig_id as usize],
                    "{} dual-binding r_u mismatch",
                    carrier.name()
                );
            }
        }
    }
}

#[test]
fn tq4_zero_expansion_online_nibble_lut_folding_equals_preexpanded_i16() {
    let d = 32usize;
    let h = 8usize;
    let docs_f32 = make_unit_docs_f32(6, d);
    let spec = QuantizedSpec::new(
        CarrierKind::Q3Tq4LutI10,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x11u8; 32],
        false,
        0.0,
    )
    .unwrap();
    let corpus = QuantizedCorpus::build_from_f32(spec, &docs_f32).unwrap();

    // Build equivalent pre-expanded i16 witnesses for every doc.
    let expanded_witnesses: Vec<DocWitness> = corpus
        .docs
        .iter()
        .map(|doc| match &doc.witness {
            DocWitness::Tq4Packed { packed, lut } => {
                let n_tok = usize::from(doc.token_count);
                let mut u4 = vec![0u8; n_tok * d];
                unpack_u4_row(packed, &mut u4);
                let i16s: Vec<i16> = u4.iter().map(|&k| lut[k as usize]).collect();
                DocWitness::I16(i16s)
            }
            _ => unreachable!(),
        })
        .collect();

    let mut packed_blocks = Vec::new();
    let mut expanded_blocks = Vec::new();
    let mut g_off = 0usize;
    for (di, doc) in corpus.docs.iter().enumerate() {
        let n_tok = usize::from(doc.token_count);
        let mut off = 0usize;
        while off < n_tok {
            let len = h.min(n_tok - off);
            packed_blocks.push(BlockRef {
                witness: &doc.witness,
                doc_tok_offset: off,
                len,
                global_tok_offset: g_off + off,
            });
            expanded_blocks.push(BlockRef {
                witness: &expanded_witnesses[di],
                doc_tok_offset: off,
                len,
                global_tok_offset: g_off + off,
            });
            off += len;
        }
        g_off += n_tok;
    }

    let ws = derive_power_weights("tq4_check", [0x99u8; 32], packed_blocks.len()).unwrap();
    let folded_otf = fold_doc_witnesses_power(&packed_blocks, h, d, &ws);
    let folded_exp = fold_doc_witnesses_power(&expanded_blocks, h, d, &ws);
    assert_eq!(folded_otf, folded_exp, "TQ4 online nibble LUT folding != pre-expanded i16!");
}

#[test]
fn mars_progressive_joint_single_ipa_roundtrip_and_dual_binding() {
    let d = 32usize;
    let h = 8usize;
    let m = 6usize;
    let docs_f32 = make_unit_docs_f32(14, d);
    let q_f32 = make_unit_query_f32(m, d);
    let candidates: Vec<(u32, u32)> = (0..12u32).map(|i| (i * 2, i)).collect();
    let expected_new_ids: Vec<u32> = candidates.iter().map(|x| x.0).collect();

    let spec = QuantizedSpec::new(
        CarrierKind::Q2aRaBitQ5Packed,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x77u8; 32],
        true,
        1.5,
    )
    .unwrap();
    let corpus = QuantizedCorpus::build_from_f32(spec.clone(), &docs_f32).unwrap();
    let q = quantize_query(&q_f32, m, &spec).unwrap();

    let (mars_vo, p_bill) =
        prove_mars_joint_rerank(&corpus, &q, &candidates, 4, TableCodec::PredictedVarint).unwrap();
    assert!(p_bill.refined_docs >= 1);
    let out = verify_mars_joint_rerank(&spec, &q, &expected_new_ids, 4, &mars_vo).unwrap();
    assert_eq!(out.top_k.len(), 4);
    for &(new_id, orig_id) in &candidates {
        assert_eq!(
            out.rerank_digests[&new_id],
            corpus.rerank_digests[orig_id as usize],
            "MARS joint dual-binding r_u mismatch"
        );
    }

    // Also test unified prove_rerank / verify_rerank_vo dispatcher.
    let (vo_dyn, _, dec) = prove_rerank(
        &corpus,
        &q,
        &candidates,
        4,
        TableCodec::PredictedVarint,
        RerankPolicy::ForceBlock,
    )
    .unwrap();
    assert_eq!(dec.chosen, RerankExecMode::MarsJoint);
    let out_dyn = verify_rerank_vo(&spec, &q, &expected_new_ids, 4, &vo_dyn).unwrap();
    assert_eq!(out_dyn.ranked, out.ranked);
}

#[test]
fn adaptive_selector_matches_audited_operating_regimes_and_rejects_unsafe_tq4() {
    // 1. 1024d |R|=1024 (~85,000 tokens, h=16, m=16) @ 300 Mbps, 16c -> MUST choose Block for Q0..Q3!
    for carrier in [
        CarrierKind::Q0Fp16,
        CarrierKind::Q1Rsq8Sym,
        CarrierKind::Q2bRaBitQ9Packed,
        CarrierKind::Q2aRaBitQ5Packed,
        CarrierKind::Q3Tq4LutI10,
    ] {
        let spec = QuantizedSpec::new(carrier, 1024, Some(16), None, [1u8; 32], false, 0.0).unwrap();
        let dec = select_rerank_mode(&spec, 16, 85_000, 5_800, 300.0, 16);
        assert_eq!(
            dec.chosen,
            RerankExecMode::Block,
            "1024d {} @300M should choose Block (net_saved={:.0}, xfer={:.1}ms, cpu={:.1}ms)",
            carrier.name(),
            dec.predicted_net_bytes_saved,
            dec.predicted_xfer_gain_ms,
            dec.predicted_cpu_overhead_ms
        );
    }

    // 2. 128d TQ4 4-bit @ m=32 -> byte inversion, MUST choose Raw!
    let spec_128_tq4 =
        QuantizedSpec::new(CarrierKind::Q3Tq4LutI10, 128, Some(32), None, [1u8; 32], false, 0.0)
            .unwrap();
    assert_eq!(
        select_rerank_mode(&spec_128_tq4, 32, 80_000, 3_000, 300.0, 16).chosen,
        RerankExecMode::Raw
    );

    // 3. 128d small shortlist (|R|=100, ~7,000 tokens, RSQ8, m=32) @ 300 Mbps -> MUST choose Raw!
    let spec_128_rsq8 =
        QuantizedSpec::new(CarrierKind::Q1Rsq8Sym, 128, Some(32), None, [1u8; 32], false, 0.0)
            .unwrap();
    assert_eq!(
        select_rerank_mode(&spec_128_rsq8, 32, 7_000, 300, 300.0, 16).chosen,
        RerankExecMode::Raw
    );

    // 4. 10 Gbps datacenter LAN -> MUST choose Raw even at 1024d RSQ8!
    let spec_1024_rsq8 =
        QuantizedSpec::new(CarrierKind::Q1Rsq8Sym, 1024, Some(16), None, [1u8; 32], false, 0.0)
            .unwrap();
    assert_eq!(
        select_rerank_mode(&spec_1024_rsq8, 32, 85_000, 5_800, 10_000.0, 16).chosen,
        RerankExecMode::Raw
    );

    // 5. Safety guard: TQ4_i10 + q_i16 at d=128 MUST be rejected by QuantizedSpec::validate()!
    assert!(
        QuantizedSpec::new(
            CarrierKind::Q3Tq4LutI10,
            128,
            Some(32),
            Some(QueryPrecision::I16Fixed32767),
            [1u8; 32],
            false,
            0.0,
        )
        .is_err()
    );
}

#[test]
fn twelve_negative_cryptographic_tampering_attacks_all_rejected() {
    let d = 32usize;
    let h = 8usize;
    let m = 4usize;
    let docs_f32 = make_unit_docs_f32(8, d);
    let q_f32 = make_unit_query_f32(m, d);
    let candidates: Vec<(u32, u32)> = (0..6u32).map(|i| (i, i)).collect();
    let expected_ids: Vec<u32> = (0..6u32).collect();

    // Shared RSQ8-Sym baseline
    let spec = QuantizedSpec::new(
        CarrierKind::Q1Rsq8Sym,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x33u8; 32],
        false,
        0.0,
    )
    .unwrap();
    let corpus = QuantizedCorpus::build_from_f32(spec.clone(), &docs_f32).unwrap();
    let q = quantize_query(&q_f32, m, &spec).unwrap();
    let (blk_vo, _) = prove_block_rerank(&corpus, &q, &candidates, TableCodec::RawI32).unwrap();
    let honest = verify_block_rerank(&spec, &q, &expected_ids, 3, &blk_vo).unwrap();
    let trusted_digests: BTreeMap<u32, Hash> = candidates
        .iter()
        .map(|&(nid, oid)| (nid, corpus.rerank_digests[oid as usize]))
        .collect();
    assert_eq!(honest.rerank_digests, trusted_digests);

    // Attack 01: Tamper rotation seed 1 bit (client holds different seed than prover) -> REJECTED.
    let mut bad_seed = spec.fwht_seed;
    bad_seed[0] ^= 0x01;
    let bad_spec = QuantizedSpec::new(
        CarrierKind::Q1Rsq8Sym,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        bad_seed,
        false,
        0.0,
    )
    .unwrap();
    let bad_q = quantize_query(&q_f32, m, &bad_spec).unwrap();
    assert!(verify_block_rerank(&bad_spec, &bad_q, &expected_ids, 3, &blk_vo).is_err());

    // Attack 02: Tamper single-token scale alpha_0 *= 1.5 without touching block commits or IPA ->
    // recomputed dual-binding r_u MUST differ from ADS-trusted r_u!
    let mut vo_bad_alpha = blk_vo.clone();
    let old_a = f32::from_bits(vo_bad_alpha.docs[0].meta1_bits[0]);
    vo_bad_alpha.docs[0].meta1_bits[0] = (old_a * 1.5).to_bits();
    let out_bad_alpha = verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_bad_alpha).unwrap();
    assert_ne!(
        out_bad_alpha.rerank_digests[&0], trusted_digests[&0],
        "Attack 02: tampered alpha_0 must break r_u leaf binding!"
    );

    // Attack 03: Tamper asymmetric zero point z_0 += 0.05 -> recomputed r_u MUST break!
    let spec_asym = QuantizedSpec::new(
        CarrierKind::Q1Rsq8Asym,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x33u8; 32],
        false,
        0.0,
    )
    .unwrap();
    let corpus_asym = QuantizedCorpus::build_from_f32(spec_asym.clone(), &docs_f32).unwrap();
    let q_asym = quantize_query(&q_f32, m, &spec_asym).unwrap();
    let (mut vo_asym, _) =
        prove_block_rerank(&corpus_asym, &q_asym, &candidates, TableCodec::RawI32).unwrap();
    let old_z = f32::from_bits(vo_asym.docs[0].meta2_bits[0]);
    vo_asym.docs[0].meta2_bits[0] = (old_z + 0.05).to_bits();
    let out_asym = verify_block_rerank(&spec_asym, &q_asym, &expected_ids, 3, &vo_asym).unwrap();
    assert_ne!(
        out_asym.rerank_digests[&0], corpus_asym.rerank_digests[0],
        "Attack 03: tampered z_0 must break r_u leaf binding!"
    );

    // Attack 04: Tamper Raw quantized code 1 bit -> recomputed r_u MUST break!
    let (mut raw_vo, _) = prove_raw_rerank(&corpus, &candidates).unwrap();
    raw_vo.docs[0].raw_payload[0] ^= 0x01;
    let out_raw = verify_raw_rerank(&spec, &q, &expected_ids, 3, &raw_vo).unwrap();
    assert_ne!(
        out_raw.rerank_digests[&0], trusted_digests[&0],
        "Attack 04: tampered raw code must break r_u leaf binding!"
    );

    // Attack 05: Tamper score table Y 1 bit -> rejected by Block IPA!
    let mut vo_bad_y = blk_vo.clone();
    vo_bad_y.encoded_table[0] ^= 0x01;
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_bad_y).is_err());

    // Attack 06: Active malicious prover forging Y'[0] += 1000 AND re-proving a fresh IPA ->
    // rejected by aggregated Freivalds equality!
    {
        let mut forged_vo = blk_vo.clone();
        let y0 = i32::from_le_bytes(forged_vo.encoded_table[0..4].try_into().unwrap());
        let forged_y0 = y0.wrapping_add(1000);
        forged_vo.encoded_table[0..4].copy_from_slice(&forged_y0.to_le_bytes());

        // Rebuild full table, statement binding, and fresh honest-witness IPA for forged Y'!
        let total_tok: usize = forged_vo.docs.iter().map(|x| usize::from(x.token_count)).sum();
        let mut forged_table = vec![0i32; m * total_tok];
        for (dst, b) in forged_table
            .iter_mut()
            .zip(forged_vo.encoded_table.chunks_exact(4))
        {
            *dst = i32::from_le_bytes(b.try_into().unwrap());
        }
        let orig_ids: Vec<u32> = forged_vo.docs.iter().map(|x| x.orig_doc_id).collect();
        let doc_lens: Vec<usize> = forged_vo.docs.iter().map(|x| usize::from(x.token_count)).collect();
        let mut all_commits = Vec::new();
        let mut all_points = Vec::new();
        let mut block_refs = Vec::new();
        let mut g_off = 0usize;
        for doc_open in &forged_vo.docs {
            let cdoc = &corpus.docs[doc_open.orig_doc_id as usize];
            let n_tok = usize::from(cdoc.token_count);
            let mut off = 0usize;
            while off < n_tok {
                let len = h.min(n_tok - off);
                block_refs.push(BlockRef {
                    witness: &cdoc.witness,
                    doc_tok_offset: off,
                    len,
                    global_tok_offset: g_off + off,
                });
                off += len;
            }
            all_commits.extend_from_slice(&cdoc.block_commitments);
            all_points.extend_from_slice(&cdoc.block_points);
            g_off += n_tok;
        }
        let profile = spec.carrier.name();
        let binding = compute_statement_binding(
            &spec,
            profile,
            &q,
            &orig_ids,
            &doc_lens,
            &all_commits,
            &forged_table,
        );
        let ws = derive_power_weights(profile, binding, block_refs.len()).unwrap();
        let agg_c = aggregate_commitments_fast(&all_points, &ws).unwrap();
        let agg_w = fold_doc_witnesses_power(&block_refs, h, d, &ws);
        prepare_projection_generators_v1(h * d).unwrap();
        let ctx = ProjectionContextV1 {
            binding,
            stage: ProjectionStageV1::Reranking,
            rows: h,
            columns: d,
            commitment: agg_c,
        };
        let (forged_proj, _) =
            prove_projection_with_profile_v1(profile, &ctx, &agg_w, &mut OsRng).unwrap();
        forged_vo.projection = Some(forged_proj);

        assert!(
            verify_block_rerank(&spec, &q, &expected_ids, 3, &forged_vo).is_err(),
            "Attack 06: forged Y' with re-proved IPA MUST fail Freivalds!"
        );
    }

    // Attack 07: Tamper TQ4 LUT digest 1 bit -> rejected by spec.validate()!
    let mut bad_tq4_spec = QuantizedSpec::new(
        CarrierKind::Q3Tq4LutI10,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x33u8; 32],
        false,
        0.0,
    )
    .unwrap();
    bad_tq4_spec.lut_digest[0] ^= 0x01;
    assert!(bad_tq4_spec.validate().is_err());

    // Attack 08a & 08b: All-negative scores + non-multiple block length (len = 5, h = 8, 3 padded tail rows):
    // Honest run MUST return negative score (< 0.0) AND malicious non-zero tail-slot commitment MUST fail!
    {
        // Construct doc with all vectors equal to -query[0], so all dot products are strictly negative!
        let neg_doc_coords: Vec<f32> = (0..5)
            .flat_map(|_| q_f32[0..d].iter().map(|&x| -x))
            .collect();
        let neg_corpus =
            QuantizedCorpus::build_from_f32(spec.clone(), &[(0, 5, neg_doc_coords)]).unwrap();
        let q1 = quantize_query(&q_f32[0..d], 1, &spec).unwrap();
        let (neg_vo, _) = prove_block_rerank(&neg_corpus, &q1, &[(0, 0)], TableCodec::RawI32).unwrap();
        let neg_out = verify_block_rerank(&spec, &q1, &[0], 1, &neg_vo).unwrap();
        assert!(
            neg_out.top_k[0].2 < -0.5,
            "Attack 08a: all-negative score {} must NOT be corrupted to 0 by padded tail rows!",
            neg_out.top_k[0].2
        );

        // Attack 08b: Maliciously commit non-zero garbage in padded tail row 5 (while claiming token_count = 5)
        // and re-prove IPA -> MUST fail Freivalds because verifier folds padded row 5 as 0!
        let mut bad_scalars = vec![Scalar::ZERO; h * d];
        if let DocWitness::I8(ref data) = neg_corpus.docs[0].witness {
            for i in 0..5 * d {
                bad_scalars[i] = scalar_i64_v1(i64::from(data[i]));
            }
        }
        // Inject non-zero garbage into padded row 5!
        for j in 0..d {
            bad_scalars[5 * d + j] = scalar_i64_v1(100);
        }
        let bad_commit = commit_scalars_v1(&bad_scalars).unwrap();
        let bad_pt = canonical_point_v1(bad_commit).unwrap();
        let mut bad_tail_vo = neg_vo.clone();
        bad_tail_vo.docs[0].block_commitments[0] = bad_commit;
        let table: Vec<i32> = bad_tail_vo
            .encoded_table
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let binding = compute_statement_binding(
            &spec,
            spec.carrier.name(),
            &q1,
            &[0],
            &[5],
            &[bad_commit],
            &table,
        );
        let ctx = ProjectionContextV1 {
            binding,
            stage: ProjectionStageV1::Reranking,
            rows: h,
            columns: d,
            commitment: bad_pt.compress().to_bytes(),
        };
        let (bad_proj, _) =
            prove_projection_with_profile_v1(spec.carrier.name(), &ctx, &bad_scalars, &mut OsRng)
                .unwrap();
        bad_tail_vo.projection = Some(bad_proj);
        assert!(
            verify_block_rerank(&spec, &q1, &[0], 1, &bad_tail_vo).is_err(),
            "Attack 08b: non-zero padded tail row MUST be rejected!"
        );
    }

    // Attack 09: Inject NaN and negative scale metadata -> rejected immediately!
    let mut vo_nan = blk_vo.clone();
    vo_nan.docs[0].meta1_bits[0] = f32::NAN.to_bits();
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_nan).is_err());
    let mut vo_neg = blk_vo.clone();
    vo_neg.docs[0].meta1_bits[0] = (-0.5f32).to_bits();
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_neg).is_err());

    // Attack 10: MARS §6.3 dropping 1 refined doc -> rejected by deterministic shared-winner replay!
    let spec_mars = QuantizedSpec::new(
        CarrierKind::Q2aRaBitQ5Packed,
        d,
        Some(h),
        Some(QueryPrecision::I8Uniform),
        [0x55u8; 32],
        true,
        2.0,
    )
    .unwrap();
    let corpus_mars = QuantizedCorpus::build_from_f32(spec_mars.clone(), &docs_f32).unwrap();
    let q_mars = quantize_query(&q_f32, m, &spec_mars).unwrap();
    let (mut mars_vo, _) =
        prove_mars_joint_rerank(&corpus_mars, &q_mars, &candidates, 3, TableCodec::RawI32)
            .unwrap();
    assert!(!mars_vo.refined.is_empty());
    mars_vo.refined.pop();
    assert!(verify_mars_joint_rerank(&spec_mars, &q_mars, &expected_ids, 3, &mars_vo).is_err());

    // Attack 11: Tampering block commitment 1 bit -> rejected!
    let mut vo_bad_c = blk_vo.clone();
    vo_bad_c.docs[0].block_commitments[0][0] ^= 0x01;
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_bad_c).is_err());

    // Attack 12: Dropping a block commitment / swapping candidate order -> rejected!
    let mut vo_drop_c = blk_vo.clone();
    vo_drop_c.docs[0].block_commitments.pop();
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_drop_c).is_err());
    let mut vo_swap = blk_vo.clone();
    vo_swap.docs.swap(0, 1);
    assert!(verify_block_rerank(&spec, &q, &expected_ids, 3, &vo_swap).is_err());

    // Extra sanity check: canonical TQ4 LUT has exact expected length & symmetry.
    let lut = tq4_i10_lut();
    for k in 0..8 {
        assert_eq!(lut[k], -lut[15 - k]);
    }
}
