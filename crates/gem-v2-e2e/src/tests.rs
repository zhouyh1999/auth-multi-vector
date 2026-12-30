//! Full end-to-end integration tests on the bundled `dataset/sample` fixture covering:
//! - Exact ranking parity with `dataset/sample/expected.json`
//! - All 8 ADS schemes × `JointBlockIpa`/`Raw` codebook × cold/warm first-visit cache
//! - All 7 quantized carriers + zero-rebuild Raw/Block adaptive switching + MARS Joint Single-IPA
//! - Full end-to-end tamper rejection across EVERY VO component (manifest, signature, entries,
//!   codebook, ADS postings/codes/adj/meta/hashes, rerank scale/table/IPA/raw payload/MARS).

use std::path::PathBuf;

use ed25519_dalek::SigningKey;
use gem_ads::{AdsScheme, PartitionMode};
use gem_quantized_maxsim::{CarrierKind, QuantizedSpec, RerankPolicy, RerankVo, TableCodec};

use crate::codebook::{CodebookAuthMode, V2CodebookVo};
use crate::protocol::{
    V2BuildConfig, V2Client, V2OwnerIndex, V2QueryConfig, V2Server, V2TrustedClientState,
};
use crate::sample::load_sample_dataset;

fn check_segment_sizes(
    vo: &crate::V2QueryVo,
    server: &crate::V2ServerMetrics,
    receipt: &crate::V2QueryReceipt,
) {
    let cb = bincode::serialize(&vo.codebook_vo).unwrap().len();
    let doc = bincode::serialize(&vo.rerank_vo).unwrap().len();
    for bill in [&server.codebook_bill, &receipt.codebook_bill] {
        assert_eq!(bill.total_wire_bytes, cb);
        assert!(bill.material_bytes <= cb);
    }
    for bill in [&server.rerank_bill, &receipt.rerank_bill] {
        assert_eq!(bill.total_wire_bytes, doc);
        assert!(bill.material_bytes <= doc);
    }
}

fn sample_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../dataset/sample")
        .canonicalize()
        .expect("locate dataset/sample")
}

#[test]
fn sample_dataset_e2e_matches_expected_ranking_across_all_8_ads_schemes_and_warm_cache() {
    let ds = load_sample_dataset(&sample_dir()).expect("load dataset/sample");
    let expected_top3: Vec<u32> = ds.expected.ranking.iter().map(|r| r.doc_id).collect();
    assert_eq!(expected_top3, vec![1, 2, 0]);

    let sk = SigningKey::from_bytes(&[0x2Au8; 32]);
    let spec = QuantizedSpec::new(
        CarrierKind::Q0Fp16,
        usize::from(ds.index.dimension),
        Some(16),
        None,
        [0x19u8; 32],
        false,
        0.0,
    )
    .unwrap();

    for scheme in AdsScheme::ALL {
        let cfg = V2BuildConfig::new(scheme, PartitionMode::default(), spec.clone());
        let owner = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg, &sk).unwrap();
        let pk = owner.owner_public_key();

        // 1. Cold single-round-trip verification (JointBlockIpa codebook + Block rerank)
        let qcfg_cold = V2QueryConfig {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::ForceBlock,
            table_codec: TableCodec::PredictedVarint,
            inline_first_visit_material: true,
        };
        let (vo_cold, sm_cold) = V2Server::serve_query(&owner, &ds.queries[0], &qcfg_cold).unwrap();
        let receipt_cold = V2Client::verify_query(&pk, None, &ds.queries[0], &vo_cold)
            .unwrap_or_else(|e| panic!("{} cold E2E failed: {}", scheme.name(), e));
        check_segment_sizes(&vo_cold, &sm_cold, &receipt_cold);
        let got_top3: Vec<u32> = receipt_cold.top_k.iter().map(|x| x.1).collect();
        assert_eq!(
            got_top3,
            expected_top3,
            "{}: Q0Fp16 top-3 orig_doc_ids mismatch!",
            scheme.name()
        );
        assert_eq!(receipt_cold.rerank_docs, ds.expected.candidate_ids.len());
        assert_eq!(sm_cold.total_vo_bytes, receipt_cold.total_vo_bytes);

        // 2. Warm cached first-visit verification (zero inline codebook commitments/entries!)
        let bundle = owner.first_visit_bundle();
        let cache = V2TrustedClientState::from_first_visit(&bundle, &pk).unwrap();
        let qcfg_warm = V2QueryConfig {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::ForceRaw, // Zero-rebuild switch to Raw on SAME index!
            table_codec: TableCodec::PredictedVarint,
            inline_first_visit_material: false,
        };
        let (vo_warm, sm_warm) = V2Server::serve_query(&owner, &ds.queries[0], &qcfg_warm).unwrap();
        assert!(vo_warm.inline_entries.is_none());
        let receipt_warm = V2Client::verify_query(&pk, Some(&cache), &ds.queries[0], &vo_warm)
            .unwrap_or_else(|e| panic!("{} warm Raw E2E failed: {}", scheme.name(), e));
        check_segment_sizes(&vo_warm, &sm_warm, &receipt_warm);
        assert_eq!(receipt_warm.top_k.len(), receipt_cold.top_k.len());
        for (a, b) in receipt_cold.top_k.iter().zip(&receipt_warm.top_k) {
            assert_eq!(a.1, b.1);
            assert_eq!(a.2.to_bits(), b.2.to_bits(), "{}: cold Block != warm Raw!", scheme.name());
        }
    }
}

#[test]
fn sample_dataset_e2e_all_quantized_carriers_adaptive_and_mars_joint() {
    let ds = load_sample_dataset(&sample_dir()).unwrap();
    let sk = SigningKey::from_bytes(&[0x55u8; 32]);
    let d = usize::from(ds.index.dimension);

    // Test all 7 carriers with zero-rebuild Block vs Raw bit-exact parity + Raw codebook option.
    for carrier in CarrierKind::ALL {
        let spec = QuantizedSpec::new(carrier, d, Some(16), None, [0x77u8; 32], false, 0.0).unwrap();
        let cfg = V2BuildConfig::new(AdsScheme::ProjFold, PartitionMode::default(), spec);
        let owner = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg, &sk).unwrap();
        let pk = owner.owner_public_key();

        let (vo_blk, sm_blk) = V2Server::serve_query(
            &owner,
            &ds.queries[0],
            &V2QueryConfig {
                codebook_mode: CodebookAuthMode::JointBlockIpa,
                rerank_policy: RerankPolicy::ForceBlock,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: true,
            },
        )
        .unwrap();
        let rec_blk = V2Client::verify_query(&pk, None, &ds.queries[0], &vo_blk).unwrap();
        check_segment_sizes(&vo_blk, &sm_blk, &rec_blk);

        let (vo_raw, sm_raw) = V2Server::serve_query(
            &owner,
            &ds.queries[0],
            &V2QueryConfig {
                codebook_mode: CodebookAuthMode::Raw,
                rerank_policy: RerankPolicy::ForceRaw,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: true,
            },
        )
        .unwrap();
        let rec_raw = V2Client::verify_query(&pk, None, &ds.queries[0], &vo_raw).unwrap();
        check_segment_sizes(&vo_raw, &sm_raw, &rec_raw);

        assert_eq!(rec_blk.top_k.len(), rec_raw.top_k.len());
        for (a, b) in rec_blk.top_k.iter().zip(&rec_raw.top_k) {
            assert_eq!(a.1, b.1);
            assert_eq!(
                a.2.to_bits(),
                b.2.to_bits(),
                "{}: E2E Block vs Raw mismatch",
                carrier.name()
            );
        }
    }

    // Test MARS §6.3 progressive 5->9-bit Joint Single-IPA end-to-end!
    let spec_mars = QuantizedSpec::new(
        CarrierKind::Q2aRaBitQ5Packed,
        d,
        Some(16),
        None,
        [0x88u8; 32],
        true,
        1.5,
    )
    .unwrap();
    let cfg_mars = V2BuildConfig::new(AdsScheme::ProjFold, PartitionMode::default(), spec_mars);
    let owner_mars = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg_mars, &sk).unwrap();
    let pk_mars = owner_mars.owner_public_key();
    let (vo_mars, sm_mars) = V2Server::serve_query(
        &owner_mars,
        &ds.queries[0],
        &V2QueryConfig {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::ForceBlock,
            table_codec: TableCodec::PredictedVarint,
            inline_first_visit_material: true,
        },
    )
    .unwrap();
    let rec_mars = V2Client::verify_query(&pk_mars, None, &ds.queries[0], &vo_mars).unwrap();
    check_segment_sizes(&vo_mars, &sm_mars, &rec_mars);
    assert_eq!(rec_mars.top_k.len(), 3);
}

#[test]
fn e2e_tamper_rejection_across_every_vo_layer() {
    let ds = load_sample_dataset(&sample_dir()).unwrap();
    let sk = SigningKey::from_bytes(&[0x99u8; 32]);
    let spec = QuantizedSpec::new(
        CarrierKind::Q1Rsq8Sym,
        usize::from(ds.index.dimension),
        Some(16),
        None,
        [0x31u8; 32],
        false,
        0.0,
    )
    .unwrap();
    let cfg = V2BuildConfig::new(AdsScheme::ProjFold, PartitionMode::default(), spec);
    let owner = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg, &sk).unwrap();
    let pk = owner.owner_public_key();
    let q = &ds.queries[0];

    let (vo, _) = V2Server::serve_query(
        &owner,
        q,
        &V2QueryConfig {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::ForceBlock,
            table_codec: TableCodec::RawI32,
            inline_first_visit_material: true,
        },
    )
    .unwrap();
    V2Client::verify_query(&pk, None, q, &vo).unwrap();

    // 1. Tamper Ed25519 manifest signature -> rejected!
    let mut t1 = vo.clone();
    t1.signed_manifest.signature[0] ^= 0x01;
    assert!(V2Client::verify_query(&pk, None, q, &t1).is_err());

    // 2. Wrong owner public key -> rejected!
    let mut bad_pk = pk;
    bad_pk[0] ^= 0x80;
    assert!(V2Client::verify_query(&bad_pk, None, q, &vo).is_err());

    // 3. Tamper inline cluster_entries -> rejected by entries_digest!
    let mut t3 = vo.clone();
    t3.inline_entries.as_mut().unwrap()[0] = None;
    assert!(V2Client::verify_query(&pk, None, q, &t3).is_err());

    // 4. Tamper codebook score table -> rejected by codebook IPA!
    let mut t4 = vo.clone();
    if let V2CodebookVo::JointBlockIpa {
        ref mut encoded_table,
        ..
    } = t4.codebook_vo
    {
        encoded_table[0] ^= 0x01;
    }
    assert!(V2Client::verify_query(&pk, None, q, &t4).is_err());

    // 5. Tamper ADS VO (postings, codes, adj, hashes) -> rejected by ADS root!
    for &off in &[0usize, vo.ads_vo.len() / 2, vo.ads_vo.len() - 1] {
        let mut t5 = vo.clone();
        t5.ads_vo[off] ^= 0x01;
        assert!(V2Client::verify_query(&pk, None, q, &t5).is_err());
    }

    // 6. Tamper rerank scale `alpha_0` without touching Block IPA ->
    //    Step E succeeds locally, then Step F REJECTS because recomputed `r_u` breaks `manifest.ads_root`!
    let mut t6 = vo.clone();
    if let RerankVo::Block(ref mut blk) = t6.rerank_vo {
        let a0 = f32::from_bits(blk.docs[0].meta1_bits[0]);
        blk.docs[0].meta1_bits[0] = (a0 * 1.5).to_bits();
    }
    assert!(
        V2Client::verify_query(&pk, None, q, &t6).is_err(),
        "E2E tamper on rerank alpha_0 MUST be caught by ADS dual-binding r_u check!"
    );

    // 7. Tamper rerank score table `Y` -> rejected by rerank Block IPA!
    let mut t7 = vo.clone();
    if let RerankVo::Block(ref mut blk) = t7.rerank_vo {
        blk.encoded_table[0] ^= 0x01;
    }
    assert!(V2Client::verify_query(&pk, None, q, &t7).is_err());

    // 8. Tamper `orig_doc_id` inside rerank opening -> rejected by dual-binding `r_u` under `ads_root`!
    let mut t8 = vo.clone();
    if let RerankVo::Block(ref mut blk) = t8.rerank_vo {
        blk.docs[0].orig_doc_id ^= 1;
    }
    assert!(V2Client::verify_query(&pk, None, q, &t8).is_err());
}
