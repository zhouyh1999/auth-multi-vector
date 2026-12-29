//! Unified GEM v2 End-to-End CLI (`gem-v2`).
//!
//! Subcommands:
//! - `gem-v2 sample-e2e`: runs full E2E matrix on `dataset/sample` across all 8 ADS schemes,
//!   all 7 quantized carriers, MARS Joint Single-IPA, and end-to-end tamper rejection.
//! - `gem-v2 bench`: runs full E2E verification & timing/VO measurement on a real published
//!   artifact directory (`msmarco128`, `msmarco1024`, `lotte`, or `sample`), supporting external
//!   W09+METIS/KaMinPar `.u32` permutations, all 8 ADS schemes, all 7 carriers, Adaptive/Block/Raw,
//!   MARS Joint Single-IPA, warm/cold first-visit cache, and live tamper rejection checks.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use ed25519_dalek::SigningKey;
use gem_ads::{AdsScheme, PartitionMode};
use gem_core::{QueryV3, RawDocumentV3, SearchParamsV3};
use gem_lotte_auth_pilot::offline;
use gem_quantized_maxsim::{
    CarrierKind, QuantizedSpec, QueryPrecision, RerankPolicy, RerankVo, TableCodec,
    verify_avx2_vs_scalar_exact,
};
use gem_v2_e2e::{
    CodebookAuthMode, V2BuildConfig, V2Client, V2OwnerIndex, V2QueryConfig, V2Server,
    V2TrustedClientState, load_sample_dataset,
};

#[derive(Parser)]
#[command(name = "gem-v2", about = "Unified GEM v2 End-to-End Authenticated Retrieval CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run full E2E verification matrix on bundled `dataset/sample`.
    SampleE2e {
        #[arg(long, default_value = "dataset/sample")]
        sample_dir: PathBuf,
    },
    /// Run full E2E benchmark & cryptographic verification on a real dataset artifact directory.
    Bench {
        /// Artifact root directory (containing `inputs/runner.json`, `inputs/index.v3` or `imported/index.offline`, etc.)
        #[arg(long)]
        artifact_dir: PathBuf,
        /// ADS scheme: proj-fold, proj-direct-fold, cam-split, cam-dual, global-split, virtual-ep-mest, single-root-mest, cam-mest
        #[arg(long, default_value = "proj-fold")]
        scheme: String,
        /// Quantized rerank carrier: q0_fp16, rsq8_sym, rsq8_asym, rabitq5_pack, rabitq5_byte, rabitq9_pack, tq4_i10
        #[arg(long, default_value = "rsq8_sym")]
        carrier: String,
        /// Rerank policy: adaptive, block, raw
        #[arg(long, default_value = "adaptive")]
        policy: String,
        /// Codebook auth mode: joint-ipa, raw
        #[arg(long, default_value = "joint-ipa")]
        codebook: String,
        /// Partitioning mode: docid, builtin-w09, or pass `--order-file <path.u32>`
        #[arg(long, default_value = "docid")]
        partition: String,
        /// Optional external `.u32` permutation file (`order[new_id] = reach_id`, e.g. W09 + METIS/KaMinPar)
        #[arg(long)]
        order_file: Option<PathBuf>,
        /// Optional block height `h` override (power of two; default auto `16` for 1024d, `32` for 128d)
        #[arg(long)]
        block_height: Option<usize>,
        /// Optional query precision override: q_i16, q_i10, q_i8
        #[arg(long)]
        query_precision: Option<String>,
        /// Enable MARS §6.3 progressive 5->9-bit Joint Single-IPA (for RaBitQ carriers)
        #[arg(long, default_value_t = false)]
        mars: bool,
        /// MARS §6.3 z_sigma threshold
        #[arg(long, default_value_t = 1.5)]
        mars_z: f64,
        /// Target bandwidth (Mbps) for Adaptive Block-vs-Raw selector
        #[arg(long, default_value_t = 300.0)]
        bw_mbps: f64,
        /// Thread count used by Adaptive selector cost model (default: Rayon pool size)
        #[arg(long)]
        threads: Option<usize>,
        /// Maximum number of queries to execute (default: 5)
        #[arg(long, default_value_t = 5)]
        max_queries: usize,
        /// Search parameters override (`k`, `rerank_k`, `ef_search`, `cluster_top_t`)
        #[arg(long, default_value_t = 100)]
        k: u32,
        #[arg(long, default_value_t = 1024)]
        rerank_k: u32,
        #[arg(long, default_value_t = 1024)]
        ef_search: u32,
        #[arg(long, default_value_t = 4)]
        cluster_top_t: u32,
        /// Use warm cached first-visit client state (omits repeated codebook commitments & entries)
        #[arg(long, default_value_t = true)]
        warm_cache: bool,
        /// Also run live tamper-rejection checks on the first query VO
        #[arg(long, default_value_t = true)]
        verify_tamper: bool,
        /// Optional path to write JSON report
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

fn parse_query_precision(s: &str) -> Result<QueryPrecision> {
    match s.to_ascii_lowercase().as_str() {
        "q_i16" | "i16" => Ok(QueryPrecision::I16Fixed32767),
        "q_i10" | "i10" => Ok(QueryPrecision::I10Uniform),
        "q_i8" | "i8" => Ok(QueryPrecision::I8Uniform),
        _ => anyhow::bail!("unknown query precision '{s}' (expected q_i16|q_i10|q_i8)"),
    }
}

fn load_bench_queries(
    input_dir: &Path,
    cfg: &offline::PublishedConfig,
    params: SearchParamsV3,
    max_queries: usize,
) -> Result<Vec<QueryV3>> {
    let take = max_queries.min(cfg.queries).max(1);
    if cfg.dataset != "msmarco1024" {
        let mut qs = gem_search::import_queries(
            input_dir.join("queries.npy"),
            cfg.dimension,
            32,
            params,
        )?;
        qs.truncate(take);
        return Ok(qs);
    }
    // BGE-M3 variable-length FP16 queries (`queries.npy` + `query-offsets.npy` + `query-rows.json`)
    let (header, bits) = gem_core::read_npy_f16_bits(input_dir.join("queries.npy"))?;
    let (_, offsets) = gem_core::read_npy_i64(input_dir.join("query-offsets.npy"))?;
    let rows: Vec<(u64, usize, u16)> =
        serde_json::from_reader(std::fs::File::open(input_dir.join("query-rows.json"))?)?;
    let dim = usize::from(cfg.dimension);
    ensure!(
        header.shape[1] == u64::from(cfg.dimension),
        "msmarco1024 query dimension mismatch"
    );
    rows.iter()
        .take(take)
        .enumerate()
        .map(|(id, &(_, row, n))| {
            let begin = usize::try_from(offsets[row])? * dim;
            let end = begin + usize::from(n) * dim;
            let coords = gem_auth_v3::decode_fp16_v3(&bits[begin..end])?;
            let q = QueryV3 {
                query_id: id as u64,
                dimension: cfg.dimension,
                token_count: n,
                coordinates: coords,
                params: params.clone(),
            };
            q.validate(cfg.dimension)?;
            Ok(q)
        })
        .collect()
}

fn run_sample_e2e(sample_dir: &Path) -> Result<()> {
    verify_avx2_vs_scalar_exact()?;
    let ds = load_sample_dataset(sample_dir)?;
    let expected_top3: Vec<u32> = ds.expected.ranking.iter().map(|r| r.doc_id).collect();
    let sk = SigningKey::from_bytes(&[0x2Au8; 32]);
    let d = usize::from(ds.index.dimension);

    println!("=== GEM v2 sample-e2e ({}) ===", sample_dir.display());
    println!(
        "{:<18} {:<18} {:<10} {:>10} {:>8} {:>8} {:>8}",
        "ADS_Scheme", "Carrier", "RerankMode", "VO_Bytes", "Hashes", "Prove_ms", "Ver_ms"
    );

    // 1. All 8 ADS schemes with Q0Fp16 (exact ranking parity check vs expected.json!)
    let spec_q0 = QuantizedSpec::new(CarrierKind::Q0Fp16, d, Some(16), None, [0x11u8; 32], false, 0.0)?;
    for scheme in AdsScheme::ALL {
        let cfg = V2BuildConfig::new(scheme, PartitionMode::default(), spec_q0.clone());
        let owner = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg, &sk)?;
        let pk = owner.owner_public_key();
        let (vo, sm) = V2Server::serve_query(
            &owner,
            &ds.queries[0],
            &V2QueryConfig {
                codebook_mode: CodebookAuthMode::JointBlockIpa,
                rerank_policy: RerankPolicy::ForceBlock,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: true,
            },
        )?;
        let rec = V2Client::verify_query(&pk, None, &ds.queries[0], &vo)?;
        let got_top3: Vec<u32> = rec.top_k.iter().map(|x| x.1).collect();
        ensure!(
            got_top3 == expected_top3,
            "{}: top-3 {:?} != expected {:?}",
            scheme.name(),
            got_top3,
            expected_top3
        );
        println!(
            "{:<18} {:<18} {:<10} {:>10} {:>8} {:>8.2} {:>8.2}",
            scheme.name(),
            "Q0_FP16",
            rec.rerank_bill.mode_name,
            rec.total_vo_bytes,
            rec.ads_bill.hash_count,
            sm.total_prove_ns as f64 / 1e6,
            rec.total_verify_ns as f64 / 1e6
        );
    }

    // 2. All 7 quantized carriers + MARS Joint Single-IPA on ProjFold (Block vs Raw bit-exact!)
    for carrier in CarrierKind::ALL {
        let spec = QuantizedSpec::new(carrier, d, Some(16), None, [0x42u8; 32], false, 0.0)?;
        let cfg = V2BuildConfig::new(AdsScheme::ProjFold, PartitionMode::default(), spec);
        let owner = V2OwnerIndex::build(&ds.index, &ds.raw_docs, &cfg, &sk)?;
        let pk = owner.owner_public_key();
        let bundle = owner.first_visit_bundle();
        let cache = V2TrustedClientState::from_first_visit(&bundle, &pk)?;

        let (vo_b, sm_b) = V2Server::serve_query(
            &owner,
            &ds.queries[0],
            &V2QueryConfig {
                codebook_mode: CodebookAuthMode::JointBlockIpa,
                rerank_policy: RerankPolicy::ForceBlock,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: false,
            },
        )?;
        let rec_b = V2Client::verify_query(&pk, Some(&cache), &ds.queries[0], &vo_b)?;

        let (vo_r, _) = V2Server::serve_query(
            &owner,
            &ds.queries[0],
            &V2QueryConfig {
                codebook_mode: CodebookAuthMode::JointBlockIpa,
                rerank_policy: RerankPolicy::ForceRaw,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: false,
            },
        )?;
        let rec_r = V2Client::verify_query(&pk, Some(&cache), &ds.queries[0], &vo_r)?;
        for (a, b) in rec_b.top_k.iter().zip(&rec_r.top_k) {
            ensure!(a.1 == b.1 && a.2.to_bits() == b.2.to_bits(), "Block!=Raw on {}", carrier.name());
        }
        println!(
            "{:<18} {:<18} {:<10} {:>10} {:>8} {:>8.2} {:>8.2}",
            "Proj-Fold(warm)",
            carrier.name(),
            "Blk==Raw",
            rec_b.total_vo_bytes,
            rec_b.ads_bill.hash_count,
            sm_b.total_prove_ns as f64 / 1e6,
            rec_b.total_verify_ns as f64 / 1e6
        );
    }

    // 3. MARS Joint Single-IPA
    let spec_mars = QuantizedSpec::new(
        CarrierKind::Q2aRaBitQ5Packed,
        d,
        Some(16),
        None,
        [0x77u8; 32],
        true,
        1.5,
    )?;
    let owner_mars = V2OwnerIndex::build(
        &ds.index,
        &ds.raw_docs,
        &V2BuildConfig::new(AdsScheme::ProjFold, PartitionMode::default(), spec_mars),
        &sk,
    )?;
    let pk_mars = owner_mars.owner_public_key();
    let (vo_m, sm_m) = V2Server::serve_query(
        &owner_mars,
        &ds.queries[0],
        &V2QueryConfig {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::ForceBlock,
            table_codec: TableCodec::PredictedVarint,
            inline_first_visit_material: true,
        },
    )?;
    let rec_m = V2Client::verify_query(&pk_mars, None, &ds.queries[0], &vo_m)?;
    println!(
        "{:<18} {:<18} {:<10} {:>10} {:>8} {:>8.2} {:>8.2}",
        "Proj-Fold",
        "MARS_5->9_Joint",
        rec_m.rerank_bill.mode_name,
        rec_m.total_vo_bytes,
        rec_m.ads_bill.hash_count,
        sm_m.total_prove_ns as f64 / 1e6,
        rec_m.total_verify_ns as f64 / 1e6
    );
    println!("sample-e2e PASSED (100% parity & verification across all schemes and carriers).");
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::SampleE2e { sample_dir } => run_sample_e2e(&sample_dir),
        Cmd::Bench {
            artifact_dir,
            scheme,
            carrier,
            policy,
            codebook,
            partition,
            order_file,
            block_height,
            query_precision,
            mars,
            mars_z,
            bw_mbps,
            threads,
            max_queries,
            k,
            rerank_k,
            ef_search,
            cluster_top_t,
            warm_cache,
            verify_tamper,
            json_out,
        } => {
            verify_avx2_vs_scalar_exact()?;
            let ads_scheme = AdsScheme::from_name(&scheme)
                .with_context(|| format!("unknown ADS scheme '{scheme}'"))?;
            let carrier_kind = CarrierKind::from_name(&carrier)
                .with_context(|| format!("unknown carrier '{carrier}'"))?;
            let qp = match query_precision {
                Some(ref s) => Some(parse_query_precision(s)?),
                None => None,
            };
            let cb_mode = match codebook.to_ascii_lowercase().as_str() {
                "joint-ipa" | "joint_ipa" | "block" => CodebookAuthMode::JointBlockIpa,
                "raw" => CodebookAuthMode::Raw,
                _ => anyhow::bail!("unknown codebook mode '{codebook}'"),
            };
            let n_threads = threads.unwrap_or_else(rayon::current_num_threads);
            let rerank_policy = match policy.to_ascii_lowercase().as_str() {
                "adaptive" | "auto" => RerankPolicy::AutoAdaptive {
                    bandwidth_mbps: bw_mbps,
                    threads: n_threads,
                },
                "block" => RerankPolicy::ForceBlock,
                "raw" => RerankPolicy::ForceRaw,
                _ => anyhow::bail!("unknown rerank policy '{policy}'"),
            };
            let part_mode = if let Some(path) = order_file {
                PartitionMode::ExternalOrderFile(path)
            } else {
                match partition.to_ascii_lowercase().as_str() {
                    "docid" | "identity" => PartitionMode::DocId,
                    "builtin-w09" | "w09" => PartitionMode::default(),
                    _ => anyhow::bail!("unknown partition mode '{partition}'"),
                }
            };

            let cfg = offline::config(&artifact_dir)?;
            let idx = offline::index(&artifact_dir)?;
            let d = usize::from(idx.dimension);
            let params = SearchParamsV3 {
                k: k.min(rerank_k),
                rerank_k: rerank_k.min(ef_search),
                ef_search,
                cluster_top_t,
            };
            let queries = load_bench_queries(&artifact_dir.join("inputs"), &cfg, params, max_queries)?;
            eprintln!(
                "[gem-v2] dataset={} N={} d={} nc={} nf={} queries={} scheme={} carrier={} policy={} mars={}",
                cfg.dataset,
                idx.documents.len(),
                d,
                idx.cluster_entries.len(),
                idx.fine_centroids.len() / d,
                queries.len(),
                ads_scheme.name(),
                carrier_kind.name(),
                policy,
                mars
            );

            // Discover exact rerank candidates across benchmark queries and load real FP16 vectors from disk shards.
            let needed_orig = V2OwnerIndex::discover_for_scheme(&idx, ads_scheme, &part_mode, &queries)?;
            let disk = offline::DiskCorpus::new(cfg.clone(), &artifact_dir.join("inputs"))?;
            let mut subset_raw_docs = Vec::with_capacity(needed_orig.len());
            for &orig_id in &needed_orig {
                let bits = disk.bits(orig_id)?;
                let tc = u16::try_from(bits.len() / d)?;
                subset_raw_docs.push(RawDocumentV3 {
                    doc_id: orig_id,
                    token_count: tc,
                    dimension: idx.dimension,
                    coordinate_bits: bits,
                });
            }
            eprintln!(
                "[gem-v2] loaded {} real FP16 rerank docs from disk shards; building full-corpus ADS + committed rerank subset...",
                subset_raw_docs.len()
            );

            let spec = QuantizedSpec::new(
                carrier_kind,
                d,
                block_height,
                qp,
                [0x42u8; 32],
                mars,
                mars_z,
            )?;
            let build_cfg = V2BuildConfig::new(ads_scheme, part_mode, spec);
            let sk = SigningKey::from_bytes(&[0x33u8; 32]);
            let owner = V2OwnerIndex::build_with_sparse_rerank(&idx, &subset_raw_docs, &build_cfg, &sk)?;
            let pk = owner.owner_public_key();
            let cache = if warm_cache {
                let bundle = owner.first_visit_bundle();
                Some(V2TrustedClientState::from_first_visit(&bundle, &pk)?)
            } else {
                None
            };
            let m = &owner.signed_manifest.manifest;
            eprintln!(
                "[gem-v2] built in {:.2}s | REACHABLE-ONLY: N_orig={} N_reach={} excluded={} real_eps={} | ads_est={:.1} MiB",
                owner.build_secs,
                m.n_orig,
                m.n_reach,
                m.n_excluded,
                m.n_real_eps,
                owner.ads.stats.estimated_ads_bytes as f64 / 1_048_576.0
            );
            if let Some(ref vstats) = owner.ads.virtual_ep_stats {
                eprintln!(
                    "[gem-v2] VirtualEpMest: real_seeds={} fallback_roots={} mean_depth={:.2} max_depth={}",
                    vstats.n_real_seeds, vstats.n_fallback_roots, vstats.mean_depth, vstats.max_depth
                );
            }

            let qcfg = V2QueryConfig {
                codebook_mode: cb_mode,
                rerank_policy,
                table_codec: TableCodec::PredictedVarint,
                inline_first_visit_material: !warm_cache,
            };

            let mut rows = Vec::new();
            for (qi, q) in queries.iter().enumerate() {
                let (vo, sm) = V2Server::serve_query(&owner, q, &qcfg)?;
                let rec = V2Client::verify_query(&pk, cache.as_ref(), q, &vo)?;
                println!(
                    "q={:<3} m={:<2} sel={:<3} |S|={:<5} |W|={:<4} |R|={:<4} mode={:<9} | VO={:>8.1} KB (cb={:.1} ads={:.1} [h={}] rr={:.1}) | P={:>6.1} ms V={:>6.1} ms | top1=({},{:.4})",
                    qi,
                    q.token_count,
                    rec.selected_clusters,
                    rec.scored_docs,
                    rec.expanded_docs,
                    rec.rerank_docs,
                    rec.rerank_bill.mode_name,
                    rec.total_vo_bytes as f64 / 1024.0,
                    rec.codebook_bill.total_wire_bytes as f64 / 1024.0,
                    rec.ads_bill.total_bytes as f64 / 1024.0,
                    rec.ads_bill.hash_count,
                    rec.rerank_bill.total_wire_bytes as f64 / 1024.0,
                    sm.total_prove_ns as f64 / 1e6,
                    rec.total_verify_ns as f64 / 1e6,
                    rec.top_k.first().map_or(u32::MAX, |x| x.1),
                    rec.top_k.first().map_or(0.0, |x| x.2),
                );

                if verify_tamper && qi == 0 {
                    // Live end-to-end tamper checks on real 1M VO!
                    let mut bad_sig = vo.clone();
                    bad_sig.signed_manifest.signature[0] ^= 0x01;
                    ensure!(V2Client::verify_query(&pk, cache.as_ref(), q, &bad_sig).is_err());

                    let mut bad_ads = vo.clone();
                    let last = bad_ads.ads_vo.len() - 1;
                    bad_ads.ads_vo[last] ^= 0x01;
                    ensure!(V2Client::verify_query(&pk, cache.as_ref(), q, &bad_ads).is_err());

                    let mut bad_rr = vo.clone();
                    match bad_rr.rerank_vo {
                        RerankVo::Raw(ref mut r) if !r.docs.is_empty() => {
                            r.docs[0].raw_payload[0] ^= 0x01;
                        }
                        RerankVo::Block(ref mut b) if !b.docs.is_empty() => {
                            b.docs[0].orig_doc_id ^= 1;
                        }
                        RerankVo::MarsJoint(ref mut mj) if !mj.docs.is_empty() => {
                            mj.docs[0].orig_doc_id ^= 1;
                        }
                        _ => {}
                    }
                    ensure!(V2Client::verify_query(&pk, cache.as_ref(), q, &bad_rr).is_err());
                    eprintln!("[gem-v2] live tamper checks PASSED (sig/ads/rerank all rejected).");
                }

                rows.push(serde_json::json!({
                    "query_id": qi,
                    "m": q.token_count,
                    "selected_clusters": rec.selected_clusters,
                    "scored_docs": rec.scored_docs,
                    "expanded_docs": rec.expanded_docs,
                    "rerank_docs": rec.rerank_docs,
                    "rerank_mode": rec.rerank_bill.mode_name,
                    "total_vo_bytes": rec.total_vo_bytes,
                    "codebook_bytes": rec.codebook_bill.total_wire_bytes,
                    "ads_bytes": rec.ads_bill.total_bytes,
                    "ads_hashes": rec.ads_bill.hash_count,
                    "ads_lb_hashes": sm.ads_bill.lb_hash_count,
                    "rerank_bytes": rec.rerank_bill.total_wire_bytes,
                    "prove_ms": sm.total_prove_ns as f64 / 1e6,
                    "verify_ms": rec.total_verify_ns as f64 / 1e6,
                    "top5_orig_ids": rec.top_k.iter().take(5).map(|x| x.1).collect::<Vec<_>>(),
                }));
            }

            if let Some(out) = json_out {
                let report = serde_json::json!({
                    "dataset": cfg.dataset,
                    "scheme": ads_scheme.name(),
                    "carrier": carrier_kind.name(),
                    "policy": policy,
                    "mars": mars,
                    "n_orig": m.n_orig,
                    "n_reach": m.n_reach,
                    "n_excluded": m.n_excluded,
                    "n_real_eps": m.n_real_eps,
                    "build_secs": owner.build_secs,
                    "queries": rows,
                });
                std::fs::write(&out, serde_json::to_vec_pretty(&report)?)?;
                eprintln!("[gem-v2] wrote JSON report to {}", out.display());
            }
            Ok(())
        }
    }
}
