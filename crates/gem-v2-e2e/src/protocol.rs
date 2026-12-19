//! End-to-end GEM v2 authenticated retrieval protocol fusing:
//! - Ed25519-signed `V2SignedManifest`
//! - Dual-binding Joint Codebook IPA / Raw (`V2CodebookIndex`)
//! - Strict Reachable-Only `W09` + 8 unified Graph ADS schemes (`gem-ads`)
//! - Deterministic `gem_search::compact::replay_fixed_search_v3` client replay
//! - Quantized MaxSim (`Q0..Q3`, zero-expansion TQ4 LUT, MARS Joint Single-IPA) + Cost-Aware Adaptive selector (`gem-quantized-maxsim`)

use std::collections::BTreeSet;
use std::time::Instant;

use anyhow::{Result, ensure};
use ed25519_dalek::SigningKey;
use gem_ads::{
    AdsBill, AdsIndex, AdsScheme, PartitionMode, ReachableGraph, ReachableInput, RelabeledGraph,
    compute_order, parse_ads_payload, synthetic_rerank_digest, verify_ads_proof,
};
use gem_core::{CompactQueryV3, Hash, QueryV3, RawDocumentV3, compact_coordinates_v1};
use gem_quantized_maxsim::{
    AdaptiveDecision, QuantizedCorpus, QuantizedSpec, RerankBill, RerankPolicy, RerankVo,
    TableCodec, prove_rerank, quantize_query, verify_rerank_vo,
};
use gem_search::SearchIndexV3;
use gem_search::compact::{
    FixedMetricTablesV3, fixed_similarity_table_v3, replay_fixed_search_v3,
};
use serde::{Deserialize, Serialize};

use crate::codebook::{
    CodebookAuthMode, CodebookBill, DEFAULT_CODEBOOK_BLOCK_HEIGHT, V2CodebookIndex, V2CodebookVo,
    verify_codebook_vo,
};
use crate::manifest::{V2_PROTOCOL_VERSION, V2Manifest, V2SignedManifest, hash_cluster_entries};

#[derive(Clone, Debug)]
pub struct V2BuildConfig {
    pub ads_scheme: AdsScheme,
    pub partition_mode: PartitionMode,
    pub rerank_spec: QuantizedSpec,
    pub codebook_block_height: usize,
}

impl V2BuildConfig {
    pub fn new(ads_scheme: AdsScheme, partition_mode: PartitionMode, rerank_spec: QuantizedSpec) -> Self {
        Self {
            ads_scheme,
            partition_mode,
            rerank_spec,
            codebook_block_height: DEFAULT_CODEBOOK_BLOCK_HEIGHT,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2QueryConfig {
    pub codebook_mode: CodebookAuthMode,
    pub rerank_policy: RerankPolicy,
    pub table_codec: TableCodec,
    /// If true, sends `cluster_entries` and `codebook_commitments` inline inside `V2QueryVo`
    /// (single-round-trip cold client); if false, client supplies cached `V2TrustedClientState`.
    pub inline_first_visit_material: bool,
}

impl Default for V2QueryConfig {
    fn default() -> Self {
        Self {
            codebook_mode: CodebookAuthMode::JointBlockIpa,
            rerank_policy: RerankPolicy::default(),
            table_codec: TableCodec::PredictedVarint,
            inline_first_visit_material: true,
        }
    }
}

/// One-time client bootstrap bundle (fetched on first visit, e.g. over TLS 1.3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2FirstVisitBundle {
    pub signed_manifest: V2SignedManifest,
    pub cluster_entries: Vec<Option<u32>>,
    pub codebook_commitments: Vec<[u8; 32]>,
}

/// Verified client cache derived from `V2FirstVisitBundle`.
#[derive(Clone, Debug)]
pub struct V2TrustedClientState {
    pub manifest: V2Manifest,
    pub cluster_entries: Vec<Option<u32>>,
    pub codebook_commitments: Vec<[u8; 32]>,
}

impl V2TrustedClientState {
    pub fn from_first_visit(
        bundle: &V2FirstVisitBundle,
        expected_owner_pk: &[u8; 32],
    ) -> Result<Self> {
        bundle.signed_manifest.verify(expected_owner_pk)?;
        let m = &bundle.signed_manifest.manifest;
        ensure!(
            bundle.cluster_entries.len() == m.coarse_count as usize,
            "first-visit cluster_entries len mismatch"
        );
        ensure!(
            hash_cluster_entries(&bundle.cluster_entries) == m.entries_digest,
            "first-visit entries_digest mismatch"
        );
        let expected_cb_blocks = (m.coarse_count as usize + m.fine_count as usize)
            .div_ceil(m.codebook_block_height as usize);
        ensure!(
            bundle.codebook_commitments.len() == expected_cb_blocks,
            "first-visit codebook_commitments len mismatch"
        );
        Ok(Self {
            manifest: m.clone(),
            cluster_entries: bundle.cluster_entries.clone(),
            codebook_commitments: bundle.codebook_commitments.clone(),
        })
    }
}

/// Complete wire Verification Object for a single GEM v2 query.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2QueryVo {
    pub signed_manifest: V2SignedManifest,
    /// Optional inline `cluster_entries` for cold single-round-trip verification.
    pub inline_entries: Option<Vec<Option<u32>>>,
    pub codebook_vo: V2CodebookVo,
    pub ads_vo: Vec<u8>,
    pub rerank_vo: RerankVo,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2ServerMetrics {
    pub selected_clusters: usize,
    pub scored_docs: usize,
    pub expanded_docs: usize,
    pub rerank_docs: usize,
    pub codebook_bill: CodebookBill,
    pub ads_bill: AdsBill,
    pub rerank_bill: RerankBill,
    pub adaptive_decision: AdaptiveDecision,
    pub total_vo_bytes: usize,
    pub total_prove_ns: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2QueryReceipt {
    /// Verified Top-K results `(new_doc_id, orig_doc_id, score)` sorted descending by score.
    pub top_k: Vec<(u32, u32, f64)>,
    pub selected_clusters: usize,
    pub scored_docs: usize,
    pub expanded_docs: usize,
    pub rerank_docs: usize,
    pub codebook_bill: CodebookBill,
    pub ads_bill: AdsBill,
    pub rerank_bill: RerankBill,
    pub total_vo_bytes: usize,
    pub total_verify_ns: u64,
}

/// Published GEM v2 owner/server state.
pub struct V2OwnerIndex {
    pub signed_manifest: V2SignedManifest,
    pub relabeled: RelabeledGraph,
    pub ads: AdsIndex,
    pub codebook: V2CodebookIndex,
    pub corpus: QuantizedCorpus,
    pub build_secs: f64,
}

impl V2OwnerIndex {
    /// Full-corpus owner build: quantizes & commits all `N` raw documents, builds the Reachable-Only
    /// relabeled graph + ADS + Joint Codebook, and signs `V2SignedManifest`.
    pub fn build(
        index: &SearchIndexV3,
        raw_docs: &[RawDocumentV3],
        cfg: &V2BuildConfig,
        signing_key: &SigningKey,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let corpus = QuantizedCorpus::build_from_fp16(cfg.rerank_spec.clone(), raw_docs)?;
        Self::finish_build(index, corpus, cfg, signing_key, t0)
    }

    /// Sparse-subset owner build for fast benchmarking on 1M-doc real corpora: commits 100% real
    /// quantized docs for `subset_raw_docs` (all docs touched by benchmark queries) and builds
    /// the 100% real full-corpus Reachable-Only `AdsIndex` + `V2CodebookIndex` + signed manifest.
    pub fn build_with_sparse_rerank(
        index: &SearchIndexV3,
        subset_raw_docs: &[RawDocumentV3],
        cfg: &V2BuildConfig,
        signing_key: &SigningKey,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let fallback_digests: Vec<Hash> = index
            .documents
            .iter()
            .map(|d| synthetic_rerank_digest(d.doc_id, d.token_count))
            .collect();
        let corpus = QuantizedCorpus::build_sparse_subset_from_fp16(
            cfg.rerank_spec.clone(),
            index.documents.len(),
            subset_raw_docs,
            &fallback_digests,
        )?;
        Self::finish_build(index, corpus, cfg, signing_key, t0)
    }

    /// Helper for large 1M-doc benchmarks: deterministically compute the exact union of original
    /// doc IDs `U_R = union_q R_q` that will be reranked across `queries` under `partition_mode`.
    pub fn discover_rerank_orig_ids(
        index: &SearchIndexV3,
        partition_mode: &PartitionMode,
        queries: &[QueryV3],
    ) -> Result<BTreeSet<u32>> {
        let input = ReachableInput::from_search_index(index, None)?;
        let rg = ReachableGraph::build(&input)?;
        let order = compute_order(&rg, partition_mode)?;
        let relabeled = RelabeledGraph::from_reachable_with_order(&rg, &order)?;

        let d = usize::from(index.dimension);
        let coarse_i16 = compact_coordinates_v1(&index.coarse_centroids)?;
        let fine_i16 = compact_coordinates_v1(&index.fine_centroids)?;
        let nf = index.fine_centroids.len() / d;

        let mut needed_orig = BTreeSet::new();
        for query in queries {
            let q_compact = CompactQueryV3::new(query.clone())?;
            let coarse_scores = fixed_similarity_table_v3(&q_compact, &coarse_i16)?;
            let fine_scores = fixed_similarity_table_v3(&q_compact, &fine_i16)?;
            let tables = FixedMetricTablesV3::from_complete_tables(
                &coarse_scores,
                fine_scores,
                nf,
                &q_compact,
                &relabeled.cluster_entries,
            )?;
            let exec = replay_fixed_search_v3(
                &relabeled,
                &relabeled.cluster_entries,
                &q_compact,
                &tables,
            )?;
            for &new_id in &exec.component_usage.raw {
                needed_orig.insert(relabeled.new_to_orig[new_id as usize]);
            }
        }
        Ok(needed_orig)
    }

    fn finish_build(
        index: &SearchIndexV3,
        corpus: QuantizedCorpus,
        cfg: &V2BuildConfig,
        signing_key: &SigningKey,
        t0: Instant,
    ) -> Result<Self> {
        let d = usize::from(index.dimension);
        ensure!(
            d == cfg.rerank_spec.d,
            "index dimension {} != rerank_spec d {}",
            d,
            cfg.rerank_spec.d
        );
        let input = ReachableInput::from_search_index(index, Some(&corpus.rerank_digests))?;
        let rg = ReachableGraph::build(&input)?;
        let order = compute_order(&rg, &cfg.partition_mode)?;
        let relabeled = RelabeledGraph::from_reachable_with_order(&rg, &order)?;
        let ads = AdsIndex::build(cfg.ads_scheme, &relabeled)?;
        let codebook = V2CodebookIndex::build(
            &index.coarse_centroids,
            &index.fine_centroids,
            d,
            cfg.codebook_block_height,
        )?;
        let entries_digest = hash_cluster_entries(&relabeled.cluster_entries);

        let manifest = V2Manifest {
            protocol_version: V2_PROTOCOL_VERSION,
            dimension: index.dimension,
            n_orig: relabeled.n_orig as u32,
            n_reach: relabeled.n_reach as u32,
            n_excluded: relabeled.n_excluded as u32,
            n_real_eps: relabeled.n_real_eps as u32,
            coarse_count: codebook.coarse_count as u32,
            fine_count: codebook.fine_count as u32,
            ads_scheme: cfg.ads_scheme,
            ads_root: ads.root,
            entries_digest,
            codebook_root: codebook.root,
            codebook_block_height: codebook.h_cb as u32,
            rerank_spec: cfg.rerank_spec.clone(),
        };
        let signed_manifest = V2SignedManifest::sign(manifest, signing_key)?;
        let build_secs = t0.elapsed().as_secs_f64();

        Ok(Self {
            signed_manifest,
            relabeled,
            ads,
            codebook,
            corpus,
            build_secs,
        })
    }

    pub fn first_visit_bundle(&self) -> V2FirstVisitBundle {
        V2FirstVisitBundle {
            signed_manifest: self.signed_manifest.clone(),
            cluster_entries: self.relabeled.cluster_entries.clone(),
            codebook_commitments: self.codebook.commitments.clone(),
        }
    }

    pub fn owner_public_key(&self) -> [u8; 32] {
        self.signed_manifest.owner_public_key
    }
}

/// Stateless v2 server query execution & proof generation.
pub struct V2Server;

impl V2Server {
    pub fn serve_query(
        owner: &V2OwnerIndex,
        query: &QueryV3,
        qcfg: &V2QueryConfig,
    ) -> Result<(V2QueryVo, V2ServerMetrics)> {
        let t0 = Instant::now();
        let manifest = &owner.signed_manifest.manifest;
        query.validate(manifest.dimension)?;

        let q_compact = CompactQueryV3::new(query.clone())?;
        let (codebook_vo, tables, codebook_bill) = owner.codebook.prove(
            &q_compact,
            &owner.relabeled.cluster_entries,
            qcfg.codebook_mode,
            qcfg.inline_first_visit_material,
            qcfg.table_codec,
        )?;

        let exec = replay_fixed_search_v3(
            &owner.relabeled,
            &owner.relabeled.cluster_entries,
            &q_compact,
            &tables,
        )?;
        let sel = tables.selected_clusters();
        let (v_s, v_w, v_r) = RelabeledGraph::derive_sw_sets(&exec.component_usage);

        let (ads_vo, ads_bill) = owner.ads.prove(&owner.relabeled, sel, &v_s, &v_w, &v_r)?;

        let q_rerank = quantize_query(
            &query.coordinates,
            usize::from(query.token_count),
            &manifest.rerank_spec,
        )?;
        let candidates: Vec<(u32, u32)> = v_r
            .iter()
            .map(|&new_id| (new_id, owner.relabeled.new_to_orig[new_id as usize]))
            .collect();
        let (rerank_vo, rerank_bill, adaptive_decision) = prove_rerank(
            &owner.corpus,
            &q_rerank,
            &candidates,
            query.params.k as usize,
            qcfg.table_codec,
            qcfg.rerank_policy,
        )?;

        let vo = V2QueryVo {
            signed_manifest: owner.signed_manifest.clone(),
            inline_entries: if qcfg.inline_first_visit_material {
                Some(owner.relabeled.cluster_entries.clone())
            } else {
                None
            },
            codebook_vo,
            ads_vo,
            rerank_vo,
        };
        let total_vo_bytes = bincode::serialized_size(&vo)? as usize;
        let metrics = V2ServerMetrics {
            selected_clusters: sel.len(),
            scored_docs: v_s.len(),
            expanded_docs: exec.component_usage.adjacency.len(),
            rerank_docs: v_r.len(),
            codebook_bill,
            ads_bill,
            rerank_bill,
            adaptive_decision,
            total_vo_bytes,
            total_prove_ns: t0.elapsed().as_nanos() as u64,
        };
        Ok((vo, metrics))
    }
}

/// Stateless/cached v2 client end-to-end cryptographic verifier.
pub struct V2Client;

impl V2Client {
    pub fn verify_query(
        expected_owner_pk: &[u8; 32],
        trusted_cache: Option<&V2TrustedClientState>,
        query: &QueryV3,
        vo: &V2QueryVo,
    ) -> Result<V2QueryReceipt> {
        let t0 = Instant::now();
        // Step A: Verify Ed25519 owner signature & manifest invariants.
        vo.signed_manifest.verify(expected_owner_pk)?;
        let manifest = &vo.signed_manifest.manifest;
        if let Some(cache) = trusted_cache {
            ensure!(
                &cache.manifest == manifest,
                "VO manifest does not match cached first-visit manifest"
            );
        }
        query.validate(manifest.dimension)?;

        // Step B: Authenticate fixed cluster_entries against signed entries_digest.
        let entries: &[Option<u32>] = match (vo.inline_entries.as_deref(), trusted_cache) {
            (Some(e), _) => {
                ensure!(
                    e.len() == manifest.coarse_count as usize,
                    "inline cluster_entries len mismatch"
                );
                ensure!(
                    hash_cluster_entries(e) == manifest.entries_digest,
                    "inline entries_digest mismatch"
                );
                e
            }
            (None, Some(cache)) => &cache.cluster_entries,
            (None, None) => {
                anyhow::bail!("missing cluster_entries (neither inline nor cached first-visit)")
            }
        };

        // Step C: Authenticate Joint Codebook (or Raw codebook) -> verified coarse+fine tables.
        let q_compact = CompactQueryV3::new(query.clone())?;
        let cached_cb = trusted_cache.map(|c| c.codebook_commitments.as_slice());
        let (tables, codebook_bill) =
            verify_codebook_vo(manifest, &q_compact, entries, &vo.codebook_vo, cached_cb)?;
        let sel = tables.selected_clusters();

        // Step D: Phase 1 ADS parse + deterministic client replay of `replay_fixed_search_v3`.
        let parsed = parse_ads_payload(&vo.ads_vo, sel, manifest.n_reach as usize)?;
        let client_exec = replay_fixed_search_v3(&parsed, entries, &q_compact, &tables)?;
        let (v_s, v_w, v_r) = RelabeledGraph::derive_sw_sets(&client_exec.component_usage);

        // Step E: Verify Quantized Rerank VO (Raw / Block / MARS Joint) -> Top-K + dual-binding `r_u` for R.
        let q_rerank = quantize_query(
            &query.coordinates,
            usize::from(query.token_count),
            &manifest.rerank_spec,
        )?;
        let rerank_out = verify_rerank_vo(
            &manifest.rerank_spec,
            &q_rerank,
            &v_r,
            query.params.k as usize,
            &vo.rerank_vo,
        )?;

        // Step F: Phase 2 cryptographic ADS proof verification against `manifest.ads_root`,
        // simultaneously authenticating postings `P_c`, fine codes `S`, directed adj `W`,
        // and every dual-binding `r_u` reconstructed by Step E!
        let (_verified_view, ads_bill) = verify_ads_proof(
            manifest.ads_scheme,
            manifest.n_reach as usize,
            manifest.coarse_count as usize,
            manifest.ads_root,
            sel,
            parsed,
            &v_s,
            &v_w,
            &rerank_out.rerank_digests,
            &vo.ads_vo,
        )?;

        let total_vo_bytes = bincode::serialized_size(vo)? as usize;
        Ok(V2QueryReceipt {
            top_k: rerank_out.top_k,
            selected_clusters: sel.len(),
            scored_docs: v_s.len(),
            expanded_docs: client_exec.component_usage.adjacency.len(),
            rerank_docs: v_r.len(),
            codebook_bill,
            ads_bill,
            rerank_bill: rerank_out.bill,
            total_vo_bytes,
            total_verify_ns: t0.elapsed().as_nanos() as u64,
        })
    }
}
