//! Portable pure-Rust loader for the bundled `dataset/sample` fixture (Windows + Linux).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use gem_core::{
    QueryV3, RawDocumentV3, SearchDocumentV3, SearchParamsV3, SemanticProfileV3, read_npy_f16_bits,
    read_npy_i32,
};
use gem_search::{
    GraphBuildParamsV3, SearchIndexV3, import_coarse_centroids, import_fine_centroids,
    import_queries,
};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct SampleExpectedRank {
    pub doc_id: u32,
    pub distance: i128,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SampleExpected {
    pub candidate_ids: Vec<u32>,
    pub ranking: Vec<SampleExpectedRank>,
}

#[derive(Clone, Debug, Deserialize)]
struct SampleRunnerConfig {
    documents: usize,
    tokens: u64,
    dimension: u16,
    max_doc_tokens: u16,
    queries: usize,
    degree_cap: usize,
}

pub struct SampleDataset {
    pub index: SearchIndexV3,
    pub raw_docs: Vec<RawDocumentV3>,
    pub queries: Vec<QueryV3>,
    pub expected: SampleExpected,
}

fn read_u32_vec(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path).with_context(|| format!("read {:?}", path))?;
    ensure!(bytes.len().is_multiple_of(4), "u32 len not multiple of 4");
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_u64_vec(path: &Path) -> Result<Vec<u64>> {
    let bytes = fs::read(path).with_context(|| format!("read {:?}", path))?;
    ensure!(bytes.len().is_multiple_of(8), "u64 len not multiple of 8");
    Ok(bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Load `dataset/sample` into canonical `(SearchIndexV3, Vec<RawDocumentV3>, Vec<QueryV3>, SampleExpected)`.
pub fn load_sample_dataset(sample_dir: &Path) -> Result<SampleDataset> {
    let cfg: SampleRunnerConfig =
        serde_json::from_slice(&fs::read(sample_dir.join("runner.json"))?)?;
    let expected: SampleExpected =
        serde_json::from_slice(&fs::read(sample_dir.join("expected.json"))?)?;
    let (index, raw_docs) = load_sample_corpus(sample_dir)?;
    let queries = import_queries(
        sample_dir.join("queries.npy"),
        cfg.dimension,
        32,
        SearchParamsV3 {
            k: 3,
            rerank_k: 4,
            cluster_top_t: 4,
            ef_search: 4,
        },
    )?;
    ensure!(queries.len() == cfg.queries);
    Ok(SampleDataset {
        index,
        raw_docs,
        queries,
        expected,
    })
}

/// Reads no queries or expected answers. Suitable for offline publication.
pub fn load_sample_corpus(sample_dir: &Path) -> Result<(SearchIndexV3, Vec<RawDocumentV3>)> {
    let cfg: SampleRunnerConfig =
        serde_json::from_slice(&fs::read(sample_dir.join("runner.json"))?)?;
    let d = cfg.dimension;
    let coarse = import_coarse_centroids(sample_dir.join("coarse.npy"), d)?;
    let fine = import_fine_centroids(sample_dir.join("fine.npy"), d)?;

    let offsets = read_u64_vec(&sample_dir.join("token-offsets.u64"))?;
    let mem_off = read_u64_vec(&sample_dir.join("membership-offsets.u64"))?;
    let mems = read_u32_vec(&sample_dir.join("memberships.u32"))?;
    let degrees = read_u32_vec(&sample_dir.join("degree.u32"))?;
    let adj_flat = read_u32_vec(&sample_dir.join("adjacency.u32"))?;
    let entries_raw = read_u32_vec(&sample_dir.join("entries.u32"))?;

    let (_, codes_i32) = read_npy_i32(sample_dir.join("codes.npy"))?;
    let (_, raw_f16) = read_npy_f16_bits(sample_dir.join("raw.npy"))?;

    ensure!(offsets.len() == cfg.documents + 1);
    ensure!(*offsets.last().unwrap() == cfg.tokens);
    ensure!(codes_i32.len() == cfg.tokens as usize);
    ensure!(raw_f16.len() == cfg.tokens as usize * usize::from(d));
    ensure!(adj_flat.len() == cfg.documents * cfg.degree_cap);

    ensure!(offsets[0] == 0 && offsets.windows(2).all(|w| w[0] < w[1]));
    ensure!(
        mem_off.len() == cfg.documents + 1
            && mem_off[0] == 0
            && mem_off.windows(2).all(|w| w[0] <= w[1])
            && mem_off[cfg.documents] == mems.len() as u64
    );
    ensure!(
        degrees.len() == cfg.documents && degrees.iter().all(|&d| d as usize <= cfg.degree_cap)
    );
    let mut documents = Vec::with_capacity(cfg.documents);
    let mut raw_docs = Vec::with_capacity(cfg.documents);
    for doc_id in 0..cfg.documents {
        let t0 = offsets[doc_id] as usize;
        let t1 = offsets[doc_id + 1] as usize;
        let tc = u16::try_from(t1 - t0)?;
        let compact_codes: Vec<u32> = codes_i32[t0..t1]
            .iter()
            .map(|&c| u32::try_from(c).context("negative fine code"))
            .collect::<Result<Vec<_>>>()?;

        let m0 = mem_off[doc_id] as usize;
        let m1 = mem_off[doc_id + 1] as usize;
        let mut cluster_ids = mems[m0..m1].to_vec();
        cluster_ids.sort_unstable();
        cluster_ids.dedup();

        let deg = degrees[doc_id] as usize;
        let a0 = doc_id * cfg.degree_cap;
        let adjacency = adj_flat[a0..a0 + deg].to_vec();

        documents.push(SearchDocumentV3 {
            doc_id: doc_id as u32,
            token_count: tc,
            compact_codes,
            cluster_ids,
            adjacency,
        });

        raw_docs.push(RawDocumentV3 {
            doc_id: doc_id as u32,
            token_count: tc,
            dimension: d,
            coordinate_bits: raw_f16[t0 * usize::from(d)..t1 * usize::from(d)].to_vec(),
        });
    }

    let cluster_entries: Vec<Option<u32>> = entries_raw
        .into_iter()
        .map(|e| if e == u32::MAX { None } else { Some(e) })
        .collect();

    let index = SearchIndexV3 {
        semantic_profile: SemanticProfileV3::published_fixed_graph(),
        graph_params: GraphBuildParamsV3 {
            m: 24,
            m0: 48,
            ef_construction: 80,
            qemd_max_iterations: 1_000,
            wave_size: 1,
        },
        dimension: d,
        max_doc_tokens: cfg.max_doc_tokens,
        fine_centroids: fine,
        coarse_centroids: coarse,
        fine_to_coarse: vec![],
        cluster_entries,
        documents,
    };
    index.validate()?;

    Ok((index, raw_docs))
}
