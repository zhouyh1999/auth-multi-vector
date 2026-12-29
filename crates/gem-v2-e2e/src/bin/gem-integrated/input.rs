//! Portable reader of the existing GEM artifact formats. See gem-cli/full_snapshot.rs.
use anyhow::{Context, Result, ensure};
use bincode::Options;
use ed25519_dalek::SigningKey;
use gem_core::{QueryV3, RawDocumentV3, SearchParamsV3};
use gem_search::SearchIndexV3;
use gem_v2_e2e::{
    publication::{Pins, PublicationConfig, publish},
    sample::load_sample_corpus,
};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Runner {
    dataset: String,
    documents: usize,
    dimension: u16,
    tokens: u64,
    queries: usize,
    shards: Vec<Shard>,
    query_ids: PathBuf,
}
#[derive(Deserialize)]
struct Shard {
    doc_start: usize,
    doc_end: usize,
    token_start: u64,
    raw_path: PathBuf,
    raw_offset: u64,
}
fn read_index(root: &Path, cfg: &Runner) -> Result<SearchIndexV3> {
    let legacy = matches!(cfg.dataset.as_str(), "msmarco128" | "msmarco1024");
    let path = root.join(if legacy {
        "inputs/index.v3"
    } else {
        "imported/index.offline"
    });
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let mut f = BufReader::new(f);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if legacy {
        let mut schema = [0; 2];
        f.read_exact(&mut schema)?;
        ensure!(
            magic == gem_core::INDEX_MAGIC_V3 && u16::from_le_bytes(schema) == 2,
            "wrong v3 frame"
        );
    } else {
        ensure!(magic == *b"G3OFFLN1", "wrong offline frame");
    }
    let mut bytes = [0; 8];
    f.read_exact(&mut bytes)?;
    let n = u64::from_le_bytes(bytes);
    ensure!(
        n == len - if legacy { 18 } else { 16 },
        "wrong frame length"
    );
    let ix: SearchIndexV3 = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(n)
        .deserialize_from(&mut f)?;
    ensure!(
        f.read(&mut [0])? == 0
            && ix.documents.len() == cfg.documents
            && ix.dimension == cfg.dimension,
        "inconsistent index"
    );
    ix.validate()?;
    Ok(ix)
}
pub fn publish_source(
    src: &Path,
    dest: &Path,
    opts: &PublicationConfig,
    key: &SigningKey,
) -> Result<Pins> {
    let input = src.join("inputs");
    if !input.is_dir() {
        let (ix, raw) = load_sample_corpus(src)?;
        return publish(dest, &ix, |i| Ok(raw[i as usize].clone()), opts, key);
    }
    let cfg: Runner = serde_json::from_reader(File::open(input.join("runner.json"))?)?;
    let index = read_index(src, &cfg)?;
    let bytes = fs::read(input.join("token-offsets.u64"))?;
    ensure!(
        bytes.len() == 8 * (cfg.documents + 1),
        "wrong token offsets"
    );
    let offsets: Vec<_> = bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    ensure!(
        offsets[0] == 0
            && offsets[cfg.documents] == cfg.tokens
            && offsets
                .windows(2)
                .zip(&index.documents)
                .all(|(w, d)| w[1].checked_sub(w[0]) == Some(u64::from(d.token_count))),
        "index vs token count mismatch"
    );
    let mut files = vec![];
    let mut end = 0;
    for s in &cfg.shards {
        ensure!(
            s.doc_start == end
                && s.doc_end > end
                && s.doc_end <= cfg.documents
                && offsets[end] == s.token_start,
            "shard coverage mismatch"
        );
        let mut f = File::open(input.join(s.raw_path.file_name().context("shard filename")?))?;
        f.seek(SeekFrom::Start(s.raw_offset))?;
        files.push(BufReader::new(f));
        end = s.doc_end;
    }
    ensure!(end == cfg.documents, "missing raw shard");
    let mut cursor = 0;
    publish(
        dest,
        &index,
        |doc_id| {
            let i = doc_id as usize;
            ensure!(cursor == i, "nonsequential shard access");
            cursor += 1;
            let shard = cfg.shards.partition_point(|s| s.doc_end <= i);
            let token_count = index.documents[i].token_count;
            let mut buf = vec![0; 2 * cfg.dimension as usize * token_count as usize];
            files[shard].read_exact(&mut buf)?;
            Ok(RawDocumentV3 {
                doc_id,
                dimension: cfg.dimension,
                token_count,
                coordinate_bits: buf
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect(),
            })
        },
        opts,
        key,
    )
}

pub fn queries(
    source: &Path,
    params: Option<&SearchParamsV3>,
    id_map: Option<&Path>,
) -> Result<Vec<QueryV3>> {
    if source.is_file() {
        ensure!(id_map.is_none(), "JSON queries already include their IDs");
        let mut qs: Vec<QueryV3> = serde_json::from_reader(File::open(source)?)?;
        if let Some(p) = params {
            for q in &mut qs {
                q.params = p.clone();
            }
        }
        return Ok(qs);
    }
    let input = if source.join("inputs").is_dir() {
        source.join("inputs")
    } else {
        source.to_owned()
    };
    let cfg: Runner = serde_json::from_reader(File::open(input.join("runner.json"))?)?;
    let params = params.cloned().unwrap_or_else(|| {
        if cfg.dataset == "sample" {
            SearchParamsV3 {
                k: 3,
                rerank_k: 4,
                ef_search: 4,
                cluster_top_t: 4,
            }
        } else {
            SearchParamsV3 {
                k: 100,
                rerank_k: 1024,
                ef_search: 1024,
                cluster_top_t: 4,
            }
        }
    });
    let file = input.join("queries.npy");
    let qs = if cfg.dataset == "msmarco1024" {
        ensure!(id_map.is_none(), "BGE query-rows already includes IDs");
        let (h, bits) = gem_core::read_npy_f16_bits(file)?;
        let (_, offs) = gem_core::read_npy_i64(input.join("query-offsets.npy"))?;
        let rows: Vec<(u64, usize, u16)> =
            serde_json::from_reader(File::open(input.join("query-rows.json"))?)?;
        ensure!(
            offs.len() == rows.len() + 1
                && offs[0] == 0
                && offs.windows(2).all(|w| w[0] < w[1])
                && h.shape == [u64::try_from(offs[rows.len()])?, u64::from(cfg.dimension)]
                && rows.iter().map(|r| r.1).collect::<BTreeSet<_>>().len() == rows.len(),
            "invalid BGE query offsets"
        );
        let mut qs = vec![];
        for (query_id, row, n) in rows {
            ensure!(
                row < offs.len() - 1 && offs[row + 1] - offs[row] == i64::from(n),
                "invalid query row"
            );
            let start = usize::try_from(offs[row])? * cfg.dimension as usize;
            let end = usize::try_from(offs[row + 1])? * cfg.dimension as usize;
            qs.push(QueryV3 {
                query_id,
                token_count: n,
                dimension: cfg.dimension,
                params: params.clone(),
                coordinates: bits[start..end]
                    .iter()
                    .map(|&x| half::f16::from_bits(x).to_f32())
                    .collect(),
            });
        }
        qs
    } else {
        let mut qs = gem_search::import_queries(file, cfg.dimension, 32, params)?;
        let requested = input.join(cfg.query_ids.file_name().context("query ID path")?);
        let path = if let Some(path) = id_map {
            path.to_owned()
        } else {
            [
                requested,
                input.join("query-ids.json"),
                input.join("query_ids.json"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .context("missing original query IDs, supply id_map or a QueryV3 JSON array")?
        };
        let ids: Vec<serde_json::Value> = serde_json::from_reader(File::open(path)?)?;
        ensure!(ids.len() == qs.len(), "query ID count mismatch");
        for (q, id) in qs.iter_mut().zip(ids) {
            q.query_id = if let Some(x) = id.as_u64() {
                x
            } else {
                id.as_str().context("invalid query ID")?.parse()?
            };
        }
        qs
    };
    ensure!(qs.len() == cfg.queries, "query count mismatch");
    Ok(qs)
}
