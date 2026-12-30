//! Full, query-independent publication. The archive has one record per original ID.
//! All layouts reuse the same real commitments. Only selected witnesses enter RAM online.
use crate::{SnapshotPin, V2BuildConfig, V2OwnerIndex, V2SignedManifest, protocol::Authority};
use anyhow::{Context, Result, ensure};
use ed25519_dalek::SigningKey;
use gem_ads::{ClusterLayout, sha256_bytes};
use gem_core::{Hash, RawDocumentV3};
use gem_quantized_maxsim::{QuantizedCorpus, QuantizedDoc, QuantizedSpec};
use gem_search::SearchIndexV3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Serialize, Deserialize)]
struct Record {
    end: u64,
    digest: Hash,
    rerank: Hash,
}
#[derive(Serialize, Deserialize)]
struct Catalog {
    index_hash: Hash,
    records: Vec<Record>,
}
pub(crate) struct DocumentStore {
    path: PathBuf,
    records: Vec<Record>,
}
impl DocumentStore {
    fn read(&self, f: &mut File, id: u32) -> Result<(RawDocumentV3, QuantizedDoc)> {
        let i = id as usize;
        let record = self.records.get(i).context("document out of range")?;
        let start = if i == 0 { 0 } else { self.records[i - 1].end };
        f.seek(SeekFrom::Start(start))?;
        let mut buf =
            vec![0; usize::try_from(record.end.checked_sub(start).context("invalid offset")?)?];
        f.read_exact(&mut buf)?;
        ensure!(sha256_bytes(&buf) == record.digest, "damaged document {i}");
        let (raw, doc): (RawDocumentV3, QuantizedDoc) = bincode::deserialize(&buf)?;
        ensure!(
            doc.orig_doc_id == id
                && raw.doc_id == id
                && doc.dual_rerank_digest == record.rerank
                && doc.token_count == raw.token_count,
            "record mismatch {i}"
        );
        Ok((raw, doc))
    }
    pub(crate) fn load_candidates(
        &self,
        spec: &QuantizedSpec,
        ids: &[(u32, u32)],
    ) -> Result<QuantizedCorpus> {
        let mut f = File::open(&self.path)?;
        let mut docs = Vec::with_capacity(ids.len());
        let mut map = BTreeMap::new();
        for &(_, id) in ids {
            ensure!(map.insert(id, docs.len()).is_none(), "duplicate candidate");
            docs.push(self.read(&mut f, id)?.1);
        }
        Ok(QuantizedCorpus {
            spec: spec.clone(),
            docs,
            sparse_index: Some(map),
            rerank_digests: vec![],
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PublicationConfig {
    pub codebook_height: usize,
    pub document_height: usize,
    pub alpha: f64,
    pub lambda: f64,
    pub batch_size: usize,
    pub controls: bool,
    pub cut_policy: gem_ads::CutPolicy,
}
impl Default for PublicationConfig {
    fn default() -> Self {
        Self {
            codebook_height: 8,
            document_height: 8,
            alpha: 1. / 3.,
            lambda: 0.5,
            batch_size: 256,
            controls: false,
            cut_policy: gem_ads::CutPolicy::Exact,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Header {
    config: V2BuildConfig,
    signed: V2SignedManifest,
}
const HEADER_MAGIC: &[u8] = b"GEM-R4\0";
pub type Pins = BTreeMap<String, SnapshotPin>;
fn file_digest(path: &Path) -> Result<Hash> {
    let mut h = Sha256::new();
    std::io::copy(&mut BufReader::new(File::open(path)?), &mut h)?;
    Ok(h.finalize().into())
}

fn disk_corpus(spec: QuantizedSpec, records: &[Record]) -> QuantizedCorpus {
    // All digests are real. Witnesses live in documents.bin, indexed by records.
    QuantizedCorpus {
        spec,
        docs: vec![],
        sparse_index: None,
        rerank_digests: records.iter().map(|r| r.rerank).collect(),
    }
}

/// The caller supplies only an index and a reader of original FP16 documents.
/// The destination must be fresh. Return pins to the owner via a separate channel.
pub fn publish<F>(
    dir: &Path,
    index: &SearchIndexV3,
    mut read_document: F,
    opts: &PublicationConfig,
    key: &SigningKey,
) -> Result<Pins>
where
    F: FnMut(u32) -> Result<RawDocumentV3>,
{
    index.validate()?;
    ensure!(
        opts.batch_size > 0
            && opts.alpha > 0.
            && opts.alpha < 1.
            && opts.lambda > 0.
            && opts.lambda < 1.,
        "invalid batch size or PPR parameters"
    );
    let config = |mode| {
        V2BuildConfig::integrated(
            index.dimension as usize,
            opts.codebook_height,
            opts.document_height,
            mode,
        )
    };
    let ep = ClusterLayout::ppr(opts.alpha, opts.lambda);
    let spec = config(ep)?.rerank_spec;
    fs::create_dir(dir).with_context(|| format!("create fresh publication {}", dir.display()))?;
    let index_path = dir.join("index.bin");
    let mut index_out = BufWriter::new(File::create_new(&index_path)?);
    bincode::serialize_into(&mut index_out, index)?;
    index_out.flush()?;
    drop(index_out);
    let mut docs = BufWriter::new(File::create_new(dir.join("documents.bin"))?);
    let mut records = Vec::with_capacity(index.documents.len());
    let mut end = 0u64;
    for chunk in index.documents.chunks(opts.batch_size) {
        let first = records.len();
        let mut batch = Vec::with_capacity(chunk.len());
        for doc in chunk {
            let raw = read_document(doc.doc_id)?;
            raw.validate(index.dimension, index.max_doc_tokens)?;
            ensure!(
                raw.doc_id == doc.doc_id && raw.token_count == doc.token_count,
                "raw/index mismatch at {}",
                doc.doc_id
            );
            gem_core::compact_fp16_v1(&raw.coordinate_bits)?;
            batch.push(raw);
        }
        let committed = QuantizedCorpus::commit_batch(&spec, first, &batch)?;
        for (r, q) in batch.iter().zip(committed) {
            let buf = bincode::serialize(&(r, &q))?;
            docs.write_all(&buf)?;
            end += buf.len() as u64;
            records.push(Record {
                end,
                digest: sha256_bytes(&buf),
                rerank: q.dual_rerank_digest,
            });
        }
    }
    docs.flush()?;
    let catalog = Catalog {
        index_hash: file_digest(&index_path)?,
        records,
    };
    let catalog_path = dir.join("catalog.bin");
    let mut out = BufWriter::new(File::create_new(&catalog_path)?);
    bincode::serialize_into(&mut out, &catalog)?;
    out.flush()?;
    drop(out);
    let digest = file_digest(&catalog_path)?;
    let mut layouts = vec![("ep", ep)];
    if opts.controls {
        layouts.extend([
            ("docid", ClusterLayout::DocId),
            ("w09", ClusterLayout::W09),
            ("uniform", ClusterLayout::ppr(opts.alpha, 0.)),
        ]);
    }
    let mut pins = Pins::new();
    for (name, mode) in layouts {
        let mut cfg = config(mode)?;
        cfg.cut_policy = opts.cut_policy;
        let corpus = disk_corpus(spec.clone(), &catalog.records);
        let owner = V2OwnerIndex::finish_build(
            index,
            corpus,
            &cfg,
            Authority::Publish(key),
            Some(digest),
            Instant::now(),
        )?;
        pins.insert(name.to_owned(), owner.pin()?);
        let header = Header {
            config: cfg,
            signed: owner.signed_manifest,
        };
        fs::write(
            dir.join(format!("{name}.bin")),
            [HEADER_MAGIC, &bincode::serialize(&header)?].concat(),
        )?;
    }
    Ok(pins)
}

pub struct Publication {
    pub index: SearchIndexV3,
    pub owner: V2OwnerIndex,
    pub config: V2BuildConfig,
}
impl Publication {
    pub fn open(dir: &Path, name: &str, pin: &SnapshotPin) -> Result<Self> {
        let t = Instant::now();
        ensure!(
            matches!(name, "ep" | "docid" | "uniform" | "w09"),
            "unknown layout"
        );
        let header_bytes = fs::read(dir.join(format!("{name}.bin")))?;
        ensure!(
            header_bytes.starts_with(HEADER_MAGIC),
            "unsupported snapshot format, rebuild for R4"
        );
        let Header { config, signed } = bincode::deserialize(&header_bytes[HEADER_MAGIC.len()..])?;
        pin.check(&signed)?;
        ensure!(
            signed.manifest.full_corpus
                && signed.manifest.config_digest == sha256_bytes(&bincode::serialize(&config)?),
            "invalid publication configuration"
        );
        let label = match config.cluster_layout {
            Some(ClusterLayout::DocId) => "docid",
            Some(ClusterLayout::W09) => "w09",
            Some(ClusterLayout::Ppr { lambda, .. }) if lambda == 0. => "uniform",
            Some(ClusterLayout::Ppr { lambda, .. }) if 0. < lambda && lambda < 1. => "ep",
            _ => anyhow::bail!("invalid published layout"),
        };
        ensure!(label == name, "layout label mismatch");
        let catalog_path = dir.join("catalog.bin");
        let digest = file_digest(&catalog_path)?;
        ensure!(
            Some(digest) == signed.manifest.archive_digest,
            "catalog mismatch"
        );
        let catalog: Catalog =
            bincode::deserialize_from(BufReader::new(File::open(catalog_path)?))?;
        let path = dir.join("index.bin");
        ensure!(file_digest(&path)? == catalog.index_hash, "index mismatch");
        let index: SearchIndexV3 = bincode::deserialize_from(BufReader::new(File::open(path)?))?;
        index.validate()?;
        let path = dir.join("documents.bin");
        ensure!(
            catalog.records.len() == index.documents.len()
                && catalog.records.last().context("empty archive")?.end == path.metadata()?.len(),
            "incomplete corpus"
        );
        let corpus = disk_corpus(config.rerank_spec.clone(), &catalog.records);
        let mut owner = V2OwnerIndex::finish_build(
            &index,
            corpus,
            &config,
            Authority::Restore(&signed),
            Some(digest),
            t,
        )?;
        owner.store = Some(DocumentStore {
            path,
            records: catalog.records,
        });
        Ok(Self {
            index,
            owner,
            config,
        })
    }
    pub fn raw(&self, id: u32) -> Result<RawDocumentV3> {
        let store = self.owner.store.as_ref().context("no document archive")?;
        Ok(store.read(&mut File::open(&store.path)?, id)?.0)
    }
    /// Optional audit of all records, including documents not visited by a query.
    pub fn audit(&self) -> Result<()> {
        let store = self.owner.store.as_ref().context("no document archive")?;
        let mut f = File::open(&store.path)?;
        for doc in &self.index.documents {
            store.read(&mut f, doc.doc_id)?;
        }
        Ok(())
    }
}
