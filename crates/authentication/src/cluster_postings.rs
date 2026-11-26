//! Complete coarse-cluster postings for first-visit block proofs.
use super::*;
use anyhow::{Context, ensure};
use gem_auth_v3::{DocumentTreeV3, MerkleProofV3};
use std::{
    fs::File,
    io::{ErrorKind, Read},
    path::Path,
};

const DIRECTORY_FILE: &str = "cluster-postings-v1.directory";

fn lists_file(dir: &Path, root: Hash) -> std::path::PathBuf {
    dir.join(format!("cluster-postings-{}.bin", hex::encode(root)))
}

#[derive(Clone, Serialize, Deserialize)]
struct Directory {
    version: u32,
    source: Hash,
    documents: u32,
    clusters: u32,
    root: Hash,
}

impl Directory {
    fn signing_digest(&self) -> anyhow::Result<Hash> {
        Ok(hash(b"auth-gem.cluster-postings.directory.v1", self)?)
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct SignedDirectory {
    directory: Directory,
    signature: Vec<u8>,
}

impl SignedDirectory {
    fn verify(
        &self,
        source: Hash,
        documents: u32,
        clusters: u32,
        key: [u8; 32],
    ) -> anyhow::Result<()> {
        let d = &self.directory;
        ensure!(
            d.version == 1
                && d.source == source
                && d.documents == documents
                && d.clusters == clusters,
            "cluster directory snapshot or dimensions"
        );
        VerifyingKey::from_bytes(&key)?.verify_strict(
            &d.signing_digest()?,
            &Signature::from_slice(&self.signature)?,
        )?;
        Ok(())
    }
}

// Each leaf contains either an empty list, sorted delta-varints (tag 0), or a bitmap (tag 1).
fn encode_list(ids: &[u32], documents: u32) -> Vec<u8> {
    if ids.is_empty() {
        return Vec::new();
    }
    let mut gaps = vec![0];
    let mut previous = 0;
    for &id in ids {
        let mut gap = id - previous;
        while gap >= 128 {
            gaps.push((gap as u8 & 127) | 128);
            gap >>= 7;
        }
        gaps.push(gap as u8);
        previous = id;
    }
    let bitmap_len = 1 + documents.div_ceil(8) as usize;
    if gaps.len() <= bitmap_len {
        return gaps;
    }
    let mut bitmap = vec![0; bitmap_len];
    bitmap[0] = 1;
    for &id in ids {
        bitmap[1 + id as usize / 8] |= 1 << (id % 8);
    }
    bitmap
}

fn read_gap(data: &mut &[u8]) -> anyhow::Result<u32> {
    let mut gap = 0;
    for shift in (0..=28).step_by(7) {
        let (&byte, rest) = data.split_first().context("truncated posting gap")?;
        *data = rest;
        ensure!(shift < 28 || byte < 16, "posting gap overflow");
        gap |= u32::from(byte & 127) << shift;
        if byte < 128 {
            ensure!(shift == 0 || byte != 0, "nonminimal posting gap");
            return Ok(gap);
        }
    }
    anyhow::bail!("posting gap overflow")
}

fn visit_list(bytes: &[u8], documents: u32, mut visit: impl FnMut(u32)) -> anyhow::Result<()> {
    let Some((&tag, mut data)) = bytes.split_first() else {
        return Ok(());
    };
    match tag {
        0 => {
            ensure!(!data.is_empty(), "empty delta encoding");
            let mut previous: Option<u32> = None;
            while !data.is_empty() {
                let gap = read_gap(&mut data)?;
                ensure!(previous.is_none() || gap > 0, "duplicate document ID");
                let id = previous
                    .unwrap_or(0)
                    .checked_add(gap)
                    .context("posting ID overflow")?;
                ensure!(id < documents, "posting ID out of range");
                visit(id);
                previous = Some(id);
            }
        }
        1 => {
            ensure!(
                data.len() == documents.div_ceil(8) as usize,
                "posting bitmap length"
            );
            let mut nonempty = false;
            for (i, &byte) in data.iter().enumerate() {
                let mut bits = byte;
                while bits != 0 {
                    let id = i as u32 * 8 + bits.trailing_zeros();
                    ensure!(id < documents, "posting bitmap padding");
                    visit(id);
                    nonempty = true;
                    bits &= bits - 1;
                }
            }
            ensure!(nonempty, "empty bitmap encoding");
        }
        _ => anyhow::bail!("unknown cluster list encoding"),
    }
    Ok(())
}

fn posting_leaf(cluster: u32, bytes: &[u8]) -> Hash {
    let mut data = Vec::with_capacity(4 + bytes.len());
    data.extend_from_slice(&cluster.to_le_bytes());
    data.extend_from_slice(bytes);
    gem_core::hash_bytes(b"gem.coarse-membership.posting.v1", &data)
}

fn posting_tree(lists: &[Vec<u8>]) -> anyhow::Result<DocumentTreeV3> {
    let hashes = lists
        .par_iter()
        .enumerate()
        .map(|(cluster, bytes)| posting_leaf(cluster as u32, bytes))
        .collect::<Vec<_>>();
    Ok(DocumentTreeV3::build(&hashes)?)
}

/// The material owner signs only after checking the forward memberships against the
/// document root signed by the index owner. The query service only reads this file.
pub fn prepare_cluster_postings(
    source: &PreparedSchemeSnapshotV3,
    key: &SigningKey,
    out: &Path,
) -> anyhow::Result<()> {
    let trusted = &source.trusted;
    validate_trusted_scheme_snapshot_v3(trusted)?;
    let base = trusted.signed.manifest.source();
    let n = base.document_count as usize;
    let docs = &source.index.documents;
    let entries = &source.index.cluster_entries;
    ensure!(
        docs.len() == n
            && source.metadata.len() == n
            && source.raw_component_hashes.len() == n
            && entries.len() == base.coarse_count as usize
            && scheme_entries_digest_v3(entries)? == trusted.signed.manifest.entries_digest,
        "cluster catalog inputs"
    );
    let backend = SchemeBackendV3::FixedRawFp16;
    let leaves = docs
        .par_iter()
        .enumerate()
        .map(|(i, doc)| -> anyhow::Result<Hash> {
            let meta = &source.metadata[i];
            ensure!(
                meta.doc_id as usize == i
                    && doc.doc_id == meta.doc_id
                    && !doc.cluster_ids.is_empty()
                    && ordered(&doc.cluster_ids, base.coarse_count),
                "noncanonical source membership"
            );
            let mut hashes = source.raw_component_hashes[i];
            hashes[1] = backend_component_hash_v3(backend, meta, 1, &doc.cluster_ids)?;
            Ok(backend_document_leaf_v3(backend, &hashes))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(
        DocumentTreeV3::build(&leaves)?.root()? == base.document_root,
        "membership does not match signed document root"
    );
    let mut ids_by_cluster = vec![Vec::new(); entries.len()];
    for doc in docs {
        for &cluster in &doc.cluster_ids {
            ids_by_cluster[cluster as usize].push(doc.doc_id);
        }
    }
    let lists = ids_by_cluster
        .into_par_iter()
        .zip(entries)
        .map(|(ids, entry)| -> anyhow::Result<_> {
            ensure!(
                entry.map_or(ids.is_empty(), |id| ids.binary_search(&id).is_ok()),
                "cluster entry membership"
            );
            Ok(encode_list(&ids, base.document_count))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let directory = Directory {
        version: 1,
        source: trusted.expected_manifest_digest,
        documents: base.document_count,
        clusters: base.coarse_count,
        root: posting_tree(&lists)?.root()?,
    };
    let signature = key.sign(&directory.signing_digest()?).to_bytes().to_vec();
    let signed = SignedDirectory {
        directory,
        signature,
    };
    // Install immutable data first. A reader of either directory revision sees its own lists.
    gem_cli::full_snapshot::save_offline(&lists_file(out, signed.directory.root), &lists)?;
    gem_cli::full_snapshot::atomic_bytes(&out.join(DIRECTORY_FILE), &e_encode(&signed)?)
}

fn read_header(
    dir: &Path,
    trusted: &TrustedSchemeSnapshotV3,
    key: [u8; 32],
) -> anyhow::Result<Option<SignedDirectory>> {
    let file = match File::open(dir.join(DIRECTORY_FILE)) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut bytes = Vec::new();
    file.take(513).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 512, "cluster directory size");
    let signed: SignedDirectory = e_decode(&bytes)?;
    let base = trusted.signed.manifest.source();
    signed.verify(
        trusted.expected_manifest_digest,
        base.document_count,
        base.coarse_count,
        key,
    )?;
    Ok(Some(signed))
}

pub(super) fn publication_root(
    dir: &Path,
    trusted: &TrustedSchemeSnapshotV3,
    key: [u8; 32],
) -> anyhow::Result<Option<Hash>> {
    Ok(read_header(dir, trusted, key)?.map(|signed| signed.directory.root))
}

pub(super) struct ClusterCatalog {
    signed: SignedDirectory,
    lists: Vec<Vec<u8>>,
    tree: DocumentTreeV3,
}

impl ClusterCatalog {
    pub(super) fn root(&self) -> Hash {
        self.signed.directory.root
    }
    pub(super) fn open(
        dir: &Path,
        trusted: &TrustedSchemeSnapshotV3,
        key: [u8; 32],
    ) -> anyhow::Result<Option<Self>> {
        let Some(signed) = read_header(dir, trusted, key)? else {
            return Ok(None);
        };
        let lists: Vec<Vec<u8>> =
            gem_cli::full_snapshot::load_offline(&lists_file(dir, signed.directory.root))?;
        ensure!(
            lists.len() == signed.directory.clusters as usize,
            "cluster catalog length"
        );
        let tree = posting_tree(&lists)?;
        ensure!(
            tree.root()? == signed.directory.root,
            "cluster catalog root"
        );
        Ok(Some(Self {
            signed,
            lists,
            tree,
        }))
    }

    pub(super) fn prove(&self, selected: &[u32], pin: Hash) -> anyhow::Result<ClusterProof> {
        ensure!(
            pin == self.signed.directory.root,
            "requested cluster directory"
        );
        let path = self.tree.prove(selected)?;
        let lists = selected
            .iter()
            .map(|&c| self.lists[c as usize].clone())
            .collect();
        Ok(ClusterProof {
            signed: self.signed.clone(),
            lists,
            path,
        })
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct ClusterProof {
    signed: SignedDirectory,
    pub(super) lists: Vec<Vec<u8>>,
    path: MerkleProofV3,
}

pub(super) struct VerifiedPostings {
    members: Vec<u64>,
    pub(super) entries: BTreeMap<u32, u32>,
}

impl VerifiedPostings {
    pub(super) fn contains(&self, id: u32) -> bool {
        self.members
            .get(id as usize / 64)
            .is_some_and(|word| word & (1u64 << (id % 64)) != 0)
    }
}

impl ClusterProof {
    pub(super) fn verify(
        self,
        pin: Hash,
        key: [u8; 32],
        trusted: &TrustedSchemeSnapshotV3,
        selected: &[u32],
        entries: &[Option<u32>],
    ) -> anyhow::Result<VerifiedPostings> {
        let base = trusted.signed.manifest.source();
        self.signed.verify(
            trusted.expected_manifest_digest,
            base.document_count,
            base.coarse_count,
            key,
        )?;
        ensure!(
            self.signed.directory.root == pin
                && entries.len() == base.coarse_count as usize
                && self.lists.len() == selected.len()
                && ordered(selected, base.coarse_count),
            "selected cluster coverage"
        );
        let leaves = selected
            .iter()
            .zip(&self.lists)
            .map(|(&c, bytes)| (c, posting_leaf(c, bytes)))
            .collect::<Vec<_>>();
        verify_document_multiproof_v3(base.coarse_count, pin, &leaves, &self.path)?;
        let mut verified = VerifiedPostings {
            members: vec![0; base.document_count.div_ceil(64) as usize],
            entries: BTreeMap::new(),
        };
        for (&cluster, data) in selected.iter().zip(self.lists) {
            let expected = entries[cluster as usize];
            ensure!(
                data.is_empty() == expected.is_none(),
                "empty cluster or missing entry"
            );
            let mut found = false;
            visit_list(&data, base.document_count, |id| {
                verified.members[id as usize / 64] |= 1u64 << (id % 64);
                found |= expected == Some(id);
            })?;
            if let Some(entry) = expected {
                ensure!(found, "entry is absent from its own cluster");
                verified.entries.insert(cluster, entry);
            }
        }
        Ok(verified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posting_codecs_cover_empty_sparse_dense_and_invalid_ids() -> anyhow::Result<()> {
        for ids in [vec![], vec![0], vec![0, 127, 255, 384], (0..400).collect()] {
            let mut decoded = Vec::new();
            visit_list(&encode_list(&ids, 400), 400, |id| decoded.push(id))?;
            assert_eq!(decoded, ids);
        }
        assert_eq!(encode_list(&[0, 256], 400)[0], 0);
        assert_eq!(encode_list(&(0..400).collect::<Vec<_>>(), 400)[0], 1);
        for invalid in [
            &[0][..],
            &[0, 1, 0],
            &[0, 128],
            &[0, 128, 0],
            &[0, 10],
            &[0, 255, 255, 255, 255, 16],
            &[1, 0, 128],
            &[1, 0, 0],
            &[2],
        ] {
            assert!(visit_list(invalid, 10, |_| {}).is_err());
        }
        Ok(())
    }

    #[test]
    fn only_complete_selected_lists_from_the_pinned_owner_can_drive_replay() -> anyhow::Result<()> {
        let published = include_bytes!("../../../tests/fixtures/sample/public/block_fast.all.bin");
        let bundle: VisitBundle = e_decode(published)?;
        let source = &bundle.source;
        let base = source.signed.manifest.source();
        let key = SigningKey::from_bytes(&[42; 32]);
        let public_key = key.verifying_key().to_bytes();
        let mut lists = vec![vec![]; base.coarse_count as usize];
        lists[0] = encode_list(&[0, 1], base.document_count);
        lists[2] = encode_list(&[1, 2], base.document_count);
        let mut entries = vec![None; lists.len()];
        entries[0] = Some(0);
        entries[2] = Some(2);
        let tree = posting_tree(&lists)?;
        let root = tree.root()?;
        let directory = Directory {
            version: 1,
            source: source.expected_manifest_digest,
            documents: base.document_count,
            clusters: base.coarse_count,
            root,
        };
        let signed = SignedDirectory {
            signature: key.sign(&directory.signing_digest()?).to_bytes().to_vec(),
            directory,
        };
        let catalog = ClusterCatalog {
            signed,
            lists,
            tree,
        };
        let selected = [0, 1, 2];
        let prove = || catalog.prove(&selected, root);
        let verify = |p: ClusterProof, pin, key, es: &[Option<u32>]| {
            p.verify(pin, key, source, &selected, es)
        };
        let v = verify(prove()?, root, public_key, &entries)?;
        assert!((0..3).all(|id| v.contains(id)) && !v.contains(3));
        assert_eq!(v.entries, BTreeMap::from([(0, 0), (2, 2)]));
        assert!(verify(prove()?, [0; 32], public_key, &entries).is_err());
        assert!(
            verify(
                prove()?,
                root,
                SigningKey::from_bytes(&[43; 32]).verifying_key().to_bytes(),
                &entries
            )
            .is_err()
        );
        let mut wrong_source = prove()?;
        wrong_source.signed.directory.source[0] ^= 1;
        assert!(verify(wrong_source, root, public_key, &entries).is_err());
        let mut missing = prove()?;
        missing.lists.remove(1); // Even the selected empty cluster is required.
        assert!(verify(missing, root, public_key, &entries).is_err());
        let mut swapped = prove()?;
        swapped.lists.swap(0, 2);
        assert!(verify(swapped, root, public_key, &entries).is_err());
        let mut incomplete = prove()?;
        incomplete.lists[0] = encode_list(&[0], base.document_count);
        assert!(verify(incomplete, root, public_key, &entries).is_err());
        entries[2] = Some(0); // Present in the union, absent from cluster 2.
        assert!(verify(prove()?, root, public_key, &entries).is_err());
        Ok(())
    }
}
