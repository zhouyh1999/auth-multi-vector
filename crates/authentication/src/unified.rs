use super::*;
#[path = "unified_query.rs"]
mod query;
use anyhow::{Context, ensure};
use gem_auth_v3::{DocumentTreeV3, MerkleProofV3};
pub use query::check_unified_fixture;
use std::path::Path;

pub(super) const RAW_LAYOUT: u8 = 10;
pub(super) const TOKEN_LAYOUT: u8 = 11;
pub(super) const BLOCK_LAYOUT: u8 = 15;
pub(super) const POSTINGS_LAYOUT: u8 = 16;

pub const UNIFIED_METHODS: [(u8, &str); 4] = [
    (RAW_LAYOUT, "raw_unified"),
    (TOKEN_LAYOUT, "vida_per_token_unified"),
    (BLOCK_LAYOUT, "block_base"),
    (POSTINGS_LAYOUT, "block_postings"),
];
pub(super) fn unified(policy: u8) -> bool {
    UNIFIED_METHODS.iter().any(|&(p, _)| p == policy)
}
pub(super) fn arithmetic(policy: u8) -> u8 {
    match policy {
        RAW_LAYOUT => 0,
        TOKEN_LAYOUT => 1,
        BLOCK_LAYOUT | POSTINGS_LAYOUT => BLOCK_POWER_METHOD,
        p => p,
    }
}
pub(super) fn joined_books(policy: u8) -> bool {
    matches!(policy, BLOCK_LAYOUT | POSTINGS_LAYOUT)
}
fn layout_heights(policy: u8) -> [usize; 3] {
    if joined_books(policy) {
        [CODEBOOK_HEIGHT, CODEBOOK_HEIGHT, POP_HEIGHT]
    } else {
        pop_route(arithmetic(policy), false).1
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct LayoutManifest {
    version: u32,
    policy: u8,
    source: Hash,
    document_count: u32,
    heights: [usize; 3],
    profile: String,
    generator: String,
    // Logical coarse and fine pins. In Block v2 both stages open the same material.
    books: [Hash; 2],
    root: Hash,
    postings: Option<Hash>,
}
impl LayoutManifest {
    fn digest(&self) -> anyhow::Result<Hash> {
        Ok(hash(b"gem.unified.manifest.v1", self)?)
    }
    fn pins(&self) -> [Hash; 3] {
        [self.books[0], self.books[1], self.root]
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct UnifiedRelease {
    pub(super) source: TrustedSchemeSnapshotV3,
    manifest: LayoutManifest,
    signature: Vec<u8>,
}
impl UnifiedRelease {
    pub(super) fn check_population_material(
        &self,
        bundles: &Path,
        keys: &[[u8; 32]; 2],
    ) -> anyhow::Result<()> {
        let policy = self.manifest.policy;
        let algorithm = arithmetic(policy);
        let name = visit_method(algorithm)?;
        let (source, stages): (TrustedSchemeSnapshotV3, [EAuth; 3]) =
            e_decode(&std::fs::read(bundles.join(format!("{name}.bin")))?)?;
        ensure!(
            source == self.source,
            "population stage snapshot differs from layout"
        );
        let packet = VisitBundle {
            source,
            stages: stages.to_vec(),
        };
        verify_visit(&e_encode(&packet)?, keys, algorithm, 3)?;
        let rerank = &stages[2].manifest;
        let global = format!("global-h{}-r{}.auth", rerank.h, rerank.representation);
        let path = bundles.with_file_name("native-material").join(global);
        ensure!(
            std::fs::read(&path).with_context(|| path.display().to_string())?
                == e_encode(&stages[2])?,
            "global rerank signature differs from signed stage"
        );
        if !joined_books(policy) {
            for (i, rows) in book_rows(&self.source).into_iter().enumerate() {
                let root = self.manifest.books[i];
                ensure!(
                    root == stages[i].manifest.root,
                    "layout and stage codebook roots differ"
                );
                if policy == TOKEN_LAYOUT {
                    population_row_book(bundles, root, rows)?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn check_catalog(&self, dir: &Path, key: [u8; 32]) -> anyhow::Result<()> {
        let m = &self.manifest;
        let tree: DocumentTreeV3 = e_decode(&std::fs::read(tree_file(dir, m.root))?)?;
        tree.validate_levels(m.document_count, m.root)?;
        drop(tree);
        if let Some(root) = m.postings {
            let catalog = ClusterCatalog::open(dir, &self.source, key)?
                .context("missing signed postings directory")?;
            ensure!(catalog.root() == root, "unified postings root");
        }
        Ok(())
    }
    pub(super) fn joined_root(&self) -> Option<Hash> {
        joined_books(self.manifest.policy).then_some(self.manifest.books[0])
    }
    pub(super) fn audit_pins(&self) -> Vec<u8> {
        let mut pins = self.manifest.source.to_vec();
        pins.extend_from_slice(self.manifest.pins().as_flattened());
        if let Some(root) = self.manifest.postings {
            pins.extend_from_slice(&root);
        }
        pins
    }
    pub(super) fn check(&self, keys: &[[u8; 32]; 2], policy: u8) -> anyhow::Result<()> {
        let m = &self.manifest;
        validate_trusted_scheme_snapshot_v3(&self.source)?;
        ensure!(
            unified(policy)
                && self.source.owner_public_key == keys[0]
                && (!is_population_source(&self.source.signed.manifest) || keys[1] == keys[0])
                && m.version == if joined_books(policy) { 2 } else { 1 }
                && (!joined_books(policy) || m.books[0] == m.books[1])
                && m.policy == policy
                && m.source == self.source.expected_manifest_digest
                && m.document_count == self.source.signed.manifest.source().document_count
                && m.heights == layout_heights(policy)
                && m.profile == numeric::PROFILE_ID
                && m.generator == gem_matrix_proof::GENERATOR_ID_V1
                && m.postings.is_some() == (policy == POSTINGS_LAYOUT),
            "unified layout binding"
        );
        VerifyingKey::from_bytes(&keys[1])?
            .verify_strict(&m.digest()?, &Signature::from_slice(&self.signature)?)?;
        Ok(())
    }
    pub(super) fn trust(self, scope: usize) -> anyhow::Result<VisitTrust> {
        ensure!(scope <= 3);
        let m = &self.manifest;
        let base = self.source.signed.manifest.source();
        let mut stages = m.pins();
        for (i, pin) in stages.iter_mut().enumerate() {
            if scope < 3 && scope != i {
                *pin = [0; 32];
            }
        }
        Ok(VisitTrust {
            index: m.source,
            stages,
            postings: m.postings.filter(|_| scope == 3),
            book_sizes: [base.coarse_count as usize, base.fine_count as usize],
            release: Some(self),
        })
    }
}

fn document_leaf(policy: u8, components: &[Hash; 5]) -> Result<Hash> {
    let [metadata, membership, codes, adjacency, data] = components;
    if policy == POSTINGS_LAYOUT {
        hash(
            b"gem.unified.document.v1",
            &(policy, metadata, codes, adjacency, data),
        )
    } else {
        hash(
            b"gem.unified.document.v1",
            &(policy, metadata, membership, codes, adjacency, data),
        )
    }
}
fn tree_file(dir: &Path, root: Hash) -> std::path::PathBuf {
    dir.join(format!("document-{}.tree", hex::encode(root)))
}

fn check_source_documents(source: &PreparedSchemeSnapshotV3) -> anyhow::Result<()> {
    let trusted = &source.trusted;
    validate_trusted_scheme_snapshot_v3(trusted)?;
    let base = trusted.signed.manifest.source();
    let n = base.document_count as usize;
    ensure!(
        source.metadata.len() == n
            && source.index.documents.len() == n
            && source.raw_component_hashes.len() == n
    );
    let backend = SchemeBackendV3::FixedRawFp16;
    source
        .raw_tree
        .validate_levels(base.document_count, base.document_root)?;
    source
        .index
        .documents
        .par_iter()
        .enumerate()
        .try_for_each(|(i, d)| -> anyhow::Result<()> {
            let meta = &source.metadata[i];
            ensure!(
                meta.doc_id as usize == i
                    && d.doc_id == meta.doc_id
                    && d.compact_codes.len() == usize::from(meta.token_count)
            );
            let h = &source.raw_component_hashes[i];
            ensure!(
                backend_component_hash_v3(backend, meta, 0, meta)? == h[0]
                    && backend_component_hash_v3(backend, meta, 1, &d.cluster_ids)? == h[1]
                    && backend_component_hash_v3(backend, meta, 2, &d.compact_codes)? == h[2]
                    && backend_component_hash_v3(backend, meta, 3, &d.adjacency)? == h[3],
                "source fields"
            );
            ensure!(
                backend_document_leaf_v3(backend, h) == source.raw_tree.levels[0][i],
                "source document leaf"
            );
            Ok(())
        })
}

pub fn check_population_snapshot(source: PreparedSchemeSnapshotV3) -> anyhow::Result<()> {
    check_source_documents(&source)?;
    let signed = &source.trusted.signed.manifest.source;
    let public = source.public;
    ensure!(
        source.index.cluster_entries == public.entries
            && scheme_entries_digest_v3(&public.entries)?
                == source.trusted.signed.manifest.entries_digest,
        "offline graph entries"
    );
    ensure!(
        public.coarse_bits.len() == source.coarse_fixed.len()
            && public
                .coarse_bits
                .par_iter()
                .zip(&source.coarse_fixed)
                .all(
                    |(&bits, &fixed)| gem_core::compact_coordinate_v1(f32::from_bits(bits)).ok()
                        == Some(fixed)
                )
            && public.fine_bits.len() == source.fine_fixed.len()
            && public
                .fine_bits
                .par_iter()
                .zip(&source.fine_fixed)
                .all(|(&bits, &fixed)| gem_core::compact_coordinate_v1(
                    half::f16::from_bits(bits).to_f32()
                )
                .ok()
                    == Some(fixed)),
        "offline fixed codebooks"
    );
    gem_auth_v3::authenticate_public_data_v3(
        &gem_auth_v3::TrustedSnapshotV3 {
            owner_public_key: source.trusted.owner_public_key,
            expected_manifest_digest: gem_auth_v3::manifest_digest_v3(&signed.manifest)?,
            signed: signed.clone(),
        },
        public,
    )?;
    Ok(())
}

pub fn prepare_unified(
    source: &PreparedSchemeSnapshotV3,
    native: &Path,
    out: &Path,
    key: &SigningKey,
) -> anyhow::Result<()> {
    check_source_documents(source)?;
    let trusted = &source.trusted;
    let base = trusted.signed.manifest.source();
    let n = base.document_count as usize;
    let keys = [trusted.owner_public_key, key.verifying_key().to_bytes()];
    let joined_root = publish_joined_codebook(source, out, keys[1])?;
    for (policy, name) in UNIFIED_METHODS {
        let alg = arithmetic(policy);
        let old_name = visit_method(alg)?;
        let (snapshot, stages): (TrustedSchemeSnapshotV3, [EAuth; 3]) =
            e_decode(&std::fs::read(out.join(format!("{old_name}.bin")))?)?;
        ensure!(snapshot == *trusted);
        let heights = layout_heights(policy);
        for (i, a) in stages.iter().enumerate() {
            e_auth(a, keys[1])?;
            let m = &a.manifest;
            ensure!(
                m.source == trusted.expected_manifest_digest
                    && m.stage as usize == i
                    && m.dimension == usize::from(base.dimension)
                    && m.h == pop_route(alg, false).1[i]
                    && m.representation == e_repr(alg)
                    && m.leaf_count == if i == 2 { base.document_count } else { 1 }
            );
        }
        let prefix = format!("global-h{}-r{}.tree", heights[2], e_repr(alg));
        let catalog: DocumentTreeV3 = e_decode(&std::fs::read(native.join(prefix))?)?;
        let materials = catalog
            .levels
            .first()
            .and_then(|v| v.get(..n))
            .context("material leaf count")?;
        ensure!(
            DocumentTreeV3::build(materials)?.root()? == stages[2].manifest.root,
            "signed material leaves"
        );
        let leaves = materials
            .par_iter()
            .enumerate()
            .map(|(i, &material)| {
                let mut h = source.raw_component_hashes[i];
                h[4] = material;
                document_leaf(policy, &h)
            })
            .collect::<Result<Vec<_>>>()?;
        let tree = DocumentTreeV3::build(&leaves)?;
        let root = tree.root()?;
        let postings = if policy == POSTINGS_LAYOUT {
            Some(
                cluster_postings::publication_root(out, trusted, keys[1])?
                    .context("missing cluster directory")?,
            )
        } else {
            None
        };
        let manifest = LayoutManifest {
            version: if joined_books(policy) { 2 } else { 1 },
            policy,
            source: trusted.expected_manifest_digest,
            document_count: base.document_count,
            heights,
            profile: numeric::PROFILE_ID.to_owned(),
            generator: gem_matrix_proof::GENERATOR_ID_V1.to_owned(),
            books: if joined_books(policy) {
                [joined_root; 2]
            } else {
                [stages[0].manifest.root, stages[1].manifest.root]
            },
            root,
            postings,
        };
        let signature = key.sign(&manifest.digest()?).to_bytes().to_vec();
        let release = UnifiedRelease {
            source: trusted.clone(),
            manifest,
            signature,
        };
        release.check(&keys, policy)?;
        gem_cli::full_snapshot::atomic_bytes(&tree_file(out, root), &e_encode(&tree)?)?;
        let pins = release.audit_pins();
        gem_cli::full_snapshot::atomic_bytes(&out.join(format!("{name}.pins")), &pins)?;
        gem_cli::full_snapshot::atomic_bytes(
            &out.join(format!("{name}.bin")),
            &e_encode(&release)?,
        )?;
    }
    Ok(())
}

pub(super) struct UnifiedCatalog {
    release: UnifiedRelease,
    tree: DocumentTreeV3,
}
impl UnifiedCatalog {
    pub(super) fn joined_root(&self) -> Option<Hash> {
        self.release.joined_root()
    }
    pub(super) fn open(
        dir: &Path,
        policy: u8,
        keys: &[[u8; 32]; 2],
        source: Hash,
    ) -> anyhow::Result<Self> {
        let release: UnifiedRelease = e_decode(&std::fs::read(
            dir.join(format!("{}.bin", visit_method(policy)?)),
        )?)?;
        release.check(keys, policy)?;
        let tree: DocumentTreeV3 =
            e_decode(&std::fs::read(tree_file(dir, release.manifest.root))?)?;
        ensure!(
            release.manifest.source == source
                && tree.root()? == release.manifest.root
                && tree.document_count == release.manifest.document_count
        );
        Ok(Self { release, tree })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_binding_by_layout() {
        let original = [[7u8; 32]; 5];
        let mut roots = BTreeSet::new();
        for (layout, _) in UNIFIED_METHODS {
            let root = document_leaf(layout, &original).unwrap();
            assert!(roots.insert(root));
            for field in 0..5 {
                let mut updated = original;
                updated[field][0] ^= 1;
                assert_eq!(
                    document_leaf(layout, &updated).unwrap() == root,
                    layout == POSTINGS_LAYOUT && field == 1
                );
            }
        }
    }
}
