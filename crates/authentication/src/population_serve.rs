use super::*;

// Full-corpus service and independent receive path for the frozen LoTTE benchmark.
pub(super) type PopPoint = curve25519_dalek::ristretto::RistrettoPoint;
pub(super) struct PopCatalog {
    pub(super) auth: EAuth,
    pub(super) tree: Option<PopArc<gem_auth_v3::DocumentTreeV3>>,
    pub(super) material_hashes: Vec<Hash>,
    pub(super) encoded: Vec<Hash>,
    pub(super) decoded: Vec<PopPoint>,
}
pub struct PopulationService {
    pub(super) source: PreparedSchemeSnapshotV3,
    pub(super) material_owner: [u8; 32],
    pub(super) postings: Option<ClusterCatalog>,
    pub(super) layouts: BTreeMap<u8, UnifiedCatalog>,
    pub(super) offsets: Vec<u64>,
    pub(super) block_offsets: Vec<usize>,
    pub(super) fixed: Vec<i16>,
    pub(super) owners: BTreeMap<(usize, u8), PopCatalog>,
    pub(super) books: Vec<EServer>,
    pub(super) joined_book: Option<EServer>,
}
pub(super) fn pop_route(policy: u8, cached: bool) -> ([u8; 3], [usize; 3]) {
    debug_assert!(!cached);
    (
        [arithmetic(policy); 3],
        if arithmetic(policy) == BLOCK_POWER_METHOD {
            [8, 32, 128]
        } else {
            [1; 3]
        },
    )
}
pub(super) fn pop_empty_server(work: FairWork) -> EServer {
    EServer {
        work,
        source16: vec![],
        source32: vec![],
        cases: BTreeMap::new(),
        auth: BTreeMap::new(),
        materials: BTreeMap::new(),
        trees: BTreeMap::new(),
        key: [0; 32],
        indices: BTreeMap::new(),
    }
}
pub(super) fn population_row_book(
    dir: &PopPath,
    root: Hash,
    rows: usize,
) -> anyhow::Result<EMaterial> {
    let path = dir.join(format!("book-rows-{}.bin", hex::encode(root)));
    anyhow::ensure!(
        std::fs::metadata(&path)?.len() == (rows as u64) * 32,
        "VIDA codebook row count"
    );
    let material = pop_material(0, rows, vec![], pop_read_points(&path)?);
    anyhow::ensure!(
        e_leaf(&material)? == root,
        "VIDA codebook material identity"
    );
    Ok(material)
}
fn open_population_book(
    book: &mut EServer,
    dir: &PopPath,
    trusted: &TrustedSchemeSnapshotV3,
    stage: usize,
    policies: &[u8],
) -> anyhow::Result<()> {
    let n = book.work.global_rows;
    for (policy, name) in [(RAW_LAYOUT, "raw"), (TOKEN_LAYOUT, "vida_per_token")] {
        if !policies.contains(&policy) {
            continue;
        }
        let (snapshot, stages): (TrustedSchemeSnapshotV3, [EAuth; 3]) =
            e_decode(&std::fs::read(dir.join(format!("{name}.bin")))?)?;
        let auth = &stages[stage];
        e_auth(auth, trusted.owner_public_key)?;
        let m = &auth.manifest;
        let repr = e_repr(arithmetic(policy));
        anyhow::ensure!(
            snapshot == *trusted
                && m.source == trusted.expected_manifest_digest
                && m.stage as usize == stage
                && m.representation == repr
                && m.h == 1
                && m.dimension == usize::from(trusted.signed.manifest.source().dimension)
                && m.leaf_count == 1
        );
        let material = if repr == 0 {
            let material = pop_material(0, n, book.work.documents[0].clone(), vec![]);
            anyhow::ensure!(e_leaf(&material)? == m.root, "codebook material identity");
            material
        } else {
            gem_matrix_proof::prepare_projection_generators_v1(m.dimension)?;
            let material = population_row_book(dir, m.root, n)?;
            let decoded = decode_points(&material.points)?;
            book.cases.insert(
                1,
                e_case(&book.work, 1, material.points.clone(), decoded, m.root)?,
            );
            material
        };
        book.materials.insert((1, repr), vec![material]);
    }
    Ok(())
}
impl PopulationService {
    pub fn open(
        root: &PopPath,
        mut source: PreparedSchemeSnapshotV3,
        trusted: &TrustedSchemeSnapshotV3,
        offsets: Vec<u64>,
        shards: &[PopulationShard],
        initial: gem_core::QueryV3,
        policies: &[u8],
    ) -> anyhow::Result<Self> {
        validate_trusted_scheme_snapshot_v3(trusted)?;
        anyhow::ensure!(
            &source.trusted == trusted
                && source.index.documents.len()
                    == trusted.signed.manifest.source().document_count as usize
        );
        let base = trusted.signed.manifest.source();
        let n = base.document_count as usize;
        let dimension = usize::from(base.dimension);
        anyhow::ensure!(
            source.raw_tree.root()? == base.document_root
                && source.index.cluster_entries == source.public.entries
        );
        anyhow::ensure!(
            source.raw_component_hashes.len() == n
                && source.metadata.len() == n
                && offsets.len() == n + 1
        );
        anyhow::ensure!(
            shards.first().map(|s| s.doc_start) == Some(0)
                && shards.last().map(|s| s.doc_end) == Some(n)
        );
        let mut block_offsets = Vec::with_capacity(n + 1);
        block_offsets.push(0usize);
        for (i, w) in offsets.windows(2).enumerate() {
            let rows = usize::try_from(
                w[1].checked_sub(w[0])
                    .ok_or_else(|| anyhow::anyhow!("document offsets"))?,
            )?;
            anyhow::ensure!(rows == source.metadata[i].token_count as usize && rows > 0);
            block_offsets.push(block_offsets[i] + rows.div_ceil(POP_HEIGHT));
        }
        let total = *offsets.last().unwrap() as usize;
        let mut fixed = Vec::with_capacity(total * dimension);
        for s in shards {
            let packed = std::fs::read(pop_shard_file(root, s.doc_start, "fixed-i16.bin"))?;
            anyhow::ensure!(
                packed.len()
                    == (offsets[s.doc_end] - offsets[s.doc_start]) as usize * dimension * 2
            );
            fixed.extend(
                packed
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]])),
            );
        }
        anyhow::ensure!(fixed.len() == total * dimension);
        let population = is_population_source(&trusted.signed.manifest);
        anyhow::ensure!(
            !population || policies.iter().all(|&p| unified(p)),
            "population source requires an authenticated layout"
        );
        let key = if population {
            trusted.owner_public_key
        } else {
            owner_key_for_server()
        };
        // Owner bundles and native material are sibling directories in a prepared dataset.
        let postings =
            if policies.contains(&BLOCK_POWER_METHOD) || policies.contains(&POSTINGS_LAYOUT) {
                ClusterCatalog::open(&root.with_file_name("bundles"), trusted, key)?
            } else {
                None
            };
        let representations = policies
            .iter()
            .map(|&p| {
                let (m, h) = pop_route(p, false);
                (h[2], e_repr(m[2]))
            })
            .collect::<BTreeSet<_>>();
        let mut owners = BTreeMap::new();
        for (h, repr) in representations {
            let prefix = root.join(format!("global-h{h}-r{repr}"));
            let auth: EAuth = e_decode(&std::fs::read(prefix.with_extension("auth"))?)?;
            e_auth(&auth, key)?;
            anyhow::ensure!(
                auth.manifest.source == trusted.expected_manifest_digest
                    && auth.manifest.dimension == dimension
                    && auth.manifest.stage == 2
                    && auth.manifest.h == h
                    && auth.manifest.representation == repr
                    && auth.manifest.leaf_count == base.document_count
            );
            let is_layout = |p| {
                let (methods, heights) = pop_route(p, false);
                heights[2] == h && e_repr(methods[2]) == repr
            };
            let tree = if policies.iter().any(|&p| !unified(p) && is_layout(p)) {
                let tree: gem_auth_v3::DocumentTreeV3 =
                    e_decode(&std::fs::read(prefix.with_extension("tree"))?)?;
                anyhow::ensure!(
                    tree.document_count == base.document_count
                        && tree.root()? == auth.manifest.root
                );
                Some(PopArc::new(tree))
            } else {
                None
            };
            let mut material_hashes = Vec::new();
            if policies.iter().any(|&p| unified(p) && is_layout(p)) {
                let file = if repr == 0 {
                    "leaves-raw.bin".to_owned()
                } else {
                    format!("leaves-{h}.bin")
                };
                material_hashes.reserve_exact(n);
                for shard in shards {
                    let leaves = pop_read_points(&pop_shard_file(root, shard.doc_start, &file))?;
                    anyhow::ensure!(leaves.len() == shard.doc_end - shard.doc_start);
                    material_hashes.extend(leaves);
                }
                anyhow::ensure!(material_hashes.len() == n);
            }
            let mut encoded = Vec::new();
            let mut decoded = Vec::new();
            if repr == 1 {
                let count = if h == 1 { total } else { block_offsets[n] };
                encoded.reserve_exact(count);
                decoded.reserve_exact(count);
                for s in shards {
                    let points = pop_read_points(&pop_shard_file(
                        root,
                        s.doc_start,
                        &format!("points-{h}.bin"),
                    ))?;
                    let expected = if h == 1 {
                        (offsets[s.doc_end] - offsets[s.doc_start]) as usize
                    } else {
                        block_offsets[s.doc_end] - block_offsets[s.doc_start]
                    };
                    anyhow::ensure!(points.len() == expected);
                    decoded.extend(decode_points(&points)?);
                    encoded.extend(points);
                }
            }
            owners.insert(
                (h, repr),
                PopCatalog {
                    auth,
                    tree,
                    material_hashes,
                    encoded,
                    decoded,
                },
            );
        }
        let request = SchemeRequestV3 {
            manifest_digest: trusted.expected_manifest_digest,
            query: initial,
            backend: SchemeBackendV3::FixedRawFp16,
            public_mode: gem_auth_v3::PublicModeV3::Cold,
        };
        let mut books = vec![];
        for (i, coords) in [&source.coarse_fixed, &source.fine_fixed]
            .into_iter()
            .enumerate()
        {
            let (name, stage) = e_stage(i as u8)?;
            let n = coords.len() / dimension;
            let work = FairWork {
                name,
                stage,
                request: request.clone(),
                documents: vec![coords.clone()],
                matrices: vec![(0, n, vec![])],
                source: trusted.expected_manifest_digest,
                global_rows: n,
            };
            let mut book = pop_empty_server(work);
            book.source16 = vec![if i == 1 {
                source.public.fine_bits.clone()
            } else {
                vec![]
            }];
            book.source32 = vec![if i == 0 {
                source.public.coarse_bits.clone()
            } else {
                vec![]
            }];
            let hs = policies
                .iter()
                .filter(|&&p| !joined_books(p))
                .map(|&p| pop_route(p, false).1[i])
                .collect::<Vec<_>>();
            if !hs.is_empty() {
                if population {
                    open_population_book(
                        &mut book,
                        &root.with_file_name("bundles"),
                        trusted,
                        i,
                        policies,
                    )?;
                } else {
                    e_prepare(&mut book, &hs, [19; 32])?;
                }
            }
            books.push(book);
        }
        let layouts = policies
            .iter()
            .copied()
            .filter(|p| unified(*p))
            .map(|p| {
                Ok((
                    p,
                    UnifiedCatalog::open(
                        &root.with_file_name("bundles"),
                        p,
                        &[trusted.owner_public_key, key],
                        trusted.expected_manifest_digest,
                    )?,
                ))
            })
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
        let mut roots = layouts.values().filter_map(UnifiedCatalog::joined_root);
        let joined_book = if let Some(pin) = roots.next() {
            anyhow::ensure!(
                roots.all(|root| root == pin),
                "inconsistent joined codebook roots"
            );
            Some(open_joined_codebook(
                &root.with_file_name("bundles"),
                pin,
                &source,
                &request,
            )?)
        } else {
            None
        };
        if policies.iter().all(|&p| unified(p)) {
            // Historical snapshots include the old indexes. New requests need only their
            // authenticated field digests for openings, plus the new layout trees.
            source.raw_tree.levels.clear();
            source.tree.levels.clear();
        }
        Ok(Self {
            layouts,
            material_owner: key,
            source,
            postings,
            offsets,
            block_offsets,
            fixed,
            owners,
            books,
            joined_book,
        })
    }

    pub(super) fn request(&self, q: &gem_core::QueryV3) -> SchemeRequestV3 {
        SchemeRequestV3 {
            manifest_digest: self.source.trusted.expected_manifest_digest,
            query: q.clone(),
            backend: SchemeBackendV3::FixedRawFp16,
            public_mode: gem_auth_v3::PublicModeV3::Cold,
        }
    }

    pub(super) fn book_tables(
        &mut self,
        r: &SchemeRequestV3,
        q: &FixedQueryV3,
    ) -> anyhow::Result<()> {
        for book in &mut self.books {
            book.work.request = r.clone();
            book.work.matrices[0].2 = fixed_similarity_table_v3(q, &book.work.documents[0])?;
        }
        Ok(())
    }

    pub(super) fn search(&self, q: &FixedQueryV3) -> anyhow::Result<FixedExecutionV3> {
        let coarse = &self.books[0].work.matrices[0].2;
        let fine = &self.books[1].work.matrices[0];
        self.search_with_books(q, coarse, fine.2.clone())
    }

    pub(super) fn search_with_books(
        &self,
        q: &FixedQueryV3,
        coarse: &[Similarity],
        fine: Vec<Similarity>,
    ) -> anyhow::Result<FixedExecutionV3> {
        let entries = &self.source.index.cluster_entries;
        let tables = FixedMetricTablesV3::from_complete_tables(
            coarse,
            fine,
            book_rows(&self.source.trusted)[1],
            q,
            entries,
        )?;
        Ok(replay_fixed_search_v3(
            &self.source.index,
            entries,
            q,
            &tables,
        )?)
    }

    pub(super) fn rerank_stage(
        &self,
        r: &SchemeRequestV3,
        q: &FixedQueryV3,
        ids: &[u32],
        method: u8,
        h: usize,
        score: bool,
    ) -> anyhow::Result<EServer> {
        let repr = e_repr(method);
        let owner = &self.owners[&(h, repr)];
        let bounds = ids
            .iter()
            .map(|&id| (id, self.source.metadata[id as usize].token_count as usize))
            .collect::<Vec<_>>();
        let docs = bounds
            .par_iter()
            .map(|&(id, n)| {
                let dimension = usize::from(q.source.dimension);
                let start = self.offsets[id as usize] as usize * dimension;
                self.fixed[start..start + n * dimension].to_vec()
            })
            .collect::<Vec<_>>();
        let matrices = if score {
            e_matrices(q, &docs, &bounds)?
        } else {
            bounds.iter().map(|&(id, n)| (id, n, Vec::new())).collect()
        };
        let work = FairWork {
            name: "rerank".into(),
            stage: ProjectionStageV1::Reranking,
            request: r.clone(),
            documents: docs,
            matrices,
            source: r.manifest_digest,
            global_rows: usize::from(self.source.trusted.signed.manifest.source().max_doc_tokens),
        };
        let mut stage = pop_empty_server(work);
        stage.key = self.material_owner;
        let mut material = Vec::with_capacity(ids.len());
        let mut points = vec![];
        let mut decoded = vec![];
        for (i, &(id, n)) in bounds.iter().enumerate() {
            if repr == 0 {
                material.push(pop_material(id, n, stage.work.documents[i].clone(), vec![]));
            } else {
                let start = if h == 1 {
                    self.offsets[id as usize] as usize
                } else {
                    self.block_offsets[id as usize]
                };
                let end = start + n.div_ceil(h);
                let local = &owner.encoded[start..end];
                material.push(pop_material(id, n, vec![], local.to_vec()));
                points.extend_from_slice(local);
                decoded.extend_from_slice(&owner.decoded[start..end]);
            }
        }
        if repr == 1 {
            let pin = hash(b"four-method.snapshot.v1", &owner.auth.manifest)?;
            stage
                .cases
                .insert(h, e_case(&stage.work, h, points, decoded, pin)?);
        }
        let k = (h, repr);
        stage.auth.insert(k, owner.auth.clone());
        stage.materials.insert(k, material);
        stage.indices.insert(k, ids.to_vec());
        if let Some(tree) = &owner.tree {
            stage.trees.insert(k, PopArc::clone(tree));
        }
        Ok(stage)
    }

    pub(super) fn structure(
        &self,
        ex: &FixedExecutionV3,
        results: Vec<FixedNodeDistanceV3>,
        postings: bool,
    ) -> anyhow::Result<SchemeRetrievalVoV3> {
        let s = &self.source;
        let u = &ex.component_usage;
        let opened = if postings { &u.codes } else { &u.membership };
        let ids = opened.iter().copied().collect::<Vec<_>>();
        let documents = ids
            .iter()
            .map(|&id| {
                let i = id as usize;
                let d = &s.index.documents[i];
                let h = &s.raw_component_hashes[i];
                SchemeDocumentOpeningV3 {
                    metadata: s.metadata[i].clone(),
                    membership: if postings {
                        ComponentOpening::Digest(h[1])
                    } else {
                        ComponentOpening::Revealed(d.cluster_ids.clone())
                    },
                    codes: if u.codes.contains(&id) {
                        ComponentOpening::Revealed(d.compact_codes.clone())
                    } else {
                        ComponentOpening::Digest(h[2])
                    },
                    adjacency: if u.adjacency.contains(&id) {
                        ComponentOpening::Revealed(d.adjacency.clone())
                    } else {
                        ComponentOpening::Digest(h[3])
                    },
                    vector: DocumentVectorOpeningV3::Raw(ComponentOpening::Digest(h[4])),
                }
            })
            .collect();
        Ok(SchemeRetrievalVoV3 {
            backend: SchemeBackendV3::FixedRawFp16,
            public_mode: gem_auth_v3::PublicModeV3::Cold,
            public: Some(SchemePublicPayloadV3 {
                entries: s.index.cluster_entries.clone(),
                raw_centroids: None,
            }),
            documents,
            proof: s.raw_tree.prove(&ids)?,
            metrics: None,
            reranking: None,
            results,
        })
    }

    pub(super) fn server(
        &mut self,
        request: &[u8],
    ) -> anyhow::Result<(Vec<u8>, BTreeMap<String, usize>, serde_json::Value)> {
        let (r, postings_pin): (EFullRequest, _) = decode_with_pin(request)?;
        anyhow::ensure!(
            postings_pin.is_none() || r.method == BLOCK_POWER_METHOD,
            "unexpected cluster proof request"
        );
        let q = validate_scheme_request_v3(&self.source.trusted, &r.request)?;
        let (methods, heights) = pop_route(r.method, r.cache);
        anyhow::ensure!(r.heights == heights && !r.cache && [0, 1, 2, 5].contains(&r.method));
        let t = Instant::now();
        self.book_tables(&r.request, &q)?;
        let codebook_ms = db_ms(t);
        let t = Instant::now();
        let ex = self.search(&q)?;
        let search_ms = db_ms(t);
        let t = Instant::now();
        let ids = ex.component_usage.raw.iter().copied().collect::<Vec<_>>();
        let rerank = self.rerank_stage(&r.request, &q, &ids, methods[2], heights[2], true)?;
        let results = rerank_fixed_matrices_v3(&q, &rerank.work.matrices)?;
        let rerank_ms = db_ms(t);
        let t = Instant::now();
        let posting_proof = postings_pin
            .map(|pin| {
                self.postings
                    .as_ref()
                    .ok_or_else(|| {
                        anyhow::anyhow!("requested cluster catalog is missing; prepare the dataset")
                    })?
                    .prove(&ex.trace.selected_clusters, pin)
            })
            .transpose()?;
        let structure = self.structure(&ex, results, posting_proof.is_some())?;
        let structure_ms = db_ms(t);
        let mut payloads = vec![];
        let mut requests = vec![];
        let mut parts = BTreeMap::new();
        let mut phases = vec![];
        for (i, stage) in self
            .books
            .iter()
            .chain(std::iter::once(&rerank))
            .enumerate()
        {
            let sr = e_request(stage, methods[i], heights[i], r.cache)?;
            let (bytes, times, cost) =
                e_server_tables(stage, &e_encode(&sr)?, false, Some(&stage.work.matrices))?;
            for (name, size) in cost {
                *parts.entry(name).or_default() += size;
            }
            requests.push(sr);
            payloads.push(bytes);
            phases.push(times);
        }
        let v = EFullResponse {
            version: if posting_proof.is_some() {
                FULL_POSTINGS_VERSION
            } else {
                E_VERSION
            },
            requests,
            stages: payloads,
            structure,
            source: self.source.trusted.clone(),
        };
        let t = Instant::now();
        let mut bytes = e_encode(&v)?;
        let stage_bytes = parts.values().sum::<usize>();
        parts.insert(
            "search_structure_source_signature_result_and_full_framing_bytes".into(),
            bytes.len() - stage_bytes,
        );
        if let Some(proof) = posting_proof {
            let encoded = e_encode(&proof)?;
            parts.insert("cluster_postings_bytes".into(), encoded.len());
            bytes.extend_from_slice(&encoded);
        }
        anyhow::ensure!(bytes.len() as u64 <= E_LIMIT, "full response size");
        let phase = serde_json::json!({"codebook_tables_ms":codebook_ms,"search_ms":search_ms,"rerank_and_material_ms":rerank_ms,
            "cluster_postings":postings_pin.is_some(),"selected_clusters":ex.trace.selected_clusters.len(),
            "membership_documents":ex.component_usage.membership.len(),"scored_documents":ex.component_usage.codes.len(),
            "opened_documents":v.structure.documents.len(),
            "source_structure_ms":structure_ms,"full_encode_ms":db_ms(t),"stages":phases,"candidates":ids.len(),"ranked":v.structure.results.len()});
        Ok((bytes, parts, phase))
    }

    pub fn standalone_candidates(&mut self, q: &gem_core::QueryV3) -> anyhow::Result<Vec<u32>> {
        let r = self.request(q);
        let compact = validate_scheme_request_v3(&self.source.trusted, &r)?;
        self.book_tables(&r, &compact)?;
        Ok(self
            .search(&compact)?
            .component_usage
            .raw
            .into_iter()
            .collect())
    }
}
