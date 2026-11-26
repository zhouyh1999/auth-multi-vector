use super::*;
use crate::compact::measure_visit::VisitBill;
use gem_search::ComponentUsageV3;

#[derive(Serialize, Deserialize)]
struct Query {
    request: SchemeRequestV3,
    policy: u8,
    scope: u8,
    manifest: Hash,
    candidates: Vec<u32>,
}
impl Query {
    fn codebook_statement(&self, rows: usize) -> ERequest {
        let mut statement = self.stage(0, vec![(0, rows)]);
        statement.stage = CODEBOOK_STAGE;
        statement
    }
    fn stage(&self, i: usize, ids: Vec<(u32, usize)>) -> ERequest {
        ERequest {
            request: self.request.clone(),
            stage: i as u8,
            method: arithmetic(self.policy),
            h: layout_heights(self.policy)[i],
            cache: false,
            ids,
            snapshot: self.manifest,
        }
    }
    fn check(&self, release: &UnifiedRelease) -> anyhow::Result<FixedQueryV3> {
        ensure!(
            self.request.backend == SchemeBackendV3::FixedRawFp16,
            "unified request backend"
        );
        ensure!(
            self.manifest == release.manifest.digest()?
                && self.policy == release.manifest.policy
                && self.scope <= 3,
            "unified request layout"
        );
        if self.scope == 2 {
            ensure!(
                !self.candidates.is_empty()
                    && self.candidates.len() <= self.request.query.params.rerank_k as usize
                    && ordered(&self.candidates, release.manifest.document_count),
                "rerank candidates"
            );
        } else {
            ensure!(self.candidates.is_empty(), "unexpected candidates");
        }
        Ok(validate_scheme_request_v3(&release.source, &self.request)?)
    }
}

#[derive(Serialize, Deserialize)]
enum Data {
    Digest(Hash),
    Raw(Vec<i16>),
    Commitments(Vec<Hash>),
}
#[derive(Serialize, Deserialize)]
struct Document {
    metadata: MetadataV3,
    codes: ComponentOpening<Vec<u32>>,
    adjacency: ComponentOpening<Vec<u32>>,
    data: Data,
}
#[derive(Serialize, Deserialize)]
struct Documents {
    rows: Vec<Document>,
    membership: Vec<ComponentOpening<Vec<u32>>>,
    path: MerkleProofV3,
}
struct VerifiedDocuments {
    structure: Vec<SchemeDocumentOpeningV3>,
    materials: Vec<EMaterial>,
    members: BTreeSet<u32>,
}
impl Documents {
    fn verify(self, release: &UnifiedRelease) -> anyhow::Result<VerifiedDocuments> {
        let m = &release.manifest;
        let base = release.source.signed.manifest.source();
        let postings = m.policy == POSTINGS_LAYOUT;
        ensure!(
            self.membership.len() == if postings { 0 } else { self.rows.len() },
            "membership layout"
        );
        let backend = SchemeBackendV3::FixedRawFp16;
        let mut leaves = Vec::with_capacity(self.rows.len());
        let mut materials = Vec::new();
        let mut structure = Vec::new();
        let mut members = BTreeSet::new();
        let mut forward = self.membership.into_iter();
        for d in self.rows {
            let meta = d.metadata;
            let id = meta.doc_id;
            let n = usize::from(meta.token_count);
            ensure!(
                n > 0 && meta.token_count <= base.max_doc_tokens && id < base.document_count,
                "document metadata"
            );
            let membership = forward.next().unwrap_or(ComponentOpening::Digest([0; 32]));
            if let ComponentOpening::Revealed(ids) = &membership {
                ensure!(
                    !ids.is_empty() && ordered(ids, base.coarse_count),
                    "cluster list"
                );
                members.insert(id);
            }
            if let ComponentOpening::Revealed(codes) = &d.codes {
                ensure!(
                    codes.len() == n && codes.iter().all(|&x| x < base.fine_count),
                    "fine code shape"
                );
            }
            if let ComponentOpening::Revealed(adj) = &d.adjacency {
                ensure!(
                    adj.len() <= usize::from(base.graph_params.m0)
                        && adj.iter().all(|&x| x < base.document_count && x != id),
                    "adjacency"
                );
            }
            let data = match d.data {
                Data::Digest(h) => h,
                value => {
                    let item = match value {
                        Data::Raw(v) if m.policy == RAW_LAYOUT => pop_material(id, n, v, vec![]),
                        Data::Commitments(v) if m.policy != RAW_LAYOUT => {
                            pop_material(id, n, vec![], v)
                        }
                        _ => anyhow::bail!("document material type"),
                    };
                    let h = e_leaf(&item)?;
                    materials.push(item);
                    h
                }
            };
            let h = [
                backend_component_hash_v3(backend, &meta, 0, &meta)?,
                if postings {
                    [0; 32]
                } else {
                    open_hash(backend, &meta, 1, &membership)?
                },
                open_hash(backend, &meta, 2, &d.codes)?,
                open_hash(backend, &meta, 3, &d.adjacency)?,
                data,
            ];
            leaves.push((id, document_leaf(m.policy, &h)?));
            // SparseAccess only consumes graph fields; data above has its own typed verifier.
            structure.push(SchemeDocumentOpeningV3 {
                metadata: meta,
                membership,
                codes: d.codes,
                adjacency: d.adjacency,
                vector: DocumentVectorOpeningV3::Raw(ComponentOpening::Digest(data)),
            });
        }
        verify_document_multiproof_v3(m.document_count, m.root, &leaves, &self.path)?;
        Ok(VerifiedDocuments {
            structure,
            materials,
            members,
        })
    }
}
#[derive(Serialize, Deserialize)]
struct Proof {
    table: Vec<i32>,
    projection: Option<gem_matrix_proof::ProjectionArgumentV1>,
    arguments: Vec<Vec<u8>>,
    claims: Vec<[u8; 32]>,
}
impl Proof {
    fn blank() -> EResponse {
        EResponse {
            version: E_VERSION,
            request_hash: [0; 32],
            auth: None,
            openings: vec![],
            path: Default::default(),
            table: vec![],
            direct: vec![],
            projection: None,
            arguments: vec![],
            claims: vec![],
        }
    }
    fn make(s: &EServer, r: &ERequest) -> anyhow::Result<Self> {
        let mut vo = Self::blank();
        if r.method != 0 {
            vo.table = pack_y(&s.work.matrices, usize::from(r.request.query.token_count));
            let old = &s.cases[&r.h];
            let case = e_case(
                &s.work,
                r.h,
                old.commitments.clone(),
                old.points.clone(),
                r.snapshot,
            )?;
            e_prove(&s.work, &case, r, &mut vo, old.prepared.as_ref())?;
        }
        Ok(Self {
            table: vo.table,
            projection: vo.projection,
            arguments: vo.arguments,
            claims: vo.claims,
        })
    }
    fn verify(self, r: &ERequest, material: &[EMaterial]) -> anyhow::Result<CandidateMatricesV3> {
        ensure!(
            self.projection.is_none() || r.method == BLOCK_POWER_METHOD,
            "unexpected projection"
        );
        let mut vo = Self::blank();
        vo.table = self.table;
        vo.projection = self.projection;
        vo.arguments = self.arguments;
        vo.claims = self.claims;
        let start = Instant::now();
        Ok(verify_arithmetic(r, material, vo, None, false, start, 0., start)?.0)
    }
}
#[derive(Serialize, Deserialize)]
struct Book {
    material: EMaterial,
    proof: Proof,
}
impl Book {
    fn prove(s: &EServer, request: &ERequest) -> anyhow::Result<Self> {
        Ok(Self {
            material: s.materials[&(request.h, e_repr(request.method))][0].clone(),
            proof: Proof::make(s, request)?,
        })
    }

    fn verify(self, request: &ERequest, pin: Hash) -> anyhow::Result<Vec<Similarity>> {
        ensure!(e_leaf(&self.material)? == pin, "codebook digest");
        Ok(self
            .proof
            .verify(request, &[self.material])?
            .pop()
            .context("codebook matrix")?
            .2)
    }
}
#[derive(Serialize, Deserialize)]
struct Graph {
    entries: Vec<Option<u32>>,
    postings: Option<ClusterProof>,
    results: Vec<FixedNodeDistanceV3>,
}
#[derive(Serialize, Deserialize)]
struct Reply {
    request_hash: Hash,
    books: Vec<Book>,
    docs: Option<Documents>,
    rerank: Option<Proof>,
    graph: Option<Graph>,
}

fn used_docs(u: &ComponentUsageV3, postings: bool) -> BTreeSet<u32> {
    let mut ids = u.codes.clone();
    ids.extend(&u.adjacency);
    ids.extend(&u.raw);
    if !postings {
        ids.extend(&u.membership);
    }
    ids
}

impl PopulationService {
    fn documents_for(
        &self,
        r: &Query,
        u: &ComponentUsageV3,
        s: &EServer,
    ) -> anyhow::Result<Documents> {
        let postings = r.policy == POSTINGS_LAYOUT;
        let alg = arithmetic(r.policy);
        let k = (layout_heights(r.policy)[2], e_repr(alg));
        let items = &s.materials[&k];
        let mut items = items.iter();
        let ids: Vec<_> = used_docs(u, postings).into_iter().collect();
        let mut rows = Vec::with_capacity(ids.len());
        let mut membership = Vec::new();
        for &id in &ids {
            let i = id as usize;
            let doc = &self.source.index.documents[i];
            let h = &self.source.raw_component_hashes[i];
            if !postings {
                membership.push(if u.membership.contains(&id) {
                    ComponentOpening::Revealed(doc.cluster_ids.clone())
                } else {
                    ComponentOpening::Digest(h[1])
                });
            }
            let data = if u.raw.contains(&id) {
                let value = items.next().context("candidate material")?;
                ensure!(value.id == id);
                if alg == 0 {
                    Data::Raw(value.raw.clone())
                } else {
                    Data::Commitments(value.points.clone())
                }
            } else {
                Data::Digest(self.owners[&k].material_hashes[i])
            };
            rows.push(Document {
                metadata: self.source.metadata[i].clone(),
                data,
                codes: if u.codes.contains(&id) {
                    ComponentOpening::Revealed(doc.compact_codes.clone())
                } else {
                    ComponentOpening::Digest(h[2])
                },
                adjacency: if u.adjacency.contains(&id) {
                    ComponentOpening::Revealed(doc.adjacency.clone())
                } else {
                    ComponentOpening::Digest(h[3])
                },
            });
        }
        ensure!(items.next().is_none());
        Ok(Documents {
            rows,
            membership,
            path: self.layouts[&r.policy].tree.prove(&ids)?,
        })
    }
    fn prove_books(
        &mut self,
        r: &Query,
        q: &FixedQueryV3,
    ) -> anyhow::Result<(Vec<Book>, Option<FixedExecutionV3>)> {
        if r.scope == 2 {
            return Ok((vec![], None));
        }
        let all = r.scope == 3;
        if joined_books(r.policy) {
            let sizes = book_rows(&self.source.trusted);
            let s = self
                .joined_book
                .as_mut()
                .context("joined codebook not loaded")?;
            s.work.request = r.request.clone();
            s.work.matrices[0].2 = fixed_similarity_table_v3(q, &s.work.documents[0])?;
            let book = Book::prove(s, &r.codebook_statement(s.work.global_rows))?;
            let execution = if all {
                let [coarse, fine] = split_book_scores(
                    &s.work.matrices[0].2,
                    sizes,
                    usize::from(q.source.token_count),
                )?;
                Some(self.search_with_books(q, &coarse, fine)?)
            } else {
                None
            };
            return Ok((vec![book], execution));
        }
        let mut books = Vec::new();
        for (i, s) in self.books.iter_mut().enumerate() {
            if !all && i != r.scope as usize {
                continue;
            }
            s.work.request = r.request.clone();
            if all || arithmetic(r.policy) != 0 {
                s.work.matrices[0].2 = fixed_similarity_table_v3(q, &s.work.documents[0])?;
            }
            books.push(Book::prove(s, &r.stage(i, vec![(0, s.work.global_rows)]))?);
        }
        let execution = if all { Some(self.search(q)?) } else { None };
        Ok((books, execution))
    }

    fn unified_server(
        &mut self,
        bytes: &[u8],
    ) -> anyhow::Result<(Vec<u8>, VisitBill, serde_json::Value)> {
        let r: Query = e_decode(bytes)?;
        let catalog = self.layouts.get(&r.policy).context("unpublished layout")?;
        let q = r.check(&catalog.release)?;
        let pin = catalog.release.manifest.postings;
        let all = r.scope == 3;
        let (books, ex) = self.prove_books(&r, &q)?;
        let mut reply = Reply {
            request_hash: hash(b"gem.unified.query.v1", &r)?,
            books,
            docs: None,
            rerank: None,
            graph: None,
        };
        let mut phases = serde_json::json!({});
        if all || r.scope == 2 {
            let mut only = ComponentUsageV3::default();
            only.raw.extend(&r.candidates);
            let u = ex.as_ref().map(|e| &e.component_usage).unwrap_or(&only);
            let ids: Vec<_> = u.raw.iter().copied().collect();
            let alg = arithmetic(r.policy);
            let results = if ids.is_empty() {
                ensure!(
                    all && used_docs(u, r.policy == POSTINGS_LAYOUT).is_empty(),
                    "empty candidates with accessed graph"
                );
                reply.docs = Some(Documents {
                    rows: vec![],
                    membership: vec![],
                    path: Default::default(),
                });
                vec![]
            } else {
                let s = self.rerank_stage(
                    &r.request,
                    &q,
                    &ids,
                    alg,
                    layout_heights(r.policy)[2],
                    all || alg != 0,
                )?;
                let sr = r.stage(
                    2,
                    s.work.matrices.iter().map(|(id, n, _)| (*id, *n)).collect(),
                );
                reply.docs = Some(self.documents_for(&r, u, &s)?);
                reply.rerank = Some(Proof::make(&s, &sr)?);
                if all {
                    rerank_fixed_matrices_v3(&q, &s.work.matrices)?
                } else {
                    vec![]
                }
            };
            if let Some(ex) = ex {
                let postings = pin
                    .map(|p| {
                        self.postings
                            .as_ref()
                            .context("cluster catalog")?
                            .prove(&ex.trace.selected_clusters, p)
                    })
                    .transpose()?;
                phases = serde_json::json!({"candidates":ids.len(),"ranked":results.len(),"cluster_postings":postings.is_some(),
                    "selected_clusters":ex.trace.selected_clusters.len(),"opened_documents":reply.docs.as_ref().unwrap().rows.len(),
                    "membership_documents":ex.component_usage.membership.len(),"scored_documents":ex.component_usage.codes.len()});
                reply.graph = Some(Graph {
                    entries: self.source.index.cluster_entries.clone(),
                    postings,
                    results,
                });
            }
        }
        phases["codebook_openings"] = serde_json::json!(reply.books.len());
        phases["codebook_rows"] = serde_json::json!(
            reply
                .books
                .iter()
                .map(|book| book.material.rows)
                .sum::<usize>()
        );
        phases["codebook_projections"] = serde_json::json!(
            reply
                .books
                .iter()
                .filter(|book| book.proof.projection.is_some())
                .count()
        );
        let bytes = e_encode(&reply)?;
        let bill = reply.bill(bytes.len())?;
        Ok((bytes, bill, phases))
    }
}

impl Reply {
    fn bill(&self, len: usize) -> anyhow::Result<VisitBill> {
        let mut raw = 0;
        let mut points = 0;
        let mut paths = 0;
        for b in &self.books {
            raw += b.material.raw.len() * 2;
            points += b.material.points.len() * 32;
        }
        if let Some(d) = &self.docs {
            paths = d.path.siblings.len() * 32;
            for doc in &d.rows {
                match &doc.data {
                    Data::Raw(v) => raw += v.len() * 2,
                    Data::Commitments(v) => points += v.len() * 32,
                    _ => {}
                }
            }
        }
        let mut table = 0;
        let mut ipa = 0;
        let mut projections = 0;
        let mut claims = 0;
        for p in self
            .books
            .iter()
            .map(|b| &b.proof)
            .chain(self.rerank.iter())
        {
            table += p.table.len() * 4;
            ipa += p.arguments.iter().map(Vec::len).sum::<usize>();
            claims += p.claims.len() * 32;
            if let Some(a) = &p.projection {
                projections += a.projection.len() * 32;
                ipa += a.argument.len();
            }
        }
        let mut b = VisitBill::from([
            ("raw_coordinate_bytes".into(), raw),
            ("row_or_block_commitment_bytes".into(), points),
            ("merkle_or_other_auth_path_bytes".into(), paths),
            ("similarity_table_bytes".into(), table),
            ("ipa_argument_bytes".into(), ipa),
            ("projection_or_direct_opening_bytes".into(), projections),
            ("aggregated_claim_bytes".into(), claims),
        ]);
        if let Some(p) = self.graph.as_ref().and_then(|g| g.postings.as_ref()) {
            b.insert("cluster_postings_bytes".into(), e_encode(p)?.len());
        }
        let other = len
            .checked_sub(b.values().sum())
            .context("wire accounting")?;
        b.insert("structure_metadata_and_framing_bytes".into(), other);
        Ok(b)
    }
}

fn receive(
    r: &Query,
    release: &UnifiedRelease,
    key: [u8; 32],
    bytes: &[u8],
) -> anyhow::Result<(Hash, usize)> {
    let q = r.check(release)?;
    let mut reply: Reply = e_decode(bytes)?;
    let all = r.scope == 3;
    ensure!(
        reply.request_hash == hash(b"gem.unified.query.v1", r)?
            && reply.graph.is_some() == all
            && reply.docs.is_some() == (r.scope >= 2)
            && (all || reply.rerank.is_some() == (r.scope == 2))
            && reply.books.len()
                == if all && !joined_books(r.policy) {
                    2
                } else {
                    usize::from(r.scope != 2)
                },
        "response coverage"
    );
    let base = release.source.signed.manifest.source();
    let sizes = book_rows(&release.source);
    let mut books = if joined_books(r.policy) && r.scope != 2 {
        let n = sizes[0]
            .checked_add(sizes[1])
            .context("joined codebook row count")?;
        let table = reply
            .books
            .pop()
            .context("joined codebook")?
            .verify(&r.codebook_statement(n), release.manifest.books[0])?;
        let [coarse, fine] = split_book_scores(&table, sizes, usize::from(q.source.token_count))?;
        match r.scope {
            0 => vec![coarse],
            1 => vec![fine],
            _ => vec![coarse, fine],
        }
    } else {
        reply
            .books
            .into_iter()
            .enumerate()
            .map(|(j, book)| {
                let i = if all { j } else { r.scope as usize };
                book.verify(&r.stage(i, vec![(0, sizes[i])]), release.manifest.books[i])
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    };
    if r.scope < 2 {
        let n = sizes[r.scope as usize];
        let scores = books.pop().context("stage scores")?;
        if r.scope == 0 {
            select_fixed_clusters_v3(&scores, &q, n)?;
        }
        return Ok((
            hash(
                b"four-method.stage-verified-matrices.v1",
                &vec![(0u32, n, scores)],
            )?,
            n,
        ));
    }
    let docs = reply.docs.context("documents")?.verify(release)?;
    let ids: Vec<_> = docs.materials.iter().map(|m| (m.id, m.rows)).collect();
    let rows = ids.iter().map(|x| x.1).sum();
    let execution = if let Some(g) = &mut reply.graph {
        ensure!(
            scheme_entries_digest_v3(&g.entries)? == release.source.signed.manifest.entries_digest
                && g.entries.len() == base.coarse_count as usize,
            "cluster entries"
        );
        let fine = books.pop().context("fine book")?;
        let coarse = books.pop().context("coarse book")?;
        let tables = FixedMetricTablesV3::from_complete_tables(
            &coarse,
            fine,
            base.fine_count as usize,
            &q,
            &g.entries,
        )?;
        let postings = match (g.postings.take(), release.manifest.postings) {
            (Some(p), Some(pin)) => Some(p.verify(
                pin,
                key,
                &release.source,
                tables.selected_clusters(),
                &g.entries,
            )?),
            (None, None) => None,
            _ => anyhow::bail!("cluster proof layout"),
        };
        let access = SparseAccess {
            docs: docs
                .structure
                .iter()
                .map(|d| (d.metadata.doc_id, d))
                .collect(),
            postings,
        };
        Some(replay_fixed_search_v3(&access, &g.entries, &q, &tables)?)
    } else {
        None
    };
    let mut only = ComponentUsageV3::default();
    only.raw.extend(&r.candidates);
    let u = execution
        .as_ref()
        .map(|e| &e.component_usage)
        .unwrap_or(&only);
    let expected = used_docs(u, r.policy == POSTINGS_LAYOUT);
    ensure!(
        docs.structure
            .iter()
            .map(|d| d.metadata.doc_id)
            .eq(expected)
            && ids.iter().map(|x| x.0).eq(u.raw.iter().copied())
            && (r.policy == POSTINGS_LAYOUT || docs.members == u.membership),
        "document coverage"
    );
    for d in &docs.structure {
        let id = d.metadata.doc_id;
        ensure!(
            d.codes.is_revealed() == u.codes.contains(&id)
                && d.adjacency.is_revealed() == u.adjacency.contains(&id),
            "field coverage"
        );
    }
    let matrices = if ids.is_empty() {
        ensure!(
            all && reply.rerank.is_none(),
            "unexpected empty reranking proof"
        );
        vec![]
    } else {
        reply
            .rerank
            .context("rerank proof")?
            .verify(&r.stage(2, ids), &docs.materials)?
    };
    if let (Some(g), Some(ex)) = (reply.graph, execution) {
        let results = rerank_fixed_matrices_v3(&q, &matrices)?;
        ensure!(results == g.results, "final results");
        Ok((
            hash(b"gem.csr38.execution-and-results.v1", &(ex, results))?,
            rows,
        ))
    } else {
        rerank_fixed_matrices_v3(&q, &matrices)?;
        Ok((
            hash(b"four-method.stage-verified-matrices.v1", &matrices)?,
            rows,
        ))
    }
}

impl PopulationService {
    pub(in crate::compact) fn measure_unified(
        &mut self,
        client: &VisitClient,
        query: &gem_core::QueryV3,
        policy: u8,
        scope: usize,
        candidates: &[u32],
        expected_stages: &[Hash; 3],
        expected_full: &str,
        capture: Option<&Path>,
    ) -> anyhow::Result<serde_json::Value> {
        let begin = Instant::now();
        let (trust, origin) = client.fetch(policy, scope)?;
        let release = trust.release.as_ref().context("unified publication")?;
        let fetch = db_ms(begin);
        let start = Instant::now();
        let r = Query {
            policy,
            scope: scope as u8,
            manifest: release.manifest.digest()?,
            request: SchemeRequestV3 {
                manifest_digest: trust.index,
                query: query.clone(),
                backend: SchemeBackendV3::FixedRawFp16,
                public_mode: gem_auth_v3::PublicModeV3::Cold,
            },
            candidates: if scope == 2 {
                candidates.to_vec()
            } else {
                vec![]
            },
        };
        let wire = e_encode(&r)?;
        let encode = db_ms(start);
        let start = Instant::now();
        let (reply, bill, phases) = self.unified_server(&wire)?;
        let server = db_ms(start);
        let start = Instant::now();
        let (digest, rows) = receive(&r, release, client.keys[1], &reply)?;
        let verify = db_ms(start);
        let wall = db_ms(begin);
        let digest = hex::encode(digest);
        ensure!(
            digest
                == if scope == 3 {
                    expected_full.to_string()
                } else {
                    hex::encode(expected_stages[scope])
                },
            "unified native parity"
        );
        if scope == 3
            && let Some(dir) = capture
        {
            let method = visit_method(policy)?;
            std::fs::write(dir.join(format!("{method}.request")), &wire)?;
            std::fs::write(dir.join(format!("{method}.response")), &reply)?;
        }
        let transfer = (wire.len() + reply.len()) as f64 / 37500.;
        let heights = layout_heights(policy);
        Ok(
            serde_json::json!({"query_id":query.query_id,"scope":if scope==3{"query_e2e"}else{"stage_e2e"},
            "stage":VISIT_STAGES[scope],"method":visit_method(policy)?,"stage_methods":vec![policy;3],"layout":heights,
            "height":if scope<3{heights[scope]}else{0},"cache_policy":"first_visit","candidate_count":if scope==2{candidates.len()}else{0},
            "real_rows":rows,"digest_fetches":1,"digest_wall_ms":fetch,"digest":origin,"new_index_pin":hex::encode(trust.index),
            "new_stage_pins":trust.stages.iter().map(hex::encode).collect::<Vec<_>>(),"new_cluster_pin":trust.postings.map(hex::encode),
            "request_encode_ms":encode,"server_wall_ms":server,"client_wall_ms":verify,"orchestration_ms":wall-fetch-encode-server-verify,
            "transaction_wall_ms":wall,"request_bytes":wire.len(),"response_bytes":reply.len(),"wire_parts":bill,
            "server_phases":phases,"client_phases":{"verified_layout":policy},"modeled_transfer_ms":transfer,"modeled_e2e_ms":wall+transfer,
            "verified":true,"reference_parity":true,"execution_digest":digest,"owner_documents":self.offsets.len()-1,"threads":rayon::current_num_threads()}),
        )
    }
}

#[path = "unified_regression.rs"]
mod regression;
pub use regression::check_unified_fixture;
