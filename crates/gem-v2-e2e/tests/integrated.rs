use anyhow::Result;
use ed25519_dalek::SigningKey;
use gem_ads::PartitionMode;
use gem_ads::{ClusterLayout, ReachableGraph, ReachableInput, build_layout, inspect_cluster};
use gem_core::{QueryV3, RawDocumentV3, SearchDocumentV3, SearchParamsV3, SemanticProfileV3};
use gem_quantized_maxsim::{RerankPolicy, RerankVo};
use gem_search::{GraphBuildParamsV3, SearchIndexV3};
use gem_v2_e2e::publication::*;
use gem_v2_e2e::*;
use half::f16;
use std::path::PathBuf;
fn temp() -> PathBuf {
    std::env::temp_dir().join(format!("gem-integrated-{:016x}", rand::random::<u64>()))
}

fn fixture(tie: bool) -> Result<(SearchIndexV3, Vec<RawDocumentV3>, QueryV3)> {
    let codes = [
        vec![0],
        vec![0, 1],
        vec![3],
        vec![3],
        vec![2],
        vec![1],
        vec![3],
        vec![2, 3],
        vec![3],
    ];
    let edges = [
        vec![1, 2, 5, 8],
        vec![0, 3],
        vec![3],
        vec![2],
        vec![6, 7],
        vec![6],
        vec![4],
        vec![4],
        vec![],
    ];
    let mut docs = vec![];
    let mut raw = vec![];
    for i in 0..9 {
        let n = codes[i].len() as u16;
        docs.push(SearchDocumentV3 {
            doc_id: i as u32,
            token_count: n,
            compact_codes: codes[i].clone(),
            cluster_ids: vec![(i / 4) as u32],
            adjacency: edges[i].clone(),
        });
        let xs = match i {
            0 => vec![0.9, 0.3],
            1 => vec![0.6, -0.1, -0.1, 0.4],
            _ => vec![0.125; 2 * n as usize],
        };
        raw.push(RawDocumentV3 {
            doc_id: i as u32,
            token_count: n,
            dimension: 2,
            coordinate_bits: xs.iter().map(|&x| f16::from_f32(x).to_bits()).collect(),
        });
    }
    let base = SearchIndexV3 {
        semantic_profile: SemanticProfileV3::published_fixed_graph(),
        graph_params: GraphBuildParamsV3 {
            m: 24,
            m0: 48,
            ef_construction: 80,
            qemd_max_iterations: 1000,
            wave_size: 1,
        },
        dimension: 2,
        max_doc_tokens: 2,
        fine_centroids: vec![0.9, 0., 0., 0.7, 0.4, 0.4, 0.1, 0.1],
        coarse_centroids: vec![1., 0., 0., 1., -0.6, -0.8],
        fine_to_coarse: vec![],
        cluster_entries: vec![Some(0), Some(4), Some(8)],
        documents: docs,
    };
    let mut ix = base.clone();
    if tie {
        ix.fine_centroids[2] = 0.9;
        ix.fine_centroids[3] = 0.;
    }
    ix.validate()?;
    let q = QueryV3 {
        query_id: 0,
        dimension: 2,
        token_count: 2,
        coordinates: vec![1., 0., 0., 1.],
        params: SearchParamsV3 {
            k: 1,
            rerank_k: if tie { 1 } else { 2 },
            cluster_top_t: 1,
            ef_search: 3,
        },
    };
    Ok((ix, raw, q))
}

fn cfg() -> Result<V2BuildConfig> {
    V2BuildConfig::integrated(2, 2, 2, ClusterLayout::ppr(1. / 3., 0.5))
}
fn key() -> SigningKey {
    SigningKey::from_bytes(&[1; 32])
}
fn graph(ix: &SearchIndexV3) -> Result<ReachableGraph> {
    Ok(ReachableGraph::build(&ReachableInput::from_search_index(
        ix, None,
    )?)?)
}

#[test]
fn theory_stationary_cuts_and_end_to_end() -> Result<()> {
    let (ix, raw, q) = fixture(false)?;
    let g = graph(&ix)?;
    let mode = cfg()?.cluster_layout.unwrap();
    let a = inspect_cluster(&g, 0, mode)?;
    for (p, want) in a
        .stationary
        .iter()
        .zip([11. / 36., 7. / 36., 23. / 90., 11. / 45.])
    {
        assert!((p - want).abs() < 1e-11, "actual {:?}", a.stationary);
    }
    assert!((a.root_cut - 0.125).abs() < 1e-11);
    let b = inspect_cluster(&g, 1, mode)?;
    assert!((b.stationary[1] - 1. / 24.).abs() < 1e-11);
    assert_eq!(b.order, vec![4, 7, 5, 6]);
    let uniform = inspect_cluster(&g, 0, ClusterLayout::ppr(1. / 3., 0.))?;
    assert_eq!(uniform.restart, vec![0.25; 4]);
    assert!(uniform.stationary[0] < a.stationary[0]);
    let o = V2OwnerIndex::build(&ix, &raw, &cfg()?, &key())?;
    assert_eq!(
        o.relabeled.postings,
        vec![vec![0, 1, 2, 3], vec![4, 7, 5, 6], vec![8]]
    );
    assert_eq!(o.codebook.commitments.len(), 4); // 3 coarse + 4 fine, h=2
    let (vo, m) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
    let wire = bincode::serialize(&vo)?;
    let r = V2Client::verify_integrated(&o.pin()?, None, &q, &bincode::deserialize(&wire)?)?;
    assert_eq!(m.trace, r.trace);
    assert_eq!(r.trace.expanded, [0, 4, 1]);
    assert_eq!(r.scored_docs, 8);
    assert_eq!(r.ads_bill.hash_count, 5);
    assert_eq!(r.top_k[0].1, 0);
    let RerankVo::Block(block) = vo.rerank_vo else {
        panic!()
    };
    assert_eq!(
        block.docs.iter().map(|d| d.orig_doc_id).collect::<Vec<_>>(),
        [1, 0]
    );
    assert_eq!(wire.len(), r.total_vo_bytes);
    Ok(())
}

#[test]
fn global_swaps_never_change_search_or_proof_order() -> Result<()> {
    for tie in [false, true] {
        let (ix, raw, q) = fixture(tie)?;
        let mut reference = None;
        let path = temp();
        for order in [
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            [0, 1, 2, 3, 4, 7, 5, 6, 8],
            [1, 0, 2, 3, 4, 7, 5, 6, 8],
        ] {
            gem_ads::write_u32_order_file(&path, &order)?;
            let mut c = cfg()?;
            c.cluster_layout = None;
            c.partition_mode = PartitionMode::ExternalOrderFile(path.clone());
            let o = V2OwnerIndex::build(&ix, &raw, &c, &key())?;
            assert_eq!(o.relabeled.postings[0][0], order[0]);
            let (vo, _) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
            let r = V2Client::verify_integrated(&o.pin()?, None, &q, &vo)?;
            let RerankVo::Block(b) = vo.rerank_vo else {
                panic!()
            };
            let proof: Vec<_> = b.docs.iter().map(|x| x.orig_doc_id).collect();
            assert_eq!(proof, if tie { vec![0] } else { vec![1, 0] });
            assert_eq!(r.top_k[0].1, 0);
            if let Some(trace) = &reference {
                assert_eq!(trace, &r.trace);
            } else {
                reference = Some(r.trace);
            }
        }
        std::fs::remove_file(path)?;
    }
    Ok(())
}

#[test]
fn reject_snapshot_request_mode_and_material_substitution() -> Result<()> {
    let (ix, raw, q) = fixture(false)?;
    let o = V2OwnerIndex::build(&ix, &raw, &cfg()?, &key())?;
    let pin = o.pin()?;
    let (vo, _) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
    let bad = |x: &V2QueryVo| assert!(V2Client::verify_integrated(&pin, None, &q, x).is_err());
    let mut wrong = pin.clone();
    wrong.digest[0] ^= 1;
    assert!(V2Client::verify_integrated(&wrong, None, &q, &vo).is_err());
    let mut changed = q.clone();
    changed.params.ef_search += 1;
    assert!(V2Client::verify_integrated(&pin, None, &changed, &vo).is_err());
    changed = q.clone();
    changed.query_id += 1;
    assert!(V2Client::verify_integrated(&pin, None, &changed, &vo).is_err());
    let mut bundle = o.first_visit_bundle();
    bundle.codebook_commitments[0][0] ^= 1;
    assert!(V2TrustedClientState::from_first_visit(&bundle, &pin.owner).is_err());
    for edit in 0..7 {
        let mut v = vo.clone();
        let RerankVo::Block(b) = &mut v.rerank_vo else {
            panic!()
        };
        match edit {
            0 => b.docs.swap(0, 1),
            1 => b.docs[0].token_count += 1,
            2 => b.docs[0].block_commitments[0][0] ^= 1,
            3 => b.encoded_table[0] ^= 1,
            4 => b.claimed_top_k[0].1 += 1,
            5 => b.claimed_top_k[0].0 += 1,
            _ => v.signed_manifest.manifest.protocol_version -= 1,
        }
        bad(&v);
    }
    let mut c = V2QueryConfig::integrated(true);
    c.rerank_policy = RerankPolicy::ForceRaw;
    bad(&V2Server::serve_query(&o, &q, &c)?.0);
    c = V2QueryConfig::integrated(true);
    c.codebook_mode = CodebookAuthMode::Raw;
    bad(&V2Server::serve_query(&o, &q, &c)?.0);
    let sparse = V2OwnerIndex::build_with_sparse_rerank(&ix, &raw[..2], &cfg()?, &key())?;
    let (v, _) = V2Server::serve_query(&sparse, &q, &V2QueryConfig::integrated(true))?;
    assert!(V2Client::verify_integrated(&sparse.pin()?, None, &q, &v).is_err());
    Ok(())
}

#[test]
fn publication_is_reusable_for_unseen_queries_and_detects_corruption() -> Result<()> {
    let (ix, raw, q) = fixture(false)?;
    let dir = temp();
    let opts = PublicationConfig {
        codebook_height: 2,
        document_height: 2,
        batch_size: 2,
        controls: true,
        ..Default::default()
    };
    let pins = publish(&dir, &ix, |u| Ok(raw[u as usize].clone()), &opts, &key())?;
    assert_eq!(pins.len(), 4);
    let mut next = q.clone();
    next.query_id = 1;
    next.coordinates = vec![-0.6, -0.8, -0.6, -0.8];
    let mut expected = None;
    for (name, pin) in &pins {
        let p = Publication::open(&dir, name, pin)?;
        p.audit()?;
        let cache =
            V2TrustedClientState::from_first_visit(&p.owner.first_visit_bundle(), &pin.owner)?;
        for query in [&q, &next] {
            let (vo, m) =
                V2Server::serve_query(&p.owner, query, &V2QueryConfig::integrated(false))?;
            let r = V2Client::verify_integrated(pin, Some(&cache), query, &vo)?;
            assert_eq!(r.top_k[0].1, if query.query_id == 0 { 0 } else { 8 });
            if query.query_id == 0 {
                let fixed = m.ads_bill.proj.unwrap().fixed_cover;
                if let Some(other) = &expected {
                    assert_eq!(other, &fixed);
                } else {
                    expected = Some(fixed);
                }
            }
        }
    }
    let pin = &pins["ep"];
    assert!(Publication::open(&dir, "uniform", pin).is_err());
    // Even paired with its genuine pin, a renamed snapshot must not
    // enter an experiment as the opposite control.
    std::fs::copy(dir.join("ep.bin"), dir.join("uniform.bin"))?;
    assert!(
        Publication::open(&dir, "uniform", pin)
            .err()
            .unwrap()
            .to_string()
            .contains("label")
    );
    let path = dir.join("documents.bin");
    let mut data = std::fs::read(&path)?;
    data[0] ^= 1;
    std::fs::write(&path, data)?;
    let p = Publication::open(&dir, "ep", pin)?;
    assert!(p.audit().is_err());
    assert!(V2Server::serve_query(&p.owner, &q, &V2QueryConfig::integrated(true)).is_err());
    std::fs::write(dir.join("catalog.bin"), [0u8; 32])?;
    assert!(Publication::open(&dir, "ep", pin).is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn transitions_dangling_edges_and_parameter_checks() -> Result<()> {
    let (mut ix, _, _) = fixture(false)?;
    ix.documents[0].adjacency = vec![1, 1, 0, 2, 5, 8];
    ix.documents[1].adjacency = vec![3];
    ix.documents[2].adjacency.clear();
    ix.documents[3].adjacency.clear();
    let g = graph(&ix)?;
    let mode = ClusterLayout::ppr(0.25, 0.5);
    let a = inspect_cluster(&g, 0, mode)?;
    assert_eq!(a.transitions[0].len(), 2);
    assert_eq!(g.adj[0], [1, 1, 0, 2, 5, 8]);
    let z = a.stationary[2] + a.stationary[3];
    assert!((a.stationary[0] - (0.25 + 0.75 * z) * a.restart[0]).abs() < 1e-11);
    assert!((a.edges.iter().map(|e| e.2).sum::<f64>() + z - 1.).abs() < 1e-11);
    assert_eq!(inspect_cluster(&g, 2, mode)?.stationary, [1.]);
    for invalid in [
        ClusterLayout::ppr(0., 0.4),
        ClusterLayout::ppr(0.4, 1.),
        ClusterLayout::ppr(f64::NAN, 0.5),
        ClusterLayout::Ppr {
            alpha: 0.2,
            lambda: 0.8,
            tolerance: 1e-13,
            max_iterations: 1,
        },
    ] {
        assert!(build_layout(&g, invalid).is_err());
    }
    Ok(())
}

#[test]
fn all_negative_scores_ignore_padding_and_tie_break_by_original_id() -> Result<()> {
    let (ix, mut raw, mut q) = fixture(false)?;
    for r in &mut raw {
        r.coordinate_bits.fill(f16::from_f32(-0.25).to_bits());
    }
    q.params.k = 2;
    let mut config = cfg()?;
    config.rerank_spec.block_height = 4;
    let o = V2OwnerIndex::build(&ix, &raw, &config, &key())?;
    let (v, _) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
    let r = V2Client::verify_integrated(&o.pin()?, None, &q, &v)?;
    assert_eq!(r.rerank_bill.n_blocks, 2);
    assert!(r.top_k[0].2 < 0.);
    assert_eq!(r.top_k[0].2, r.top_k[1].2);
    assert_eq!((r.top_k[0].1, r.top_k[1].1), (0, 1));
    Ok(())
}

#[test]
fn empty_cluster_has_canonical_empty_document_block() -> Result<()> {
    let (mut ix, raw, mut q) = fixture(false)?;
    ix.coarse_centroids.extend_from_slice(&[-1., 0.]);
    ix.cluster_entries.push(None);
    q.coordinates = vec![-1., 0., -1., 0.];
    let o = V2OwnerIndex::build(&ix, &raw, &cfg()?, &key())?;
    let (mut v, _) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
    let r = V2Client::verify_integrated(&o.pin()?, None, &q, &v)?;
    assert!(r.top_k.is_empty() && r.trace.candidates.is_empty());
    assert_eq!(
        r.rerank_bill.total_wire_bytes,
        bincode::serialize(&v.rerank_vo)?.len()
    );
    assert_eq!(r.rerank_bill.material_bytes, 0);
    assert_eq!(
        r.codebook_bill.total_wire_bytes,
        bincode::serialize(&v.codebook_vo)?.len()
    );
    let RerankVo::Block(b) = &mut v.rerank_vo else {
        panic!()
    };
    assert!(b.projection.is_none());
    b.encoded_table.push(1);
    assert!(V2Client::verify_integrated(&o.pin()?, None, &q, &v).is_err());
    Ok(())
}

#[test]
fn validate_every_selected_cluster_before_merging_shared_ep() -> Result<()> {
    use gem_search::compact::replay_fixed_search_v3;
    let (mut ix, raw, q) = fixture(false)?;
    ix.cluster_entries[1] = Some(0);
    ix.documents[0].cluster_ids.push(1);
    let o = V2OwnerIndex::build(&ix, &raw, &cfg()?, &key())?;
    let (v, m) = V2Server::serve_query(&o, &q, &V2QueryConfig::integrated(true))?;
    let r = V2Client::verify_integrated(&o.pin()?, None, &q, &v)?;
    assert_eq!(r.trace.queue_entries, [(0, 0)]);
    assert_eq!(r.trace.selected_clusters, [0, 1]);
    let manifest = &o.signed_manifest.manifest;
    assert_eq!(manifest.protocol_version, 4);
    let mut old = manifest.clone();
    old.protocol_version = 3;
    assert!(old.validate().is_err());
    let qc = gem_core::CompactQueryV3::new(q)?;
    let entries = &o.relabeled.cluster_entries;
    let (tables, _) = verify_codebook_vo(manifest, &qc, entries, &v.codebook_vo, None)?;
    let mut parsed = gem_ads::parse_ads_payload(
        &v.ads_vo,
        &m.trace.selected_clusters,
        manifest.n_reach as usize,
    )?;
    assert_eq!(
        replay_fixed_search_v3(&parsed, entries, &qc, &tables)?.trace,
        r.trace
    );
    // Remove only the duplicate EP in the non-owner posting. The union
    // and retained queue stay unchanged. Replay alone must reject this.
    parsed.postings[1].retain(|&id| id != 0);
    assert!(parsed.postings[0].contains(&0));
    assert!(matches!(
        replay_fixed_search_v3(&parsed, entries, &qc, &tables),
        Err(gem_core::GemError::InvalidManifest)
    ));
    Ok(())
}
