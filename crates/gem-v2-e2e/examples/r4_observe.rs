//! Read-only observations from the R4 synthetic fixture. Pair with tools/review_r4.py.
#![recursion_limit = "256"]
use anyhow::Result;
use gem_ads::{ReachableGraph, ReachableInput, inspect_cluster, parse_ads_payload};
use gem_core::{CompactQueryV3, QueryV3};
use gem_quantized_maxsim::{RerankVo, decode_score_table, token_parents};
use gem_v2_e2e::{
    publication::{Pins, Publication},
    *,
};
use serde_json::json;
use std::{fs, path::Path};
fn main() -> Result<()> {
    let arg = std::env::args_os()
        .nth(1)
        .expect("synthetic fixture directory");
    let src = Path::new(&arg);
    let reference: Vec<(usize, Vec<u32>, f64)> =
        serde_json::from_str(include_str!("../../../tools/r4_reference_cuts.json"))?;
    let mut checked = 0;
    let pins: Pins = serde_json::from_slice(&fs::read(src.join("pins.json"))?)?;
    let mut qs: Vec<QueryV3> = serde_json::from_slice(&fs::read(src.join("queries.json"))?)?;
    for (i, t, ef, kr, k) in [
        (0, 8, 1, 1, 1),
        (1, 8, 2, 2, 1),
        (2, 8, 64, 64, 64),
        (3, 1, 4, 2, 2),
        (4, 1, 64, 64, 64),
        (5, 7, 7, 7, 3),
    ] {
        let mut q = qs[i].clone();
        q.query_id = 900 + i as u64;
        q.params.cluster_top_t = t;
        q.params.ef_search = ef;
        q.params.rerank_k = kr;
        q.params.k = k;
        qs.push(q);
    }
    for (name, pin) in pins {
        let pubn = Publication::open(&src.join("snapshot"), &name, &pin)?;
        pubn.audit()?;
        let ix = &pubn.index;
        let o = &pubn.owner;
        let g = ReachableGraph::build(&ReachableInput::from_search_index(ix, None)?)?;
        let a = &o.relabeled;
        let mode = pubn.config.cluster_layout.unwrap();
        let cache = V2TrustedClientState::from_first_visit(&o.first_visit_bundle(), &pin.owner)?;
        let book = &o.codebook;
        println!(
            "{}",
            json!({"kind":"snapshot","layout":name,"ids":a.new_to_orig,"entries":a.cluster_entries,
         "post":a.postings,"adj":a.adj,"codes":a.unique_codes,"r":a.rerank_digests,"root":cache.manifest.ads_root,
         "entries_digest":cache.manifest.entries_digest,"cb_root":cache.manifest.codebook_root,
         "cb_commits":book.commitments,"cb_blocks":book.commitments.len(),"nc":book.coarse_count,"nf":book.fine_count,"mode":mode})
        );
        for c in 0..g.nc {
            let b = inspect_cluster(&g, c, mode)?;
            // Replay R3's exact induced vertex sets even when R4 has changed an ancestor.
            if name == "ep" {
                for (cid, block, minimum) in &reference {
                    if *cid != c {
                        continue;
                    }
                    let ids: Vec<_> = b
                        .members
                        .iter()
                        .map(|&u| a.new_to_orig[u as usize])
                        .collect();
                    assert!(block.iter().all(|id| ids.contains(id)));
                    let edges: Vec<_> = b
                        .edges
                        .iter()
                        .filter_map(|&(i, j, w)| {
                            Some((
                                block.binary_search(&ids[i]).ok()?,
                                block.binary_search(&ids[j]).ok()?,
                                w,
                            ))
                        })
                        .collect();
                    let (mask, value) = gem_ads::layout::capacity_cut(
                        block.len(),
                        &edges,
                        gem_ads::CutPolicy::Exact,
                    )?;
                    assert_eq!(
                        mask.iter().filter(|&&x| x).count(),
                        block.len().next_power_of_two() / 2
                    );
                    assert!(
                        (value - minimum).abs() < 2e-12,
                        "cluster {c} block {block:?}"
                    );
                    checked += 1;
                }
            }
            println!(
                "{}",
                json!({"kind":"model","layout":name,"c":c,"pi":b.stationary,"restart":b.restart,
             "edges":b.edges,"p":b.transitions,"ids":b.members,"order":b.order,"root_cut":b.root_cut,
             "iterations":b.iterations,"residual":b.residual})
            );
        }
        for q in &qs {
            for cold in [true, false] {
                let (vo, m) = V2Server::serve_query(o, q, &V2QueryConfig::integrated(cold))?;
                let bytes = bincode::serialize(&vo)?;
                let vo: V2QueryVo = bincode::deserialize(&bytes)?;
                let r = V2Client::verify_integrated(
                    &pin,
                    if cold { None } else { Some(&cache) },
                    q,
                    &vo,
                )?;
                assert_eq!(m.trace, r.trace);
                let cb = bincode::serialized_size(&vo.codebook_vo)? as usize;
                let doc = bincode::serialized_size(&vo.rerank_vo)? as usize;
                assert_eq!(
                    [
                        m.codebook_bill.total_wire_bytes,
                        r.codebook_bill.total_wire_bytes
                    ],
                    [cb; 2]
                );
                assert_eq!(
                    [
                        m.rerank_bill.total_wire_bytes,
                        r.rerank_bill.total_wire_bytes
                    ],
                    [doc; 2]
                );
                assert_eq!(bytes.len(), r.total_vo_bytes);
                assert_eq!(bytes.len(), m.total_vo_bytes);
                let qc = CompactQueryV3::new(q.clone())?;
                let n = q.token_count as usize;
                let parents = token_parents(
                    &qc.coordinates.iter().map(|&x| x as i32).collect::<Vec<_>>(),
                    n,
                    ix.dimension as usize,
                );
                let V2CodebookVo::JointBlockIpa {
                    codec,
                    encoded_table,
                    raw_codebook_hash,
                    inline_commitments,
                    ..
                } = &vo.codebook_vo
                else {
                    panic!()
                };
                let t = decode_score_table(
                    encoded_table,
                    n,
                    book.coarse_count + book.fine_count,
                    &parents,
                    *codec,
                )?;
                let RerankVo::Block(rr) = &vo.rerank_vo else {
                    panic!()
                };
                let nt = rr.docs.iter().map(|u| u.token_count as usize).sum();
                let y = if nt == 0 {
                    vec![]
                } else {
                    decode_score_table(&rr.encoded_table, n, nt, &parents, rr.codec)?
                };
                let docs = rr
                    .docs
                    .iter()
                    .map(|u| {
                        (
                            u.new_doc_id,
                            u.orig_doc_id,
                            u.token_count,
                            u.block_commitments.len(),
                        )
                    })
                    .collect::<Vec<_>>();
                let x = parse_ads_payload(&vo.ads_vo, &m.trace.selected_clusters, g.n_reach)?;
                let end = x.ads_tail_offset + m.ads_bill.meta_bytes;
                assert_eq!(m.ads_bill.hash_count, r.ads_bill.hash_count);
                assert_eq!(vo.ads_vo.len(), m.ads_bill.total_bytes);
                assert_eq!(vo.ads_vo.len() - end, m.ads_bill.hash_count * 32);
                println!(
                    "{}",
                    json!({"kind":"query","layout":name,"q":q,"cold":cold,"trace":r.trace,
                 "cb_raw":raw_codebook_hash,"cb_inline":inline_commitments,"openings":rr.docs,
                 "t":t,"y":y,"docs":docs,"claim":rr.claimed_top_k,"rank":r.ranked,"top":r.top_k,
                 "post":x.postings,"codes":x.codes,"adj":x.adj,"digests":x.payload_rerank_digests,"s":x.v_s,"w":x.v_w,
                 "graph_hex":vo.ads_vo.iter().map(|b| format!("{b:02x}")).collect::<String>(),"meta":&vo.ads_vo[x.ads_tail_offset..end],"bill":m.ads_bill,"bytes":bytes.len(),
                 "cb_wire":bincode::serialized_size(&vo.codebook_vo)?,"doc_wire":bincode::serialized_size(&vo.rerank_vo)?,
                 "cb_total":m.codebook_bill.total_wire_bytes,"doc_total":m.rerank_bill.total_wire_bytes,
                 "cb_subtotal":m.codebook_bill.material_bytes,"doc_subtotal":m.rerank_bill.material_bytes,
                 "cb_proof":m.codebook_bill.ipa_bytes,"doc_proof":m.rerank_bill.ipa_bytes})
                );
            }
        }
    }
    assert_eq!(checked, 165);
    eprintln!("R3 replay: {checked} exact capacities and minima confirmed");
    Ok(())
}
