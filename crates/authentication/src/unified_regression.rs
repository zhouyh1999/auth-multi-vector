use super::*;

pub fn check_unified_fixture(public: &Path, capture: &Path) -> anyhow::Result<serde_json::Value> {
    let keys = visit_keys(&std::fs::read(public.join("anchors.bin"))?)?;
    let mut results = Vec::new();
    for (policy, name) in UNIFIED_METHODS {
        let release: UnifiedRelease =
            e_decode(&std::fs::read(public.join(format!("{name}.all.bin")))?)?;
        release.check(&keys, policy)?;
        let r: Query = e_decode(&std::fs::read(capture.join(format!("{name}.request")))?)?;
        let bytes = std::fs::read(capture.join(format!("{name}.response")))?;
        let honest = receive(&r, &release, keys[1], &bytes)?.0;
        let mut cases = vec![
            "request",
            "codebook",
            "doc_id",
            "length",
            "material",
            "codes",
            "adjacency",
            "merkle",
            "layout",
            "result",
            "entry",
            "scores",
        ];
        if policy == POSTINGS_LAYOUT {
            cases.extend(["postings", "omitted_list", "extra_membership"])
        } else {
            cases.push("membership")
        }
        if policy != RAW_LAYOUT {
            cases.push("ipa");
        }
        let mut rejected = Vec::new();
        for case in cases {
            let mut reply: Reply = e_decode(&bytes)?;
            let docs = reply.docs.as_mut().context("fixture documents")?;
            let graph = reply.graph.as_mut().context("fixture graph")?;
            match case {
                "request" => reply.request_hash[0] ^= 1,
                "codebook" => reply.books[0].material.rows += 1,
                "doc_id" => docs.rows[0].metadata.doc_id ^= 1,
                "length" => docs.rows[0].metadata.token_count += 1,
                "material" => {
                    let row = docs
                        .rows
                        .iter_mut()
                        .find(|d| !matches!(d.data, Data::Digest(_)))
                        .context("fixture candidate")?;
                    let n = usize::from(row.metadata.token_count);
                    let material = match &row.data {
                        Data::Raw(v) => pop_material(row.metadata.doc_id, n, v.clone(), vec![]),
                        Data::Commitments(v) => {
                            pop_material(row.metadata.doc_id, n, vec![], v.clone())
                        }
                        Data::Digest(_) => unreachable!(),
                    };
                    row.data = Data::Digest(e_leaf(&material)?);
                }
                "codes" => {
                    let row = docs
                        .rows
                        .iter_mut()
                        .find(|row| row.codes.is_revealed())
                        .context("fixture scored document")?;
                    row.codes = ComponentOpening::Digest(open_hash(
                        SchemeBackendV3::FixedRawFp16,
                        &row.metadata,
                        2,
                        &row.codes,
                    )?);
                }
                "adjacency" => docs.rows[0].adjacency = ComponentOpening::Digest([0; 32]),
                "merkle" => docs.path.siblings.push([0; 32]),
                "layout" => {
                    let other = if policy == POSTINGS_LAYOUT {
                        BLOCK_LAYOUT
                    } else {
                        POSTINGS_LAYOUT
                    };
                    ensure!(release.check(&keys, other).is_err());
                    rejected.push(case);
                    continue;
                }
                "result" => graph.results.reverse(),
                "entry" => graph.entries.clear(),
                "ipa" => {
                    let proof = reply.rerank.as_mut().context("fixture proof")?;
                    if let Some(projection) = &mut proof.projection {
                        projection.argument.clear();
                    } else {
                        proof.arguments.pop();
                    }
                }
                "scores" => {
                    let proof = reply.rerank.as_mut().context("fixture proof")?;
                    if let Some(v) = proof.table.first_mut() {
                        *v ^= 1
                    } else {
                        proof.table.push(1)
                    }
                }
                "postings" => graph.postings = None,
                "omitted_list" => {
                    graph.postings.as_mut().context("fixture list")?.lists.pop();
                }
                "extra_membership" => docs.membership.push(ComponentOpening::Digest([0; 32])),
                "membership" => {
                    docs.membership.pop();
                }
                _ => unreachable!(),
            }
            ensure!(
                receive(&r, &release, keys[1], &e_encode(&reply)?).is_err(),
                "accepted invalid {name}/{case}"
            );
            rejected.push(case);
        }
        results.push(
            serde_json::json!({"layout":name,"verified":hex::encode(honest),"rejected":rejected}),
        );
    }
    Ok(serde_json::json!({"layouts":results}))
}
