//! Query-only sweep over an existing GEM index. The caller evaluates the ranked IDs against GT.
use anyhow::{Context, Result, ensure};
use gem_auth_scheme_multi::compact::{
    PreparedSchemeSnapshotV3, validate_trusted_scheme_snapshot_v3,
};
use gem_core::{CompactQueryV3, QueryV3, SearchParamsV3, compact_fp16_v1};
use gem_lotte_auth_pilot::{corpus_queries, load_bound_snapshot, offline};
use gem_search::compact::{
    FixedMetricTablesV3, FixedNodeDistanceV3, fixed_similarity_table_serial_v3,
    fixed_similarity_table_v3, maxsim_fixed_matrix_v3, replay_fixed_search_v3,
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

#[derive(Deserialize)]
struct Plan {
    dataset: String,
    query_rows: Vec<usize>,
    settings: Vec<SearchParamsV3>,
}

fn write_query_rankings(
    writer: &mut impl Write,
    source: &QueryV3,
    snapshot: &PreparedSchemeSnapshotV3,
    corpus: &offline::DiskCorpus,
    settings: &[SearchParamsV3],
    walks: &BTreeMap<(u32, u32), &SearchParamsV3>,
) -> Result<()> {
    let mut query = CompactQueryV3::new(source.clone())?;
    let dim = usize::from(source.dimension);
    let coarse = fixed_similarity_table_v3(&query, &snapshot.coarse_fixed)?;
    let fine = fixed_similarity_table_v3(&query, &snapshot.fine_fixed)?;
    let entries = &snapshot.index.cluster_entries;
    let mut pools = BTreeMap::new();
    for (&key, &params) in walks {
        query.source.params = params.clone();
        let tables = FixedMetricTablesV3::from_complete_tables(
            &coarse,
            fine.clone(),
            snapshot.fine_fixed.len() / dim,
            &query,
            entries,
        )?;
        let execution = replay_fixed_search_v3(&snapshot.index, entries, &query, &tables)?;
        // The engine applies rerank_k only after sorting the retained graph candidates.
        // Smaller pools for the same (t, ef) are prefixes in this order, not in document-ID order.
        let ids: Vec<_> = execution
            .trace
            .candidates
            .iter()
            .map(|n| n.doc_id)
            .collect();
        pools.insert(key, ids);
    }
    let union: BTreeSet<_> = pools.values().flatten().copied().collect();
    let scores: BTreeMap<_, _> = union
        .par_iter()
        .map(|&doc_id| -> Result<_> {
            let fixed = compact_fp16_v1(&corpus.bits(doc_id)?)?;
            let matrix = fixed_similarity_table_serial_v3(&query, &fixed)?;
            let distance = maxsim_fixed_matrix_v3(
                usize::from(source.token_count),
                fixed.len() / dim,
                &matrix,
            )?;
            Ok((doc_id, FixedNodeDistanceV3 { doc_id, distance }))
        })
        .collect::<Result<_>>()?;
    for (setting, params) in settings.iter().enumerate() {
        let pool = &pools[&(params.cluster_top_t, params.ef_search)];
        let mut ranking: Vec<_> = pool
            .iter()
            .take(params.rerank_k as usize)
            .map(|id| scores[id])
            .collect();
        let candidates = ranking.len();
        // This is the same distance and document-ID ordering used by rerank_fixed_matrices_v3.
        ranking.sort_unstable();
        let ids: Vec<_> = ranking
            .iter()
            .take(params.k as usize)
            .map(|n| n.doc_id)
            .collect();
        writeln!(
            writer,
            "{}",
            json!({"query_row":source.query_id, "query_tokens":source.token_count, "setting":setting,
            "candidate_count":candidates, "document_ids":ids})
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let work = args.next().context("expected DATA and PLAN.json")?;
    let plan: Plan =
        serde_json::from_reader(fs::File::open(args.next().context("expected PLAN.json")?)?)?;
    ensure!(
        args.next().is_none() && !plan.settings.is_empty() && !plan.query_rows.is_empty(),
        "invalid recall plan"
    );
    let cfg = offline::config(&work)?;
    ensure!(
        plan.dataset == cfg.dataset,
        "recall dataset differs from index"
    );
    let snapshot = load_bound_snapshot(&work, &cfg)?;
    let prepared = &snapshot.prepared;
    validate_trusted_scheme_snapshot_v3(&prepared.trusted)?;
    ensure!(
        snapshot.corpus.documents == cfg.documents
            && prepared.index.documents.len() == cfg.documents
            && prepared.index.dimension == cfg.dimension
            && snapshot.corpus.queries == cfg.queries,
        "GEM index and runner population differ"
    );
    let input = work.join("inputs");
    let queries = corpus_queries(
        &input,
        &snapshot.corpus,
        prepared.trusted.signed.manifest.source(),
    )?;
    ensure!(
        queries.len() == cfg.queries
            && plan.query_rows.iter().all(|&r| r < queries.len())
            && plan.query_rows.iter().collect::<BTreeSet<_>>().len() == plan.query_rows.len(),
        "invalid query rows"
    );
    let mut walks: BTreeMap<_, &SearchParamsV3> = BTreeMap::new();
    for p in &plan.settings {
        p.validate()?;
        ensure!(
            p.cluster_top_t as usize <= prepared.index.cluster_entries.len(),
            "too many clusters"
        );
        let widest = walks.entry((p.cluster_top_t, p.ef_search)).or_insert(p);
        if p.rerank_k > widest.rerank_k {
            *widest = p;
        }
    }
    let corpus = offline::DiskCorpus::new(snapshot.corpus, &input)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"dataset":cfg.dataset, "queries":cfg.queries,
        "documents":cfg.documents, "dimension":cfg.dimension,
        "snapshot":hex::encode(prepared.trusted.expected_manifest_digest)})
    )?;
    for (i, &row) in plan.query_rows.iter().enumerate() {
        ensure!(queries[row].query_id == row as u64, "query identity");
        write_query_rankings(
            &mut out,
            &queries[row],
            prepared,
            &corpus,
            &plan.settings,
            &walks,
        )?;
        if (i + 1) % 100 == 0 {
            eprintln!("completed {} of {} queries", i + 1, plan.query_rows.len());
        }
    }
    out.flush()?;
    Ok(())
}
