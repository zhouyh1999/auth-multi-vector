//! Portable publisher and paired, full-wire end-to-end correctness runner.
#![forbid(unsafe_code)]
mod check;
mod input;

use anyhow::{Context, Result, bail, ensure};
use bincode::Options;
use ed25519_dalek::SigningKey;
use gem_ads::sha256_bytes;
use gem_core::{QueryV3, SearchParamsV3};
use gem_v2_e2e::{
    publication::{Pins, Publication, PublicationConfig},
    *,
};
use rand::RngCore;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublishPlan {
    source: PathBuf,
    snapshot: PathBuf,
    pins: PathBuf,
    threads: usize,
    owner_key: Option<PathBuf>,
    #[serde(default)]
    build: PublicationConfig,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunPlan {
    snapshot: PathBuf,
    pins: PathBuf,
    queries: PathBuf,
    report: PathBuf,
    threads: usize,
    repeat: usize,
    ids: Option<Vec<u64>>,
    params: Option<SearchParamsV3>,
    layouts: Option<Vec<String>>,
    expected_count: Option<usize>,
    id_map: Option<PathBuf>,
    #[serde(default)]
    audit_all: bool,
}
fn pool(n: usize) -> Result<()> {
    ensure!(n > 0, "positive thread count required");
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()?;
    ensure!(rayon::current_num_threads() == n, "thread count mismatch");
    Ok(())
}
fn publish(plan: PublishPlan) -> Result<()> {
    pool(plan.threads)?;
    ensure!(!plan.pins.exists(), "pin file already exists");
    for path in [&plan.pins, &plan.snapshot] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut seed = [0; 32];
    if let Some(path) = plan.owner_key {
        seed = fs::read(path)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 32-byte owner key"))?;
    } else {
        rand::rngs::OsRng.try_fill_bytes(&mut seed)?;
    }
    let t = Instant::now();
    let pins = input::publish_source(
        &plan.source,
        &plan.snapshot,
        &plan.build,
        &SigningKey::from_bytes(&seed),
    )?;
    serde_json::to_writer_pretty(File::create_new(plan.pins)?, &pins)?;
    println!(
        "published {} layout(s), {:.3}s",
        pins.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn checked_request(
    p: &Publication,
    pin: &SnapshotPin,
    cache: Option<&V2TrustedClientState>,
    q: &QueryV3,
    native: &check::Native,
) -> Result<(Value, gem_core::Hash)> {
    let (vo, server) =
        V2Server::serve_query(&p.owner, q, &V2QueryConfig::integrated(cache.is_none()))?;
    let t = Instant::now();
    let bytes = bincode::serialize(&vo)?;
    let encode_ns = t.elapsed().as_nanos() as u64;
    let t = Instant::now();
    let received: V2QueryVo = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(bytes.len() as u64)
        .reject_trailing_bytes()
        .deserialize(&bytes)?;
    let decode_ns = t.elapsed().as_nanos() as u64;
    let r = V2Client::verify_integrated(pin, cache, q, &received)?;
    ensure!(server.trace == r.trace, "server/client replay mismatch");
    native.check(p, &r, q)?;
    let a = &server.ads_bill;
    let proj = a.proj.as_ref().context("missing graph counts")?;
    ensure!(
        bytes.len() == server.total_vo_bytes
            && r.total_vo_bytes == bytes.len()
            && a.hash_count == r.ads_bill.hash_count
            && 32 * a.hash_count == a.ads_hash_bytes
            && a.hash_count
                == proj.top
                    + proj.siblings
                    + proj.idle_roots
                    + proj.neighbor_groups
                    + proj.self_tails
            && vo.ads_vo.len()
                == a.postings_bytes
                    + a.codes_bytes
                    + a.adj_bytes
                    + a.rerank_digest_bytes
                    + a.meta_bytes
                    + a.ads_hash_bytes,
        "VO accounting mismatch"
    );
    let cover_digest = sha256_bytes(&bincode::serialize(&proj.fixed_cover)?);
    let wire = [
        bincode::serialized_size(&vo.signed_manifest)?,
        bincode::serialized_size(&vo.inline_entries)?,
        bincode::serialized_size(&vo.codebook_vo)?,
        bincode::serialized_size(&vo.ads_vo)?,
        bincode::serialized_size(&vo.rerank_vo)?,
    ];
    ensure!(
        wire.iter().sum::<u64>() == bytes.len() as u64
            && wire[2] as usize == server.codebook_bill.total_wire_bytes
            && wire[2] as usize == r.codebook_bill.total_wire_bytes
            && wire[4] as usize == server.rerank_bill.total_wire_bytes
            && wire[4] as usize == r.rerank_bill.total_wire_bytes
            && proj.unfolded_h == a.hash_count + proj.fold_credit
            && proj.fold_credit == proj.padding_credit + proj.known_credit,
        "wire fields mismatch"
    );
    let row = json!({
        "top_k":r.top_k,"ranked_integer_orig":native.ranked,"trace_orig":native.trace,
        "trace_digest":hex::encode(sha256_bytes(&bincode::serialize(&native.trace)?)),
        "fixed_cover_digest":hex::encode(cover_digest),
        "vo_bytes":bytes.len(),"wire_bytes":{"manifest":wire[0],"entries":wire[1],"joint_block":wire[2],
            "graph":wire[3],"document_block":wire[4]},
        "prove_ns":server.total_prove_ns,"search_ns":server.search_ns,"witness_load_ns":server.load_witnesses_ns,
        "encode_ns":encode_ns,"decode_ns":decode_ns,"verify_ns":r.total_verify_ns,
        "parse_ns":r.parse_ns,"replay_ns":r.replay_ns,"graph_verify_ns":r.ads_bill.verify_ns,
        "joint_verify_ns":r.codebook_bill.verify_ns,"document_verify_ns":r.rerank_bill.verify_ns,
        "graph":a,"joint_block":server.codebook_bill,"document_block":server.rerank_bill,
    });
    Ok((row, cover_digest))
}

fn run(plan: RunPlan) -> Result<()> {
    pool(plan.threads)?;
    ensure!(plan.repeat > 0, "positive repeat required");
    let pins: Pins = serde_json::from_reader(File::open(&plan.pins)?)?;
    let layouts = plan
        .layouts
        .unwrap_or_else(|| pins.keys().cloned().collect());
    ensure!(
        !layouts.is_empty()
            && layouts.iter().collect::<BTreeSet<_>>().len() == layouts.len()
            && layouts.iter().all(|k| pins.contains_key(k)),
        "invalid or duplicate layout"
    );
    let mut by_id = BTreeMap::new();
    for q in input::queries(&plan.queries, plan.params.as_ref(), plan.id_map.as_deref())? {
        ensure!(by_id.insert(q.query_id, q).is_none(), "duplicate query ID");
    }
    let ids = plan.ids.unwrap_or_else(|| by_id.keys().copied().collect());
    ensure!(
        !ids.is_empty()
            && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
            && ids.iter().all(|id| by_id.contains_key(id)),
        "unknown, empty or repeated ID list"
    );
    if let Some(n) = plan.expected_count {
        ensure!(n == ids.len(), "wrong query count");
    }
    if let Some(parent) = plan.report.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = File::create_new(&plan.report)?;
    let mut failed = 0;
    let mut count = 0;
    let mut covers = BTreeMap::new();
    let mut archive = None;
    let mut common_build = None;
    let mut common_ppr = None;
    let layout_set = layouts.clone();
    for layout in layouts {
        let pin = &pins[&layout];
        let p = Publication::open(&plan.snapshot, &layout, pin)?;
        let mut build = p.config.clone();
        if let Some(gem_ads::ClusterLayout::Ppr {
            alpha,
            tolerance,
            max_iterations,
            ..
        }) = build.cluster_layout.take()
        {
            let params = (alpha, tolerance, max_iterations);
            ensure!(
                *common_ppr.get_or_insert(params) == params,
                "different PPR parameters"
            );
        }
        let encoded = bincode::serialize(&build)?;
        ensure!(
            common_build.get_or_insert_with(|| encoded.clone()) == &encoded,
            "different build settings between layouts"
        );
        let manifest = &p.owner.signed_manifest.manifest;
        let digest = manifest.archive_digest.context("missing archive binding")?;
        if let Some(prev) = archive {
            ensure!(prev == digest, "different data between layouts");
        }
        archive = Some(digest);
        if plan.audit_all {
            p.audit()?;
        }
        let bundle = p.owner.first_visit_bundle();
        let cache = V2TrustedClientState::from_first_visit(&bundle, &pin.owner)?;
        let bootstrap_bytes = bincode::serialized_size(&bundle)?;
        for &id in &ids {
            let q = &by_id[&id];
            let native = check::Native::run(&p, q);
            let query_hash = hex::encode(sha256_bytes(&bincode::serialize(q)?));
            for repeat in 0..plan.repeat {
                for (visit, cached) in [("cold", None), ("warm", Some(&cache))] {
                    let mut record = json!({"trial_count":plan.repeat,"query_count":ids.len(),"layout_set":layout_set,"query_id":id,"repeat":repeat,"visit":visit,"layout":layout,
                        "protocol_version":manifest.protocol_version,"build":p.config,"threads":rayon::current_num_threads(),"params":q.params,
                        "pin":hex::encode(pin.digest),"archive":hex::encode(digest),"query_digest":query_hash,
                        "bootstrap_bytes":bootstrap_bytes,"reach":manifest.n_reach,"excluded":manifest.n_excluded,
                        "real_eps":manifest.n_real_eps});
                    let result = (|| -> Result<Value> {
                        let reference = native
                            .as_ref()
                            .map_err(|e| anyhow::anyhow!("native check: {e:#}"))?;
                        let (row, cover) = checked_request(&p, pin, cached, q, reference)?;
                        ensure!(
                            *covers.entry(id).or_insert(cover) == cover,
                            "fixed logical cover changed"
                        );
                        Ok(row)
                    })();
                    match result {
                        Ok(row) => {
                            record["ok"] = json!(true);
                            record["result"] = row;
                        }
                        Err(e) => {
                            failed += 1;
                            record["ok"] = json!(false);
                            record["error"] = json!(format!("{e:#}"));
                        }
                    }
                    writeln!(out, "{record}")?;
                    count += 1;
                }
            }
        }
    }
    out.flush()?;
    println!(
        "{} unique queries, {count} requests, {failed} failures",
        ids.len()
    );
    ensure!(failed == 0, "see failed requests in report");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        args.len() == 2,
        "usage: gem-integrated publish|run PLAN.json"
    );
    let path = Path::new(&args[1]);
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    match args[0].to_str() {
        Some("publish") => publish(serde_json::from_reader(f)?),
        Some("run") => run(serde_json::from_reader(f)?),
        _ => bail!("usage: gem-integrated publish|run PLAN.json"),
    }
}
