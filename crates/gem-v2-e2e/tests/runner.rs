//! The sample is repackaged in both real artifact frame formats to exercise
//! publication from disk, including the variable-length FP16 query reader.
use anyhow::Result;
use gem_v2_e2e::load_sample_dataset;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn npy(path: &Path, dtype: &str, shape: &str, data: &[u8]) -> Result<()> {
    let text = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({shape}), }}");
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend(118u16.to_le_bytes());
    bytes.extend(format!("{text:117}\n").as_bytes());
    bytes.extend(data);
    fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn offline_and_legacy_frames_original_ids_and_paired_reports() -> Result<()> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dataset/sample");
    let sample = load_sample_dataset(&src)?;
    let index = bincode::serialize(&sample.index)?;
    for legacy in [false, true] {
        let root = std::env::temp_dir().join(format!("gem-cli-{:016x}", rand::random::<u64>()));
        let input = root.join("inputs");
        fs::create_dir_all(&input)?;
        let mut runner: Value = serde_json::from_slice(&fs::read(src.join("runner.json"))?)?;
        for name in ["raw.npy", "token-offsets.u64"] {
            fs::copy(src.join(name), input.join(name))?;
        }
        let mut frame = vec![];
        let path = if legacy {
            runner["dataset"] = json!("msmarco1024");
            runner["queries"] = json!(2);
            frame.extend(gem_core::INDEX_MAGIC_V3);
            frame.extend(2u16.to_le_bytes());
            let values: Vec<_> = sample.queries[0].coordinates[..3 * 128]
                .iter()
                .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                .collect();
            npy(&input.join("queries.npy"), "<f2", "3, 128", &values)?;
            let offsets: Vec<_> = [0i64, 1, 3]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect();
            npy(&input.join("query-offsets.npy"), "<i8", "3,", &offsets)?;
            fs::write(input.join("query-rows.json"), "[[51,1,2],[72,0,1]]")?;
            input.join("index.v3")
        } else {
            frame.extend(b"G3OFFLN1");
            fs::create_dir(root.join("imported"))?;
            fs::write(input.join("query_ids.json"), "[51]")?;
            fs::copy(src.join("queries.npy"), input.join("queries.npy"))?;
            root.join("imported/index.offline")
        };
        frame.extend((index.len() as u64).to_le_bytes());
        frame.extend(&index);
        fs::write(path, frame)?;
        fs::write(input.join("runner.json"), serde_json::to_vec(&runner)?)?;
        let cmd = |mode: &str, plan: Value| -> Result<bool> {
            fs::write(root.join("plan.json"), serde_json::to_vec(&plan)?)?;
            let status = Command::new(env!("CARGO_BIN_EXE_gem-integrated"))
                .current_dir(&root)
                .args([mode, "plan.json"])
                .output()?;
            if !status.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&status.stderr));
            }
            Ok(status.status.success())
        };
        assert!(cmd(
            "publish",
            json!({"snapshot":"out","pins":"pins.json","source":".","threads":2,
            "build":{"batch_size":1,"controls":true}})
        )?);
        let plan = json!({"snapshot":"out","pins":"pins.json","queries":".","threads":2,
            "ids":[51],"expected_count":1,"repeat":1,"report":"verified.jsonl",
            "params":{"k":2,"rerank_k":4,"ef_search":4,"cluster_top_t":4}});
        assert!(cmd("run", plan.clone())?);
        let rows = fs::read_to_string(root.join("verified.jsonl"))?;
        assert_eq!(rows.lines().count(), 8);
        for line in rows.lines() {
            let v: Value = serde_json::from_str(line)?;
            assert_eq!(v["query_id"], 51);
            assert_eq!(v["ok"], true);
        }
        let mut bad = plan;
        bad["ids"] = json!([999]);
        bad["report"] = json!("wrong.jsonl");
        assert!(!cmd("run", bad)?);
        fs::remove_dir_all(root)?;
    }
    Ok(())
}
