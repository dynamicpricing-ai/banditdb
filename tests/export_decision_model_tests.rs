//! A shard's footer names the decision model that produced its features: the
//! campaign's `metadata.decision_model`, under `banditdb.decision_model`.

use banditdb::engine::{write_campaign_parquet, DECISION_MODEL_KEY};
use banditdb::state::{Algorithm, CompletedInteraction, RewardStatus};
use banditdb::BanditDB;
use polars::prelude::*;
use serde_json::json;
use std::fs::File;
use std::path::PathBuf;

fn fresh(name: &str) -> (String, String) {
    let dir = format!("/tmp/banditdb_export_decision_model_{name}");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    (format!("{dir}/wal.jsonl"), dir)
}

fn shards(exports: &str, campaign: &str) -> Vec<PathBuf> {
    std::fs::read_dir(exports)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy().to_string();
            n.starts_with(&format!("{campaign}_")) && n.ends_with(".parquet")
        })
        .collect()
}

/// The footer value under `DECISION_MODEL_KEY`, parsed, and the row count.
fn footer(path: &PathBuf) -> (Option<serde_json::Value>, usize) {
    let mut reader = ParquetReader::new(File::open(path).unwrap());
    let meta = reader.get_metadata().unwrap().clone();
    let model = meta
        .key_value_metadata
        .iter()
        .flatten()
        .find(|kv| kv.key == DECISION_MODEL_KEY)
        .map(|kv| serde_json::from_str(kv.value.as_deref().unwrap()).unwrap());
    (model, reader.finish().unwrap().height())
}

fn jev() -> serde_json::Value {
    json!({
        "provider": "typesafe",
        "name": "jev",
        "version": "claims-v3",
        "questions": ["damage_visible", "fraud_signals"]
    })
}

#[tokio::test]
async fn checkpoint_stamps_decision_model_into_shard_footer() {
    let (wal, dir) = fresh("stamped");
    let db = BanditDB::new(&wal, &dir);
    let metadata = json!({
        "features": ["damage_visible", "fraud_signals", "bias"],
        "decision_model": jev(),
    });
    db.add_campaign(
        "claims",
        vec!["pay".into(), "review".into()],
        3,
        1.0,
        Algorithm::Linucb,
        Some(metadata),
        None,
    )
    .await
    .unwrap();
    db.add_campaign(
        "plain",
        vec!["a".into(), "b".into()],
        3,
        1.0,
        Algorithm::Linucb,
        Some(json!({"features": ["x", "y", "bias"]})),
        None,
    )
    .await
    .unwrap();
    for c in ["claims", "plain"] {
        let (_, iid) = db.predict(c, vec![0.9, 0.1, 1.0]).unwrap();
        db.reward(&iid, 1.0).await.unwrap();
    }
    db.checkpoint().await.unwrap();

    let exports = format!("{dir}/exports");
    let claims = shards(&exports, "claims");
    assert_eq!(claims.len(), 1);
    assert_eq!(footer(&claims[0]), (Some(jev()), 1));

    // No decision_model in metadata: no key, data unchanged.
    let plain = shards(&exports, "plain");
    assert_eq!(plain.len(), 1);
    assert_eq!(footer(&plain[0]), (None, 1));
}

/// Shards larger than one row group keep every row and the footer.
#[test]
fn multi_row_group_shard_keeps_rows_and_footer() {
    let (_, dir) = fresh("row_groups");
    let exports = format!("{dir}/exports");
    let n = 512 * 512 + 7;
    let rows: Vec<CompletedInteraction> = (0..n)
        .map(|i| CompletedInteraction {
            interaction_id: format!("i-{i}"),
            arm_id: "a".into(),
            context: vec![i as f64, 1.0],
            reward: Some(1.0),
            reward_status: RewardStatus::Rewarded,
            predicted_at: 1_700_000_000,
            rewarded_at: Some(1_700_000_001),
            arm_propensities: None,
            input_ref: None,
            budget: Vec::new(),
        })
        .collect();
    write_campaign_parquet(&exports, "big", &rows, 2, Some(&jev())).unwrap();

    let path = &shards(&exports, "big")[0];
    let mut reader = ParquetReader::new(File::open(path).unwrap());
    assert_eq!(reader.get_metadata().unwrap().row_groups.len(), 2);
    let (model, height) = footer(path);
    assert_eq!((model, height), (Some(jev()), n));
    let df = ParquetReader::new(File::open(path).unwrap())
        .finish()
        .unwrap();
    let ids = df.column("interaction_id").unwrap().str().unwrap();
    assert_eq!(ids.get(0), Some("i-0"));
    assert_eq!(ids.get(n - 1), Some(format!("i-{}", n - 1).as_str()));
}
