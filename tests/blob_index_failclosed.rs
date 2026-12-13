//! #567: a secondary index over a blob-backed field stores the
//! `BlobLink` (type-11 offset key), so Binary/String lookups miss and
//! ORDER BY returns offset order. The planner must fail closed to the
//! sweep for claims on blob-holding fields; indexed answers must equal
//! the no-index scan's.
use hakodb::config::{DurabilityMode, HakoConfig};
use hakodb::document::hako_doc::HakoDoc;
use hakodb::document::value::Value;
use hakodb::engine::{BatchMutation, Hako};
use hakodb::query::filter::Operator;
use hakodb::query::query::Query;

fn open_db(dir: &std::path::Path, threshold: usize) -> Hako {
    let mut cfg = HakoConfig::default();
    cfg.durability_mode = DurabilityMode::Manual;
    cfg.value_blob_threshold_bytes = threshold;
    Hako::open(dir, cfg).expect("open")
}

fn tmp(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "hakodb-567-{}-{}",
        label,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn quiesce(db: &Hako) {
    assert!(
        db.await_quiescent(std::time::Duration::from_secs(60)),
        "the engine never went quiescent"
    );
}

fn sorted_ids(rows: Vec<(String, HakoDoc)>) -> Vec<String> {
    let mut out: Vec<String> = rows.into_iter().map(|(id, _)| id).collect();
    out.sort();
    out
}

const BIG_LEN: usize = 1024 * 1024;

fn seed_binary(db: &Hako) {
    let mut batch = Vec::with_capacity(1001);
    for i in 0..1000usize {
        let mut d = HakoDoc::default();
        d.insert("token", Value::Binary(format!("tok{i:06}").into_bytes()));
        batch.push(BatchMutation::Put {
            collection: "recs".into(),
            doc_id: format!("d{i:04}"),
            doc: d,
        });
    }
    let mut big = HakoDoc::default();
    big.insert("token", Value::Binary(vec![7u8; BIG_LEN]));
    batch.push(BatchMutation::Put {
        collection: "recs".into(),
        doc_id: "big".into(),
        doc: big,
    });
    db.write_batch(batch).expect("seed");
    quiesce(db);
}

#[test]
fn indexed_binary_eq_and_in_match_scan() {
    let (ds, scan) = {
        let dir = tmp("bin-scan");
        let db = open_db(&dir, 16 * 1024);
        seed_binary(&db);
        (dir, db)
    };
    let (di, idx) = {
        let dir = tmp("bin-idx");
        let db = open_db(&dir, 16 * 1024);
        seed_binary(&db);
        db.create_index("recs", "token").expect("index");
        quiesce(&db);
        (dir, db)
    };

    let eq_big = || {
        Query::new("recs").where_filter("token", Operator::Eq, Value::Binary(vec![7u8; BIG_LEN]))
    };
    // The sweep finds the blob by its bytes; the type-11 index key never
    // matches a type-5 probe — the plan must sweep, not claim.
    assert_eq!(sorted_ids(scan.query(eq_big()).unwrap()), vec!["big"], "scan truth");
    assert_eq!(
        sorted_ids(idx.query(eq_big()).unwrap()),
        vec!["big"],
        "indexed Eq with the blob's bytes must match it (fail closed, #567)"
    );

    let small = Query::new("recs")
        .where_filter("token", Operator::Eq, Value::Binary(b"tok000123".to_vec()));
    assert_eq!(sorted_ids(idx.query(small).unwrap()), vec!["d0123"]);

    let in_big = Query::new("recs").where_filter(
        "token",
        Operator::In,
        Value::Array(vec![Value::Binary(vec![7u8; BIG_LEN])]),
    );
    assert_eq!(
        sorted_ids(idx.query(in_big).unwrap()),
        vec!["big"],
        "indexed In with the blob's bytes must match it"
    );

    let _ = std::fs::remove_dir_all(&ds);
    let _ = std::fs::remove_dir_all(&di);
}

fn seed_strings(db: &Hako, marker: &str) {
    let filler: String = "z".repeat(20 * 1024);
    let mut batch = Vec::with_capacity(1000);
    for i in 0..1000usize {
        let mut d = HakoDoc::default();
        let payload = if i % 100 == 0 { marker.to_string() } else { filler.clone() };
        d.insert("payload", Value::String(payload));
        batch.push(BatchMutation::Put {
            collection: "strings".into(),
            doc_id: format!("d{i:04}"),
            doc: d,
        });
    }
    db.write_batch(batch).expect("seed");
    quiesce(db);
}

#[test]
fn indexed_string_eq_order_and_range_match_scan() {
    let marker: String = "match-".repeat(3072); // 18 KiB > 16 KiB threshold
    let (ds, scan) = {
        let dir = tmp("str-scan");
        let db = open_db(&dir, 16 * 1024);
        seed_strings(&db, &marker);
        (dir, db)
    };
    let (di, idx) = {
        let dir = tmp("str-idx");
        let db = open_db(&dir, 16 * 1024);
        seed_strings(&db, &marker);
        db.create_index("strings", "payload").expect("index");
        quiesce(&db);
        (dir, db)
    };
    let marker_ids: Vec<String> = (0..1000usize)
        .filter(|i| i % 100 == 0)
        .map(|i| format!("d{i:04}"))
        .collect();

    // Eq String over the blob field.
    let eq_q = || {
        Query::new("strings")
            .where_filter("payload", Operator::Eq, Value::String(marker.clone()))
    };
    assert_eq!(sorted_ids(scan.query(eq_q()).unwrap()), marker_ids, "scan truth");
    assert_eq!(
        sorted_ids(idx.query(eq_q()).unwrap()),
        marker_ids,
        "indexed Eq String must match the scan (#567)"
    );

    // ORDER BY the blob field must return content order, not offset order:
    // every marker ('m') precedes every filler ('z').
    let ordered: Vec<String> = idx
        .query(Query::new("strings").order_by("payload", true))
        .expect("query")
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(ordered.len(), 1000);
    assert!(
        ordered[..10].iter().all(|id| marker_ids.contains(id)),
        "first page must be the marker rows, got {:?}",
        &ordered[..10]
    );

    // Range over a String bound on the blob field vs the scan.
    let range_q = || {
        Query::new("strings")
            .where_filter("payload", Operator::Gt, Value::String("n".repeat(20000)))
            .order_by("payload", true)
    };
    assert_eq!(
        sorted_ids(idx.query(range_q()).unwrap()),
        sorted_ids(scan.query(range_q()).unwrap()),
        "indexed String-bound range must match the scan (#567)"
    );

    let _ = std::fs::remove_dir_all(&ds);
    let _ = std::fs::remove_dir_all(&di);
}
