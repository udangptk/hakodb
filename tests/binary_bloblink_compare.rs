//! #532: a Binary filter must compare an out-of-line blob field by its
//! bytes. The stored blob decodes to `Value::BlobLink`, which shares the
//! Binary type weight and falls through the `Ord` fallback as `Equal` —
//! so every Binary `Eq` matched every blob field, whatever the bytes.
use hakodb::config::{DurabilityMode, HakoConfig};
use hakodb::document::hako_doc::HakoDoc;
use hakodb::document::value::Value;
use hakodb::engine::Hako;
use hakodb::query::filter::Operator;
use hakodb::query::query::Query;

fn open_db(dir: &std::path::Path) -> Hako {
    let mut cfg = HakoConfig::default();
    cfg.durability_mode = DurabilityMode::Manual;
    Hako::open(dir, cfg).expect("open")
}

fn open_db_threshold(dir: &std::path::Path, threshold: usize) -> Hako {
    let mut cfg = HakoConfig::default();
    cfg.durability_mode = DurabilityMode::Manual;
    cfg.value_blob_threshold_bytes = threshold;
    Hako::open(dir, cfg).expect("open")
}

fn quiesce(db: &Hako) {
    assert!(
        db.await_quiescent(std::time::Duration::from_secs(60)),
        "the engine never went quiescent"
    );
}

fn tmp(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "hakodb-532-{}-{}",
        label,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn ids(db: &Hako, q: Query) -> Vec<String> {
    let mut out: Vec<String> = db
        .query(q)
        .expect("query")
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    out.sort();
    out
}

const SMALL: &[u8] = b"tok000001";

fn seed(db: &Hako) {
    // Blob bytes drain on flush/quiesce (Manual durability); the
    // comparisons below read the stored bytes, so settle first.
    let mut big = HakoDoc::default();
    big.insert("token", Value::Binary(vec![7u8; 1024 * 1024]));
    db.put("recs", "big", &big).expect("put big");
    let mut small = HakoDoc::default();
    small.insert("token", Value::Binary(SMALL.to_vec()));
    db.put("recs", "small", &small).expect("put small");
    assert!(
        db.await_quiescent(std::time::Duration::from_secs(60)),
        "the engine never went quiescent"
    );
}

fn eq_token(v: Value) -> Query {
    Query::new("recs").where_filter("token", Operator::Eq, v)
}

#[test]
fn binary_filter_compares_blob_bytes() {
    let dir = tmp("blob-bytes");
    let db = open_db(&dir);
    seed(&db);

    // The issue reproduction: a 9-byte filter must not match the 1 MiB blob.
    assert_eq!(
        ids(&db, eq_token(Value::Binary(SMALL.to_vec()))),
        vec!["small"],
        "Eq with different bytes must not match the blob"
    );
    // Identical bytes DO match the blob (resolved, not fail-closed).
    assert_eq!(
        ids(&db, eq_token(Value::Binary(vec![7u8; 1024 * 1024]))),
        vec!["big"],
        "Eq with the blob's own bytes must match it"
    );
    // Same length, different bytes: length alone must not decide.
    assert_eq!(
        ids(&db, eq_token(Value::Binary(vec![9u8; 1024 * 1024]))),
        Vec::<String>::new(),
        "Eq with same-length different bytes must not match the blob"
    );
    // Ne is the mirror: the blob differs from the 9-byte filter.
    let ne = Query::new("recs").where_filter("token", Operator::Ne, Value::Binary(SMALL.to_vec()));
    assert_eq!(ids(&db, ne), vec!["big"], "Ne must include the differing blob");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_filter_compares_blob_bytes_with_index() {
    let dir = tmp("blob-bytes-idx");
    let db = open_db(&dir);
    seed(&db);
    db.create_index("recs", "token").expect("index");
    assert!(
        db.await_quiescent(std::time::Duration::from_secs(60)),
        "the engine never went quiescent"
    );

    assert_eq!(
        ids(&db, eq_token(Value::Binary(SMALL.to_vec()))),
        vec!["small"],
        "indexed Eq with different bytes must not match the blob"
    );
    assert_eq!(
        ids(&db, eq_token(Value::Binary(vec![7u8; 1024 * 1024]))),
        vec!["big"],
        "indexed Eq with the blob's own bytes must match it (sweep fallback resolved)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// #540: the same hole for String fields. Offload side-loads any field
/// over the threshold, String included; a String Eq filter against the
/// resulting BlobLink answered zero rows (type-weight fallback).
#[test]
fn string_filter_matches_blob_string() {
    let marker: String = "match-me-".repeat(2048); // 18 KiB > 16 KiB threshold
    let other: String = "diff-".repeat(4096);
    assert!(marker.len() > 16 * 1024 && other.len() > 16 * 1024);

    let seed_strings = |db: &Hako| {
        let mut batch = Vec::new();
        for i in 0..100usize {
            let mut d = HakoDoc::default();
            let payload = if i % 10 == 0 { &marker } else { &other };
            d.insert("payload", Value::String(payload.clone()));
            batch.push(hakodb::engine::BatchMutation::Put {
                collection: "strings".into(),
                doc_id: format!("d{i:03}"),
                doc: d,
            });
        }
        db.write_batch(batch).expect("seed");
        quiesce(db);
    };
    let expected: Vec<String> = (0..100usize)
        .filter(|i| i % 10 == 0)
        .map(|i| format!("d{i:03}"))
        .collect();
    let q = || {
        Query::new("strings").where_filter("payload", Operator::Eq, Value::String(marker.clone()))
    };

    // Blob threshold: decoded + projected lanes must both find the 10.
    let dir = tmp("blob-string");
    let db = open_db_threshold(&dir, 16 * 1024);
    seed_strings(&db);
    assert_eq!(ids(&db, q()), expected, "Eq String on a blob field (decoded lane)");
    let mut proj: Vec<String> = db
        .query_projected(q(), &["payload".to_string()])
        .expect("projected")
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    proj.sort();
    assert_eq!(proj, expected, "Eq String on a blob field (projected lane)");
    let _ = std::fs::remove_dir_all(&dir);

    // Inline control (threshold above the payload): unchanged semantics.
    let dir = tmp("inline-string");
    let db = open_db_threshold(&dir, 1024 * 1024);
    seed_strings(&db);
    assert_eq!(ids(&db, q()), expected, "Eq String inline control");
    let _ = std::fs::remove_dir_all(&dir);
}

/// #540 resolution semantics: the link does not record String-vs-Binary
/// (the read path's inflate flips ASCII blobs to String too), so
/// resolution follows the FILTER's type. A Binary filter matches a
/// String-origin blob by bytes; a String filter never matches a blob
/// whose bytes are not valid UTF-8.
#[test]
fn blob_resolution_follows_filter_type() {
    let dir = tmp("blob-xf");
    let db = open_db_threshold(&dir, 16 * 1024);
    let text: String = "cross-type-".repeat(2048); // > threshold, valid UTF-8
    let mut d = HakoDoc::default();
    d.insert("payload", Value::String(text.clone()));
    db.put("strings", "text", &d).expect("put text");
    let mut raw = HakoDoc::default();
    raw.insert("payload", Value::Binary(vec![0xFFu8; 20 * 1024]));
    db.put("strings", "raw", &raw).expect("put raw");
    quiesce(&db);

    let q = |v: Value| Query::new("strings").where_filter("payload", Operator::Eq, v);
    assert_eq!(
        ids(&db, q(Value::Binary(text.as_bytes().to_vec()))),
        vec!["text"],
        "Binary filter matches a String-origin blob by its bytes"
    );
    assert_eq!(
        ids(&db, q(Value::String(text.clone()))),
        vec!["text"],
        "String filter matches the String-origin blob (and not the invalid-UTF-8 one)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
