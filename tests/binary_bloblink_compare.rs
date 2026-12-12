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
