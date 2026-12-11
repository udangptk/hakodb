//! #524: the plan-cache rebind must keep the plan's **predicate** in step
//! with the rebind of the **scan**.
//!
//! The cache key deliberately omits the range bound that rides the ORDER BY
//! (the same shape with a different bound must hit the same cached plan -
//! the keyset-page lanes rely on it). The rebind rewrote the scan's bounds
//! from the live query but left the plan's filter on the first query's
//! bound, so the residual cut the widened scan back to the old bound and
//! the second query dropped rows.

use hakodb::config::{DurabilityMode, HakoConfig};
use hakodb::document::hako_doc::HakoDoc;
use hakodb::document::value::Value;
use hakodb::engine::Hako;
use hakodb::query::filter::Operator;
use hakodb::query::query::Query;
use std::time::Duration;

/// 20 documents with `score = 0..19` and `tag = "x"` on the even scores.
/// `score` carries a **secondary-only** index (no composite index), so the
/// planner rides the secondary range for the ORDER BY.
fn open(tag: &str) -> Hako {
    let d = std::env::temp_dir().join(format!(
        "hako-rebind-range-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&d);
    let cfg = HakoConfig { durability_mode: DurabilityMode::Manual, ..Default::default() };
    let db = Hako::open(&d, cfg).expect("open");
    for i in 0..20usize {
        let mut doc = HakoDoc::default();
        doc.insert("score", Value::Int(i as i64));
        if i % 2 == 0 {
            doc.insert("tag", Value::String("x".into()));
        }
        db.put("recs", &format!("d{i:02}"), &doc).expect("put");
    }
    db.create_index("recs", "score").expect("score index");
    assert!(db.await_quiescent(Duration::from_secs(30)));
    db
}

/// The query shape: a range on the ORDER BY field plus a second (not
/// indexed) filter - the shape that makes the plan residual.
fn q(bound: i64) -> Query {
    Query::new("recs")
        .where_filter("score", Operator::Gt, Value::Int(bound))
        .where_filter("tag", Operator::Eq, Value::String("x".into()))
        .order_by("score", true)
        .limit(100)
}

fn ids(db: &Hako, bound: i64) -> Vec<String> {
    db.query(q(bound)).expect("query").into_iter().map(|(id, _)| id).collect()
}

/// The wide bound first: the narrow bound must answer **its own** rows.
#[test]
fn the_narrow_bound_after_the_wide_bound_answers_its_own_rows() {
    let db = open("wide-first");
    assert_eq!(ids(&db, 10), vec!["d12", "d14", "d16", "d18"]);
    assert_eq!(ids(&db, 5), vec!["d06", "d08", "d10", "d12", "d14", "d16", "d18"]);
}

/// The narrow bound first: the wide bound must answer **its own** rows.
#[test]
fn the_wide_bound_after_the_narrow_bound_answers_its_own_rows() {
    let db = open("narrow-first");
    assert_eq!(ids(&db, 5), vec!["d06", "d08", "d10", "d12", "d14", "d16", "d18"]);
    assert_eq!(ids(&db, 10), vec!["d12", "d14", "d16", "d18"]);
}
