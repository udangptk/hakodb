use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use hashbrown::HashMap;

use super::plan::QueryPlan;
use super::planner::QueryPlanner;
use crate::index::manager::IndexManager;
use crate::query::query::Query;

/// LRU-ish cache of compiled QueryPlans keyed by a structural hash of the query.
/// The plan is a pure function of (Query, IndexManager-version) â€” the bench
/// re-issues the same shape 300 times in the stress loop, so caching it skips
/// the planner clone + filter walks per call.
///
/// The cache is intentionally bounded and TTL'd so it can't grow without limit
/// if the workload churns (Ponytail: tiny, no eviction policy, no async).
pub struct PlanCache {
    map: Mutex<HashMap<u64, (Arc<QueryPlan>, Instant)>>,
    /// Secondary-only fields per collection, computed once per index version.
    secondary_only: Mutex<HashMap<String, HashSet<String>>>,
    ttl: Duration,
    /// Bumped on every plan invocation (always, even on hit) so the next caller
    /// can tell we're exercising the cache. Not a correctness mechanism.
    #[cfg(test)]
    pub hits: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    pub misses: std::sync::atomic::AtomicU64,
}

impl PlanCache {
    pub fn new(ttl: Duration) -> Self {
        Self {
            map: Mutex::new(HashMap::with_capacity(64)),
            secondary_only: Mutex::new(HashMap::with_capacity(8)),
            ttl,
            #[cfg(test)]
            hits: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub fn get_or_compute(
        &self,
        query: &Query,
        indexes: &IndexManager,
        collection_rows: usize,
        worker_count: usize,
        index_ready: bool,
        vector_ready: bool,
    ) -> Arc<QueryPlan> {
        // Not ready (backfill or pending IndexOps, hakodb#71 BUG-2): plan
        // must reflect THIS instant (full-scan fallback), never a cached
        // index-backed plan from a readier moment; the fallback pollutes
        // no cache key either.
        if !index_ready {
            return Arc::new(QueryPlanner::plan(
                query, indexes, collection_rows, worker_count, false, vector_ready,
            ));
        }

        // #513: the secondary-only set is consulted for ONE field (the ORDER
        // BY's), so the cache hands out a bool - copying the set per query
        // was an allocation (the set's strings) on every lookup.
        let order_field = query.order_by.first().map(|o| o.field.as_str());
        let secondary_range_shape =
            self.secondary_only_contains(indexes, &query.collection, order_field);
        let key = hash_query(query, secondary_range_shape);
        let now = Instant::now();

        // Fast path: read-only peek, no lock if no hit.
        if let Some((plan, ts)) = self.map.lock().get(&key).cloned() {
            if now.duration_since(ts) < self.ttl
                && Self::plan_still_valid(&plan, indexes, collection_rows)
            {
                #[cfg(test)] self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return plan;
            }
        }

        // Slow path: build a fresh plan.
        let plan = QueryPlanner::plan(query, indexes, collection_rows, worker_count, index_ready, true);
        let arc = Arc::new(plan);

        self.map.lock().insert(key, (arc.clone(), now));
        #[cfg(test)] self.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        arc
    }

    /// True when `field` is indexed ONLY by a secondary index (no composite
    /// carries it) - the shape that makes a range filter rebindable (#524).
    ///
    /// The set is cached per collection; the lookup happens under the lock,
    /// so the hot path copies nothing (#513).
    fn secondary_only_contains(
        &self,
        indexes: &IndexManager,
        collection: &str,
        field: Option<&str>,
    ) -> bool {
        let Some(field) = field else { return false };
        {
            let guard = self.secondary_only.lock();
            if let Some(fields) = guard.get(collection) {
                return fields.contains(field);
            }
        }
        // The slow path: build the set once per collection.
        let fields: HashSet<String> = indexes
            .secondary
            .get(collection)
            .map(|m| {
                m.keys()
                    .filter(|field| {
                        !indexes.indexes_for_collection(collection)
                            .any(|idx| idx.definition.fields.iter().any(|f| f.field == field.as_str()))
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let hit = fields.contains(field);
        self.secondary_only.lock().insert(collection.to_string(), fields);
        hit
    }

    /// Drop everything. Call after a schema change (index add/remove) so stale
    /// plans don't linger past their logical validity.
    pub fn invalidate(&self) {
        self.map.lock().clear();
        self.secondary_only.lock().clear();
    }

    /// A cached plan can outlive a fact it was built on. The composite
    /// coverage is one (hakodb#388): the cursor shape rides a composite
    /// only when the tree holds every document of the collection, and a
    /// write that adds a document without the indexed field breaks that
    /// premise — the cached plan would silently drop the document. Re-check
    /// it on a hit, or re-plan.
    ///
    /// The secondary index has the same premise (#476): it holds only the
    /// documents that CARRY the field, so its walk answers the collection's
    /// row set only while it covers every document (or the query rejects
    /// the documents without the field).
    fn plan_still_valid(
        plan: &QueryPlan,
        indexes: &IndexManager,
        collection_rows: usize,
    ) -> bool {
        // #526: a cross-type flag can flip after the plan was cached
        // (a numeric string inserted into a previously Int-only field).
        // The cached exact-key claim would then hide rows — recheck the
        // planner's exhaustiveness rule and replan. Sweep plans are
        // always valid here (they already are the fail-closed answer).
        if !matches!(plan.scan, crate::query::plan::ScanType::FullCollection)
            && (crate::query::planner::QueryPlanner::ambiguous_distrusted(
                indexes,
                &plan.collection,
                &plan.filters,
                &plan.or_groups,
            ) || crate::query::planner::QueryPlanner::blob_order_distrusted(
                indexes,
                &plan.collection,
                &plan.order_by,
            ))
        {
            return false;
        }
        match &plan.scan {
            crate::query::plan::ScanType::SecondaryIndexRange { field, .. } => {
                // The cursor window rides the index (the scan path has no
                // cursor of its own) and a filter on the field rejects the
                // documents without it (the scan requires the field to be
                // present) - both keep the premise whatever the index
                // covers.
                if plan.has_cursor_bounds || plan.filters.iter().any(|f| f.field == *field) {
                    return true;
                }
                match indexes
                    .secondary
                    .get(&plan.collection)
                    .and_then(|m| m.get(field))
                {
                    Some(index) => index.doc_count() == collection_rows,
                    None => true,
                }
            }
            crate::query::plan::ScanType::CompositeIndex { index_id, .. }
            | crate::query::plan::ScanType::CompositeIndexRange { index_id, .. } => {
                // #477: the composite tree holds only the documents that
                // carry EVERY indexed field. The walk's row set is the
                // answer's row set only while the documents it drops are
                // excluded by the query itself: the tree covers every
                // document, or every composite field has an AND filter (a
                // document that lacks one fails that filter). The cursor
                // window rides the index (the scan has no cursor).
                Self::composite_serves_row_set(plan, indexes, *index_id, collection_rows)
            }
            crate::query::plan::ScanType::UnionIndex { scans } => {
                // The union's row set is the union of its scans' row sets.
                scans.iter().all(|s| match s {
                    crate::query::plan::ScanType::CompositeIndex { index_id, .. } => {
                        Self::composite_serves_row_set(plan, indexes, *index_id, collection_rows)
                    }
                    _ => true,
                })
            }
            _ => true,
        }
    }

    /// #477: the composite tree holds only the documents that carry EVERY
    /// indexed field, so a walk over it answers the collection's row set
    /// only while the documents it drops are excluded by the query itself:
    /// the tree covers every document, or every composite field has an AND
    /// filter (a document that lacks one fails that filter - the scan is
    /// fail-closed), or the dropped documents are exactly the ones the
    /// query rejects (#505). The cursor window rides the index (the scan path
    /// has no cursor of its own).
    fn composite_serves_row_set(
        plan: &QueryPlan,
        indexes: &IndexManager,
        index_id: u32,
        collection_rows: usize,
    ) -> bool {
        let Some(idx) = indexes.composite.get(index_id) else {
            return true;
        };
        if plan.has_cursor_bounds || idx.doc_count() == collection_rows {
            return true;
        }
        // #505: the same rule the planner uses - the documents the tree
        // drops are the ones the query's filter rejects. The counts are
        // read NOW, so a write that breaks the premise expires the plan.
        if QueryPlanner::dropped_docs_are_rejected(
            &plan.collection,
            &plan.filters,
            &idx.definition,
            idx.doc_count(),
            indexes,
        ) {
            return true;
        }
        idx.definition
            .fields
            .iter()
            .all(|f| plan.filters.iter().any(|qf| qf.field == f.field))
    }
}

impl Default for PlanCache {
    fn default() -> Self {
        // 1 second is enough to absorb the bench's 300-iter stress loop on a
        // single query shape while not serving stale plans across schema changes.
        Self::new(Duration::from_secs(1))
    }
}

/// Hash a query's STRUCTURE â€” collection, filters (field+op+value), order,
/// limit, offset, projection, cursor bounds. Anything that changes the plan.
/// `aggregation` and `or_groups` included because both affect `ScanType`.
fn hash_query(q: &Query, secondary_range_shape: bool) -> u64 {
    let mut h = DefaultHasher::new();
    q.collection.hash(&mut h);
    let order_field = q.order_by.first().map(|o| o.field.as_str());

    // #513: the section-presence bitmap. It says which of the seven
    // sections carry content, and it is written BEFORE them - so two
    // queries with a different section set differ at a FIXED offset
    // (the collection's bytes are the same), whatever their content
    // looks like. One byte instead of the ten marker bytes a plain
    // query used to pay.
    let mut sections = 0u8;
    if !q.filters.is_empty() {
        sections |= 1;
    }
    if !q.or_groups.is_empty() {
        sections |= 2;
    }
    if !q.not_groups.is_empty() {
        sections |= 4;
    }
    if !q.elem_match.is_empty() {
        sections |= 8;
    }
    if !q.projection.is_empty() {
        sections |= 16;
    }
    if !q.aggregations.is_empty() {
        sections |= 32;
    }
    if !q.group_by.is_empty() {
        sections |= 64;
    }
    sections.hash(&mut h);

    // #517: every section gets its own marker. The sections used to
    // hash as one flat sequence, so `filters = [f1, f2]` and
    // `or_groups = [[f1], [f2]]` produced the SAME key: the second
    // query reused the first query's plan and answered the first
    // query's rows. The markers are distinct from the cursor-bound
    // tags (0..3) below, and every section is written in order, so the
    // byte streams of two different shapes differ.
    //
    // #513: a marker is written only for a NON-EMPTY section. An empty
    // section contributes nothing to the stream, so the marker only says
    // WHICH section is non-empty - the distinction the fix needs. The
    // bitmap above already separates two different section sets, so the
    // marker is now a delimiter (it keeps the sections' CONTENT from
    // running into each other), not a presence tag.
    if !q.filters.is_empty() {
        4u8.hash(&mut h); // the AND filters
        // #550: a query with cursor bounds keeps the range filter's value
        // in the key: the scan's bounds are the INTERSECTION of the
        // filter's bound and the cursor's anchor, and the rebind does not
        // rewrite the scan's bounds when a cursor is present (the anchor
        // is in the key, the filter's value would not be) - a stale bound
        // would answer the wrong rows.
        let has_cursor_bounds = q.start_at.is_some()
            || q.start_after.is_some()
            || q.end_at.is_some()
            || q.end_before.is_some();
        for f in &q.filters {
            f.field.hash(&mut h);
            (f.op as u8).hash(&mut h);
            let rebindable_range = secondary_range_shape
                && !has_cursor_bounds
                && order_field == Some(f.field.as_str())
                && matches!(f.op,
                    crate::query::filter::Operator::Gt
                    | crate::query::filter::Operator::Gte
                    | crate::query::filter::Operator::Lt
                    | crate::query::filter::Operator::Lte);
            if !rebindable_range {
                hash_filter_value(&f.op, &f.value, &mut h);
            }
        }
    }
    if !q.or_groups.is_empty() {
        5u8.hash(&mut h); // the OR groups
        for g in &q.or_groups {
            // The group's own length: `[[f1, f2]]` and `[[f1], [f2]]` are
            // different plans (a multi-filter group falls back to the full
            // scan, single-filter groups ride the index union).
            g.len().hash(&mut h);
            for f in g {
                f.field.hash(&mut h);
                (f.op as u8).hash(&mut h);
                hash_filter_value(&f.op, &f.value, &mut h);
            }
        }
    }
    // The negated groups (issue #503): a query that differs only by its
    // NOT groups must not share a plan - the groups decide rows, so the
    // plan's residual flag differs.
    if !q.not_groups.is_empty() {
        6u8.hash(&mut h); // the NOT groups
        for g in &q.not_groups {
            (match g.logic {
                crate::query::filter::FilterLogic::And => 0u8,
                crate::query::filter::FilterLogic::Or => 1u8,
            })
            .hash(&mut h);
            g.filters.len().hash(&mut h);
            for f in &g.filters {
                f.field.hash(&mut h);
                (f.op as u8).hash(&mut h);
                hash_filter_value(&f.op, &f.value, &mut h);
            }
        }
    }
    // elemMatch clauses (F3): field + each sub-filter.
    if !q.elem_match.is_empty() {
        7u8.hash(&mut h); // the elemMatch clauses
        for c in &q.elem_match {
            c.field.hash(&mut h);
            c.filters.len().hash(&mut h);
            for f in &c.filters {
                f.field.hash(&mut h);
                (f.op as u8).hash(&mut h);
                hash_filter_value(&f.op, &f.value, &mut h);
            }
        }
    }
    for o in &q.order_by {
        o.field.hash(&mut h);
        o.ascending.hash(&mut h);
    }
    q.limit.hash(&mut h);
    // Offset must key the plan: SortedKeys/FTS plans carry a bare limit and
    // apply offset inside the slice, so sharing a plan across offsets would
    // reuse a too-small scan_limit and over-fetch the whole collection.
    q.offset.hash(&mut h);
    // ponytail: defer_blobs changes executor output (inflated vs BlobLink),
    // so it must key the plan â€” otherwise a deferred query reuses an eager
    // plan's output shape or vice versa.
    q.defer_blobs.hash(&mut h);
    // ponytail: raw changes executor output (bytes vs docs) â€” same
    // keying requirement as defer_blobs.
    q.raw.hash(&mut h);
    // #522: the tail sections get their own markers, too. The projection
    // and the GROUP BY fields used to hash as one flat sequence, so a
    // projected query and a grouped query produced the SAME key: the
    // second query reused the first query's plan and answered with the
    // first query's document shape (fields missing).
    if !q.projection.is_empty() {
        8u8.hash(&mut h); // the projection
        for p in &q.projection {
            p.hash(&mut h);
        }
    }
    if !q.aggregations.is_empty() {
        9u8.hash(&mut h); // the aggregations
        for a in &q.aggregations {
            hash_agg(a, &mut h);
        }
    }
    // The GROUP BY fields (issue #426): two queries that differ only by
    // their grouping must not share a plan.
    if !q.group_by.is_empty() {
        10u8.hash(&mut h); // the GROUP BY fields
        for g in &q.group_by {
            g.hash(&mut h);
        }
    }

    // Cursor bounds â€” these change the index range and must invalidate.
    // ponytail: tag WHICH bound is set, not just its value â€” start_at=[k]
    // and start_after=[k] hash identically otherwise and share a plan
    // (inclusive vs exclusive), returning wrong rows.
    // #545: the anchors are hashed DEEPLY - an array anchor hashes by its
    // discriminant only in the shallow hash, so two different array
    // anchors shared a plan (and the second query paged from the first
    // query's anchor: the wrong rows).
    if let Some(v) = &q.start_at { 0u8.hash(&mut h); for x in v { hash_value_deep(x, &mut h); } }
    if let Some(v) = &q.start_after { 1u8.hash(&mut h); for x in v { hash_value_deep(x, &mut h); } }
    if let Some(v) = &q.end_at { 2u8.hash(&mut h); for x in v { hash_value_deep(x, &mut h); } }
    if let Some(v) = &q.end_before { 3u8.hash(&mut h); for x in v { hash_value_deep(x, &mut h); } }

    h.finish()
}

fn hash_value(v: &crate::document::value::Value, h: &mut DefaultHasher) {
    // A discriminant-only hash for the variants we care about for the plan
    // shape. #523: Binary and Map hash their CONTENTS - the plan carries
    // the filter's value, so two different values must never share a plan
    // (the second query would run the first query's plan and answer the
    // first query's rows). An Array still hashes by its discriminant here;
    // the filter path hashes an array's items (hash_filter_value).
    match v {
        crate::document::value::Value::Null => 0u8.hash(h),
        crate::document::value::Value::Bool(b) => { 1u8.hash(h); b.hash(h); }
        crate::document::value::Value::Int(i) => { 2u8.hash(h); i.hash(h); }
        crate::document::value::Value::Float(f) => { 3u8.hash(h); f.to_bits().hash(h); }
        crate::document::value::Value::String(s) => { 4u8.hash(h); s.hash(h); }
        crate::document::value::Value::Binary(b) => {
            // #523: the bytes, not the length - two Binary values of the
            // same length are different filters.
            5u8.hash(h);
            b.hash(h);
        }
        crate::document::value::Value::Timestamp(t) => { 6u8.hash(h); t.hash(h); }
        crate::document::value::Value::Reference { collection, doc_id } => {
            7u8.hash(h); collection.hash(h); doc_id.hash(h);
        }
        crate::document::value::Value::BlobLink { offset, len } => {
            8u8.hash(h); offset.hash(h); len.hash(h);
        }
        crate::document::value::Value::Array(_) => 9u8.hash(h),
        // #523: the entries, not just the discriminant.
        crate::document::value::Value::Map(pairs) => {
            10u8.hash(h);
            hash_map(pairs, h);
        }
        crate::document::value::Value::ServerTimestamp => 11u8.hash(h),
    }
}

/// Per-filter value hash.
///
/// #523: a Binary filter value hashes its BYTES (not its length) and a Map
/// filter value hashes its ENTRIES (not just its discriminant) - for every
/// operator. `Near` included: the query vector rides the Binary and the
/// plan embeds it (VectorKnn carries the bytes), so same-dim
/// different-vector queries must never share one plan (they would return
/// each other's neighbors).
fn hash_filter_value(
    op: &crate::query::filter::Operator,
    v: &crate::document::value::Value,
    h: &mut DefaultHasher,
) {
    // Traverse marker carries the whole walk in a Map (anchor, dir, edge,
    // depth): same rule as Near â€” two walks with different payloads must
    // never share a plan. Hash the entries, sorted for determinism.
    if matches!(op, crate::query::filter::Operator::Traverse) {
        if let crate::document::value::Value::Map(pairs) = v {
            12u8.hash(h);
            let mut entries: Vec<(&str, String)> = pairs
                .iter()
                .map(|(k, vv)| (k.as_ref(), format!("{vv:?}")))
                .collect();
            entries.sort();
            entries.hash(h);
            return;
        }
    }
    // #420/#424: an array-valued filter rides its CONTENTS into the plan:
    // the Between bounds, an `In`/`NotIn` value list. Two such filters with
    // different contents must never share a plan - the plan carries the
    // filter values, so a stale plan answers with the previous query's
    // rows. The array's contents are hashed, not just its discriminant.
    if let crate::document::value::Value::Array(items) = v {
        13u8.hash(h);
        items.len().hash(h);
        for i in items {
            hash_value_deep(i, h);
        }
        return;
    }
    hash_value(v, h);
}

/// A Map's entries, in **insertion order**, with the values hashed deeply.
///
/// #523: the Map used to hash by its discriminant only, so two different
/// Maps shared one plan and the second query answered the first query's
/// rows.
///
/// The order is the Map's own: `Value`'s equality, its ordering and the
/// storage codec all treat a Map as an ordered list of entries
/// (`value.rs:189`, `value.rs:248`, `hako_doc.rs:754`), so two Maps with
/// the same entries in a different order are different values - and they
/// must get different keys. Sorting the entries here would merge them
/// into one plan and the second query would be answered with the first
/// query's filter.
fn hash_map(
    pairs: &[(Arc<str>, crate::document::value::Value)],
    h: &mut DefaultHasher,
) {
    pairs.len().hash(h);
    for (k, v) in pairs {
        k.hash(h);
        hash_value_deep(v, h);
    }
}

/// A recursive hash of the value's contents - the Between bounds, the
/// array-valued filters and a Map's entries need them.
fn hash_value_deep(v: &crate::document::value::Value, h: &mut DefaultHasher) {
    use crate::document::value::Value;
    match v {
        Value::Array(items) => {
            14u8.hash(h);
            items.len().hash(h);
            for i in items {
                hash_value_deep(i, h);
            }
        }
        Value::Map(pairs) => {
            15u8.hash(h);
            hash_map(pairs, h);
        }
        other => hash_value(other, h),
    }
}

fn hash_agg(a: &crate::query::query::AggregateOp, h: &mut DefaultHasher) {
    match a {
        crate::query::query::AggregateOp::Count => 0u8.hash(h),
        crate::query::query::AggregateOp::Sum(f) => { 1u8.hash(h); f.hash(h); }
        crate::query::query::AggregateOp::Avg(f) => { 2u8.hash(h); f.hash(h); }
        crate::query::query::AggregateOp::Min(f) => { 3u8.hash(h); f.hash(h); }
        crate::query::query::AggregateOp::Max(f) => { 4u8.hash(h); f.hash(h); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::query::{AggregateOp, Query};
    use crate::query::filter::{Filter, Operator};
    use crate::query::order::OrderBy;
    use crate::document::value::Value;
    use crate::index::composite::definition::{CompositeIndexDefinition, SortDirection};
    use crate::index::manager::IndexManager;

    fn q_active_eq() -> Query {
        Query::new("bench")
            .where_filter("active", Operator::Eq, Value::Bool(true))
            .limit(50)
    }

    #[test]
    fn same_shape_returns_same_plan() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let p1 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        let p2 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        // Same shape, different collection_rows â€” plan must be the same (collection_rows
        // is a planner hint, not a structural input that changes ScanType).
        let p3 = cache.get_or_compute(&q_active_eq(), &idx, 10000, 4, true, true);
        assert!(Arc::ptr_eq(&p1, &p2));
        assert!(Arc::ptr_eq(&p1, &p3));
        assert_eq!(cache.hits.load(std::sync::atomic::Ordering::Relaxed), 2);
        assert_eq!(cache.misses.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn different_filter_field_invalidates() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let p1 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);

        let q2 = Query::new("bench")
            .where_filter("tenant", Operator::Eq, Value::String("tenant-2".into()))
            .limit(50);
        let p2 = cache.get_or_compute(&q2, &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn ttl_expires_old_plan() {
        let cache = PlanCache::new(Duration::from_millis(10));
        let idx = IndexManager::default();
        let p1 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        std::thread::sleep(Duration::from_millis(20));
        let p2 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn composite_range_threshold_changes_plan_key() {
        let cache = PlanCache::default();
        let mut idx = IndexManager::default();
        idx.create_secondary_index("bench", "score");
        idx.create_index(CompositeIndexDefinition::new("bench").with_fields(vec![
            ("tenant".to_string(), SortDirection::Asc),
            ("score".to_string(), SortDirection::Asc),
        ]));

        let query = |threshold: i64| {
            let mut q = Query::new("bench")
                .where_filter("tenant", Operator::Eq, Value::String("t07".into()));
            q.filters.push(crate::query::filter::Filter {
                field: "score".into(),
                op: Operator::Gte,
                value: Value::Int(threshold),
            });
            q.order_by.push(OrderBy { field: "score".into(), ascending: true });
            q.limit = Some(100);
            q
        };

        let p1 = cache.get_or_compute(&query(100), &idx, 10000, 4, true, true);
        let p2 = cache.get_or_compute(&query(200), &idx, 10000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2), "composite range values must not share a cached plan");
    }

    #[test]
    fn cursor_change_invalidates() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let mut q1 = Query::new("bench");
        q1.order_by.push(OrderBy { field: "id".into(), ascending: true });
        q1.start_at = Some(vec![Value::String("b_100".into())]);
        q1.limit = Some(5);
        let p1 = cache.get_or_compute(&q1, &idx, 1000, 4, true, true);

        let mut q2 = Query::new("bench");
        q2.order_by.push(OrderBy { field: "id".into(), ascending: true });
        q2.start_at = Some(vec![Value::String("b_500".into())]);
        q2.limit = Some(5);
        let p2 = cache.get_or_compute(&q2, &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    /// #545: an ARRAY-valued cursor anchor must not share a plan. The
    /// anchor's items used to hash by their discriminant only, so two
    /// different array anchors got the same key - and the second query
    /// ran the first query's plan, with the first query's cursor window.
    #[test]
    fn an_array_valued_cursor_anchor_does_not_share_a_plan() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let q = |v: i64| {
            let mut q = Query::new("bench");
            q.order_by.push(OrderBy { field: "id".into(), ascending: true });
            q.start_at = Some(vec![Value::Array(vec![Value::Int(v)])]);
            q.limit = Some(5);
            q
        };
        let p1 = cache.get_or_compute(&q(1), &idx, 1000, 4, true, true);
        let p2 = cache.get_or_compute(&q(2), &idx, 1000, 4, true, true);
        assert!(
            !Arc::ptr_eq(&p1, &p2),
            "an array-valued cursor anchor must not share a plan"
        );
        // The same anchor still hits the cached plan: the key stays a pure
        // function of the query shape (the cursor pages rely on it).
        let p1_again = cache.get_or_compute(&q(1), &idx, 1000, 4, true, true);
        assert!(Arc::ptr_eq(&p1, &p1_again));
    }

    #[test]
    fn invalidate_clears() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let p1 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        cache.invalidate();
        let p2 = cache.get_or_compute(&q_active_eq(), &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn change_in_op_invalidates() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let q1 = Query::new("bench").where_filter("age", Operator::Gt, Value::Int(20));
        let p1 = cache.get_or_compute(&q1, &idx, 1000, 4, true, true);
        let q2 = Query::new("bench").where_filter("age", Operator::Lt, Value::Int(20));
        let p2 = cache.get_or_compute(&q2, &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    /// #517: the AND filters and the OR groups must not share a plan. The
    /// two sections used to hash as the same flat sequence of
    /// `(field, op, value)`, so the second query ran the first query's
    /// plan - and answered the first query's rows.
    #[test]
    fn the_and_filters_and_the_or_groups_do_not_share_a_plan() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let and_q = Query::new("bench")
            .where_filter("a", Operator::Eq, Value::String("x".into()))
            .where_filter("b", Operator::Eq, Value::String("y".into()));
        let or_q = Query::new("bench")
            .or_where("a", Operator::Eq, Value::String("x".into()))
            .or_where("b", Operator::Eq, Value::String("y".into()));
        let p_and = cache.get_or_compute(&and_q, &idx, 1000, 4, true, true);
        let p_or = cache.get_or_compute(&or_q, &idx, 1000, 4, true, true);
        assert!(
            !Arc::ptr_eq(&p_and, &p_or),
            "the OR groups must not reuse the AND filters' plan"
        );
        // The same shape still hits the cached plan: the key stays a pure
        // function of the query shape (the cursor/offset pages rely on it).
        let p_and_again = cache.get_or_compute(&and_q, &idx, 1000, 4, true, true);
        assert!(Arc::ptr_eq(&p_and, &p_and_again));
    }

    /// #513: the section markers are written only for a NON-EMPTY section.
    /// The markers still separate the sections: the same predicate in the
    /// AND filters, in an OR group, in a NOT group and in an elemMatch
    /// clause are four different plans.
    #[test]
    fn the_same_predicate_in_four_sections_gives_four_plans() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let f = Filter {
            field: "a".into(),
            op: Operator::Eq,
            value: Value::Int(1),
        };

        let and_q = Query::new("bench").where_filter("a", Operator::Eq, Value::Int(1));
        let or_q = Query::new("bench").or_where("a", Operator::Eq, Value::Int(1));
        let not_q = Query::new("bench").where_not(vec![f.clone()]);
        let elem_q = Query::new("bench").elem_match("a", vec![f.clone()]);

        let p_and = cache.get_or_compute(&and_q, &idx, 1000, 4, true, true);
        let p_or = cache.get_or_compute(&or_q, &idx, 1000, 4, true, true);
        let p_not = cache.get_or_compute(&not_q, &idx, 1000, 4, true, true);
        let p_elem = cache.get_or_compute(&elem_q, &idx, 1000, 4, true, true);

        assert!(!Arc::ptr_eq(&p_and, &p_or), "the OR group must not reuse the AND plan");
        assert!(!Arc::ptr_eq(&p_and, &p_not), "the NOT group must not reuse the AND plan");
        assert!(!Arc::ptr_eq(&p_and, &p_elem), "the elemMatch must not reuse the AND plan");
        assert!(!Arc::ptr_eq(&p_or, &p_not), "the NOT group must not reuse the OR plan");
        assert!(!Arc::ptr_eq(&p_or, &p_elem), "the elemMatch must not reuse the OR plan");
        assert!(!Arc::ptr_eq(&p_not, &p_elem), "the elemMatch must not reuse the NOT plan");

        // The same shape still hits its own plan.
        assert!(Arc::ptr_eq(&p_and, &cache.get_or_compute(&and_q, &idx, 1000, 4, true, true)));
        assert!(Arc::ptr_eq(&p_not, &cache.get_or_compute(&not_q, &idx, 1000, 4, true, true)));
    }

    #[test]
    fn aggregate_change_invalidates() {
        let cache = PlanCache::default();
        let idx = IndexManager::default();
        let q1 = Query::new("bench").aggregate(AggregateOp::Count);
        let p1 = cache.get_or_compute(&q1, &idx, 1000, 4, true, true);
        let q2 = Query::new("bench").aggregate(AggregateOp::Sum("age".into()));
        let p2 = cache.get_or_compute(&q2, &idx, 1000, 4, true, true);
        assert!(!Arc::ptr_eq(&p1, &p2));
    }

    /// #476: the secondary index holds only the documents that CARRY the
    /// field, so its walk answers the collection's row set only while it
    /// covers every document. A document without the field breaks that
    /// premise - the cached plan would silently drop it.
    #[test]
    fn a_secondary_order_by_plan_expires_when_the_index_stops_covering() {
        let cache = PlanCache::default();
        let mut idx = IndexManager::default();
        idx.create_secondary_index("bench", "score");
        let mut doc = crate::document::hako_doc::HakoDoc::default();
        doc.insert("score", Value::Int(1));
        idx.index_document("bench", "d1", &doc);
        idx.index_document("bench", "d2", &doc);

        let mut q = Query::new("bench");
        q.order_by.push(OrderBy {
            field: "score".into(),
            ascending: true,
        });

        let p1 = cache.get_or_compute(&q, &idx, 2, 4, true, true);
        assert!(
            matches!(
                p1.scan,
                crate::query::plan::ScanType::SecondaryIndexRange { .. }
            ),
            "the index serves the ORDER BY while it covers the collection"
        );
        assert!(Arc::ptr_eq(
            &p1,
            &cache.get_or_compute(&q, &idx, 2, 4, true, true)
        ));

        // A third document without the field: the index no longer covers
        // the collection, so the cached plan must not be reused.
        let p2 = cache.get_or_compute(&q, &idx, 3, 4, true, true);
        assert!(
            !Arc::ptr_eq(&p1, &p2),
            "the cached plan must expire when the index stops covering"
        );
        assert!(
            matches!(p2.scan, crate::query::plan::ScanType::FullCollection),
            "the scan answers the collection's row set"
        );
    }
}
