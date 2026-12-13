use super::filter::{Filter, Operator};
use super::plan::{QueryPlan, ScanType};
use super::query::Query;
use crate::document::value::Value;
use crate::index::composite::definition::SortDirection;
use crate::index::composite::key_encoder::OrderKey;
use crate::index::composite::range_builder::build_cursor_range;
use crate::index::composite::range_builder::{
    build_prefix_key, build_prefix_open_end, build_value_key, key_with_upper_sentinel,
};
use crate::index::manager::IndexManager;
use std::ops::Bound; // Required for range definitions

pub struct QueryPlanner;

use crate::index::composite::definition::CompositeIndexDefinition;
use crate::index::index_key::IndexKey;

impl QueryPlanner {
    /// Filtered (partial) composite-index consistency gate (hakodb#71):
    /// a probe over a filtered index's tree answers ONLY docs matching
    /// the tree's predicate, so the planner may ride it only when the
    /// query implies that predicate â€” otherwise results would silently
    /// miss non-tree docs. Conservative: every And-group condition must
    /// be pinned by the query's AND conjunction with the exact same
    /// Eq/In-single value; Or-filters and range/other ops are unprovable
    /// (fail-closed â†’ full-scan lanes instead). Runs at plan build only
    /// (plan-cache TTL amortizes it); with â‰¤8 conditions it is a couple
    /// of nanoseconds â€” a memo map would cost more than the check.
    fn composite_def_usable(def: &CompositeIndexDefinition, query: &Query) -> bool {
        use crate::query::filter::FilterLogic;
        let Some(group) = &def.filter else { return true };
        if group.logic != FilterLogic::And {
            return false;
        }
        group.filters.iter().all(|cond| {
            query.filters.iter().any(|f| f.field == cond.field && match (&f.op, &cond.op) {
                (Operator::Eq, Operator::Eq) => f.value == cond.value,
                (Operator::In, Operator::Eq) => matches!(
                    &f.value,
                    Value::Array(a) if a.len() == 1 && a[0] == cond.value
                ),
                _ => false,
            })
        })
    }

    /// #477: the composite tree holds only the documents that carry EVERY
    /// indexed field, so its walk answers the collection's row set only
    /// while the documents it drops are excluded by the query itself:
    ///
    ///   - the tree covers every document (nothing is dropped), or
    ///   - every composite field has an AND filter - a document that lacks
    ///     one fails that filter (the scan is fail-closed for every
    ///     operator), or
    ///   - the dropped documents are exactly the documents the query
    ///     rejects (#505), or
    ///   - the cursor window rides the index (the scan path has no cursor
    ///     of its own).
    ///
    /// Otherwise the walk is only a CANDIDATE source: the plan must not
    /// hand its row set to the executor as the answer's row set.
    fn composite_serves_row_set(
        def: &CompositeIndexDefinition,
        doc_count: usize,
        collection_rows: usize,
        query: &Query,
        indexes: &IndexManager,
    ) -> bool {
        // shortcut: the cursor window rides the index even when the tree does
        // not cover the collection - the scan path has no cursor of its own,
        // so the index must serve it. The documents without every indexed
        // field are then outside the window (they sort first). Upgrade when
        // the scan path learns the cursor bounds.
        if doc_count == collection_rows || Self::has_cursor_bounds(query) {
            return true;
        }
        // #505: the documents the tree drops are the ones that lack one of
        // its fields. When the query filters such a field, they are the
        // documents the query rejects - the tree may serve the row set.
        if Self::dropped_docs_are_rejected(
            &query.collection,
            &query.filters,
            def,
            doc_count,
            indexes,
        ) {
            return true;
        }
        def.fields
            .iter()
            .all(|f| query.filters.iter().any(|qf| qf.field == f.field))
    }

    /// #505: the composite tree holds only the documents that carry EVERY
    /// indexed field, so it drops the documents that lack one. A query that
    /// filters such a field F rejects every document that lacks F (the scan
    /// is fail-closed for every operator), so the walk is exact when the
    /// documents the tree drops are exactly the documents that lack F.
    ///
    /// The tree is a SUBSET of the secondary index on F: the tree holds the
    /// documents that carry F AND every other indexed field, the secondary
    /// holds the documents that carry F. Equal counts therefore mean equal
    /// sets - every document that carries F carries every indexed field too
    /// - so the tree drops only the documents the query rejects.
    ///
    /// A unique composite is excluded: it also drops a document whose tuple
    /// duplicates another one's, and that document may carry F.
    pub(crate) fn dropped_docs_are_rejected(
        collection: &str,
        filters: &[Filter],
        def: &CompositeIndexDefinition,
        doc_count: usize,
        indexes: &IndexManager,
    ) -> bool {
        if def.unique {
            return false;
        }
        let Some(sec_map) = indexes.secondary.get(collection) else {
            return false;
        };
        def.fields.iter().any(|f| {
            filters.iter().any(|qf| qf.field == f.field)
                && sec_map
                    .get(&f.field)
                    .is_some_and(|sec| sec.doc_count() == doc_count)
        })
    }

    /// The plan for the NOT-READY window (a pending index op, or a
    /// backfill): index-INDEPENDENT - the planner falls back to a storage
    /// walk (hakodb#71 BUG-2).
    ///
    /// #511: `indexes` is optional on purpose. The not-ready plan reads the
    /// IndexManager only for the vector lane (the vector definitions); every
    /// other not-ready plan is a storage walk. A query that does not use the
    /// vector lane can therefore be planned - and executed - WITHOUT the
    /// global IndexManager lock, so a pending index op (the worker holds
    /// that lock while it applies the op) cannot block it.
    pub fn plan_not_ready(
        query: &Query,
        indexes: Option<&IndexManager>,
        vector_ready: bool,
    ) -> QueryPlan {
        // Vector lanes survive pending writer ops: the executor
        // live-filters handles (delete invisibility), so tree lag
        // only lowers recall â€” never serves ghost rows. FullCollection
        // cannot score Near at all and would serve empty results
        // (vector_hnsw delete_stays_invisible). Still gated on
        // backfill (partial initial build = genuinely bad ANN).
        if vector_ready {
            if let Some(plan) = indexes.and_then(|m| Self::try_plan_vector(query, m)) {
                return plan;
            }
        }
        // The `id`-order SortedKeys slice is index-INDEPENDENT (natural
        // storage key order), so keep it alive even in the not-ready
        // window â€” otherwise cursor pagination falls back to
        // FullCollection, which ignores cursor bounds (repeated rows,
        // oplog_fuzz page-walk). Everything index-backed stays behind
        // the gate (hakodb#71 BUG-2).
        if let Some(scan) = Self::id_order_sortedkeys(query) {
            // #577: the slice is index-independent, but a filter the index
            // does not answer is still residual - the matcher decides it.
            let filters_satisfied = query.filters.is_empty() && query.or_groups.is_empty();
            return Self::make_plan(query, scan, query.limit, true, filters_satisfied);
        }
        Self::make_plan(query, ScanType::FullCollection, None, false, false)
    }

    pub fn plan(
        query: &Query,        indexes: &IndexManager,
        collection_rows: usize,
        worker_count: usize,
        index_ready: bool,
        vector_ready: bool,
    ) -> QueryPlan {
        if !index_ready {
            return Self::plan_not_ready(query, Some(indexes), vector_ready);
        }

        let work_per_thread = collection_rows / worker_count.max(1);
        let use_index_heuristic = work_per_thread > 50;

        // 1. PRIORITY 1: Full-Text Search
        // SAFEGUARD: Skip FTS for 'id' and '_time' as they are never tokenized as text.
        for filter in &query.filters {
            if matches!(filter.op, Operator::Match | Operator::MatchPrefix) && filter.field != "_time" {
                if let Value::String(q_text) = &filter.value {
                    if indexes.fts.get(&query.collection).is_some_and(|m| m.contains_key(&filter.field)) {
                        // #564: the candidate budget may only be pushed into
                        // the scan when EVERY candidate is a match - that is,
                        // when the full-text predicate is the query's ONLY
                        // predicate (no other filter, no OR group, no
                        // elemMatch, no NOT group). Otherwise the residual
                        // predicate decides the matches and the scan must
                        // yield the whole posting list.
                        let only_predicate = query.filters.len() == 1
                            && query.or_groups.is_empty()
                            && query.elem_match.is_empty()
                            && query.not_groups.is_empty();
                        let safe_limit = if only_predicate {
                            query.limit.map(|l| l + query.offset.unwrap_or(0))
                        } else { None };
                        return Self::make_plan(
                            query,
                            ScanType::InvertedIndex {
                                field: filter.field.clone(),
                                query: q_text.clone(),
                                prefix: filter.op == Operator::MatchPrefix,
                            },
                            safe_limit,
                            false,
                            false,
                        );
                    }
                }
            }
        }

        // 1b. PRIORITY 1b: Vector KNN (exact, P0).
        // Gate: exactly one Near filter, no OR groups, Binary LE-f32
        // value, registered def with matching dim. Anything else falls
        // through â€” Near is fail-closed in compare_values, so unsupported
        // shapes return empty, never unranked rows.
        if let Some(plan) = Self::try_plan_vector(query, indexes) {
            return plan;
        }

        // 1c. PRIORITY 1c: Graph traversal (issue #53, Phase A).
        // Gate: exactly one Traverse filter, no OR groups, anchor
        // collection in the field, Map value (id/dir/edge?/depth), sane
        // depth, tracked start when incoming. Anything else falls through
        // â€” Traverse is fail-closed in compare_values, so unsupported
        // shapes return empty, never unranked rows. Combined Near+Traverse
        // is unsupported (first marker wins, the other fail-closes).
        let trav_count = query.filters.iter().filter(|f| matches!(f.op, Operator::Traverse)).count();
        if trav_count == 1 && query.or_groups.is_empty() {
            if let Some(tf) = query.filters.iter().find(|f| matches!(f.op, Operator::Traverse)) {
                if !tf.field.is_empty() {
                    if let Value::Map(pairs) = &tf.value {
                        let str_of = |k: &str| {
                            pairs.iter().find(|(kk, _)| kk.as_ref() == k).and_then(|(_, v)| {
                                if let Value::String(s) = v { Some(s.clone()) } else { None }
                            })
                        };
                        let int_of = |k: &str| {
                            pairs.iter().find(|(kk, _)| kk.as_ref() == k).and_then(|(_, v)| {
                                if let Value::Int(i) = v { Some(*i) } else { None }
                            })
                        };
                        if let (Some(start_id), Some(depth)) = (str_of("id"), int_of("depth")) {
                            let dir = int_of("dir").unwrap_or(0);
                            let edge = str_of("edge");
                            if depth >= 1 && depth <= crate::index::traverse::MAX_TRAVERSE_DEPTH as i64 {
                                if let Ok(direction) = crate::index::traverse::TraverseDir::from_u32(dir as u32) {
                                    // Phase B keys (optional, backward compatible).
                                    let via = str_of("via");
                                    let weight = str_of("weight");
                                    let incoming_ok = !direction.uses_incoming()
                                        || indexes.traverse.is_tracked(&tf.field)
                                        || via.as_deref().is_some_and(|e| {
                                            indexes.secondary.get(e).is_some_and(|m| {
                                                m.contains_key("_from") && m.contains_key("_to")
                                            })
                                        });
                                    if incoming_ok {
                                        let extra: Vec<Filter> = query
                                            .filters
                                            .iter()
                                            .filter(|f| !matches!(f.op, Operator::Traverse))
                                            .cloned()
                                            .collect();
                                        let limit = query.limit.unwrap_or(100);
                                        let spec = crate::index::traverse::TraverseSpec {
                                            direction,
                                            edge_field: edge,
                                            max_depth: depth as usize,
                                            limit,
                                            via_edge: via,
                                            weight_field: weight,
                                            node_match: None,
                                            edge_type: None,
                                            edge_match: None,
                                            include_path: false,
                                            include_via: false,
                                        };
                                        let mut plan = Self::make_plan(
                                            query,
                                            ScanType::Traverse {
                                                start_col: tf.field.clone(),
                                                start_id,
                                                spec: Box::new(spec),
                                                extra,
                                            },
                                            query.limit.map(|l| l + query.offset.unwrap_or(0)),
                                            false,
                                            true,
                                        );
                                        plan.filters.retain(|f| !matches!(f.op, Operator::Traverse));
                                        return plan;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // #526/#542/#548: fail closed at plan level for the ambiguous
        // numeric class. `numeric_alternatives` probes only canonical
        // spellings, so an exact-key index claim (secondary union,
        // composite prefix) can hide a row stored under a
        // non-canonical spelling ("0005" for `Eq Int(5)`) or a Bool
        // the bridge accepts (`Eq Int(1)`, `Eq String("true")`); and a
        // RANGE claim over an Int/Float bound disagrees with the
        // bridged compare on Bool/numeric-String rows in both
        // directions (#548) — same flags, same sweep.
        // The per-field flags on the secondary index prove exhaustiveness
        // in O(1); when they cannot, the whole query takes the verified
        // sweep this fallback builds — ORDER BY and cursor semantics come
        // from `make_plan`, intact (no executor rewrite ever drops them).
        // ponytail: also sweeps residual-filter shapes an order-range scan
        // would have verified correctly — ceiling is index speed lost on
        // (distrusted numeric filter + indexed ORDER BY); upgrade path is
        // gating only the claiming paths. The same-type common shape
        // (flags clean) keeps the index untouched.
        if Self::ambiguous_distrusted(indexes, &query.collection, &query.filters, &query.or_groups)
            || Self::blob_order_distrusted(indexes, &query.collection, &query.order_by)
        {
            return Self::make_plan(query, ScanType::FullCollection, None, false, false);
        }

        // 2. PRIORITY 2: Composite Index (Now correctly handles id/_time via updated IndexManager)
        //
        // ponytail: unordered single-Eq lookups are cheaper via the simple
        // secondary index (exact-key BTreeMap get + early break at the scan
        // limit) than a composite prefix walk (prefix-range build + FULL
        // materialization of every matching tuple key before truncation).
        // So yield to P6 whenever it would accept this filter. The conditions
        // below mirror P6's acceptance exactly â€” Eq op, secondary present,
        // no numeric-string ambiguity, size heuristic on â€” so we can never
        // fall through to a full scan by yielding.
        // Multi-filter and ordered queries keep the composite: conjunction
        // narrowing and pre-sorted output are worth more than the cheaper
        // point lookup there.
        let yield_to_secondary = query.order_by.is_empty()
            && query.or_groups.is_empty()
            && query.filters.len() == 1
            && use_index_heuristic
            && matches!(query.filters[0].op, Operator::Eq)
            && indexes.secondary.get(&query.collection)
                .is_some_and(|m| m.contains_key(&query.filters[0].field))
            && !matches!(&query.filters[0].value, Value::String(s) if s.parse::<i64>().is_ok());
        if !yield_to_secondary {
        if let Some((eq_scan, satisfied, filters_done)) =
            Self::try_plan_composite_eq(query, indexes, collection_rows)
        {
            // ponytail: include offset like every P3/P6 path does â€” bare
            // `limit` under-collected when offset > 0 (scan grabs `limit`,
            // executor then skips `offset`).
            let safe_limit = if satisfied {
                query.limit.map(|l| l + query.offset.unwrap_or(0))
            } else { None };
            return Self::make_plan(
                query, 
                eq_scan, 
                safe_limit, 
                satisfied, 
                filters_done
            );
        }
        }

        // #250 follow-up: composite prefix equality + order/range. When a
        // composite index starts with an equality-filtered field and the next
        // field is the ORDER BY field, it satisfies both filter and order and
        // must win over P3's "order index only" choice. This is the exact
        // shape of `tenant = ? AND score >= ? ORDER BY score`.
        if use_index_heuristic && query.or_groups.is_empty() {
            if let Some((range_scan, order_ok)) =
                Self::try_composite_prefix_order(query, indexes, collection_rows)
            {
                let filters_done = Self::composite_scan_filters_satisfied(query, &range_scan, indexes);
                // #554: the candidate budget may only be pushed into the scan
                // when EVERY candidate is a match. A residual predicate (a
                // filter the composite does not carry) rejects some of the
                // candidates, so the budget would cut the page over the
                // CANDIDATES and the residual lane would answer a short page.
                let safe_limit = if order_ok && filters_done {
                    query.limit.map(|l| l + query.offset.unwrap_or(0))
                } else { None };
                return Self::make_plan(query, range_scan, safe_limit, order_ok, filters_done);
            }
        }

        // 3. PRIORITY 3: Range / Cursor / Pure Pagination Detection
        if let Some(first_order) = query.order_by.first() {
            // #250 follow-up: cost-based choice — when a single equality
            // filter has a secondary index and ORDER BY is on another field,
            // ride the (small) filter posting and let the executor TopN-sort
            // the final page. This beats scanning the whole ORDER BY index
            // and verifying the filter afterwards.
            //
            // #577: this arm runs BEFORE the `id`-order short-circuit below:
            // an indexed filter rides its (small) posting list, while a
            // residual filter (no index serves it) has nothing to ride.
            if query.limit.is_some()
                && query.or_groups.is_empty() && query.elem_match.is_empty()
                && query.not_groups.is_empty()
                && query.filters.len() == 1
                && query.start_at.is_none() && query.start_after.is_none()
                && query.end_at.is_none() && query.end_before.is_none()
            {
                let f = &query.filters[0];
                if f.op == Operator::Eq && f.field != first_order.field && f.field != "id" {
                    // #526: bare Int/Float join numeric Strings here — the
                    // shortcut probes ONE exact key, so a stored Float(5.0)
                    // would hide from an Int(5) filter (and vice versa)
                    // even when the field flags are clean. The union path
                    // (P6) handles the trusted ambiguous class instead.
                    let ambiguous = matches!(&f.value, Value::Int(_) | Value::Float(_))
                        || matches!(&f.value, Value::String(s) if s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok());
                    if !ambiguous {
                        if let Some(sec_map) = indexes.secondary.get(&query.collection) {
                            if let Some(sec) = sec_map.get(&f.field) {
                                let val_key = IndexKey::from(
                                    crate::index::index_key::encode_scalar(&f.value));
                                let posting = sec.get_map().get(&val_key).map(|s| s.len()).unwrap_or(0);
                                if posting > 0 {
                                    return Self::make_plan(
                                        query,
                                        ScanType::SecondaryIndex { field: f.field.clone(), value: val_key },
                                        None, // no scan truncation: executor TOPN needs the full page
                                        false, // order satisfied by TopN sort, not the scan
                                        true,  // Eq filter pinned by the index key
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // PONYTAIL: special-case the `id` field. When the user orders by
            // `id`, the storage sorted_keys vec is already sorted by id. We
            // can slice it directly (O(log N + limit)) instead of walking
            // any index â€” including for cursor queries (`start_at`/
            // `start_after` resolve to a binary search + slice in the
            // executor). hk_engine_create_index("id") registers `id` as a
            // composite index with one field, so this short-circuit has to
            // live BEFORE the composite-index loop below or it never fires.
            // Only shapes we can't express here (end bounds) fall through to
            // the composite path below.
            //
            // #577: a filter the index cannot answer (a residual filter) no
            // longer sends the query to the FullCollection sweep + a
            // post-sort: the `id`-ordered slice IS the scan, the plan stays
            // residual, and the residual lane serves it - the offset cuts
            // over the MATCHES (#553) and the rejected prefix costs a scan,
            // not a decode. The arm sits AFTER the cost-based choice above
            // and only fires for a RESIDUAL filter: an index-served filter
            // rides its (small) posting (P6), never the whole collection.
            if first_order.field == "id"
                && query.end_at.is_none() && query.end_before.is_none()
                && query.or_groups.is_empty()
                && query.order_by.len() == 1
                && Self::filters_are_residual(query, indexes)
            {
                if let Some(scan) = Self::id_order_sortedkeys(query) {
                    // A filter the index does not answer makes the plan
                    // residual: the scan yields candidates, the matcher
                    // decides the matches.
                    let filters_satisfied = query.filters.is_empty();
                    let mut plan = Self::make_plan(
                        query,
                        scan,
                        query.limit,
                        true,
                        filters_satisfied,
                    );
                    // #482: the walk carries the bounds - the window must
                    // not be applied twice.
                    plan.cursor_window = None;
                    return plan;
                }
                // Unsupported anchor shape: fall through to the composite
                // loop below (end bounds / exotic values).
            }

            // Check Composite Indices for both Cursors AND pure OrderBy Pagination
            for idx in indexes.indexes_for_collection(&query.collection) {
                if !Self::composite_def_usable(&idx.definition, query) {
                    continue;
                }
                if !idx.definition.fields.is_empty() && idx.definition.fields[0].field == first_order.field {
                    let mut matches_all = true;
                    let mut reverse_scan = false;
                    for (i, q_order) in query.order_by.iter().enumerate() {
                        if let Some(idx_f) = idx.definition.fields.get(i) {
                            if idx_f.field != q_order.field { matches_all = false; break; }
                            if i == 0 && (idx_f.direction == SortDirection::Asc) != q_order.ascending {
                                reverse_scan = true;
                            }
                            if (idx_f.direction == SortDirection::Asc) != (q_order.ascending != reverse_scan) {
                                matches_all = false; break;
                            }
                        } else { matches_all = false; break; }
                    }

                    // The cursor shape (hakodb#388): a range predicate on the
                    // composite's LEADING field (`WHERE key > ? ORDER BY key`).
                    // The composite walk answers it from the tree — the same
                    // encoded-key domain the secondary index range uses — so
                    // the row set is unchanged, and a projection the composite
                    // covers can then be answered from the index bytes.
                    //
                    // ponytail: a composite holds only the documents that
                    // carry EVERY indexed field, so its row set is the
                    // collection's, not the secondary index's. The count
                    // guard keeps the two equal: the tree holds one entry
                    // per document exactly when no document misses a field.
                    //
                    // One ORDER BY field only: this path builds the bounds
                    // for the composite's LEADING field alone (the P4 path
                    // builds the tuple bounds for an eq prefix + a range
                    // field). The composite's tree order IS the value order
                    // (#473), so the walk answers in the ORDER BY's order.
                    let leading_range = if matches_all
                        && query.order_by.len() == 1
                        && !query.filters.is_empty()
                        && query.or_groups.is_empty()
                        && query.elem_match.is_empty()
                        && query.not_groups.is_empty()
                        && query.start_at.is_none()
                        && query.start_after.is_none()
                        && query.end_at.is_none()
                        && query.end_before.is_none()
                        && idx.definition.fields[0].direction == SortDirection::Asc
                        && idx.doc_count() == collection_rows
                    {
                        Self::composite_leading_range(&idx.definition, query)
                    } else {
                        None
                    };

                    // With filters, an unbounded order-index walk would verify
                    // every row. Let P4 build a bounded composite range first;
                    // this block keeps the pure/cursor pagination case.
                    //
                    // #477: the walk's row set is the answer's row set only
                    // while the documents the tree drops (the ones without
                    // every indexed field) are excluded by the query itself.
                    if matches_all
                        && (query.filters.is_empty() || leading_range.is_some())
                        && Self::composite_serves_row_set(
                            &idx.definition,
                            idx.doc_count(),
                            collection_rows,
                            query,
                            indexes,
                        )
                    {
                        let (ranges, filters_empty) = match leading_range {
                            Some(r) => {
                                // The range bounds pin the predicate exactly.
                                (r, true)
                            }
                            None => {
                                // #480: the cursor tuple is a POINT in the
                                // order; the documents that share it (the
                                // tie group) follow the tuple's key, so a
                                // bound without the sentinel keeps them.
                                // The sentinel (`tuple + 0xFF`) lands
                                // strictly between the tie group and the
                                // next tuple: an exclusive bound skips the
                                // group, an inclusive one keeps it - the
                                // rule the secondary index path follows.
                                //
                                // #550: the cursor's bounds are DIRECTIONAL:
                                // the anchor names the page's FIRST row in
                                // the ORDER BY's direction. When the tree's
                                // order is the query's order the cursor's
                                // lower bound is the range's lower bound;
                                // when the tree runs the other way (the
                                // leading field's direction differs -
                                // `reverse_scan`) they swap - and the
                                // sentinel moves with the side.
                                let (start, end) = if reverse_scan {
                                    (
                                        Self::cursor_bound(&idx.definition, &query.end_at, &query.end_before, true),
                                        Self::cursor_bound(&idx.definition, &query.start_at, &query.start_after, false),
                                    )
                                } else {
                                    (
                                        Self::cursor_bound(&idx.definition, &query.start_at, &query.start_after, true),
                                        Self::cursor_bound(&idx.definition, &query.end_at, &query.end_before, false),
                                    )
                                };
                                (
                                    vec![(start, end)],
                                    query.filters.is_empty() && query.or_groups.is_empty(),
                                )
                            }
                        };

                        let safe_limit = if filters_empty {
                            query.limit.map(|l| l + query.offset.unwrap_or(0))
                        } else { None };

                        let mut plan = Self::make_plan(
                            query, 
                            ScanType::CompositeIndexRange { index_id: idx.definition.id, ranges, reverse: reverse_scan }, 
                            safe_limit, 
                            true, // order_satisfied
                            filters_empty
                        );
                        // #482: the walk carries the bounds - the window
                        // must not be applied twice.
                        plan.cursor_window = None;
                        return plan;
                    }
                }
            }

            // Secondary Index Range Fallback
            if let Some(sec_map) = indexes.secondary.get(&query.collection) {
                if let Some(index) = sec_map.get(&first_order.field) {
                    // #476: the secondary index holds only the documents
                    // that CARRY the field. The scan keeps the documents
                    // without it (they sort FIRST - `None` is below
                    // `Some`), so an unbounded walk answers a DIFFERENT
                    // row set: it silently drops them.
                    //
                    // The walk may serve as the row set only when
                    //   - the index covers every document (the postings
                    //     hold one entry per document exactly when no
                    //     document misses the field), or
                    //   - the query itself rejects the documents without
                    //     the field: a filter on the field (the scan
                    //     requires the field to be present - fail-closed
                    //     for every operator), or
                    //   - the cursor bounds exclude them (the cursor
                    //     window rides the index; the scan path has no
                    //     cursor of its own).
                    //
                    // Otherwise the scan answers the same rows, so the
                    // plan falls through to it.
                    let covers_all = index.doc_count() == collection_rows;
                    let rejects_missing = query
                        .filters
                        .iter()
                        .any(|f| f.field == first_order.field);
                    // #560: the index's key order keeps the Int keys and
                    // the Float keys in separate tag groups, while the
                    // ORDER BY sorts the two numeric types together,
                    // numerically. On a field that holds both, the walk
                    // serves the tag order (not the query's order) and
                    // its range bounds are tag-scoped too - the route
                    // must not serve such a field at all.
                    if (covers_all || rejects_missing || Self::has_cursor_bounds(query))
                        && !index.has_mixed_numeric_keys()
                    {
                    // #250 follow-up: derive index bounds from filter
                    // ranges on the order field (e.g. `score BETWEEN a AND b
                    // ORDER BY score`).
                    //
                    // #550: the cursor's bounds do not REPLACE the filter's
                    // bounds - they INTERSECT them. The page is the rows the
                    // filter accepts, at/after the anchor; replacing the
                    // filter's bound dropped the filter (the range path
                    // then marks it "satisfied by the index", so nothing
                    // re-checked it) and answered rows the query rejects.
                    //
                    // The cursor's bounds are also DIRECTIONAL: the anchor
                    // names the page's FIRST row in the ORDER BY's
                    // direction, so in a descending scan the cursor's lower
                    // bound is the range's UPPER bound (the index's tree is
                    // in the value order; the descending query walks it
                    // backwards).
                    let (filter_start, filter_end) = Self::secondary_filter_bounds(query, &first_order.field);
                    let cursor_lower = match (&query.start_at, &query.start_after) {
                        (Some(v), _) if !v.is_empty() => Bound::Included(IndexKey::from(crate::index::index_key::encode_scalar(&v[0]))),
                        (_, Some(v)) if !v.is_empty() => Bound::Excluded(IndexKey::from(crate::index::index_key::encode_scalar(&v[0]))),
                        _ => Bound::Unbounded,
                    };
                    let cursor_upper = match (&query.end_at, &query.end_before) {
                        (Some(v), _) if !v.is_empty() => Bound::Included(IndexKey::from(crate::index::index_key::encode_scalar(&v[0]))),
                        (_, Some(v)) if !v.is_empty() => Bound::Excluded(IndexKey::from(crate::index::index_key::encode_scalar(&v[0]))),
                        _ => Bound::Unbounded,
                    };
                    let (cursor_start, cursor_end) = if first_order.ascending {
                        (cursor_lower, cursor_upper)
                    } else {
                        (cursor_upper, cursor_lower)
                    };
                    let start = Self::tighter_lower(filter_start, cursor_start);
                    let end = Self::tighter_upper(filter_end, cursor_end);

                    let order_satisfied = query.order_by.len() == 1;
                    let mut filters_empty = query.filters.is_empty() && query.or_groups.is_empty();
                    // A single range filter fully expressed as index bounds
                    // is satisfied by the scan (same encoded-key domain).
                    if !filters_empty && order_satisfied && query.or_groups.is_empty()
                        && query.elem_match.is_empty()
                        && query.not_groups.is_empty()
                        && query.filters.iter().all(|f| f.field == first_order.field
                            && matches!(f.op, Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte))
                    {
                        filters_empty = true;
                    }
                    let safe_limit = if order_satisfied && filters_empty {
                        query.limit.map(|l| l + query.offset.unwrap_or(0))
                    } else { None };

                    let mut plan = Self::make_plan(
                        query,
                        ScanType::SecondaryIndexRange { field: first_order.field.clone(), start, end, reverse: !first_order.ascending },
                        safe_limit,
                        order_satisfied,
                        filters_empty
                    );
                    // #482: the walk carries the bounds - the window must
                    // not be applied twice.
                    plan.cursor_window = None;
                    return plan;
                    }
                }
            }
        }

        // 4. PRIORITY 4: Composite Range (e.g. WHERE price > 100)
        // ponytail: also gated on !yield_to_secondary â€” P4 accepts all-Eq
        // filters too, and would otherwise recapture the queries we just
        // yielded with a WORSE plan (full prefix materialization, no limit
        // pushdown, per-doc filter re-verify). P6 takes them instead.
        if use_index_heuristic && !yield_to_secondary {
            if let Some(range_scan) =
                Self::try_plan_composite_range(query, indexes, collection_rows, None)
            {
                let filters_done =
                    Self::composite_scan_filters_satisfied(query, &range_scan, indexes);
                return Self::make_plan(
                    query,
                    range_scan,
                    None,
                    false,
                    filters_done
                );
            }
        }

        // 5. PRIORITY 5: Union/OR/IN Logic
        if !query.or_groups.is_empty() || query.filters.iter().any(|f| matches!(f.op, Operator::In)) {
            if let Some(union_scan) = Self::try_plan_union(query, indexes, collection_rows) {
                return Self::make_plan(
                    query,
                    union_scan,
                    None,
                    false,
                    false
                );
            }
        }

        // 6. PRIORITY 6: Simple Secondary Index (Equality)
        // ponytail: probe posting sizes, ride the smallest. The old code
        // took the FIRST Eq filter's posting, so filter ORDER decided cost
        // (30x measured hot-first vs rare-first on 20k rows, 634ms vs
        // 21ms). One BTree get per candidate is O(log n); ties keep the
        // first filter (same plan as before). Single-Eq is unchanged.
        // No sweep fallback: measured index wins even at 90% selectivity
        // unbounded (454ms vs 802ms) â€” the premise in #22 was wrong.
        if use_index_heuristic {
            // (posting_len, filter_idx, encoded value) â€” index, not &Filter,
            // so the build below stays a plain move.
            let mut best: Option<(usize, usize, IndexKey)> = None;
            for (fi, filter) in query.filters.iter().enumerate() {
                if matches!(filter.op, Operator::Eq) {
                    if let Some(sec_map) = indexes.secondary.get(&query.collection) {
                        if let Some(sec) = sec_map.get(&filter.field) {
                            // Ambiguous-class values (numeric strings AND
                            // bare Int/Float: the stored side may encode
                            // the number differently) take the alternatives
                            // union instead of one exact bucket â€” the DHP
                            // `passw` hole was a single-key trust here.
                            // Union scans verify downstream; the single-key
                            // path below keeps its trust (same-type keys
                            // are exact by tag).
                            let ambiguous = match &filter.value {
                                Value::String(s) => {
                                    s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok()
                                }
                                Value::Int(_) | Value::Float(_) => true,
                                _ => false,
                            };
                            if ambiguous {
                                if let Some(scan) = Self::get_single_filter_scan(
                                    &query.collection,
                                    &filter.field,
                                    &filter.value,
                                    indexes,
                                    query,
                                    collection_rows,
                                ) {
                                    // Union (or composite-first single):
                                    // verify downstream, no limit pushdown
                                    // (verification may drop rows).
                                    return Self::make_plan(
                                        query, scan, None, false, false,
                                    );
                                }
                                continue;
                            }
                            let val_key = IndexKey::from(
                                crate::index::index_key::encode_scalar(&filter.value));
                            let len = sec.get_map().get(&val_key).map(|s| s.len()).unwrap_or(0);
                            if best.as_ref().is_none_or(|(l, _, _)| len < *l) {
                                best = Some((len, fi, val_key));
                            }
                        }
                    }
                }
            }
            if let Some((_, fi, val_key)) = best {
                let filter = &query.filters[fi];
                                // CRITICAL FIX: Mark filters satisfied if this is the ONLY filter
                                let filters_satisfied = query.filters.len() == 1 && query.or_groups.is_empty();
                                // ponytail: no limit pushdown under ORDER BY â€” the
                                // point scan is NOT in sort order, so truncating
                                // before the executor sort returns the wrong
                                // TOP-N (same trap as the FullCollection
                                // fallback below). Unordered keeps the pushdown.
                                let safe_limit = if filters_satisfied && query.order_by.is_empty() { 
                                    query.limit.map(|l| l + query.offset.unwrap_or(0)) 
                                } else { None };

                                return Self::make_plan(
                                    query, 
                                    ScanType::SecondaryIndex { field: filter.field.clone(), value: val_key },
                                    safe_limit, 
                                    false, 
                                    filters_satisfied
                                );
            }
        }

        // 7. DEFAULT FALLBACK: Full Collection Scan
        // This is the "Safety Net". If no index was found for 'id:eq',
        // it lands here and the Worker checks the storage keys manually.
        // ponytail: push limit+offset into the scan ONLY when no filters
        // need matching AND no ORDER BY is requested â€” unordered scans can
        // satisfy TOP-N from ANY rows, but pre-truncating before filter
        // matching returns wrong (usually empty) results, and pre-truncating
        // before the executor's in-memory sort returns the wrong TOP-N.
        // Unfiltered+unordered keeps the pushdown; everything else scans
        // fully and truncates downstream (inherent to unindexed match/sort).
        let no_filters = query.filters.is_empty() && query.or_groups.is_empty();
        let fc_limit = if no_filters && query.order_by.is_empty() {
            query.limit.map(|l| l + query.offset.unwrap_or(0))
        } else {
            None
        };
        Self::make_plan(query, ScanType::FullCollection, fc_limit, false, no_filters)
    }

    /// True when the query carries an explicit cursor window. The bounds
    /// ride into the index scans (the range walks); the scan path applies
    /// them itself (see `cursor_window`).
    fn has_cursor_bounds(query: &Query) -> bool {
        [&query.start_at, &query.start_after, &query.end_at, &query.end_before]
            .iter()
            .any(|b| matches!(b, Some(v) if !v.is_empty()))
    }

    /// #482: the cursor window the scan must apply itself. The window
    /// lives in the ORDER BY key space: without an ORDER BY there is
    /// nothing to compare (the cursor stays ignored, as before).
    ///
    /// The paths that bake the bounds into their walk clear it again - the
    /// window must not be applied twice.
    ///
    /// `pub(crate)`: the grouped aggregation (#487) does not walk the
    /// planned scan, so it re-derives the window from the query.
    pub(crate) fn cursor_window(query: &Query) -> Option<crate::query::cursor::CursorWindow> {
        use crate::query::cursor::CursorWindow;
        if query.order_by.is_empty() {
            return None;
        }
        let start_at = query.start_at.clone().filter(|v| !v.is_empty());
        let start_after = query.start_after.clone().filter(|v| !v.is_empty());
        let end_at = query.end_at.clone().filter(|v| !v.is_empty());
        let end_before = query.end_before.clone().filter(|v| !v.is_empty());
        if start_at.is_none() && start_after.is_none() && end_at.is_none() && end_before.is_none() {
            return None;
        }
        Some(CursorWindow { start_at, start_after, end_at, end_before })
    }

    /// Helper to build the plan object.
    /// Now takes 'order_satisfied' as an argument.
    fn make_plan(
        query: &Query,
        scan: ScanType,
        scan_limit: Option<usize>,
        order_satisfied: bool,
        filters_satisfied: bool,
    ) -> QueryPlan {
        // If there's no specific sort requested, then the index's natural order is acceptable
        let actual_order_satisfied = query.order_by.is_empty() || order_satisfied;
        // Cursor bounds ride into bounded index scans (SortedKeys, ranges);
        // anything else leaves them to post-filtering (see has_cursor_bounds).
        let has_cursor_bounds = Self::has_cursor_bounds(query);

        // hakodb#71 F3: elemMatch clauses are matcher passes — every
        // candidate row must be decoded and element-checked, so no scan
        // lane may claim it covered the filters when clauses exist.
        // Issue #503: the negated groups are matcher passes for the same
        // reason - no index can answer a NOT, so the plan stays residual.
        let filters_satisfied =
            filters_satisfied && query.elem_match.is_empty() && query.not_groups.is_empty();
        // Issue #503: a NOT group is a matcher pass - the scan must not
        // truncate before the matcher runs, or the limit would cut the rows
        // the NOT would have kept (the scan yields candidates, not matches).
        // Issue #508: an elemMatch clause is a matcher pass for the same
        // reason - the element check runs on the candidates the scan yields.
        // Issue #582: an OR group is a matcher pass too - no index can answer
        // an OR, so the plan stays residual and the scan yields CANDIDATES.
        // A candidate budget pushed into such a scan cuts the page over the
        // candidates, and the OR group then rejects some of them: the page
        // comes up short (the composite-EQ route pushed one, so the page held
        // 1 row instead of 10).
        //
        // #578: the same rule for EVERY residual-capable scan, in one place:
        // a candidate budget may only ride a scan whose every candidate is a
        // match. A residual matcher (the index did not answer the filters)
        // makes the scan yield candidates, so the budget would cut the page
        // over the CANDIDATES (the short-page bug #554 fixed on the
        // composite prefix-order route) and the fused lane would decline the
        // plan (the executor's veto). The per-route gates above already keep
        // the budget off those plans; this makes the rule structural.
        let matcher_pass = !query.or_groups.is_empty()
            || !query.not_groups.is_empty()
            || !query.elem_match.is_empty();
        let scan_limit = if !matcher_pass
            && (filters_satisfied || !crate::query::plan::residual_capable_scan(&scan))
        {
            scan_limit
        } else {
            None
        };

        QueryPlan {
            collection: query.collection.clone(),
            scan,
            filters: query.filters.clone(),
            or_groups: query.or_groups.clone(),
            not_groups: query.not_groups.clone(),
            elem_match: query.elem_match.clone(),
            order_by: query.order_by.clone(),
            limit: query.limit,
            scan_limit,
            offset: query.offset,
            projection: query.projection.clone(),
            order_by_satisfied: actual_order_satisfied,
            filters_satisfied_by_index: filters_satisfied,
            defer_blobs: query.defer_blobs,
            raw: query.raw,
            has_cursor_bounds,
            // #482: the scan path applies the window itself.
            cursor_window: Self::cursor_window(query),
            // #444: the engine attaches the pending index-op counter; the
            // planner itself knows nothing about the write queue.
            index_pending: None,
        }
    }

    /// Cursor anchor for `order by id`: the anchor value is a doc id, which
    /// is exactly what `sorted_keys` holds. Returns None for non-id-like
    /// values so the caller falls through to the composite-index path.
    fn anchor_id(v: &Value) -> Option<String> {
        match v {
            Value::String(s) => Some(s.clone()),
            Value::Int(i) => Some(i.to_string()),
            _ => None,
        }
    }

    /// Vector KNN planning: exactly one Near filter, no Or groups, Binary
    /// LE-f32 value, registered def with matching dim. The arm verifies
    /// everything itself (Near scoring + remaining Eq filters), so the
    /// returned plan strips Near: downstream re-verify (incl. projected
    /// path) sees only boolean filters.
    fn try_plan_vector(query: &Query, indexes: &IndexManager) -> Option<QueryPlan> {
        let near_count = query.filters.iter().filter(|f| matches!(f.op, Operator::Near)).count();
        if near_count != 1 || !query.or_groups.is_empty() {
            return None;
        }
        let nf = query.filters.iter().find(|f| matches!(f.op, Operator::Near))?;
        let Value::Binary(qb) = &nf.value else { return None };
        let def = indexes.vector.get(&query.collection).and_then(|m| m.get(&nf.field))?;
        if qb.len() % 4 != 0 || qb.len() / 4 != def.dim as usize {
            return None;
        }
        let extra: Vec<Filter> = query
            .filters
            .iter()
            .filter(|f| !matches!(f.op, Operator::Near))
            .cloned()
            .collect();
        let mut plan = Self::make_plan(
            query,
            ScanType::VectorKnn {
                field: nf.field.clone(),
                query: qb.clone(),
                metric: def.metric,
                extra,
            },
            query.limit.map(|l| l + query.offset.unwrap_or(0)),
            false,
            true,
        );
        plan.filters.retain(|f| !matches!(f.op, Operator::Near));
        Some(plan)
    }

    /// The index-free `id`-order paging shape (planner P3 short-circuit):
    /// order by `id` only, no Or groups/end bounds, anchor resolvable to a
    /// string. Returns the SortedKeys scan or None — callers must not treat
    /// None as an error, just continue planning.
    fn id_order_sortedkeys(query: &Query) -> Option<ScanType> {
        let first_order = query.order_by.first()?;
        if first_order.field != "id"
            || query.end_at.is_some()
            || query.end_before.is_some()
            || !query.or_groups.is_empty()
            || query.order_by.len() != 1
        {
            return None;
        }
        let (start_key, start_exclusive) = match (&query.start_at, &query.start_after) {
            (Some(v), _) if !v.is_empty() => (Some(Self::anchor_id(&v[0])?), false),
            (_, Some(v)) if !v.is_empty() => (Some(Self::anchor_id(&v[0])?), true),
            _ => (None, false),
        };
        Some(ScanType::SortedKeys { start_key, start_exclusive, reverse: !first_order.ascending })
    }

    /// True when **no index** can answer the query's filters (they are
    /// residual: the per-row matcher decides the rows).
    ///
    /// #577: the `id`-ordered slice is the scan only for such a filter - an
    /// index-served filter must ride its (small) posting, not the whole
    /// collection. The check is per field: an index on another field does
    /// not make this filter index-served.
    fn filters_are_residual(query: &Query, indexes: &IndexManager) -> bool {
        query.filters.iter().all(|f| {
            !indexes
                .secondary
                .get(&query.collection)
                .is_some_and(|m| m.contains_key(&f.field))
                && !indexes
                    .indexes_for_collection(&query.collection)
                    .any(|idx| idx.definition.fields.iter().any(|d| d.field == f.field))
        })
    }

    fn try_plan_union(
        query: &Query,
        indexes: &IndexManager,
        collection_rows: usize,
    ) -> Option<ScanType> {
        let mut scans = Vec::new();
        for filter in &query.filters {
            if matches!(filter.op, Operator::In) {
                if let Value::Array(vals) = &filter.value {
                    for v in vals {
                        // This ensures each item in the IN array checks for
                        // Composite Indexes first, then Secondary Indexes.
                        let scan = Self::get_single_filter_scan(
                            &query.collection,
                            &filter.field,
                            v,
                            indexes,
                            query,
                            collection_rows,
                        )?;
                        scans.push(scan);
                    }
                    return Some(ScanType::UnionIndex { scans });
                }
            }
        }
        if !query.or_groups.is_empty() {
            for group in &query.or_groups {
                if group.len() == 1 {
                    let f = &group[0];
                    // #516: only an EXACT-key operator may use an index
                    // lookup. `get_single_filter_scan` probes the postings
                    // of the filter's OWN value, so for any other operator
                    // (Contains, StartsWith, Match, MatchPrefix, Like,
                    // EndsWith, the ordering operators, ...) the candidate
                    // set would be the rows whose value EQUALS the pattern
                    // - a SUBSET of the rows the operator matches, and the
                    // residual matcher can never bring the missing rows
                    // back. Such a group forces the candidate scan (the
                    // planner's fallback), where the residual decides.
                    if f.op != Operator::Eq {
                        return None;
                    }
                    scans.push(Self::get_single_filter_scan(
                        &query.collection,
                        &f.field,
                        &f.value,
                        indexes,
                        query,
                        collection_rows,
                    )?);
                } else {
                    // Complex OR groups (multiple filters in one OR) still fallback to Full Scan
                    return None;
                }
            }
            return Some(ScanType::UnionIndex { scans });
        }

        None
    }

    /// #526: can an exact-key index claim (the alternatives union, a
    /// composite prefix) serve the row set for this candidate? The union
    /// probes every alternative exactly, so the only rows it can hide are
    /// cross-type spellings the closure does not enumerate: String
    /// spellings of the number that are not the canonical rendering
    /// (the canonical one IS probed), and — for `Int(0/1)` only,
    /// via the bool bridge in `compare_values` — Bools. A Float candidate
    /// can never match a Bool (the type-weight fallback decides); a
    /// numeric String candidate is lexical against stored Strings while
    /// its Int/Float alternatives are probed exactly. A bool-like String
    /// candidate ("true"/"false", #542) keeps stored Bool rows the scan
    /// accepts but no exact key probes — gated on `has_bool_key`.
    /// #590: no secondary map means no flags to trust - but only a field
    /// an index CLAIMS can hide a row: the secondary union (the flags) or
    /// a composite KEY field (the prefix probe). A field no index claims
    /// is a post-scan filter everywhere, so the claim holds there.
    pub(crate) fn claim_exhaustive(
        indexes: &IndexManager,
        collection: &str,
        field: &str,
        value: &Value,
    ) -> bool {
        let sec = indexes
            .secondary
            .get(collection)
            .and_then(|m| m.get(field));
        // #590: without a secondary index there are no flags - but the
        // claim is about the fields an INDEX claims the value for. The
        // composite prefix probe is the only other claimer, and it claims
        // a KEY field; every other route evaluates the filter post-scan
        // (the semantic compare - the same one the index-time predicates
        // use), so a field no index claims cannot hide a row.
        let no_claimer = !Self::composite_claims_field(indexes, collection, field);
        match value {
            Value::Int(i) => sec.map_or(no_claimer, |s| {
                !s.has_noncanonical_numeric_string() && !((*i == 0 || *i == 1) && s.has_bool_key())
            }),
            Value::Float(_) => sec.map_or(no_claimer, |s| !s.has_noncanonical_numeric_string()),
            Value::String(s) if crate::query::filter::parse_bool_like(s).is_some() => {
                sec.map_or(no_claimer, |s| !s.has_bool_key() && !s.has_blob_key())
            }
            // #567: a Binary/String exact-key probe can never match a
            // type-11 BlobLink key (it carries the blob's offset, not
            // its bytes), so a field holding blob keys fails closed.
            // No secondary map → trusted: no secondary claim exists to
            // distrust (composite claims keep their pre-existing
            // semantics, the #535-range-gate scoping).
            Value::Binary(_) | Value::String(_) => sec.is_none_or(|s| !s.has_blob_key()),
            // #573: a Bool candidate reads as 0/1 against an Int, so a
            // stored `Int(0)`/`Int(1)` matches it - and the alternatives
            // union enumerates no numeric spelling for a Bool, so no
            // exact-key probe can see that row.
            Value::Bool(_) => sec.map_or(no_claimer, |s| !s.has_bridge_int_key()),
            _ => true,
        }
    }

    /// #590: does a composite index claim this field's value? Only a KEY
    /// field: the prefix probe (`try_plan_composite_eq`) claims the
    /// candidate's value there, and it enumerates the same closure as the
    /// secondary union (no numeric spelling for a Bool, the canonical
    /// spellings only for a number) - so a composite key field hides the
    /// same rows the union hides. A composite index's FILTER group is not
    /// a claim: the predicate is evaluated with the semantic compare
    /// (`CompositeIndexDefinition::filter_passes`), the same compare the
    /// query's filter uses.
    fn composite_claims_field(indexes: &IndexManager, collection: &str, field: &str) -> bool {
        indexes
            .composite
            .indexes_for_collection(collection)
            .any(|idx| idx.definition.fields.iter().any(|f| f.field == field))
    }

    /// #561: the aggregation fast path's own exhaustiveness claim.
    ///
    /// The fast path probes **one** exact key - the filter's own - and
    /// folds that posting list, while the semantic compare joins `Int`
    /// and `Float`: a stored `Float(5.0)` matches an `Eq Int(5)` filter.
    /// So the field must hold no key of the OTHER numeric type, or those
    /// rows vanish from the aggregate. (The ordinary query lane probes
    /// every canonical alternative instead - the union - and is
    /// unaffected.)
    ///
    /// #570: the same hole, the numeric **String** spelling: the compare
    /// parses a numeric String, and the union probes that spelling too -
    /// the fast path does not, so a stored `String("5")` vanishes from
    /// the aggregate of an `Eq Int(5)` filter (and an `Eq String("5")`
    /// filter misses the stored `Int(5)`).
    pub(crate) fn aggregation_eq_claim(
        indexes: &IndexManager,
        collection: &str,
        field: &str,
        value: &Value,
    ) -> bool {
        if !Self::claim_exhaustive(indexes, collection, field, value) {
            return false;
        }
        let Some(sec) = indexes.secondary.get(collection).and_then(|m| m.get(field)) else {
            return true;
        };
        match value {
            // #561: the other numeric type; #570: the numeric String.
            Value::Int(_) => !sec.has_float_key() && !sec.has_numeric_string(),
            Value::Float(_) => !sec.has_int_key() && !sec.has_numeric_string(),
            // #570: a numeric String candidate. The compare parses it, so
            // the stored numeric rows match it too - and the union probes
            // them (the fast path does not).
            Value::String(s) if s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok() => {
                !sec.has_int_key() && !sec.has_float_key()
            }
            _ => true,
        }
    }

    /// #548: can a RANGE claim with this bound serve the row set? The
    /// tagged key order (Bool < Int < Float < String) disagrees with the
    /// bridged semantic compare in both directions: any numeric String
    /// (canonical included — e.g. stored `"4"` against `score < 5`) can
    /// be wrongly kept or dropped, and a stored Bool (as 0/1) diverges
    /// exactly when the bound crosses its bridge value. Distrusted
    /// fields fail closed to the sweep, same as the Eq gate.
    /// ponytail: String BOUNDS stay trusted here — a range over a
    /// String bound on an Int/Float/Bool-holding field has the
    /// symmetric hole; ceiling accepted until a sibling issue scopes
    /// it (needs has_int/has_float flags). Non-numeric bounds never
    /// reach the numeric arms, so they are not this class.
    ///
    /// #560: the numeric TYPES are the same class: the index's key order
    /// keeps the Int keys and the Float keys in separate tag groups,
    /// while the compare (and the ORDER BY) join them numerically. A
    /// bound of one type says nothing about the rows of the other type,
    /// so a range claim over a field that holds both is not exhaustive
    /// (the bounds are tag-scoped: the walk answers the wrong rows).
    ///
    /// No secondary map → trusted: the claiming path this gate guards
    /// (`SecondaryIndexRange` with `filters_empty`) exists only when a
    /// secondary index does; composite-only range claims keep their
    /// pre-existing semantics (pinned by the composite-range contract
    /// tests). Composite-tree cross-type flags are the sibling scope
    /// (the Eq gate already fails composite-only closed; ranges do
    /// not, because composite range serving is itself the contract).
    pub(crate) fn range_claim_exhaustive(
        indexes: &IndexManager,
        collection: &str,
        field: &str,
        op: &Operator,
        value: &Value,
    ) -> bool {
        /// #569: a Bool BOUND. The Bool tag group is the FIRST one, so
        /// the range starts there and sweeps every later group, while the
        /// compare bridges only Bool -> Int (as 0/1) and REJECTS a String
        /// row against a Bool bound (the String-vs-Bool arm fails the
        /// bool bridge). The claim holds only when the field holds
        /// neither Int rows (the bridge's window) nor String rows.
        fn bool_bound_ok(sec: &crate::index::secondary_index::SecondaryIndex) -> bool {
            !(sec.has_int_key() || sec.has_string_key())
        }
        /// A numeric bound: `is_int` tells the two numeric types apart
        /// (the index's tag order does not join them).
        fn numeric_bound_ok(
            sec: &crate::index::secondary_index::SecondaryIndex,
            op: &Operator,
            b: f64,
            is_int: bool,
        ) -> bool {
            if sec.has_numeric_string() {
                return false;
            }
            // #560: the other numeric type's rows are outside the bound's
            // tag group - the walk cannot see them.
            if is_int && sec.has_float_key() {
                return false;
            }
            if !is_int && sec.has_int_key() {
                return false;
            }
            if sec.has_bool_key() {
                // Bool rows read as 0/1 semantically but sort before
                // every Int key: the tagged verdict diverges exactly
                // when the bridge value (1 for true, 0 for false)
                // crosses the bound differently than group position.
                let risk = match op {
                    Operator::Gt => b < 1.0,
                    Operator::Gte => b <= 1.0,
                    Operator::Lt => b <= 1.0,
                    Operator::Lte => b < 1.0,
                    _ => false,
                };
                if risk {
                    return false;
                }
            }
            true
        }
        /// One bound of the claim.
        fn bound_ok(
            sec: &crate::index::secondary_index::SecondaryIndex,
            op: &Operator,
            value: &Value,
        ) -> bool {
            match value {
                Value::Int(i) => numeric_bound_ok(sec, op, *i as f64, true),
                Value::Float(f) => numeric_bound_ok(sec, op, *f, false),
                // #569: a Bool bound (see `bool_bound_ok`).
                Value::Bool(_) => bool_bound_ok(sec),
                // #562: a String bound. The numeric-string bridge and the
                // bool-like bridge reach rows the index's String-tag range
                // cannot see (the range is built in the String group).
                Value::String(s) => {
                    if (s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok())
                        && (sec.has_int_key() || sec.has_float_key())
                    {
                        return false;
                    }
                    if crate::query::filter::parse_bool_like(s).is_some() && sec.has_bool_key() {
                        return false;
                    }
                    true
                }
                _ => true,
            }
        }
        let sec = indexes
            .secondary
            .get(collection)
            .and_then(|m| m.get(field));
        let Some(sec) = sec else { return true };
        // #567: a Binary/String bound can never match the type-11
        // blob keys a range walk enumerates (and the walk orders them
        // by offset, not content) - fail closed on blob-holding fields.
        if sec.has_blob_key() {
            let blob_bound = match value {
                Value::Binary(_) | Value::String(_) => true,
                Value::Array(items) => items
                    .iter()
                    .any(|v| matches!(v, Value::Binary(_) | Value::String(_))),
                _ => false,
            };
            if blob_bound {
                return false;
            }
        }
        match op {
            Operator::Between => match value {
                Value::Array(bounds) if bounds.len() == 2 => {
                    bound_ok(sec, &Operator::Gte, &bounds[0])
                        && bound_ok(sec, &Operator::Lte, &bounds[1])
                }
                _ => true,
            },
            _ => bound_ok(sec, op, value),
        }
    }

    /// #562: does this bound bridge to a type the index's tag order keeps
    /// apart? A numeric String bridges to the numeric rows (the compare
    /// parses it), a bool-like String to the Bool rows, a Bool to the Int
    /// rows (as 0/1).
    fn bridged_bound(value: &Value) -> bool {
        match value {
            Value::Int(_) | Value::Float(_) | Value::Bool(_) => true,
            Value::String(s) => {
                s.parse::<i64>().is_ok()
                    || s.parse::<f64>().is_ok()
                    || crate::query::filter::parse_bool_like(s).is_some()
            }
            Value::Array(bounds) => bounds.iter().any(Self::bridged_bound),
            _ => false,
        }
    }

    /// #567: an ORDER BY over a blob-holding field must not ride an
    /// index walk — type-11 keys order by blob offset, not content.
    /// ponytail: universal (any secondary on the field) until #591's
    /// claimed-fields gate lands; the blob check moves with it.
    pub(crate) fn blob_order_distrusted(
        indexes: &IndexManager,
        collection: &str,
        order_by: &[super::order::OrderBy],
    ) -> bool {
        order_by.iter().any(|o| {
            indexes
                .secondary
                .get(collection)
                .and_then(|m| m.get(&o.field))
                .is_some_and(|s| s.has_blob_key())
        })
    }

    /// #526/#542/#548: does any candidate (AND filters or OR groups)
    /// fall in a class an exact-key or range index claim can hide rows
    /// for, and fail the matching exhaustiveness check? Shared by the
    /// planner pre-check and the plan-cache validity recheck (a flag
    /// that flips after a plan was cached must replan, not serve the
    /// stale union).
    pub(crate) fn ambiguous_distrusted(
        indexes: &IndexManager,
        collection: &str,
        filters: &[Filter],
        or_groups: &[Vec<Filter>],
    ) -> bool {
        fn exact_risky(v: &Value) -> bool {
            // #573: a Bool candidate is risky too - the bool bridge
            // accepts the stored `Int(0)`/`Int(1)` rows. #567: every
            // String and Binary candidate is risky too - a type-11
            // BlobLink key can never match their exact-key probes
            // (claim_exhaustive decides by the field's blob flag).
            matches!(
                v,
                Value::Int(_)
                    | Value::Float(_)
                    | Value::Bool(_)
                    | Value::Binary(_)
                    | Value::String(_)
            )
        }
        let check = |field: &str, op: &Operator, value: &Value| -> bool {
            match op {
                Operator::Eq => {
                    exact_risky(value)
                        && !Self::claim_exhaustive(indexes, collection, field, value)
                }
                Operator::In => match value {
                    Value::Array(vals) => vals.iter().any(|v| {
                        exact_risky(v)
                            && !Self::claim_exhaustive(indexes, collection, field, v)
                    }),
                    _ => false,
                },
                Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte | Operator::Between => {
                    // #567: Binary/String bounds are range-risky too
                    // (type-11 blob keys sit outside their groups).
                    let blob_bound = matches!(value, Value::Binary(_) | Value::String(_))
                        || matches!(value, Value::Array(items) if items.iter().any(|v| matches!(v, Value::Binary(_) | Value::String(_))));
                    (Self::bridged_bound(value) || blob_bound)
                        && !Self::range_claim_exhaustive(indexes, collection, field, op, value)
                }
                _ => false,
            }
        };
        filters.iter().any(|f| check(&f.field, &f.op, &f.value))
            || or_groups
                .iter()
                .flatten()
                .any(|f| check(&f.field, &f.op, &f.value))
    }

    /// Cross-type Eq alternatives (mirrors compare_values numeric arms):
    /// the stored side may carry the number as a String (legacy imports,
    /// CSV seeds) or float, so an exact-key index probe must try every
    /// encoding the semantic compare would accept. Original first; order
    /// otherwise irrelevant (union dedups nothing â€” keys are type-tagged,
    /// so alternatives never collide).
    fn numeric_alternatives(val: &Value) -> Vec<Value> {
        let mut out = vec![val.clone()];
        match val {
            Value::String(s) => {
                if let Ok(i) = s.parse::<i64>() {
                    out.push(Value::Int(i));
                }
                if let Ok(f) = s.parse::<f64>() {
                    if f.is_finite() {
                        out.push(Value::Float(f));
                    }
                }
            }
            Value::Int(i) => {
                out.push(Value::String(i.to_string()));
                // Lossless only: past 2^53 the float can't name this int.
                let f = *i as f64;
                if f as i64 == *i {
                    out.push(Value::Float(f));
                }
            }
            Value::Float(f) => {
                // String form is best-effort (float textual forms are
                // unbounded: "4.75" vs "4.750" vs "4.75e0" all parse equal
                // but key differently â€” a miss here is caught by the
                // field flag fail-closed in the planner (#526), still correct).
                out.push(Value::String(f.to_string()));
                if f.is_finite() {
                    // Integral floats name an int ("4" for 4.0 â€” matches a
                    // stored String("4") via parse, and stored Int(4) via
                    // total_cmp). Non-integral floats have no int form.
                    if f.fract() == 0.0
                        && *f >= i64::MIN as f64
                        && *f <= i64::MAX as f64
                    {
                        out.push(Value::Int(*f as i64));
                    }
                }
            }
            _ => {}
        }
        out
    }

    fn get_single_filter_scan(
        col: &str,
        field: &str,
        val: &Value,
        indexes: &IndexManager,
        _query: &Query,
        collection_rows: usize,
    ) -> Option<ScanType> {
        // Cross-type alternatives (Int/String/Float closure â€” see
        // numeric_alternatives): the stored side may encode the number
        // differently than the filter does.
        let alternatives = Self::numeric_alternatives(val);

        let mut sub_scans = Vec::new();
        for alt_val in &alternatives {
            let mut found_for_this_type = false;
            // Look for Composite Index first
            for idx in indexes.indexes_for_collection(col) {
                if !Self::composite_def_usable(&idx.definition, _query) {
                    continue;
                }
                // #477: the prefix walk's row set is the answer's row set
                // only while the documents the tree drops are excluded by
                // the query itself.
                if !Self::composite_serves_row_set(
                    &idx.definition,
                    idx.doc_count(),
                    collection_rows,
                    _query,
                    indexes,
                ) {
                    continue;
                }
                if idx.definition.fields.first().is_some_and(|f| f.field == field) {
                    sub_scans.push(ScanType::CompositeIndex {
                        index_id: idx.definition.id,
                        fields: vec![field.to_string()],
                        values: vec![alt_val.clone()],
                        reverse: false,
                    });
                    found_for_this_type = true;
                    break; // Found an index for this specific alternative
                }
            }
            
            // If no composite scan was added for this alternative, check Secondary Index
            if !found_for_this_type { // Logic: if we didn't just add a composite scan
                if let Some(sec_map) = indexes.secondary.get(col) {
                    if sec_map.contains_key(field) {
                        sub_scans.push(ScanType::SecondaryIndex {
                            field: field.to_string(),
                            value: IndexKey::from(
                                crate::index::index_key::encode_scalar(alt_val)),
                        });
                    }
                }
            }
        }

        // Return a Union if multiple types are valid, a Single scan if only one, or None
        if sub_scans.is_empty() {
            None
        } else if sub_scans.len() == 1 {
            sub_scans.pop()
        } else {
            // This is the magic: It will check the index for String AND Int versions
            Some(ScanType::UnionIndex { scans: sub_scans })
        }
    }


    /// #250: encoded index bounds implied by equality/range filters on a
    /// single field. Used to push `score >= a AND score <= b` into the
    /// secondary index range instead of scanning every key.
    ///
    /// The bounds are encoded values, but the index compares them by VALUE
    /// (#472), so the range selects exactly the rows the filter selects.
    fn secondary_filter_bounds(
        query: &Query,
        field: &str,
    ) -> (Bound<IndexKey>, Bound<IndexKey>) {
        let mut start = Bound::Unbounded;
        let mut end = Bound::Unbounded;
        for f in &query.filters {
            if f.field != field || query.or_groups.iter().any(|g| g.iter().any(|x| x.field == field)) {
                continue;
            }
            let key = IndexKey::from(crate::index::index_key::encode_scalar(&f.value));
            match f.op {
                Operator::Eq => {
                    start = Bound::Included(key.clone());
                    end = Bound::Included(key);
                }
                Operator::Gt => start = Bound::Excluded(key),
                Operator::Gte => start = Bound::Included(key),
                Operator::Lt => end = Bound::Excluded(key),
                Operator::Lte => end = Bound::Included(key),
                _ => {}
            }
        }
        (start, end)
    }

    /// #550: the cursor's bound for one side of a composite range.
    ///
    /// The tie group (the documents that share the anchor's tuple) is kept
    /// by an INCLUSIVE bound and skipped by an EXCLUSIVE one. The sentinel
    /// (`tuple + 0xFF`) marks the group's far end: at the range's LOWER
    /// end the inclusive bound keeps the group WITHOUT the sentinel, at
    /// the UPPER end it keeps it WITH the sentinel.
    ///
    /// `lower`: the bound is the range's lower end.
    fn cursor_bound(
        def: &CompositeIndexDefinition,
        at: &Option<Vec<Value>>,
        after: &Option<Vec<Value>>,
        lower: bool,
    ) -> Bound<OrderKey> {
        match (at, after) {
            (Some(v), _) => Bound::Included(build_cursor_range(def, v, !lower)),
            (_, Some(v)) => Bound::Excluded(build_cursor_range(def, v, lower)),
            _ => Bound::Unbounded,
        }
    }

    /// #550: the tighter of two lower bounds (the intersection): the
    /// greater key wins, and an EXCLUSIVE bound beats an INCLUSIVE one on
    /// the same key.
    fn tighter_lower(a: Bound<IndexKey>, b: Bound<IndexKey>) -> Bound<IndexKey> {
        match (a, b) {
            (Bound::Unbounded, x) => x,
            (x, Bound::Unbounded) => x,
            (Bound::Included(x), Bound::Included(y)) => {
                if x >= y { Bound::Included(x) } else { Bound::Included(y) }
            }
            (Bound::Included(x), Bound::Excluded(y)) => {
                if x > y { Bound::Included(x) } else { Bound::Excluded(y) }
            }
            (Bound::Excluded(x), Bound::Included(y)) => {
                if y > x { Bound::Included(y) } else { Bound::Excluded(x) }
            }
            (Bound::Excluded(x), Bound::Excluded(y)) => {
                if x >= y { Bound::Excluded(x) } else { Bound::Excluded(y) }
            }
        }
    }

    /// #550: the tighter of two upper bounds (the intersection): the
    /// lesser key wins, and an EXCLUSIVE bound beats an INCLUSIVE one on
    /// the same key.
    fn tighter_upper(a: Bound<IndexKey>, b: Bound<IndexKey>) -> Bound<IndexKey> {
        match (a, b) {
            (Bound::Unbounded, x) => x,
            (x, Bound::Unbounded) => x,
            (Bound::Included(x), Bound::Included(y)) => {
                if x <= y { Bound::Included(x) } else { Bound::Included(y) }
            }
            (Bound::Included(x), Bound::Excluded(y)) => {
                if x < y { Bound::Included(x) } else { Bound::Excluded(y) }
            }
            (Bound::Excluded(x), Bound::Included(y)) => {
                if y < x { Bound::Included(y) } else { Bound::Excluded(x) }
            }
            (Bound::Excluded(x), Bound::Excluded(y)) => {
                if x <= y { Bound::Excluded(x) } else { Bound::Excluded(y) }
            }
        }
    }

    /// #250: composite `(eq_prefix..., order_field)` with a single range
    /// filter on the order field. Returns (scan, order_satisfied).
    fn try_composite_prefix_order(
        query: &Query,
        indexes: &IndexManager,
        collection_rows: usize,
    ) -> Option<(ScanType, bool)> {
        let first_order = query.order_by.first()?;
        if query.filters.len() < 2 || !query.or_groups.is_empty() { return None; }
        for idx in indexes.indexes_for_collection(&query.collection) {
            if !Self::composite_def_usable(&idx.definition, query) { continue; }
            let fields = &idx.definition.fields;
            if fields.len() < 2 { continue; }
            // Every field before the order field must have an Eq filter.
            let Some(order_pos) = fields.iter().position(|f| f.field == first_order.field) else {
                // A different composite may start with the order field. The
                // old `?` aborted the whole helper on the first mismatch,
                // which made cold plans depend on HashMap registration order.
                continue;
            };
            if order_pos == 0 || order_pos + 1 > fields.len() { continue; }
            let mut eq_prefix = Vec::new();
            let mut ok = true;
            for f in &fields[..order_pos] {
                match query.filters.iter().find(|qf| qf.field == f.field) {
                    Some(qf) if qf.op == Operator::Eq => eq_prefix.push(qf.value.clone()),
                    _ => { ok = false; break; }
                }
            }
            if !ok { continue; }
            // The order field must carry exactly one range/Eq filter so the
            // index range pins it; otherwise fall through to the old path.
            let of = query.filters.iter().find(|qf| qf.field == first_order.field)?;
            if !matches!(of.op, Operator::Eq | Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte) { continue; }
            // Direction: composite range scans ascending; matching ascending
            // order is satisfied, descending would need a reverse scan (not
            // yet supported for composite ranges) so leave order unsatisfied.
            let order_ok = first_order.ascending && idx.definition.fields[order_pos].direction == SortDirection::Asc;
            let mut range_query = query.clone();
            // Reuse P4's range construction on a query limited to the eq + range filters.
            range_query.filters = query.filters.iter()
                .filter(|f| fields.iter().any(|idx_f| idx_f.field == f.field))
                .cloned().collect();
            // Build the range from THIS composite. Re-selecting by iteration
            // order can pick (score,key) after (tenant,score) was validated,
            // dropping the tenant prefix and returning a wrong row set.
            if let Some(scan) = Self::try_plan_composite_range(
                &range_query,
                indexes,
                collection_rows,
                Some(idx.definition.id),
            ) {
                return Some((scan, order_ok));
            }
        }
        None
    }

    /// The composite bounds for range predicates on the composite's LEADING
    /// field (`WHERE key > ? ORDER BY key`). The bounds are in the ORDER
    /// domain (the value order), so the walk selects the same values — the
    /// row set does not change.
    #[allow(clippy::type_complexity)]
    fn composite_leading_range(
        def: &CompositeIndexDefinition,
        query: &Query,
    ) -> Option<Vec<(Bound<OrderKey>, Bound<OrderKey>)>> {
        let mut lower: Option<Bound<OrderKey>> = None;
        let mut upper: Option<Bound<OrderKey>> = None;
        for f in &query.filters {
            if f.field != def.fields[0].field {
                return None;
            }
            if !matches!(f.op, Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte) {
                return None;
            }
            // The composite and the secondary index must agree on the bound.
            // They encode the scalar tags (0..6) identically, but a
            // Map/Array/Reference/BlobLink is a bare type tag in the
            // composite and carries its payload in the secondary index — the
            // two bounds would select different rows.
            if !matches!(
                f.value,
                Value::Null
                    | Value::Bool(_)
                    | Value::Int(_)
                    | Value::Float(_)
                    | Value::String(_)
                    | Value::Binary(_)
                    | Value::Timestamp(_)
                    | Value::ServerTimestamp
            ) {
                return None;
            }
            let key = build_value_key(def, &[], &f.value)?;
            let key_end = key_with_upper_sentinel(&key);
            match f.op {
                Operator::Gt => lower = Some(Bound::Excluded(key_end)),
                Operator::Gte => lower = Some(Bound::Included(key)),
                Operator::Lt => upper = Some(Bound::Excluded(key)),
                Operator::Lte => upper = Some(Bound::Included(key_end)),
                _ => return None,
            }
        }
        Some(vec![(
            lower.unwrap_or(Bound::Unbounded),
            upper.unwrap_or(Bound::Unbounded),
        )])
    }

    /// True when a composite range scan pins every predicate of the original
    /// query: all filters are point/range ops on index fields, no OR,
    /// elemMatch, NOT group, or cursor bounds are left for the executor to
    /// verify.
    fn composite_scan_filters_satisfied(
        query: &Query,
        scan: &ScanType,
        indexes: &IndexManager,
    ) -> bool {
        if !query.or_groups.is_empty()
            || !query.elem_match.is_empty()
            || !query.not_groups.is_empty()
            || query.start_at.is_some()
            || query.start_after.is_some()
            || query.end_at.is_some()
            || query.end_before.is_some()
            || query.filters.is_empty()
        {
            return false;
        }
        let ScanType::CompositeIndexRange { index_id, .. } = scan else {
            return false;
        };
        let Some(idx) = indexes.composite.get(*index_id) else {
            return false;
        };
        query.filters.iter().all(|f| {
            let indexed = idx.definition.fields.iter().any(|idx_f| idx_f.field == f.field);
            indexed
                && (matches!(
                    f.op,
                    Operator::Eq
                        | Operator::Gt
                        | Operator::Gte
                        | Operator::Lt
                        | Operator::Lte
                        | Operator::Ne
                ) || matches!(&f.value, Value::Array(a) if a.len() == 1))
        })
    }

    fn try_plan_composite_range(
        query: &Query,
        indexes: &IndexManager,
        collection_rows: usize,
        preferred_id: Option<u32>,
    ) -> Option<ScanType> {

        let is_point_lookup = |f: &crate::query::filter::Filter| {
            matches!(f.op, Operator::Eq) ||
            (matches!(f.op, Operator::In) && matches!(&f.value, Value::Array(a) if a.len() == 1))
        };
        let is_range = |f: &crate::query::filter::Filter| {
            matches!(f.op, Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte | Operator::Ne)
        };

        let range_filters: Vec<_> = query.filters.iter().filter(|f| is_range(f)).collect();
        if query.filters.is_empty()
            || range_filters.len() > 2
            || !query.filters.iter().all(|f| is_point_lookup(f) || is_range(f))
        {
            return None;
        }
        // BETWEEN is two range filters on the same leading field; ranges on
        // different fields are not a single bounded composite walk.
        if range_filters.len() == 2 && range_filters[0].field != range_filters[1].field {
            return None;
        }
        let range_field = range_filters.first().map(|f| f.field.as_str());

        for idx in indexes.indexes_for_collection(&query.collection) {
            if preferred_id.is_some_and(|id| idx.definition.id != id) {
                continue;
            }
            if !Self::composite_def_usable(&idx.definition, query) {
                continue;
            }
            // #477: the walk's row set is the answer's row set only while
            // the documents the tree drops (the ones without every indexed
            // field) are excluded by the query itself.
            if !Self::composite_serves_row_set(
                &idx.definition,
                idx.doc_count(),
                collection_rows,
                query,
                indexes,
            ) {
                continue;
            }
            let mut eq_prefix = Vec::new();
            let mut matched_ranges = Vec::new();
            let mut supported = true;

            for idx_field in &idx.definition.fields {
                if let Some(filter) = query.filters.iter().find(|f| {
                    f.field == idx_field.field && is_point_lookup(f)
                }) {
                    let v = match &filter.value {
                        Value::Array(a) if a.len() == 1 => a[0].clone(),
                        other => other.clone(),
                    };
                    eq_prefix.push(v);
                    continue;
                }
                if range_field == Some(idx_field.field.as_str()) {
                    matched_ranges.extend(query.filters.iter().filter(|f| {
                        f.field == idx_field.field && is_range(f)
                    }));
                }
                break;
            }

            if !supported || (eq_prefix.is_empty() && matched_ranges.is_empty()) {
                continue;
            }

            let eq_prefix_key = build_prefix_key(&idx.definition, &eq_prefix);
            let eq_prefix_end = build_prefix_open_end(&eq_prefix_key);

            // A `Desc` field walks the tree in the DESCENDING value order, so
            // its range bounds are mirrored: the values ABOVE the bound are
            // the SMALLER ones (#473).
            let range_desc = idx
                .definition
                .fields
                .get(eq_prefix.len())
                .is_some_and(|f| f.direction == SortDirection::Desc);

            let ranges = if matched_ranges.is_empty() {
                vec![(Bound::Included(eq_prefix_key), Bound::Included(eq_prefix_end))]
            } else if matched_ranges.len() == 1 {
                let f = matched_ranges[0];
                let value_key = build_value_key(&idx.definition, &eq_prefix, &f.value)?;
                let value_key_end = key_with_upper_sentinel(&value_key);
                match (f.op, range_desc) {
                    (Operator::Gt, false) => {
                        vec![(Bound::Excluded(value_key_end), Bound::Included(eq_prefix_end))]
                    }
                    (Operator::Gte, false) => {
                        vec![(Bound::Included(value_key), Bound::Included(eq_prefix_end))]
                    }
                    (Operator::Lt, false) => {
                        vec![(Bound::Included(eq_prefix_key), Bound::Excluded(value_key))]
                    }
                    (Operator::Lte, false) => {
                        vec![(Bound::Included(eq_prefix_key), Bound::Included(value_key_end))]
                    }
                    // The Desc field: the value order is the reverse of the
                    // tree order, so the bounds swap sides.
                    (Operator::Gt, true) => {
                        vec![(Bound::Included(eq_prefix_key), Bound::Excluded(value_key))]
                    }
                    (Operator::Gte, true) => {
                        vec![(Bound::Included(eq_prefix_key), Bound::Included(value_key_end))]
                    }
                    (Operator::Lt, true) => {
                        vec![(Bound::Excluded(value_key_end), Bound::Included(eq_prefix_end))]
                    }
                    (Operator::Lte, true) => {
                        vec![(Bound::Included(value_key), Bound::Included(eq_prefix_end))]
                    }
                    (Operator::Ne, _) => vec![
                        (Bound::Included(eq_prefix_key), Bound::Excluded(value_key.clone())),
                        (Bound::Excluded(value_key_end), Bound::Included(eq_prefix_end)),
                    ],
                    _ => return None,
                }
            } else {
                // Two bounds on the same field: intersect lower and upper.
                let mut lower = None;
                let mut upper = None;
                for f in &matched_ranges {
                    let value_key = build_value_key(&idx.definition, &eq_prefix, &f.value)?;
                    let value_key_end = key_with_upper_sentinel(&value_key);
                    match (f.op, range_desc) {
                        (Operator::Gte, false) => lower = Some(Bound::Included(value_key)),
                        (Operator::Gt, false) => lower = Some(Bound::Excluded(value_key_end)),
                        (Operator::Lte, false) => upper = Some(Bound::Included(value_key_end)),
                        (Operator::Lt, false) => upper = Some(Bound::Excluded(value_key)),
                        (Operator::Gte, true) => upper = Some(Bound::Included(value_key_end)),
                        (Operator::Gt, true) => upper = Some(Bound::Excluded(value_key)),
                        (Operator::Lte, true) => lower = Some(Bound::Included(value_key)),
                        (Operator::Lt, true) => lower = Some(Bound::Excluded(value_key_end)),
                        _ => supported = false,
                    }
                }
                if !supported {
                    continue;
                }
                match (lower, upper) {
                    (Some(lower), Some(upper)) => vec![(lower, upper)],
                    _ => continue,
                }
            };

            return Some(ScanType::CompositeIndexRange {
                index_id: idx.definition.id,
                ranges,
                reverse: false
            });
        }

        None
    }

    fn try_plan_composite_eq(
        query: &Query,
        indexes: &IndexManager,
        collection_rows: usize,
    ) -> Option<(ScanType, bool, bool)> {
        let is_point_lookup = |f: &crate::query::filter::Filter| {
            matches!(f.op, Operator::Eq) || 
            (matches!(f.op, Operator::In) && matches!(&f.value, Value::Array(a) if a.len() == 1))
        };

        // We only use this optimization if ALL filters are Equality/Point-lookups
        if query.filters.is_empty() || !query.filters.iter().all(is_point_lookup) {
            return None;
        }

        // 1. Probing: alternate types for the FIRST filter field (shared
        // numeric closure â€” the stored side may encode the number
        // differently than the filter does).
        let first_filter = &query.filters[0];
        let alternatives = Self::numeric_alternatives(&first_filter.value);

        let mut sub_scans = Vec::new();

        // 2. Try to find a matching index for each alternative type
        for alt_val in alternatives {
            for idx in indexes.indexes_for_collection(&query.collection) {
                if !Self::composite_def_usable(&idx.definition, query) {
                    continue;
                }
                // #477: the prefix walk's row set is the answer's row set
                // only while the documents the tree drops are excluded by
                // the query itself.
                if !Self::composite_serves_row_set(
                    &idx.definition,
                    idx.doc_count(),
                    collection_rows,
                    query,
                    indexes,
                ) {
                    continue;
                }
                let mut matched_fields = Vec::new();
                let mut matched_values = Vec::new();

                // Match query filters to index prefix
                for idx_field in &idx.definition.fields {
                    let val_opt = if matched_fields.is_empty() {
                        if idx_field.field == first_filter.field { Some(&alt_val) } else { None }
                    } else {
                        query.filters.iter().find(|f| f.field == idx_field.field).map(|f| &f.value)
                    };

                    if let Some(v) = val_opt {
                        matched_fields.push(idx_field.field.clone());
                        matched_values.push(match v {
                            Value::Array(a) if a.len() == 1 => a[0].clone(),
                            other => other.clone(),
                        });
                    } else { break; }
                }

                // If this index covers ALL our filters
                if matched_fields.len() == query.filters.len() {
                    // ponytail: no ORDER BY means any subset is correctly
                    // ordered, so limit pushdown is safe â€” treat as
                    // satisfied. (make_plan already does this for the plan
                    // flag; the raw bool here gates safe_limit below.)
                    let mut order_satisfied = query.order_by.is_empty();
                    let mut reverse_scan = false;

                    // 3. Sorting Logic: Does the index cover the ORDER BY clause?
                    if !query.order_by.is_empty() {
                        let start_idx = matched_fields.len();
                        let mut matches_all_sorts = true;
                        
                        for (i, q_order) in query.order_by.iter().enumerate() {
                            if let Some(idx_f) = idx.definition.fields.get(start_idx + i) {
                                if idx_f.field != q_order.field {
                                    matches_all_sorts = false;
                                    break;
                                }
                                // Logic: If the first sort field direction is different from index, 
                                // we scan the B-Tree backwards (reverse_scan).
                                if i == 0 && (idx_f.direction == SortDirection::Asc) != q_order.ascending {
                                    reverse_scan = true;
                                }
                                // Subsequent fields must follow the same flip
                                if (idx_f.direction == SortDirection::Asc) != (q_order.ascending != reverse_scan) {
                                    matches_all_sorts = false;
                                    break;
                                }
                            } else {
                                matches_all_sorts = false;
                                break;
                            }
                        }
                        order_satisfied = matches_all_sorts;
                    }

                    sub_scans.push((
                        ScanType::CompositeIndex { 
                            index_id: idx.definition.id,
                            fields: matched_fields, 
                            values: matched_values, 
                            reverse: reverse_scan 
                        },
                        order_satisfied
                    ));
                    break; // Found the best index for this specific alternative
                }
            }
        }

        if sub_scans.is_empty() {
            None
        } else if sub_scans.len() == 1 {
            let (scan, ordered) = sub_scans.pop().unwrap();
            // Some((scan, ordered, true))
            let has_in_filter = query.filters.iter().any(|f| f.op == Operator::In);
            let filters_done = query.or_groups.is_empty() && !has_in_filter;
            
            Some((scan, ordered, filters_done))
        } else {
            // We hit multiple types (String and Int). 
            // We MUST sort in RAM because Union merges different ranges.
            let scans = sub_scans.into_iter().map(|(s, _)| s).collect();
            Some((ScanType::UnionIndex { scans }, false, false))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::composite::definition::{CompositeIndexDefinition, SortDirection};

    /// The bench manager: a secondary index on `tenant` and a composite
    /// `(tenant, score)`.
    ///
    /// #477: the planner hands the composite's walk to the executor as the
    /// answer's row set only while the tree holds EVERY document of the
    /// collection. The plans below claim 1000 rows, so the tree carries
    /// 1000 entries - an empty tree would answer nothing at all.
    fn bench_manager() -> IndexManager {
        use crate::document::hako_doc::HakoDoc;
        let mut m = IndexManager::default();
        m.create_secondary_index("bench", "tenant");
        let id = m.create_index(
            CompositeIndexDefinition::new("bench").with_fields(vec![
                ("tenant".to_string(), SortDirection::Asc),
                ("score".to_string(), SortDirection::Desc),
            ]),
        );
        let idx = m.composite.get_mut(id).expect("the composite index");
        for i in 0..1000 {
            let mut doc = HakoDoc::default();
            doc.insert("tenant", Value::String(format!("tenant-{}", i % 8)));
            doc.insert("score", Value::Int(i as i64));
            idx.index_document(&format!("d{i:04}"), &doc);
        }
        m
    }

    #[test]
    fn composite_without_order_field_does_not_abort_prefix_order() {
        // Reproduces the cold state: defs restored from a HashMap may put a
        // composite without the ORDER BY field first. The old early `?`
        // aborted the helper and fell back to secondary_index_range(score).
        let mut m = IndexManager::default();
        m.create_secondary_index("bench", "score");
        m.create_index(CompositeIndexDefinition::new("bench").with_fields(vec![
            ("category".to_string(), SortDirection::Asc),
            ("key".to_string(), SortDirection::Asc),
        ]));
        // The order-field-only composite must not be selected after the
        // valid prefix composite has already been validated.
        m.create_index(CompositeIndexDefinition::new("bench").with_fields(vec![
            ("score".to_string(), SortDirection::Asc),
            ("key".to_string(), SortDirection::Asc),
        ]));
        m.create_index(CompositeIndexDefinition::new("bench").with_fields(vec![
            ("tenant".to_string(), SortDirection::Asc),
            ("score".to_string(), SortDirection::Asc),
        ]));

        let mut q = Query::new("bench")
            .where_filter("tenant", crate::query::filter::Operator::Eq, Value::String("t07".into()));
        q.filters.push(crate::query::filter::Filter {
            field: "score".into(),
            op: crate::query::filter::Operator::Gte,
            value: Value::Int(2000),
        });
        q.order_by.push(crate::query::order::OrderBy {
            field: "score".into(),
            ascending: true,
        });
        q.limit = Some(100);

        let plan = QueryPlanner::plan(&q, &m, 10000, 4, true, true);
        assert!(
            matches!(plan.scan, ScanType::CompositeIndexRange { .. }),
            "expected composite range, got {:?}",
            plan.scan
        );
        assert!(plan.filters_satisfied_by_index);
        assert!(plan.order_by_satisfied);
    }

    #[test]
    fn unordered_single_eq_yields_to_secondary() {
        // No ORDER BY + single Eq + secondary present => P6 SecondaryIndex
        // (exact-key get), NOT a composite prefix walk. Also pins the
        // limit+offset pushdown P6 applies.
        let m = bench_manager();
        let q = Query::new("bench")
            .where_eq("tenant", Value::String("tenant-2".into()))
            .limit(20);
        let plan = QueryPlanner::plan(&q, &m, 1000, 8, true, true);
        assert!(
            matches!(plan.scan, ScanType::SecondaryIndex { .. }),
            "unordered point lookup should use secondary, got {:?}",
            plan.scan
        );
        assert_eq!(plan.scan_limit, Some(20));
        assert!(plan.filters_satisfied_by_index);
    }

    #[test]
    fn ordered_single_eq_keeps_composite() {
        // ORDER BY score => composite (tenant, score) keeps the query so
        // rows come back pre-sorted; the yield must not fire.
        let m = bench_manager();
        let q = Query::new("bench")
            .where_eq("tenant", Value::String("tenant-2".into()))
            .order_by("score", false)
            .limit(20);
        let plan = QueryPlanner::plan(&q, &m, 1000, 8, true, true);
        assert!(
            matches!(plan.scan, ScanType::CompositeIndex { .. }),
            "ordered query should keep composite, got {:?}",
            plan.scan
        );
        assert_eq!(plan.scan_limit, Some(20));
    }

    #[test]
    fn ordered_eq_no_limit_pushdown() {
        // Single Eq on a secondary-only field + ORDER BY on another field:
        // Int filters route to the alternatives union (cross-type safety â€”
        // the stored side may encode the number differently), which
        // verifies downstream, so pushing limit would truncate before the
        // executor sort AND verification (wrong TOP-N). scan_limit None.
        let mut m = IndexManager::default();
        m.create_secondary_index("bench", "age");
        let q = Query::new("bench")
            .where_eq("age", Value::Int(30))
            .order_by("score", false)
            .limit(20);
        let plan = QueryPlanner::plan(&q, &m, 1000, 8, true, true);
        assert!(
            matches!(plan.scan, ScanType::UnionIndex { .. }),
            "ambiguous Int should take the alternatives union, got {:?}",
            plan.scan
        );
        assert_eq!(plan.scan_limit, None);
        // Same shape unordered: union too (verify downstream), no pushdown.
        let q2 = Query::new("bench").where_eq("age", Value::Int(30)).limit(20);
        let plan2 = QueryPlanner::plan(&q2, &m, 1000, 8, true, true);
        assert!(
            matches!(plan2.scan, ScanType::UnionIndex { .. }),
            "unordered ambiguous Int also unions, got {:?}",
            plan2.scan
        );
        assert_eq!(plan2.scan_limit, None);
        // Non-numeric strings keep the single-key trust + pushdown.
        let q3 = Query::new("bench")
            .where_eq("tenant", Value::String("x".into()))
            .limit(20);
        let m2 = bench_manager();
        let plan3 = QueryPlanner::plan(&q3, &m2, 1000, 8, true, true);
        assert!(
            matches!(plan3.scan, ScanType::SecondaryIndex { .. }),
            "plain strings keep single-key trust, got {:?}",
            plan3.scan
        );
    }

    #[test]
    fn fallback_order_no_limit_pushdown() {
        // No indexes at all: unordered keeps TOP-N pushdown, ordered does
        // not (full scan + executor sort, then truncate).
        let m = IndexManager::default();
        let q = Query::new("plain").order_by("age", false).limit(100);
        let plan = QueryPlanner::plan(&q, &m, 1000, 8, true, true);
        assert!(matches!(plan.scan, ScanType::FullCollection));
        assert_eq!(plan.scan_limit, None);
        let q2 = Query::new("plain").limit(100);
        let plan2 = QueryPlanner::plan(&q2, &m, 1000, 8, true, true);
        assert!(matches!(plan2.scan, ScanType::FullCollection));
        assert_eq!(plan2.scan_limit, Some(100));
    }
}

