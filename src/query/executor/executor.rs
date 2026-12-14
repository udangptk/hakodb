use hashbrown::HashMap;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::{Arc, RwLock};
use std::thread;

use crate::cancel::CancelToken;
use crate::document::hako_doc::{BorrowedValue, DocView, HakoDoc, HakoDocView};
use crate::document::value::Value;
use crate::error::Result;
use crate::index::composite::key_encoder::decode_composite_numeric;
use crate::index::manager::IndexManager;
use crate::query::order::OrderBy;
use crate::query::plan::ScanType;
use crate::query::query::AggregateOp;
use crate::storage::engine::{Pointer, StorageEngine};

use super::super::plan::QueryPlan;
// use super::result_stream::QueryResults;
use super::scheduler::shard_tasks;
use super::task::QueryTask;
use super::worker::{matches_filters_view, run_task, run_task_projected};

/// TopN lane firings since process start: operational visibility and test
/// engagement proof (the parity suite asserts this moves). One Relaxed
/// increment per TopN query — negligible next to a scan.
static TOPN_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The empty manager a plan that cannot touch the index runs against
/// (#511). It is never mutated and never read: the two storage walks
/// (`SortedKeys`, `FullCollection`) never touch the index trees, and an
/// index-backed plan is rewritten into a storage sweep before it gets
/// here.
static NO_INDEXES: std::sync::OnceLock<IndexManager> = std::sync::OnceLock::new();

/// Covering-read firings since process start (hakodb#388): one increment per
/// query answered from a composite index's bytes instead of the documents.
static COVERING_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Parallel residual-lane chunks since process start (#399 P2): one increment
/// per candidate chunk the workers filtered.
static RESIDUAL_PARALLEL_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The residual lane's built winners since process start (#577): one
/// increment per winner the lane decoded. The rows the offset rejects are
/// matched but never built, so a deep offset's count stays near the page
/// size - the engagement proof for #577.
static RESIDUAL_BUILT_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many chunks the residual lane filtered in parallel.
pub fn residual_parallel_runs() -> usize {
    RESIDUAL_PARALLEL_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many winners the residual lane decoded.
pub fn residual_built_rows() -> usize {
    RESIDUAL_BUILT_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The group order (issue #426): the engine's type order (the same weights
/// the filter comparator uses), then the natural order inside a type. The
/// sort is stable, so the groups of one type keep the index's order.
fn group_value_cmp(a: &Value, b: &Value) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (wa, wb) = (a.type_weight(), b.type_weight());
    if wa != wb {
        return wa.cmp(&wb);
    }
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Float(x), Value::Float(y)) => x.total_cmp(y),
        (Value::Int(x), Value::Float(y)) => (*x as f64).total_cmp(y),
        (Value::Float(x), Value::Int(y)) => x.total_cmp(&(*y as f64)),
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Binary(x), Value::Binary(y)) => x.cmp(y),
        (Value::Timestamp(x), Value::Timestamp(y)) => x.cmp(y),
        (
            Value::Reference {
                collection: c1,
                doc_id: i1,
            },
            Value::Reference {
                collection: c2,
                doc_id: i2,
            },
        ) => c1.cmp(c2).then(i1.cmp(i2)),
        (
            Value::BlobLink { offset: o1, len: l1 },
            Value::BlobLink { offset: o2, len: l2 },
        ) => o1.cmp(o2).then(l1.cmp(l2)),
        _ => Ordering::Equal,
    }
}

/// How many queries the covering read has answered.
pub fn covering_read_runs() -> usize {
    COVERING_READS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The live re-check of an index scan that cannot trust the tree (#444).
///
/// The index is **eventually consistent**: the worker applies an update
/// asynchronously, so between the write and the worker's apply the tree
/// still carries the document's OLD key. A composite key can therefore
/// point at a row that no longer satisfies the filter - and a scan that
/// trusts the tree would return it (a wrong row, not just a wasted fetch).
///
/// The scan re-checks the row it fetched: a stale entry then costs one
/// wasted fetch instead of a wrong row. The check runs on the borrowed
/// bytes (no decode), and the scan's budget counts the **verified** rows,
/// so the page stays full.
///
/// The re-check is **conditional**: it runs only while an index update for
/// the collection is in flight (the plan's pending counter). That is the
/// only window in which the tree can disagree with the documents, and it
/// keeps the index lanes free of the verification cost when nothing is
/// being written (the measured cost of an unconditional re-check was +59%
/// on the composite query lane).
struct LiveCheck<'a> {
    plan: &'a QueryPlan,
    /// The prepared matcher - built on the first row that needs it (in the
    /// steady state no row does, so the scan pays nothing).
    matcher: std::cell::OnceCell<Option<crate::query::match_key::MatchKeys>>,
    storage: &'a StorageEngine,
    pending: &'a std::sync::atomic::AtomicUsize,
}

impl<'a> LiveCheck<'a> {
    /// The checker for a plan whose scan claims to satisfy the filter.
    /// `None` when the scan does not claim it (the residual lane already
    /// re-checks) or when the plan carries no filter at all.
    fn new(plan: &'a QueryPlan, storage: &'a StorageEngine) -> Option<Self> {
        if !plan.filters_satisfied_by_index || plan.filters.is_empty() {
            return None;
        }
        // #444: only an index update in flight can leave a stale key.
        let pending = plan.index_pending.as_ref()?;
        Some(LiveCheck {
            plan,
            matcher: std::cell::OnceCell::new(),
            storage,
            pending,
        })
    }

    /// True when the row still satisfies the plan's filter.
    fn accepts(&self, doc_id: &str, ptr: &Pointer) -> bool {
        // #444: the counter is read PER ROW - a write that lands mid-scan
        // raises it, and the rest of the scan verifies. Zero means the tree
        // matches the documents (the worker applied every queued update).
        if self.pending.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return true;
        }
        // #513: the matcher is compiled once; the plan is borrowed (the
        // prepared copy was a plain clone since #521).
        let keys = self
            .matcher
            .get_or_init(|| crate::query::match_key::MatchKeys::compile_fast_eq(&self.plan.filters));
        let Ok(Some(bytes)) = self.storage.read_pointer_shared(ptr) else {
            // A row that cannot be read cannot be proven to match: drop it
            // (the pointer path drops an unreadable row too).
            return false;
        };
        match keys {
            Some(keys) => crate::query::executor::worker::matches_filters_view_cached(
                doc_id,
                &bytes,
                self.plan,
                keys,
                false,
                &mut crate::query::executor::worker::BlobCtx::new(self.storage.blob_manager.as_ref()),
            ),
            None => crate::query::executor::worker::matches_filters_view(
                doc_id,
                &bytes,
                self.plan,
                &mut crate::query::executor::worker::BlobCtx::new(self.storage.blob_manager.as_ref()),
            ),
        }
    }
}

/// #444: true when an index update for the plan's collection is still in
/// flight. The tree can then still carry a row's PREVIOUS value: a path that
/// answers from the tree without reading the row cannot be trusted.
fn index_update_in_flight(plan: &QueryPlan) -> bool {
    plan.index_pending
        .as_ref()
        .is_some_and(|p| p.load(std::sync::atomic::Ordering::Acquire) != 0)
}

/// How many queries took the TopN lane (see `execute_topn`).
pub fn topn_runs() -> usize {
    TOPN_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Zero-copy rows (#142 Q3 + M1): only cache-hit rows from the executor's
/// fast path are `Shared` (the entire source of the win — no deep clone per
/// row); every freshly decoded row stays `Owned`, so the topN, parallel and
/// worker lanes churn zero `Arc`s (the bisect showed Arc churn alone costs
/// `Bulk_del(all)` −27%). `into_doc` restores the old owned semantics for
/// `Hako::query`; `into_arc` hands FFI handles a shared `Arc` for free.
pub(crate) enum RowRef {
    Owned(HakoDoc),
    Shared(std::sync::Arc<HakoDoc>),
}

impl RowRef {
    fn doc(&self) -> &HakoDoc {
        match self {
            RowRef::Owned(d) => d,
            RowRef::Shared(a) => a,
        }
    }

    pub(crate) fn into_doc(self) -> HakoDoc {
        match self {
            RowRef::Owned(d) => d,
            // ponytail: refcount 1 frees without a clone; more holders
            // deep-clone (same cost the pre-Q3 hit path always paid).
            RowRef::Shared(a) => std::sync::Arc::try_unwrap(a).unwrap_or_else(|x| (*x).clone()),
        }
    }

    pub(crate) fn into_arc(self) -> std::sync::Arc<HakoDoc> {
        match self {
            RowRef::Owned(d) => std::sync::Arc::new(d),
            RowRef::Shared(a) => a,
        }
    }
}

/// Queries currently executing (any execute_* entry point). The
/// maintenance tick sheds non-durability work while this is non-zero —
/// queries never queue behind compaction/snapshot I/O. Best-effort
/// signal (walk/aggregation paths also count via the same guard).
static QUERIES_INFLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Current in-flight query count (see above).
pub fn queries_inflight() -> usize {
    QUERIES_INFLIGHT.load(std::sync::atomic::Ordering::Relaxed)
}

/// RAII bump for the in-flight counter — covers every return path.
struct InflightGuard;
impl InflightGuard {
    fn take() -> Self {
        QUERIES_INFLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}
impl Drop for InflightGuard {
    fn drop(&mut self) {
        QUERIES_INFLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

use crate::index::index_key::decode_scalar_as_f64;

pub struct ParallelQueryExecutor {
    workers: usize,
}

/// The residual lane's per-page filter context (#399 P2).
///
/// One page, one context: the optimized plan, the compiled comparison keys
/// and the projection prefixes are computed once and shared by every worker.
struct ResidualCtx<'a> {
    optimized: &'a QueryPlan,
    keys: &'a crate::query::match_key::MatchKeys,
    proj_prefixes: Vec<&'a str>,
    // The storage the chunk's pointers live in. The workers read the
    // candidates' bytes through it (#399 P2b): the read is a cache miss per
    // candidate, and the serial walk must not pay it.
    storage: &'a StorageEngine,
    workers: usize,
    offset: usize,
    limit: usize,
}

impl<'a> ResidualCtx<'a> {
    /// The first chunk: small, so a tiny page does not pay for a big one.
    const FIRST_CHUNK_ROWS: usize = 32;

    /// The largest chunk: the parallel dispatch is amortised over it.
    const MAX_CHUNK_ROWS: usize = 1024;

    /// The smallest chunk worth a parallel dispatch. Below it the dispatch
    /// costs more than the filter work it would spread.
    const PAR_MIN_ROWS: usize = 256;

    /// The next chunk's row count, from the selectivity the last chunk showed.
    ///
    /// A sparse page needs many candidates per winner, a dense one few: the
    /// next chunk is sized from the observed rate, so the walk stops close to
    /// the limit instead of over-scanning a fixed block (a 1-row page must not
    /// pay for 500 candidates) or stopping short.
    fn next_chunk_rows(found: usize, candidates: usize, need: usize) -> (usize, bool) {
        if found == 0 || need == 0 {
            return (Self::MAX_CHUNK_ROWS, false);
        }
        // The candidates the remaining winners need, at the observed rate.
        let est = need.saturating_mul(candidates) / found;
        let rows = est.clamp(Self::FIRST_CHUNK_ROWS, Self::MAX_CHUNK_ROWS);
        // The page ends inside this chunk when the estimate fits in it: that
        // chunk is filtered sequentially, so it stops exactly at the limit.
        (rows, est <= Self::MAX_CHUNK_ROWS)
    }

    /// Filter one chunk of candidates and append the winners.
    ///
    /// The chunk is filtered in parallel when it is big enough to pay for the
    /// dispatch. `filter_map` keeps the chunk's order, so the page is
    /// row-for-row identical to the sequential lane's.
    ///
    /// #577: the MATCH and the BUILD are two steps. The rows the offset
    /// rejects are matched (the walk must know that they match) but never
    /// built: the rejected prefix costs the scan, not the decode.
    ///
    /// The candidate's pointer and bytes are resolved by the worker that
    /// filters it, not by the serial walk: both are per-candidate work the
    /// filter needs anyway, and the walk is the lane's serial path
    /// (#399 P2b, #399 P2c).
    ///
    /// `exact` stops the filter at the limit (the page's last winner), so the
    /// walk visits no candidate the sequential lane would not have visited.
    /// Returns the number of matches the chunk found (the selectivity probe).
    fn flush<T: Send>(
        &self,
        chunk: &[(&str, Option<&Pointer>)],
        out: &mut Vec<(String, T)>,
        matched: &mut usize,
        exact: bool,
        matches: &(impl Fn(&str, &[u8]) -> bool + Sync),
        build: &(impl Fn(&str, &[u8]) -> Option<T> + Sync),
    ) -> usize {
        if !exact && self.workers > 1 && chunk.len() >= Self::PAR_MIN_ROWS {
            RESIDUAL_PARALLEL_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // The match runs over the whole chunk in parallel; the build runs
            // only for the rows the page keeps.
            let hits: Vec<bool> = chunk
                .par_iter()
                .map(|row| self.match_row(row, matches))
                .collect();
            let room = self.limit.saturating_sub(out.len());
            let mut page: Vec<usize> = Vec::new();
            let mut found = 0usize;
            for (i, hit) in hits.iter().enumerate() {
                if !hit {
                    continue;
                }
                found += 1;
                if *matched < self.offset {
                    // The rejected prefix: counted, never built (#577).
                    *matched += 1;
                    continue;
                }
                page.push(i);
                if page.len() >= room {
                    break;
                }
            }
            let winners: Vec<Option<(String, T)>> = page
                .par_iter()
                .map(|i| {
                    self.build_row(&chunk[*i], build)
                        .map(|value| (chunk[*i].0.to_string(), value))
                })
                .collect();
            for winner in winners.into_iter().flatten() {
                *matched += 1;
                out.push(winner);
            }
            return found;
        }
        // The sequential path stops at the limit: no candidate is visited that
        // the sequential lane would not have visited.
        let mut found = 0usize;
        for row in chunk {
            if !self.match_row(row, matches) {
                continue;
            }
            found += 1;
            if *matched < self.offset {
                // The rejected prefix: counted, never built (#577).
                *matched += 1;
                continue;
            }
            let Some(value) = self.build_row(row, build) else {
                continue;
            };
            *matched += 1;
            out.push((row.0.to_string(), value));
            if out.len() >= self.limit {
                break;
            }
        }
        found
    }

    /// The match step: resolve the pointer, read the bytes and decide the
    /// match. A row whose bytes cannot be read is dropped (never counted).
    fn match_row(
        &self,
        row: &(&str, Option<&Pointer>),
        matches: &(impl Fn(&str, &[u8]) -> bool + Sync),
    ) -> bool {
        let Some(bytes) = self.read_row(row) else {
            return false;
        };
        matches(row.0, &bytes)
    }

    /// The build step: the winner of a row the page keeps. `None` when the
    /// winner cannot be built (the row is dropped, never counted).
    fn build_row<T>(
        &self,
        row: &(&str, Option<&Pointer>),
        build: &(impl Fn(&str, &[u8]) -> Option<T> + Sync),
    ) -> Option<T> {
        let bytes = self.read_row(row)?;
        let value = build(row.0, &bytes)?;
        RESIDUAL_BUILT_ROWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(value)
    }

    /// The row's bytes: the pointer the scan handed over, or the primary
    /// index lookup for the arms whose source only knows the doc id
    /// (#399 P2c).
    fn read_row(&self, row: &(&str, Option<&Pointer>)) -> Option<std::sync::Arc<Vec<u8>>> {
        let ptr: &Pointer = match row.1 {
            Some(p) => p,
            None => self.storage.index.get(row.0)?,
        };
        self.storage.read_pointer_shared(ptr).ok().flatten()
    }
}

/// One ORDER BY slot, resolved per direction at compare time.
/// `Field(None)` = missing (sorts below every value — same as the full
/// sort's `Option` compare).
#[derive(Debug, Clone, PartialEq, Eq)]
enum TopKey {
    Id,
    Time(i64),
    Field(Option<Value>),
}

/// Heap candidate: owned sort keys + scan position + identity. The pointer
/// is re-read at fetch (never compared).
struct TopEntry {
    keys: Vec<TopKey>,
    seq: usize,
    id: String,
    ptr: Pointer,
}

/// Heap item borrows the order spec (directions live in the plan).
struct TopItem<'a> {
    entry: TopEntry,
    orders: &'a [OrderBy],
}

impl<'a> PartialEq for TopItem<'a> {
    fn eq(&self, other: &Self) -> bool {
        cmp_top(&self.entry, &other.entry, self.orders) == std::cmp::Ordering::Equal
    }
}
impl<'a> Eq for TopItem<'a> {}
impl<'a> PartialOrd for TopItem<'a> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<'a> Ord for TopItem<'a> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        cmp_top(&self.entry, &other.entry, self.orders)
    }
}

/// The phase-6 comparator, factored for the heap: per-slot direction, then
/// scan-seq (a stable sort over scan order is exactly (keys…, input-seq),
/// so this reproduces the legacy page bit-for-bit, ties included).
fn cmp_top(a: &TopEntry, b: &TopEntry, orders: &[OrderBy]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    for (o, (ka, kb)) in orders.iter().zip(a.keys.iter().zip(b.keys.iter())) {
        let cmp = match (o.field.as_str(), ka, kb) {
            ("id", _, _) => a.id.cmp(&b.id),
            ("_time", TopKey::Time(x), TopKey::Time(y)) => x.cmp(y),
            (_, TopKey::Field(x), TopKey::Field(y)) => x.cmp(y),
            // Unreachable: keys are built from this same spec. Equal keeps
            // the heap total without inventing order.
            _ => Ordering::Equal,
        };
        if cmp != Ordering::Equal {
            return if o.ascending { cmp } else { cmp.reverse() };
        }
    }
    a.seq.cmp(&b.seq)
}

/// Pull one ORDER BY slot per doc from the view: header time, id compare
/// needs nothing, fields decode a single value (never the whole doc).
fn top_keys(view: &HakoDocView, orders: &[OrderBy]) -> Vec<TopKey> {
    orders
        .iter()
        .map(|o| match o.field.as_str() {
            "id" => TopKey::Id,
            "_time" => TopKey::Time(view._time),
            // Dotted ORDER BY (hakodb#71 F2): nested walk off the raw
            // view, Map-only descent, fail-closed absent.
            f if f.contains('.') => TopKey::Field(view.get_path(f)),
            f => TopKey::Field(
                view.iter()
                    .find(|(k, _, _)| *k == f)
                    .and_then(|(_, tag, data)| {
                        crate::document::hako_doc::decode_value(tag, data)
                    }),
            ),
        })
        .collect()
}

/// The ORDER BY value of a projected row (#467): the flat field, or the
/// nested value under a dotted path. The row carries the top-level field
/// (`profile`), so a dotted path descends into it - Map-only, like
/// `HakoDoc::get_path`.
fn projected_order_value<'a>(
    fields: &'a [(String, Value)],
    path: &str,
) -> Option<&'a Value> {
    let (top, rest) = match path.split_once('.') {
        Some((top, rest)) => (top, Some(rest)),
        None => (path, None),
    };
    let value = fields.iter().find(|(k, _)| k.as_str() == top).map(|(_, v)| v)?;
    match rest {
        Some(rest) => crate::document::value::value_at_path(value, rest),
        None => Some(value),
    }
}

/// The per-query setup of a covering read (hakodb#388).
struct CoveringScan<'a> {
    def: &'a crate::index::composite::definition::CompositeIndexDefinition,
    /// The composite's field indexes to decode, ascending.
    wanted: Vec<usize>,
    /// For each result field (document order), the slot of its value in the
    /// decoded values.
    slot_of_field: Vec<usize>,
    /// The result field names, interned once per query (not per row).
    names: Vec<Arc<str>>,
    /// The projection prefixes, for the per-row fallback.
    prefixes: Vec<&'a str>,
}

impl ParallelQueryExecutor {
    /// True when an empty exact-key index result may hide cross-type
    /// matches: an Eq filter whose value has a numeric twin (bare Int /
    /// Float, or a string that parses as one). Mirrors the planner's
    /// ambiguous class — the sweep fallback only fires for these, and
    /// only on empty, so same-type point lookups never pay it.
    fn index_may_hide_xtype(plan: &QueryPlan) -> bool {
        if !matches!(
            plan.scan,
            ScanType::SecondaryIndex { .. }
                | ScanType::CompositeIndex { .. }
                | ScanType::CompositeIndexRange { .. }
                | ScanType::UnionIndex { .. }
        ) {
            return false;
        }
        if !plan.or_groups.is_empty() {
            return false;
        }
        use crate::query::filter::Operator;
        plan.filters.iter().any(|f| {
            matches!(f.op, Operator::Eq)
                && match &f.value {
                    Value::Int(_) | Value::Float(_) => true,
                    Value::String(s) => s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok(),
                    _ => false,
                }
        })
    }

    /// Shared fast-lane gate for the raw/walk entry points: they never decode
    /// to match or sort, so unsatisfied filters/ordering are a loud error,
    /// not a silent sweep. One message (keeps the `"index-satisfied"`
    /// contract asserted by `cursor_parity`, one literal in rodata).
    #[inline]
    fn check_index_satisfied(plan: &QueryPlan) -> Result<()> {
        use crate::error::HakoError;
        // hakodb#71 F3: elemMatch clauses are decode-time passes — raw
        // bytes carry no element verdict, so refuse loudly instead of
        // silently returning every row.
        // Issue #503: the negated groups are decode-time passes too — no
        // index can answer a NOT.
        if !plan.elem_match.is_empty() || !plan.not_groups.is_empty() {
            return Err(HakoError::QueryError(
                "query requires index-satisfied filters (decode to match)".into(),
            ));
        }
        if (!plan.filters.is_empty() || !plan.or_groups.is_empty())
            && !plan.filters_satisfied_by_index
        {
            return Err(HakoError::QueryError(
                "query requires index-satisfied filters (decode to match)".into(),
            ));
        }
        if !plan.order_by_satisfied && !plan.order_by.is_empty() {
            return Err(HakoError::QueryError(
                "query requires index-satisfied ordering (decode to sort)".into(),
            ));
        }
        Ok(())
    }

    /// True when **every row the scan yields is a match**: the index
    /// answered every predicate and no matcher pass rides the plan.
    ///
    /// The offset may then skip the scan's own prefix (the deep-offset fast
    /// path). A residual matcher (a `NOT` group, an `elemMatch`) makes the
    /// scan yield **candidates**, so the offset must cut over the **matches**
    /// instead - the scan may not skip anything (#553).
    fn scan_rows_are_matches(plan: &QueryPlan) -> bool {
        plan.filters_satisfied_by_index
            && plan.or_groups.is_empty()
            && plan.elem_match.is_empty()
            && plan.not_groups.is_empty()
    }

    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
        }
    }

    fn check_cancel(cancel: Option<&CancelToken>) -> Result<()> {
        match cancel {
            Some(token) => token.check(),
            None => Ok(()),
        }
    }

    /// True when a secondary index range matches no key.
    ///
    /// The bounds are compared in the VALUE domain (#472 for the secondary
    /// index, #473 for the composite), so an inverted range (a filter that
    /// cannot match: `x >= 10 AND x <= -10`) reaches the map as
    /// `start > end` - which panics the BTreeMap. The range matches no
    /// row, so it is answered as the empty range. The `start_at(v)` +
    /// `end_before(v)` pair is the same shape (the map rejects an inclusive
    /// start against an exclusive end of the same value).
    fn range_is_empty<T: Ord>(
        start: &std::ops::Bound<T>,
        end: &std::ops::Bound<T>,
    ) -> bool {
        let (std::ops::Bound::Included(s) | std::ops::Bound::Excluded(s), std::ops::Bound::Included(e) | std::ops::Bound::Excluded(e)) =
            (start, end)
        else {
            return false;
        };
        match s.cmp(e) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => {
                matches!(
                    (start, end),
                    (std::ops::Bound::Included(_), std::ops::Bound::Excluded(_))
                )
            }
            std::cmp::Ordering::Less => false,
        }
    }

    pub fn execute(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: QueryPlan,
    ) -> Result<Vec<(String, HakoDoc)>> {
        Ok(self
            .execute_with_cancel(storage_arc, Some(indexes), plan, None, None)?
            .into_iter()
            .map(|(id, row)| (id, row.into_doc()))
            .collect())
    }

    /// [`Self::execute`] with cooperative cancellation. The optional token
    /// is checked at scan-row and fetch checkpoints; a cancelled scan
    /// returns `HakoError::Cancelled` without running the write side.
    /// `row_cache` opts index-satisfied page queries into the engine's
    /// query row cache (`Some(self)` from `Hako::query_with_cancel`); the
    /// probe contract is the point read's — version read, then exact match.
    ///
    /// #511: `indexes` is optional. A plan that cannot touch the index (the
    /// not-ready fallback: a storage walk) runs WITHOUT the global
    /// IndexManager lock - the index worker holds that lock while it
    /// applies a pending op, and a query that does not read the index must
    /// not wait for it.
    pub(crate) fn execute_with_cancel(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: Option<&IndexManager>,
        mut plan: QueryPlan,
        cancel: Option<&CancelToken>,
        row_cache: Option<&crate::engine::engine::Hako>,
    ) -> Result<Vec<(String, RowRef)>> {
        let _inflight = InflightGuard::take();
        Self::check_cancel(cancel)?;
        let indexes = match indexes {
            Some(m) => m,
            None => {
                // Fail closed, LOUDLY: without the manager the plan must not
                // claim an index-backed scan. A storage sweep would answer a
                // DIFFERENT query - the index scan carries the cursor bounds
                // in its range and the vector plan carries the `Near`
                // predicate - so refusing beats returning the wrong rows.
                if Self::plan_needs_index(&plan) {
                    return Err(crate::error::HakoError::QueryError(
                        "an index-backed plan cannot run without the index manager".into(),
                    ));
                }
                NO_INDEXES.get_or_init(IndexManager::default)
            }
        };
        // #482: a plan that applies the cursor window itself cannot
        // truncate the scan early: the window can exclude an arbitrary
        // prefix of the scan's rows (the page would come up short).
        if plan.cursor_window.is_some() {
            plan.scan_limit = None;
        }
        // Fused residual-filter page path.
        //
        // Eligible only when the scan is the whole ordered stream (no page was
        // pushed into it), the predicates are not already index-satisfied, and
        // every predicate has a canonical byte key. Then one walk suffices:
        // test bytes, count matches, apply offset, decode the page winners.
        // Everything else falls through to the unchanged pipeline below.
        if !plan.raw && Self::residual_filter_eligible(&plan) {
            if let Some(page) =
                self.execute_scan_filter_decode(storage_arc.clone(), indexes, &plan, cancel)?
            {
                return Ok(page);
            }
        }
        // Offset pushdown: for order-satisfied, index-satisfied bounded range
        // scans, skip the offset while walking the range so only page pointers
        // are cloned. All other scans keep the historical post-skip contract.
        // #553: the SortedKeys scan applies the offset inside its own walk
        // (over the RAW rows). That is the same offset only when every
        // scanned row is a match: a residual matcher (a NOT group, an
        // elemMatch) makes the scan yield candidates, and the offset must cut
        // over the MATCHES instead.
        let mut offset_to_apply_later = match plan.scan {
            ScanType::SortedKeys { .. } if !Self::scan_rows_are_matches(&plan) => {
                plan.offset.unwrap_or(0)
            }
            ScanType::SortedKeys { .. } => 0,
            _ => plan.offset.unwrap_or(0),
        };
        let can_push_offset = offset_to_apply_later > 0
            && (plan.order_by.is_empty() || plan.order_by_satisfied)
            && plan.filters_satisfied_by_index
            && plan.or_groups.is_empty()
            && plan.elem_match.is_empty()
            && plan.not_groups.is_empty()
            && !plan.has_cursor_bounds
            && matches!(
                plan.scan,
                ScanType::SecondaryIndexRange { .. } | ScanType::CompositeIndexRange { .. }
            );
        if can_push_offset {
            offset_to_apply_later = 0;
        }

        // Stream TopN directly from the scan source for the order-unsatisfied
        // bounded shape. Materialising every (doc_id, Pointer) before the heap
        // costs N String allocations even though at most limit+offset survive.
        {
            let storage = storage_arc.read().unwrap();
            let topn_stream = !plan.order_by.is_empty()
                && !plan.order_by_satisfied
                && !plan.has_cursor_bounds
                && plan.scan_limit.is_none()
                && Self::residual_scan_supported(&plan.scan)
                && matches!(plan.limit, Some(l) if l < storage.index.len());
            drop(storage);
            if topn_stream {
                return Ok(self
                    .execute_topn(storage_arc, indexes, &plan, None, cancel)?
                    .into_iter()
                    .map(|(id, doc)| (id, RowRef::Owned(doc)))
                    .collect());
            }
        }

        // Covering read (hakodb#388): a composite scan whose fields cover the
        // result answers from the index bytes — the document body is never
        // walked. `None` means "not a covering shape" — the pointer path
        // below runs unchanged.
        {
            let skip_in_scan = if can_push_offset { plan.offset.unwrap_or(0) } else { 0 };
            let max_ids = plan
                .scan_limit
                .map(|l| if can_push_offset { l.saturating_sub(skip_in_scan) } else { l })
                .unwrap_or(usize::MAX);
            if let Some(mut rows) =
                self.execute_covering_scan(&storage_arc, indexes, &plan, skip_in_scan, max_ids)
            {
                // An empty exact-key result may hide cross-type matches (a
                // stored Int against a String filter) — the pointer path
                // redoes the scan as a verified sweep. Fall through to it: a
                // projected query must not return fewer rows than the same
                // query without the projection.
                let may_hide_xtype = rows.is_empty() && Self::index_may_hide_xtype(&plan);
                if !may_hide_xtype {
                    if offset_to_apply_later > 0 {
                        rows.drain(..offset_to_apply_later);
                    }
                    if let Some(limit) = plan.limit {
                        rows.truncate(limit);
                    }
                    return Ok(rows
                        .into_iter()
                        .map(|(id, doc)| (id, RowRef::Owned(doc)))
                        .collect());
                }
            }
        }

        // 1. PHASE 1: INDEX SCAN
        // Fetch physical pointers from the RAM Index
        let mut keys_from_index = {
            // ponytail: lock-wait sample — query scans blocked here are
            // queued behind the writer (same mixed r/w signal as get).
            let t_lock = std::time::Instant::now();
            let storage = storage_arc.read().unwrap();
            crate::engine::engine::LOCK_STATS.read_wait_ns.fetch_add(t_lock.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            crate::engine::engine::LOCK_STATS.read_acqs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.execute_single_scan(
                &storage,
                indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                plan.offset,
                can_push_offset,
            )?
        };

        if keys_from_index.is_empty() && Self::index_may_hide_xtype(&plan) {
            // Exact-key index buckets miss cross-type values (stored Int
            // vs String filter) while the semantic compare would hit —
            // the DHP `passw` hole. The planner routes ambiguous values
            // to unions, but float textual forms, stale entries, or a
            // planner miss can still land here empty. Redo as a full
            // sweep WITH verification (flip the trust flag: the sweep
            // must re-check, the index proved nothing). Only the
            // ambiguous class pays this, and only when empty — same-type
            // misses keep index speed. (Partial hits with hidden
            // spellings never reach here: the planner fails closed
            // on the field flags before any index claim, #526.)
            // No limit pushdown on the redo
            // (verification may drop rows); downstream truncates.
            let storage = storage_arc.read().unwrap();
            keys_from_index = self.execute_single_scan(
                &storage,
                indexes,
                &plan,
                &ScanType::FullCollection,
                None,
                plan.offset,
                false,
            )?;
            plan.scan = ScanType::FullCollection;
            plan.filters_satisfied_by_index = false;
        }

        Self::check_cancel(cancel)?;

        if keys_from_index.is_empty() {
            return Ok(Vec::new());
        }

        // 2. PHASE 2: Limit / Offset

        let doc_count = keys_from_index.len();

        // --- TOPN FAST LANE: unsatisfied ORDER BY + LIMIT, no cursor bounds.
        // Full scans used to decode every doc + full sort + truncate (~10ms
        // per 2000 docs). The heap keeps limit+offset candidates by sort
        // keys pulled from views (no full decode); only the final page
        // decodes. Cursor shapes keep the legacy path (bounds need the
        // contract predicate; the gateway post-filters them anyway).
        // Guard: limit >= scanned rows means no eviction is possible — the
        // heap would be pure overhead, so those keep the legacy full sort
        // (deep offsets with small limits still qualify: skipping is cheap,
        // decoding the skipped prefix is not).
        let topn = !plan.order_by.is_empty()
            && !plan.order_by_satisfied
            && !plan.has_cursor_bounds
            && matches!(plan.limit, Some(l) if l < keys_from_index.len());
        if topn {
            return Ok(self
                .execute_topn(storage_arc, indexes, &plan, Some(keys_from_index), cancel)?
                .into_iter()
                .map(|(id, doc)| (id, RowRef::Owned(doc)))
                .collect());
        }

        // --- EARLY TERMINATION (issue #22): unordered (or order-satisfied)
        // scans with bounded need stop at the page. Output-identical to
        // full scan + truncate (scan-order prefix); cursor-bounded shapes
        // keep the legacy full path (post-filters could drop rows).
        let early_need: Option<usize> = match (
            plan.limit,
            plan.order_by.is_empty() || plan.order_by_satisfied,
            plan.has_cursor_bounds,
        ) {
            (Some(l), true, false) => Some(l + plan.offset.unwrap_or(0)),
            _ => None,
        };

        // --- THE FAST PATH: satisfied scans skip the heavy machinery ---
        // Bypasses physical sorting, String re-clones, rayon dispatch, and
        // HashMap recreation overhead. Small queries always qualify
        // (<= 250 rows); satisfied scans up to the sequential cap decode in
        // scan order (that IS the result); bigger satisfied scans go
        // parallel below. Unordered/unfiltered shapes keep the general path.
        // ponytail: 2000 rows x ~1us decode ~= 2ms — past that, rayon earns
        // its dispatch. Typical pages (<= 1000) stay sequential.
        const SATISFIED_SEQUENTIAL_CAP: usize = 2000;
        if doc_count <= 250
            || ((plan.order_by_satisfied && plan.filters_satisfied_by_index)
                && doc_count <= SATISFIED_SEQUENTIAL_CAP)
        {
            let storage_guard = storage_arc.read().unwrap();
            let blob_manager = storage_guard.blob_manager.as_ref();
            // #513: the plan is used as it is - `prepare_optimized_plan` is a
            // plain copy since #521, and copying it per query allocated the
            // plan's vectors and strings again.
            let mut results = Vec::with_capacity(doc_count);

            // ponytail: shared decode helper for both byte sources below.
            // Decodes skeletons ONLY — blob inflation happens once below,
            // concurrently across all rows (positional blob reads are
            // thread-safe). With plan.defer_blobs the placeholders are
            // returned as-is; resolve later per doc if needed.
            let defer = plan.defer_blobs;
            // Row cache (Q1, #142): small index-satisfied pages of full
            // (non-projected, non-deferred) documents ride the point-read
            // contract. Hit replaces the byte fetch + decode with one deep
            // clone; a miss populates while the page budget lasts and only
            // for link-free rows (the par-inflate pass below must see the
            // same skeleton the cache would serve). Big scans keep the
            // cache off — residency effects on Scan_fwd(all) measured in
            // the study — and matcher/filtered rows never qualify.
            let hako = row_cache.filter(|_| {
                doc_count <= 250
                    && plan.filters_satisfied_by_index
                    && !defer
                    && plan.projection.is_empty()
            });
            let collection = plan.collection.as_str();
            // Populate budget: the page the query returns (limit+offset), at
            // most 250. Unbounded small scans use the scan itself.
            let cache_budget = std::cell::Cell::new(early_need.unwrap_or(250).min(250));
            let proj_prefixes = crate::document::value::projection_prefixes(&plan.projection);
            let push_row =
                |id: String,
                 bytes: &[u8],
                 populate: Option<(&crate::engine::engine::Hako, u64)>,
                 results: &mut Vec<(String, RowRef)>| {
                    if !plan.projection.is_empty() {
                        // issue #234: selective decode; row cache is gated off for projections.
                        if let Some(doc) = crate::query::executor::worker::unified_match_projected_doc(&id, bytes, &plan, &proj_prefixes, &mut crate::query::executor::worker::BlobCtx::new(blob_manager)) {
                            results.push((id, RowRef::Owned(doc)));
                        }
                    } else if plan.filters_satisfied_by_index {
                        if let Some(doc) = HakoDoc::decode(bytes) {
                            if let Some((hk, ver)) = populate {
                                if !crate::query::executor::worker::doc_has_links(&doc) {
                                    hk.row_cache_insert(collection, &id, ver, &doc);
                                }
                            }
                            results.push((id, RowRef::Owned(doc)));
                        }
                    } else if let Some(doc) = crate::query::executor::worker::unified_match_decode(&id, bytes, &plan, &mut crate::query::executor::worker::BlobCtx::new(blob_manager)) {
                        results.push((id, RowRef::Owned(doc)));
                    }
                };

            for (id, ptr) in keys_from_index {
                Self::check_cancel(cancel)?;
                // Row-cache probe first: a hit linearizes at the version
                // check (same as get_arc) and skips the storage read and
                // the decode entirely — the shared Arc leaves the cache
                // untouched (zero-copy row, Q3). A miss remembers the
                // version so the decode below can populate under it.
                let mut populate = None;
                if let Some(hk) = hako {
                    if let Some(ver) = hk.current_version(&id) {
                        if let Some(cached) = hk.probe_row_cache(collection, &id, ver) {
                            results.push((id, RowRef::Shared(cached)));
                            continue;
                        }
                        if cache_budget.get() > 0 {
                            cache_budget.set(cache_budget.get() - 1);
                            populate = Some((hk, ver));
                        }
                    }
                }
                // ponytail: Inlined bytes are Arc-shared — decode borrows the
                // shared buffer instead of cloning ~1KB per row. The owned Arc
                // keeps the buffer alive, so no guard lifetime is involved.
                match ptr {
                    Pointer::Inlined(shared) => push_row(id, &shared, populate, &mut results),
                    other => {
                        // ponytail: shared read (see Inlined arm above).
                        if let Ok(Some(bytes)) = storage_guard.read_pointer_shared(&other) {
                            push_row(id, &bytes, populate, &mut results);
                        }
                    }
                }
                // Early termination: the page is full (see above for why
                // the prefix is output-identical). With offset pushed into
                // the range walk, only `limit` winners reach this loop.
                let stop_at = if can_push_offset {
                    plan.limit.unwrap_or(usize::MAX)
                } else {
                    early_need.unwrap_or(usize::MAX)
                };
                if results.len() >= stop_at {
                    break;
                }
            }

            Self::check_cancel(cancel)?;
            // ponytail: parallel blob inflation. Skeletons are all decoded
            // above; resolve every BlobLink concurrently (positional preads
            // are thread-safe, no shared state). Sequential 20x50KB disk
            // reads serialize on I/O latency; concurrent reads queue in the
            // OS. Link-free results (the common small-doc case) skip the
            // pass via one branchy scan — no rayon dispatch, no per-doc
            // overhead, same speed as before.
            if !defer {
                if let Some(bm) = blob_manager {
                    use rayon::prelude::*;
                    use crate::query::executor::worker::{doc_has_links, inflate_blobs};
                    // Shared rows are link-free by the populate gate; only
                    // owned rows can carry links (and they mutate in place —
                    // no Arc::make_mut, no COW copy).
                    if results.iter().any(|(_, row)| matches!(row, RowRef::Owned(d) if doc_has_links(d))) {
                        results.par_iter_mut().for_each(|(_, row)| {
                            if let RowRef::Owned(doc) = row {
                                let _ = inflate_blobs(doc, bm);
                            }
                        });
                    }
                }
            }

            // 6. PHASE 6: FINAL SORTING & SLICING
            Self::check_cancel(cancel)?;
            // #482: the cursor window, applied before the sort: the window
            // lives in the ORDER BY key space, so the rows it drops are the
            // same whether it runs before or after the sort.
            if let Some(window) = &plan.cursor_window {
                window.apply(&plan.order_by, &mut results, |field, id, row| {
                    let doc = row.doc();
                    match field {
                        "id" => crate::document::value::Value::String(id.clone()),
                        "_time" => crate::document::value::Value::Int(doc._time),
                        _ => doc.get_path(field).cloned().unwrap_or(crate::document::value::Value::Null),
                    }
                });
            }
            if !plan.order_by_satisfied && !plan.order_by.is_empty() {
                results.sort_by(|(id_a, row_a), (id_b, row_b)| {
                    let (doc_a, doc_b) = (row_a.doc(), row_b.doc());
                    for order in &plan.order_by {
                        let cmp = match order.field.as_str() {
                            "id" => id_a.cmp(id_b),
                            "_time" => doc_a._time.cmp(&doc_b._time),
                            _ => doc_a.get_path(&order.field).cmp(&doc_b.get_path(&order.field)),
                        };
                        if cmp != std::cmp::Ordering::Equal {
                            return if order.ascending { cmp } else { cmp.reverse() };
                        }
                    }
                    std::cmp::Ordering::Equal
                });
            }

            if offset_to_apply_later > 0 {
                results = results.into_iter().skip(offset_to_apply_later).collect();
            }
            if let Some(limit) = plan.limit {
                results.truncate(limit);
            }

            return Ok(results);
        }

        // Large satisfied scans (> SEQUENTIAL cap below): same skip-the-
        // machinery deal, but decode in parallel. Staged as (id, shared
        // bytes) under one guard, then order-preserving par-decode — no
        // String re-clones, no restore-order map. Without this, big
        // satisfied scans would fall into phases 3-6 and regress vs the
        // old rayon path they used to take.
        if plan.order_by_satisfied && plan.filters_satisfied_by_index {
            return Ok(self
                .execute_satisfied_parallel(
                    storage_arc,
                    indexes,
                    plan,
                    keys_from_index,
                    cancel,
                )?
                .into_iter()
                .map(|(id, doc)| (id, RowRef::Owned(doc)))
                .collect());
        }

        // 3. PHASE 3: PHYSICAL SORT (The "Sweep" optimization)
        // Record logical position to restore order later
        let mut work_items: Vec<(usize, String, Pointer)> = keys_from_index
            .into_iter()
            .enumerate()
            .map(|(i, (k, v))| (i, k, v))
            .collect();

        // Sort by file offset to ensure sequential disk reads (minimizes seek time)
        work_items.sort_by_key(|(_, _, ptr)| match ptr {
            Pointer::Segment { offset, .. } => *offset,
            Pointer::Blob { offset, .. } => *offset,
            Pointer::Inlined(_) | Pointer::BlobPending(_) | Pointer::BlobPendingData { .. } => 0,
            _ => 0,
        });

        let mut docs_to_fetch: Vec<(String, Pointer)> = work_items
            .iter()
            .map(|(_, k, p)| (k.clone(), p.clone()))
            .collect();

        // Early-termination probe (issue #22): unordered (or order-
        // satisfied), bounded need, no cursor bounds → scan the first
        // PROBE_ROWS sequentially. A full page here skips the parallel
        // machinery below entirely; otherwise the remainder proceeds
        // normally and merges in scan order. Output-identical either
        // way (scan-order prefix); bounded regret when sparse (one
        // sequential probe window, then full parallelism as today).
        const PROBE_ROWS: usize = 2000;
        Self::check_cancel(cancel)?;
        let mut probe_results: Vec<(String, HakoDoc)> = Vec::new();
        if let Some(need) = early_need {
            if need < docs_to_fetch.len() {
                let probe_len = PROBE_ROWS.min(docs_to_fetch.len());
                let probe_rows: Vec<(String, Pointer)> =
                    docs_to_fetch.drain(..probe_len).collect();
                probe_results = run_task(QueryTask {
                    docs: probe_rows,
                    plan: plan.clone(),
                    storage: Some(storage_arc.clone()),
                });
            }
        }

        // 4. PHASE 4: ADAPTIVE WORKER DISPATCH
        Self::check_cancel(cancel)?;
        // Probe already full: drop the remainder, the page is complete.
        if let Some(need) = early_need {
            if probe_results.len() >= need {
                docs_to_fetch.clear();
            }
        }
        let doc_count = docs_to_fetch.len();

        // Decide how many workers to use based on result set density
        // Threshold: 1 worker per 150 documents, capped by global config.
        let target_workers = match doc_count {
            0..=150 => 1,      // Small set: Stay on current thread (Fairness to Get)
            151..=500 => 2,    // Medium: Parallelize across 2 cores
            _ => self.workers, // Large: Full system power
        }
        .min(self.workers)
        .max(1);

        let tasks = shard_tasks(
            docs_to_fetch,
            target_workers,
            plan.clone(),
            Some(storage_arc.clone()),
        );

        let processed_docs: Vec<(String, HakoDoc)> = if target_workers == 1 {
            // SHORT-CIRCUIT: Avoid Rayon task-scheduling overhead for small results.
            // This ensures a query for 50 docs is as fast as 50 individual Get calls.
            let mut out = Vec::new();
            for task in tasks {
                Self::check_cancel(cancel)?;
                out.extend(run_task(task));
            }
            out
        } else {
            // PARALLEL PATH: Use full CPU power for heavy workloads
            let out = tasks
                .into_par_iter()
                .flat_map(run_task)
                .collect();
            Self::check_cancel(cancel)?;
            out
        };

        // 5. PHASE 5: LOGICAL ORDER RESTORATION
        // ponytail: single-worker output is already in work_items order
        // (tasks stay ordered, flat_map preserves) — the HashMap round-trip
        // below (2 hashes/row) only exists for parallel completion order.
        let mut results: Vec<(String, HakoDoc)> = if target_workers == 1 {
            processed_docs
        } else {
            let mut processed_map: HashMap<String, HakoDoc> = processed_docs.into_iter().collect();
            let mut ordered_results = Vec::with_capacity(doc_count);

            for (original_pos, key, _) in work_items {
                if let Some(doc) = processed_map.remove(&key) {
                    ordered_results.push((original_pos, key, doc));
                }
            }

            // Restore the order provided by the index (or original insertion order)
            ordered_results.sort_by_key(|(pos, _, _)| *pos);

            ordered_results
                .into_iter()
                .map(|(_, k, d)| (k, d))
                .collect()
        };

        // Probe prefix first (scan order), parallel remainder after —
        // together exactly the scan-order sequence truncation expects.
        if !probe_results.is_empty() {
            let mut combined = std::mem::take(&mut probe_results);
            combined.extend(results);
            results = combined;
        }

        // 6. PHASE 6: FINAL SORTING & SLICING
        Self::check_cancel(cancel)?;
        // #482: the cursor window, applied before the sort (the window
        // lives in the ORDER BY key space).
        if let Some(window) = &plan.cursor_window {
            window.apply(&plan.order_by, &mut results, |field, id, doc| {
                match field {
                    "id" => crate::document::value::Value::String(id.clone()),
                    "_time" => crate::document::value::Value::Int(doc._time),
                    _ => doc.get_path(field).cloned().unwrap_or(crate::document::value::Value::Null),
                }
            });
        }
        // Manual sort if the Index couldn't satisfy the order_by clause
        if !plan.order_by_satisfied && !plan.order_by.is_empty() {
            results.sort_by(|(id_a, doc_a), (id_b, doc_b)| {
                for order in &plan.order_by {
                    let cmp = match order.field.as_str() {
                        "id" => id_a.cmp(id_b),
                        "_time" => doc_a._time.cmp(&doc_b._time),
                    _ => {
                        // Dotted ORDER BY (hakodb#71 F2) rides the fetch
                        // hook; single segments behave like `get`.
                        let av = doc_a.get_path(&order.field);
                        let bv = doc_b.get_path(&order.field);
                        av.cmp(&bv)
                    }
                    };

                    if cmp != std::cmp::Ordering::Equal {
                        return if order.ascending { cmp } else { cmp.reverse() };
                    }
                }
                std::cmp::Ordering::Equal
            });
        }

        // Apply final Offset/Limit for non-indexed queries
        if offset_to_apply_later > 0 {
            results = results.into_iter().skip(offset_to_apply_later).collect();
        }
        if let Some(limit) = plan.limit {
            results.truncate(limit);
        }

        Ok(results
            .into_iter()
            .map(|(id, doc)| (id, RowRef::Owned(doc)))
            .collect())
    }

    /// TopN heap for unsatisfied ORDER BY + LIMIT (see the hook in
    /// [`Self::execute`]). Scan order in, globally-correct top page out:
    ///
    /// - Key-only scan: sort keys come from [`HakoDocView`] (header `_time`,
    ///   id compare, single-field view pull) — never a full decode, except
    ///   the final page. Filter matching is view-based too, or skipped when
    ///   the scan already constrained to matches (same trust as the fast path).
    /// - Exact parity with the legacy full stable sort: the heap orders by
    ///   (keys…, scan-seq), and a stable sort is exactly (keys…, input-seq).
    ///   Same scan order in → identical page out, ties included.
    /// - Corrupt rows (view ok, full decode fails) drop at fetch like the
    ///   legacy paths drop undecodables; offset applies over successes.
    ///   Storage writes validated docs, so this is bitrot-only territory.
    fn execute_topn(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: &QueryPlan,
        keys: Option<Vec<(String, Pointer)>>,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<(String, HakoDoc)>> {
        let limit = plan.limit.unwrap_or(usize::MAX);
        let offset = plan.offset.unwrap_or(0);
        let k = limit.saturating_add(offset);
        TOPN_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if k == 0 {
            return Ok(Vec::new());
        }
        let orders = &plan.order_by;
        // Issue #503: a NOT group is a matcher pass too - the TopN heap may
        // not skip it (the plan is never index-satisfied with a NOT group).
        // Issue #508: an elemMatch clause is a matcher pass for the same
        // reason - the heap may not keep a row the clause rejects.
        let need_match = !plan.filters.is_empty()
            || !plan.or_groups.is_empty()
            || !plan.not_groups.is_empty()
            || !plan.elem_match.is_empty();
        // #444: the index is eventually consistent. While an index update is
        // in flight, the tree can still carry a row's PREVIOUS value, so the
        // row must be re-checked: the materializing scan does it per row (the
        // LiveCheck), the fused walk does it here. The counter is read per
        // row - a write that lands mid-walk flips it.
        let stale = || index_update_in_flight(plan);
        let trust_scan = plan.filters_satisfied_by_index;
        // Compile once per page. The cached matcher uses thread-local scratch
        // instead of allocating two Vecs per candidate; non-byte-safe shapes
        // keep the generic matcher.
        let match_keys = crate::query::match_key::MatchKeys::compile_fast_eq(&plan.filters);
        // #532: the guard moves above the closure so the matcher lanes can
        // resolve blob links to their bytes (it was acquired just below).
        let storage = storage_arc.read().unwrap();
        let filter_match = |id: &str, bytes: &[u8]| -> bool {
            if !need_match || (trust_scan && !stale()) {
                return true;
            }
            match match_keys.as_ref() {
                Some(keys) => crate::query::executor::worker::matches_filters_view_cached(
                    id, bytes, plan, keys, false, &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()),
                ),
                None => matches_filters_view(id, bytes, plan, &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref())),
            }
        };
        // Max-heap of the K best so far: peek is the worst kept; a better
        // arrival evicts it. (NOT Reverse: that would peak the best and
        // freeze the heap on the first K scanned.)
        let mut heap: BinaryHeap<TopItem> = BinaryHeap::new();
        if let Some(keys) = keys {
            for (seq, (id, ptr)) in keys.iter().enumerate() {
                Self::check_cancel(cancel)?;
                let Some(shared) = storage.read_pointer_shared(ptr)? else { continue };
                let bytes: &[u8] = &shared;
                let Some(view) = HakoDocView::new(bytes) else { continue };
                if !filter_match(id, bytes) {
                    continue;
                }
                let entry = TopEntry {
                    keys: top_keys(&view, orders),
                    seq,
                    id: id.clone(),
                    ptr: ptr.clone(),
                };
                let item = TopItem { entry, orders };
                if heap.len() < k {
                    heap.push(item);
                } else if let Some(worst) = heap.peek() {
                    if item < *worst {
                        heap.pop();
                        heap.push(item);
                    }
                }
            }
        } else {
            // Stream the scan source directly: rejected rows are never
            // materialised as (String, Pointer) pairs.
            let mut seq = 0usize;
            self.visit_scan_rows(
                &storage,
                indexes,
                &plan.scan,
                &plan.collection,
                &mut |id, ptr| {
                    Self::check_cancel(cancel)?;
                    // The scan source may hand over only the id (#399 P2c):
                    // look the pointer up, and skip the rows the walk used to
                    // skip (missing or deleted) without moving the sequence.
                    let ptr = match ptr {
                        Some(p) => p,
                        None => match storage.index.get(id) {
                            Some(p) if !matches!(p, Pointer::Deleted { .. }) => p,
                            _ => return Ok(true),
                        },
                    };
                    let Some(shared) = storage.read_pointer_shared(ptr)? else {
                        seq += 1;
                        return Ok(true);
                    };
                    let bytes: &[u8] = &shared;
                    let Some(view) = HakoDocView::new(bytes) else {
                        seq += 1;
                        return Ok(true);
                    };
                    if !filter_match(id, bytes) {
                        seq += 1;
                        return Ok(true);
                    }
                    let entry = TopEntry {
                        keys: top_keys(&view, orders),
                        seq,
                        id: id.to_string(),
                        ptr: ptr.clone(),
                    };
                    let item = TopItem { entry, orders };
                    if heap.len() < k {
                        heap.push(item);
                    } else if let Some(worst) = heap.peek() {
                        if item < *worst {
                            heap.pop();
                            heap.push(item);
                        }
                    }
                    seq += 1;
                    Ok(true)
                },
            )?;
        }
        // Best-first, then offset over successes + take limit (mirrors the
        // legacy slice order: offset first, then limit).
        let mut entries: Vec<TopEntry> =
            heap.into_iter().map(|item| item.entry).collect();
        entries.sort_by(|a, b| cmp_top(a, b, orders));
        let blob_manager = storage.blob_manager.as_ref();
        Self::check_cancel(cancel)?;
        let mut out = Vec::new();
        let mut skipped = 0usize;
        let proj_prefixes = crate::document::value::projection_prefixes(&plan.projection);
        for e in entries {
            // ponytail: decode lazily in order; corrupt rows drop and the
            // page backfills from the heap remainder (same rows the legacy
            // full-decode-then-sort would have kept). Shared read: decode
            // borrows, no per-row clone.
            let bytes = match storage.read_pointer_shared(&e.ptr)? {
                Some(b) => b,
                None => continue,
            };
            let Some(doc) = (if plan.projection.is_empty() {
                HakoDoc::decode(&bytes)
            } else {
                crate::query::executor::worker::unified_match_projected_doc(&e.id, &bytes, plan, &proj_prefixes, &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()))
            }) else {
                continue;
            };
            if skipped < offset {
                skipped += 1;
                continue;
            }
            if out.len() >= limit {
                break;
            }
            out.push((e.id, doc));
        }
        // Blob inflation for the final page only (mirrors the fast path).
        if !plan.defer_blobs {
            if let Some(bm) = blob_manager {
                use crate::query::executor::worker::{doc_has_links, inflate_blobs};
                if out.iter().any(|(_, doc)| doc_has_links(doc)) {
                    out.par_iter_mut().for_each(|(_, doc)| {
                        let _ = inflate_blobs(doc, bm);
                    });
                }
            }
        }
        Ok(out)
    }

    /// Decode only the page winners.
    ///
    /// The caller has already established: bounded page, no pushed scan page
    /// (`scan_limit == None`), not index-satisfied, scan order == output order,
    /// no cursor bounds and no OR/elemMatch matcher passes.
    ///
    /// This lane walks the scan in order, tests the predicates on borrowed
    /// bytes against keys compiled once per call and decodes only for rows
    /// that pass the predicate; `offset` is counted over those decoded
    /// matches, and `limit` bounds the page. The old pipeline decoded every
    /// candidate before testing it, rejected or not; the returned row set and
    /// order are identical.
    ///
    /// A projected page decodes its winners with the same projected decoder
    /// the pointer path uses (#399), so both paths return the same document
    /// shape. Projected pages used to decline this lane and materialised
    /// every candidate - the same 8x cost the harness measured on the
    /// projected `full_scan` shape.
    ///
    /// Returns `None` if the keys cannot cover the whole conjunct list (the
    /// generic matcher keeps the row) so the caller falls back to the legacy
    /// pipeline with unchanged semantics.
    pub(crate) fn execute_scan_filter_decode(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: &QueryPlan,
        cancel: Option<&CancelToken>,
    ) -> Result<Option<Vec<(String, RowRef)>>> {
        // Unbounded filtered scans are the common full-scan shape. Treat them
        // as an unlimited page so rejected rows are never materialised as
        // (String, Pointer) pairs; the shape gate below is unchanged.
        let limit = plan.limit.unwrap_or(usize::MAX);
        if !Self::residual_filter_eligible(plan) {
            return Ok(None);
        }
        let offset = plan.offset.unwrap_or(0);
        if limit == 0 {
            return Ok(Some(Vec::new()));
        }
        // The comparison values are query constants. Encode them once for this
        // page; the gate is the same `Eq` + byte-safe rule the per-row fast lane
        // applies, so an ineligible predicate declines here instead of taking a
        // different semantic path.
        let Some(keys) = crate::query::match_key::MatchKeys::compile_fast_eq(&plan.filters) else {
            return Ok(None);
        };
        Self::check_cancel(cancel)?;

        // #513: the plan is used as it is - `prepare_optimized_plan` is a
        // plain copy since #521, and copying it per query allocated the
        // plan's vectors and strings again.
        let defer = plan.defer_blobs;

        let storage = storage_arc.read().unwrap();
        let blob_manager = storage.blob_manager.as_ref();

        let ctx = ResidualCtx {
            optimized: plan,
            keys: &keys,
            proj_prefixes: crate::document::value::projection_prefixes(&plan.projection),
            storage: &storage,
            workers: self.workers,
            offset,
            limit,
        };

        // #577: the match and the build are two steps - the rows the offset
        // rejects are matched but never built (the rejected prefix costs the
        // scan, not the decode).
        let matches = |id: &str, bytes: &[u8]| {
            crate::query::executor::worker::matches_filters_view_cached(
                id,
                bytes,
                ctx.optimized,
                ctx.keys,
                false,
                &mut crate::query::executor::worker::BlobCtx::new(ctx.storage.blob_manager.as_ref()),
            )
        };
        // The winner is decoded by the worker that filters the candidate.
        let build = |id: &str, bytes: &[u8]| {
            crate::query::executor::worker::residual_build(
                id,
                bytes,
                ctx.optimized,
                &ctx.proj_prefixes,
                &mut crate::query::executor::worker::BlobCtx::new(ctx.storage.blob_manager.as_ref()),
            )
            .map(RowRef::Owned)
        };

        // The scan source cannot page early (the caller excluded `scan_limit`),
        // so this is the only page cut: over matches, in scan order. Walking the
        // source directly means the rejected prefix is never materialised as
        // `(String, Pointer)` pairs.
        let mut out: Vec<(String, RowRef)> = Vec::with_capacity(limit.min(256));
        let mut matched = 0usize;
        // #399 P2: the candidates are filtered in parallel chunks - the lane is
        // compute-bound per candidate (~630 ns measured), so the work is spread
        // over the workers. The chunk order is the walk order, so the page is
        // identical to the sequential lane's.
        // #399 P2b: the chunk holds the pointers, not the bytes - the worker
        // that filters a candidate reads it, so the serial walk does not pay
        // the read's cache miss.
        // #399 P2c: the chunk holds no pointer for the index-armed scans - the
        // worker looks it up, so the serial walk does not pay the lookup.
        let mut chunk: Vec<(&str, Option<&Pointer>)> =
            Vec::with_capacity(ResidualCtx::FIRST_CHUNK_ROWS);
        let mut chunk_rows = ResidualCtx::FIRST_CHUNK_ROWS;
        // The first chunk is filtered exactly (it stops at the limit): it is
        // the selectivity probe, and a tiny page ends inside it.
        let mut exact = true;
        self.visit_scan_rows(
            &storage,
            indexes,
            &plan.scan,
            &plan.collection,
            &mut |id, ptr| {
                Self::check_cancel(cancel)?;
                chunk.push((id, ptr));
                if chunk.len() >= chunk_rows {
                    let candidates = chunk.len();
                    let found =
                        ctx.flush(&chunk, &mut out, &mut matched, exact, &matches, &build);
                    chunk.clear();
                    // Size the next chunk from the selectivity this one
                    // showed: the walk stops close to the limit instead of
                    // over-scanning a fixed block.
                    let need = offset.saturating_add(limit).saturating_sub(matched);
                    let (rows, ends_here) =
                        ResidualCtx::next_chunk_rows(found, candidates, need);
                    chunk_rows = rows;
                    exact = ends_here;
                    if out.len() >= limit {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
        )?;
        if !chunk.is_empty() {
            ctx.flush(&chunk, &mut out, &mut matched, exact, &matches, &build);
        }

        if !defer {
            if let Some(bm) = blob_manager {
                use rayon::prelude::*;
                use crate::query::executor::worker::{doc_has_links, inflate_blobs};
                if out
                    .iter()
                    .any(|(_, row)| matches!(row, RowRef::Owned(d) if doc_has_links(d)))
                {
                    out.par_iter_mut().for_each(|(_, row)| {
                        if let RowRef::Owned(doc) = row {
                            let _ = inflate_blobs(doc, bm);
                        }
                    });
                }
            }
        }
        Ok(Some(out))
    }

    /// Raw scan: phase-1 index walk with byte materialization — no decode,
    /// no filter re-verify, no blob inflation, no rayon. `Inlined` docs
    /// share the RAM buffer (Arc bump, zero copies); segment/blob pointers
    /// do one positional read each. Returns storage-encoded bytes: opaque
    /// and version-scoped — decode with `HakoDoc::decode`, do not
    /// persist or compare across versions.
    ///
    /// Historical raw scans require index-satisfied filters AND ordering
    /// (raw cannot match or sort without decoding) — otherwise `QueryError`.
    /// The residual-filter extension below is the one exception: when the
    /// whole ordered stream is available and every predicate is a byte-safe
    /// `Eq`, the borrowed encoding can decide the match, so the page is
    /// emitted without materialising a document. Single-threaded by design:
    /// the work is Arc bumps + memcmps, rayon dispatch would only add
    /// overhead. Scan order is preserved (no re-sort).
    pub fn execute_raw(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        mut plan: QueryPlan,
    ) -> Result<Vec<(String, Arc<Vec<u8>>)>> {
        let _inflight = InflightGuard::take();
        // #482: a plan that applies the cursor window itself cannot
        // truncate the scan early: the window can exclude an arbitrary
        // prefix of the scan's rows (the page would come up short).
        if plan.cursor_window.is_some() {
            plan.scan_limit = None;
        }

        // Residual byte egress: the decoded fused lane established that a
        // byte-safe predicate can be decided on the borrowed encoding. This
        // arm does the same, but stops at the encoded bytes: no owned document
        // is built for either a rejected candidate or a page winner. It only
        // engages when the whole ordered stream is available (no pushed scan
        // page) and scan order is output order, so row order/offset/limit are
        // unchanged. Everything else keeps the historical raw contract below.
        if Self::raw_residual_eligible(&plan) {
            if plan.limit == Some(0) {
                return Ok(Vec::new());
            }
            let Some(keys) = crate::query::match_key::MatchKeys::compile_fast_eq(&plan.filters)
            else {
                return Err(crate::error::HakoError::QueryError(
                    "query requires index-satisfied filters (decode to match)".into(),
                ));
            };
            let offset = plan.offset.unwrap_or(0);
            let limit = plan.limit;

            let storage = storage_arc.read().unwrap();
            let mut out: Vec<(String, Arc<Vec<u8>>)> =
                Vec::with_capacity(limit.unwrap_or(0).min(256));
            let mut matched = 0usize;
            self.visit_scan_rows(
                &storage,
                indexes,
                &plan.scan,
                &plan.collection,
                &mut |id, ptr| {
                    // The scan source may hand over only the id (#399 P2c).
                    let ptr = match ptr {
                        Some(p) => p,
                        None => match storage.index.get(id) {
                            Some(p) => p,
                            None => return Ok(true),
                        },
                    };
                    let Some(bytes) = storage.read_pointer_shared(ptr).ok().flatten() else {
                        return Ok(true);
                    };
                    if !crate::query::executor::worker::matches_filters_view_cached(
                        id,
                        &bytes,
                        &plan,
                        &keys,
                        true,
                        &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()),
                    ) {
                        return Ok(true);
                    }
                    matched += 1;
                    if matched <= offset {
                        return Ok(true);
                    }
                    out.push((id.to_string(), bytes));
                    Ok(limit.map(|l| out.len() < l).unwrap_or(true))
                },
            )?;
            return Ok(out);
        }

        Self::check_index_satisfied(&plan)?;

        let storage = storage_arc.read().unwrap();
        let found = self.execute_single_scan(
            &storage,
            indexes,
            &plan,
            &plan.scan,
            plan.scan_limit,
            plan.offset,
            false,
        )?;

        let mut out = Vec::with_capacity(found.len());
        for (id, ptr) in found {
            // ponytail: shared read — Inlined hands back the live Arc, no
            // per-row copy; Deleted defensively skipped (phase 1 already
            // filters it).
            if let Some(bytes) = storage.read_pointer_shared(&ptr)? {
                out.push((id, bytes));
            }
        }

        // #482: the cursor window, applied before the offset/limit. The raw
        // lane cannot sort, so the scan's order IS the ORDER BY order (the
        // gate above refuses an unsatisfied one) - the window is a plain
        // range over the rows. The ORDER BY values come from the borrowed
        // encoding (no document is built).
        if let Some(window) = &plan.cursor_window {
            let order_by = &plan.order_by;
            out.retain(|(id, bytes)| {
                let view = crate::document::hako_doc::DocView::new(bytes.clone());
                window.keeps(order_by, |field| match field {
                    "id" => crate::document::value::Value::String(id.clone()),
                    "_time" => view
                        .as_ref()
                        .map(|v| crate::document::value::Value::Int(v.time()))
                        .unwrap_or(crate::document::value::Value::Null),
                    _ => view
                        .as_ref()
                        .and_then(|v| v.get_path(field))
                        .unwrap_or(crate::document::value::Value::Null),
                })
            });
        }

        // Phase-6-style truncation for scans that didn't pre-apply it
        // (mirrors `execute`: SortedKeys pre-applied offset via the range).
        let skip = match plan.scan {
            ScanType::SortedKeys { .. } => 0,
            _ => plan.offset.unwrap_or(0),
        };
        if skip > 0 {
            out = out.into_iter().skip(skip).collect();
        }
        if let Some(limit) = plan.limit {
            out.truncate(limit);
        }
        Ok(out)
    }

    /// True when [`Self::execute_raw`] may satisfy residual filters on the
    /// borrowed encoding instead of refusing: whole ordered stream, byte-safe
    /// `Eq` predicates, and a scan kind the lazy walker can drive. Mirrors the
    /// decoded fused-page gate; the two lanes must accept the same shapes.
    fn raw_residual_eligible(plan: &QueryPlan) -> bool {
        // The raw egress hands out the stored bytes: a projection has no
        // meaning there, so keep the raw contract exactly as it was.
        Self::residual_filter_eligible(plan) && plan.projection.is_empty()
    }

    /// True when the plan's execution can read the IndexManager (#511).
    ///
    /// Only an index-backed scan can: the two storage walks - the
    /// `SortedKeys` slice and the `FullCollection` sweep - read the
    /// documents and never touch an index tree (the index arms of
    /// `visit_scan_rows` are the only readers).
    ///
    /// A plan that needs the manager and does not get one is REFUSED
    /// (the caller cannot answer it without the index) - never rewritten
    /// into a sweep: the sweep would drop the semantics the index scan
    /// carries (the cursor bounds, the vector predicate).
    fn plan_needs_index(plan: &QueryPlan) -> bool {
        !matches!(plan.scan, ScanType::SortedKeys { .. } | ScanType::FullCollection)
    }

    /// The shape gate shared by the decoded fused page and the residual raw
    /// egress. Both must admit exactly the same plans: then a row that JSON
    /// emits is a row `query()` would have decoded, in the same order.
    fn residual_filter_eligible(plan: &QueryPlan) -> bool {
        plan.scan_limit.is_none()
            && !plan.filters.is_empty()
            && !plan.filters_satisfied_by_index
            // #579 (#407 G7): an OR group, an elemMatch clause and a NOT
            // group are matcher passes - but the per-row matcher DECIDES
            // them (the per-group result vector, the element pass, the
            // negated-group pass - the same passes the legacy matcher
            // runs), so the lane may serve them. They used to be refused
            // here, which sent every such query to the materialising path
            // (every candidate materialised and decoded).
            // #407 G4: the veto is only needed when the PLAN still carries
            // the window (the legacy pipeline applies it in PHASE 6; the
            // fused lane does not). The index paths that bake the bounds
            // into their walk clear it (`planner.rs`: SortedKeys,
            // CompositeIndexRange, SecondaryIndexRange) - for those the
            // scan is already bounded and the fused lane may cut the page
            // over the matches.
            && plan.cursor_window.is_none()
            && (plan.order_by.is_empty() || plan.order_by_satisfied)
            // #577: the SortedKeys scan used to apply the offset inside its
            // own walk (over the RAW rows). Since #553 it does so ONLY when
            // every row it yields is a match (`scan_rows_are_matches`), and
            // this lane serves only the plans whose filters the index did
            // NOT answer - so the scan yields candidates and the offset
            // cuts over the MATCHES, exactly like this lane.
            && crate::query::match_key::has_byte_safe_eq(&plan.filters)
            && Self::residual_scan_supported(&plan.scan)
    }

    /// Scan kinds the borrow-scoped fused walk can drive. The legacy
    /// materialising pipeline remains the fallback for every other kind
    /// (union, FTS, vector, traverse, cursor): semantics are unchanged.
    fn residual_scan_supported(scan: &ScanType) -> bool {
        crate::query::plan::residual_capable_scan(scan)
    }

    /// Borrow-scoped walk over the scan sources the fused residual lane can
    /// drive. No `Vec<(String, Pointer)>` is built: each row is presented to
    /// `visit` in exactly the order [`Self::execute_single_scan`] would have
    /// returned it, and `Ok(false)` stops the walk immediately.
    ///
    /// The row lifetimes are tied to the borrowed storage and indexes, so a
    /// caller may **keep** a row (the id is borrowed, not copied) and decide
    /// later - that is what lets the residual lane filter a chunk of rows in
    /// parallel (#399 P2).
    ///
    /// The pointer is `None` for the arms whose source only knows the doc id
    /// (the secondary and composite index entries): the consumer looks it up
    /// in the primary index, because the worker that filters the candidate
    /// needs the pointer anyway (#399 P2c). The arms that already hold the
    /// pointer hand it over.
    fn visit_scan_rows<'a, F>(
        &self,
        storage: &'a StorageEngine,
        indexes: &'a IndexManager,
        scan: &'a ScanType,
        collection: &'a str,
        visit: &mut F,
    ) -> Result<bool>
    where
        F: FnMut(&'a str, Option<&'a Pointer>) -> Result<bool>,
    {
        match scan {
            ScanType::FullCollection => {
                for (key, ptr) in storage.index.iter() {
                    if matches!(ptr, Pointer::Deleted { .. }) {
                        continue;
                    }
                    if !visit(key.as_str(), Some(ptr))? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            ScanType::SortedKeys { start_key, start_exclusive, reverse } => {
                let (start, end) = Self::sorted_walk_bounds(
                    storage,
                    start_key.as_deref(),
                    *start_exclusive,
                    None,
                    None,
                    *reverse,
                );
                if *reverse {
                    for key in storage.sorted_keys[start..end].iter().rev() {
                        let Some(ptr) = storage.index.get(key) else { continue };
                        if matches!(ptr, Pointer::Deleted { .. }) {
                            continue;
                        }
                        if !visit(key.as_str(), Some(ptr))? {
                            return Ok(false);
                        }
                    }
                } else {
                    for key in &storage.sorted_keys[start..end] {
                        let Some(ptr) = storage.index.get(key) else { continue };
                        if matches!(ptr, Pointer::Deleted { .. }) {
                            continue;
                        }
                        if !visit(key.as_str(), Some(ptr))? {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            }
            ScanType::SecondaryIndex { field, value } => {
                if let Some(sec_map) = indexes.secondary.get(collection) {
                    if let Some(index) = sec_map.get(field) {
                        if let Some(doc_ids) = index.get_map().get(value) {
                            for doc_id in doc_ids {
                                // The id is borrowed from the index (the old
                                // `make_key` copied it per row); the lookup and
                                // the walk both want the same bytes.
                                let key = doc_id.as_ref();
                                // The primary lookup rides the consumer (#399
                                // P2c): it needs the pointer anyway.
                                if !visit(key, None)? {
                                    return Ok(false);
                                }
                            }
                        }
                    }
                }
                Ok(true)
            }
            ScanType::SecondaryIndexRange { field, start, end, reverse } => {
                if let Some(sec_map) = indexes.secondary.get(collection) {
                    if let Some(index) = sec_map.get(field) {
                        // An inverted range (a filter that cannot match:
                        // `x >= 10 AND x <= -10`) would panic the map, and
                        // it matches no row (#472).
                        if !Self::range_is_empty(start, end) {
                        let range_iter = index.get_map().range((start.clone(), end.clone()));
                        if *reverse {
                            for (_, ids) in range_iter.rev() {
                                for doc_id in ids.iter().rev() {
                                    // The primary lookup rides the consumer
                                    // (#399 P2c).
                                    if !visit(doc_id.as_ref(), None)? {
                                        return Ok(false);
                                    }
                                }
                            }
                        } else {
                            for (_, ids) in range_iter {
                                for doc_id in ids {
                                    if !visit(doc_id.as_ref(), None)? {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                        }
                    }
                }
                Ok(true)
            }
            ScanType::CompositeIndex { index_id, values, reverse, .. } => {
                if let Some(idx) = indexes.composite.get(*index_id) {
                    let range = crate::index::composite::range_builder::build_prefix_range(
                        &idx.definition,
                        values,
                    );
                    let iter = idx.tree.range((
                        std::ops::Bound::Included(range.start),
                        std::ops::Bound::Included(range.end),
                    ));
                    if *reverse {
                        for (_, doc_id) in iter.rev() {
                            // The primary lookup rides the consumer (#399 P2c).
                            if !visit(doc_id.as_ref(), None)? {
                                return Ok(false);
                            }
                        }
                    } else {
                        for (_, doc_id) in iter {
                            if !visit(doc_id.as_ref(), None)? {
                                return Ok(false);
                            }
                        }
                    }
                }
                Ok(true)
            }
            ScanType::CompositeIndexRange { index_id, ranges, reverse } => {
                if let Some(idx) = indexes.composite.get(*index_id) {
                    for (start_bound, end_bound) in ranges {
                        // An inverted range (a filter that cannot match)
                        // would panic the map, and it matches no row (#473).
                        if Self::range_is_empty(start_bound, end_bound) {
                            continue;
                        }
                        let iter = idx.tree.range((start_bound.clone(), end_bound.clone()));
                        if *reverse {
                            for (_, doc_id) in iter.rev() {
                                // The primary lookup rides the consumer (#399 P2c).
                                if !visit(doc_id.as_ref(), None)? {
                                    return Ok(false);
                                }
                            }
                        } else {
                            for (_, doc_id) in iter {
                                if !visit(doc_id.as_ref(), None)? {
                                    return Ok(false);
                                }
                            }
                        }
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Zero-alloc scan walk: the engine lends each row (`&str` id borrowed
    /// from the sorted key vec, bytes borrowed from the resident Arc or a
    /// single reused scratch buffer) and the caller decides per row.
    /// Returning `false` stops early. Returns rows visited.
    ///
    /// Currently covers the SortedKeys fast path (order-by-id / no-order
    /// scans — the hot shape); anything else is `QueryError`, extend
    /// arm-by-arm on demand. Same index-satisfied requirements as raw.
    ///
    /// CONTRACT: the storage read lock is held for the whole walk, so the
    /// callback MUST NOT re-enter the engine (a waiting writer + second
    /// read-lock attempt deadlocks, same as nested MDBX txns). Keep it
    /// short: count, hash, copy, compare — not queries.
    pub fn execute_walk<F>(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: QueryPlan,
        callback: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(&str, &[u8]) -> bool,
    {
        let _inflight = InflightGuard::take();
        Self::check_index_satisfied(&plan)?;
        // ponytail: reserved for the non-SortedKeys arms when the walk
        // grows beyond order-by-id (underscore until then, not dead).
        let _ = indexes;
        let (reverse, start_key, start_exclusive) = match &plan.scan {
            ScanType::SortedKeys { start_key, start_exclusive, reverse } => {
                (*reverse, start_key.clone(), *start_exclusive)
            }
            _ => {
                return Err(crate::error::HakoError::QueryError(
                    "walk supports SortedKeys scans only (order by id)".into(),
                ))
            }
        };

        // The guard lives to the end of the function — every borrow below
        // (keys, resident Arcs) is covered by it. ponytail: one reused
        // scratch buffer for the rare owned reads (segment/blob pointers)
        // instead of a Vec per row.
        let storage = storage_arc.read().unwrap();
        if storage.sorted_keys.is_empty() {
            return Ok(0);
        }
        let (start, end) = Self::sorted_walk_bounds(
            &storage,
            start_key.as_deref(),
            start_exclusive,
            plan.offset,
            plan.limit,
            reverse,
        );
        let limit = plan.limit.unwrap_or(usize::MAX);
        let mut scratch = Vec::new();
        Self::drive_sorted_keys(&storage, start, end, reverse, limit, &mut |key, ptr| {
            match ptr {
                Pointer::Inlined(shared) => Ok(callback(key, shared)),
                other => match storage.read_pointer_internal(other, true)? {
                    Some(bytes) => {
                        scratch.clear();
                        scratch.extend_from_slice(&bytes);
                        Ok(callback(key, &scratch))
                    }
                    None => Ok(true),
                },
            }
        })
    }

    /// View walk: like [`Self::execute_walk`] but lends each row as a
    /// `DocView` (lazy per-field reads) instead of raw bytes. Same guards,
    /// same driver. Construction validates the framing header; per-field
    /// access is bounds-checked and `to_owned_doc` decodes strictly, so
    /// corrupt rows surface as empty pulls, never panics.
    pub fn execute_walk_view<F>(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: QueryPlan,
        callback: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(&str, &DocView) -> bool,
    {
        let _inflight = InflightGuard::take();
        Self::check_index_satisfied(&plan)?;
        let _ = indexes;
        let (reverse, start_key, start_exclusive) = match &plan.scan {
            ScanType::SortedKeys { start_key, start_exclusive, reverse } => {
                (*reverse, start_key.clone(), *start_exclusive)
            }
            _ => {
                return Err(crate::error::HakoError::QueryError(
                    "view walk supports SortedKeys scans only (order by id)".into(),
                ))
            }
        };

        let storage = storage_arc.read().unwrap();
        if storage.sorted_keys.is_empty() {
            return Ok(0);
        }
        let (start, end) = Self::sorted_walk_bounds(
            &storage,
            start_key.as_deref(),
            start_exclusive,
            plan.offset,
            plan.limit,
            reverse,
        );
        let limit = plan.limit.unwrap_or(usize::MAX);
        Self::drive_sorted_keys(&storage, start, end, reverse, limit, &mut |key, ptr| {
            let shared = match ptr {
                Pointer::Inlined(shared) => Arc::clone(shared),
                Pointer::BlobPendingData { data, .. } => Arc::clone(data),
                Pointer::BlobPending(doc) => Arc::new(doc.encode()),
                Pointer::Deleted { .. } => return Ok(true),
                other => match storage.read_pointer_internal(other, true)? {
                    Some(bytes) => Arc::new(bytes),
                    None => return Ok(true),
                },
            };
            match DocView::new(shared) {
                Some(view) => Ok(callback(key, &view)),
                None => Ok(true),
            }
        })
    }

    #[inline]
    fn make_key(_collection: &str, doc_id: &str) -> String {
        doc_id.to_string()
    }

    /// Bounds for a SortedKeys walk in either direction: binary-search the
    /// optional anchor, apply offset from the top, take limit downward.
    /// Returns an empty range (never None-shaped) when there is nothing.
    fn sorted_walk_bounds(
        storage: &StorageEngine,
        start_key: Option<&str>,
        start_exclusive: bool,
        offset: Option<usize>,
        limit: Option<usize>,
        reverse: bool,
    ) -> (usize, usize) {
        if reverse {
            storage
                .sorted_key_range_reverse(start_key, start_exclusive, offset, limit)
                .unwrap_or((0, 0))
        } else {
            storage
                .sorted_key_range(start_key, start_exclusive, offset, limit)
                .unwrap_or((0, 0))
        }
    }

    /// Drives a SortedKeys slice in either direction, invoking `f` per live
    /// (non-deleted, indexed) row. `f` returns false to stop early. Returns
    /// rows PRESENTED to `f`. Shared by the byte walk and the view walk —
    /// one loop to maintain instead of per-arm duplicates.
    fn drive_sorted_keys<F>(
        storage: &StorageEngine,
        start: usize,
        end: usize,
        reverse: bool,
        limit: usize,
        f: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(&str, &Pointer) -> Result<bool>,
    {
        let mut visited = 0usize;
        if reverse {
            for key in storage.sorted_keys[start..end].iter().rev() {
                if visited >= limit {
                    break;
                }
                let Some(ptr) = storage.index.get(key) else { continue };
                if matches!(ptr, Pointer::Deleted { .. }) {
                    continue;
                }
                visited += 1;
                if !f(key.as_str(), ptr)? {
                    return Ok(visited);
                }
            }
        } else {
            for key in &storage.sorted_keys[start..end] {
                if visited >= limit {
                    break;
                }
                let Some(ptr) = storage.index.get(key) else { continue };
                if matches!(ptr, Pointer::Deleted { .. }) {
                    continue;
                }
                visited += 1;
                if !f(key.as_str(), ptr)? {
                    return Ok(visited);
                }
            }
        }
        Ok(visited)
    }

    /// Parallel twin of the satisfied fast path above, for scans past the
    /// sequential cap. Stage 1 resolves pointers to shared bytes under one
    /// guard (Arc bumps, zero copies for inlined); stage 2 is an
    /// order-preserving parallel decode; stage 3 reuses the standard blob
    /// inflation + truncation tail. Filters are index-satisfied by the
    /// caller gate, so no per-row re-verify.
    fn execute_satisfied_parallel(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        _indexes: &IndexManager,
        plan: QueryPlan,
        keys_from_index: Vec<(String, Pointer)>,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<(String, HakoDoc)>> {
        use crate::query::executor::worker::{doc_has_links, inflate_blobs};
        let (staged, blob_manager) = {
            let storage = storage_arc.read().unwrap();
            let mut v = Vec::with_capacity(keys_from_index.len());
            for (id, ptr) in keys_from_index {
                Self::check_cancel(cancel)?;
                if let Some(bytes) = storage.read_pointer_shared(&ptr)? {
                    v.push((id, bytes));
                }
            }
            (v, storage.blob_manager.clone())
        };
        // Early termination for satisfied scans (issue #22): every staged
        // row matches by construction, so truncating pointers pre-decode
        // is output-identical. Unordered-or-satisfied only, no cursors
        // (same rule as the sequential lane).
        let early_all_match = (plan.order_by.is_empty() || plan.order_by_satisfied)
            && !plan.has_cursor_bounds;
        let mut staged = staged;
        if early_all_match {
            if let Some(l) = plan.limit {
                let need = l + plan.offset.unwrap_or(0);
                if staged.len() > need {
                    staged.truncate(need);
                }
            }
        }
        Self::check_cancel(cancel)?;
        let mut results: Vec<(String, HakoDoc)> = staged
            .into_par_iter()
            .filter_map(|(id, bytes)| HakoDoc::decode(&bytes).map(|doc| (id, doc)))
            .collect();
        Self::check_cancel(cancel)?;
        if !plan.defer_blobs {
            if let Some(bm) = blob_manager.as_ref() {
                if results.iter().any(|(_, doc)| doc_has_links(doc)) {
                    results.par_iter_mut().for_each(|(_, doc)| {
                        let _ = inflate_blobs(doc, bm);
                    });
                }
            }
        }
        // #482: the cursor window, applied before the offset/limit. The
        // scan's order IS the ORDER BY order here, so the window is a
        // plain range over the rows.
        if let Some(window) = &plan.cursor_window {
            window.apply(&plan.order_by, &mut results, |field, id, doc| {
                match field {
                    "id" => crate::document::value::Value::String(id.clone()),
                    "_time" => crate::document::value::Value::Int(doc._time),
                    _ => doc.get_path(field).cloned().unwrap_or(crate::document::value::Value::Null),
                }
            });
        }
        let offset_to_apply_later = match plan.scan {
            ScanType::SortedKeys { .. } => 0,
            _ => plan.offset.unwrap_or(0),
        };
        if offset_to_apply_later > 0 {
            results = results.into_iter().skip(offset_to_apply_later).collect();
        }
        if let Some(limit) = plan.limit {
            results.truncate(limit);
        }
        Ok(results)
    }

    /// Candidate ids for an aggregation whose equality predicates are exactly
    /// the leading fields of a composite index and every aggregate target is
    /// one of the remaining fields. Returns `None` for every other shape so
    /// the historical secondary-index and scan paths stay authoritative.
    /// Index-only aggregation: every filter prefix and aggregate field lives
    /// in one composite key. Decode only the numeric target values, without
    /// allocating a `Value` or reading a document per row.
    fn composite_covering_aggregation_numeric(
        indexes: &IndexManager,
        plan: &QueryPlan,
        ops: &[AggregateOp],
    ) -> Option<HashMap<String, f64>> {
        if plan.filters.is_empty()
            || plan.has_cursor_bounds
            || !plan.or_groups.is_empty()
            || !plan.elem_match.is_empty()
            || !plan.not_groups.is_empty()
            || !plan.projection.is_empty()
        {
            return None;
        }
        struct AggEntry {
            op: AggregateOp,
            key: String,
            aux: Option<String>,
            out: Option<String>,
        }

        let targets: Vec<&str> = ops
            .iter()
            .filter_map(|op| match op {
                AggregateOp::Sum(field)
                | AggregateOp::Avg(field)
                | AggregateOp::Min(field)
                | AggregateOp::Max(field) => Some(field.as_str()),
                AggregateOp::Count => None,
            })
            .collect();
        if targets.is_empty() {
            return None;
        }
        // Hoist result-key strings and op matching out of the per-row loop.
        // Fold order and key bytes stay byte-for-byte identical.
        let planned: Vec<Vec<AggEntry>> = targets
            .iter()
            .map(|target| {
                ops.iter()
                    .filter_map(|op| match op {
                        AggregateOp::Sum(field) if field == target => Some(AggEntry {
                            op: op.clone(),
                            key: format!("sum_{target}"),
                            aux: None,
                            out: None,
                        }),
                        AggregateOp::Avg(field) if field == target => Some(AggEntry {
                            op: op.clone(),
                            key: format!("avg_tmp_{target}"),
                            aux: Some(format!("avg_cnt_{target}")),
                            out: Some(format!("avg_{target}")),
                        }),
                        AggregateOp::Min(field) if field == target => Some(AggEntry {
                            op: op.clone(),
                            key: format!("min_{target}"),
                            aux: None,
                            out: None,
                        }),
                        AggregateOp::Max(field) if field == target => Some(AggEntry {
                            op: op.clone(),
                            key: format!("max_{target}"),
                            aux: None,
                            out: None,
                        }),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        let mut values: HashMap<&str, Value> = HashMap::new();
        for filter in &plan.filters {
            if filter.op != crate::query::filter::Operator::Eq {
                return None;
            }
            values.insert(filter.field.as_str(), filter.value.clone());
        }
        let prefix_len = values.len();
        for idx in indexes.indexes_for_collection(&plan.collection) {
            if idx.definition.fields.len() <= prefix_len {
                continue;
            }
            let fields: Vec<&str> = idx
                .definition
                .fields
                .iter()
                .map(|f| f.field.as_str())
                .collect();
            if !fields[..prefix_len]
                .iter()
                .all(|f| values.contains_key(*f))
            {
                continue;
            }
            if !targets
                .iter()
                .all(|target| fields[prefix_len..].contains(target))
            {
                continue;
            }
            let prefix_values: Vec<Value> = fields[..prefix_len]
                .iter()
                .map(|f| values.get(*f).expect("checked above").clone())
                .collect();
            let range =
                crate::index::composite::range_builder::build_prefix_range(&idx.definition, &prefix_values);
            let wants_count = ops.iter().any(|op| matches!(op, AggregateOp::Count));
            // ponytail: the accumulator keys are borrowed — the old code
            // cloned the key String for EVERY row (one alloc per row per op).
            let count_key = "count";
            let mut res: HashMap<&str, f64> = HashMap::new();
            for (key, _) in idx.tree.range((
                std::ops::Bound::Included(range.start),
                std::ops::Bound::Included(range.end),
            )) {
                if wants_count {
                    *res.entry(count_key).or_insert(0.0) += 1.0;
                }
                for (target, entries) in targets.iter().zip(&planned) {
                    let Some(num) = decode_composite_numeric(
                        &idx.definition,
                        key.as_bytes(),
                        prefix_len,
                        target,
                    ) else {
                        continue;
                    };
                    for entry in entries {
                        match &entry.op {
                            AggregateOp::Count => {}
                            AggregateOp::Sum(_) => {
                                *res.entry(entry.key.as_str()).or_insert(0.0) += num;
                            }
                            AggregateOp::Avg(_) => {
                                *res.entry(entry.key.as_str()).or_insert(0.0) += num;
                                let cnt = entry.aux.as_ref().expect("avg aux key");
                                *res.entry(cnt.as_str()).or_insert(0.0) += 1.0;
                            }
                            AggregateOp::Min(_) => {
                                let slot = res.entry(entry.key.as_str()).or_insert(num);
                                *slot = slot.min(num);
                            }
                            AggregateOp::Max(_) => {
                                let slot = res.entry(entry.key.as_str()).or_insert(num);
                                *slot = slot.max(num);
                            }
                        }
                    }
                }
            }
            for entries in &planned {
                for entry in entries {
                    if let AggregateOp::Avg(_) = &entry.op {
                        if let Some(sum) = res.remove(entry.key.as_str()) {
                            let cnt = entry.aux.as_ref().expect("avg aux key");
                            let count = res.remove(cnt.as_str()).unwrap_or(0.0);
                            if count > 0.0 {
                                let out = entry.out.as_ref().expect("avg out key");
                                res.insert(out.as_str(), sum / count);
                            }
                        }
                    }
                }
            }
            return Some(res.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        }
        None
    }

    /// #543 (study #407 G3): the index-only aggregation over a **range**
    /// filter on the aggregate's own field.
    ///
    /// The secondary index's posting lists ARE the buckets: a `Gte` filter
    /// on `score` selects the buckets whose key is in the range, and
    /// `Sum`/`Avg`/`Min`/`Max` over `score` folds exactly those buckets -
    /// no document is read.
    ///
    /// The safety rule: the index's key domain is **type-tagged**, but the
    /// scan's truth is the **semantic** comparison (`compare_values`),
    /// which bridges the types (`Int(60)` matches `String("60")`,
    /// `Bool(true)` matches `Int(1)`, `Int(7)` orders against `Float(7.5)`).
    /// So the helper answers only the one domain where the two orders
    /// agree exactly: an **Int** field with an **Int** bound. The order
    /// bytes group the keys by their type tag, so the map's first and last
    /// key carry the Int tag iff every key does; anything else (a Float
    /// field - the IEEE *total* order puts NaN above every number and
    /// `-0.0` below `0.0`, while the scan's *partial* order says they are
    /// equal - a String, a Bool, a mixed field) declines, and the sweep
    /// below answers.
    ///
    /// `None` means "this shape is not mine" (the caller keeps the legacy
    /// path). It never means "the answer is unknown".
    fn range_aggregation(
        indexes: &IndexManager,
        plan: &QueryPlan,
        ops: &[AggregateOp],
    ) -> Option<HashMap<String, f64>> {
        use crate::index::index_key::{decode_scalar_as_f64, encode_scalar, IndexKey};
        use crate::query::filter::Operator;
        use std::ops::Bound;

        // The index key's type tag for an Int (`encode_scalar`).
        const TAG_INT: u8 = 2;

        // One op, one filter. A range on another field than the aggregate
        // needs a posting-list intersection - a different job (#407 G3
        // keeps it out of the first step).
        if ops.len() != 1 || plan.filters.len() != 1 {
            return None;
        }
        // The sweep below answers a MATCH set; a limit, an offset or a
        // cursor window cuts it to a PAGE. The index's range is the whole
        // range, so a paged query is not this shape.
        if plan.limit.is_some()
            || plan.offset.is_some()
            || plan.scan_limit.is_some()
            || plan.has_cursor_bounds
        {
            return None;
        }
        // The `id` / `_time` pseudo-fields have their own matcher rules
        // (the header, not the body), so the index's buckets are not
        // their truth. An elemMatch clause is a matcher pass over the
        // decoded element - the buckets cannot decide it.
        if !plan.elem_match.is_empty() {
            return None;
        }
        let filter = &plan.filters[0];
        if !matches!(
            filter.op,
            Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte
        ) {
            return None;
        }
        if filter.field == "id" || filter.field == "_time" {
            return None;
        }
        let op = &ops[0];
        let target_field = match op {
            AggregateOp::Count => filter.field.as_str(),
            AggregateOp::Sum(f) | AggregateOp::Avg(f) | AggregateOp::Min(f) | AggregateOp::Max(f) => {
                f.as_str()
            }
        };
        if target_field != filter.field.as_str() {
            return None;
        }
        // The bound must be an Int: the semantic comparison of an Int
        // against anything else is a bridge, and the index's range is not.
        if !matches!(filter.value, crate::document::value::Value::Int(_)) {
            return None;
        }

        let index = indexes
            .secondary
            .get(&plan.collection)?
            .get(filter.field.as_str())?;
        let map = index.get_map();

        // The type-homogeneity rule (see the doc comment): every key of the
        // field must be an Int. The order bytes group the keys by their
        // type tag, so the first and the last tag agree iff the whole map
        // is one type.
        let first_tag = *map.keys().next()?.as_bytes().first()?;
        let last_tag = *map.keys().next_back()?.as_bytes().first()?;
        if first_tag != TAG_INT || last_tag != TAG_INT {
            return None;
        }

        // The bounds in the index's key domain (the same domain the
        // planner's range pushdown uses).
        let key = IndexKey::from(encode_scalar(&filter.value));
        let (start, end): (Bound<IndexKey>, Bound<IndexKey>) = match filter.op {
            Operator::Gt => (Bound::Excluded(key.clone()), Bound::Unbounded),
            Operator::Gte => (Bound::Included(key.clone()), Bound::Unbounded),
            Operator::Lt => (Bound::Unbounded, Bound::Excluded(key.clone())),
            Operator::Lte => (Bound::Unbounded, Bound::Included(key)),
            _ => return None,
        };

        // The fold over the buckets in the range. Every key is an Int, so
        // every row in the range is a numeric row: the count, the sum and
        // the min/max all fold the same set.
        let mut count = 0f64;
        let mut sum = 0f64;
        let mut best: Option<f64> = None;
        for (k, ids) in map.range((start, end)) {
            // The key is an Int (the homogeneity rule above), so the
            // decoder always reads one; a malformed key declines the whole
            // shape (the sweep below answers).
            let v = decode_scalar_as_f64(k.as_bytes())?;
            let n = ids.len() as f64;
            count += n;
            sum += v * n;
            match op {
                AggregateOp::Min(_) => best = Some(best.map_or(v, |b: f64| b.min(v))),
                AggregateOp::Max(_) => best = Some(best.map_or(v, |b: f64| b.max(v))),
                _ => {}
            }
        }

        let mut res = HashMap::new();
        match op {
            AggregateOp::Count => {
                res.insert("count".to_string(), count);
            }
            AggregateOp::Sum(_) => {
                res.insert(format!("sum_{}", target_field), sum);
            }
            AggregateOp::Avg(_) => {
                let avg = if count > 0.0 { sum / count } else { 0.0 };
                res.insert(format!("avg_{}", target_field), avg);
            }
            AggregateOp::Min(_) => {
                if let Some(v) = best {
                    res.insert(format!("min_{}", target_field), v);
                }
            }
            AggregateOp::Max(_) => {
                if let Some(v) = best {
                    res.insert(format!("max_{}", target_field), v);
                }
            }
        }
        Some(res)
    }

    pub fn execute_aggregation(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: QueryPlan,
        ops: &[AggregateOp],
    ) -> Result<HashMap<String, f64>> {
        let _inflight = InflightGuard::take();
        // --- 1. UNIFIED FAST PATH (Index-Only Aggregation) ---
        // No OR groups and simple Equality filters. A composite range can
        // cover several operations at once; the per-op secondary paths below
        // remain single-operation only.
        // #444: an index update in flight means the postings/tree can still
        // carry a row's previous value. The index-only aggregation answers
        // from the index without reading the rows, so it cannot verify them:
        // while an update is in flight it must not answer (the sweep path
        // below reads the documents).
        // Issue #503: a NOT group cannot be answered from the index - the
        // fast path counts the postings, so it must not run with a NOT.
        // Issue #555: an elemMatch clause is a matcher pass over the
        // decoded element - the buckets cannot decide it either. The fast
        // path must decline: its COUNT arm answers the collection's count
        // and its SUM/MIN/MAX arms fold every indexed row, elemMatch or
        // not.
        if plan.or_groups.is_empty()
            && plan.not_groups.is_empty()
            && plan.elem_match.is_empty()
            && !index_update_in_flight(&plan)
            // #526: the fast path probes exact keys only (Step A below),
            // bypassing `plan.scan` — a distrusted numeric candidate must
            // take the document sweep, or cross-type spellings vanish
            // from the count. The planner's flag check, reused here.
            && plan.filters.iter().all(|f| {
                // #548: range claims (the #543 range lane below) fail
                // closed on the same flags as the planner's range gate.
                match &f.op {
                    crate::query::filter::Operator::Eq => {
                        // #561: the fast path probes ONE exact key (the
                        // filter's own), so the index must hold no key of
                        // the other numeric type - the semantic compare
                        // joins `Int` and `Float`, and those rows would
                        // vanish from the aggregate.
                        crate::query::planner::QueryPlanner::aggregation_eq_claim(
                            indexes,
                            &plan.collection,
                            &f.field,
                            &f.value,
                        )
                    }
                    crate::query::filter::Operator::Gt
                    | crate::query::filter::Operator::Gte
                    | crate::query::filter::Operator::Lt
                    | crate::query::filter::Operator::Lte
                    | crate::query::filter::Operator::Between => {
                        crate::query::planner::QueryPlanner::range_claim_exhaustive(
                            indexes,
                            &plan.collection,
                            &f.field,
                            &f.op,
                            &f.value,
                        )
                    }
                    _ => true,
                }
            })
        {
            // #543 (G3): a range filter on the aggregate's own field -
            // the posting lists in the range are the buckets the aggregate
            // folds. The helper declines every other shape (and every
            // shape the index cannot answer exactly), so the legacy path
            // below keeps them.
            if let Some(res) = Self::range_aggregation(indexes, &plan, ops) {
                return Ok(res);
            }
            // Determine if the operation is eligible for RAM-only execution
            let mut filter_ids: Option<hashbrown::HashSet<std::sync::Arc<str>>> = None;
            let mut can_use_fast_path = true;

            // Step A: Attempt to resolve matching Document IDs using RAM indexes
            for filter in &plan.filters {
                if filter.op == crate::query::filter::Operator::Eq {
                    let val_bytes = crate::index::index_key::encode_scalar(&filter.value);
                    if let Some(ids) =
                        indexes.lookup_secondary(&plan.collection, &filter.field, &val_bytes)
                    {
                        let id_set: hashbrown::HashSet<_> = ids.into_iter().collect();
                        if let Some(ref mut existing_set) = filter_ids {
                            existing_set.retain(|id| id_set.contains(id));
                        } else {
                            filter_ids = Some(id_set);
                        }
                    } else {
                        can_use_fast_path = false;
                        break;
                    }
                } else {
                    can_use_fast_path = false;
                    break;
                }
            }

            if can_use_fast_path {
                // Composite covering lane: an Eq prefix plus every aggregate
                // field lives in one index. Decode only numeric target values
                // from the tree keys - no document read and no per-row Value.
                if let Some(res) =
                    Self::composite_covering_aggregation_numeric(indexes, &plan, ops)
                {
                    return Ok(res);
                }

                if ops.len() == 1 {
                let op = &ops[0];
                match op {
                    // CASE 1: COUNT
                    AggregateOp::Count => {
                        let count = if plan.filters.is_empty() {
                            // Instant O(1) count from storage metadata if no filters
                            let storage = storage_arc.read().unwrap();
                            storage.count_prefix("")
                        } else {
                            // O(Index) count from intersection results
                            filter_ids.map(|ids| ids.len()).unwrap_or(0)
                        };

                        let mut res = HashMap::new();
                        res.insert("count".to_string(), count as f64);
                        return Ok(res);
                    }

                    // CASE 2: SUM / AVG
                    AggregateOp::Sum(target_field) | AggregateOp::Avg(target_field) => {
                        if let Some(sec_map) = indexes.secondary.get(&plan.collection) {
                            if let Some(index) = sec_map.get(target_field) {
                                let mut total_sum = 0.0;
                                let mut total_count = 0.0;
                                let is_avg = matches!(op, AggregateOp::Avg(_));

                                for (val_bytes, doc_ids) in index.get_map() {
                                    if let Some(val) = decode_scalar_as_f64(val_bytes.as_bytes()) {
                                        let match_count = if let Some(ref allowed_ids) = filter_ids
                                        {
                                            doc_ids
                                                .iter()
                                                .filter(|id| allowed_ids.contains(*id))
                                                .count()
                                        } else {
                                            doc_ids.len()
                                        };

                                        total_sum += val * (match_count as f64);
                                        total_count += match_count as f64;
                                    }
                                }

                                let mut res = HashMap::new();
                                if is_avg {
                                    res.insert(
                                        format!("avg_{}", target_field),
                                        if total_count > 0.0 {
                                            total_sum / total_count
                                        } else {
                                            0.0
                                        },
                                    );
                                } else {
                                    res.insert(format!("sum_{}", target_field), total_sum);
                                }
                                return Ok(res);
                            }
                        }
                    }

                    // CASE 3: MIN / MAX
                    AggregateOp::Min(target_field) | AggregateOp::Max(target_field) => {
                        if let Some(sec_map) = indexes.secondary.get(&plan.collection) {
                            if let Some(index) = sec_map.get(target_field) {
                                let is_min = matches!(op, AggregateOp::Min(_));
                                let mut best: Option<f64> = None;

                                for (val_bytes, doc_ids) in index.get_map() {
                                    let match_count = if let Some(ref allowed_ids) = filter_ids {
                                        doc_ids
                                            .iter()
                                            .filter(|id| allowed_ids.contains(*id))
                                            .count()
                                    } else {
                                        doc_ids.len()
                                    };
                                    if match_count == 0 {
                                        continue;
                                    }
                                    if let Some(val) = decode_scalar_as_f64(val_bytes.as_bytes()) {
                                        best = Some(match best {
                                            Some(b) if is_min => b.min(val),
                                            Some(b) => b.max(val),
                                            None => val,
                                        });
                                    }
                                }

                                let mut res = HashMap::new();
                                if let Some(v) = best {
                                    let key = if is_min { "min" } else { "max" };
                                    res.insert(format!("{}_{}", key, target_field), v);
                                }
                                return Ok(res);
                            }
                        }
                    }
                }
                }
            }
        }

        // --- 2. SLOW PATH (Physical Disk Sweep) ---
        // Fallback for complex queries, multiple ops, or range filters
        let docs: Vec<(String, Pointer)> = {
            let storage = storage_arc.read().unwrap();
            self.execute_single_scan(
                &storage,
                indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                None,
                false,
            )?
        };

        let doc_count = docs.len();
        let mut final_results: HashMap<String, f64> = HashMap::new();

        let process_task = |task: QueryTask, thread_ops: Vec<AggregateOp>| -> HashMap<String, f64> {
            // ponytail: the accumulator keys are built once per task and
            // borrowed by the per-row update — the old code cloned (or
            // formatted) a key String for EVERY row.
            let op_keys: Vec<(String, String)> = thread_ops
                .iter()
                .map(|op| match op {
                    AggregateOp::Count => ("count".to_string(), String::new()),
                    AggregateOp::Sum(field) => (format!("sum_{}", field), String::new()),
                    AggregateOp::Avg(field) => (
                        format!("avg_tmp_{}", field),
                        format!("avg_cnt_{}", field),
                    ),
                    AggregateOp::Min(field) => (format!("min_{}", field), String::new()),
                    AggregateOp::Max(field) => (format!("max_{}", field), String::new()),
                })
                .collect();
            let mut partial_results: HashMap<&str, f64> = HashMap::new();
            let storage_engine = task.storage.as_ref().unwrap().read().unwrap();

            for (id, pointer) in task.docs {
                // ponytail: shared read — view matching borrows, no clone.
                if let Ok(Some(bytes)) = storage_engine.read_pointer_shared(&pointer) {
                    // Check if the document matches the WHERE filters first
                    if matches_filters_view(&id, &bytes, &task.plan, &mut crate::query::executor::worker::BlobCtx::new(storage_engine.blob_manager.as_ref())) {
                        if let Some(view) = HakoDocView::new(&bytes) {
                            for (i, op) in thread_ops.iter().enumerate() {
                                match op {
                                    AggregateOp::Count => {
                                        *partial_results.entry("count").or_insert(0.0) += 1.0;
                                    }
                                    AggregateOp::Sum(field) | AggregateOp::Avg(field) => {
                                        // IMPROVEMENT: Instead of failing if index is missing,
                                        // we scan the document view for the field.
                                        if let Some((_, tag, data)) = view.iter().find(|(k, _, _)| k == field) {
                                            let borrowed = BorrowedValue { tag, data };
                                            if let Some(num) = borrowed.as_f64() {
                                                let key = op_keys[i].0.as_str();
                                                *partial_results.entry(key).or_insert(0.0) += num;
                                                if matches!(op, AggregateOp::Avg(_)) {
                                                    *partial_results
                                                        .entry(op_keys[i].1.as_str())
                                                        .or_insert(0.0) += 1.0;
                                                }
                                            }
                                        }
                                    }
                                    AggregateOp::Min(field) | AggregateOp::Max(field) => {
                                        if let Some((_, tag, data)) = view.iter().find(|(k, _, _)| k == field) {
                                            let borrowed = BorrowedValue { tag, data };
                                            if let Some(num) = borrowed.as_f64() {
                                                let is_min = matches!(op, AggregateOp::Min(_));
                                                let key = op_keys[i].0.as_str();
                                                let entry = partial_results.entry(key).or_insert(num);
                                                if is_min {
                                                    *entry = entry.min(num);
                                                } else {
                                                    *entry = entry.max(num);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            partial_results
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect()
        };

        // --- 3. PARALLEL EXECUTION ---
        if doc_count < 1000 || self.workers <= 1 {
            let task = QueryTask {
                docs,
                plan: plan.clone(),
                storage: Some(storage_arc.clone()),
            };
            final_results = process_task(task, ops.to_vec());
        } else {
            let optimal_workers = self.workers.min((doc_count / 500).max(1));
            let tasks = shard_tasks(
                docs,
                optimal_workers,
                plan.clone(),
                Some(storage_arc.clone()),
            );
            let (tx, rx) = std::sync::mpsc::channel();
            for task in tasks {
                let thread_tx = tx.clone();
                let thread_ops = ops.to_vec();
                thread::spawn(move || {
                    let _ = thread_tx.send(process_task(task, thread_ops));
                });
            }
            drop(tx);
            while let Ok(partial) = rx.recv() {
                for (k, v) in partial {
                    // min/max are foldable idempotent, not additive.
                    if k.starts_with("min_") {
                        let e = final_results.entry(k).or_insert(v);
                        *e = e.min(v);
                    } else if k.starts_with("max_") {
                        let e = final_results.entry(k).or_insert(v);
                        *e = e.max(v);
                    } else {
                        *final_results.entry(k).or_insert(0.0) += v;
                    }
                }
            }
        }

        // [4. Final Processing for Averages]
        let keys: Vec<String> = final_results.keys().cloned().collect();
        for k in keys {
            if let Some(field) = k.strip_prefix("avg_tmp_") {
                let sum = final_results.remove(&k).unwrap_or(0.0);
                let count = final_results
                    .remove(&format!("avg_cnt_{}", field))
                    .unwrap_or(1.0);
                final_results.insert(
                    format!("avg_{}", field),
                    if count > 0.0 { sum / count } else { 0.0 },
                );
            }
        }

        // Ensure default keys exist for requested operations
        for op in ops {
            match op {
                AggregateOp::Count => {
                    final_results.entry("count".to_string()).or_insert(0.0);
                }
                AggregateOp::Sum(field) => {
                    final_results.entry(format!("sum_{}", field)).or_insert(0.0);
                }
                AggregateOp::Avg(field) => {
                    final_results.entry(format!("avg_{}", field)).or_insert(0.0);
                }
                // min/max over an empty set has no value: the key stays absent.
                AggregateOp::Min(_) | AggregateOp::Max(_) => {}
            }
        }

        Ok(final_results)
    }

    /// Stage 1 of the grouped aggregation (issue #426): `COUNT(*)` grouped by
    /// a **secondary-indexed** field, answered from the posting lists - no
    /// document is read.
    ///
    /// The count of a group is the number of documents that carry the group
    /// field with that value: a document **without** the field is in no
    /// group (the index does not hold it).
    ///
    /// The groups come back ordered by the group key (ascending) unless the
    /// query carries an ORDER BY on the same field; `LIMIT`/`OFFSET` apply
    /// to the **groups**.
    pub fn execute_grouped_aggregation(
        &self,
        indexes: &IndexManager,
        plan: QueryPlan,
        ops: &[AggregateOp],
        group_fields: &[String],
    ) -> Result<Vec<crate::query::query::GroupRow>> {
        use crate::error::HakoError;
        let _inflight = InflightGuard::take();
        // Stage 1: one Count, one group field, no filters. An empty op list
        // means the grouped count (the stage 1 shape).
        let count_only = ops.is_empty() || matches!(ops, [AggregateOp::Count]);
        if !count_only {
            return Err(HakoError::QueryError(
                "grouped aggregation: stage 1 supports COUNT(*) only".into(),
            ));
        }
        let Some(field) = group_fields.first() else {
            return Err(HakoError::QueryError(
                "grouped aggregation: no GROUP BY field".into(),
            ));
        };
        if group_fields.len() > 1 {
            return Err(HakoError::QueryError(
                "grouped aggregation: stage 1 supports one GROUP BY field".into(),
            ));
        }
        if !plan.filters.is_empty()
            || !plan.or_groups.is_empty()
            || !plan.elem_match.is_empty()
            || !plan.not_groups.is_empty()
        {
            return Err(HakoError::QueryError(
                "grouped aggregation: stage 1 supports no filters".into(),
            ));
        }
        let Some(index) = indexes
            .secondary
            .get(&plan.collection)
            .and_then(|m| m.get(field.as_str()))
        else {
            return Err(HakoError::QueryError(
                format!("grouped aggregation: `{field}` has no secondary index"),
            ));
        };

        // The groups: the index's posting lists.
        let mut groups: Vec<(crate::document::value::Value, f64)> = Vec::new();
        for (key, ids) in index.get_map() {
            let Some(value) = crate::index::index_key::decode_scalar(key.as_bytes()) else {
                continue;
            };
            groups.push((value, ids.len() as f64));
        }

        // The order: by the group key (the default), or the query's ORDER BY
        // on the same field.
        let ascending = match plan.order_by.as_slice() {
            [] => true,
            [o] if o.field == *field => o.ascending,
            _ => {
                return Err(HakoError::QueryError(
                    "grouped aggregation: stage 1 supports an ORDER BY on the group field only"
                        .into(),
                ))
            }
        };
        groups.sort_by(|a, b| group_value_cmp(&a.0, &b.0));
        if !ascending {
            groups.reverse();
        }
        // #487: the cursor window over the group key space (the groups'
        // ORDER BY field is the GROUP BY field). The grouped executor
        // reads the posting lists - the bounds baked into the plan's
        // index scan never reach it.
        if let Some(window) = &plan.cursor_window {
            let group_field = field.as_str();
            groups.retain(|(value, _)| {
                window.keeps(&plan.order_by, |f| {
                    if f == group_field {
                        value.clone()
                    } else {
                        Value::Null
                    }
                })
            });
        }

        // LIMIT/OFFSET apply to the groups.
        let offset = plan.offset.unwrap_or(0);
        let limit = plan.limit.unwrap_or(usize::MAX);
        Ok(groups
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|(value, count)| crate::query::query::GroupRow {
                key: vec![(field.clone(), value)],
                values: [("count".to_string(), count)].into_iter().collect(),
            })
            .collect())
    }

    #[allow(clippy::type_complexity)]
    /// True when a projected page can use the residual byte filter: the scan
    /// is the whole ordered stream, predicates are byte-safe Eq, and scan
    /// order is output order. Projection is allowed here; only the page
    /// winners are decoded into projected fields.
    fn projected_residual_eligible(plan: &QueryPlan) -> bool {
        plan.scan_limit.is_none()
            && !plan.filters.is_empty()
            && !plan.filters_satisfied_by_index
            // #579 (#407 G7): the OR groups, the elemMatch clauses and the
            // NOT groups are decided by the same per-row matcher (see
            // `residual_filter_eligible`).
            && !plan.has_cursor_bounds
            && (plan.order_by.is_empty() || plan.order_by_satisfied)
            // #577: the same rule as the decoded lane - since #553 the
            // SortedKeys scan applies its own offset only when every row it
            // yields is a match, and this lane serves only the residual
            // plans, so the offset cuts over the MATCHES here too.
            && crate::query::match_key::has_byte_safe_eq(&plan.filters)
            && Self::residual_scan_supported(&plan.scan)
    }

    /// Opt-in dense columnar residual path (#337). Returns `Ok(None)` for any
    /// shape the sidecar cannot serve (no single Eq filter, cursor bounds, OR
    /// groups, elemMatch, disabled sidecar, or a stale/missing sidecar), so the
    /// caller keeps the existing pointer path.
    #[allow(clippy::type_complexity)]
    fn execute_projected_columnar(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        plan: &QueryPlan,
    ) -> Result<Option<Vec<(String, Vec<(String, Value)>)>>> {
        // #579: the sidecar answers the AND conjuncts only - a matcher pass
        // (an OR group, an elemMatch clause, a NOT group) decides rows the
        // dense arrays cannot see, so the sidecar must not serve them. (The
        // caller's gate used to refuse those shapes; now that the gate
        // admits them, the guard lives here, where the doc comment says it
        // is.)
        if !plan.or_groups.is_empty()
            || !plan.elem_match.is_empty()
            || !plan.not_groups.is_empty()
        {
            return Ok(None);
        }
        if plan.filters.len() != 1 || plan.projection.is_empty() {
            return Ok(None);
        }
        let f = &plan.filters[0];
        if f.op != crate::query::filter::Operator::Eq
            || f.field == "id"
            || f.field == "_time"
            || f.field.contains('.')
        {
            return Ok(None);
        }
        let scan_field = match &plan.scan {
            ScanType::SecondaryIndexRange { field, .. } => field.clone(),
            _ => return Ok(None),
        };
        let storage = storage_arc.read().unwrap();
        if !storage.columnar_enabled {
            return Ok(None);
        }
        let col = storage.columnar_current(&scan_field);
        // The sidecar is per scan field: one built for another ORDER BY field
        // is in the wrong order (#387). A miss falls through to the pointer
        // path.
        let Some(col) = col.get(scan_field.as_str()) else { return Ok(None) };
        let Some(values) = col.fields.get(f.field.as_str()) else {
            return Ok(None);
        };
        let offset = plan.offset.unwrap_or(0);
        let limit = plan.limit.unwrap_or(usize::MAX);
        let reverse = matches!(
            plan.scan,
            ScanType::SecondaryIndexRange { reverse: true, .. }
        );
        let n = values.len();
        let mut idx = if reverse { n } else { 0 };
        let mut out = Vec::new();
        let mut matched = 0usize;
        loop {
            let i = if reverse {
                if idx == 0 {
                    break;
                }
                idx -= 1;
                idx
            } else {
                if idx >= n {
                    break;
                }
                let t = idx;
                idx += 1;
                t
            };
            let value = &values[i];
            if !crate::query::filter::compare_values(value, &f.op, &f.value) {
                continue;
            }
            matched += 1;
            if matched <= offset {
                continue;
            }
            let mut row = Vec::with_capacity(plan.projection.len());
            for p in &plan.projection {
                if p == "id" {
                    row.push(("id".to_string(), Value::String(col.keys[i].to_string())));
                } else {
                    let v = col
                        .fields
                        .get(p.as_str())
                        .and_then(|c| c.get(i))
                        .cloned()
                        .unwrap_or(Value::Null);
                    row.push((p.clone(), v));
                }
            }
            out.push((col.keys[i].to_string(), row));
            if out.len() >= limit {
                break;
            }
        }
        Ok(Some(out))
    }

    #[allow(clippy::type_complexity)]
    pub fn execute_projected(
        &self,
        storage_arc: Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        mut plan: QueryPlan,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<(String, Vec<(String, Value)>)>> {
        let _inflight = InflightGuard::take();
        Self::check_cancel(cancel)?;
        // #482: a plan that applies the cursor window itself cannot
        // truncate the scan early: the window can exclude an arbitrary
        // prefix of the scan's rows (the page would come up short).
        if plan.cursor_window.is_some() {
            plan.scan_limit = None;
        }
        // issue #413: a zero limit asks for no rows at all. The decoded and
        // raw lanes answer that with an empty page; this lane used to push
        // its first winner before it checked the limit, so it answered with
        // one row. Same query, different result, depending on the entry
        // point - and this is the SDK/FFI path.
        if plan.limit == Some(0) {
            return Ok(Vec::new());
        }
        // issue #237: ORDER BY fields must be decoded even when they are
        // outside the caller projection, otherwise the post-scan sort below
        // compares missing values. Keep the original list to prune them at
        // the end. _time is a header pseudo-field emitted by the decoder.
        let original_projection = plan.projection.clone();
        for order in &plan.order_by {
            let field = order.field.as_str();
            if !plan.projection.iter().any(|p| p == field) {
                plan.projection.push(field.to_string());
            }
        }
        // Residual byte filter for projected pages: reject candidates on
        // borrowed bytes, count offset/limit over survivors, and decode only
        // the winners' projection fields. Unsupported shapes fall through.
        if Self::projected_residual_eligible(&plan) {
            // Opt-in dense columnar sidecar (#337): when it is enabled and the
            // sidecar is current, projected residual rows come from dense arrays
            // instead of pointer -> bytes -> framing per candidate. Any miss or
            // stale generation falls through to the existing pointer path.
            if let Some(page) = self.execute_projected_columnar(storage_arc.clone(), &plan)? {
                return Ok(page);
            }
            if let Some(keys) = crate::query::match_key::MatchKeys::compile_fast_eq(&plan.filters) {
                let offset = plan.offset.unwrap_or(0);
                let limit = plan.limit;
                let storage = storage_arc.read().unwrap();
                let ctx = ResidualCtx {
                    optimized: &plan,
                    keys: &keys,
                    proj_prefixes: crate::document::value::projection_prefixes(&plan.projection),
                    storage: &storage,
                    workers: self.workers,
                    offset,
                    limit: limit.unwrap_or(usize::MAX),
                };
                // #577: the match and the build are two steps - the rows the
                // offset rejects are matched but never built (the rejected
                // prefix costs the scan, not the decode).
                let matches = |id: &str, bytes: &[u8]| -> bool {
                    crate::query::executor::worker::matches_filters_view_cached(
                        id, bytes, &plan, &keys, false,
                        &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()),
                    )
                };
                // The worker that filters a candidate also decodes the winner's
                // fields (#399 P3 - the same worker-side treatment the decoded
                // lane got in P2/P2b/P2c). A match whose projection cannot be
                // decoded is dropped from the page but still counts as a match:
                // the legacy projected contract.
                // #577 split the match from the build: a winner's blob
                // is read once in each pass (cached within the pass);
                // rejected rows read once. Sharing one ctx across the
                // split needs visit_scan_rows to own it per row.
                let build = |id: &str, bytes: &[u8]| -> Option<Option<Vec<(String, Value)>>> {
                    Some(crate::query::executor::worker::unified_match_projected(
                        id, bytes, &plan,
                        &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()),
                    ))
                };
                let mut winners: Vec<(String, Option<Vec<(String, Value)>>)> =
                    Vec::with_capacity(limit.unwrap_or(0).min(256));
                let mut matched = 0usize;
                // The candidates are filtered in parallel chunks: the chunk
                // order is the walk order, so the page is row-for-row
                // identical to the sequential lane's.
                let mut chunk: Vec<(&str, Option<&Pointer>)> =
                    Vec::with_capacity(ResidualCtx::FIRST_CHUNK_ROWS);
                let mut chunk_rows = ResidualCtx::FIRST_CHUNK_ROWS;
                let mut exact = true;
                self.visit_scan_rows(
                    &storage,
                    indexes,
                    &plan.scan,
                    &plan.collection,
                    &mut |id, ptr| {
                        Self::check_cancel(cancel)?;
                        chunk.push((id, ptr));
                        if chunk.len() >= chunk_rows {
                            let candidates = chunk.len();
                            let found = ctx.flush(
                                &chunk,
                                &mut winners,
                                &mut matched,
                                exact,
                                &matches,
                                &build,
                            );
                            chunk.clear();
                            // Size the next chunk from the selectivity this one
                            // showed: the walk stops close to the limit instead
                            // of over-scanning a fixed block.
                            let need = offset.saturating_add(ctx.limit).saturating_sub(matched);
                            let (rows, ends_here) =
                                ResidualCtx::next_chunk_rows(found, candidates, need);
                            chunk_rows = rows;
                            exact = ends_here;
                            if winners.len() >= ctx.limit {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    },
                )?;
                if !chunk.is_empty() {
                    ctx.flush(&chunk, &mut winners, &mut matched, exact, &matches, &build);
                }

                let prefixes = crate::document::value::projection_prefixes(&original_projection);
                let blob_manager = storage.blob_manager.as_ref();
                let mut projected = Vec::with_capacity(winners.len());
                for (id, fields) in winners {
                    let Some(mut fields) = fields else { continue };
                    if !plan.defer_blobs {
                        if let Some(bm) = blob_manager {
                            for (_, value) in fields.iter_mut() {
                                if let Value::BlobLink { offset, len } = *value {
                                    *value = crate::query::executor::worker::resolve_single_blob_in_worker(
                                        bm, offset, len,
                                    );
                                }
                            }
                        }
                    }
                    fields.retain(|(key, _)| prefixes.contains(&key.as_str()));
                    projected.push((id, fields));
                }
                return Ok(projected);
            }
        }

        // Mirror the decoded path: order-satisfied, index-satisfied range
        // scans can skip the offset while walking the range. Otherwise the
        // projected lane materialised every skipped prefix entry and then
        // drained it — pure work for a page the caller never sees.
        // #553: same rule as the decoded lane - the SortedKeys scan may skip
        // its own prefix only when every row it yields is a match.
        let mut offset_to_apply_later = match plan.scan {
            ScanType::SortedKeys { .. } if !Self::scan_rows_are_matches(&plan) => {
                plan.offset.unwrap_or(0)
            }
            ScanType::SortedKeys { .. } => 0,
            _ => plan.offset.unwrap_or(0),
        };
        let can_push_offset = offset_to_apply_later > 0
            && (plan.order_by.is_empty() || plan.order_by_satisfied)
            && plan.filters_satisfied_by_index
            && plan.or_groups.is_empty()
            && plan.elem_match.is_empty()
            && plan.not_groups.is_empty()
            && !plan.has_cursor_bounds
            && matches!(
                plan.scan,
                ScanType::SecondaryIndexRange { .. } | ScanType::CompositeIndexRange { .. }
            );
        if can_push_offset {
            offset_to_apply_later = 0;
        }

        let docs: Vec<(String, Pointer)> = {
            // Explicitly set the type
            let storage = storage_arc.read().unwrap();
            self.execute_single_scan(
                &storage,
                indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                plan.offset,
                can_push_offset,
            )?
        };

        let mut results: Vec<(String, Vec<(String, Value)>)> = Vec::new();
        // let doc_count = docs.len();

        // if doc_count < 1000 || self.workers <= 1 {
        //     let task = QueryTask {
        //         docs,
        //         plan: plan.clone(),
        //         storage: Some(storage_arc.clone()),
        //     };
        //     results = run_task_projected(task);
        // } else {
        //     let optimal_workers = self.workers.min((doc_count / 500).max(1));
        //     let tasks = shard_tasks(
        //         docs,
        //         optimal_workers,
        //         plan.clone(),
        //         Some(storage_arc.clone()),
        //     );

        //     let mut handles = Vec::new();
        //     for task in tasks {
        //         handles.push(thread::spawn(move || run_task_projected(task)));
        //     }

        //     for handle in handles {
        //         results.extend(handle.join().unwrap_or_default());
        //     }
        // }

        // Apply Offset/Limit to Index results early if satisfied.
        // ponytail: the early drain may only run when every candidate IS a
        // match (#421). With a residual filter the offset must cut over the
        // MATCHES, not over the candidates - the decoded lane counts the
        // matches, and the two lanes must return the same page.
        let mut docs_to_process = docs;
        if !can_push_offset
            && plan.order_by_satisfied
            && plan.filters_satisfied_by_index
            && plan.or_groups.is_empty()
            && plan.elem_match.is_empty()
            && plan.not_groups.is_empty()
            && offset_to_apply_later > 0
        {
            let skip = offset_to_apply_later.min(docs_to_process.len());
            docs_to_process.drain(0..skip);
            offset_to_apply_later = 0;
        }
        if plan.order_by_satisfied && plan.filters_satisfied_by_index && plan.cursor_window.is_none() {
            // #482: a plan that applies the cursor window itself must keep
            // every candidate: the window can exclude an arbitrary prefix
            // of them (the page would come up short).
            if let Some(limit) = plan.limit { docs_to_process.truncate(limit); }
        }
        let doc_count = docs_to_process.len();
        let prefixes = crate::document::value::projection_prefixes(&original_projection);
        let covering = plan.covering_projection();

        // TOPN parity: when ORDER BY is not served by the scan and the page
        // is much smaller than the candidate set, reuse execute_topn — it
        // decodes only the final page. Skip when a covering index exists:
        // an index-only read is cheaper than any heap, and we must not lose
        // the F6 zero-decode lane (issue #237 follow-up).
        let topn = !plan.order_by.is_empty()
            && !plan.order_by_satisfied
            && !plan.has_cursor_bounds
            && covering.is_none()
            && matches!(plan.limit, Some(l) if l < doc_count);
        if topn {
            let rows = self.execute_topn(storage_arc, indexes, &plan, Some(docs_to_process), None)?;
            return Ok(rows.into_iter().map(|(id, doc)| {
                let time = doc._time;
                let mut fields: Vec<(String, Value)> = doc.fields.into_iter()
                    .filter(|(key, _)| prefixes.contains(&key.as_ref()))
                    .map(|(key, value)| (key.to_string(), value))
                    .collect();
                if original_projection.iter().any(|p| p == "_time") {
                    fields.push(("_time".to_string(), Value::Int(time)));
                }
                (id, fields)
            }).collect());
        }

        // --- INDEX-ONLY (covering) PATH: hakodb#71 F6 -------------------
        // Filters, order and projection are all covered by the composite
        // point scan, so every field value is already in the plan: no
        // document is read or decoded. Rows still come from the scan
        // (liveness/tombstones included).
        if let Some(mut template) = covering {
            {
                let storage_guard = storage_arc.read().unwrap();
                if let Some(ref manager) = storage_guard.blob_manager {
                    for (_, val) in template.iter_mut() {
                        if let Value::BlobLink { offset, len } = *val {
                            *val = crate::query::executor::worker::resolve_single_blob_in_worker(manager, offset, len);
                        }
                    }
                }
            }
            for (id, _pointer) in docs_to_process {
                Self::check_cancel(cancel)?;
                results.push((id, template.clone()));
            }
        } else if doc_count <= 250 {
        // --- FAST PATH ---
            let storage_guard = storage_arc.read().unwrap();
            let blob_manager = storage_guard.blob_manager.clone();

            for (id, pointer) in docs_to_process {
                Self::check_cancel(cancel)?;
                if plan.filters_satisfied_by_index
                    && plan.or_groups.is_empty()
                    && plan.elem_match.is_empty()
                    && plan.not_groups.is_empty()
                {
                    if let Some(cached) = storage_guard.projected_sidecar_get(&id, &plan.projection) {
                        results.push((id, cached));
                        continue;
                    }
                }
                // ponytail: shared read — projected match borrows, no clone.
                if let Ok(Some(bytes)) = storage_guard.read_pointer_shared(&pointer) {
                    if let Some(mut fields) = crate::query::executor::worker::unified_match_projected(&id, &bytes, &plan, &mut crate::query::executor::worker::BlobCtx::new(blob_manager.as_ref())) {
                        storage_guard.projected_sidecar_put(&id, &fields);
                        if let Some(ref manager) = blob_manager {
                            for (_, val) in fields.iter_mut() {
                                if let Value::BlobLink { offset, len } = *val {
                                    *val = crate::query::executor::worker::resolve_single_blob_in_worker(manager, offset, len);
                                }
                            }
                        }
                        results.push((id, fields));
                    }
                }
            }
        } else {
            Self::check_cancel(cancel)?;
            // SLOW PATH (Rayon Tasks)
            let optimal_workers = self.workers.min((doc_count / 500).max(1));
            let tasks = shard_tasks(docs_to_process, optimal_workers, plan.clone(), Some(storage_arc.clone()));
            let mut handles = Vec::new();
            for task in tasks { handles.push(thread::spawn(move || run_task_projected(task))); }
            for handle in handles { results.extend(handle.join().unwrap_or_default()); }
        }

        // #482: the cursor window, applied before the sort (the window
        // lives in the ORDER BY key space). The ORDER BY fields ride the
        // projection (see the note above), so the row carries them.
        if let Some(window) = &plan.cursor_window {
            window.apply(&plan.order_by, &mut results, |field, id, fields| {
                match field {
                    "id" => crate::document::value::Value::String(id.clone()),
                    _ => projected_order_value(fields, field)
                        .cloned()
                        .unwrap_or(crate::document::value::Value::Null),
                }
            });
        }
        if !plan.order_by_satisfied && !plan.order_by.is_empty() {
            results.sort_by(|(id_a, fields_a), (id_b, fields_b)| {
                for order in &plan.order_by {
                    let cmp = match order.field.as_str() {
                        "id" => id_a.cmp(id_b),
                        // issue #412: `_time` is a header pseudo-field the
                        // decoder emits into the projection when the query
                        // orders by it (the ORDER BY fields are added to the
                        // projection above), so the generic lookup below
                        // finds it. This arm used to compare the id - a
                        // placeholder - so the projected path sorted by id
                        // while the decoded path sorted by time.
                        _ => {
                            let av = projected_order_value(fields_a, &order.field);
                            let bv = projected_order_value(fields_b, &order.field);
                            av.cmp(&bv)
                        }
                    };
                    if cmp != std::cmp::Ordering::Equal {
                        return if order.ascending { cmp } else { cmp.reverse() };
                    }
                }
                std::cmp::Ordering::Equal
            });
        }

        // let mut final_results = if let Some(offset) = plan.offset {
        //     results.into_iter().skip(offset).collect()
        // } else {
        //     results
        // };

        // if let Some(limit) = plan.limit {
        //     final_results.truncate(limit);
        // }
        let mut final_results = if offset_to_apply_later > 0 {
            results.into_iter().skip(offset_to_apply_later).collect()
        } else { results };

        if let Some(limit) = plan.limit { final_results.truncate(limit); }

        if !original_projection.is_empty() {
            for (_, fields) in final_results.iter_mut() {
                fields.retain(|(key, _)| prefixes.contains(&key.as_str()));
            }
        }

        Ok(final_results)
    }

    /// VectorKnn batch scorer (#156 Phase D): decode each candidate doc,
    /// apply `extra` filters (missing field rejects — unified-match rule),
    /// decode the doc vector, exact `distance()`. Rows already scored are
    /// skipped via `seen` (one shared set across widening stages + the
    /// fallback, so every id decodes/filters exactly once). Returns how
    /// many rows were added.
    /// Shared `extra`-filter check (#192): every filter must pass on the
    /// decoded doc; a missing field rejects (unified-match rule). Used by
    /// the scoring path and the filtered-traversal admission predicate.
    #[allow(clippy::too_many_arguments)] // private; the param set is the scoring context
    fn score_vector_batch(
        storage: &StorageEngine,
        pairs: &[(String, Pointer)],
        field: &str,
        qv: &[f32],
        metric: crate::index::vector::Metric,
        extra: &[crate::query::filter::Filter],
        seen: &mut std::collections::HashSet<String>,
        scored: &mut Vec<(f64, String, Pointer)>,
    ) -> usize {
        use crate::index::vector::{decode_f32s, distance};
        let mut added = 0usize;
        for (key, ptr) in pairs {
            // G3 (#168): cross-stage dedup rides only the hybrid path —
            // widening + fallback stages exist only when `extra` filters
            // are present, so an unfiltered single-stage call would clone
            // + hash every candidate key for a set that is never read
            // again (measured −12% on the degenerate Vec lane; −31% on
            // 1000-doc rejects).
            if !extra.is_empty() && !seen.insert(key.clone()) {
                continue;
            }
            // ponytail: shared read — scoring decodes from the live Arc,
            // no per-row clone (same rule as every other scan arm now).
            let bytes = match storage.read_pointer_shared(ptr) {
                Ok(Some(b)) => b,
                _ => continue,
            };
            let mut doc = match HakoDoc::decode(&bytes) {
                Some(d) => d,
                None => continue,
            };
            // #538 review: admission decides on resolved values - a
            // skeleton BlobLink false-misses identical bytes here.
            if crate::query::executor::worker::doc_has_links(&doc) {
                match storage.blob_manager.as_deref() {
                    Some(bm) => {
                        let _ = crate::query::executor::worker::inflate_blobs(&mut doc, bm);
                    }
                    None => continue,
                }
            }
            if !crate::query::filter::extras_match(&doc, extra) {
                continue;
            }
            // Missing / non-binary / dim-mismatched fields can't be
            // ranked — skip (fail-closed, same rule as the planner).
            // Blob-resident embeddings resolve single (durable: the
            // indexer drains the flush queue before queries read).
            let dv = match doc.get(field) {
                Some(Value::Binary(b)) => decode_f32s(b).unwrap_or_default(),
                Some(Value::BlobLink { offset, len }) => {
                    match storage.blob_manager.as_deref() {
                        Some(bm) => match crate::query::executor::worker::resolve_single_blob_in_worker(bm, *offset, *len) {
                            Value::Binary(b) => decode_f32s(&b).unwrap_or_default(),
                            _ => continue,
                        },
                        None => continue,
                    }
                }
                _ => continue,
            };
            if dv.len() != qv.len() {
                continue;
            }
            scored.push((distance(metric, qv, &dv), key.clone(), ptr.clone()));
            added += 1;
        }
        added
    }

    /// ANN-candidate id list → live (id, pointer) pairs: deleted or
    /// vanished candidates drop (same liveness rule as every scan arm).
    fn knn_pairs_from_ids(storage: &StorageEngine, ids: &[String]) -> Vec<(String, Pointer)> {
        ids.iter()
            .filter_map(|id| {
                storage.index.get(id.as_str()).and_then(|ptr| {
                    if matches!(ptr, Pointer::Deleted { .. }) {
                        None
                    } else {
                        Some((id.clone(), ptr.clone()))
                    }
                })
            })
            .collect()
    }

    /// Every live key — the exact fallback candidate set.
    fn knn_pairs_brute(storage: &StorageEngine) -> Vec<(String, Pointer)> {
        storage
            .index
            .iter()
            .filter(|(_, p)| !matches!(p, Pointer::Deleted { .. }))
            .map(|(k, p)| (k.clone(), p.clone()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_single_scan(
        &self,
        storage: &StorageEngine,
        indexes: &IndexManager,
        plan: &QueryPlan,
        scan: &ScanType,
        limit: Option<usize>,
        offset: Option<usize>,
        apply_offset: bool,
    ) -> Result<Vec<(String, Pointer)>> {
        // Change from Vec<u8> to Pointer. When offset is pushed into the
        // bounded range walk, the page budget excludes the skipped prefix.
        let skip_in_scan = if apply_offset { offset.unwrap_or(0) } else { 0 };
        let max_ids = limit
            .map(|l| if apply_offset { l.saturating_sub(skip_in_scan) } else { l })
            .unwrap_or(usize::MAX);
        let collection = plan.collection.as_str();

        match scan {
            ScanType::FullCollection => {
                Ok(storage
                    .index
                    .iter()
                    // FIX: Added check to skip Pointer::Deleted
                    .filter(|(_, p)| !matches!(p, Pointer::Deleted { .. }))
                    .take(max_ids)
                    .map(|(k, p)| (k.clone(), p.clone()))
                    .collect())
            }

            // Direct slice over sorted_keys. Used by the planner for queries
            // that order by `id` (or no order at all) and have no usable
            // filter index — turns offset-of-N from O(N) into O(log N + limit).
            ScanType::SortedKeys { start_key, start_exclusive, reverse } => {
                let total = storage.sorted_keys.len();
                if total == 0 {
                    return Ok(Vec::new());
                }
                // #553: the offset may skip RAW sorted keys only when every
                // row the scan yields is a match. A residual matcher (a NOT
                // group, an elemMatch) makes the scan yield candidates: the
                // offset must cut over the matches, so the scan starts at
                // the anchor and the caller applies the offset.
                let raw_offset = if Self::scan_rows_are_matches(plan) { offset } else { None };
                // Descending, optional upper cursor bound (planner
                // guarantee): binary-search the anchor, walk backward —
                // O(log N + limit), no sort pass needed.
                if *reverse {
                    let (start, end) = match storage.sorted_key_range_reverse(
                        start_key.as_deref(),
                        *start_exclusive,
                        raw_offset,
                        limit,
                    ) {
                        Some(r) => r,
                        None => return Ok(Vec::new()),
                    };
                    let mut out = Vec::with_capacity(end.saturating_sub(start));
                    for key in storage.sorted_keys[start..end].iter().rev() {
                        if let Some(ptr) = storage.index.get(key) {
                            if !matches!(ptr, Pointer::Deleted { .. }) {
                                out.push((key.clone(), ptr.clone()));
                                if out.len() >= max_ids { break; }
                            }
                        }
                    }
                    return Ok(out);
                }

                // Ascending, optional cursor bound: binary search + slice.
                let (start_pos, end_pos) = match storage.sorted_key_range(
                    start_key.as_deref(),
                    *start_exclusive,
                    raw_offset,
                    limit,
                ) {
                    Some(r) => r,
                    None => return Ok(Vec::new()),
                };
                let mut out = Vec::with_capacity(end_pos.saturating_sub(start_pos));
                for key in &storage.sorted_keys[start_pos..end_pos] {
                    if let Some(ptr) = storage.index.get(key) {
                        if !matches!(ptr, Pointer::Deleted { .. }) {
                            out.push((key.clone(), ptr.clone()));
                            if out.len() >= max_ids { break; }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::SecondaryIndex { field, value } => {
                // let mut out = Vec::new();
                // if let Some(sec_map) = indexes.secondary.get(collection) {
                //     if let Some(index) = sec_map.get(field) {
                //         for doc_id in index.range_scan(value, value).iter() {
                //             let key = Self::make_key(collection, doc_id);
                //             if let Some(ptr) = storage.index.get(&key) {
                //                 // FIX: Ensure we don't return a deleted pointer found in secondary index
                //                 if !matches!(ptr, Pointer::Deleted { .. }) {
                //                     out.push((key, ptr.clone()));
                //                     if out.len() >= max_ids {
                //                         break;
                //                     }
                //                 }
                //             }
                //         }
                //     }
                // }
                // Ok(out)
                // CRITICAL FIX: Direct `get()` on the BTreeMap prevents array allocation
                let mut out = Vec::with_capacity(max_ids.min(256));
                if let Some(sec_map) = indexes.secondary.get(collection) {
                    if let Some(index) = sec_map.get(field) {
                        
                        // CRITICAL FIX: Direct `get()` on the BTreeMap prevents array allocation
                        if let Some(doc_ids) = index.get_map().get(value) {
                            // #452: the posting list is eventually consistent -
                            // re-check the row it returns while an index
                            // update is in flight (the plan carries the
                            // per-collection pending counter). The budget
                            // counts the VERIFIED rows, so a stale posting
                            // costs a fetch, never a wrong row and never a
                            // short page.
                            let live = LiveCheck::new(plan, storage);
                            for doc_id in doc_ids {
                                let key = Self::make_key(collection, doc_id);
                                let Some(ptr) = storage.index.get(&key) else {
                                    continue;
                                };
                                if matches!(ptr, Pointer::Deleted { .. }) {
                                    continue;
                                }
                                if let Some(live) = &live {
                                    if !live.accepts(&key, ptr) {
                                        continue;
                                    }
                                }
                                out.push((key, ptr.clone()));
                                if out.len() >= max_ids {
                                    break;
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::CompositeIndex {
                index_id,
                fields: _,
                values,
                reverse,
            } => {
                let mut out = Vec::with_capacity(max_ids.min(256));
                if let Some(idx) = indexes.composite.get(*index_id) {
                    let range = crate::index::composite::range_builder::build_prefix_range(&idx.definition, values);
                    // ponytail: bounded walk — the old code materialized the
                    // ENTIRE prefix (e.g. 666 keys for a hot value) and only
                    // then truncated via max_ids below.
                    // #444: the tree is eventually consistent, so the walk
                    // re-checks the row it fetched; the budget counts the
                    // VERIFIED rows, so a stale key costs a fetch, not a
                    // wrong row and not a short page.
                    let live = LiveCheck::new(plan, storage);
                    let mut push = |doc_id: &Arc<str>| -> bool {
                        if out.len() >= max_ids {
                            return false;
                        }
                        let Some(ptr) = storage.index.get(doc_id.as_ref()) else {
                            return true;
                        };
                        if matches!(ptr, Pointer::Deleted { .. }) {
                            return true;
                        }
                        if let Some(live) = &live {
                            if !live.accepts(doc_id.as_ref(), ptr) {
                                return true;
                            }
                        }
                        out.push((doc_id.to_string(), ptr.clone()));
                        true
                    };
                    let iter = idx.tree.range((
                        std::ops::Bound::Included(range.start),
                        std::ops::Bound::Included(range.end),
                    ));
                    // ponytail: the tree yields the rows in scan order
                    // (ascending, or descending when reverse), so no
                    // re-reversal — the old code rev'd because it always
                    // materialized ascending first.
                    if *reverse {
                        for (_, doc_id) in iter.rev() {
                            if !push(doc_id) {
                                break;
                            }
                        }
                    } else {
                        for (_, doc_id) in iter {
                            if !push(doc_id) {
                                break;
                            }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::CompositeIndexRange { index_id, ranges, reverse } => {
                let mut out = Vec::with_capacity(max_ids.min(256));
                let mut skipped = 0usize;
                if let Some(idx) = indexes.composite.get(*index_id) {
                    // #444: the tree is eventually consistent — re-check the
                    // row; the offset and the budget count the VERIFIED rows.
                    let live = LiveCheck::new(plan, storage);
                    let mut push = |doc_id: &Arc<str>| -> bool {
                        if out.len() >= max_ids {
                            return false;
                        }
                        let Some(ptr) = storage.index.get(doc_id.as_ref()) else {
                            return true;
                        };
                        if matches!(ptr, Pointer::Deleted { .. }) {
                            return true;
                        }
                        if let Some(live) = &live {
                            if !live.accepts(doc_id.as_ref(), ptr) {
                                return true;
                            }
                        }
                        // The offset counts the verified rows: a stale key must
                        // not eat one of the skipped slots.
                        if skipped < skip_in_scan {
                            skipped += 1;
                            return true;
                        }
                        out.push((doc_id.to_string(), ptr.clone()));
                        true
                    };
                    for (start_bound, end_bound) in ranges {
                        // An inverted range (a filter that cannot match)
                        // would panic the map, and it matches no row (#473).
                        if Self::range_is_empty(start_bound, end_bound) {
                            continue;
                        }
                        let iter = idx.tree.range((start_bound.clone(), end_bound.clone()));

                        let mut full = false;
                        if *reverse {
                            for (_, doc_id) in iter.rev() {
                                if !push(doc_id) {
                                    full = true;
                                    break;
                                }
                            }
                        } else {
                            for (_, doc_id) in iter {
                                if !push(doc_id) {
                                    full = true;
                                    break;
                                }
                            }
                        }
                        if full { break; }
                    }
                }
                Ok(out)
            }

            // ScanType::SecondaryIndexRange { field, start, end, reverse } => {
            //     let mut out = Vec::new();
            //     if let Some(sec_map) = indexes.secondary.get(collection) {
            //         if let Some(index) = sec_map.get(field) {
            //             let range_iter = index.get_map().range((start.clone(), end.clone()));
                        
            //             // CRITICAL FIX: Iterate lazily
            //             if *reverse {
            //                 for (_, ids) in range_iter.rev() {
            //                     for doc_id in ids {
            //                         if let Some(ptr) = storage.index.get(doc_id) {
            //                             if !matches!(ptr, Pointer::Deleted { .. }) {
            //                                 out.push((doc_id.clone(), ptr.clone()));
            //                                 if out.len() >= max_ids { break; }
            //                             }
            //                         }
            //                     }
            //                     if out.len() >= max_ids { break; }
            //                 }
            //             } else {
            //                 for (_, ids) in range_iter {
            //                     for doc_id in ids {
            //                         if let Some(ptr) = storage.index.get(doc_id) {
            //                             if !matches!(ptr, Pointer::Deleted { .. }) {
            //                                 out.push((doc_id.clone(), ptr.clone()));
            //                                 if out.len() >= max_ids { break; }
            //                             }
            //                         }
            //                     }
            //                     if out.len() >= max_ids { break; }
            //                 }
            //             }
            //         }
            //     }
            //     Ok(out)
            // }

            ScanType::SecondaryIndexRange { field, start, end, reverse } => {
                let mut out = Vec::with_capacity(max_ids.min(256));
                let mut skipped = 0usize;
                if let Some(sec_map) = indexes.secondary.get(collection) {
                    if let Some(index) = sec_map.get(field) {
                        // An inverted range (a filter that cannot match:
                        // `x >= 10 AND x <= -10`) would panic the map, and
                        // it matches no row (#472).
                        if !Self::range_is_empty(start, end) {
                        let range_iter = index.get_map().range((start.clone(), end.clone()));

                        // #452: the posting list is eventually consistent -
                        // re-check the row it returns while an index update
                        // is in flight. The budget counts the VERIFIED rows,
                        // so a stale posting costs a fetch, never a wrong row
                        // and never a short page.
                        //
                        // The OFFSET skip stays ahead of the storage lookup:
                        // the pushdown's whole point is to walk the skipped
                        // prefix without touching the storage (the skipped
                        // postings are not read, so they cost nothing).
                        let live = LiveCheck::new(plan, storage);
                        let mut push = |doc_id: &Arc<str>| -> bool {
                            if out.len() >= max_ids {
                                return false;
                            }
                            if skipped < skip_in_scan {
                                skipped += 1;
                                return true;
                            }
                            let Some(ptr) = storage.index.get(doc_id.as_ref()) else {
                                return true;
                            };
                            if matches!(ptr, Pointer::Deleted { .. }) {
                                return true;
                            }
                            if let Some(live) = &live {
                                if !live.accepts(doc_id.as_ref(), ptr) {
                                    return true;
                                }
                            }
                            out.push((doc_id.to_string(), ptr.clone()));
                            true
                        };

                        let mut full = false;
                        if *reverse {
                            for (_, ids) in range_iter.rev() {
                                for doc_id in ids.iter().rev() {
                                    if !push(doc_id) {
                                        full = true;
                                        break;
                                    }
                                }
                                if full { break; }
                            }
                        } else {
                            for (_, ids) in range_iter {
                                for doc_id in ids {
                                    if !push(doc_id) {
                                        full = true;
                                        break;
                                    }
                                }
                                if full { break; }
                            }
                        }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::CursorIndex { index_id, start, end, reverse } => {
                let mut out = Vec::with_capacity(max_ids.min(256));
                if let Some(idx) = indexes.composite.get(*index_id) {
                    let iter = idx.tree.range((start.clone(), end.clone()));
                    
                    // CRITICAL FIX: Iterate lazily to prevent massive memory allocation
                    if *reverse {
                        for (_, doc_id) in iter.rev() {
                            if let Some(ptr) = storage.index.get(doc_id.as_ref()) {
                                if !matches!(ptr, Pointer::Deleted { .. }) {
                                    out.push((doc_id.to_string(), ptr.clone()));
                                    if out.len() >= max_ids { break; }
                                }
                            }
                        }
                    } else {
                        for (_, doc_id) in iter {
                            if let Some(ptr) = storage.index.get(doc_id.as_ref()) {
                                if !matches!(ptr, Pointer::Deleted { .. }) {
                                    out.push((doc_id.to_string(), ptr.clone()));
                                    if out.len() >= max_ids { break; }
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::VectorKnn { field, query, metric, extra } => {
                // Two-stage rescore: the search's int8 distances prune to
                // rescore_n, then exact rescore orders THOSE. ANN can only
                // drop rows, never invent them — recall is gated by the
                // duel harness (must hold 0.99). rescore_n always covers
                // max_ids (deep pages can't under-fill) and never exceeds
                // ef (never rescore more than surfaced). Fallback (no
                // complete graph): every live key, exact by construction.
                // Hybrid (extra filters): 2-stage (#156 Phase D) — ANN
                // over-fetches (×1/×4/×16, widening only on under-fill);
                // an exact full-scan fallback can only ADD rows, so the
                // served set is never worse than the old brute force.
                // Ties break on doc id.
                use crate::index::vector::decode_f32s;
                let qv = decode_f32s(query).unwrap_or_default();
                // ef sizing (P3): int8 graph distances are approximate, so
                // over-fetch generously. High dims compound routing error
                // per hop (duel: recall 0.62 at D=384/ef128), so the floor
                // steps 128→256 at D≥128.
                let floor = if qv.len() >= 128 { 256 } else { 128 };
                // #141-1: a per-def ef_search override rides the index
                // definition (persisted, syncs); None keeps the derived
                // formula (max_ids×8, clamped 128/256..20000).
                let ef = indexes
                    .vector
                    .get(collection)
                    .and_then(|m| m.get(field))
                    .and_then(|d| d.ef_search)
                    .unwrap_or_else(|| max_ids.saturating_mul(8).clamp(floor, 20_000));
                let need = max_ids.min(ef);
                let rescore_n = need.max((need.saturating_mul(4).max(32)).min(ef));
                // ANN gate (#156 Phase D): a complete graph serves both
                // unfiltered queries (proven single-stage path, shape
                // unchanged) AND filtered ones. #141 rule intact: ANN may
                // only drop rows — the exact rescore orders THOSE, and
                // the under-fill fallback can only add rows.
                let graph = indexes
                    .hnsw
                    .get(collection)
                    .and_then(|m| m.get(field))
                    .filter(|g| g.complete() && !g.is_empty());
                // Filtered traversal (#192): with extra filters, admission
                // is gated INSIDE the walk (only matching nodes enter the
                // beam/results), so `ef` isn't wasted on doomed candidates
                // and selective queries fill without the widening ladder.
                // The predicate decodes each newly visited node once
                // (cached); the scoring pass re-checks cheaply (same rule,
                // same tie-breaks — results identical to post-filter).
                let mut allow_cache: std::collections::HashMap<String, bool> =
                    std::collections::HashMap::new();
                let mut allow = |idx: usize| -> bool {
                    let id = match graph.as_ref() {
                        Some(g) => g.id_of(idx),
                        None => return false,
                    };
                    *allow_cache
                        .entry(id.to_string())
                        .or_insert_with(|| {
                            let key = Self::make_key(collection, id);
                            match storage.index.get(&key) {
                                Some(ptr) if !matches!(ptr, Pointer::Deleted { .. }) => {
                                    match storage.read_pointer_shared(ptr) {
                                        Ok(Some(b)) => HakoDoc::decode(&b)
                                            .map(|mut d| {
                                                // #538 review: resolve blob
                                                // links before admission
                                                // (same rule as the lane above).
                                                if crate::query::executor::worker::doc_has_links(&d) {
                                                    match storage.blob_manager.as_deref() {
                                                        Some(bm) => {
                                                            let _ = crate::query::executor::worker::inflate_blobs(&mut d, bm);
                                                        }
                                                        None => return false,
                                                    }
                                                }
                                                crate::query::filter::extras_match(&d, extra)
                                            })
                                            .unwrap_or(false),
                                        _ => false,
                                    }
                                }
                                _ => false,
                            }
                        })
                };
                let cand_ids: Option<Vec<String>> = match graph.as_ref() {
                    Some(g) if extra.is_empty() => Some(
                        g.search(&qv, ef)
                            .into_iter()
                            .take(rescore_n)
                            .map(|(_, idx)| g.id_of(idx).to_string())
                            .collect(),
                    ),
                    Some(g) => Some(
                        g.search_filtered(&qv, ef, &mut allow)
                            .into_iter()
                            .take(ef)
                            .map(|(_, idx)| g.id_of(idx).to_string())
                            .collect(),
                    ),
                    None => None,
                };
                let pairs: Vec<(String, Pointer)> = match &cand_ids {
                    Some(ids) => Self::knn_pairs_from_ids(storage, ids),
                    None => Self::knn_pairs_brute(storage),
                };
                let mut scored: Vec<(f64, String, Pointer)> = Vec::new();
                // One shared `seen` across stages: widened re-searches
                // re-surface earlier ids and the fallback must not
                // re-score them either — each id decodes/filters once.
                let mut seen: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                Self::score_vector_batch(storage, &pairs, field, &qv, *metric, extra, &mut seen, &mut scored);
                // Stage continuation (filtered only): widen ×4/×16 while
                // under-filled; ef ≥ graph size or a filled window stops
                // it; then one exact full scan if still short — union
                // (ANN ∪ brute) with exact rescore = the same top-k the
                // brute force alone would produce.
                if !extra.is_empty() {
                    if let Some(g) = graph.as_ref() {
                        for over in [4usize, 16] {
                            let stag = ef.saturating_mul(over).min(g.len());
                            if stag <= ef || scored.len() >= max_ids {
                                break;
                            }
                            // Widening rides the same filtered walk (#192):
                            // a bigger beam still admits matches only.
                            let ids: Vec<String> = g
                                .search_filtered(&qv, stag, &mut allow)
                                .into_iter()
                                .take(stag)
                                .map(|(_, idx)| g.id_of(idx).to_string())
                                .collect();
                            let pairs = Self::knn_pairs_from_ids(storage, &ids);
                            Self::score_vector_batch(storage, &pairs, field, &qv, *metric, extra, &mut seen, &mut scored);
                            if scored.len() >= max_ids || stag == g.len() {
                                break;
                            }
                        }
                        if scored.len() < max_ids {
                            let pairs = Self::knn_pairs_brute(storage);
                            Self::score_vector_batch(storage, &pairs, field, &qv, *metric, extra, &mut seen, &mut scored);
                        }
                    }
                }
                // NaN-free by construction (zero-norm guards in vector.rs),
                // so total_cmp is a true order here.
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                Ok(scored
                    .into_iter()
                    .take(max_ids)
                    .map(|(_, k, p)| (k, p))
                    .collect())
            }

            ScanType::InvertedIndex { field, query, prefix } => {
                let mut out = Vec::new();
                if let Some(fts_map) = indexes.fts.get(collection) {
                    if let Some(index) = fts_map.get(field) {
                        let doc_ids = if *prefix {
                            index.search_prefix(query)
                        } else {
                            index.search(query)
                        };
                        if let Some(doc_ids) = doc_ids {
                            for doc_id in doc_ids.iter().take(max_ids) {
                                let key = Self::make_key(collection, doc_id);
                                if let Some(ptr) = storage.index.get(&key) {
                                    // out.push((key, ptr.clone()));
                                    if !matches!(ptr, Pointer::Deleted { .. }) {
                                        out.push((key, ptr.clone()));
                                        if out.len() >= max_ids {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }

            ScanType::UnionIndex { scans } => {
                let mut unique_results = HashMap::new();
                for sub_scan in scans {
                    // Recursively execute sub-scans (Eq lookups for each item in the "IN" array)
                    let results = self.execute_single_scan(storage, indexes, plan, sub_scan, None, None, false)?;
                    for (id, ptr) in results {
                        unique_results.insert(id, ptr); 
                    }
                }
                let mut out: Vec<_> = unique_results.into_iter().collect();
                // Re-apply limits after union
                if let Some(l) = limit { out.truncate(l); }
                Ok(out)
            }

            // Graph BFS crosses collections — the single-shard scan
            // paths (projected/raw/walk) cannot run it. Loud error, never
            // silent empty: traverse over `query()` (issue #53).
            ScanType::Traverse { .. } => {
                Err(crate::error::HakoError::Corrupt(
                    "traverse scans need the decoded query path (use query(), not raw/projected/walk)".into(),
                ))
            }

        }
    }

    /// Covering read (hakodb#388): a composite scan whose fields cover the
    /// result answers from the index bytes — the document body is never
    /// walked, so a page costs one header parse per row instead of a full
    /// field walk.
    ///
    /// Fail-closed: a shape the index cannot answer (a field the composite
    /// does not carry, a value the key does not encode losslessly) falls
    /// back to the pointer path — row by row.
    fn execute_covering_scan(
        &self,
        storage_arc: &Arc<RwLock<StorageEngine>>,
        indexes: &IndexManager,
        plan: &QueryPlan,
        skip_in_scan: usize,
        max_ids: usize,
    ) -> Option<Vec<(String, HakoDoc)>> {
        // #444: an index update in flight means the tree can still carry a
        // row's previous value. The covering path builds the row from the KEY
        // and never reads the document, so it cannot verify - it must not
        // answer from the tree while an update is in flight (the pointer
        // path verifies the row it returns).
        if index_update_in_flight(plan) {
            return None;
        }
        // Only an index-satisfied, order-satisfied composite scan can be
        // answered from the index: anything the executor still has to
        // verify or sort needs the document.
        if plan.projection.is_empty()
            || !plan.filters_satisfied_by_index
            || !plan.or_groups.is_empty()
            || !plan.elem_match.is_empty()
            || !plan.not_groups.is_empty()
            || !plan.order_by_satisfied
            // The scan limit is the row budget. Without one the walk would
            // decode every row of the range and throw all but `limit` away —
            // the pointer path stops at the limit. Only a plan with a known
            // budget can be answered from the index.
            || plan.scan_limit.is_none()
        {
            return None;
        }
        let ScanType::CompositeIndexRange { index_id, ranges, reverse } = &plan.scan else {
            return None;
        };
        let idx = indexes.composite.get(*index_id)?;
        let def = &idx.definition;
        // A unique+dense composite materialises a missing field as NULL, so
        // its key can hold a value the document does not have. Only a
        // composite that indexes a document with EVERY field can answer.
        if def.unique && !def.sparse {
            return None;
        }
        // The result carries the projection plus the ORDER BY fields (the
        // pointer path decodes them too; the engine prunes them later).
        // `id` and `_time` are not body fields — the key cannot reproduce
        // them, so those shapes keep the pointer path.
        let mut names: Vec<&str> = Vec::new();
        for f in plan
            .projection
            .iter()
            .map(|p| p.as_str())
            .chain(plan.order_by.iter().map(|o| o.field.as_str()))
        {
            // `id`/`_time` are not body fields — the key cannot reproduce
            // them. A dotted name is a nested path: the pointer path decodes
            // the whole top-level field and the engine prunes it, so the
            // index's flat value is not the same shape.
            if f == "id" || f == "_time" || f.contains('.') {
                return None;
            }
            if !names.contains(&f) {
                names.push(f);
            }
        }
        if names.is_empty() {
            return None;
        }
        // The document's fields are sorted by name — match that order exactly.
        names.sort_unstable();
        let mut composite_pos = Vec::with_capacity(names.len());
        for n in &names {
            let pos = def.fields.iter().position(|f| f.field == *n)?;
            composite_pos.push(pos);
        }
        // The decoder walks the composite's fields in index order.
        let mut wanted = composite_pos.clone();
        wanted.sort_unstable();
        wanted.dedup();
        let mut slot_of_field = Vec::with_capacity(names.len());
        for c in &composite_pos {
            let slot = wanted.iter().position(|w| w == c)?;
            slot_of_field.push(slot);
        }
        let cover = CoveringScan {
            def,
            wanted,
            slot_of_field,
            names: names
                .iter()
                .map(|n| crate::document::hako_doc::intern_field(n))
                .collect(),
            prefixes: crate::document::value::projection_prefixes(&plan.projection),
        };

        let storage = storage_arc.read().unwrap();
        let mut out: Vec<(String, HakoDoc)> = Vec::new();
        let mut values: Vec<Value> = Vec::with_capacity(cover.wanted.len());
        let mut skipped = 0usize;
        for (start_bound, end_bound) in ranges {
            // An inverted range (a filter that cannot match) would panic the
            // map, and it matches no row (#473).
            if Self::range_is_empty(start_bound, end_bound) {
                continue;
            }
            let iter = idx.tree.range((start_bound.clone(), end_bound.clone()));
            if *reverse {
                for (key, doc_id) in iter.rev() {
                    if skipped < skip_in_scan {
                        skipped += 1;
                        continue;
                    }
                    Self::covering_row(
                        &storage, plan, &cover, key.as_bytes(), doc_id, &mut values, &mut out,
                    );
                    if out.len() >= max_ids {
                        break;
                    }
                }
            } else {
                for (key, doc_id) in iter {
                    if skipped < skip_in_scan {
                        skipped += 1;
                        continue;
                    }
                    Self::covering_row(
                        &storage, plan, &cover, key.as_bytes(), doc_id, &mut values, &mut out,
                    );
                    if out.len() >= max_ids {
                        break;
                    }
                }
            }
            if out.len() >= max_ids {
                break;
            }
        }
        // A row that fell back to the document can carry a blob link — the
        // fast path resolves those after its decode loop, so do the same.
        if !plan.defer_blobs {
            if let Some(bm) = storage.blob_manager.as_ref() {
                if out
                    .iter()
                    .any(|(_, doc)| crate::query::executor::worker::doc_has_links(doc))
                {
                    use rayon::prelude::*;
                    out.par_iter_mut().for_each(|(_, doc)| {
                        let _ = crate::query::executor::worker::inflate_blobs(doc, bm);
                    });
                }
            }
        }
        COVERING_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(out)
    }

    /// One covering-read row (hakodb#388): the projected values come from
    /// the composite key; the document supplies the write timestamp and the
    /// liveness check.
    #[allow(clippy::too_many_arguments)]
    fn covering_row(
        storage: &StorageEngine,
        plan: &QueryPlan,
        cover: &CoveringScan<'_>,
        key: &[u8],
        doc_id: &str,
        values: &mut Vec<Value>,
        out: &mut Vec<(String, HakoDoc)>,
    ) {
        // Liveness: an index entry whose document has since been deleted
        // must not answer (the pointer path skips it too).
        let Some(ptr) = storage.index.get(doc_id) else { return; };
        if matches!(ptr, Pointer::Deleted { .. }) {
            return;
        }
        // The write timestamp lives in the document header — the index does
        // not carry it.
        let Ok(Some(bytes)) = storage.read_pointer_shared(ptr) else { return; };
        let Some(view) = HakoDocView::new(&bytes) else { return; };
        values.clear();
        let decoded = crate::index::composite::key_encoder::decode_composite_values(
            cover.def,
            key,
            &cover.wanted,
            values,
        );
        // The index encodes ServerTimestamp as Null (the same fallback the
        // secondary index uses), so a Null in the key cannot tell the two
        // apart — that row comes from the document.
        let ambiguous_null = decoded && values.iter().any(|v| matches!(v, Value::Null));
        if !decoded || ambiguous_null {
            // The key does not carry the value losslessly — fall back to the
            // document for this row.
            if let Some(doc) = crate::query::executor::worker::unified_match_projected_doc(
                doc_id, &bytes, plan, &cover.prefixes, &mut crate::query::executor::worker::BlobCtx::new(storage.blob_manager.as_ref()),
            ) {
                out.push((doc_id.to_string(), doc));
            }
            return;
        }
        let mut fields = Vec::with_capacity(cover.names.len());
        for (k, name) in cover.names.iter().enumerate() {
            let slot = cover.slot_of_field[k];
            let value = std::mem::replace(&mut values[slot], Value::Null);
            fields.push((name.clone(), value));
        }
        out.push((doc_id.to_string(), HakoDoc { fields, _time: view._time }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::filter::{Filter, Operator};
    use crate::query::order::OrderBy;
    use crate::query::plan::{QueryPlan, ScanType};
    use crate::query::query::Query;
    use std::ops::Bound;

    /// The residual shape of the `full_scan` lane: an unindexed Eq filter,
    /// an indexed ORDER BY, a limit - and no pushed scan page.
    fn residual_plan(projection: Vec<String>) -> QueryPlan {
        let mut q = Query::new("records");
        q.filters.push(Filter {
            field: "name".into(),
            op: Operator::Eq,
            value: crate::document::value::Value::String("name-7".into()),
        });
        q.order_by.push(OrderBy {
            field: "key".into(),
            ascending: true,
        });
        q.limit = Some(100);
        QueryPlan {
            collection: "records".into(),
            scan: ScanType::SecondaryIndexRange {
                field: "key".into(),
                start: Bound::Unbounded,
                end: Bound::Unbounded,
                reverse: false,
            },
            filters: q.filters.clone(),
            or_groups: Vec::new(),
            not_groups: Vec::new(),
            elem_match: Vec::new(),
            order_by: q.order_by.clone(),
            limit: q.limit,
            offset: None,
            projection,
            scan_limit: None,
            order_by_satisfied: true,
            filters_satisfied_by_index: false,
            defer_blobs: false,
            raw: false,
            has_cursor_bounds: false,
            cursor_window: None,
            index_pending: None,
        }
    }

    /// #399: a projected residual page rides the fused lane (it used to
    /// decline and materialise every candidate).
    #[test]
    fn projected_residual_plan_is_eligible() {
        let plan = residual_plan(vec!["key".into(), "score".into()]);
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        // The raw egress hands out stored bytes: a projection means nothing
        // there, so its contract stays as it was.
        assert!(!ParallelQueryExecutor::raw_residual_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(
            &residual_plan(Vec::new())
        ));
    }

    /// A pushed scan page still declines: the page cut is over candidates
    /// there, not over matches, so the two lanes would disagree.
    #[test]
    fn pushed_scan_page_still_declines() {
        let mut plan = residual_plan(Vec::new());
        plan.scan_limit = Some(100);
        assert!(!ParallelQueryExecutor::residual_filter_eligible(&plan));
    }

    /// #577 (#407 G5): the `id`-ordered slice with a deep offset rides the
    /// fused lane. The veto ("the SortedKeys scan applies the offset inside
    /// its own walk") was stale since #553: the scan applies its own offset
    /// only when every row it yields is a match, and this lane serves only
    /// the plans whose filters the index did NOT answer - so the offset cuts
    /// over the MATCHES in both.
    #[test]
    fn the_id_ordered_slice_with_a_deep_offset_is_eligible() {
        let mut plan = residual_plan(Vec::new());
        plan.scan = ScanType::SortedKeys {
            start_key: None,
            start_exclusive: false,
            reverse: false,
        };
        plan.offset = Some(500);
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));
        assert!(ParallelQueryExecutor::projected_residual_eligible(&plan));
    }

    /// #418 (the #399 G1 round): a mixed predicate list - one byte-safe `Eq`
    /// plus a semantic conjunct - rides the fused lane. The gate used to
    /// refuse it, so the lane materialised every candidate.
    #[test]
    fn mixed_predicate_plan_is_eligible() {
        let mut plan = residual_plan(Vec::new());
        plan.filters.push(Filter {
            field: "score".into(),
            op: Operator::Gte,
            value: crate::document::value::Value::Int(100),
        });
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));
    }

    /// #407 G4: a cursor page rides the fused lane when the SCAN carries
    /// the bounds. The veto is only needed when the plan still carries the
    /// window - the legacy pipeline applies it in PHASE 6, the fused lane
    /// does not.
    /// #579 (#407 G7): the OR groups, the elemMatch clauses and the NOT
    /// groups are matcher passes - but the per-row matcher decides them,
    /// so the lane serves them. They used to be refused here, which sent
    /// every such query to the materialising path (every candidate
    /// materialised and decoded).
    #[test]
    fn the_matcher_pass_shapes_are_eligible() {
        let name_eq = Filter {
            field: "name".into(),
            op: Operator::Eq,
            value: crate::document::value::Value::String("name-7".into()),
        };

        let mut plan = residual_plan(Vec::new());
        plan.or_groups.push(vec![name_eq.clone()]);
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));
        assert!(ParallelQueryExecutor::projected_residual_eligible(&plan));

        let mut plan = residual_plan(Vec::new());
        plan.elem_match.push(crate::query::query::ElemMatch {
            field: "tags".into(),
            filters: vec![name_eq.clone()],
        });
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));
        assert!(ParallelQueryExecutor::projected_residual_eligible(&plan));

        let mut plan = residual_plan(Vec::new());
        plan.not_groups.push(crate::query::filter::FilterGroup {
            logic: crate::query::filter::FilterLogic::And,
            filters: vec![name_eq],
        });
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));
        assert!(ParallelQueryExecutor::projected_residual_eligible(&plan));
    }

    #[test]
    fn a_cursor_page_whose_scan_carries_the_bounds_is_eligible() {
        // The bounds ride the walk: the planner cleared the window.
        let mut plan = residual_plan(Vec::new());
        plan.has_cursor_bounds = true;
        plan.cursor_window = None;
        assert!(ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(ParallelQueryExecutor::raw_residual_eligible(&plan));

        // The plan still carries the window (the scan cannot carry it):
        // the fused lane must decline - it would skip the window.
        let mut plan = residual_plan(Vec::new());
        plan.has_cursor_bounds = true;
        plan.cursor_window = Some(crate::query::cursor::CursorWindow {
            start_at: Some(vec![crate::document::value::Value::Int(1)]),
            ..Default::default()
        });
        assert!(!ParallelQueryExecutor::residual_filter_eligible(&plan));
    }

    /// #543 (study #407 G3): the index-only aggregation over a range
    /// filter - and the safety rule that keeps it exact.
    ///
    /// The plan is the shape the helper owns: one range filter on the
    /// aggregate's own field.
    fn range_plan(field: &str, op: Operator, value: crate::document::value::Value) -> QueryPlan {
        let mut plan = residual_plan(Vec::new());
        plan.filters.clear();
        plan.filters.push(Filter {
            field: field.into(),
            op,
            value,
        });
        // The lane's shape is a WHOLE range: no page, no window.
        plan.limit = None;
        plan.offset = None;
        plan.scan_limit = None;
        plan
    }

    /// The index with `n` = 10, 20, 30 (one bucket each).
    fn range_index() -> crate::index::manager::IndexManager {
        let mut idx = crate::index::manager::IndexManager::default();
        idx.create_secondary_index("records", "n");
        for (doc, n) in [("a", 10i64), ("b", 20), ("c", 30)] {
            let key = crate::index::index_key::IndexKey::from(
                crate::index::index_key::encode_scalar(&crate::document::value::Value::Int(n)),
            );
            let sec = idx.secondary.get_mut("records").unwrap().get_mut("n").unwrap();
            sec.insert(key, doc.to_string());
        }
        idx
    }

    /// The helper answers the range shape: the buckets in the range are the
    /// answer, with no document read.
    #[test]
    fn the_range_aggregation_answers_the_range_shape() {
        let idx = range_index();
        let plan = range_plan(
            "n",
            Operator::Gte,
            crate::document::value::Value::Int(20),
        );
        let res = ParallelQueryExecutor::range_aggregation(
            &idx,
            &plan,
            &[crate::query::query::AggregateOp::Sum("n".into())],
        )
        .expect("the range shape is the helper's");
        assert_eq!(res["sum_n"], 50.0); // 20 + 30
        let count = ParallelQueryExecutor::range_aggregation(
            &idx,
            &plan,
            &[crate::query::query::AggregateOp::Count],
        )
        .expect("the range shape is the helper's");
        assert_eq!(count["count"], 2.0);
    }

    /// The lane FIRES: an empty storage with the index's postings answers
    /// the aggregate from the index. The sweep below would answer 0 (it
    /// reads the documents - there are none), so the answer proves the
    /// index-only path ran.
    #[test]
    fn the_range_aggregation_answers_without_reading_the_documents() {
        let dir = std::env::temp_dir().join(format!(
            "hako-range-agg-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cfg = crate::config::HakoConfig {
            durability_mode: crate::config::DurabilityMode::Manual,
            ..Default::default()
        };
        let storage = std::sync::Arc::new(std::sync::RwLock::new(
            crate::storage::engine::StorageEngine::open(
                &dir,
                &cfg,
                "records".into(),
                None,
            )
            .expect("storage"),
        ));
        let idx = range_index();
        let plan = range_plan(
            "n",
            Operator::Gte,
            crate::document::value::Value::Int(20),
        );
        let res = ParallelQueryExecutor::new(2)
            .execute_aggregation(
                storage,
                &idx,
                plan,
                &[crate::query::query::AggregateOp::Sum("n".into())],
            )
            .expect("aggregate");
        assert_eq!(res["sum_n"], 50.0); // 20 + 30 - the index's answer
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The safety rule: a field that holds a key of another type is not
    /// the helper's - the semantic comparison bridges the types, so the
    /// index's range could miss a row the scan matches.
    #[test]
    fn the_range_aggregation_declines_a_mixed_type_field() {
        let mut idx = range_index();
        let key = crate::index::index_key::IndexKey::from(
            crate::index::index_key::encode_scalar(&crate::document::value::Value::String("40".into())),
        );
        let sec = idx.secondary.get_mut("records").unwrap().get_mut("n").unwrap();
        sec.insert(key, "d".to_string());

        let plan = range_plan(
            "n",
            Operator::Gte,
            crate::document::value::Value::Int(20),
        );
        assert!(
            ParallelQueryExecutor::range_aggregation(
                &idx,
                &plan,
                &[crate::query::query::AggregateOp::Count],
            )
            .is_none(),
            "a mixed-type field must fall back to the scan"
        );
    }

    /// The safety rule, the other way: a Float field is not the helper's
    /// either - the index's Float order is the IEEE TOTAL order (NaN above
    /// every number, `-0.0` below `0.0`) while the scan's is the partial
    /// order (`-0.0 == 0.0`, NaN matches nothing).
    #[test]
    fn the_range_aggregation_declines_a_float_field() {
        let mut idx = crate::index::manager::IndexManager::default();
        idx.create_secondary_index("records", "n");
        for (doc, v) in [("a", 10.0f64), ("b", 20.0)] {
            let key = crate::index::index_key::IndexKey::from(
                crate::index::index_key::encode_scalar(&crate::document::value::Value::Float(v)),
            );
            let sec = idx.secondary.get_mut("records").unwrap().get_mut("n").unwrap();
            sec.insert(key, doc.to_string());
        }
        let plan = range_plan(
            "n",
            Operator::Gte,
            crate::document::value::Value::Int(20),
        );
        assert!(
            ParallelQueryExecutor::range_aggregation(
                &idx,
                &plan,
                &[crate::query::query::AggregateOp::Count],
            )
            .is_none(),
            "a Float field must fall back to the scan"
        );
    }

    /// A paged query is not the helper's shape: the sweep below answers a
    /// PAGE (the limit cuts the match set), the index's range is the whole
    /// range.
    #[test]
    fn the_range_aggregation_declines_a_paged_query() {
        let idx = range_index();
        let mut plan = range_plan(
            "n",
            Operator::Gte,
            crate::document::value::Value::Int(20),
        );
        plan.limit = Some(1);
        assert!(
            ParallelQueryExecutor::range_aggregation(
                &idx,
                &plan,
                &[crate::query::query::AggregateOp::Count],
            )
            .is_none(),
            "a limited query must fall back to the sweep"
        );
    }

    /// Without a byte-safe `Eq` conjunct there is nothing for the byte
    /// compare to decide, so the lane keeps the legacy path.
    #[test]
    fn a_plan_without_a_byte_safe_eq_still_declines() {
        let mut plan = residual_plan(Vec::new());
        plan.filters.clear();
        plan.filters.push(Filter {
            field: "score".into(),
            op: Operator::Gte,
            value: crate::document::value::Value::Int(100),
        });
        assert!(!ParallelQueryExecutor::residual_filter_eligible(&plan));
        assert!(!ParallelQueryExecutor::raw_residual_eligible(&plan));
    }

    /// #444: a stale composite key must not return the row that moved away.
    ///
    /// The index is eventually consistent: the worker applies an update
    /// asynchronously, so between the write and the apply the tree still
    /// carries the document's OLD key. The scan re-checks the row it returns
    /// while an update is in flight, so a stale entry costs a fetch instead
    /// of a wrong row - and the limit counts the VERIFIED rows, so the page
    /// stays full.
    #[test]
    fn a_stale_composite_key_does_not_return_the_row() {
        use crate::config::{DurabilityMode, HakoConfig};
        use crate::document::hako_doc::HakoDoc;
        use crate::document::value::Value;
        use crate::engine::Hako;
        use crate::index::composite::definition::SortDirection;
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!(
            "hako-444-stale-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let db = Hako::open(
            &dir,
            HakoConfig {
                durability_mode: DurabilityMode::Manual,
                ..Default::default()
            },
        )
        .expect("open");

        // Three rows under one composite prefix.
        for (id, score) in [("r1", 5), ("r2", 6), ("r3", 7)] {
            let mut doc = HakoDoc::default();
            doc.insert("name", Value::String("mango".into()));
            doc.insert("score", Value::Int(score));
            db.put("records", id, &doc).expect("put");
        }
        db.create_composite_index(
            "records",
            vec![
                ("name".to_string(), SortDirection::Asc),
                ("score".to_string(), SortDirection::Asc),
            ],
        )
        .expect("composite");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // r1 moves away: the worker drops its old key.
        let mut moved = HakoDoc::default();
        moved.insert("name", Value::String("apple".into()));
        moved.insert("score", Value::Int(5));
        db.put("records", "r1", &moved).expect("put");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // The stale key lands (the shape the backfill race leaves behind:
        // the tree points at a document that no longer carries the value).
        {
            let mut mgr = db.indexes.write().unwrap();
            let idx_id = mgr
                .composite
                .indexes_for_collection("records")
                .next()
                .expect("the composite index")
                .definition
                .id;
            let idx = mgr.composite.get_mut(idx_id).expect("the composite index");
            let mut old = HakoDoc::default();
            old.insert("name", Value::String("mango".into()));
            old.insert("score", Value::Int(5));
            let values = idx.document_values("r1", &old).expect("the old tuple");
            let key = crate::index::composite::key_encoder::encode_composite_key(
                &idx.definition,
                &values,
                "r1",
            );
            idx.tree.insert(
                crate::index::composite::key_encoder::CompositeKey::new(&idx.definition, key),
                Arc::from("r1"),
            );
        }

        // The scan that finds it: the plan trusts the index (the tree IS the
        // answer), but an index update is in flight, so the row must be
        // verified against the document before it is returned.
        let mut q = Query::new("records");
        q.filters.push(Filter {
            field: "name".into(),
            op: Operator::Eq,
            value: Value::String("mango".into()),
        });
        q.limit = Some(2);
        let indexes = db.indexes.read().unwrap();
        let mut plan = crate::query::planner::QueryPlanner::plan(&q, &indexes, 3, 1, true, true);
        assert!(
            plan.filters_satisfied_by_index,
            "the plan must trust the composite scan"
        );
        assert_eq!(plan.scan_limit, Some(2), "the limit rides the scan");
        plan.index_pending = Some(Arc::new(AtomicUsize::new(1)));

        let shard = db.get_shard("records").expect("shard");
        let storage = shard.read().unwrap();
        let executor = ParallelQueryExecutor::new(1);
        let ids: Vec<String> = executor
            .execute_single_scan(
                &storage,
                &indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                plan.offset,
                false,
            )
            .expect("scan")
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids,
            vec!["r2".to_string(), "r3".to_string()],
            "the stale key must not return the row that moved away, and the limit must count the verified rows"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #452: a stale secondary posting must not return the row that moved away.
    ///
    /// The posting list is eventually consistent: the worker applies an
    /// update asynchronously, so between the write and the apply the
    /// posting still carries the document's OLD value. The scan re-checks
    /// the row it returns while an update is in flight, so a stale posting
    /// costs a fetch instead of a wrong row - and the limit counts the
    /// VERIFIED rows, so the page stays full.
    #[test]
    fn a_stale_secondary_posting_does_not_return_the_row() {
        use crate::config::{DurabilityMode, HakoConfig};
        use crate::document::hako_doc::HakoDoc;
        use crate::document::value::Value;
        use crate::engine::Hako;
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!(
            "hako-452-stale-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let db = Hako::open(
            &dir,
            HakoConfig {
                durability_mode: DurabilityMode::Manual,
                ..Default::default()
            },
        )
        .expect("open");

        // 60 rows under one value: the planner's small-collection heuristic
        // only rides the index above 50 candidates per worker.
        for i in 0..60 {
            let mut doc = HakoDoc::default();
            doc.insert("name", Value::String("mango".into()));
            doc.insert("score", Value::Int(i));
            db.put("records", &format!("r{i:02}"), &doc).expect("put");
        }
        db.create_index("records", "name").expect("index");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // r00 moves away: the worker drops its old posting.
        let mut moved = HakoDoc::default();
        moved.insert("name", Value::String("apple".into()));
        moved.insert("score", Value::Int(0));
        db.put("records", "r00", &moved).expect("put");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // The stale posting lands (the shape the backfill race leaves
        // behind: the posting list points at a document that no longer
        // carries the value).
        {
            let mut mgr = db.indexes.write().unwrap();
            let key = crate::index::index_key::IndexKey::from(
                crate::index::index_key::encode_scalar(&Value::String("mango".into())));
            mgr.secondary
                .get_mut("records")
                .and_then(|m| m.get_mut("name"))
                .expect("the secondary index")
                .insert(key, "r00".to_string());
        }

        // The scan that finds it: the plan trusts the index (the posting
        // list IS the answer), but an index update is in flight, so the row
        // must be verified against the document before it is returned.
        let mut q = Query::new("records");
        q.filters.push(Filter {
            field: "name".into(),
            op: Operator::Eq,
            value: Value::String("mango".into()),
        });
        q.limit = Some(2);
        let indexes = db.indexes.read().unwrap();
        let mut plan = crate::query::planner::QueryPlanner::plan(&q, &indexes, 60, 1, true, true);
        assert!(
            plan.filters_satisfied_by_index,
            "the plan must trust the secondary scan"
        );
        assert!(
            matches!(plan.scan, ScanType::SecondaryIndex { .. }),
            "the scan must be the point scan, got {:?}",
            plan.scan
        );
        plan.index_pending = Some(Arc::new(AtomicUsize::new(1)));

        let shard = db.get_shard("records").expect("shard");
        let storage = shard.read().unwrap();
        let executor = ParallelQueryExecutor::new(1);
        let ids: Vec<String> = executor
            .execute_single_scan(
                &storage,
                &indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                plan.offset,
                false,
            )
            .expect("scan")
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids,
            vec!["r01".to_string(), "r02".to_string()],
            "the stale posting must not return the row that moved away, and the limit must count the verified rows"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #452: the same contract for the secondary RANGE scan (the bounds
    /// come from the filter, so the stale posting names a row that no
    /// longer satisfies it).
    #[test]
    fn a_stale_secondary_range_posting_does_not_return_the_row() {
        use crate::config::{DurabilityMode, HakoConfig};
        use crate::document::hako_doc::HakoDoc;
        use crate::document::value::Value;
        use crate::engine::Hako;
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!(
            "hako-452-range-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let db = Hako::open(
            &dir,
            HakoConfig {
                durability_mode: DurabilityMode::Manual,
                ..Default::default()
            },
        )
        .expect("open");

        for i in 0..60 {
            let mut doc = HakoDoc::default();
            doc.insert("score", Value::Int(i));
            db.put("records", &format!("r{i:02}"), &doc).expect("put");
        }
        db.create_index("records", "score").expect("index");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // r10 drops out of the range: the worker moves its posting.
        let mut moved = HakoDoc::default();
        moved.insert("score", Value::Int(5));
        db.put("records", "r10", &moved).expect("put");
        assert!(db.await_quiescent(Duration::from_secs(30)), "quiescence");

        // The stale posting lands under the old value.
        {
            let mut mgr = db.indexes.write().unwrap();
            let key = crate::index::index_key::IndexKey::from(
                crate::index::index_key::encode_scalar(&Value::Int(10)));
            mgr.secondary
                .get_mut("records")
                .and_then(|m| m.get_mut("score"))
                .expect("the secondary index")
                .insert(key, "r10".to_string());
        }

        // `score >= 10 ORDER BY score` rides the secondary range scan, and
        // the filter is satisfied by the bounds.
        let mut q = Query::new("records");
        q.filters.push(Filter {
            field: "score".into(),
            op: Operator::Gte,
            value: Value::Int(10),
        });
        q.order_by.push(OrderBy {
            field: "score".into(),
            ascending: true,
        });
        q.limit = Some(2);
        let indexes = db.indexes.read().unwrap();
        let mut plan = crate::query::planner::QueryPlanner::plan(&q, &indexes, 60, 1, true, true);
        assert!(
            plan.filters_satisfied_by_index,
            "the plan must trust the secondary range scan"
        );
        assert!(
            matches!(plan.scan, ScanType::SecondaryIndexRange { .. }),
            "the scan must be the range scan, got {:?}",
            plan.scan
        );
        plan.index_pending = Some(Arc::new(AtomicUsize::new(1)));

        let shard = db.get_shard("records").expect("shard");
        let storage = shard.read().unwrap();
        let executor = ParallelQueryExecutor::new(1);
        let ids: Vec<String> = executor
            .execute_single_scan(
                &storage,
                &indexes,
                &plan,
                &plan.scan,
                plan.scan_limit,
                plan.offset,
                false,
            )
            .expect("scan")
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids,
            vec!["r11".to_string(), "r12".to_string()],
            "the stale posting must not return the row that left the range, and the limit must count the verified rows"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
