use crate::document::hako_doc::{HakoDoc, HakoDocView};
use crate::document::value::Value;
use super::task::QueryTask;
use crate::query::filter::Operator;
use std::cell::RefCell;

/// Reusable per-thread match buffers: and flags, OR flags.
type MatchScratchSlot = MatchScratch;

thread_local! {
    /// Scratch buffer for encoding filter values during byte-compare matching.
    /// Reused across rows so the fast match pass allocates nothing.
    static ENC_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(256));
    /// Scratch per-row match flags. Reused across rows so filtering
    /// allocates nothing after warmup (~2 small Vecs per row otherwise,
    /// i.e. ~20k allocs per 10k-row scan).
    ///
    /// ponytail: the scratch is BORROWED in place instead of taken and
    /// parked back per row. The ping-pong copied three Vec headers in and
    /// out on every row (4.5% of the scan profile).
    static MATCH_SCRATCH: RefCell<MatchScratchSlot> =
        const { RefCell::new(MatchScratch::new()) };
}

/// Per-row match buffers borrowed from [`MATCH_SCRATCH`]. A nested call
/// (reentrant matcher) degrades to fresh Vecs instead of panicking — never
/// panics, never leaks correctness, at worst one throwaway allocation.
struct MatchScratch {
    and_matches: Vec<bool>,
    or_group_results: Vec<bool>,
}

impl MatchScratch {
    const fn new() -> Self {
        Self { and_matches: Vec::new(), or_group_results: Vec::new() }
    }

    /// Run `f` with the per-thread scratch sized for `n_and`/`n_or` filters.
    /// Reuses the pooled buffers when the slot is free; a busy (reentrant)
    /// or torn-down slot falls back to fresh Vecs — correct either way.
    fn with<R>(n_and: usize, n_or: usize, f: impl FnOnce(&mut MatchScratch) -> R) -> R {
        let mut f = Some(f);
        let mut pooled = None;
        let _ = MATCH_SCRATCH.try_with(|slot| {
            let Ok(mut slot) = slot.try_borrow_mut() else { return };
            slot.and_matches.clear();
            slot.and_matches.resize(n_and, false);
            slot.or_group_results.clear();
            slot.or_group_results.resize(n_or, false);
            pooled = f.take().map(|f| f(&mut slot));
        });
        if let Some(r) = pooled {
            return r;
        }
        let mut fresh = MatchScratch::new();
        fresh.and_matches.resize(n_and, false);
        fresh.or_group_results.resize(n_or, false);
        match f {
            Some(f) => f(&mut fresh),
            None => unreachable!("matcher callback consumed twice"),
        }
    }
}

/// Value types with canonical byte encoding: same value <=> same bytes.
/// Float excluded (-0.0 == 0.0 but different bits); Map/Array excluded
/// (field order not canonical). Everything else memcmps exactly.
fn byte_safe(v: &Value) -> bool {
    !matches!(v, Value::Float(_) | Value::Map(_) | Value::Array(_))
}

/// #532: the blob manager handed to the matcher lanes, so a stored
/// `BlobLink` resolves to its bytes before comparison. `None` where no
/// storage is in reach (the watch match): `compare_values` then fails
/// closed on the mixed pair instead of fabricating equality.
pub(crate) type BlobManagerRef<'a> = Option<&'a std::sync::Arc<crate::storage::blob::BlobManager>>;

/// #532 review: per-row resolution context. The matcher passes for one
/// row (byte lane, raw matchers, decoded + projected passes) share one
/// ctx, so a blob's bytes are read from the blob file at most once per
/// row (single-entry cache: consecutive predicates on one field hit;
/// alternating fields re-read, still correct). Constructed per row by
/// the entry callers from the storage guard they already hold.
pub(crate) struct BlobCtx<'a> {
    manager: BlobManagerRef<'a>,
    cached: Option<(u64, u32, Vec<u8>)>,
}

impl<'a> BlobCtx<'a> {
    pub(crate) fn new(manager: BlobManagerRef<'a>) -> Self {
        Self { manager, cached: None }
    }

    fn bytes(&mut self, offset: u64, len: u32) -> Option<&[u8]> {
        if matches!(&self.cached, Some((o, l, _)) if *o == offset && *l == len) {
            return self.cached.as_ref().map(|c| c.2.as_slice());
        }
        let bytes = self.manager?.read_at(offset, len).ok()?;
        self.cached = Some((offset, len, bytes));
        self.cached.as_ref().map(|c| c.2.as_slice())
    }
}

/// #532/#540: decide a `BlobLink` stored value against one filter by
/// its bytes. `Some(verdict)` when resolved and decided; `None` when
/// the value is no link, no manager is available, the read fails, or
/// the filter type has no byte verdict here — the caller then falls
/// back to `compare_values` on the link itself (fail-closed arm).
///
/// Resolution follows the FILTER's type, because the link does not
/// record whether the original field was String or Binary (the read
/// path's inflate makes the same choice): a Binary filter compares
/// `Binary(bytes)`, a String filter compares `String(bytes)` when the
/// bytes are valid UTF-8 (invalid → decided `false` for Eq-family,
/// via the String construction failing: see below). Other filter
/// types stay unresolved.
///
/// ponytail: bytes are read from the blob file, so a link whose queue
/// entry has not drained yet (Manual durability, between `put` and
/// flush) resolves to the unwritten region — the same skeleton-only
/// window `get` serves from the queue. Ceiling: identical-bytes matches
/// can miss in that window; upgrade path is resolving from
/// `BlobPendingData` at the pointer sites that still know it.
fn blob_compare(
    val: &Value,
    op: &Operator,
    filter: &Value,
    blob_ctx: &mut BlobCtx<'_>,
) -> Option<bool> {
    let Value::BlobLink { offset, len } = val else { return None };
    let bytes = blob_ctx.bytes(*offset, *len)?;
    blob_decide(bytes, op, filter)
}

/// `blob_compare` on already-read bytes (the per-row cache in
/// `apply_filter_logic` reads once for every filter on the field).
fn blob_decide(bytes: &[u8], op: &Operator, filter: &Value) -> Option<bool> {
    match op {
        Operator::In => match filter {
            Value::Array(items) => Some(
                items
                    .iter()
                    .any(|it| blob_compare_bytes(bytes, &Operator::Eq, it).unwrap_or(false)),
            ),
            _ => None,
        },
        // #566: the other array-shaped operators decide on the bytes
        // too. NotIn is In negated per element; Between is the two
        // bounds compared as the inline path compares them. An
        // undecidable element/bound type (Int/Float/Map against
        // blob-sized bytes) can never Eq-match the resolved value,
        // so it counts as not-equal (NotIn) / fails the bound
        // (Between: unresolved -> None, caller fails closed).
        Operator::NotIn => match filter {
            Value::Array(items) => Some(
                !items
                    .iter()
                    .any(|it| blob_compare_bytes(bytes, &Operator::Eq, it).unwrap_or(false)),
            ),
            _ => None,
        },
        Operator::Between => match filter {
            Value::Array(bounds) if bounds.len() == 2 => {
                let lo = blob_compare_bytes(bytes, &Operator::Gte, &bounds[0])?;
                let hi = blob_compare_bytes(bytes, &Operator::Lte, &bounds[1])?;
                Some(lo && hi)
            }
            _ => None,
        },
        _ => blob_compare_bytes(bytes, op, filter),
    }
}

/// One resolved comparison: `bytes` as the filter's own type.
fn blob_compare_bytes(bytes: &[u8], op: &Operator, filter: &Value) -> Option<bool> {
    use crate::query::filter::compare_values;
    match filter {
        Value::Binary(_) => Some(compare_values(&Value::Binary(bytes.to_vec()), op, filter)),
        Value::String(_) => match std::str::from_utf8(bytes) {
            Ok(s) => Some(compare_values(&Value::String(s.to_string()), op, filter)),
            // Invalid UTF-8 can never equal a String filter's text;
            // ordering verdicts on it are meaningless — fail closed.
            Err(_) => Some(matches!(op, Operator::Ne)),
        },
        _ => None,
    }
}

pub fn run_task(task: QueryTask) -> Vec<(String, HakoDoc)> {
    let mut out = Vec::new();
    let storage_guard = task.storage.as_ref().unwrap().read().unwrap();
    let blob_manager = storage_guard.blob_manager.as_ref();

    let proj_prefixes = crate::document::value::projection_prefixes(&task.plan.projection);

    for (id, pointer) in task.docs {
        // ponytail: same borrowed-Inlined fast path as execute() â€” decode
        // borrows the Arc-shared buffer, zero copy per row. Skeletons only;
        // blob inflation happens once below, concurrently (see execute()).
        match pointer {
            crate::storage::engine::Pointer::Inlined(shared) => {
                decode_row(id, &shared, &task.plan, &proj_prefixes, &mut BlobCtx::new(blob_manager), &mut out);
            }
            other => {
                // ponytail: shared read (see run_task above) â€” decode
                // borrows, no per-row clone.
                if let Ok(Some(bytes)) = storage_guard.read_pointer_shared(&other) {
                    decode_row(id, &bytes, &task.plan, &proj_prefixes, &mut BlobCtx::new(blob_manager), &mut out);
                }
            }
        }
    }

    // ponytail: parallel blob inflation (same shape as execute(): skip when
    // deferred or link-free). run_task already runs on worker threads;
    // rayon nests via work-stealing, no oversubscription deadlock.
    if !task.plan.defer_blobs {
        if let Some(bm) = blob_manager {
            if out.iter().any(|(_, doc)| doc_has_links(doc)) {
                use rayon::prelude::*;
                out.par_iter_mut().for_each(|(_, doc)| {
                    let _ = inflate_blobs(doc, bm);
                });
            }
        }
    }
    out
}

/// Shared decode+push helper for run_task's borrowed/owned sources.
/// Inflation is the caller's job (once, concurrently â€” see above).
fn decode_row(
    id: String,
    bytes: &[u8],
    plan: &crate::query::plan::QueryPlan,
    prefixes: &[&str],
    blob_ctx: &mut BlobCtx<'_>,
    out: &mut Vec<(String, HakoDoc)>,
) {
    // CRITICAL FIX: If index handled everything, bypass `unified_match_decode` completely.
    // Skeletons only â€” the caller inflates once, concurrently (see above).
    if !plan.projection.is_empty() {
        // issue #234: decode only projected/filter/order fields.
        if let Some(doc) = unified_match_projected_doc(&id, bytes, plan, prefixes, blob_ctx) {
            out.push((id, doc));
        }
    } else if plan.filters_satisfied_by_index {
        if let Some(doc) = HakoDoc::decode(bytes) {
            out.push((id, doc));
        }
    } else {
        // Slower Path: Query contains filters that the index couldn't verify
        if let Some(doc) = unified_match_decode(&id, bytes, plan, blob_ctx) {
            out.push((id, doc));
        }
    }
}

pub fn run_task_projected(task: QueryTask) -> Vec<(String, Vec<(String, Value)>)> {
    let mut out = Vec::new();
    let storage_guard = task.storage.as_ref().unwrap().read().unwrap();
    let blob_manager = storage_guard.blob_manager.clone();

    for (id, pointer) in task.docs {
        if task.plan.filters_satisfied_by_index
            && task.plan.or_groups.is_empty()
            && task.plan.elem_match.is_empty()
            && task.plan.not_groups.is_empty()
        {
            if let Some(cached) = storage_guard.projected_sidecar_get(&id, &task.plan.projection) {
                out.push((id, cached));
                continue;
            }
        }
        // ponytail: shared read â€” the projected match borrows, no clone.
        if let Ok(Some(bytes)) = storage_guard.read_pointer_shared(&pointer) {
            // HIGH PERFORMANCE: Single-pass filtering and partial decoding.
            if let Some(fields) = unified_match_projected(&id, &bytes, &task.plan, &mut BlobCtx::new(blob_manager.as_ref())) {
                storage_guard.projected_sidecar_put(&id, &fields);
                out.push((id, fields));
            }
        }
    }

    // ponytail: parallel blob inflation over rows (same shape as run_task).
    // Link-free rows skip via one scan â€” no rayon dispatch when idle.
    if !task.plan.defer_blobs {
        if let Some(ref manager) = blob_manager {
            let has_links = out.iter().any(|(_, fields)| {
                fields.iter().any(|(_, v)| matches!(v, Value::BlobLink { .. }))
            });
            if has_links {
                use rayon::prelude::*;
                out.par_iter_mut().for_each(|(_, fields)| {
                    for (_, val) in fields.iter_mut() {
                        if let Value::BlobLink { offset, len } = *val {
                            *val = resolve_single_blob_in_worker(manager, offset, len);
                        }
                    }
                });
            }
        }
    }
    out
}

/// ponytail: fast BlobLink probe â€” lets callers skip the inflate pass
/// entirely for link-free rows (the common small-doc case) instead of
/// paying per-doc scan+Vec overhead inside `inflate_blobs`.
#[inline]
pub(crate) fn doc_has_links(doc: &HakoDoc) -> bool {
    doc.fields.iter().any(|(_, v)| matches!(v, Value::BlobLink { .. }))
}

/// Unified decoder for full documents. Combines filter checking with object construction.
///
/// ponytail: two-pass shape. When every undecided filter is a byte-comparable
/// Eq/Ne on a body field (no OR groups), pass 1 memcmps the row's encoded
/// bytes against the filter's encoding â€” zero allocation â€” and only rows
/// that match pay for pass 2 (full decode). Non-matching rows previously paid
/// a full decode (~15 allocs) just to be discarded.
/// Shared final verdict for both decoders: dotted clauses and elemMatch are
/// matcher passes, so they run only when the top-level verdict is not already
/// proven (refactor; identical logic, no extra allocation).
fn finish_match(
    view: &HakoDocView<'_>,
    plan: &crate::query::plan::QueryPlan,
    bufs: &mut MatchScratch,
    verified: bool,
    doc_id: &str,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    let verified = verified || {
        apply_dotted_filters(view, plan, &mut bufs.and_matches, &mut bufs.or_group_results);
        validate_final_match(plan, &bufs.and_matches, &bufs.or_group_results)
    };
    verified && elem_match_pass(view, plan) && not_groups_pass(view, plan, doc_id, blob_ctx)
}

/// Issue #503: the **negated** groups - a NOT over a group of predicates.
///
/// The negation is three-valued: a value predicate over an absent field is
/// UNKNOWN (the unified-match rule - a missing field rejects), a presence
/// predicate is decided on an absent field. The row matches iff EVERY
/// group's inner evaluation is FALSE: a group that holds rejects the row,
/// and so does a group that is UNKNOWN.
///
/// Fail-closed: an empty group would be vacuously true, and the query API
/// refuses it loudly (the belt here: an empty AND group is TRUE, so the row
/// is rejected - never "match everything").
fn not_groups_pass(
    view: &HakoDocView<'_>,
    plan: &crate::query::plan::QueryPlan,
    doc_id: &str,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    if plan.not_groups.is_empty() {
        return true;
    }
    plan.not_groups
        .iter()
        .all(|group| not_group_state(view, doc_id, group, blob_ctx) == Tri::False)
}

/// The three-valued state of a predicate (or a group) inside a NOT.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tri {
    True,
    False,
    Unknown,
}

/// The group's own logic decides how its members combine:
/// `And` - every filter must hold, `Or` - at least one must hold.
fn not_group_state(
    view: &HakoDocView<'_>,
    doc_id: &str,
    group: &crate::query::filter::FilterGroup,
    blob_ctx: &mut BlobCtx<'_>,
) -> Tri {
    use crate::query::filter::FilterLogic;
    let mut unknown = false;
    for f in &group.filters {
        let state = not_filter_state(view, doc_id, f, blob_ctx);
        match group.logic {
            FilterLogic::And => match state {
                // One FALSE decides the AND group.
                Tri::False => return Tri::False,
                Tri::Unknown => unknown = true,
                Tri::True => {}
            },
            FilterLogic::Or => match state {
                // One TRUE decides the OR group.
                Tri::True => return Tri::True,
                Tri::Unknown => unknown = true,
                Tri::False => {}
            },
        }
    }
    if unknown {
        Tri::Unknown
    } else {
        // No member decided the group: an AND held (every member held), an
        // OR did not (no member held).
        match group.logic {
            FilterLogic::And => Tri::True,
            FilterLogic::Or => Tri::False,
        }
    }
}

/// One predicate inside a NOT group, with the three-valued rule.
fn not_filter_state(
    view: &HakoDocView<'_>,
    doc_id: &str,
    f: &crate::query::filter::Filter,
    blob_ctx: &mut BlobCtx<'_>,
) -> Tri {
    use crate::query::filter::compare_values;
    // The metadata fields are always present.
    if f.field == "id" {
        return if matches_id_flexible(doc_id, &f.op, &f.value) {
            Tri::True
        } else {
            Tri::False
        };
    }
    if f.field == "_time" {
        return if compare_values(&Value::Int(view._time), &f.op, &f.value) {
            Tri::True
        } else {
            Tri::False
        };
    }
    // A dotted path: the view resolves it (Map-only descent).
    if f.field.contains('.') {
        return match view.get_path(&f.field) {
            Some(v) => {
                if compare_values(&v, &f.op, &f.value) {
                    Tri::True
                } else {
                    Tri::False
                }
            }
            None => absent_state(&f.op),
        };
    }
    // A flat field: the raw framing walk finds it without decoding the
    // whole document. A duplicate field matches if ANY occurrence does.
    let mut seen = false;
    for (key, tag, data) in view.iter_raw() {
        if key != f.field.as_bytes() {
            continue;
        }
        seen = true;
        // The presence predicates decide on the tag alone - no decode (a
        // Map field would decode whole).
        match f.op {
            Operator::Exists => return Tri::True,
            Operator::IsNull => {
                if tag == 0xC0 {
                    return Tri::True;
                }
            }
            Operator::IsNotNull => {
                if tag != 0xC0 {
                    return Tri::True;
                }
            }
            _ => {
                if compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) {
                    return Tri::True;
                }
            }
        }
    }
    if seen { Tri::False } else { absent_state(&f.op) }
}

/// An absent field: a **presence** predicate is decided (false - the field
/// is not there), a value predicate is UNKNOWN (nothing to compare).
fn absent_state(op: &Operator) -> Tri {
    if crate::query::filter::is_presence_op(op) {
        Tri::False
    } else {
        Tri::Unknown
    }
}

pub(crate) fn unified_match_decode(doc_id: &str, bytes: &[u8], plan: &crate::query::plan::QueryPlan, blob_ctx: &mut BlobCtx<'_>) -> Option<HakoDoc> {
    MatchScratch::with(plan.filters.len(), plan.or_groups.len(), |match_bufs| {
        unified_match_decode_with(doc_id, bytes, plan, match_bufs, blob_ctx)
    })
}

fn unified_match_decode_with(
    doc_id: &str,
    bytes: &[u8],
    plan: &crate::query::plan::QueryPlan,
    match_bufs: &mut MatchScratch,
    blob_ctx: &mut BlobCtx<'_>,
) -> Option<HakoDoc> {
    let view = HakoDocView::new(bytes)?;

    // NOTE: fields are addressed as `match_bufs.and/or_...` (not
    // destructured) so call sites keep their `&mut Vec -> &mut [bool]`
    // coercions. (The name avoids the inner `scratch` used below.)

    // 1. Metadata check (id and _time)
    if !check_metadata_filters(doc_id, view._time, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results) {
        return None; 
    }

    // PASS 0 (byte lane): an Eq-only predicate list is decided on the
    // encoded bytes, so a row that misses is rejected BEFORE the body is
    // decoded (the old path decoded every field of every candidate row).
    let mut verified = false;
    if byte_filter_lane(plan) {
        verified = byte_filter_verdict(&view, plan, match_bufs, blob_ctx);
        if !verified {
            return None;
        }
    }

    // 2. Fast path eligibility: no ORs, every undecided filter an Eq on a
    // byte-encodable scalar. Ne stays OUT: a byte-miss means "different
    // bytes", but cross-type values (Int 7 vs String "7") compare EQUAL
    // semantically â€” trusting the miss would wrongly KEEP the row, and the
    // add-only match buffers cannot retract it. Ne always verifies below.
    let mut fast = plan.or_groups.is_empty();
    if fast {
        for (i, f) in plan.filters.iter().enumerate() {
            if match_bufs.and_matches[i] || f.field == "id" || f.field == "_time" { continue; }
            if !(matches!(f.op, Operator::Eq) && byte_safe(&f.value)) {
                fast = false;
                break;
            }
        }
    }

    // PASS 1 (fast only): match on encoded bytes â€” exact-type equality is
    // provably identical to the semantic compare (deterministic encoding),
    // so hits are final. Misses are NOT final: a cross-type value encodes
    // differently yet compares equal (the DHP `passw` hole: stored Int vs
    // String filter matched `>=` but `==` returned nothing). Undecided
    // filters fall through to the semantic compare in the body scan.
    if fast && !verified {
        ENC_SCRATCH.with(|scratch| {
            let mut enc = scratch.borrow_mut();
            for (key, tag, data) in view.iter_raw() {
                for (i, f) in plan.filters.iter().enumerate() {
                    if match_bufs.and_matches[i] || key != f.field.as_bytes() { continue; }
                    enc.clear();
                    HakoDoc::encode_value_to(&f.value, &mut enc);
                    let hit = enc.first().copied() == Some(tag) && &enc[1..] == data;
                    if hit && f.op == Operator::Eq {
                        match_bufs.and_matches[i] = true;
                    }
                }
            }
        });
        // Missing field => stays false => rejected, same as the old path.
        verified = validate_final_match(plan, &match_bufs.and_matches, &match_bufs.or_group_results);
        if !verified {
            apply_dotted_filters(&view, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results);
            verified = validate_final_match(plan, &match_bufs.and_matches, &match_bufs.or_group_results);
        }
    }

    // 2/3. Body Field Scanning (Decodes every field for the final object).
    // Slow path reaches here directly; fast path only for proven winners.
    // Unverified fast queries re-verify the undecided filters semantically
    // here (decode is already paid for the object; apply_filter_logic only
    // ever ADDS matches, so byte-proven hits stay proven).
    let mut fields = Vec::with_capacity(view.field_count()); 
    for (key, tag, data) in view.iter() {
        let val = crate::document::hako_doc::decode_value(tag, data)?;

        if !verified {
            apply_filter_logic(key, &val, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results, blob_ctx);
        }
        fields.push((crate::document::hako_doc::intern_field(key), val));
    }

    // Dotted filters decided post-scan when the top-level pass could not;
    // elemMatch clauses are matcher passes too â€” final verdict includes
    // them (any clause without a matching element rejects the row).
    if finish_match(&view, plan, match_bufs, verified, doc_id, blob_ctx) {
        Some(HakoDoc { fields, _time: view._time })
    } else {
        None
    }
}

/// True when every predicate can be decided by comparing the encoded bytes:
/// `Eq` over a byte-safe value, no dotted path, no OR group, no elemMatch.
///
/// ponytail: `id`/`_time` are allowed — the metadata check already decided
/// them, so the body walk never has to look at them.
///
/// Issue #503: a NOT group leaves the byte lane — a negation cannot be
/// decided from a byte hit or miss (the same trap as `Ne`).
fn byte_filter_lane(plan: &crate::query::plan::QueryPlan) -> bool {
    !plan.filters.is_empty()
        && plan.or_groups.is_empty()
        && plan.elem_match.is_empty()
        && plan.not_groups.is_empty()
        && plan.filters.iter().all(|f| {
            !f.field.contains('.')
                && f.op == Operator::Eq
                && crate::query::match_key::byte_safe(&f.value)
        })
}

/// Decide the predicates on the encoded bytes. Returns false when the row
/// does not match — and no value was decoded.
///
/// The codec is deterministic per type, so for a byte-safe value the stored
/// bytes equal the filter bytes exactly when the values are equal. A stored
/// value with another tag may still compare equal (Int 7 vs String "7"), so
/// that case falls back to the semantic comparator.
fn byte_filter_verdict(
    view: &HakoDocView,
    plan: &crate::query::plan::QueryPlan,
    match_bufs: &mut MatchScratch,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    ENC_SCRATCH.with(|scratch| {
        let mut enc = scratch.borrow_mut();
        for (key, tag, data) in view.iter_raw() {
            for (i, f) in plan.filters.iter().enumerate() {
                if match_bufs.and_matches[i] || key != f.field.as_bytes() { continue; }
                enc.clear();
                HakoDoc::encode_value_to(&f.value, &mut enc);
                if enc.first().copied() == Some(tag) {
                    // Same canonical tag: byte equality IS value equality.
                    if &enc[1..] == data {
                        match_bufs.and_matches[i] = true;
                    }
                    // A miss stays undecided: a later duplicate field may
                    // still match, and the final verdict rejects the row.
                } else if compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) {
                    match_bufs.and_matches[i] = true;
                }
            }
        }
    });
    validate_final_match(plan, &match_bufs.and_matches, &match_bufs.or_group_results)
}

/// True when a predicate looks at this field.
fn is_predicate_field(plan: &crate::query::plan::QueryPlan, key: &str) -> bool {
    plan.filters.iter().any(|f| f.field == key)
        || plan.or_groups.iter().any(|g| g.iter().any(|f| f.field == key))
}

/// Decide the row's predicates. Returns false when the row does not match.
///
/// ponytail: the byte lane answers an Eq-only predicate list without
/// decoding anything; the semantic path decodes only the fields a predicate
/// looks at (not the whole document).
fn row_matches_filters(
    view: &HakoDocView,
    plan: &crate::query::plan::QueryPlan,
    match_bufs: &mut MatchScratch,
    doc_id: &str,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    if byte_filter_lane(plan) {
        return byte_filter_verdict(view, plan, match_bufs, blob_ctx);
    }
    for (key, tag, data) in view.iter() {
        if !is_predicate_field(plan, key) { continue; }
        let Some(val) = crate::document::hako_doc::decode_value(tag, data) else {
            return false;
        };
        apply_filter_logic(key, &val, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results, blob_ctx);
    }
    finish_match(view, plan, match_bufs, false, doc_id, blob_ctx)
}

/// Byte-equal name check with a first-byte shortcut.
///
/// ponytail: the field names in a document are short (a few bytes), and the
/// libc `memcmp` call costs more than the comparison itself — the first byte
/// decides most names without a call.
#[inline]
fn name_bytes_eq(name: &[u8], wanted: &[u8]) -> bool {
    name.first() == wanted.first() && name == wanted
}

/// Unified decoder for projected queries. Only decodes fields needed for filters or results.
pub(crate) fn unified_match_projected(doc_id: &str, bytes: &[u8], plan: &crate::query::plan::QueryPlan, blob_ctx: &mut BlobCtx<'_>) -> Option<Vec<(String, Value)>> {
    MatchScratch::with(plan.filters.len(), plan.or_groups.len(), |match_bufs| {
        unified_match_projected_with(doc_id, bytes, plan, match_bufs, blob_ctx, |k| k.to_string())
    })
}

/// Projected decode that writes the caller's key type directly.
///
/// ponytail: the doc path wants an interned `Arc<str>` and the FFI path an
/// owned `String`; building the caller's key here avoids the `String`
/// round-trip (one allocation + one free per field per row) that the
/// intermediate `Vec<(String, Value)>` used to pay.
fn unified_match_projected_with<K>(
    doc_id: &str,
    bytes: &[u8],
    plan: &crate::query::plan::QueryPlan,
    match_bufs: &mut MatchScratch,
    blob_ctx: &mut BlobCtx<'_>,
    make_key: impl Fn(&str) -> K,
) -> Option<Vec<(K, Value)>> {
    let view = HakoDocView::new(bytes)?;

    if !check_metadata_filters(doc_id, view._time, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results) {
        return None;
    }

    let proj_prefixes = crate::document::value::projection_prefixes(&plan.projection);

    // PASS 1: the predicates decide the row. A row that misses never
    // decodes the projection (the old path decoded it and threw it away).
    if !row_matches_filters(&view, plan, match_bufs, doc_id, blob_ctx) {
        return None;
    }

    // PASS 2: the projection, for the winner only. The name walk compares
    // bytes, so a field nobody asked for costs no UTF-8 validation.
    let mut extracted: Vec<(K, Value)> = Vec::with_capacity(plan.projection.len());
    if plan.projection.iter().any(|p| p == "_time") {
        extracted.push((make_key("_time"), Value::Int(view._time)));
    }
    for (key_bytes, tag, data) in view.iter_raw() {
        if !proj_prefixes.iter().any(|p| name_bytes_eq(key_bytes, p.as_bytes())) { continue; }
        let Some(key) = std::str::from_utf8(key_bytes).ok() else { continue; };
        let val = crate::document::hako_doc::decode_value(tag, data)?;
        if let Some(pruned) = projected_value(val, plan, key) {
            extracted.push((make_key(key), pruned));
        }
    }
    Some(extracted)
}

/// The projected value of `key`: the decoded value itself when the
/// projection names the field outright (moved, never cloned), pruned only
/// for a dotted path.
fn projected_value(
    val: Value,
    plan: &crate::query::plan::QueryPlan,
    key: &str,
) -> Option<Value> {
    if plan.projection.iter().any(|p| p == key) { return Some(val); }
    crate::document::value::prune_field_value_owned(val, &plan.projection, key)
}

/// Projection-aware sibling of [`unified_match_decode`]: decode only the
/// fields needed for filters/projection plus any ORDER BY field the executor
/// still has to sort on. The engine's final materialization prunes the extra
/// order fields from the returned document (issue #234).
/// Lean path for index-satisfied filters: the index already verified every
/// predicate, so skip the matcher entirely and decode only projected/order
/// fields. Dotted projections are pruned later at materialization.
fn decode_projected_fields<'a>(
    bytes: &[u8],
    plan: &'a crate::query::plan::QueryPlan,
    prefixes: &[&'a str],
) -> Option<HakoDoc> {
    let view = HakoDocView::new(bytes)?;
    let mut fields = Vec::with_capacity(plan.projection.len() + plan.order_by.len());
    // ponytail: the raw walk compares the name bytes, so only a field we
    // actually decode pays the UTF-8 validation (the old path validated all
    // 11 names of every row). A name that is not valid UTF-8 is skipped —
    // the same fail-soft shape a corrupt value has.
    for (key_bytes, tag, data) in view.iter_raw() {
        let wanted = prefixes.iter().any(|p| name_bytes_eq(key_bytes, p.as_bytes()))
            // #467: a dotted ORDER BY names a nested value, so the row needs
            // its TOP-LEVEL field (`profile` for `profile.nick`).
            || plan.order_by.iter().any(|o| {
                name_bytes_eq(key_bytes, order_field_prefix(o.field.as_str()).as_bytes())
            });
        if !wanted {
            continue;
        }
        let Some(key) = std::str::from_utf8(key_bytes).ok() else { continue; };
        if let Some(value) = crate::document::hako_doc::decode_value(tag, data) {
            fields.push((crate::document::hako_doc::intern_field(key), value));
        }
    }
    Some(HakoDoc { fields, _time: view._time })
}

pub(crate) fn unified_match_projected_doc<'a>(
    doc_id: &str,
    bytes: &[u8],
    plan: &'a crate::query::plan::QueryPlan,
    prefixes: &[&'a str],
    blob_ctx: &mut BlobCtx<'_>,
) -> Option<HakoDoc> {
    if plan.filters_satisfied_by_index
        && plan.or_groups.is_empty()
        && plan.elem_match.is_empty()
        && plan.not_groups.is_empty()
    {
        return decode_projected_fields(bytes, plan, prefixes);
    }
    let view = HakoDocView::new(bytes)?;
    // ponytail: the projected fields are built in their final shape (an
    // interned `Arc<str>` key), so no `String` per field per row is
    // allocated and thrown away on the way to the `HakoDoc`.
    let mut fields = MatchScratch::with(plan.filters.len(), plan.or_groups.len(), |match_bufs| {
        unified_match_projected_with(doc_id, bytes, plan, match_bufs, blob_ctx, |k| {
            crate::document::hako_doc::intern_field(k)
        })
    })?;
    // _time is carried in HakoDoc._time; do not duplicate it as a field.
    fields.retain(|(key, _)| key.as_ref() != "_time");
    for order in &plan.order_by {
        let name = order.field.as_str();
        if name == "id" || name == "_time" {
            continue;
        }
        // #467: a dotted ORDER BY names a NESTED value. The row carries the
        // top-level field (`profile`), not the path (`profile.nick`), so the
        // sort's `doc.get_path(name)` found nothing and every row compared
        // equal - the rows kept the scan order. The top-level field has to
        // be in the row WHOLE: a projection that pruned it to other
        // subpaths does not carry the ORDER BY value either.
        let top = order_field_prefix(name);
        let have = if top.len() == name.len() {
            fields.iter().any(|(key, _)| key.as_ref() == name)
        } else {
            fields
                .iter()
                .find(|(key, _)| key.as_ref() == top)
                .and_then(|(_, value)| {
                    crate::document::value::value_at_path(value, &name[top.len() + 1..])
                })
                .is_some()
        };
        if have {
            continue;
        }
        // The field is not in the projection: pull it from the body.
        let found = view
            .iter_raw()
            .find(|(key, _, _)| *key == top.as_bytes())
            .and_then(|(_, tag, data)| crate::document::hako_doc::decode_value(tag, data));
        if let Some(value) = found {
            // #397: `HakoDoc.fields` is sorted by name (`HakoDoc::get` /
            // `get_path` look a field up with a binary search). The ORDER
            // BY field belongs at its sorted position - appended, the
            // lookup missed a field that IS there, every row compared
            // equal in the executor's final sort and the rows kept the
            // scan order.
            if let Some(pos) = fields.iter().position(|(key, _)| key.as_ref() == top) {
                // The field is there, but pruned to the projection's
                // subpaths: replace it with the whole body value.
                fields[pos].1 = value;
            } else {
                let pos = fields.partition_point(|(key, _)| key.as_ref() < top);
                fields.insert(pos, (crate::document::hako_doc::intern_field(top), value));
            }
        }
    }
    Some(HakoDoc { fields, _time: view._time })
}

/// The top-level field an ORDER BY path needs in the row: the path's first
/// segment (`profile.nick` -> `profile`). A plain field is its own.
fn order_field_prefix(field: &str) -> &str {
    field.split('.').next().unwrap_or(field)
}

/// Internal helper to check ID and Timestamp without scanning document body.
fn check_metadata_filters(
    doc_id: &str, 
    doc_time: i64, 
    plan: &crate::query::plan::QueryPlan,
    and_matches: &mut [bool],
    or_group_results: &mut [bool],
) -> bool {
    // Check ANDs
    for (i, f) in plan.filters.iter().enumerate() {
        if f.field == "id" {
            if matches_id_flexible(doc_id, &f.op, &f.value) { and_matches[i] = true; }
            else { return false; } // Early exit for AND failure
        } else if f.field == "_time" {
            if crate::query::filter::compare_values(&Value::Int(doc_time), &f.op, &f.value) { and_matches[i] = true; }
            else { return false; }
        }
    }
    // Check ORs
    for (gi, group) in plan.or_groups.iter().enumerate() {
        for f in group {
            let matched = match f.field.as_str() {
                "id" => matches_id_flexible(doc_id, &f.op, &f.value),
                "_time" => crate::query::filter::compare_values(&Value::Int(doc_time), &f.op, &f.value),
                _ => false,
            };
            if matched { or_group_results[gi] = true; }
        }
    }
    true
    // Optimization: Create Value objects once per document check
    // let id_val = Value::String(doc_id.to_string());
    // let time_val = Value::Int(doc_time);

    // // 1. Check AND Filters
    // for (i, f) in plan.filters.iter().enumerate() {
    //     if f.field == "id" {
    //         if crate::query::filter::compare_values(&id_val, &f.op, &f.value) { 
    //             and_matches[i] = true; 
    //         } else { return false; } // Early exit
    //     } else if f.field == "_time" {
    //         if crate::query::filter::compare_values(&time_val, &f.op, &f.value) { 
    //             and_matches[i] = true; 
    //         } else { return false; }
    //     }
    // }

    // // 2. Check OR Groups
    // for (gi, group) in plan.or_groups.iter().enumerate() {
    //     if or_group_results[gi] { continue; }
    //     for f in group {
    //         if f.field == "id" {
    //             if crate::query::filter::compare_values(&id_val, &f.op, &f.value) { 
    //                 or_group_results[gi] = true; 
    //                 break;
    //             }
    //         } else if f.field == "_time" {
    //             if crate::query::filter::compare_values(&time_val, &f.op, &f.value) { 
    //                 or_group_results[gi] = true; 
    //                 break;
    //             }
    //         }
    //     }
    // }
    // true
}

#[inline]
fn apply_filter_logic(key: &str, val: &Value, plan: &crate::query::plan::QueryPlan, and_matches: &mut [bool], or_group_results: &mut [bool], blob_ctx: &mut BlobCtx<'_>) {
    // #532/#540: a stored BlobLink decides by its bytes (resolved per
    // filter type), not by the Ord fallback. The bytes are read once
    // per row and cached across this field's predicates; unresolved
    // (no link/manager/read) falls back to the semantic compare on
    // the link itself (fail-closed arm in compare_values).
    let mut decide = |op: &Operator, filter: &Value| -> bool {
        if let Value::BlobLink { offset, len } = val {
            if let Some(bytes) = blob_ctx.bytes(*offset, *len) {
                if let Some(verdict) = blob_decide(bytes, op, filter) {
                    return verdict;
                }
            }
        }
        crate::query::filter::compare_values(val, op, filter)
    };
    for (i, f) in plan.filters.iter().enumerate() {
        if !and_matches[i] && key == f.field
            && decide(&f.op, &f.value) { and_matches[i] = true; }
    }
    for (gi, group) in plan.or_groups.iter().enumerate() {
        if or_group_results[gi] { continue; }
        for f in group {
            if key == f.field && decide(&f.op, &f.value) {
                or_group_results[gi] = true;
            }
        }
    }
}

#[inline]
fn validate_final_match(plan: &crate::query::plan::QueryPlan, and_matches: &[bool], or_group_results: &[bool]) -> bool {
    let and_final = plan.filters.is_empty() || and_matches.iter().all(|&m| m);
    let or_final = plan.or_groups.is_empty() || or_group_results.iter().any(|&m| m);
    and_final && or_final
}

fn matches_id_flexible(doc_id: &str, op: &Operator, filter_val: &Value) -> bool {
    match filter_val {
        Value::String(s) => match op {
            Operator::Eq => doc_id == s,
            Operator::Ne => doc_id != s,
            Operator::StartsWith => doc_id.starts_with(s),
            _ => compare_default_filter(doc_id, op, filter_val),
        },
        Value::Array(items) => {
            // Handing "IN" logic: where id in ["6", "9"]
            if matches!(op, Operator::In) {
                items.iter().any(|v| {
                    if let Value::String(s) = v { s == doc_id } else { false }
                })
            } else if matches!(op, Operator::NotIn) {
                !items.iter().any(|v| {
                    if let Value::String(s) = v { s == doc_id } else { false }
                })
            } else {
                compare_default_filter(doc_id, op, filter_val)
            }
        },
        // #521: a numeric pattern is compared NUMERICALLY - the cross-type
        // rule `compare_values` keeps for every other field (the id "05" IS
        // the number 5). The id is already a `&str`, so the comparison
        // needs no `Value::String` per row.
        Value::Int(_) | Value::Float(_) => {
            crate::query::filter::compare_str_numeric(doc_id, op, filter_val)
        }
        _ => compare_default_filter(doc_id, op, filter_val)
    }
}

fn compare_default_filter (doc_id: &str, op: &Operator, filter_val: &Value) -> bool {
    let id_val = Value::String(doc_id.to_string());
    crate::query::filter::compare_values(&id_val, op, filter_val)
}

/// Remaining logic (inflate_blobs, matches_filters_view, etc.) kept for internal use.
pub(crate) fn inflate_blobs(doc: &mut HakoDoc, blob_manager: &crate::storage::blob::BlobManager) -> Result<(), crate::error::HakoError> {
    let links: Vec<&mut Value> = doc.fields.iter_mut()
        .map(|(_, v)| v)
        .filter(|v| matches!(v, Value::BlobLink { .. }))
        .collect();

    if links.is_empty() { return Ok(()); }
    for val in links {
        if let Value::BlobLink { offset, len } = *val {
            let data = blob_manager.read_at(offset, len)?;
            *val = match String::from_utf8(data) {
                Ok(s) => Value::String(s),
                Err(e) => Value::Binary(e.into_bytes()),
            };
        }
    }
    Ok(())
}

/// Dotted filters (hakodb#71 F2): the per-field passes above never see
/// nested keys. Post-pass applies each dotted filter straight from the
/// view (raw walk, terminal decode only, Map-only descent). Absent
/// path => no match for EVERY op including ne (fail-closed, decided in
/// #71); null != absent; type mismatch fail-closed; array mid-path is
/// F3 territory and reads absent until then.
fn apply_dotted_filters(
    view: &HakoDocView,
    plan: &crate::query::plan::QueryPlan,
    and_matches: &mut [bool],
    or_group_results: &mut [bool],
) {
    if !plan.filters.iter().any(|f| f.field.contains('.'))
        && !plan.or_groups.iter().any(|g| g.iter().any(|f| f.field.contains('.')))
    {
        return;
    }
    for (i, f) in plan.filters.iter().enumerate() {
        if and_matches[i] || !f.field.contains('.') { continue; }
        if let Some(v) = view.get_path(&f.field) {
            if crate::query::filter::compare_values(&v, &f.op, &f.value) {
                and_matches[i] = true;
            }
        }
    }
    for (gi, group) in plan.or_groups.iter().enumerate() {
        if or_group_results[gi] { continue; }
        for f in group {
            if !f.field.contains('.') { continue; }
            if let Some(v) = view.get_path(&f.field) {
                if crate::query::filter::compare_values(&v, &f.op, &f.value) {
                    or_group_results[gi] = true;
                    break;
                }
            }
        }
    }
}

/// F2 map-only path walk over a decoded Value (element-relative paths in
/// elemMatch clauses; mirrors `HakoDoc::get_path` semantics: absent,
/// empty segments and descent into non-Map values all read absent).
fn value_path<'a>(mut v: &'a Value, path: &str) -> Option<&'a Value> {
    if path.is_empty() {
        return Some(v);
    }
    for seg in path.split('.') {
        if seg.is_empty() {
            return None;
        }
        match v {
            Value::Map(m) => {
                v = &m.iter().find(|(k, _)| k.as_ref() == seg)?.1;
            }
            _ => return None,
        }
    }
    Some(v)
}

/// hakodb#71 F3 â€” elemMatch pass. True iff EVERY clause finds an array
/// element holding all its sub-filters. Fail-closed: missing stored
/// field, non-array values (incl. maps/scalars), missing element paths
/// and empty sub-filter lists (refused at plan time; belt at runtime)
/// all match nothing. Cheap precondition: clauses usually absent.
fn elem_match_pass(view: &HakoDocView, plan: &crate::query::plan::QueryPlan) -> bool {
    if plan.elem_match.is_empty() {
        return true;
    }
    'clauses: for clause in &plan.elem_match {
        let Some(v) = view.get_path(&clause.field) else { return false };
        let Value::Array(items) = v else { return false };
        for elem in items {
            if clause.filters.iter().all(|f| {
                // Absent element path => the sub-filter fails (absent is
                // never null â€” F2 rule); the element is just ineligible.
                value_path(&elem, &f.field)
                    .is_some_and(|v| crate::query::filter::compare_values(v, &f.op, &f.value))
            }) {
                continue 'clauses;
            }
        }
        return false;
    }
    true
}

/// [`matches_filters_view`] with a pre-compiled key per predicate.
///
/// Valid when `keys` covers `plan.filters` positionally. A slot may be
/// **empty**: it means "no byte verdict for this conjunct" (issue #418), and
/// the semantic comparator decides it. Semantics are those of
/// `matches_filters_view`, with one shortcut that is safe for the admitted
/// types (`Eq` + byte-safe value):
///
/// * stored tag == key tag and bytes equal -> `Eq` is true (no `String`
///   materialisation needed for that conjunct);
/// * stored tag == key tag and bytes differ -> this occurrence is a miss, but
///   a duplicate field later in the framing may still match, so keep walking;
/// * stored tag != key tag -> cross-type equality is possible; fall back to
///   `compare_raw_bytes` (semantic) for that field.
///
/// Metadata filters, dotted paths and `elemMatch` keep the exact code paths of
/// `matches_filters_view`.
fn match_preverified_fields<'a, I, K>(
    plan: &crate::query::plan::QueryPlan,
    keys: &crate::query::match_key::MatchKeys,
    match_bufs: &mut MatchScratch,
    blob_ctx: &mut BlobCtx<'_>,
    fields: I,
) where
    I: Iterator<Item = (K, u8, &'a [u8])>,
    K: AsRef<[u8]>,
{
    for (key, tag, data) in fields {
        let key = key.as_ref();
        for (i, f) in plan.filters.iter().enumerate() {
            if match_bufs.and_matches[i] || key != f.field.as_bytes() { continue; }
            let Some(expected) = keys.filters.get(i) else { continue };
            if !expected.is_empty() && f.op == Operator::Eq && expected.tag() == Some(tag) {
                // Same canonical tag: byte equality IS value equality.
                if !expected.matches(tag, data) {
                    // This occurrence is a miss, but a later duplicate field
                    // may still match — keep walking, like the legacy matcher.
                    continue;
                }
                match_bufs.and_matches[i] = true;
            } else if compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) {
                // No byte key for this conjunct (issue #418): the semantic
                // comparator decides it.
                match_bufs.and_matches[i] = true;
            }
        }
        for (gi, group) in plan.or_groups.iter().enumerate() {
            if match_bufs.or_group_results[gi] { continue; }
            for f in group {
                if key == f.field.as_bytes() && compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) {
                    match_bufs.or_group_results[gi] = true;
                }
            }
        }
    }
}

pub(crate) fn matches_filters_view_cached(
    doc_id: &str,
    bytes: &[u8],
    plan: &crate::query::plan::QueryPlan,
    keys: &crate::query::match_key::MatchKeys,
    strict_keys: bool,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    MatchScratch::with(plan.filters.len(), plan.or_groups.len(), |match_bufs| {
        matches_filters_view_cached_with(doc_id, bytes, plan, keys, strict_keys, match_bufs, blob_ctx)
    })
}

/// Residual-lane winner: decode the matched row.
///
/// #577: the lane's MATCH and BUILD are two steps - the rows the offset
/// rejects are matched but never built (the rejected prefix costs the scan,
/// not the decode). `matches_filters_view_cached` is the match;
/// `residual_build` is this one.
pub(crate) fn residual_build(
    doc_id: &str,
    bytes: &[u8],
    optimized_plan: &crate::query::plan::QueryPlan,
    proj_prefixes: &[&str],
    blob_ctx: &mut BlobCtx<'_>,
) -> Option<HakoDoc> {
    if optimized_plan.projection.is_empty() {
        HakoDoc::decode(bytes)
    } else {
        unified_match_projected_doc(doc_id, bytes, optimized_plan, proj_prefixes, blob_ctx)
    }
}

fn matches_filters_view_cached_with(
    doc_id: &str,
    bytes: &[u8],
    plan: &crate::query::plan::QueryPlan,
    keys: &crate::query::match_key::MatchKeys,
    strict_keys: bool,
    match_bufs: &mut MatchScratch,
    blob_ctx: &mut BlobCtx<'_>,
) -> bool {
    let doc_time = i64::from_le_bytes(bytes[2..10].try_into().unwrap_or([0;8]));

    if !check_metadata_filters(
        doc_id,
        doc_time,
        plan,
        &mut match_bufs.and_matches,
        &mut match_bufs.or_group_results,
    ) {
        return false;
    }

    let Some(view) = HakoDocView::new(bytes) else { return false; };
    // The strict lane validates the field names, the raw lane compares the
    // name bytes (the owned decode validates the names of the rows that win).
    if strict_keys {
        match_preverified_fields(plan, keys, match_bufs, blob_ctx, view.iter());
    } else {
        match_preverified_fields(plan, keys, match_bufs, blob_ctx, view.iter_raw());
    }
    apply_dotted_filters(&view, plan, &mut match_bufs.and_matches, &mut match_bufs.or_group_results);
    validate_final_match(plan, &match_bufs.and_matches, &match_bufs.or_group_results)
        && elem_match_pass(&view, plan)
        && not_groups_pass(&view, plan, doc_id, blob_ctx)
}

pub(crate) fn matches_filters_view(doc_id: &str, bytes: &[u8], plan: &crate::query::plan::QueryPlan, blob_ctx: &mut BlobCtx<'_>) -> bool {
    let doc_time = i64::from_le_bytes(bytes[2..10].try_into().unwrap_or([0;8]));
    let mut and_matches = vec![false; plan.filters.len()];
    let mut or_group_results = vec![false; plan.or_groups.len()];

    if !check_metadata_filters(doc_id, doc_time, plan, &mut and_matches, &mut or_group_results) {
        return false;
    }
    
    let Some(view) = HakoDocView::new(bytes) else { return false; };
    for (key, tag, data) in view.iter() {
        for (i, f) in plan.filters.iter().enumerate() {
            if !and_matches[i] && key == f.field
                && compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) { and_matches[i] = true; }
        }
        for (gi, group) in plan.or_groups.iter().enumerate() {
            if or_group_results[gi] { continue; }
            for f in group {
                if key == f.field && compare_raw_bytes(tag, data, &f.op, &f.value, blob_ctx) {
                    or_group_results[gi] = true;
                }
            }
        }
    }
    // Dotted filters (hakodb#71 F2): the top-level scan above never
    // sees nested keys â€” resolve them from the view instead.
    apply_dotted_filters(&view, plan, &mut and_matches, &mut or_group_results);
    validate_final_match(plan, &and_matches, &or_group_results)
        && elem_match_pass(&view, plan)
        && not_groups_pass(&view, plan, doc_id, blob_ctx)
}

// fn compare_raw_bytes(tag: u8, data: &[u8], op: &Operator, b: &Value) -> bool {
//     // --- 1. Handle Super Tags (Zero-length headers) ---
//     if tag == 0xC0 { return crate::query::filter::compare_values(&Value::Null, op, b); }
//     if tag == 0xC2 { return crate::query::filter::compare_values(&Value::Bool(true), op, b); }
//     if tag == 0xC3 { return crate::query::filter::compare_values(&Value::Bool(false), op, b); }
//     if (tag & 0xF0) == 0x10 { 
//         return crate::query::filter::compare_values(&Value::Int((tag & 0x0F) as i64), op, b); 
//     }
//     if (tag & 0xF8) == 0x40 { 
//         let len = (tag & 0x07) as usize;
//         if let Ok(s) = std::str::from_utf8(&data[..len]) {
//             return crate::query::filter::compare_values(&Value::String(s.to_string()), op, b);
//         }
//         return false;
//     }

//     // --- 2. Handle Standard Tags (4-byte length prefix + Body) ---
//     if data.len() < 4 { return false; }
    
//     // The actual payload starts after the 4-byte length header
//     let body = &data[4..];

//     let physical_val = match tag {
//         3 | 7 => { // Int or Timestamp (Zigzag Varint)
//             let mut p = 0; 
//             if let Some(val) = crate::util::varint::decode_varint(body, &mut p) {
//                 let decoded = crate::util::varint::zigzag_decode(val);
//                 let val_obj = if tag == 3 { Value::Int(decoded) } else { Value::Timestamp(decoded) };
//                 return crate::query::filter::compare_values(&val_obj, op, b);
//             }
//         }
//         4 => { // Float (8 bytes LE)
//             if let Ok(bits) = body.try_into().map(f64::from_le_bytes) {
//                 return crate::query::filter::compare_values(&Value::Float(bits), op, b);
//             }
//         }
//         5 => { // String
//             // Fix: We must respect the length provided in the header for exact slices
//             let v_len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
//             if let Some(s_bytes) = body.get(..v_len) {
//                 if let Ok(s) = std::str::from_utf8(s_bytes) {
//                     match (op, b) {
//                         (Operator::Eq, Value::String(t)) => return s == t,
//                         (Operator::StartsWith, Value::String(t)) => return s.starts_with(t),
//                         _ => return crate::query::filter::compare_values(&Value::String(s.to_string()), op, b),
//                     }
//                 }
//             }
//         }
//         _ => {
//             // Fallback for complex types (Map, Array, Reference)
//             if let Some(v) = crate::document::hako_doc::decode_value(tag, data) {
//                 return crate::query::filter::compare_values(&v, op, b);
//             }
//         }
//     }
//     if let Some(val) = physical_val {
//         // Use the flexible compare_values we just fixed
//         return crate::query::filter::compare_values(&val, op, query_val);
//     }
//     false
// }

fn compare_raw_bytes(tag: u8, data: &[u8], op: &Operator, b: &Value, blob_ctx: &mut BlobCtx<'_>) -> bool {
    // --- 1. Handle Super Tags (Zero-length headers / Tags with inlined data) ---
    if tag == 0xC0 { return crate::query::filter::compare_values(&Value::Null, op, b); }
    // Tag 0xC1: the ServerTimestamp placeholder. It carries no payload, so
    // the generic path below cannot resolve it. Only the null/exists
    // operators can decide it (#502); every other operator keeps its
    // legacy "no verdict" answer here.
    if tag == 0xC1 { return matches!(op, Operator::Exists | Operator::IsNotNull); }
    if tag == 0xC2 { return crate::query::filter::compare_values(&Value::Bool(true), op, b); }
    if tag == 0xC3 { return crate::query::filter::compare_values(&Value::Bool(false), op, b); }
    
    // Tag 0x10 - 0x1F: Small Integers
    if (tag & 0xF0) == 0x10 { 
        return crate::query::filter::compare_values(&Value::Int((tag & 0x0F) as i64), op, b); 
    }
    
    // Tag 0x40 - 0x47: Small Strings
    if (tag & 0xF8) == 0x40 { 
        let len = (tag & 0x07) as usize;
        if let Ok(s) = std::str::from_utf8(&data[..len]) {
            return crate::query::filter::compare_values(&Value::String(s.to_string()), op, b);
        }
        return false;
    }

    // --- 2. Handle Standard Tags (4-byte length prefix + Body) ---
    if data.len() < 4 { return false; }
    
    // Payload starts after 4-byte header
    let body = &data[4..];

    let physical_val = match tag {
        3 | 7 => { // Int or Timestamp (Zigzag Varint)
            let mut p = 0; 
            crate::util::varint::decode_varint(body, &mut p).map(|val| {
                let decoded = crate::util::varint::zigzag_decode(val);
                if tag == 3 { Value::Int(decoded) } else { Value::Timestamp(decoded) }
            })
        }
        4 => { // Float (8 bytes LE)
            body.get(..8)
                .and_then(|slice| slice.try_into().ok())
                .map(|arr| Value::Float(f64::from_le_bytes(arr)))
        }
        5 => { // String
            let v_len = u32::from_le_bytes(data[0..4].try_into().unwrap_or([0;4])) as usize;
            body.get(..v_len)
                .and_then(|s_bytes| std::str::from_utf8(s_bytes).ok())
                .map(|s| Value::String(s.to_string()))
        }
        6 => { // Binary
            let v_len = u32::from_le_bytes(data[0..4].try_into().unwrap_or([0;4])) as usize;
            body.get(..v_len).map(|bytes| Value::Binary(bytes.to_vec()))
        }
        _ => {
            // Fallback for complex types (Map, Array, Reference, BlobLink)
            crate::document::hako_doc::decode_value(tag, data)
        }
    };

    // If we successfully resolved a value from the disk,
    // run it through the flexible comparison logic.
    if let Some(val) = physical_val {
        // #532/#540: a blob field decides by its bytes, resolved here
        // per filter type (the raw lane has the manager in scope at
        // every entry). Unresolved, compare_values fails closed.
        if let Some(verdict) = blob_compare(&val, op, b, blob_ctx) {
            return verdict;
        }
        return crate::query::filter::compare_values(&val, op, b);
    }
    
    false
}

pub(crate) fn resolve_single_blob_in_worker(
    blob_manager: &crate::storage::blob::BlobManager,
    offset: u64, 
    len: u32,
) -> Value {
    // If read fails, return Null rather than panicking the worker
    let Ok(data) = blob_manager.read_at(offset, len) else {
        return Value::Null;
    };

    match String::from_utf8(data) {
        Ok(s) => Value::String(s),
        Err(e) => Value::Binary(e.into_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #538 review (finding 3): the per-row cache must serve repeat
    /// predicates on one blob field without re-reading the blob file.
    /// Pinned behaviorally: overwrite the blob bytes after the first
    /// read — a second read of the same (offset, len) must still
    /// return the first bytes (cache hit, no file re-read).
    #[test]
    fn blob_ctx_reads_each_blob_once_per_row() {
        let dir = std::env::temp_dir().join(format!(
            "hakodb-blobctx-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::sync::Arc::new(
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(dir.join("blobs"))
                .unwrap(),
        );
        let mgr = std::sync::Arc::new(crate::storage::blob::BlobManager::new(file, 0));
        mgr.write_at(b"AAAA", 0).unwrap();

        let mut ctx = BlobCtx::new(Some(&mgr));
        assert_eq!(ctx.bytes(0, 4), Some(&b"AAAA"[..]));
        mgr.write_at(b"BBBB", 0).unwrap();
        assert_eq!(
            ctx.bytes(0, 4),
            Some(&b"AAAA"[..]),
            "repeat predicate on the same blob must hit the per-row cache"
        );
        // A different blob re-reads.
        mgr.write_at(b"CCCC", 8).unwrap();
        assert_eq!(ctx.bytes(8, 4), Some(&b"CCCC"[..]));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
