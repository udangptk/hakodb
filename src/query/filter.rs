use crate::document::value::Value;
use std::cmp::Ordering;
use std::collections::HashSet; // Added for cleaner FTS logic

/// Predicate used by [`Filter`] and the query planner.
///
/// `Near` and `Traverse` are scan markers: outside their dedicated scans they
/// fail closed (return no rows) rather than silently matching everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Operator {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Gte,
    /// Less than.
    Lt,
    /// Less than or equal.
    Lte,
    /// Whole-word full-text match.
    Match,      // Full word matching
    /// Prefix of a full-text word (autocomplete).
    MatchPrefix, // Word-prefix matching (autocomplete; works on the FTS index)
    /// Substring match on strings.
    Contains,   // Substring matching
    /// String prefix match.
    StartsWith, // Prefix matching
    /// Field value is one of the array in `Filter.value`.
    In,
    /// Array field contains the given value.
    ArrayContains,
    /// Array field contains any of the given values.
    ArrayContainsAny,
    /// All array elements compare equal to the value (whole-value
    /// membership semantics, hakodb#71 F3 `all_eq`). Empty array fails
    /// closed (the elemMatch empty-array rule); cross-type numerics
    /// compare equal per `Value::PartialEq`.
    ArrayAllEq,
    /// Field value is not one of the array in `Filter.value`.
    NotIn,
    /// KNN marker (appended last: `as u8` discriminants of older variants
    /// must stay stable for the plan-cache key). The query vector rides
    /// `Filter.value` as `Value::Binary` (LE f32s); k rides the query
    /// limit. Never a boolean predicate — only the VectorKnn scan
    /// evaluates it; every other path treats it as unsatisfiable
    /// (fail-closed: KNN without its scan returns nothing, not everything).
    Near,
    /// Graph-traversal marker (appended last: same discriminant rule).
    /// `Filter.field` is the anchor collection; `Filter.value` is a
    /// `Value::Map` (`id` anchor id, `dir` 0/1/2, `edge` optional field,
    /// `depth` bound). Same contract as Near: only the Traverse scan
    /// evaluates it, every other path answers false (fail-closed).
    Traverse,
    /// Two-sided range: `lo <= value <= hi`, inclusive on both ends (issue
    /// #420). The bounds ride in `Filter.value` as `Value::Array([lo, hi])`
    /// (`Value` has no tuple variant, and the operator tells this carrier
    /// apart from `In`'s). Appended last: same discriminant rule as
    /// `Near`/`Traverse`.
    Between,
    /// The field is present and its value is `Null` (issue #502). The
    /// right-hand side is ignored. An absent field does **not** match: the
    /// unified-match rule stays ("a missing field rejects"). Appended last:
    /// same discriminant rule as `Near`/`Traverse`.
    IsNull,
    /// The field is present and its value is **not** `Null` (issue #502).
    /// The right-hand side is ignored; an absent field does not match.
    /// Appended last: same discriminant rule.
    IsNotNull,
    /// The field is present, whatever its value (`Null` included) (issue
    /// #502). The right-hand side is ignored; an absent field does not
    /// match. Appended last: same discriminant rule.
    Exists,
    /// SQL `LIKE` pattern match (issue #507): the **whole** value must match
    /// the pattern. `%` matches any sequence of characters (including none),
    /// `_` matches exactly one character, `\` escapes the next character
    /// (`\%` is a literal `%`; a trailing `\` is a literal `\`). The match is
    /// case-sensitive (like `Contains` / `StartsWith`), and a non-string
    /// value or pattern never matches. Appended last: same discriminant
    /// rule as `Near`/`Traverse`.
    Like,
    /// The string value **ends with** the pattern (issue #507) - the mirror
    /// of `StartsWith`. Case-sensitive; a non-string value or pattern never
    /// matches. Appended last: same discriminant rule.
    EndsWith,
}

/// How the filters in a group are combined.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FilterLogic {
    /// Every filter must hold.
    And,
    /// At least one filter must hold.
    Or,
}

/// A named group of filters combined by [`FilterLogic`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FilterGroup {
    pub logic: FilterLogic,
    pub filters: Vec<Filter>,
}

/// One predicate: `field <op> value`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Filter {
    /// Field name, dotted for nested Map fields.
    pub field: String,
    /// Predicate to apply.
    pub op: Operator,
    /// Right-hand side value.
    pub value: Value,
}

/// Shared `extra`-filter admission check (#192/#217 P0-A): every filter
/// must pass on the decoded doc; a missing field rejects (unified-match
/// rule). One matcher for every consumer of `Filter` lists — the Query
/// executor's filtered-ANN path and the engine's filtered hybrid search.
pub(crate) fn extras_match(
    doc: &crate::document::hako_doc::HakoDoc,
    extra: &[Filter],
) -> bool {
    extra.iter().all(|f| {
        doc.get(&f.field).is_some_and(|v| compare_values(v, &f.op, &f.value))
    })
}

/// True for the **presence predicates** (`Exists`, `IsNull`, `IsNotNull`):
/// they decide on the field's own presence/value, so an absent field is a
/// decided FALSE, not an UNKNOWN (issue #503).
///
/// Every other operator compares a **value**: on an absent field there is
/// nothing to compare, and the unified-match rule rejects the row.
#[inline]
pub fn is_presence_op(op: &Operator) -> bool {
    matches!(op, Operator::Exists | Operator::IsNull | Operator::IsNotNull)
}

/// The `id` path's numeric comparison: the same answer as
/// `compare_values(&Value::String(doc_id), op, v)` - the cross-type numeric
/// rule - **without** the per-row `Value::String` allocation.
///
/// #521: the id path used to compare the **stringified** pattern, so the
/// numeric rule never applied to the id field (`id Gt Int(9)` missed the
/// id `"10"`, `id Eq Int(5)` missed the id `"05"`). The id is already a
/// `&str`, so the numeric value is parsed here: the answer is numeric
/// **and** the scan stays allocation-free.
///
/// Only the value-comparing operators take the shortcut; every other
/// operator (`Exists`, `IsNull`, `In`, ...) is decided by `compare_values`.
pub(crate) fn compare_str_numeric(doc_id: &str, op: &Operator, v: &Value) -> bool {
    if !matches!(
        op,
        Operator::Eq | Operator::Ne | Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte
    ) {
        return compare_values(&Value::String(doc_id.to_string()), op, v);
    }
    match v {
        Value::Int(i) => match doc_id.parse::<i64>() {
            Ok(parsed) => eval_ordering(parsed.cmp(i), op),
            // A non-numeric id: `compare_values` decides (Eq -> false,
            // Ne -> true, the ordering -> the type-weight order).
            Err(_) => compare_values(&Value::String(doc_id.to_string()), op, v),
        },
        Value::Float(f) => match doc_id.parse::<f64>() {
            Ok(parsed) => eval_ordering(parsed.total_cmp(f), op),
            Err(_) => compare_values(&Value::String(doc_id.to_string()), op, v),
        },
        _ => compare_values(&Value::String(doc_id.to_string()), op, v),
    }
}

/// Evaluate a predicate against one field value. Numeric `Int`/`Float` values
/// compare together; other types compare within their own kind.
pub fn compare_values(a: &Value, op: &Operator, b: &Value) -> bool {
    // Handle the 'In' operator first because it breaks the standard (a, b) pairing logic
    // (a is the field value, b is the array of allowed values)
    match op {
        Operator::In => {
            return if let Value::Array(allowed) = b {
                // allowed.contains(a)
                allowed.iter().any(|item| compare_values(a, &Operator::Eq, item))
            } else {
                false
            };
        }
        Operator::NotIn => {
            return if let Value::Array(allowed) = b {
                // !allowed.contains(a)
                !allowed.iter().any(|item| compare_values(a, &Operator::Eq, item))
            } else {
                true
            };
        }
        Operator::ArrayContains => {
            return if let Value::Array(items) = a {
                items.contains(b)
            } else {
                false
            };
        }
        Operator::ArrayContainsAny => {
            return if let (Value::Array(items), Value::Array(query_items)) = (a, b) {
                query_items.iter().any(|qi| items.contains(qi))
            } else {
                false
            };
        }
        // hakodb#71 F3 `all_eq`: every element must compare equal. Empty
        // arrays fail closed (elemMatch empty-array rule), non-array left
        // side never matches.
        Operator::ArrayAllEq => {
            return if let Value::Array(items) = a {
                !items.is_empty() && items.iter().all(|item| item == b)
            } else {
                false
            };
        }
        // #420: the bounds pair - `lo <= value <= hi`, with the same
        // comparator the two range filters use (so the cross-type numeric
        // rule and the Null type-weight rule are the existing ones). A
        // malformed bounds value fails closed.
        Operator::Between => {
            let Value::Array(bounds) = b else { return false };
            let [lo, hi] = bounds.as_slice() else { return false };
            return compare_values(a, &Operator::Gte, lo) && compare_values(a, &Operator::Lte, hi);
        }
        // #502: the null/exists operators. They decide on the field's own
        // value, not on the right-hand side (which is ignored). A missing
        // field never reaches here: the matcher only calls the comparator
        // for a field the document carries, so "absent" fails closed.
        // `ServerTimestamp` is its own value (0xC1), not `Null`.
        Operator::IsNull => return matches!(a, Value::Null),
        Operator::IsNotNull => return !matches!(a, Value::Null),
        Operator::Exists => return true,
        _ => {} // Fall through to standard comparisons
    }


    // 2. Strict type equality (Fast Path)
    if matches!(op, Operator::Eq) && a == b { return true; }

    match (a, b) {
        // String-specific logic for FTS and standard comparisons
        // (Value::String(s), Value::Int(i)) => {
        //     if let Ok(parsed) = s.parse::<i64>() {
        //         return eval_ordering(parsed.cmp(i), op);
        //     }
        //     eval_ordering(a.cmp(b), op)
        // },
        // (Value::Int(i), Value::String(s)) => {
        //     if let Ok(parsed) = s.parse::<i64>() {
        //         return eval_ordering(i.cmp(&parsed), op);
        //     }
        //     eval_ordering(a.cmp(b), op)
        // },
        // (Value::String(s), Value::Float(f)) => {
        //     if let Ok(parsed) = s.parse::<f64>() {
        //         return eval_ordering(parsed.total_cmp(f), op);
        //     }
        //     eval_ordering(a.cmp(b), op)
        // },
        // The cross-type numeric arms keep the STORED value's direction
        // (#422): the comparison is "the stored value against the bound",
        // so the two directions are separate arms. Merging them into one
        // symmetric arm swapped the operands and inverted every ordering
        // (a stored Int(7) against the bound "8" answered 7 >= 8).
        (Value::String(s), Value::Int(i)) => {
            if let Ok(parsed) = s.parse::<i64>() {
                return eval_ordering(parsed.cmp(i), op);
            }
            // If not a valid number string, return false for Eq, true for Ne
            if matches!(op, Operator::Eq) { return false; }
            if matches!(op, Operator::Ne) { return true; }
            eval_ordering(a.cmp(b), op)
        },
        (Value::Int(i), Value::String(s)) => {
            if let Ok(parsed) = s.parse::<i64>() {
                return eval_ordering(i.cmp(&parsed), op);
            }
            if matches!(op, Operator::Eq) { return false; }
            if matches!(op, Operator::Ne) { return true; }
            eval_ordering(a.cmp(b), op)
        },
        (Value::String(s), Value::Float(f)) => {
            if let Ok(parsed) = s.parse::<f64>() {
                return eval_ordering(parsed.total_cmp(f), op);
            }
            if matches!(op, Operator::Eq) { return false; }
            if matches!(op, Operator::Ne) { return true; }
            eval_ordering(a.cmp(b), op)
        },
        (Value::Float(f), Value::String(s)) => {
            if let Ok(parsed) = s.parse::<f64>() {
                return eval_ordering(f.total_cmp(&parsed), op);
            }
            if matches!(op, Operator::Eq) { return false; }
            if matches!(op, Operator::Ne) { return true; }
            eval_ordering(a.cmp(b), op)
        },
        (Value::String(d), Value::String(f)) => match op {
            Operator::StartsWith => d.starts_with(f),
            Operator::EndsWith => d.ends_with(f),
            Operator::Contains => d.contains(f),
            // #507: the SQL `LIKE` dialect - anchored, case-sensitive,
            // `%` = any sequence, `_` = one character, `\` escapes.
            Operator::Like => like_match(d, f),
            Operator::Match => {
                // We create owned lowercase strings to ensure references created
                // by split_whitespace() remain valid while checking the HashSet.
                let d_lower = d.to_lowercase();
                let f_lower = f.to_lowercase();
                let doc_words: HashSet<&str> = d_lower.split_whitespace().collect();

                // Return true if every word in the filter exists in the document
                f_lower.split_whitespace().all(|w| doc_words.contains(w))
            }
            Operator::MatchPrefix => {
                // Word-prefix matching: every query word must be a prefix of some
                // word in the document (mirrors the FTS-index prefix scan).
                let d_lower = d.to_lowercase();
                let f_lower = f.to_lowercase();
                let doc_words: HashSet<&str> = d_lower.split_whitespace().collect();

                f_lower
                    .split_whitespace()
                    .all(|w| doc_words.iter().any(|doc_word| doc_word.starts_with(w)))
            }
            // Fallback for standard string sorting (Eq, Gt, etc.)
            _ => eval_ordering(d.cmp(f), op),
        },

        // Standard Order-based comparisons
        (Value::Int(a), Value::Int(b)) => eval_ordering(a.cmp(b), op),
        (Value::Timestamp(a), Value::Timestamp(b)) => eval_ordering(a.cmp(b), op),
        (Value::Binary(a), Value::Binary(b)) => eval_ordering(a.cmp(b), op),
        // #532/#540: a BlobLink against a Binary has no verdict here —
        // the bytes live in the blob store, not in the value. The matcher
        // lanes resolve the link to its bytes before comparing (per
        // filter type); this arm is defense for callers without a blob
        // manager, so the mixed pair can never fabricate equality
        // through the Ord fallback's `Equal` (the bug: every Binary Eq
        // matched every blob field). Every operator fails closed
        // here: an unresolved comparison is not a verdict in either
        // direction — "not proven equal" must never become "proven
        // unequal" for Ne (the review's HIGH 3: read failures and
        // the manager-less watch path matched every blob on Ne).
        // Decided Ne verdicts come from the resolution in the matcher
        // lanes, never from this arm. A BlobLink against a String
        // reaches the weight fallback below manager-less — Eq fails
        // closed there too.
        (Value::BlobLink { .. }, Value::Binary(_)) | (Value::Binary(_), Value::BlobLink { .. }) => {
            false
        }
        (Value::Bool(a), Value::Bool(b)) => eval_ordering(a.cmp(b), op),
        // Compatibility bridge: some older gateway payloads encoded booleans as 0/1 integers.
        // Keep equality/ordering behavior stable across mixed bool/int datasets.
        (Value::Bool(a), Value::Int(b)) => eval_ordering((*a as i64).cmp(b), op),
        (Value::Int(a), Value::Bool(b)) => eval_ordering(a.cmp(&(*b as i64)), op),
        // Compatibility bridge: bool string literals ("true"/"false") from legacy payloads.
        (Value::Bool(a), Value::String(s)) => parse_bool_like(s)
            .map(|b| eval_ordering(a.cmp(&b), op))
            .unwrap_or(false),
        (Value::String(s), Value::Bool(b)) => parse_bool_like(s)
            .map(|a| eval_ordering(a.cmp(b), op))
            .unwrap_or(false),

        (Value::Float(a), Value::Float(b)) => {
            if let Some(ord) = a.partial_cmp(b) {
                eval_ordering(ord, op)
            } else {
                false
            }
        }

        (Value::Null, Value::Null) => eval_ordering(Ordering::Equal, op),
        (Value::Int(a_val), Value::Float(b_val)) => {
            eval_ordering((*a_val as f64).total_cmp(b_val), op)
        }
        (Value::Float(a_val), Value::Int(b_val)) => {
            eval_ordering(a_val.total_cmp(&(*b_val as f64)), op)
        }

        // Reference comparison
        (
            Value::Reference {
                collection: c1,
                doc_id: i1,
            },
            Value::Reference {
                collection: c2,
                doc_id: i2,
            },
        ) => eval_ordering(c1.cmp(c2).then(i1.cmp(i2)), op),

        // Cross-type comparisons or comparisons involving ServerTimestamp placeholders
        // In Firestore-style engines, comparing different types usually returns false.
        // _ => eval_ordering(a.cmp(b), op),
        _ => {
            if a.type_weight() != b.type_weight() {
                // Special case: Allow cross-comparison of Int and Float as "Numbers"
                let is_numeric = (matches!(a, Value::Int(_)) || matches!(a, Value::Float(_))) &&
                                 (matches!(b, Value::Int(_)) || matches!(b, Value::Float(_)));
                if !is_numeric { return eval_ordering(a.type_weight().cmp(&b.type_weight()), op); }
            }
            eval_ordering(a.cmp(b), op)
        }
    }
}

#[inline]
pub(crate) fn parse_bool_like(input: &str) -> Option<bool> {
    match input.trim().to_ascii_lowercase().as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// SQL `LIKE` match (issue #507).
///
/// The dialect:
/// * the pattern is **anchored** - the whole value must match;
/// * `%` matches any sequence of characters, including the empty one;
/// * `_` matches exactly one **character** (a multi-byte UTF-8 character is
///   one `_`, never one byte);
/// * `\` escapes the next character, so `\%` is a literal `%`, `\_` a
///   literal `_` and `\\` a literal `\`; a trailing `\` (nothing to escape)
///   is a literal `\`;
/// * the match is case-sensitive.
///
/// Char-safe and allocation-free: the walk keeps byte positions, but every
/// step that the dialect counts as "one character" advances by one `char`,
/// so a multi-byte character is never split. No `to_lowercase` copy either
/// (the `Match` operator's two copies per row are deliberately not copied
/// here).
fn like_match(value: &str, pattern: &str) -> bool {
    let mut vi = 0usize; // the value's byte position
    let mut pi = 0usize; // the pattern's byte position
    let mut star: Option<usize> = None; // the byte position of the last `%`
    let mut mark = 0usize; // the value's byte position where the `%` began
    loop {
        let pc = pattern[pi..].chars().next();
        let vc = value[vi..].chars().next();
        let matched = match pc {
            Some('%') => {
                // the wildcard: remember it and let it swallow the value
                star = Some(pi);
                mark = vi;
                pi += 1;
                true
            }
            Some('_') => match vc {
                Some(c) => {
                    pi += 1;
                    vi += c.len_utf8();
                    true
                }
                None => false,
            },
            Some('\\') => {
                // the escaped character (a trailing `\` is a literal `\`)
                let escaped = pattern[pi + 1..].chars().next();
                let literal = escaped.unwrap_or('\\');
                match vc {
                    Some(c) if c == literal => {
                        pi += 1 + escaped.map(|c| c.len_utf8()).unwrap_or(0);
                        vi += c.len_utf8();
                        true
                    }
                    _ => false,
                }
            }
            Some(c) => match vc {
                Some(v) if v == c => {
                    pi += c.len_utf8();
                    vi += v.len_utf8();
                    true
                }
                _ => false,
            },
            None => {
                // the pattern is exhausted: the value must be exhausted too
                vi >= value.len()
            }
        };
        if matched {
            if pi >= pattern.len() && vi >= value.len() {
                return true;
            }
            continue;
        }
        // No match here: grow the last `%` by one character and retry.
        let Some(s) = star else { return false };
        let Some(c) = value[mark..].chars().next() else { return false };
        mark += c.len_utf8();
        pi = s + 1;
        vi = mark;
    }
}

/// Internal helper to map a Sort Ordering to an Operator boolean
fn eval_ordering(ord: Ordering, op: &Operator) -> bool {
    match op {
        Operator::Eq => ord == Ordering::Equal,
        Operator::Ne => ord != Ordering::Equal,
        Operator::Gt => ord == Ordering::Greater,
        Operator::Gte => ord == Ordering::Greater || ord == Ordering::Equal,
        Operator::Lt => ord == Ordering::Less,
        Operator::Lte => ord == Ordering::Less || ord == Ordering::Equal,
        // String-only operators return false if used on non-string types
        Operator::Match
        | Operator::MatchPrefix
        | Operator::Contains
        | Operator::StartsWith
        // #507: the pattern and the suffix are string-only too.
        | Operator::Like
        | Operator::EndsWith
        | Operator::In
        | Operator::NotIn
        | Operator::ArrayContains
        | Operator::ArrayContainsAny
        | Operator::ArrayAllEq
        // Near is a scan, not a predicate: only the VectorKnn arm (which
        // verifies everything itself and marks the plan satisfied) may
        // produce rows for it. Any re-verification path answers false.
        // Traverse identical: only the Traverse scan evaluates it.
        // Between identical: it is answered by the bounds pair above.
        // IsNull / IsNotNull / Exists identical: they are answered by the
        // field's own value, never by an ordering comparison.
        | Operator::Near
        | Operator::Traverse
        | Operator::Between
        | Operator::IsNull
        | Operator::IsNotNull
        | Operator::Exists => false,
    }
}
