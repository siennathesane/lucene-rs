//! Stateless sorted top-k collection. Heap memory is bounded by the requested size; unlike `search`, this
//! collector visits every match and does not use score-based block pruning.
//!
//! Each segment keeps a local heap over borrowed sort keys (dictionary terms are compared in
//! the mapped file without materializing), and only the per-segment winners are materialized
//! into owned [`FieldDoc`]s and merged globally.
use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::document::DocValuesType;
use crate::error::{Error, Result};
use crate::index::doc_values::{ColumnKeys, DvKey, SortValue, compare_keys};
use crate::search::searcher::{Weight, is_live, scorer};
use crate::{IndexSearcher, Query};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Bound;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortOrder {
    #[default]
    Asc,
    Desc,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingValue {
    #[default]
    First,
    Last,
}
/// Which of a document's several values a sort field reads (Lucene's `SortedSetSelector`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Selector {
    /// The smallest value of the document (the only one when single-valued).
    #[default]
    Min,
    /// The largest value of the document.
    Max,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SortField {
    pub field: String,
    pub order: SortOrder,
    pub missing: MissingValue,
    pub selector: Selector,
}

impl SortField {
    #[must_use]
    pub fn new(field: impl Into<String>, order: SortOrder, missing: MissingValue) -> Self {
        Self {
            field: field.into(),
            order,
            missing,
            selector: Selector::Min,
        }
    }
    /// Sets which of a document's values the sort reads.
    #[must_use]
    pub const fn selector(mut self, selector: Selector) -> Self {
        self.selector = selector;
        self
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sort {
    Score,
    Fields(Vec<SortField>),
}
#[derive(Clone, Debug, PartialEq)]
pub struct FieldDoc {
    pub doc: u32,
    pub score: f32,
    pub sort_values: Vec<Option<SortValue>>,
}

fn invalid(message: &str) -> Error {
    Error::IllegalArgument(message.into())
}

fn compare(a: &FieldDoc, b: &FieldDoc, sort: &Sort) -> Ordering {
    compare_parts(
        &owned_keys(&a.sort_values),
        a.score,
        a.doc,
        &owned_keys(&b.sort_values),
        b.score,
        b.doc,
        sort,
    )
}

/// Borrowed keys for owned sort values (`None` stays missing).
fn owned_keys(values: &[Option<SortValue>]) -> Vec<Option<DvKey<'_>>> {
    values.iter().map(|v| v.as_ref().map(DvKey::from)).collect()
}

/// The full ordering: sort values (Lucene's anti-compare: "better" compares `Less`), then
/// ascending doc ID. `Option` keys are `None` for missing values.
fn compare_parts(
    a: &[Option<DvKey>],
    a_score: f32,
    a_doc: u32,
    b: &[Option<DvKey>],
    b_score: f32,
    b_doc: u32,
    sort: &Sort,
) -> Ordering {
    let order = match sort {
        Sort::Score => b_score.total_cmp(&a_score),
        Sort::Fields(fields) => compare_keys(a, b, fields),
    };
    order.then(a_doc.cmp(&b_doc))
}

/// Inline capacity for sort keys: the overwhelming majority of sorts carry one
/// or two fields; deeper sorts fall back to an owned `Vec`.
const INLINE_KEYS: usize = 4;

/// Pre-tested documents per pass-rate window: the pre-test retires when most
/// documents in a window are competitive (the bottom moves with the scan), and
/// the window spans the early creep phase so the steady phase decides.
const PRETEST_WINDOW: u32 = 4096;

/// A hit's sort keys: an inline array (no per-document allocation) when the
/// sort fits, otherwise an owned vector. The keys borrow the segment's column
/// data.
enum HitKeys<'a> {
    Inline {
        n: u8,
        keys: [Option<DvKey<'a>>; INLINE_KEYS],
    },
    Owned(Vec<Option<DvKey<'a>>>),
}

impl<'a> HitKeys<'a> {
    /// The keys carry the segment's column data (lifetime `'a`), so the slice
    /// may outlive the `HitKeys` borrow that produced it.
    fn as_slice(&self) -> &[Option<DvKey<'a>>] {
        match self {
            // `n <= INLINE_KEYS` is the constructor's contract
            #[allow(clippy::indexing_slicing)]
            Self::Inline { n, keys } => &keys[..usize::from(*n)],
            Self::Owned(v) => v,
        }
    }
}

/// One candidate inside a segment's local heap.
struct SegHit<'a> {
    doc: u32,
    score: f32,
    keys: HitKeys<'a>,
    sort: &'a Sort,
}

impl PartialEq for SegHit<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for SegHit<'_> {}
impl PartialOrd for SegHit<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SegHit<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        // `compare_parts` ranks better hits `Less`, so a `BinaryHeap`'s peak is the worst.
        compare_parts(
            self.keys.as_slice(),
            self.score,
            self.doc,
            other.keys.as_slice(),
            other.score,
            other.doc,
            self.sort,
        )
    }
}

fn validate_bounds<T: PartialOrd>(lower: &Bound<T>, upper: &Bound<T>) -> Result<()> {
    if let (Bound::Included(a) | Bound::Excluded(a), Bound::Included(b) | Bound::Excluded(b)) =
        (lower, upper)
        && a > b
    {
        return Err(invalid("range lower bound exceeds upper bound"));
    }
    Ok(())
}

impl IndexSearcher {
    pub(super) fn validate_query(&self, query: &Query) -> Result<()> {
        match query {
            Query::I64Range {
                field,
                lower,
                upper,
            } => {
                validate_bounds(lower, upper)?;
                self.validate_column(field, Some(DocValuesType::I64))?;
            }
            Query::F64Range {
                field,
                lower,
                upper,
            } => {
                for b in [lower, upper] {
                    if let Bound::Included(v) | Bound::Excluded(v) = b
                        && !v.is_finite()
                    {
                        return Err(invalid("range bounds must be finite"));
                    }
                }
                validate_bounds(lower, upper)?;
                self.validate_column(field, Some(DocValuesType::F64))?;
            }
            Query::Boolean(b) => {
                for (q, _) in &b.clauses {
                    self.validate_query(q)?;
                }
            }
            Query::Boost(q, boost) => {
                if !boost.is_finite() || *boost < 0.0 {
                    return Err(invalid("boost must be finite and nonnegative"));
                }
                self.validate_query(q)?;
            }
            Query::ConstantScore(q) => self.validate_query(q)?,
            _ => (),
        }
        Ok(())
    }

    fn validate_column(&self, field: &str, expected: Option<DocValuesType>) -> Result<()> {
        self.validate_column_inner(field, expected, false)
    }

    /// `for_sort` rejects point-only fields: they carry no doc values to sort by.
    fn validate_column_inner(
        &self,
        field: &str,
        expected: Option<DocValuesType>,
        for_sort: bool,
    ) -> Result<()> {
        let mut kind = expected;
        let mut has_doc_values = false;
        for info in self
            .reader()
            .segments()
            .iter()
            .filter_map(|s| s.field_infos().get(field))
        {
            if let Some(actual) = info.doc_values {
                has_doc_values = true;
                if kind.is_some_and(|k| k != actual) {
                    return Err(invalid("incompatible doc values type"));
                }
                kind = Some(actual);
            } else if let Some(point) = info.point_kind {
                if for_sort {
                    return Err(invalid("field has no doc values"));
                }
                // Range filters run over points; sorts still need doc values.
                if kind.is_some_and(|k| k != point) {
                    return Err(invalid("incompatible point value type"));
                }
                kind = Some(point);
            } else if info.index_options != crate::IndexOptions::None {
                return Err(invalid("field has no doc values"));
            }
        }
        if for_sort && !has_doc_values {
            return Err(invalid("field has no doc values"));
        }
        Ok(())
    }

    /// Validates a `search_after` boundary against the sort and returns its borrowed keys.
    fn validate_boundary<'a>(
        &self,
        sort: &Sort,
        after: Option<&'a FieldDoc>,
    ) -> Result<Vec<Option<DvKey<'a>>>> {
        let Some(after) = after else {
            return Ok(Vec::new());
        };
        // field-sort boundaries carry NaN scores (they are never compared);
        // only score-sort boundaries must be finite
        if matches!(sort, Sort::Score) && !after.score.is_finite() {
            return Err(invalid("boundary score must be finite"));
        }
        match sort {
            Sort::Score if !after.sort_values.is_empty() => {
                return Err(invalid("score boundary must not contain field values"));
            }
            Sort::Fields(fields) => {
                if fields.len() != after.sort_values.len() {
                    return Err(invalid("boundary must contain one value per sort field"));
                }
                for (field, value) in fields.iter().zip(&after.sort_values) {
                    let kind = match value {
                        None => continue,
                        Some(SortValue::I64(_)) => DocValuesType::I64,
                        Some(SortValue::F64(v)) if v.is_finite() => DocValuesType::F64,
                        Some(SortValue::F64(_)) => {
                            return Err(invalid("boundary value must be finite"));
                        }
                        Some(SortValue::Keyword(_)) => DocValuesType::Keyword,
                        Some(SortValue::Binary(_)) => DocValuesType::Binary,
                    };
                    self.validate_column(&field.field, Some(kind))?;
                }
            }
            Sort::Score => (),
        }
        Ok(after
            .sort_values
            .iter()
            .map(|v| v.as_ref().map(DvKey::from))
            .collect())
    }

    /// Collects up to `size` hits strictly after a score/field-sort boundary.
    /// Pass `None` for the first batch, then the last returned hit for the next batch.
    /// The caller must keep the reader snapshot, query and sort unchanged between calls.
    /// This method manages no cursor state and computes no total; use [`Self::count`]
    /// separately when an exact count is needed. This collector still visits all matches.
    /// Missing values are ordered independently of sort direction; a multi-valued sort
    /// field reads its smallest (or, with [`Selector::Max`], largest) value per document.
    /// Ties use ascending doc ID.
    ///
    /// # Errors
    /// Invalid ranges, column types, zero size, or malformed boundary values.
    pub fn search_after(
        &self,
        query: &Query,
        sort: &Sort,
        size: usize,
        after: Option<&FieldDoc>,
    ) -> Result<Vec<FieldDoc>> {
        if size == 0 {
            return Err(invalid("size must be positive"));
        }
        self.validate_query(query)?;
        if let Sort::Fields(fields) = sort {
            if fields.is_empty() {
                return Err(invalid("sort needs at least one field"));
            }
            for f in fields {
                self.validate_column_inner(&f.field, None, true)?;
            }
        }
        let after_keys = self.validate_boundary(sort, after)?;
        let weight = self.create_weight(&query.rewrite(), 1.0);
        let fields: &[SortField] = match sort {
            Sort::Score => &[],
            Sort::Fields(fields) => fields,
        };
        let ctx = WalkContext {
            sort,
            fields,
            after_keys: &after_keys,
            after,
            size,
        };
        let mut best: Vec<FieldDoc> = Vec::new();
        for (seg, &base) in self
            .reader()
            .segments()
            .iter()
            .zip(self.reader().doc_bases())
        {
            best.extend(collect_segment(&weight, seg, base, &ctx)?);
        }
        best.sort_by(|a, b| compare(a, b, sort));
        best.truncate(size);
        Ok(best)
    }
}

/// Everything `collect_segment` needs beyond the weight, segment and base.
struct WalkContext<'a> {
    sort: &'a Sort,
    fields: &'a [SortField],
    after_keys: &'a [Option<DvKey<'a>>],
    after: Option<&'a FieldDoc>,
    size: usize,
}

/// The heap's worst element as `(first key, doc)`: the pre-test's bottom. The
/// keys carry the segment's column data, so the copy is lifetime-safe.
fn refresh_bottom<'a>(bottom: &mut Option<(DvKey<'a>, u32)>, heap: &BinaryHeap<SegHit<'a>>) {
    *bottom = heap.peek().and_then(|worst| {
        let key = worst.keys.as_slice().first()?.as_ref()?;
        Some((
            match key {
                DvKey::I64(v) => DvKey::I64(*v),
                DvKey::F64(v) => DvKey::F64(*v),
                DvKey::Bytes(b) => DvKey::Bytes(b),
            },
            worst.doc,
        ))
    });
}

/// A rank transform for single-numeric sorts: `(missing flag, order bits)` such
/// that tuple ordering equals the sort order under both directions and both
/// missing-value policies (`compare_keys` places missing values by policy
/// regardless of direction, and inverts only the value compare).
const fn numeric_rank(bits: u64, asc: bool) -> u64 {
    if asc { bits } else { !bits }
}

/// Single-numeric-field sorts run a flat `(missing flag, order bits, doc)`
/// heap: three machine words per element, tuple sift compares instead of
/// `compare_parts`, one doc-value read per document. Documents come from the
/// query's scorer, and once the heap fills the points-backed competitive
/// window narrows the stream the same way the generic collector does. The
/// output re-reads values through the ordinary conversion, so results match
/// the generic path bit for bit. `None` when the sort is not a single numeric
/// field (the caller falls back to the generic collector).
#[allow(clippy::too_many_lines)] // the collection loop mirrors collect_segment's shape
fn collect_segment_single_numeric(
    weight: &Weight,
    seg: &crate::index::segment::SegmentReader,
    base: u32,
    ctx: &WalkContext<'_>,
) -> Option<Result<Vec<FieldDoc>>> {
    let (Sort::Fields(_), [f]) = (&ctx.sort, ctx.fields) else {
        return None;
    };
    let field = f;
    let keys = seg.column_keys(&field.field)?;
    let crate::index::doc_values::ColumnKeys::Ram(column) = keys;
    // numeric only: the first present value's variant decides for the column
    // (a field's doc-values type is fixed for the whole segment)
    let numeric = column
        .iter()
        .find_map(|v| v.first())
        .is_some_and(|v| matches!(v, SortValue::I64(_) | SortValue::F64(_)));
    if !numeric {
        return None;
    }
    let asc = field.order == SortOrder::Asc;
    let want_max = field.selector == Selector::Max;
    let missing_first = field.missing == MissingValue::First;
    // (missing flag, order bits): missing-First ranks before present values in
    // both directions, missing-Last after them
    let present_flag = u8::from(missing_first);
    let missing_flag = u8::from(!missing_first);
    let missing_tuple = (missing_flag, 0u64);

    let rank_of = |value: &SortValue| -> Option<(u8, u64)> {
        let bits = match value {
            SortValue::I64(v) => crate::index::doc_values::sortable_i64(*v),
            SortValue::F64(v) => crate::index::doc_values::sortable_f64_bits(v.to_bits()),
            SortValue::Keyword(_) | SortValue::Binary(_) => return None,
        };
        Some((present_flag, numeric_rank(bits, asc)))
    };
    let after_tuple = ctx.after_keys.first().map_or(
        Some((missing_flag, 0u64)), // no boundary keys: nothing to compare
        |key| match key {
            None => Some((missing_flag, 0u64)),
            Some(DvKey::I64(v)) => Some((
                present_flag,
                numeric_rank(crate::index::doc_values::sortable_i64(*v), asc),
            )),
            Some(DvKey::F64(v)) => Some((
                present_flag,
                numeric_rank(
                    crate::index::doc_values::sortable_f64_bits(v.to_bits()),
                    asc,
                ),
            )),
            Some(DvKey::Bytes(_)) => None, // keyword boundary: fall back
        },
    );
    if ctx.after.is_some()
        && ctx
            .after_keys
            .first()
            .is_some_and(|k| matches!(k, Some(DvKey::Bytes(_))))
    {
        return None; // a keyword boundary against a numeric sort: fall back
    }

    let Ok(Some(mut scorer)) = scorer(weight, seg) else {
        // a failed scorer build falls back to the generic path's error handling
        return None;
    };
    let scorer_cost = scorer.cost();
    let sort_field_bits = (field.field.as_str(), asc);
    let mut heap: std::collections::BinaryHeap<(u8, u64, u32)> =
        std::collections::BinaryHeap::new();
    let mut competitive: Option<Vec<u32>> = None;
    let mut competitive_dead = false;
    let mut comp_idx = 0usize;
    let mut visited: i32 = -1;
    let live = seg.live_docs();
    loop {
        let doc = if let Some(list) = &competitive {
            let mut found = NO_MORE_DOCS;
            while let Some(&target) = list.get(comp_idx) {
                comp_idx = comp_idx.saturating_add(1);
                let target = i32::try_from(target).unwrap_or(i32::MAX);
                if target <= visited {
                    continue;
                }
                let d = scorer.advance(target);
                visited = visited.max(d);
                if d == target {
                    found = d;
                    break;
                }
            }
            if found == NO_MORE_DOCS {
                break;
            }
            found
        } else {
            let d = scorer.next_doc();
            if d == NO_MORE_DOCS {
                break;
            }
            visited = d;
            d
        };
        if !is_live(live, doc) {
            continue;
        }
        let Some(local) = u32::try_from(doc).ok() else {
            return Some(Err(invalid("negative doc ID")));
        };
        let rank = match column
            .get(usize::try_from(local).unwrap_or(usize::MAX))
            .and_then(|v| if want_max { v.last() } else { v.first() })
        {
            Some(value) => rank_of(value)?,
            None => missing_tuple,
        };
        // the tuple carries the global doc id: the after-boundary compares
        // across segments, so the doc tiebreak must not clamp at the base
        let tuple = (rank.0, rank.1, base.saturating_add(local));
        if let (Some(after), Some(after_bits)) = (ctx.after, after_tuple) {
            // collect only what ranks after the boundary (keys, then doc id)
            let past = (tuple.0, tuple.1) > after_bits
                || ((tuple.0, tuple.1) == after_bits && tuple.2 > after.doc);
            if !past {
                continue;
            }
        }
        if heap.len() < ctx.size {
            heap.push(tuple);
            // the heap just filled: its worst element is the first bottom
            if heap.len() == ctx.size && competitive.is_none() && !competitive_dead {
                match engage_numeric(seg, &sort_field_bits, &heap, scorer_cost) {
                    Some(list) => {
                        competitive = Some(list);
                        comp_idx = 0;
                    }
                    None => competitive_dead = true,
                }
            }
        } else if heap.peek().is_some_and(|worst| *worst > tuple) {
            heap.pop();
            heap.push(tuple);
            // the bottom improved: try the points-backed competitive window once
            if competitive.is_none() && !competitive_dead {
                match engage_numeric(seg, &sort_field_bits, &heap, scorer_cost) {
                    Some(list) => {
                        competitive = Some(list);
                        comp_idx = 0;
                    }
                    None => competitive_dead = true,
                }
            }
        }
    }
    let mut out = Vec::with_capacity(heap.len());
    for (_, _, doc) in heap.into_sorted_vec() {
        let local = doc.saturating_sub(base);
        out.push(FieldDoc {
            doc,
            score: f32::NAN,
            sort_values: vec![keys.selector_value(local, want_max)],
        });
    }
    Some(Ok(out))
}

/// The points-backed competitive window for the flat numeric heap: the heap's
/// peak carries the bottom's DESC-transformed bits, so the raw sortable bits
/// come back by inverting the transform.
fn engage_numeric(
    seg: &crate::index::segment::SegmentReader,
    (field, asc): &(&str, bool),
    heap: &std::collections::BinaryHeap<(u8, u64, u32)>,
    scorer_cost: i64,
) -> Option<Vec<u32>> {
    let (_, bottom_bits, _) = heap.peek()?;
    let raw = if *asc { *bottom_bits } else { !*bottom_bits };
    let list = seg.points_competitive_docs_bits(field, raw, *asc)?;
    (i64::try_from(list.len()).is_ok_and(|len| len.saturating_mul(8) < scorer_cost)).then_some(list)
}

/// One segment's local top-`size` as owned [`FieldDoc`]s;/// One segment's local top-`size` as owned [`FieldDoc`]s; keys stay borrowed so dictionary
/// terms are compared in the mapped file without materializing them.
#[allow(clippy::too_many_lines)] // one cohesive collection loop; splitting hides the flow
fn collect_segment(
    weight: &Weight,
    seg: &crate::index::segment::SegmentReader,
    base: u32,
    ctx: &WalkContext<'_>,
) -> Result<Vec<FieldDoc>> {
    if let Some(result) = collect_segment_single_numeric(weight, seg, base, ctx) {
        return result;
    }
    let Some(mut scorer) = scorer(weight, seg)? else {
        return Ok(Vec::new());
    };
    let keys: Vec<Option<ColumnKeys<'_>>> = match ctx.sort {
        Sort::Score => Vec::new(),
        Sort::Fields(fields) => fields.iter().map(|f| seg.column_keys(&f.field)).collect(),
    };
    // Early termination applies here too: same queried order, keys non-decreasing.
    let sorted_by_query = seg.info.index_sort() == Some(ctx.fields);
    // Points-backed competitive iteration (Lucene's PointsCompetitiveDISIBuilder):
    // once the heap fills, docs outside the competitive value window cannot beat
    // the bottom; the sort field's 1-D points enumerate competitive docs without
    // touching doc values, and the scorer only advances through them. Over- and
    // multi-valued selectors make the window a superset of the competitive docs,
    // which is safe: extra docs are scanned, none are missed.
    let sort_field: Option<(&str, bool)> = match (&ctx.sort, ctx.fields) {
        (Sort::Fields(_), [field]) => Some((field.field.as_str(), field.order == SortOrder::Desc)),
        _ => None,
    };
    let scorer_cost = scorer.cost();
    let mut competitive: Option<Vec<u32>> = None;
    let mut competitive_dead = false;
    let mut comp_idx = 0usize;
    let mut visited: i32 = -1;
    // The heap's worst element, cached as (first key, doc): most documents lose
    // to it, and the pre-test below compares one key before building any hit.
    // The pre-test applies to single-field sorts only — it must mirror
    // compare_parts exactly (direction, missing placement, doc tiebreak).
    let single_field = matches!(&ctx.sort, Sort::Fields(fields) if fields.len() == 1);
    // the pre-test retires when it stops paying: over a window of pre-tested
    // documents, a high pass rate means the bottom moves with the scan (the
    // numeric DESC creep — every document competitive) and the test just
    // doubles the work, while a low pass rate (the tag sorts: the bottom
    // creeps one step per thousand docs, and the early creep phase must not
    // decide) means it skips nearly everything. The window spans the initial
    // creep so the steady-phase rate decides.
    let mut pretest_seen: u32 = 0;
    let mut pretest_pass: u32 = 0;
    let mut pretest_dead = false;
    let mut bottom: Option<(DvKey<'_>, u32)> = None;
    #[allow(clippy::redundant_closure_for_method_calls)]
    let mut heap: BinaryHeap<SegHit<'_>> = BinaryHeap::new();
    // engage the points-backed competitive window: the heap's worst element is
    // the bottom; docs outside the window cannot compete any more
    let try_engage = |heap: &BinaryHeap<SegHit<'_>>| -> Option<Vec<u32>> {
        let (field, desc) = sort_field?;
        let bottom = heap.peek()?.keys.as_slice().first()?.as_ref()?;
        let list = seg.points_competitive_docs(field, bottom, !desc)?;
        (i64::try_from(list.len()).is_ok_and(|len| len.saturating_mul(8) < scorer_cost))
            .then_some(list)
    };
    // field sorts never read scores (compare_parts ranks by keys, ties by doc
    // id): skip BM25 entirely and carry NaN like Lucene's sorted searches
    let scoring = matches!(ctx.sort, Sort::Score);
    loop {
        let doc = if let Some(list) = &competitive {
            // walk the competitive list; the scorer skips (jump-advances) to
            // each competitive doc, so non-competitive docs never decode a
            // doc value — docs already visited are skipped by the watermark
            let mut found = NO_MORE_DOCS;
            while let Some(&target) = list.get(comp_idx) {
                comp_idx = comp_idx.saturating_add(1);
                let target = i32::try_from(target).unwrap_or(i32::MAX);
                if target <= visited {
                    continue;
                }
                let d = scorer.advance(target);
                visited = visited.max(d);
                if d == target {
                    found = d;
                    break;
                }
            }
            if found == NO_MORE_DOCS {
                break;
            }
            found
        } else {
            let d = scorer.next_doc();
            if d == NO_MORE_DOCS {
                break;
            }
            visited = d;
            d
        };
        if !is_live(seg.live_docs(), doc) {
            continue;
        }
        let local = u32::try_from(doc).map_err(|_| invalid("negative doc ID"))?;
        // pre-test: a single-field sort decides competitiveness with one key —
        // most documents lose to the cached bottom, so the hit is never built
        if single_field
            && competitive.is_none()
            && !pretest_dead
            && heap.len() >= ctx.size
            && let (Some((bottom_key, bottom_doc)), Some(column)) =
                (bottom.as_ref(), keys.first().and_then(|k| k.as_ref()))
        {
            #[allow(clippy::indexing_slicing)] // single_field guarantees one field
            let field = &ctx.fields[0];
            let want_max = field.selector == Selector::Max;
            let key = column.selector_key(local, want_max);
            let ord = match (key.as_ref(), bottom_key) {
                // the cached bottom always carries a key: a missing bottom key
                // would have made the pre-test ineligible via the scan path
                (None, _) => {
                    if field.missing == MissingValue::First {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
                (Some(k), b) => {
                    if field.order == SortOrder::Asc {
                        k.compare(b)
                    } else {
                        b.compare(k)
                    }
                }
            };
            let competitive = ord.then(local.cmp(bottom_doc)).is_le();
            pretest_seen = pretest_seen.saturating_add(1);
            pretest_pass = pretest_pass.saturating_add(u32::from(competitive));
            if pretest_seen >= PRETEST_WINDOW {
                // retire only when the test stops skipping: a mostly-competitive
                // stream is cheaper to collect the plain way
                if pretest_pass.saturating_mul(2) >= PRETEST_WINDOW {
                    pretest_dead = true;
                }
                pretest_seen = 0;
                pretest_pass = 0;
            }
            if !competitive {
                continue;
            }
        }
        let keys = if ctx.fields.len() <= INLINE_KEYS {
            let mut inline = [None; INLINE_KEYS];
            for (v, (f, k)) in inline.iter_mut().zip(ctx.fields.iter().zip(&keys)) {
                *v = k
                    .as_ref()
                    .and_then(|k| k.selector_key(local, f.selector == Selector::Max));
            }
            HitKeys::Inline {
                n: u8::try_from(ctx.fields.len()).unwrap_or(u8::MAX),
                keys: inline,
            }
        } else {
            HitKeys::Owned(
                ctx.fields
                    .iter()
                    .zip(&keys)
                    .map(|(f, k)| {
                        k.as_ref()
                            .and_then(|k| k.selector_key(local, f.selector == Selector::Max))
                    })
                    .collect(),
            )
        };
        let score = if scoring { scorer.score() } else { f32::NAN };
        let hit = SegHit {
            doc: base.saturating_add(local),
            score,
            keys,
            sort: ctx.sort,
        };
        if scoring && !hit.score.is_finite() {
            return Err(invalid("nonfinite score"));
        }
        if ctx.after.is_some() {
            let c = compare_parts(
                hit.keys.as_slice(),
                hit.score,
                hit.doc,
                ctx.after_keys,
                ctx.after.map_or(0.0, |a| a.score),
                ctx.after.map_or(0, |a| a.doc),
                ctx.sort,
            );
            if !c.is_gt() {
                continue;
            }
        }
        if heap.len() < ctx.size {
            heap.push(hit);
            refresh_bottom(&mut bottom, &heap);
            // the heap just filled: its worst element is the first bottom
            if heap.len() == ctx.size && competitive.is_none() && !competitive_dead {
                match try_engage(&heap) {
                    Some(list) => {
                        competitive = Some(list);
                        comp_idx = 0;
                    }
                    None => competitive_dead = true,
                }
            }
        } else if heap.peek().is_some_and(|worst| hit < *worst) {
            heap.pop();
            heap.push(hit);
            refresh_bottom(&mut bottom, &heap);
            // the bottom improved: try the points-backed competitive window once
            if competitive.is_none() && !competitive_dead {
                match try_engage(&heap) {
                    Some(list) => {
                        competitive = Some(list);
                        comp_idx = 0;
                    }
                    None => competitive_dead = true,
                }
            }
        } else if sorted_by_query {
            break;
        }
    }
    let mut out = Vec::with_capacity(heap.len());
    for winner in heap.into_sorted_vec() {
        let local = winner.doc.saturating_sub(base);
        out.push(FieldDoc {
            doc: winner.doc,
            score: winner.score,
            sort_values: ctx
                .fields
                .iter()
                .zip(&keys)
                .map(|(f, k)| {
                    k.as_ref()
                        .and_then(|k| k.selector_value(local, f.selector == Selector::Max))
                })
                .collect(),
        });
    }
    Ok(out)
}
