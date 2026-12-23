//! Stateless sorted top-k collection. Heap memory is bounded by the requested size; unlike `search`, this
//! collector visits every match and does not use score-based block pruning.
//!
//! Each segment keeps a local heap over borrowed sort keys (dictionary terms are compared in
//! the mapped file without materializing), and only the per-segment winners are materialized
//! into owned [`FieldDoc`]s and merged globally.
use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::document::DocValuesType;
use crate::error::{Error, Result};
use crate::index::doc_values::{
    ColumnKeys, DvKey, Missing, SortScanner, SortValue, sortable_f64_bits, sortable_i64,
};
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
        Sort::Fields(fields) => fields
            .iter()
            .zip(a.iter())
            .zip(b.iter())
            .map(|((f, a), b)| match (a, b) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => {
                    if f.missing == MissingValue::First {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
                (Some(_), None) => {
                    if f.missing == MissingValue::First {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
                (Some(a), Some(b)) => {
                    if f.order == SortOrder::Asc {
                        a.compare(b)
                    } else {
                        b.compare(a)
                    }
                }
            })
            .find(|o| !o.is_eq())
            .unwrap_or(Ordering::Equal),
    };
    order.then(a_doc.cmp(&b_doc))
}

/// One candidate inside a segment's local heap; `keys` borrow the segment's column data.
struct SegHit<'a> {
    doc: u32,
    score: f32,
    keys: Vec<Option<DvKey<'a>>>,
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
            &self.keys,
            self.score,
            self.doc,
            &other.keys,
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
        if !after.score.is_finite() {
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

fn boundary_bytes(v: &SortValue) -> &[u8] {
    match v {
        SortValue::Keyword(s) => s.as_bytes(),
        SortValue::Binary(b) => b,
        _ => &[],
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

/// A single-field sort hit: the order-preserving key, the global doc ID and the score.
/// Ordered by (key, doc) ascending, so a `BinaryHeap`'s peak is the worst hit.
struct KeyHit {
    key: u128,
    doc: u32,
    score: f32,
}
impl Ord for KeyHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key).then(self.doc.cmp(&other.doc))
    }
}
impl PartialEq for KeyHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for KeyHit {}
impl PartialOrd for KeyHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// The single-field fast path: decode one integer key per visiting document and drop it
/// immediately when it cannot beat the heap's worst entry; only competitive hits build a
/// [`FieldDoc`].
fn collect_segment_u64(
    weight: &Weight,
    seg: &crate::index::segment::SegmentReader,
    base: u32,
    ctx: &WalkContext<'_>,
    scanner: &mut SortScanner<'_>,
) -> Result<Vec<FieldDoc>> {
    let Some(f) = ctx.fields.first() else {
        return Ok(Vec::new());
    };
    let invert = f.order == SortOrder::Desc;
    let missing = if f.missing == MissingValue::First {
        Missing::First
    } else {
        Missing::Last
    };
    let want_max = f.selector == Selector::Max;
    let after_key: Result<Option<u128>> = match ctx
        .after
        .and_then(|a| a.sort_values.first())
        .and_then(Option::as_ref)
    {
        Some(v) => {
            let raw = match v {
                SortValue::I64(x) => sortable_i64(*x),
                SortValue::F64(f64v) => sortable_f64_bits(f64v.to_bits()),
                SortValue::Keyword(_) | SortValue::Binary(_) => {
                    let bytes = boundary_bytes(v);
                    let Some(ord) = scanner.ord_of(bytes) else {
                        return Err(invalid("boundary value not in the dictionary"));
                    };
                    u64::from(ord)
                }
            };
            let low = if invert { !raw } else { raw };
            let real_group: u128 = if missing == Missing::First {
                1 << 64
            } else {
                0
            };
            Ok(Some(real_group | u128::from(low)))
        }
        // absent value: the boundary itself is a missing key (or score sort, where the
        // key is unused)
        None => Ok(if ctx.after.is_some() {
            Some(if missing == Missing::First {
                0
            } else {
                1 << 64
            })
        } else {
            None
        }),
    };
    let after_key = after_key?;
    let after_doc = ctx.after.map_or(0, |a| a.doc);
    let Some(mut scorer) = scorer(weight, seg)? else {
        return Ok(Vec::new());
    };
    let mut heap: BinaryHeap<KeyHit> = BinaryHeap::new();
    loop {
        let doc = scorer.next_doc();
        if doc == NO_MORE_DOCS {
            break;
        }
        if !is_live(seg.live_docs(), doc) {
            continue;
        }
        let Ok(local) = u32::try_from(doc) else {
            return Err(invalid("negative doc ID"));
        };
        let key = scanner.walk_key(local, want_max, missing, invert);
        if let Some(bound) = after_key {
            let hit_doc = base.saturating_add(local);
            if (key, hit_doc) <= (bound, after_doc) {
                continue;
            }
        }
        if heap.len() == ctx.size {
            let Some(worst) = heap.peek() else {
                continue;
            };
            // better means smaller (key, doc): skip anything at or after the worst entry
            if (key, base.saturating_add(local)) >= (worst.key, worst.doc) {
                continue;
            }
            heap.pop();
        }
        heap.push(KeyHit {
            key,
            doc: base.saturating_add(local),
            score: scorer.score(),
        });
    }
    let mut out = Vec::with_capacity(heap.len());
    for winner in heap.into_sorted_vec() {
        let local = winner.doc.saturating_sub(base);
        out.push(FieldDoc {
            doc: winner.doc,
            score: winner.score,
            sort_values: vec![scanner.selector_value(local, want_max)],
        });
    }
    Ok(out)
}

/// One segment's local top-`size` as owned [`FieldDoc`]s; keys stay borrowed so dictionary
/// terms are compared in the mapped file without materializing them.
fn collect_segment(
    weight: &Weight,
    seg: &crate::index::segment::SegmentReader,
    base: u32,
    ctx: &WalkContext<'_>,
) -> Result<Vec<FieldDoc>> {
    let Some(mut scorer) = scorer(weight, seg)? else {
        return Ok(Vec::new());
    };
    let keys: Vec<Option<ColumnKeys<'_>>> = match ctx.sort {
        Sort::Score => Vec::new(),
        Sort::Fields(fields) => fields.iter().map(|f| seg.column_keys(&f.field)).collect(),
    };
    // Hot path for single-field sorts: one order-preserving integer key per document,
    // consumed sequentially from the column's delta stream; losers cost no allocation.
    let scanner = if ctx.fields.len() == 1 {
        keys.first()
            .and_then(Option::as_ref)
            .and_then(ColumnKeys::scanner)
    } else {
        None
    };
    if let Some(mut scanner) = scanner {
        return collect_segment_u64(weight, seg, base, ctx, &mut scanner);
    }
    let mut heap: BinaryHeap<SegHit<'_>> = BinaryHeap::new();
    loop {
        let doc = scorer.next_doc();
        if doc == NO_MORE_DOCS {
            break;
        }
        if !is_live(seg.live_docs(), doc) {
            continue;
        }
        let local = u32::try_from(doc).map_err(|_| invalid("negative doc ID"))?;
        let hit_keys: Vec<Option<DvKey<'_>>> = ctx
            .fields
            .iter()
            .zip(&keys)
            .map(|(f, k)| {
                k.as_ref()
                    .and_then(|k| k.selector_key(local, f.selector == Selector::Max))
            })
            .collect();
        let hit = SegHit {
            doc: base.saturating_add(local),
            score: scorer.score(),
            keys: hit_keys,
            sort: ctx.sort,
        };
        if !hit.score.is_finite() {
            return Err(invalid("nonfinite score"));
        }
        if ctx.after.is_some() {
            let c = compare_parts(
                &hit.keys,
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
        } else if heap.peek().is_some_and(|worst| hit < *worst) {
            heap.pop();
            heap.push(hit);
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
