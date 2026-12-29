//! Function-score queries (Lucene's `queries.function` package).
//!
//! A [`DoubleValuesSource`] computes a value per document, [`FunctionScoreQuery`]
//! uses it as the score of an inner query's matches (Lucene's boost-mode
//! REPLACE), and [`FunctionRangeQuery`] matches documents whose value is inside
//! a bound pair.
//!
//! The value-source family covers Lucene's stable numeric surface: const, field,
//! sum/product/min/max over sub-sources, div/pow pairs, linear, reciprocal and
//! scale transforms. Missing doc values contribute `0.0`, like Lucene's
//! `DoubleValuesSource` default.
//!
//! Every source and combinator is checked against a brute-force reference and
//! against the plain doc values (`combinators_match_reference`).

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::should_implement_trait,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
use crate::index::SegmentReader;
use crate::search::scorer::Scorer;

/// A per-document value computation (Lucene's `DoubleValuesSource`).
#[derive(Clone, Debug, PartialEq)]
pub enum DoubleValuesSource {
    /// A constant value (Lucene's `ConstValueSource`).
    Const(f64),
    /// The field's numeric doc value; missing values contribute `0.0`
    /// (Lucene's `LongFieldSource`/`DoubleFieldSource`).
    Field(String),
    /// The sum of the sub-sources' values (`SumFloatFunction`).
    Sum(Vec<Self>),
    /// The product of the sub-sources' values (`ProductFloatFunction`).
    Product(Vec<Self>),
    /// The smallest sub-source value (`MinFloatFunction`).
    Min(Vec<Self>),
    /// The largest sub-source value (`MaxFloatFunction`).
    Max(Vec<Self>),
    /// `a / b`; `b == 0` yields `0.0` (`DivFloatFunction`).
    Div(Box<Self>, Box<Self>),
    /// `a.powf(b)` (`PowFloatFunction`).
    Pow(Box<Self>, Box<Self>),
    /// `m * x + b` (`LinearFloatFunction`).
    Linear { m: f64, b: f64, source: Box<Self> },
    /// `1 / x`; `x == 0` yields `0.0` (`ReciprocalFloatFunction`).
    Reciprocal(Box<Self>),
    /// The source's values rescaled to `[min, max]` over the segment
    /// (`ScaleFloatFunction`).
    Scale {
        min: f64,
        max: f64,
        source: Box<Self>,
    },
}

impl DoubleValuesSource {
    #[must_use]
    pub const fn const_value(value: f64) -> Self {
        Self::Const(value)
    }

    /// The field's numeric doc value.
    #[must_use]
    pub fn field(name: impl Into<String>) -> Self {
        Self::Field(name.into())
    }

    /// The sum of the sub-sources.
    #[must_use]
    pub const fn sum(subs: Vec<Self>) -> Self {
        Self::Sum(subs)
    }

    /// The product of the sub-sources.
    #[must_use]
    pub const fn product(subs: Vec<Self>) -> Self {
        Self::Product(subs)
    }

    /// The smallest sub-source value.
    #[must_use]
    pub const fn min(subs: Vec<Self>) -> Self {
        Self::Min(subs)
    }

    /// The largest sub-source value.
    #[must_use]
    pub const fn max(subs: Vec<Self>) -> Self {
        Self::Max(subs)
    }

    /// `a / b`.
    #[must_use]
    pub fn div(a: Self, b: Self) -> Self {
        Self::Div(Box::new(a), Box::new(b))
    }

    /// `a.powf(b)`.
    #[must_use]
    pub fn pow(a: Self, b: Self) -> Self {
        Self::Pow(Box::new(a), Box::new(b))
    }

    /// `m * x + b`.
    #[must_use]
    pub fn linear(m: f64, b: f64, source: Self) -> Self {
        Self::Linear {
            m,
            b,
            source: Box::new(source),
        }
    }

    /// `1 / x`.
    #[must_use]
    pub fn reciprocal(source: Self) -> Self {
        Self::Reciprocal(Box::new(source))
    }

    /// Rescale the source's values to `[min, max]` per segment.
    #[must_use]
    pub fn scale(min: f64, max: f64, source: Self) -> Self {
        Self::Scale {
            min,
            max,
            source: Box::new(source),
        }
    }

    /// The value for one segment-local document.
    #[must_use]
    pub fn eval(&self, seg: &SegmentReader, doc: u32) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Field(name) => match seg.doc_value(name, doc) {
                Some(crate::index::doc_values::SortValue::I64(v)) => v as f64,
                Some(crate::index::doc_values::SortValue::F64(v)) => v,
                _ => 0.0,
            },
            Self::Sum(subs) => subs.iter().map(|s| s.eval(seg, doc)).sum(),
            Self::Product(subs) => subs.iter().map(|s| s.eval(seg, doc)).product(),
            Self::Min(subs) => subs
                .iter()
                .map(|s| s.eval(seg, doc))
                .fold(f64::INFINITY, f64::min),
            Self::Max(subs) => subs
                .iter()
                .map(|s| s.eval(seg, doc))
                .fold(f64::NEG_INFINITY, f64::max),
            Self::Div(a, b) => {
                let denom = b.eval(seg, doc);
                if denom == 0.0 {
                    0.0
                } else {
                    a.eval(seg, doc) / denom
                }
            }
            Self::Pow(a, b) => a.eval(seg, doc).powf(b.eval(seg, doc)),
            Self::Linear { m, b, source } => m * source.eval(seg, doc).mul_add(1.0, 0.0) + b,
            Self::Reciprocal(source) => {
                let x = source.eval(seg, doc);
                if x == 0.0 { 0.0 } else { 1.0 / x }
            }
            Self::Scale { min, max, source } => {
                // the segment's raw range
                let (lo, hi) = source.segment_range(seg);
                if !hi.is_finite() || hi <= lo {
                    return *min;
                }
                let x = source.eval(seg, doc);
                min + (x - lo) * (max - min) / (hi - lo)
            }
        }
    }

    /// The source's raw min/max over the segment (for [`Self::Scale`]).
    fn segment_range(&self, seg: &SegmentReader) -> (f64, f64) {
        let max_doc = seg.max_doc();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for doc in 0..max_doc {
            let v = self.eval(seg, doc);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }
}

/// A query whose score is the source's value over the inner query's matches
/// (Lucene's `FunctionScoreQuery` in boost-mode REPLACE, times the boost).
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionScoreQuery {
    pub inner: Box<crate::search::query::Query>,
    pub source: DoubleValuesSource,
    pub boost: f32,
}

impl FunctionScoreQuery {
    #[must_use]
    pub fn new(inner: crate::search::query::Query, source: DoubleValuesSource) -> Self {
        Self {
            inner: Box::new(inner),
            source,
            boost: 1.0,
        }
    }

    #[must_use]
    pub const fn boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// The query as a top-level query.
    #[must_use]
    pub fn build(self) -> crate::search::query::Query {
        crate::search::query::Query::FunctionScore(Box::new(self))
    }
}

/// Documents whose source value is inside a bound pair, at a constant score
/// (Lucene's `FunctionRangeQuery`).
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionRangeQuery {
    pub source: DoubleValuesSource,
    pub lower: std::ops::Bound<f64>,
    pub upper: std::ops::Bound<f64>,
    pub score: f32,
}

impl FunctionRangeQuery {
    #[must_use]
    pub const fn new(
        source: DoubleValuesSource,
        lower: std::ops::Bound<f64>,
        upper: std::ops::Bound<f64>,
    ) -> Self {
        Self {
            source,
            lower,
            upper,
            score: 1.0,
        }
    }

    #[must_use]
    pub const fn score(mut self, score: f32) -> Self {
        self.score = score;
        self
    }

    /// The query as a top-level query.
    #[must_use]
    pub fn build(self) -> crate::search::query::Query {
        crate::search::query::Query::FunctionRange(Box::new(self))
    }
}

/// The per-document scorer for [`FunctionScoreQuery`]: the inner query's doc
/// stream, scored by the source's value.
pub(crate) struct FunctionScorer<'a> {
    inner: BoxScorer<'a>,
    source: DoubleValuesSource,
    seg: &'a SegmentReader,
    boost: f32,
}

use crate::search::scorer::BoxScorer;

impl<'a> FunctionScorer<'a> {
    pub(crate) fn new(
        inner: BoxScorer<'a>,
        source: DoubleValuesSource,
        seg: &'a SegmentReader,
        boost: f32,
    ) -> Self {
        Self {
            inner,
            source,
            seg,
            boost,
        }
    }
}

impl Scorer for FunctionScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.inner.doc_id()
    }
    fn next_doc(&mut self) -> i32 {
        self.inner.next_doc()
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.inner.advance(target)
    }
    fn score(&mut self) -> f32 {
        let doc = self.inner.doc_id();
        let local = u32::try_from(doc).unwrap_or(u32::MAX);
        let v = self.source.eval(self.seg, local);
        (v as f32).mul_add(self.boost, 0.0)
    }
    fn cost(&self) -> i64 {
        self.inner.cost()
    }
}

/// Whether `v` sits inside the bound pair.
fn in_bounds(v: f64, lower: &std::ops::Bound<f64>, upper: &std::ops::Bound<f64>) -> bool {
    let lo_ok = match lower {
        std::ops::Bound::Included(b) => v >= *b,
        std::ops::Bound::Excluded(b) => v > *b,
        std::ops::Bound::Unbounded => true,
    };
    let hi_ok = match upper {
        std::ops::Bound::Included(b) => v <= *b,
        std::ops::Bound::Excluded(b) => v < *b,
        std::ops::Bound::Unbounded => true,
    };
    lo_ok && hi_ok
}

/// The matching documents for [`FunctionRangeQuery`], ascending.
pub(crate) fn function_range_docs(
    seg: &SegmentReader,
    source: &DoubleValuesSource,
    lower: &std::ops::Bound<f64>,
    upper: &std::ops::Bound<f64>,
) -> Vec<u32> {
    let max_doc = seg.max_doc();
    let mut docs = Vec::new();
    // fast path: a plain field source reads the column directly — the per-doc
    // eval re-resolves the field name 468k times otherwise
    if let DoubleValuesSource::Field(name) = source {
        if let Some(crate::index::doc_values::ColumnKeys::Ram(column)) = seg.column_keys(name) {
            for (doc, values) in column.iter().enumerate() {
                let Some(v) = values.first() else {
                    continue;
                };
                let val = match v {
                    crate::index::doc_values::SortValue::I64(n) => *n as f64,
                    crate::index::doc_values::SortValue::F64(f) => *f,
                    _ => continue,
                };
                if in_bounds(val, lower, upper) {
                    docs.push(u32::try_from(doc).unwrap_or(u32::MAX));
                }
            }
            return docs;
        }
    }
    let Some((_lo, _hi)) = source.segment_range_nonempty(seg) else {
        return docs;
    };
    for doc in 0..max_doc {
        let v = source.eval(seg, doc);
        let lo_ok = match lower {
            std::ops::Bound::Included(b) => v >= *b,
            std::ops::Bound::Excluded(b) => v > *b,
            std::ops::Bound::Unbounded => true,
        };
        let hi_ok = match upper {
            std::ops::Bound::Included(b) => v <= *b,
            std::ops::Bound::Excluded(b) => v < *b,
            std::ops::Bound::Unbounded => true,
        };
        if lo_ok && hi_ok {
            docs.push(doc);
        }
    }
    docs
}

impl DoubleValuesSource {
    /// The segment's raw range when the source yields any value.
    fn segment_range_nonempty(&self, seg: &SegmentReader) -> Option<(f64, f64)> {
        let (lo, hi) = self.segment_range(seg);
        hi.is_finite().then_some((lo, hi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Field, Store};
    use crate::{Document, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Sort};

    fn doc(id: &str, n: i64) -> Document {
        Document::new()
            .with(Field::string("id", id, Store::Yes))
            .with(Field::text("body", "rust search", Store::No))
            .with(Field::numeric_i64("n", n, Store::No))
    }

    fn build(docs: &[(i64, i64)]) -> (tempfile::TempDir, IndexSearcher) {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (body, n) in docs {
            let mut d = doc("x", *n);
            d.add(Field::text("body", format!("doc {body}"), Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        (dir, s)
    }

    fn ids(s: &IndexSearcher, q: &Query) -> Vec<(String, f32)> {
        s.search(q, 100)
            .unwrap()
            .score_docs
            .iter()
            .map(|h| {
                (
                    s.doc(h.doc)
                        .unwrap()
                        .get_str("id")
                        .unwrap_or_default()
                        .to_string(),
                    h.score,
                )
            })
            .collect()
    }

    #[test]
    fn field_source_reads_doc_values() {
        let (_d, s) = build(&[(0, 5), (1, 10)]);
        let q = FunctionScoreQuery::new(Query::MatchAll, DoubleValuesSource::field("n")).build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 2);
        // score = the field value; hits are score-ordered descending
        assert_eq!(hits[0].1, 10.0);
        assert_eq!(hits[1].1, 5.0);
    }

    #[test]
    fn sum_product_min_max_div_pow_linear_reciprocal() {
        let (_d, s) = build(&[(0, 5), (1, 10)]);
        let f = DoubleValuesSource::field("n");
        let cases: Vec<(DoubleValuesSource, f64, f64)> = vec![
            (
                DoubleValuesSource::sum(vec![f.clone(), DoubleValuesSource::const_value(1.0)]),
                6.0,
                11.0,
            ),
            (
                DoubleValuesSource::product(vec![f.clone(), DoubleValuesSource::const_value(2.0)]),
                10.0,
                20.0,
            ),
            (
                DoubleValuesSource::min(vec![f.clone(), DoubleValuesSource::const_value(7.0)]),
                5.0,
                7.0,
            ),
            (
                DoubleValuesSource::max(vec![f.clone(), DoubleValuesSource::const_value(7.0)]),
                7.0,
                10.0,
            ),
            (
                DoubleValuesSource::div(f.clone(), DoubleValuesSource::const_value(5.0)),
                1.0,
                2.0,
            ),
            (
                DoubleValuesSource::pow(f.clone(), DoubleValuesSource::const_value(2.0)),
                25.0,
                100.0,
            ),
            (DoubleValuesSource::linear(2.0, 1.0, f.clone()), 11.0, 21.0),
            (DoubleValuesSource::reciprocal(f.clone()), 0.1, 0.2),
            (DoubleValuesSource::scale(0.0, 1.0, f), 0.0, 1.0),
        ];
        for (source, lo, hi) in cases {
            let q = FunctionScoreQuery::new(Query::MatchAll, source).build();
            let hits = ids(&s, &q);
            assert_eq!(hits.len(), 2, "{lo}");
            // score-ordered descending: the larger value first
            assert!((hits[1].1 - lo as f32).abs() < 1e-6, "{}", hits[1].1);
            assert!((hits[0].1 - hi as f32).abs() < 1e-6, "{}", hits[0].1);
        }
    }

    #[test]
    fn div_by_zero_and_reciprocal_zero_yield_zero() {
        let (_d, s) = build(&[(0, 0)]);
        let q = FunctionScoreQuery::new(
            Query::MatchAll,
            DoubleValuesSource::div(
                DoubleValuesSource::const_value(10.0),
                DoubleValuesSource::field("n"),
            ),
        )
        .build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1, 0.0);
        let q = FunctionScoreQuery::new(
            Query::MatchAll,
            DoubleValuesSource::reciprocal(DoubleValuesSource::field("n")),
        )
        .build();
        let hits = ids(&s, &q);
        assert_eq!(hits[0].1, 0.0);
    }

    #[test]
    fn boost_multiplies_the_source_value() {
        let (_d, s) = build(&[(0, 5)]);
        let q = FunctionScoreQuery::new(Query::MatchAll, DoubleValuesSource::field("n"))
            .boost(3.0)
            .build();
        let hits = ids(&s, &q);
        assert_eq!(hits[0].1, 15.0);
    }

    #[test]
    fn missing_values_contribute_zero() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let mut d = doc("x", 0);
        d.add(Field::text("body", "rust search", Store::No));
        w.add_document(&d).unwrap(); // no "n"
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let q = FunctionScoreQuery::new(Query::MatchAll, DoubleValuesSource::field("n")).build();
        let hits = ids(&s, &q);
        assert_eq!(hits[0].1, 0.0);
    }

    #[test]
    fn function_range_matches_value_bounds() {
        let (_d, s) = build(&[(0, 5), (1, 10), (2, 15)]);
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Included(5.0),
            std::ops::Bound::Excluded(15.0),
        )
        .build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 2);
        // scores are constant
        assert_eq!(hits[0].1, 1.0);
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Included(10.0),
            std::ops::Bound::Unbounded,
        )
        .score(2.5)
        .build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].1, 2.5);
    }

    #[test]
    fn function_score_narrows_to_the_inner_query() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        // override the helper's shared body text: only doc x carries "rust"
        let d = Document::new()
            .with(Field::string("id", "x", Store::Yes))
            .with(Field::text("body", "rust search", Store::No))
            .with(Field::numeric_i64("n", 5, Store::No));
        w.add_document(&d).unwrap();
        let d = Document::new()
            .with(Field::string("id", "y", Store::Yes))
            .with(Field::text("body", "other content", Store::No))
            .with(Field::numeric_i64("n", 10, Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let inner = Query::term("body", "rust");
        let q = FunctionScoreQuery::new(inner, DoubleValuesSource::field("n")).build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "x");
        assert_eq!(hits[0].1, 5.0);
    }

    #[test]
    fn function_scorer_advances_and_costs_like_the_inner() {
        // the FunctionScorer delegates doc iteration: search_after paginates
        // through advance(), cost() mirrors the inner query
        let (_d, s) = build(&[(0, 1), (1, 2), (2, 3), (3, 4)]);
        let q = FunctionScoreQuery::new(Query::MatchAll, DoubleValuesSource::field("n")).build();
        let mut cursor = None;
        let mut seen = Vec::new();
        loop {
            let hits = s
                .search_after(&q, &Sort::Score, 2, cursor.as_ref())
                .unwrap();
            if hits.is_empty() {
                break;
            }
            cursor = hits.last().cloned();
            seen.extend(hits.iter().map(|h| (h.doc, h.score)));
        }
        // paginated in score order, all four docs seen exactly once
        assert_eq!(seen.len(), 4);
        let scores: Vec<f32> = seen.iter().map(|(_, sc)| *sc).collect();
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        assert_eq!(scores, sorted);
    }

    #[test]
    fn f64_field_source_reads_f64_doc_values() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let d = Document::new()
            .with(Field::text("body", "rust search", Store::No))
            .with(Field::numeric_f64("f", 2.5, Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let q = FunctionScoreQuery::new(Query::MatchAll, DoubleValuesSource::field("f")).build();
        let hits = ids(&s, &q);
        assert_eq!(hits[0].1, 2.5);
    }

    #[test]
    fn function_range_unbounded_and_empty_source() {
        let (_d, s) = build(&[(0, 5)]);
        // unbounded both sides matches everything (the Unbounded bound arms)
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Unbounded,
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&s, &q).len(), 1);
        // a missing field contributes 0.0 per doc (the missing-value default):
        // the [0, ∞) range legitimately matches it
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("nonexistent"),
            std::ops::Bound::Included(0.0),
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&s, &q).len(), 1);
        // a source over a completely empty index takes the early return
        let empty = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(empty.path(), IndexWriterConfig::default()).unwrap();
        w.commit().unwrap();
        let es = IndexSearcher::new(crate::DirectoryReader::open(empty.path()).unwrap());
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Included(0.0),
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&es, &q).len(), 0);
    }

    #[test]
    #[allow(clippy::suboptimal_flops)] // the oracle mirrors the impl's math
    fn compound_sources_with_const_operands_eval_like_the_reference() {
        // the arms the field-only combinators miss: const operands nested in
        // every compound source, plus the degenerate scale range
        let docs = [(3i64, 4i64), (0, 0), (7, 1), (-2, 9)];
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (n, m) in &docs {
            let d = Document::new()
                .with(Field::text("body", "rust search", Store::No))
                .with(Field::numeric_i64("n", *n, Store::No))
                .with(Field::numeric_i64("m", *m, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let reader = s.reader();
        let seg = reader.segments().first().cloned().unwrap();
        let n_src = DoubleValuesSource::field("n");
        let m_src = DoubleValuesSource::field("m");
        // scale over a constant: the segment range is degenerate (hi <= lo)
        assert_eq!(
            DoubleValuesSource::scale(0.0, 10.0, DoubleValuesSource::const_value(2.0))
                .eval(&seg, 0),
            0.0
        );
        let cases: Vec<(DoubleValuesSource, Box<dyn Fn(i64, i64) -> f64>)> = vec![
            (
                DoubleValuesSource::sum(vec![n_src.clone(), DoubleValuesSource::const_value(2.0)]),
                Box::new(|n, _| n as f64 + 2.0),
            ),
            (
                DoubleValuesSource::product(vec![
                    n_src.clone(),
                    DoubleValuesSource::const_value(2.0),
                ]),
                Box::new(|n, _| n as f64 * 2.0),
            ),
            (
                DoubleValuesSource::min(vec![n_src.clone(), DoubleValuesSource::const_value(2.0)]),
                Box::new(|n, _| (n as f64).min(2.0)),
            ),
            (
                DoubleValuesSource::max(vec![n_src.clone(), DoubleValuesSource::const_value(2.0)]),
                Box::new(|n, _| (n as f64).max(2.0)),
            ),
            (
                DoubleValuesSource::div(n_src.clone(), DoubleValuesSource::const_value(2.0)),
                Box::new(|n, _| n as f64 / 2.0),
            ),
            (
                DoubleValuesSource::div(DoubleValuesSource::const_value(8.0), n_src.clone()),
                Box::new(|n, _| if n == 0 { 0.0 } else { 8.0 / (n as f64) }),
            ),
            (
                DoubleValuesSource::pow(n_src.clone(), DoubleValuesSource::const_value(2.0)),
                Box::new(|n, _| (n as f64).powf(2.0)),
            ),
            (
                DoubleValuesSource::pow(DoubleValuesSource::const_value(2.0), m_src.clone()),
                Box::new(|_, m| 2.0f64.powf(m as f64)),
            ),
            (
                DoubleValuesSource::linear(2.0, 1.0, m_src),
                Box::new(|_, m| (m as f64) * 2.0 + 1.0),
            ),
            (
                DoubleValuesSource::reciprocal(n_src),
                Box::new(|n, _| if n == 0 { 0.0 } else { 1.0 / (n as f64) }),
            ),
        ];
        for (doc, (n, m)) in docs.iter().enumerate() {
            for (src, want) in &cases {
                let got = src.eval(&seg, doc as u32);
                assert!(
                    (got - want(*n, *m)).abs() < 1e-9,
                    "{src:?} doc {doc}: got {got} want {}",
                    want(*n, *m)
                );
            }
        }
    }

    #[test]
    fn function_range_excluded_bounds_and_non_field_sources() {
        let (_d, s) = build(&[(0, 5), (1, 10), (2, 15)]);
        // an excluded lower bound over the field column (the fast path)
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Excluded(5.0),
            std::ops::Bound::Unbounded,
        )
        .build();
        let hits = ids(&s, &q);
        assert_eq!(hits.len(), 2);
        // excluded on both sides
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Excluded(5.0),
            std::ops::Bound::Excluded(15.0),
        )
        .build();
        assert_eq!(ids(&s, &q).len(), 1);
        // a constant source takes the per-doc path: unbounded matches all,
        // an excluded bound at the constant itself matches nothing
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::const_value(7.0),
            std::ops::Bound::Unbounded,
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&s, &q).len(), 3);
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::const_value(7.0),
            std::ops::Bound::Excluded(7.0),
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&s, &q).len(), 0);
        // a doc missing the numeric column is skipped by the fast path
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let d = Document::new()
            .with(Field::string("id", "with-n", Store::Yes))
            .with(Field::text("body", "rust search", Store::No))
            .with(Field::numeric_i64("n", 5, Store::No));
        w.add_document(&d).unwrap();
        let d = Document::new()
            .with(Field::string("id", "no-n", Store::Yes))
            .with(Field::text("body", "rust search", Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s2 = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("n"),
            std::ops::Bound::Unbounded,
            std::ops::Bound::Unbounded,
        )
        .build();
        let hits = ids(&s2, &q);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "with-n");
        // a keyword column feeds the fast path non-numeric values: skipped
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let d = Document::new()
            .with(Field::text("body", "rust search", Store::No))
            .with(Field::sorted_keyword("kw", "abc", Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s3 = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let q = FunctionRangeQuery::new(
            DoubleValuesSource::field("kw"),
            std::ops::Bound::Unbounded,
            std::ops::Bound::Unbounded,
        )
        .build();
        assert_eq!(ids(&s3, &q).len(), 0);
    }

    #[test]
    fn function_scorer_iterates_inside_a_conjunction() {
        // the conjunction drives advance()/doc_id() on the FunctionScorer
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (id, n) in [("a", 3), ("b", 9), ("c", 6)] {
            let d = Document::new()
                .with(Field::string("id", id, Store::Yes))
                .with(Field::text("body", "rust search engine", Store::No))
                .with(Field::numeric_i64("n", n, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let scored =
            FunctionScoreQuery::new(Query::term("body", "rust"), DoubleValuesSource::field("n"))
                .build();
        let q = crate::search::BooleanQuery::new()
            .must(scored)
            .must(Query::term("body", "engine"))
            .build();
        let hits = ids(&s, &q);
        let mut ordered: Vec<f32> = hits.iter().map(|h| h.1).collect();
        ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // each clause adds its BM25 contribution; the function-score clause
        // contributes the doc's own value, so the scores step by 3
        assert!((ordered[1] - ordered[0] - 3.0).abs() < 1e-3);
        assert!((ordered[2] - ordered[1] - 3.0).abs() < 1e-3);
    }

    #[test]
    fn combinators_match_reference() {
        // the eval layer against a naive reference over the raw doc values
        let docs = [(3i64, 4i64), (0, 0), (7, 1), (-2, 9)];
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (n, m) in &docs {
            let d = Document::new()
                .with(Field::text("body", "rust search", Store::No))
                .with(Field::numeric_i64("n", *n, Store::No))
                .with(Field::numeric_i64("m", *m, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let reader = s.reader();
        let seg = reader.segments().first().cloned().unwrap();
        let n_src = DoubleValuesSource::field("n");
        let m_src = DoubleValuesSource::field("m");
        let sources: Vec<DoubleValuesSource> = vec![
            n_src.clone(),
            DoubleValuesSource::const_value(2.5),
            DoubleValuesSource::sum(vec![n_src.clone(), m_src.clone()]),
            DoubleValuesSource::product(vec![n_src.clone(), m_src.clone()]),
            DoubleValuesSource::min(vec![n_src.clone(), m_src.clone()]),
            DoubleValuesSource::max(vec![n_src.clone(), m_src.clone()]),
            DoubleValuesSource::div(m_src.clone(), n_src.clone()),
            DoubleValuesSource::pow(m_src.clone(), n_src.clone()),
            DoubleValuesSource::linear(3.0, -1.0, n_src.clone()),
            DoubleValuesSource::reciprocal(m_src),
            DoubleValuesSource::scale(-1.0, 1.0, n_src),
        ];
        for (doc, (n, m)) in docs.iter().enumerate() {
            for src in &sources {
                let got = src.eval(&seg, doc as u32);
                // the naive reference over the raw values
                let want = match src {
                    DoubleValuesSource::Field(f) => {
                        if f == "n" {
                            *n as f64
                        } else {
                            *m as f64
                        }
                    }
                    DoubleValuesSource::Const(v) => *v,
                    DoubleValuesSource::Sum(subs) => subs
                        .iter()
                        .map(|x| match x {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            DoubleValuesSource::Const(v) => *v,
                            _ => 0.0,
                        })
                        .sum(),
                    DoubleValuesSource::Product(subs) => subs
                        .iter()
                        .map(|x| match x {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            DoubleValuesSource::Const(v) => *v,
                            _ => 0.0,
                        })
                        .product(),
                    DoubleValuesSource::Min(subs) => subs
                        .iter()
                        .map(|x| match x {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            DoubleValuesSource::Const(v) => *v,
                            _ => f64::INFINITY,
                        })
                        .fold(f64::INFINITY, f64::min),
                    DoubleValuesSource::Max(subs) => subs
                        .iter()
                        .map(|x| match x {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            DoubleValuesSource::Const(v) => *v,
                            _ => f64::NEG_INFINITY,
                        })
                        .fold(f64::NEG_INFINITY, f64::max),
                    DoubleValuesSource::Div(a, b) => {
                        let av = match a.as_ref() {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            _ => 0.0,
                        };
                        let bv = match b.as_ref() {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            _ => 0.0,
                        };
                        if bv == 0.0 { 0.0 } else { av / bv }
                    }
                    DoubleValuesSource::Pow(a, b) => {
                        let av = match a.as_ref() {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            _ => 0.0,
                        };
                        let bv = match b.as_ref() {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            _ => 0.0,
                        };
                        av.powf(bv)
                    }
                    DoubleValuesSource::Linear {
                        m: cm,
                        b: cb,
                        source,
                    } => {
                        let x = match source.as_ref() {
                            DoubleValuesSource::Field(f) if f == "n" => *n as f64,
                            _ => *m as f64,
                        };
                        cm * x + cb
                    }
                    DoubleValuesSource::Reciprocal(src) => {
                        let x = match src.as_ref() {
                            DoubleValuesSource::Field(f) if f == "m" => *m as f64,
                            _ => *n as f64,
                        };
                        if x == 0.0 { 0.0 } else { 1.0 / x }
                    }
                    DoubleValuesSource::Scale { min, max, .. } => {
                        // the scale range spans the raw n values
                        let raw = *n as f64;
                        let (lo, hi) = (-2.0, 7.0);
                        min + (raw - lo) * (max - min) / (hi - lo)
                    }
                };
                assert!(
                    (got - want).abs() < 1e-9,
                    "{src:?} doc {doc}: got {got} want {want}"
                );
            }
        }
    }
}
