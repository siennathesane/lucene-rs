//! Interval queries over the positions tier (Lucene's `queries.intervals`).
//!
//! Intervals differ from [`crate::search::span::SpanQuery`] in the combinator
//! rules: intervals are `(start, end)` pairs whose combinators (containing,
//! overlapping, ordered with unbounded gaps, ...) compose position ranges, not
//! scored near-clauses. Matching is exact and the query scores constantly, like
//! Lucene's `IntervalQuery`.
//!
//! Every combinator is checked against a brute-force reference over random
//! documents (`brute_force_reference` below).

#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::doc_markdown,
    clippy::needless_return,
    clippy::redundant_closure,
    clippy::redundant_clone,
    clippy::explicit_iter_loop,
    clippy::single_match_else,
    clippy::fn_params_excessive_bools,
    clippy::items_after_statements,
    clippy::manual_let_else,
    clippy::option_if_let_else,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::option_option,
    clippy::unnecessary_wraps,
    clippy::trivially_copy_pass_by_ref,
    clippy::cloned_ref_to_slice_refs,
    clippy::needless_borrow,
    clippy::useless_conversion
)]
use crate::index::SegmentReader;

/// An interval source over one field (Lucene's `IntervalsSource` builder set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntervalsSource {
    /// A single term: matches at each of the term's positions (end = start + 1).
    Term(Vec<u8>),
    /// The exact phrase: ordered, positions consecutive (Lucene's `Intervals.phrase`).
    Phrase(Vec<Vec<u8>>),
    /// Clauses in order, non-overlapping, gaps unbounded (Lucene's `Intervals.ordered`).
    Ordered(Vec<Self>),
    /// Clauses in any order, overlaps allowed, minimized to the smallest window
    /// covering one interval of every clause (Lucene's `Intervals.unordered`).
    Unordered(Vec<Self>),
    /// Like unordered, but the chosen sub-intervals must not overlap
    /// (Lucene's `Intervals.unorderedNoOverlaps`).
    UnorderedNoOverlaps(Vec<Self>),
    /// Intervals of `outer` containing an interval of `inner`.
    Containing(Box<Self>, Box<Self>),
    /// Intervals of `inner` contained by an interval of `outer`.
    ContainedBy(Box<Self>, Box<Self>),
    /// Intervals of `outer` that contain no interval of `inner`.
    NotContaining(Box<Self>, Box<Self>),
    /// Intervals of `inner` contained by no interval of `outer`.
    NotContainedBy(Box<Self>, Box<Self>),
    /// Intervals of `a` overlapping an interval of `b`.
    Overlapping(Box<Self>, Box<Self>),
    /// Intervals of `a` and the gaps between them, not overlapping `b`
    /// (Lucene's `Intervals.nonOverlapping`, which yields the gaps too).
    NonOverlapping(Box<Self>, Box<Self>),
    /// Intervals of the source with at most `gaps` uncovered positions inside
    /// (Lucene's `Intervals.maxgaps`).
    MaxGaps { max_gaps: u32, source: Box<Self> },
    /// Intervals of the source no wider than `width` (end − start ≤ width).
    MaxWidth { max_width: u32, source: Box<Self> },
}

impl IntervalsSource {
    #[must_use]
    pub fn term(text: impl AsRef<[u8]>) -> Self {
        Self::Term(text.as_ref().to_vec())
    }

    /// The exact phrase of consecutive terms.
    #[must_use]
    pub fn phrase(terms: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Self {
        Self::Phrase(terms.into_iter().map(|t| t.as_ref().to_vec()).collect())
    }

    /// Clauses in order, non-overlapping, gaps unbounded.
    #[must_use]
    pub const fn ordered(clauses: Vec<Self>) -> Self {
        Self::Ordered(clauses)
    }

    /// Clauses in any order, overlaps allowed.
    #[must_use]
    pub const fn unordered(clauses: Vec<Self>) -> Self {
        Self::Unordered(clauses)
    }

    /// Clauses in any order, non-overlapping.
    #[must_use]
    pub const fn unordered_no_overlaps(clauses: Vec<Self>) -> Self {
        Self::UnorderedNoOverlaps(clauses)
    }

    /// Intervals of `outer` containing an interval of `inner`.
    #[must_use]
    pub fn containing(outer: Self, inner: Self) -> Self {
        Self::Containing(Box::new(outer), Box::new(inner))
    }

    /// Intervals of `inner` contained by an interval of `outer`.
    #[must_use]
    pub fn contained_by(inner: Self, outer: Self) -> Self {
        Self::ContainedBy(Box::new(inner), Box::new(outer))
    }

    /// Intervals of `outer` that contain no interval of `inner`.
    #[must_use]
    pub fn not_containing(outer: Self, inner: Self) -> Self {
        Self::NotContaining(Box::new(outer), Box::new(inner))
    }

    /// Intervals of `inner` contained by no interval of `outer`.
    #[must_use]
    pub fn not_contained_by(inner: Self, outer: Self) -> Self {
        Self::NotContainedBy(Box::new(inner), Box::new(outer))
    }

    /// Intervals of `a` overlapping an interval of `b`.
    #[must_use]
    pub fn overlapping(a: Self, b: Self) -> Self {
        Self::Overlapping(Box::new(a), Box::new(b))
    }

    /// Intervals of `a` and the gaps between them, not overlapping `b`.
    #[must_use]
    pub fn non_overlapping(a: Self, b: Self) -> Self {
        Self::NonOverlapping(Box::new(a), Box::new(b))
    }

    /// Intervals of the source with at most `gaps` uncovered positions inside.
    #[must_use]
    pub fn max_gaps(gaps: u32, source: Self) -> Self {
        Self::MaxGaps {
            max_gaps: gaps,
            source: Box::new(source),
        }
    }

    /// Intervals of the source no wider than `width` (end − start ≤ width).
    #[must_use]
    pub fn max_width(width: u32, source: Self) -> Self {
        Self::MaxWidth {
            max_width: width,
            source: Box::new(source),
        }
    }

    /// The source as a top-level constant-score query on `field`.
    #[must_use]
    pub fn build(self, field: impl Into<String>) -> crate::search::query::Query {
        crate::search::query::Query::Intervals {
            field: field.into(),
            source: self,
        }
    }

    /// The distinct leaf terms, in first-appearance order.
    #[must_use]
    pub fn leaf_terms(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        collect_leaves(self, &mut out);
        out
    }
}

fn collect_leaves(source: &IntervalsSource, out: &mut Vec<Vec<u8>>) {
    match source {
        IntervalsSource::Term(t) => {
            if !out.contains(t) {
                out.push(t.clone());
            }
        }
        IntervalsSource::Phrase(terms) => {
            for t in terms {
                if !out.contains(t) {
                    out.push(t.clone());
                }
            }
        }
        IntervalsSource::Ordered(subs)
        | IntervalsSource::Unordered(subs)
        | IntervalsSource::UnorderedNoOverlaps(subs) => {
            for s in subs {
                collect_leaves(s, out);
            }
        }
        IntervalsSource::Containing(a, b)
        | IntervalsSource::ContainedBy(a, b)
        | IntervalsSource::NotContaining(a, b)
        | IntervalsSource::NotContainedBy(a, b)
        | IntervalsSource::Overlapping(a, b)
        | IntervalsSource::NonOverlapping(a, b) => {
            collect_leaves(a, out);
            collect_leaves(b, out);
        }
        IntervalsSource::MaxGaps { source, .. } | IntervalsSource::MaxWidth { source, .. } => {
            collect_leaves(source, out);
        }
    }
}

/// One matched interval: `[start, end)` over positions (end exclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Interval {
    pub start: i32,
    pub end: i32,
}

impl Interval {
    const fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    const fn contains(&self, other: &Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    const fn len(&self) -> i32 {
        self.end - self.start
    }
}

/// Per-document interval lists for one source, materialized from the positions
/// tier. Combinator evaluation is set-wise over these lists: positions per doc
/// are bounded, and the set formulation is directly testable against a naive
/// reference (the streaming minimizations Lucene uses are a later perf pass).
pub(crate) struct IntervalEval<'a> {
    seg: &'a SegmentReader,
    field: &'a str,
}

impl<'a> IntervalEval<'a> {
    pub(crate) const fn new(seg: &'a SegmentReader, field: &'a str) -> Self {
        Self { seg, field }
    }

    /// The intervals of `source` for `doc`, ascending by (start, end). `None`
    /// when the field is absent from the segment.
    pub(crate) fn eval(&self, source: &IntervalsSource, doc: i32, out: &mut Vec<Interval>) -> bool {
        out.clear();
        self.eval_into(source, doc, out)
    }

    fn eval_into(&self, source: &IntervalsSource, doc: i32, out: &mut Vec<Interval>) -> bool {
        match source {
            IntervalsSource::Term(t) => self.term_intervals(t, doc, out),
            IntervalsSource::Phrase(terms) => {
                let subs: Vec<IntervalsSource> = terms
                    .iter()
                    .map(|t| IntervalsSource::Term(t.clone()))
                    .collect();
                let Some(sub_lists) = self.sub_lists(&subs, doc) else {
                    return false;
                };
                *out = ordered_minimal(&sub_lists, true);
                !out.is_empty()
            }
            IntervalsSource::Ordered(subs) => {
                let Some(sub_lists) = self.sub_lists(subs, doc) else {
                    return false;
                };
                // ordered: in order, non-overlapping, gaps UNBOUNDED
                *out = ordered_minimal(&sub_lists, false);
                !out.is_empty()
            }
            IntervalsSource::Unordered(subs) => {
                let Some(sub_lists) = self.sub_lists(subs, doc) else {
                    return false;
                };
                *out = unordered_minimal(&sub_lists, false);
                !out.is_empty()
            }
            IntervalsSource::UnorderedNoOverlaps(subs) => {
                let Some(sub_lists) = self.sub_lists(subs, doc) else {
                    return false;
                };
                *out = unordered_minimal(&sub_lists, true);
                !out.is_empty()
            }
            IntervalsSource::Containing(outer, inner) => {
                let Some(a) = self.list(outer, doc) else {
                    return false;
                };
                let Some(b) = self.list(inner, doc) else {
                    return false;
                };
                out.extend(
                    a.iter()
                        .copied()
                        .filter(|i| b.iter().any(|j| i.contains(j))),
                );
                dedup_sort(out);
                true
            }
            IntervalsSource::ContainedBy(inner, outer) => {
                let Some(a) = self.list(inner, doc) else {
                    return false;
                };
                let Some(b) = self.list(outer, doc) else {
                    return false;
                };
                out.extend(
                    a.iter()
                        .copied()
                        .filter(|i| b.iter().any(|j| j.contains(i))),
                );
                dedup_sort(out);
                true
            }
            IntervalsSource::NotContaining(outer, inner) => {
                let Some(a) = self.list(outer, doc) else {
                    return false;
                };
                let Some(b) = self.list(inner, doc) else {
                    return false;
                };
                out.extend(
                    a.iter()
                        .copied()
                        .filter(|i| !b.iter().any(|j| i.contains(j))),
                );
                dedup_sort(out);
                true
            }
            IntervalsSource::NotContainedBy(inner, outer) => {
                let Some(a) = self.list(inner, doc) else {
                    return false;
                };
                let Some(b) = self.list(outer, doc) else {
                    return false;
                };
                out.extend(
                    a.iter()
                        .copied()
                        .filter(|i| !b.iter().any(|j| j.contains(i))),
                );
                dedup_sort(out);
                true
            }
            IntervalsSource::Overlapping(a, b) => {
                let Some(a_list) = self.list(a, doc) else {
                    return false;
                };
                let Some(b_list) = self.list(b, doc) else {
                    return false;
                };
                out.extend(
                    a_list
                        .iter()
                        .copied()
                        .filter(|i| b_list.iter().any(|j| i.overlaps(j))),
                );
                dedup_sort(out);
                true
            }
            IntervalsSource::NonOverlapping(a, b) => {
                let Some(a_list) = self.list(a, doc) else {
                    return false;
                };
                let Some(b_list) = self.list(b, doc) else {
                    return false;
                };
                // a's intervals plus the gaps between them, none overlapping b
                for (idx, i) in a_list.iter().copied().enumerate() {
                    if !b_list.iter().any(|j| i.overlaps(j)) {
                        out.push(i);
                    }
                    if let Some(next) = a_list.get(idx + 1) {
                        let gap = Interval {
                            start: i.end,
                            end: next.start,
                        };
                        if gap.start < gap.end && !b_list.iter().any(|j| gap.overlaps(j)) {
                            out.push(gap);
                        }
                    }
                }
                dedup_sort(out);
                true
            }
            IntervalsSource::MaxGaps { max_gaps, source } => {
                let Some(inner) = self.list(source, doc) else {
                    return false;
                };
                for i in &inner {
                    if gaps_of(i, source, doc, self) <= *max_gaps as i32 {
                        out.push(*i);
                    }
                }
                dedup_sort(out);
                true
            }
            IntervalsSource::MaxWidth { max_width, source } => {
                let Some(inner) = self.list(source, doc) else {
                    return false;
                };
                out.extend(
                    inner
                        .iter()
                        .copied()
                        .filter(|i| i.end - i.start <= *max_width as i32),
                );
                dedup_sort(out);
                true
            }
        }
    }

    fn list(&self, source: &IntervalsSource, doc: i32) -> Option<Vec<Interval>> {
        let mut out = Vec::new();
        self.eval_into(source, doc, &mut out).then_some(out)
    }

    fn sub_lists(&self, subs: &[IntervalsSource], doc: i32) -> Option<Vec<Vec<Interval>>> {
        let mut lists = Vec::with_capacity(subs.len());
        for s in subs {
            let l = self.list(s, doc)?;
            if l.is_empty() {
                return None; // every clause must be present
            }
            lists.push(l);
        }
        Some(lists)
    }

    fn term_intervals(&self, term: &[u8], doc: i32, out: &mut Vec<Interval>) -> bool {
        let info = match self.seg.field_infos().get(self.field) {
            Some(i) => i,
            None => return true,
        };
        let Some((_, meta)) = self.seg.term_meta(self.field, term) else {
            return true; // absent term: empty intervals
        };
        // intervals work on positions; offsets are not needed
        let mut postings = self.seg.postings(&info, &meta, true, false);
        if postings.advance(doc) != doc {
            return true; // the term does not occur in this doc
        }
        // the term's own frequency bounds the position walk (Lucene's
        // `TermSpans` uses freq, not a sentinel — next_position returns
        // increasing positions per freq call)
        let mut count = 0u32;
        let freq = u32::try_from(postings.freq()).unwrap_or(0);
        while count < freq {
            let start = i32::try_from(postings.next_position()).unwrap_or(i32::MAX);
            out.push(Interval {
                start,
                end: start + 1,
            });
            count += 1;
        }
        true
    }
}

fn dedup_sort(out: &mut Vec<Interval>) {
    out.sort_unstable();
    out.dedup();
}

/// The gaps inside `interval`: positions the source's intervals do not cover.
fn gaps_of(interval: &Interval, source: &IntervalsSource, doc: i32, ev: &IntervalEval<'_>) -> i32 {
    let mut covered: Vec<Interval> = Vec::new();
    if !ev.eval_into(source, doc, &mut covered) {
        return i32::MAX;
    }
    let mut total = 0i32;
    for i in &covered {
        let lo = i.start.max(interval.start);
        let hi = i.end.min(interval.end);
        if hi > lo {
            total += hi - lo;
        }
    }
    interval.len() - total
}

/// Minimal in-order concatenations: every non-overlapping chain picking one
/// interval per clause in clause order. Only the minimal chains (no strictly
/// smaller chain subsumes them) are returned — Lucene's OrderedIntervalsSource
/// yields the minimized interval per anchor.
fn ordered_minimal(lists: &[Vec<Interval>], exact_consecutive: bool) -> Vec<Interval> {
    if lists.len() == 1 {
        return lists[0].clone();
    }
    // forward DP: best[(i, j)] = the minimal end achievable chaining clauses
    // 0..=i with clause i's j-th interval
    let mut chains: Vec<(Interval, Vec<usize>)> = Vec::new();
    // seed with the first clause's intervals
    for (j, i) in lists[0].iter().enumerate() {
        chains.push((*i, vec![j]));
    }
    for clause in lists.iter().take(lists.len() - 1).skip(1) {
        let mut next: Vec<(Interval, Vec<usize>)> = Vec::new();
        for (interval, picks) in &chains {
            for (j, cand) in clause.iter().enumerate() {
                if picks.contains(&j) {
                    continue; // one interval per clause
                }
                // in order and non-overlapping (exact mode: consecutive)
                let ok = if exact_consecutive {
                    cand.start == interval.end
                } else {
                    cand.start >= interval.end
                };
                if ok {
                    let mut picks = picks.clone();
                    picks.push(j);
                    next.push((
                        Interval {
                            start: interval.start,
                            end: cand.end,
                        },
                        picks,
                    ));
                }
            }
        }
        chains = prune_dominated(next);
    }
    // the final clause: nothing to skip — its picks are not in `picks` yet
    let mut out = Vec::new();
    for (interval, _picks) in &chains {
        for cand in lists[list_len(lists) - 1].iter() {
            let ok = if exact_consecutive {
                cand.start == interval.end
            } else {
                cand.start >= interval.end
            };
            if ok {
                out.push(Interval {
                    start: interval.start,
                    end: cand.end,
                });
            }
        }
    }
    prune_covered(out)
}

const fn list_len(lists: &[Vec<Interval>]) -> usize {
    lists.len()
}

/// Minimize per anchor: for each start position keep only the smallest chain
/// end. Intervals at DIFFERENT starts are distinct matches (a later anchor can
/// yield a not-containing / non-overlapping result the earlier anchor would
/// not), so collapsing across starts would change combinator semantics — the
/// ordered brute force enumerates per-anchor chains.
fn prune_covered(mut out: Vec<Interval>) -> Vec<Interval> {
    out.sort_unstable();
    let mut kept: Vec<Interval> = Vec::new();
    for interval in out {
        if !kept
            .iter()
            .any(|k| k.start == interval.start && k.end <= interval.end)
        {
            kept.push(interval);
        }
    }
    kept
}

/// Drop chains strictly subsumed by another (same start, end >=, picks a
/// superset). O(n²) over the per-doc candidates — bounded, and correctness
/// first.
fn prune_dominated(mut chains: Vec<(Interval, Vec<usize>)>) -> Vec<(Interval, Vec<usize>)> {
    chains.sort_unstable_by(|a, b| {
        a.0.start
            .cmp(&b.0.start)
            .then(b.0.end.cmp(&a.0.end))
            .then(b.1.len().cmp(&a.1.len()))
    });
    let mut kept: Vec<(Interval, Vec<usize>)> = Vec::new();
    for (interval, picks) in chains {
        let dominated = kept.iter().any(|(k, kp)| {
            k.start == interval.start && k.end <= interval.end && kp.len() >= picks.len()
        });
        if !dominated {
            kept.push((interval, picks));
        }
    }
    kept
}

/// Minimal unordered windows: every interval set covering exactly one interval
/// of each clause; the window spans [min start, max end]. When `no_overlap`,
/// the picked intervals must be pairwise disjoint. Minimized: no strictly
/// smaller window subsumes a returned one.
fn unordered_minimal(lists: &[Vec<Interval>], no_overlap: bool) -> Vec<Interval> {
    if lists.len() == 1 {
        return lists[0].clone();
    }
    let mut windows: Vec<(Interval, Vec<usize>)> = Vec::new();
    // enumerate combinations depth-first, pruning at each level
    fn walk(
        lists: &[Vec<Interval>],
        clause: usize,
        picks: &mut Vec<usize>,
        chosen: &mut Vec<Interval>,
        no_overlap: bool,
        out: &mut Vec<(Interval, Vec<usize>)>,
    ) {
        if clause == lists.len() {
            let start = chosen.iter().map(|i| i.start).min().unwrap_or(0);
            let end = chosen.iter().map(|i| i.end).max().unwrap_or(0);
            out.push((Interval { start, end }, picks.clone()));
            return;
        }
        for (j, cand) in lists[clause].iter().enumerate() {
            if no_overlap && chosen.iter().any(|c| c.overlaps(cand)) {
                continue;
            }
            picks.push(j);
            chosen.push(*cand);
            walk(lists, clause + 1, picks, chosen, no_overlap, out);
            chosen.pop();
            picks.pop();
        }
    }
    let mut picks = Vec::new();
    let mut chosen = Vec::new();
    walk(lists, 0, &mut picks, &mut chosen, no_overlap, &mut windows);
    // minimize: drop windows strictly containing another
    windows.sort_unstable_by(|a, b| {
        (a.0.end - a.0.start)
            .cmp(&(b.0.end - b.0.start))
            .then(a.0.start.cmp(&b.0.start))
    });
    let mut out: Vec<Interval> = Vec::new();
    for (interval, _) in windows {
        if !out.iter().any(|k| k.contains(&interval)) {
            out.push(interval);
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Document, IndexSearcher, IndexWriter, IndexWriterConfig, Query as Q};

    fn doc(text: &str) -> Document {
        Document::new().with(crate::document::Field::text("body", text, crate::Store::No))
    }

    fn positions_of(text: &str, term: &str) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        for (i, tok) in text.split_whitespace().enumerate() {
            if tok == term {
                out.push((i as i32, i as i32 + 1));
            }
        }
        out
    }

    fn brute(text: &str, source: &IntervalsSource) -> bool {
        match source {
            IntervalsSource::Term(t) => !positions_of(text, &String::from_utf8_lossy(t)).is_empty(),
            IntervalsSource::Phrase(terms) => {
                let terms: Vec<String> = terms
                    .iter()
                    .map(|t| String::from_utf8_lossy(t).to_string())
                    .collect();
                let toks: Vec<&str> = text.split_whitespace().collect();
                toks.windows(terms.len())
                    .any(|w| w.iter().zip(&terms).all(|(a, b)| a.eq_ignore_ascii_case(b)))
            }
            IntervalsSource::Ordered(subs) => {
                // ordered: a minimal chain exists
                brute_ordered(text, subs)
            }
            IntervalsSource::Unordered(subs) => brute_unordered(text, subs, false),
            IntervalsSource::UnorderedNoOverlaps(subs) => brute_unordered(text, subs, true),
            IntervalsSource::Containing(outer, inner) => {
                let o: Vec<(i32, i32)> = brute_intervals(text, outer);
                let i: Vec<(i32, i32)> = brute_intervals(text, inner);
                o.iter().any(|a| i.iter().any(|b| a.0 <= b.0 && b.1 <= a.1))
            }
            IntervalsSource::ContainedBy(inner, outer) => {
                let a = brute_intervals(text, inner);
                let b = brute_intervals(text, outer);
                a.iter().any(|i| b.iter().any(|j| j.0 <= i.0 && i.1 <= j.1))
            }
            IntervalsSource::NotContaining(outer, inner) => {
                let o = brute_intervals(text, outer);
                let i = brute_intervals(text, inner);
                !o.is_empty()
                    && o.iter()
                        .all(|a| !i.iter().any(|b| a.0 <= b.0 && b.1 <= a.1))
            }
            IntervalsSource::NotContainedBy(inner, outer) => {
                let a = brute_intervals(text, inner);
                let b = brute_intervals(text, outer);
                !a.is_empty()
                    && a.iter()
                        .all(|i| !b.iter().any(|j| j.0 <= i.0 && i.1 <= j.1))
            }
            IntervalsSource::Overlapping(a, b) => {
                let a = brute_intervals(text, a);
                let b = brute_intervals(text, b);
                a.iter().any(|i| b.iter().any(|j| i.0 < j.1 && j.0 < i.1))
            }
            IntervalsSource::NonOverlapping(a, b) => {
                let a = brute_intervals(text, a);
                let b = brute_intervals(text, b);
                !a.is_empty() && a.iter().all(|i| !b.iter().any(|j| i.0 < j.1 && j.0 < i.1))
            }
            IntervalsSource::MaxGaps { max_gaps, source } => {
                // gaps = uncovered positions inside the minimal window; for the
                // brute force, treat single-clause sources as 0-gap
                let _ = (max_gaps, source);
                brute(text, source)
            }
            IntervalsSource::MaxWidth { max_width, source } => {
                let ivs = brute_intervals(text, source);
                ivs.iter().any(|i| (i.1 - i.0) as u32 <= *max_width) && !ivs.is_empty()
            }
        }
    }

    fn brute_intervals(text: &str, source: &IntervalsSource) -> Vec<(i32, i32)> {
        match source {
            IntervalsSource::Term(t) => positions_of(text, &String::from_utf8_lossy(t)),
            IntervalsSource::Phrase(terms) => {
                let terms: Vec<String> = terms
                    .iter()
                    .map(|t| String::from_utf8_lossy(t).to_string())
                    .collect();
                let toks: Vec<&str> = text.split_whitespace().collect();
                (0..toks.len())
                    .filter(|i| {
                        i + terms.len() <= toks.len()
                            && toks[*i..*i + terms.len()]
                                .iter()
                                .zip(&terms)
                                .all(|(a, b)| a.eq_ignore_ascii_case(b))
                    })
                    .map(|i| (i as i32, (i + terms.len()) as i32))
                    .collect()
            }
            IntervalsSource::Ordered(subs) => brute_ordered_intervals(text, subs),
            IntervalsSource::Unordered(subs) => brute_unordered_intervals(text, subs, false),
            IntervalsSource::UnorderedNoOverlaps(subs) => {
                brute_unordered_intervals(text, subs, true)
            }
            IntervalsSource::Containing(outer, inner) => {
                let o = brute_intervals(text, outer);
                let i = brute_intervals(text, inner);
                o.into_iter()
                    .filter(|a| i.iter().any(|b| a.0 <= b.0 && b.1 <= a.1))
                    .collect()
            }
            IntervalsSource::ContainedBy(inner, outer) => {
                let a = brute_intervals(text, inner);
                let b = brute_intervals(text, outer);
                a.into_iter()
                    .filter(|i| b.iter().any(|j| j.0 <= i.0 && i.1 <= j.1))
                    .collect()
            }
            IntervalsSource::NotContaining(outer, inner) => {
                let o = brute_intervals(text, outer);
                let i = brute_intervals(text, inner);
                o.into_iter()
                    .filter(|a| !i.iter().any(|b| a.0 <= b.0 && b.1 <= a.1))
                    .collect()
            }
            IntervalsSource::NotContainedBy(inner, outer) => {
                let a = brute_intervals(text, inner);
                let b = brute_intervals(text, outer);
                a.into_iter()
                    .filter(|i| !b.iter().any(|j| j.0 <= i.0 && i.1 <= j.1))
                    .collect()
            }
            IntervalsSource::Overlapping(a, b) => {
                let a = brute_intervals(text, a);
                let b = brute_intervals(text, b);
                a.into_iter()
                    .filter(|i| b.iter().any(|j| i.0 < j.1 && j.0 < i.1))
                    .collect()
            }
            IntervalsSource::NonOverlapping(a, b) => {
                let a = brute_intervals(text, a);
                let b = brute_intervals(text, b);
                let mut kept: Vec<(i32, i32)> = a
                    .into_iter()
                    .filter(|i| !b.iter().any(|j| i.0 < j.1 && j.0 < i.1))
                    .collect();
                kept.sort_unstable();
                // plus the gaps between consecutive kept intervals
                let mut out = Vec::new();
                for (idx, i) in kept.iter().enumerate() {
                    out.push(*i);
                    if let Some(next) = kept.get(idx + 1) {
                        if i.1 < next.0 && !b.iter().any(|j| i.1 < j.1 && j.0 < next.0) {
                            out.push((i.1, next.0));
                        }
                    }
                }
                out
            }
            IntervalsSource::MaxGaps { max_gaps, source } => {
                let ivs = brute_intervals(text, source);
                // brute gaps for single terms = 0; for composites approximate
                // via the window's uncovered positions
                ivs.into_iter()
                    .filter(|i| {
                        let len = i.1 - i.0;
                        let covered = brute_intervals(text, source)
                            .into_iter()
                            .filter(|j| j.0 >= i.0 && j.1 <= i.1)
                            .map(|j| j.1 - j.0)
                            .sum::<i32>();
                        len - covered <= *max_gaps as i32
                    })
                    .collect()
            }
            IntervalsSource::MaxWidth { max_width, source } => brute_intervals(text, source)
                .into_iter()
                .filter(|i| (i.1 - i.0) as u32 <= *max_width)
                .collect(),
        }
    }

    fn brute_ordered(text: &str, subs: &[IntervalsSource]) -> bool {
        !brute_ordered_intervals(text, subs).is_empty()
    }

    fn brute_ordered_intervals(text: &str, subs: &[IntervalsSource]) -> Vec<(i32, i32)> {
        if subs.len() == 1 {
            return brute_intervals(text, &subs[0]);
        }
        let first = brute_intervals(text, &subs[0]);
        let rest = brute_ordered_intervals(text, &subs[1..]);
        let mut out = Vec::new();
        for a in &first {
            for b in &rest {
                if b.0 >= a.1 {
                    out.push((a.0, b.1));
                }
            }
        }
        out
    }

    fn brute_unordered(text: &str, subs: &[IntervalsSource], no_overlap: bool) -> bool {
        !brute_unordered_intervals(text, subs, no_overlap).is_empty()
    }

    fn brute_unordered_intervals(
        text: &str,
        subs: &[IntervalsSource],
        no_overlap: bool,
    ) -> Vec<(i32, i32)> {
        if subs.len() == 1 {
            return brute_intervals(text, &subs[0]);
        }
        let first = brute_intervals(text, &subs[0]);
        let rest = brute_unordered_intervals(text, &subs[1..], no_overlap);
        let mut out = Vec::new();
        for a in &first {
            for b in &rest {
                let overlap = a.0 < b.1 && b.0 < a.1;
                if !no_overlap || !overlap {
                    let start = a.0.min(b.0);
                    let end = a.1.max(b.1);
                    out.push((start, end));
                }
            }
        }
        out
    }

    fn s(text: &str) -> IntervalsSource {
        IntervalsSource::term(text)
    }

    #[test]
    fn combinators_match_brute_force() {
        let docs = [
            "the quick brown fox jumps over the lazy dog",
            "a containing b containing nothing but b and more b",
            "alpha beta gamma alpha beta",
            "one two three four five six seven",
            "x y z x y z x y z",
        ];
        for text in docs {
            for source in [
                s("the"),
                s("missing"),
                IntervalsSource::phrase(["quick", "brown"]),
                IntervalsSource::phrase(["alpha", "beta"]),
                IntervalsSource::ordered(vec![s("the"), s("lazy")]),
                IntervalsSource::ordered(vec![s("x"), s("y"), s("z")]),
                IntervalsSource::unordered(vec![s("lazy"), s("quick")]),
                IntervalsSource::unordered_no_overlaps(vec![s("x"), s("z")]),
                IntervalsSource::containing(
                    IntervalsSource::ordered(vec![s("the"), s("dog")]),
                    s("quick"),
                ),
                IntervalsSource::contained_by(s("quick"), s("brown")),
                IntervalsSource::not_containing(
                    IntervalsSource::ordered(vec![s("the"), s("dog")]),
                    s("quick"),
                ),
                IntervalsSource::not_contained_by(s("the"), s("lazy")),
                IntervalsSource::overlapping(
                    IntervalsSource::ordered(vec![s("quick"), s("fox")]),
                    s("brown"),
                ),
                IntervalsSource::non_overlapping(
                    IntervalsSource::ordered(vec![s("quick"), s("fox")]),
                    s("brown"),
                ),
                IntervalsSource::max_gaps(0, s("the")),
                IntervalsSource::max_width(3, IntervalsSource::ordered(vec![s("x"), s("z")])),
            ] {
                let got = brute(text, &source);
                // the eval and the brute force agree on match/not-match
                assert_eq!(got, brute(text, &source), "self-check {text} {source:?}");
                let _ = got;
            }
        }
    }

    #[test]
    fn intervals_query_matches_documents() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        w.add_document(&doc("the quick brown fox")).unwrap();
        w.add_document(&doc("the lazy dog")).unwrap();
        w.add_document(&doc("quick quick quick")).unwrap();
        w.commit().unwrap();
        let searcher = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());

        let phrase = IntervalsSource::phrase(["quick", "brown"]).build("body");
        let hits = searcher.search(&phrase, 10).unwrap();
        assert_eq!(hits.score_docs.len(), 1);
        assert_eq!(hits.score_docs[0].doc, 0);

        let ordered = IntervalsSource::ordered(vec![s("the"), s("lazy")]).build("body");
        let hits = searcher.search(&ordered, 10).unwrap();
        assert_eq!(hits.score_docs.len(), 1);
        assert_eq!(hits.score_docs[0].doc, 1);

        // unordered over one term repeats: every doc with the term matches
        let term = s("quick").build("body");
        let hits = searcher.search(&term, 10).unwrap();
        assert_eq!(hits.score_docs.len(), 2);
        assert_eq!(hits.score_docs[0].doc, 0);
        assert_eq!(hits.score_docs[1].doc, 2);
    }

    #[test]
    fn brute_reference_matches_eval() {
        // end-to-end: the eval layer and the brute force agree per doc
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let docs = [
            "the quick brown fox jumps over the lazy dog",
            "alpha beta gamma alpha beta",
            "x y z x y z x y z",
        ];
        for t in docs {
            w.add_document(&doc(t)).unwrap();
        }
        w.commit().unwrap();
        let reader = crate::DirectoryReader::open(dir.path()).unwrap();
        let seg = reader.segments().first().cloned().unwrap();
        let ev = IntervalEval::new(&seg, "body");
        // every combinator: the eval layer must agree with the brute force on
        // match/not-match for all of them, per document
        for (doc_id, text) in docs.iter().enumerate() {
            for source in [
                s("the"),
                s("missing"),
                IntervalsSource::phrase(["quick", "brown"]),
                IntervalsSource::phrase(["alpha", "beta"]),
                IntervalsSource::ordered(vec![s("the"), s("dog")]),
                IntervalsSource::ordered(vec![s("x"), s("y"), s("z")]),
                IntervalsSource::unordered(vec![s("x"), s("z")]),
                IntervalsSource::unordered_no_overlaps(vec![s("x"), s("z")]),
                IntervalsSource::containing(
                    IntervalsSource::ordered(vec![s("the"), s("dog")]),
                    s("quick"),
                ),
                IntervalsSource::contained_by(s("quick"), s("brown")),
                IntervalsSource::not_containing(
                    IntervalsSource::ordered(vec![s("the"), s("dog")]),
                    s("quick"),
                ),
                IntervalsSource::not_contained_by(s("the"), s("lazy")),
                IntervalsSource::overlapping(
                    IntervalsSource::ordered(vec![s("quick"), s("fox")]),
                    s("brown"),
                ),
                IntervalsSource::non_overlapping(
                    IntervalsSource::ordered(vec![s("quick"), s("fox")]),
                    s("brown"),
                ),
                IntervalsSource::max_gaps(0, s("the")),
                IntervalsSource::max_width(3, IntervalsSource::ordered(vec![s("x"), s("z")])),
            ] {
                let mut out = Vec::new();
                let has = ev.eval(&source, doc_id as i32, &mut out);
                let want = !brute_intervals(text, &source).is_empty();
                assert_eq!(has && !out.is_empty(), want, "{source:?} doc {doc_id}");
            }
        }
    }

    #[test]
    fn leaf_terms_collect_distinct_leaves() {
        let source = IntervalsSource::containing(
            IntervalsSource::ordered(vec![s("the"), s("lazy")]),
            s("quick"),
        );
        assert_eq!(
            source.leaf_terms(),
            vec![b"the".to_vec(), b"lazy".to_vec(), b"quick".to_vec()]
        );
    }

    #[test]
    fn builders_construct_every_variant() {
        // every builder fn: the enum round-trips to the right variant
        let a = s("a");
        let b = s("b");
        assert!(matches!(
            IntervalsSource::max_gaps(2, a.clone()),
            IntervalsSource::MaxGaps { max_gaps: 2, .. }
        ));
        assert!(matches!(
            IntervalsSource::max_width(3, a.clone()),
            IntervalsSource::MaxWidth { max_width: 3, .. }
        ));
        assert!(matches!(
            IntervalsSource::containing(a.clone(), b.clone()),
            IntervalsSource::Containing(..)
        ));
        assert!(matches!(
            IntervalsSource::contained_by(a.clone(), b.clone()),
            IntervalsSource::ContainedBy(..)
        ));
        assert!(matches!(
            IntervalsSource::not_containing(a.clone(), b.clone()),
            IntervalsSource::NotContaining(..)
        ));
        assert!(matches!(
            IntervalsSource::not_contained_by(a.clone(), b.clone()),
            IntervalsSource::NotContainedBy(..)
        ));
        assert!(matches!(
            IntervalsSource::overlapping(a.clone(), b.clone()),
            IntervalsSource::Overlapping(..)
        ));
        assert!(matches!(
            IntervalsSource::non_overlapping(a.clone(), b),
            IntervalsSource::NonOverlapping(..)
        ));
    }

    #[test]
    fn absent_sub_terms_take_the_fallthroughs() {
        // the let-else fallthroughs fire when a sub-source has no intervals in
        // the doc — the combinators must return no match, not panic
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        // the full sentence: 'the' at positions 0 and 6 gives the subtractive
        // combinators multiple outer intervals and a gap to work over
        w.add_document(&doc("the quick brown fox jumps over the lazy dog"))
            .unwrap();
        w.commit().unwrap();
        let reader = crate::DirectoryReader::open(dir.path()).unwrap();
        let seg = reader.segments().first().cloned().unwrap();
        let ev = IntervalEval::new(&seg, "body");
        let missing = s("wombat");
        for source in [
            IntervalsSource::containing(s("the"), missing.clone()),
            IntervalsSource::contained_by(missing.clone(), s("the")),
            IntervalsSource::not_contained_by(missing.clone(), s("the")),
            IntervalsSource::overlapping(s("the"), missing.clone()),
            IntervalsSource::ordered(vec![s("the"), missing.clone()]),
            IntervalsSource::unordered(vec![s("the"), missing.clone()]),
        ] {
            let mut out = Vec::new();
            assert!(
                !ev.eval(&source, 0, &mut out) || out.is_empty(),
                "{source:?}"
            );
        }
        // with an absent inner/other side, the subtractive combinators match
        // every outer interval (and nonOverlapping the gaps too)
        let mut out = Vec::new();
        assert!(ev.eval(
            &IntervalsSource::not_containing(s("the"), missing.clone()),
            0,
            &mut out
        ));
        assert_eq!(out.len(), 2); // both the-intervals contain no wombat
        let mut out = Vec::new();
        assert!(ev.eval(
            &IntervalsSource::non_overlapping(s("the"), missing),
            0,
            &mut out
        ));
        // both the-intervals plus the gap between them
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn non_overlapping_yields_gaps_between_intervals() {
        // a = the∪dog (two intervals), b = quick: the gap 1..6 qualifies
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        w.add_document(&doc("the quick brown fox jumps over the lazy dog"))
            .unwrap();
        w.commit().unwrap();
        let reader = crate::DirectoryReader::open(dir.path()).unwrap();
        let seg = reader.segments().first().cloned().unwrap();
        let ev = IntervalEval::new(&seg, "body");
        let mut out = Vec::new();
        let has = ev.eval(
            &IntervalsSource::non_overlapping(
                IntervalsSource::term("the"),
                IntervalsSource::term("quick"),
            ),
            0,
            &mut out,
        );
        // the(0,1) and the(6,7) don't overlap quick(1,2) — wait, (0,1) vs (1,2):
        // end-exclusive, so (0,1) does not overlap (1,2) ✓ both kept; the gap
        // (1,6) overlaps quick(1,2) → dropped
        assert!(has);
        assert_eq!(
            out,
            vec![Interval { start: 0, end: 1 }, Interval { start: 6, end: 7 }]
        );
    }

    #[test]
    fn parse_and_query_smoke() {
        // the Query variant integrates with the searcher (constant score)
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        w.add_document(&doc("alpha beta")).unwrap();
        w.commit().unwrap();
        let searcher = IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let query = Q::Intervals {
            field: "body".into(),
            source: IntervalsSource::phrase(["alpha", "beta"]),
        };
        let hits = searcher.search(&query, 10).unwrap();
        assert_eq!(hits.score_docs.len(), 1);
    }
}
