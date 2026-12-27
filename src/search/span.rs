//! Span queries over the positions tier (Lucene's `queries.spans` package): term, or,
//! near (ordered/unordered with slop) and first spans.
//!
//! Match enumeration mirrors `NearSpansOrdered` / `NearSpansUnordered` / `SpanOrQuery` /
//! `FilterSpans`; scoring mirrors `SpanScorer` — the span frequency is `Σ 1/(1 + width)`
//! over the matches, fed to BM25 with the summed idf of the distinct query terms.
// Numeric kernel ported 1:1 from Lucene: indexes, offsets and integer casts mirror the Java
// source and sit on hot paths, so the numeric lints are relaxed here (and only here). Slice
// indexing stays bounds-checked: a corrupt index panics, it never reads out of bounds.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss
)]

use crate::codec::postings_reader::{NO_MORE_DOCS, PostingsEnum};
use crate::index::SegmentReader;
use crate::search::scorer::Scorer;

/// A position is exhausted for the current doc (`Spans.NO_MORE_POSITIONS`).
pub(crate) const NO_MORE_POSITIONS: i32 = i32::MAX;

/// A span query tree over one field. Build leaves with [`SpanQuery::term`], combine with
/// [`SpanQuery::or`] / [`SpanQuery::near`] / [`SpanQuery::first`], then wrap into a
/// [`Query`](crate::search::query::Query) with [`SpanQuery::build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanQuery {
    /// A single term: matches at each of the term's positions (width 0, end = start + 1).
    Term(Vec<u8>),
    /// Union of the clauses' matches (Lucene's `SpanOrQuery`); clauses whose term is
    /// absent from a segment drop out, like Lucene's null subspans.
    Or(Vec<Self>),
    /// Clauses within `slop` total gap positions; `in_order` requires clause order and
    /// non-overlap (Lucene's `SpanNearQuery`). Every clause must be present.
    Near {
        clauses: Vec<Self>,
        slop: u32,
        in_order: bool,
    },
    /// Matches of `matches` whose end position is `<= end` (Lucene's `SpanFirstQuery`).
    First { matches: Box<Self>, end: u32 },
}

impl SpanQuery {
    #[must_use]
    pub fn term(text: impl AsRef<[u8]>) -> Self {
        Self::Term(text.as_ref().to_vec())
    }

    /// Union of the clauses.
    #[must_use]
    pub const fn or(clauses: Vec<Self>) -> Self {
        Self::Or(clauses)
    }

    /// Clauses within `slop` total gap positions, in clause order when `in_order`.
    #[must_use]
    pub const fn near(clauses: Vec<Self>, slop: u32, in_order: bool) -> Self {
        Self::Near {
            clauses,
            slop,
            in_order,
        }
    }

    /// Matches whose end position is `<= end`.
    #[must_use]
    pub fn first(matches: Self, end: u32) -> Self {
        Self::First {
            matches: Box::new(matches),
            end,
        }
    }

    /// The span query as a top-level [`Query`](crate::search::query::Query) on `field`.
    #[must_use]
    pub fn build(self, field: impl Into<String>) -> crate::search::query::Query {
        crate::search::query::Query::Span {
            field: field.into(),
            query: self,
        }
    }

    /// The distinct leaf terms, in first-appearance order (span weights sum the idf of
    /// the distinct terms, like Lucene's term-state map keyed by `Term`).
    #[must_use]
    pub fn leaf_terms(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        collect_leaves(self, &mut out);
        out
    }
}

fn collect_leaves(q: &SpanQuery, out: &mut Vec<Vec<u8>>) {
    match q {
        SpanQuery::Term(t) => {
            if !out.contains(t) {
                out.push(t.clone());
            }
        }
        SpanQuery::Or(clauses) | SpanQuery::Near { clauses, .. } => {
            for c in clauses {
                collect_leaves(c, out);
            }
        }
        SpanQuery::First { matches, .. } => collect_leaves(matches, out),
    }
}

/// Rewrites the span tree bottom-up (single-clause or/near simplify to the clause).
/// `None` = the root reduces to an empty or/near and can never match.
pub(super) fn rewrite_span(query: &SpanQuery) -> Option<SpanQuery> {
    match query {
        SpanQuery::Term(_) => Some(query.clone()),
        SpanQuery::First { matches, end } => Some(SpanQuery::First {
            matches: Box::new(rewrite_span(matches)?),
            end: *end,
        }),
        SpanQuery::Or(clauses) => {
            rewritten_clauses(clauses).and_then(|mut many| match many.len() {
                0 => None,
                1 => Some(many.swap_remove(0)),
                _ => Some(SpanQuery::Or(many)),
            })
        }
        SpanQuery::Near {
            clauses,
            slop,
            in_order,
        } => rewritten_clauses(clauses).and_then(|mut many| match many.len() {
            0 => None,
            1 => Some(many.swap_remove(0)),
            _ => Some(SpanQuery::Near {
                clauses: many,
                slop: *slop,
                in_order: *in_order,
            }),
        }),
    }
}

fn rewritten_clauses(clauses: &[SpanQuery]) -> Option<Vec<SpanQuery>> {
    let mut out = Vec::with_capacity(clauses.len());
    for c in clauses {
        out.push(rewrite_span(c)?);
    }
    Some(out)
}

// ---- spans engine ----

/// A positioned match iterator over one segment (Lucene's `Spans`): doc iteration lands
/// only on documents with at least one match; positions enumerate the matches in
/// start order.
pub(crate) struct Spans<'a> {
    inner: SpansKind<'a>,
    /// The current doc's positions are exhausted (`NO_MORE_POSITIONS` latches).
    pos_done: bool,
}

enum SpansKind<'a> {
    Term(TermSpans<'a>),
    OrderedNear(OrderedNear<'a>),
    UnorderedNear(UnorderedNear<'a>),
    Or(OrSpans<'a>),
    First(FirstSpans<'a>),
}

struct TermSpans<'a> {
    postings: Box<PostingsEnum<'a>>,
    freq: u32,
    count: u32,
    position: i32,
}

/// Lucene's `NearSpansOrdered`.
struct OrderedNear<'a> {
    subs: Vec<Spans<'a>>,
    slop: i32,
    /// A first match is pending for `next_start_position` (`atFirstInCurrentDoc`).
    at_first: bool,
    match_start: i32,
    match_end: i32,
    match_width: i32,
    one_exhausted: bool,
}

/// Lucene's `NearSpansUnordered`.
struct UnorderedNear<'a> {
    subs: Vec<Spans<'a>>,
    slop: i32,
    at_first: bool,
    /// Sub indices ordered by (start, end) — the sliding match window.
    window: Vec<usize>,
    total_span_length: i32,
    max_end: i32,
}

struct OrSpans<'a> {
    subs: Vec<Spans<'a>>,
    /// The current union doc.
    doc: i32,
    /// Sub indices at the current doc ordered by (start, end); filled on the first
    /// position request of each doc.
    position_queue: Vec<usize>,
    filled: bool,
}

/// Lucene's `FilterSpans` restricted to `SpanFirstQuery`'s accept rule.
struct FirstSpans<'a> {
    inner: Box<Spans<'a>>,
    end: i32,
    at_first: bool,
}

impl<'a> Spans<'a> {
    pub(crate) const fn term(postings: Box<PostingsEnum<'a>>) -> Self {
        Self {
            inner: SpansKind::Term(TermSpans {
                postings,
                freq: 0,
                count: 0,
                position: -1,
            }),
            pos_done: false,
        }
    }

    pub(crate) fn ordered_near(subs: Vec<Self>, slop: u32) -> Self {
        Self {
            inner: SpansKind::OrderedNear(OrderedNear {
                subs,
                slop: slop.min(i32::MAX as u32) as i32,
                at_first: false,
                match_start: -1,
                match_end: -1,
                match_width: -1,
                one_exhausted: false,
            }),
            pos_done: false,
        }
    }

    pub(crate) fn unordered_near(subs: Vec<Self>, slop: u32) -> Self {
        Self {
            inner: SpansKind::UnorderedNear(UnorderedNear {
                subs,
                slop: slop.min(i32::MAX as u32) as i32,
                at_first: false,
                window: Vec::new(),
                total_span_length: 0,
                max_end: -1,
            }),
            pos_done: false,
        }
    }

    /// Union of `subs`; the empty and single-clause cases are resolved by the callers.
    pub(crate) const fn or(subs: Vec<Self>) -> Self {
        Self {
            inner: SpansKind::Or(OrSpans {
                subs,
                doc: -1,
                position_queue: Vec::new(),
                filled: false,
            }),
            pos_done: false,
        }
    }

    pub(crate) fn first(inner: Self, end: u32) -> Self {
        Self {
            inner: SpansKind::First(FirstSpans {
                inner: Box::new(inner),
                end: end.min(i32::MAX as u32) as i32,
                at_first: false,
            }),
            pos_done: false,
        }
    }

    pub(crate) fn doc_id(&self) -> i32 {
        match &self.inner {
            SpansKind::Term(t) => t.postings.doc_id(),
            SpansKind::OrderedNear(n) => n.subs[0].doc_id(),
            SpansKind::UnorderedNear(n) => n.subs[0].doc_id(),
            SpansKind::Or(o) => min_doc_id(&o.subs),
            SpansKind::First(f) => f.inner.doc_id(),
        }
    }

    pub(crate) fn next_doc(&mut self) -> i32 {
        let mut doc = self.next_candidate();
        while doc != NO_MORE_DOCS && !self.matches_in_doc() {
            doc = self.next_candidate();
        }
        self.pos_done = false;
        doc
    }

    pub(crate) fn advance(&mut self, target: i32) -> i32 {
        let mut doc = self.advance_candidate(target);
        while doc != NO_MORE_DOCS && !self.matches_in_doc() {
            doc = self.next_candidate();
        }
        self.pos_done = false;
        doc
    }

    fn next_candidate(&mut self) -> i32 {
        match &mut self.inner {
            SpansKind::Term(t) => {
                if t.postings.doc_id() == NO_MORE_DOCS {
                    return NO_MORE_DOCS;
                }
                let doc = t.postings.next_doc();
                if doc != NO_MORE_DOCS {
                    t.freq = t.postings.freq();
                    t.count = 0;
                    t.position = -1;
                }
                doc
            }
            SpansKind::OrderedNear(n) => conj_next(&mut n.subs),
            SpansKind::UnorderedNear(n) => conj_next(&mut n.subs),
            SpansKind::Or(o) => {
                o.filled = false;
                // disjunction semantics: everything at or below the current union doc
                // moves past it, subs sitting ahead stay put
                let target = min_doc_id(&o.subs).saturating_add(1);
                let mut min = NO_MORE_DOCS;
                for sub in &mut o.subs {
                    let d = if sub.doc_id() < target {
                        sub.advance(target)
                    } else {
                        sub.doc_id()
                    };
                    min = min.min(d);
                }
                o.doc = min;
                min
            }
            SpansKind::First(f) => f.inner.next_doc(),
        }
    }

    fn advance_candidate(&mut self, target: i32) -> i32 {
        match &mut self.inner {
            SpansKind::Term(t) => {
                if t.postings.doc_id() == NO_MORE_DOCS {
                    return NO_MORE_DOCS;
                }
                let doc = t.postings.advance(target);
                if doc != NO_MORE_DOCS {
                    t.freq = t.postings.freq();
                    t.count = 0;
                    t.position = -1;
                }
                doc
            }
            SpansKind::OrderedNear(n) => conj_advance(&mut n.subs, target),
            SpansKind::UnorderedNear(n) => conj_advance(&mut n.subs, target),
            SpansKind::Or(o) => {
                o.filled = false;
                let mut min = NO_MORE_DOCS;
                for sub in &mut o.subs {
                    let d = sub.doc_id();
                    let d = if d < target { sub.advance(target) } else { d };
                    min = min.min(d);
                }
                o.doc = min;
                min
            }
            SpansKind::First(f) => f.inner.advance(target),
        }
    }

    /// Whether the current candidate doc has a match.
    fn matches_in_doc(&mut self) -> bool {
        match &mut self.inner {
            SpansKind::Term(_) | SpansKind::Or(_) => true,
            SpansKind::OrderedNear(n) => n.matches_in_doc(),
            SpansKind::UnorderedNear(n) => n.matches_in_doc(),
            SpansKind::First(f) => f.matches_in_doc(),
        }
    }

    pub(crate) fn next_start_position(&mut self) -> i32 {
        if self.pos_done {
            return NO_MORE_POSITIONS;
        }
        let p = match &mut self.inner {
            SpansKind::Term(t) => {
                if t.count == t.freq {
                    NO_MORE_POSITIONS
                } else {
                    t.count += 1;
                    t.position = i32::try_from(t.postings.next_position()).unwrap_or(i32::MAX);
                    t.position
                }
            }
            SpansKind::OrderedNear(n) => {
                if n.at_first {
                    n.at_first = false;
                    return n.match_start;
                }
                n.next_start_position()
            }
            SpansKind::UnorderedNear(n) => {
                if n.at_first {
                    n.at_first = false;
                    return n.top_start();
                }
                n.next_start_position()
            }
            SpansKind::Or(o) => o.next_start_position(),
            SpansKind::First(f) => {
                if f.at_first {
                    f.at_first = false;
                    return f.inner.start_position();
                }
                f.next_start_position()
            }
        };
        if p == NO_MORE_POSITIONS {
            self.pos_done = true;
        }
        p
    }

    pub(crate) fn start_position(&self) -> i32 {
        if self.pos_done {
            return NO_MORE_POSITIONS;
        }
        match &self.inner {
            SpansKind::Term(t) => t.position,
            SpansKind::OrderedNear(n) => {
                if n.at_first {
                    -1
                } else {
                    n.match_start
                }
            }
            SpansKind::UnorderedNear(n) => {
                if n.at_first {
                    -1
                } else {
                    n.top_start()
                }
            }
            SpansKind::Or(o) => o
                .position_queue
                .first()
                .map_or(-1, |&top| o.subs[top].start_position()),
            SpansKind::First(f) => {
                if f.at_first {
                    -1
                } else {
                    f.inner.start_position()
                }
            }
        }
    }

    pub(crate) fn end_position(&self) -> i32 {
        if self.pos_done {
            return NO_MORE_POSITIONS;
        }
        match &self.inner {
            SpansKind::Term(t) => span_end(t.position),
            SpansKind::OrderedNear(n) => {
                if n.at_first {
                    -1
                } else {
                    n.match_end
                }
            }
            SpansKind::UnorderedNear(n) => {
                if n.at_first {
                    -1
                } else {
                    n.max_end
                }
            }
            SpansKind::Or(o) => o
                .position_queue
                .first()
                .map_or(-1, |&top| o.subs[top].end_position()),
            SpansKind::First(f) => {
                if f.at_first {
                    -1
                } else {
                    f.inner.end_position()
                }
            }
        }
    }

    /// The current match's width (the slop it consumes; 0 for terms).
    pub(crate) fn width(&self) -> i32 {
        match &self.inner {
            SpansKind::Term(_) => 0,
            SpansKind::OrderedNear(n) => n.match_width,
            SpansKind::UnorderedNear(n) => n.max_end - n.top_start(),
            SpansKind::Or(o) => o
                .position_queue
                .first()
                .map_or(0, |&top| o.subs[top].width()),
            SpansKind::First(f) => f.inner.width(),
        }
    }

    pub(crate) fn cost(&self) -> i64 {
        match &self.inner {
            SpansKind::Term(t) => t.postings.cost(),
            SpansKind::OrderedNear(n) => min_cost(n.subs.iter().map(Spans::cost)),
            SpansKind::UnorderedNear(n) => min_cost(n.subs.iter().map(Spans::cost)),
            SpansKind::Or(o) => min_cost(o.subs.iter().map(Spans::cost)),
            SpansKind::First(f) => f.inner.cost(),
        }
    }
}

fn min_cost(costs: impl Iterator<Item = i64>) -> i64 {
    costs.min().unwrap_or(0)
}

fn min_doc_id(subs: &[Spans]) -> i32 {
    subs.iter().map(Spans::doc_id).min().unwrap_or(NO_MORE_DOCS)
}

const fn span_end(position: i32) -> i32 {
    if position < 0 {
        -1
    } else if position == NO_MORE_POSITIONS {
        NO_MORE_POSITIONS
    } else {
        position + 1
    }
}

/// Conjunction doc iteration over `subs`, `subs[0]` as the lead.
fn conj_next(subs: &mut [Spans]) -> i32 {
    let doc = subs[0].next_doc();
    conj_chase(subs, doc)
}

fn conj_advance(subs: &mut [Spans], target: i32) -> i32 {
    let doc = subs[0].advance(target);
    conj_chase(subs, doc)
}

fn conj_chase(subs: &mut [Spans], mut doc: i32) -> i32 {
    'outer: loop {
        if doc == NO_MORE_DOCS {
            return doc;
        }
        for sub in &mut subs[1..] {
            let d = sub.doc_id();
            let d = if d < doc { sub.advance(doc) } else { d };
            if d == NO_MORE_DOCS {
                return NO_MORE_DOCS;
            }
            if d > doc {
                doc = subs[0].advance(d);
                continue 'outer;
            }
        }
        return doc;
    }
}

impl OrderedNear<'_> {
    fn matches_in_doc(&mut self) -> bool {
        self.one_exhausted = false;
        while self.subs[0].next_start_position() != NO_MORE_POSITIONS && !self.one_exhausted {
            if self.stretch_to_order() && self.match_width <= self.slop {
                self.at_first = true;
                return true;
            }
        }
        false
    }

    fn next_start_position(&mut self) -> i32 {
        self.one_exhausted = false;
        while self.subs[0].next_start_position() != NO_MORE_POSITIONS && !self.one_exhausted {
            if self.stretch_to_order() && self.match_width <= self.slop {
                return self.match_start;
            }
        }
        self.match_start = NO_MORE_POSITIONS;
        self.match_end = NO_MORE_POSITIONS;
        NO_MORE_POSITIONS
    }

    /// Orders the subspans after the lead's current position, advancing each to the
    /// previous one's end; `match_width` accumulates the gaps.
    fn stretch_to_order(&mut self) -> bool {
        self.match_start = self.subs[0].start_position();
        self.match_width = 0;
        let mut prev_end = self.subs[0].end_position();
        for sub in &mut self.subs[1..] {
            let mut start = sub.start_position();
            while start < prev_end {
                start = sub.next_start_position();
            }
            if start == NO_MORE_POSITIONS {
                self.one_exhausted = true;
                return false;
            }
            self.match_width += start - prev_end;
            prev_end = sub.end_position();
        }
        self.match_end = prev_end;
        true
    }
}

impl UnorderedNear<'_> {
    /// First position of every sub, windowed by (start, end).
    fn start_window(&mut self) {
        self.window.clear();
        self.total_span_length = 0;
        self.max_end = -1;
        for i in 0..self.subs.len() {
            self.subs[i].next_start_position();
            self.window_push(i);
            let end = self.subs[i].end_position();
            if end > self.max_end {
                self.max_end = end;
            }
            self.total_span_length += end - self.subs[i].start_position();
        }
    }

    fn matches_in_doc(&mut self) -> bool {
        self.start_window();
        loop {
            if self.at_match() {
                self.at_first = true;
                return true;
            }
            if !self.advance_window() {
                return false;
            }
        }
    }

    fn next_start_position(&mut self) -> i32 {
        loop {
            if !self.advance_window() {
                return NO_MORE_POSITIONS;
            }
            if self.at_match() {
                return self.top_start();
            }
        }
    }

    /// Slides the window: advance the least-started sub and re-heap. `false` = exhausted.
    fn advance_window(&mut self) -> bool {
        let top = self.window[0];
        let old_len = self.subs[top].end_position() - self.subs[top].start_position();
        if self.subs[top].next_start_position() == NO_MORE_POSITIONS {
            return false;
        }
        self.total_span_length -= old_len;
        let end = self.subs[top].end_position();
        self.total_span_length += end - self.subs[top].start_position();
        if end > self.max_end {
            self.max_end = end;
        }
        self.window_sift_down(0);
        true
    }

    /// `maxEnd - minStart - Σ spanLength <= slop` (Lucene's `atMatch`).
    fn at_match(&self) -> bool {
        self.max_end - self.top_start() - self.total_span_length <= self.slop
    }

    fn top_start(&self) -> i32 {
        self.subs[self.window[0]].start_position()
    }

    fn window_less(&self, a: usize, b: usize) -> bool {
        let (sa, ea) = (self.subs[a].start_position(), self.subs[a].end_position());
        let (sb, eb) = (self.subs[b].start_position(), self.subs[b].end_position());
        if sa == sb { ea < eb } else { sa < sb }
    }

    fn window_push(&mut self, i: usize) {
        self.window.push(i);
        // Lucene PriorityQueue.upHeap: the new element rises only past strictly-less
        // parents, so tied elements keep insertion order underneath
        let mut c = self.window.len() - 1;
        let element = self.window[c];
        while c > 0 {
            let parent = (c - 1) / 2;
            if self.window_less(element, self.window[parent]) {
                self.window[c] = self.window[parent];
                c = parent;
            } else {
                break;
            }
        }
        self.window[c] = element;
    }

    fn window_sift_down(&mut self, mut i: usize) {
        loop {
            let (l, r) = (i * 2 + 1, i * 2 + 2);
            let mut smallest = i;
            if l < self.window.len() && self.window_less(self.window[l], self.window[smallest]) {
                smallest = l;
            }
            if r < self.window.len() && self.window_less(self.window[r], self.window[smallest]) {
                smallest = r;
            }
            if smallest == i {
                return;
            }
            self.window.swap(smallest, i);
            i = smallest;
        }
    }
}

impl OrSpans<'_> {
    fn next_start_position(&mut self) -> i32 {
        if self.filled {
            let top = self.position_queue[0];
            self.subs[top].next_start_position();
            self.queue_sift_down(0);
        } else {
            self.fill_queue();
            self.filled = true;
        }
        self.subs[self.position_queue[0]].start_position()
    }

    /// First position of every sub at the current doc (Lucene's `fillPositionQueue`).
    fn fill_queue(&mut self) {
        self.position_queue.clear();
        for i in 0..self.subs.len() {
            if self.subs[i].doc_id() == self.doc {
                self.subs[i].next_start_position();
                self.queue_push(i);
            }
        }
    }

    fn queue_less(&self, a: usize, b: usize) -> bool {
        let (sa, ea) = (self.subs[a].start_position(), self.subs[a].end_position());
        let (sb, eb) = (self.subs[b].start_position(), self.subs[b].end_position());
        if sa == sb { ea < eb } else { sa < sb }
    }

    fn queue_push(&mut self, i: usize) {
        self.position_queue.push(i);
        // Lucene PriorityQueue.upHeap: rise only past strictly-less parents
        let mut c = self.position_queue.len() - 1;
        let element = self.position_queue[c];
        while c > 0 {
            let parent = (c - 1) / 2;
            if self.queue_less(element, self.position_queue[parent]) {
                self.position_queue[c] = self.position_queue[parent];
                c = parent;
            } else {
                break;
            }
        }
        self.position_queue[c] = element;
    }

    fn queue_sift_down(&mut self, mut i: usize) {
        loop {
            let (l, r) = (i * 2 + 1, i * 2 + 2);
            let mut smallest = i;
            if l < self.position_queue.len()
                && self.queue_less(self.position_queue[l], self.position_queue[smallest])
            {
                smallest = l;
            }
            if r < self.position_queue.len()
                && self.queue_less(self.position_queue[r], self.position_queue[smallest])
            {
                smallest = r;
            }
            if smallest == i {
                return;
            }
            self.position_queue.swap(smallest, i);
            i = smallest;
        }
    }
}

impl FirstSpans<'_> {
    /// Advances the inner spans to the first match with `end <= limit` in this doc.
    fn matches_in_doc(&mut self) -> bool {
        loop {
            if self.inner.next_start_position() == NO_MORE_POSITIONS {
                return false;
            }
            let start = self.inner.start_position();
            if start >= self.end {
                // NO_MORE_IN_CURRENT_DOC: no later position can end within the limit
                return false;
            }
            if self.inner.end_position() <= self.end {
                self.at_first = true;
                return true;
            }
        }
    }

    fn next_start_position(&mut self) -> i32 {
        loop {
            if self.inner.next_start_position() == NO_MORE_POSITIONS {
                return NO_MORE_POSITIONS;
            }
            let start = self.inner.start_position();
            if start >= self.end {
                return NO_MORE_POSITIONS;
            }
            if self.inner.end_position() <= self.end {
                return start;
            }
        }
    }
}

// ---- scorer ----

/// Doc-at-a-time span scorer: the span frequency `Σ 1/(1 + width)` over the matches,
/// scored with the configured similarity like Lucene's `SpanScorer`.
pub(crate) struct SpanScorer<'a> {
    spans: Spans<'a>,
    sim: crate::search::searcher::SimWeight,
    norms: Option<&'a [u8]>,
    doc: i32,
    freq: f32,
}

impl<'a> SpanScorer<'a> {
    pub(crate) const fn new(
        spans: Spans<'a>,
        sim: crate::search::searcher::SimWeight,
        norms: Option<&'a [u8]>,
    ) -> Self {
        Self {
            spans,
            sim,
            norms,
            doc: -1,
            freq: 0.0,
        }
    }

    #[inline]
    fn norm(&self, doc: i32) -> u8 {
        self.norms.map_or(1, |n| n[doc as usize])
    }

    /// `Σ 1/(1 + width)` over the doc's matches, in start order. Lucene's `SpanScorer`
    /// computes the quotient as a double (`freq += 1.0 / (1.0 + width)`) and casts the
    /// widened accumulator back to float per step — mirrored here, since the float-only
    /// sum rounds differently on boundary cases.
    fn match_freq(&mut self) -> f32 {
        let mut freq = 0f32;
        while self.spans.next_start_position() != NO_MORE_POSITIONS {
            freq = (freq as f64 + 1.0 / (1.0 + self.spans.width() as f64)) as f32;
        }
        freq
    }
}

impl Scorer for SpanScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }

    fn next_doc(&mut self) -> i32 {
        let d = self.spans.next_doc();
        if d != NO_MORE_DOCS {
            self.freq = self.match_freq();
        }
        self.doc = d;
        d
    }

    fn advance(&mut self, target: i32) -> i32 {
        let d = self.spans.advance(target);
        if d != NO_MORE_DOCS {
            self.freq = self.match_freq();
        }
        self.doc = d;
        d
    }

    fn score(&mut self) -> f32 {
        self.sim.score(self.freq, self.norm(self.doc))
    }

    fn cost(&self) -> i64 {
        self.spans.cost()
    }
}

// ---- per-segment construction ----

/// Span scorer for one segment, or `None` when the field or a required term is absent.
///
/// # Errors
/// [`Error::IllegalArgument`](crate::Error::IllegalArgument) for a field indexed without
/// positions.
pub(crate) fn span_scorer<'a>(
    seg: &'a SegmentReader,
    field: &str,
    query: &SpanQuery,
    sim: Option<&crate::search::searcher::SimWeight>,
) -> crate::error::Result<Option<SpanScorer<'a>>> {
    let Some(info) = seg.field_infos().get(field) else {
        return Ok(None);
    };
    if info.index_options.is_indexed_without_positions() {
        return Err(crate::error::Error::IllegalArgument(format!(
            "field \"{field}\" was indexed without position data; cannot run a span query"
        )));
    }
    let Some(sim) = sim else {
        return Ok(None);
    };
    let Some(spans) = build_spans(seg, field, query) else {
        return Ok(None);
    };
    Ok(Some(SpanScorer::new(
        spans,
        sim.clone(),
        seg.norms(info.number),
    )))
}

/// Builds the segment's spans tree. Near clauses must all be present (a missing term
/// kills the near, like Lucene's null subspans); or clauses that are absent drop out.
fn build_spans<'a>(seg: &'a SegmentReader, field: &str, query: &SpanQuery) -> Option<Spans<'a>> {
    match query {
        SpanQuery::Term(t) => {
            let (info, meta) = seg.term_meta(field, t)?;
            Some(Spans::term(seg.postings(&info, &meta, true, false)))
        }
        SpanQuery::Or(clauses) => {
            let mut subs: Vec<Spans> = clauses
                .iter()
                .filter_map(|c| build_spans(seg, field, c))
                .collect();
            match subs.len() {
                0 => None,
                1 => subs.pop(),
                _ => Some(Spans::or(subs)),
            }
        }
        SpanQuery::Near {
            clauses,
            slop,
            in_order,
        } => {
            let mut subs: Vec<Spans> = Vec::with_capacity(clauses.len());
            for c in clauses {
                subs.push(build_spans(seg, field, c)?);
            }
            match subs.len() {
                0 => None,
                1 => Some(subs.swap_remove(0)),
                _ if *in_order => Some(Spans::ordered_near(subs, *slop)),
                _ => Some(Spans::unordered_near(subs, *slop)),
            }
        }
        SpanQuery::First { matches, end } => {
            let inner = build_spans(seg, field, matches)?;
            Some(Spans::first(inner, *end))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::WhitespaceAnalyzer;
    use crate::document::{FieldType, Store};
    use crate::index::OpenMode;
    use crate::search::query::{BooleanQuery, Occur, Query};
    use crate::{DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig};

    const DOCS: [&str; 8] = [
        "the quick brown fox jumps over the lazy dog", // 0
        "quick brown quick brown fox",                 // 1
        "brown quick fox",                             // 2
        "quick brown brown quick fox",                 // 3
        "a quick very very brown fox",                 // 4
        "brown fox quick",                             // 5
        "quick jumps over the lazy brown dog",         // 6
        "nothing relevant here",                       // 7
    ];

    fn open() -> (tempfile::TempDir, IndexSearcher) {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(
            dir.path(),
            IndexWriterConfig::new(WhitespaceAnalyzer)
                .ram_buffer_size_mb(8)
                .open_mode(OpenMode::Create),
        )
        .unwrap();
        for d in DOCS {
            w.add_document(&Document::new().with(Field::text("body", d, Store::Yes)))
                .unwrap();
        }
        w.force_merge(1).unwrap();
        w.close().unwrap();
        let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
        (dir, s)
    }

    /// Matching docs as a sorted set (span scores vary by doc, so hit order does too).
    fn docs(s: &IndexSearcher, q: &Query) -> Vec<u32> {
        let mut docs: Vec<u32> = s
            .search(q, 10)
            .unwrap()
            .score_docs
            .iter()
            .map(|h| h.doc)
            .collect();
        docs.sort_unstable();
        docs
    }

    fn t(w: &str) -> SpanQuery {
        SpanQuery::term(w)
    }

    #[test]
    fn ordered_near_slop_zero_is_exact_phrase() {
        let (_dir, s) = open();
        let q = SpanQuery::near(vec![t("quick"), t("brown")], 0, true).build("body");
        assert_eq!(docs(&s, &q), vec![0, 1, 3]); // "quick brown" adjacent
    }

    #[test]
    fn ordered_near_slop_admits_gaps() {
        let (_dir, s) = open();
        assert_eq!(
            docs(
                &s,
                &SpanQuery::near(vec![t("quick"), t("brown")], 1, true).build("body")
            ),
            vec![0, 1, 3]
        );
        // doc 4 "quick very very brown" is two gaps
        assert_eq!(
            docs(
                &s,
                &SpanQuery::near(vec![t("quick"), t("brown")], 2, true).build("body")
            ),
            vec![0, 1, 3, 4]
        );
        // doc 6 "quick jumps over the lazy brown" is four
        assert_eq!(
            docs(
                &s,
                &SpanQuery::near(vec![t("quick"), t("brown")], 4, true).build("body")
            ),
            vec![0, 1, 3, 4, 6]
        );
    }

    #[test]
    fn ordered_near_requires_clause_order() {
        let (_dir, s) = open();
        // docs 2/5 are "brown quick": ordered near [quick, brown] must not match
        let q = SpanQuery::near(vec![t("quick"), t("brown")], 2, true).build("body");
        let got = docs(&s, &q);
        assert!(!got.contains(&2));
        assert!(!got.contains(&5));
        let unordered = SpanQuery::near(vec![t("quick"), t("brown")], 0, false).build("body");
        assert_eq!(docs(&s, &unordered), vec![0, 1, 2, 3]);
    }

    #[test]
    fn unordered_near_matches_reversed_clause_order() {
        let (_dir, s) = open();
        // doc 5 "brown fox quick": near [quick, brown] unordered needs slop >= 1
        let tight = SpanQuery::near(vec![t("quick"), t("brown")], 0, false).build("body");
        assert!(!docs(&s, &tight).contains(&5));
        let loose = SpanQuery::near(vec![t("quick"), t("brown")], 2, false).build("body");
        assert!(docs(&s, &loose).contains(&5));
    }

    #[test]
    fn repeated_term_matches_within_slop() {
        let (_dir, s) = open();
        // doc 1 quicks at 0, 2 (one gap); doc 3 quicks at 0, 3 (two gaps)
        assert_eq!(
            docs(
                &s,
                &SpanQuery::near(vec![t("quick"), t("quick")], 0, true).build("body")
            ),
            Vec::<u32>::new()
        );
        assert_eq!(
            docs(
                &s,
                &SpanQuery::near(vec![t("quick"), t("quick")], 2, true).build("body")
            ),
            vec![1, 3]
        );
    }

    #[test]
    fn span_or_is_the_union() {
        let (_dir, s) = open();
        let q = SpanQuery::or(vec![t("dog"), t("relevant")]).build("body");
        assert_eq!(docs(&s, &q), vec![0, 6, 7]);
    }

    #[test]
    fn span_first_bounds_the_end_position() {
        let (_dir, s) = open();
        // doc 4's first "brown" is at position 4 (end 5) — beyond the first-3 limit
        assert_eq!(
            docs(&s, &SpanQuery::first(t("brown"), 3).build("body")),
            vec![0, 1, 2, 3, 5]
        );
        assert_eq!(
            docs(&s, &SpanQuery::first(t("brown"), 5).build("body")),
            vec![0, 1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn nested_near_over_near() {
        let (_dir, s) = open();
        let inner = SpanQuery::near(vec![t("quick"), t("brown")], 0, true);
        let q = SpanQuery::near(vec![inner, t("fox")], 0, true).build("body");
        assert_eq!(docs(&s, &q), vec![0, 1]);
        let inner2 = SpanQuery::near(vec![t("quick"), t("brown")], 0, true);
        let q2 = SpanQuery::near(vec![inner2, t("fox")], 2, true).build("body");
        assert_eq!(docs(&s, &q2), vec![0, 1, 3]);
    }

    #[test]
    fn missing_near_term_matches_nothing_or_drops_out() {
        let (_dir, s) = open();
        let q = SpanQuery::near(vec![t("quick"), t("zebra")], 1, true).build("body");
        assert_eq!(docs(&s, &q), Vec::<u32>::new());
        // an or clause whose term is absent still matches on the others
        let q2 = SpanQuery::or(vec![t("zebra"), t("dog")]).build("body");
        assert_eq!(docs(&s, &q2), vec![0, 6]);
    }

    #[test]
    fn rewrite_simplifies_single_clauses_and_empties() {
        assert_eq!(
            SpanQuery::near(vec![t("quick")], 5, true)
                .build("body")
                .rewrite(),
            Query::Span {
                field: "body".into(),
                query: SpanQuery::Term(b"quick".to_vec()),
            }
        );
        assert_eq!(
            SpanQuery::or(vec![SpanQuery::near(vec![], 1, true)])
                .build("body")
                .rewrite(),
            Query::MatchNone
        );
        assert_eq!(
            SpanQuery::Or(vec![]).build("body").rewrite(),
            Query::MatchNone
        );
        // nested single clauses collapse outward
        assert_eq!(
            SpanQuery::near(vec![SpanQuery::or(vec![t("a"), t("b")]), t("c")], 1, true)
                .build("f")
                .rewrite(),
            SpanQuery::near(vec![SpanQuery::or(vec![t("a"), t("b")]), t("c")], 1, true).build("f")
        );
    }

    #[test]
    fn spans_score_by_match_frequency() {
        let (_dir, s) = open();
        // docs 1 and 3 both have 5 tokens (same norm); doc 1 holds two "quick brown"
        // matches, doc 3 one — the frequency must be the only score difference
        let q = SpanQuery::near(vec![t("quick"), t("brown")], 0, true).build("body");
        let hits = s.search(&q, 10).unwrap();
        let by_doc: std::collections::HashMap<u32, f32> =
            hits.score_docs.iter().map(|h| (h.doc, h.score)).collect();
        let two = by_doc[&1];
        let one = by_doc[&3];
        assert!(two > one, "freq 2 ({two}) should beat freq 1 ({one})");
    }

    #[test]
    fn span_in_boolean_query() {
        let (_dir, s) = open();
        let q = BooleanQuery::new()
            .clause(
                SpanQuery::near(vec![t("quick"), t("brown")], 0, true).build("body"),
                Occur::Must,
            )
            .clause(Query::term("body", "fox"), Occur::MustNot)
            .build();
        assert_eq!(docs(&s, &q), Vec::<u32>::new()); // every quick-brown doc has fox
        let q2 = BooleanQuery::new()
            .clause(
                SpanQuery::near(vec![t("quick"), t("brown")], 0, true).build("body"),
                Occur::Must,
            )
            .clause(Query::term("body", "nothing"), Occur::Should)
            .minimum_should_match(0)
            .build();
        assert_eq!(docs(&s, &q2), vec![0, 1, 3]);
    }

    #[test]
    fn span_on_field_without_positions_errors() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(
            dir.path(),
            IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )
        .unwrap();
        w.add_document(&Document::new().with(Field::new("body", "irrelevant", FieldType::STRING)))
            .unwrap();
        w.commit().unwrap();
        w.close().unwrap();
        let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
        let q = SpanQuery::term("body").build("body");
        assert!(s.search(&q, 10).is_err());
    }

    #[test]
    fn leaf_terms_are_distinct_in_order() {
        let q = SpanQuery::near(
            vec![t("b"), SpanQuery::or(vec![t("a"), t("b"), t("c")]), t("a")],
            1,
            true,
        );
        assert_eq!(
            q.leaf_terms(),
            vec![b"b".to_vec(), b"a".to_vec(), b"c".to_vec()]
        );
    }
}
