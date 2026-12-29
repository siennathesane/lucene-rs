//! Doc-at-a-time scorers for the general query shapes (Lucene's `ConjunctionScorer`,
//! `DisjunctionSumScorer`, `ReqExclScorer`, `ReqOptSumScorer`, `PhraseScorer` with an
//! `ExactPhraseMatcher`). These score every match; the specialized bulk scorers in `bulk.rs`
//! cover the common pure-term shapes with dynamic pruning.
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
use crate::index::LiveDocs;
use crate::search::collector::TopScoreDocCollector;
use crate::search::term_scorer::TermScorer;

pub trait Scorer {
    fn doc_id(&self) -> i32;
    fn next_doc(&mut self) -> i32;
    /// First match at or after `target` (`target` > current doc).
    fn advance(&mut self, target: i32) -> i32;
    /// First match at or after `target`, walking forward — for short hops the
    /// sequential decode beats the block-skip machinery.
    fn advance_sequential(&mut self, target: i32) -> i32 {
        let mut d = self.doc_id();
        while d < target {
            d = self.next_doc();
            if d == NO_MORE_DOCS {
                return NO_MORE_DOCS;
            }
        }
        d
    }
    fn score(&mut self) -> f32;
    fn cost(&self) -> i64;
}

impl Scorer for TermScorer<'_> {
    fn doc_id(&self) -> i32 {
        TermScorer::doc_id(self)
    }
    fn next_doc(&mut self) -> i32 {
        self.pe.next_doc()
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.pe.advance(target)
    }
    fn score(&mut self) -> f32 {
        TermScorer::score(self)
    }
    fn cost(&self) -> i64 {
        TermScorer::cost(self)
    }
}

pub type BoxScorer<'a> = Box<dyn Scorer + 'a>;

pub struct RangeScorer {
    docs: std::vec::IntoIter<u32>,
    doc: i32,
    score: f32,
    cost: i64,
}

impl RangeScorer {
    pub fn new(docs: Vec<u32>, score: f32) -> Self {
        let cost = i64::try_from(docs.len()).unwrap_or(i64::MAX);
        Self {
            docs: docs.into_iter(),
            doc: -1,
            score,
            cost,
        }
    }
}

impl Scorer for RangeScorer {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.doc = self
            .docs
            .next()
            .and_then(|d| i32::try_from(d).ok())
            .unwrap_or(NO_MORE_DOCS);
        self.doc
    }
    fn advance(&mut self, target: i32) -> i32 {
        while self.doc < target {
            self.next_doc();
        }
        self.doc
    }
    fn score(&mut self) -> f32 {
        self.score
    }
    fn cost(&self) -> i64 {
        self.cost
    }
}

/// All sub-scorers match. Scores are summed in a double over the scoring clauses.
pub struct ConjunctionScorer<'a> {
    subs: Vec<(BoxScorer<'a>, bool)>, // (scorer, contributes to score), cheapest first
    doc: i32,
}

impl<'a> ConjunctionScorer<'a> {
    pub fn new(mut subs: Vec<(BoxScorer<'a>, bool)>) -> Self {
        subs.sort_by_key(|(s, _)| s.cost());
        ConjunctionScorer { subs, doc: -1 }
    }
    fn do_next(&mut self, mut doc: i32) -> i32 {
        'outer: loop {
            if doc == NO_MORE_DOCS {
                self.doc = NO_MORE_DOCS;
                return doc;
            }
            for i in 1..self.subs.len() {
                let s = &mut self.subs[i].0;
                let mut d = s.doc_id();
                if d < doc {
                    d = s.advance(doc);
                }
                if d > doc {
                    doc = self.subs[0].0.advance(d);
                    continue 'outer;
                }
            }
            self.doc = doc;
            return doc;
        }
    }
}

impl Scorer for ConjunctionScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        let d = self.subs[0].0.next_doc();
        self.do_next(d)
    }
    fn advance(&mut self, target: i32) -> i32 {
        let d = self.subs[0].0.advance(target);
        self.do_next(d)
    }
    fn score(&mut self) -> f32 {
        let mut sum = 0f64;
        for (s, scoring) in &mut self.subs {
            if *scoring {
                sum += s.score() as f64;
            }
        }
        sum as f32
    }
    fn cost(&self) -> i64 {
        self.subs[0].0.cost()
    }
}

/// At least `min_match` sub-scorers match; scores of matching subs are summed in a double.
pub struct DisjunctionScorer<'a> {
    subs: Vec<BoxScorer<'a>>,
    min_match: usize,
    doc: i32,
}

impl<'a> DisjunctionScorer<'a> {
    pub fn new(subs: Vec<BoxScorer<'a>>, min_match: usize) -> Self {
        DisjunctionScorer {
            subs,
            min_match: min_match.max(1),
            doc: -1,
        }
    }
}

impl Scorer for DisjunctionScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.advance(self.doc + 1)
    }
    fn advance(&mut self, mut target: i32) -> i32 {
        loop {
            let mut min = NO_MORE_DOCS;
            for s in &mut self.subs {
                let mut d = s.doc_id();
                if d < target {
                    d = s.advance(target);
                }
                min = min.min(d);
            }
            if min == NO_MORE_DOCS {
                self.doc = NO_MORE_DOCS;
                return min;
            }
            let n = self.subs.iter().filter(|s| s.doc_id() == min).count();
            if n >= self.min_match {
                self.doc = min;
                return min;
            }
            target = min + 1;
        }
    }
    fn score(&mut self) -> f32 {
        let doc = self.doc;
        let mut sum = 0f64;
        for s in &mut self.subs {
            if s.doc_id() == doc {
                sum += s.score() as f64;
            }
        }
        sum as f32
    }
    fn cost(&self) -> i64 {
        self.subs.iter().map(|s| s.cost()).sum()
    }
}

/// Lucene's `DisjunctionMaxScorer`: the union of the disjuncts; a document
/// scores the maximum sub score plus `tie_breaker` times every other sub
/// score (a tied maximum leaves only the last one in full).
pub struct DisjunctionMaxScorer<'a> {
    subs: Vec<BoxScorer<'a>>,
    tie_breaker: f32,
    doc: i32,
}

impl<'a> DisjunctionMaxScorer<'a> {
    pub const fn new(subs: Vec<BoxScorer<'a>>, tie_breaker: f32) -> Self {
        Self {
            subs,
            tie_breaker,
            doc: -1,
        }
    }
}

impl Scorer for DisjunctionMaxScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.advance(self.doc.saturating_add(1))
    }
    fn advance(&mut self, target: i32) -> i32 {
        let mut min = NO_MORE_DOCS;
        for s in &mut self.subs {
            let mut d = s.doc_id();
            if d < target {
                d = s.advance(target);
            }
            min = min.min(d);
        }
        self.doc = min;
        min
    }
    // the arithmetic stays Lucene's double-rounding shape — mul_add would fuse
    // the tie-breaker product and diverge bit-for-bit from the Java scorer
    #[allow(clippy::suboptimal_flops)]
    fn score(&mut self) -> f32 {
        // Lucene's DisjunctionMaxScorer, one pass: the running maximum stays
        // out of the sum, and every displaced or lower score lands in it —
        // tied maxima leave only the last one in full, earlier ties carry the
        // tie breaker
        let doc = self.doc;
        let mut score_max = 0f32;
        let mut other_sum = 0f64;
        for s in &mut self.subs {
            if s.doc_id() == doc {
                let sub = s.score();
                if sub >= score_max {
                    other_sum += f64::from(score_max);
                    score_max = sub;
                } else {
                    other_sum += f64::from(sub);
                }
            }
        }
        (f64::from(score_max) + other_sum * f64::from(self.tie_breaker)) as f32
    }
    fn cost(&self) -> i64 {
        self.subs.iter().map(|s| s.cost()).sum()
    }
}

pub struct ReqExclScorer<'a> {
    req: BoxScorer<'a>,
    excl: BoxScorer<'a>,
}

impl<'a> ReqExclScorer<'a> {
    pub fn new(req: BoxScorer<'a>, excl: BoxScorer<'a>) -> Self {
        ReqExclScorer { req, excl }
    }
    fn skip_excluded(&mut self, mut doc: i32) -> i32 {
        while doc != NO_MORE_DOCS {
            let mut e = self.excl.doc_id();
            if e < doc {
                e = self.excl.advance(doc);
            }
            if e != doc {
                return doc;
            }
            doc = self.req.next_doc();
        }
        doc
    }
}

impl Scorer for ReqExclScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.req.doc_id()
    }
    fn next_doc(&mut self) -> i32 {
        let d = self.req.next_doc();
        self.skip_excluded(d)
    }
    fn advance(&mut self, target: i32) -> i32 {
        let d = self.req.advance(target);
        self.skip_excluded(d)
    }
    fn score(&mut self) -> f32 {
        self.req.score()
    }
    fn cost(&self) -> i64 {
        self.req.cost()
    }
}

/// Matches of `req`; adds the score of `opt` where it also matches.
pub struct ReqOptScorer<'a> {
    req: BoxScorer<'a>,
    opt: BoxScorer<'a>,
}

impl<'a> ReqOptScorer<'a> {
    pub fn new(req: BoxScorer<'a>, opt: BoxScorer<'a>) -> Self {
        ReqOptScorer { req, opt }
    }
}

impl Scorer for ReqOptScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.req.doc_id()
    }
    fn next_doc(&mut self) -> i32 {
        self.req.next_doc()
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.req.advance(target)
    }
    fn score(&mut self) -> f32 {
        let doc = self.req.doc_id();
        let mut score = self.req.score() as f64;
        let mut o = self.opt.doc_id();
        if o < doc {
            o = self.opt.advance(doc);
        }
        if o == doc {
            score += self.opt.score() as f64;
        }
        score as f32
    }
    fn cost(&self) -> i64 {
        self.req.cost()
    }
}

/// Every document (Lucene's `MatchAllDocsQuery`), constant score.
pub struct MatchAllScorer {
    doc: i32,
    max_doc: i32,
    score: f32,
}

impl MatchAllScorer {
    pub const fn new(max_doc: u32, score: f32) -> Self {
        Self {
            doc: -1,
            max_doc: max_doc as i32,
            score,
        }
    }
}

impl Scorer for MatchAllScorer {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.advance(self.doc + 1)
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.doc = if target >= self.max_doc {
            NO_MORE_DOCS
        } else {
            target
        };
        self.doc
    }
    fn score(&mut self) -> f32 {
        self.score
    }
    fn cost(&self) -> i64 {
        self.max_doc as i64
    }
}

/// The inner scorer's matches with a constant score.
pub struct ConstantScorer<'a> {
    inner: BoxScorer<'a>,
    score: f32,
}

impl<'a> ConstantScorer<'a> {
    pub fn new(inner: BoxScorer<'a>, score: f32) -> Self {
        ConstantScorer { inner, score }
    }
}

impl Scorer for ConstantScorer<'_> {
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
        self.score
    }
    fn cost(&self) -> i64 {
        self.inner.cost()
    }
}

/// Lucene's `SynonymQuery.SynonymScorer`: the union of the synonym terms'
/// postings; a document's frequency is the sum of the boosted per-term
/// frequencies, scored as one pseudo-term (df = max of the terms' dfs).
pub struct SynonymScorer<'a> {
    postings: Vec<(Box<PostingsEnum<'a>>, f32)>,
    sim: crate::search::searcher::SimWeight,
    norms: Option<&'a [u8]>,
    doc: i32,
}

impl<'a> SynonymScorer<'a> {
    pub const fn new(
        postings: Vec<(Box<PostingsEnum<'a>>, f32)>,
        sim: crate::search::searcher::SimWeight,
        norms: Option<&'a [u8]>,
    ) -> Self {
        Self {
            postings,
            sim,
            norms,
            doc: -1,
        }
    }

    fn norm(&self, doc: i32) -> u8 {
        self.norms.map_or(1, |n| n[doc as usize])
    }

    /// Advance every posting to `target` and return the smallest doc reached.
    fn sync(&mut self, target: i32) -> i32 {
        let mut min = NO_MORE_DOCS;
        for (p, _) in &mut self.postings {
            if p.doc_id() < target {
                p.advance(target);
            }
            min = min.min(p.doc_id());
        }
        min
    }
}

impl SynonymScorer<'_> {
    /// Block-max top-k: per impact block, the union's maximum possible
    /// frequency is the sum of the members' boosted block maxima, scored with
    /// the most favorable norm; blocks whose bound cannot reach the
    /// collector's competitive threshold are skipped whole (Lucene's
    /// `SynonymScorer` + merged `ImpactsSource`).
    pub fn score_top_k(
        &mut self,
        c: &mut crate::search::collector::TopScoreDocCollector,
        live: Option<&crate::index::live_docs::LiveDocs>,
    ) {
        if !matches!(self.sim, crate::search::searcher::SimWeight::Bm25(_)) {
            loop {
                self.doc = self.sync(self.doc.saturating_add(1));
                if self.doc == NO_MORE_DOCS {
                    return;
                }
                if live.is_none_or(|l| l.get(self.doc as u32)) {
                    c.collect(self.doc, self.score());
                }
            }
        }
        let mut doc = self.sync(0);
        while doc != NO_MORE_DOCS {
            let min_comp = c.min_competitive_score;
            let block_up_to = self
                .postings
                .iter()
                .map(|(p, _)| p.doc_id_up_to(0))
                .max()
                .unwrap_or(NO_MORE_DOCS);
            if min_comp > 0.0 {
                let mut bound_freq = 0f32;
                for (p, boost) in &self.postings {
                    if p.doc_id() <= block_up_to {
                        bound_freq = boost.mul_add(p.max_freq_up_to(0) as f32, bound_freq);
                    }
                }
                if self.sim.score(bound_freq, 1) < min_comp {
                    if block_up_to == NO_MORE_DOCS {
                        return;
                    }
                    doc = self.sync(block_up_to.saturating_add(1));
                    continue;
                }
            }
            // score every union doc inside the current block
            while doc <= block_up_to && doc != NO_MORE_DOCS {
                if live.is_none_or(|l| l.get(doc as u32)) {
                    self.doc = doc;
                    c.collect(doc, self.score());
                }
                doc = self.sync(doc.saturating_add(1));
            }
        }
    }
}

impl Scorer for SynonymScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        let target = self.doc.saturating_add(1);
        self.doc = self.sync(target);
        self.doc
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.doc = self.sync(target.max(self.doc.saturating_add(1)));
        self.doc
    }
    fn score(&mut self) -> f32 {
        let mut freq = 0f32;
        for (p, boost) in &mut self.postings {
            if p.doc_id() == self.doc {
                freq = boost.mul_add(p.freq() as f32, freq);
            }
        }
        self.sim.score(freq, self.norm(self.doc))
    }
    fn cost(&self) -> i64 {
        self.postings.iter().map(|(p, _)| p.cost()).sum::<i64>()
    }
}

/// One phrase slot: its postings (a term enum or a slot union), the slot's
/// query position and its term set (repeat detection).
pub type PhraseSlot<'a> = (Box<dyn PhrasePostings + Send + 'a>, i32, Vec<Vec<u8>>);

/// The postings surface the phrase scorer drives: a single term's enum or a
/// slot union over several alternatives (Lucene's `MultiPhraseQuery`
/// `UnionPostingsEnum`).
pub trait PhrasePostings: Send {
    fn doc_id(&self) -> i32;
    fn next_doc(&mut self) -> i32;
    fn advance(&mut self, target: i32) -> i32;
    fn freq(&mut self) -> u32;
    fn next_position(&mut self) -> u32;
    fn cost(&self) -> i64;
    fn doc_id_up_to(&self, level: usize) -> i32;
    /// The block's maximum score contribution (impact bounds). Slot unions
    /// carry Lucene's dummy impacts: an infinite bound disables the pruning.
    fn max_impact_x(&self, level: usize, norm_inverse: &[f32; 256]) -> f32;
}

impl PhrasePostings for PostingsEnum<'_> {
    fn doc_id(&self) -> i32 {
        PostingsEnum::doc_id(self)
    }
    fn next_doc(&mut self) -> i32 {
        PostingsEnum::next_doc(self)
    }
    fn advance(&mut self, target: i32) -> i32 {
        PostingsEnum::advance(self, target)
    }
    fn freq(&mut self) -> u32 {
        PostingsEnum::freq(self)
    }
    fn next_position(&mut self) -> u32 {
        PostingsEnum::next_position(self)
    }
    fn cost(&self) -> i64 {
        PostingsEnum::cost(self)
    }
    fn doc_id_up_to(&self, level: usize) -> i32 {
        PostingsEnum::doc_id_up_to(self, level)
    }
    fn max_impact_x(&self, level: usize, norm_inverse: &[f32; 256]) -> f32 {
        PostingsEnum::max_impact_x(self, level, norm_inverse)
    }
}

/// The union of one phrase slot's alternatives: documents merge ascending and
/// the positions of a doc merge sorted, duplicates kept — Lucene's
/// `UnionPostingsEnum` (freq = merged position count, cost = sum).
pub struct UnionPostings<'a> {
    subs: Vec<Box<dyn PhrasePostings + Send + 'a>>,
    cost: i64,
    doc: i32,
    pos_doc: i32,
    pos_queue: Vec<u32>,
    pos_idx: usize,
}

impl<'a> UnionPostings<'a> {
    pub fn new(subs: Vec<Box<dyn PhrasePostings + Send + 'a>>) -> Self {
        let cost = subs.iter().map(|s| s.cost()).sum();
        Self {
            subs,
            cost,
            doc: -1,
            pos_doc: -2,
            pos_queue: Vec::new(),
            pos_idx: 0,
        }
    }

    fn fill_positions(&mut self) {
        self.pos_queue.clear();
        for s in &mut self.subs {
            if s.doc_id() == self.doc {
                let f = s.freq();
                for _ in 0..f {
                    self.pos_queue.push(s.next_position());
                }
            }
        }
        self.pos_queue.sort_unstable();
        self.pos_idx = 0;
        self.pos_doc = self.doc;
    }
}

impl PhrasePostings for UnionPostings<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.advance(self.doc.saturating_add(1))
    }
    fn advance(&mut self, target: i32) -> i32 {
        let mut min = NO_MORE_DOCS;
        for s in &mut self.subs {
            let mut d = s.doc_id();
            if d < target {
                d = s.advance(target);
            }
            min = min.min(d);
        }
        self.doc = min;
        min
    }
    fn freq(&mut self) -> u32 {
        if self.pos_doc != self.doc {
            self.fill_positions();
        }
        u32::try_from(self.pos_queue.len() - self.pos_idx).unwrap_or(u32::MAX)
    }
    fn next_position(&mut self) -> u32 {
        if self.pos_doc != self.doc {
            self.fill_positions();
        }
        let v = self.pos_queue.get(self.pos_idx).copied().unwrap_or(0);
        self.pos_idx += 1;
        v
    }
    fn cost(&self) -> i64 {
        self.cost
    }
    fn doc_id_up_to(&self, level: usize) -> i32 {
        self.subs
            .iter()
            .map(|s| s.doc_id_up_to(level))
            .min()
            .unwrap_or(NO_MORE_DOCS)
    }
    fn max_impact_x(&self, _level: usize, _norm_inverse: &[f32; 256]) -> f32 {
        f32::INFINITY
    }
}

/// Exact phrase: a conjunction over the terms' postings, confirmed by position matching.
/// The phrase frequency (number of match start positions) is scored with BM25 using the sum
/// of the terms' idf, like Lucene.
// the matcher state mirrors Lucene's SloppyPhraseMatcher one-to-one; its
// boolean flags (positioned/has_rpts/checked_rpts/has_multi_term_rpts) are the
// ported machine's phases
#[allow(clippy::struct_excessive_bools)]
pub struct PhraseScorer<'a> {
    /// (postings, query position), cheapest first
    postings: Vec<PhraseSlot<'a>>,
    sim: crate::search::searcher::SimWeight,
    norms: Option<&'a [u8]>,
    doc: i32,
    freq: u32,
    order: Vec<(u32, usize)>,
    cands: Vec<i32>,
    next: Vec<i32>,
    /// Slop > 0 switches matching to Lucene's `SloppyPhraseMatcher`.
    slop: u32,
    /// Sloppy phrase frequency (sum of 1/(1+matchLength) over matches) for the current doc.
    sloppy_freq: f32,
    /// Term sets per query position (repeat detection: slots sharing a term).
    terms: Vec<Vec<Vec<u8>>>,
    /// Sloppy state: current position per query ordinal, and positions left in the doc.
    slop_pos: Vec<i32>,
    slop_left: Vec<u32>,
    ord_heap: Vec<usize>,
    slop_end: i32,
    match_length: i32,
    positioned: bool,
    checked_rpts: bool,
    has_rpts: bool,
    /// a repeat group's members carry multi-term (slot-union) postings — the
    /// grouping and the initial advancement then follow Lucene's
    /// `fixRepeatedMultiTerm` shape instead of the position-equality shortcut
    has_multi_term_rpts: bool,
    rpt_group: Vec<i32>,
    rpt_ind: Vec<usize>,
    rpt_groups: Vec<Vec<usize>>,
}

impl<'a> PhraseScorer<'a> {
    pub fn new(
        mut postings: Vec<PhraseSlot<'a>>,
        sim: crate::search::searcher::SimWeight,
        norms: Option<&'a [u8]>,
        slop: u32,
    ) -> Self {
        postings.sort_by_key(|(p, _, _)| p.cost());
        let terms: Vec<Vec<Vec<u8>>> = postings.iter().map(|(_, _, t)| t.clone()).collect();
        let n = postings.len();
        PhraseScorer {
            postings,
            sim,
            norms,
            doc: -1,
            freq: 0,
            order: Vec::with_capacity(n),
            cands: Vec::new(),
            next: Vec::new(),
            slop,
            sloppy_freq: 0.0,
            terms,
            slop_pos: vec![0; n],
            slop_left: vec![0; n],
            ord_heap: Vec::with_capacity(n),
            slop_end: i32::MIN,
            match_length: i32::MAX,
            positioned: false,
            checked_rpts: false,
            has_rpts: false,
            has_multi_term_rpts: false,
            rpt_group: vec![-1; n],
            rpt_ind: vec![0; n],
            rpt_groups: Vec::new(),
        }
    }

    fn conjunction(&mut self, mut doc: i32) -> i32 {
        'outer: loop {
            if doc == NO_MORE_DOCS {
                return doc;
            }
            for i in 1..self.postings.len() {
                let p = &mut self.postings[i].0;
                let mut d = p.doc_id();
                if d < doc {
                    d = p.advance(doc);
                }
                if d > doc {
                    doc = self.postings[0].0.advance(d);
                    continue 'outer;
                }
            }
            return doc;
        }
    }

    /// Number of positions p such that every term i occurs at p + `offset_i`.
    fn phrase_freq(&mut self) -> u32 {
        // Intersect relative positions (position - query offset), rarest term in this doc
        // first, reading each other term's positions only as far as the candidates go and
        // stopping as soon as no candidate is left. Unread positions are skipped lazily by
        // the postings enum.
        let mut order = std::mem::take(&mut self.order);
        order.clear();
        order.extend(
            self.postings
                .iter_mut()
                .enumerate()
                .map(|(i, (p, _, _))| (p.freq(), i)),
        );
        order.sort_unstable();
        let mut cands = std::mem::take(&mut self.cands);
        let mut next = std::mem::take(&mut self.next);
        cands.clear();
        let mut terms = order.iter();
        if let Some(&(freq, i)) = terms.next() {
            let (p, off, _) = &mut self.postings[i];
            for _ in 0..freq {
                cands.push(p.next_position() as i32 - *off);
            }
        }
        for &(freq, i) in terms {
            if cands.is_empty() {
                break;
            }
            let (p, off, _) = &mut self.postings[i];
            next.clear();
            let mut c = 0;
            for _ in 0..freq {
                let pos = p.next_position() as i32 - *off;
                while c < cands.len() && cands[c] < pos {
                    c += 1;
                }
                if c == cands.len() {
                    break;
                }
                if cands[c] == pos {
                    next.push(pos);
                    c += 1;
                }
            }
            std::mem::swap(&mut cands, &mut next);
        }
        let freq = cands.len() as u32;
        self.order = order;
        self.cands = cands;
        self.next = next;
        freq
    }

    #[inline]
    fn norm(&self, doc: i32) -> u8 {
        self.norms.map_or(1, |n| n[doc as usize])
    }

    /// Top-k scoring with dynamic pruning (the role of Lucene's phrase impacts): once the
    /// collector has a competitive threshold, skips blocks whose best possible phrase score,
    /// bounded by each term's block impacts (phrase freq <= term freq), cannot compete, and
    /// skips reading positions for docs whose smallest term freq cannot compete. The impact
    /// bounds are BM25-specific — other similarities walk the plain conjunction loop.
    pub fn score_top_k(&mut self, c: &mut TopScoreDocCollector, live: Option<&LiveDocs>) {
        if !matches!(self.sim, crate::search::searcher::SimWeight::Bm25(_)) {
            let mut doc = self.postings[0].0.next_doc();
            loop {
                doc = self.conjunction(doc);
                if doc == NO_MORE_DOCS {
                    return;
                }
                if live.is_none_or(|l| l.get(doc as u32)) {
                    let f = if self.slop == 0 {
                        self.phrase_freq() as f32
                    } else {
                        self.sloppy_freq()
                    };
                    if f > 0.0 {
                        c.collect(doc, self.sim.score(f, self.norm(doc)));
                    }
                }
                doc = self.postings[0].0.next_doc();
            }
        }
        let Some(bm25) = self.sim.as_bm25().cloned() else {
            return;
        };
        let norm_inv = bm25.norm_inverses();
        let mut block_up_to = -1;
        let mut block_bound = f32::INFINITY;
        let mut doc = self.postings[0].0.next_doc();
        loop {
            doc = self.conjunction(doc);
            if doc == NO_MORE_DOCS {
                return;
            }
            let min_comp = c.min_competitive_score;
            if min_comp > 0.0 {
                if doc > block_up_to {
                    // all enums sit on `doc`, so their current blocks bound (doc, up_to]
                    block_up_to = NO_MORE_DOCS;
                    block_bound = f32::INFINITY;
                    for (pe, _, _) in &self.postings {
                        block_up_to = block_up_to.min(pe.doc_id_up_to(0));
                        let x = pe.max_impact_x(0, norm_inv);
                        block_bound = block_bound.min(bm25.score_x(x));
                    }
                }
                if block_bound < min_comp {
                    if block_up_to == NO_MORE_DOCS {
                        return;
                    }
                    doc = self.postings[0].0.advance(block_up_to + 1);
                    continue;
                }
                let min_freq = self
                    .postings
                    .iter_mut()
                    .map(|(pe, _, _)| pe.freq())
                    .min()
                    .unwrap_or(0);
                if self.sim.score(min_freq as f32, self.norm(doc)) < min_comp {
                    doc = self.postings[0].0.next_doc();
                    continue;
                }
            }
            if live.is_none_or(|l| l.get(doc as u32)) {
                if self.slop == 0 {
                    let f = self.phrase_freq();
                    if f > 0 {
                        c.collect(doc, self.sim.score(f as f32, self.norm(doc)));
                    }
                } else {
                    // term freqs remain an upper bound on the sloppy freq, so the block
                    // pruning above stays valid (Lucene uses dummy impacts instead)
                    let f = self.sloppy_freq();
                    if f > 0.0 {
                        c.collect(doc, self.sim.score(f, self.norm(doc)));
                    }
                }
            }
            doc = self.postings[0].0.next_doc();
        }
    }

    fn confirm(&mut self, mut doc: i32) -> i32 {
        loop {
            doc = self.conjunction(doc);
            if doc == NO_MORE_DOCS {
                self.doc = doc;
                return doc;
            }
            if self.slop == 0 {
                let f = self.phrase_freq();
                if f > 0 {
                    self.freq = f;
                    self.doc = doc;
                    return doc;
                }
            } else {
                let f = self.sloppy_freq();
                if f > 0.0 {
                    self.sloppy_freq = f;
                    self.doc = doc;
                    return doc;
                }
            }
            doc = self.postings[0].0.next_doc();
        }
    }

    /// Lucene's `SloppyPhraseMatcher`, driven per candidate document: initialize the
    /// phrase positions (resolving repeat groups), then accumulate `1 / (1 + matchLength)`
    /// per sloppy match.
    fn sloppy_freq(&mut self) -> f32 {
        self.positioned = self.init_positions();
        self.match_length = i32::MAX;
        let first = self.next_match();
        if !first {
            return 0.0;
        }
        let mut freq = self.sloppy_weight();
        while self.next_match() {
            freq += self.sloppy_weight();
        }
        freq
    }

    fn sloppy_weight(&self) -> f32 {
        1.0 / (1.0 + self.match_length as f32)
    }

    /// Lucene's `initPhrasePositions`.
    fn init_positions(&mut self) -> bool {
        self.slop_end = i32::MIN;
        // per-doc position budgets
        for (i, (p, _, _)) in self.postings.iter_mut().enumerate() {
            self.slop_pos[i] = 0;
            self.slop_left[i] = p.freq();
        }
        if self.checked_rpts && !self.has_rpts {
            self.init_simple();
            return true;
        }
        if self.checked_rpts {
            return self.init_complex();
        }
        self.init_first_time()
    }

    /// No repeats: place every term on its first position and heap them.
    fn init_simple(&mut self) {
        self.ord_heap.clear();
        for ord in 0..self.postings.len() {
            self.step_position(ord);
            if self.slop_pos[ord] > self.slop_end {
                self.slop_end = self.slop_pos[ord];
            }
            self.heap_add(ord);
        }
    }

    /// Repeats: place first positions, disambiguate the repeat groups, then heap.
    fn init_complex(&mut self) -> bool {
        for ord in 0..self.postings.len() {
            self.step_position(ord);
        }
        if !self.advance_repeat_groups() {
            return false;
        }
        self.fill_queue();
        true
    }

    fn fill_queue(&mut self) {
        self.ord_heap.clear();
        for ord in 0..self.postings.len() {
            if self.slop_pos[ord] > self.slop_end {
                self.slop_end = self.slop_pos[ord];
            }
            self.heap_add(ord);
        }
    }

    /// Consumes one position of `ord`, storing `position - query offset` (Lucene's
    /// `PhrasePositions.nextPosition`: an exact phrase then has all pps equal).
    fn step_position(&mut self, ord: usize) -> bool {
        if self.slop_left[ord] == 0 {
            return false;
        }
        self.slop_left[ord] -= 1;
        let off = self.postings[ord].1;
        let (p, _, _) = &mut self.postings[ord];
        self.slop_pos[ord] = i32::try_from(p.next_position())
            .unwrap_or(i32::MAX)
            .saturating_sub(off);
        true
    }

    /// Lucene's `advancePP`: consume a position and grow `end`.
    fn advance_pp(&mut self, ord: usize) -> bool {
        if !self.step_position(ord) {
            return false;
        }
        if self.slop_pos[ord] > self.slop_end {
            self.slop_end = self.slop_pos[ord];
        }
        true
    }

    /// Min-heap of ords by (position, ordinal) — Lucene's `PhraseQueue`.
    fn heap_less(&self, a: usize, b: usize) -> bool {
        (self.slop_pos[a], a) < (self.slop_pos[b], b)
    }

    fn heap_add(&mut self, ord: usize) {
        self.ord_heap.push(ord);
        let mut i = self.ord_heap.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.heap_less(self.ord_heap[parent], self.ord_heap[i]) {
                break;
            }
            self.ord_heap.swap(parent, i);
            i = parent;
        }
    }

    fn heap_pop(&mut self) -> usize {
        let last = self.ord_heap.len() - 1;
        self.ord_heap.swap(0, last);
        let ord = self.ord_heap.pop().unwrap_or(0);
        let mut i = 0;
        loop {
            let (l, r) = (i * 2 + 1, i * 2 + 2);
            let mut smallest = i;
            if l < self.ord_heap.len() && self.heap_less(self.ord_heap[l], self.ord_heap[smallest])
            {
                smallest = l;
            }
            if r < self.ord_heap.len() && self.heap_less(self.ord_heap[r], self.ord_heap[smallest])
            {
                smallest = r;
            }
            if smallest == i {
                break;
            }
            self.ord_heap.swap(smallest, i);
            i = smallest;
        }
        ord
    }

    fn heap_top_pos(&self) -> i32 {
        self.slop_pos[*self.ord_heap.first().unwrap_or(&0)]
    }

    /// Actual doc position of a query ordinal (position + query offset): Lucene's `tpPos`.
    fn tp_pos(&self, ord: usize) -> i32 {
        self.slop_pos[ord] + self.postings[ord].1
    }

    /// Lucene's `nextMatch`: advance the least-positioned term while minimizing the match
    /// length (`end - position`); a match is any state with length <= slop.
    fn next_match(&mut self) -> bool {
        if !self.positioned {
            return false;
        }
        let mut pp = self.heap_pop();
        self.match_length = self.slop_end - self.slop_pos[pp];
        let mut next = self.heap_top_pos();
        loop {
            if !self.advance_pp(pp) {
                self.positioned = false;
                return self.match_length <= i32::try_from(self.slop).unwrap_or(i32::MAX);
            }
            if self.has_rpts && !self.advance_rpts(pp) {
                self.positioned = false;
                return self.match_length <= i32::try_from(self.slop).unwrap_or(i32::MAX);
            }
            if self.slop_pos[pp] > next {
                // done minimizing the current match length
                self.heap_add(pp);
                if self.match_length <= i32::try_from(self.slop).unwrap_or(i32::MAX) {
                    return true;
                }
                pp = self.heap_pop();
                next = self.heap_top_pos();
                self.match_length = self.slop_end - self.slop_pos[pp];
            } else {
                let ml2 = self.slop_end - self.slop_pos[pp];
                if ml2 < self.match_length {
                    self.match_length = ml2;
                }
            }
        }
    }

    /// Lucene's `advanceRpts`: after `pp` moved, resolve collisions inside its repeat
    /// group by advancing the lesser of the two, re-queuing displaced members.
    fn advance_rpts(&mut self, pp: usize) -> bool {
        if self.rpt_group[pp] < 0 {
            return true;
        }
        let group = self.rpt_group[pp] as usize;
        let mut bits: Vec<bool> = vec![false; self.rpt_groups[group].len()];
        let k0 = self.rpt_ind[pp];
        let mut cur = pp;
        while let Some(k) = self.collide(cur) {
            cur = self.lesser(cur, self.rpt_groups[group][k]);
            if !self.advance_pp(cur) {
                return false;
            }
            if k != k0 {
                bits[k] = true;
            }
        }
        // re-queue the displaced members after all collisions are resolved
        let mut stack: Vec<usize> = Vec::new();
        while bits.iter().any(|b| *b) {
            let pp2 = self.heap_pop();
            stack.push(pp2);
            let g = self.rpt_group[pp2];
            if g >= 0 {
                let ind = self.rpt_ind[pp2];
                if ind < bits.len() && bits[ind] {
                    bits[ind] = false;
                }
            }
        }
        for &pp2 in stack.iter().rev() {
            self.heap_add(pp2);
        }
        true
    }

    fn lesser(&self, a: usize, b: usize) -> usize {
        if self.slop_pos[a] < self.slop_pos[b]
            || (self.slop_pos[a] == self.slop_pos[b] && self.postings[a].1 < self.postings[b].1)
        {
            a
        } else {
            b
        }
    }

    /// Index within `pp`'s repeat group of a member at the same `tpPos`, or `None`.
    fn collide(&self, pp: usize) -> Option<usize> {
        let tp = self.tp_pos(pp);
        let group = &self.rpt_groups[self.rpt_group[pp] as usize];
        for (ind, &other) in group.iter().enumerate() {
            if other != pp && self.tp_pos(other) == tp {
                return Some(ind);
            }
        }
        None
    }

    /// Lucene's `initFirstTime`: detect repeat groups from term bytes, then place and
    /// disambiguate them.
    // one arm per repeat shape: the term-id scan, the multi-term bitset
    // grouping and the single-term position grouping read as one unit
    #[allow(clippy::too_many_lines)]
    fn init_first_time(&mut self) -> bool {
        self.checked_rpts = true;
        // Lucene's `placeFirstPositions`: the repeat detection reads actual positions
        for ord in 0..self.postings.len() {
            self.step_position(ord);
        }
        // repeating terms (>= 2 query positions carrying them), with the
        // insertion-ordered ids Lucene's `repeatingTerms` builds
        let mut tcnt: std::collections::HashMap<&[u8], u32> = std::collections::HashMap::new();
        for set in &self.terms {
            for t in set {
                *tcnt.entry(t.as_slice()).or_insert(0) += 1;
            }
        }
        let mut tord: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
        let mut tlist: Vec<&[u8]> = Vec::new();
        for set in &self.terms {
            for t in set {
                if tcnt[t.as_slice()] >= 2 && !tord.contains_key(t.as_slice()) {
                    tord.insert(t.as_slice(), tlist.len());
                    tlist.push(t.as_slice());
                }
            }
        }
        let repeating: Vec<bool> = self
            .terms
            .iter()
            .map(|set| set.iter().any(|t| tord.contains_key(t.as_slice())))
            .collect();
        self.has_rpts = repeating.iter().any(|x| *x);
        // Lucene's `repeatingPPs`: a member with more than one term makes the
        // multi-term machinery mandatory
        self.has_multi_term_rpts = self
            .terms
            .iter()
            .zip(repeating.iter())
            .any(|(set, r)| *r && set.len() > 1);
        if self.has_rpts {
            let groups: Vec<Vec<usize>> = if self.has_multi_term_rpts {
                // Lucene's multi-term `gatherRptGroups`: connected components of
                // the ords' repeating-term bitsets — term sharing groups, never
                // first-doc positions (hidden collisions: {A,B} vs {B,C} share
                // nothing on the first placements)
                let words = tlist.len().div_ceil(64);
                let mut bb: Vec<Vec<u64>> = Vec::new();
                for (ord, r) in repeating.iter().enumerate() {
                    if !*r {
                        continue;
                    }
                    let mut bits = vec![0u64; words];
                    for t in &self.terms[ord] {
                        if let Some(&idx) = tord.get(t.as_slice()) {
                            bits[idx / 64] |= 1 << (idx % 64);
                        }
                    }
                    bb.push(bits);
                }
                // `unionTermGroups`: merge intersecting bitsets until disjoint
                let mut i = 0;
                while i + 1 < bb.len() {
                    let mut j = i + 1;
                    while j < bb.len() {
                        let hit = {
                            let (a, b) = (&bb[i], &bb[j]);
                            a.iter().zip(b).any(|(x, y)| x & y != 0)
                        };
                        if hit {
                            let (a, b) = bb.split_at_mut(j);
                            for (x, y) in a[i].iter_mut().zip(&b[0]) {
                                *x |= y;
                            }
                            bb.remove(j);
                        } else {
                            j += 1;
                        }
                    }
                    i += 1;
                }
                // `termGroups`: each repeating term maps to its group
                let mut tg: std::collections::HashMap<&[u8], usize> =
                    std::collections::HashMap::new();
                for (g, bits) in bb.iter().enumerate() {
                    for (idx, t) in tlist.iter().enumerate() {
                        if bits[idx / 64] & (1 << (idx % 64)) != 0 {
                            tg.insert(t, g);
                        }
                    }
                }
                let num_groups = bb.len();
                let mut tmp: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
                for (ord, r) in repeating.iter().enumerate() {
                    if !*r {
                        continue;
                    }
                    // the bitsets are term-disjoint, so every repeating term of
                    // one ord lands in the same group
                    for t in &self.terms[ord] {
                        if let Some(&g) = tg.get(t.as_slice()) {
                            self.rpt_group[ord] = g as i32;
                            tmp[g].push(ord);
                            break;
                        }
                    }
                }
                tmp
            } else {
                // single-term postings: group by their actual position in the
                // first doc (Lucene's `gatherRptGroups` without multi-terms)
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for i in 0..self.postings.len() {
                    if !repeating[i] || self.rpt_group[i] >= 0 {
                        continue;
                    }
                    let tp = self.tp_pos(i);
                    for j in repeating[i + 1..]
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| **r)
                        .map(|(k, _)| k + i + 1)
                    {
                        if self.rpt_group[j] >= 0
                            || self.postings[j].1 == self.postings[i].1
                            || self.tp_pos(j) != tp
                        {
                            continue;
                        }
                        let g = if self.rpt_group[i] < 0 {
                            let g = groups.len() as i32;
                            self.rpt_group[i] = g;
                            groups.push(vec![i]);
                            g
                        } else {
                            self.rpt_group[i]
                        };
                        self.rpt_group[j] = g;
                        groups[g as usize].push(j);
                    }
                }
                groups
            };
            // sort each group by query offset and record indexes (Lucene's `sortRptGroups`)
            let mut groups = groups;
            for g in &mut groups {
                g.sort_by_key(|&ord| self.postings[ord].1);
                for (ind, &ord) in g.iter().enumerate() {
                    self.rpt_ind[ord] = ind;
                }
            }
            self.rpt_groups = groups;
            if !self.advance_repeat_groups() {
                return false;
            }
        }
        self.fill_queue();
        true
    }

    /// Lucene's `advanceRepeatGroups` (single-term postings): the j-th member of a group
    /// advances j times so group members start on distinct positions.
    fn advance_repeat_groups(&mut self) -> bool {
        for rg in self.rpt_groups.clone() {
            if self.has_multi_term_rpts {
                // multi-term repeats: members may not collide at all — resolve
                // collisions by advancing the lesser member until clean
                // (Lucene's multi-term `advanceRepeatGroups`)
                let mut i = 0usize;
                while i < rg.len() {
                    let mut incr = 1usize;
                    let pp = rg[i];
                    while let Some(k) = self.collide(pp) {
                        let pp2 = self.lesser(pp, rg[k]);
                        if !self.advance_pp(pp2) {
                            return false;
                        }
                        if self.rpt_ind[pp2] < i {
                            // a displaced member sits before i: redo this slot
                            incr = 0;
                            break;
                        }
                    }
                    i += incr;
                }
            } else {
                // no multi-term repeats: the j-th member advances j times so
                // the members start on distinct positions
                for member in rg.iter().skip(1) {
                    for _ in 0..self.rpt_ind[*member] {
                        if !self.step_position(*member) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

/// Doc-at-a-time scorer over any [`SimWeight`](crate::search::searcher::SimWeight) —
/// the non-BM25 similarities skip the block-max fast paths and score per document.
pub struct SimTermScorer<'a> {
    pe: Box<PostingsEnum<'a>>,
    weight: crate::search::searcher::SimWeight,
    norms: Option<&'a [u8]>,
    doc: i32,
}

impl<'a> SimTermScorer<'a> {
    pub(crate) const fn new(
        pe: Box<PostingsEnum<'a>>,
        weight: crate::search::searcher::SimWeight,
        norms: Option<&'a [u8]>,
    ) -> Self {
        Self {
            pe,
            weight,
            norms,
            doc: -1,
        }
    }
}

impl Scorer for SimTermScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        self.doc = self.pe.next_doc();
        self.doc
    }
    fn advance(&mut self, target: i32) -> i32 {
        self.doc = self.pe.advance(target);
        self.doc
    }
    fn score(&mut self) -> f32 {
        let norm = self.norms.map_or(1, |n| n[self.doc as usize]);
        self.weight.score(self.pe.freq() as f32, norm)
    }
    fn cost(&self) -> i64 {
        self.pe.cost()
    }
}

impl Scorer for PhraseScorer<'_> {
    fn doc_id(&self) -> i32 {
        self.doc
    }
    fn next_doc(&mut self) -> i32 {
        let d = self.postings[0].0.next_doc();
        self.confirm(d)
    }
    fn advance(&mut self, target: i32) -> i32 {
        let d = self.postings[0].0.advance(target);
        self.confirm(d)
    }
    fn score(&mut self) -> f32 {
        let freq = if self.slop == 0 {
            self.freq as f32
        } else {
            self.sloppy_freq
        };
        self.sim.score(freq, self.norm(self.doc))
    }
    fn cost(&self) -> i64 {
        self.postings[0].0.cost()
    }
}
