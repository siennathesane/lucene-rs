//! Randomized end-to-end test: index random documents across many segments (flushes + merges),
//! then check every query shape against a brute-force BM25 reference computed from the raw
//! tokens. The reference shares only the BM25 formula (`Bm25`), which is checked against
//! Apache Lucene separately by the benchmark harness.

// The reference model is plain float/integer math over small synthetic data, and failures should
// panic loudly, so the numeric and unwrap lints are relaxed for this file only.
#![allow(
    clippy::suboptimal_flops,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::panic
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::{LogMergePolicy, Term};
use lucene_rs::search::TotalHitsRelation;
use lucene_rs::sim::{Bm25, int_to_byte4};
use lucene_rs::*;
use std::cmp::Ordering;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    const fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Skewed pick so some words are common and some rare.
    fn word(&mut self) -> String {
        let r = self.below(1000) as f64 / 1000.0;
        format!("w{}", (r * r * r * 40.0) as usize)
    }
}

#[derive(Clone)]
struct RefDoc {
    body: Vec<String>,
    tags: Vec<String>,
    /// Multi-valued numeric doc values (stored ascending, as the engine keeps them).
    dv_n: Vec<i64>,
    /// Multi-valued keyword doc values.
    dv_kw: Vec<String>,
    /// Single optional binary doc value.
    dv_bin: Option<Vec<u8>>,
    /// Indexed numeric points (no doc values), multi-valued.
    pt: Vec<i64>,
}

fn field_tokens<'a>(d: &'a RefDoc, field: &str) -> &'a [String] {
    if field == "body" { &d.body } else { &d.tags }
}

/// Whether point value `v` falls inside a query range.
const fn point_in_range(
    v: i64,
    lower: &std::ops::Bound<i64>,
    upper: &std::ops::Bound<i64>,
) -> bool {
    let lo_ok = match lower {
        std::ops::Bound::Included(lo) => v >= *lo,
        std::ops::Bound::Excluded(lo) => v > *lo,
        std::ops::Bound::Unbounded => true,
    };
    let hi_ok = match upper {
        std::ops::Bound::Included(hi) => v <= *hi,
        std::ops::Bound::Excluded(hi) => v < *hi,
        std::ops::Bound::Unbounded => true,
    };
    lo_ok && hi_ok
}

/// The sort key the engine should read for `field` under `selector`.
fn selector_value(field: &str, d: &RefDoc, selector: Selector) -> Option<SortValue> {
    let mut values: Vec<SortValue> = match field {
        "n" => d.dv_n.iter().map(|v| SortValue::I64(*v)).collect(),
        _ => d
            .dv_kw
            .iter()
            .map(|s| SortValue::Keyword(s.clone()))
            .collect(),
    };
    values.sort_unstable_by(SortValue::compare);
    match (values.is_empty(), selector) {
        (true, _) => None,
        (_, Selector::Max) => values.last().cloned(),
        (_, Selector::Min) => values.first().cloned(),
    }
}

/// What the reference knows about the index (no deletions: stats are exact).
struct Reference {
    docs: Vec<RefDoc>,
    df: HashMap<(String, String), u64>,
    /// field -> (docs with the field, total tokens; for docs-only `tags`, the sum of doc freqs)
    field_stats: HashMap<String, (u64, u64)>,
}

impl Reference {
    fn new(docs: Vec<RefDoc>) -> Self {
        let mut df = HashMap::new();
        let mut field_stats: HashMap<String, (u64, u64)> = HashMap::new();
        for d in &docs {
            for (field, toks) in [("body", &d.body), ("tags", &d.tags)] {
                let mut uniq: Vec<&String> = toks.iter().collect();
                uniq.sort();
                uniq.dedup();
                for t in &uniq {
                    *df.entry((field.to_string(), (*t).clone())).or_default() += 1;
                }
                let e = field_stats.entry(field.to_string()).or_default();
                if !toks.is_empty() {
                    e.0 += 1;
                }
                e.1 += if field == "tags" {
                    uniq.len() as u64
                } else {
                    toks.len() as u64
                };
            }
        }
        Self {
            docs,
            df,
            field_stats,
        }
    }

    fn stats(&self, field: &str) -> (u64, u64) {
        self.field_stats.get(field).copied().unwrap_or_default()
    }
    fn df(&self, field: &str, t: &str) -> u64 {
        self.df
            .get(&(field.to_string(), t.to_string()))
            .copied()
            .unwrap_or(0)
    }
    /// Score of one query on one doc, `None` if it does not match.
    #[allow(clippy::too_many_lines)] // one arm per query shape
    fn score(&self, q: &Query, d: &RefDoc, boost: f32) -> Option<f64> {
        match q {
            // This reference corpus contains text fields plus doc-value columns and
            // point fields; F64 ranges and N-dimensional point boxes are
            // exercised in numeric_search.rs / the points reader suite.
            Query::F64Range { .. }
            | Query::PointBox { .. }
            | Query::LatLonBox { .. }
            | Query::LatLonDistance { .. }
            | Query::Intervals { .. }
            | Query::FunctionScore(_)
            | Query::FunctionRange(_)
            | Query::MatchNone
            | Query::MatchNoDocs
            | Query::MultiPhrase(_)
            | Query::SoftDeleted => None,
            Query::I64Range {
                field,
                lower,
                upper,
            } => {
                if field != "p" {
                    return None;
                }
                d.pt.iter()
                    .copied()
                    .any(|v| point_in_range(v, lower, upper))
                    .then(|| f64::from(boost))
            }
            Query::FieldExists { field } => {
                let has = match field.as_str() {
                    "n" => !d.dv_n.is_empty(),
                    "kw" => !d.dv_kw.is_empty(),
                    "bin" => d.dv_bin.is_some(),
                    _ => false,
                };
                has.then(|| f64::from(boost))
            }
            Query::Wildcard { .. }
            | Query::Fuzzy { .. }
            | Query::Regexp { .. }
            | Query::Prefix { .. } => {
                // multi-term queries match constant-score over the matched TERMS — the
                // brute-force model has no term dictionary, so these are exercised by the
                // Lucene-diffed benchmark harness instead
                None
            }
            Query::Knn { .. } => {
                // approximate nearest neighbors have no brute-force model here either;
                // covered by tests/vector_recall.rs and the knn gate
                None
            }
            Query::Term(term) => {
                let field = term.field.as_str();
                let text = term.text().unwrap();
                let toks = field_tokens(d, field);
                let freq = toks.iter().filter(|x| *x == text).count();
                if freq == 0 {
                    return None;
                }
                let (doc_count, ttf) = self.stats(field);
                // tags: docs only, no norms -> freq 1, norm 1
                if field == "tags" {
                    let sim = Bm25::for_term(boost, self.df(field, text), doc_count, ttf);
                    return Some(f64::from(sim.score(1.0, 1)));
                }
                let sim = Bm25::for_term(boost, self.df(field, text), doc_count, ttf);
                Some(f64::from(
                    sim.score(freq as f32, int_to_byte4(toks.len() as u32)),
                ))
            }
            Query::Boost(inner, b) => self.score(inner, d, boost * b),
            Query::ConstantScore(inner) => self.score(inner, d, 0.0).map(|_| f64::from(boost)),
            Query::MatchAll => Some(f64::from(boost)),
            Query::TermRange {
                field,
                lower,
                upper,
                include_lower,
                include_upper,
            } => {
                let in_range = |t: &[u8]| {
                    if let Some(l) = lower {
                        let c = t.cmp(l);
                        if c == std::cmp::Ordering::Less
                            || (c == std::cmp::Ordering::Equal && !include_lower)
                        {
                            return false;
                        }
                    }
                    if let Some(u) = upper {
                        let c = t.cmp(u);
                        if c == std::cmp::Ordering::Greater
                            || (c == std::cmp::Ordering::Equal && !include_upper)
                        {
                            return false;
                        }
                    }
                    true
                };
                field_tokens(d, field)
                    .iter()
                    .any(|tok| in_range(tok.as_bytes()))
                    .then(|| f64::from(boost))
            }
            Query::TermInSet { field, terms } => field_tokens(d, field)
                .iter()
                .any(|tok| terms.iter().any(|t| t.as_slice() == tok.as_bytes()))
                .then(|| f64::from(boost)),
            Query::DisjunctionMax(dq) => {
                // Lucene's one-pass combination: the running maximum stays out
                // of the sum; displaced and lower scores carry the tie breaker
                let mut matched = false;
                let mut score_max = 0f64;
                let mut other_sum = 0f64;
                for q in &dq.disjuncts {
                    let Some(sc) = self.score(q, d, boost) else {
                        continue;
                    };
                    matched = true;
                    if sc >= score_max {
                        other_sum += score_max;
                        score_max = sc;
                    } else {
                        other_sum += sc;
                    }
                }
                if !matched {
                    return None;
                }
                Some(f64::from(
                    (score_max + other_sum * f64::from(dq.tie_breaker)) as f32,
                ))
            }
            Query::Synonym(s) => {
                // the pseudo-term: df = max of the terms' dfs, freq = sum of the
                // boosted per-term frequencies (BM25 over the pseudo stats)
                let toks = field_tokens(d, &s.field);
                let mut freq = 0f32;
                let mut max_df = 0u64;
                for (t, b) in &s.terms {
                    let tf = toks.iter().filter(|x| x.as_bytes() == t.as_slice()).count() as u32;
                    freq = b.mul_add(tf as f32, freq);
                    max_df = max_df.max(self.df(&s.field, std::str::from_utf8(t).unwrap()));
                }
                if freq <= 0.0 || max_df == 0 {
                    return None;
                }
                let (doc_count, ttf) = self.stats(&s.field);
                let sim = Bm25::new(
                    boost,
                    lucene_rs::sim::idf(max_df, doc_count),
                    lucene_rs::sim::avg_field_length(ttf, doc_count),
                );
                Some(f64::from(sim.score(freq, int_to_byte4(toks.len() as u32))))
            }
            Query::NGramPhrase { phrase, .. } => {
                // the engine rewrites the n-gram phrase to its phrase; the match
                // set and scores are identical
                self.score(&Query::Phrase(phrase.clone()), d, boost)
            }
            Query::Phrase(p) => {
                let toks = field_tokens(d, &p.field);
                let mut freq = 0;
                for start in 0..toks.len() {
                    if p.terms.iter().all(|(t, off)| {
                        toks.get(start + *off as usize)
                            .is_some_and(|x| x.as_bytes() == t.as_slice())
                    }) {
                        freq += 1;
                    }
                }
                if freq == 0 {
                    return None;
                }
                let (doc_count, ttf) = self.stats(&p.field);
                let idf = lucene_rs::sim::idf_sum(p.terms.iter().map(|(t, _)| {
                    lucene_rs::sim::idf(
                        self.df(&p.field, std::str::from_utf8(t).unwrap()),
                        doc_count,
                    )
                }));
                let sim = Bm25::new(boost, idf, lucene_rs::sim::avg_field_length(ttf, doc_count));
                Some(f64::from(
                    sim.score(freq as f32, int_to_byte4(toks.len() as u32)),
                ))
            }
            Query::Span { field, query } => {
                let toks = field_tokens(d, field);
                let matches = span_matches(query, toks);
                if matches.is_empty() {
                    return None;
                }
                let (doc_count, ttf) = self.stats(field);
                let idf = lucene_rs::sim::idf_sum(query.leaf_terms().iter().map(|t| {
                    lucene_rs::sim::idf(self.df(field, std::str::from_utf8(t).unwrap()), doc_count)
                }));
                let sim = Bm25::new(boost, idf, lucene_rs::sim::avg_field_length(ttf, doc_count));
                // the span frequency: Σ 1/(1 + width) in match order
                let freq: f32 = matches.iter().map(|m| 1f32 / (1f32 + m.width as f32)).sum();
                Some(f64::from(sim.score(freq, int_to_byte4(toks.len() as u32))))
            }
            Query::Boolean(b) => self.boolean_score(b, d, boost),
        }
    }

    /// Boolean combination: required clauses must match, should clauses sum, must-not
    /// clauses veto.
    fn boolean_score(
        &self,
        b: &lucene_rs::search::BooleanQuery,
        d: &RefDoc,
        boost: f32,
    ) -> Option<f64> {
        let mut score = 0f64;
        let mut should_matches = 0;
        let mut has_required = false;
        for (cq, occur) in &b.clauses {
            let s = self.score(
                cq,
                d,
                if matches!(occur, Occur::Must | Occur::Should) {
                    boost
                } else {
                    0.0
                },
            );
            match occur {
                Occur::Must => {
                    has_required = true;
                    score += s?;
                }
                Occur::Filter => {
                    has_required = true;
                    s?;
                }
                Occur::MustNot => {
                    if s.is_some() {
                        return None;
                    }
                }
                Occur::Should => {
                    if let Some(s) = s {
                        score += s;
                        should_matches += 1;
                    }
                }
            }
        }
        let need = if has_required {
            b.minimum_should_match
        } else {
            b.minimum_should_match.max(1)
        };
        (should_matches >= need).then_some(score)
    }
}

fn random_query(rng: &mut Rng, depth: u32) -> Query {
    let term = |rng: &mut Rng| {
        if rng.below(6) == 0 {
            Query::term("tags", format!("t{}", rng.below(8)))
        } else {
            Query::term("body", rng.word())
        }
    };
    match rng.below(if depth > 1 { 9 } else { 12 }) {
        8 => random_span(rng, depth).build("body"),
        0 | 1 => term(rng),
        2 => {
            let n = 2 + rng.below(3);
            (0..n)
                .fold(BooleanQuery::new(), |b, _| b.should(term(rng)))
                .build()
        }
        3 => {
            let n = 2 + rng.below(2);
            (0..n)
                .fold(BooleanQuery::new(), |b, _| b.must(term(rng)))
                .build()
        }
        4 => {
            let mut p = PhraseQuery::new("body");
            for _ in 0..2 + rng.below(2) {
                p = p.term(rng.word());
            }
            p.build()
        }
        5 => term(rng).boost(0.5 + rng.below(4) as f32),
        6 => Query::field_exists(["n", "kw", "bin"][rng.below(3)]),
        7 => {
            let lo = i64::try_from(rng.below(201)).unwrap() - 100;
            let hi = lo + i64::try_from(rng.below(50)).unwrap();
            let (lower, upper) = match rng.below(4) {
                0 => (std::ops::Bound::Included(lo), std::ops::Bound::Included(hi)),
                1 => (std::ops::Bound::Included(lo), std::ops::Bound::Excluded(hi)),
                2 => (std::ops::Bound::Excluded(lo), std::ops::Bound::Included(hi)),
                _ => (std::ops::Bound::Excluded(lo), std::ops::Bound::Excluded(hi)),
            };
            Query::I64Range {
                field: "p".into(),
                lower,
                upper,
            }
        }
        _ => {
            let mut b = BooleanQuery::new();
            for _ in 0..=rng.below(4) {
                let occur = [
                    Occur::Must,
                    Occur::Should,
                    Occur::Should,
                    Occur::MustNot,
                    Occur::Filter,
                ][rng.below(5)];
                b = b.clause(random_query(rng, depth + 1), occur);
            }
            if rng.below(4) == 0 {
                b = b.minimum_should_match(1 + rng.below(2));
            }
            match rng.below(8) {
                0 => b.build().constant_score(),
                1 => BooleanQuery::new()
                    .must(Query::MatchAll)
                    .must_not(term(rng))
                    .build(),
                _ => b.build(),
            }
        }
    }
}

/// Random span trees over the body field (terms, or, near with slop/ordering, first).
fn random_span(rng: &mut Rng, depth: u32) -> lucene_rs::search::SpanQuery {
    use lucene_rs::search::SpanQuery;
    match rng.below(if depth > 1 { 4 } else { 5 }) {
        0 => SpanQuery::term(rng.word()),
        1 => {
            let n = 2 + rng.below(3);
            let mut clauses = Vec::with_capacity(n);
            for _ in 0..n {
                clauses.push(SpanQuery::term(rng.word()));
            }
            SpanQuery::or(clauses)
        }
        2 => {
            let n = 2 + rng.below(2);
            let slop = rng.below(4) as u32;
            let in_order = rng.below(2) == 0;
            let mut clauses = Vec::with_capacity(n);
            for _ in 0..n {
                clauses.push(SpanQuery::term(rng.word()));
            }
            SpanQuery::near(clauses, slop, in_order)
        }
        _ => {
            let end = 2 + rng.below(6) as u32;
            SpanQuery::first(SpanQuery::term(rng.word()), end)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SpanMatch {
    start: i64,
    end: i64,
    width: i64,
}

/// Brute-force span matching over raw tokens, mirroring the engine's span enumeration
/// (Lucene's NearSpansOrdered/NearSpansUnordered/SpanOrQuery emit orders).
fn span_matches(q: &lucene_rs::search::SpanQuery, toks: &[String]) -> Vec<SpanMatch> {
    use lucene_rs::search::SpanQuery;
    match q {
        SpanQuery::Term(t) => {
            let text = std::str::from_utf8(t).unwrap();
            (0..toks.len())
                .filter(|&p| toks[p] == text)
                .map(|p| SpanMatch {
                    start: p as i64,
                    end: p as i64 + 1,
                    width: 0,
                })
                .collect()
        }
        SpanQuery::Or(clauses) => {
            let mut all: Vec<SpanMatch> =
                clauses.iter().flat_map(|c| span_matches(c, toks)).collect();
            all.sort_by_key(|m| (m.start, m.end));
            all
        }
        SpanQuery::Near {
            clauses,
            slop,
            in_order,
        } => {
            let sub: Vec<Vec<SpanMatch>> = clauses.iter().map(|c| span_matches(c, toks)).collect();
            if sub.iter().any(Vec::is_empty) {
                return Vec::new();
            }
            if *in_order {
                ordered_near_matches(&sub, *slop)
            } else {
                unordered_near_matches(&sub, *slop)
            }
        }
        SpanQuery::First { matches, end } => span_matches(matches, toks)
            .into_iter()
            .filter(|m| m.end <= i64::from(*end))
            .collect(),
    }
}

/// Lucene's `NearSpansOrdered`: the lead iterates its matches; every other clause
/// advances monotonically to at least the previous end; `width` sums the gaps.
fn ordered_near_matches(sub: &[Vec<SpanMatch>], slop: u32) -> Vec<SpanMatch> {
    let mut cur = vec![0usize; sub.len()];
    let mut out = Vec::new();
    for i in 0..sub[0].len() {
        cur[0] = i;
        let lead = sub[0][i];
        let mut prev_end = lead.end;
        let mut width = 0i64;
        for j in 1..sub.len() {
            let list = &sub[j];
            let mut k = cur[j];
            while k < list.len() && list[k].start < prev_end {
                k += 1;
            }
            if k == list.len() {
                return out; // oneExhaustedInCurrentDoc: no further matches in this doc
            }
            cur[j] = k;
            width += list[k].start - prev_end;
            prev_end = list[k].end;
        }
        if width <= i64::from(slop) {
            out.push(SpanMatch {
                start: lead.start,
                end: prev_end,
                width,
            });
        }
    }
    out
}

/// Lucene's `NearSpansUnordered`: a window over every clause's current match, sliding at
/// the least (start, end); a match whenever `maxEnd - minStart - ΣspanLength <= slop`.
fn unordered_near_matches(sub: &[Vec<SpanMatch>], slop: u32) -> Vec<SpanMatch> {
    let mut cur = vec![0usize; sub.len()];
    let mut window: Vec<SpanMatch> = sub.iter().map(|l| l[0]).collect();
    let mut out = Vec::new();
    loop {
        let total: i64 = window.iter().map(|m| m.end - m.start).sum();
        let max_end = window.iter().map(|m| m.end).max().unwrap();
        let min_idx = window
            .iter()
            .enumerate()
            .min_by_key(|(_, m)| (m.start, m.end))
            .map(|(i, _)| i)
            .unwrap();
        if max_end - window[min_idx].start - total <= i64::from(slop) {
            out.push(SpanMatch {
                start: window[min_idx].start,
                end: max_end,
                width: max_end - window[min_idx].start,
            });
        }
        cur[min_idx] += 1;
        if cur[min_idx] >= sub[min_idx].len() {
            return out; // the least-started clause exhausted: window done
        }
        window[min_idx] = sub[min_idx][cur[min_idx]];
    }
}

fn build_index(dir: &std::path::Path, docs: &[RefDoc], rng: &mut Rng) {
    let config = IndexWriterConfig::new(WhitespaceAnalyzer)
        .max_buffered_docs(97)
        .merge_policy(lucene_rs::index::merge::MergePolicy::Log(LogMergePolicy {
            merge_factor: 4,
            min_merge_docs: 50,
            max_merge_docs: u32::MAX,
        }));
    let w = IndexWriter::open(dir, config).unwrap();
    for (i, d) in docs.iter().enumerate() {
        let mut doc = Document::new()
            .with(Field::text("body", d.body.join(" "), Store::No))
            .with(Field::stored("id", i as i64));
        for t in &d.tags {
            doc.add(Field::string("tags", t.clone(), Store::No));
        }
        for v in &d.dv_n {
            doc.add(Field::numeric_i64("n", *v, Store::No));
        }
        for k in &d.dv_kw {
            doc.add(Field::sorted_keyword("kw", k.clone(), Store::No));
        }
        if let Some(b) = &d.dv_bin {
            doc.add(Field::sorted_binary("bin", b.clone(), Store::No));
        }
        for p in &d.pt {
            doc.add(Field::point_i64("p", *p));
        }
        w.add_document(&doc).unwrap();
        if rng.below(500) == 0 {
            w.commit().unwrap();
        }
    }
    w.commit().unwrap();
}

/// Checks one query's top-`k` hits, hit count and `count()` against the reference.
fn check_query(searcher: &IndexSearcher, reference: &Reference, q: &Query, k: usize) {
    let top = searcher.search(q, k).unwrap();
    let rq = q.rewrite();
    let expected: Vec<(u32, f64)> = reference
        .docs
        .iter()
        .enumerate()
        .filter_map(|(i, d)| reference.score(&rq, d, 1.0).map(|s| (i as u32, s)))
        .collect();
    // every hit matches with the reference score
    for h in &top.score_docs {
        let e = expected.iter().find(|e| e.0 == h.doc).unwrap_or_else(|| {
            let vals = top.score_docs.first().map(|_| ());
            let _ = vals;
            let pts = reference.docs[h.doc as usize].pt.clone();
            panic!("{q:?}: doc {} should not match (points {pts:?})", h.doc)
        });
        assert!(
            (e.1 as f32 - h.score).abs() <= 1e-5 * e.1.abs().max(1.0) as f32,
            "{q:?}: doc {} score {} vs {}",
            h.doc,
            h.score,
            e.1
        );
    }
    // hits are the true top k (allowing float-rounding ties at the boundary)
    assert_eq!(top.score_docs.len(), expected.len().min(k), "{q:?}");
    if let Some(last) = top.score_docs.last() {
        let better = expected
            .iter()
            .filter(|e| e.1 as f32 > f32::mul_add(last.score, 1.0 + 1e-5, 1e-6))
            .count();
        assert!(better < top.score_docs.len(), "{q:?}: missed a better hit");
    }
    for w in top.score_docs.windows(2) {
        assert!(
            w[0].score > w[1].score || (w[0].score == w[1].score && w[0].doc < w[1].doc),
            "{q:?}: bad order"
        );
    }
    match top.total_hits.relation {
        TotalHitsRelation::EqualTo => {
            assert_eq!(top.total_hits.value, expected.len() as u64, "{q:?}");
        }
        TotalHitsRelation::GreaterThanOrEqualTo => {
            assert!(top.total_hits.value <= expected.len() as u64 && top.total_hits.value >= 1000);
        }
    }
    assert_eq!(
        searcher.count(q).unwrap(),
        expected.len() as u64,
        "count {q:?}"
    );
}

/// Checks sorted `search_after` walks against the reference ordering, covering selectors,
/// missing-value placement, multi-valued keys, and the merged single-segment index.
fn check_sorted_pagination(searcher: &IndexSearcher, reference: &Reference, rng: &mut Rng) {
    for _ in 0..60 {
        let field = ["n", "kw"][rng.below(2)];
        let order = [SortOrder::Asc, SortOrder::Desc][rng.below(2)];
        let missing = [MissingValue::First, MissingValue::Last][rng.below(2)];
        let selector = [Selector::Min, Selector::Max][rng.below(2)];
        let sort = Sort::Fields(vec![
            SortField::new(field, order, missing).selector(selector),
        ]);
        // Per-document keys (indexed by doc ID) and the expected ordering, separately.
        let want_key: Vec<Option<SortValue>> = reference
            .docs
            .iter()
            .map(|d| selector_value(field, d, selector))
            .collect();
        let mut expected: Vec<(u32, Option<SortValue>)> = want_key
            .iter()
            .enumerate()
            .map(|(i, k)| (i as u32, k.clone()))
            .collect();
        expected.sort_by(|a, b| {
            let key = match (&a.1, &b.1) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => {
                    if missing == MissingValue::First {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
                (Some(_), None) => {
                    if missing == MissingValue::First {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
                (Some(x), Some(y)) => {
                    let c = x.compare(y);
                    if order == SortOrder::Asc {
                        c
                    } else {
                        c.reverse()
                    }
                }
            };
            key.then(a.0.cmp(&b.0))
        });
        let mut cursor = None;
        let mut got = Vec::new();
        loop {
            let hits = searcher
                .search_after(&Query::MatchAll, &sort, 7, cursor.as_ref())
                .unwrap();
            cursor = hits.last().cloned();
            for h in hits {
                assert_eq!(
                    h.sort_values,
                    vec![want_key[h.doc as usize].clone()],
                    "doc {} key (field {field}, {order:?}, missing {missing:?}, selector {selector:?})",
                    h.doc
                );
                got.push(h.doc);
            }
            if cursor.is_none() {
                break;
            }
        }
        let want: Vec<u32> = expected.iter().map(|e| e.0).collect();
        assert_eq!(
            got, want,
            "order (field {field}, {order:?}, missing {missing:?}, selector {selector:?})"
        );
    }
}

#[test]
fn random_queries_match_brute_force_reference() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let docs: Vec<RefDoc> = (0..3000)
        .map(|_| RefDoc {
            body: (0..rng.below(40)).map(|_| rng.word()).collect(),
            tags: (0..rng.below(3))
                .map(|_| format!("t{}", rng.below(8)))
                .collect(),
            dv_n: (0..rng.below(3))
                .map(|_| i64::try_from(rng.below(41)).unwrap() - 20)
                .collect(),
            dv_kw: (0..rng.below(3))
                .map(|_| format!("k{}", rng.below(5)))
                .collect(),
            dv_bin: if rng.below(5) < 3 {
                Some(vec![rng.below(256) as u8, rng.below(256) as u8])
            } else {
                None
            },
            pt: (0..rng.below(3))
                .map(|_| i64::try_from(rng.below(201)).unwrap() - 100)
                .collect(),
        })
        .collect();
    let dir = tempfile::Builder::new()
        .prefix("rndprobe")
        .tempdir()
        .unwrap();
    build_index(dir.path(), &docs, &mut rng);
    let reader = DirectoryReader::open(dir.path()).unwrap();
    assert!(
        reader.segments().len() > 1,
        "test should cover multiple segments"
    );
    assert_eq!(reader.num_docs(), 3000);
    let searcher = IndexSearcher::new(reader);
    let reference = Reference::new(docs);

    for _ in 0..1500 {
        let q = random_query(&mut rng, 0);
        let k = 1 + rng.below(20);
        check_query(&searcher, &reference, &q, k);
    }
    check_sorted_pagination(&searcher, &reference, &mut Rng(0x5EED_DD1D_4F6C_BA5E));
    // Diagnostic: pinpoint doc-value mismatches doc by doc.
    for (i, d) in reference.docs.iter().enumerate() {
        let got_kw = searcher.doc_values(i as u32, "kw");
        let want_kw: Vec<SortValue> = {
            let mut vs: Vec<SortValue> = d
                .dv_kw
                .iter()
                .map(|s| SortValue::Keyword(s.clone()))
                .collect();
            vs.sort_by(SortValue::compare);
            vs.dedup();
            vs
        };
        if got_kw != want_kw {
            println!("doc {i}: kw got {got_kw:?} want {want_kw:?}");
        }
    }
    let via_api = (0..3000u32)
        .filter(|d| !searcher.doc_values(*d, "kw").is_empty())
        .count();
    println!(
        "exists: reference 1998-ish, via doc_values api {via_api}, via count() {}",
        searcher.count(&Query::field_exists("kw")).unwrap()
    );

    // force-merging to one segment must not change results (stats are index-wide)
    let before: Vec<_> = (0..200).map(|_| random_query(&mut rng, 0)).collect();
    let tops: Vec<_> = before
        .iter()
        .map(|q| searcher.search(q, 10).unwrap())
        .collect();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::new(WhitespaceAnalyzer)).unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    drop(w);
    let merged = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(merged.reader().segments().len(), 1);
    for (q, t) in before.iter().zip(&tops) {
        let m = merged.search(q, 10).unwrap();
        assert_eq!(m.score_docs.len(), t.score_docs.len(), "{q:?}");
        for (a, b) in m.score_docs.iter().zip(&t.score_docs) {
            assert_eq!(a.doc, b.doc, "{q:?}");
            assert!(
                (a.score - b.score).abs() <= 1e-6 * a.score.abs().max(1.0),
                "{q:?}"
            );
        }
    }
    // the merged segment must preserve multi-valued doc values too
    check_sorted_pagination(&merged, &reference, &mut Rng(0x5EED_DD1D_4F6C_BA5E));
    let id = merged.doc(1234).unwrap();
    assert_eq!(
        id.get("id").and_then(lucene_rs::FieldValue::as_i64),
        Some(1234)
    );
    let _ = Term::new("x", "y");
}
