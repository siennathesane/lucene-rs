//! Queries and their rewrite rules (after Lucene's `Query#rewrite`).

use crate::index::Term;
use crate::num::f32_from_f64;

/// How a clause participates in a [`BooleanQuery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Occur {
    /// Must match; contributes to the score.
    Must,
    /// May match; contributes to the score. With no `Must`/`Filter` clauses, at least
    /// `max(1, minimum_should_match)` should-clauses must match.
    Should,
    /// Must not match.
    MustNot,
    /// Must match; does not contribute to the score.
    Filter,
}

#[derive(Clone, Debug)]
pub enum Query {
    I64Range {
        field: String,
        lower: std::ops::Bound<i64>,
        upper: std::ops::Bound<i64>,
    },
    F64Range {
        field: String,
        lower: std::ops::Bound<f64>,
        upper: std::ops::Bound<f64>,
    },
    /// N-dimensional long-point box (Lucene's `LongPoint.newRangeQuery` over
    /// several dimensions): documents with ANY point whose every dimension
    /// lands inside the per-dimension bounds.
    PointBox {
        field: String,
        lower: Vec<i64>,
        upper: Vec<i64>,
    },
    /// Geo distance (Lucene's `LatLonPoint.newDistanceQuery`): documents with
    /// ANY point whose quantized coordinates sit within `radius_meters` of
    /// (latitude, longitude), by the clobbered haversin sort key.
    LatLonDistance {
        field: String,
        latitude: f64,
        longitude: f64,
        radius_meters: f64,
    },
    /// Geo bounding box (Lucene's `LatLonPoint.newBoxQuery`): the double
    /// bounds quantize to the 4-byte dimensions (ceil for the minimum, floor
    /// for the maximum); a box crossing the date line rewrites to the OR of
    /// the two open-ended boxes.
    LatLonBox {
        field: String,
        min_latitude: f64,
        max_latitude: f64,
        min_longitude: f64,
        max_longitude: f64,
    },
    /// Documents carrying at least one doc value for the field
    /// (Lucene's `FieldExistsQuery`).
    FieldExists {
        field: String,
    },
    /// Documents containing a term, scored with BM25.
    Term(Term),
    /// Terms matching a wildcard pattern (`?` one char, `*` any run, `\` escape),
    /// rewritten to a constant-score union of the matching terms.
    Wildcard {
        field: String,
        pattern: String,
    },
    /// Terms within `max_edits` (0-2) of `term`, constant-score union.
    Fuzzy {
        field: String,
        term: String,
        max_edits: u8,
    },
    /// Terms matching a regular expression (Lucene `RegExp` subset), constant-score union.
    Regexp {
        field: String,
        pattern: String,
    },
    /// Terms with the given prefix, constant-score union.
    Prefix {
        field: String,
        prefix: String,
    },
    /// Approximate nearest neighbors over a knn vector field (Lucene's
    /// `KnnFloatVectorQuery`): the top `k` documents by vector similarity.
    Knn {
        field: String,
        vector: Vec<f32>,
        k: u32,
    },
    Boolean(BooleanQuery),
    /// Documents containing the terms at the given relative positions (exact phrase).
    Phrase(PhraseQuery),
    /// Function-score queries (see [`crate::search::function::FunctionScoreQuery`]):
    /// the inner query's matches scored by a value source.
    FunctionScore(Box<crate::search::function::FunctionScoreQuery>),
    /// Function-range queries (see [`crate::search::function::FunctionRangeQuery`]):
    /// documents whose source value is inside the bounds, constant score.
    FunctionRange(Box<crate::search::function::FunctionRangeQuery>),
    /// Interval queries over the positions tier (see
    /// [`crate::search::intervals::IntervalsSource`]): constant-score matches
    /// whose position intervals satisfy the source's combinator rules.
    Intervals {
        field: String,
        source: crate::search::intervals::IntervalsSource,
    },
    /// Span queries over the positions tier (see [`crate::search::span::SpanQuery`]):
    /// near with slop and ordering constraints, or, first.
    Span {
        field: String,
        query: crate::search::span::SpanQuery,
    },
    /// Multiplies the inner query's scores.
    Boost(Box<Self>, f32),
    /// Matches like the inner query; every match scores 1 (times any boost).
    ConstantScore(Box<Self>),
    MatchAll,
    /// Soft-deleted documents (see `IndexWriterConfig::soft_deletes`): matches only on a
    /// reader opened with soft deletes visible.
    SoftDeleted,
    MatchNone,
    /// Lucene's `MatchNoDocsQuery`: matches nothing.
    MatchNoDocs,
    /// Lucene's `TermRangeQuery`: the terms of `field` inside the byte range
    /// (unsigned byte order, open bounds where `None`), constant score.
    TermRange {
        field: String,
        lower: Option<Vec<u8>>,
        upper: Option<Vec<u8>>,
        include_lower: bool,
        include_upper: bool,
    },
    /// Lucene's `TermInSetQuery`: the union of the given terms (sorted, deduplicated),
    /// constant score.
    TermInSet {
        field: String,
        terms: std::sync::Arc<Vec<Vec<u8>>>,
    },
    /// Lucene's `NGramPhraseQuery`: an n-gram phrase that rewrites to a smaller
    /// phrase over every n-th term (same match set, fewer postings to chase).
    NGramPhrase {
        n: u32,
        phrase: PhraseQuery,
    },
    /// Lucene's `SynonymQuery`: the union of the terms scored as one pseudo-term.
    Synonym(SynonymQuery),
    /// Lucene's `MultiPhraseQuery`: a phrase whose positions accept several terms.
    MultiPhrase(MultiPhraseQuery),
    /// Lucene's `DisjunctionMaxQuery`: the union of the disjuncts where a
    /// document scores the maximum disjunct score plus `tie_breaker` times
    /// every lower disjunct score.
    DisjunctionMax(DisjunctionMaxQuery),
}

impl PartialEq for Query {
    fn eq(&self, other: &Self) -> bool {
        self.eq_impl(other)
    }
}

impl Query {
    fn ranges_eq(&self, other: &Self) -> Option<bool> {
        match (self, other) {
            (
                Self::F64Range {
                    field: a,
                    lower: al,
                    upper: au,
                },
                Self::F64Range {
                    field: b,
                    lower: bl,
                    upper: bu,
                },
            ) => Some(
                a == b
                    && al.map(f64::to_bits) == bl.map(f64::to_bits)
                    && au.map(f64::to_bits) == bu.map(f64::to_bits),
            ),
            (
                Self::I64Range {
                    field: a,
                    lower: al,
                    upper: au,
                },
                Self::I64Range {
                    field: b,
                    lower: bl,
                    upper: bu,
                },
            ) => Some(a == b && al == bl && au == bu),
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)] // one arm per query shape
    fn eq_impl(&self, other: &Self) -> bool {
        if let Some(v) = self.ranges_eq(other) {
            return v;
        }
        match (self, other) {
            (Self::FieldExists { field: a }, Self::FieldExists { field: b }) => a == b,
            (Self::Term(a), Self::Term(b)) => a == b,
            (Self::FunctionScore(a), Self::FunctionScore(b)) => a == b,
            (Self::FunctionRange(a), Self::FunctionRange(b)) => a == b,
            (
                Self::Intervals {
                    field: fa,
                    source: sa,
                },
                Self::Intervals {
                    field: fb,
                    source: sb,
                },
            ) => fa == fb && sa == sb,
            (
                Self::Wildcard {
                    field: fa,
                    pattern: pa,
                },
                Self::Wildcard {
                    field: fb,
                    pattern: pb,
                },
            )
            | (
                Self::Regexp {
                    field: fa,
                    pattern: pa,
                },
                Self::Regexp {
                    field: fb,
                    pattern: pb,
                },
            )
            | (
                Self::Prefix {
                    field: fa,
                    prefix: pa,
                },
                Self::Prefix {
                    field: fb,
                    prefix: pb,
                },
            ) => fa == fb && pa == pb,
            (
                Self::Fuzzy {
                    field: fa,
                    term: ta,
                    max_edits: ea,
                },
                Self::Fuzzy {
                    field: fb,
                    term: tb,
                    max_edits: eb,
                },
            ) => fa == fb && ta == tb && ea == eb,
            (
                Self::Knn {
                    field: fa,
                    vector: va,
                    k: ka,
                },
                Self::Knn {
                    field: fb,
                    vector: vb,
                    k: kb,
                },
            ) => {
                fa == fb
                    && ka == kb
                    && va.len() == vb.len()
                    && va
                        .iter()
                        .zip(vb.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            }
            (Self::Boolean(a), Self::Boolean(b)) => a == b,
            (Self::Phrase(a), Self::Phrase(b)) => a == b,
            (
                Self::TermRange {
                    field: fa,
                    lower: la,
                    upper: ua,
                    include_lower: ila,
                    include_upper: iua,
                },
                Self::TermRange {
                    field: fb,
                    lower: lb,
                    upper: ub,
                    include_lower: ilb,
                    include_upper: iub,
                },
            ) => fa == fb && la == lb && ua == ub && ila == ilb && iua == iub,
            (
                Self::TermInSet {
                    field: fa,
                    terms: ta,
                },
                Self::TermInSet {
                    field: fb,
                    terms: tb,
                },
            ) => fa == fb && ta == tb,
            (Self::NGramPhrase { n: na, phrase: pa }, Self::NGramPhrase { n: nb, phrase: pb }) => {
                na == nb && pa == pb
            }
            (Self::Synonym(a), Self::Synonym(b)) => a == b,
            (Self::MultiPhrase(a), Self::MultiPhrase(b)) => a == b,
            (Self::DisjunctionMax(a), Self::DisjunctionMax(b)) => a == b,
            (
                Self::Span {
                    field: fa,
                    query: qa,
                },
                Self::Span {
                    field: fb,
                    query: qb,
                },
            ) => fa == fb && qa == qb,
            (Self::Boost(a, ab), Self::Boost(b, bb)) => a == b && ab.to_bits() == bb.to_bits(),
            (Self::ConstantScore(a), Self::ConstantScore(b)) => a == b,
            (Self::MatchAll, Self::MatchAll)
            | (Self::MatchNone, Self::MatchNone)
            | (Self::MatchNoDocs, Self::MatchNoDocs)
            | (Self::SoftDeleted, Self::SoftDeleted) => true,
            (
                Self::PointBox {
                    field: fa,
                    lower: al,
                    upper: au,
                },
                Self::PointBox {
                    field: fb,
                    lower: bl,
                    upper: bu,
                },
            ) => fa == fb && al == bl && au == bu,
            (
                Self::LatLonDistance {
                    field: fa,
                    latitude: ala,
                    longitude: alo,
                    radius_meters: ar,
                },
                Self::LatLonDistance {
                    field: fb,
                    latitude: bla,
                    longitude: blo,
                    radius_meters: br,
                },
            ) => {
                fa == fb
                    && ala.to_bits() == bla.to_bits()
                    && alo.to_bits() == blo.to_bits()
                    && ar.to_bits() == br.to_bits()
            }
            (
                Self::LatLonBox {
                    field: fa,
                    min_latitude: ala,
                    max_latitude: aha,
                    min_longitude: alo,
                    max_longitude: aho,
                },
                Self::LatLonBox {
                    field: fb,
                    min_latitude: bla,
                    max_latitude: bha,
                    min_longitude: blo,
                    max_longitude: bho,
                },
            ) => {
                fa == fb
                    && ala.to_bits() == bla.to_bits()
                    && aha.to_bits() == bha.to_bits()
                    && alo.to_bits() == blo.to_bits()
                    && aho.to_bits() == bho.to_bits()
            }
            _ => false,
        }
    }
}

impl Query {
    pub fn term(field: impl Into<String>, text: impl AsRef<str>) -> Self {
        Self::Term(Term::new(field, text))
    }
    /// Documents containing a term matching the wildcard pattern.
    pub fn wildcard(field: impl Into<String>, pattern: impl AsRef<str>) -> Self {
        Self::Wildcard {
            field: field.into(),
            pattern: pattern.as_ref().to_string(),
        }
    }

    /// Documents containing a term within `max_edits` (0-2) of `term`.
    ///
    /// # Errors
    /// Returns [`Error::IllegalArgument`](crate::Error::IllegalArgument) above 2 edits,
    /// matching Lucene's `FuzzyQuery` limit.
    pub fn fuzzy(
        field: impl Into<String>,
        term: impl AsRef<str>,
        max_edits: u8,
    ) -> crate::error::Result<Self> {
        if max_edits > 2 {
            return Err(crate::error::Error::IllegalArgument(
                "fuzzy max_edits must be 0-2".into(),
            ));
        }
        Ok(Self::Fuzzy {
            field: field.into(),
            term: term.as_ref().to_string(),
            max_edits,
        })
    }

    /// Documents containing a term matching the regular expression.
    pub fn regexp(field: impl Into<String>, pattern: impl AsRef<str>) -> Self {
        Self::Regexp {
            field: field.into(),
            pattern: pattern.as_ref().to_string(),
        }
    }

    /// Approximate nearest neighbors over a knn vector field (Lucene's
    /// `KnnFloatVectorQuery`).
    #[must_use]
    pub fn knn(field: impl Into<String>, vector: Vec<f32>, k: u32) -> Self {
        Self::Knn {
            field: field.into(),
            vector,
            k,
        }
    }

    /// Documents containing a term with the given prefix.
    pub fn prefix(field: impl Into<String>, prefix: impl AsRef<str>) -> Self {
        Self::Prefix {
            field: field.into(),
            prefix: prefix.as_ref().to_string(),
        }
    }

    /// Geo distance (Lucene's `LatLonPoint.newDistanceQuery`).
    pub fn lat_lon_distance(
        field: impl Into<String>,
        latitude: f64,
        longitude: f64,
        radius_meters: f64,
    ) -> Self {
        Self::LatLonDistance {
            field: field.into(),
            latitude,
            longitude,
            radius_meters,
        }
    }

    /// Geo bounding box (Lucene's `LatLonPoint.newBoxQuery`).
    pub fn lat_lon_box(
        field: impl Into<String>,
        min_latitude: f64,
        max_latitude: f64,
        min_longitude: f64,
        max_longitude: f64,
    ) -> Self {
        Self::LatLonBox {
            field: field.into(),
            min_latitude,
            max_latitude,
            min_longitude,
            max_longitude,
        }
    }

    /// N-dimensional long-point box (Lucene's `LongPoint.newRangeQuery`): every
    /// dimension of the point must fall within its bounds; documents match when
    /// ANY of their points does.
    pub fn point_box(field: impl Into<String>, lower: &[i64], upper: &[i64]) -> Self {
        Self::PointBox {
            field: field.into(),
            lower: lower.to_vec(),
            upper: upper.to_vec(),
        }
    }

    /// Documents with at least one doc value for `field`.
    pub fn field_exists(field: impl Into<String>) -> Self {
        Self::FieldExists {
            field: field.into(),
        }
    }

    /// A span query (near with slop/ordering, or, first) over the positions tier.
    #[must_use]
    pub fn span(field: impl Into<String>, query: crate::search::span::SpanQuery) -> Self {
        Self::Span {
            field: field.into(),
            query,
        }
    }
    #[must_use]
    pub fn boost(self, boost: f32) -> Self {
        Self::Boost(Box::new(self), boost)
    }

    /// Set the slop of a phrase query. A single-token phrase (a term) is
    /// returned unchanged — slop has no effect without positions to relax.
    /// Set the slop of a phrase query. A single-token phrase (a term) is
    /// returned unchanged — slop has no effect without positions to relax.
    #[must_use]
    pub const fn slop(mut self, slop: u32) -> Self {
        if let Self::Phrase(phrase) = &mut self {
            phrase.slop = slop;
        }
        self
    }
    #[must_use]
    pub fn constant_score(self) -> Self {
        Self::ConstantScore(Box::new(self))
    }

    /// Lucene's `TermRangeQuery`: terms inside the byte range, constant score.
    #[must_use]
    pub fn term_range(
        field: impl Into<String>,
        lower: Option<&[u8]>,
        upper: Option<&[u8]>,
        include_lower: bool,
        include_upper: bool,
    ) -> Self {
        Self::TermRange {
            field: field.into(),
            lower: lower.map(<[u8]>::to_vec),
            upper: upper.map(<[u8]>::to_vec),
            include_lower,
            include_upper,
        }
    }

    /// Lucene's `TermInSetQuery`: the union of the terms, constant score. The set is
    /// sorted and deduplicated (Lucene packs and sorts it the same way).
    #[must_use]
    pub fn term_in_set(field: impl Into<String>, terms: &[&[u8]]) -> Self {
        let mut set: Vec<Vec<u8>> = terms.iter().map(|t| t.to_vec()).collect();
        set.sort_unstable();
        set.dedup();
        Self::TermInSet {
            field: field.into(),
            terms: std::sync::Arc::new(set),
        }
    }

    /// Lucene's `DisjunctionMaxQuery` over the disjuncts.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`](crate::Error::IllegalArgument) when
    /// `tie_breaker` is outside [0, 1].
    pub fn disjunction_max(disjuncts: Vec<Self>, tie_breaker: f32) -> crate::Result<Self> {
        DisjunctionMaxQuery::new(disjuncts, tie_breaker).map(Self::DisjunctionMax)
    }

    /// Lucene's `NGramPhraseQuery` over `phrase`.
    #[must_use]
    pub const fn ngram_phrase(n: u32, phrase: PhraseQuery) -> Self {
        Self::NGramPhrase { n, phrase }
    }

    /// Simplifies to an equivalent query, repeating until nothing changes.
    #[must_use]
    pub fn rewrite(&self) -> Self {
        let mut q = self.clone();
        loop {
            let r = rewrite_once(&q);
            if r == q {
                return r;
            }
            q = r;
        }
    }
}

fn unboost(q: &Query) -> (&Query, f32) {
    match q {
        Query::Boost(inner, b) => (inner, *b),
        q => (q, 1.0),
    }
}

fn rewrite_once(q: &Query) -> Query {
    match q {
        Query::Boost(inner, b) => {
            let inner = rewrite_once(inner);
            #[allow(clippy::float_cmp)] // exact, like Lucene's `boost == 1f`
            let is_one = *b == 1.0;
            match inner {
                _ if is_one => inner,
                Query::MatchNone => Query::MatchNone,
                Query::Boost(i, b2) => Query::Boost(i, b2 * b),
                i => Query::Boost(Box::new(i), *b),
            }
        }
        Query::ConstantScore(inner) => match rewrite_once(inner) {
            Query::MatchNone => Query::MatchNone,
            Query::ConstantScore(i) | Query::Boost(i, _) => Query::ConstantScore(i),
            i => Query::ConstantScore(Box::new(i)),
        },
        Query::Phrase(p) => match p.terms.as_slice() {
            [] => Query::MatchNone,
            [(t, _)] => Query::Term(Term::from_bytes(p.field.clone(), t.clone())),
            _ => Query::Phrase(p.clone()),
        },
        Query::Span { field, query } => {
            crate::search::span::rewrite_span(query).map_or(Query::MatchNone, |r| Query::Span {
                field: field.clone(),
                query: r,
            })
        }
        Query::DisjunctionMax(d) => {
            if let [only] = d.disjuncts.as_slice() {
                return rewrite_once(only);
            }
            let rewritten: Vec<Query> = d.disjuncts.iter().map(rewrite_once).collect();
            if rewritten == d.disjuncts {
                Query::DisjunctionMax(d.clone())
            } else {
                Query::DisjunctionMax(DisjunctionMaxQuery {
                    disjuncts: rewritten,
                    tie_breaker: d.tie_breaker,
                })
            }
        }
        Query::MultiPhrase(m) => match m.slots.as_slice() {
            // Lucene's rewrite: empty matches nothing; one slot is the plain
            // union of its terms (its position is irrelevant)
            [] => Query::MatchNoDocs,
            [(alts, _)] => {
                let mut b = BooleanQuery::new();
                for t in alts {
                    b = b.should(Query::Term(Term::from_bytes(m.field.clone(), t.clone())));
                }
                b.build()
            }
            _ => Query::MultiPhrase(m.clone()),
        },
        Query::Synonym(s) => match s.terms.as_slice() {
            // Lucene's rewrite: the empty set matches nothing, and a single
            // unboosted term is a plain term query
            [] => Query::MatchNone,
            [(t, b)] if b.to_bits() == 1.0f32.to_bits() => {
                Query::Term(Term::from_bytes(s.field.clone(), t.clone()))
            }
            _ => Query::Synonym(s.clone()),
        },
        Query::Boolean(b) => rewrite_boolean(b),
        Query::NGramPhrase { n, phrase } => {
            // Lucene's NGramPhraseQuery rewrite: with slop 0, an n-gram of at
            // least three consecutive-position terms matches the same set over
            // every n-th term plus the last one
            let step = usize::try_from(*n).unwrap_or(usize::MAX);
            let consecutive = phrase
                .terms
                .iter()
                .zip(phrase.terms.iter().skip(1))
                .all(|((.., a), (.., b))| *b == a.saturating_add(1));
            let optimizable =
                phrase.slop == 0 && step >= 2 && phrase.terms.len() >= 3 && consecutive;
            if optimizable {
                let last = phrase.terms.len().saturating_sub(1);
                let kept: Vec<(Vec<u8>, u32)> = phrase
                    .terms
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i.checked_rem(step) == Some(0) || *i == last)
                    .map(|(_, (t, pos))| (t.clone(), *pos))
                    .collect();
                Query::Phrase(PhraseQuery {
                    field: phrase.field.clone(),
                    terms: kept,
                    slop: 0,
                })
            } else {
                Query::Phrase(phrase.clone())
            }
        }
        q => q.clone(),
    }
}

fn rewrite_boolean(b: &BooleanQuery) -> Query {
    let msm = b.minimum_should_match;
    let mut clauses: Vec<(Query, Occur)> = Vec::new();
    for (q, occur) in &b.clauses {
        let q = rewrite_once(q);
        if q == Query::MatchNone {
            match occur {
                Occur::Must | Occur::Filter => return Query::MatchNone,
                Occur::Should | Occur::MustNot => continue,
            }
        }
        clauses.push((q, *occur));
    }
    let count = |o: Occur, c: &[(Query, Occur)]| c.iter().filter(|(_, x)| *x == o).count();
    if clauses.is_empty() || clauses.iter().all(|(_, o)| *o == Occur::MustNot) {
        return Query::MatchNone; // pure negative queries match nothing
    }
    if count(Occur::Should, &clauses) < msm {
        return Query::MatchNone;
    }
    if let ([(q, occur)], true) = (clauses.as_slice(), msm <= 1) {
        return match occur {
            Occur::Must | Occur::Should => q.clone(),
            Occur::Filter => Query::ConstantScore(Box::new(q.clone())).boost(0.0),
            Occur::MustNot => Query::MatchNone,
        };
    }
    // Dedupe: identical should (when msm <= 1) or must clauses become one clause with summed
    // boosts; duplicate filter/must-not clauses and filters that repeat a must clause are dropped.
    let mut out: Vec<(Query, Occur, f64)> = Vec::new();
    for (q, occur) in clauses {
        let summable = occur == Occur::Must || (occur == Occur::Should && msm <= 1);
        let (base, b) = unboost(&q);
        if summable {
            if let Some(e) = out
                .iter_mut()
                .find(|(o, oc, _)| *oc == occur && *o == *base)
            {
                e.2 += f64::from(b);
            } else {
                out.push((base.clone(), occur, f64::from(b)));
            }
        } else {
            let dup = out.iter().any(|(o, oc, _)| {
                (*oc == occur || (occur == Occur::Filter && *oc == Occur::Must)) && *o == q
            });
            if !dup {
                out.push((q, occur, 1.0));
            }
        }
    }
    #[allow(clippy::float_cmp)] // exact, like Lucene
    let clauses = out
        .into_iter()
        .map(|(q, o, b)| {
            if b != 1.0 && matches!(o, Occur::Must | Occur::Should) {
                (q.boost(f32_from_f64(b)), o)
            } else {
                (q, o)
            }
        })
        .collect();
    Query::Boolean(BooleanQuery {
        clauses,
        minimum_should_match: msm,
    })
}

/// A boolean combination of queries. Build with the chained methods, then [`BooleanQuery::build`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BooleanQuery {
    pub clauses: Vec<(Query, Occur)>,
    pub minimum_should_match: usize,
}

impl BooleanQuery {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    #[must_use]
    pub fn clause(mut self, query: Query, occur: Occur) -> Self {
        self.clauses.push((query, occur));
        self
    }
    #[must_use]
    pub fn must(self, query: Query) -> Self {
        self.clause(query, Occur::Must)
    }
    #[must_use]
    pub fn should(self, query: Query) -> Self {
        self.clause(query, Occur::Should)
    }
    #[must_use]
    pub fn must_not(self, query: Query) -> Self {
        self.clause(query, Occur::MustNot)
    }
    #[must_use]
    pub fn filter(self, query: Query) -> Self {
        self.clause(query, Occur::Filter)
    }
    #[must_use]
    pub const fn minimum_should_match(mut self, n: usize) -> Self {
        self.minimum_should_match = n;
        self
    }
    #[must_use]
    pub const fn build(self) -> Query {
        Query::Boolean(self)
    }
}

/// An exact phrase (slop 0). Terms are already-analyzed tokens with relative positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhraseQuery {
    pub field: String,
    pub terms: Vec<(Vec<u8>, u32)>,
    /// Total edit distance the terms may move (Lucene's `PhraseQuery` slop; 0 = exact).
    pub slop: u32,
}

impl PhraseQuery {
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            terms: Vec::new(),
            slop: 0,
        }
    }
    /// Sets the slop (total number of positions the terms may move).
    #[must_use]
    pub const fn slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }
    /// Appends a term at the next position.
    #[must_use]
    pub fn term(mut self, text: impl AsRef<str>) -> Self {
        let pos = self.terms.last().map_or(0, |t| t.1.saturating_add(1));
        self.terms.push((text.as_ref().as_bytes().to_vec(), pos));
        self
    }
    /// Adds a term at an explicit position (e.g. to leave a gap where a stop word was).
    #[must_use]
    pub fn term_at(mut self, text: impl AsRef<str>, position: u32) -> Self {
        self.terms
            .push((text.as_ref().as_bytes().to_vec(), position));
        self
    }
    #[must_use]
    pub const fn build(self) -> Query {
        Query::Phrase(self)
    }
}

/// Lucene's `SynonymQuery`: the union of the terms scored as ONE pseudo-term.
///
/// The pseudo term's doc frequency is the maximum of the terms' document
/// frequencies, and a document's frequency is the sum of the boosted per-term
/// frequencies.
#[derive(Clone, Debug)]
pub struct SynonymQuery {
    pub field: String,
    /// (term bytes, per-term boost in (0, 1])
    pub terms: Vec<(Vec<u8>, f32)>,
}

impl SynonymQuery {
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            terms: Vec::new(),
        }
    }
    /// Adds a term with boost 1.
    #[must_use]
    pub fn add_term(mut self, text: impl AsRef<[u8]>) -> Self {
        self.terms.push((text.as_ref().to_vec(), 1.0));
        self
    }
    /// Adds a term whose frequency contribution scales by `boost`
    /// (Lucene requires a float in (0, 1]).
    ///
    /// # Errors
    /// [`Error::IllegalArgument`](crate::Error::IllegalArgument) when `boost`
    /// is outside (0, 1].
    pub fn add_term_boosted(
        mut self,
        text: impl AsRef<[u8]>,
        boost: f32,
    ) -> Result<Self, crate::Error> {
        if boost.is_nan() || !(boost > 0.0 && boost <= 1.0) {
            return Err(crate::Error::IllegalArgument(
                "boost must be a positive float between 0 (exclusive) and 1 (inclusive)".into(),
            ));
        }
        self.terms.push((text.as_ref().to_vec(), boost));
        Ok(self)
    }
    #[must_use]
    pub const fn build(self) -> Query {
        Query::Synonym(self)
    }
}

/// Lucene's `DisjunctionMaxQuery`: the union of the disjuncts where a document
/// scores the maximum disjunct score plus `tie_breaker` times every lower
/// disjunct score (Lucene's `DisjunctionMaxScorer`).
#[derive(Clone, Debug)]
pub struct DisjunctionMaxQuery {
    pub disjuncts: Vec<Query>,
    pub tie_breaker: f32,
}

impl DisjunctionMaxQuery {
    /// # Errors
    /// [`Error::IllegalArgument`](crate::Error::IllegalArgument) when
    /// `tie_breaker` is outside [0, 1].
    pub fn new(disjuncts: Vec<Query>, tie_breaker: f32) -> Result<Self, crate::Error> {
        if !(0.0..=1.0).contains(&tie_breaker) {
            return Err(crate::Error::IllegalArgument(
                "tieBreakerMultiplier must be in [0, 1]".into(),
            ));
        }
        Ok(Self {
            disjuncts,
            tie_breaker,
        })
    }
}

impl PartialEq for DisjunctionMaxQuery {
    fn eq(&self, other: &Self) -> bool {
        self.disjuncts == other.disjuncts
            && self.tie_breaker.to_bits() == other.tie_breaker.to_bits()
    }
}

/// Lucene's `MultiPhraseQuery`: a phrase whose query positions accept several
/// term alternatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiPhraseQuery {
    pub field: String,
    /// (term alternatives, position) — one entry per query position, in
    /// insertion order
    pub slots: Vec<(Vec<Vec<u8>>, u32)>,
    /// Total edit distance the terms may move (0 = exact).
    pub slop: u32,
}

impl MultiPhraseQuery {
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            slots: Vec::new(),
            slop: 0,
        }
    }
    /// Sets the slop (total number of positions the terms may move).
    #[must_use]
    pub const fn slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }
    /// Adds one term alternative at `position`.
    #[must_use]
    pub fn term_at(mut self, text: impl AsRef<[u8]>, position: u32) -> Self {
        self.slots.push((vec![text.as_ref().to_vec()], position));
        self
    }
    /// Adds several term alternatives at `position` (Lucene's `add(Term[], int)`).
    #[must_use]
    pub fn terms_at(
        mut self,
        texts: impl IntoIterator<Item = impl AsRef<[u8]>>,
        position: u32,
    ) -> Self {
        self.slots.push((
            texts.into_iter().map(|t| t.as_ref().to_vec()).collect(),
            position,
        ));
        self
    }
    #[must_use]
    pub const fn build(self) -> Query {
        Query::MultiPhrase(self)
    }
}

impl PartialEq for SynonymQuery {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .zip(&other.terms)
                .all(|((a, ab), (b, bb))| a == b && ab.to_bits() == bb.to_bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> Query {
        Query::term("f", s)
    }

    #[test]
    fn single_clause_unwraps() {
        assert_eq!(BooleanQuery::new().should(t("a")).build().rewrite(), t("a"));
        assert_eq!(
            BooleanQuery::new().must_not(t("a")).build().rewrite(),
            Query::MatchNone
        );
        assert_eq!(BooleanQuery::new().build().rewrite(), Query::MatchNone);
    }

    #[test]
    fn duplicate_shoulds_sum_boosts() {
        let q = BooleanQuery::new()
            .should(t("a"))
            .should(t("a").boost(2.0))
            .should(t("b"))
            .build()
            .rewrite();
        assert_eq!(
            q,
            BooleanQuery::new()
                .should(t("a").boost(3.0))
                .should(t("b"))
                .build()
        );
    }

    #[test]
    fn nested_boosts_multiply_and_phrases_shrink() {
        assert_eq!(t("a").boost(2.0).boost(3.0).rewrite(), t("a").boost(6.0));
        assert_eq!(PhraseQuery::new("f").term("a").build().rewrite(), t("a"));
        assert_eq!(
            BooleanQuery::new()
                .must(t("a"))
                .must(Query::MatchNone)
                .build()
                .rewrite(),
            Query::MatchNone
        );
    }
}
