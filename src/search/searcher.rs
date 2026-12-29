//! `IndexSearcher`: builds index-wide weights for a query, then scores each segment with the
//! fastest applicable scorer and collects the top hits.

use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::document::Document;
use crate::error::{Error, Result};
use crate::index::doc_values::SortValue;
use crate::index::points::{
    encode_latitude, encode_latitude_ceil, encode_longitude, encode_longitude_ceil,
};
use crate::index::{CollectionStats, DirectoryReader, LiveDocs, SegmentReader, Term};
use crate::search::bulk::{BlockMaxConjunctionBulkScorer, MaxScoreBulkScorer, score_term};
use crate::search::collector::TopScoreDocCollector;
use crate::search::query::{Occur, Query};
use crate::search::scorer::{
    BoxScorer, ConjunctionScorer, ConstantScorer, DisjunctionScorer, MatchAllScorer, PhraseScorer,
    ReqExclScorer, ReqOptScorer,
};
use crate::search::span::span_scorer;
use crate::search::term_scorer::TermScorer;
use crate::sim::{Bm25, LmDirichlet, avg_field_length, idf, idf_sum};
use std::ops::Bound;

/// Exact hit counting stops after this many hits (Lucene's default for `search(query, n)`).
pub const TOTAL_HITS_THRESHOLD: u64 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TotalHitsRelation {
    EqualTo,
    /// Counting stopped early because the remaining documents could not reach the top `n`.
    GreaterThanOrEqualTo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TotalHits {
    pub value: u64,
    pub relation: TotalHitsRelation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreDoc {
    /// Global document ID (valid for the reader that produced it).
    pub doc: u32,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopDocs {
    pub total_hits: TotalHits,
    /// Best hits first; ties broken by lower doc ID.
    pub score_docs: Vec<ScoreDoc>,
}

/// The similarity configured for a field (Lucene's per-field similarities; BM25 is the
/// default everywhere).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimilarityConfig {
    /// Lucene's default `BM25Similarity`.
    Bm25,
    /// `LMDirichletSimilarity` with the default collection model.
    LmDirichlet { mu: f32 },
}

/// A similarity weight with per-term statistics baked in (Lucene's `SimScorer`).
#[allow(clippy::large_enum_variant)] // Bm25 carries a 256-entry score cache
#[derive(Clone)]
pub enum SimWeight {
    Bm25(Bm25),
    /// One scorer per leaf term; a phrase/span weight sums them (Lucene's
    /// `MultiSimScorer`).
    Lm(Vec<LmDirichlet>),
}

impl SimWeight {
    #[must_use]
    pub fn score(&self, freq: f32, norm: u8) -> f32 {
        match self {
            Self::Bm25(b) => b.score(freq, norm),
            Self::Lm(scorers) => {
                let mut sum = 0f32;
                for s in scorers {
                    sum += s.score(freq, norm);
                }
                sum
            }
        }
    }

    #[must_use]
    pub const fn as_bm25(&self) -> Option<&Bm25> {
        match self {
            Self::Bm25(b) => Some(b),
            Self::Lm(_) => None,
        }
    }
}

/// A query prepared against index-wide statistics (Lucene's `Weight`).
pub(super) enum Weight {
    Range {
        field: String,
        lower: Bound<SortValue>,
        upper: Bound<SortValue>,
        score: f32,
    },
    /// N-dimensional BKD box (Lucene's `PointRangeQuery` over several
    /// dimensions): value-space bounds per dimension, constant score.
    PointBox {
        field: String,
        lower: Vec<i64>,
        upper: Vec<i64>,
        score: f32,
    },
    /// Geo distance (Lucene's `LatLonPoint.newDistanceQuery`), constant score.
    LatLonDistance {
        field: String,
        latitude: f64,
        longitude: f64,
        radius_meters: f64,
        score: f32,
    },
    /// Documents with at least one doc value for the field.
    Exists {
        field: String,
        score: f32,
    },
    /// Union of all terms matching an automaton, at a constant score.
    /// Lucene's `DisjunctionMaxQuery`: max disjunct score plus tie-breaker.
    DisjunctionMax {
        disjuncts: Vec<Self>,
        tie_breaker: f32,
    },
    /// Lucene's `MultiPhraseQuery`: a phrase over slot unions.
    MultiPhrase {
        field: String,
        slots: Vec<(Vec<Vec<u8>>, u32)>,
        sim: Option<SimWeight>,
        slop: u32,
    },
    /// Lucene's `SynonymQuery`: one pseudo-term over the synonym set.
    Synonym {
        field: String,
        terms: Vec<(Vec<u8>, f32)>,
        sim: Option<SimWeight>,
    },
    /// Lucene's `TermInSetQuery`: the union of a sorted term set, constant score.
    TermInSet {
        field: String,
        terms: std::sync::Arc<Vec<Vec<u8>>>,
        score: f32,
    },
    MultiTerm {
        field: String,
        automaton: crate::automaton::Automaton,
        score: f32,
    },
    /// Approximate nearest neighbors of `vector` in the field's HNSW graph.
    Knn {
        field: String,
        vector: Vec<f32>,
        k: u32,
    },
    /// `sim` is `None` when the term occurs nowhere in the index.
    Term {
        term: Term,
        sim: Option<SimWeight>,
    },
    Boolean {
        clauses: Vec<(Self, Occur)>,
        min_should_match: usize,
    },
    Phrase {
        field: String,
        terms: Vec<(Vec<u8>, u32)>,
        sim: Option<SimWeight>,
        slop: u32,
    },
    /// Function-score: the inner query's matches scored by a value source.
    FunctionScore {
        inner: Box<Self>,
        source: crate::search::function::DoubleValuesSource,
        boost: f32,
    },
    /// Function-range: documents whose source value is inside the bounds.
    FunctionRange {
        source: crate::search::function::DoubleValuesSource,
        lower: Bound<f64>,
        upper: Bound<f64>,
        score: f32,
    },
    /// Interval queries: constant-score matches over the combinator rules.
    Intervals {
        field: String,
        source: crate::search::intervals::IntervalsSource,
        score: f32,
    },
    /// Span queries (near/or/first) over the positions tier.
    Span {
        field: String,
        query: crate::search::span::SpanQuery,
        sim: Option<SimWeight>,
    },
    MatchAll {
        score: f32,
    },
    /// Soft-deleted documents still present in the segment.
    SoftDeleted {
        score: f32,
    },
    ConstantScore {
        inner: Box<Self>,
        score: f32,
    },
    MatchNone,
}

pub struct IndexSearcher {
    reader: DirectoryReader,
    /// Segments searched in parallel across this many scoped threads (0/1 = sequential;
    /// Lucene's `IndexSearcher` with an executor).
    concurrency: usize,
    /// Per-field similarity configuration (Lucene's `PerFieldSimilarityWrapper`);
    /// unlisted fields use the default.
    default_similarity: SimilarityConfig,
    field_similarities: std::collections::BTreeMap<String, SimilarityConfig>,
}

impl IndexSearcher {
    #[must_use]
    pub const fn new(reader: DirectoryReader) -> Self {
        Self {
            reader,
            concurrency: 1,
            default_similarity: SimilarityConfig::Bm25,
            field_similarities: std::collections::BTreeMap::new(),
        }
    }

    /// Concurrent segment search over up to `threads` scoped threads (Lucene's
    /// `setExecutor`). Threads only engage when there are at least `threads` segments.
    #[must_use]
    pub fn with_concurrency(reader: DirectoryReader, threads: usize) -> Self {
        Self {
            reader,
            concurrency: threads.max(1),
            default_similarity: SimilarityConfig::Bm25,
            field_similarities: std::collections::BTreeMap::new(),
        }
    }

    /// Sets the default similarity for fields without a specific one (Lucene's
    /// `IndexSearcher.setSimilarity`).
    #[must_use]
    pub const fn with_default_similarity(mut self, sim: SimilarityConfig) -> Self {
        self.default_similarity = sim;
        self
    }

    /// Sets the similarity of one field (Lucene's `PerFieldSimilarityWrapper`).
    #[must_use]
    pub fn field_similarity(mut self, field: impl Into<String>, sim: SimilarityConfig) -> Self {
        self.field_similarities.insert(field.into(), sim);
        self
    }

    fn similarity_of(&self, field: &str) -> SimilarityConfig {
        self.field_similarities
            .get(field)
            .copied()
            .unwrap_or(self.default_similarity)
    }

    /// A similarity weight over `(term bytes, boost)` pairs — `None` when the field or
    /// every term has no postings (Lucene's `buildSimWeight` semantics).
    fn term_sim_weight(&self, field: &str, terms: &[(Vec<u8>, f32)]) -> Option<SimWeight> {
        let config = self.similarity_of(field);
        match config {
            SimilarityConfig::Bm25 => {
                let c = self.reader.collection_stats(field)?;
                let mut idfs = Vec::with_capacity(terms.len());
                for (bytes, boost) in terms {
                    // terms absent from the index drop out (Lucene's term-state map)
                    let Some(t) = self.reader.term_stats(field, bytes) else {
                        continue;
                    };
                    if t.doc_freq > 0 {
                        idfs.push(idf(t.doc_freq, c.doc_count) * *boost);
                    }
                }
                (!idfs.is_empty()).then(|| {
                    SimWeight::Bm25(Bm25::new(
                        1.0,
                        idf_sum(idfs),
                        avg_field_length(c.sum_total_term_freq, c.doc_count),
                    ))
                })
            }
            SimilarityConfig::LmDirichlet { mu } => {
                let c = self.reader.collection_stats(field)?;
                let mut scorers = Vec::with_capacity(terms.len());
                for (bytes, boost) in terms {
                    let Some(t) = self.reader.term_stats(field, bytes) else {
                        continue;
                    };
                    scorers.push(LmDirichlet::for_term(
                        *boost,
                        mu,
                        t.total_term_freq,
                        c.sum_total_term_freq,
                    ));
                }
                (!scorers.is_empty()).then_some(SimWeight::Lm(scorers))
            }
        }
    }

    /// One pseudo-term similarity weight over the synonym set: the pseudo term's
    /// doc frequency is the maximum of the terms' document frequencies and its
    /// total frequency their sum (Lucene's `SynonymWeight`).
    fn synonym_sim_weight(
        &self,
        field: &str,
        terms: &[(Vec<u8>, f32)],
        boost: f32,
    ) -> Option<SimWeight> {
        let config = self.similarity_of(field);
        let c = self.reader.collection_stats(field)?;
        let mut max_df = 0u64;
        let mut ttf = 0u64;
        for (bytes, _) in terms {
            let Some(t) = self.reader.term_stats(field, bytes) else {
                continue;
            };
            if t.doc_freq > 0 {
                max_df = max_df.max(t.doc_freq);
            }
            ttf = ttf.saturating_add(t.total_term_freq);
        }
        if max_df == 0 {
            return None;
        }
        match config {
            SimilarityConfig::Bm25 => Some(SimWeight::Bm25(Bm25::new(
                boost,
                idf(max_df, c.doc_count),
                // the average field length comes from the COLLECTION stats, like
                // Lucene's similarity.scorer(boost, collectionStats, pseudoStats)
                avg_field_length(c.sum_total_term_freq, c.doc_count),
            ))),
            SimilarityConfig::LmDirichlet { mu } => {
                Some(SimWeight::Lm(vec![LmDirichlet::for_term(
                    boost,
                    mu,
                    ttf,
                    c.sum_total_term_freq,
                )]))
            }
        }
    }

    fn span_sim_weight(
        &self,
        field: &str,
        query: &crate::search::span::SpanQuery,
        boost: f32,
    ) -> Option<SimWeight> {
        let (_c, pairs) = span_leaf_stats(&self.reader, field, query, boost)?;
        self.term_sim_weight(field, &pairs)
    }

    #[must_use]
    pub const fn reader(&self) -> &DirectoryReader {
        &self.reader
    }

    /// Stored fields of a hit.
    ///
    /// # Errors
    /// As for [`DirectoryReader::document`].
    pub fn doc(&self, doc: u32) -> Result<Document> {
        self.reader.document(doc)
    }

    /// The segment's knn vector field, for brute-force scoring in tools
    /// (`VectorField::search` is the graph search).
    #[must_use]
    pub fn vector_field(&self, field: &str) -> Option<&crate::index::vector::VectorField> {
        self.reader
            .segments()
            .first()
            .and_then(|seg| seg.vector_field(field))
    }

    /// All doc values of `field` for a document, ascending — empty when the document has
    /// none for the field (Lucene's `SortedSetDocValues`/`SortedNumericDocValues` view).
    #[must_use]
    pub fn doc_values(&self, doc: u32, field: &str) -> Vec<SortValue> {
        self.reader
            .locate(doc)
            .map(|(seg, local)| seg.all_values(field, local))
            .unwrap_or_default()
    }

    /// The stored BM25 norm byte of an indexed field for one document — Lucene's
    /// `getNormValues` view, `None` when the field carries no norms.
    #[must_use]
    pub fn norm(&self, doc: u32, field: &str) -> Option<u8> {
        let (seg, local) = self.reader.locate(doc)?;
        let number = seg.field_infos().get(field)?.number;
        seg.norms(number)
            .and_then(|norms| norms.get(usize::try_from(local).ok()?).copied())
    }

    #[allow(clippy::too_many_lines)] // one arm per query shape
    pub(super) fn create_weight(&self, q: &Query, boost: f32) -> Weight {
        match q {
            Query::I64Range { .. }
            | Query::F64Range { .. }
            | Query::FieldExists { .. }
            | Query::PointBox { .. }
            | Query::LatLonBox { .. }
            | Query::LatLonDistance { .. } => create_column_weight(q, boost),
            Query::Wildcard { field, pattern } => Weight::MultiTerm {
                field: field.clone(),
                automaton: crate::automaton::wildcard_to_automaton(pattern.as_bytes()),
                score: boost,
            },
            Query::Fuzzy {
                field,
                term,
                max_edits,
            } => Weight::MultiTerm {
                field: field.clone(),
                automaton: fuzzy_automaton(term.as_bytes(), usize::from(*max_edits)),
                score: boost,
            },
            Query::Regexp { field, pattern } => Weight::MultiTerm {
                field: field.clone(),
                automaton: crate::automaton::regexp_to_automaton(pattern).unwrap_or_else(|_| {
                    crate::automaton::Automaton::compile(&crate::automaton::Nfa::word(b""))
                }),
                score: boost,
            },
            Query::Prefix { field, prefix } => {
                // prefix = wildcard `prefix*`
                let mut pattern = prefix.as_bytes().to_vec();
                pattern.push(b'*');
                Weight::MultiTerm {
                    field: field.clone(),
                    automaton: crate::automaton::wildcard_to_automaton(&pattern),
                    score: boost,
                }
            }
            Query::Knn { field, vector, k } => Weight::Knn {
                field: field.clone(),
                vector: vector.clone(),
                k: *k,
            },
            Query::Term(term) => {
                let sim = self.term_sim_weight(&term.field, &[(term.bytes.clone(), boost)]);
                Weight::Term {
                    term: term.clone(),
                    sim,
                }
            }
            Query::Boolean(b) => Weight::Boolean {
                clauses: b
                    .clauses
                    .iter()
                    .map(|(q, o)| {
                        let scoring = matches!(o, Occur::Must | Occur::Should);
                        (self.create_weight(q, if scoring { boost } else { 0.0 }), *o)
                    })
                    .collect(),
                min_should_match: b.minimum_should_match,
            },
            Query::Phrase(p) => {
                let pairs: Vec<(Vec<u8>, f32)> =
                    p.terms.iter().map(|(t, _)| (t.clone(), boost)).collect();
                let sim = self.term_sim_weight(&p.field, &pairs);
                Weight::Phrase {
                    field: p.field.clone(),
                    terms: p.terms.clone(),
                    sim,
                    slop: p.slop,
                }
            }
            Query::Intervals { field, source } => Weight::Intervals {
                field: field.clone(),
                source: source.clone(),
                score: boost,
            },
            Query::FunctionScore(fs) => Weight::FunctionScore {
                inner: Box::new(self.create_weight(&fs.inner, boost * fs.boost)),
                source: fs.source.clone(),
                boost: fs.boost,
            },
            Query::FunctionRange(fr) => Weight::FunctionRange {
                source: fr.source.clone(),
                lower: fr.lower,
                upper: fr.upper,
                score: boost * fr.score,
            },
            Query::Span { field, query } => Weight::Span {
                field: field.clone(),
                query: query.clone(),
                sim: self.span_sim_weight(field, query, boost),
            },
            Query::TermRange {
                field,
                lower,
                upper,
                include_lower,
                include_upper,
            } => Weight::MultiTerm {
                field: field.clone(),
                automaton: crate::automaton::Automaton::compile(
                    &crate::automaton::Nfa::byte_range(
                        lower.as_deref(),
                        upper.as_deref(),
                        *include_lower,
                        *include_upper,
                    ),
                ),
                score: boost,
            },
            Query::TermInSet { field, terms } => Weight::TermInSet {
                field: field.clone(),
                terms: std::sync::Arc::clone(terms),
                score: boost,
            },
            Query::NGramPhrase { phrase, .. } => {
                // the rewrite collapses the n-gram phrase before the weight is
                // built; the defensive path scores it as its phrase
                let pairs: Vec<(Vec<u8>, f32)> = phrase
                    .terms
                    .iter()
                    .map(|(t, _)| (t.clone(), boost))
                    .collect();
                let sim = self.term_sim_weight(&phrase.field, &pairs);
                Weight::Phrase {
                    field: phrase.field.clone(),
                    terms: phrase.terms.clone(),
                    sim,
                    slop: phrase.slop,
                }
            }
            Query::DisjunctionMax(d) => Weight::DisjunctionMax {
                disjuncts: d
                    .disjuncts
                    .iter()
                    .map(|q| self.create_weight(q, boost))
                    .collect(),
                tie_breaker: d.tie_breaker,
            },
            Query::MultiPhrase(m) => {
                // every alternative occurrence contributes its stats (Lucene's
                // allTermStats includes duplicates across slots)
                let pairs: Vec<(Vec<u8>, f32)> = m
                    .slots
                    .iter()
                    .flat_map(|(alts, _)| alts.iter().map(move |t| (t.clone(), boost)))
                    .collect();
                Weight::MultiPhrase {
                    field: m.field.clone(),
                    slots: m.slots.clone(),
                    sim: self.term_sim_weight(&m.field, &pairs),
                    slop: m.slop,
                }
            }
            Query::Synonym(s) => Weight::Synonym {
                field: s.field.clone(),
                terms: s.terms.clone(),
                sim: self.synonym_sim_weight(&s.field, &s.terms, boost),
            },
            Query::Boost(inner, b) => self.create_weight(inner, boost * b),
            Query::ConstantScore(inner) => Weight::ConstantScore {
                inner: Box::new(self.create_weight(inner, 0.0)),
                score: boost,
            },
            Query::MatchAll => Weight::MatchAll { score: boost },
            Query::SoftDeleted => Weight::SoftDeleted { score: boost },
            Query::MatchNoDocs | Query::MatchNone => Weight::MatchNone,
        }
    }

    /// The top `n` hits by score, plus the hit count (exact up to 1000 hits).
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] for a phrase query on a field without positions.
    pub fn search(&self, query: &Query, n: usize) -> Result<TopDocs> {
        self.validate_query(query)?;
        let n = n.max(1);
        let weight = self.create_weight(&query.rewrite(), 1.0);
        let mut parts: Vec<TopScoreDocCollector> = Vec::new();
        if self.concurrency > 1 && self.reader.segments().len() >= self.concurrency {
            // concurrent segment search: each scoped thread collects the top n of its
            // segment partition; the union's top n is the global top n
            let segs = self.reader.segments();
            let bases = self.reader.doc_bases();
            let threads = self.concurrency.min(segs.len());
            let mut results: Vec<Result<TopScoreDocCollector>> = Vec::with_capacity(threads);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let weight = &weight;
                        let chunk_len = segs.len().div_ceil(threads);
                        let lo = t.saturating_mul(chunk_len);
                        let hi = lo.saturating_add(chunk_len);
                        scope.spawn(move || {
                            let mut c = TopScoreDocCollector::new(n, TOTAL_HITS_THRESHOLD);
                            for (seg, &base) in segs
                                .get(lo..hi.min(segs.len()))
                                .unwrap_or(&[])
                                .iter()
                                .zip(bases.get(lo..).unwrap_or(&[]))
                            {
                                c.begin_leaf(base);
                                score_segment(weight, seg, &mut c)?;
                            }
                            Ok(c)
                        })
                    })
                    .collect();
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(Error::Corrupt(
                            "concurrent search thread panicked".into(),
                        ))),
                    }
                }
            });
            for r in results {
                parts.push(r?);
            }
        } else {
            let mut c = TopScoreDocCollector::new(n, TOTAL_HITS_THRESHOLD);
            for (seg, &base) in self.reader.segments().iter().zip(self.reader.doc_bases()) {
                c.begin_leaf(base);
                score_segment(&weight, seg, &mut c)?;
            }
            parts.push(c);
        }
        // merge partitions: total hits sum, lower bounds OR, top n of the union
        let mut c = TopScoreDocCollector::new(n, TOTAL_HITS_THRESHOLD);
        for p in parts {
            c.merge_partition(p);
        }
        Ok(TopDocs {
            total_hits: TotalHits {
                value: c.total_hits,
                relation: if c.hits_lower_bound {
                    TotalHitsRelation::GreaterThanOrEqualTo
                } else {
                    TotalHitsRelation::EqualTo
                },
            },
            score_docs: c
                .top_docs()
                .into_iter()
                .filter_map(|(doc, score)| {
                    Some(ScoreDoc {
                        doc: u32::try_from(doc).ok()?,
                        score,
                    })
                })
                .collect(),
        })
    }

    /// Number of live documents matching `query`. Exact except for multi-term queries
    /// (wildcard/fuzzy/regexp/prefix), where — mirroring Lucene's `IndexSearcher::count`
    /// over the rewritten boolean — the matching terms' document frequencies are summed,
    /// overcounting documents that match several terms.
    ///
    /// # Errors
    /// As for [`IndexSearcher::search`].
    #[allow(clippy::too_many_lines)] // per-weight count dispatch
    pub fn count(&self, query: &Query) -> Result<u64> {
        self.validate_query(query)?;
        let rewritten = query.rewrite();
        // Lucene's count() runs a no-scores weight: a synonym's count path
        // never builds the scoring weight (its BooleanWeight over the terms)
        let weight = match &rewritten {
            Query::Synonym(s) => Weight::Synonym {
                field: s.field.clone(),
                terms: s.terms.clone(),
                sim: None,
            },
            q => self.create_weight(q, 0.0),
        };
        let mut total = 0u64;
        for seg in self.reader.segments() {
            // Fast path: whole-leaf counting for point ranges (O(leaves), no decoding of
            // matching documents).
            if let Weight::FunctionScore { inner, .. } = &weight {
                // the score source does not change the match set: count the
                // inner query's docs on this segment
                let Some(mut inner_scorer) = scorer(inner, seg)? else {
                    continue;
                };
                let mut n = 0u64;
                let mut d = inner_scorer.next_doc(); // a fresh scorer's doc_id() is the -1 sentinel
                while d != NO_MORE_DOCS {
                    n = n.saturating_add(1);
                    d = inner_scorer.next_doc();
                }
                total = total.saturating_add(n);
                continue;
            }
            if let Weight::FunctionRange {
                source,
                lower,
                upper,
                ..
            } = &weight
            {
                let docs = crate::search::function::function_range_docs(seg, source, lower, upper);
                total = total.saturating_add(u64::try_from(docs.len()).unwrap_or(u64::MAX));
                continue;
            }
            let fast = match &weight {
                Weight::Range {
                    field,
                    lower,
                    upper,
                    ..
                } => seg.points_count_docs(field, lower, upper),
                Weight::PointBox {
                    field,
                    lower,
                    upper,
                    ..
                } => seg.points_box_count(field, lower, upper),
                _ => None,
            };
            if let Some(n) = fast {
                total = total.saturating_add(n);
                continue;
            }
            if let Weight::MultiTerm {
                field, automaton, ..
            } = &weight
            {
                total = total.saturating_add(seg.multi_term_doc_freq_sum(field, automaton));
                continue;
            }
            if let Weight::Synonym { field, terms, .. } = &weight {
                // the exact union count over doc-ID-only member postings —
                // Lucene counts the same union exhaustively (BooleanWeight
                // .optCount returns -1 once two clauses have live counts)
                let live = seg.live_docs();
                let mut members: Vec<Box<crate::codec::postings_reader::PostingsEnum<'_>>> =
                    Vec::new();
                let mut df = 0u64;
                for (t, _) in terms {
                    let Some((fi, meta)) = seg.term_meta(field, t) else {
                        continue;
                    };
                    df = df.saturating_add(u64::from(meta.doc_freq));
                    members.push(seg.postings(&fi, &meta, false, false));
                }
                // a single live member counts as its df — Lucene's optCount
                // does the same (TermQuery.count = docFreq without deletions)
                if members.len() == 1 && live.is_none() {
                    total = total.saturating_add(df);
                    continue;
                }
                total = total.saturating_add(union_count_walk(live, &mut members));
                continue;
            }
            if let Weight::DisjunctionMax { disjuncts, .. } = &weight {
                // counting ignores scores and the tie breaker: the count is the
                // union of the disjuncts' docs — Lucene walks its
                // DisjunctionMaxScorer exhaustively the same way
                let all_terms = disjuncts.iter().all(|d| matches!(d, Weight::Term { .. }));
                if all_terms {
                    let live = seg.live_docs();
                    let mut members: Vec<Box<crate::codec::postings_reader::PostingsEnum<'_>>> =
                        Vec::new();
                    for d in disjuncts {
                        let Weight::Term { term, .. } = d else {
                            continue;
                        };
                        let Some((fi, meta)) = seg.term_meta(&term.field, &term.bytes) else {
                            continue;
                        };
                        members.push(seg.postings(&fi, &meta, false, false));
                    }
                    total = total.saturating_add(union_count_walk(live, &mut members));
                    continue;
                }
                // mixed disjuncts fall through to the generic scorer walk
            }
            if let Weight::TermInSet { field, terms, .. } = &weight {
                // a dictionary seek per set term beats the merge join's full
                // dictionary scan (Lucene's binary-search automaton seeks too)
                let sum = terms
                    .iter()
                    .filter_map(|t| seg.term_meta(field, t))
                    .map(|(_, meta)| u64::from(meta.doc_freq))
                    .sum::<u64>();
                total = total.saturating_add(sum);
                continue;
            }
            if let Weight::SoftDeleted { .. } = &weight {
                // soft-deleted docs that are still hard-live (all of them on a
                // recovery reader; none on a normal reader)
                let Some(soft) = seg.soft_docs() else {
                    continue;
                };
                let live = seg.live_docs();
                let n = soft
                    .iter_marked()
                    .into_iter()
                    .filter(|&d| is_live(live, i32::try_from(d).unwrap_or(NO_MORE_DOCS)))
                    .count();
                total = total.saturating_add(u64::try_from(n).unwrap_or(0));
                continue;
            }
            // Filter(term) + Filter(points-backed range): count through the
            // contiguous value-sorted slice and the term's sequential postings
            // — the chase's per-doc advances never touch these documents
            if let Weight::Boolean {
                clauses,
                min_should_match: 0,
            } = &weight
                && clauses.len() == 2
                && clauses
                    .iter()
                    .all(|(_, o)| matches!(o, Occur::Must | Occur::Filter))
            {
                // the guard above guarantees exactly two clauses
                #[allow(clippy::indexing_slicing)]
                let (a, b) = (&clauses[0].0, &clauses[1].0);
                let pair = match (a, b) {
                    (
                        Weight::Term { term, .. },
                        Weight::Range {
                            field,
                            lower,
                            upper,
                            ..
                        },
                    )
                    | (
                        Weight::Range {
                            field,
                            lower,
                            upper,
                            ..
                        },
                        Weight::Term { term, .. },
                    ) => Some((term, field, lower, upper)),
                    _ => None,
                };
                if let Some((term, field, lower, upper)) = pair {
                    let scored = seg.count_term_points_conjunction(
                        &term.field,
                        &term.bytes,
                        field,
                        lower,
                        upper,
                    );
                    if let Some(n) = scored {
                        total = total.saturating_add(n);
                        continue;
                    }
                }
            }
            // Pure-conjunction fast path (every clause MUST or FILTER, no scoring): lead
            // with the cheapest sub-scorer and chase it with the others — the generic
            // ConjunctionScorer pays a min/argmin re-scan over all subs per candidate.
            if let Weight::Boolean {
                clauses,
                min_should_match,
            } = &weight
                && *min_should_match == 0
                && clauses
                    .iter()
                    .all(|(_, occur)| matches!(occur, Occur::Must | Occur::Filter))
            {
                let mut subs: Vec<BoxScorer> = Vec::with_capacity(clauses.len());
                let mut dead = false;
                for (cw, _) in clauses {
                    if let Some(s) = scorer(cw, seg)? {
                        subs.push(s);
                    } else {
                        subs.clear();
                        dead = true;
                        break;
                    }
                }
                if dead {
                    continue;
                }
                let lead = subs
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.cost())
                    .map(|(i, _)| i)
                    .unwrap_or_default();
                let mut lead = subs.swap_remove(lead);
                let live = seg.live_docs();
                let mut n = 0u64;
                let mut d = lead.next_doc();
                'walk: while d != NO_MORE_DOCS {
                    for s in &mut subs {
                        if s.doc_id() < d {
                            // very short hops walk forward (sequential decode
                            // beats the block-skip machinery); longer hops skip
                            let gap = i64::from(d).saturating_sub(i64::from(s.doc_id()));
                            let got = if gap <= 8 {
                                s.advance_sequential(d)
                            } else {
                                s.advance(d)
                            };
                            if got > d {
                                d = lead.advance(got);
                                continue 'walk;
                            }
                        }
                    }
                    n = n.saturating_add(u64::from(is_live(live, d)));
                    d = lead.next_doc();
                }
                total = total.saturating_add(n);
                continue;
            }
            if let Some(mut s) = scorer(&weight, seg)? {
                let live = seg.live_docs();
                loop {
                    let d = s.next_doc();
                    if d == NO_MORE_DOCS {
                        break;
                    }
                    total = total.saturating_add(u64::from(is_live(live, d)));
                }
            }
        }
        Ok(total)
    }
}

/// The exact union count of doc-ID-only member postings on one segment: a
/// min-frontier walk with cached member heads — the min fold reads plain
/// i32s, and only members AT the frontier pay the virtual `next_doc`.
fn union_count_walk(
    live: Option<&LiveDocs>,
    members: &mut [Box<crate::codec::postings_reader::PostingsEnum<'_>>],
) -> u64 {
    // the common two-member case with no deleted docs: a two-pointer merge
    // over the members' decoded packed windows (Lucene counts the same union
    // per DocIdStream block); sparse bitset blocks step per-doc inside
    if members.len() == 2
        && live.is_none()
        && let Some((a, rest)) = members.split_first_mut()
        && let Some(b) = rest.first_mut()
    {
        return a.pair_union_count(b);
    }
    let mut heads: Vec<i32> = members.iter_mut().map(|m| m.next_doc()).collect();
    let mut doc: i32 = heads.iter().copied().fold(NO_MORE_DOCS, i32::min);
    let mut n = 0u64;
    while doc != NO_MORE_DOCS {
        n = n.saturating_add(u64::from(is_live(live, doc)));
        // only members AT the frontier advance; members ahead of it keep
        // their future docs
        let mut next = NO_MORE_DOCS;
        for (h, m) in heads.iter_mut().zip(members.iter_mut()) {
            if *h == doc {
                *h = m.next_doc();
            }
            if *h < next {
                next = *h;
            }
        }
        doc = next;
    }
    n
}

/// Term/boost pairs over a span tree's distinct leaf terms.
type TermBoosts = Vec<(Vec<u8>, f32)>;

/// The distinct-leaf-term statistics of a span tree, with the query boost.
fn span_leaf_stats(
    reader: &DirectoryReader,
    field: &str,
    query: &crate::search::span::SpanQuery,
    boost: f32,
) -> Option<(CollectionStats, TermBoosts)> {
    let c = reader.collection_stats(field)?;
    let pairs: Vec<(Vec<u8>, f32)> = query.leaf_terms().into_iter().map(|t| (t, boost)).collect();
    Some((c, pairs))
}

fn term_scorer<'a>(
    seg: &'a SegmentReader,
    term: &Term,
    sim: &Bm25,
    top_level: bool,
) -> Option<TermScorer<'a>> {
    let (field, meta) = seg.term_meta(&term.field, &term.bytes)?;
    let pe = seg.postings(&field, &meta, false, false);
    Some(TermScorer::new(
        pe,
        sim.clone(),
        seg.norms(field.number),
        top_level,
    ))
}

/// The synonym union scorer over one segment, or `None` when no member term
/// exists there.
fn synonym_scorer<'a>(
    seg: &'a SegmentReader,
    field: &str,
    terms: &[(Vec<u8>, f32)],
    sim: Option<&SimWeight>,
) -> Option<crate::search::scorer::SynonymScorer<'a>> {
    let sim = sim?;
    let info = seg.field_infos().get(field)?;
    let mut postings = Vec::with_capacity(terms.len());
    for (t, boost) in terms {
        let Some((fi, meta)) = seg.term_meta(field, t) else {
            continue;
        };
        postings.push((seg.postings(&fi, &meta, false, false), *boost));
    }
    (!postings.is_empty()).then(|| {
        crate::search::scorer::SynonymScorer::new(postings, sim.clone(), seg.norms(info.number))
    })
}

/// Doc-at-a-time scorer for a non-BM25 term weight.
fn sim_term_scorer<'a>(
    seg: &'a SegmentReader,
    term: &Term,
    sim: &SimWeight,
) -> Option<BoxScorer<'a>> {
    let (field, meta) = seg.term_meta(&term.field, &term.bytes)?;
    let pe = seg.postings(&field, &meta, false, false);
    Some(Box::new(crate::search::scorer::SimTermScorer::new(
        pe,
        sim.clone(),
        seg.norms(field.number),
    )))
}

/// A clause that is a (possibly boosted, already folded into `sim`) BM25 term — the
/// bulk scorers need BM25's impacts; other similarities fall to the generic paths.
const fn as_bm25_term(w: &Weight) -> Option<(&Term, Option<&Bm25>)> {
    match w {
        Weight::Term { term, sim } => match sim {
            Some(SimWeight::Bm25(b)) => Some((term, Some(b))),
            Some(SimWeight::Lm(_)) => None,
            None => Some((term, None)),
        },
        _ => None,
    }
}

/// Scores one segment, using Lucene's specialized bulk scorers where they apply.
#[allow(clippy::too_many_lines)] // one arm per weight shape
fn score_segment(w: &Weight, seg: &SegmentReader, c: &mut TopScoreDocCollector) -> Result<()> {
    let live = seg.live_docs();
    match w {
        Weight::Term {
            term,
            sim: Some(SimWeight::Bm25(bm25)),
        } => {
            if let Some(mut s) = term_scorer(seg, term, bm25, true) {
                score_term(&mut s, c, live);
            }
            return Ok(());
        }
        Weight::Term { sim: None, .. } | Weight::MatchNone => return Ok(()),
        Weight::Phrase {
            field,
            terms,
            sim: sim @ Some(SimWeight::Bm25(_)),
            slop,
        } => {
            if let Some(mut s) = phrase_scorer(seg, field, terms, sim.as_ref(), *slop)? {
                s.score_top_k(c, live);
            }
            return Ok(());
        }
        Weight::Boolean {
            clauses,
            min_should_match,
        } if clauses.iter().all(|(w, _)| as_bm25_term(w).is_some()) => {
            let only = |o: &[Occur]| clauses.iter().all(|(_, x)| o.contains(x));
            let musts = clauses.iter().filter(|(_, o)| *o == Occur::Must).count();
            if only(&[Occur::Should]) && *min_should_match <= 1 {
                // MaxScoreBulkScorer over the terms present in this segment
                let scorers: Vec<TermScorer> = clauses
                    .iter()
                    .filter_map(|(w, _)| {
                        as_bm25_term(w).and_then(|(t, sim)| term_scorer(seg, t, sim?, false))
                    })
                    .collect();
                let mut scorers = scorers;
                if scorers.len() > 1 {
                    MaxScoreBulkScorer::new(scorers, live).score(c, 0, NO_MORE_DOCS);
                } else if let Some(mut s) = scorers.pop() {
                    // a single clause left in this segment is scored as a top-level term
                    s.set_top_level();
                    score_term(&mut s, c, live);
                }
                return Ok(());
            }
            if only(&[Occur::Must, Occur::Filter]) && musts >= 2 {
                let mut scorers = Vec::with_capacity(clauses.len());
                for (w, _) in clauses {
                    let Some((t, sim)) = as_bm25_term(w) else {
                        return Ok(());
                    };
                    match sim.and_then(|sim| term_scorer(seg, t, sim, false)) {
                        Some(s) => scorers.push(s),
                        None => return Ok(()), // a required term is missing: no matches here
                    }
                }
                BlockMaxConjunctionBulkScorer::new(scorers, live).score(c, 0, NO_MORE_DOCS);
                return Ok(());
            }
        }
        Weight::Synonym {
            field,
            terms,
            sim: sim @ Some(SimWeight::Bm25(_)),
        } => {
            if let Some(mut s) = synonym_scorer(seg, field, terms, sim.as_ref()) {
                s.score_top_k(c, live);
            }
            return Ok(());
        }
        Weight::DisjunctionMax {
            disjuncts,
            tie_breaker,
        } if disjuncts.iter().all(|w| as_bm25_term(w).is_some()) => {
            let mut subs: Vec<TermScorer> = disjuncts
                .iter()
                .filter_map(|w| {
                    as_bm25_term(w).and_then(|(t, sim)| term_scorer(seg, t, sim?, false))
                })
                .collect();
            if subs.is_empty() {
                return Ok(());
            }
            crate::search::term_scorer::dismax_top_k(&mut subs, *tie_breaker, c, live);
            return Ok(());
        }
        Weight::Knn { field, vector, k } => {
            let Some(field) = seg.vector_field(field) else {
                return Ok(());
            };
            // vector node ordinals are segment doc ids (dense fields)
            for (ord, score) in field.search(vector, usize::try_from(*k).unwrap_or(1)) {
                if is_live(live, i32::try_from(ord).unwrap_or(i32::MAX)) {
                    c.collect(i32::try_from(ord).unwrap_or(i32::MAX), score);
                }
            }
            return Ok(());
        }
        _ => {}
    }
    if let Some(mut s) = scorer(w, seg)? {
        loop {
            let d = s.next_doc();
            if d == NO_MORE_DOCS {
                break;
            }
            let keep = is_live(live, d);
            if keep {
                c.collect(d, s.score());
            }
        }
    }
    Ok(())
}

/// Column-backed weights (numeric ranges and doc-value existence).
#[allow(clippy::too_many_lines)] // one arm per query shape
fn create_column_weight(q: &Query, boost: f32) -> Weight {
    match q {
        Query::I64Range {
            field,
            lower,
            upper,
        } => Weight::Range {
            field: field.clone(),
            lower: lower.map(SortValue::I64),
            upper: upper.map(SortValue::I64),
            score: boost,
        },
        Query::F64Range {
            field,
            lower,
            upper,
        } => Weight::Range {
            field: field.clone(),
            lower: lower.map(SortValue::F64),
            upper: upper.map(SortValue::F64),
            score: boost,
        },
        Query::FieldExists { field } => Weight::Exists {
            field: field.clone(),
            score: boost,
        },
        Query::PointBox {
            field,
            lower,
            upper,
        } => Weight::PointBox {
            field: field.clone(),
            lower: lower.clone(),
            upper: upper.clone(),
            score: boost,
        },
        Query::LatLonDistance {
            field,
            latitude,
            longitude,
            radius_meters,
        } => Weight::LatLonDistance {
            field: field.clone(),
            latitude: *latitude,
            longitude: *longitude,
            radius_meters: *radius_meters,
            score: boost,
        },
        Query::LatLonBox {
            field,
            min_latitude,
            max_latitude,
            min_longitude,
            max_longitude,
        } => {
            // Lucene's LatLonPoint.newBoxQuery: the minimum bounds quantize
            // through ceil, the maximum through floor, so the box includes
            // every cell it touches; lat = 90 can never match. The exact
            // float comparisons are Lucene's (the values must be the same
            // double, not nearly the same).
            #[allow(clippy::float_cmp)]
            if *min_latitude == 90.0 || (*min_longitude == 180.0 && *max_longitude == 180.0) {
                return Weight::MatchNone;
            }
            let lower = [
                i64::from(encode_latitude_ceil(*min_latitude)),
                i64::from(encode_longitude_ceil(*min_longitude)),
            ];
            let upper = [
                i64::from(encode_latitude(*max_latitude)),
                i64::from(encode_longitude(*max_longitude)),
            ];
            if *max_longitude < *min_longitude {
                // the box crosses the date line: OR of two boxes with the
                // longitude open on opposite sides
                let mut left_lower = lower;
                left_lower[1] = i64::from(i32::MIN);
                let mut right_upper = upper;
                right_upper[1] = i64::from(i32::MAX);
                Weight::Boolean {
                    clauses: vec![
                        (
                            Weight::PointBox {
                                field: field.clone(),
                                lower: left_lower.to_vec(),
                                upper: upper.to_vec(),
                                score: boost,
                            },
                            Occur::Should,
                        ),
                        (
                            Weight::PointBox {
                                field: field.clone(),
                                lower: lower.to_vec(),
                                upper: right_upper.to_vec(),
                                score: boost,
                            },
                            Occur::Should,
                        ),
                    ],
                    min_should_match: 1,
                }
            } else {
                Weight::PointBox {
                    field: field.clone(),
                    lower: lower.to_vec(),
                    upper: upper.to_vec(),
                    score: boost,
                }
            }
        }
        _ => Weight::MatchNone,
    }
}

/// The soft-deleted, still-hard-live documents of the segment, as a constant scorer.
fn soft_deleted_scorer(seg: &SegmentReader, score: f32) -> Option<BoxScorer<'_>> {
    let soft = seg.soft_docs()?;
    let live = seg.live_docs();
    let docs: Vec<u32> = soft
        .iter_marked()
        .into_iter()
        .filter(|&d| is_live(live, i32::try_from(d).unwrap_or(NO_MORE_DOCS)))
        .collect();
    (!docs.is_empty())
        .then(|| -> BoxScorer { Box::new(crate::search::scorer::RangeScorer::new(docs, score)) })
}

pub(super) fn is_live(live: Option<&LiveDocs>, doc: i32) -> bool {
    u32::try_from(doc).is_ok_and(|d| live.is_none_or(|l| l.get(d)))
}

/// The documents whose position intervals satisfy the source, at a constant
/// score (Lucene's `IntervalQuery` scores constantly).
fn intervals_scorer(
    seg: &SegmentReader,
    field: &str,
    source: &crate::search::intervals::IntervalsSource,
) -> Option<Vec<u32>> {
    let ev = crate::search::intervals::IntervalEval::new(seg, field);
    let mut docs = Vec::new();
    let mut scratch = Vec::new();
    for doc in 0..i32::try_from(seg.max_doc()).unwrap_or(i32::MAX) {
        if !is_live(seg.live_docs(), doc) {
            continue;
        }
        if ev.eval(source, doc, &mut scratch) && !scratch.is_empty() {
            docs.push(u32::try_from(doc).unwrap_or(u32::MAX));
        }
    }
    (!docs.is_empty()).then_some(docs)
}

/// Lucene's `FuzzyQuery` automaton (default settings): the full term within Damerau-
/// Levenshtein distance `max_edits` with transpositions; no prefix anchoring.
/// Determinization memo for the fuzzy pipeline: Lucene compiles the Levenshtein
/// automaton once per query object (its `FuzzyQuery` ctor) and reuses it across
/// weights, while re-determinizing per weight dominated repeated fuzzy counts.
/// The compiled automaton is a pure function of (term, `max_edits`), so a
/// bounded process-wide memo is safe (cleared when full; a poisoned lock just
/// recomputes).
type FuzzyMemo =
    std::collections::HashMap<(Vec<u8>, usize), std::sync::Arc<crate::automaton::Automaton>>;

fn fuzzy_automaton(bytes: &[u8], max_edits: usize) -> crate::automaton::Automaton {
    static MEMO: std::sync::OnceLock<std::sync::Mutex<FuzzyMemo>> = std::sync::OnceLock::new();
    let map = MEMO.get_or_init(std::default::Default::default);
    let key = (bytes.to_vec(), max_edits);
    if let Ok(guard) = map.lock()
        && let Some(aut) = guard.get(&key)
    {
        return aut.as_ref().clone();
    }
    let aut = std::sync::Arc::new(crate::automaton::Automaton::compile(
        &crate::automaton::Nfa::levenshtein(bytes, max_edits),
    ));
    if let Ok(mut guard) = map.lock() {
        if guard.len() >= 4096 {
            guard.clear();
        }
        let _ = guard.insert(key, std::sync::Arc::clone(&aut));
    }
    aut.as_ref().clone()
}

/// Expands a multi-term query against the segment's term dictionary (every term matching
/// the automaton) and returns the union of its postings as a doc list at a constant score.
fn multi_term_scorer<'a>(
    seg: &'a SegmentReader,
    field: &str,
    automaton: &crate::automaton::Automaton,
    score: f32,
) -> Option<BoxScorer<'a>> {
    let info = seg.field_infos().get(field)?;
    let mut docs: Vec<u32> = Vec::new();
    for (_, meta) in seg.terms_intersect(field, automaton) {
        let mut postings = seg.postings(info, &meta, false, false);
        loop {
            let d = postings.next_doc();
            if d == crate::codec::postings_reader::NO_MORE_DOCS {
                break;
            }
            docs.push(u32::try_from(d).unwrap_or(u32::MAX));
        }
    }
    docs.sort_unstable();
    docs.dedup();
    if docs.is_empty() {
        None
    } else {
        Some(Box::new(crate::search::scorer::RangeScorer::new(
            docs, score,
        )))
    }
}

/// At least `min_match` (and at least one) of `subs`; `None` if that cannot happen.
fn disjunction(mut subs: Vec<BoxScorer<'_>>, min_match: usize) -> Option<BoxScorer<'_>> {
    if subs.len() < min_match.max(1) {
        return None;
    }
    if subs.len() == 1 {
        return subs.pop();
    }
    Some(Box::new(DisjunctionScorer::new(subs, min_match)))
}

/// All of `subs` (flag: whether the clause scores); a lone scoring clause is used directly.
fn conjunction(mut subs: Vec<(BoxScorer<'_>, bool)>) -> Option<BoxScorer<'_>> {
    match subs.as_slice() {
        [] => None,
        [(_, true)] => subs.pop().map(|(s, _)| s),
        _ => Some(Box::new(ConjunctionScorer::new(subs))),
    }
}

/// Exact-phrase scorer for one segment, or `None` if some term is absent there.
fn phrase_scorer<'a>(
    seg: &'a SegmentReader,
    field: &str,
    terms: &[(Vec<u8>, u32)],
    sim: Option<&SimWeight>,
    slop: u32,
) -> Result<Option<PhraseScorer<'a>>> {
    let Some(info) = seg.field_infos().get(field) else {
        return Ok(None);
    };
    if info.index_options.is_indexed_without_positions() {
        return Err(Error::IllegalArgument(format!(
            "field \"{field}\" was indexed without position data; cannot run a phrase query"
        )));
    }
    let Some(sim) = sim else { return Ok(None) };
    let mut postings = Vec::with_capacity(terms.len());
    for (t, pos) in terms {
        let Some((fi, meta)) = seg.term_meta(field, t) else {
            return Ok(None);
        };
        let pos = i32::try_from(*pos)
            .map_err(|_| Error::IllegalArgument("phrase position too large".into()))?;
        let pe: Box<dyn crate::search::scorer::PhrasePostings + Send + 'a> =
            seg.postings(&fi, &meta, true, false);
        postings.push((pe, pos, vec![t.clone()]));
    }
    Ok(Some(PhraseScorer::new(
        postings,
        sim.clone(),
        seg.norms(info.number),
        slop,
    )))
}

/// A doc-at-a-time scorer for any weight, or `None` if nothing in the segment can match.
#[allow(clippy::too_many_lines)] // per-weight scorer dispatch
pub(super) fn scorer<'a>(w: &Weight, seg: &'a SegmentReader) -> Result<Option<BoxScorer<'a>>> {
    Ok(match w {
        Weight::Range {
            field,
            lower,
            upper,
            score,
        } => {
            // Point-indexed fields intersect the BKD-style leaves; doc-value fields fall
            // back to the in-memory sorted index.
            let docs = seg
                .points_range_docs(field, lower, upper)
                .unwrap_or_else(|| seg.range_docs(field, lower, upper));
            Some(Box::new(crate::search::scorer::RangeScorer::new(
                docs, *score,
            )))
        }
        Weight::PointBox {
            field,
            lower,
            upper,
            score,
        } => seg
            .points_box_docs(field, lower, upper)
            .map(|docs| -> BoxScorer {
                Box::new(crate::search::scorer::RangeScorer::new(docs, *score))
            }),
        Weight::LatLonDistance {
            field,
            latitude,
            longitude,
            radius_meters,
            score,
        } => seg
            .points_geo_distance_docs(field, *latitude, *longitude, *radius_meters)
            .map(|docs| -> BoxScorer {
                Box::new(crate::search::scorer::RangeScorer::new(docs, *score))
            }),
        Weight::Exists { field, score } => {
            let docs = seg.docs_with_value(field);
            if docs.is_empty() {
                None
            } else {
                Some(Box::new(crate::search::scorer::RangeScorer::new(
                    docs, *score,
                )))
            }
        }
        Weight::DisjunctionMax {
            disjuncts,
            tie_breaker,
        } => {
            let mut subs: Vec<BoxScorer> = Vec::with_capacity(disjuncts.len());
            for w in disjuncts {
                if let Some(s) = scorer(w, seg)? {
                    subs.push(s);
                }
            }
            (!subs.is_empty()).then(|| -> BoxScorer {
                Box::new(crate::search::scorer::DisjunctionMaxScorer::new(
                    subs,
                    *tie_breaker,
                ))
            })
        }
        Weight::MultiPhrase {
            field,
            slots,
            sim,
            slop,
        } => {
            let Some(sim) = sim else {
                return Ok(None);
            };
            let Some(info) = seg.field_infos().get(field) else {
                return Ok(None);
            };
            if info.index_options.is_indexed_without_positions() {
                return Err(Error::IllegalArgument(format!(
                    "field \"{field}\" was indexed without position data; cannot run a phrase query"
                )));
            }
            let mut phrase_postings: Vec<crate::search::scorer::PhraseSlot<'a>> =
                Vec::with_capacity(slots.len());
            for (alts, pos) in slots {
                let pos = i32::try_from(*pos)
                    .map_err(|_| Error::IllegalArgument("phrase position too large".into()))?;
                let mut subs: Vec<Box<dyn crate::search::scorer::PhrasePostings + Send + 'a>> =
                    Vec::with_capacity(alts.len());
                let mut set = Vec::with_capacity(alts.len());
                for t in alts {
                    let Some((fi, meta)) = seg.term_meta(field, t) else {
                        continue;
                    };
                    let pe: Box<dyn crate::search::scorer::PhrasePostings + Send + 'a> =
                        seg.postings(&fi, &meta, true, false);
                    subs.push(pe);
                    set.push(t.clone());
                }
                if subs.is_empty() {
                    // a slot none of whose terms exists: no match (Lucene's
                    // `if (postings.isEmpty()) return null`)
                    return Ok(None);
                }
                let enum_: Box<dyn crate::search::scorer::PhrasePostings + Send + 'a> =
                    if subs.len() == 1 {
                        subs.swap_remove(0)
                    } else {
                        Box::new(crate::search::scorer::UnionPostings::new(subs))
                    };
                phrase_postings.push((enum_, pos, set));
            }
            (!phrase_postings.is_empty()).then(|| -> BoxScorer {
                Box::new(PhraseScorer::new(
                    phrase_postings,
                    sim.clone(),
                    seg.norms(info.number),
                    *slop,
                ))
            })
        }
        Weight::Synonym { field, terms, sim } => {
            synonym_scorer(seg, field, terms, sim.as_ref()).map(|sc| -> BoxScorer { Box::new(sc) })
        }
        Weight::MultiTerm {
            field,
            automaton,
            score,
        } => multi_term_scorer(seg, field, automaton, *score),
        Weight::TermInSet {
            field,
            terms,
            score,
        } => {
            let Some(info) = seg.field_infos().get(field) else {
                return Ok(None);
            };
            let mut docs: Vec<u32> = Vec::new();
            for (_, meta) in seg.terms_in_set(field, terms) {
                let mut postings = seg.postings(info, &meta, false, false);
                loop {
                    let d = postings.next_doc();
                    if d == crate::codec::postings_reader::NO_MORE_DOCS {
                        break;
                    }
                    docs.push(u32::try_from(d).unwrap_or(u32::MAX));
                }
            }
            docs.sort_unstable();
            docs.dedup();
            (!docs.is_empty()).then(|| -> BoxScorer {
                Box::new(crate::search::scorer::RangeScorer::new(docs, *score))
            })
        }
        // knn scores are per-document similarities and feed the collector directly in
        // `score_segment`; a knn clause nested in a boolean query is not supported.
        Weight::Knn { .. } | Weight::MatchNone => None,
        Weight::Term { term, sim } => sim.as_ref().and_then(|sim| match sim {
            SimWeight::Bm25(b) => {
                term_scorer(seg, term, b, false).map(|s| -> BoxScorer { Box::new(s) })
            }
            other @ SimWeight::Lm(_) => sim_term_scorer(seg, term, other),
        }),
        Weight::MatchAll { score } => Some(Box::new(MatchAllScorer::new(seg.max_doc(), *score))),
        Weight::SoftDeleted { score } => soft_deleted_scorer(seg, *score),
        Weight::ConstantScore { inner, score } => {
            scorer(inner, seg)?.map(|s| -> BoxScorer { Box::new(ConstantScorer::new(s, *score)) })
        }
        Weight::Phrase {
            field,
            terms,
            sim,
            slop,
        } => phrase_scorer(seg, field, terms, sim.as_ref(), *slop)?
            .map(|s| -> BoxScorer { Box::new(s) }),
        Weight::Span { field, query, sim } => {
            span_scorer(seg, field, query, sim.as_ref())?.map(|s| -> BoxScorer { Box::new(s) })
        }
        Weight::FunctionScore {
            inner,
            source,
            boost,
        } => scorer(inner, seg)?.map(|s| -> BoxScorer {
            Box::new(crate::search::function::FunctionScorer::new(
                s,
                source.clone(),
                seg,
                *boost,
            ))
        }),
        Weight::FunctionRange {
            source,
            lower,
            upper,
            score,
        } => {
            let docs = crate::search::function::function_range_docs(seg, source, lower, upper);
            (!docs.is_empty()).then(|| -> BoxScorer {
                Box::new(crate::search::scorer::RangeScorer::new(docs, *score))
            })
        }
        Weight::Intervals {
            field,
            source,
            score,
        } => intervals_scorer(seg, field, source).map(|docs| -> BoxScorer {
            Box::new(crate::search::scorer::RangeScorer::new(docs, *score))
        }),
        Weight::Boolean {
            clauses,
            min_should_match,
        } => {
            let msm = *min_should_match;
            let mut required: Vec<(BoxScorer, bool)> = Vec::new();
            let mut optional: Vec<BoxScorer> = Vec::new();
            let mut prohibited: Vec<BoxScorer> = Vec::new();
            for (cw, occur) in clauses {
                let s = scorer(cw, seg)?;
                match (occur, s) {
                    (Occur::Must | Occur::Filter, None) => return Ok(None),
                    (Occur::Must, Some(s)) => required.push((s, true)),
                    (Occur::Filter, Some(s)) => required.push((s, false)),
                    (Occur::Should, Some(s)) => optional.push(s),
                    (Occur::MustNot, Some(s)) => prohibited.push(s),
                    (_, None) => {}
                }
            }
            let main = if required.is_empty() {
                let Some(any) = disjunction(optional, msm) else {
                    return Ok(None);
                };
                any
            } else {
                if msm > 0 {
                    let Some(any) = disjunction(std::mem::take(&mut optional), msm) else {
                        return Ok(None);
                    };
                    required.push((any, true));
                }
                let Some(req) = conjunction(required) else {
                    return Ok(None);
                };
                match disjunction(optional, 1) {
                    Some(opt) => Box::new(ReqOptScorer::new(req, opt)),
                    None => req,
                }
            };
            Some(match disjunction(prohibited, 1) {
                Some(excl) => Box::new(ReqExclScorer::new(main, excl)),
                None => main,
            })
        }
    })
}
