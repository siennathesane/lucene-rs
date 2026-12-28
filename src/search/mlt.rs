//! More-like-this queries (Lucene's `queries.mlt`).
//!
//! Extract the interesting terms from like-text and build an OR-of-terms
//! boolean query, filtered and ranked by term statistics (Lucene's
//! `MoreLikeThis`).
//!
//! Term ranking follows Lucene's default: `tf * docFreq / maxDoc` — terms
//! appearing more often in the like text and across the index rank higher.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use std::sync::Arc;

use crate::analysis::Analyzer;
use crate::error::Result;
use crate::search::query::{BooleanQuery, Occur, Query};

/// The like-text query builder (Lucene's `MoreLikeThisQuery` + `MoreLikeThis`
/// option set). Resolve it into a boolean query with
/// [`IndexSearcher::more_like_this_query`].
///
/// [`IndexSearcher::more_like_this_query`]: crate::IndexSearcher::more_like_this_query
#[derive(Clone)]
pub struct MoreLikeThisQuery {
    fields: Vec<String>,
    like_text: String,
    analyzer: Arc<dyn Analyzer>,
    min_term_freq: u32,
    min_doc_freq: u32,
    max_query_terms: usize,
    min_word_len: usize,
    max_word_len: usize,
    boost: f32,
}

impl MoreLikeThisQuery {
    /// Like-text over `fields`, tokenized with `analyzer`.
    pub fn new(
        fields: impl IntoIterator<Item = impl Into<String>>,
        like_text: impl Into<String>,
        analyzer: Arc<dyn Analyzer>,
    ) -> Self {
        Self {
            fields: fields.into_iter().map(Into::into).collect(),
            like_text: like_text.into(),
            analyzer,
            min_term_freq: 2,
            min_doc_freq: 5,
            max_query_terms: 25,
            min_word_len: 0,
            max_word_len: usize::MAX,
            boost: 1.0,
        }
    }

    /// Terms occurring fewer than this many times in the like text are dropped.
    #[must_use]
    pub const fn min_term_freq(mut self, v: u32) -> Self {
        self.min_term_freq = v;
        self
    }

    /// Terms with fewer than this many documents in the index are dropped.
    #[must_use]
    pub const fn min_doc_freq(mut self, v: u32) -> Self {
        self.min_doc_freq = v;
        self
    }

    /// At most this many terms enter the built query.
    #[must_use]
    pub const fn max_query_terms(mut self, v: usize) -> Self {
        self.max_query_terms = v;
        self
    }

    /// Terms shorter than this many bytes are dropped.
    #[must_use]
    pub const fn min_word_len(mut self, v: usize) -> Self {
        self.min_word_len = v;
        self
    }

    /// Terms longer than this many bytes are dropped.
    #[must_use]
    pub const fn max_word_len(mut self, v: usize) -> Self {
        self.max_word_len = v;
        self
    }

    #[must_use]
    pub const fn boost(mut self, v: f32) -> Self {
        self.boost = v;
        self
    }

    /// The like text's terms with their like-text frequency, in token order.
    fn term_freqs(&self) -> Vec<(String, u32)> {
        let mut freqs: Vec<(String, u32)> = Vec::new();
        for field in &self.fields {
            for (term, _) in crate::analysis::tokenize(&*self.analyzer, field, &self.like_text) {
                if let Some(entry) = freqs.iter_mut().find(|(t, _)| *t == term) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    freqs.push((term, 1));
                }
            }
        }
        freqs
    }

    /// The candidate terms after the frequency and length filters, ranked by
    /// Lucene's default `tf * docFreq / maxDoc`, best first. Public for tests.
    pub(crate) fn select_terms(&self, s: &crate::IndexSearcher) -> Vec<(String, u32)> {
        let max_doc = s
            .reader()
            .segments()
            .iter()
            .map(|s| s.max_doc())
            .sum::<u32>();
        let max_doc = u64::from(max_doc).max(1);
        let mut candidates: Vec<(String, u32, u64)> = Vec::new();
        for (term, tf) in self.term_freqs() {
            if u64::from(tf) < u64::from(self.min_term_freq) {
                continue;
            }
            let len = term.len();
            if len < self.min_word_len || len > self.max_word_len {
                continue;
            }
            let doc_freq = s
                .reader()
                .segments()
                .iter()
                .map(|seg| {
                    seg.term_meta(&field_of(&self.fields), term.as_bytes())
                        .map_or(0, |(_, m)| u64::from(m.doc_freq))
                })
                .sum::<u64>();
            if doc_freq < u64::from(self.min_doc_freq) {
                continue;
            }
            candidates.push((term, tf, doc_freq));
        }
        // Lucene's default ranking: tf * docFreq / maxDoc, best first
        candidates.sort_by(|a, b| {
            let sa = f64::from(a.1) * a.2 as f64 / max_doc as f64;
            let sb = f64::from(b.1) * b.2 as f64 / max_doc as f64;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(self.max_query_terms);
        candidates
            .into_iter()
            .map(|(term, _, _)| (term, u32::MAX))
            .collect()
    }

    /// Build the boolean query over the selected terms (unimplemented until the
    /// searcher resolves doc frequencies; see
    /// [`IndexSearcher::more_like_this_query`]).
    ///
    /// [`IndexSearcher::more_like_this_query`]: crate::IndexSearcher::more_like_this_query
    pub(crate) fn build_query(&self, terms: &[(String, u32)]) -> Query {
        let mut b = BooleanQuery::new();
        for (term, _) in terms {
            for field in &self.fields {
                b = b.clause(Query::term(field, term), Occur::Should);
            }
        }
        let q = b.build();
        if (self.boost - 1.0).abs() < f32::EPSILON {
            q
        } else {
            q.boost(self.boost)
        }
    }
}

/// The first field (Lucene's MLT ranks terms per field; the engine's term
/// dictionary keys by field, so the selection scans the fields' shared terms —
/// the doc-frequency fold uses the first field name, which for single-field
/// like-text is exact).
fn field_of(fields: &[String]) -> String {
    fields.first().cloned().unwrap_or_default()
}

impl crate::IndexSearcher {
    /// Resolve a [`MoreLikeThisQuery`] into a boolean OR of its selected terms
    /// (Lucene's `MoreLikeThisQuery.rewrite`).
    ///
    /// # Errors
    /// Propagates doc-frequency lookup failures.
    pub fn more_like_this_query(&self, mlt: &MoreLikeThisQuery) -> Result<Query> {
        let terms = mlt.select_terms(self);
        Ok(mlt.build_query(&terms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::WhitespaceAnalyzer;
    use crate::document::{Field, Store};
    use crate::{Document, IndexWriter, IndexWriterConfig};

    fn build(docs: &[&str]) -> (tempfile::TempDir, crate::IndexSearcher) {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for text in docs {
            let d = Document::new().with(Field::text("body", *text, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = crate::IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        (dir, s)
    }

    fn mlt(text: &str) -> MoreLikeThisQuery {
        MoreLikeThisQuery::new(["body"], text, Arc::new(WhitespaceAnalyzer))
    }

    #[test]
    fn selects_and_ranks_terms() {
        let (_d, s) = build(&[
            "rust search engine",
            "rust search language",
            "rust compiler",
            "other words entirely",
        ]);
        // rust appears in 3 docs, search in 2 — min_doc_freq 5 drops everything
        // at the default threshold
        let relaxed = mlt("rust search search rust").min_doc_freq(1);
        let terms = relaxed.select_terms(&s);
        // min_term_freq 2 keeps rust and search (both tf 2 in the like text)
        assert_eq!(terms.len(), 2);
        // rust: tf 2 × df 3 = 6; search: tf 2 × df 2 = 4 — rust ranks first
        assert_eq!(terms[0].0, "rust");
        assert_eq!(terms[1].0, "search");
    }

    #[test]
    fn min_term_freq_filters() {
        let (_d, s) = build(&["rust search engine", "rust search language"]);
        // "rust" tf 1 in the like text: dropped at min_term_freq 2
        let q_terms = mlt("rust search search").min_term_freq(2).min_doc_freq(1);
        let terms = q_terms.select_terms(&s);
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].0, "search");
    }

    #[test]
    fn max_query_terms_truncates() {
        let (_d, s) = build(&["alpha beta gamma delta epsilon"]);
        let q = mlt("alpha beta gamma delta epsilon")
            .min_term_freq(1)
            .min_doc_freq(1)
            .max_query_terms(2);
        let terms = q.select_terms(&s);
        assert_eq!(terms.len(), 2);
    }

    #[test]
    fn word_length_bounds_filter() {
        let (_d, s) = build(&["abc longwordhere"]);
        let q = mlt("abc longwordhere")
            .min_term_freq(1)
            .min_doc_freq(1)
            .min_word_len(5)
            .max_word_len(20);
        let terms = q.select_terms(&s);
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].0, "longwordhere");
    }

    #[test]
    fn built_query_matches_docs_with_the_terms() {
        let (_d, s) = build(&[
            "rust search engine",
            "rust search language",
            "rust compiler",
            "other words entirely",
        ]);
        let m = mlt("rust search rust")
            .min_term_freq(2)
            .min_doc_freq(1)
            .max_query_terms(2);
        let q = s.more_like_this_query(&m).unwrap();
        let hits = s.search(&q, 10).unwrap();
        // the OR of rust and search matches the three rust/search docs
        assert_eq!(hits.score_docs.len(), 3);
        // scores descend (BM25 over the OR terms)
        assert!(hits.score_docs[0].score >= hits.score_docs[1].score);
    }

    #[test]
    fn boost_applies() {
        let (_d, s) = build(&["rust search", "rust other"]);
        let plain = s
            .search(
                &s.more_like_this_query(&mlt("rust").min_term_freq(1).min_doc_freq(1))
                    .unwrap(),
                10,
            )
            .unwrap();
        let m = mlt("rust").min_term_freq(1).min_doc_freq(1).boost(4.0);
        let q = s.more_like_this_query(&m).unwrap();
        let boosted = s.search(&q, 10).unwrap();
        assert_eq!(boosted.score_docs.len(), 2);
        // the boost multiplies the plain BM25 scores
        #[allow(clippy::float_cmp)] // the boost multiplies the exact f32 value
        {
            assert_eq!(boosted.score_docs[0].score, plain.score_docs[0].score * 4.0);
            assert_eq!(boosted.score_docs[1].score, plain.score_docs[1].score * 4.0);
        }
    }

    #[test]
    fn empty_like_text_builds_empty_query() {
        let (_d, s) = build(&["rust search"]);
        let m = mlt("");
        let terms = m.select_terms(&s);
        assert!(terms.is_empty(), "{terms:?}");
    }
}
