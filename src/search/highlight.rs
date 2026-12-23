//! Query-aware highlighting over indexed token offsets — the role of Lucene's
//! `UnifiedHighlighter`, core subset.
//!
//! Extract the query's terms, read every match of the document through the offsets tier,
//! merge spans into passages split at large gaps, rank passages by how many distinct
//! query terms they cover (then by position), and return the top ones with the match
//! spans inside each fragment.
//!
//! Documented deviation from the full `UnifiedHighlighter`: no passage BM25 re-ranking,
//! no sentence-boundary trimming, no analytic re-analysis (matches come straight from the
//! postings offsets tier).
//!
//! A presentation utility rather than a numeric kernel: offsets arithmetic and slicing are
//! bounds-checked by construction but the lint relaxation keeps the span math readable.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::struct_excessive_bools,
    clippy::multiple_inherent_impl,
    clippy::collapsible_if
)]

use crate::error::{Error, Result};
use crate::search::query::Query;
use crate::search::searcher::IndexSearcher;
use std::collections::BTreeSet;

/// A ranked passage: the fragment text and the match spans inside it (relative to the
/// fragment start).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HighlightPassage {
    /// Byte span of the fragment within the source text.
    pub start: u32,
    pub end: u32,
    /// Distinct query terms covered, and total match spans — the ranking key.
    pub distinct_terms: usize,
    pub matches: usize,
    /// Match spans (byte offsets relative to `start`).
    pub spans: Vec<(u32, u32)>,
}

impl HighlightPassage {
    /// The fragment text (`text[start..end]` of the source).
    #[must_use]
    pub fn fragment<'a>(&self, text: &'a str) -> &'a str {
        let s = self.start as usize;
        let e = self.end as usize;
        text.get(s..e).unwrap_or("")
    }
}

/// Highlighter settings; defaults mirror a compact snippet view.
#[derive(Clone, Copy, Debug)]
pub struct Highlighter {
    /// Maximum number of passages returned.
    pub max_passages: usize,
    /// Matches closer than this many bytes join into one passage.
    pub gap: u32,
    /// Context bytes shown before the first and after the last match of a passage.
    pub context: u32,
}

impl Default for Highlighter {
    fn default() -> Self {
        Self {
            max_passages: 3,
            gap: 80,
            context: 40,
        }
    }
}

impl Highlighter {
    #[must_use]
    pub fn new(max_passages: usize) -> Self {
        Self {
            max_passages: max_passages.max(1),
            ..Self::default()
        }
    }

    /// Highlights `doc`'s occurrences of `query` in `text` (the stored field value).
    ///
    /// # Errors
    /// When the field was indexed without offsets or the query cannot be expanded.
    pub fn highlight(
        &self,
        searcher: &IndexSearcher,
        doc: u32,
        field: &str,
        query: &Query,
        text: &str,
    ) -> Result<Vec<HighlightPassage>> {
        let mut terms = BTreeSet::new();
        let mut leaves = Vec::new();
        collect_query_terms(query, field, &mut terms, &mut leaves);
        let Some((seg, local)) = searcher.reader().locate(doc) else {
            return Err(Error::IllegalArgument(format!("doc {doc} out of range")));
        };
        // multi-term leaves expand against the dictionary of the segment holding the doc
        let mut expanded: Vec<Vec<u8>> = terms.into_iter().collect();
        if !leaves.is_empty() {
            if let Some(ft) = seg.field_terms_by_name(field) {
                for leaf in &leaves {
                    let aut = leaf_automaton(leaf);
                    for (t, _) in ft.intersect(&aut, seg.tim_bytes()) {
                        expanded.push(t);
                    }
                }
            }
        }
        expanded.sort_unstable();
        expanded.dedup();
        if expanded.is_empty() {
            return Ok(Vec::new());
        }
        let Some(info) = seg.field_infos().get(field) else {
            return Ok(Vec::new());
        };
        if !info.index_options.has_offsets() {
            return Err(Error::IllegalArgument(format!(
                "field \"{field}\" was indexed without offsets; cannot highlight"
            )));
        }
        // every match span, tagged by term index
        let mut spans: Vec<(u32, u32, usize)> = Vec::new();
        for (term_idx, term) in expanded.iter().enumerate() {
            let Some((fi, meta)) = seg.term_meta(field, term) else {
                continue;
            };
            let mut pe = seg.postings(&fi, &meta, true, true);
            if pe.advance(i32::try_from(local).unwrap_or(i32::MAX))
                != crate::codec::postings_reader::NO_MORE_DOCS
            {
                let freq = pe.freq();
                for _ in 0..freq {
                    let pos = pe.next_position();
                    let _ = pos;
                    spans.push((pe.start_offset(), pe.end_offset(), term_idx));
                }
            }
        }
        spans.retain(|&(s, e, _)| (s as usize) < text.len() && (e as usize) <= text.len() && e > s);
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        spans.sort_by_key(|&(s, e, _)| (s, e));
        // merge into passages split at gaps
        let mut passages: Vec<HighlightPassage> = Vec::new();
        let mut group: Vec<(u32, u32, usize)> = Vec::new();
        let (context, text_len) = (self.context, u32::try_from(text.len()).unwrap_or(u32::MAX));
        for span in spans {
            let split = group
                .last()
                .is_some_and(|g| span.0.saturating_sub(g.1) > self.gap);
            if split {
                flush_passage(&mut group, &mut passages, context, text_len);
            }
            group.push(span);
        }
        flush_passage(&mut group, &mut passages, context, text_len);
        passages.sort_by(|a, b| {
            b.distinct_terms
                .cmp(&a.distinct_terms)
                .then(b.matches.cmp(&a.matches))
                .then(a.start.cmp(&b.start))
        });
        passages.truncate(self.max_passages);
        Ok(passages)
    }
}

/// A multi-term query leaf, expanded against the term dictionary.
enum MultiLeaf<'a> {
    Wildcard(&'a str),
    Fuzzy(&'a str, u8),
    Regexp(&'a str),
    Prefix(&'a str),
}

fn leaf_automaton(leaf: &MultiLeaf) -> crate::automaton::Automaton {
    use crate::automaton::{Automaton, Nfa, regexp_to_automaton, wildcard_to_automaton};
    match leaf {
        MultiLeaf::Wildcard(p) => wildcard_to_automaton(p.as_bytes()),
        MultiLeaf::Prefix(p) => {
            let mut pattern = p.as_bytes().to_vec();
            pattern.push(b'*');
            wildcard_to_automaton(&pattern)
        }
        MultiLeaf::Fuzzy(t, e) => {
            Automaton::compile(&Nfa::levenshtein(t.as_bytes(), usize::from(*e)))
        }
        MultiLeaf::Regexp(p) => {
            regexp_to_automaton(p).unwrap_or_else(|_| Automaton::compile(&Nfa::word(b"")))
        }
    }
}

/// Emits the accumulated `group` as one passage (relative spans, coverage counts).
fn flush_passage(
    group: &mut Vec<(u32, u32, usize)>,
    out: &mut Vec<HighlightPassage>,
    context: u32,
    text_len: u32,
) {
    if group.is_empty() {
        return;
    }
    let first = group[0].0;
    let last = group.iter().map(|g| g.1).max().unwrap_or(first);
    let start = first.saturating_sub(context);
    let end = (last + context).min(text_len);
    let mut spans: Vec<(u32, u32)> = group
        .iter()
        .map(|&(s, e, _)| (s - start, e - start))
        .collect();
    spans.dedup();
    let distinct: std::collections::HashSet<usize> = group.iter().map(|g| g.2).collect();
    out.push(HighlightPassage {
        start,
        end,
        distinct_terms: distinct.len(),
        matches: group.len(),
        spans,
    });
    group.clear();
}

/// The distinct term bytes and the multi-term leaves of `query` that target `field`
/// (recursing through compound queries).
fn collect_query_terms<'a>(
    q: &'a Query,
    field: &str,
    out: &mut BTreeSet<Vec<u8>>,
    leaves: &mut Vec<MultiLeaf<'a>>,
) {
    match q {
        Query::Term(t) if t.field == field => {
            out.insert(t.bytes.clone());
        }
        Query::Phrase(p) if p.field == field => {
            for (t, _) in &p.terms {
                out.insert(t.clone());
            }
        }
        Query::Wildcard { field: f, pattern } if f == field => {
            leaves.push(MultiLeaf::Wildcard(pattern));
        }
        Query::Prefix { field: f, prefix } if f == field => {
            leaves.push(MultiLeaf::Prefix(prefix));
        }
        Query::Fuzzy {
            field: f,
            term,
            max_edits,
        } if f == field => {
            leaves.push(MultiLeaf::Fuzzy(term, *max_edits));
        }
        Query::Regexp { field: f, pattern } if f == field => {
            leaves.push(MultiLeaf::Regexp(pattern));
        }
        Query::Boolean(b) => {
            for (sub, _) in &b.clauses {
                collect_query_terms(sub, field, out, leaves);
            }
        }
        Query::Boost(inner, _) | Query::ConstantScore(inner) => {
            collect_query_terms(inner, field, out, leaves);
        }
        _ => {}
    }
}
