#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::must_use_candidate,
    clippy::redundant_clone,
    clippy::needless_borrow,
    clippy::option_if_let_else,
    clippy::collapsible_if,
    clippy::unnested_or_patterns,
    clippy::single_match_else,
    clippy::items_after_statements,
    clippy::manual_let_else,
    clippy::uninlined_format_args,
    clippy::option_option,
    clippy::trivially_copy_pass_by_ref,
    clippy::redundant_field_names,
    clippy::let_and_return
)]
//! ML tooling over the reader surface (Lucene's `misc` module utilities).
//!
//! Per-field doc-value statistics ([`DocValuesStats`]), high-frequency terms
//! ([`high_freq_terms`]), index splitting ([`split_by_pk`],
//! [`split_multi_pass`]), and a value-count facet aggregation over sorted doc
//! values ([`value_counts`]) — the ML-dataset workloads.

use crate::error::Result;
use crate::index::doc_values::SortValue;
use std::collections::HashMap;

/// Per-field doc-value statistics (Lucene's `DocValuesStats`): the count of
/// docs carrying a value plus the min/max/mean over the values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocValuesStats {
    /// Documents with at least one value for the field.
    pub count: u64,
    /// Documents without a value (max_doc − count).
    pub missing: u64,
    /// The smallest value (`None` when the field has no values).
    pub min: Option<f64>,
    /// The largest value.
    pub max: Option<f64>,
    /// The mean of the values (`None` when the field has no values).
    pub mean: Option<f64>,
}

/// Compute [`DocValuesStats`] for a numeric doc-value field over the whole
/// index. Non-numeric columns return an empty stats struct.
///
/// # Errors
/// Propagates doc-value decode failures.
pub fn doc_values_stats(reader: &crate::DirectoryReader, field: &str) -> Result<DocValuesStats> {
    let mut count = 0u64;
    let mut total = 0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut max_doc = 0u64;
    for seg in reader.segments() {
        max_doc += u64::from(seg.max_doc());
        for doc in 0..seg.max_doc() {
            let Some(v) = seg.doc_value(field, doc) else {
                continue;
            };
            let v = match v {
                SortValue::I64(n) => n as f64,
                SortValue::F64(f) => f,
                // non-numeric: an empty stats struct
                _ => return Ok(DocValuesStats::default()),
            };
            count += 1;
            total += v;
            min = min.min(v);
            max = max.max(v);
        }
    }
    let has = count > 0;
    Ok(DocValuesStats {
        count,
        missing: max_doc.saturating_sub(count),
        min: has.then_some(min),
        max: has.then_some(max),
        mean: has.then(|| total / count as f64),
    })
}

/// One high-frequency term: text, document frequency, total term frequency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HighFreqTerm {
    pub term: String,
    pub doc_freq: u64,
    pub total_term_freq: u64,
}

/// The top `k` terms of `field` by document frequency (Lucene's
/// `HighFreqTerms` with the default docFreq ordering). Ties break by total
/// term frequency, then by term bytes for determinism.
///
/// # Errors
/// Propagates term-iteration failures.
pub fn high_freq_terms(
    reader: &crate::DirectoryReader,
    field: &str,
    k: usize,
) -> Result<Vec<HighFreqTerm>> {
    // fold per-segment (docFreq, totalTermFreq) per term
    let mut merged: HashMap<Vec<u8>, (u64, u64)> = HashMap::new();
    for seg in reader.segments() {
        let Some(info) = seg.field_infos().get(field) else {
            continue;
        };
        let Some(iter) = seg.terms_iter(info.number) else {
            continue;
        };
        let mut iter = iter;
        while let Some((term, meta)) = iter.next() {
            let entry = merged.entry(term.to_vec()).or_default();
            entry.0 += u64::from(meta.doc_freq);
            entry.1 += meta.total_term_freq;
        }
    }
    let mut terms: Vec<HighFreqTerm> = merged
        .into_iter()
        .map(|(term, (df, ttf))| HighFreqTerm {
            term: String::from_utf8_lossy(&term).to_string(),
            doc_freq: df,
            total_term_freq: ttf,
        })
        .collect();
    terms.sort_by(|a, b| {
        b.doc_freq
            .cmp(&a.doc_freq)
            .then(b.total_term_freq.cmp(&a.total_term_freq))
            .then(a.term.cmp(&b.term))
    });
    terms.truncate(k);
    Ok(terms)
}

/// Split an index into `parts` partitions keyed by a primary-key field's doc
/// values (Lucene's `PKIndexSplitter`).
///
/// Each partition holds a contiguous range of the sorted PK space,
/// `count / parts` documents per partition (earlier partitions take the
/// remainder). The partitions are new index directories under `out_root/pN`.
///
/// # Errors
/// Propagates doc-value or write failures.
pub fn split_by_pk(
    searcher: &crate::IndexSearcher,
    pk_field: &str,
    parts: usize,
    out_root: &std::path::Path,
) -> Result<Vec<usize>> {
    if parts == 0 {
        return Err(crate::error::Error::IllegalArgument(
            "split needs at least one partition".into(),
        ));
    }
    // all docs sorted by the PK value (ties by doc id, like the sort API)
    let mut docs: Vec<(u32, SortValue)> = Vec::new();
    let mut base = 0u32;
    for seg in searcher.reader().segments() {
        for local in 0..seg.max_doc() {
            let Some(v) = seg.doc_value(pk_field, local) else {
                continue;
            };
            docs.push((base + local, v));
        }
        base += seg.max_doc();
    }
    docs.sort_by(|a, b| a.1.compare(&b.1).then(a.0.cmp(&b.0)));
    let per = docs.len().div_ceil(parts);
    let mut sizes = Vec::with_capacity(parts);
    for p in 0..parts {
        let slice = &docs[p * per..((p + 1) * per).min(docs.len())];
        let dir = out_root.join(format!("p{p}"));
        std::fs::create_dir_all(&dir)?;
        let w = crate::IndexWriter::open(&dir, crate::IndexWriterConfig::default())?;
        for (global, _) in slice {
            let d = searcher.doc(*global)?;
            w.add_document(&d)?;
        }
        w.commit()?;
        sizes.push(slice.len());
    }
    Ok(sizes)
}

/// Multi-pass splitting (Lucene's `MultiPassIndexSplitter`).
///
/// Every partition receives every `p`-th document (round-robin), preserving
/// each partition's full document set shape. Returns the per-partition
/// document counts.
///
/// # Errors
/// Propagates write failures.
pub fn split_multi_pass(
    searcher: &crate::IndexSearcher,
    parts: usize,
    out_root: &std::path::Path,
) -> Result<Vec<usize>> {
    if parts == 0 {
        return Err(crate::error::Error::IllegalArgument(
            "split needs at least one partition".into(),
        ));
    }
    let max_doc: u32 = searcher
        .reader()
        .segments()
        .iter()
        .map(|s| s.max_doc())
        .sum();
    let mut sizes = Vec::with_capacity(parts);
    for p in 0..parts {
        let dir = out_root.join(format!("p{p}"));
        std::fs::create_dir_all(&dir)?;
        let w = crate::IndexWriter::open(&dir, crate::IndexWriterConfig::default())?;
        let mut count = 0usize;
        for global in (p as u32)..max_doc {
            if global % parts as u32 != p as u32 {
                continue;
            }
            let d = searcher.doc(global)?;
            w.add_document(&d)?;
            count += 1;
        }
        w.commit()?;
        sizes.push(count);
    }
    Ok(sizes)
}

/// One facet value with its document count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueCount {
    pub value: String,
    pub count: u64,
}

/// Value-count facets over a doc-value field (Lucene's `LongValueFacetCounts`
/// / `StringValueFacetCounts`, over the doc values).
///
/// Every distinct value with the number of documents carrying it, descending
/// by count then ascending by value.
///
/// # Errors
/// Propagates doc-value decode failures.
pub fn value_counts(reader: &crate::DirectoryReader, field: &str) -> Result<Vec<ValueCount>> {
    let mut counts: HashMap<String, u64> = HashMap::new();
    for seg in reader.segments() {
        for doc in 0..seg.max_doc() {
            let Some(v) = seg.doc_value(field, doc) else {
                continue;
            };
            let key = match v {
                SortValue::Keyword(s) => s.clone(),
                SortValue::Binary(b) => String::from_utf8_lossy(b.as_slice()).to_string(),
                SortValue::I64(n) => n.to_string(),
                SortValue::F64(f) => f.to_string(),
            };
            *counts.entry(key).or_default() += 1;
        }
    }
    let mut out: Vec<ValueCount> = counts
        .into_iter()
        .map(|(value, count)| ValueCount { value, count })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then(a.value.cmp(&b.value)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Field, Store};
    use crate::{Document, IndexWriter, IndexWriterConfig};

    fn build(docs: &[(i64, &str)]) -> (tempfile::TempDir, crate::IndexSearcher) {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (n, body) in docs {
            let d = Document::new()
                .with(Field::text("body", *body, Store::No))
                .with(Field::numeric_i64("n", *n, Store::No))
                .with(Field::sorted_keyword("tag", *body, Store::No))
                .with(Field::numeric_i64("pk", *n, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = crate::IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        (dir, s)
    }

    #[test]
    fn doc_values_stats_cover_count_min_max_mean() {
        let (_d, s) = build(&[(1, "a"), (5, "b"), (9, "c")]);
        let stats = doc_values_stats(s.reader(), "n").unwrap();
        assert_eq!(stats.count, 3);
        assert_eq!(stats.missing, 0);
        assert_eq!(stats.min, Some(1.0));
        assert_eq!(stats.max, Some(9.0));
        assert_eq!(stats.mean, Some(5.0));
    }

    #[test]
    fn f64_doc_values_stats() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for f in [2.5f64, 7.5] {
            let d = Document::new()
                .with(Field::text("body", "a", Store::No))
                .with(Field::numeric_f64("f", f, Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let s = crate::IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let stats = doc_values_stats(s.reader(), "f").unwrap();
        assert_eq!(stats.count, 2);
        assert_eq!(stats.min, Some(2.5));
        assert_eq!(stats.max, Some(7.5));
        assert_eq!(stats.mean, Some(5.0));
    }

    #[test]
    fn missing_values_count_into_missing() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let d = Document::new()
            .with(Field::text("body", "a", Store::No))
            .with(Field::numeric_i64("n", 4, Store::No));
        w.add_document(&d).unwrap();
        let d = Document::new().with(Field::text("body", "b", Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s = crate::IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let stats = doc_values_stats(s.reader(), "n").unwrap();
        assert_eq!(stats.count, 1);
        assert_eq!(stats.missing, 1);
        assert_eq!(stats.mean, Some(4.0));
    }

    #[test]
    fn non_numeric_fields_yield_empty_stats() {
        let (_d, s) = build(&[(1, "a")]);
        let stats = doc_values_stats(s.reader(), "tag").unwrap();
        assert_eq!(stats, DocValuesStats::default());
    }

    #[test]
    fn high_freq_terms_rank_by_doc_freq() {
        let (_d, s) = build(&[(1, "rust"), (2, "rust"), (3, "rust"), (4, "other")]);
        // the "tag" field: rust ×3, other ×1
        let terms = high_freq_terms(s.reader(), "tag", 10).unwrap();
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[0].term, "rust");
        assert_eq!(terms[0].doc_freq, 3);
        assert_eq!(terms[1].term, "other");
        // k truncates
        let top1 = high_freq_terms(s.reader(), "tag", 1).unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].term, "rust");
    }

    #[test]
    fn value_counts_rank_descending() {
        let (_d, s) = build(&[(1, "rust"), (2, "rust"), (3, "other"), (4, "rust")]);
        let counts = value_counts(s.reader(), "tag").unwrap();
        assert_eq!(counts.len(), 2);
        assert_eq!(counts[0].value, "rust");
        assert_eq!(counts[0].count, 3);
        assert_eq!(counts[1].value, "other");
        assert_eq!(counts[1].count, 1);
    }

    #[test]
    fn pk_split_partitions_contiguous_pk_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let (_src, s) = build(&[(1, "a"), (5, "b"), (9, "c"), (13, "d"), (17, "e")]);
        let out = dir.path().join("parts");
        let sizes = split_by_pk(&s, "pk", 2, &out).unwrap();
        assert_eq!(sizes, vec![3, 2]);
        for (p, size) in sizes.iter().enumerate() {
            let r = crate::DirectoryReader::open(out.join(format!("p{p}"))).unwrap();
            let n: u32 = r.segments().iter().map(|s| s.max_doc()).sum();
            assert_eq!(n as usize, *size);
        }
    }

    #[test]
    fn multi_pass_split_round_robins() {
        let dir = tempfile::tempdir().unwrap();
        let (_src, s) = build(&[(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]);
        let out = dir.path().join("parts");
        let sizes = split_multi_pass(&s, 2, &out).unwrap();
        assert_eq!(sizes, vec![3, 2]);
        for (p, size) in sizes.iter().enumerate() {
            let r = crate::DirectoryReader::open(out.join(format!("p{p}"))).unwrap();
            let n: u32 = r.segments().iter().map(|s| s.max_doc()).sum();
            assert_eq!(n as usize, *size);
        }
    }

    #[test]
    fn zero_partitions_error() {
        let dir = tempfile::tempdir().unwrap();
        let (_src, s) = build(&[(1, "a")]);
        let out = dir.path().join("parts");
        assert!(split_by_pk(&s, "pk", 0, &out).is_err());
        assert!(split_multi_pass(&s, 0, &out).is_err());
    }

    #[test]
    fn missing_pk_documents_are_skipped_by_the_pk_split() {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        let d = Document::new()
            .with(Field::text("body", "a", Store::No))
            .with(Field::numeric_i64("pk", 1, Store::No));
        w.add_document(&d).unwrap();
        let d = Document::new().with(Field::text("body", "b", Store::No));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
        let s = crate::IndexSearcher::new(crate::DirectoryReader::open(dir.path()).unwrap());
        let out = dir.path().join("parts");
        let sizes = split_by_pk(&s, "pk", 2, &out).unwrap();
        // only the doc with a PK enters the partitions
        assert_eq!(sizes, vec![1, 0]);
    }
}
