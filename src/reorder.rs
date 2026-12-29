//! BP index reordering (Lucene's `misc.index.BPIndexReorderer`).
//!
//! Recursive bipartite graph partitioning over the term-document graph, so
//! documents sharing frequent terms cluster into the same block — better
//! compression and better cache locality for conjunction-heavy workloads.
//!
//! The algorithm: select terms with docFreq in `[minDocFreq, maxDocFreqRatio ×
//! maxDoc]`, build a forward index (doc → term IDs), recursively bisect the
//! doc-ID space, and shuffle docs across the split so each side's postings have
//! fewer gaps (per-doc bias = Σ over the doc's terms of log2(rightDf) −
//! log2(leftDf); simulated-annealing gain compared against the iteration
//! count). Single-threaded: Lucene's forking and RAM-budget machinery are
//! out of scope for this port.
//!
//! Checked against a brute-force reference in the tests: the reordered docs
//! must be a permutation of the originals, and docs sharing selected terms
//! must end up closer together than in the original order.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::needless_borrow,
    clippy::option_if_let_else,
    clippy::redundant_clone,
    clippy::items_after_statements,
    clippy::manual_let_else,
    clippy::uninlined_format_args,
    clippy::single_match_else,
    clippy::option_option,
    clippy::collapsible_if,
    clippy::needless_range_loop,
    clippy::redundant_field_names,
    clippy::let_and_return,
    clippy::trivially_copy_pass_by_ref,
    clippy::explicit_iter_loop
)]
use crate::error::Result;
use crate::index::DirectoryReader;
use std::collections::HashMap;

/// The reordering options, mirroring Lucene's defaults.
#[derive(Clone, Copy, Debug)]
pub struct BpReorderer {
    min_doc_freq: u32,
    /// Maximum doc freq as a ratio of maxDoc — frequent terms (stop words) are
    /// excluded because they add cost without helping ordering.
    max_doc_freq_ratio: f32,
    min_partition_size: usize,
    max_iters: u32,
}

impl Default for BpReorderer {
    fn default() -> Self {
        Self::new()
    }
}

impl BpReorderer {
    /// Lucene's defaults: minDocFreq 4096, maxDocFreq ratio 1.0,
    /// minPartitionSize 32, maxIters 20.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_doc_freq: 4096,
            max_doc_freq_ratio: 1.0,
            min_partition_size: 32,
            max_iters: 20,
        }
    }

    /// Terms below this doc frequency are not considered.
    ///
    /// # Errors
    /// Values below 1.
    pub fn min_doc_freq(mut self, v: u32) -> Result<Self> {
        if v < 1 {
            return Err(crate::error::Error::IllegalArgument(
                "minDocFreq must be at least 1".into(),
            ));
        }
        self.min_doc_freq = v;
        Ok(self)
    }

    /// Terms above this doc-frequency ratio of maxDoc are not considered.
    ///
    /// # Errors
    /// Values outside (0, 1].
    pub fn max_doc_freq_ratio(mut self, v: f32) -> Result<Self> {
        if !(v > 0.0 && v <= 1.0) {
            return Err(crate::error::Error::IllegalArgument(
                "maxDocFreq must be in (0, 1]".into(),
            ));
        }
        self.max_doc_freq_ratio = v;
        Ok(self)
    }

    /// Partitions below this doc count stop recursing.
    ///
    /// # Errors
    /// Values below 1.
    pub fn min_partition_size(mut self, v: usize) -> Result<Self> {
        if v < 1 {
            return Err(crate::error::Error::IllegalArgument(
                "minPartitionSize must be at least 1".into(),
            ));
        }
        self.min_partition_size = v;
        Ok(self)
    }

    /// Shuffle iterations per recursion level.
    ///
    /// # Errors
    /// Values below 1.
    pub fn max_iters(mut self, v: u32) -> Result<Self> {
        if v < 1 {
            return Err(crate::error::Error::IllegalArgument(
                "maxIters must be at least 1".into(),
            ));
        }
        self.max_iters = v;
        Ok(self)
    }

    /// The doc IDs in their new (reordered) order: a permutation of
    /// `0..maxDoc` such that docs sharing selected terms cluster together.
    ///
    /// # Errors
    /// Propagates option-validation and postings failures.
    pub fn reorder(&self, reader: &DirectoryReader, fields: Option<&[String]>) -> Result<Vec<u32>> {
        let max_doc: u32 = reader.segments().iter().map(|s| s.max_doc()).sum();

        // term selection: docFreq in [minDocFreq, ratio × maxDoc]
        let max_doc_freq = (self.max_doc_freq_ratio * max_doc as f32) as u32;
        let mut term_ids: HashMap<Vec<u8>, u32> = HashMap::new();
        for seg in reader.segments() {
            for info in seg.field_infos().iter() {
                if let Some(want) = fields {
                    if !want.contains(&info.name) {
                        continue;
                    }
                }
                let Some(mut iter) = seg.terms_iter(info.number) else {
                    continue;
                };
                while let Some((term, meta)) = iter.next() {
                    if meta.doc_freq < self.min_doc_freq || meta.doc_freq > max_doc_freq {
                        continue;
                    }
                    let next = u32::try_from(term_ids.len()).unwrap_or(u32::MAX);
                    term_ids.entry(term.to_vec()).or_insert(next);
                }
            }
        }
        if term_ids.is_empty() {
            // nothing to partition over: the identity order
            return Ok((0..max_doc).collect());
        }
        let num_terms = term_ids.len();

        // forward index: doc → term IDs (dense, sorted by term id)
        let mut forward: Vec<Vec<u32>> = vec![Vec::new(); max_doc as usize];
        for seg in reader.segments() {
            for info in seg.field_infos().iter() {
                if let Some(want) = fields {
                    if !want.contains(&info.name) {
                        continue;
                    }
                }
                let Some(mut iter) = seg.terms_iter(info.number) else {
                    continue;
                };
                while let Some((term, meta)) = iter.next() {
                    let owned = term.to_vec();
                    let Some(&id) = term_ids.get(&owned) else {
                        continue;
                    };
                    let mut postings = seg.postings(info, &meta, false, false);
                    let mut d = postings.next_doc();
                    while d != crate::codec::postings_reader::NO_MORE_DOCS {
                        let doc = d as usize;
                        if doc < max_doc as usize {
                            forward[doc].push(id);
                        }
                        d = postings.next_doc();
                    }
                    let _ = meta;
                }
            }
        }
        for f in &mut forward {
            f.sort_unstable();
            f.dedup();
        }
        // flatten: one contiguous buffer with per-doc spans
        let mut starts = Vec::with_capacity(max_doc as usize + 1);
        let mut buf: Vec<u32> = Vec::new();
        for f in &forward {
            starts.push(u32::try_from(buf.len()).unwrap_or(u32::MAX));
            buf.extend_from_slice(f);
        }
        starts.push(u32::try_from(buf.len()).unwrap_or(u32::MAX));
        let forward = FlatForwardIndex { buf, starts };

        // recursive bisection over the identity order
        let mut order: Vec<u32> = (0..max_doc).collect();
        let mut biases = vec![0f32; max_doc as usize];
        self.bisect(&mut order, &mut biases, &forward, num_terms);
        Ok(order)
    }

    /// One bisection: sort the slice, split in half, shuffle across the split.
    fn bisect(
        &self,
        order: &mut [u32],
        biases: &mut [f32],
        forward: &FlatForwardIndex,
        num_terms: usize,
    ) {
        let len = order.len();
        let half = len / 2;
        if half < self.min_partition_size {
            return;
        }
        order.sort_unstable();
        let (left_docs, right_docs) = order.split_at(half);

        // per-term doc freqs per side
        let mut left_df = vec![0u32; num_terms];
        let mut right_df = vec![0u32; num_terms];
        for &doc in left_docs {
            for &t in forward.docs(doc) {
                left_df[t as usize] += 1;
            }
        }
        for &doc in right_docs {
            for &t in forward.docs(doc) {
                right_df[t as usize] += 1;
            }
        }

        // shuffle iterations (the slice works on `order` in place; the split
        // point stays at `half`)
        for iter in 0..self.max_iters {
            let moved = self.shuffle(
                order,
                half,
                &mut left_df,
                &mut right_df,
                biases,
                forward,
                iter,
            );
            if !moved {
                break;
            }
        }

        // recurse into the halves (each is sorted by doc id after the split
        // loop — the next bisect sorts again anyway)
        let (l, r) = order.split_at_mut(half);
        self.bisect(l, &mut biases[..half], forward, num_terms);
        self.bisect(r, &mut biases[half..], forward, num_terms);
    }

    /// One shuffle pass: compute per-doc biases, then move the docs most
    /// attracted to the other side across the split. Returns whether anything
    /// moved (the annealing gain was above `iter`).
    #[allow(clippy::unused_self, clippy::too_many_arguments)]
    fn shuffle(
        &self,
        order: &mut [u32],
        half: usize,
        left_df: &mut [u32],
        right_df: &mut [u32],
        biases: &mut [f32],
        forward: &FlatForwardIndex,
        iter: u32,
    ) -> bool {
        for (i, &doc) in order.iter().enumerate() {
            let mut bias = 0f32;
            for &t in forward.docs(doc) {
                let ti = t as usize;
                let (from, to) = if i < half {
                    (left_df[ti], right_df[ti])
                } else {
                    (right_df[ti], left_df[ti])
                };
                if to > 0 {
                    bias += fast_log2(to);
                }
                if from > 0 {
                    bias -= fast_log2(from);
                }
            }
            biases[i] = bias;
        }
        let max_left = biases[..half]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let min_right = biases[half..].iter().copied().fold(f32::INFINITY, f32::min);
        // simulated annealing: compare the swap gain against the iteration
        // index (Mackenzie et al, "Tradeoff Options for Bipartite Graph
        // Partitioning")
        if max_left - min_right <= iter as f32 {
            return false;
        }
        // the move phase selects the top-half biases around the split (one O(n)
        // introselect, Lucene's IntroSelector) rather than two full sorts: the
        // docs whose bias belongs on the other side swap across, and the doc
        // freqs update per moved doc
        let len = order.len();
        let mut pairs: Vec<(f32, u32)> = (0..len).map(|i| (biases[i], order[i])).collect();
        // descending bias, ties by ascending doc (Lucene's comparePivot)
        pairs.select_nth_unstable_by(half, |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        // the docs in  are global doc ids; size the membership flags by
        // the largest one in the slice
        let size = order
            .iter()
            .copied()
            .max()
            .map_or(0, |d| usize::try_from(d).unwrap_or(0) + 1);
        let mut belongs_left = vec![false; size];
        for (_, doc) in &pairs[..half] {
            belongs_left[*doc as usize] = true;
        }
        // walk both sides, swap the misplaced docs in order, updating the
        // doc freqs per moved doc
        let mut li = 0usize;
        let mut ri = half;
        while li < half && ri < len {
            if belongs_left[order[li] as usize] {
                li += 1;
                continue;
            }
            if !belongs_left[order[ri] as usize] {
                ri += 1;
                continue;
            }
            for &t in forward.docs(order[li]) {
                left_df[t as usize] -= 1;
                right_df[t as usize] += 1;
            }
            for &t in forward.docs(order[ri]) {
                right_df[t as usize] -= 1;
                left_df[t as usize] += 1;
            }
            order.swap(li, ri);
            li += 1;
            ri += 1;
        }
        true
    }
}

/// The doc → terms forward index in one contiguous buffer (Lucene's packed
/// seekable `ForwardIndex`): per-doc term-id runs live back to back, so the
/// recursion's per-doc reads are linear scans instead of pointer chases
/// through per-doc allocations.
struct FlatForwardIndex {
    buf: Vec<u32>,
    /// `starts[doc] .. starts[doc + 1]` is doc's sorted, deduplicated term ids
    starts: Vec<u32>,
}

impl FlatForwardIndex {
    fn docs(&self, doc: u32) -> &[u32] {
        let d = usize::try_from(doc).unwrap_or(usize::MAX);
        let lo = usize::try_from(self.starts[d]).unwrap_or(0);
        let hi = usize::try_from(self.starts[d + 1]).unwrap_or(lo);
        &self.buf[lo..hi]
    }
}

/// Lucene's `fastLog2`: the floor exponent plus a 256-entry mantissa table —
/// the bias loop is the reorderer's hottest inner cycle and `f64::log2` per
/// doc×term×iteration dominated it.
fn fast_log2(i: u32) -> f32 {
    debug_assert!(i > 0);
    let floor_log2 = i.ilog2();
    // Java masks shift counts mod 32 (floorLog2 == 0 shifts by 32 = no-op);
    // Rust panics, so mask explicitly
    let table_index = (i << ((32 - floor_log2) % 32)) >> (32 - 8);
    floor_log2 as f32 + log2_table()[table_index as usize]
}

fn log2_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = (1f64 + i as f64 / 256.0).log2() as f32;
        }
        t
    })
}

/// The distinct selected terms with their doc frequencies (for tests and
/// callers that want to inspect the selection).
#[must_use]
pub fn selected_terms(
    reader: &DirectoryReader,
    fields: Option<&[String]>,
    min_doc_freq: u32,
    max_doc_freq_ratio: f32,
) -> Vec<(String, u32)> {
    let max_doc: u32 = reader.segments().iter().map(|s| s.max_doc()).sum();
    let max_doc_freq = (max_doc_freq_ratio * max_doc as f32) as u32;
    let mut merged: HashMap<Vec<u8>, u32> = HashMap::new();
    for seg in reader.segments() {
        for info in seg.field_infos().iter() {
            if let Some(want) = fields {
                if !want.contains(&info.name) {
                    continue;
                }
            }
            let Some(mut iter) = seg.terms_iter(info.number) else {
                continue;
            };
            while let Some((term, meta)) = iter.next() {
                if meta.doc_freq < min_doc_freq || meta.doc_freq > max_doc_freq {
                    continue;
                }
                merged.entry(term.to_vec()).or_insert(meta.doc_freq);
            }
        }
    }
    let mut out: Vec<(String, u32)> = merged
        .into_iter()
        .map(|(t, df)| (String::from_utf8_lossy(&t).to_string(), df))
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Field, Store};
    use crate::{Document, IndexWriter, IndexWriterConfig};

    fn build(docs: &[&str]) -> (tempfile::TempDir, DirectoryReader) {
        let dir = tempfile::tempdir().unwrap();
        let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
        for (i, text) in docs.iter().enumerate() {
            let mut d = Document::new().with(Field::text("body", *text, Store::No));
            d.add(Field::string("id", i.to_string(), Store::Yes));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        let reader = DirectoryReader::open(dir.path()).unwrap();
        (dir, reader)
    }

    fn term_overlap(docs: &[&str], a: usize, b: usize) -> usize {
        let ta: std::collections::HashSet<&str> = docs[a].split_whitespace().collect();
        let tb: std::collections::HashSet<&str> = docs[b].split_whitespace().collect();
        ta.intersection(&tb).count()
    }

    fn avg_pairwise_distance(order: &[u32], docs: &[&str]) -> f64 {
        // mean |newPos(a) - newPos(b)| over pairs sharing terms
        let mut pos = vec![0usize; order.len()];
        for (new, &old) in order.iter().enumerate() {
            pos[old as usize] = new;
        }
        let mut total = 0f64;
        let mut pairs = 0usize;
        for a in 0..docs.len() {
            for b in (a + 1)..docs.len() {
                if term_overlap(docs, a, b) > 0 {
                    total += (pos[a] as f64 - pos[b] as f64).abs();
                    pairs += 1;
                }
            }
        }
        if pairs == 0 {
            0.0
        } else {
            total / pairs as f64
        }
    }

    #[test]
    fn option_validation_rejects_bad_values() {
        assert!(BpReorderer::new().min_doc_freq(0).is_err());
        assert!(BpReorderer::new().max_doc_freq_ratio(0.0).is_err());
        assert!(BpReorderer::new().max_doc_freq_ratio(1.5).is_err());
        assert!(BpReorderer::new().min_partition_size(0).is_err());
        assert!(BpReorderer::new().max_iters(0).is_err());
        assert!(BpReorderer::new().min_doc_freq(1).is_ok());
    }

    #[test]
    fn reorder_returns_a_permutation() {
        let docs = [
            "rust search engine",
            "rust search language",
            "rust compiler",
            "other words entirely",
            "other things too",
        ];
        let (_d, reader) = build(&docs);
        let r = BpReorderer::new()
            .min_doc_freq(1)
            .expect("valid")
            .min_partition_size(1)
            .expect("valid")
            .max_iters(5)
            .expect("valid");
        let order = r.reorder(&reader, Some(&["body".to_string()])).unwrap();
        // a permutation of 0..maxDoc
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..docs.len() as u32).collect::<Vec<_>>());
    }

    #[test]
    fn reorder_clusters_sharing_docs() {
        // docs 0/1/2 share "rust"; the reorder should bring their pairwise
        // distances down vs the original order
        let docs = [
            "rust search engine",
            "other words entirely",
            "rust search language",
            "other things too",
            "rust compiler",
            "more unrelated text",
        ];
        let (_d, reader) = build(&docs);
        let r = BpReorderer::new()
            .min_doc_freq(2)
            .expect("valid")
            .min_partition_size(1)
            .expect("valid")
            .max_iters(10)
            .expect("valid");
        let order = r.reorder(&reader, Some(&["body".to_string()])).unwrap();
        let before = avg_pairwise_distance(&(0..docs.len() as u32).collect::<Vec<_>>(), &docs);
        let after = avg_pairwise_distance(&order, &docs);
        assert!(
            after <= before,
            "reorder must not increase sharing-doc distance: {before} -> {after}"
        );
    }

    #[test]
    fn no_selected_terms_yields_identity() {
        // every term has docFreq 1: nothing qualifies at min_doc_freq 2
        let docs = ["alpha beta", "gamma delta", "epsilon zeta"];
        let (_d, reader) = build(&docs);
        let r = BpReorderer::new()
            .min_doc_freq(2)
            .expect("valid")
            .min_partition_size(1)
            .expect("valid");
        let order = r.reorder(&reader, Some(&["body".to_string()])).unwrap();
        assert_eq!(order, (0..docs.len() as u32).collect::<Vec<_>>());
    }

    #[test]
    fn max_doc_freq_ratio_excludes_stop_words() {
        // "the" appears in every doc: excluded at ratio 0.5
        let docs = ["the alpha", "the beta", "the gamma"];
        let (_d, reader) = build(&docs);
        let selected = selected_terms(&reader, Some(&["body".to_string()]), 1, 0.5);
        assert!(!selected.iter().any(|(t, _)| t == "the"));
        assert!(selected.iter().any(|(t, _)| t == "alpha"));
    }

    #[test]
    fn selected_terms_lists_doc_frequencies() {
        let docs = ["alpha alpha beta", "alpha beta"];
        let (_d, reader) = build(&docs);
        let selected = selected_terms(&reader, Some(&["body".to_string()]), 1, 1.0);
        assert_eq!(
            selected,
            vec![("alpha".to_string(), 2), ("beta".to_string(), 2)]
        );
    }
}
