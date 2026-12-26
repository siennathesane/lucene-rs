//! Merge selection (port of Lucene's `LogMergePolicy` level logic, counting documents)
//! and segment merging.
//!
//! Merges combine adjacent segments, so document order is preserved — unless an index
//! sort is configured, in which case documents interleave across sources in sort order.

use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::codec::postings_reader::TermMeta;
use crate::document::IndexOptions;
use crate::error::{Error, Result};
use crate::index::doc_values::{Columns, DvKey, SortValue, compare_keys};
use crate::index::field_infos::{FieldInfo, FieldInfos};
use crate::index::live_docs::SoftDeletes;
use crate::index::segment::{SegmentInfo, SegmentReader};
use crate::index::segment_writer::SegmentSink;
use crate::index::stored::StoredFieldsWriter;
use crate::index::terms::TermsIter;
use crate::num::usize_from;
use crate::search::{Selector, SortField};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::path::Path;

const LEVEL_LOG_SPAN: f64 = 0.75;

/// Merges segments of roughly equal size in groups of `merge_factor` (Lucene's
/// `LogDocMergePolicy`).
#[derive(Clone, Debug)]
pub struct LogMergePolicy {
    /// How many segments of one size level are merged together.
    pub merge_factor: u32,
    /// Segments smaller than this (in live docs) all count as the lowest level.
    pub min_merge_docs: u32,
    /// Segments this large are never merged by the policy (`force_merge` still merges them).
    pub max_merge_docs: u32,
}

impl Default for LogMergePolicy {
    fn default() -> Self {
        Self {
            merge_factor: 10,
            min_merge_docs: 1000,
            max_merge_docs: u32::MAX,
        }
    }
}

impl LogMergePolicy {
    /// `LogMergePolicy#findMerges` over segment sizes (live docs), oldest first.
    #[must_use]
    pub fn find_merges(&self, sizes: &[u32]) -> Vec<Range<usize>> {
        let mf = self.merge_factor.max(2);
        let norm = f64::from(mf).ln();
        let level = |size: u32| f64::from(size.max(1)).ln() / norm;
        let level_floor = if self.min_merge_docs == 0 {
            0.0
        } else {
            level(self.min_merge_docs)
        };
        let levels: Vec<f64> = sizes.iter().map(|&s| level(s)).collect();
        let step = usize_from(mf);
        let mut merges = Vec::new();
        let mut start = 0;
        while let Some(tail) = levels.get(start..).filter(|t| !t.is_empty()) {
            let max_level = tail.iter().copied().fold(f64::MIN, f64::max);
            let bottom = if max_level <= level_floor {
                -1.0
            } else {
                let b = max_level - LEVEL_LOG_SPAN;
                if b < level_floor { level_floor } else { b }
            };
            // segments start..=upto form this level (the max-level segment always qualifies)
            let upto = start.saturating_add(tail.iter().rposition(|&l| l >= bottom).unwrap_or(0));
            let mut from = start;
            while let Some(end) = from
                .checked_add(step)
                .filter(|&e| e <= upto.saturating_add(1))
            {
                if sizes
                    .get(from..end)
                    .is_some_and(|g| g.iter().all(|&s| s < self.max_merge_docs))
                {
                    merges.push(from..end);
                }
                from = end;
            }
            start = upto.saturating_add(1);
        }
        merges
    }
}

/// One segment's merge-policy inputs (Lucene's `SegmentSizeAndDocs` over
/// `MergePolicy#size`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegStat {
    /// On-disk size of the segment's files, pro-rated by the deleted ratio
    /// (`MergePolicy#size`: `byteSize * (1 - delRatio)`).
    pub size_bytes: u64,
    /// The segment's full on-disk size, un-prorated (`SegmentCommitInfo#sizeInBytes`).
    pub raw_size_bytes: u64,
    /// Documents a merge would reclaim (hard deletions; Lucene's `numDeletesToMerge`).
    pub del_count: u32,
    pub max_doc: u32,
    /// Tie-break name (`SegmentInfo#name`).
    pub name: String,
}

/// Lucene's default merge policy (`TieredMergePolicy`): size tiers per
/// `segments_per_tier`, balanced merges that reclaim deletions, capped merge size.
#[derive(Clone, Debug)]
pub struct TieredMergePolicy {
    /// Maximum number of segments in one merge (effective cap is
    /// min(`max_merge_at_once`, `segs_per_tier`) above the floor size).
    pub max_merge_at_once: u32,
    /// Segments at or above this size (pro-rated) are left alone by natural merges.
    pub max_merged_segment_bytes: u64,
    /// Segments below this size merge aggressively, as one level.
    pub floor_segment_bytes: u64,
    /// Target segment count per size level.
    pub segs_per_tier: f64,
    /// Natural merges kick in above this percentage of deleted documents.
    pub deletes_pct_allowed: f64,
    /// `force_merge_deletes` only reclaims segments above this deleted percentage.
    pub force_merge_deletes_pct_allowed: f64,
    /// Whole segments above this count on the top tier stay unmerged.
    pub target_search_concurrency: u32,
}

impl Default for TieredMergePolicy {
    fn default() -> Self {
        Self {
            max_merge_at_once: 10,
            max_merged_segment_bytes: 5 * 1024 * 1024 * 1024,
            floor_segment_bytes: 16 * 1024 * 1024,
            segs_per_tier: 8.0,
            deletes_pct_allowed: 20.0,
            force_merge_deletes_pct_allowed: 10.0,
            target_search_concurrency: 1,
        }
    }
}

/// The writer's merge policy (Lucene's default is tiered; the log policy stays
/// available).
#[derive(Clone, Debug)]
pub enum MergePolicy {
    /// `LogDocMergePolicy`-style level merging by live doc counts.
    Log(LogMergePolicy),
    /// Lucene's default `TieredMergePolicy`.
    Tiered(TieredMergePolicy),
}

impl Default for MergePolicy {
    fn default() -> Self {
        Self::Tiered(TieredMergePolicy::default())
    }
}

// The decision math mirrors Lucene's float/long casts (`MergePolicy#size` pro-rating,
// the 1.5x growth guard, the skew score) — the numeric lints are relaxed for the port.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::indexing_slicing
)]
impl TieredMergePolicy {
    fn floor_size(&self, bytes: u64) -> u64 {
        bytes.max(self.floor_segment_bytes)
    }

    /// The effective number of segments per merge (Lucene's `mergeFactor` local).
    fn merge_factor(&self) -> u32 {
        self.max_merge_at_once
            .min(u32::try_from(self.segs_per_tier as i64).unwrap_or(u32::MAX))
    }

    /// `getMaxAllowedDocs`: live documents per merge divided over the target search
    /// concurrency, rounded up.
    fn max_allowed_docs(&self, total_max_doc: i64, total_del_docs: i64) -> i64 {
        // Math.ceilDiv for a positive divisor
        let live = total_max_doc - total_del_docs;
        let threads = i64::from(self.target_search_concurrency.max(1));
        (live + threads - 1) / threads
    }

    /// Sorts the segment indices by pro-rated size (largest first), ties by name.
    #[allow(clippy::indexing_slicing, clippy::unused_self)]
    fn sorted_indices(&self, segs: &[SegStat]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..segs.len()).collect();
        order.sort_by(|&a, &b| {
            segs[b]
                .size_bytes
                .cmp(&segs[a].size_bytes)
                .then_with(|| segs[a].name.cmp(&segs[b].name))
        });
        order
    }

    /// `TieredMergePolicy#findMerges` (natural trigger; our merges run exclusively, so
    /// Lucene's in-progress-merge bookkeeping does not apply). Returns disjoint segment
    /// sets, in the order Lucene's specification lists them.
    #[must_use]
    pub fn find_merges(&self, segs: &[SegStat]) -> Vec<Vec<usize>> {
        if segs.is_empty() {
            return Vec::new();
        }
        let mut eligible = self.sorted_indices(segs);
        let mut tot_index_bytes: i64 = 0;
        let mut min_segment_bytes = i64::MAX;
        let mut total_del_docs: i64 = 0;
        let mut total_max_doc: i64 = 0;
        for &i in &eligible {
            let s = &segs[i];
            tot_index_bytes += s.size_bytes as i64;
            min_segment_bytes = min_segment_bytes.min(s.size_bytes as i64);
            total_del_docs += i64::from(s.del_count);
            total_max_doc += i64::from(s.max_doc);
        }
        let total_del_pct = 100.0 * total_del_docs as f64 / total_max_doc as f64;
        let mut allowed_del_count =
            (self.deletes_pct_allowed * total_max_doc as f64 / 100.0) as i64;
        // Too-large segments drop out of the segment-count budget under the same
        // deleted-percentage conditions Lucene uses; the first
        // `target_search_concurrency - 1` whole segments stay out as well.
        let mut too_big_count = 0i64;
        let mut concurrency_count = 0i64;
        let mut allowed_seg_count = 0f64;
        eligible.retain(|&i| {
            let s = &segs[i];
            let seg_del_pct = 100.0 * f64::from(s.del_count) / f64::from(s.max_doc);
            if s.size_bytes as i64 > self.max_merged_segment_bytes as i64 / 2
                && (total_del_pct <= self.deletes_pct_allowed
                    || seg_del_pct <= self.deletes_pct_allowed)
            {
                too_big_count += 1;
                tot_index_bytes -= s.size_bytes as i64;
                allowed_del_count -= i64::from(s.del_count);
                return false;
            }
            if concurrency_count + too_big_count < i64::from(self.target_search_concurrency) - 1 {
                concurrency_count += 1;
                allowed_seg_count += 1.0;
                tot_index_bytes -= s.size_bytes as i64;
            }
            true
        });
        let allowed_del_count = allowed_del_count.max(0);
        let merge_factor = self.merge_factor();
        // Segment-count budget: level by level from the floor size up.
        let mut level_size = (min_segment_bytes as u64).max(self.floor_segment_bytes) as i64;
        let mut bytes_left = tot_index_bytes;
        loop {
            let seg_count_level = bytes_left as f64 / level_size as f64;
            if seg_count_level < self.segs_per_tier
                || level_size == self.max_merged_segment_bytes as i64
            {
                allowed_seg_count += seg_count_level.ceil();
                break;
            }
            allowed_seg_count += self.segs_per_tier;
            bytes_left -= (self.segs_per_tier * level_size as f64) as i64;
            level_size =
                (self.max_merged_segment_bytes as i64).min(level_size * i64::from(merge_factor));
        }
        allowed_seg_count = allowed_seg_count.max(self.segs_per_tier);
        allowed_seg_count =
            allowed_seg_count.max(f64::from(self.target_search_concurrency) - too_big_count as f64);
        let allowed_doc_count = self.max_allowed_docs(total_max_doc, total_del_docs);
        self.do_find_merges(
            segs,
            &eligible,
            merge_factor,
            allowed_seg_count as i64,
            allowed_del_count,
            allowed_doc_count,
        )
    }

    /// `doFindMerges`: cycle, each round scoring every size-adjacent candidate and
    /// keeping the best, until the segment/delete budgets are satisfied.
    fn do_find_merges(
        &self,
        segs: &[SegStat],
        eligible: &[usize],
        merge_factor: u32,
        allowed_seg_count: i64,
        allowed_del_count: i64,
        allowed_doc_count: i64,
    ) -> Vec<Vec<usize>> {
        let mut sorted_eligible: Vec<usize> = eligible.to_vec();
        if sorted_eligible.is_empty() {
            return Vec::new();
        }
        let mut to_be_merged: Vec<usize> = Vec::new();
        let mut spec: Vec<Vec<usize>> = Vec::new();
        loop {
            sorted_eligible.retain(|i| !to_be_merged.contains(i));
            if sorted_eligible.is_empty() {
                return spec;
            }
            let remaining_del_count: i64 = sorted_eligible
                .iter()
                .map(|&i| i64::from(segs[i].del_count))
                .sum();
            if sorted_eligible.len() as i64 <= allowed_seg_count
                && remaining_del_count <= allowed_del_count
            {
                return spec;
            }
            // Best merge hunt: window over the size-sorted list.
            let mut best: Option<(Vec<usize>, f64)> = None;
            let mut best_too_large = false;
            for start_idx in 0..sorted_eligible.len() {
                let mut candidate: Vec<usize> = Vec::new();
                let mut hit_too_large = false;
                let mut bytes_this_merge: i64 = 0;
                let mut doc_count_this_merge: i64 = 0;
                let mut idx = start_idx;
                while idx < sorted_eligible.len()
                    && candidate.len()
                        < usize::try_from(self.max_merge_at_once).unwrap_or(usize::MAX)
                    && (candidate.len() < usize::try_from(merge_factor).unwrap_or(usize::MAX)
                        || bytes_this_merge < self.floor_segment_bytes as i64)
                    && bytes_this_merge < self.max_merged_segment_bytes as i64
                    && (bytes_this_merge < self.floor_segment_bytes as i64
                        || doc_count_this_merge <= allowed_doc_count)
                {
                    let i = sorted_eligible[idx];
                    let s = &segs[i];
                    let seg_doc_count = i64::from(s.max_doc - s.del_count);
                    if bytes_this_merge + s.size_bytes as i64 > self.max_merged_segment_bytes as i64
                        || (bytes_this_merge > self.floor_segment_bytes as i64
                            && doc_count_this_merge + seg_doc_count > allowed_doc_count)
                    {
                        hit_too_large |= bytes_this_merge + s.size_bytes as i64
                            > self.max_merged_segment_bytes as i64;
                        if !candidate.is_empty() {
                            // try packing smaller segments into this merge
                            idx += 1;
                            continue;
                        }
                    }
                    candidate.push(i);
                    bytes_this_merge += s.size_bytes as i64;
                    doc_count_this_merge += seg_doc_count;
                    idx += 1;
                }
                let Some(&lead) = candidate.first() else {
                    continue;
                };
                let lead_seg = &segs[lead];
                // Ignore merges that barely grow the lead segment and reclaim few of its
                // deletes (the O(N^2) guard).
                if !hit_too_large
                    && (bytes_this_merge as f64) < lead_seg.size_bytes as f64 * 1.5
                    && f64::from(lead_seg.del_count)
                        < f64::from(lead_seg.max_doc) * self.deletes_pct_allowed / 100.0
                {
                    continue;
                }
                if candidate.len() == 1 && lead_seg.del_count == 0 {
                    continue;
                }
                let _ = lead_seg;
                if best.is_some()
                    && !hit_too_large
                    && candidate.len() < usize::try_from(merge_factor).unwrap_or(usize::MAX)
                {
                    break;
                }
                let score = self.merge_score(segs, &candidate, hit_too_large);
                if best.as_ref().is_none_or(|(_, b)| score < *b) {
                    best = Some((candidate, score));
                    best_too_large = hit_too_large;
                }
            }
            let Some((best, _)) = best else {
                return spec;
            };
            let _ = best_too_large;
            spec.push(best.clone());
            to_be_merged.extend(best);
        }
    }

    /// `score`: skew of the merge (floor-size ratio of the lead) times a mild size
    /// exponent times a squared deleted-bytes ratio; smaller is better.
    fn merge_score(&self, segs: &[SegStat], candidate: &[usize], hit_too_large: bool) -> f64 {
        let mut tot_after_merge_bytes: i64 = 0;
        let mut tot_after_merge_bytes_floored: i64 = 0;
        let mut tot_before_merge_bytes: i64 = 0;
        for &i in candidate {
            let s = &segs[i];
            tot_after_merge_bytes += s.size_bytes as i64;
            tot_after_merge_bytes_floored += self.floor_size(s.size_bytes) as i64;
            tot_before_merge_bytes += s.raw_size_bytes as i64;
        }
        let skew = if hit_too_large {
            1.0 / f64::from(self.merge_factor())
        } else {
            let lead = &segs[candidate[0]];
            self.floor_size(lead.size_bytes) as f64 / tot_after_merge_bytes_floored as f64
        };
        let mut merge_score = skew * (tot_after_merge_bytes as f64).powf(0.05);
        let non_del_ratio = tot_after_merge_bytes as f64 / tot_before_merge_bytes as f64;
        merge_score *= non_del_ratio * non_del_ratio;
        merge_score
    }

    /// `findForcedMerges`: bin segments smallest-first down to `max_segment_count`
    /// (deletion-carrying segments always take part; `max_segment_count == 1` merges
    /// everything regardless of size).
    #[must_use]
    pub fn find_forced_merges(
        &self,
        segs: &[SegStat],
        max_segment_count: usize,
    ) -> Vec<Vec<usize>> {
        let order = self.sorted_indices(segs);
        if order.is_empty() {
            return Vec::new();
        }
        let total_merge_bytes: i64 = order.iter().map(|&i| segs[i].size_bytes as i64).sum();
        let max_merge_bytes = if max_segment_count == 1 {
            i64::MAX
        } else if max_segment_count != usize::MAX {
            let target = (total_merge_bytes as f64 / max_segment_count as f64) as i64;
            let max = target.max(self.max_merged_segment_bytes as i64);
            (max as f64 * 1.25) as i64
        } else {
            self.max_merged_segment_bytes as i64
        };
        let mut eligible = order;
        let mut found_deletes = false;
        eligible.retain(|&i| {
            let s = &segs[i];
            if s.del_count != 0 {
                found_deletes = true;
                return true;
            }
            !(max_segment_count != usize::MAX && s.size_bytes as i64 >= max_merge_bytes)
        });
        if eligible.is_empty() {
            return Vec::new();
        }
        if !found_deletes {
            let count = eligible.len();
            if (max_segment_count != usize::MAX
                && max_segment_count > 1
                && count <= max_segment_count)
                || (max_segment_count == 1 && count == 1)
            {
                return Vec::new();
            }
        }
        // The one-segment special case merges everything.
        if max_segment_count == 1 && total_merge_bytes < max_merge_bytes {
            return vec![eligible];
        }
        let starting_segment_count = eligible.len();
        let mut spec: Vec<Vec<usize>> = Vec::new();
        let mut index: i64 = starting_segment_count as i64 - 1;
        let mut resulting_segments = starting_segment_count as i64;
        loop {
            let mut candidate: Vec<usize> = Vec::new();
            let mut current_candidate_bytes: i64 = 0;
            while index >= 0 && resulting_segments > max_segment_count as i64 {
                let i = eligible[index as usize];
                let initial = candidate.len();
                let seg_size = segs[i].size_bytes as i64;
                if current_candidate_bytes + seg_size <= max_merge_bytes || initial < 2 {
                    candidate.push(i);
                    index -= 1;
                    current_candidate_bytes += seg_size;
                    if initial > 0 {
                        resulting_segments -= 1;
                    }
                } else {
                    break;
                }
            }
            if candidate.len() > 1 {
                spec.push(candidate);
            } else {
                return spec;
            }
        }
    }
}

type TermHeap = BinaryHeap<Reverse<(Vec<u8>, usize)>>;

/// One segment's position in a field's term dictionary during a merge.
struct TermCursor<'a> {
    iter: TermsIter<'a>,
    meta: TermMeta,
}

impl TermCursor<'_> {
    /// Moves to the next term, pushing it onto the heap; returns false at the end.
    fn advance(&mut self, seg: usize, heap: &mut TermHeap) -> bool {
        match self.iter.next() {
            Some((t, m)) => {
                heap.push(Reverse((t.to_vec(), seg)));
                self.meta = m;
                true
            }
            None => false,
        }
    }
}

/// For each segment, old doc ID -> new doc ID (`None` if deleted); plus the merged doc
/// count and, with `retain_soft`, the carried soft-delete marks of the merged segment.
type DocMaps = (Vec<Vec<Option<u32>>>, u32, SoftDeletes);

fn doc_maps(
    readers: &[&SegmentReader],
    retain_soft: bool,
    index_sort: Option<&[SortField]>,
) -> Result<DocMaps> {
    let mut next = 0u32;
    let mut maps = Vec::with_capacity(readers.len());
    let mut marks = SoftDeletes::all_clear(
        readers
            .iter()
            .map(|r| r.max_doc())
            .sum::<u32>()
            .min(u32::MAX - 1),
    );
    if let Some(fields) = index_sort {
        // The merged segment stores documents in sort order: collect the surviving
        // documents with their keys, order them across all sources (stable: equal keys
        // keep source order, then doc ID — Lucene's merge tie-break), then assign IDs.
        let mut candidates: Vec<(usize, u32, bool, Vec<Option<SortValue>>)> = Vec::new();
        for (ri, r) in readers.iter().enumerate() {
            for d in 0..r.max_doc() {
                let hard_live = r.live_docs().is_none_or(|l| l.get(d));
                let soft = r.soft_docs().is_some_and(|s| s.get(d));
                if hard_live || (retain_soft && soft) {
                    let keys = fields
                        .iter()
                        .map(|f| {
                            r.column_keys(&f.field)
                                .and_then(|k| k.selector_value(d, f.selector == Selector::Max))
                        })
                        .collect();
                    candidates.push((ri, d, soft, keys));
                }
            }
        }
        candidates.sort_by(|a, b| {
            let ka: Vec<Option<DvKey>> = a.3.iter().map(|v| v.as_ref().map(DvKey::from)).collect();
            let kb: Vec<Option<DvKey>> = b.3.iter().map(|v| v.as_ref().map(DvKey::from)).collect();
            compare_keys(&ka, &kb, fields)
                .then(a.0.cmp(&b.0))
                .then(a.1.cmp(&b.1))
        });
        let mut by_reader: Vec<Vec<Option<u32>>> = readers
            .iter()
            .map(|r| vec![None; usize_from(r.max_doc())])
            .collect();
        let count = u32::try_from(candidates.len())
            .map_err(|_| Error::IllegalArgument("merged segment too large".into()))?;
        for (new, c) in candidates.iter().enumerate() {
            let new = u32::try_from(new)
                .map_err(|_| Error::IllegalArgument("merged segment too large".into()))?;
            if let Some(slot) = by_reader
                .get_mut(c.0)
                .and_then(|m| m.get_mut(usize_from(c.1)))
            {
                *slot = Some(new);
            }
            if retain_soft && c.2 {
                marks.mark(new);
            }
        }
        marks.truncate(count);
        return Ok((by_reader, count, marks));
    }
    for r in readers {
        let mut m = Vec::with_capacity(usize_from(r.max_doc()));
        for d in 0..r.max_doc() {
            let hard_live = r.live_docs().is_none_or(|l| l.get(d));
            let soft = r.soft_docs().is_some_and(|s| s.get(d));
            if hard_live || (retain_soft && soft) {
                let new = next;
                next = next
                    .checked_add(1)
                    .ok_or_else(|| Error::IllegalArgument("merged segment too large".into()))?;
                m.push(Some(new));
                if retain_soft && soft {
                    marks.mark(new);
                }
            } else {
                m.push(None);
            }
        }
        maps.push(m);
    }
    marks.truncate(next);
    Ok((maps, next, marks))
}

fn merged_norms(
    readers: &[&SegmentReader],
    maps: &[Vec<Option<u32>>],
    field: u32,
    max_doc: u32,
) -> Vec<u8> {
    let mut norms = vec![0u8; usize_from(max_doc)];
    for (r, map) in readers.iter().zip(maps) {
        let Some(src) = r.norms(field) else { continue };
        for (&norm, new) in src.iter().zip(map) {
            if let Some(slot) = new.and_then(|n| norms.get_mut(usize_from(n))) {
                *slot = norm;
            }
        }
    }
    norms
}

/// One surviving document's postings of one term: the new doc ID with its positions.
struct MergedDoc {
    new: u32,
    freq: u32,
    /// (position, start offset, end offset); empty without positions.
    positions: Vec<(u32, u32, u32, Vec<u8>)>,
}

/// Collects one term's postings from one segment, remapping docs and skipping deleted
/// ones. The caller emits them in new-doc-ID order (a sorted merge interleaves sources).
fn collect_postings(
    out: &mut Vec<MergedDoc>,
    reader: &SegmentReader,
    info: &FieldInfo,
    meta: &TermMeta,
    map: &[Option<u32>],
) {
    let has_pos = info.index_options.has_positions();
    let has_offsets = has_pos && info.index_options.has_offsets();
    let mut pe = reader.postings(info, meta, has_pos, has_offsets);
    loop {
        let d = pe.next_doc();
        if d == NO_MORE_DOCS {
            break;
        }
        let Some(new) = u32::try_from(d)
            .ok()
            .and_then(|d| map.get(usize_from(d)).copied().flatten())
        else {
            continue;
        };
        let freq = pe.freq();
        let mut positions = Vec::new();
        if has_pos {
            for _ in 0..freq {
                let pos = pe.next_position();
                let (s, e) = if has_offsets {
                    (pe.start_offset(), pe.end_offset())
                } else {
                    (0, 0)
                };
                // payloads survive merges (owned: the enum's buffers recycle)
                let payload = if info.store_payloads {
                    Vec::from(pe.payload())
                } else {
                    Vec::new()
                };
                positions.push((pos, s, e, payload));
            }
        }
        out.push(MergedDoc {
            new,
            freq,
            positions,
        });
    }
}

/// Merges `readers` (in order, skipping deleted docs) into segment `name`. With
/// `index_sort`, documents interleave across sources in sort order. Returns `None` if
/// every document was deleted.
pub(crate) fn merge_segments(
    dir: &Path,
    readers: &[&SegmentReader],
    name: String,
    infos: &FieldInfos,
    retain_soft: bool,
    index_sort: Option<&[SortField]>,
    write_format: crate::index::lucene::WriteFormat,
) -> Result<Option<(SegmentInfo, Option<SoftDeletes>)>> {
    let (maps, max_doc, merged_soft) = doc_maps(readers, retain_soft, index_sort)?;
    let merged_soft = (retain_soft && merged_soft.num_marked() > 0).then_some(merged_soft);
    if max_doc == 0 {
        return Ok(None);
    }
    let mut w = SegmentSink::new(write_format, name, max_doc, infos.clone());
    w.set_index_sort(index_sort);
    for info in infos.iter() {
        if info.index_options == IndexOptions::None {
            continue;
        }
        let mut cursors: Vec<Option<TermCursor>> = readers
            .iter()
            .map(|r| {
                r.terms_iter(info.number).map(|iter| TermCursor {
                    iter,
                    meta: TermMeta::default(),
                })
            })
            .collect();
        if cursors.iter().all(Option::is_none) {
            continue;
        }
        let norms = info
            .has_norms
            .then(|| merged_norms(readers, &maps, info.number, max_doc));
        w.start_field(info.number, norms.as_deref())?;
        let mut heap = TermHeap::new();
        for (seg, c) in cursors.iter_mut().enumerate() {
            if c.as_mut().is_some_and(|cur| !cur.advance(seg, &mut heap)) {
                *c = None;
            }
        }
        let mut same: Vec<usize> = Vec::new();
        while let Some(Reverse((term, first))) = heap.pop() {
            same.clear();
            same.push(first);
            while let Some(Reverse((_, seg))) = heap.peek().filter(|Reverse((t, _))| *t == term) {
                same.push(*seg);
                heap.pop();
            }
            same.sort_unstable();
            w.start_term();
            let mut docs: Vec<MergedDoc> = Vec::new();
            for &seg in &same {
                if let (Some(Some(cur)), Some(r), Some(map)) =
                    (cursors.get(seg), readers.get(seg), maps.get(seg))
                {
                    collect_postings(&mut docs, r, info, &cur.meta, map);
                }
            }
            docs.sort_by_key(|d| d.new);
            for d in docs {
                w.start_doc(d.new, d.freq);
                for (pos, s, e, payload) in d.positions {
                    w.add_position(pos, s, e, &payload);
                }
            }
            w.finish_term(&term);
            for &seg in &same {
                if let Some(slot) = cursors.get_mut(seg)
                    && slot
                        .as_mut()
                        .is_some_and(|cur| !cur.advance(seg, &mut heap))
                {
                    *slot = None;
                }
            }
        }
        w.finish_field();
    }
    let (stored, columns) = merged_stored_columns(readers, &maps, infos, max_doc)?;
    w.set_points(merge_points(infos, readers, &maps));
    w.set_points_nd(merge_points_nd(infos, readers, &maps));
    w.set_vectors(merge_vectors(readers, &maps)?);
    w.set_doc_values(columns);
    w.set_stored(stored);
    let info = w.finish(dir)?;
    Ok(Some((info, merged_soft)))
}

/// The merged segment's stored fields and doc-value columns, placed by NEW doc ID: a
/// sorted merge interleaves sources, so source iteration order is not the merged
/// document order.
fn merged_stored_columns(
    readers: &[&SegmentReader],
    maps: &[Vec<Option<u32>>],
    infos: &FieldInfos,
    max_doc: u32,
) -> Result<(StoredFieldsWriter, Columns)> {
    let corrupt_slot =
        |new: u32| Error::Corrupt(format!("merge: doc id {new} out of range {max_doc}"));
    let mut by_new: Vec<Option<(usize, u32)>> = vec![None; usize_from(max_doc)];
    for (ri, (r, map)) in readers.iter().zip(maps).enumerate() {
        for (d, new) in (0..r.max_doc()).zip(map) {
            if let Some(new) = new {
                let slot = by_new
                    .get_mut(usize_from(*new))
                    .ok_or_else(|| corrupt_slot(*new))?;
                *slot = Some((ri, d));
            }
        }
    }
    let mut stored = StoredFieldsWriter::new();
    for (ri, d) in by_new.iter().flatten() {
        let rec = readers
            .get(*ri)
            .ok_or_else(|| Error::Corrupt("merge: source reader out of range".into()))?
            .stored_raw(*d)?;
        stored.add_raw(&rec);
    }
    let mut columns = Columns::new();
    for info in infos.iter().filter(|f| f.doc_values.is_some()) {
        let mut values: Vec<Vec<SortValue>> = vec![Vec::new(); usize_from(max_doc)];
        for (reader, map) in readers.iter().zip(maps) {
            for (doc, new) in (0..reader.max_doc()).zip(map) {
                if let Some(new) = new
                    && let Some(slot) = values.get_mut(usize_from(*new))
                {
                    *slot = reader.all_values(&info.name, doc);
                }
            }
        }
        columns.insert(info.number, values);
    }
    Ok((stored, columns))
}

/// Rebuilds knn vector fields for a merged segment (v1: the graph is rebuilt from the
/// merged vectors, Lucene's incremental graph merge is a follow-up). Fields must be dense
/// in every source segment.
fn merge_vectors(
    readers: &[&SegmentReader],
    maps: &[Vec<Option<u32>>],
) -> Result<std::collections::BTreeMap<u32, Vec<f32>>> {
    let mut out = std::collections::BTreeMap::new();
    // union of vector fields across sources; every reader must carry every one of them
    let mut wanted: Vec<(u32, String)> = Vec::new();
    for reader in readers {
        for info in reader.info.fields.iter().filter(|f| f.vector.is_some()) {
            if !wanted.iter().any(|(n, _)| *n == info.number) {
                wanted.push((info.number, info.name.clone()));
            }
        }
    }
    for (number, name) in wanted {
        let dim = readers
            .iter()
            .find_map(|r| r.vector_field(&name))
            .map_or(0, |f| f.vector(0).len());
        let total = usize_from(readers.iter().map(|r| r.max_doc()).sum::<u32>());
        let mut flat = vec![0f32; total.saturating_mul(dim)];
        for (reader, map) in readers.iter().zip(maps) {
            let Some(field) = reader.vector_field(&name) else {
                return Err(crate::error::Error::IllegalArgument(format!(
                    "vector field must be dense across merged segments: {name}"
                )));
            };
            for (doc, new) in (0..reader.max_doc()).zip(map) {
                if let Some(new) = new {
                    let d = usize::try_from(doc)
                        .map_err(|_| crate::error::Error::Corrupt("negative doc ID".into()))?;
                    let at = usize_from(*new).saturating_mul(dim);
                    let Some(row) = flat.get_mut(at..at.saturating_add(dim)) else {
                        return Err(crate::error::Error::Corrupt(
                            "merge: vector row out of range".into(),
                        ));
                    };
                    row.copy_from_slice(field.vector(d));
                }
            }
        }
        out.insert(number, flat);
    }
    Ok(out)
}

/// Rebuilds point fields for a merged segment: rows re-read per source document, values
/// kept (multi-valued points preserved), re-sorted by the writer.
fn merge_points(
    infos: &crate::index::field_infos::FieldInfos,
    readers: &[&SegmentReader],
    maps: &[Vec<Option<u32>>],
) -> crate::index::points::PointFields {
    let mut points = crate::index::points::PointFields::new();
    for info in infos
        .iter()
        .filter(|f| f.point_kind.is_some() && f.point_dims <= 1)
    {
        let source_rows: Vec<Vec<Vec<u64>>> = readers
            .iter()
            .map(|reader| reader.points_rows(&info.name).unwrap_or_default())
            .collect();
        for (seg_idx, (reader, map)) in readers.iter().zip(maps.iter()).enumerate() {
            for (doc, new) in (0..reader.max_doc()).zip(map) {
                let Some(new) = new else {
                    continue;
                };
                let Some(values) = source_rows
                    .get(seg_idx)
                    .and_then(|rows| rows.get(usize_from(doc)))
                else {
                    continue;
                };
                for value in values {
                    points
                        .entry(info.number)
                        .or_default()
                        .push(crate::index::points::Point {
                            value: *value,
                            doc: *new,
                        });
                }
            }
        }
    }
    points
}

/// N-dimensional points merge through the same document mapping, carrying the
/// packed sortable rows verbatim (the N-dim flush re-partitions them).
fn merge_points_nd(
    infos: &crate::index::field_infos::FieldInfos,
    readers: &[&SegmentReader],
    maps: &[Vec<Option<u32>>],
) -> crate::index::points::NdPointFields {
    let mut points = crate::index::points::NdPointFields::new();
    for info in infos
        .iter()
        .filter(|f| f.point_kind.is_some() && f.point_dims > 1)
    {
        let source_rows: Vec<Vec<Vec<Vec<u8>>>> = readers
            .iter()
            .map(|reader| reader.points_nd_rows(&info.name).unwrap_or_default())
            .collect();
        for (seg_idx, (reader, map)) in readers.iter().zip(maps.iter()).enumerate() {
            for (doc, new) in (0..reader.max_doc()).zip(map) {
                let Some(new) = new else {
                    continue;
                };
                let Some(rows) = source_rows
                    .get(seg_idx)
                    .and_then(|rows| rows.get(usize_from(doc)))
                else {
                    continue;
                };
                for packed in rows {
                    points
                        .entry(info.number)
                        .or_default()
                        .push(crate::index::points::NdPoint {
                            packed: packed.clone(),
                            doc: *new,
                        });
                }
            }
        }
    }
    points
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
mod tests {
    use super::*;

    #[test]
    fn merges_ten_small_segments() {
        let p = LogMergePolicy::default();
        assert_eq!(p.find_merges(&[10; 9]), Vec::<Range<usize>>::new());
        assert_eq!(p.find_merges(&[10; 10]), vec![0..10]);
        assert_eq!(p.find_merges(&[10; 25]), vec![0..10, 10..20]);
    }

    #[test]
    fn big_segment_is_its_own_level() {
        let p = LogMergePolicy::default();
        let mut sizes = vec![1_000_000];
        sizes.extend([500; 10]);
        assert_eq!(p.find_merges(&sizes), vec![1..11]);
    }

    fn seg(name: &str, size_bytes: u64, del_count: u32, max_doc: u32) -> SegStat {
        SegStat {
            size_bytes,
            raw_size_bytes: size_bytes,
            del_count,
            max_doc,
            name: name.to_string(),
        }
    }

    #[test]
    fn tiered_defaults_match_lucene() {
        let p = TieredMergePolicy::default();
        assert_eq!(p.max_merge_at_once, 10);
        assert_eq!(p.max_merged_segment_bytes, 5 * 1024 * 1024 * 1024);
        assert_eq!(p.floor_segment_bytes, 16 * 1024 * 1024);
        assert_eq!(p.segs_per_tier, 8.0);
        assert_eq!(p.deletes_pct_allowed, 20.0);
        assert_eq!(p.force_merge_deletes_pct_allowed, 10.0);
        assert_eq!(p.target_search_concurrency, 1);
    }

    #[test]
    fn tiered_no_merges_within_tier_budget() {
        // eight equal-size segments fill the tier exactly: nothing to do
        let p = TieredMergePolicy::default();
        let segs: Vec<SegStat> = (0..8)
            .map(|i| seg(&format!("_{i}"), 1024, 0, 100))
            .collect();
        assert_eq!(p.find_merges(&segs), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn tiered_merges_max_merge_at_once_when_over_budget() {
        // nine segments: the tier budget is 8, so the best size-adjacent 8 merge
        let p = TieredMergePolicy::default();
        let segs: Vec<SegStat> = (0..9)
            .map(|i| seg(&format!("_{i}"), 1024, 0, 100))
            .collect();
        assert_eq!(p.find_merges(&segs), vec![vec![0, 1, 2, 3, 4, 5, 6, 7, 8]]);
    }

    #[test]
    fn tiered_reclaims_heavy_deletes_in_a_singleton_merge() {
        // one segment half-deleted: over the 20% budget, and the growth guard's
        // deletes exemption applies
        let p = TieredMergePolicy::default();
        let segs = vec![seg("_0", 10_000, 50, 100)];
        assert_eq!(p.find_merges(&segs), vec![vec![0]]);
        // a segment under the delete budget stays untouched
        let segs = vec![seg("_0", 10_000, 10, 100)];
        assert_eq!(p.find_merges(&segs), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn tiered_too_large_segments_leave_the_budget() {
        // a segment over maxMergedSegmentBytes/2 (low overall delete pct) is excluded;
        // the remaining nine small ones still merge
        let p = TieredMergePolicy {
            max_merged_segment_bytes: 100_000,
            ..TieredMergePolicy::default()
        };
        let mut segs = vec![seg("_big", 60_000, 0, 100)];
        segs.extend((0..9).map(|i| seg(&format!("_{i}"), 1024, 0, 100)));
        let spec = p.find_merges(&segs);
        assert_eq!(spec.len(), 1);
        assert!(!spec[0].contains(&0));
    }

    #[test]
    fn tiered_below_floor_segments_escape_the_merge_factor_cap() {
        // below the floor size a single merge may exceed max_merge_at_once (Lucene's
        // "grow them as quickly as possible" escape)
        let p = TieredMergePolicy::default();
        let segs: Vec<SegStat> = (0..9)
            .map(|i| seg(&format!("_{i}"), 1024, 0, 100))
            .collect();
        assert_eq!(p.find_merges(&segs), vec![vec![0, 1, 2, 3, 4, 5, 6, 7, 8]]);
    }

    #[test]
    fn tiered_floor_segments_merge_aggressively() {
        // many below-floor segments: one merge of up to max_merge_at_once at a time,
        // looping until the tier budget holds (Lucene's cycle)
        let p = TieredMergePolicy::default();
        let segs: Vec<SegStat> = (0..30).map(|i| seg(&format!("_{i}"), 512, 0, 10)).collect();
        let spec = p.find_merges(&segs);
        // disjoint sets, each within max_merge_at_once
        let mut seen = std::collections::BTreeSet::new();
        let mut merged = 0usize;
        for m in &spec {
            assert!(m.len() >= 2);
            merged += m.len();
            assert!(m.len() <= usize::try_from(p.max_merge_at_once).unwrap_or(usize::MAX));
            for &i in m {
                assert!(seen.insert(i), "segment {i} in two merges");
            }
        }
        assert!(merged >= 2);
    }

    #[test]
    fn tiered_forced_merges_bins_down_to_target() {
        // cap the merged size so the bins stay small enough to need two merges
        let p = TieredMergePolicy {
            max_merged_segment_bytes: 1_500,
            ..TieredMergePolicy::default()
        };
        let segs: Vec<SegStat> = (0..8)
            .map(|i| {
                seg(
                    &format!("_{i}"),
                    1_000 + u64::try_from(i).unwrap_or(0),
                    0,
                    100,
                )
            })
            .collect();
        let spec = p.find_forced_merges(&segs, 2);
        // every segment merges exactly once, down to the target
        let mut total = 0;
        for m in &spec {
            total += m.len();
        }
        assert_eq!(total, 8);
        assert_eq!(spec.len(), 2);
    }

    #[test]
    fn tiered_forced_merges_single_merges_everything() {
        let p = TieredMergePolicy::default();
        let segs: Vec<SegStat> = (0..5)
            .map(|i| seg(&format!("_{i}"), 1_000 * (i as u64 + 1), 0, 100))
            .collect();
        // the specification lists segments largest first, like Lucene's OneMerge
        assert_eq!(p.find_forced_merges(&segs, 1), vec![vec![4, 3, 2, 1, 0]]);
        // already at the target with no deletes: nothing to do
        assert_eq!(p.find_forced_merges(&segs, 5), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn tiered_decisions_are_deterministic() {
        let p = TieredMergePolicy::default();
        let mut segs: Vec<SegStat> = (0..17)
            .map(|i| seg(&format!("_{i}"), 1 + (i * 37) % 11, (i % 5) as u32, 100))
            .collect();
        segs.push(seg("_big", 500_000, 3, 500));
        let a = p.find_merges(&segs);
        let b = p.find_merges(&segs);
        assert_eq!(a, b);
    }

    #[test]
    fn tiered_merges_shrink_the_segment_count() {
        // a full writer-level cycle: many small segments reduce to within the budget
        let p = TieredMergePolicy::default();
        let mut segs: Vec<SegStat> = (0..24).map(|i| seg(&format!("_{i}"), 512, 0, 10)).collect();
        let mut rounds = 0;
        while rounds < 10 {
            let spec = p.find_merges(&segs);
            if spec.is_empty() {
                break;
            }
            let mut merged_away = std::collections::BTreeSet::new();
            for m in &spec {
                for &i in m {
                    merged_away.insert(i);
                }
            }
            let mut next: Vec<SegStat> = segs
                .iter()
                .enumerate()
                .filter(|(i, _)| !merged_away.contains(i))
                .map(|(_, s)| s.clone())
                .collect();
            for m in spec {
                let merged: u64 = m.iter().map(|&i| segs[i].size_bytes).sum();
                let merged_docs: u32 = m.iter().map(|&i| segs[i].max_doc).sum();
                next.push(seg(&format!("_m{rounds}"), merged, 0, merged_docs));
            }
            segs = next;
            rounds += 1;
        }
        assert!(
            segs.len() <= 8,
            "expected the tier budget, got {}",
            segs.len()
        );
    }
}

#[cfg(test)]
mod probe53 {
    use crate::index::segment::SegmentReader;

    #[test]
    fn probe_term_iters() {
        let Ok(dir) = std::env::var("PROBE53") else {
            return;
        };
        let dir = std::path::PathBuf::from(&dir);
        for seg in ["_0", "_1", "_2"] {
            let r = SegmentReader::open(&dir, seg, 0, 0, -1, -1).unwrap();
            let binfo = r.info.fields.get("body").unwrap();
            let Some(mut iter) = r.terms_iter(binfo.number) else {
                println!("{seg}: no terms");
                continue;
            };
            let mut first = None;
            let mut ubi = 0u32;
            let mut n = 0usize;
            while let Some((t, m)) = iter.next() {
                if n == 0 {
                    first = Some(String::from_utf8_lossy(t).to_string());
                }
                if t == b"ubiquitous" {
                    ubi = m.doc_freq;
                }
                n += 1;
            }
            println!("{seg}: walked {n} first {first:?} ubiquitous df {ubi}");
        }
    }
}

#[cfg(test)]
mod probe53 {
    use crate::index::segment::SegmentReader;

    #[test]
    fn probe_term_iters() {
        let Ok(dir) = std::env::var("PROBE53") else {
            return;
        };
        let dir = std::path::PathBuf::from(&dir);
        for seg in ["_0", "_1", "_2"] {
            let r = SegmentReader::open(&dir, seg, 0, 0).unwrap();
            let binfo = r.info.fields.get("body").unwrap();
            let Some(mut iter) = r.terms_iter(binfo.number) else {
                println!("{seg}: no terms");
                continue;
            };
            let mut first = None;
            let mut ubi = 0u32;
            let mut n = 0usize;
            while let Some((t, m)) = iter.next() {
                if n == 0 {
                    first = Some(String::from_utf8_lossy(t).to_string());
                }
                if t == b"ubiquitous" {
                    ubi = m.doc_freq;
                }
                n += 1;
            }
            println!("{seg}: walked {n} first {first:?} ubiquitous df {ubi}");
        }
    }
}
