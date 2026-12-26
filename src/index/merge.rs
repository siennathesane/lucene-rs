//! Merge selection (port of Lucene's `LogMergePolicy` level logic, counting documents)
//! and segment merging.
//!
//! Merges combine adjacent segments, so document order is preserved — unless an index
//! sort is configured, in which case documents interleave across sources in sort order.

use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::codec::postings_writer::TermMeta;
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
    positions: Vec<(u32, u32, u32)>,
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
                positions.push((pos, s, e));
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
                for (pos, s, e) in d.positions {
                    w.add_position(pos, s, e);
                }
                w.finish_doc();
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
    for info in infos.iter().filter(|f| f.point_kind.is_some()) {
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

#[cfg(test)]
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
