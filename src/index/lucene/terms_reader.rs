//! Lucene103 `BlockTree` terms reader: the inverse of [`super::terms::LuceneTermsWriter`].
//!
//! The `.tip` trie is a prefix tree over BLOCK PREFIXES: every node with an output
//! points at one `.tim` block, floor data describes sibling blocks reached by a lead
//! byte, and children extend the prefix. At open the trie is walked depth-first to
//! register every terms-carrying block (prefix, fp); lookups binary-search those and
//! scan the block's entries, decoding Lucene's bit-packed stats (singleton run-lengths)
//! and delta-coded postings term state.

#![allow(unsafe_code)]
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

use super::*;
use crate::codec::postings_writer::TermMeta;
use crate::codec::store::In;
use crate::error::{Result, corrupt};
use crate::index::segment::FieldStats;
use memmap2::Mmap;
use std::path::Path;

fn map_opt(dir: &Path, file: &str) -> Result<Option<Mmap>> {
    match std::fs::File::open(dir.join(file)) {
        // SAFETY: index files are written once and never modified in place.
        Ok(f) => Ok(Some(unsafe { Mmap::map(&f)? })),
        Err(_) => Ok(None),
    }
}

fn map(dir: &Path, file: &str) -> Result<Mmap> {
    let f = std::fs::File::open(dir.join(file))?;
    // SAFETY: index files are written once and never modified in place.
    Ok(unsafe { Mmap::map(&f)? })
}

const fn zigzag_decode(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

fn read_le_long_n(data: &[u8], at: usize, n: usize) -> u64 {
    let mut v = 0u64;
    for (k, b) in data.get(at..at + n).unwrap_or(&[]).iter().enumerate() {
        v |= u64::from(*b) << (8 * k);
    }
    v
}

/// One terms-carrying `.tim` block: its term prefix, start pointer, and its
/// first term (for the lookup index).
struct BlockEntry {
    prefix: Vec<u8>,
    fp: u64,
    first_term: Vec<u8>,
}

/// The reader's per-field metadata and block index.
pub struct LuceneFieldTerms {
    pub num_terms: u64,
    pub sum_doc_freq: u64,
    /// `None` for docs-only fields.
    pub sum_total_term_freq: Option<u64>,
    pub doc_count: u32,
    pub has_freqs: bool,
    pub has_positions: bool,
    pub has_offsets: bool,
    blocks: Vec<BlockEntry>,
}

impl LuceneFieldTerms {
    /// The field's stats for BM25 and norms bookkeeping.
    #[must_use]
    pub fn stats(&self) -> FieldStats {
        FieldStats {
            doc_count: u64::from(self.doc_count),
            sum_total_term_freq: self.sum_total_term_freq.unwrap_or(self.sum_doc_freq),
            sum_doc_freq: self.sum_doc_freq,
            num_terms: self.num_terms,
            terms_index_fp: 0,
            norms_offset: None,
        }
    }
}

/// The segment's Lucene terms dictionaries and postings files.
pub struct LuceneTermsReader {
    pub tim: Mmap,
    /// Absent when no field in the segment carries positions.
    pub pos: Option<Mmap>,
    pub doc: Mmap,
    pub pay: Option<Mmap>,
    pub(crate) fields: std::collections::HashMap<u32, LuceneFieldTerms>,
}

/// A decoded `.tip` trie node output: block pointer, terms flag, floor data.
struct TrieOutput {
    fp: u64,
    has_terms: bool,
    floor_data: Vec<u8>,
}

impl LuceneTermsReader {
    /// Opens the terms and postings files, parsing every field's `.tmd` record and
    /// walking its trie to build the block index.
    ///
    /// # Errors
    /// On malformed files.
    pub fn open(
        dir: &Path,
        name: &str,
        id: &[u8; 16],
        suffix: &str,
        fields: &crate::index::field_infos::FieldInfos,
    ) -> Result<Self> {
        let tim = map(dir, &format!("{name}_{suffix}.tim"))?;
        let tip = map(dir, &format!("{name}_{suffix}.tip"))?;
        let tmd = std::fs::read(dir.join(format!("{name}_{suffix}.tmd")))?;
        let doc = map(dir, &format!("{name}_{suffix}.doc"))?;
        let pos = map_opt(dir, &format!("{name}_{suffix}.pos"))?;
        let pay = map_opt(dir, &format!("{name}_{suffix}.pay"))?;
        verify_lucene_footer(&tim, ".tim")?;
        verify_lucene_footer(&tip, ".tip")?;
        verify_lucene_footer(&tmd, ".tmd")?;
        let (codec, version, header_id, _, mut pos_in) = parse_index_header(&tmd, ".tmd")?;
        if codec != TERMS_META_CODEC || version != TERMS_VERSION {
            return Err(corrupt(format!(".tmd: unsupported {codec} v{version}")));
        }
        if &header_id != id {
            return Err(corrupt(".tmd: segment id mismatch"));
        }
        // the postings format header + block size live inside .tmd
        let inner = parse_index_header(&tmd[pos_in..], ".tmd[postings]")?;
        if inner.0 != TERMS_CODEC || inner.1 != POSTINGS_VERSION {
            return Err(corrupt(format!(
                ".tmd: unsupported postings {} v{}",
                inner.0, inner.1
            )));
        }
        let mut i = In::new(&tmd, pos_in + inner.4);
        pos_in = 0;
        let _ = pos_in;
        let block_size = i.read_vint();
        if block_size != 256 {
            return Err(corrupt(format!(".tmd: unexpected block size {block_size}")));
        }
        let num_fields = i.read_vint();
        let mut map = std::collections::HashMap::new();
        let tip_slice: &[u8] = &tip;
        let tim_view: &[u8] = &tim;
        for _ in 0..num_fields {
            let number = i.read_vint();
            let num_terms = i.read_vlong();
            let info = fields
                .by_number(number)
                .ok_or_else(|| corrupt(".tmd: unknown field number"))?;
            let has_freqs = info.index_options.has_freqs();
            let has_positions = info.index_options.has_positions();
            let has_offsets = info.index_options.has_offsets();
            let sum_total_term_freq = has_freqs.then(|| i.read_vlong());
            let sum_doc_freq = i.read_vlong();
            let doc_count = i.read_vint();
            let min_len = i.read_vint() as usize;
            let min_term = take_bytes(&mut i, min_len)?.to_vec();
            let max_len = i.read_vint() as usize;
            let _max_term = take_bytes(&mut i, max_len)?.to_vec();
            let index_start = i.read_vlong() as usize;
            let root_fp = i.read_vlong() as usize;
            // the 8 over-read guard bytes live in .tip, not here
            let _index_end = i.read_vlong() as usize;
            if num_terms == 0 {
                continue;
            }
            // depth-first walk of the trie: every node with an output registers a
            // block; floor data contributes the sibling blocks of the same group
            let mut blocks: Vec<BlockEntry> = Vec::new();
            walk_trie(
                tip_slice,
                index_start + root_fp,
                &[],
                &mut |prefix, fp, has_terms, floor| {
                    register_group(tim_view, &prefix, fp, has_terms, floor, &mut blocks)
                },
            )?;
            // a floor sibling can also appear as a trie child of the same lead
            // byte; keep the first registration of each block (its floor prefix)
            blocks.dedup_by(|a, b| a.fp == b.fp);
            blocks.sort_by(|a, b| a.first_term.cmp(&b.first_term));
            map.insert(
                number,
                LuceneFieldTerms {
                    num_terms,
                    sum_doc_freq,
                    sum_total_term_freq,
                    doc_count,
                    has_freqs,
                    has_positions,
                    has_offsets,
                    blocks,
                },
            );
            let _ = min_term;
        }
        Ok(Self {
            tim,
            pos,
            doc,
            pay,
            fields: map,
        })
    }

    /// The field's terms structures, if the segment indexes it.
    #[must_use]
    pub fn field(&self, number: u32) -> Option<&LuceneFieldTerms> {
        self.fields.get(&number)
    }

    /// Looks a term up: binary-search the leaf blocks, scan the block's entries.
    ///
    /// # Errors
    /// On malformed blocks.
    pub fn lookup(&self, field: &LuceneFieldTerms, term: &[u8]) -> Result<Option<TermMeta>> {
        let mut lo = 0usize;
        let mut hi = field.blocks.len();
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if field.blocks[mid].first_term.as_slice() <= term {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        for entry in self.walk_terms(field, lo - 1)? {
            match entry.0.as_slice().cmp(term) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Ok(Some(entry.1)),
                std::cmp::Ordering::Greater => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Walk with the error surfaced per block (probe helper).
    fn walk_terms_report(&self, field: &LuceneFieldTerms, block: usize) -> Result<usize> {
        Ok(self.walk_terms(field, block)?.len())
    }

    /// Every (term, meta) of the field in dictionary order.
    ///
    /// # Errors
    /// On malformed blocks.
    pub fn iter_terms(&self, field: &LuceneFieldTerms) -> Result<Vec<(Vec<u8>, TermMeta)>> {
        let mut out = Vec::new();
        for b in 0..field.blocks.len() {
            out.extend(self.walk_terms(field, b)?);
        }
        Ok(out)
    }

    /// Walks one block's term entries in order: a stream of (term, meta). Sub
    /// blocks are separate trie outputs, registered and walked on their own.
    ///
    /// # Errors
    /// On malformed blocks.
    fn walk_terms(
        &self,
        field: &LuceneFieldTerms,
        block: usize,
    ) -> Result<Vec<(Vec<u8>, TermMeta)>> {
        let entry = &field.blocks[block];
        let mut out = Vec::new();
        self.walk_block(field, entry.fp, &entry.prefix, &mut |term, meta| {
            out.push((term.to_vec(), *meta));
        })?;
        Ok(out)
    }

    /// Parses one block's own term entries (sub-block entries are skipped: every
    /// block is a trie output, registered separately).
    ///
    /// # Errors
    /// On malformed blocks.
    fn walk_block(
        &self,
        field: &LuceneFieldTerms,
        fp: u64,
        prefix: &[u8],
        visit: &mut dyn FnMut(&[u8], &TermMeta),
    ) -> Result<()> {
        let tim: &[u8] = &self.tim;
        let at = usize::try_from(fp).map_err(|_| corrupt(".tim: bad block fp"))?;
        let mut input = In::new(tim, at);
        let code = input.read_vint();
        let num_entries = (code >> 1) as usize;
        let token = input.read_vlong();
        let is_leaf = token & 0x4 != 0;
        let suffix_len = (token >> 3) as usize;
        let suffix_blob = take_bytes(&mut input, suffix_len)?;
        let marker = input.read_vint();
        let all_equal = marker & 1 != 0;
        let lengths_len = (marker >> 1) as usize;
        // the suffix-lengths section is its own vint stream: per entry a length
        // (non-leaf entries carry the sub-block flag in bit 0 followed by the fp
        // delta); run-length encoded as (count << 1 | 1) + one byte when every
        // length is equal
        // uniform: one length byte covers every entry (leaf blocks only); the
        // streaming case is its own vint section with the sub-block fp deltas
        // interleaved after each flagged entry
        // allEqual: the section is just the one uniform length byte (the marker's
        // count field is the entry count, not a byte length); otherwise it is
        // lengths_len bytes
        let uniform = all_equal.then(|| u64::from(input.read_byte()));
        let lengths_start = input.pos;
        let mut lengths = In::new(tim, if all_equal { 0 } else { lengths_start });
        if !all_equal {
            let _ = take_bytes(&mut input, lengths_len)?;
        }
        let stats_len = input.read_vint() as usize;
        let mut stats = In::new(tim, input.pos);
        let _ = take_bytes(&mut input, stats_len)?;
        let _meta_len = input.read_vint() as usize;

        let mut suffix_at = 0usize;
        let mut prev: Option<TermMeta> = None;
        let mut run_remaining = 0u32;
        for (entry_no, _) in (0..num_entries).enumerate() {
            if std::env::var_os("TMD_DBG").is_some() {
                eprintln!("walk fp {fp} entry {entry_no}");
            }
            let raw = uniform.unwrap_or_else(|| u64::from(lengths.read_vint()));
            if is_leaf {
                let suffix = raw as usize;
                let mut term = prefix.to_vec();
                term.extend_from_slice(suffix_blob.get(suffix_at..suffix_at + suffix).ok_or_else(
                    || {
                        corrupt(format!(
                            ".tim: blob {}/{}, at suffix {suffix}",
                            suffix_blob.len(),
                            suffix_at
                        ))
                    },
                )?);
                suffix_at += suffix;
                let (df, term_ttf) = next_stats(&mut stats, field.has_freqs, &mut run_remaining);
                let term_state = decode_term_state(&mut input, prev.as_ref(), df, term_ttf, field)?;
                visit(&term, &term_state);
                prev = Some(term_state);
            } else {
                let is_block = raw & 1 != 0;
                let suffix = (raw >> 1) as usize;
                let mut sub_prefix = prefix.to_vec();
                sub_prefix.extend_from_slice(
                    suffix_blob
                        .get(suffix_at..suffix_at + suffix)
                        .ok_or_else(|| {
                            corrupt(format!(
                                ".tim: sub blob {}/{}, at suffix {suffix} raw {raw}",
                                suffix_blob.len(),
                                suffix_at
                            ))
                        })?,
                );
                suffix_at += suffix;
                if is_block {
                    // the sub block's fp delta rides in the lengths stream
                    let _delta = lengths.read_vlong();
                } else {
                    let (df, term_ttf) =
                        next_stats(&mut stats, field.has_freqs, &mut run_remaining);
                    let term_state =
                        decode_term_state(&mut input, prev.as_ref(), df, term_ttf, field)?;
                    visit(&sub_prefix, &term_state);
                    prev = Some(term_state);
                }
            }
        }
        Ok(())
    }
}

/// Registers one floor group: the block at `fp` (when it has terms) plus the
/// floor siblings its data describes (prefix + lead, `.tim` fp deltas).
fn register_group(
    tim: &[u8],
    prefix: &[u8],
    fp: u64,
    has_terms: bool,
    floor: &[u8],
    blocks: &mut Vec<BlockEntry>,
) -> Result<()> {
    if has_terms {
        let first = first_term_of(tim, fp, prefix)?;
        blocks.push(BlockEntry {
            prefix: prefix.to_vec(),
            fp,
            first_term: first,
        });
    }
    if floor.is_empty() {
        return Ok(());
    }
    let mut input = In::new(floor, 0);
    let siblings = input.read_vint();
    for _ in 0..siblings {
        let lead = input.read_byte();
        let coded = input.read_vlong();
        if coded & 1 == 0 {
            // the flag bit is hasTerms: siblings without terms hold only sub blocks
            continue;
        }
        let sub_fp = fp + (coded >> 1);
        // the floor lead is not part of the suffix coding: the sibling's terms
        // code against the parent prefix
        let first = first_term_of(tim, sub_fp, prefix)?;
        blocks.push(BlockEntry {
            prefix: prefix.to_vec(),
            fp: sub_fp,
            first_term: first,
        });
        let _ = lead;
    }
    Ok(())
}

/// Depth-first `.tip` trie walk, invoking `visit` for every node output with
/// (block prefix, fp, hasTerms, floor data).
/// A trie walk visitor: (block prefix, `.tim` fp, hasTerms, floor data).
type TrieVisit<'a> = dyn FnMut(Vec<u8>, u64, bool, &[u8]) -> Result<()> + 'a;

fn walk_trie(tip: &[u8], node_at: usize, prefix: &[u8], visit: &mut TrieVisit<'_>) -> Result<()> {
    let (output, children) = parse_node(tip, node_at)?;
    if let Some(out) = output {
        visit(prefix.to_vec(), out.fp, out.has_terms, &out.floor_data)?;
    }
    walk_trie_children(tip, &children, prefix, visit)
}

/// Walks a node's children (already parsed), prefixing their labels.
fn walk_trie_children(
    tip: &[u8],
    children: &Children,
    prefix: &[u8],
    visit: &mut TrieVisit<'_>,
) -> Result<()> {
    for (label, child_fp) in children.labels.iter().zip(&children.fps) {
        let mut sub_prefix = prefix.to_vec();
        sub_prefix.push(*label);
        walk_trie(tip, *child_fp as usize, &sub_prefix, visit)?;
    }
    Ok(())
}

/// A trie node's children: labels ascending with their absolute `.tip` pointers.
struct Children {
    labels: Vec<u8>,
    fps: Vec<u64>,
}

/// Parses the trie node at `at` (absolute `.tip` offset): its output (when the
/// node carries one) and its children (absolute pointers).
///
/// # Errors
/// On truncated or malformed nodes.
#[allow(clippy::too_many_lines)]
fn parse_node(tip: &[u8], at: usize) -> Result<(Option<TrieOutput>, Children)> {
    let header = u64::from_le_bytes(
        <[u8; 8]>::try_from(
            tip.get(at..at + 8)
                .ok_or_else(|| corrupt(".tip: truncated node"))?,
        )
        .map_err(|_| corrupt(".tip: truncated node"))?,
    );
    let mut pos = at + 1;
    match header & 3 {
        0 => {
            // leaf: no children; output fp + optional floor data
            let fp_bytes = (((header >> 2) & 7) as usize) + 1;
            // the output fp points into .tim (absolute), not into the .tip slice
            let fp = read_le_long_n(tip, pos, fp_bytes);
            pos += fp_bytes;
            let has_terms = header & (1 << 5) != 0;
            let floor_data = if header & (1 << 6) != 0 {
                take_floor(tip, &mut pos)?
            } else {
                Vec::new()
            };
            Ok((
                Some(TrieOutput {
                    fp,
                    has_terms,
                    floor_data,
                }),
                Children {
                    labels: Vec::new(),
                    fps: Vec::new(),
                },
            ))
        }
        1 | 2 => {
            // single child: label, delta, optional output
            let with_output = header & 3 == 1;
            let label = *tip
                .get(pos)
                .ok_or_else(|| corrupt(".tip: truncated label"))?;
            pos += 1;
            let child_fp_bytes = (((header >> 2) & 7) as usize) + 1;
            let delta = read_le_long_n(tip, pos, child_fp_bytes);
            pos += child_fp_bytes;
            let child_fp = (at as u64).saturating_sub(delta);
            let output = with_output.then(|| {
                let enc_bytes = (((header >> 5) & 7) as usize) + 1;
                let enc = read_le_long_n(tip, pos, enc_bytes);
                pos += enc_bytes;
                let floor_data = if enc & 1 != 0 {
                    take_floor(tip, &mut pos).unwrap_or_default()
                } else {
                    Vec::new()
                };
                TrieOutput {
                    fp: enc >> 2,
                    has_terms: enc & 2 != 0,
                    floor_data,
                }
            });
            Ok((
                output,
                Children {
                    labels: vec![label],
                    fps: vec![child_fp],
                },
            ))
        }
        _ => {
            // multi-children: the 3 header bytes are the low bytes of the long
            let children_fp_bytes = (((header >> 2) & 7) as usize) + 1;
            let has_out = header & (1 << 5) != 0;
            let enc_bytes = (((header >> 6) & 7) as usize) + 1;
            let strategy = (header >> 9) & 3;
            let strat_bytes = (((header >> 11) & 3) as usize) + 1;
            let min_label = ((header >> 16) & 0xFF) as u8;
            pos = at + 3;
            // layout: [encoded output][childCount (only with floors)][strategy]
            // [child deltas][floor data (at the very end)]
            let mut output = None;
            let mut has_floor = false;
            if has_out {
                let enc = read_le_long_n(tip, pos, enc_bytes);
                pos += enc_bytes;
                has_floor = enc & 1 != 0;
                output = Some(TrieOutput {
                    fp: enc >> 2,
                    has_terms: enc & 2 != 0,
                    floor_data: Vec::new(),
                });
            }
            if has_floor {
                // the child count byte precedes the strategy bytes
                pos += 1;
            }
            let labels = read_strategy(tip, &mut pos, strategy, min_label, strat_bytes)?;
            let mut fps = Vec::with_capacity(labels.len());
            for _ in 0..labels.len() {
                let delta = read_le_long_n(tip, pos, children_fp_bytes);
                pos += children_fp_bytes;
                fps.push((at as u64).saturating_sub(delta));
            }
            if has_floor {
                let floor_data = take_floor(tip, &mut pos)?;
                if let Some(out) = &mut output {
                    out.floor_data = floor_data;
                }
            }
            Ok((output, Children { labels, fps }))
        }
    }
}

/// Reads the floor section starting at `*pos`: vint(siblings) + per sibling
/// (lead byte, vlong(coded)).
fn take_floor(data: &[u8], pos: &mut usize) -> Result<Vec<u8>> {
    let mut at = *pos;
    let vint = |d: &[u8], at: &mut usize| -> Result<u64> {
        let mut v = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *d.get(*at).ok_or_else(|| corrupt(".tip: truncated floor"))?;
            *at += 1;
            v |= u64::from(b & 0x7F) << shift;
            shift += 7;
            if b < 0x80 {
                return Ok(v);
            }
        }
    };
    let siblings = vint(data, &mut at)?;
    for _ in 0..siblings {
        let _lead = *data
            .get(at)
            .ok_or_else(|| corrupt(".tip: truncated floor"))?;
        at += 1;
        vint(data, &mut at)?;
    }
    let end = at;
    let bytes = data
        .get(*pos..end)
        .ok_or_else(|| corrupt(".tip: truncated floor data"))?
        .to_vec();
    *pos = end;
    Ok(bytes)
}

/// Child labels per the save strategy: 2 = bit set (minLabel..), 1 = array
/// (labels[1..], minLabel implied first), 0 = reverse array (max label then the
/// absent labels).
fn read_strategy(
    data: &[u8],
    pos: &mut usize,
    strategy: u64,
    min_label: u8,
    strat_bytes: usize,
) -> Result<Vec<u8>> {
    let bytes = data
        .get(*pos..*pos + strat_bytes)
        .ok_or_else(|| corrupt(".tip: truncated strategy"))?
        .to_vec();
    *pos += strat_bytes;
    let mut labels = Vec::new();
    match strategy {
        2 => {
            // presence bitset: bit i covers label min_label + i; bit 0 (the first
            // arc) is always present
            for (k, &b) in bytes.iter().enumerate() {
                for bit in 0..8 {
                    let idx = k * 8 + bit;
                    if b & (1 << bit) != 0 {
                        labels.push(min_label + idx as u8);
                    }
                }
            }
        }
        1 => {
            // ARRAY stores labels[1..]: the count is the byte count + 1
            labels.push(min_label);
            labels.extend_from_slice(&bytes);
        }
        _ => {
            // reverse array: first byte = max label, then the ABSENT labels
            let max_label = bytes.first().copied().unwrap_or(min_label);
            labels.push(min_label);
            let mut next = usize::from(min_label) + 1;
            for &absent in &bytes[1..] {
                while next < usize::from(absent) {
                    labels.push(next as u8);
                    next += 1;
                }
                next += 1;
            }
            while next <= usize::from(max_label) {
                labels.push(next as u8);
                next += 1;
            }
        }
    }
    Ok(labels)
}

/// The block's first TERM: for leaf blocks the prefix plus the first suffix; a
/// non-leaf block's first own term entry is found during its walk, so the search
/// index uses the prefix itself for those.
fn first_term_of(tim: &[u8], fp: u64, prefix: &[u8]) -> Result<Vec<u8>> {
    let at = usize::try_from(fp).map_err(|_| corrupt(".tim: bad block fp"))?;
    let mut input = In::new(tim, at);
    let code = input.read_vint();
    let num_entries = (code >> 1) as usize;
    let token = input.read_vlong();
    let is_leaf = token & 0x4 != 0;
    let suffix_len = (token >> 3) as usize;
    let suffix_blob = take_bytes(&mut input, suffix_len)?;
    let marker = input.read_vint();
    let mut term = prefix.to_vec();
    if num_entries == 0 || !is_leaf {
        return Ok(term);
    }
    if marker & 1 != 0 {
        let suffix = usize::from(input.read_byte());
        term.extend_from_slice(
            suffix_blob
                .get(..suffix)
                .ok_or_else(|| corrupt(".tim: truncated suffix blob"))?,
        );
    } else {
        let suffix = input.read_vint() as usize;
        term.extend_from_slice(
            suffix_blob
                .get(..suffix)
                .ok_or_else(|| corrupt(".tim: truncated suffix blob"))?,
        );
    }
    Ok(term)
}

/// Per-entry stats with singleton run-length state.
fn next_stats(input: &mut In<'_>, has_freqs: bool, run_remaining: &mut u32) -> (u32, u64) {
    if *run_remaining > 0 {
        *run_remaining -= 1;
        return (1, 1);
    }
    let v = input.read_vint();
    if v & 1 != 0 {
        // this entry begins a run of (v >> 1) + 1 singleton terms
        *run_remaining = v >> 1;
        (1, 1)
    } else {
        let df = v >> 1;
        let ttf = if has_freqs {
            u64::from(df) + input.read_vlong()
        } else {
            u64::from(df)
        };
        (df, ttf)
    }
}

/// `encode_term_docs_only` inverse: delta-coded term state against `prev`.
fn decode_term_state(
    input: &mut In<'_>,
    prev: Option<&TermMeta>,
    df: u32,
    ttf: u64,
    field: &LuceneFieldTerms,
) -> Result<TermMeta> {
    let coded = input.read_vlong();
    let prev_singleton = prev.map_or(-1, |p| p.singleton_doc_id);
    let prev_fp = prev.map_or(0, |p| p.doc_start_fp);
    if std::env::var_os("TMD_DBG").is_some() {
        eprintln!(
            "decode_term_state: coded {coded} prev_singleton {prev_singleton} prev_fp {prev_fp} df {df}"
        );
    }
    let (doc_start_fp, singleton) = if coded & 1 != 0 {
        let delta = zigzag_decode(coded >> 1);
        if prev_singleton < 0 {
            return Err(corrupt(".tim: singleton delta without previous"));
        }
        let id = i32::try_from(i64::from(prev_singleton) + delta)
            .map_err(|_| corrupt(".tim: singleton overflow"))?;
        (prev_fp, id)
    } else {
        let fp = prev_fp + (coded >> 1);
        let singleton = if df == 1 {
            i32::try_from(input.read_vlong() as i64).unwrap_or(-1)
        } else {
            -1
        };
        (fp, singleton)
    };
    let mut pos_start_fp = 0u64;
    let mut last_pos_block_offset = -1i64;
    if field.has_positions {
        let prev_pos = prev.map_or(0, |p| p.pos_start_fp);
        pos_start_fp = prev_pos + input.read_vlong();
        if field.has_offsets {
            // the pay delta sits between the position delta and the block offset;
            // consumed here until the .pay offset reader lands
            let _pay_delta = input.read_vlong();
        }
        if ttf > 256 {
            last_pos_block_offset =
                i64::try_from(input.read_vlong()).map_err(|_| corrupt(".tim: pos offset"))?;
        }
    }
    Ok(TermMeta {
        doc_start_fp,
        singleton_doc_id: singleton,
        doc_freq: df,
        total_term_freq: ttf,
        pos_start_fp,
        last_pos_block_offset,
    })
}

#[cfg(test)]
mod probe_tests {
    use super::*;

    /// Manual probe: `PROBE=/tmp/lucgate/mb cargo test -p lucene-rs --lib probe_terms`
    #[test]
    fn probe_terms() {
        let Some(dir) = std::env::var_os("PROBE") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let fnm_bytes = std::fs::read(dir.join("_0.fnm")).unwrap();
        let fields = crate::index::lucene::read_fnm(&fnm_bytes).unwrap();
        let id = {
            let si = std::fs::read(dir.join("_0.si")).unwrap();
            let (_, _, id, _, _) = parse_index_header(&si, ".si").unwrap();
            id
        };
        let reader = LuceneTermsReader::open(&dir, "_0", &id, "Lucene104_0", &fields).unwrap();
        for (number, f) in &reader.fields {
            println!(
                "field {number}: terms {} blocks {}",
                f.num_terms,
                f.blocks.len()
            );
            for b in &f.blocks {
                println!(
                    "  block prefix {:?} fp {} first {:?}",
                    b.prefix,
                    b.fp,
                    String::from_utf8_lossy(&b.first_term)
                );
            }
            for (i, _) in f.blocks.iter().enumerate() {
                if let Err(e) = reader.walk_terms_report(f, i) {
                    println!("  block {i} ERR {e:?}");
                }
            }
            for (term, meta) in reader.iter_terms(f).unwrap() {
                println!(
                    "  term {:?} df {} ttf {} fp {}",
                    String::from_utf8_lossy(&term),
                    meta.doc_freq,
                    meta.total_term_freq,
                    meta.doc_start_fp
                );
            }
            for probe in [
                "body",
                "number",
                "0",
                "49",
                "alpha",
                "w000",
                "w160",
                "ubiquitous",
            ] {
                let m = reader.lookup(f, probe.as_bytes()).unwrap();
                println!("  lookup '{probe}': {:?}", m.map(|m| m.doc_freq));
            }
        }
    }
}
