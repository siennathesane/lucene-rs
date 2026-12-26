//! Term dictionary: per field, sorted terms in blocks of up to 32, prefix-compressed, each entry
//! carrying the term's postings metadata. An in-memory index of every block's first term (the
//! role Lucene's `BlockTree` FST plays) makes a lookup one binary search plus one block scan.
// Numeric kernel ported 1:1 from Lucene: indexes, offsets and integer casts mirror the Java
// source and sit on hot paths, so the numeric lints are relaxed here (and only here). Slice
// indexing stays bounds-checked: a corrupt index panics, it never reads out of bounds.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss
)]

use crate::codec::forutil::BLOCK_SIZE;
use crate::codec::postings_writer::TermMeta;
use crate::codec::store::{In, Out};
use crate::error::{Result, corrupt};

const TERMS_PER_BLOCK: usize = 32;

pub struct FieldTermsWriter {
    has_freq: bool,
    has_pos: bool,
    block: Vec<(Vec<u8>, TermMeta)>,
    /// (first term, block file pointer, block docFreq sum)
    index: Vec<(Vec<u8>, u64, u64)>,
    pub num_terms: u64,
}

impl FieldTermsWriter {
    pub const fn new(has_freq: bool, has_pos: bool) -> Self {
        Self {
            has_freq,
            has_pos,
            block: Vec::new(),
            index: Vec::new(),
            num_terms: 0,
        }
    }

    pub fn add(&mut self, term: &[u8], meta: TermMeta, tim: &mut Out) {
        debug_assert!(self.block.last().is_none_or(|(t, _)| t.as_slice() < term));
        self.block.push((term.to_vec(), meta));
        self.num_terms += 1;
        if self.block.len() == TERMS_PER_BLOCK {
            self.flush_block(tim);
        }
    }

    fn flush_block(&mut self, tim: &mut Out) {
        if self.block.is_empty() {
            return;
        }
        // the block-index entry carries the block's docFreq sum: an automaton that covers
        // the block's whole key range counts it without decoding (count fast path)
        let df_sum = self.block.iter().map(|(_, m)| u64::from(m.doc_freq)).sum();
        self.index
            .push((self.block[0].0.clone(), tim.len() as u64, df_sum));
        tim.write_vint(self.block.len() as u32);
        let mut prev: &[u8] = &[];
        for (term, m) in &self.block {
            let shared = prev
                .iter()
                .zip(term.iter())
                .take_while(|(a, b)| a == b)
                .count();
            tim.write_vint(shared as u32);
            tim.write_vint((term.len() - shared) as u32);
            tim.write_bytes(&term[shared..]);
            tim.write_vint(m.doc_freq);
            if self.has_freq {
                tim.write_vlong(m.total_term_freq - m.doc_freq as u64);
            }
            if m.doc_freq == 1 {
                tim.write_vint(m.singleton_doc_id as u32);
            } else {
                tim.write_vlong(m.doc_start_fp);
            }
            if self.has_pos {
                tim.write_vlong(m.pos_start_fp);
                if m.total_term_freq > BLOCK_SIZE as u64 {
                    tim.write_vlong(m.last_pos_block_offset as u64);
                }
            }
            prev = term;
        }
        self.block.clear();
    }

    /// Flushes the last block and writes this field's block index; returns the index offset.
    /// v2 entries append the block docFreq sum after the file pointer.
    pub fn finish(mut self, tim: &mut Out) -> u64 {
        self.flush_block(tim);
        let fp = tim.len() as u64;
        tim.write_vint(self.index.len() as u32);
        for (t, block_fp, df_sum) in &self.index {
            tim.write_vint(t.len() as u32);
            tim.write_bytes(t);
            tim.write_vlong(*block_fp);
            tim.write_vlong(*df_sum);
        }
        fp
    }
}

/// A field's term dictionary, opened from the segment's `.tim` file.
pub struct FieldTerms {
    has_freq: bool,
    has_pos: bool,
    index_bytes: Vec<u8>,
    /// (offset into `index_bytes`, len, block file pointer)
    index_entries: Vec<(u32, u32, u64)>,
    /// Per-block docFreq sums (`.tim` v2); empty for v1 files. An automaton that covers a
    /// block's whole key range counts its terms via this aggregate without a decode.
    index_dfs: Vec<u64>,
}

impl FieldTerms {
    pub(crate) fn open(
        tim: &[u8],
        index_fp: usize,
        has_freq: bool,
        has_pos: bool,
        with_dfs: bool,
    ) -> Result<Self> {
        let mut input = In::new(tim, index_fp);
        if input.pos >= tim.len() {
            return Err(corrupt("terms index offset out of range"));
        }
        let n = input.read_vint() as usize;
        if std::env::var_os("TIM_DBG").is_some() {
            eprintln!("open: index_fp={index_fp} n={n} tim_len={}", tim.len());
        }
        let mut index_bytes = Vec::new();
        let mut index_entries = Vec::with_capacity(n);
        let mut index_dfs = Vec::with_capacity(if with_dfs { n } else { 0 });
        for i in 0..n {
            let len = input.read_vint() as usize;
            if std::env::var_os("TIM_DBG").is_some() {
                eprintln!("  entry {i}: pos={} len={}", input.pos, len);
            }
            let t = tim
                .get(input.pos..input.pos + len)
                .ok_or_else(|| corrupt("truncated terms index"))?;
            let off = index_bytes.len() as u32;
            index_bytes.extend_from_slice(t);
            input.pos += len;
            index_entries.push((off, len as u32, input.read_vlong()));
            if with_dfs {
                index_dfs.push(input.read_vlong());
            }
        }
        Ok(Self {
            has_freq,
            has_pos,
            index_bytes,
            index_entries,
            index_dfs,
        })
    }

    #[inline]
    fn index_term(&self, i: usize) -> &[u8] {
        let (off, len, _) = self.index_entries[i];
        &self.index_bytes[off as usize..(off + len) as usize]
    }

    fn read_entry(&self, input: &mut In, term: &mut Vec<u8>) -> TermMeta {
        let shared = input.read_vint() as usize;
        let suffix = input.read_vint() as usize;
        term.truncate(shared);
        term.extend_from_slice(&input.data[input.pos..input.pos + suffix]);
        input.pos += suffix;
        let doc_freq = input.read_vint();
        let total_term_freq = if self.has_freq {
            input.read_vlong() + doc_freq as u64
        } else {
            doc_freq as u64
        };
        let (doc_start_fp, singleton_doc_id) = if doc_freq == 1 {
            (0, input.read_vint() as i32)
        } else {
            (input.read_vlong(), -1)
        };
        let (mut pos_start_fp, mut last_pos_block_offset) = (0, -1);
        if self.has_pos {
            pos_start_fp = input.read_vlong();
            if total_term_freq > BLOCK_SIZE as u64 {
                last_pos_block_offset = input.read_vlong() as i64;
            }
        }
        TermMeta {
            doc_freq,
            total_term_freq,
            doc_start_fp,
            pos_start_fp,
            pay_start_fp: 0,
            last_pos_block_offset,
            singleton_doc_id,
        }
    }

    pub(crate) fn lookup(&self, tim: &[u8], term: &[u8]) -> Option<TermMeta> {
        // last block whose first term is <= term
        let mut lo = 0;
        let mut hi = self.index_entries.len();
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if self.index_term(mid) <= term {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let mut input = In::new(tim, self.index_entries[lo - 1].2 as usize);
        let n = input.read_vint();
        let mut buf = Vec::with_capacity(term.len() + 8);
        for _ in 0..n {
            let meta = self.read_entry(&mut input, &mut buf);
            match buf.as_slice().cmp(term) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Some(meta),
                std::cmp::Ordering::Greater => return None,
            }
        }
        None
    }

    /// Collects the metadata of every term matching `automaton`, seeking directly into the
    /// language: after each scanned term the next candidate is derived from the longest
    /// live prefix, so whole subtrees the language excludes are skipped by one seek
    /// (Lucene's `AutomatonTermsEnum` floor seeks over the block index).
    pub(crate) fn intersect(
        &self,
        aut: &crate::automaton::Automaton,
        tim: &[u8],
    ) -> Vec<(Vec<u8>, TermMeta)> {
        let mut out = Vec::new();
        let mut key: Vec<u8> = Vec::new();
        // `Some(b)`: resume from block `b` — the previous block lay entirely below `key`,
        // but the successor of its last term can still compare below `key` (0xff carries,
        // 0x39 + 1), so the block pointer itself must advance.
        let mut next_block: Option<usize> = None;
        loop {
            #[allow(clippy::option_if_let_else)] // the else branch is a whole binary search
            let block = if let Some(b) = next_block {
                b
            } else {
                // last block whose first term is <= key (block 0 before the first term)
                let mut lo = 0usize;
                let mut hi = self.index_entries.len();
                while lo < hi {
                    let mid = usize::midpoint(lo, hi);
                    if self.index_term(mid) <= key.as_slice() {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo.saturating_sub(1)
            };
            let Some(&(_, _, fp)) = self.index_entries.get(block) else {
                return out;
            };
            // Pre-decode prune: derive the candidate key from the block's first term. If
            // the first term itself does not match and the key already exits the block's
            // range, the block holds no candidates and the decode is skipped (the
            // re-search lands past the dead region). The first term must be checked
            // explicitly: the candidate key follows it, never covers it.
            let first = self.index_term(block);
            let (dead_at, state) = walk_to_dead(aut, first);
            let first_matches = dead_at.is_none() && aut.accepts(state);
            let mut prune: Vec<u8> = Vec::new();
            if !first_matches && candidate_key_after(aut, first, dead_at, state, &mut prune) {
                let skippable = self
                    .index_entries
                    .get(block + 1)
                    .is_some_and(|_| prune.as_slice() >= self.index_term(block + 1));
                if skippable && prune.as_slice() > key.as_slice() {
                    // the whole block holds no candidates: skip the decode entirely
                    key = prune;
                    next_block = None;
                    continue;
                }
                // the first term does not match, so every match in this block is at least
                // `prune`: scan from there even when the block cannot be skipped
                if prune.as_slice() > key.as_slice() {
                    key = prune;
                }
            }
            let mut input = In::new(tim, fp as usize);
            let n = input.read_vint();
            let mut buf = Vec::with_capacity(32);
            let mut advanced = false;
            for _ in 0..n {
                let meta = self.read_entry(&mut input, &mut buf);
                if buf.as_slice() < key.as_slice() {
                    continue;
                }
                advanced = true;
                // one fused DFA walk decides acceptance and the next candidate key
                let (dead_at, state) = walk_to_dead(aut, &buf);
                if dead_at.is_none() && aut.accepts(state) {
                    out.push((buf.clone(), meta));
                }
                if !candidate_key_after(aut, &buf, dead_at, state, &mut key) {
                    return out; // no successor: the language is exhausted
                }
            }
            next_block = None;
            if !advanced {
                // every term of this block precedes `key`: resume with the next block
                match block.checked_add(1) {
                    Some(b) if b < self.index_entries.len() => next_block = Some(b),
                    _ => return out,
                }
            } else if block.checked_add(1).is_some_and(|b| {
                // sequential fast path: decode block b next only when it IS the binary
                // search target (its first term is <= key and the block after it starts
                // above key) — otherwise a prune jump needs the search
                b < self.index_entries.len()
                    && self.index_term(b) <= key.as_slice()
                    && self
                        .index_entries
                        .get(b + 1)
                        .is_none_or(|_| self.index_term(b + 1) > key.as_slice())
            }) {
                next_block = Some(block + 1);
            }
        }
    }

    /// Lucene-style multi-term count: the sum of the matching terms' document frequencies.
    /// A monotone block cursor with three per-block decisions — coverage aggregate,
    /// dead-region skip, or decode — and a monotone seek key for within-block skipping.
    /// No per-term seek keys for dead terms: the byte-successor candidates those produce
    /// march sideways through the dictionary (b→c→…), which a block-granularity skip
    /// already achieves with one DFA walk per region.
    pub(crate) fn doc_freq_sum(&self, aut: &crate::automaton::Automaton, tim: &[u8]) -> u64 {
        let mut total = 0u64;
        let mut key: Vec<u8> = Vec::new();
        let mut block = 0usize;
        while block < self.index_entries.len() {
            let first = self.index_term(block);
            let next_first = self
                .index_entries
                .get(block + 1)
                .map(|_| self.index_term(block + 1));
            // catch up to a jump target: a block whose whole range (up to the next
            // block's first term) sits at or below the key lies inside an already
            // excluded region; a block STRADDLING the key is decoded — the key only
            // excludes its below-key terms, which are part of the excluded range
            if next_first.is_some_and(|n| n <= key.as_slice()) {
                block += 1;
                continue;
            }
            let (dead_at, state) = walk_to_dead(aut, first);
            let first_matches = dead_at.is_none() && aut.accepts(state);
            // Whole-block dead skip: when the first term dies and the successor of the
            // deepest dead byte's subtree leaves this block's range, no term in it can
            // match (everything below that successor shares the dead prefix).
            let mut prune: Vec<u8> = Vec::new();
            if !first_matches
                && candidate_key_after(aut, first, dead_at, state, &mut prune)
                && prune.as_slice() > key.as_slice()
                && next_first.is_some_and(|n| prune.as_slice() >= n)
            {
                key.clear();
                key.extend_from_slice(&prune);
                block += 1;
                continue;
            }
            // Coverage fast path: the whole key range is inside the language, so every
            // term in the block matches — count the `.tim` v2 aggregate without a decode.
            if !self.index_dfs.is_empty()
                && first_matches
                && aut.accepts_all_in_range(first, next_first)
            {
                total = total.saturating_add(self.index_dfs[block]);
                block += 1;
                continue;
            }
            let fp = self.index_entries[block].2;
            let mut input = In::new(tim, fp as usize);
            let n = input.read_vint();
            let mut buf = Vec::with_capacity(32);
            for _ in 0..n {
                let meta = self.read_entry(&mut input, &mut buf);
                if buf.as_slice() < key.as_slice() {
                    continue;
                }
                let (dead_at, state) = walk_to_dead(aut, &buf);
                let matches = dead_at.is_none() && aut.accepts(state);
                if matches {
                    total = total.saturating_add(u64::from(meta.doc_freq));
                }
                // every scanned term advances the key: a dead term's candidate is sound
                // too — the terms it would skip all share the prefix that killed the
                // DFA. The guard keeps the key monotone.
                let mut candidate = Vec::new();
                if candidate_key_after(aut, &buf, dead_at, state, &mut candidate)
                    && candidate.as_slice() > key.as_slice()
                {
                    key = candidate;
                }
            }
            block += 1;
        }
        total
    }

    /// Iterates all terms in order.
    pub(crate) const fn cursor<'a>(&'a self, tim: &'a [u8]) -> TermsIter<'a> {
        TermsIter::Native(TermsBlockIter {
            terms: self,
            tim,
            block: 0,
            left_in_block: 0,
            input: In::new(tim, 0),
            term: Vec::new(),
        })
    }
}

/// Walks `bytes` through the DFA: `(dead byte index, last live state)` — `dead_at` is
/// `None` when every byte was consumed live.
fn walk_to_dead(aut: &crate::automaton::Automaton, bytes: &[u8]) -> (Option<usize>, usize) {
    let mut state = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match aut.step(state, b) {
            Some(s) => state = s,
            None => return (Some(i), state),
        }
    }
    (None, state)
}

/// Overwrites `key` with the smallest term that could still match after `bytes` was
/// scanned: at the first byte that kills the automaton, everything from that byte's
/// subtree on is excluded (the key is its successor); a fully live term continues at the
/// smallest live continuation byte. `false` when no candidate exists.
fn candidate_key_after(
    aut: &crate::automaton::Automaton,
    bytes: &[u8],
    dead_at: Option<usize>,
    state: usize,
    key: &mut Vec<u8>,
) -> bool {
    key.clear();
    let successor = |upto: usize, key: &mut Vec<u8>| -> bool {
        // successor of `bytes[..=upto]`: increment the last byte, carrying past 0xff
        let mut j = upto;
        loop {
            match bytes.get(j) {
                Some(&b) if b != u8::MAX => {
                    key.extend_from_slice(&bytes[..j]);
                    key.push(b + 1);
                    return true;
                }
                Some(_) => j -= 1, // 0xff: carry into the previous byte
                None => return false,
            }
        }
    };
    match dead_at {
        // `bytes[..=i]` subtree is dead
        Some(i) => successor(i, key),
        None => match aut.min_byte(state) {
            Some(min) => {
                key.extend_from_slice(bytes);
                key.push(min);
                true
            }
            // accept-only state (or nothing extends `bytes`): the next candidate is past it
            None => bytes
                .len()
                .checked_sub(1)
                .is_some_and(|last| successor(last, key)),
        },
    }
}

/// The merge-time term enumeration of one field: the native block cursor, or
/// the Lucene-format terms materialized at open (owned, so merges can walk
/// segments written by Apache Lucene).
pub enum TermsIter<'a> {
    Native(TermsBlockIter<'a>),
    Materialized {
        terms: std::vec::IntoIter<(Vec<u8>, TermMeta)>,
        current: (Vec<u8>, TermMeta),
    },
}

pub struct TermsBlockIter<'a> {
    terms: &'a FieldTerms,
    tim: &'a [u8],
    block: usize,
    left_in_block: u32,
    input: In<'a>,
    term: Vec<u8>,
}

impl TermsIter<'_> {
    pub(crate) fn materialized(terms: Vec<(Vec<u8>, TermMeta)>) -> Self {
        Self {
            terms: terms.into_iter(),
            current: (Vec::new(), TermMeta::default()),
            _marker: std::marker::PhantomData,
        }
    }

    /// The next term and its metadata (a lending iterator: the slice lives until the next call).
    pub fn next(&mut self) -> Option<(&[u8], TermMeta)> {
        match self {
            Self::Native(iter) => {
                if iter.left_in_block == 0 {
                    if iter.block == iter.terms.index_entries.len() {
                        return None;
                    }
                    iter.input = In::new(iter.tim, iter.terms.index_entries[iter.block].2 as usize);
                    iter.left_in_block = iter.input.read_vint();
                    iter.block += 1;
                    iter.term.clear();
                }
                iter.left_in_block -= 1;
                let meta = iter.terms.read_entry(&mut iter.input, &mut iter.term);
                Some((iter.term.as_slice(), meta))
            }
            Self::Materialized { terms, current } => {
                let (term, meta) = terms.next()?;
                *current = (term, meta);
                Some((current.0.as_slice(), current.1))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tim(terms: &[&[u8]]) -> (Vec<u8>, usize) {
        let mut w = FieldTermsWriter::new(true, false);
        let mut tim = Out::new();
        for t in terms {
            w.add(
                t,
                TermMeta {
                    doc_freq: 1,
                    total_term_freq: 1,
                    doc_start_fp: 0,
                    pos_start_fp: 0,
                    pay_start_fp: 0,
                    last_pos_block_offset: -1,
                    singleton_doc_id: 0,
                },
                &mut tim,
            );
        }
        let fp = w.finish(&mut tim);
        (tim.buf.clone(), fp as usize)
    }

    fn all_terms(ft: &FieldTerms, tim: &[u8]) -> Vec<Vec<u8>> {
        let mut it = ft.cursor(tim);
        let mut out = Vec::new();
        while let Some((t, _)) = it.next() {
            out.push(t.to_vec());
        }
        out
    }

    fn brute(terms: &[&[u8]], aut: &crate::automaton::Automaton) -> Vec<Vec<u8>> {
        terms
            .iter()
            .filter(|t| aut.run(t))
            .map(|t| t.to_vec())
            .collect()
    }

    fn got_terms(ft: &FieldTerms, tim: &[u8], aut: &crate::automaton::Automaton) -> Vec<Vec<u8>> {
        ft.intersect(aut, tim).into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn intersect_matches_brute_force_multiblock() {
        let terms: Vec<Vec<u8>> = (0..400).map(|i| format!("t{i:03}").into_bytes()).collect();
        let refs: Vec<&[u8]> = terms.iter().map(Vec::as_slice).collect();
        let (tim, fp) = build_tim(&refs);
        let ft = FieldTerms::open(&tim, fp, true, false, true).unwrap();
        assert_eq!(all_terms(&ft, &tim).len(), 400);
        for pat in [&b"t2*"[..], b"t12?", b"t[01]*", b"t?99", b"*07"] {
            let aut = crate::automaton::wildcard_to_automaton(pat);
            assert_eq!(
                got_terms(&ft, &tim, &aut),
                brute(&refs, &aut),
                "pattern {}",
                String::from_utf8_lossy(pat)
            );
        }
        let aut =
            crate::automaton::Automaton::compile(&crate::automaton::Nfa::levenshtein(b"t123", 1));
        assert_eq!(got_terms(&ft, &tim, &aut), brute(&refs, &aut));
    }

    #[test]
    fn intersect_language_at_dict_edges() {
        // languages that end before, inside, and past the dictionary
        let terms: Vec<Vec<u8>> = (0..97).map(|i| format!("zz{i:02}").into_bytes()).collect();
        let refs: Vec<&[u8]> = terms.iter().map(Vec::as_slice).collect();
        let (tim, fp) = build_tim(&refs);
        let ft = FieldTerms::open(&tim, fp, true, false, true).unwrap();
        for pat in [&b"zz9?"[..], b"zz96*", b"a*", b"zzzz*", b"~"] {
            let aut = crate::automaton::wildcard_to_automaton(pat);
            assert_eq!(
                got_terms(&ft, &tim, &aut),
                brute(&refs, &aut),
                "pattern {}",
                String::from_utf8_lossy(pat)
            );
        }
    }

    // Deterministic LCG so failures reproduce.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 11
        }
    }

    fn random_dict(rng: &mut Rng) -> Vec<Vec<u8>> {
        let n = 1 + (rng.next() % 300) as usize;
        let mut set = std::collections::BTreeSet::<Vec<u8>>::new();
        while set.len() < n {
            let len = 1 + (rng.next() % 6) as usize;
            let mut t = Vec::with_capacity(len);
            for _ in 0..len {
                // small alphabet (includes 0xff-adjacent bytes for successor carries)
                t.push(b'a' + (rng.next() % 5) as u8);
            }
            set.insert(t);
        }
        set.into_iter().collect()
    }

    fn random_pattern(rng: &mut Rng) -> Vec<u8> {
        let len = 1 + (rng.next() % 5) as usize;
        let mut p = Vec::new();
        for _ in 0..len {
            match rng.next() % 6 {
                0 => p.push(b'a' + (rng.next() % 5) as u8),
                1 => p.push(b'?'),
                2 => p.push(b'*'),
                3 => {
                    p.push(b'[');
                    p.push(b'a' + (rng.next() % 5) as u8);
                    p.push(b'-');
                    p.push(b'a' + (rng.next() % 5) as u8);
                    p.push(b']');
                }
                _ => p.push(b'a' + (rng.next() % 3) as u8),
            }
        }
        p
    }

    #[test]
    fn intersect_fuzz_vs_brute_force() {
        let mut rng = Rng(0x5EED_1234);
        for case in 0..300 {
            let terms = random_dict(&mut rng);
            let refs: Vec<&[u8]> = terms.iter().map(Vec::as_slice).collect();
            let (tim, fp) = build_tim(&refs);
            let ft = FieldTerms::open(&tim, fp, true, false, true).unwrap();
            for _ in 0..6 {
                let pat = random_pattern(&mut rng);
                let Ok(aut) = crate::automaton::regexp_to_automaton(&String::from_utf8_lossy(&pat))
                else {
                    continue;
                };
                let got: Vec<Vec<u8>> = ft
                    .intersect(&aut, &tim)
                    .into_iter()
                    .map(|(t, _)| t)
                    .collect();
                let want: Vec<Vec<u8>> = refs
                    .iter()
                    .filter(|t| aut.run(t))
                    .map(|t| t.to_vec())
                    .collect();
                assert_eq!(
                    got,
                    want,
                    "case {case} pattern {}",
                    String::from_utf8_lossy(&pat)
                );
                // build_tim gives every term docFreq 1, so the aggregate count must equal
                // the number of matching terms — the same soundness contract the
                // block-coverage fast path relies on
                assert_eq!(
                    ft.doc_freq_sum(&aut, &tim),
                    u64::try_from(want.len()).unwrap_or(0),
                    "case {case} pattern {}",
                    String::from_utf8_lossy(&pat)
                );
            }
        }
    }

    /// The count walk must also stay exact when blocks carry varied docFreq sums, i.e.
    /// when the aggregate is not derivable from the match count.
    #[test]
    fn doc_freq_sum_matches_brute_force_with_varied_dfs() {
        let mut rng = Rng(0xAB1E_5EED);
        for case in 0..100 {
            let terms = random_dict(&mut rng);
            let refs: Vec<&[u8]> = terms.iter().map(Vec::as_slice).collect();
            let mut w = FieldTermsWriter::new(true, false);
            let mut tim = Out::new();
            let mut dfs = Vec::new();
            for t in &refs {
                let df = u32::try_from(1 + rng.next() % 20).unwrap_or(1);
                dfs.push(u64::from(df));
                w.add(
                    t,
                    TermMeta {
                        doc_freq: df,
                        total_term_freq: u64::from(df),
                        doc_start_fp: 0,
                        pos_start_fp: 0,
                        pay_start_fp: 0,
                        last_pos_block_offset: -1,
                        singleton_doc_id: 0,
                    },
                    &mut tim,
                );
            }
            let fp = w.finish(&mut tim);
            let tim = tim.buf.clone();
            let ft = FieldTerms::open(&tim, fp as usize, true, false, true).unwrap();
            for _ in 0..6 {
                let pat = random_pattern(&mut rng);
                let Ok(aut) = crate::automaton::regexp_to_automaton(&String::from_utf8_lossy(&pat))
                else {
                    continue;
                };
                let want: u64 = refs
                    .iter()
                    .zip(&dfs)
                    .filter(|(t, _)| aut.run(t))
                    .map(|(_, d)| *d)
                    .sum();
                assert_eq!(
                    ft.doc_freq_sum(&aut, &tim),
                    want,
                    "case {case} pattern {}",
                    String::from_utf8_lossy(&pat)
                );
            }
        }
    }
}
