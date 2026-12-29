//! Port of `Lucene104PostingsReader.BlockPostingsEnum` (no payloads/offsets). One enum type
//! serves top-k scoring (impacts), phrase matching (positions) and merging (full iteration).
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

use crate::codec::forutil::{self, BLOCK_SIZE};
use crate::codec::store::In;
use crate::pool::{Pooled, recyclable};

pub const NO_MORE_DOCS: i32 = i32::MAX;
const LEVEL1: i32 = LEVEL1_NUM_DOCS as i32;
const BLOCK: i32 = BLOCK_SIZE as i32;
const NONE: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Packed,
    Unary,
}

/// `DocAndFloatFeatureBuffer`: a batch of docs and per-doc features (freqs, then scores).
pub struct DocAndFreqBuffer {
    pub docs: Vec<i32>,
    pub features: Vec<f32>,
    pub size: usize,
}

impl Default for DocAndFreqBuffer {
    fn default() -> Self {
        Self {
            docs: vec![0; BLOCK_SIZE + 1],
            features: vec![0.0; BLOCK_SIZE + 1],
            size: 0,
        }
    }
}

pub const LEVEL1_FACTOR: usize = 32;
pub const LEVEL1_NUM_DOCS: usize = LEVEL1_FACTOR * BLOCK_SIZE;

/// Per-term metadata stored in the term dictionary (Lucene's `IntBlockTermState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TermMeta {
    pub doc_freq: u32,
    /// Equals `doc_freq` when frequencies are not indexed.
    pub total_term_freq: u64,
    pub doc_start_fp: u64,
    pub pos_start_fp: u64,
    /// Absolute `.pay` start pointer (0 when the field has no offsets).
    pub pay_start_fp: u64,
    /// Offset of the last (vInt-encoded) position block from `pos_start_fp`, or -1.
    pub last_pos_block_offset: i64,
    /// -1 unless `doc_freq == 1`, in which case the doc ID is inlined here.
    pub singleton_doc_id: i32,
}

/// What the field was indexed with (mirrors Lucene's `FieldInfo` flags).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedFeatures {
    pub freqs: bool,
    pub positions: bool,
    pub offsets: bool,
    /// Per-position payloads ride `.pay` (full blocks) and the `.pos` tail.
    pub payloads: bool,
}

/// Per-enum block buffers. Every element is written before it is read (the freq buffer of a
/// docs-only field is filled with 1 on creation), so recycled buffers need no clearing.
struct Buffers {
    doc_buffer: [i32; BLOCK_SIZE + 1],
    freq_buffer: [u32; BLOCK_SIZE],
    scratch: [u32; BLOCK_SIZE],
    pos_delta_buffer: [u32; BLOCK_SIZE],
    start_delta_buffer: [u32; BLOCK_SIZE],
    end_delta_buffer: [u32; BLOCK_SIZE],
    payload_length_buffer: [u32; BLOCK_SIZE],
    payload_start_buffer: [usize; BLOCK_SIZE],
    doc_bitset: [u64; BLOCK_SIZE / 2],
    doc_cumulative_word_pop_counts: [i32; BLOCK_SIZE / 2],
}

impl Default for Buffers {
    fn default() -> Self {
        Self {
            doc_buffer: [0; BLOCK_SIZE + 1],
            freq_buffer: [0; BLOCK_SIZE],
            scratch: [0; BLOCK_SIZE],
            pos_delta_buffer: [0; BLOCK_SIZE],
            start_delta_buffer: [0; BLOCK_SIZE],
            end_delta_buffer: [0; BLOCK_SIZE],
            payload_length_buffer: [0; BLOCK_SIZE],
            payload_start_buffer: [0; BLOCK_SIZE],
            doc_bitset: [0; BLOCK_SIZE / 2],
            doc_cumulative_word_pop_counts: [0; BLOCK_SIZE / 2],
        }
    }
}
recyclable!(Buffers);
recyclable!(DocAndFreqBuffer);

#[allow(clippy::struct_excessive_bools)] // mirrors BlockPostingsEnum's flags
pub struct PostingsEnum<'a> {
    data: &'a [u8],
    pos: usize,
    b: Pooled<Buffers>,
    doc_bitset_base: i32,
    encoding: Encoding,
    index_has_freq: bool,
    index_has_pos: bool,
    index_has_offsets: bool,
    index_has_payloads: bool,
    needs_pos: bool,
    needs_offsets: bool,

    doc: i32,
    prev_doc_id: i32,
    doc_count_left: i32,
    freq_fp: usize,
    level0_last_doc_id: i32,
    level0_doc_end_fp: usize,
    level1_last_doc_id: i32,
    level1_doc_end_fp: usize,
    level1_doc_count_upto: i32,
    doc_buffer_size: usize,
    doc_buffer_upto: usize,
    needs_refilling: bool,

    doc_freq: i32,
    total_term_freq: u64,
    singleton_doc_id: i32,

    level0_impacts: (usize, usize),
    level1_impacts: (usize, usize),

    // positions
    pos_data: &'a [u8],
    pos_fp: usize,
    pos_buffer_upto: usize,
    pos_pending_count: u64,
    pos_doc_buffer_upto: usize,
    position: u32,
    start_offset: u32,
    end_offset: u32,
    last_start_offset: u32,
    off_buffer_upto: usize,
    last_pos_block_fp: usize,
    level0_pos_end_fp: usize,
    level0_block_pos_upto: usize,
    level1_pos_end_fp: usize,
    level1_block_pos_upto: usize,

    // offsets (the `.pay` stream; the vInt tail interleaves into `.pos`)
    pay_data: &'a [u8],
    pay_fp: usize,
    level0_pay_fp: usize,
    level1_pay_fp: usize,

    // payloads: the current position block's per-position byte ranges; the bytes live
    // in `.pay` for full blocks and inline in `.pos` for the vInt tail
    payload_range: (usize, usize),
    payload_bytes_in_pos: bool,
}

impl<'a> PostingsEnum<'a> {
    /// Equivalent of `BlockPostingsEnum#reset`. `pos_data` may be empty unless `needs_pos`.
    ///
    /// # Panics
    /// When `needs_pos`/`needs_offsets` contradict `features`.
    #[must_use]
    pub fn new(
        data: &'a [u8],
        pos_data: &'a [u8],
        pay_data: &'a [u8],
        meta: &TermMeta,
        features: IndexedFeatures,
        needs_pos: bool,
        needs_offsets: bool,
    ) -> Box<Self> {
        assert!(
            !needs_pos || features.positions,
            "field was indexed without positions"
        );
        assert!(
            !needs_offsets || features.offsets,
            "field was indexed without offsets"
        );
        let pos_start = meta.pos_start_fp as usize;
        let total_term_freq = if features.freqs {
            meta.total_term_freq
        } else {
            meta.doc_freq as u64
        };
        let mut e = Box::new(PostingsEnum {
            data,
            pos: 0,
            b: Pooled::take(),
            doc_bitset_base: 0,
            encoding: Encoding::Packed,
            index_has_freq: features.freqs,
            index_has_pos: features.positions,
            index_has_offsets: features.offsets,
            index_has_payloads: features.payloads,
            needs_pos,
            needs_offsets,
            doc: -1,
            prev_doc_id: -1,
            doc_count_left: meta.doc_freq as i32,
            freq_fp: NONE,
            level0_last_doc_id: -1,
            level0_doc_end_fp: 0,
            level1_last_doc_id: -1,
            level1_doc_end_fp: 0,
            level1_doc_count_upto: 0,
            doc_buffer_size: BLOCK_SIZE,
            doc_buffer_upto: BLOCK_SIZE,
            needs_refilling: false,
            doc_freq: meta.doc_freq as i32,
            total_term_freq,
            singleton_doc_id: meta.singleton_doc_id,
            level0_impacts: (0, 0),
            level1_impacts: (0, 0),
            pos_data,
            pos_fp: pos_start,
            pos_buffer_upto: BLOCK_SIZE,
            pos_pending_count: 0,
            pos_doc_buffer_upto: BLOCK_SIZE,
            position: 0,
            start_offset: 0,
            end_offset: 0,
            last_start_offset: 0,
            off_buffer_upto: BLOCK_SIZE,
            last_pos_block_fp: match total_term_freq.cmp(&(BLOCK_SIZE as u64)) {
                std::cmp::Ordering::Less => pos_start,
                std::cmp::Ordering::Equal => NONE,
                std::cmp::Ordering::Greater => pos_start + meta.last_pos_block_offset as usize,
            },
            level0_pos_end_fp: pos_start,
            level0_block_pos_upto: 0,
            level1_pos_end_fp: pos_start,
            level1_block_pos_upto: 0,
            pay_data,
            pay_fp: meta.pay_start_fp as usize,
            level0_pay_fp: meta.pay_start_fp as usize,
            level1_pay_fp: meta.pay_start_fp as usize,
            payload_range: (0, 0),
            payload_bytes_in_pos: false,
        });
        if !features.freqs {
            e.b.freq_buffer.fill(1);
        }
        if e.doc_freq < LEVEL1 {
            e.level1_last_doc_id = NO_MORE_DOCS;
            if e.doc_freq > 1 {
                e.pos = meta.doc_start_fp as usize;
            }
        } else {
            e.level1_last_doc_id = -1;
            e.level1_doc_end_fp = meta.doc_start_fp as usize;
        }
        e
    }

    #[inline]
    const fn input(&self) -> In<'a> {
        In::new(self.data, self.pos)
    }

    #[inline]
    #[must_use]
    pub const fn doc_id(&self) -> i32 {
        self.doc
    }

    #[inline]
    #[must_use]
    pub const fn cost(&self) -> i64 {
        self.doc_freq as i64
    }

    #[cfg_attr(feature = "profile", inline(never))]
    #[cfg_attr(not(feature = "profile"), inline)]
    pub fn freq(&mut self) -> u32 {
        if self.freq_fp != NONE {
            let mut input = In::new(self.data, self.freq_fp);
            forutil::pfor_decode(&mut input, &mut self.b.freq_buffer);
            self.pos = input.pos;
            self.freq_fp = NONE;
        }
        self.b.freq_buffer[self.doc_buffer_upto - 1]
    }

    fn refill_full_block(&mut self) {
        let mut input = self.input();
        let bpv = input.read_byte() as i8;
        if bpv > 0 {
            forutil::decode(bpv as u32, &mut input, &mut self.b.scratch);
            let b = &mut *self.b;
            prefix_sum(&b.scratch, &mut b.doc_buffer, self.prev_doc_id);
            self.encoding = Encoding::Packed;
        } else {
            self.doc_bitset_base = self.prev_doc_id + 1;
            let num_longs = if bpv == 0 {
                self.b.doc_bitset[..BLOCK_SIZE / 64].fill(u64::MAX);
                BLOCK_SIZE / 64
            } else {
                let n = (-(bpv as i32)) as usize;
                for i in 0..n {
                    self.b.doc_bitset[i] = input.read_long();
                }
                n
            };
            let mut acc = 0;
            for i in 0..num_longs - 1 {
                acc += self.b.doc_bitset[i].count_ones() as i32;
                self.b.doc_cumulative_word_pop_counts[i] = acc;
            }
            self.b.doc_cumulative_word_pop_counts[num_longs - 1] = BLOCK;
            self.encoding = Encoding::Unary;
            // blocks hold BLOCK docs but doc ids spread past the base when the
            // block has gaps: the last doc is the bitset's highest set bit.
            // doc_buffer is untouched by this branch — reading it here would
            // leave stale state feeding the next block's decode
            let mut last = 0usize;
            for w in (0..num_longs).rev() {
                if self.b.doc_bitset[w] != 0 {
                    last = w * 64 + (63 - self.b.doc_bitset[w].leading_zeros() as usize);
                    break;
                }
            }
            self.prev_doc_id = self.doc_bitset_base + i32::try_from(last).unwrap_or(i32::MAX);
        }
        if self.index_has_freq {
            self.freq_fp = input.pos;
            forutil::pfor_skip(&mut input);
        }
        self.pos = input.pos;
        self.doc_count_left -= BLOCK;
        if self.encoding == Encoding::Packed {
            self.prev_doc_id = self.b.doc_buffer[BLOCK_SIZE - 1];
        }
        self.doc_buffer_upto = 0;
        self.pos_doc_buffer_upto = 0;
    }

    fn refill_remainder(&mut self) {
        debug_assert!(self.doc_count_left >= 0 && self.doc_count_left < BLOCK);
        if self.doc_freq == 1 {
            self.b.doc_buffer[0] = self.singleton_doc_id;
            self.b.freq_buffer[0] = self.total_term_freq as u32;
            self.b.doc_buffer[1] = NO_MORE_DOCS;
            self.doc_count_left = 0;
            self.doc_buffer_size = 1;
        } else {
            let n = self.doc_count_left as usize;
            let mut input = self.input();
            // PostingsUtil#readVIntBlock
            input.read_group_vints(&mut self.b.doc_buffer, n);
            if self.index_has_freq {
                for i in 0..n {
                    let v = self.b.doc_buffer[i] as u32;
                    self.b.doc_buffer[i] = (v >> 1) as i32;
                    self.b.freq_buffer[i] = if v & 1 != 0 { 1 } else { input.read_vint() };
                }
            }
            self.pos = input.pos;
            let mut acc = self.prev_doc_id;
            for d in &mut self.b.doc_buffer[..n] {
                acc += *d;
                *d = acc;
            }
            self.b.doc_buffer[n] = NO_MORE_DOCS;
            self.freq_fp = NONE;
            self.doc_buffer_size = n;
            self.doc_count_left = 0;
        }
        if self.doc_buffer_size > 0 {
            // a re-refill past the term's end leaves nothing decoded: keep the
            // previous block's last doc
            self.prev_doc_id = self.b.doc_buffer[self.doc_buffer_size - 1];
        }
        self.doc_buffer_upto = 0;
        self.pos_doc_buffer_upto = 0;
        self.encoding = Encoding::Packed;
    }

    #[inline]
    fn refill_docs(&mut self) {
        if self.doc_count_left >= BLOCK {
            self.refill_full_block();
        } else {
            self.refill_remainder();
        }
    }

    #[cfg_attr(feature = "profile", inline(never))]
    fn skip_level1_to(&mut self, target: i32) {
        loop {
            self.prev_doc_id = self.level1_last_doc_id;
            self.level0_last_doc_id = self.level1_last_doc_id;
            self.pos = self.level1_doc_end_fp;
            self.level0_pos_end_fp = self.level1_pos_end_fp;
            self.level0_block_pos_upto = self.level1_block_pos_upto;
            if self.index_has_offsets {
                self.level0_pay_fp = self.level1_pay_fp;
            }
            self.doc_count_left = self.doc_freq - self.level1_doc_count_upto;
            self.level1_doc_count_upto += LEVEL1;
            if self.doc_count_left < LEVEL1 {
                self.level1_last_doc_id = NO_MORE_DOCS;
                break;
            }
            let mut input = self.input();
            self.level1_last_doc_id += input.read_vint() as i32;
            let delta = input.read_vlong() as usize;
            self.level1_doc_end_fp = delta + input.pos;
            if self.index_has_freq {
                let _skip1_len = input.read_short();
                let num_impact_bytes = input.read_short() as usize;
                if self.level1_last_doc_id >= target {
                    self.level1_impacts = (input.pos, num_impact_bytes);
                }
                input.pos += num_impact_bytes;
                if self.index_has_pos {
                    self.level1_pos_end_fp += input.read_vlong() as usize;
                    self.level1_block_pos_upto = input.read_byte() as usize;
                    if self.index_has_offsets {
                        self.level1_pay_fp += input.read_vlong() as usize;
                        let _pay_upto = input.read_vint();
                    }
                }
                let _ = self.level1_pay_fp;
            }
            self.pos = input.pos;
            if self.level1_last_doc_id >= target {
                break;
            }
        }
    }

    #[cfg_attr(feature = "profile", inline(never))]
    fn do_move_to_next_level0_block(&mut self) {
        if self.needs_pos {
            if self.level0_pos_end_fp >= self.pos_fp {
                self.pos_fp = self.level0_pos_end_fp;
                self.pos_pending_count = self.level0_block_pos_upto as u64;
                self.pos_buffer_upto = BLOCK_SIZE;
            } else {
                debug_assert_eq!(self.freq_fp, NONE);
                self.pos_pending_count += self.freq_sum(self.pos_doc_buffer_upto, BLOCK_SIZE);
            }
        }
        if self.index_has_offsets && self.level0_pay_fp >= self.pay_fp {
            self.pay_fp = self.level0_pay_fp;
        }
        if self.doc_count_left >= BLOCK {
            let mut input = self.input();
            input.read_vlong(); // level0NumBytes
            self.level0_last_doc_id += input.read_vint15() as i32;
            let block_length = input.read_vlong15() as usize;
            self.level0_doc_end_fp = input.pos + block_length;
            if self.index_has_freq {
                let num_impact_bytes = input.read_vint() as usize;
                self.level0_impacts = (input.pos, num_impact_bytes);
                input.pos += num_impact_bytes;
                if self.index_has_pos {
                    self.level0_pos_end_fp += input.read_vlong() as usize;
                    self.level0_block_pos_upto = input.read_byte() as usize;
                    if self.index_has_offsets {
                        self.level0_pay_fp += input.read_vlong() as usize;
                        let _pay_upto = input.read_vint();
                    }
                }
            }
            self.pos = input.pos;
            self.refill_full_block();
        } else {
            self.level0_last_doc_id = NO_MORE_DOCS;
            self.refill_remainder();
        }
    }

    fn move_to_next_level0_block(&mut self) {
        if self.doc == self.level1_last_doc_id {
            self.skip_level1_to(self.doc + 1);
        }
        self.prev_doc_id = self.level0_last_doc_id;
        self.do_move_to_next_level0_block();
    }

    #[cfg_attr(feature = "profile", inline(never))]
    fn skip_level0_to(&mut self, target: i32) {
        let mut pos_fp;
        let mut pos_upto;
        let mut pay_fp = self.pay_fp;
        loop {
            self.prev_doc_id = self.level0_last_doc_id;
            pos_fp = self.level0_pos_end_fp;
            pos_upto = self.level0_block_pos_upto;
            // the entries are backward boundary markers: the seek lands on the
            // pointer as it stood before the entry, not after consuming it
            if self.index_has_offsets {
                pay_fp = self.level0_pay_fp;
            }
            if self.doc_count_left >= BLOCK {
                let mut input = self.input();
                let num_skip_bytes = input.read_vlong() as usize;
                let skip0_end = input.pos + num_skip_bytes;
                self.level0_last_doc_id += input.read_vint15() as i32;
                let found = target <= self.level0_last_doc_id;
                let block_length = input.read_vlong15() as usize;
                self.level0_doc_end_fp = input.pos + block_length;
                if self.index_has_freq && (found || self.needs_pos) {
                    let num_impact_bytes = input.read_vint() as usize;
                    if found {
                        self.level0_impacts = (input.pos, num_impact_bytes);
                    }
                    input.pos += num_impact_bytes;
                    // the skip entry's fields follow the field's on-disk layout,
                    // not the caller's requested features
                    if self.index_has_pos {
                        self.level0_pos_end_fp += input.read_vlong() as usize;
                        self.level0_block_pos_upto = input.read_byte() as usize;
                        if self.index_has_offsets {
                            self.level0_pay_fp += input.read_vlong() as usize;
                            let _pay_upto = input.read_vint();
                        }
                    }
                }
                self.pos = skip0_end;
                if found {
                    break;
                }
                self.pos = self.level0_doc_end_fp;
                self.doc_count_left -= BLOCK;
            } else {
                self.level0_last_doc_id = NO_MORE_DOCS;
                break;
            }
        }
        if self.needs_pos {
            self.seek_pos_data(pos_fp, pos_upto);
        }
        // the offsets land in `.pay` per block: seek it in step with `.pos`,
        // whatever the caller asked for
        if self.index_has_offsets && pay_fp >= self.pay_fp {
            self.pay_fp = pay_fp;
        }
    }

    fn seek_pos_data(&mut self, pos_fp: usize, pos_upto: usize) {
        // If pos_fp is behind, the positions of the next block's first docs are already
        // decoded: just account for the remaining freqs of this block.
        if pos_fp >= self.pos_fp {
            self.pos_fp = pos_fp;
            self.pos_pending_count = pos_upto as u64;
            self.pos_buffer_upto = BLOCK_SIZE;
        } else {
            self.pos_pending_count += self.freq_sum(self.pos_doc_buffer_upto, BLOCK_SIZE);
        }
    }

    pub fn advance_shallow(&mut self, target: i32) {
        if target > self.level0_last_doc_id {
            self.do_advance_shallow(target);
            self.needs_refilling = true;
        }
    }

    fn do_advance_shallow(&mut self, target: i32) {
        if target > self.level1_last_doc_id {
            self.skip_level1_to(target);
        } else if self.needs_refilling {
            self.pos = self.level0_doc_end_fp;
            self.doc_count_left -= BLOCK;
        }
        self.skip_level0_to(target);
    }

    #[inline]
    fn next_set_bit(&self, index: usize) -> i32 {
        let bits = &self.b.doc_bitset;
        let mut i = index >> 6;
        let word = bits[i] >> (index & 63);
        if word != 0 {
            return (index + word.trailing_zeros() as usize) as i32;
        }
        loop {
            i += 1;
            if i >= bits.len() {
                return NO_MORE_DOCS;
            }
            let w = bits[i];
            if w != 0 {
                return ((i << 6) + w.trailing_zeros() as usize) as i32;
            }
        }
    }

    #[cfg_attr(feature = "profile", inline(never))]
    pub fn next_doc(&mut self) -> i32 {
        if self.doc == self.level0_last_doc_id || self.needs_refilling {
            if self.needs_refilling {
                self.refill_docs();
                self.needs_refilling = false;
            } else {
                self.move_to_next_level0_block();
            }
        }
        match self.encoding {
            Encoding::Packed => self.doc = self.b.doc_buffer[self.doc_buffer_upto],
            Encoding::Unary => {
                let next = self.next_set_bit((self.doc - self.doc_bitset_base + 1) as usize);
                self.doc = self.doc_bitset_base + next;
            }
        }
        self.doc_buffer_upto += 1;
        self.doc
    }

    pub fn advance(&mut self, target: i32) -> i32 {
        if target > self.level0_last_doc_id || self.needs_refilling {
            if target > self.level0_last_doc_id {
                self.do_advance_shallow(target);
            }
            self.refill_docs();
            self.needs_refilling = false;
        }
        match self.encoding {
            Encoding::Packed => {
                let next = find_next_geq(
                    &self.b.doc_buffer,
                    target,
                    self.doc_buffer_upto,
                    self.doc_buffer_size,
                );
                self.doc = self.b.doc_buffer[next];
                self.doc_buffer_upto = next + 1;
            }
            Encoding::Unary => {
                let next = self.next_set_bit((target - self.doc_bitset_base) as usize);
                self.doc = self.doc_bitset_base + next;
                let word_index = (next >> 6) as usize;
                self.doc_buffer_upto = (1 + self.b.doc_cumulative_word_pop_counts[word_index]
                    - (self.b.doc_bitset[word_index] >> (next & 63)).count_ones() as i32)
                    as usize;
            }
        }
        self.doc
    }

    /// Consumes `k` docs from the current packed window starting at the head
    /// (the window's first element, sitting at `doc_buffer_upto - 1`), keeping
    /// `doc` at the last consumed doc so `next_doc`'s invariants hold.
    fn consume(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        self.doc_buffer_upto += k - 1;
        self.doc = self.b.doc_buffer[self.doc_buffer_upto - 1];
    }

    /// Counts this member's remaining docs one by one (the tail is bounded by
    /// the member's df, and goes through the general decode path).
    fn count_rest(&mut self, mut d: i32) -> u64 {
        let mut c = 0u64;
        while d != NO_MORE_DOCS {
            c += 1;
            d = self.next_doc();
        }
        c
    }

    /// The exact union count of two doc-ID-only members: a two-pointer merge
    /// over the members' decoded packed windows — Lucene counts the same union
    /// per `DocIdStream` block — falling to per-doc stepping while a member is
    /// on a bitset (sparse) block. No live docs: the caller gates.
    pub fn pair_union_count(&mut self, other: &mut Self) -> u64 {
        let mut n = 0u64;
        let mut da = self.next_doc();
        let mut db = other.next_doc();
        while da != NO_MORE_DOCS && db != NO_MORE_DOCS {
            if self.encoding == Encoding::Packed && other.encoding == Encoding::Packed {
                // the windows include each member's head (next_doc leaves it
                // at doc_buffer_upto - 1)
                let wa = &self.b.doc_buffer[self.doc_buffer_upto - 1..self.doc_buffer_size];
                let wb = &other.b.doc_buffer[other.doc_buffer_upto - 1..other.doc_buffer_size];
                let mut i = 0usize;
                let mut j = 0usize;
                while i < wa.len() && j < wb.len() {
                    match wa[i].cmp(&wb[j]) {
                        std::cmp::Ordering::Less => {
                            n += 1;
                            i += 1;
                        }
                        std::cmp::Ordering::Greater => {
                            n += 1;
                            j += 1;
                        }
                        std::cmp::Ordering::Equal => {
                            n += 1;
                            i += 1;
                            j += 1;
                        }
                    }
                }
                let a_drained = i == wa.len();
                let b_drained = j == wb.len();
                // read the surviving heads before the consumes (the windows
                // borrow the buffers)
                let next_a = if a_drained { 0 } else { wa[i] };
                let next_b = if b_drained { 0 } else { wb[j] };
                self.consume(i);
                other.consume(j);
                // a drained member takes its next doc; a member with a
                // surviving head consumes that head too — after consume(k)
                // it still sits unconsumed at doc_buffer_upto, and leaving
                // it there would let count_rest/next_doc return it twice
                if a_drained {
                    da = self.next_doc();
                } else {
                    self.doc = next_a;
                    self.doc_buffer_upto += 1;
                    da = next_a;
                }
                if b_drained {
                    db = other.next_doc();
                } else {
                    other.doc = next_b;
                    other.doc_buffer_upto += 1;
                    db = next_b;
                }
            } else {
                // a member sits on a bitset block: step the smaller head
                // per-doc until both are packed again
                n += 1;
                match da.cmp(&db) {
                    std::cmp::Ordering::Less => da = self.next_doc(),
                    std::cmp::Ordering::Greater => db = other.next_doc(),
                    std::cmp::Ordering::Equal => {
                        da = self.next_doc();
                        db = other.next_doc();
                    }
                }
            }
        }
        if da == NO_MORE_DOCS {
            n += other.count_rest(db);
        } else {
            n += self.count_rest(da);
        }
        n
    }

    #[inline]
    fn compute_buffer_end_boundary(&self, up_to: i32) -> usize {
        if self.doc_buffer_size != 0 && self.b.doc_buffer[self.doc_buffer_size - 1] < up_to {
            self.doc_buffer_size
        } else {
            find_next_geq(
                &self.b.doc_buffer,
                up_to,
                self.doc_buffer_upto,
                self.doc_buffer_size,
            )
        }
    }

    /// Count postings whose doc id is set in `wanted` (a doc-0-based bitset;
    /// docs beyond its length count as unwanted) and, when `live_words` is
    /// given, also in the live-docs bitset. Walks whole doc blocks — bitset
    /// blocks are AND+popcounted word-wise, packed blocks test the decoded doc
    /// ids — so a dense term costs no per-document iterator stepping.
    /// Consumes the enum.
    #[must_use]
    pub fn count_intersect(&mut self, wanted: &[u64], live_words: Option<&[u64]>) -> u64 {
        let mut total = 0u64;
        let mut block_index = 0usize;
        while self.doc_count_left > 0 {
            if self.doc_count_left >= BLOCK {
                // a level-1 skip entry precedes every 32-block group; terms
                // under one group carry no entries at all (the enum marks that
                // with level1_last_doc_id == NO_MORE_DOCS — calling the skip
                // walk then would poison the block boundaries)
                if block_index.is_multiple_of(LEVEL1_FACTOR)
                    && self.level1_last_doc_id != NO_MORE_DOCS
                {
                    self.skip_level1_to(self.level0_last_doc_id + 1);
                }
                self.prev_doc_id = self.level0_last_doc_id;
                self.do_move_to_next_level0_block();
                block_index += 1;
            } else {
                self.refill_remainder();
            }
            match self.encoding {
                Encoding::Unary => {
                    // the writer may drop trailing zero words and the pooled
                    // buffer keeps stale words past them — the cumulative
                    // popcounts mark the live prefix (its last entry is BLOCK)
                    let base = self.doc_bitset_base;
                    let block_mark = BLOCK;
                    let mut num_words = 1usize;
                    while num_words < self.b.doc_cumulative_word_pop_counts.len()
                        && self.b.doc_cumulative_word_pop_counts[num_words - 1] != block_mark
                    {
                        num_words += 1;
                    }
                    for w in 0..num_words {
                        let block_word = self.b.doc_bitset[w];
                        if block_word == 0 {
                            continue;
                        }
                        let doc0 = base + i32::try_from(w * 64).unwrap_or(i32::MAX);
                        let j = usize::try_from(doc0 / 64).unwrap_or(usize::MAX);
                        let s = (doc0 & 63) as u32;
                        let mut m = block_word & shift_pair(wanted, j, s);
                        if let Some(lw) = live_words {
                            m &= shift_pair(lw, j, s);
                        }
                        total += u64::from(m.count_ones());
                    }
                }
                Encoding::Packed => {
                    for i in 0..self.doc_buffer_size {
                        let d = usize::try_from(self.b.doc_buffer[i]).unwrap_or(usize::MAX);
                        let word = d / 64;
                        let bit = 1u64 << (d % 64);
                        let wanted_ok = wanted.get(word).is_some_and(|w| w & bit != 0);
                        let live_ok =
                            live_words.is_none_or(|w| w.get(word).is_some_and(|x| x & bit != 0));
                        if wanted_ok && live_ok {
                            total += 1;
                        }
                    }
                }
            }
        }
        total
    }

    /// Docs (and freqs as floats) of the current block that are < `up_to`, then advances to
    /// `up_to`. Not for use together with positions.
    #[cfg_attr(feature = "profile", inline(never))]
    pub fn next_postings(&mut self, up_to: i32, buffer: &mut DocAndFreqBuffer) {
        debug_assert!(!self.needs_refilling);
        buffer.size = 0;
        if self.doc >= up_to {
            return;
        }
        let up_to = (up_to as i64).min(self.level0_last_doc_id as i64 + 1) as i32;
        self.freq();
        let start = self.doc_buffer_upto - 1;
        match self.encoding {
            Encoding::Packed => {
                let end = self.compute_buffer_end_boundary(up_to);
                buffer.size = end - start;
                buffer.docs[..buffer.size].copy_from_slice(&self.b.doc_buffer[start..end]);
            }
            Encoding::Unary => {
                buffer.size = bitset_into_array(
                    &self.b.doc_bitset,
                    (self.doc - self.doc_bitset_base) as usize,
                    (up_to - self.doc_bitset_base) as usize,
                    self.doc_bitset_base,
                    &mut buffer.docs,
                );
            }
        }
        for i in 0..buffer.size {
            buffer.features[i] = self.b.freq_buffer[start + i] as f32;
        }
        self.advance(up_to);
    }

    // ---- positions ----

    fn freq_sum(&self, from: usize, to: usize) -> u64 {
        self.b.freq_buffer[from..to].iter().map(|&f| f as u64).sum()
    }

    /// Next position of the current doc; call at most `freq()` times per doc.
    #[cfg_attr(feature = "profile", inline(never))]
    pub fn next_position(&mut self) -> u32 {
        debug_assert!(self.needs_pos);
        if self.pos_doc_buffer_upto != self.doc_buffer_upto {
            self.accumulate_pending_positions();
            self.position = 0;
            if self.needs_offsets {
                self.start_offset = 0;
                self.last_start_offset = 0;
                self.off_buffer_upto = self.pos_buffer_upto;
            }
        }
        if self.pos_buffer_upto == BLOCK_SIZE {
            self.refill_positions();
            self.pos_buffer_upto = 0;
            if self.needs_offsets {
                self.off_buffer_upto = 0;
            }
        }
        self.position += self.b.pos_delta_buffer[self.pos_buffer_upto];
        if self.index_has_payloads {
            let i = self.pos_buffer_upto;
            let start = self.b.payload_start_buffer[i];
            let len = self.b.payload_length_buffer[i] as usize;
            self.payload_range = (start, start + len);
        }
        if self.needs_offsets {
            self.last_start_offset += self.b.start_delta_buffer[self.off_buffer_upto];
            self.start_offset = self.last_start_offset;
            self.end_offset = self.start_offset + self.b.end_delta_buffer[self.off_buffer_upto];
            self.off_buffer_upto += 1;
        }
        self.pos_buffer_upto += 1;
        self.pos_pending_count -= 1;
        self.position
    }

    /// Start byte offset of the token at the position last returned by
    /// [`PostingsEnum::next_position`] (offset-indexed fields only).
    #[must_use]
    pub const fn start_offset(&self) -> u32 {
        self.start_offset
    }

    /// End byte offset (exclusive) of the same token.
    #[must_use]
    pub const fn end_offset(&self) -> u32 {
        self.end_offset
    }

    /// The payload bytes of the position last returned by [`PostingsEnum::next_position`]
    /// (payload-indexed fields only; empty for positions without a payload).
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        let (start, end) = self.payload_range;
        if self.payload_bytes_in_pos {
            &self.pos_data[start..end]
        } else {
            &self.pay_data[start..end]
        }
    }

    fn accumulate_pending_positions(&mut self) {
        let freq = self.freq() as u64;
        self.pos_pending_count += self.freq_sum(self.pos_doc_buffer_upto, self.doc_buffer_upto);
        self.pos_doc_buffer_upto = self.doc_buffer_upto;
        if self.pos_pending_count > freq {
            self.skip_positions(freq);
            self.pos_pending_count = freq;
        }
    }

    fn skip_positions(&mut self, freq: u64) {
        let mut to_skip = (self.pos_pending_count - freq) as usize;
        let left_in_block = BLOCK_SIZE - self.pos_buffer_upto;
        if to_skip < left_in_block {
            self.pos_buffer_upto += to_skip;
            if self.needs_offsets {
                self.off_buffer_upto += to_skip;
            }
        } else {
            to_skip -= left_in_block;
            let mut input = In::new(self.pos_data, self.pos_fp);
            let mut pay = In::new(self.pay_data, self.pay_fp);
            while to_skip >= BLOCK_SIZE {
                debug_assert_ne!(input.pos, self.last_pos_block_fp);
                forutil::pfor_skip(&mut input);
                if self.index_has_payloads {
                    // [pfor payload lengths][vint byte count][payload bytes]
                    forutil::pfor_skip(&mut pay);
                    let byte_count = pay.read_vint() as usize;
                    pay.pos += byte_count;
                }
                if self.index_has_offsets {
                    forutil::pfor_skip(&mut pay);
                    forutil::pfor_skip(&mut pay);
                }
                to_skip -= BLOCK_SIZE;
            }
            self.pos_fp = input.pos;
            self.pay_fp = pay.pos;
            self.refill_positions();
            self.pos_buffer_upto = to_skip;
            if self.needs_offsets {
                self.off_buffer_upto = to_skip;
            }
        }
    }

    fn refill_positions(&mut self) {
        let mut input = In::new(self.pos_data, self.pos_fp);
        self.payload_bytes_in_pos = false;
        if self.pos_fp == self.last_pos_block_fp {
            // the vInt tail interleaves positions, payloads and offsets in `.pos`:
            // per token a (positionDelta<<1 | payloadLengthChanged) code — when set,
            // a payload length follows and every position with a non-empty payload
            // carries its bytes inline — then the offset start delta with the
            // length flag. The field's on-disk layout decides — consume the codes
            // even when the caller only asked for positions
            let count = (self.total_term_freq % BLOCK_SIZE as u64) as usize;
            let mut last_length = 0u32;
            let mut last_payload_length = 0u32;
            for i in 0..count {
                let code = input.read_vint();
                if self.index_has_payloads {
                    // the low bit is the payload-length-changed flag
                    self.b.pos_delta_buffer[i] = code >> 1;
                    let mut length = last_payload_length;
                    if code & 1 == 1 {
                        length = input.read_vint();
                        last_payload_length = length;
                    }
                    self.b.payload_length_buffer[i] = length;
                    self.b.payload_start_buffer[i] = input.pos;
                    if length != 0 {
                        input.pos += length as usize;
                    }
                } else {
                    self.b.pos_delta_buffer[i] = code;
                }
                if self.index_has_offsets {
                    let code = input.read_vint();
                    self.b.start_delta_buffer[i] = code >> 1;
                    if code & 1 == 1 {
                        last_length = input.read_vint();
                    }
                    self.b.end_delta_buffer[i] = last_length;
                }
            }
            self.payload_bytes_in_pos = true;
        } else {
            forutil::pfor_decode(&mut input, &mut self.b.pos_delta_buffer);
            if self.index_has_payloads {
                let mut pay = In::new(self.pay_data, self.pay_fp);
                forutil::pfor_decode(&mut pay, &mut self.b.payload_length_buffer);
                let byte_count = pay.read_vint() as usize;
                let base = pay.pos;
                let mut at = base;
                for i in 0..BLOCK_SIZE {
                    self.b.payload_start_buffer[i] = at;
                    at += self.b.payload_length_buffer[i] as usize;
                }
                pay.pos = base + byte_count;
                self.pay_fp = pay.pos;
            }
            if self.index_has_offsets {
                let mut pay = In::new(self.pay_data, self.pay_fp);
                forutil::pfor_decode(&mut pay, &mut self.b.start_delta_buffer);
                forutil::pfor_decode(&mut pay, &mut self.b.end_delta_buffer);
                self.pay_fp = pay.pos;
            }
        }
        self.pos_fp = input.pos;
    }

    // ---- impacts ----

    #[inline]
    #[must_use]
    pub const fn num_levels(&self) -> usize {
        if !self.index_has_freq || self.level1_last_doc_id == NO_MORE_DOCS {
            1
        } else {
            2
        }
    }

    #[inline]
    #[must_use]
    pub const fn doc_id_up_to(&self, level: usize) -> i32 {
        if !self.index_has_freq {
            return NO_MORE_DOCS;
        }
        match level {
            0 => self.level0_last_doc_id,
            1 => self.level1_last_doc_id,
            _ => NO_MORE_DOCS,
        }
    }

    /// Max of `freq * norm_inverse[norm]` over the impacts of `level` (see `Bm25::score_x`).
    #[cfg_attr(feature = "profile", inline(never))]
    #[must_use]
    /// The block's maximum raw term frequency (level 0 by construction of the
    /// impact encoding) — the union scorers sum these before scoring.
    pub fn max_freq_up_to(&self, level: usize) -> u32 {
        if !self.index_has_freq {
            return 1;
        }
        let (start, len) = if level == 0 && self.level0_last_doc_id != NO_MORE_DOCS {
            self.level0_impacts
        } else if level == 1 {
            self.level1_impacts
        } else {
            return u32::MAX;
        };
        let mut input = In::new(self.data, start);
        let end = start + len;
        let (mut freq, mut max) = (0u32, 0u32);
        while input.pos < end {
            let freq_delta = input.read_vint();
            freq += 1 + (freq_delta >> 1);
            max = max.max(freq);
            if freq_delta & 1 != 0 {
                let _ = input.read_zlong();
            }
        }
        max
    }

    #[must_use]
    pub fn max_impact_x(&self, level: usize, norm_inverse: &[f32; 256]) -> f32 {
        if !self.index_has_freq {
            return norm_inverse[1]; // freq 1, norm 1
        }
        let (start, len) = if level == 0 && self.level0_last_doc_id != NO_MORE_DOCS {
            self.level0_impacts
        } else if level == 1 {
            self.level1_impacts
        } else {
            return i32::MAX as f32 * norm_inverse[1];
        };
        let mut input = In::new(self.data, start);
        let end = start + len;
        let (mut freq, mut norm) = (0u32, 0i64);
        let mut max = 0f32;
        while input.pos < end {
            let freq_delta = input.read_vint();
            freq += 1 + (freq_delta >> 1);
            if freq_delta & 1 != 0 {
                norm += 1 + input.read_zlong();
            } else {
                norm += 1;
            }
            max = max.max(freq as f32 * norm_inverse[norm as u8 as usize]);
        }
        max
    }
}

/// `dst[i] = base + src[0] + ... + src[i]` (Lucene104PostingsReader#prefixSum).
#[inline]
fn prefix_sum(src: &[u32; BLOCK_SIZE], dst: &mut [i32; BLOCK_SIZE + 1], base: i32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[allow(unsafe_code, clippy::cast_ptr_alignment)] // loadu/storeu are unaligned
    // SAFETY: AVX2 is enabled at compile time; loads/stores stay within the 256-element arrays.
    unsafe {
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_permute2x128_si256,
            _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_shuffle_epi32,
            _mm256_slli_si256, _mm256_storeu_si256,
        };
        let mut carry = _mm256_set1_epi32(base);
        let last = _mm256_set1_epi32(7);
        for c in 0..BLOCK_SIZE / 8 {
            let mut x = _mm256_loadu_si256(src.as_ptr().add(c * 8).cast::<__m256i>());
            x = _mm256_add_epi32(x, _mm256_slli_si256::<4>(x));
            x = _mm256_add_epi32(x, _mm256_slli_si256::<8>(x));
            // carry the low 128-bit lane's total into the high lane
            let t = _mm256_shuffle_epi32::<0xFF>(x);
            x = _mm256_add_epi32(x, _mm256_permute2x128_si256::<0x08>(t, t));
            x = _mm256_add_epi32(x, carry);
            _mm256_storeu_si256(dst.as_mut_ptr().add(c * 8).cast::<__m256i>(), x);
            carry = _mm256_permutevar8x32_epi32(x, last);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut acc = base;
        for i in 0..BLOCK_SIZE {
            acc = acc.wrapping_add(src[i] as i32);
            dst[i] = acc;
        }
    }
}

/// The 64 bits of a doc-0-based bitset covering docs `[doc0, doc0 + 64)`: a
/// block bitset word aligns to its block base, the wanted bitset does not.
#[inline]
fn shift_pair(words: &[u64], j: usize, s: u32) -> u64 {
    let lo = words.get(j).copied().unwrap_or(0) >> s;
    let hi = if s == 0 {
        0
    } else {
        words.get(j + 1).copied().unwrap_or(0) << (64 - s)
    };
    lo | hi
}

/// VectorUtil#findNextGEQ: first index in [from, to) with buffer[i] >= target, else `to`.
/// Scans 16-wide chunks (a SIMD compare + movemask) for the next 64 entries, the common case,
/// then falls back to a branchless binary search for far targets.
#[cfg_attr(feature = "profile", inline(never))]
#[cfg_attr(not(feature = "profile"), inline)]
fn find_next_geq(buffer: &[i32], target: i32, from: usize, to: usize) -> usize {
    const W: usize = 16;
    if from >= to {
        // the caller's scan cursor already sits past this range (the enum
        // advanced past the decoded block): the answer is the range end
        return to;
    }
    let mut i = from;
    let scan_end = (from + 4 * W).min(to);
    while i + W <= scan_end {
        let mut m = 0u32;
        for (j, &v) in buffer[i..i + W].iter().enumerate() {
            m |= ((v >= target) as u32) << j;
        }
        if m != 0 {
            return i + m.trailing_zeros() as usize;
        }
        i += W;
    }
    if to - i <= W {
        while i < to {
            if buffer[i] >= target {
                return i;
            }
            i += 1;
        }
        return to;
    }
    // lower bound in [i, to): everything before i is < target
    let mut base = i;
    let mut len = to - i;
    while len > 1 {
        let half = len / 2;
        if buffer[base + half - 1] < target {
            base += half;
        }
        len -= half;
    }
    if buffer[base] < target {
        base + 1
    } else {
        base
    }
}

/// FixedBitSet#intoArray
#[cfg_attr(feature = "profile", inline(never))]
fn bitset_into_array(
    bits: &[u64],
    mut from: usize,
    to: usize,
    base: i32,
    out: &mut [i32],
) -> usize {
    let mut n = 0;
    let mut emit = |mut word: u64, base: i32, n: &mut usize| {
        while word != 0 {
            out[*n] = base + word.trailing_zeros() as i32;
            *n += 1;
            word &= word - 1;
        }
    };
    if from & 63 != 0 {
        let mut word = bits[from >> 6] >> (from & 63);
        let til_next = (64 - (from & 63)) & 63;
        if to - from < til_next {
            word &= (1u64 << (to - from)) - 1;
            emit(word, from as i32 + base, &mut n);
            return n;
        }
        emit(word, from as i32 + base, &mut n);
        from += til_next;
    }
    for (i, &word) in bits.iter().enumerate().take(to >> 6).skip(from >> 6) {
        emit(word, base + (i << 6) as i32, &mut n);
    }
    if to & 63 != 0 {
        let word = bits[to >> 6] & ((1u64 << (to & 63)) - 1);
        emit(word, base + (to & !63) as i32, &mut n);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sum_matches_scalar() {
        let mut src = [0u32; BLOCK_SIZE];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(2_654_435_761) % 1000;
        }
        let mut dst = [0i32; BLOCK_SIZE + 1];
        prefix_sum(&src, &mut dst, 12345);
        let mut acc = 12345i32;
        for i in 0..BLOCK_SIZE {
            acc += src[i] as i32;
            assert_eq!(dst[i], acc, "at {i}");
        }
    }

    pub fn enum_over<'a>(doc_image: &'a [u8], meta: &'a TermMeta) -> Box<PostingsEnum<'a>> {
        let features = IndexedFeatures {
            freqs: false,
            positions: false,
            offsets: false,
            payloads: false,
        };
        PostingsEnum::new(doc_image, &[], &[], meta, features, false, false)
    }

    pub fn write_docs_term(docs: &[u32]) -> (Vec<u8>, TermMeta) {
        use crate::index::lucene::postings::{FieldModes, LucenePostingsWriter};
        let mut w = LucenePostingsWriter::new(&[7u8; 16], "");
        w.set_field(FieldModes {
            freqs: false,
            positions: false,
            offsets: false,
            payloads: false,
            norms: false,
        });
        w.start_term();
        for &d in docs {
            w.write_doc(d, 1, 1);
        }
        let wmeta = w.finish_term(
            u32::try_from(docs.len()).unwrap_or(u32::MAX),
            u64::try_from(docs.len()).unwrap_or(u64::MAX),
        );
        let image = w
            .finish()
            .into_iter()
            .find(|(ext, _)| ext == ".doc")
            .unwrap()
            .1;
        let meta = TermMeta {
            doc_freq: u32::try_from(docs.len()).unwrap_or(u32::MAX),
            total_term_freq: 0,
            doc_start_fp: wmeta.doc_start_fp,
            pos_start_fp: 0,
            pay_start_fp: 0,
            last_pos_block_offset: -1,
            singleton_doc_id: -1,
        };
        (image, meta)
    }

    pub fn want(docs: impl IntoIterator<Item = u32>) -> Vec<u64> {
        let mut words = vec![0u64; 4096];
        for d in docs {
            words[d as usize / 64] |= 1u64 << (d % 64);
        }
        words
    }

    #[test]
    fn count_intersect_walks_bitset_and_packed_blocks() {
        // 300 consecutive docs: two full (bitset-encoded) blocks plus a 44-doc
        // vInt remainder
        let docs: Vec<u32> = (0..300).collect();
        let (image, meta) = write_docs_term(&docs);
        let wanted = want((0..300u32).step_by(2));
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 150);

        // all docs wanted: the count is the doc freq
        let wanted = want(0..300u32);
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 300);
        // nothing wanted past the term's docs: zero
        let wanted = want((1_000..1_300u32).collect::<Vec<u32>>());
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 0);
    }

    #[test]
    fn count_intersect_walks_packed_full_blocks() {
        // spread docs take the packed FOR encoding for every full block
        let docs: Vec<u32> = (0..256u32).map(|k| k * 16).collect();
        let (image, meta) = write_docs_term(&docs);
        let wanted = want(docs.iter().copied().filter(|d| d % 32 == 0));
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 128);
    }

    #[test]
    fn count_intersect_crosses_level1_skip_entries() {
        // 9000 consecutive docs: 35 full blocks — a level-1 entry precedes
        // block 0 and block 32, and the walk must consume both
        let docs: Vec<u32> = (0..9000).collect();
        let (image, meta) = write_docs_term(&docs);
        let wanted = want((0..9000u32).step_by(2));
        assert_eq!(
            enum_over(&image, &meta).count_intersect(&wanted, None),
            4500
        );
        let wanted = want(0..9000u32);
        assert_eq!(
            enum_over(&image, &meta).count_intersect(&wanted, None),
            9000
        );
        // nothing wanted: every block still walks (and the skips parse)
        let wanted = want((10_000..19_000u32).collect::<Vec<u32>>());
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 0);
    }

    #[test]
    fn count_intersect_singleton_and_live_filter() {
        let (image, mut meta) = write_docs_term(&[42]);
        meta.singleton_doc_id = 42;
        let mut e = enum_over(&image, &meta);
        assert_eq!(e.count_intersect(&want([42]), None), 1);
        assert_eq!(e.count_intersect(&want([41]), None), 0);

        // the live-docs bitset removes deleted documents from the count
        let docs: Vec<u32> = (0..300).collect();
        let (image, meta) = write_docs_term(&docs);
        let mut live = vec![u64::MAX; 5];
        live[0] &= !(1u64 << 5); // doc 5 is deleted
        let wanted = want(0..300u32);
        assert_eq!(enum_over(&image, &meta).count_intersect(&wanted, None), 300);
        assert_eq!(
            enum_over(&image, &meta).count_intersect(&wanted, Some(&live)),
            299
        );
    }
}
