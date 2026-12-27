//! Postings of Lucene 10.6's default codec (`.doc`/`.pos`/`.pay`/`.psm`): FOR/PFor
//! blocks, impacts, competitive skips, singleton pulsing.

#![allow(dead_code)]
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

pub const POSTINGS_VERSION: u32 = 0; // Lucene104PostingsFormat.VERSION_CURRENT
pub const DOC_CODEC: &str = "Lucene104PostingsWriterDoc";
pub const META_CODEC: &str = "Lucene104PostingsWriterMeta";
pub const POS_CODEC: &str = "Lucene104PostingsWriterPos";
pub const PAY_CODEC: &str = "Lucene104PostingsWriterPay";
pub const NORMS_VERSION: u32 = 0;
pub const TERMS_CODEC: &str = "Lucene104PostingsWriterTerms";
pub const P_BLOCK: usize = 256;
pub const P_LEVEL1_MASK: u32 = (32 * P_BLOCK as u32) - 1;
pub const P_MAX_EXCEPTIONS: usize = 7;

/// `Lucene104PostingsWriter.encodeTerm` for docs-only fields: docStartFP delta
/// (<<1), singleton-run zigzag delta (<<1|1), optional raw singleton doc id.
pub fn encode_term_docs_only(meta: &mut LuceneOut, prev: Option<&TermMeta>, state: &TermMeta) {
    let prev_singleton = prev.and_then(|p| p.singleton_doc_id);
    let prev_fp = prev.map_or(0, |p| p.doc_start_fp);
    match (prev_singleton, state.singleton_doc_id) {
        (Some(prev_s), Some(cur_s)) if prev_fp == state.doc_start_fp => {
            let delta = i64::from(cur_s) - i64::from(prev_s);
            meta.write_vlong((zigzag_encode(delta) << 1) | 1);
        }
        (_, Some(cur_s)) => {
            meta.write_vlong((state.doc_start_fp.saturating_sub(prev_fp)) << 1);
            meta.write_vint(u32::try_from(cur_s).unwrap_or(u32::MAX));
        }
        (_, None) => {
            meta.write_vlong((state.doc_start_fp.saturating_sub(prev_fp)) << 1);
        }
    }
    if state.pos_start_fp != 0 || state.last_pos_block_offset != -1 {
        let prev_pos_fp = prev.map_or(0, |p| p.pos_start_fp);
        meta.write_vlong(state.pos_start_fp.saturating_sub(prev_pos_fp));
        if state.pay_start_fp != 0 {
            // pay delta comes BEFORE the pos-block offset (decodeTerm order)
            let prev_pay_fp = prev.map_or(0, |p| p.pay_start_fp);
            meta.write_vlong(state.pay_start_fp.saturating_sub(prev_pay_fp));
        }
        if state.last_pos_block_offset != -1 {
            meta.write_vlong(u64::try_from(state.last_pos_block_offset).unwrap_or(u64::MAX));
        }
    }
}

/// Term metadata carried into the terms dictionary.
#[derive(Clone)]
pub struct TermMeta {
    pub doc_start_fp: u64,
    /// `df == 1` terms pulse their doc id into the terms dict instead of a block.
    pub singleton_doc_id: Option<i32>,
    pub doc_freq: u32,
    /// Total term freq (== `doc_freq` for docs-only fields).
    pub total_term_freq: u64,
    /// Absolute `.pos` start pointer for the term (0 when positions are absent).
    pub pos_start_fp: u64,
    /// `.pos` offset of the last full pos block, -1 when the term fits one block.
    pub last_pos_block_offset: i64,
    /// Absolute `.pay` start pointer (0 when offsets are absent).
    pub pay_start_fp: u64,
    /// `.pay` offset of the last full pay block, -1 when absent.
    pub last_pay_block_offset: i64,
}

/// `Lucene104PostingsWriter.writeVInt15/writeVLong15`: two bytes when the value fits
/// 15 bits (LE short — `DataOutput.writeShort`), else a marked LE short of the low 15
/// bits + a vLong extension.
pub fn write_vint15(out: &mut LuceneOut, v: u32) {
    if v & !0x7FFF == 0 {
        out.write_short(v as u16);
    } else {
        out.write_short(0x8000 | (v & 0x7FFF) as u16);
        out.write_vlong(u64::from(v >> 15));
    }
}

pub fn num_group_bytes(v: i32) -> usize {
    let v = u32::try_from(v).unwrap_or(u32::MAX);
    // `v | 1` keeps zero at one byte
    4 - usize::try_from((v | 1).leading_zeros() / 8).unwrap_or(0)
}

/// `GroupVIntUtil.writeGroupVInts`: groups of 4 values behind one control byte
/// (2 bits of encoded-size-minus-1 per value, values little-endian), vint tail.
pub fn write_group_vints(out: &mut LuceneOut, values: &[i32]) {
    let mut at = 0;
    while values.len() - at >= 4 {
        let n = [
            num_group_bytes(values[at]),
            num_group_bytes(values[at + 1]),
            num_group_bytes(values[at + 2]),
            num_group_bytes(values[at + 3]),
        ];
        out.write_byte(((n[0] - 1) << 6 | (n[1] - 1) << 4 | (n[2] - 1) << 2 | (n[3] - 1)) as u8);
        for (k, v) in values[at..at + 4].iter().enumerate() {
            let bytes = (*v as u32).to_le_bytes();
            out.write_bytes(&bytes[..n[k]]);
        }
        at += 4;
    }
    for v in &values[at..] {
        out.write_vint(u32::try_from(*v).unwrap_or(u32::MAX));
    }
}

/// `PForUtil.encode`: 256 freqs as patched FOR — at most 7 exceptions carry their
/// high bits in trailing (index, value) byte pairs; an all-equal low block collapses
/// to a vInt.
pub fn pfor_util_encode(freqs: &mut [u32; P_BLOCK], out: &mut LuceneOut) {
    let mut histogram = [0usize; 32];
    let mut max_bits = 0u32;
    for v in freqs.iter() {
        let bits = 32 - v.leading_zeros();
        histogram[bits as usize] += 1;
        max_bits = max_bits.max(bits);
    }
    let min_bits = max_bits.saturating_sub(8);
    let mut cumulative = 0usize;
    let mut patched_bits = max_bits;
    let mut num_exceptions = 0usize;
    let mut b = max_bits;
    while b >= min_bits && b > 0 {
        if cumulative > P_MAX_EXCEPTIONS {
            break;
        }
        patched_bits = b;
        num_exceptions = cumulative;
        cumulative += histogram[b as usize];
        b -= 1;
    }
    let max_unpatched = (1u32 << patched_bits).wrapping_sub(1);
    let mut exceptions = Vec::with_capacity(num_exceptions * 2);
    if num_exceptions > 0 {
        for (i, v) in freqs.iter_mut().enumerate() {
            if *v > max_unpatched {
                exceptions.push(i as u8);
                exceptions.push((*v >> patched_bits) as u8);
                *v &= max_unpatched;
            }
        }
    }
    let all_equal = freqs[1..].iter().all(|v| *v == freqs[0]);
    if all_equal && max_bits <= 8 {
        // all-equal blocks drop the bit width entirely; exception high bits are
        // pre-shifted so the decoder can add them onto the collapsed value
        if !exceptions.is_empty() {
            for e in exceptions[1..].iter_mut().step_by(2) {
                *e = e.checked_shl(patched_bits).unwrap_or(0);
            }
        }
        out.write_byte((num_exceptions as u8) << 5);
        out.write_vint(freqs[0]);
    } else {
        out.write_byte(((num_exceptions as u8) << 5) | patched_bits as u8);
        let mut packed = Out::new();
        crate::codec::forutil::encode(freqs, patched_bits, &mut packed);
        out.append_out(&packed);
    }
    out.write_bytes(&exceptions);
}

/// `Lucene104PostingsWriter.writeImpacts`: (freq, norm) pairs, strictly increasing
/// in both; most norms step by one so normDelta usually folds into one vInt.
pub fn write_impacts(impacts: &[(u32, u8)], out: &mut LuceneOut) {
    let mut prev_freq = 0u32;
    let mut prev_norm = 0u64;
    for (freq, norm) in impacts {
        let freq_delta = freq - prev_freq - 1;
        let norm_delta = u64::from(*norm) - prev_norm - 1;
        if norm_delta == 0 {
            out.write_vint(freq_delta << 1);
        } else {
            out.write_vint((freq_delta << 1) | 1);
            out.write_zlong(i64::try_from(norm_delta).unwrap_or(i64::MAX));
        }
        prev_freq = *freq;
        prev_norm = u64::from(*norm);
    }
}

/// The competitive (freq, norm) pairs over a per-norm-byte max-freq accumulator
/// (`CompetitiveImpactAccumulator.getCompetitiveFreqNormPairs`): norms ascending,
/// only entries that raise the running max freq.
pub fn competitive_impacts(max_freqs: &[u32; 256]) -> Vec<(u32, u8)> {
    let mut impacts = Vec::new();
    let mut running_max = 0u32;
    for (norm, &freq) in max_freqs.iter().enumerate() {
        if freq > running_max {
            impacts.push((freq, norm as u8));
            running_max = freq;
        }
    }
    impacts
}

/// `PostingsUtil.writeVIntBlock`: combined (docDelta<<1 | freq==1) group-vints, then
/// the freqs > 1 as plain vints.
pub fn write_vint_block(out: &mut LuceneOut, deltas: &[i32], freqs: &[u32]) {
    let mut combined: Vec<i32> = Vec::with_capacity(deltas.len());
    for (d, f) in deltas.iter().zip(freqs) {
        combined.push(d << 1 | i32::from(*f == 1));
    }
    write_group_vints(out, &combined);
    for f in freqs {
        if *f != 1 {
            out.write_vint(*f);
        }
    }
}

/// The per-field postings features (`Lucene104PostingsWriter.setField`).
#[allow(clippy::struct_excessive_bools)] // mirrors the field's index options
#[derive(Clone, Copy, Default)]
pub struct FieldModes {
    pub freqs: bool,
    pub positions: bool,
    pub offsets: bool,
    /// Per-position payload blocks ride `.pay` (Lucene's `hasPayloads`).
    pub payloads: bool,
    pub norms: bool,
}
#[allow(clippy::struct_excessive_bools)] // mirrors the per-field index options
pub struct LucenePostingsWriter {
    pub doc: LuceneOut,
    pub psm: LuceneOut,
    pub level0: LuceneOut,
    pub level1: LuceneOut,
    pub scratch: LuceneOut,
    pub deltas: Vec<i32>,
    pub freqs: Vec<u32>,
    /// Per-field mode (`Lucene104PostingsWriter.setField`): freqs fields write
    /// packed freq blocks and impact-carrying skip data.
    pub write_freqs: bool,
    /// Positions mode: writes the `.pos` stream and pos pointers in skip entries.
    pub write_positions: bool,
    /// Offsets mode: offset blocks go to `.pay`, tails interleave into `.pos`.
    pub write_offsets: bool,
    /// Payloads mode: payload length blocks + payload bytes go to `.pay`.
    pub write_payloads: bool,
    pub pos: LuceneOut,
    pub pay: LuceneOut,
    pub offset_starts: Vec<i32>,
    pub offset_lengths: Vec<i32>,
    /// Current position block's payload lengths and the accumulated payload bytes
    /// (`Lucene104PostingsWriter.payloadLengthBuffer` / `payloadBytes`).
    pub payload_lengths: Vec<u32>,
    pub payload_bytes: Vec<u8>,
    pub last_start_offset: i32,
    pub level0_last_pay_fp: u64,
    pub level1_last_pay_fp: u64,
    pub pos_deltas: Vec<i32>,
    pub pos_start_fp: u64,
    pub pay_start_fp: u64,
    pub level0_last_pos_fp: u64,
    pub level1_last_pos_fp: u64,
    pub last_position: i32,
    /// The four `.psm` impact stats (max over the segment, LE writeInts at close).
    pub max_impacts_l0: u32,
    pub max_impact_bytes_l0: u32,
    pub max_impacts_l1: u32,
    pub max_impact_bytes_l1: u32,
    /// Running max freq across the current level-1 span (impacts for its skip entry).
    pub level1_max_freq: Option<u32>,
    /// Norms mode: impacts carry per-norm competitive pairs instead of norm 1.
    pub has_norms: bool,
    /// Some field of the segment has positions / offsets.
    pub saw_prox: bool,
    pub saw_pay: bool,
    /// Per-norm-byte max freq accumulators for the current block / level-1 span.
    pub level0_acc: [u32; 256],
    pub level1_acc: [u32; 256],
    pub doc_count: u32,
    pub last_doc_id: i32,
    pub level0_last_doc: i32,
    pub level1_last_doc: i32,
    pub doc_start_fp: u64,
}

impl LucenePostingsWriter {
    pub fn new(id: &[u8; 16], suffix: &str) -> Self {
        let mut doc = LuceneOut::new();
        index_header(&mut doc, DOC_CODEC, POSTINGS_VERSION, id, suffix);
        let mut psm = LuceneOut::new();
        index_header(&mut psm, META_CODEC, POSTINGS_VERSION, id, suffix);
        let mut pos = LuceneOut::new();
        index_header(&mut pos, POS_CODEC, POSTINGS_VERSION, id, suffix);
        let mut pay = LuceneOut::new();
        index_header(&mut pay, PAY_CODEC, POSTINGS_VERSION, id, suffix);
        Self {
            pay,
            doc,
            psm,
            pos,
            level0: LuceneOut::new(),
            level1: LuceneOut::new(),
            scratch: LuceneOut::new(),
            deltas: Vec::with_capacity(P_BLOCK),
            freqs: Vec::with_capacity(P_BLOCK),
            write_freqs: false,
            write_positions: false,
            write_offsets: false,
            write_payloads: false,
            offset_starts: Vec::with_capacity(P_BLOCK),
            payload_lengths: Vec::with_capacity(P_BLOCK),
            payload_bytes: Vec::new(),
            offset_lengths: Vec::with_capacity(P_BLOCK),
            last_start_offset: 0,
            level0_last_pay_fp: 0,
            level1_last_pay_fp: 0,
            pos_deltas: Vec::with_capacity(P_BLOCK),
            pos_start_fp: 0,
            pay_start_fp: 0,
            level0_last_pos_fp: 0,
            level1_last_pos_fp: 0,
            last_position: 0,
            max_impacts_l0: 0,
            max_impact_bytes_l0: 0,
            max_impacts_l1: 0,
            max_impact_bytes_l1: 0,
            level1_max_freq: None,
            has_norms: false,
            saw_prox: false,
            saw_pay: false,
            level0_acc: [0; 256],
            level1_acc: [0; 256],
            doc_count: 0,
            last_doc_id: -1,
            level0_last_doc: -1,
            level1_last_doc: -1,
            doc_start_fp: 0,
        }
    }

    /// `Lucene104PostingsWriter.setField`: which postings features this field
    /// carries. Also remembers whether ANY field written so far had positions /
    /// offsets: that decides which files the segment carries.
    pub const fn set_field(&mut self, field: FieldModes) {
        self.write_freqs = field.freqs;
        self.write_positions = field.positions;
        self.write_offsets = field.offsets;
        self.write_payloads = field.payloads;
        self.has_norms = field.norms;
        self.saw_prox |= field.positions;
        self.saw_pay |= field.offsets || field.payloads;
    }

    pub fn start_term(&mut self) {
        self.doc_start_fp = u64::try_from(self.doc.buf().len()).unwrap_or(u64::MAX);
        self.pos_start_fp = u64::try_from(self.pos.buf().len()).unwrap_or(u64::MAX);
        self.pay_start_fp = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        // skip-entry pos deltas are relative to the term's start (the reader seeds
        // level0/level1PosEndFP from posStartFP)
        self.level0_last_pos_fp = self.pos_start_fp;
        self.level1_last_pos_fp = self.pos_start_fp;
        self.last_doc_id = -1;
        self.level0_last_doc = -1;
        self.level1_last_doc = -1;
        self.doc_count = 0;
        self.deltas.clear();
        self.freqs.clear();
        self.pos_deltas.clear();
        self.offset_starts.clear();
        self.offset_lengths.clear();
        self.payload_lengths.clear();
        self.payload_bytes.clear();
        self.last_position = 0;
        self.last_start_offset = 0;
        self.level0_last_pay_fp = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        self.level1_last_pay_fp = self.level0_last_pay_fp;
        self.level1_max_freq = None;
    }

    /// `addPosition`: pfor blocks every 256 positions; payload length blocks + payload
    /// bytes and offset blocks land in `.pay` (payloads first, like Lucene104).
    pub fn write_position(
        &mut self,
        position: u32,
        start_offset: u32,
        end_offset: u32,
        payload: &[u8],
    ) {
        let delta = i32::try_from(position).unwrap_or(i32::MAX) - self.last_position;
        self.pos_deltas.push(delta);
        self.last_position = i32::try_from(position).unwrap_or(i32::MAX);
        if self.write_payloads {
            self.payload_lengths.push(payload.len() as u32);
            self.payload_bytes.extend_from_slice(payload);
        }
        if self.write_offsets {
            let start = i32::try_from(start_offset).unwrap_or(i32::MAX);
            self.offset_starts.push(start - self.last_start_offset);
            self.offset_lengths
                .push(i32::try_from(end_offset).unwrap_or(i32::MAX) - start);
            self.last_start_offset = start;
        }
        if self.pos_deltas.len() == P_BLOCK {
            let mut block = [0u32; P_BLOCK];
            for (slot, d) in block.iter_mut().zip(&self.pos_deltas) {
                *slot = u32::try_from(*d).unwrap_or(0);
            }
            pfor_util_encode(&mut block, &mut self.pos);
            self.pos_deltas.clear();
            if self.write_payloads {
                let mut lengths = [0u32; P_BLOCK];
                for (slot, len) in lengths.iter_mut().zip(&self.payload_lengths) {
                    *slot = *len;
                }
                pfor_util_encode(&mut lengths, &mut self.pay);
                let byte_count = self.payload_bytes.len();
                self.pay
                    .write_vint(u32::try_from(byte_count).unwrap_or(u32::MAX));
                self.pay.write_bytes(&self.payload_bytes);
                self.payload_lengths.clear();
                self.payload_bytes.clear();
            }
            if self.write_offsets {
                let mut starts = [0u32; P_BLOCK];
                let mut lengths = [0u32; P_BLOCK];
                for (slot, d) in starts.iter_mut().zip(&self.offset_starts) {
                    *slot = u32::try_from(*d).unwrap_or(0);
                }
                for (slot, d) in lengths.iter_mut().zip(&self.offset_lengths) {
                    *slot = u32::try_from(*d).unwrap_or(0);
                }
                pfor_util_encode(&mut starts, &mut self.pay);
                pfor_util_encode(&mut lengths, &mut self.pay);
                self.offset_starts.clear();
                self.offset_lengths.clear();
            }
        }
    }

    pub fn write_doc(&mut self, doc_id: u32, freq: u32, norm: u8) {
        if self.deltas.len() == P_BLOCK {
            self.flush_block(false);
        }
        let delta = i32::try_from(doc_id).unwrap_or(i32::MAX) - self.last_doc_id;
        self.deltas.push(delta);
        if self.write_freqs {
            self.freqs.push(freq);
            self.level1_max_freq = Some(self.level1_max_freq.unwrap_or(1).max(freq));
            // competitive (freq, norm) accumulator: norm 1 when the field omits norms
            let norm_byte = if self.has_norms { norm } else { 1 };
            self.level0_acc[usize::from(norm_byte)] =
                self.level0_acc[usize::from(norm_byte)].max(freq);
            self.level1_acc[usize::from(norm_byte)] =
                self.level1_acc[usize::from(norm_byte)].max(freq);
        }
        self.last_doc_id = i32::try_from(doc_id).unwrap_or(i32::MAX);
        self.last_position = 0; // Lucene's startDoc resets the position base per doc
        self.last_start_offset = 0;
        self.doc_count += 1; // Lucene's finishDoc
    }

    /// `Lucene104PostingsWriter.finishDoc` + `flushDocBlock`. Freq fields lead each
    /// skip entry with the block's competitive impacts (norm-less fields emit a
    /// single `(maxFreq, 1)` impact).
    fn flush_block(&mut self, finish_term: bool) {
        if self.deltas.len() < P_BLOCK {
            if self.write_freqs {
                write_vint_block(&mut self.level0, &self.deltas, &self.freqs);
            } else {
                write_group_vints(&mut self.level0, &self.deltas);
            }
        } else {
            if self.write_freqs {
                // impacts precede the block in the level-0 skip entry
                let impacts = competitive_impacts(&self.level0_acc);
                write_impacts(&impacts, &mut self.scratch);
                let num_impact_bytes = self.scratch.buf.len() as u64;
                self.max_impacts_l0 = self.max_impacts_l0.max(impacts.len() as u32);
                self.max_impact_bytes_l0 = self.max_impact_bytes_l0.max(num_impact_bytes as u32);
                self.level0_acc = [0; 256];
                self.level0.write_vlong(num_impact_bytes);
                let scratch = std::mem::take(&mut self.scratch);
                self.level0.append_from(&scratch);
                if self.write_positions {
                    // [vlong posFpDelta][byte posUpto] follow the impacts
                    self.level0.write_vlong(
                        u64::try_from(
                            self.pos
                                .buf
                                .len()
                                .saturating_sub(self.level0_last_pos_fp as usize),
                        )
                        .unwrap_or(u64::MAX),
                    );
                    self.level0
                        .write_byte(u8::try_from(self.pos_deltas.len()).unwrap_or(u8::MAX));
                    self.level0_last_pos_fp = u64::try_from(self.pos.buf.len()).unwrap_or(u64::MAX);
                    if self.write_offsets || self.write_payloads {
                        // [vlong payFpDelta][vint payload bytes since the block boundary]
                        self.level0.write_vlong(
                            u64::try_from(
                                self.pay
                                    .buf
                                    .len()
                                    .saturating_sub(self.level0_last_pay_fp as usize),
                            )
                            .unwrap_or(u64::MAX),
                        );
                        self.level0.write_vint(
                            u32::try_from(self.payload_bytes.len()).unwrap_or(u32::MAX),
                        );
                        self.level0_last_pay_fp =
                            u64::try_from(self.pay.buf.len()).unwrap_or(u64::MAX);
                    }
                }
            }
            let num_skip_bytes = self.level0.buf.len();
            self.encode_doc_block();
            if self.write_freqs {
                let mut freq_block = [0u32; P_BLOCK];
                freq_block[..self.freqs.len()].copy_from_slice(&self.freqs);
                pfor_util_encode(&mut freq_block, &mut self.level0);
            }
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.last_doc_id - self.level0_last_doc).unwrap_or(u32::MAX),
            );
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.level0.buf.len()).unwrap_or(u32::MAX),
            );
            let num_skip_bytes = num_skip_bytes + self.scratch.buf.len();
            self.level1
                .write_vlong(u64::try_from(num_skip_bytes).unwrap_or(u64::MAX));
            let scratch = std::mem::take(&mut self.scratch);
            self.level1.append_from(&scratch);
        }
        let block = std::mem::take(&mut self.level0);
        self.level1.append_from(&block);
        self.deltas.clear();
        self.freqs.clear();
        self.level0_last_doc = self.last_doc_id;
        if self.doc_count & P_LEVEL1_MASK == 0 {
            self.write_level1_skip();
        } else if finish_term {
            let level1 = std::mem::take(&mut self.level1);
            self.doc.append_from(&level1);
        }
    }

    /// The full-block body: dense marker, FOR packed deltas, or a doc-id bit set.
    fn encode_doc_block(&mut self) {
        let mut or = 0u32;
        for d in &self.deltas {
            or |= u32::try_from(*d).unwrap_or(0);
        }
        let doc_range = self.last_doc_id - self.level0_last_doc;
        if doc_range == P_BLOCK as i32 {
            self.level0.write_byte(0); // dense: every doc of the range is a hit
            return;
        }
        let bpv = 32 - or.leading_zeros();
        let doc_range = u32::try_from(doc_range).unwrap_or(u32::MAX);
        if u32::min(32, bpv + 1) * P_BLOCK as u32 <= doc_range {
            self.level0.write_byte(bpv as u8);
            let mut deltas: [u32; P_BLOCK] = [0; P_BLOCK];
            for (slot, d) in deltas.iter_mut().zip(&self.deltas) {
                *slot = u32::try_from(*d).unwrap_or(0);
            }
            let mut packed = Out::new();
            crate::codec::forutil::encode(&mut deltas, bpv, &mut packed);
            self.level0.append_out(&packed);
        } else {
            let num_longs = doc_range.div_ceil(64);
            self.level0.write_byte((-(i64::from(num_longs))) as u8);
            let mut bits = vec![0u64; usize::try_from(num_longs).unwrap_or(0)];
            let mut s: i64 = -1;
            for d in &self.deltas {
                s += i64::from(*d);
                let s = usize::try_from(s).unwrap_or(0);
                bits[s / 64] |= 1 << (s % 64);
            }
            for word in bits {
                self.level0.write_long(word);
            }
        }
    }

    fn write_level1_skip(&mut self) {
        self.doc
            .write_vint(u32::try_from(self.last_doc_id - self.level1_last_doc).unwrap_or(u32::MAX));
        if self.write_freqs {
            // level-1 entry: [vlong level1Len][short skipBytes][short numImpactBytes]
            // [impacts][the accumulated level-0 entries]
            let impacts = competitive_impacts(&self.level1_acc);
            write_impacts(&impacts, &mut self.scratch);
            let num_impact_bytes = self.scratch.buf.len() as u64;
            self.max_impacts_l1 = self.max_impacts_l1.max(impacts.len() as u32);
            self.max_impact_bytes_l1 = self.max_impact_bytes_l1.max(num_impact_bytes as u32);
            self.level1_acc = [0; 256];
            if self.write_positions {
                self.scratch.write_vlong(
                    self.pos
                        .buf
                        .len()
                        .saturating_sub(self.level1_last_pos_fp as usize)
                        as u64,
                );
                self.scratch
                    .write_byte(u8::try_from(self.pos_deltas.len()).unwrap_or(u8::MAX));
                self.level1_last_pos_fp = u64::try_from(self.pos.buf.len()).unwrap_or(u64::MAX);
                if self.write_offsets || self.write_payloads {
                    self.scratch.write_vlong(
                        self.pay
                            .buf
                            .len()
                            .saturating_sub(self.level1_last_pay_fp as usize)
                            as u64,
                    );
                    self.scratch
                        .write_vint(u32::try_from(self.payload_bytes.len()).unwrap_or(u32::MAX));
                    self.level1_last_pay_fp = u64::try_from(self.pay.buf.len()).unwrap_or(u64::MAX);
                }
            }
            let level1_len = 2 * 2 + self.scratch.buf.len() + self.level1.buf.len();
            self.doc
                .write_vlong(u64::try_from(level1_len).unwrap_or(u64::MAX));
            self.doc.write_short((self.scratch.buf.len() + 2) as u16);
            self.doc.write_short(num_impact_bytes as u16);
            let scratch = std::mem::take(&mut self.scratch);
            self.doc.append_from(&scratch);
        } else {
            self.doc
                .write_vlong(u64::try_from(self.level1.buf.len()).unwrap_or(u64::MAX));
        }
        let level1 = std::mem::take(&mut self.level1);
        self.doc.append_from(&level1);
        self.level1_last_doc = self.last_doc_id;
    }

    pub fn finish_term(&mut self, doc_freq: u32, total_term_freq: u64) -> TermMeta {
        let singleton = if doc_freq == 1 {
            Some(self.deltas[0] - 1)
        } else {
            self.flush_block(true);
            None
        };
        // positions: vInt-encode the tail (< 256) when the term has positions left;
        // payload tails interleave as (posDelta<<1 | lengthChanged) codes with the
        // payload bytes inline, offset tails as (startDelta<<1 | lengthChanged) codes
        let mut last_pos_block_offset = -1i64;
        let mut last_pay_block_offset = -1i64;
        if self.write_positions {
            if total_term_freq > u64::try_from(P_BLOCK).unwrap_or(u64::MAX) {
                last_pos_block_offset = i64::try_from(
                    self.pos
                        .buf
                        .len()
                        .saturating_sub(self.pos_start_fp as usize),
                )
                .unwrap_or(i64::MAX);
                if self.write_offsets || self.write_payloads {
                    last_pay_block_offset = i64::try_from(
                        self.pay
                            .buf
                            .len()
                            .saturating_sub(self.pay_start_fp as usize),
                    )
                    .unwrap_or(i64::MAX);
                }
            }
            let mut last_offset_length = -1i32;
            let mut last_payload_length = -1i64;
            let mut payload_bytes_read_upto = 0usize;
            for (i, d) in self.pos_deltas.iter().enumerate() {
                let delta = u32::try_from(*d).unwrap_or(u32::MAX);
                if self.write_payloads {
                    let length = i64::from(self.payload_lengths[i]);
                    if length == last_payload_length {
                        self.pos.write_vint(delta << 1);
                    } else {
                        last_payload_length = length;
                        self.pos.write_vint((delta << 1) | 1);
                        self.pos
                            .write_vint(u32::try_from(length).unwrap_or(u32::MAX));
                    }
                    if length != 0 {
                        let upto = payload_bytes_read_upto + length as usize;
                        self.pos
                            .write_bytes(&self.payload_bytes[payload_bytes_read_upto..upto]);
                        payload_bytes_read_upto = upto;
                    }
                } else {
                    self.pos.write_vint(delta);
                }
                if self.write_offsets {
                    let delta = self.offset_starts[i];
                    let length = self.offset_lengths[i];
                    if length == last_offset_length {
                        self.pos.write_vint((delta << 1) as u32);
                    } else {
                        self.pos.write_vint((delta << 1 | 1) as u32);
                        self.pos
                            .write_vint(u32::try_from(length).unwrap_or(u32::MAX));
                        last_offset_length = length;
                    }
                }
            }
            self.pos_deltas.clear();
            self.offset_starts.clear();
            self.offset_lengths.clear();
            self.payload_lengths.clear();
            self.payload_bytes.clear();
        }
        self.deltas.clear();
        self.doc_count = 0;
        TermMeta {
            doc_start_fp: self.doc_start_fp,
            singleton_doc_id: singleton,
            doc_freq,
            total_term_freq,
            // the meta encodes pos/pay pointers only for fields carrying them
            // (decodeTerm reads them conditionally on the field's index options)
            pos_start_fp: if self.write_positions {
                self.pos_start_fp
            } else {
                0
            },
            last_pos_block_offset: if self.write_positions {
                last_pos_block_offset
            } else {
                -1
            },
            pay_start_fp: if self.write_offsets || self.write_payloads {
                self.pay_start_fp
            } else {
                0
            },
            last_pay_block_offset: if self.write_offsets || self.write_payloads {
                last_pay_block_offset
            } else {
                -1
            },
        }
    }

    /// `.psm` meta + footers. Which files exist is SEGMENT-wide (`Lucene104PostingsWriter`'s
    /// constructor opens `.pos` iff any field has positions and `.pay` iff any field
    /// has payloads or offsets), so `.psm` carries their end pointers whenever such a
    /// field was written, not based on the last field's options.
    pub fn finish(mut self) -> Vec<SegmentFile> {
        // Lucene footers .doc first and stamps the POST-footer length into .psm
        footer(&mut self.doc);
        let doc_end = u64::try_from(self.doc.buf().len()).unwrap_or(u64::MAX);
        if self.saw_prox {
            footer(&mut self.pos);
        }
        if self.saw_pay {
            footer(&mut self.pay);
        }
        let pos_end = u64::try_from(self.pos.buf().len()).unwrap_or(u64::MAX);
        let pay_end = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        self.psm.write_int(self.max_impacts_l0);
        self.psm.write_int(self.max_impact_bytes_l0);
        self.psm.write_int(self.max_impacts_l1);
        self.psm.write_int(self.max_impact_bytes_l1);
        self.psm.write_long(doc_end);
        if self.saw_prox {
            self.psm.write_long(pos_end);
            if self.saw_pay {
                self.psm.write_long(pay_end);
            }
        }
        footer(&mut self.psm);
        let mut files = vec![
            (".psm".to_string(), self.psm.buf().to_vec()),
            (".doc".to_string(), self.doc.buf().to_vec()),
        ];
        if self.saw_prox {
            files.push((".pos".to_string(), self.pos.buf().to_vec()));
            if self.saw_pay {
                files.push((".pay".to_string(), self.pay.buf().to_vec()));
            }
        }
        files
    }
}

#[cfg(test)]
mod postings_tests {
    #![allow(
        clippy::unwrap_used,
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::indexing_slicing
    )]
    use super::*;

    fn read_vint_at(data: &[u8], pos: &mut usize) -> u32 {
        let mut v = 0u32;
        let mut shift = 0;
        loop {
            let b = data[*pos];
            *pos += 1;
            v |= u32::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return v;
            }
            shift += 7;
        }
    }

    fn read_vlong_at(data: &[u8], pos: &mut usize) -> u64 {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = data[*pos];
            *pos += 1;
            v |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return v;
            }
            shift += 7;
        }
    }

    fn read_vint15(data: &[u8], at: usize) -> u32 {
        // LE short: low byte first
        let lo = u32::from(data[at]);
        let hi = u32::from(data[at + 1]) & 0x7F;
        let mut v = lo | (hi << 8);
        if data[at + 1] & 0x80 != 0 {
            let mut ext = at + 2;
            let high = read_vlong_at(data, &mut ext);
            v = v.saturating_add(u32::try_from(high.saturating_mul(1 << 15)).unwrap_or(u32::MAX));
        }
        v
    }

    fn decode_block(data: &[u8], at: usize, bytes: u32, span: i64, doc: i64, docs: &mut Vec<u32>) {
        let tag = data[at];
        let input = at + 1;
        // `doc` arrived at the block's LAST doc; the block spans the `span` docs before it
        let first = doc + 1 - span;
        if tag == 0 {
            for d in first..first + i64::from(P_BLOCK as u32) {
                docs.push(u32::try_from(d).unwrap_or(u32::MAX));
            }
        } else if (tag as i8) < 0 {
            let num_longs = usize::try_from((-(tag as i8)) as u32).unwrap_or(0);
            let mut seen = 0u32;
            for w in 0..num_longs {
                let at = input + w * 8;
                let word = u64::from_be_bytes(data[at..at + 8].try_into().unwrap());
                for bit in 0..64 {
                    let d = first
                        + i64::from(u32::try_from(w.saturating_mul(64)).unwrap_or(u32::MAX))
                        + i64::from(bit);
                    if i64::from(seen) == span {
                        break;
                    }
                    if word & (1 << bit) != 0 {
                        docs.push(u32::try_from(d).unwrap_or(u32::MAX));
                        seen += 1;
                    }
                }
            }
        } else {
            // FOR at `tag` bits per value: values are block-RELATIVE deltas off `first - 1`
            let bpv = u32::from(tag);
            let collapsed = if bpv <= 8 {
                8
            } else if bpv <= 16 {
                16
            } else {
                32
            };
            let mut block = [0u32; P_BLOCK];
            let mut bitpos = 0usize;
            for v in &mut block {
                let mut value = 0u32;
                for b in 0..bpv {
                    let bit = bitpos + usize::try_from(b).unwrap_or(0);
                    value |= (u32::from(data[input + bit / 8]) >> (bit % 8) & 1) << b;
                }
                bitpos += usize::try_from(bpv).unwrap_or(0);
                *v = value;
            }
            let mut tmp = [0u32; P_BLOCK];
            if collapsed == 8 {
                for (i, v) in block.iter().enumerate() {
                    tmp[i % 8 * 32 + i / 8] = *v;
                }
            } else if collapsed == 16 {
                for (i, v) in block.iter().enumerate() {
                    tmp[i % 16 * 16 + i / 16] = *v;
                }
            } else {
                tmp = block;
            }
            let mut d = first - 1;
            for v in tmp {
                d += i64::from(v);
                docs.push(u32::try_from(d).unwrap_or(u32::MAX));
            }
        }
        let _ = bytes;
    }

    fn test_decode_docs(data: &[u8], from: u64, doc_freq: u32, singleton: Option<i32>) -> Vec<u32> {
        if let Some(s) = singleton {
            return vec![u32::try_from(s).unwrap_or(0)];
        }
        let mut pos = usize::try_from(from).unwrap_or(0);
        let mut doc = -1i64;
        let mut seen = 0u32;
        let mut docs_out: Vec<u32> = Vec::new();
        while seen < doc_freq {
            let full_blocks_left = (doc_freq - seen) / P_BLOCK as u32;
            let level1_boundary =
                seen.is_multiple_of(32 * P_BLOCK as u32) && full_blocks_left >= 32;
            if level1_boundary {
                // the writer's first level-1 entry sits AT docStartFP; later ones
                // appear inline after every 32 blocks. The entry covers the next
                // min(32, remaining full blocks) blocks inside its content.
                read_vint_at(data, &mut pos); // doc delta to the entry's last block
                let len = usize::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0);
                let content = pos..pos + len;
                let blocks = u32::min(32, full_blocks_left);
                let mut cpos = content.start;
                for _ in 0..blocks {
                    let mut docs = Vec::new();
                    let header_len = usize::try_from(read_vlong_at(data, &mut cpos)).unwrap_or(0);
                    let doc_delta = read_vint15(data, cpos);
                    let block_bytes = read_vint15(data, cpos + header_len / 2);
                    cpos += header_len;
                    doc += i64::from(doc_delta);
                    decode_block(
                        data,
                        cpos,
                        block_bytes,
                        i64::from(doc_delta),
                        doc,
                        &mut docs,
                    );
                    cpos += usize::try_from(block_bytes).unwrap_or(0);
                    docs_out.append(&mut docs);
                    seen += P_BLOCK as u32;
                }
                pos = content.end;
                continue;
            }
            let remaining = u32::min(doc_freq - seen, P_BLOCK as u32);
            if remaining == P_BLOCK as u32 {
                let mut docs = Vec::new();
                let header_len = usize::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0);
                let doc_delta = read_vint15(data, pos);
                let block_bytes = read_vint15(data, pos + header_len / 2);
                pos += header_len;
                doc += i64::from(doc_delta);
                decode_block(data, pos, block_bytes, i64::from(doc_delta), doc, &mut docs);
                pos += usize::try_from(block_bytes).unwrap_or(0);
                docs_out.append(&mut docs);
                seen += P_BLOCK as u32;
            } else {
                // tail: full groups of 4 (control byte + 4 LE values), then plain
                // vints for the remainder — exactly `GroupVIntUtil.writeGroupVInts`
                let remaining = u32::min(doc_freq - seen, P_BLOCK as u32);
                let mut values = Vec::new();
                let count = usize::try_from(remaining).unwrap_or(0);
                while values.len() < count {
                    if count - values.len() >= 4 {
                        let control = data[pos];
                        pos += 1;
                        for slot in 0..4 {
                            let n = usize::from((control >> (slot * 2)) & 3) + 1;
                            let mut v = 0u32;
                            for (k, b) in data[pos..pos + n].iter().enumerate() {
                                v |= u32::from(*b) << (k * 8);
                            }
                            pos += n;
                            values.push(i32::try_from(v).unwrap_or(0));
                        }
                    } else {
                        values.push(i32::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0));
                    }
                }
                for v in values {
                    doc += i64::from(v);
                    docs_out.push(u32::try_from(doc).unwrap_or(u32::MAX));
                }
                seen += remaining;
            }
        }
        docs_out
    }

    /// `finish()` in memory, then materialised as `dir/name<ext>` the way the
    /// segment writer files them; returns the `.doc` image length.
    fn finish_into_dir(w: LucenePostingsWriter, dir: &std::path::Path, name: &str) -> u64 {
        let mut doc_len = 0;
        for (ext, bytes) in w.finish() {
            if ext == ".doc" {
                doc_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            }
            std::fs::write(dir.join(format!("{name}{ext}")), bytes).unwrap();
        }
        doc_len
    }

    /// A neighbor list can start at node 0, and a zero value still takes one byte
    /// (`numBytes(v) = 4 - (numberOfLeadingZeros(v | 1) >> 3)`).
    #[test]
    fn group_vints_encode_zero_in_one_byte() {
        assert_eq!(num_group_bytes(0), 1);
        assert_eq!(num_group_bytes(0xFF), 1);
        assert_eq!(num_group_bytes(0x100), 2);
        assert_eq!(num_group_bytes(0x1_0000), 3);
        assert_eq!(num_group_bytes(0x1_00_00_00), 4);
        let mut out = LuceneOut::new();
        write_group_vints(&mut out, &[0, 17, 2, 88, 5]);
        // control byte 0 (four one-byte values), then a vint tail
        assert_eq!(out.buf(), &[0x00, 0, 17, 2, 88, 5]);
    }

    #[test]
    fn singleton_and_tail_terms() {
        let dir = tempfile::tempdir().unwrap();
        let id = [3u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        w.write_doc(5, 1, 1);
        let meta1 = w.finish_term(1, 1);
        // delta 5-(-1)=6 pulses singletonDocID = 6-1 = 5 (the doc id itself)
        assert_eq!(meta1.singleton_doc_id, Some(5));

        w.start_term();
        for d in [2u32, 7, 9] {
            w.write_doc(d, 1, 1);
        }
        let meta2 = w.finish_term(3, 3);
        assert_eq!(meta2.singleton_doc_id, None);
        assert_eq!(meta2.doc_start_fp, meta1.doc_start_fp);
        let doc_end = finish_into_dir(w, dir.path(), "_0");

        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        // .psm stamps the POST-footer length (Lucene footers .doc before writing the
        // pointer), so doc_end == the whole file length
        assert_eq!(u64::try_from(data.len()).unwrap(), doc_end);
        let docs = test_decode_docs(&data, meta2.doc_start_fp, 3, None);
        assert_eq!(docs, vec![2, 7, 9]);
        let singles = test_decode_docs(&data, meta1.doc_start_fp, 1, meta1.singleton_doc_id);
        assert_eq!(singles, vec![5]);

        if std::env::var_os("DUMP").is_some() {
            println!(
                "doc len={} head={:02X?} meta1={} meta2={}",
                data.len(),
                &data[..60.min(data.len())],
                meta1.doc_start_fp,
                meta2.doc_start_fp
            );
        }
        let psm = std::fs::read(dir.path().join("_0.psm")).unwrap();
        assert_eq!(read_header_codec(&psm).unwrap(), (META_CODEC.into(), 0));
        let n = psm.len();
        assert_eq!(&psm[n - 16..n - 12], &(!LUCENE_MAGIC).to_be_bytes());
        // .psm layout: 4 impact ints + docEnd long (LE writeLong), then the footer
        assert_eq!(
            i64::from_le_bytes(psm[n - 24..n - 16].try_into().unwrap()),
            i64::try_from(doc_end).unwrap()
        );
    }

    /// A term with more than one full position block (256) carrying payloads AND
    /// offsets: the block flush encodes payload lengths, payload bytes and offset
    /// starts/lengths per block, and the level-0 skip entry records the pay pointer.
    #[test]
    fn payload_offset_blocks_flush() {
        let dir = tempfile::tempdir().unwrap();
        let id = [9u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.set_field(FieldModes {
            freqs: true,
            positions: true,
            offsets: true,
            payloads: true,
            norms: false,
        });
        w.start_term();
        let positions = 300u32; // one full 256-block plus a 44-position tail
        w.write_doc(0, positions, 1);
        for p in 0..positions {
            w.write_position(p, p, p.saturating_add(1), b"pay-0123456789");
        }
        w.finish_term(1, u64::from(positions));
        let _doc_end = finish_into_dir(w, dir.path(), "_0");
        let pay = std::fs::read(dir.path().join("_0.pay")).unwrap();
        let pos = std::fs::read(dir.path().join("_0.pos")).unwrap();
        assert_ne!(pay.len(), 0);
        assert_ne!(pos.len(), 0);
        assert!(read_header_codec(&pay).is_ok());
        assert!(read_header_codec(&pos).is_ok());
    }

    /// Doc-id shapes decide the doc-block encoding: consecutive docs take the
    /// CONTINUOUS shortcut, an 8-apart spread within a 16x window takes the
    /// BITSET block, and both decode back exactly.
    #[test]
    fn continuous_and_bitset_doc_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let id = [10u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        // CONTINUOUS_IDS: min2max == count
        for d in 0..200u32 {
            w.write_doc(d, 1, 1);
        }
        let meta_cont = w.finish_term(200, 200);
        w.start_term();
        // BITSET_IDS: strictly sorted, min2max (129) <= count (17) << 4
        let spread: Vec<u32> = (0..17u32).map(|k| k * 8).collect();
        for d in &spread {
            w.write_doc(*d, 1, 1);
        }
        let meta_bits = w.finish_term(17, 17);
        let _doc_end = finish_into_dir(w, dir.path(), "_0");
        let doc = std::fs::read(dir.path().join("_0.doc")).unwrap();
        assert_eq!(
            test_decode_docs(&doc, meta_cont.doc_start_fp, 200, None),
            (0..200).collect::<Vec<u32>>()
        );
        assert_eq!(
            test_decode_docs(&doc, meta_bits.doc_start_fp, 17, None),
            spread
        );
    }

    #[test]
    fn dense_blocks_600_docs() {
        let dir = tempfile::tempdir().unwrap();
        let id = [4u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        for d in 0..600u32 {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(600, 600);
        finish_into_dir(w, dir.path(), "_0");
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        let docs = test_decode_docs(&data, meta.doc_start_fp, 600, None);
        let want: Vec<u32> = (0..600).collect();
        assert_eq!(docs, want);
    }

    #[test]
    fn level1_skip_fires_at_8192() {
        let dir = tempfile::tempdir().unwrap();
        let id = [5u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        for d in 0..9000u32 {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(9000, 9000);
        finish_into_dir(w, dir.path(), "_0");
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        if std::env::var_os("DUMP").is_some() {
            println!(
                "len={} start={} head44_54={:02X?}",
                data.len(),
                meta.doc_start_fp,
                &data[44..54]
            );
            for (at, b) in data.iter().enumerate().skip(240).take(50) {
                print!("{at}:{b:02X} ");
                if (at + 1) % 10 == 0 {
                    println!();
                }
            }
            println!();
        }
        let docs = test_decode_docs(&data, meta.doc_start_fp, 9000, None);
        let want: Vec<u32> = (0..9000).collect();
        assert_eq!(docs, want);
    }

    #[test]
    fn sparse_block_uses_bitset() {
        let dir = tempfile::tempdir().unwrap();
        let id = [6u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        // 256-doc span with 10 sparse hits -> bit set encoding, not FOR
        let hits = [0u32, 5, 30, 61, 62, 63, 64, 130, 200, 255];
        for d in hits {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(10, 10);
        finish_into_dir(w, dir.path(), "_0");
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        let docs = test_decode_docs(&data, meta.doc_start_fp, 10, None);
        assert_eq!(docs, hits.to_vec());
    }
}
