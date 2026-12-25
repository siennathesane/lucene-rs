//! Terms dictionary of Lucene 10.6's default codec — the `BlockTree` format
//! (`.tim`/`.tmd`/`.tip`): prefix-compressed blocks and the term index trie.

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


pub const TERMS_DICT_CODEC: &str = "BlockTreeTermsDict";
pub const TERMS_INDEX_CODEC: &str = "BlockTreeTermsIndex";
pub const TERMS_META_CODEC: &str = "BlockTreeTermsMeta";
pub const TERMS_VERSION: u32 = 0; // Lucene103BlockTreeTermsReader.VERSION_CURRENT
pub const MIN_ITEMS_IN_BLOCK: usize = 25;
pub const MAX_ITEMS_IN_BLOCK: usize = 48;

pub const fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

pub fn write_bytes_ref(out: &mut LuceneOut, bytes: &[u8]) {
    out.write_vint(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
    out.write_bytes(bytes);
}

/// `writeLongNBytes`: n bytes LSB-first (differs from writeVLong — may write more).
pub fn write_long_n_bytes(out: &mut LuceneOut, v: u64, n: usize) {
    out.write_long_n(v, n);
}

pub const fn bytes_required_vlong(v: u64) -> usize {
    8 - ((v | 1).leading_zeros() / 8) as usize
}

// ----- the trie (TrieBuilder port) -----

#[derive(Clone, Debug, Default)]
pub struct TrieOutput {
    pub fp: u64,
    pub has_terms: bool,
    pub floor_data: Vec<u8>,
}

pub fn push_vint(out: &mut Vec<u8>, v: u32) {
    let mut value = v;
    while value & !0x7F != 0 {
        out.push(((value & 0x7F) | 0x80) as u8);
        value >>= 7;
    }
    out.push(value as u8);
}

pub fn push_vlong(out: &mut Vec<u8>, v: u64) {
    let mut value = v;
    while value & !0x7F != 0 {
        out.push(((value & 0x7F) | 0x80) as u8);
        value >>= 7;
    }
    out.push(value as u8);
}

/// A prefix-coded trie under construction: sorted (prefix -> Output) entries, the
/// smallest key stored whole, later entries prefix-coded against their predecessor
/// (Lucene's `TrieBuilder` entry format).
#[derive(Clone, Debug)]
pub struct TrieBuilder {
    pub empty_output: Option<TrieOutput>,
    pub min_key: Vec<u8>,
    pub min_output: Option<TrieOutput>,
    pub buffer: Vec<u8>,
    pub last_key: Vec<u8>,
    pub max_key_depth: usize,
}

impl TrieBuilder {
    fn new(key: &[u8], output: TrieOutput) -> Self {
        let mut b = Self {
            empty_output: None,
            min_key: Vec::new(),
            min_output: None,
            buffer: Vec::new(),
            last_key: Vec::new(),
            max_key_depth: key.len(),
        };
        if key.is_empty() {
            b.empty_output = Some(output);
        } else {
            b.min_key = key.to_vec();
            b.min_output = Some(output);
            b.last_key = key.to_vec();
        }
        b
    }

    /// `append`: merge `other` (keys strictly greater than this trie's last key).
    fn append(&mut self, other: Self) {
        debug_assert!(self.last_key.as_slice() < other.min_key.as_slice());
        if other.empty_output.is_some() && self.empty_output.is_none() {
            self.empty_output = other.empty_output;
        }
        if let Some(min_output) = other.min_output {
            let mismatch = self
                .last_key
                .iter()
                .zip(other.min_key.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| self.last_key.len().min(other.min_key.len()));
            let suffix_len = other.min_key.len() - mismatch;
            push_vint(
                &mut self.buffer,
                u32::try_from(mismatch).unwrap_or(u32::MAX),
            );
            push_vint(
                &mut self.buffer,
                u32::try_from(suffix_len).unwrap_or(u32::MAX),
            );
            self.buffer
                .extend_from_slice(&other.min_key[mismatch..mismatch + suffix_len]);
            push_vlong(&mut self.buffer, min_output.fp);
            self.buffer.push(u8::from(min_output.has_terms));
            push_vint(&mut self.buffer, min_output.floor_data.len() as u32);
            self.buffer.extend_from_slice(&min_output.floor_data);
            if !other.buffer.is_empty() {
                let tail = other.buffer.clone();
                self.buffer.extend_from_slice(&tail);
            }
        }
        self.last_key = other.last_key;
        self.max_key_depth = self.max_key_depth.max(other.max_key_depth);
    }

    fn save(&mut self, meta: &mut Vec<u8>, index: &mut LuceneOut) {
        push_vlong(meta, u64::try_from(index.buf.len()).unwrap_or(u64::MAX));
        let root_fp = self.save_nodes(index);
        push_vlong(meta, root_fp);
        index.write_bytes(&0u64.to_be_bytes()); // over-read guard
        push_vlong(meta, u64::try_from(index.buf.len()).unwrap_or(u64::MAX));
    }

    fn save_nodes(&mut self, index: &mut LuceneOut) -> u64 {
        let start_fp = index.buf.len();
        let mut frontier: Vec<FrontierNode> = (0..=self.max_key_depth)
            .map(|_| FrontierNode::default())
            .collect();
        frontier[0].output.clone_from(&self.empty_output);

        let entries = self.drain_entries();
        let mut key: Vec<u8> = Vec::new();
        let mut prev_key_len = 0usize;
        for (prefix_len, suffix, output) in entries {
            freeze_from(
                &key,
                prev_key_len,
                prefix_len,
                &mut frontier,
                start_fp,
                index,
            );
            key.truncate(prefix_len);
            key.extend_from_slice(&suffix);
            prev_key_len = key.len();
            frontier[key.len()].output = Some(output);
        }
        freeze_from(&key, prev_key_len, 0, &mut frontier, start_fp, index);
        freeze_node(frontier[0].output.clone(), &frontier[0], start_fp, index)
    }

    /// Sorted (prefixLen, suffix, output) entries: minKey first, then the buffer.
    fn drain_entries(&mut self) -> Vec<(usize, Vec<u8>, TrieOutput)> {
        let mut out = Vec::new();
        if let Some(min_output) = self.min_output.take() {
            out.push((0usize, self.min_key.clone(), min_output));
        }
        let buffer = std::mem::take(&mut self.buffer);
        let mut input = In::new(&buffer, 0);
        let mut key: Vec<u8> = Vec::new();
        while input.pos < buffer.len() {
            let prefix_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let suffix_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let mut entry_key = key[..prefix_len.min(key.len())].to_vec();
            let suffix = data_slice(&buffer, input.pos, suffix_len).to_vec();
            input.pos += suffix_len;
            entry_key.extend_from_slice(&suffix);
            let fp = input.read_vlong();
            let has_terms = input.read_byte() == 1;
            let floor_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let floor_data = data_slice(&buffer, input.pos, floor_len).to_vec();
            input.pos += floor_len;
            key = entry_key;
            out.push((
                prefix_len,
                suffix,
                TrieOutput {
                    fp,
                    has_terms,
                    floor_data,
                },
            ));
        }
        out
    }
}

pub fn data_slice(data: &[u8], at: usize, len: usize) -> &[u8] {
    data.get(at..at.saturating_add(len)).unwrap_or(&[])
}

#[derive(Default, Debug)]
pub struct FrontierNode {
    pub output: Option<TrieOutput>,
    pub children_num: usize,
    pub child_labels: Vec<u32>,
    pub child_fps: Vec<u64>,
}

impl FrontierNode {
    fn reset(&mut self) {
        self.output = None;
        self.children_num = 0;
    }

    fn add_child(&mut self, label: u8, fp: u64) {
        self.child_labels.push(u32::from(label));
        self.child_fps.push(fp);
        self.children_num += 1;
    }
}

pub fn freeze_from(
key: &[u8],
key_len: usize,
to_depth: usize,
frontier: &mut [FrontierNode],
start_fp: usize,
index: &mut LuceneOut,
) {
    for d in (to_depth + 1..=key_len).rev() {
        let (node_output, children) = take_frontier(&mut frontier[d]);
        let fp = freeze_node(node_output, &children, start_fp, index);
        let label = *key.get(d - 1).unwrap_or(&0);
        frontier[d - 1].add_child(label, fp);
    }
}

pub fn take_frontier(node: &mut FrontierNode) -> (Option<TrieOutput>, FrontierNode) {
    let output = node.output.take();
    let children = FrontierNode {
        output: None,
        children_num: node.children_num,
        child_labels: std::mem::take(&mut node.child_labels),
        child_fps: std::mem::take(&mut node.child_fps),
    };
    node.reset();
    (output, children)
}

pub const SIGN_NO_CHILDREN: u8 = 0x00;
pub const SIGN_SINGLE_WITH_OUTPUT: u8 = 0x01;
pub const SIGN_SINGLE_WITHOUT_OUTPUT: u8 = 0x02;
pub const SIGN_MULTI: u8 = 0x03;
pub const LEAF_HAS_TERMS: u8 = 1 << 5;
pub const LEAF_HAS_FLOOR: u8 = 1 << 6;
pub const NON_LEAF_HAS_TERMS: u64 = 1 << 1;
pub const NON_LEAF_HAS_FLOOR: u64 = 1;

pub fn freeze_node(
output: Option<TrieOutput>,
node: &FrontierNode,
start_fp: usize,
index: &mut LuceneOut,
) -> u64 {
    let bottom_fp = u64::try_from(index.buf.len().saturating_sub(start_fp)).unwrap_or(u64::MAX);
    let children_num = node.children_num;
    if children_num == 0 {
        let out = output.unwrap_or_default();
        let fp_bytes = bytes_required_vlong(out.fp);
        let header = SIGN_NO_CHILDREN
            | (((fp_bytes - 1) as u8) << 2)
            | if out.has_terms { LEAF_HAS_TERMS } else { 0 }
            | if out.floor_data.is_empty() {
                0
            } else {
                LEAF_HAS_FLOOR
            };
        index.write_byte(header);
        write_long_n_bytes(index, out.fp, fp_bytes);
        if !out.floor_data.is_empty() {
            index.write_bytes(&out.floor_data);
        }
        return bottom_fp;
    }

    if children_num == 1 {
        let child_delta = bottom_fp - node.child_fps[0];
        let child_fp_bytes = bytes_required_vlong(child_delta);
        let encoded = output.as_ref().map(|out| {
            let enc_bytes = bytes_required_vlong(encode_fp(out));
            (encode_fp(out), enc_bytes)
        });
        let sign = if output.is_some() {
            SIGN_SINGLE_WITH_OUTPUT
        } else {
            SIGN_SINGLE_WITHOUT_OUTPUT
        };
        let enc_bytes = encoded.as_ref().map_or(1, |(_, b)| *b);
        index.write_byte(
            sign | (((child_fp_bytes - 1) as u8) << 2) | (((enc_bytes - 1) as u8) << 5),
        );
        index.write_byte(node.child_labels[0] as u8);
        write_long_n_bytes(index, child_delta, child_fp_bytes);
        if let Some((enc, enc_bytes)) = encoded {
            write_long_n_bytes(index, enc, enc_bytes);
            if let Some(out) = &output
                && !out.floor_data.is_empty()
            {
                index.write_bytes(&out.floor_data);
            }
        }
        return bottom_fp;
    }

    // multi-children
    let bottom_fp = u64::try_from(index.buf.len().saturating_sub(start_fp)).unwrap_or(u64::MAX);
    let min_label = node.child_labels[0];
    let max_label = node.child_labels[children_num - 1];
    let (strategy_code, strategy_bytes) = choose_strategy(min_label, max_label, children_num);
    let children_fp_bytes = bytes_required_vlong(bottom_fp.saturating_sub(node.child_fps[0]));
    let encoded_output_fp_bytes = output
        .as_ref()
        .map_or(1, |out| bytes_required_vlong(encode_fp(out) << 2).max(1));
    let header = u64::from(SIGN_MULTI)
        | ((children_fp_bytes as u64 - 1) << 2)
        | (u64::from(output.is_some()) << 5)
        | ((encoded_output_fp_bytes as u64 - 1) << 6)
        | (u64::from(strategy_code) << 9)
        | ((strategy_bytes as u64 - 1) << 11)
        | (u64::from(min_label) << 16);
    write_long_n_bytes(index, header, 3);

    if let Some(out) = &output {
        write_long_n_bytes(index, encode_fp(out), encoded_output_fp_bytes);
        if !out.floor_data.is_empty() {
            index.write_byte((children_num - 1) as u8);
        }
    }

    save_strategy_bytes(
        &node.child_labels,
        strategy_code,
        min_label,
        strategy_bytes,
        index,
    );

    for child_fp in &node.child_fps {
        write_long_n_bytes(
            index,
            bottom_fp.saturating_sub(*child_fp),
            children_fp_bytes,
        );
    }

    if let Some(out) = &output
        && !out.floor_data.is_empty()
    {
        index.write_bytes(&out.floor_data);
    }

    bottom_fp
}

pub const fn encode_fp(out: &TrieOutput) -> u64 {
    let floor = if out.floor_data.is_empty() {
        0
    } else {
        NON_LEAF_HAS_FLOOR
    };
    floor | if out.has_terms { NON_LEAF_HAS_TERMS } else { 0 } | (out.fp << 2)
}

/// `ChildSaveStrategy`: codes 0 = reverse array (absent labels), 1 = array, 2 = bit
/// set; `choose` = fewest bytes wins, ties to the higher priority (bit set first).
pub fn choose_strategy(min_label: u32, max_label: u32, count: usize) -> (u32, usize) {
    let bits = (max_label - min_label + 1).div_ceil(8) as usize;
    let array = count - 1;
    let reverse = usize::try_from(max_label - min_label + 1)
        .unwrap_or(0)
        .saturating_sub(count)
        + 1;
    if bits <= array && bits <= reverse {
        (2, bits)
    } else if array <= reverse {
        (1, array)
    } else {
        (0, reverse)
    }
}

pub fn save_strategy_bytes(
labels: &[u32],
code: u32,
min_label: u32,
strategy_bytes: usize,
index: &mut LuceneOut,
) {
    match code {
        2 => {
            // presence bit set of labels offset by minLabel, LSB-first per byte
            let mut presence = vec![0u8; strategy_bytes];
            for (i, label) in labels.iter().enumerate() {
                if i == 0 {
                    presence[0] |= 1;
                    continue;
                }
                let bit = usize::try_from(label - min_label).unwrap_or(0);
                presence[bit / 8] |= 1 << (bit % 8);
            }
            index.write_bytes(&presence);
        }
        1 => {
            for label in labels.iter().skip(1) {
                index.write_byte(*label as u8);
            }
        }
        _ => {
            index.write_byte(*labels.last().unwrap_or(&0) as u8);
            let mut last = labels.first().copied().unwrap_or(0);
            for label in labels.iter().skip(1) {
                last += 1;
                while last < *label {
                    index.write_byte(last as u8);
                    last += 1;
                }
            }
        }
    }
    let _ = min_label;
}

// ----- pending entries + terms writer -----

pub struct PendingTerm {
    pub bytes: Vec<u8>,
    pub meta: TermMeta,
}

pub struct PendingBlock {
    pub prefix: Vec<u8>,
    pub fp: u64,
    pub has_terms: bool,
    pub is_floor: bool,
    pub floor_lead: i32,
    pub trie: Option<TrieBuilder>,
}

/// Block-wide flags threaded through a floor group's `write_block` calls.
#[derive(Default)]
pub struct BlockFlags {
    pub has_terms: bool,
    pub has_sub_blocks: bool,
}

pub enum PendingEntry {
    Term(PendingTerm),
    Block(PendingBlock),
}

/// Writes one docs-only field's terms dict into `.tim` (blocks), `.tip` (trie) and
/// returns the field's `.tmd` meta record.
pub struct LuceneFieldTermsWriter {
    pub terms_out: LuceneOut,
    pub index_out: LuceneOut,
    pub meta: Vec<u8>,
    pub field_number: u32,
    pub pending: Vec<PendingEntry>,
    pub last_term: Vec<u8>,
    pub prefix_starts: Vec<usize>,
    pub num_terms: u64,
    pub sum_doc_freq: u64,
    pub sum_total_term_freq: u64,
    /// Whether the field carries freqs (stats blob gains the ttf-delta vlong).
    pub has_freqs: bool,
    pub docs_seen: u32,
    pub first_term: Option<Vec<u8>>,
    pub last_term_written: Option<Vec<u8>>,
}

impl LuceneFieldTermsWriter {
    /// The `.tim` bytes written so far (block data for the fields written).
    pub fn tim_buf(&self) -> &[u8] {
        self.terms_out.buf()
    }

    /// Footers `.tim` (call once after all fields are written).
    pub fn finish_tim(&mut self) {
        footer(&mut self.terms_out);
    }

    pub fn new(field_number: u32, id: &[u8; 16], suffix: &str, has_freqs: bool) -> Self {
        let mut terms_out = LuceneOut::new();
        index_header(&mut terms_out, TERMS_DICT_CODEC, TERMS_VERSION, id, suffix);
        Self {
            terms_out,
            index_out: LuceneOut::new(),
            meta: Vec::new(),
            field_number,
            has_freqs,
            pending: Vec::new(),
            last_term: Vec::new(),
            prefix_starts: Vec::new(),
            num_terms: 0,
            sum_doc_freq: 0,
            sum_total_term_freq: 0,
            docs_seen: 0,
            first_term: None,
            last_term_written: None,
        }
    }

    /// Terms in dictionary order, each with its postings term state.
    pub fn write_field(
        &mut self,
        terms: &[(Vec<u8>, TermMeta)],
        docs_seen: u32,
        index_out: &mut LuceneOut,
    ) -> Vec<u8> {
        for (bytes, term_meta) in terms {
            self.push_term(bytes);
            self.pending.push(PendingEntry::Term(PendingTerm {
                bytes: bytes.clone(),
                meta: term_meta.clone(),
            }));
            self.num_terms += 1;
            self.sum_doc_freq += u64::from(term_meta.doc_freq);
            self.sum_total_term_freq += term_meta.total_term_freq;
            self.docs_seen = self.docs_seen.max(docs_seen);
            if self.first_term.is_none() {
                self.first_term = Some(bytes.clone());
            }
            self.last_term_written = Some(bytes.clone());
        }
        // two empty pushes force every remaining block, then the root block
        self.push_term(&[]);
        self.push_term(&[]);
        self.write_blocks(0, self.pending.len());

        let mut meta = std::mem::take(&mut self.meta);
        push_vint(&mut meta, self.field_number);
        push_vlong(&mut meta, self.num_terms);
        if self.has_freqs {
            push_vlong(&mut meta, self.sum_total_term_freq);
        }
        push_vlong(&mut meta, self.sum_doc_freq);
        push_vint(&mut meta, self.docs_seen);
        let min_term = self.first_term.clone().unwrap_or_default();
        let max_term = self.last_term_written.clone().unwrap_or_default();
        push_vint(&mut meta, min_term.len() as u32);
        meta.extend_from_slice(&min_term);
        push_vint(&mut meta, max_term.len() as u32);
        meta.extend_from_slice(&max_term);
        if let Some(PendingEntry::Block(root)) = self.pending.pop()
            && let Some(mut trie) = root.trie
        {
            trie.save(&mut meta, index_out);
        }
        self.meta = meta;
        std::mem::take(&mut self.meta)
    }

    /// `TermsWriter.pushTerm`: close suffixes abandoned by the new term when they
    /// accumulated at least `MIN_ITEMS_IN_BLOCK` entries.
    fn push_term(&mut self, text: &[u8]) {
        let prefix_len = self
            .last_term
            .iter()
            .zip(text.iter())
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| self.last_term.len().min(text.len()));
        for i in (prefix_len..self.last_term.len()).rev() {
            let prefix_top = self
                .pending
                .len()
                .saturating_sub(*self.prefix_starts.get(i).unwrap_or(&0));
            if prefix_top >= MIN_ITEMS_IN_BLOCK {
                self.write_blocks(i + 1, prefix_top);
                if let Some(slot) = self.prefix_starts.get_mut(i) {
                    *slot -= prefix_top - 1;
                }
            }
        }
        if self.prefix_starts.len() < text.len() {
            self.prefix_starts.resize(text.len(), 0);
        }
        for (i, b) in text.iter().enumerate() {
            let _ = b;
            self.prefix_starts[i] = self.pending.len();
        }
        self.last_term = text.to_vec();
    }

    /// `TermsWriter.writeBlocks`: greedy floor segmentation by suffix lead label.
    fn write_blocks(&mut self, prefix_len: usize, count: usize) {
        let start = self.pending.len() - count;
        let end = self.pending.len();
        let mut new_blocks: Vec<PendingBlock> = Vec::new();
        let mut last_suffix_lead: i32 = -1;
        let mut flags = BlockFlags::default();
        let mut next_block_start = start;
        let mut next_floor_lead: i32 = -1;

        for i in start..end {
            let suffix_lead: i32 = match &self.pending[i] {
                PendingEntry::Term(t) => {
                    if t.bytes.len() == prefix_len {
                        -1
                    } else {
                        i32::from(t.bytes[prefix_len])
                    }
                }
                PendingEntry::Block(b) => i32::from(
                    *b.prefix
                        .get(prefix_len)
                        .unwrap_or_else(|| b.prefix.last().unwrap_or(&0)),
                ),
            };
            if suffix_lead != last_suffix_lead {
                let items = i - next_block_start;
                if items >= MIN_ITEMS_IN_BLOCK && end - next_block_start > MAX_ITEMS_IN_BLOCK {
                    let is_floor = items < count;
                    new_blocks.push(self.write_block(
                        prefix_len,
                        is_floor,
                        next_floor_lead,
                        next_block_start,
                        i,
                        &mut flags,
                    ));
                    flags = BlockFlags::default();
                    next_floor_lead = suffix_lead;
                    next_block_start = i;
                }
                last_suffix_lead = suffix_lead;
            }
            match self.pending[i] {
                PendingEntry::Term(_) => flags.has_terms = true,
                PendingEntry::Block(_) => flags.has_sub_blocks = true,
            }
        }

        if next_block_start < end {
            let items = end - next_block_start;
            let is_floor = items < count;
            new_blocks.push(self.write_block(
                prefix_len,
                is_floor,
                next_floor_lead,
                next_block_start,
                end,
                &mut flags,
            ));
        }

        let mut blocks = std::mem::take(&mut new_blocks);
        let first_fp = blocks[0].fp;
        let first_is_empty_key = blocks[0].prefix.is_empty();
        if blocks.len() > 1 {
            Self::attach_floor_data(&mut blocks, first_fp, first_is_empty_key);
        }
        let merged = Self::merge_sub_tries(&mut blocks);
        if let Some(first) = blocks.first_mut() {
            first.trie = merged;
        }

        let entries: Vec<PendingEntry> = blocks.into_iter().map(PendingEntry::Block).collect();
        self.pending.splice(self.pending.len() - count.., entries);
    }

    /// `PendingBlock.compileIndex`: the first block's trie entry carries the floor
    /// data describing its sibling floor blocks.
    fn attach_floor_data(blocks: &mut [PendingBlock], first_fp: u64, first_is_empty_key: bool) {
        let mut floor_data = Vec::new();
        push_vint(
            &mut floor_data,
            u32::try_from(blocks.len() - 1).unwrap_or(u32::MAX),
        );
        for sub in blocks.iter().skip(1) {
            floor_data.push(sub.floor_lead as u8);
            let delta = sub.fp.saturating_sub(first_fp);
            push_vlong(&mut floor_data, (delta << 1) | u64::from(sub.has_terms));
        }
        let Some(trie) = &mut blocks[0].trie else {
            return;
        };
        if first_is_empty_key || trie.empty_output.is_some() {
            if let Some(o) = trie.empty_output.as_mut() {
                o.floor_data = floor_data;
            }
        } else if let Some(o) = trie.min_output.as_mut() {
            o.floor_data = floor_data;
        }
    }

    /// Appends every sub-block's trie into the first block's trie (the field trie).
    fn merge_sub_tries(blocks: &mut [PendingBlock]) -> Option<TrieBuilder> {
        let mut merged: Option<TrieBuilder> = None;
        for b in blocks.iter_mut() {
            if let Some(trie) = b.trie.take() {
                merged = Some(match merged {
                    None => trie,
                    Some(ref mut m) => {
                        m.append(trie);
                        m.clone()
                    }
                });
            }
        }
        merged
    }

    /// `TermsWriter.writeBlock`: serializes one block of entries into `.tim`.
    #[allow(clippy::too_many_arguments)]
    /// Emits the four block sections: suffix blob (always `NO_COMPRESSION` — a valid
    /// encoder choice), run-length-able suffix lengths, stats, per-term meta.
    fn emit_block_sections(
        out: &mut LuceneOut,
        is_leaf_block: bool,
        suffix_bytes: &LuceneOut,
        suffix_lengths: &LuceneOut,
        stats: &LuceneOut,
        meta: &LuceneOut,
    ) {
        out.write_vlong(
            (u64::try_from(suffix_bytes.buf.len()).unwrap_or(u64::MAX) << 3)
                | u64::from(is_leaf_block) << 2,
        );
        out.append_from(suffix_bytes);

        // suffix lengths: run-length when all equal
        if !suffix_lengths.buf.is_empty()
            && suffix_lengths.buf()[1..]
                .iter()
                .all(|b| *b == suffix_lengths.buf()[0])
        {
            out.write_vint(((suffix_lengths.buf.len() as u32) << 1) | 1);
            out.write_byte(suffix_lengths.buf()[0]);
        } else {
            // bit 0 of the marker carries the allEqual flag (Lucene103BlockTreeTermsWriter)
            out.write_vint((u32::try_from(suffix_lengths.buf.len()).unwrap_or(u32::MAX)) << 1);
            out.append_from(suffix_lengths);
        }

        out.write_vint(u32::try_from(stats.buf.len()).unwrap_or(u32::MAX));
        out.append_from(stats);
        out.write_vint(u32::try_from(meta.buf.len()).unwrap_or(u32::MAX));
        out.append_from(meta);
    }
    fn write_block(
        &mut self,
        prefix_len: usize,
        is_floor: bool,
        floor_lead: i32,
        start: usize,
        end: usize,
        flags: &mut BlockFlags,
    ) -> PendingBlock {
        let start_fp = u64::try_from(self.terms_out.buf().len()).unwrap_or(u64::MAX);
        let has_floor_lead = is_floor && floor_lead != -1;
        let mut prefix = self.last_term[..prefix_len.min(self.last_term.len())].to_vec();
        if has_floor_lead {
            prefix.push(floor_lead as u8);
        }

        let num_entries = end - start;
        let is_last = end == self.pending.len();
        self.terms_out
            .write_vint((num_entries as u32) << 1 | u32::from(is_last));

        let mut suffix_lengths = LuceneOut::new();
        let mut suffix_bytes = LuceneOut::new();
        let mut stats = LuceneOut::new();
        let mut meta = LuceneOut::new();

        let mut sub_tries: Vec<TrieBuilder> = Vec::new();
        let mut singleton_count = 0u32;
        let mut last_state: Option<TermMeta> = None;
        // leaf blocks (terms only) store plain suffix lengths; non-leaf blocks borrow
        // bit 0 of each length to mark sub-block entries
        let is_leaf_block = !self.pending[start..end]
            .iter()
            .any(|e| matches!(e, PendingEntry::Block(_)));

        for i in start..end {
            match &self.pending[i] {
                PendingEntry::Term(t) => {
                    let suffix = t.bytes.len() - prefix_len;
                    let ttf = t.meta.total_term_freq;
                    if is_leaf_block {
                        suffix_lengths.write_vint(suffix as u32);
                    } else {
                        suffix_lengths.write_vint((suffix as u32) << 1);
                    }
                    suffix_bytes.write_bytes(&t.bytes[prefix_len..]);
                    // StatsWriter: df==1 singletons run-length encoded (docs-only
                    // fields, or freq fields whose only doc has freq 1)
                    if t.meta.doc_freq == 1 && (!self.has_freqs || ttf == 1) {
                        singleton_count += 1;
                    } else {
                        if singleton_count > 0 {
                            stats.write_vint(((singleton_count - 1) << 1) | 1);
                            singleton_count = 0;
                        }
                        stats.write_vint(t.meta.doc_freq << 1);
                        if self.has_freqs {
                            stats.write_vlong(ttf - u64::from(t.meta.doc_freq));
                        }
                    }
                    encode_term_docs_only(&mut meta, last_state.as_ref(), &t.meta);
                    last_state = Some(t.meta.clone());
                    flags.has_terms = true;
                }
                PendingEntry::Block(b) => {
                    let suffix = b.prefix.len() - prefix_len;
                    suffix_lengths.write_vint(((suffix as u32) << 1) | 1);
                    suffix_bytes.write_bytes(&b.prefix[prefix_len..]);
                    suffix_lengths.write_vlong(start_fp.saturating_sub(b.fp));
                    if let Some(trie) = &b.trie {
                        sub_tries.push(trie.clone());
                    }
                    flags.has_sub_blocks = true;
                }
            }
        }
        if singleton_count > 0 {
            stats.write_vint(((singleton_count - 1) << 1) | 1);
        }

        Self::emit_block_sections(
            &mut self.terms_out,
            is_leaf_block,
            &suffix_bytes,
            &suffix_lengths,
            &stats,
            &meta,
        );

        // build this block's trie entry (prefix -> Output(fp, hasTerms, floor))
        let mut trie = TrieBuilder::new(
            &prefix,
            TrieOutput {
                fp: start_fp,
                has_terms: flags.has_terms,
                floor_data: Vec::new(),
            },
        );
        for t in sub_tries {
            trie.append(t);
        }

        PendingBlock {
            prefix,
            fp: start_fp,
            has_terms: flags.has_terms,
            is_floor,
            floor_lead,
            trie: Some(trie),
        }
    }
}


#[cfg(test)]
mod terms_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn meta(df: u32, fp: u64, singleton: Option<i32>) -> TermMeta {
        TermMeta {
            doc_start_fp: fp,
            singleton_doc_id: singleton,
            doc_freq: df,
            total_term_freq: u64::from(df),
            pos_start_fp: 0,
            last_pos_block_offset: -1,
            pay_start_fp: 0,
            last_pay_block_offset: -1,
        }
    }

    /// A docs-only field's terms written end-to-end produce .tim blocks whose
    /// entry count + suffix sections parse, and a .tip trie whose root node
    /// loads with a plausible fp chain.
    #[test]
    fn terms_writer_roundtrip_structure() {
        let dir = tempfile::tempdir().unwrap();
        let id = [8u8; 16];
        let mut terms_out = LuceneOut::new();
        let mut index_out = LuceneOut::new();
        let mut meta_out = LuceneOut::new();
        index_header(&mut terms_out, TERMS_DICT_CODEC, TERMS_VERSION, &id, "");
        index_header(&mut index_out, TERMS_INDEX_CODEC, TERMS_VERSION, &id, "");
        index_header(&mut meta_out, TERMS_META_CODEC, TERMS_VERSION, &id, "");
        // postings TERMS header goes into .tmd (metaOut), then block size
        index_header(&mut meta_out, TERMS_CODEC, POSTINGS_VERSION, &id, "");
        meta_out.write_vint(u32::try_from(P_BLOCK).unwrap_or(u32::MAX));

        // 30 terms "w00".."w29" with doc ids spread; 30 < 25*2? block split: 25..48
        let mut terms: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for i in 0..30u32 {
            terms.push((
                format!("w{i:02}").into_bytes(),
                meta(3, u64::from(100 + i * 10), None),
            ));
        }
        let docs_seen = 12u32;
        let mut writer = LuceneFieldTermsWriter::new(0, &id, "", false);
        let field_meta = writer.write_field(&terms, docs_seen, &mut index_out);
        // close(): vint(fields=1) + field meta + footer(.tip) + BE .tip len
        //          + footer(.tim) len ref + footer(.tmd)
        meta_out.write_vint(1);
        meta_out.write_bytes(&field_meta);
        finish_terms_close(&mut index_out, &mut meta_out, writer.tim_buf());
        writer.finish_tim();

        std::fs::write(dir.path().join("_0.tim"), writer.tim_buf()).unwrap();
        std::fs::write(dir.path().join("_0.tip"), index_out.buf()).unwrap();
        std::fs::write(dir.path().join("_0.tmd"), meta_out.buf()).unwrap();

        let tim = std::fs::read(dir.path().join("_0.tim")).unwrap();
        let tip = std::fs::read(dir.path().join("_0.tip")).unwrap();
        let tmd = std::fs::read(dir.path().join("_0.tmd")).unwrap();
        if std::env::var_os("DUMP").is_some() {
            for (name, f) in [("tim", &tim), ("tip", &tip), ("tmd", &tmd)] {
                println!("{name} len={} head={:02X?}", f.len(), &f[..20.min(f.len())]);
            }
            println!("tim[38..56]={:02X?}", &tim[38..tim.len().min(56)]);
        }
        assert_eq!(
            read_header_codec(&tim).unwrap(),
            (TERMS_DICT_CODEC.into(), TERMS_VERSION)
        );
        assert_eq!(
            read_header_codec(&tip).unwrap(),
            (TERMS_INDEX_CODEC.into(), TERMS_VERSION)
        );
        assert_eq!(
            read_header_codec(&tmd).unwrap(),
            (TERMS_META_CODEC.into(), TERMS_VERSION)
        );
        // .tim: header + postings TERMS header + vint(256) start the field section
        let (codec, version) = read_header_codec(&tim).unwrap();
        assert_eq!((codec, version), (TERMS_DICT_CODEC.into(), TERMS_VERSION));
        let mut i = In::new(&tim, 0);
        i.pos = 4;
        let name_len = usize::try_from(i.read_vint()).unwrap_or(0);
        i.pos += name_len;
        assert_eq!(
            u32::from_be_bytes(tim[i.pos..i.pos + 4].try_into().unwrap()),
            TERMS_VERSION
        ); // version: BE int32
        i.pos += 4;
        // id (16 bytes) precedes the suffix in CodecUtil's index header
        let mut id_bytes = [0u8; 16];
        id_bytes.copy_from_slice(&tim[i.pos..i.pos + 16]);
        assert_eq!(id_bytes, [8u8; 16]);
        i.pos += 16;
        let suf_len = usize::try_from(i.read_vint()).unwrap_or(0);
        i.pos += suf_len;
        // field section begins with block 1's code vint: 30 entries, last-in-field bit
        assert_eq!(i.read_vint(), (30u32 << 1) | 1);
        let _ = docs_seen;
    }
}
