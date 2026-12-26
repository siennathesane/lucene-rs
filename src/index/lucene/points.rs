//! Lucene90 BKD points (`.kdd`/`.kdi`/`.kdm`), 1-D.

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

pub const BKD_FILE_VERSION: u32 = 1; // Lucene90PointsFormat VERSION_CURRENT
pub const BKD_VERSION: u32 = 10; // BKDWriter VERSION_CURRENT (vectorized BPV24 + BPV21)
pub const BKD_DATA_CODEC: &str = "Lucene90PointsFormatData";
pub const BKD_INDEX_CODEC: &str = "Lucene90PointsFormatIndex";
pub const BKD_META_CODEC: &str = "Lucene90PointsFormatMeta";
pub const BKD_BYTES_PER_DIM: usize = 8;
pub const BKD_MAX_POINTS_IN_LEAF: usize = 512;
pub const BKD_LAST_LITERALS: usize = 5; // matches Lucene's LZ4 tail rule

/// Lucene90 BKD points for 1-D i64/f64 fields (dense, one value per doc):
/// sorted leaf blocks with Lucene doc-id encodings + prefix-coded split
/// values, and the recursive packed index in .kdi per `BKDWriter.packIndex`.
pub struct LucenePointsWriter {
    pub kdd: LuceneOut,
    pub kdm: LuceneOut,
    pub kdi: LuceneOut,
}

pub struct LeafBlock {
    /// sorted packed values (BE bytes), one per point
    pub values: Vec<u64>,
    /// doc ids aligned with values (ascending values; ties by doc id)
    pub docs: Vec<u32>,
}

impl LucenePointsWriter {
    pub fn new(id: &[u8; 16]) -> Self {
        let mut kdd = LuceneOut::new();
        index_header(&mut kdd, BKD_DATA_CODEC, BKD_FILE_VERSION, id, "");
        let mut kdm = LuceneOut::new();
        index_header(&mut kdm, BKD_META_CODEC, BKD_FILE_VERSION, id, "");
        let mut kdi = LuceneOut::new();
        index_header(&mut kdi, BKD_INDEX_CODEC, BKD_FILE_VERSION, id, "");
        Self { kdd, kdm, kdi }
    }

    /// `BKDWriter.writeField` + `finish` for one 1-D field. `points` are the
    /// buffered (bits, doc) pairs; duplicates allowed (ties sorted by doc).
    pub fn write_field(&mut self, field_number: u32, mut points: Vec<(u64, u32)>) {
        points.sort_by_key(|(v, d)| (*v, *d));
        // leaf blocks of 512 sorted points
        let leaves: Vec<LeafBlock> = points
            .chunks(BKD_MAX_POINTS_IN_LEAF)
            .map(|c| LeafBlock {
                values: c.iter().map(|(v, _)| *v).collect(),
                docs: c.iter().map(|(_, d)| *d).collect(),
            })
            .collect();
        let num_leaves = leaves.len();
        let min_packed = leaves[0].values[0];
        let max_packed = leaves[num_leaves - 1].values[leaves[num_leaves - 1].values.len() - 1];
        let point_count = points.len();
        // points sort by value, so a document's repeats are not adjacent —
        // count globally distinct doc ids like Lucene's BKD metadata
        let mut docs_seen: Vec<u32> = points.iter().map(|(_, d)| *d).collect();
        docs_seen.sort_unstable();
        docs_seen.dedup();

        // data: leaf blocks
        let data_start = self.kdd.buf().len() as u64;
        let mut leaf_fps: Vec<u64> = Vec::with_capacity(num_leaves);
        for leaf in &leaves {
            leaf_fps.push(self.kdd.buf().len() as u64);
            // writeLeafBlockDocs: the point count precedes the doc-id block
            self.kdd
                .write_vint(u32::try_from(leaf.docs.len()).unwrap_or(u32::MAX));
            write_doc_ids(&mut self.kdd, &leaf.docs);
            // common prefixes (1-D): between the first and last values
            let prefix = prefix_len_be(min_packed_of(leaf), max_packed_of(leaf));
            self.kdd
                .write_vint(u32::try_from(prefix).unwrap_or(u32::MAX));
            self.kdd
                .write_bytes(&min_packed_of(leaf).to_be_bytes()[..prefix]);
            write_leaf_values(&mut self.kdd, &leaf.values, prefix);
        }

        // meta: per-field entry
        self.kdm.write_int(field_number);
        // CodecUtil.writeHeader: BE magic + codec string + BE int version (no id)
        self.kdm.write_be_int32(LUCENE_MAGIC);
        write_string(&mut self.kdm, "BKD");
        self.kdm.write_be_int32(BKD_VERSION);
        self.kdm.write_vint(1); // numDims
        self.kdm.write_vint(1); // numIndexDims
        self.kdm.write_vint(BKD_MAX_POINTS_IN_LEAF as u32);
        self.kdm.write_vint(BKD_BYTES_PER_DIM as u32);
        self.kdm.write_vint(num_leaves as u32);
        self.kdm.write_bytes(&min_packed.to_be_bytes());
        self.kdm.write_bytes(&max_packed.to_be_bytes());
        self.kdm.write_vlong(point_count as u64);
        self.kdm.write_vint(docs_seen.len() as u32);
        let leaf_first_values: Vec<u64> = leaves.iter().map(|l| l.values[0]).collect();
        let packed_index = pack_index(&leaf_fps, &leaf_first_values);
        self.kdm
            .write_vint(u32::try_from(packed_index.len()).unwrap_or(u32::MAX));
        self.kdm.write_long(data_start);
        let index_out_len = self.kdi.buf().len() as u64;
        self.kdm.write_long(index_out_len);
        self.kdi.write_bytes(&packed_index);
    }

    /// `Lucene90PointsWriter.finish`: EOF marker, footers ×3, index/data lengths.
    pub fn finish(mut self) -> Vec<SegmentFile> {
        self.kdm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.kdi);
        footer(&mut self.kdd);
        self.kdm
            .write_long(u64::try_from(self.kdi.buf().len()).unwrap_or(u64::MAX));
        self.kdm
            .write_long(u64::try_from(self.kdd.buf().len()).unwrap_or(u64::MAX));
        footer(&mut self.kdm);
        vec![
            (".kdd".to_string(), self.kdd.buf().to_vec()),
            (".kdi".to_string(), self.kdi.buf().to_vec()),
            (".kdm".to_string(), self.kdm.buf().to_vec()),
        ]
    }
}

pub fn min_packed_of(leaf: &LeafBlock) -> u64 {
    leaf.values[0]
}

pub fn max_packed_of(leaf: &LeafBlock) -> u64 {
    leaf.values[leaf.values.len() - 1]
}

/// `DocIdsWriter::writeDocIds` (ascending doc ids): `CONTINUOUS_IDS` / `BITSET_IDS` /
/// `DELTA_BPV_16` / `BPV_21` / `BPV_24` / `BPV_32`, exactly per Lucene.
pub fn write_doc_ids(out: &mut LuceneOut, docs: &[u32]) {
    let count = docs.len();
    let mut strictly_sorted = true;
    let mut min = docs[0];
    let mut max = docs[0];
    for w in docs.windows(2) {
        if w[0] >= w[1] {
            strictly_sorted = false;
        }
        min = min.min(w[1]);
        max = max.max(w[1]);
    }
    let min2max = max - min + 1;
    if strictly_sorted {
        if min2max as usize == count {
            out.write_byte(0xFE); // CONTINUOUS_IDS = (byte) -2
            out.write_vint(docs[0]);
            return;
        }
        if min2max <= (count as u32) << 4 {
            out.write_byte(0xFF); // BITSET_IDS = (byte) -1
            write_ids_as_bit_set(out, docs);
            return;
        }
    }
    if min2max <= 0xFFFF {
        out.write_byte(16); // DELTA_BPV_16
        let mut scratch: Vec<u32> = docs.iter().map(|doc| doc - min).collect();
        out.write_vint(min);
        let half_len = count >> 1;
        for i in 0..half_len {
            scratch[i] = scratch[half_len + i] | (scratch[i] << 16);
        }
        for v in &scratch[..half_len] {
            out.write_int(*v);
        }
        if count & 1 == 1 {
            out.write_short(scratch[count - 1] as u16);
        }
        return;
    }
    if max <= 0x1F_FFFF {
        out.write_byte(21); // BPV_21: 21-bit values, vectorized layout
        let one_third = (count / 3) & !15; // floorToMultipleOf16
        let num_ints = one_third * 2;
        let mut scratch = vec![0u32; num_ints];
        for (i, s) in scratch.iter_mut().enumerate() {
            *s = docs[i] << 11;
        }
        for i in 0..one_third {
            let long_idx = i + num_ints;
            scratch[i] |= docs[long_idx] & 0x7FF;
            scratch[i + one_third] |= (docs[long_idx] >> 11) & 0x7FF;
        }
        for v in &scratch {
            out.write_int(*v);
        }
        let mut i = one_third * 3;
        while i + 2 < count {
            out.write_long(
                u64::from(docs[i])
                    | (u64::from(docs[i + 1]) << 21)
                    | (u64::from(docs[i + 2]) << 42),
            );
            i += 3;
        }
        for doc in &docs[i..] {
            out.write_short(*doc as u16);
            out.write_byte((doc >> 16) as u8);
        }
        return;
    }
    if max <= 0xFF_FFFF {
        out.write_byte(24); // BPV_24: 24-bit values, vectorized layout
        let quarter = count >> 2;
        let num_ints = quarter * 3;
        let mut scratch = vec![0u32; num_ints];
        for (i, s) in scratch.iter_mut().enumerate() {
            *s = docs[i] << 8;
        }
        for i in 0..quarter {
            let long_idx = i + num_ints;
            scratch[i] |= docs[long_idx] & 0xFF;
            scratch[i + quarter] |= (docs[long_idx] >> 8) & 0xFF;
            scratch[i + quarter * 2] |= docs[long_idx] >> 16;
        }
        for v in &scratch {
            out.write_int(*v);
        }
        for doc in &docs[quarter << 2..] {
            out.write_short(*doc as u16);
            out.write_byte((doc >> 16) as u8);
        }
        return;
    }
    out.write_byte(32); // BPV_32
    for doc in docs {
        out.write_int(*doc);
    }
}

/// `DocIdsWriter::writeIdsAsBitSet`: vInt(word offset of the minimum) + vInt(word
/// count) + the bitset words relative to that offset.
pub fn write_ids_as_bit_set(out: &mut LuceneOut, docs: &[u32]) {
    let count = docs.len();
    let min = docs[0];
    let max = docs[count - 1];
    let offset_words = min >> 6;
    let offset_bits = offset_words << 6;
    let total_word_count =
        usize::try_from(max - offset_bits + 1).map_or(0, |bits| bits.div_ceil(64)); // FixedBitSet.bits2words
    let mut current_word = 0u64;
    let mut current_word_index = 0usize;
    out.write_vint(offset_words);
    out.write_vint(u32::try_from(total_word_count).unwrap_or(u32::MAX));
    for doc in docs {
        let index = doc - offset_bits;
        let next_word_index = usize::try_from(index >> 6).unwrap_or(0);
        if current_word_index < next_word_index {
            out.write_long(current_word);
            current_word = 0;
            current_word_index += 1;
            while current_word_index < next_word_index {
                current_word_index += 1;
                out.write_long(0);
            }
        }
        current_word |= 1u64 << (index & 63);
    }
    out.write_long(current_word);
    debug_assert_eq!(current_word_index + 1, total_word_count);
}

pub fn prefix_len_be(a: u64, b: u64) -> usize {
    let (a, b) = (a.to_be_bytes(), b.to_be_bytes());
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// `writeLeafBlockPackedValues` (1-D): byte -1 when every value byte is the
/// common prefix; byte 0 (high cardinality) with run groups when values share a
/// byte at compressedByteOffset; byte -2 (low cardinality) with dedup runs.
pub fn write_leaf_values(out: &mut LuceneOut, values: &[u64], prefix: usize) {
    let count = values.len();
    let bytes: Vec<[u8; 8]> = values.iter().map(|v| v.to_be_bytes()).collect();
    if prefix == BKD_BYTES_PER_DIM {
        out.write_byte(0xFF); // (byte) -1: all equal
        return;
    }
    let compressed_byte_offset = prefix;
    // cardinality: unique values in the block (values are sorted)
    let cardinality = {
        let mut c = 1;
        for w in values.windows(2) {
            if w[0] != w[1] {
                c += 1;
            }
        }
        c
    };
    let (high_cardinality_cost, low_cardinality_cost) = if count == cardinality {
        (0, 1)
    } else {
        let mut num_run_lens = 0;
        let mut i = 0;
        while i < count {
            let b = bytes[i][compressed_byte_offset];
            let mut run = 1;
            while i + run < count && run < 0xFF && bytes[i + run][compressed_byte_offset] == b {
                run += 1;
            }
            num_run_lens += 1;
            i += run;
        }
        (
            count * (BKD_BYTES_PER_DIM - prefix - 1) + 2 * num_run_lens,
            cardinality * (BKD_BYTES_PER_DIM - prefix + 1),
        )
    };
    if low_cardinality_cost <= high_cardinality_cost {
        out.write_byte(0xFE); // (byte) -2: low cardinality
        // runs of equal values: vInt(runLen) + suffix bytes (prefix excluded)
        let mut i = 0;
        while i < count {
            let mut run = 1;
            while i + run < count && values[i + run] == values[i] {
                run += 1;
            }
            out.write_vint(run as u32);
            out.write_bytes(&bytes[i][prefix..]);
            i += run;
        }
    } else {
        out.write_byte(0); // sortedDim = 0: high cardinality
        let mut i = 0;
        while i < count {
            let b = bytes[i][compressed_byte_offset];
            let mut run = 1;
            while i + run < count && run < 0xFF && bytes[i + run][compressed_byte_offset] == b {
                run += 1;
            }
            out.write_byte(b);
            out.write_byte(run as u8);
            // per point: suffix bytes AFTER the common prefix, with the
            // compressed-byte-offset byte consumed by the group header
            for v in &bytes[i..i + run] {
                for (dim_byte, value_byte) in v.iter().enumerate() {
                    if dim_byte != compressed_byte_offset && dim_byte >= prefix {
                        out.write_byte(*value_byte);
                    }
                }
            }
            i += run;
        }
    }
}

/// `BKDWriter::packIndex` for a full balanced tree: recursive prefix-coded split
/// values, post-order left-then-right with vInt(leftNumBytes) separators.
/// `leaf_fps` are the leaf-block data offsets (ascending).
pub fn pack_index(leaf_fps: &[u64], leaf_first_values: &[u64]) -> Vec<u8> {
    let num_leaves = leaf_fps.len();
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let mut last_split = [0u8; BKD_BYTES_PER_DIM];
    let mut negative_deltas = [false; 1];
    let total = recurse_pack_index(
        &mut PackCtx {
            blocks: &mut blocks,
            leaf_fps,
            leaf_first_values,
            last_split: &mut last_split,
            negative_deltas: &mut negative_deltas,
        },
        0,
        false,
        0,
        num_leaves,
    );
    let mut index = Vec::with_capacity(total);
    for block in &blocks {
        index.extend_from_slice(block);
    }
    index
}

/// split values for the packed index: the split value at index (rightOffset - 1)
/// is the first value of leaf[rightOffset - 1], supplied via `leaf_first_values`.
/// Recursion state for `pack_index` (kept under the clippy arg limit).
pub struct PackCtx<'a> {
    pub blocks: &'a mut Vec<Vec<u8>>,
    pub leaf_fps: &'a [u64],
    pub leaf_first_values: &'a [u64],
    pub last_split: &'a mut [u8; BKD_BYTES_PER_DIM],
    pub negative_deltas: &'a mut [bool; 1],
}

#[allow(clippy::too_many_arguments)]
pub fn recurse_pack_index(
    ctx: &mut PackCtx<'_>,
    min_block_fp: u64,
    is_left: bool,
    leaves_offset: usize,
    num_leaves: usize,
) -> usize {
    let mut buf: Vec<u8> = Vec::new();
    if num_leaves == 1 {
        if is_left {
            return 0;
        }
        let delta = ctx.leaf_fps[leaves_offset] - min_block_fp;
        buf.extend_from_slice(&vint_bytes_u64(delta));
        let block = std::mem::take(&mut buf);
        let num_bytes = block.len();
        ctx.blocks.push(block);
        return num_bytes;
    }
    let left_block_fp;
    if is_left {
        left_block_fp = min_block_fp;
    } else {
        left_block_fp = ctx.leaf_fps[leaves_offset];
        let delta = left_block_fp - min_block_fp;
        buf.extend_from_slice(&vint_bytes_u64(delta));
    }
    let num_left_leaf_nodes = num_left_leaf_nodes(num_leaves);
    let right_offset = leaves_offset + num_left_leaf_nodes;
    let split_offset = right_offset - 1;
    // split value: caller supplies via closure — see pack_index_with_splits
    // leafBlockStartValues entry i = first value of leaf i+1 (the first leaf is
    // skipped when appending), so the split value is the first value of the RIGHT
    // subtree's first leaf
    let split_value = ctx.leaf_first_values[split_offset + 1].to_be_bytes();
    let mut prefix = 0usize;
    while prefix < BKD_BYTES_PER_DIM && split_value[prefix] == ctx.last_split[prefix] {
        prefix += 1;
    }
    // a split value can equal its parent's entirely (repeated points): the
    // code carries a zero delta and no suffix byte, like Lucene's
    // recursePackIndex
    let mut first_diff_byte_delta = if prefix < BKD_BYTES_PER_DIM {
        i32::from(split_value[prefix]) - i32::from(ctx.last_split[prefix])
    } else {
        0
    };
    // negativeDeltas: the left descent flips the diff so the stored code stays positive
    if ctx.negative_deltas[0] {
        first_diff_byte_delta = -first_diff_byte_delta;
    }
    let code = first_diff_byte_delta * i32::try_from(BKD_BYTES_PER_DIM + 1).unwrap_or(1)
        + i32::try_from(prefix).unwrap_or(0); // * numIndexDims(1) + splitDim(0)
    buf.extend_from_slice(&vint_bytes_u64(u64::try_from(code).unwrap_or(u64::MAX)));
    let suffix = BKD_BYTES_PER_DIM - prefix;
    if suffix > 1 {
        buf.extend_from_slice(&split_value[prefix + 1..]);
    }
    let saved_last_split = *ctx.last_split;
    ctx.last_split[prefix..].copy_from_slice(&split_value[prefix..]);
    let num_bytes = {
        let block = std::mem::take(&mut buf);
        let n = block.len();
        ctx.blocks.push(block);
        n
    };
    let idx_sav = ctx.blocks.len();
    ctx.blocks.push(Vec::new());
    ctx.negative_deltas[0] = true;
    let left_num_bytes =
        recurse_pack_index(ctx, left_block_fp, true, leaves_offset, num_left_leaf_nodes);
    if num_left_leaf_nodes != 1 {
        buf.extend_from_slice(&vint_bytes_u64(left_num_bytes as u64));
    }
    let bytes2 = std::mem::take(&mut buf);
    ctx.blocks[idx_sav] = bytes2;
    // The right subtree prefix-codes against THIS node's split value; the caller's
    // split value is restored only after it returns (Lucene's recursePackIndex).
    let saved_negative = ctx.negative_deltas[0];
    ctx.negative_deltas[0] = false;
    let right_num_bytes = recurse_pack_index(
        ctx,
        left_block_fp,
        false,
        right_offset,
        num_leaves - num_left_leaf_nodes,
    );
    ctx.negative_deltas[0] = saved_negative;
    *ctx.last_split = saved_last_split;
    // total size = node block + separator vint + left + right
    let separator_len = ctx.blocks[idx_sav].len();
    num_bytes + separator_len + left_num_bytes + right_num_bytes
}

pub fn num_left_leaf_nodes(num_leaves: usize) -> usize {
    let last_full_level =
        usize::try_from(u32::try_from(num_leaves).unwrap_or(1).ilog2()).unwrap_or(0);
    let leaves_full_level = 1usize << last_full_level;
    let num_left = leaves_full_level / 2;
    let unbalanced = num_leaves - leaves_full_level;
    num_left + unbalanced.min(num_left)
}
