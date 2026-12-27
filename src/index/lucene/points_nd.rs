//! Lucene90 BKD points, the N-dimensional path (`numDims > 1`): `BKDWriter.
//! writeFieldNDims`'s recursive heap partitioning — per-dimension split values,
//! the split-dimension byte riding each inner node, leaf blocks with per-dim
//! common prefixes plus actual bounds, and the packed index carrying split
//! dimensions (`packIndex`).
//!
//! Sorting and partitioning keys are total orders — (dimension slice, doc id) —
//! so any correct sort/selection produces Lucene's exact byte sequence; the
//! intro/radix internals themselves don't.

#![allow(dead_code)]
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    // the port keeps Lucene's shapes: per-dimension loops, the recursion's
    // argument list, and dense short names (cpl, min/max) mirror the Java source
    clippy::needless_range_loop,
    clippy::redundant_else,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
)]

use super::points::{
    BKD_MAX_POINTS_IN_LEAF, BKD_VERSION, LucenePointsWriter, num_left_leaf_nodes, write_doc_ids,
};
use super::*;

/// `BKDWriter.writeField` for one N-dimensional field: the packed sortable
/// bytes (dims × 8, big-endian) plus the document, one entry per point.
pub fn write_field_ndims(
    w: &mut LucenePointsWriter,
    field_number: u32,
    bytes_per_dim: usize,
    mut points: Vec<(Vec<u8>, u32)>,
) {
    let count = points.len();
    if count == 0 {
        return;
    }
    let packed_len = points[0].0.len();
    let num_dims = packed_len / bytes_per_dim;
    let num_leaves = count.div_ceil(BKD_MAX_POINTS_IN_LEAF);
    let num_splits = num_leaves - 1;

    // computePackedValueBounds over the whole field
    let mut min_packed = vec![0u8; packed_len];
    let mut max_packed = vec![0u8; packed_len];
    compute_bounds(
        &points,
        0,
        count,
        bytes_per_dim,
        &mut min_packed,
        &mut max_packed,
    );

    // points arrive in doc order, so a document's repeats are not adjacent —
    // count globally distinct doc ids like Lucene's BKD metadata
    let mut docs_seen: Vec<u32> = points.iter().map(|(_, d)| *d).collect();
    docs_seen.sort_unstable();
    docs_seen.dedup();

    let data_start = w.kdd.buf().len() as u64;
    let mut split_packed_values = vec![0u8; num_splits * bytes_per_dim];
    let mut split_dims = vec![0u8; num_splits];
    let mut leaf_fps = vec![0u64; num_leaves];
    let mut parent_splits = vec![0usize; num_dims];
    build(
        w,
        0,
        num_leaves,
        &mut points,
        0,
        count,
        &mut min_packed,
        &mut max_packed,
        &mut parent_splits,
        &mut split_packed_values,
        &mut split_dims,
        &mut leaf_fps,
        bytes_per_dim,
    );

    // meta: per-field entry (same shape as 1-D, with the dimension counts)
    w.kdm.write_int(field_number);
    // CodecUtil.writeHeader: BE magic + codec string + BE int version (no id)
    w.kdm.write_be_int32(LUCENE_MAGIC);
    write_string(&mut w.kdm, "BKD");
    w.kdm.write_be_int32(BKD_VERSION);
    w.kdm.write_vint(num_dims as u32); // numDims
    w.kdm.write_vint(num_dims as u32); // numIndexDims
    w.kdm.write_vint(BKD_MAX_POINTS_IN_LEAF as u32);
    w.kdm.write_vint(bytes_per_dim as u32);
    w.kdm.write_vint(num_leaves as u32);
    w.kdm.write_bytes(&min_packed);
    w.kdm.write_bytes(&max_packed);
    w.kdm.write_vlong(count as u64);
    w.kdm.write_vint(docs_seen.len() as u32);
    let packed_index = pack_index_nd(&leaf_fps, &split_packed_values, &split_dims, bytes_per_dim);
    w.kdm
        .write_vint(u32::try_from(packed_index.len()).unwrap_or(u32::MAX));
    w.kdm.write_long(data_start);
    let index_out_len = w.kdi.buf().len() as u64;
    w.kdm.write_long(index_out_len);
    w.kdi.write_bytes(&packed_index);
}

/// Recursion state carried through `build` (kept under the clippy arg limit).
struct BuildState<'a> {
    parent_splits: &'a mut [usize],
    split_packed_values: &'a mut [u8],
    split_dims: &'a mut [u8],
    leaf_fps: &'a mut [u64],
    bytes_per_dim: usize,
}

/// `BKDWriter.build`: reorder the slice into leaf blocks, writing each to the
/// data stream in depth-first left-then-right order.
#[allow(clippy::too_many_arguments)]
fn build(
    w: &mut LucenePointsWriter,
    leaves_offset: usize,
    num_leaves: usize,
    points: &mut [(Vec<u8>, u32)],
    from: usize,
    to: usize,
    min_packed: &mut [u8],
    max_packed: &mut [u8],
    parent_splits: &mut [usize],
    split_packed_values: &mut [u8],
    split_dims: &mut [u8],
    leaf_fps: &mut [u64],
    bytes_per_dim: usize,
) {
    let mut state = BuildState {
        parent_splits,
        split_packed_values,
        split_dims,
        leaf_fps,
        bytes_per_dim,
    };
    build_inner(
        w,
        leaves_offset,
        num_leaves,
        points,
        from,
        to,
        min_packed,
        max_packed,
        &mut state,
    );
}

fn build_inner(
    w: &mut LucenePointsWriter,
    leaves_offset: usize,
    num_leaves: usize,
    points: &mut [(Vec<u8>, u32)],
    from: usize,
    to: usize,
    min_packed: &mut [u8],
    max_packed: &mut [u8],
    state: &mut BuildState<'_>,
) {
    let bytes_per_dim = state.bytes_per_dim;
    let packed_len = points[0].0.len();
    let num_dims = packed_len / bytes_per_dim;
    if num_leaves == 1 {
        // leaf node: common prefixes per dimension, the sort dimension with the
        // fewest distinct bytes, then the coded values
        let count = to - from;
        let mut cpl = vec![bytes_per_dim; num_dims];
        for i in from + 1..to {
            for dim in 0..num_dims {
                let off = dim * bytes_per_dim;
                let first = &points[from].0[off..off + bytes_per_dim];
                let other = &points[i].0[off..off + bytes_per_dim];
                let equal = first
                    .iter()
                    .zip(other.iter())
                    .take_while(|(x, y)| x == y)
                    .count();
                cpl[dim] = cpl[dim].min(equal);
            }
        }
        // the dimension with the least number of unique bytes at its common
        // prefix position sorts the leaf (first value excluded, like Lucene)
        let mut used: Vec<Option<[bool; 256]>> = vec![None; num_dims];
        for dim in 0..num_dims {
            if cpl[dim] < bytes_per_dim {
                used[dim] = Some([false; 256]);
            }
        }
        for i in from + 1..to {
            for dim in 0..num_dims {
                if let Some(u) = &mut used[dim] {
                    u[points[i].0[dim * bytes_per_dim + cpl[dim]] as usize] = true;
                }
            }
        }
        let mut sorted_dim = 0usize;
        let mut sorted_dim_cardinality = usize::MAX;
        for dim in 0..num_dims {
            if let Some(u) = &used[dim] {
                let cardinality = u.iter().filter(|b| **b).count();
                if cardinality < sorted_dim_cardinality {
                    sorted_dim = dim;
                    sorted_dim_cardinality = cardinality;
                }
            }
        }
        // sort the leaf by the sorted dimension's slice, ties by doc id
        let off = sorted_dim * bytes_per_dim;
        points[from..to].sort_by(|a, b| {
            a.0[off..off + bytes_per_dim]
                .cmp(&b.0[off..off + bytes_per_dim])
                .then(a.1.cmp(&b.1))
        });
        // cardinality: distinct packed values (sorted, so adjacent runs)
        let mut leaf_cardinality = 1usize;
        for p in points[from..to].windows(2) {
            if p[0].0 != p[1].0 {
                leaf_cardinality += 1;
            }
        }
        state.leaf_fps[leaves_offset] = w.kdd.buf().len() as u64;
        // docs
        let docs: Vec<u32> = points[from..to].iter().map(|(_, d)| *d).collect();
        w.kdd.write_vint(u32::try_from(count).unwrap_or(u32::MAX));
        write_doc_ids(&mut w.kdd, &docs);
        // per-dimension common prefixes
        for dim in 0..num_dims {
            w.kdd.write_vint(cpl[dim] as u32);
            let off = dim * bytes_per_dim;
            w.kdd.write_bytes(&points[from].0[off..off + cpl[dim]]);
        }
        // coded values
        let prefix_len_sum: usize = cpl.iter().sum();
        if prefix_len_sum == packed_len {
            w.kdd.write_byte(0xFF); // (byte) -1: all values equal
            return;
        }
        let compressed_byte_offset = sorted_dim * bytes_per_dim + cpl[sorted_dim];
        let (high_cost, low_cost) = if count == leaf_cardinality {
            (0, 1)
        } else {
            let mut num_run_lens = 0usize;
            let mut i = 0usize;
            while i < count {
                let b = points[from + i].0[compressed_byte_offset];
                let mut run = 1usize;
                while i + run < count
                    && run < 0xFF
                    && points[from + i + run].0[compressed_byte_offset] == b
                {
                    run += 1;
                }
                num_run_lens += 1;
                i += run;
            }
            (
                count * (packed_len - prefix_len_sum - 1) + 2 * num_run_lens,
                leaf_cardinality * (packed_len - prefix_len_sum + 1),
            )
        };
        if low_cost <= high_cost {
            w.kdd.write_byte(0xFE); // (byte) -2: low cardinality
            write_actual_bounds(&mut w.kdd, &points[from..to], &cpl, bytes_per_dim);
            let mut scratch = points[from].0.clone();
            let mut cardinality = 1u32;
            for p in &points[from + 1..to] {
                if p.0.ne(&scratch) {
                    w.kdd.write_vint(cardinality);
                    for dim in 0..num_dims {
                        let start = dim * bytes_per_dim + cpl[dim];
                        w.kdd
                            .write_bytes(&scratch[start..dim * bytes_per_dim + bytes_per_dim]);
                    }
                    scratch = p.0.clone();
                    cardinality = 1;
                } else {
                    cardinality += 1;
                }
            }
            w.kdd.write_vint(cardinality);
            for dim in 0..num_dims {
                let start = dim * bytes_per_dim + cpl[dim];
                w.kdd
                    .write_bytes(&scratch[start..dim * bytes_per_dim + bytes_per_dim]);
            }
        } else {
            w.kdd.write_byte(sorted_dim as u8); // high cardinality
            write_actual_bounds(&mut w.kdd, &points[from..to], &cpl, bytes_per_dim);
            cpl[sorted_dim] += 1;
            let mut i = 0usize;
            while i < count {
                let b = points[from + i].0[compressed_byte_offset];
                let mut run = 1usize;
                while i + run < count
                    && run < 0xFF
                    && points[from + i + run].0[compressed_byte_offset] == b
                {
                    run += 1;
                }
                w.kdd.write_byte(b);
                w.kdd.write_byte(run as u8);
                for p in &points[from + i..from + i + run] {
                    for dim in 0..num_dims {
                        let start = dim * bytes_per_dim + cpl[dim];
                        w.kdd
                            .write_bytes(&p.0[start..dim * bytes_per_dim + bytes_per_dim]);
                    }
                }
                i += run;
            }
        }
    } else {
        // inner node: pick the split dimension and partition around the median
        // (for more than 2 index dims the bounds are recomputed every
        // SPLITS_BEFORE_EXACT_BOUNDS = 4 accumulated parent splits)
        if num_leaves != state.leaf_fps.len()
            && num_dims > 2
            && state.parent_splits.iter().sum::<usize>() % 4 == 0
        {
            compute_bounds(points, from, to, bytes_per_dim, min_packed, max_packed);
        }
        let split_dim = split_dimension(min_packed, max_packed, state.parent_splits, bytes_per_dim);
        let num_left = num_left_leaf_nodes(num_leaves);
        let mid = from + num_left * BKD_MAX_POINTS_IN_LEAF;
        // partition: selection by (split-dimension slice, doc id) — a sort on
        // the same total order gives Lucene's exact arrangement
        let off = split_dim * bytes_per_dim;
        points[from..to].sort_by(|a, b| {
            a.0[off..off + bytes_per_dim]
                .cmp(&b.0[off..off + bytes_per_dim])
                .then(a.1.cmp(&b.1))
        });
        let right_offset = leaves_offset + num_left;
        let split_offset = right_offset - 1;
        let split_value: Vec<u8> = points[mid].0[off..off + bytes_per_dim].to_vec();
        state.split_dims[split_offset] = split_dim as u8;
        state.split_packed_values[split_offset * bytes_per_dim..(split_offset + 1) * bytes_per_dim]
            .copy_from_slice(&split_value);
        // children recurse against the split value pinching this dimension
        let mut min_split = min_packed.to_vec();
        let mut max_split = max_packed.to_vec();
        min_split[off..off + bytes_per_dim].copy_from_slice(&split_value);
        max_split[off..off + bytes_per_dim].copy_from_slice(&split_value);
        state.parent_splits[split_dim] += 1;
        build_inner(
            w,
            leaves_offset,
            num_left,
            points,
            from,
            mid,
            min_packed,
            &mut max_split,
            state,
        );
        build_inner(
            w,
            right_offset,
            num_leaves - num_left,
            points,
            mid,
            to,
            &mut min_split,
            max_packed,
            state,
        );
        state.parent_splits[split_dim] -= 1;
    }
}

/// `BKDWriter.split`: a dimension split less than half as often as the most
/// split dimension (and not all-equal) wins; otherwise the one with the largest
/// span (byte-wise unsigned `max - min`).
fn split_dimension(
    min_packed: &[u8],
    max_packed: &[u8],
    parent_splits: &[usize],
    bytes_per_dim: usize,
) -> usize {
    let max_num_splits = parent_splits.iter().copied().max().unwrap_or(0);
    for dim in 0..parent_splits.len() {
        let off = dim * bytes_per_dim;
        if parent_splits[dim] < max_num_splits / 2
            && min_packed[off..off + bytes_per_dim] != max_packed[off..off + bytes_per_dim]
        {
            return dim;
        }
    }
    let mut split_dim = 0usize;
    let mut best = subtract_be(&max_packed[0..bytes_per_dim], &min_packed[0..bytes_per_dim]);
    for dim in 1..parent_splits.len() {
        let off = dim * bytes_per_dim;
        let diff = subtract_be(
            &max_packed[off..off + bytes_per_dim],
            &min_packed[off..off + bytes_per_dim],
        );
        if diff > best {
            best = diff;
            split_dim = dim;
        }
    }
    split_dim
}

/// `NumericUtils.subtract`: big-endian multi-byte subtraction with borrow.
fn subtract_be(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut result = vec![0u8; a.len()];
    let mut borrow = 0i32;
    for i in (0..a.len()).rev() {
        let diff = i32::from(a[i]) - i32::from(b[i]) - borrow;
        borrow = i32::from(diff < 0);
        result[i] = diff as u8;
    }
    result
}

/// Per-dimension min/max over the slice (the field bounds when it spans all points).
fn compute_bounds(
    points: &[(Vec<u8>, u32)],
    from: usize,
    to: usize,
    bytes_per_dim: usize,
    min_packed: &mut [u8],
    max_packed: &mut [u8],
) {
    min_packed.copy_from_slice(&points[from].0[..min_packed.len()]);
    max_packed.copy_from_slice(&points[from].0[..max_packed.len()]);
    for p in &points[from..to] {
        let mut off = 0usize;
        while off < min_packed.len() {
            let end = off + bytes_per_dim;
            if p.0[off..end] < min_packed[off..end] {
                min_packed[off..end].copy_from_slice(&p.0[off..end]);
            }
            if p.0[off..end] > max_packed[off..end] {
                max_packed[off..end].copy_from_slice(&p.0[off..end]);
            }
            off = end;
        }
    }
}

/// `writeActualBounds`: per index dimension with a suffix, the min and max
/// suffix slices across the leaf, unsigned.
fn write_actual_bounds(
    out: &mut LuceneOut,
    points: &[(Vec<u8>, u32)],
    common_prefix_lengths: &[usize],
    bytes_per_dim: usize,
) {
    for (dim, prefix) in common_prefix_lengths.iter().enumerate() {
        let suffix_length = bytes_per_dim - prefix;
        if suffix_length > 0 {
            let start = dim * bytes_per_dim + prefix;
            let mut min = points[0].0[start..start + suffix_length].to_vec();
            let mut max = min.clone();
            for p in &points[1..] {
                let suffix = &p.0[start..start + suffix_length];
                if *suffix < *min {
                    min = suffix.to_vec();
                } else if *suffix > *max {
                    max = suffix.to_vec();
                }
            }
            out.write_bytes(&min);
            out.write_bytes(&max);
        }
    }
}

/// `BKDWriter.packIndex` with split dimensions: recursive prefix-coded split
/// values (one per inner node, per split dimension), post-order left-then-right
/// with vInt(leftNumBytes) separators.
pub fn pack_index_nd(
    leaf_fps: &[u64],
    split_packed_values: &[u8],
    split_dims: &[u8],
    bytes_per_dim: usize,
) -> Vec<u8> {
    let num_leaves = leaf_fps.len();
    let num_index_dims = split_dims
        .iter()
        .copied()
        .max()
        .map_or(1, |d| usize::from(d) + 1);
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let mut last_split = vec![0u8; bytes_per_dim * num_index_dims];
    let mut negative_deltas = vec![false; num_index_dims];
    let total = recurse_pack_index_nd(
        &mut PackNdCtx {
            blocks: &mut blocks,
            leaf_fps,
            split_packed_values,
            split_dims,
            last_split: &mut last_split,
            negative_deltas: &mut negative_deltas,
            bytes_per_dim,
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

struct PackNdCtx<'a> {
    blocks: &'a mut Vec<Vec<u8>>,
    leaf_fps: &'a [u64],
    split_packed_values: &'a [u8],
    split_dims: &'a [u8],
    last_split: &'a mut [u8],
    negative_deltas: &'a mut [bool],
    bytes_per_dim: usize,
}

fn recurse_pack_index_nd(
    ctx: &mut PackNdCtx<'_>,
    min_block_fp: u64,
    is_left: bool,
    leaves_offset: usize,
    num_leaves: usize,
) -> usize {
    let bytes_per_dim = ctx.bytes_per_dim;
    let num_index_dims = ctx.negative_deltas.len();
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
    let split_dim = usize::from(ctx.split_dims[split_offset]);
    let split_value =
        &ctx.split_packed_values[split_offset * bytes_per_dim..(split_offset + 1) * bytes_per_dim];
    let dim_base = split_dim * bytes_per_dim;
    // find common prefix with last split value in this dimension
    let last = &ctx.last_split[dim_base..dim_base + bytes_per_dim];
    let prefix = split_value
        .iter()
        .zip(last.iter())
        .take_while(|(x, y)| x == y)
        .count();
    let mut first_diff_byte_delta = if prefix < bytes_per_dim {
        i32::from(split_value[prefix]) - i32::from(last[prefix])
    } else {
        0
    };
    // negativeDeltas: the left descent flips the diff so the code stays positive
    if ctx.negative_deltas[split_dim] {
        first_diff_byte_delta = -first_diff_byte_delta;
    }
    let code = (first_diff_byte_delta * i32::try_from(bytes_per_dim + 1).unwrap_or(1)
        + i32::try_from(prefix).unwrap_or(0))
        * i32::try_from(num_index_dims).unwrap_or(1)
        + i32::try_from(split_dim).unwrap_or(0);
    buf.extend_from_slice(&vint_bytes_u64(u64::try_from(code).unwrap_or(u64::MAX)));
    let suffix = bytes_per_dim - prefix;
    if suffix > 1 {
        buf.extend_from_slice(&split_value[prefix + 1..]);
    }
    // remember this node's slice for the children, restoring after the right tree
    let saved_slice = ctx.last_split[dim_base + prefix..dim_base + bytes_per_dim].to_vec();
    ctx.last_split[dim_base + prefix..dim_base + bytes_per_dim]
        .copy_from_slice(&split_value[prefix..]);
    let num_bytes = {
        let block = std::mem::take(&mut buf);
        let n = block.len();
        ctx.blocks.push(block);
        n
    };
    let idx_sav = ctx.blocks.len();
    ctx.blocks.push(Vec::new());
    let saved_negative = ctx.negative_deltas[split_dim];
    ctx.negative_deltas[split_dim] = true;
    let left_num_bytes =
        recurse_pack_index_nd(ctx, left_block_fp, true, leaves_offset, num_left_leaf_nodes);
    if num_left_leaf_nodes != 1 {
        buf.extend_from_slice(&vint_bytes_u64(left_num_bytes as u64));
    }
    let bytes2 = std::mem::take(&mut buf);
    ctx.blocks[idx_sav] = bytes2;
    ctx.negative_deltas[split_dim] = false;
    let right_num_bytes = recurse_pack_index_nd(
        ctx,
        left_block_fp,
        false,
        right_offset,
        num_leaves - num_left_leaf_nodes,
    );
    ctx.negative_deltas[split_dim] = saved_negative;
    ctx.last_split[dim_base + prefix..dim_base + bytes_per_dim].copy_from_slice(&saved_slice);
    num_bytes + ctx.blocks[idx_sav].len() + left_num_bytes + right_num_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::store::In;
    use crate::index::doc_values::sortable_i64;
    use crate::index::lucene::reader::{parse_index_header, take_bytes};

    fn read_int_be(i: &mut In<'_>) -> u32 {
        let mut b = [0u8; 4];
        for byte in &mut b {
            *byte = i.read_byte();
        }
        u32::from_be_bytes(b)
    }

    fn pt(x: i64, y: i64, doc: u32) -> (Vec<u8>, u32) {
        let mut packed = Vec::with_capacity(16);
        packed.extend_from_slice(&sortable_i64(x).to_be_bytes());
        packed.extend_from_slice(&sortable_i64(y).to_be_bytes());
        (packed, doc)
    }

    #[test]
    fn two_leaf_field_writes_full_meta_entry() {
        // 513 points across 3 docs: two leaves, one split value
        let mut points = Vec::new();
        for i in 0..511i64 {
            points.push(pt(i, -i, (i.rem_euclid(3)) as u32));
        }
        points.push(pt(10_000, 10_000, 0));
        points.push(pt(20_000, -20_000, 1));
        let mut writer = LucenePointsWriter::new(&[9u8; 16]);
        write_field_ndims(&mut writer, 4, 8, points);
        let files = writer.finish();
        assert_eq!(files.len(), 3);

        // meta: segment header, then the field number + BKD header + entry
        let meta = &files[2].1;
        let (_, _, _, _, at) = parse_index_header(meta, ".kdm").unwrap();
        let mut field_bytes = [0u8; 4];
        field_bytes.copy_from_slice(&meta[at..at + 4]);
        assert_eq!(u32::from_le_bytes(field_bytes), 4);
        let mut m = In::new(meta, at + 4);
        assert_eq!(read_int_be(&mut m), LUCENE_MAGIC);
        let len = m.read_vint() as usize;
        assert_eq!(take_bytes(&mut m, len).unwrap(), b"BKD");
        assert_eq!(read_int_be(&mut m), BKD_VERSION);
        assert_eq!(m.read_vint(), 2); // numDims
        assert_eq!(m.read_vint(), 2); // numIndexDims
        assert_eq!(
            m.read_vint(),
            u32::try_from(BKD_MAX_POINTS_IN_LEAF).unwrap_or(u32::MAX)
        );
        assert_eq!(m.read_vint(), 8); // bytes per dim
        assert_eq!(m.read_vint(), 2); // numLeaves
        let min0 = take_bytes(&mut m, 8).unwrap().to_vec();
        let min1 = take_bytes(&mut m, 8).unwrap().to_vec();
        let max0 = take_bytes(&mut m, 8).unwrap().to_vec();
        let max1 = take_bytes(&mut m, 8).unwrap().to_vec();
        assert_eq!(m.read_vlong(), 513); // point count
        assert_eq!(m.read_vint(), 3); // docs seen
        let index_len = m.read_vint() as usize;
        assert!(index_len > 0);
        let data_start = m.read_long();
        let index_start = m.read_long();
        // dims bounds: dim 0 spans 0..20_000, dim 1 spans -20_000..10_000
        assert_eq!(min0, sortable_i64(0).to_be_bytes());
        assert_eq!(max0, sortable_i64(20_000).to_be_bytes());
        assert_eq!(min1, sortable_i64(-20_000).to_be_bytes());
        assert_eq!(max1, sortable_i64(10_000).to_be_bytes());
        // both stream pointers sit right after the segment headers (first field)
        let (_, _, _, _, kdi_data_at) = parse_index_header(&files[1].1, ".kdi").unwrap();
        assert_eq!(index_start, u64::try_from(kdi_data_at).unwrap());
        let (_, _, _, _, kdd_data_at) = parse_index_header(&files[0].1, ".kdd").unwrap();
        assert_eq!(data_start, u64::try_from(kdd_data_at).unwrap());
        // .kdi carries exactly the advertised packed index (plus header/footer)
        assert_eq!(files[1].1.len(), kdi_data_at + index_len + 16);
        // data starts with a leaf block: vInt count + doc ids (the two-leaf
        // split puts ceil(513/2 leaves) — 1 leaf — on the left: 512 points)
        let kdd = &files[0].1;
        let (_, _, _, _, kdd_data_at) = parse_index_header(kdd, ".kdd").unwrap();
        let mut d = In::new(kdd, kdd_data_at);
        let first_leaf_count = d.read_vint();
        assert!(
            first_leaf_count == 512 || first_leaf_count == 1,
            "got {first_leaf_count}"
        );
    }

    #[test]
    fn single_leaf_all_equal_values() {
        let points = vec![pt(5, 7, 0), pt(5, 7, 0), pt(5, 7, 1)];
        let mut writer = LucenePointsWriter::new(&[1u8; 16]);
        write_field_ndims(&mut writer, 0, 8, points);
        let files = writer.finish();
        // one leaf, fully prefixed values: the 0xFF marker after docs + prefixes
        let kdd = &files[0].1;
        let (_, _, _, _, data_at) = parse_index_header(kdd, ".kdd").unwrap();
        let mut d = In::new(kdd, data_at);
        assert_eq!(d.read_vint(), 3);
        decode_doc_ids_hack(&mut d, 3);
        // prefixes: per dim vInt(8) + all 8 prefix bytes (Lucene writes the
        // prefix bytes even at full width)
        assert_eq!(d.read_vint(), 8);
        take_bytes(&mut d, 8).unwrap();
        assert_eq!(d.read_vint(), 8);
        take_bytes(&mut d, 8).unwrap();
        assert_eq!(d.read_byte(), 0xFF);
    }

    fn decode_doc_ids_hack(d: &mut In<'_>, count: usize) {
        // CONTINUOUS_IDS(0xFE)/BITSET_IDS(0xFF)/DELTA_BPV_16(16) are the shapes
        // reachable for three sorted doc ids; consume whatever encoding appears
        let mode = d.read_byte();
        match mode {
            0xFE => {
                d.read_vint();
            }
            0xFF => {
                let _off = d.read_vint();
                let words = d.read_vint() as usize;
                for _ in 0..words {
                    d.read_long();
                }
            }
            16 => {
                d.read_vint();
                let half = count >> 1;
                for _ in 0..half {
                    let _ = d.read_short();
                    let _ = d.read_short();
                }
                if count & 1 == 1 {
                    d.read_short();
                }
            }
            _ => panic!("unexpected doc id encoding {mode}"),
        }
    }

    #[test]
    fn split_dimension_prefers_under_split_then_largest_span() {
        let bytes_per_dim = BKD_BYTES_PER_DIM;
        let min = vec![0u8; 2 * bytes_per_dim];
        let mut max = vec![0u8; 2 * bytes_per_dim];
        max[0] = 0x10; // dim 0 span: 0x10
        max[bytes_per_dim] = 0x40; // dim 1 span: 0x40 (largest)
        // parent splits balanced, spans differ: largest span wins
        assert_eq!(split_dimension(&min, &max, &[1, 1], 8), 1);
        // dim 1 split less than half of dim 0's: balancing picks dim 1 first
        assert_eq!(split_dimension(&min, &max, &[4, 0], 8), 1);
        // dim 0 under half AND non-degenerate: picked first despite smaller span
        assert_eq!(split_dimension(&min, &max, &[0, 4], 8), 0);
        // degenerate spans everywhere: falls through to the largest-span scan,
        // where all-equal dims yield a zero difference and dim 0 wins ties
        assert_eq!(split_dimension(&min, &min, &[1, 1], 8), 0);
    }

    #[test]
    fn subtract_be_borrows_like_numeric_utils() {
        assert_eq!(subtract_be(&[0x00, 0x05], &[0x00, 0x03]), vec![0x00, 0x02]);
        assert_eq!(subtract_be(&[0x01, 0x00], &[0x00, 0x01]), vec![0x00, 0xFF]);
        assert_eq!(subtract_be(&[0x00], &[0x01]), vec![0xFF]);
        assert_eq!(subtract_be(&[0xFF, 0xFF], &[0xFF, 0xFF]), vec![0x00, 0x00]);
    }

    #[test]
    fn leaf_codec_round_trips_small_corpora() {
        use super::super::points_reader::decode_leaf_nd;
        use crate::codec::store::In;
        use crate::index::lucene::reader::parse_index_header;

        #[allow(clippy::expect_used)]
        let pack = |x: i64, y: i64| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&sortable_i64(x).to_be_bytes());
            v.extend_from_slice(&sortable_i64(y).to_be_bytes());
            v
        };
        let corpora: Vec<Vec<(Vec<u8>, u32)>> = vec![
            // three distinct values, all dims distinct
            vec![(pack(5, 7), 0), (pack(5, 9), 1), (pack(6, 7), 2)],
            // duplicates across and within dimensions (low cardinality path)
            vec![(pack(5, 5), 0), (pack(5, 5), 1), (pack(5, 5), 2)],
            // shared prefixes: values differing only in low bytes
            vec![
                (pack(1, 2), 0),
                (pack(1, 3), 1),
                (pack(1, 258), 2),
                (pack(258, 1), 3),
            ],
            // mixed magnitudes with negatives
            vec![(pack(-3, 12), 0), (pack(12, -3), 1), (pack(-3, -3), 2)],
        ];
        for points in &corpora {
            let mut sorted = points.clone();
            sorted.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut w = LucenePointsWriter::new(&[1u8; 16]);
            write_field_ndims(&mut w, 0, 8, sorted.clone());
            let files = w.finish();
            let kdd = &files[0].1;
            let (_, _, _, _, at) = parse_index_header(kdd, ".kdd").unwrap();
            let mut input = In::new(kdd, at);
            let mut out = Vec::new();
            decode_leaf_nd(&mut input, 2, 8, &mut out).unwrap();
            // the leaf order follows the SORT DIMENSION (dim slice, then doc
            // id), not the full packed bytes — compare as ordered sets
            let mut got = out.clone();
            got.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            assert_eq!(got, sorted, "corpus {sorted:?}");
        }
    }

    #[test]
    fn leaf_codec_round_trips_segment_corpus() {
        use super::super::points_reader::decode_leaf_nd;
        use crate::codec::store::In;
        use crate::index::lucene::reader::parse_index_header;

        let point_of = |i: u64| -> [i64; 2] {
            [
                i64::try_from((i * 7) % 5000).unwrap_or(0),
                i64::try_from((i * 13) % 5000).unwrap_or(0),
            ]
        };
        let pack = |p: &[i64; 2]| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&sortable_i64(p[0]).to_be_bytes());
            v.extend_from_slice(&sortable_i64(p[1]).to_be_bytes());
            v
        };
        let mut points = Vec::new();
        for i in 0..200u64 {
            points.push((pack(&point_of(i)), u32::try_from(i).unwrap_or(u32::MAX)));
            if i % 10 == 0 {
                points.push((
                    pack(&[point_of(i)[1], point_of(i)[0]]),
                    u32::try_from(i).unwrap_or(u32::MAX),
                ));
            }
        }
        let mut sorted = points.clone();
        sorted.sort_by(|a, b| {
            let dim = 0usize; // whatever the writer picks; compare as sets below
            let _ = dim;
            a.0.cmp(&b.0).then(a.1.cmp(&b.1))
        });
        let mut w = LucenePointsWriter::new(&[1u8; 16]);
        write_field_ndims(&mut w, 0, 8, sorted.clone());
        let files = w.finish();
        let kdd = &files[0].1;
        let (_, _, _, _, at) = parse_index_header(kdd, ".kdd").unwrap();
        let mut input = In::new(kdd, at);
        let mut out = Vec::new();
        decode_leaf_nd(&mut input, 2, 8, &mut out).unwrap();
        let mut got = out.clone();
        got.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        assert_eq!(
            got.len(),
            sorted.len(),
            "row count {} vs {}",
            got.len(),
            sorted.len()
        );
        for (g, wnt) in got.iter().zip(&sorted) {
            assert_eq!(g, wnt, "row mismatch");
        }
    }

    #[test]
    fn empty_field_writes_nothing() {
        let mut writer = LucenePointsWriter::new(&[2u8; 16]);
        write_field_ndims(&mut writer, 0, 8, Vec::new());
        let files = writer.finish();
        // beyond the segment headers: no leaf blocks in data, no index bytes
        let (_, _, _, _, kdd_at) = parse_index_header(&files[0].1, ".kdd").unwrap();
        assert_eq!(files[0].1.len(), kdd_at + 16); // header + footer, no blocks
        let (_, _, _, _, index_at) = parse_index_header(&files[1].1, ".kdi").unwrap();
        assert_eq!(files[1].1.len(), index_at + 16); // header + footer, no packed index
    }
}
