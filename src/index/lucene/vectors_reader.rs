//! Lucene99 vectors reader: the inverse of [`super::vectors`] — flat `.vec`
//! floats via `.vemf` meta and the HNSW graph from `.vex`/`.vem` (per-level
//! neighbour lists as group-varint deltas, offsets in a `DirectMonotonic`
//! table). Everything materializes into a [`crate::index::vector::VectorField`]
//! so the search stack works unchanged; graph-less fields (below Lucene's
//! tiny-segment threshold) search their flat vectors exhaustively.

#![allow(unsafe_code)]
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

use super::*;
use crate::codec::store::In;
use crate::document::VectorSim;
use crate::error::{Result, corrupt};
use crate::index::vector::VectorField;
use memmap2::Mmap;
use std::path::Path;

fn read_int_le(i: &mut In<'_>) -> u32 {
    let mut b = [0u8; 4];
    for byte in &mut b {
        *byte = i.read_byte();
    }
    u32::from_le_bytes(b)
}

fn similarity_from_ordinal(ordinal: u32) -> Result<VectorSim> {
    match ordinal {
        0 => Ok(VectorSim::Euclidean),
        1 => Ok(VectorSim::DotProduct),
        2 => Ok(VectorSim::Cosine),
        other => Err(corrupt(format!(".vemf: similarity {other}"))),
    }
}

/// The segment's vector fields, materialized at open.
pub struct LuceneVectorsReader {
    pub fields: std::collections::HashMap<u32, VectorField>,
}

impl LuceneVectorsReader {
    /// Opens `.vemf`/`.vec` (and `.vem`/`.vex` when a graph exists); a segment
    /// without vectors yields `None`.
    ///
    /// # Errors
    /// On malformed files.
    #[allow(clippy::too_many_lines)]
    pub fn open(dir: &Path, name: &str, id: &[u8; 16], suffix: &str) -> Result<Option<Self>> {
        let Some(vemf) = map_opt_file(dir, &format!("{name}_{suffix}.vemf"))? else {
            if std::env::var_os("VEC_DBG").is_some() {
                eprintln!("vectors: no vemf for {name}_{suffix}");
            }
            return Ok(None);
        };
        let Some(vec) = map_opt_file(dir, &format!("{name}_{suffix}.vec"))? else {
            return Ok(None);
        };
        verify_lucene_footer(&vemf, ".vemf")?;
        verify_lucene_footer(&vec, ".vec")?;
        let (codec, version, header_id, _, at) = parse_index_header(&vemf, ".vemf")?;
        if codec != super::vectors::FLAT_META_CODEC || version != super::vectors::FLAT_VERSION {
            return Err(corrupt(format!(".vemf: unsupported {codec} v{version}")));
        }
        if &header_id != id {
            return Err(corrupt(".vemf: segment id mismatch"));
        }
        let vec_view: &[u8] = &vec;
        let mut flat: std::collections::HashMap<u32, VectorField> =
            std::collections::HashMap::new();
        let mut meta = In::new(&vemf, at);
        loop {
            let number = read_int_le(&mut meta);
            if number == u32::MAX {
                break; // end of fields
            }
            let encoding = read_int_le(&mut meta);
            if encoding != super::vectors::FLOAT32 {
                return Err(corrupt(".vemf: only float32 vectors are readable"));
            }
            let sim = similarity_from_ordinal(read_int_le(&mut meta))?;
            let data_offset = meta.read_vlong() as usize;
            let data_length = meta.read_vlong() as usize;
            let dim = meta.read_vint() as usize;
            let count = read_int_le(&mut meta) as usize;
            let docs_offset = meta.read_long();
            let _ = meta.read_long();
            let _ = meta.read_short();
            let _ = meta.read_byte();
            // -1 (all bits set) = dense; -2 = empty, anything else a sparse
            // DISI — the crate indexes dense vectors only
            if docs_offset != u64::MAX {
                continue;
            }
            let bytes = count
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| corrupt(".vemf: vector table overflows"))?;
            let at = data_offset
                .checked_add(bytes)
                .ok_or_else(|| corrupt(".vemf: vector table overflows"))?;
            if data_length < bytes || at > vec_view.len() {
                return Err(corrupt(".vemf: vector table truncated"));
            }
            let mut vectors = Vec::with_capacity(count * dim);
            let (chunks, _tail) = vec_view[data_offset..at].as_chunks::<4>();
            for chunk in chunks {
                vectors.push(f32::from_bits(u32::from_le_bytes(*chunk)));
            }
            flat.insert(
                number,
                VectorField {
                    dim,
                    sim,
                    vectors,
                    levels: Vec::new(),
                    // no graph: VectorField::search falls back to the flat vectors
                    entry: u32::MAX,
                },
            );
        }

        // the graph, when the segment carried one
        if let (Some(vem), Some(vex)) = (
            map_opt_file(dir, &format!("{name}_{suffix}.vem"))?,
            map_opt_file(dir, &format!("{name}_{suffix}.vex"))?,
        ) {
            verify_lucene_footer(&vem, ".vem")?;
            verify_lucene_footer(&vex, ".vex")?;
            let (codec, version, header_id, _, at) = parse_index_header(&vem, ".vem")?;
            if codec != super::vectors::GRAPH_META_CODEC || version != super::vectors::GRAPH_VERSION
            {
                return Err(corrupt(format!(".vem: unsupported {codec} v{version}")));
            }
            if &header_id != id {
                return Err(corrupt(".vem: segment id mismatch"));
            }
            let vex_bytes: &[u8] = &vex;
            let mut meta = In::new(&vem, at);
            loop {
                let number = read_int_le(&mut meta);
                if number == u32::MAX {
                    break;
                }
                let _encoding = read_int_le(&mut meta);
                let _sim = read_int_le(&mut meta);
                let index_offset = meta.read_vlong() as usize;
                let index_length = meta.read_vlong() as usize;
                let _dim = meta.read_vint();
                let count = read_int_le(&mut meta) as usize;
                let _max_connections = meta.read_vint();
                let num_levels = meta.read_vint() as usize;
                if num_levels == 0 {
                    continue; // graph-less field (below the tiny-segment threshold)
                }
                let Some(field) = flat.get_mut(&number) else {
                    return Err(corrupt(".vem: graph for an unknown field"));
                };
                // per level above the first: the node ordinals, delta coded
                let mut level_nodes: Vec<Vec<u32>> = vec![(0..count as u32).collect()];
                for _ in 1..num_levels {
                    let nodes = meta.read_vint() as usize;
                    let mut list = Vec::with_capacity(nodes);
                    let mut previous = 0u32;
                    for _ in 0..nodes {
                        previous = previous.wrapping_add(meta.read_vint());
                        list.push(previous);
                    }
                    level_nodes.push(list);
                }
                // the offsets table: start offset of every node's neighbour bytes
                // (levels concatenated), relative to `index_offset`
                let table_at = meta.read_long() as usize;
                let shift = meta.read_vint();
                let total_nodes: usize = level_nodes.iter().map(Vec::len).sum();
                let blocks = total_nodes.div_ceil(1usize << shift);
                let mut mins = Vec::with_capacity(blocks);
                let mut avgs = Vec::with_capacity(blocks);
                let mut offs = Vec::with_capacity(blocks);
                let mut bits = Vec::with_capacity(blocks);
                for _ in 0..blocks {
                    mins.push(i64::from_le_bytes(
                        <[u8; 8]>::try_from(take_bytes(&mut meta, 8)?)
                            .map_err(|_| corrupt(".vem: table meta"))?,
                    ));
                    avgs.push(f32::from_bits(read_int_le(&mut meta)));
                    offs.push(u64::from_le_bytes(
                        <[u8; 8]>::try_from(take_bytes(&mut meta, 8)?)
                            .map_err(|_| corrupt(".vem: table meta"))?,
                    ));
                    bits.push(meta.read_byte());
                }
                let _offsets_len = meta.read_long();
                let start = |j: usize| -> Result<u64> {
                    let block = j >> shift;
                    let in_block = j & ((1usize << shift) - 1);
                    let packed = if bits[block] == 0 {
                        0u64
                    } else {
                        super::dv_reader::read_direct_bits(
                            vex_bytes,
                            table_at + usize::try_from(offs[block]).unwrap_or(0),
                            in_block,
                            u32::from(bits[block]),
                        )?
                    };
                    Ok(u64::try_from(
                        mins[block] + (avgs[block] * in_block as f32) as i64 + packed as i64,
                    )
                    .unwrap_or(0))
                };
                let mut levels: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(num_levels);
                let mut j = 0usize;
                for nodes in &level_nodes {
                    let mut layer: Vec<Vec<(u32, f32)>> = vec![Vec::new(); count];
                    for &node in nodes {
                        let from = usize::try_from(start(j)?).unwrap_or(0);
                        let to = if j + 1 < total_nodes {
                            usize::try_from(start(j + 1)?).unwrap_or(from)
                        } else {
                            index_offset + index_length
                        };
                        j += 1;
                        // the offsets are relative to the graph data start
                        let from = index_offset + from;
                        let to = (index_offset + to).min(vex_bytes.len());
                        let bytes = vex_bytes
                            .get(from..to)
                            .ok_or_else(|| corrupt(".vex: neighbour bytes"))?;
                        let mut input = In::new(bytes, 0);
                        let n = input.read_vint() as usize;
                        let mut deltas = vec![0i32; n];
                        input.read_group_vints(&mut deltas, n);
                        let mut neighbours: Vec<(u32, f32)> = Vec::with_capacity(n);
                        let mut id = deltas.first().copied().unwrap_or(0);
                        neighbours.push((u32::try_from(id).unwrap_or(0), 0.0));
                        for &delta in deltas.iter().skip(1) {
                            id += delta;
                            neighbours.push((u32::try_from(id).unwrap_or(0), 0.0));
                        }
                        if let Some(slot) =
                            layer.get_mut(usize::try_from(node).unwrap_or(usize::MAX))
                        {
                            *slot = neighbours;
                        }
                    }
                    levels.push(layer);
                }
                field.levels = levels;
                // the entry point is a top-level node; search descends from it
                field.entry = level_nodes
                    .last()
                    .and_then(|level| level.last().copied())
                    .unwrap_or(count as u32);
            }
        }
        Ok(Some(Self { fields: flat }))
    }

    /// The field's vectors, if the segment indexes any.
    #[must_use]
    pub fn field(&self, number: u32) -> Option<&VectorField> {
        self.fields.get(&number)
    }
}

fn map_opt_file(dir: &Path, file: &str) -> Result<Option<Mmap>> {
    match std::fs::File::open(dir.join(file)) {
        // SAFETY: index files are written once and never modified in place.
        Ok(f) => Ok(Some(unsafe { Mmap::map(&f)? })),
        Err(_) => Ok(None),
    }
}
