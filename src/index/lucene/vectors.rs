//! Lucene99 vectors for dense f32 fields: flat storage (`.vec` data + `.vemf`
//! meta, `Lucene99FlatVectorsFormat`) and the HNSW graph over it (`.vex` index +
//! `.vem` meta, `Lucene99HnswVectorsFormat`).
//!
//! The graph is built by the crate's `HnswBuilder` and only its shape is written:
//! per level, each node's neighbours as sorted, de-duplicated, delta-coded group
//! varints, then a `DirectMonotonic` table of the nodes' start offsets. Below
//! Lucene's tiny-segment threshold no graph is written and the reader searches
//! the flat vectors exhaustively.

use super::{
    DirectMonotonic, Error, LuceneOut, Result, SegmentFile, index_header, write_group_vints,
};
use crate::document::VectorSim;
use crate::index::vector::{DEFAULT_M, build_graph};

/// The format's SPI name (`PerFieldKnnVectorsFormat.format` attribute value); the
/// files are suffixed `_X_Lucene99HnswVectorsFormat_0.*`.
pub const VECTORS_FORMAT: &str = "Lucene99HnswVectorsFormat";
/// `Lucene99HnswVectorsFormat.HNSW_GRAPH_THRESHOLD`: segments whose expected search
/// effort stays below it get no graph.
const GRAPH_THRESHOLD: f64 = 100.0;
pub const FLAT_DATA_CODEC: &str = "Lucene99FlatVectorsFormatData";
pub const FLAT_META_CODEC: &str = "Lucene99FlatVectorsFormatMeta";
pub const GRAPH_INDEX_CODEC: &str = "Lucene99HnswVectorsFormatIndex";
pub const GRAPH_META_CODEC: &str = "Lucene99HnswVectorsFormatMeta";
pub const FLAT_VERSION: u32 = 0;
pub const GRAPH_VERSION: u32 = 1;
/// `VectorEncoding.FLOAT32`.
pub const FLOAT32: u32 = 1;
/// `DirectMonotonicWriter` block shift of both formats.
const OFFSET_BLOCK_SHIFT: u32 = 16;

/// The file-name suffix of the per-field vector format:
/// `Lucene99HnswVectorsFormat_<group>`.
#[must_use]
pub fn vectors_suffix(group: u32) -> String {
    format!("{VECTORS_FORMAT}_{group}")
}

/// `Lucene99HnswVectorsReader.SIMILARITY_FUNCTIONS` order.
#[must_use]
pub const fn similarity_ordinal(sim: VectorSim) -> u32 {
    match sim {
        VectorSim::Euclidean => 0,
        VectorSim::DotProduct => 1,
        VectorSim::Cosine => 2,
    }
}

/// `Lucene99HnswVectorsWriter.shouldCreateGraph` at the default threshold.
#[must_use]
fn builds_graph(count: usize) -> bool {
    if count == 0 {
        return false;
    }
    let count = u32::try_from(count).unwrap_or(u32::MAX);
    let expected = f64::from(count).ln() * GRAPH_THRESHOLD;
    expected > 0.0 && f64::from(count) > expected
}

pub struct LuceneVectorsWriter {
    /// HNSW group writers include the graph (`.vex`/`.vem`); the raw float
    /// delegate of the quantized format is flat-only (`Lucene99FlatVectorsFormat`).
    pub graph: bool,
    pub vec: LuceneOut,
    pub vemf: LuceneOut,
    pub vex: LuceneOut,
    pub vem: LuceneOut,
}

impl LuceneVectorsWriter {
    pub fn new(id: &[u8; 16], suffix: &str) -> Self {
        let mut vec = LuceneOut::new();
        index_header(&mut vec, FLAT_DATA_CODEC, FLAT_VERSION, id, suffix);
        let mut vemf = LuceneOut::new();
        index_header(&mut vemf, FLAT_META_CODEC, FLAT_VERSION, id, suffix);
        let mut vex = LuceneOut::new();
        index_header(&mut vex, GRAPH_INDEX_CODEC, GRAPH_VERSION, id, suffix);
        let mut vem = LuceneOut::new();
        index_header(&mut vem, GRAPH_META_CODEC, GRAPH_VERSION, id, suffix);
        Self {
            graph: true,
            vec,
            vemf,
            vex,
            vem,
        }
    }

    /// Writes one dense field: `vectors` holds `dim`-wide rows in document order.
    ///
    /// # Errors
    ///
    /// When the rows do not cover `max_doc` documents (the crate only indexes dense
    /// vectors, so a sparse field is a caller bug).
    pub fn add_field(
        &mut self,
        number: u32,
        sim: VectorSim,
        dim: u32,
        max_doc: u32,
        vectors: &[f32],
    ) -> Result<()> {
        let dim = usize::try_from(dim).unwrap_or(usize::MAX);
        let count = vectors.len() / dim.max(1);
        if count != usize::try_from(max_doc).unwrap_or(usize::MAX) {
            return Err(Error::IllegalArgument(format!(
                "vector field {number} must have a value for every document"
            )));
        }
        let ordinal = similarity_ordinal(sim);
        self.write_flat(number, ordinal, dim, count, vectors);
        if self.graph {
            self.write_graph(number, sim, ordinal, dim, count, vectors);
        }
        Ok(())
    }

    /// `Lucene99FlatVectorsWriter.writeField` + `OrdToDocDISIReaderConfiguration
    /// .writeStoredMeta` for the dense and empty cases.
    fn write_flat(&mut self, number: u32, sim: u32, dim: usize, count: usize, vectors: &[f32]) {
        // float vectors are aligned to 64 bytes
        while !self.vec.buf().len().is_multiple_of(64) {
            self.vec.write_byte(0);
        }
        let data_offset = self.vec.buf().len();
        for v in vectors {
            self.vec.write_int(v.to_bits());
        }
        let data_length = self.vec.buf().len() - data_offset;

        let meta = &mut self.vemf;
        meta.write_int(number);
        meta.write_int(FLOAT32);
        meta.write_int(sim);
        meta.write_vlong(u64::try_from(data_offset).unwrap_or(u64::MAX));
        meta.write_vlong(u64::try_from(data_length).unwrap_or(u64::MAX));
        meta.write_vint(u32::try_from(dim).unwrap_or(u32::MAX));
        meta.write_int(u32::try_from(count).unwrap_or(u32::MAX));
        // docsWithFieldOffset: -2 empty, -1 dense; then no length, jump table or rank
        meta.write_long(if count == 0 {
            -2i64 as u64
        } else {
            -1i64 as u64
        });
        meta.write_long(0);
        meta.write_short(u16::MAX);
        meta.write_byte(0xFF);
    }

    /// `Lucene99HnswVectorsWriter.writeField`: the graph's adjacency into `.vex`,
    /// its per-level node lists and the offsets table into `.vem`.
    fn write_graph(
        &mut self,
        number: u32,
        sim: VectorSim,
        ordinal: u32,
        dim: usize,
        count: usize,
        vectors: &[f32],
    ) {
        let index_offset = self.vex.buf().len();
        let graph = builds_graph(count).then(|| {
            let mut own = vectors.to_vec();
            own.truncate(count * dim);
            build_graph(own, dim, sim)
        });
        let mut level_offsets: Vec<Vec<i64>> = Vec::new();
        let mut level_nodes: Vec<Vec<u32>> = Vec::new();
        let num_levels = graph.as_ref().map_or(0, |(g, _)| g.levels.len());
        if let Some((graph, node_levels)) = &graph {
            for (level, layer) in graph.levels.iter().enumerate() {
                let nodes: Vec<usize> = (0..count)
                    .filter(|&node| level == 0 || usize::from(node_levels[node]) >= level)
                    .collect();
                let mut offsets = Vec::with_capacity(nodes.len());
                for node in &nodes {
                    let start = self.vex.buf().len();
                    let edges: &[(u32, f32)] = layer.get(*node).map_or(&[], Vec::as_slice);
                    let mut neighbours: Vec<i32> = edges
                        .iter()
                        .map(|&(n, _)| i32::try_from(n).unwrap_or(i32::MAX))
                        .collect();
                    neighbours.sort_unstable();
                    neighbours.dedup();
                    // first id, then differences
                    let mut previous = 0i32;
                    let deltas: Vec<i32> = neighbours
                        .iter()
                        .enumerate()
                        .map(|(i, &n)| {
                            let delta = if i == 0 { n } else { n - previous };
                            previous = n;
                            delta
                        })
                        .collect();
                    self.vex
                        .write_vint(u32::try_from(deltas.len()).unwrap_or(u32::MAX));
                    write_group_vints(&mut self.vex, &deltas);
                    offsets.push(i64::try_from(self.vex.buf().len() - start).unwrap_or(i64::MAX));
                }
                level_offsets.push(offsets);
                level_nodes.push(
                    nodes
                        .iter()
                        .map(|&node| u32::try_from(node).unwrap_or(u32::MAX))
                        .collect(),
                );
            }
        }
        let index_length = self.vex.buf().len() - index_offset;

        let meta = &mut self.vem;
        meta.write_int(number);
        meta.write_int(FLOAT32);
        meta.write_int(ordinal);
        meta.write_vlong(u64::try_from(index_offset).unwrap_or(u64::MAX));
        meta.write_vlong(u64::try_from(index_length).unwrap_or(u64::MAX));
        meta.write_vint(u32::try_from(dim).unwrap_or(u32::MAX));
        meta.write_int(u32::try_from(count).unwrap_or(u32::MAX));
        meta.write_vint(DEFAULT_M);
        if graph.is_none() {
            meta.write_vint(0); // numLevels: no graph
            return;
        }
        meta.write_vint(u32::try_from(num_levels).unwrap_or(u32::MAX));
        for nodes in level_nodes.iter().skip(1) {
            meta.write_vint(u32::try_from(nodes.len()).unwrap_or(u32::MAX));
            // level 0 nodes are implicit; higher levels list their nodes as deltas
            let mut previous = 0u32;
            for &node in nodes {
                meta.write_vint(node - previous);
                previous = node;
            }
        }
        // the cumulative start offsets of every node, level by level
        let mut values = Vec::new();
        let mut cumulative = 0i64;
        for offsets in &level_offsets {
            for &len in offsets {
                values.push(cumulative);
                cumulative = cumulative.saturating_add(len);
            }
        }
        let start = self.vex.buf().len();
        meta.write_long(u64::try_from(start).unwrap_or(u64::MAX));
        meta.write_vint(OFFSET_BLOCK_SHIFT);
        DirectMonotonic {
            values,
            block_shift: OFFSET_BLOCK_SHIFT,
        }
        .write(meta, &mut self.vex);
        meta.write_long(u64::try_from(self.vex.buf().len() - start).unwrap_or(u64::MAX));
    }

    /// End-of-fields markers and footers; the `(extension, bytes)` images.
    #[must_use]
    pub fn finish(mut self) -> Vec<SegmentFile> {
        self.vemf.write_int(u32::MAX);
        self.vemf.footer();
        self.vec.footer();
        let mut files = vec![
            (".vec".to_string(), self.vec.buf().to_vec()),
            (".vemf".to_string(), self.vemf.buf().to_vec()),
        ];
        if self.graph {
            self.vem.write_int(u32::MAX);
            self.vem.footer();
            self.vex.footer();
            files.push((".vem".to_string(), self.vem.buf().to_vec()));
            files.push((".vex".to_string(), self.vex.buf().to_vec()));
        }
        files
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::store::In;

    /// A deterministic pseudo-random sample in [-0.5, 0.5).
    fn sample(i: usize) -> f32 {
        let x = i.wrapping_mul(2_654_435_761) >> 7;
        f32::from(u16::try_from(x & 0xFFFF).unwrap_or(0)) / 65536.0 - 0.5
    }

    /// Skips the index header of `data`: magic, codec name, version, id, suffix.
    fn after_header(data: &[u8]) -> usize {
        let len = usize::from(data[4]);
        let suffix = usize::from(data[5 + len + 4 + 16]);
        5 + len + 4 + 16 + 1 + suffix
    }

    fn int(input: &mut In<'_>) -> u32 {
        let mut bytes = [0u8; 4];
        for b in &mut bytes {
            *b = input.read_byte();
        }
        u32::from_le_bytes(bytes)
    }

    /// Writes `count` distinct 4-dimensional vectors for field 7.
    fn write(count: usize) -> (Vec<f32>, Vec<SegmentFile>) {
        let vectors: Vec<f32> = (0..count * 4).map(sample).collect();
        let id = [3u8; 16];
        let mut writer = LuceneVectorsWriter::new(&id, "Lucene99HnswVectorsFormat_0");
        writer
            .add_field(7, VectorSim::Euclidean, 4, count as u32, &vectors)
            .unwrap();
        (vectors, writer.finish())
    }

    fn image(files: &[SegmentFile], ext: &str) -> Vec<u8> {
        files
            .iter()
            .find(|(e, _)| e == ext)
            .map_or(&[][..], |(_, bytes)| bytes.as_slice())
            .to_vec()
    }

    #[test]
    fn tiny_segment_has_no_graph() {
        let (vectors, files) = write(10);
        assert_eq!(
            files
                .iter()
                .map(|(ext, _)| ext.as_str())
                .collect::<Vec<_>>(),
            [".vec", ".vemf", ".vem", ".vex"]
        );
        // float vectors start on the next 64-byte boundary: the header is padded
        // with zeros, then the samples follow little-endian
        let vec = image(&files, ".vec");
        let header = after_header(&vec);
        let aligned = header.div_ceil(64) * 64;
        assert!(header < aligned);
        assert!(vec[header..aligned].iter().all(|&byte| byte == 0));
        let samples: Vec<u8> = vectors
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        assert_eq!(&vec[aligned..aligned + samples.len()], samples.as_slice());
        assert_eq!(vec.len(), aligned + samples.len() + 16); // footer

        let vemf = image(&files, ".vemf");
        let mut meta = In::new(&vemf, after_header(&vemf));
        assert_eq!(int(&mut meta), 7); // field number
        assert_eq!(int(&mut meta), FLOAT32);
        assert_eq!(int(&mut meta), 0); // EUCLIDEAN
        assert_eq!(meta.read_vlong(), u64::try_from(aligned).unwrap()); // data offset
        assert_eq!(meta.read_vlong(), 10 * 4 * 4);
        assert_eq!(meta.read_vint(), 4); // dimension
        assert_eq!(int(&mut meta), 10); // documents with a value
        assert_eq!(meta.read_long(), -1i64 as u64); // dense
        assert_eq!(meta.read_long(), 0);
        assert_eq!(meta.read_short(), -1i16);
        assert_eq!(meta.read_byte(), 0xFF);

        let vem = image(&files, ".vem");
        let mut graph = In::new(&vem, after_header(&vem));
        assert_eq!(int(&mut graph), 7);
        assert_eq!(int(&mut graph), FLOAT32);
        assert_eq!(int(&mut graph), 0);
        let offset = graph.read_vlong();
        let length = graph.read_vlong();
        assert_eq!(graph.read_vint(), 4);
        assert_eq!(int(&mut graph), 10);
        assert_eq!(graph.read_vint(), DEFAULT_M);
        assert_eq!(graph.read_vint(), 0); // levels: no graph for a tiny segment
        let vex = image(&files, ".vex");
        // no graph bytes: the index holds only its header and footer (only the
        // meta files carry the end-of-fields marker)
        assert_eq!(offset, u64::try_from(after_header(&vex)).unwrap());
        assert_eq!(length, 0);
        assert_eq!(vex.len(), after_header(&vex) + 16);
    }

    #[test]
    fn graph_segment_writes_levels() {
        let count = 800usize;
        let (_, files) = write(count);
        let vem = image(&files, ".vem");
        let mut graph = In::new(&vem, after_header(&vem));
        let _ = int(&mut graph);
        let _ = int(&mut graph);
        let _ = int(&mut graph);
        let offset = graph.read_vlong();
        let length = graph.read_vlong();
        assert_eq!(graph.read_vint(), 4);
        assert_eq!(int(&mut graph), count as u32);
        assert_eq!(graph.read_vint(), DEFAULT_M);
        let levels = graph.read_vint();
        assert!((1..=4).contains(&levels), "levels {levels}");
        assert!(length > 0);
        // every level above the first lists its nodes as ascending deltas
        let mut previous_total = count as u32;
        for _ in 1..levels {
            let nodes = graph.read_vint();
            assert!(nodes > 0 && nodes < previous_total);
            previous_total = nodes;
            let mut previous = 0u32;
            for _ in 0..nodes {
                previous += graph.read_vint();
                assert!(previous < count as u32);
            }
        }
        // the offsets table follows: its data position in .vex, the block shift
        // and the table's length (the file ends with its 16-byte footer)
        let vex = image(&files, ".vex");
        let table_at = graph.read_long();
        let data_end = u64::try_from(vex.len() - 16).unwrap();
        assert!(offset < table_at && table_at < data_end);
        assert_eq!(graph.read_vint(), OFFSET_BLOCK_SHIFT);
        // the monotonic table's per-block meta: min, average increment, data
        // offset, bits
        let blocks = count.div_ceil(1 << OFFSET_BLOCK_SHIFT);
        for _ in 0..blocks {
            let _min = graph.read_long();
            let _avg = int(&mut graph);
            let _offset = graph.read_long();
            let _bits = graph.read_byte();
        }
        assert_eq!(graph.read_long(), data_end - table_at);
        assert_eq!(int(&mut graph), u32::MAX); // end of fields
    }
}
