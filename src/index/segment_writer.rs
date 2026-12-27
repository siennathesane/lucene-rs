//! The push API facade over the Lucene segment writer: flushes and merges drive
//! it once per posting; the segment's files are written by `finish`.

use crate::error::Result;
use crate::index::doc_values::Columns;
use crate::index::field_infos::FieldInfos;
use crate::index::points::PointFields;
use crate::index::segment::SegmentInfo;
use crate::index::stored::StoredFieldsWriter;
use std::path::Path;

/// The one on-disk writer behind the push API that flushes and merges drive:
/// the segment's files are written by `finish`.
pub struct SegmentSink {
    writer: Box<crate::index::lucene::LuceneSegmentWriter>,
}

impl SegmentSink {
    pub fn new(name: String, max_doc: u32, fields: FieldInfos) -> Self {
        Self {
            writer: Box::new(crate::index::lucene::LuceneSegmentWriter::new(
                name, max_doc, fields,
            )),
        }
    }

    pub fn set_stored(&mut self, stored: StoredFieldsWriter) {
        self.writer.set_stored(stored);
    }
    pub fn set_doc_values(&mut self, columns: Columns) {
        self.writer.set_doc_values(columns);
    }
    pub fn set_points(&mut self, points: PointFields) {
        self.writer.set_points(points);
    }
    pub fn set_points_nd(&mut self, points_nd: crate::index::points::NdPointFields) {
        self.writer.set_points_nd(points_nd);
    }
    pub fn set_vectors(&mut self, vectors: std::collections::BTreeMap<u32, Vec<f32>>) {
        self.writer.set_vectors(vectors);
    }
    pub fn set_index_sort(&mut self, sort: Option<&[crate::search::SortField]>) {
        self.writer.set_index_sort(sort);
    }
    pub fn start_field(&mut self, number: u32, norms: Option<&[u8]>) -> Result<()> {
        self.writer.start_field(number, norms)
    }
    #[inline]
    pub fn start_term(&mut self) {
        self.writer.start_term();
    }
    #[inline]
    pub fn start_doc(&mut self, doc: u32, freq: u32) {
        self.writer.start_doc(doc, freq);
    }
    #[inline]
    pub fn add_position(
        &mut self,
        position: u32,
        start_offset: u32,
        end_offset: u32,
        payload: &[u8],
    ) {
        self.writer
            .add_position(position, start_offset, end_offset, payload);
    }
    pub fn finish_term(&mut self, term: &[u8]) {
        self.writer.finish_term(term);
    }
    pub fn finish_field(&mut self) {
        self.writer.finish_field();
    }
    pub fn finish(self, dir: &Path) -> Result<SegmentInfo> {
        self.writer.finish(dir)
    }
}
