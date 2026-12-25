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

    pub fn finish(mut self, dir: &Path) -> Result<SegmentInfo> {
        let vectors = std::mem::take(&mut self.vectors);
        let Self {
            columns,
            points,
            name,
            max_doc,
            fields,
            stats,
            mut pw,
            mut tim,
            mut nrm,
            stored,
            index_sort,
            ..
        } = self;
        let vector_fields = fields.clone();
        pw.doc_out.write_bytes(&[0u8; 64]); // slack so fixed-width reads never run off the end
        write_footer(&mut pw.doc_out);
        write_footer(&mut pw.pos_out);
        write_footer(&mut tim);
        write_footer(&mut nrm);
        let stored = if let Some(s) = stored {
            s
        } else {
            let mut w = StoredFieldsWriter::new();
            for _ in 0..max_doc {
                w.add_document(std::iter::empty())?;
            }
            w
        };
        let (fdt, fdx) = stored.finish()?;
        let info = SegmentInfo {
            format_version: 6,
            name,
            max_doc,
            fields,
            stats,
            index_sort,
            files: Vec::new(),
        };
        // Unsynced: visibility comes with the .si below, durability with the writer's
        // commit() (which fsyncs pending files before publishing segments_N — the NRT
        // flush path must not pay an fsync per file).
        let write = |ext: &str, data: &[u8]| -> Result<()> {
            write_unsynced(&dir.join(format!("{}.{ext}", info.name)), data)
        };
        write("doc", &pw.doc_out.buf)?;
        write("pos", &pw.pos_out.buf)?;
        write("tim", &tim.buf)?;
        write("nrm", &nrm.buf)?;
        write("fdt", &fdt)?;
        write("fdx", &fdx)?;
        write("dvm", &doc_values::encode(&columns, max_doc)?)?;
        write("pts", &points::encode(&points, max_doc)?)?;
        if !vectors.is_empty() {
            let mut vec_out = crate::codec::store::Out::new();
            crate::index::vector::encode_all(vectors, &vector_fields, &mut vec_out);
            write("vec", &vec_out.buf)?;
        }
        write("si", &info.encode()?)?; // last: a segment is complete once its .si exists
        Ok(info)
    }
}

/// Either on-disk writer behind the one push API that flushes and merges drive:
/// the segment's files are written by `finish`, and until the Lucene reader lands
/// only the native format can be read back.
pub enum SegmentSink {
    Native(Box<SegmentWriter>),
    Lucene(Box<crate::index::lucene::LuceneSegmentWriter>),
}

impl SegmentSink {
    pub fn new(
        format: crate::index::lucene::WriteFormat,
        name: String,
        max_doc: u32,
        fields: FieldInfos,
    ) -> Self {
        match format {
            crate::index::lucene::WriteFormat::Native => {
                Self::Native(Box::new(SegmentWriter::new(name, max_doc, fields)))
            }
            crate::index::lucene::WriteFormat::Lucene104 => Self::Lucene(Box::new(
                crate::index::lucene::LuceneSegmentWriter::new(name, max_doc, fields),
            )),
        }
    }

    pub fn set_stored(&mut self, stored: StoredFieldsWriter) {
        match self {
            Self::Native(w) => w.set_stored(stored),
            Self::Lucene(w) => w.set_stored(stored),
        }
    }
    pub fn set_doc_values(&mut self, columns: Columns) {
        match self {
            Self::Native(w) => w.set_doc_values(columns),
            Self::Lucene(w) => w.set_doc_values(columns),
        }
    }
    pub fn set_points(&mut self, points: PointFields) {
        match self {
            Self::Native(w) => w.set_points(points),
            Self::Lucene(w) => w.set_points(points),
        }
    }
    pub fn set_vectors(&mut self, vectors: std::collections::BTreeMap<u32, Vec<f32>>) {
        match self {
            Self::Native(w) => w.set_vectors(vectors),
            Self::Lucene(w) => w.set_vectors(vectors),
        }
    }
    pub fn set_index_sort(&mut self, sort: Option<&[crate::search::SortField]>) {
        match self {
            Self::Native(w) => w.set_index_sort(sort),
            Self::Lucene(w) => w.set_index_sort(sort),
        }
    }
    pub fn start_field(&mut self, number: u32, norms: Option<&[u8]>) -> Result<()> {
        match self {
            Self::Native(w) => w.start_field(number, norms),
            Self::Lucene(w) => w.start_field(number, norms),
        }
    }
    #[inline]
    pub fn start_term(&mut self) {
        match self {
            Self::Native(w) => w.start_term(),
            Self::Lucene(w) => w.start_term(),
        }
    }
    #[inline]
    pub fn start_doc(&mut self, doc: u32, freq: u32) {
        match self {
            Self::Native(w) => w.start_doc(doc, freq),
            Self::Lucene(w) => w.start_doc(doc, freq),
        }
    }
    #[inline]
    pub fn add_position(&mut self, position: u32, start_offset: u32, end_offset: u32) {
        match self {
            Self::Native(w) => w.add_position(position, start_offset, end_offset),
            Self::Lucene(w) => w.add_position(position, start_offset, end_offset),
        }
    }
    #[inline]
    pub const fn finish_doc(&mut self) {
        if let Self::Native(w) = self {
            w.finish_doc();
        }
    }
    pub fn finish_term(&mut self, term: &[u8]) {
        match self {
            Self::Native(w) => w.finish_term(term),
            Self::Lucene(w) => w.finish_term(term),
        }
    }
    pub fn finish_field(&mut self) {
        match self {
            Self::Native(w) => w.finish_field(),
            Self::Lucene(w) => w.finish_field(),
        }
    }
    pub fn finish(self, dir: &Path) -> Result<SegmentInfo> {
        match self {
            Self::Native(w) => w.finish(dir),
            Self::Lucene(w) => w.finish(dir),
        }
    }
}
