//! In-memory inversion of buffered documents (Lucene's `DocumentsWriterPerThread` +
//! `IndexingChain`), flushed as one segment.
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

use crate::analysis::Analyzer;
use crate::codec::store::In;
use crate::document::{Document, FieldValue};
use crate::error::{Error, Result};
use crate::index::doc_values::{Columns, DvKey, SortValue, compare_keys};
use crate::index::field_infos::FieldInfos;
use crate::index::points::{Point, PointFields};
use crate::index::segment::SegmentInfo;
use crate::index::segment_writer::SegmentSink;
use crate::index::stored::StoredFieldsWriter;
use crate::search::{Selector, SortField};
use crate::sim::int_to_byte4;
use rustc_hash::FxHashMap;
use std::path::Path;

struct TermBuf {
    last_doc: i32,
    /// Per doc: vInt(docDelta) [vInt(freq)] [freq x (vInt(positionDelta)
    /// [vInt(startDelta) vInt(endDelta)] [vInt(payloadIdx)])]
    buf: Vec<u8>,
}

#[allow(clippy::struct_excessive_bools)] // mirrors the index options of the field
struct FieldBuffer {
    has_freqs: bool,
    has_positions: bool,
    has_offsets: bool,
    has_norms: bool,
    has_payloads: bool,
    ids: FxHashMap<Box<[u8]>, u32>,
    terms: Vec<TermBuf>,
    norms: Vec<u8>,
    /// The field's distinct payloads; postings reference them by index.
    payloads: Vec<Vec<u8>>,
}

/// One field of the document being inverted.
#[derive(Default)]
struct FieldAcc {
    number: u32,
    // (term id, position, start offset, end offset, payload index into the field's
    // payload table)
    pairs: Vec<(u32, u32, u32, u32, u32)>,
    length: u32,
    position: i64,
}

/// Adapts analyzer tokens into a field accumulator (term ids, positions, offsets).
struct AccSink<'a> {
    fb: &'a mut FieldBuffer,
    acc: &'a mut FieldAcc,
    bytes_used: &'a mut usize,
    want_offsets: bool,
    /// The document's per-token payloads in token order (empty when the field has
    /// none).
    payloads: std::slice::Iter<'a, Vec<u8>>,
}

impl crate::analysis::AnalyzerSink for AccSink<'_> {
    fn token(&mut self, term: &str, inc: u32, start: u32, end: u32) {
        self.acc.position += i64::from(inc);
        if inc > 0 {
            self.acc.length += 1; // discountOverlaps: stacked tokens don't add length
        }
        let id = self
            .fb
            .ids
            .get(term.as_bytes())
            .copied()
            .unwrap_or_else(|| {
                let id = self.fb.terms.len() as u32;
                self.fb.ids.insert(term.as_bytes().into(), id);
                self.fb.terms.push(TermBuf {
                    last_doc: -1,
                    buf: Vec::new(),
                });
                *self.bytes_used += term.len() + 64;
                id
            });
        let (start, end) = if self.want_offsets {
            (start, end)
        } else {
            (0, 0)
        };
        let pos = self.acc.position.max(0) as u32;
        let payload_idx = self.payloads.next().map_or(u32::MAX, |p| {
            let idx = self.fb.payloads.len() as u32;
            self.fb.payloads.push(p.clone());
            idx
        });
        self.acc.pairs.push((id, pos, start, end, payload_idx));
    }
}

pub struct DocumentsBuffer {
    columns: Columns,
    points: PointFields,
    points_nd: crate::index::points::NdPointFields,
    vectors: std::collections::BTreeMap<u32, Vec<f32>>,
    fields: Vec<Option<FieldBuffer>>,
    stored: StoredFieldsWriter,
    pub max_doc: u32,
    bytes_used: usize,
    accs: Vec<FieldAcc>,
}

#[inline]
fn push_vint(buf: &mut Vec<u8>, mut v: u32) {
    while v & !0x7F != 0 {
        buf.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
    buf.push(v as u8);
}

/// Checks every field and returns its number, so a bad document leaves no partial state.
pub fn validate(doc: &Document, infos: &mut FieldInfos) -> Result<Vec<u32>> {
    doc.fields()
        .iter()
        .map(|f| {
            if let Some(kind) = f.field_type.doc_values {
                // Multi-valued doc values are fine: repeated fields of one document append
                // to the same column; types must agree (enforced by `get_or_add` too).
                SortValue::from_field(&f.value, kind)?;
            }
            if let Some(kind) = f.field_type.point_kind {
                let ok = if f.field_type.point_dims > 1 {
                    crate::index::points::nd_point_dims(
                        &f.value,
                        usize::try_from(f.field_type.point_num_bytes).unwrap_or(0),
                    )
                    .is_some_and(|dims| u32::try_from(dims) == Ok(f.field_type.point_dims))
                } else {
                    crate::index::points::point_bits(kind, &f.value).is_some()
                };
                if !ok {
                    return Err(Error::IllegalArgument(format!(
                        "point value has the wrong type or is not finite: {}",
                        f.name
                    )));
                }
            }
            if f.field_type.is_indexed() && f.value.as_str().is_none() {
                return Err(Error::IllegalArgument(format!(
                    "field \"{}\": only text values can be indexed",
                    f.name
                )));
            }
            if let Some((dim, _)) = f.field_type.vector {
                let ok = matches!(&f.value, crate::document::FieldValue::Bytes(bytes)
                    if bytes.len() % 4 == 0
                        && bytes.len() / 4 == usize::try_from(dim).unwrap_or(usize::MAX)
                        && crate::document::f32_from_bytes(bytes).iter().all(|v| v.is_finite()));
                if !ok {
                    return Err(Error::IllegalArgument(format!(
                        "vector value has the wrong dimension or non-finite components: {}",
                        f.name
                    )));
                }
                if f.field_type.stored {
                    return Err(Error::IllegalArgument(format!(
                        "vector field cannot be stored: {}",
                        f.name
                    )));
                }
            }
            if !f.field_type.is_indexed()
                && !f.field_type.stored
                && f.field_type.doc_values.is_none()
                && f.field_type.point_kind.is_none()
                && f.field_type.vector.is_none()
            {
                return Err(Error::IllegalArgument(format!(
                    "field \"{}\" is neither indexed nor stored",
                    f.name
                )));
            }
            infos.get_or_add(&f.name, f.field_type)
        })
        .collect()
}

/// Decodes each field's native postings chains into Lucene term states: docs,
/// freqs and (when present) positions/offsets stream into the shared postings
/// writer; terms come back in dictionary order.
fn encode_lucene_postings(
    postings: &mut crate::index::lucene_writer::LucenePostingsWriter,
    fields: &[Option<FieldBuffer>],
) -> FieldTerms {
    let mut field_terms: FieldTerms = Vec::new();
    for (field_number, field_buffer) in fields.iter().enumerate() {
        let Some(fb) = field_buffer else { continue };
        postings.set_field(crate::index::lucene_writer::FieldModes {
            freqs: fb.has_freqs,
            positions: fb.has_positions,
            offsets: fb.has_offsets,
            norms: fb.has_norms,
        });
        let mut order: Vec<(Box<[u8]>, u32)> =
            fb.ids.iter().map(|(k, v)| (k.clone(), *v)).collect();
        order.sort_by(|a, b| a.0.cmp(&b.0));
        let mut rows: Vec<(Vec<u8>, crate::index::lucene_writer::TermMeta)> = Vec::new();
        for (term, term_slot) in order {
            let tb = &fb.terms[term_slot as usize];
            // native chains are interleaved per doc: delta, freq, positions...
            let mut input = crate::codec::store::In::new(&tb.buf, 0);
            let mut docs: Vec<u32> = Vec::new();
            let mut freqs: Vec<u32> = Vec::new();
            let mut positions: Vec<Vec<u32>> = Vec::new();
            let mut offsets: Vec<Vec<(u32, u32)>> = Vec::new();
            let mut doc: i64 = -1;
            while input.pos < tb.buf.len() {
                doc += i64::from(input.read_vint());
                docs.push(u32::try_from(doc).unwrap_or(u32::MAX));
                let freq = if fb.has_freqs { input.read_vint() } else { 1 };
                freqs.push(freq);
                if fb.has_positions {
                    // native chains delta from 0 (Lucene's own chains use -1)
                    let mut pos: Vec<u32> = Vec::with_capacity(freq as usize);
                    let mut offs: Vec<(u32, u32)> = Vec::with_capacity(freq as usize);
                    let mut p: i64 = 0;
                    let mut s_start: i64 = 0;
                    for _ in 0..freq {
                        p += i64::from(input.read_vint());
                        pos.push(u32::try_from(p).unwrap_or(u32::MAX));
                        if fb.has_offsets {
                            s_start += i64::from(input.read_vint());
                            let start = u32::try_from(s_start).unwrap_or(u32::MAX);
                            let len = u64::from(input.read_vint());
                            offs.push((start, start + u32::try_from(len).unwrap_or(u32::MAX)));
                        }
                    }
                    positions.push(pos);
                    offsets.push(offs);
                }
            }
            postings.start_term();
            if fb.has_positions {
                for ((d, f), (pos, offs)) in
                    docs.iter().zip(&freqs).zip(positions.iter().zip(&offsets))
                {
                    let norm = fb.norms.get(*d as usize).copied().unwrap_or(1);
                    postings.write_doc(*d, *f, norm);
                    if fb.has_offsets {
                        for (p, (start, end)) in pos.iter().zip(offs) {
                            postings.write_position(*p, *start, *end);
                        }
                    } else {
                        for p in pos {
                            postings.write_position(*p, 0, 0);
                        }
                    }
                }
            } else {
                for (d, f) in docs.iter().zip(&freqs) {
                    let norm = fb.norms.get(*d as usize).copied().unwrap_or(1);
                    postings.write_doc(*d, *f, norm);
                }
            }
            let df = u32::try_from(docs.len()).unwrap_or(0);
            let ttf = if fb.has_freqs {
                freqs.iter().map(|f| u64::from(*f)).sum()
            } else {
                u64::from(df)
            };
            rows.push((term.to_vec(), postings.finish_term(df, ttf)));
        }
        field_terms.push((u32::try_from(field_number).unwrap_or(u32::MAX), rows));
    }
    field_terms
}

/// Writes the Lucene90 norms files for every normed field.
fn write_lucene_norms(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    max_doc: u32,
    fields: &[Option<FieldBuffer>],
    infos: &FieldInfos,
) -> Result<()> {
    let normed: Vec<(u32, Vec<u8>)> = infos
        .iter()
        .filter(|f| f.has_norms)
        .map(|f| {
            let mut dense = fields
                .get(f.number as usize)
                .and_then(Option::as_ref)
                .map(|fb| fb.norms.clone())
                .unwrap_or_default();
            dense.resize(max_doc as usize, 1);
            (f.number, dense)
        })
        .collect();
    if normed.is_empty() {
        return Ok(());
    }
    let mut norms_writer = crate::index::lucene_writer::LuceneNormsWriter::new(id);
    for (number, norms) in &normed {
        norms_writer.add_field(*number, max_doc, norms);
    }
    norms_writer.close(dir, name)
}

/// Dense per-doc rows for one field: gaps for docs without the field.
/// Writes the Lucene90 doc values files for every dv field (dense numeric or
/// dense sorted single-valued; sparse dv and binary dv error clearly).
#[allow(clippy::too_many_lines)]
fn write_lucene_doc_values(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    columns: &crate::index::doc_values::Columns,
    infos: &FieldInfos,
    max_doc: u32,
    suffix: &str,
) -> Result<()> {
    let dv_fields: Vec<(u32, DocValuesKind)> = infos
        .iter()
        .filter(|f| f.doc_values.is_some())
        .map(|f| {
            let kind = match f.doc_values {
                Some(crate::document::DocValuesType::Keyword) => DocValuesKind::Sorted,
                Some(crate::document::DocValuesType::Binary) => DocValuesKind::Binary,
                _ => DocValuesKind::Numeric,
            };
            (f.number, kind)
        })
        .collect();
    if dv_fields.is_empty() {
        return Ok(());
    }
    let mut dv_writer = crate::index::lucene_writer::LuceneDocValuesWriter::new(id);
    for (number, kind) in &dv_fields {
        let dense = dense_column(columns, *number, max_doc);
        match kind {
            DocValuesKind::Numeric => {
                let mut values = Vec::with_capacity(max_doc as usize);
                for row in &dense {
                    let Some(first) = row.first() else {
                        return Err(Error::IllegalArgument(
                            "Lucene104 write format needs dense numeric dv".into(),
                        ));
                    };
                    values.push(match first {
                        crate::index::doc_values::SortValue::I64(v) => *v,
                        crate::index::doc_values::SortValue::F64(v) => v.to_bits() as i64,
                        _ => 0,
                    });
                }
                dv_writer.numeric(*number, &values);
            }
            DocValuesKind::Sorted => {
                let (ords, unique) = sorted_ords(&dense);
                dv_writer.sorted(*number, &ords, &unique);
            }
            DocValuesKind::Binary => {
                let values: Vec<Vec<u8>> = dense
                    .iter()
                    .map(|row| match row.first() {
                        Some(crate::index::doc_values::SortValue::Binary(b)) => b.clone(),
                        Some(crate::index::doc_values::SortValue::Keyword(s)) => {
                            s.clone().into_bytes()
                        }
                        _ => Vec::new(),
                    })
                    .collect();
                dv_writer.binary(*number, &values);
            }
        }
    }
    dv_writer.close(dir, name, suffix)
}

fn dense_column(
    columns: &crate::index::doc_values::Columns,
    number: u32,
    max_doc: u32,
) -> Vec<Vec<crate::index::doc_values::SortValue>> {
    let mut dense: Vec<Vec<crate::index::doc_values::SortValue>> =
        vec![Vec::new(); max_doc as usize];
    if let Some(rows) = columns.get(&number) {
        for (doc, row) in rows.iter().enumerate() {
            if doc < max_doc as usize {
                dense[doc].clone_from(row);
            }
        }
    }
    dense
}

/// Sorted-field ords over the deduplicated terms (first value per doc).
fn sorted_ords(dense: &[Vec<crate::index::doc_values::SortValue>]) -> (Vec<u32>, Vec<Vec<u8>>) {
    let mut unique: Vec<Vec<u8>> = Vec::new();
    let mut ords = Vec::with_capacity(dense.len());
    for row in dense {
        let Some(first) = row.first() else {
            continue;
        };
        let bytes = match first {
            crate::index::doc_values::SortValue::Keyword(s) => s.clone().into_bytes(),
            crate::index::doc_values::SortValue::Binary(b) => b.clone(),
            _ => Vec::new(),
        };
        let ord = match unique.binary_search(&bytes) {
            Ok(o) => o,
            Err(at) => {
                unique.insert(at, bytes.clone());
                at
            }
        };
        ords.push(u32::try_from(ord).unwrap_or(u32::MAX));
    }
    (ords, unique)
}

/// The vint encoding of `v` (vints match our native convention).
fn vint_bytes(v: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut value = v;
    while value & !0x7F != 0 {
        out.push(((value & 0x7F) | 0x80) as u8);
        value >>= 7;
    }
    out.push(value as u8);
    out
}

/// Writes the Lucene90 points files (`.kdd`/`.kdi`/`.kdm`) for every 1-D point field.
fn write_lucene_points(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    points: &crate::index::points::PointFields,
) -> Result<()> {
    let point_fields: Vec<(u32, Vec<(u64, u32)>)> = points
        .iter()
        .map(|(number, pts)| (*number, pts.iter().map(|p| (p.value, p.doc)).collect()))
        .collect();
    if point_fields.is_empty() {
        return Ok(());
    }
    let mut points_writer = crate::index::lucene_writer::LucenePointsWriter::new(id);
    for (number, pts) in &point_fields {
        points_writer.write_field(*number, pts.clone());
    }
    points_writer.close(dir, name)
}

/// Streams each buffered record's stored values into the Lucene90 chunk writer,
/// re-tagging them with Lucene90's per-type tags (`STRING`/`BYTE_ARR`/`LONG`/`DOUBLE`).
fn write_lucene_stored(
    stored: &mut crate::index::lucene_writer::LuceneStoredFieldsWriter,
    records: &[Vec<u8>],
) -> Result<()> {
    for record in records {
        stored.start_document();
        let mut input = crate::codec::store::In::new(record, 0);
        let count = input.read_vint();
        for _ in 0..count {
            let _field_number = input.read_vint();
            let tag = input.read_byte();
            match tag {
                // native record shape == Lucene90 STRING/BYTE_ARR shape, and the
                // native tag values coincide numerically with Lucene90's
                crate::index::stored::T_TEXT | crate::index::stored::T_BYTES => {
                    let len = input.read_vint() as usize;
                    let mut value = vec![tag];
                    value.extend_from_slice(&vint_bytes(len as u32));
                    value.extend_from_slice(&record[input.pos..input.pos + len]);
                    input.pos += len;
                    stored.write_field(&value);
                }
                crate::index::stored::T_I64 => {
                    let v = input.read_zlong();
                    let mut value = [0u8; 9];
                    value[0] = 0x04; // Lucene90 NUMERIC_LONG tag
                    value[1..].copy_from_slice(&v.to_le_bytes());
                    stored.write_field(&value);
                }
                crate::index::stored::T_F64 => {
                    let v = f64::from_bits(input.read_long());
                    let mut value = [0u8; 9];
                    value[0] = 0x05; // Lucene90 NUMERIC_DOUBLE tag
                    value[1..].copy_from_slice(&v.to_bits().to_le_bytes());
                    stored.write_field(&value);
                }
                _ => return Err(Error::Corrupt("unsupported stored value type".into())),
            }
        }
        stored.finish_document();
    }
    Ok(())
}

/// The doc-values kinds the Lucene writer emits (dense single-valued).
enum DocValuesKind {
    Numeric,
    Sorted,
    Binary,
}

/// One field's terms in dictionary order with their Lucene postings term states.
type FieldTerms = Vec<(u32, Vec<(Vec<u8>, crate::index::lucene_writer::TermMeta)>)>;

/// Builds the terms-dictionary trio for one field: `.tip`/`.tmd` headers, the
/// postings TERMS header + block size in `.tmd`, the field's blocks, and the
/// blocktree close sequence; then persists all three files.
/// Everything `write_lucene_terms` needs about one field's terms.
struct FieldTermsInput<'a> {
    field_number: u32,
    rows: &'a [(Vec<u8>, crate::index::lucene_writer::TermMeta)],
    docs_seen: u32,
    has_freqs: bool,
}

fn write_lucene_terms(
    dir: &Path,
    postings_base: &str,
    suffix: &str,
    id: &[u8; 16],
    field: &FieldTermsInput<'_>,
) -> Result<()> {
    let mut index_out = crate::index::lucene_writer::LuceneOut::new();
    let mut meta_out = crate::index::lucene_writer::LuceneOut::new();
    crate::index::lucene_writer::index_header(
        &mut index_out,
        crate::index::lucene_writer::TERMS_INDEX_CODEC,
        crate::index::lucene_writer::TERMS_VERSION,
        id,
        suffix,
    );
    crate::index::lucene_writer::index_header(
        &mut meta_out,
        crate::index::lucene_writer::TERMS_META_CODEC,
        crate::index::lucene_writer::TERMS_VERSION,
        id,
        suffix,
    );
    // postings TERMS header + block size live in .tmd
    crate::index::lucene_writer::index_header(
        &mut meta_out,
        crate::index::lucene_writer::TERMS_CODEC,
        crate::index::lucene_writer::POSTINGS_VERSION,
        id,
        suffix,
    );
    meta_out.write_vint(crate::index::lucene_writer::P_BLOCK as u32);

    let mut field_writer = crate::index::lucene_writer::LuceneFieldTermsWriter::new(
        field.field_number,
        id,
        suffix,
        field.has_freqs,
    );
    let field_meta = field_writer.write_field(field.rows, field.docs_seen, &mut index_out);
    field_writer.finish_tim();
    meta_out.write_vint(1); // field count
    meta_out.write_bytes(&field_meta);
    crate::index::lucene_writer::finish_terms_close(
        &mut index_out,
        &mut meta_out,
        field_writer.tim_buf(),
    );
    crate::index::lucene_writer::write_terms_files(
        dir,
        postings_base,
        field_writer.tim_buf(),
        &index_out,
        &meta_out,
    )
}
impl DocumentsBuffer {
    pub fn new() -> Self {
        Self {
            columns: Columns::new(),
            points: PointFields::new(),
            points_nd: crate::index::points::NdPointFields::new(),
            vectors: std::collections::BTreeMap::new(),
            fields: Vec::new(),
            stored: StoredFieldsWriter::new(),
            max_doc: 0,
            bytes_used: 0,
            accs: Vec::new(),
        }
    }

    pub fn ram_bytes_used(&self) -> usize {
        self.bytes_used.saturating_add(self.stored.ram_bytes())
    }

    pub const fn is_empty(&self) -> bool {
        self.max_doc == 0
    }

    /// Docs buffered (the Lucene flush consumes the buffer, so the count is needed
    /// after the move).
    pub(crate) const fn max_doc_snapshot(&self) -> u32 {
        self.max_doc
    }

    pub fn add_document(
        &mut self,
        doc: &Document,
        analyzer: &dyn Analyzer,
        infos: &mut FieldInfos,
    ) -> Result<()> {
        let mut validated = infos.clone();
        let numbers = validate(doc, &mut validated)?;
        *infos = validated;
        let doc_id = self.max_doc;
        let mut vector_fields: Vec<u32> = Vec::new();
        for (field, &number) in doc.fields().iter().zip(&numbers) {
            if let Some((dim, _)) = field.field_type.vector {
                if vector_fields.contains(&number) {
                    return Err(Error::IllegalArgument(format!(
                        "only one vector per document per field: {}",
                        field.name
                    )));
                }
                vector_fields.push(number);
                let dim = usize::try_from(dim).unwrap_or(0);
                let row = match &field.value {
                    crate::document::FieldValue::Bytes(bytes) => {
                        crate::document::f32_from_bytes(bytes)
                    }
                    _ => Vec::new(), // excluded by validation above
                };
                debug_assert_eq!(row.len(), dim);
                let flat = self.vectors.entry(number).or_default();
                // dense: the row lands exactly at doc_id * dim
                if flat.len() != doc_id as usize * dim {
                    return Err(Error::IllegalArgument(format!(
                        "vector field must have a value for every document: {}",
                        field.name
                    )));
                }
                flat.extend_from_slice(&row);
                self.bytes_used += dim * 4;
            }
            if let Some(kind) = field.field_type.point_kind {
                if field.field_type.point_dims > 1 {
                    let crate::document::FieldValue::Bytes(packed) = &field.value else {
                        return Err(Error::IllegalArgument(format!(
                            "point value has the wrong type or is not finite: {}",
                            field.name
                        )));
                    };
                    let rows = self.points_nd.entry(number).or_default();
                    rows.push(crate::index::points::NdPoint {
                        packed: packed.clone(),
                        doc: doc_id,
                    });
                } else {
                    let Some(bits) = crate::index::points::point_bits(kind, &field.value) else {
                        return Err(Error::IllegalArgument(format!(
                            "point value has the wrong type or is not finite: {}",
                            field.name
                        )));
                    };
                    let _ = kind;
                    let rows = self.points.entry(number).or_default();
                    rows.push(Point {
                        value: bits,
                        doc: doc_id,
                    });
                }
            }
            if let Some(kind) = field.field_type.doc_values {
                let value = SortValue::from_field(&field.value, kind)?;
                let column = self.columns.entry(number).or_default();
                self.bytes_used += match &value {
                    SortValue::Keyword(s) => s.len() + 32,
                    _ => 24,
                };
                // Grow the column to this doc's row (filling any gap of documents without
                // the field). A column may hold at most one extra row: the current doc's,
                // from an earlier value of the same field — extend it in that case.
                if column.len() < doc_id as usize {
                    column.resize(doc_id as usize, Vec::new());
                }
                if column.len() == doc_id as usize {
                    column.push(vec![value]);
                } else if let Some(row) = column.last_mut() {
                    row.push(value);
                    infos.mark_multi(number);
                }
            }
        }
        let mut accs = std::mem::take(&mut self.accs);
        let used = self.invert(doc, &numbers, analyzer, infos, &mut accs)?;
        for acc in &mut accs[..used] {
            self.append_postings(doc_id, acc);
        }
        self.accs = accs;
        self.stored.add_document(
            doc.fields()
                .iter()
                .zip(&numbers)
                .filter(|(f, _)| f.field_type.stored)
                .map(|(f, &n)| (n, &f.value as &FieldValue)),
        )?;
        self.max_doc += 1;
        Ok(())
    }

    /// Tokenizes every indexed field of the document into `accs` (one per distinct field);
    /// returns how many entries of `accs` are in use.
    fn invert(
        &mut self,
        doc: &Document,
        numbers: &[u32],
        analyzer: &dyn Analyzer,
        infos: &FieldInfos,
        accs: &mut Vec<FieldAcc>,
    ) -> Result<usize> {
        let mut used = 0;
        for (f, &number) in doc.fields().iter().zip(numbers) {
            let (Some(text), Some(info)) = (f.value.as_str(), infos.by_number(number)) else {
                continue;
            };
            if !f.field_type.is_indexed() {
                continue;
            }
            if self.fields.len() <= number as usize {
                self.fields.resize_with(number as usize + 1, || None);
            }
            let fb = self.fields[number as usize].get_or_insert_with(|| FieldBuffer {
                has_freqs: info.index_options.has_freqs(),
                has_positions: info.index_options.has_positions(),
                has_offsets: info.index_options.has_offsets(),
                has_norms: info.has_norms,
                has_payloads: info.store_payloads && info.index_options.has_positions(),
                ids: FxHashMap::default(),
                terms: Vec::new(),
                norms: Vec::new(),
                payloads: Vec::new(),
            });
            let acc_idx = accs[..used]
                .iter()
                .position(|a| a.number == number)
                .unwrap_or_else(|| {
                    if accs.len() == used {
                        accs.push(FieldAcc::default());
                    }
                    let a = &mut accs[used];
                    a.number = number;
                    a.pairs.clear();
                    a.length = 0;
                    a.position = -1;
                    used += 1;
                    used - 1
                });
            let acc = &mut accs[acc_idx];
            let bytes_used = &mut self.bytes_used;
            let want_offsets = f.field_type.index_options.has_offsets();
            let payloads_expected = if f.field_type.payloads {
                f.payloads.len()
            } else {
                0
            };
            {
                let payloads = f.payloads.iter();
                let mut add = AccSink {
                    fb,
                    acc,
                    bytes_used,
                    want_offsets,
                    payloads,
                };
                if f.field_type.tokenized {
                    analyzer.analyze(&f.name, text, &mut add);
                } else {
                    crate::analysis::AnalyzerSink::token(
                        &mut add,
                        text,
                        1,
                        0,
                        u32::try_from(text.len()).unwrap_or(0),
                    );
                }
            }
            // payloads ride token positions: one payload per token, no more, no less
            if f.field_type.payloads && acc.pairs.len() != payloads_expected {
                return Err(Error::IllegalArgument(format!(
                    "field {} carries {} payloads for {} tokens",
                    f.name,
                    payloads_expected,
                    acc.pairs.len()
                )));
            }
        }
        Ok(used)
    }

    /// Appends one document's postings (and norm) for one field.
    fn append_postings(&mut self, doc_id: u32, acc: &mut FieldAcc) {
        let Some(fb) = self
            .fields
            .get_mut(acc.number as usize)
            .and_then(Option::as_mut)
        else {
            return;
        };
        acc.pairs.sort_by_key(|p| p.0); // stable: positions stay in order
        for group in acc.pairs.chunk_by(|a, b| a.0 == b.0) {
            let tb = &mut fb.terms[group[0].0 as usize];
            let before = tb.buf.capacity();
            push_vint(&mut tb.buf, (doc_id as i32 - tb.last_doc) as u32);
            if fb.has_freqs {
                push_vint(&mut tb.buf, group.len() as u32);
            }
            if fb.has_positions {
                let mut last = 0;
                let mut last_start = 0;
                for &(_, p, start, end, pidx) in group {
                    push_vint(&mut tb.buf, p - last);
                    if fb.has_offsets {
                        push_vint(&mut tb.buf, start.wrapping_sub(last_start));
                        push_vint(&mut tb.buf, end.wrapping_sub(start));
                        last_start = start;
                    }
                    if fb.has_payloads {
                        push_vint(&mut tb.buf, pidx);
                    }
                    last = p;
                }
            }
            tb.last_doc = doc_id as i32;
            self.bytes_used += tb.buf.capacity() - before;
        }
        if fb.has_norms {
            fb.norms.resize(doc_id as usize, 0);
            fb.norms.push(int_to_byte4(acc.length));
            self.bytes_used += 1;
        }
    }

    /// The document order (new -> old) that puts documents in `fields` order, computed
    /// from the buffered doc values. Stable: equal keys keep insertion order (Lucene's
    /// index sort tie-break by doc ID). Fields without a column in this buffer leave
    /// every key missing.
    /// The fields whose PENDING documents carry more than one doc value — the
    /// flush would promote them to Lucene's multi-valued kinds.
    pub fn multi_doc_value_fields(&self) -> Vec<u32> {
        self.columns
            .iter()
            .filter(|(_, rows)| rows.iter().any(|row| row.len() > 1))
            .map(|(number, _)| *number)
            .collect()
    }

    fn sort_order(&self, fields: &[SortField], infos: &FieldInfos) -> Vec<u32> {
        let cols: Vec<Option<&Vec<Vec<SortValue>>>> = fields
            .iter()
            .map(|f| {
                infos
                    .get(&f.field)
                    .map(|info| info.number)
                    .and_then(|n| self.columns.get(&n))
            })
            .collect();
        let mut keys: Vec<Vec<Option<DvKey<'_>>>> = Vec::with_capacity(self.max_doc as usize);
        for doc in 0..self.max_doc as usize {
            keys.push(
                cols.iter()
                    .zip(fields)
                    .map(|(c, f)| {
                        c.and_then(|col| col.get(doc))
                            .and_then(|row| {
                                if f.selector == Selector::Max {
                                    row.last()
                                } else {
                                    row.first()
                                }
                            })
                            .map(DvKey::from)
                    })
                    .collect(),
            );
        }
        let mut order: Vec<u32> = (0..self.max_doc).collect();
        order.sort_by(|&a, &b| compare_keys(&keys[a as usize], &keys[b as usize], fields));
        order
    }

    /// Writes the buffered documents as segment `name`. With `index_sort`, documents are
    /// first reordered into sort order (Lucene's `IndexSortConfig`): postings, stored
    /// fields, doc values, points, vectors and norms all take the new document IDs.
    #[allow(clippy::too_many_lines)] // the postings walk mirrors the on-disk layout
    pub fn flush(
        mut self,
        dir: &Path,
        name: String,
        infos: &FieldInfos,
        index_sort: Option<&[SortField]>,
    ) -> Result<SegmentInfo> {
        let max_doc = self.max_doc;
        if let Some(fields) = index_sort {
            let order = self.sort_order(fields, infos);
            let mut inv = vec![0u32; max_doc as usize];
            for (new, &old) in order.iter().enumerate() {
                inv[old as usize] = new as u32;
            }
            self.stored.set_order(&order);
            for col in self.columns.values_mut() {
                let mut reordered = vec![Vec::new(); max_doc as usize];
                for (old, row) in col.iter_mut().enumerate() {
                    reordered[inv[old] as usize] = std::mem::take(row);
                }
                *col = reordered;
            }
            for rows in self.points.values_mut() {
                for p in rows.iter_mut() {
                    p.doc = inv[p.doc as usize];
                }
            }
            let mut reordered_vectors = std::collections::BTreeMap::new();
            for (number, flat) in self.vectors {
                let dim = flat.len().checked_div(max_doc as usize).unwrap_or(0);
                let mut out = Vec::with_capacity(flat.len());
                for &old in &order {
                    let at = old as usize * dim;
                    out.extend_from_slice(&flat[at..at.saturating_add(dim)]);
                }
                reordered_vectors.insert(number, out);
            }
            self.vectors = reordered_vectors;
            for fb in self.fields.iter_mut().flatten() {
                if fb.has_norms {
                    fb.norms.resize(max_doc as usize, 0);
                    let old_norms = std::mem::take(&mut fb.norms);
                    let mut reordered = vec![0u8; max_doc as usize];
                    for (old, &norm) in old_norms.iter().enumerate() {
                        reordered[inv[old] as usize] = norm;
                    }
                    fb.norms = reordered;
                }
                reorder_term_docs(fb, &inv);
            }
        }
        let mut w = SegmentSink::new(name, max_doc, infos.clone());
        w.set_index_sort(index_sort);
        w.set_vectors(std::mem::take(&mut self.vectors));
        for (number, fb) in self.fields.into_iter().enumerate() {
            let Some(mut fb) = fb else { continue };
            if fb.terms.is_empty() {
                continue;
            }
            let norms = fb.has_norms.then(|| {
                fb.norms.resize(max_doc as usize, 0);
                fb.norms
            });
            w.start_field(number as u32, norms.as_deref())?;
            let mut order: Vec<(Box<[u8]>, u32)> = fb.ids.into_iter().collect();
            order.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (term, id) in order {
                let tb = &fb.terms[id as usize];
                w.start_term();
                let mut input = In::new(&tb.buf, 0);
                let mut doc: i32 = -1;
                while input.pos < tb.buf.len() {
                    doc += input.read_vint() as i32;
                    let freq = if fb.has_freqs { input.read_vint() } else { 1 };
                    w.start_doc(doc as u32, freq);
                    if fb.has_positions {
                        let mut p = 0;
                        let mut s = 0;
                        for _ in 0..freq {
                            p += input.read_vint();
                            let (start, end) = if fb.has_offsets {
                                let sd = input.read_vint();
                                let ed = input.read_vint();
                                s += sd;
                                (s, s + ed)
                            } else {
                                (0, 0)
                            };
                            let payload = if fb.has_payloads {
                                let idx = input.read_vint() as usize;
                                fb.payloads.get(idx).map_or(&[][..], Vec::as_slice)
                            } else {
                                &[]
                            };
                            w.add_position(p, start, end, payload);
                        }
                    }
                }
                w.finish_term(&term);
            }
            w.finish_field();
        }
        w.set_stored(self.stored);
        w.set_doc_values(self.columns);
        w.set_points(self.points);
        w.set_points_nd(self.points_nd);
        w.finish(dir)
    }

    /// Lucene104-mode flush: indexed fields (docs through offsets), dense
    /// numeric/keyword/binary dv, dense norms, stored bodies and 1-D points
    /// into the Apache Lucene 10.6.1 formats. Returns the segment's 16-byte
    /// Lucene id. Sparse dv, multi-valued dv and vectors are later tiers.
    #[allow(clippy::too_many_lines)]
    pub fn flush_lucene(
        self,
        dir: &Path,
        name: &str,
        infos: &FieldInfos,
        id: &[u8; 16],
    ) -> Result<[u8; 16]> {
        for info in infos.iter() {
            let indexed_ok = (info.index_options == crate::document::IndexOptions::Docs
                || info.index_options == crate::document::IndexOptions::DocsAndFreqs
                || info.index_options == crate::document::IndexOptions::DocsAndFreqsAndPositions
                || info.index_options
                    == crate::document::IndexOptions::DocsAndFreqsAndPositionsAndOffsets)
                || info.index_options == crate::document::IndexOptions::None;
            let dv_ok = info.doc_values.is_none()
                || matches!(
                    info.doc_values,
                    Some(
                        crate::document::DocValuesType::I64
                            | crate::document::DocValuesType::F64
                            | crate::document::DocValuesType::Keyword
                            | crate::document::DocValuesType::Binary,
                    )
                );
            let points_ok = info
                .point_kind
                .is_none_or(|k| matches!(k, crate::document::DocValuesType::I64));
            let supported = indexed_ok
                && dv_ok
                && points_ok
                && info.vector.is_none()
                && (info.index_options != crate::document::IndexOptions::None
                    || info.doc_values.is_some()
                    || info.point_kind.is_some());
            if !supported {
                return Err(Error::IllegalArgument(format!(
                    "Lucene104 write format currently supports indexed (docs through \
                     offsets) fields, numeric/keyword dv fields, 1-D i64 points, or \
                     both (no binary point dims, sparse dv, vectors) fields only: {}",
                    info.name
                )));
            }
            if !supported {
                return Err(Error::IllegalArgument(format!(
                    "Lucene104 write format currently supports indexed (docs through \
                     offsets) fields, numeric/keyword dv fields, or both (no binary \
                     dv, sparse dv, points, vectors) fields only: {}",
                    info.name
                )));
            }
        }

        // per-field postings dispatch: every field joins the first Lucene104 group,
        // so the postings/terms files carry the `Lucene104_0` segment suffix
        let suffix = crate::index::lucene_writer::postings_suffix(0);
        let postings_base = format!("{name}_{suffix}");
        let mut postings = crate::index::lucene_writer::LucenePostingsWriter::new(id, &suffix);
        let field_terms = encode_lucene_postings(&mut postings, &self.fields);
        postings.close(dir, &postings_base)?;

        // terms dict: single field for the skeleton (multi-field follows)
        let Some((field_number, rows)) = field_terms.first() else {
            return Err(Error::IllegalArgument(
                "Lucene104 write format needs at least one indexed field".into(),
            ));
        };
        let has_freqs = infos
            .iter()
            .any(|f| f.number == *field_number && f.index_options.has_freqs());
        write_lucene_terms(
            dir,
            &postings_base,
            &suffix,
            id,
            &FieldTermsInput {
                field_number: *field_number,
                rows,
                docs_seen: self.max_doc,
                has_freqs,
            },
        )?;

        write_lucene_doc_values(
            dir,
            name,
            id,
            &self.columns,
            infos,
            self.max_doc,
            &crate::index::lucene_writer::dv_suffix(0),
        )?;

        // stored fields: decode each buffered record into the chunk writer; the
        // Lucene90 per-value tags mirror our native ones for text/bytes/long/double
        let mut stored = crate::index::lucene_writer::LuceneStoredFieldsWriter::new(name, id);
        write_lucene_stored(&mut stored, self.stored.records())?;
        stored.close(dir, name)?;

        write_lucene_norms(dir, name, id, self.max_doc, &self.fields, infos)?;

        write_lucene_points(dir, name, id, &self.points)?;

        // .si (Lucene99SegmentInfoFormat) with the stored-format mode attribute
        let files: Vec<String> = crate::index::lucene_writer::lucene_segment_files(
            name,
            &suffix,
            crate::index::lucene_writer::SegmentFileFlags {
                positions: infos.iter().any(|f| f.index_options.has_positions()),
                offsets: infos.iter().any(|f| f.index_options.has_offsets()),
                norms: infos.iter().any(|f| f.has_norms),
                doc_values: infos.iter().any(|f| f.doc_values.is_some()),
                points: infos.iter().any(|f| f.point_kind.is_some()),
            },
        );
        crate::index::lucene_writer::write_si_with_attributes(
            dir,
            name,
            id,
            self.max_doc,
            &files,
            &[(
                "Lucene90StoredFieldsFormat.mode".to_string(),
                "BEST_SPEED".to_string(),
            )],
        )?;
        crate::index::lucene_writer::write_fnm(dir, name, id, infos)?;

        Ok(crate::index::lucene_writer::segment_id(name))
    }
}

/// Re-encodes every term's postings in the new document order: entries decode from the
/// delta stream, remap through `inv` (old -> new doc ID), and re-delta. Position and
/// offset deltas never reference document IDs, so their bytes are copied verbatim.
fn reorder_term_docs(fb: &mut FieldBuffer, inv: &[u32]) {
    for tb in &mut fb.terms {
        let mut entries: Vec<(u32, u32, usize, usize)> = Vec::new(); // (old doc, freq, pos span)
        let mut input = In::new(&tb.buf, 0);
        let mut doc: i32 = -1;
        while input.pos < tb.buf.len() {
            doc += input.read_vint() as i32;
            let freq = if fb.has_freqs { input.read_vint() } else { 1 };
            let start = input.pos;
            if fb.has_positions {
                for _ in 0..freq {
                    let _ = input.read_vint();
                    if fb.has_offsets {
                        let _ = input.read_vint();
                        let _ = input.read_vint();
                    }
                }
            }
            entries.push((doc as u32, freq, start, input.pos));
        }
        entries.sort_by_key(|e| inv[e.0 as usize]);
        let mut out = Vec::with_capacity(tb.buf.len());
        let mut last: i32 = -1;
        for (old, freq, start, end) in entries {
            let new = inv[old as usize] as i32;
            push_vint(&mut out, (new - last) as u32);
            if fb.has_freqs {
                push_vint(&mut out, freq);
            }
            out.extend_from_slice(&tb.buf[start..end]);
            last = new;
        }
        tb.buf = out;
    }
}
