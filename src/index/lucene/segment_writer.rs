//! Writes a whole segment in the Apache Lucene 10.6.1 formats from sorted postings.
//! Flushes and merges both drive it through the same push API as the native
//! `SegmentWriter`: fields in order, terms in dictionary order, documents ascending.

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
use crate::document::{DocValuesType, IndexOptions, VectorSim};
use crate::index::doc_values::{Columns, SortValue};
use crate::index::field_infos::FieldInfos;
use crate::index::points::PointFields;
use crate::index::segment::SegmentInfo;
use crate::index::stored::{self, StoredFieldsWriter};
use crate::search::SortField;
use std::collections::{BTreeMap, BTreeSet};

/// Format marker stored in `SegmentInfo::format_version` for Lucene-format segments.
pub const LUCENE_FORMAT_VERSION: u32 = u32::MAX;

const STORED_STRING: u8 = 0x00;
const STORED_BYTE_ARR: u8 = 0x01;
const STORED_NUMERIC_LONG: u8 = 0x04;
const STORED_NUMERIC_DOUBLE: u8 = 0x05;
/// `PackedInts.bitsRequired(NUMERIC_DOUBLE)`.
const STORED_TYPE_BITS: u32 = 3;

/// State of the field currently being written.
struct FieldState {
    number: u32,
    has_freqs: bool,
    /// One norm byte per document when the field has norms.
    norms: Option<Vec<u8>>,
    docs_seen: Vec<u64>,
    df: u32,
    ttf: u64,
    term_started: bool,
}

pub struct LuceneSegmentWriter {
    id: [u8; 16],
    name: String,
    max_doc: u32,
    /// The index-wide schema: every field a segment mentions is declared with these
    /// options (Lucene requires a field's schema to agree across segments).
    schema: FieldInfos,
    suffix: String,
    postings: LucenePostingsWriter,
    terms: LuceneTermsWriter,
    field: Option<FieldState>,
    /// Fields with terms in this segment, in the order they were started.
    indexed: BTreeSet<u32>,
    /// Norm bytes per indexed, normed field, kept from `start_field` for finish.
    field_norms: BTreeMap<u32, Vec<u8>>,
    stored: Option<StoredFieldsWriter>,
    columns: Columns,
    points: PointFields,
    points_nd: crate::index::points::NdPointFields,
    vectors: BTreeMap<u32, Vec<f32>>,
    index_sort: Option<Vec<SortField>>,
}

impl LuceneSegmentWriter {
    pub fn new(name: String, max_doc: u32, schema: FieldInfos) -> Self {
        let id = segment_id(&name);
        let suffix = postings_suffix(0);
        Self {
            id,
            name,
            max_doc,
            schema,
            suffix: suffix.clone(),
            postings: LucenePostingsWriter::new(&id, &suffix),
            terms: LuceneTermsWriter::new(&id, &suffix),
            field: None,
            indexed: BTreeSet::new(),
            field_norms: BTreeMap::new(),
            stored: None,
            columns: Columns::new(),
            points: PointFields::new(),
            points_nd: crate::index::points::NdPointFields::new(),
            vectors: BTreeMap::new(),
            index_sort: None,
        }
    }

    /// Starts an indexed field. `norms` (one byte per doc) is required iff the
    /// field has norms.
    pub fn start_field(&mut self, number: u32, norms: Option<&[u8]>) -> Result<()> {
        let info = self
            .schema
            .by_number(number)
            .ok_or_else(|| Error::IllegalArgument(format!("unknown field {number}")))?;
        let has_norms = info.has_norms && info.index_options != IndexOptions::None;
        if info.index_options == IndexOptions::None
            || norms.is_some() != has_norms
            || norms.is_some_and(|n| n.len() != self.max_doc as usize)
        {
            return Err(Error::IllegalArgument(format!(
                "bad field setup for field {number}"
            )));
        }
        let opts = info.index_options;
        self.postings.set_field(FieldModes {
            freqs: opts.has_freqs(),
            positions: opts.has_positions(),
            offsets: opts.has_offsets(),
            payloads: info.store_payloads && opts.has_positions(),
            norms: has_norms,
        });
        self.terms.begin_field(number, opts.has_freqs());
        self.indexed.insert(number);
        self.field = Some(FieldState {
            number,
            has_freqs: opts.has_freqs(),
            norms: norms.map(<[u8]>::to_vec),
            docs_seen: vec![0; (self.max_doc as usize).div_ceil(64)],
            df: 0,
            ttf: 0,
            term_started: false,
        });
        Ok(())
    }

    pub const fn start_term(&mut self) {
        if let Some(f) = self.field.as_mut() {
            f.term_started = false;
            f.df = 0;
            f.ttf = 0;
        }
    }

    #[inline]
    pub fn start_doc(&mut self, doc: u32, freq: u32) {
        let Some(f) = self.field.as_mut() else {
            return;
        };
        if !f.term_started {
            self.postings.start_term();
            f.term_started = true;
        }
        let norm = f
            .norms
            .as_ref()
            .map_or(1, |n| n.get(doc as usize).copied().unwrap_or(1));
        self.postings.write_doc(doc, freq, norm);
        if let Some(word) = f.docs_seen.get_mut((doc >> 6) as usize) {
            *word |= 1 << (doc & 63);
        }
        f.df += 1;
        f.ttf += u64::from(freq);
    }

    #[inline]
    pub fn add_position(
        &mut self,
        position: u32,
        start_offset: u32,
        end_offset: u32,
        payload: &[u8],
    ) {
        self.postings
            .write_position(position, start_offset, end_offset, payload);
    }

    /// Ends the current term; terms that ended up with no documents are dropped.
    pub fn finish_term(&mut self, term: &[u8]) {
        let Some(f) = self.field.as_mut() else {
            return;
        };
        if f.df == 0 {
            return;
        }
        let ttf = if f.has_freqs { f.ttf } else { u64::from(f.df) };
        let meta = self.postings.finish_term(f.df, ttf);
        self.terms.add_term(term, &meta);
    }

    pub fn finish_field(&mut self) {
        let Some(f) = self.field.take() else {
            return;
        };
        let docs_seen: u32 = f
            .docs_seen
            .iter()
            .map(|w| w.count_ones())
            .fold(0u32, u32::saturating_add);
        if let Some(norms) = f.norms {
            self.field_norms.insert(f.number, norms);
        }
        self.terms.end_field(docs_seen);
    }

    pub fn set_stored(&mut self, stored: StoredFieldsWriter) {
        self.stored = Some(stored);
    }

    pub fn set_doc_values(&mut self, columns: Columns) {
        self.columns = columns;
    }

    pub fn set_points(&mut self, points: PointFields) {
        self.points = points;
    }

    pub fn set_points_nd(&mut self, points_nd: crate::index::points::NdPointFields) {
        self.points_nd = points_nd;
    }

    pub fn set_vectors(&mut self, vectors: BTreeMap<u32, Vec<f32>>) {
        self.vectors = vectors;
    }

    /// Records the index sort written into the `.si` (the caller must present the
    /// documents to `start_doc`/`add_position` in that order).
    pub fn set_index_sort(&mut self, sort: Option<&[SortField]>) {
        self.index_sort = sort.map(<[SortField]>::to_vec);
    }

    /// Assembles every file of the segment and writes them (unsynced; the commit's
    /// fsync pass makes them durable), the `.si` last.
    pub fn finish(mut self, dir: &Path) -> Result<SegmentInfo> {
        let (id, max_doc) = (self.id, self.max_doc);
        let mut files: Vec<SegmentFile> = Vec::new();
        for (ext, bytes) in self.postings.finish() {
            files.push((format!("_{}{ext}", self.suffix), bytes));
        }
        let (tim, tip, tmd) = self.terms.finish(&id, &self.suffix);
        files.push((format!("_{}.tim", self.suffix), tim));
        files.push((format!("_{}.tip", self.suffix), tip));
        files.push((format!("_{}.tmd", self.suffix), tmd));

        // every field the segment mentions is declared in its .fnm
        let mut mentioned = self.indexed.clone();
        mentioned.extend(self.columns.keys().copied());
        mentioned.extend(self.points.keys().copied());
        mentioned.extend(self.points_nd.keys().copied());
        mentioned.extend(self.vectors.keys().copied());
        files.extend(doc_values_files(&id, &self.schema, &self.columns, max_doc));
        files.extend(stored_files(
            &self.name,
            &id,
            max_doc,
            self.stored.take(),
            &mut mentioned,
        )?);
        files.extend(norms_files(
            &id,
            max_doc,
            &self.schema,
            &self.indexed,
            &self.field_norms,
        ));
        files.extend(points_files(
            &id,
            &self.schema,
            &self.points,
            &self.points_nd,
        ));
        files.extend(vector_files(&id, &self.schema, &self.vectors, max_doc)?);

        // the segment's metadata must match its files: a stored-only mention of
        // a globally-typed field carries no doc values / points / vectors here,
        // and declaring them anyway would make the segment unreadable (the
        // reader fails a declared doc-values field without a .dvm entry)
        let dv_written = |number: &u32| {
            self.columns
                .get(number)
                .is_some_and(|rows| rows.iter().any(|row| !row.is_empty()))
        };
        let mut segment_fields = FieldInfos::default();
        for number in &mentioned {
            if let Some(mut info) = self.schema.by_number(*number).cloned() {
                if !dv_written(number) {
                    info.doc_values = None;
                    info.dv_multi = false;
                }
                if !self.points.contains_key(number) && !self.points_nd.contains_key(number) {
                    info.point_kind = None;
                }
                if !self.vectors.contains_key(number) {
                    info.vector = None;
                }
                segment_fields.insert(info)?;
            }
        }
        let mut all_files = write_segment_files(dir, &self.name, &files)?;
        all_files.push(format!("{}.fnm", self.name));
        all_files.push(format!("{}.si", self.name));
        let attributes = [(
            "Lucene90StoredFieldsFormat.mode".to_string(),
            "BEST_SPEED".to_string(),
        )];
        crate::index::commit::write_unsynced(
            &dir.join(format!("{}.fnm", self.name)),
            &fnm_image(&id, &segment_fields)?,
        )?;
        crate::index::commit::write_unsynced(
            &dir.join(format!("{}.si", self.name)),
            &si_image(
                &id,
                max_doc,
                &all_files,
                &attributes,
                self.index_sort.as_deref(),
                &self.schema,
            ),
        )?;
        Ok(SegmentInfo {
            format_version: LUCENE_FORMAT_VERSION,
            name: self.name,
            max_doc,
            fields: segment_fields,
            stats: Vec::new(),
            index_sort: self.index_sort,
            files: all_files,
        })
    }
}

/// Doc values files for the fields that carry a value in this segment.
fn doc_values_files(
    id: &[u8; 16],
    schema: &FieldInfos,
    columns: &Columns,
    max_doc: u32,
) -> Vec<SegmentFile> {
    let dv_fields: Vec<u32> = columns
        .iter()
        .filter(|(_, rows)| rows.iter().any(|row| !row.is_empty()))
        .map(|(number, _)| *number)
        .collect();
    if dv_fields.is_empty() {
        return Vec::new();
    }
    let suffix = dv_suffix(0);
    let mut dv = LuceneDocValuesWriter::new(id, &suffix);
    for number in &dv_fields {
        let info = schema.by_number(*number);
        let kind = info.and_then(|i| i.doc_values);
        let multi = info.is_some_and(|i| i.dv_multi);
        let rows: &[Vec<SortValue>] = columns.get(number).map_or(&[], Vec::as_slice);
        match kind {
            Some(DocValuesType::I64 | DocValuesType::F64) => {
                let values = numeric_rows(rows, kind == Some(DocValuesType::F64));
                if multi {
                    dv.sorted_numeric(*number, &values, max_doc);
                } else {
                    dv.numeric(*number, &first_values(values), max_doc);
                }
            }
            Some(DocValuesType::Keyword) => {
                let values = keyword_rows(rows);
                if multi {
                    dv.sorted_set(*number, &values, max_doc);
                } else {
                    dv.sorted(*number, &first_bytes(values), max_doc);
                }
            }
            Some(DocValuesType::Binary) => {
                let values = keyword_rows(rows);
                if multi {
                    dv.sorted_set(*number, &values, max_doc);
                } else {
                    dv.binary(*number, &first_bytes(values), max_doc);
                }
            }
            None => {}
        }
    }
    dv.finish()
        .into_iter()
        .map(|(ext, bytes)| (format!("_{suffix}{ext}"), bytes))
        .collect()
}

/// Single-valued rows: every document keeps its lowest value.
fn first_values(rows: Vec<(u32, Vec<i64>)>) -> Vec<(u32, Vec<i64>)> {
    rows.into_iter()
        .map(|(doc, mut values)| (doc, vec![values.swap_remove(0)]))
        .collect()
}

/// Single-valued keyword rows (`first_values` for terms).
fn first_bytes(rows: Vec<(u32, Vec<Vec<u8>>)>) -> Vec<(u32, Vec<u8>)> {
    rows.into_iter()
        .map(|(doc, mut values)| (doc, values.swap_remove(0)))
        .collect()
}

/// Stored-field files: the buffered native records decoded into the Lucene90
/// chunk writer. Documents without a record are stored empty.
fn stored_files(
    name: &str,
    id: &[u8; 16],
    max_doc: u32,
    stored: Option<StoredFieldsWriter>,
    mentioned: &mut BTreeSet<u32>,
) -> Result<Vec<SegmentFile>> {
    let stored = stored.unwrap_or_else(StoredFieldsWriter::new);
    let mut lucene_stored = LuceneStoredFieldsWriter::new(name, id);
    for record in stored
        .records()
        .iter()
        .take(usize::try_from(max_doc).unwrap_or(usize::MAX))
    {
        lucene_stored.start_document();
        let mut input = In::new(record, 0);
        let count = input.read_vint();
        for _ in 0..count {
            let value = lucene_stored_value(record, &mut input, mentioned)?;
            lucene_stored.write_field(&value);
        }
        lucene_stored.finish_document();
    }
    while lucene_stored.doc_base + lucene_stored.buffered_docs < max_doc {
        lucene_stored.start_empty_document();
    }
    Ok(LuceneStoredFieldsWriter::finish(lucene_stored))
}

/// One native stored value as its Lucene90 record: `infoAndBits` then the typed value.
fn lucene_stored_value(
    record: &[u8],
    input: &mut In<'_>,
    mentioned: &mut BTreeSet<u32>,
) -> Result<Vec<u8>> {
    let number = input.read_vint();
    let tag = input.read_byte();
    mentioned.insert(number);
    let mut value = LuceneOut::new();
    value.write_vlong((u64::from(number) << STORED_TYPE_BITS) | u64::from(tag_to_lucene(tag)?));
    match tag {
        stored::T_TEXT | stored::T_BYTES => {
            let len = input.read_vint() as usize;
            value.write_vint(u32::try_from(len).unwrap_or(u32::MAX));
            value.write_bytes(data_at(record, input.pos, len));
            input.pos += len;
        }
        stored::T_I64 => {
            let v = input.read_zlong();
            let mut bytes = Vec::new();
            push_tlong(&mut bytes, v);
            value.write_bytes(&bytes);
        }
        stored::T_F64 => {
            let v = f64::from_bits(input.read_long());
            let mut bytes = Vec::new();
            push_zdouble(&mut bytes, v);
            value.write_bytes(&bytes);
        }
        _ => return Err(Error::Corrupt("unsupported stored value type".into())),
    }
    Ok(value.buf().to_vec())
}

/// Norm files for every indexed field that has norms.
fn norms_files(
    id: &[u8; 16],
    max_doc: u32,
    schema: &FieldInfos,
    indexed: &BTreeSet<u32>,
    field_norms: &BTreeMap<u32, Vec<u8>>,
) -> Vec<SegmentFile> {
    let normed: Vec<u32> = indexed
        .iter()
        .copied()
        .filter(|number| {
            schema
                .by_number(*number)
                .is_some_and(|i| i.has_norms && i.index_options != IndexOptions::None)
        })
        .collect();
    if normed.is_empty() {
        return Vec::new();
    }
    let mut norms = LuceneNormsWriter::new(id);
    for number in &normed {
        // documents without the field keep the 0 byte start_field padded in
        let values = field_norms
            .get(number)
            .cloned()
            .unwrap_or_else(|| vec![1; max_doc as usize]);
        norms.add_field(*number, max_doc, &values);
    }
    norms.finish()
}

/// Point files for every point field with a value in this segment: 1-D fields
/// take the sorted single-dimension path, N-dimensional fields the recursive
/// split-dimension path, both into the shared `.kdd`/`.kdm`/`.kdi` streams.
fn points_files(
    id: &[u8; 16],
    schema: &FieldInfos,
    points: &PointFields,
    points_nd: &crate::index::points::NdPointFields,
) -> Vec<SegmentFile> {
    if points.is_empty() && points_nd.is_empty() {
        return Vec::new();
    }
    let mut writer = LucenePointsWriter::new(id);
    for (number, rows) in points {
        let pts: Vec<(u64, u32)> = rows.iter().map(|p| (p.value, p.doc)).collect();
        writer.write_field(*number, pts);
    }
    for (number, rows) in points_nd {
        let pts: Vec<(Vec<u8>, u32)> = rows.iter().map(|p| (p.packed.clone(), p.doc)).collect();
        let bytes_per_dim =
            schema
                .by_number(*number)
                .map_or(super::points::BKD_BYTES_PER_DIM, |info| {
                    usize::try_from(info.point_num_bytes)
                        .unwrap_or(super::points::BKD_BYTES_PER_DIM)
                });
        super::points_nd::write_field_ndims(&mut writer, *number, bytes_per_dim, pts);
    }
    writer.finish()
}

/// Vector files for every dense vector field with a value in this segment.
#[allow(clippy::too_many_lines)] // the two dispatch groups walk the same schema
fn vector_files(
    id: &[u8; 16],
    schema: &FieldInfos,
    vectors: &BTreeMap<u32, Vec<f32>>,
    max_doc: u32,
) -> Result<Vec<SegmentFile>> {
    let dense: Vec<(&u32, &Vec<f32>)> = vectors
        .iter()
        .filter(|(_, rows)| !rows.is_empty())
        .collect();
    if dense.is_empty() {
        return Ok(Vec::new());
    }
    // per-field knn format dispatch: quantized fields form their own group (suffix 1)
    // with the Lucene104 quantized writer, the rest stay in the HNSW group (suffix 0)
    let mut files = Vec::new();
    let hnsw: Vec<(&u32, &Vec<f32>)> = dense
        .iter()
        .copied()
        .filter(|(number, _)| {
            schema
                .by_number(**number)
                .is_none_or(|info| !info.vector_quantized)
        })
        .collect();
    if !hnsw.is_empty() {
        let suffix = vectors_suffix(0);
        let mut writer = LuceneVectorsWriter::new(id, &suffix);
        for (number, rows) in &hnsw {
            let (dim, sim) = schema
                .by_number(**number)
                .and_then(|info| info.vector)
                .ok_or_else(|| Error::IllegalArgument(format!("unknown vector field {number}")))?;
            writer.add_field(**number, sim, dim, max_doc, rows)?;
        }
        files.extend(
            writer
                .finish()
                .into_iter()
                .map(|(ext, bytes)| (format!("_{suffix}{ext}"), bytes)),
        );
    }
    let mut quantized: Vec<(&u32, Vec<f32>)> = dense
        .iter()
        .copied()
        .filter(|(number, _)| {
            schema
                .by_number(**number)
                .is_some_and(|info| info.vector_quantized)
        })
        .map(|(number, rows)| (number, rows.clone()))
        .collect();
    if !quantized.is_empty() {
        // the group suffix embeds the format name; Lucene numbers suffixes per
        // format name, so the quantized group starts at 0 like the HNSW group
        let suffix = format!("{}_0", crate::index::lucene::quantized::QUANT_FORMAT);
        // Lucene104ScalarQuantizedVectorsFormat pairs the quantized .veq/.vemq
        // with a raw float delegate (Lucene99FlatVectorsFormat) under the same
        // suffix for exact rescoring
        let mut delegate = LuceneVectorsWriter::new(id, &suffix);
        delegate.graph = false;
        for (number, rows) in &quantized {
            let info = schema
                .by_number(**number)
                .ok_or_else(|| Error::IllegalArgument(format!("unknown vector field {number}")))?;
            let (dim, sim) = info
                .vector
                .ok_or_else(|| Error::IllegalArgument(format!("unknown vector field {number}")))?;
            delegate.add_field(**number, sim, dim, max_doc, rows)?;
        }
        files.extend(
            delegate
                .finish()
                .into_iter()
                .map(|(ext, bytes)| (format!("_{suffix}{ext}"), bytes)),
        );
        let mut writer = crate::index::lucene::quantized::QuantizedVectorsWriter::new(id, &suffix);
        for (number, rows) in &mut quantized {
            let info = schema
                .by_number(**number)
                .ok_or_else(|| Error::IllegalArgument(format!("unknown vector field {number}")))?;
            let (dim, sim) = info
                .vector
                .ok_or_else(|| Error::IllegalArgument(format!("unknown vector field {number}")))?;
            // centroid = per-dimension mean (Lucene's flush); COSINE vectors are
            // normalized by the caller, so the mean is over unit rows
            let dim_us = usize::try_from(dim).unwrap_or(usize::MAX);
            let count = rows.len() / dim_us.max(1);
            let mut centroid = vec![0f32; dim_us];
            if count > 0 {
                for row in rows.chunks(dim_us) {
                    for (slot, value) in centroid.iter_mut().zip(row) {
                        *slot += *value;
                    }
                }
                for slot in &mut centroid {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        *slot /= count as f32;
                    }
                }
                if sim == VectorSim::Cosine {
                    let norm = centroid.iter().map(|c| c * c).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for slot in &mut centroid {
                            *slot /= norm;
                        }
                    }
                }
            }
            let docs: Vec<u32> = (0..u32::try_from(count).unwrap_or(u32::MAX)).collect();
            writer.add_field(**number, sim, dim, rows, &centroid, &docs)?;
        }
        files.extend(
            writer
                .finish()
                .into_iter()
                .map(|(ext, bytes)| (format!("_{suffix}{ext}"), bytes)),
        );
    }
    Ok(files)
}

fn tag_to_lucene(tag: u8) -> Result<u8> {
    Ok(match tag {
        stored::T_TEXT => STORED_STRING,
        stored::T_BYTES => STORED_BYTE_ARR,
        stored::T_I64 => STORED_NUMERIC_LONG,
        stored::T_F64 => STORED_NUMERIC_DOUBLE,
        _ => return Err(Error::Corrupt("unsupported stored value type".into())),
    })
}

fn data_at(data: &[u8], at: usize, len: usize) -> &[u8] {
    data.get(at..at.saturating_add(len)).unwrap_or(&[])
}

/// `Lucene90CompressingStoredFieldsWriter.writeTLong`: timestamp-aware zigzag long.
fn push_tlong(out: &mut Vec<u8>, l: i64) {
    const SECOND: i64 = 1000;
    const HOUR: i64 = 60 * 60 * SECOND;
    const DAY: i64 = 24 * HOUR;
    let mut l = l;
    let mut header;
    if l % SECOND != 0 {
        header = 0;
    } else if l % DAY == 0 {
        header = 0xC0;
        l /= DAY;
    } else if l % HOUR == 0 {
        header = 0x80;
        l /= HOUR;
    } else {
        header = 0x40;
        l /= SECOND;
    }
    let zig = ((l << 1) ^ (l >> 63)) as u64;
    header |= (zig & 0x1F) as u8;
    let upper = zig >> 5;
    if upper != 0 {
        header |= 0x20;
    }
    out.push(header);
    if upper != 0 {
        out.extend_from_slice(&vint_bytes_u64(upper));
    }
}

/// `Lucene90CompressingStoredFieldsWriter.writeZDouble`: variable-length double.
#[allow(clippy::float_cmp)] // the reference encoding branches on exact equality
fn push_zdouble(out: &mut Vec<u8>, d: f64) {
    const NEGATIVE_ZERO: u64 = (-0.0f64).to_bits();
    let int_val = d as i32;
    let bits = d.to_bits();
    if d == f64::from(int_val) && (-1..=0x7C).contains(&int_val) && bits != NEGATIVE_ZERO {
        // the bias add happens while the value is still signed: -1.0 codes as
        // 0x80, not u32::MAX + 1
        out.push((0x80u32 | u32::try_from(i64::from(int_val) + 1).unwrap_or(u32::MAX)) as u8);
    } else if d == f64::from(d as f32) {
        out.push(0xFE);
        out.extend_from_slice(&(d as f32).to_bits().to_le_bytes());
    } else if bits >> 63 == 0 {
        // the sign/exponent byte, then writeInt(bits >>> 24) and writeShort(bits >>> 8)
        // as little-endian groups, then the low byte
        out.push((bits >> 56) as u8);
        out.extend_from_slice(&(bits >> 24).to_le_bytes()[..4]);
        out.extend_from_slice(&(bits >> 8).to_le_bytes()[..2]);
        out.push(bits as u8);
    } else {
        out.push(0xFF);
        out.extend_from_slice(&bits.to_le_bytes());
    }
}

/// Numeric column rows (bits for doubles), skipping empty rows.
fn numeric_rows(rows: &[Vec<SortValue>], double: bool) -> Vec<(u32, Vec<i64>)> {
    let mut out = Vec::new();
    for (doc, values) in rows.iter().enumerate() {
        if values.is_empty() {
            continue;
        }
        let mut converted: Vec<i64> = values
            .iter()
            .map(|v| match v {
                SortValue::I64(v) => *v,
                SortValue::F64(v) => {
                    if double {
                        crate::index::doc_values::sortable_f64_bits(v.to_bits()) as i64
                    } else {
                        v.to_bits() as i64
                    }
                }
                _ => 0,
            })
            .collect();
        converted.sort_unstable();
        out.push((u32::try_from(doc).unwrap_or(u32::MAX), converted));
    }
    out
}

/// Keyword/binary column rows (term bytes), skipping empty rows.
fn keyword_rows(rows: &[Vec<SortValue>]) -> Vec<(u32, Vec<Vec<u8>>)> {
    let mut out = Vec::new();
    for (doc, values) in rows.iter().enumerate() {
        if values.is_empty() {
            continue;
        }
        let converted: Vec<Vec<u8>> = values
            .iter()
            .map(|v| match v {
                SortValue::Keyword(s) => s.clone().into_bytes(),
                SortValue::F64(_) | SortValue::I64(_) => Vec::new(),
                SortValue::Binary(b) => b.clone(),
            })
            .collect();
        out.push((u32::try_from(doc).unwrap_or(u32::MAX), converted));
    }
    out
}
