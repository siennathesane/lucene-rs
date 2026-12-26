//! A segment: an immutable mini-index of `max_doc` documents. `SegmentWriter` writes one from
//! sorted postings (a flush or a merge); `SegmentReader` memory-maps one for searching.

use crate::codec::postings_reader::TermMeta;
use crate::codec::postings_reader::{IndexedFeatures, PostingsEnum};
use crate::document::{Document, Field, FieldType};
use crate::error::{Result, corrupt};
use crate::index::doc_values::{ColumnKeys, SortValue};
use crate::index::field_infos::{FieldInfo, FieldInfos};
use crate::index::live_docs::LiveDocs;
use crate::index::terms::TermsIter;
use crate::num::usize_from;
use std::fs::{self};
use std::path::Path;

pub const DOC_CODEC: &str = "LuceneRsPostingsDoc";
pub const POS_CODEC: &str = "LuceneRsPostingsPos";
pub const TIM_CODEC: &str = "LuceneRsTerms";
/// `.tim` v2: block-index entries carry a per-block docFreq sum (count fast path).
pub const TIM_VERSION: u32 = 2;
pub const NRM_CODEC: &str = "LuceneRsNorms";
pub const VERSION: u32 = 1;
pub(crate) const EXTENSIONS: &[&str] = &[
    "si", "doc", "pos", "tim", "nrm", "fdt", "fdx", "dvm", "pts", "vec",
];

/// Index-wide statistics of one field in one segment (inputs to BM25).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FieldStats {
    /// Documents with at least one term in the field.
    pub doc_count: u64,
    /// Total number of tokens (equals `sum_doc_freq` without frequencies).
    pub sum_total_term_freq: u64,
    pub sum_doc_freq: u64,
    pub num_terms: u64,
    pub(crate) terms_index_fp: u64,
    pub(crate) norms_offset: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct SegmentInfo {
    pub(crate) format_version: u32,
    pub name: String,
    pub max_doc: u32,
    pub fields: FieldInfos,
    /// Indexed by field number; `None` for fields without terms in this segment.
    pub stats: Vec<Option<FieldStats>>,
    /// The index sort (v6, `.si`): documents are stored in this order. `None` for
    /// insertion order.
    pub(crate) index_sort: Option<Vec<crate::search::SortField>>,
    /// The segment's files when the writer enumerated them explicitly (Lucene
    /// format); empty for native segments, whose names follow the extension list.
    pub(crate) files: Vec<String>,
}

impl SegmentInfo {
    /// The index sort of this segment, if any (documents are stored in that order).
    #[must_use]
    pub fn index_sort(&self) -> Option<&[crate::search::SortField]> {
        self.index_sort.as_deref()
    }
}

impl SegmentInfo {
    #[must_use]
    pub fn files(&self) -> Vec<String> {
        if !self.files.is_empty() {
            return self.files.clone();
        }
        EXTENSIONS
            .iter()
            .filter(|&&ext| ext != "dvm" || self.format_version >= 2)
            .map(|e| format!("{}.{e}", self.name))
            .collect()
    }

    #[must_use]
    pub fn field_stats(&self, number: u32) -> Option<&FieldStats> {
        self.stats.get(usize_from(number)).and_then(Option::as_ref)
    }
}

/// The per-format state of an opened segment: the Apache Lucene codecs
/// (`Lucene104`) are the only written format.
pub(crate) struct SegmentData(pub(crate) Box<crate::index::lucene::LuceneSegmentData>);

    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Out::new();
        write_header(&mut out, SI_CODEC, self.format_version);
        write_string(&mut out, &self.name);
        out.write_vint(self.max_doc);
        out.write_vint(u32_from(self.fields.len(), "fields")?);
        for f in self.fields.iter() {
            write_string(&mut out, &f.name);
            out.write_vint(f.number);
            out.write_byte(f.index_options.to_byte());
            out.write_byte(u8::from(f.has_norms));
            if self.format_version >= 2 {
                out.write_byte(f.doc_values.map_or(0, DocValuesType::to_byte));
            }
            if self.format_version >= 4 {
                out.write_byte(f.point_kind.map_or(0, DocValuesType::to_byte));
            }
            if self.format_version >= 5 {
                match f.vector {
                    None => out.write_byte(0),
                    Some((dim, sim)) => {
                        out.write_byte(1);
                        out.write_vint(dim);
                        out.write_byte(sim.to_byte());
                    }
                }
            }
            if let Some(s) = self.field_stats(f.number) {
                out.write_byte(1);
                out.write_vlong(s.doc_count);
                out.write_vlong(s.sum_total_term_freq);
                out.write_vlong(s.sum_doc_freq);
                out.write_vlong(s.num_terms);
                out.write_vlong(s.terms_index_fp);
                out.write_vlong(s.norms_offset.map_or(0, |o| o.saturating_add(1)));
            } else {
                out.write_byte(0);
            }
        }
        if self.format_version >= 6 {
            let fields = self.index_sort.as_deref().unwrap_or(&[]);
            out.write_vint(u32::try_from(fields.len()).unwrap_or(u32::MAX));
            for f in fields {
                write_string(&mut out, &f.field);
                out.write_byte(match f.order {
                    crate::search::SortOrder::Asc => 0,
                    crate::search::SortOrder::Desc => 1,
                });
                out.write_byte(match f.missing {
                    crate::search::MissingValue::First => 0,
                    crate::search::MissingValue::Last => 1,
                });
                out.write_byte(match f.selector {
                    crate::search::Selector::Min => 0,
                    crate::search::Selector::Max => 1,
                });
            }
        }
        write_footer(&mut out);
        Ok(out.buf)
    }

    fn decode(data: &[u8], file: &str) -> Result<Self> {
        verify_checksum(data, file)?;
        let (start, format_version) = match check_header(data, SI_CODEC, 6, file) {
            Ok(start) => (start, 6),
            Err(_) => match check_header(data, SI_CODEC, 5, file) {
                Ok(start) => (start, 5),
                Err(_) => match check_header(data, SI_CODEC, 4, file) {
                    Ok(start) => (start, 4),
                    Err(_) => match check_header(data, SI_CODEC, 3, file) {
                        Ok(start) => (start, 3),
                        Err(_) => match check_header(data, SI_CODEC, 2, file) {
                            Ok(start) => (start, 2),
                            Err(_) => (check_header(data, SI_CODEC, 1, file)?, 1),
                        },
                    },
                },
            },
        };
        let mut i = In::new(data, start);
        let name = read_string(&mut i, file)?;
        let max_doc = i.read_vint();
        let n = i.read_vint();
        let mut info = Self {
            format_version,
            name,
            max_doc,
            fields: FieldInfos::default(),
            stats: Vec::new(),
            index_sort: None,
            files: Vec::new(),
        };
        for _ in 0..n {
            let name = read_string(&mut i, file)?;
            let number = i.read_vint();
            let index_options = IndexOptions::from_byte(i.read_byte())
                .ok_or_else(|| corrupt(format!("{file}: bad index options")))?;
            let has_norms = i.read_byte() != 0;
            let doc_values = if format_version >= 2 {
                match i.read_byte() {
                    0 => None,
                    b => Some(
                        DocValuesType::from_byte(b)
                            .ok_or_else(|| corrupt("invalid doc values metadata"))?,
                    ),
                }
            } else {
                None
            };
            let point_kind = if format_version >= 4 {
                match i.read_byte() {
                    0 => None,
                    b => Some(
                        DocValuesType::from_byte(b)
                            .ok_or_else(|| corrupt("invalid point metadata"))?,
                    ),
                }
            } else {
                None
            };
            let vector = if format_version >= 5 {
                match i.read_byte() {
                    0 => None,
                    1 => {
                        let dim = i.read_vint();
                        let sim = crate::document::VectorSim::from_byte(i.read_byte())
                            .ok_or_else(|| corrupt("invalid vector similarity"))?;
                        Some((dim, sim))
                    }
                    _ => return Err(corrupt("invalid vector metadata")),
                }
            } else {
                None
            };
            info.fields.insert(FieldInfo {
                doc_values,
                name,
                number,
                index_options,
                has_norms,
                point_kind,
                vector,
                dv_multi: false,
            })?;
            if i.read_byte() == 1 {
                let stats = FieldStats {
                    doc_count: i.read_vlong(),
                    sum_total_term_freq: i.read_vlong(),
                    sum_doc_freq: i.read_vlong(),
                    num_terms: i.read_vlong(),
                    terms_index_fp: i.read_vlong(),
                    norms_offset: i.read_vlong().checked_sub(1),
                };
                info.set_field_stats(number, stats);
            }
        }
        if format_version >= 6 {
            info.index_sort = decode_sort_record(&mut i, file)?;
        }
        Ok(info)
    }
}

/// The v6 index-sort record: `None` for insertion order, otherwise one entry per sort
/// field (name, direction, missing placement, multi-value selector).
fn decode_sort_record(i: &mut In<'_>, file: &str) -> Result<Option<Vec<crate::search::SortField>>> {
    let count = i.read_vint();
    if count == 0 {
        return Ok(None);
    }
    let mut fields = Vec::with_capacity(usize_from(count));
    for _ in 0..count {
        let field = read_string(i, file)?;
        let order = match i.read_byte() {
            0 => crate::search::SortOrder::Asc,
            1 => crate::search::SortOrder::Desc,
            _ => return Err(corrupt(format!("{file}: bad sort order"))),
        };
        let missing = match i.read_byte() {
            0 => crate::search::MissingValue::First,
            1 => crate::search::MissingValue::Last,
            _ => return Err(corrupt(format!("{file}: bad sort missing flag"))),
        };
        let selector = match i.read_byte() {
            0 => crate::search::Selector::Min,
            1 => crate::search::Selector::Max,
            _ => return Err(corrupt(format!("{file}: bad sort selector"))),
        };
        fields.push(crate::search::SortField {
            field,
            order,
            missing,
            selector,
        });
    }
    Ok(Some(fields))
}

/// Byte range of a field's norms in the `.nrm` file.
fn norms_range(stats: &FieldStats, max_doc: u32) -> Option<std::ops::Range<usize>> {
    let start = usize::try_from(stats.norms_offset?).ok()?;
    Some(start..start.checked_add(usize_from(max_doc))?)
}

#[allow(unsafe_code)]
fn map(dir: &Path, file: &str) -> Result<Mmap> {
    let f = File::open(dir.join(file))?;
    // SAFETY: index files are written once and never modified in place.
    Ok(unsafe { Mmap::map(&f)? })
}

/// [`map`] for files that may be absent (added in newer format versions).
fn map_opt(dir: &Path, file: &str) -> Result<Option<Mmap>> {
    if dir.join(file).exists() {
        map(dir, file).map(Some)
    } else {
        Ok(None)
    }
}

/// Doc values of one segment, in the layout of its format version.
enum DvStore {
    /// v1/v2: columns decoded to RAM at open (at most one value per document).
    Ram(Columns),
    /// v3: parsed layouts sliced out of the mapped `.dvm`.
    Mmap(BTreeMap<u32, ColumnLayout>),
}

/// An open, immutable segment plus its current deletions.
///
/// `Send + Sync`: shared between concurrent search threads; the stored-fields chunk cache
/// is mutex-guarded (contention is negligible — document fetches happen after scoring).
/// The native-format state of a segment (the project's own files). Replaced by
/// [`SegmentData::Lucene`] once a segment carries the Lucene codecs.
pub(crate) struct NativeData {
    dvm: Option<Mmap>,
    dv: DvStore,
    pts: Option<(Mmap, BTreeMap<u32, crate::index::points::PointsLayout>)>,
    vec: Option<(Mmap, BTreeMap<u32, crate::index::vector::VectorField>)>,
    stored_index: crate::index::stored::StoredIndex,
    stored_cache: std::sync::Mutex<(u32, Vec<u8>)>,
    numeric: HashMap<u32, NumericIndex>,
    doc: Mmap,
    pos: Mmap,
    tim: Mmap,
    nrm: Mmap,
    fdt: Mmap,
    fdx: Mmap,
    terms: HashMap<u32, FieldTerms>,
}

/// The per-format state of an opened segment.
pub(crate) enum SegmentData {
    Native(Box<NativeData>),
    /// Apache Lucene's codecs (`Lucene104`); filled in by the compat reader tiers.
    Lucene(Box<crate::index::lucene::LuceneSegmentData>),
}

pub struct SegmentReader {
    pub(crate) info: SegmentInfo,
    pub(crate) del_gen: u64,
    pub(crate) soft_del_gen: u64,
    /// Raw soft-delete marks (set = soft-deleted); `None` when the segment has none.
    soft: Option<crate::index::live_docs::SoftDeletes>,
    /// Recovery mode: `live_docs` ignores soft marks when set.
    include_soft: bool,
    data: SegmentData,
    live_docs: Option<LiveDocs>,
}

pub(crate) fn live_docs_file(name: &str, del_gen: u64) -> String {
    // Lucene resolves deletion files by base-36 generation
    format!("{name}_{}.liv", crate::index::lucene::base36(del_gen))
}

pub(crate) fn soft_deletes_file(name: &str, soft_del_gen: u64) -> String {
    format!("{name}_soft{soft_del_gen}.sdel")
}

/// The soft-delete generation a commit references (0 = none): the `_softN.sdel`
/// sidecar in the commit's recorded file list is the generation that commit
/// was built against — never the directory's newest sidecar, which may carry
/// later or uncommitted marks.
#[must_use]
pub(crate) fn soft_del_gen_from_files(name: &str, files: &[String]) -> u64 {
    let prefix = format!("{name}_soft");
    files
        .iter()
        .filter_map(|f| {
            f.strip_prefix(&prefix)
                .and_then(|g| g.strip_suffix(".sdel"))
                .and_then(|g| g.parse::<u64>().ok())
        })
        .max()
        .unwrap_or(0)
}

impl SegmentReader {
    /// A Lucene-format segment's `.liv` deletions (absent when `del_gen` is 0).
    fn load_liv(dir: &Path, name: &str, del_gen: u64, max_doc: u32) -> Result<Option<LiveDocs>> {
        if del_gen == 0 {
            return Ok(None);
        }
        let data = fs::read(dir.join(live_docs_file(name, del_gen)))?;
        Ok(Some(crate::index::lucene::read_liv(&data, max_doc)?))
    }

    /// A Lucene-format segment's `.liv` deletions (absent when `del_gen` is 0).
    fn load_liv(dir: &Path, name: &str, del_gen: u64, max_doc: u32) -> Result<Option<LiveDocs>> {
        if del_gen == 0 {
            return Ok(None);
        }
        let data = fs::read(dir.join(live_docs_file(name, del_gen)))?;
        Ok(Some(crate::index::lucene::read_liv(&data, max_doc)?))
    }

    pub(crate) fn open(dir: &Path, name: &str, del_gen: u64, soft_del_gen: u64) -> Result<Self> {
        Self::open_impl(dir, name, del_gen, soft_del_gen, false)
    }

    /// Opens the segment with soft-deleted documents visible again (recovery mode).
    pub(crate) fn open_include_soft(
        dir: &Path,
        name: &str,
        del_gen: u64,
        soft_del_gen: u64,
        field_infos_gen: i64,
        doc_values_gen: i64,
    ) -> Result<Self> {
        Self::open_impl(
            dir,
            name,
            del_gen,
            soft_del_gen,
            field_infos_gen,
            doc_values_gen,
            true,
        )
    }

    /// The native-format state; the caller has checked the segment is native.
    pub(crate) fn native(&self) -> &NativeData {
        // every caller has dispatched on `self.data` first; a Lucene segment never
        // reaches here (its methods return early with the Lucene results)
        #[allow(clippy::unreachable)] // explicit format string, not a bare panic
        {
            match &self.data {
                SegmentData::Native(n) => n,
                SegmentData::Lucene(_) => unreachable!("native() on a Lucene segment"),
            }
        }
    }

    fn open_impl(
        dir: &Path,
        name: &str,
        del_gen: u64,
        soft_del_gen: u64,
        field_infos_gen: i64,
        doc_values_gen: i64,
        include_soft: bool,
    ) -> Result<Self> {
        Self::open_impl_inner(
            dir,
            name,
            del_gen,
            soft_del_gen,
            field_infos_gen,
            doc_values_gen,
            include_soft,
        )
    }

    #[allow(clippy::too_many_lines)] // one linear open path per format
    fn open_impl_inner(
        dir: &Path,
        name: &str,
        del_gen: u64,
        soft_del_gen: u64,
        field_infos_gen: i64,
        doc_values_gen: i64,
        include_soft: bool,
    ) -> Result<Self> {
        let si_file = format!("{name}.si");
        let si_bytes = fs::read(dir.join(&si_file))?;
        if crate::index::lucene::is_lucene_si(&si_bytes) {
            // Apache Lucene's codecs: the compat reader tiers parse the files
            let (info, data) = crate::index::lucene::LuceneSegmentData::open(dir, name)?;
            let live_docs = Self::load_liv(dir, name, del_gen, info.max_doc)?;
            return Ok(Self {
                info,
                del_gen,
                soft_del_gen,
                soft: None,
                include_soft,
                data: SegmentData::Lucene(Box::new(data)),
                live_docs,
            });
        }
        let info = SegmentInfo::decode(&si_bytes, &si_file)?;
        let doc = map(dir, &format!("{name}.doc"))?;
        let pos = map(dir, &format!("{name}.pos"))?;
        let tim = map(dir, &format!("{name}.tim"))?;
        let nrm = map(dir, &format!("{name}.nrm"))?;
        let fdt = map(dir, &format!("{name}.fdt"))?;
        let fdx = map(dir, &format!("{name}.fdx"))?;
        let dvm = if info.format_version >= 2 {
            Some(map(dir, &format!("{name}.dvm"))?)
        } else {
            None
        };
        let pts = match map_opt(dir, &format!("{name}.pts"))? {
            Some(data) => {
                let parsed = crate::index::points::parse(&data, &info.fields)?;
                Some((data, parsed.fields))
            }
            let hard = Self::load_liv(dir, name, del_gen, info.max_doc)?;
            // soft marks ride the shared .sdel sidecar the commit references
            // (the recovery reader `open_include_soft` sees them; the normal
            // reader has them subtracted from live docs). Lucene also marks
            // soft deletes through a designated doc-values field — its column
            // rides a doc-values update generation, and its docs join the same
            // mask, so a Java-written soft-deleted index hides exactly what
            // Java hides.
            let soft = if soft_del_gen > 0 {
                let file = soft_deletes_file(name, soft_del_gen);
                Some(crate::index::live_docs::SoftDeletes::decode(
                    &fs::read(dir.join(&file))?,
                    info.max_doc,
                    &file,
                )?)
            } else {
                None
            };
            let dv_updates = if doc_values_gen >= 0 {
                // update generations ride OUTSIDE the compound file as plain
                // per-generation files (`_X_N_{suffix}.dvd`)
                let plain = crate::index::lucene::reader::SegmentFiles::Plain {
                    dir: dir.to_path_buf(),
                    name: name.to_string(),
                };
                Some(crate::index::lucene::LuceneDvReader::open(
                    &plain,
                    data.id(),
                    &format!("{doc_values_gen}_{}", crate::index::lucene::dv_suffix(0)),
                    &info.fields,
                    info.max_doc,
                )?)
            } else {
                None
            };
            let mut soft = soft;
            let soft_field = info.fields.iter().find(|f| f.soft_deletes);
            let column = soft_field.and_then(|field| {
                data.dv_column(field.number).or_else(|| {
                    dv_updates
                        .as_ref()
                        .and_then(|u| u.columns.get(&field.number))
                        .map(Vec::as_slice)
                })
            });
            if let Some(column) = column {
                for (doc, values) in column.iter().enumerate() {
                    if values
                        .iter()
                        .any(|v| matches!(v, crate::index::doc_values::SortValue::I64(1)))
                    {
                        let doc = u32::try_from(doc).unwrap_or(u32::MAX);
                        if doc < info.max_doc {
                            let marked = soft.get_or_insert_with(|| {
                                crate::index::live_docs::SoftDeletes::all_clear(info.max_doc)
                            });
                            marked.mark(doc);
                        }
                    }
                }
            }
            let live_docs = match (&hard, &soft) {
                // committed .liv generations already exclude the soft marks
                // (the writer materializes them); recovery adds them back
                (hard, Some(soft)) if include_soft => {
                    let mut eff = hard
                        .clone()
                        .unwrap_or_else(|| LiveDocs::all_live(info.max_doc));
                    for d in soft.iter_marked() {
                        eff.restore(d);
                    }
                    Some(eff)
                }
                (hard, Some(soft)) => {
                    let mut eff = hard
                        .clone()
                        .unwrap_or_else(|| LiveDocs::all_live(info.max_doc));
                    for d in soft.iter_marked() {
                        eff.delete(d);
                    }
                    Some(eff)
                }
                (hard, None) => hard.clone(),
            };
            return Ok(Self {
                info,
                del_gen,
                soft_del_gen,
                soft,
                include_soft,
                data: SegmentData(Box::new(data)),
                live_docs,
            });
        }
        let (live_docs, soft) =
            Self::load_delete_state(dir, name, info.max_doc, del_gen, soft_del_gen, include_soft)?;
        Ok(Self {
            info,
            del_gen,
            soft_del_gen,
            soft,
            include_soft,
            data: SegmentData::Native(Box::new(NativeData {
                dvm,
                dv,
                pts,
                vec,
                stored_index,
                stored_cache: std::sync::Mutex::new((u32::MAX, Vec::new())),
                numeric,
                doc,
                pos,
                tim,
                nrm,
                fdt,
                fdx,
                terms,
            })),
            live_docs,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// The index sort of this segment, if any: documents are stored in that order
    /// (`None` = insertion order).
    #[must_use]
    pub fn index_sort(&self) -> Option<&[crate::search::SortField]> {
        self.info.index_sort()
    }

    #[must_use]
    pub const fn max_doc(&self) -> u32 {
        self.info.max_doc
    }
    pub fn num_docs(&self) -> u32 {
        self.live_docs
            .as_ref()
            .map_or(self.info.max_doc, LiveDocs::num_live)
    }
    #[must_use]
    pub const fn del_gen(&self) -> u64 {
        self.del_gen
    }
    #[must_use]
    pub const fn soft_del_gen(&self) -> u64 {
        self.soft_del_gen
    }
    #[must_use]
    pub const fn live_docs(&self) -> Option<&LiveDocs> {
        self.live_docs.as_ref()
    }
    /// Raw soft-delete marks; `None` when the segment has none. Marked docs are already
    /// excluded from [`Self::live_docs`] unless the reader runs in recovery mode.
    #[must_use]
    pub const fn soft_docs(&self) -> Option<&crate::index::live_docs::SoftDeletes> {
        self.soft.as_ref()
    }
    /// Whether soft-deleted documents are visible to this reader (recovery mode).
    #[must_use]
    pub const fn include_soft(&self) -> bool {
        self.include_soft
    }
    #[must_use]
    pub const fn field_infos(&self) -> &FieldInfos {
        &self.info.fields
    }
    #[must_use]
    pub fn field_stats(&self, field: &str) -> Option<&FieldStats> {
        self.info
            .fields
            .get(field)
            .and_then(|f| self.info.field_stats(f.number))
    }

    /// Document IDs with a point of `field` inside the bounds (sortable bits), from the
    /// `.pts` file; `None` when the segment carries no points for the field.
    pub(crate) fn points_range_docs(
        &self,
        field: &str,
        lower: &std::ops::Bound<SortValue>,
        upper: &std::ops::Bound<SortValue>,
    ) -> Option<Vec<u32>> {
        if let SegmentData::Lucene(data) = &self.data {
            let info = self.info.fields.get(field)?;
            let points = data.points.as_ref()?.field(info.number)?;
            return Some(
                points.range_docs(&Self::to_bits_bound(lower)?, &Self::to_bits_bound(upper)?),
            );
        }
        let (data, layouts) = self.native().pts.as_ref()?;
        let layout = layouts.get(&self.info.fields.get(field)?.number)?;
        let view = crate::index::points::PointsView::new(layout, data);
        let bound_u64 = |b: &std::ops::Bound<SortValue>| -> Option<std::ops::Bound<u64>> {
            match b {
                std::ops::Bound::Unbounded => Some(std::ops::Bound::Unbounded),
                std::ops::Bound::Included(SortValue::I64(v)) => Some(std::ops::Bound::Included(
                    crate::index::doc_values::sortable_i64(*v),
                )),
                std::ops::Bound::Excluded(SortValue::I64(v)) => Some(std::ops::Bound::Excluded(
                    crate::index::doc_values::sortable_i64(*v),
                )),
                std::ops::Bound::Included(SortValue::F64(v)) => Some(std::ops::Bound::Included(
                    crate::index::doc_values::sortable_f64_bits(v.to_bits()),
                )),
                std::ops::Bound::Excluded(SortValue::F64(v)) => Some(std::ops::Bound::Excluded(
                    crate::index::doc_values::sortable_f64_bits(v.to_bits()),
                )),
                _ => None,
            }
        };
        let lower = bound_u64(lower)?;
        let upper = bound_u64(upper)?;
        Some(view.range_docs(&lower, &upper))
    }

    /// The segment's HNSW vector field of `name`, for knn search.
    pub(crate) fn vector_field(&self, name: &str) -> Option<&crate::index::vector::VectorField> {
        if let SegmentData::Lucene(data) = &self.data {
            let info = self.info.fields.get(name)?;
            return data.vectors.as_ref()?.field(info.number);
        }
        let number = self.info.fields.get(name)?.number;
        self.native().vec.as_ref()?.1.get(&number)
    }

    /// Distinct document count with a point of `field` inside the bounds (sortable bits),
    /// via whole-leaf counting; `None` when the segment carries no points for the field.
    pub(crate) fn points_count_docs(
        &self,
        field: &str,
        lower: &std::ops::Bound<SortValue>,
        upper: &std::ops::Bound<SortValue>,
    ) -> Option<u64> {
        if let SegmentData::Lucene(data) = &self.data {
            let info = self.info.fields.get(field)?;
            let points = data.points.as_ref()?.field(info.number)?;
            return Some(
                points.count_range(&Self::to_bits_bound(lower)?, &Self::to_bits_bound(upper)?),
            );
        }
        let (data, layouts) = self.native().pts.as_ref()?;
        let layout = layouts.get(&self.info.fields.get(field)?.number)?;
        let view = crate::index::points::PointsView::new(layout, data);
        let bound_u64 = |b: &std::ops::Bound<SortValue>| -> Option<std::ops::Bound<u64>> {
            match b {
                std::ops::Bound::Unbounded => Some(std::ops::Bound::Unbounded),
                std::ops::Bound::Included(SortValue::I64(v)) => Some(std::ops::Bound::Included(
                    crate::index::doc_values::sortable_i64(*v),
                )),
                std::ops::Bound::Excluded(SortValue::I64(v)) => Some(std::ops::Bound::Excluded(
                    crate::index::doc_values::sortable_i64(*v),
                )),
                std::ops::Bound::Included(SortValue::F64(v)) => Some(std::ops::Bound::Included(
                    crate::index::doc_values::sortable_f64_bits(v.to_bits()),
                )),
                std::ops::Bound::Excluded(SortValue::F64(v)) => Some(std::ops::Bound::Excluded(
                    crate::index::doc_values::sortable_f64_bits(v.to_bits()),
                )),
                _ => None,
            }
        };
        let mut postings = self.postings(term_info, &meta, false, false);
        let live = self.live_docs();

        // use this path when the term's postings walk is cheap relative to the
        // chase (whose lead first materializes the range's document list — a
        // full scan of the field's points): roughly doc_freq under ~50k. The
        // shape depends on which side is smaller:
        // - df <= slice: a bitset over the slice's docs, tested per posting
        // - df > slice: a bitset over the term's docs (grown during one
        //   postings walk), tested per slice entry
        let df = usize::try_from(meta.doc_freq).unwrap_or(usize::MAX);
        if df > 50_000 {
            return None;
        }
        if df <= slice.len() {
            let highest = slice.last().map_or(0, |(_, doc)| *doc);
            let mut in_range = vec![0u64; highest as usize / 64 + 1];
            for (_, doc) in slice {
                in_range[(*doc as usize) / 64] |= 1u64 << (*doc as usize % 64);
            }
            let mut n = 0u64;
            let mut d = postings.next_doc();
            while d != NO_MORE_DOCS {
                let doc = u32::try_from(d).unwrap_or(u32::MAX);
                if in_range[doc as usize / 64] & (1u64 << (doc as usize % 64)) != 0
                    && live.is_none_or(|l| l.get(doc))
                {
                    n += 1;
                }
                d = postings.next_doc();
            }
            return Some(n);
        }
        let mut has_term: Vec<u64> = Vec::new();
        let mut d = postings.next_doc();
        while d != NO_MORE_DOCS {
            let doc = d as usize;
            if doc / 64 >= has_term.len() {
                has_term.resize(doc / 64 + 1, 0);
            }
            has_term[doc / 64] |= 1u64 << (doc % 64);
            d = postings.next_doc();
        }
        let mut n = 0u64;
        for (_, doc) in slice {
            let word = *doc as usize / 64;
            if word < has_term.len()
                && has_term[word] & (1u64 << (*doc as usize % 64)) != 0
                && live.is_none_or(|l| l.get(*doc))
            {
                n += 1;
            }
        }
        Some(n)
    }

    /// Distinct documents with a point of `field` inside the box.
    pub(crate) fn points_box_count(
        &self,
        field: &str,
        lower: &[i64],
        upper: &[i64],
    ) -> Option<u64> {
        let docs = self.points_box_docs(field, lower, upper)?;
        Some(u64::try_from(docs.len()).unwrap_or(u64::MAX))
    }

    /// Per-document point values of `field` (ascending), for merges.
    pub(crate) fn points_rows(&self, field: &str) -> Option<Vec<Vec<u64>>> {
        if let SegmentData::Lucene(data) = &self.data {
            let info = self.info.fields.get(field)?;
            let points = data.points.as_ref()?.field(info.number)?;
            return Some(points.rows(self.info.max_doc));
        }
        let (data, layouts) = self.native().pts.as_ref()?;
        let layout = layouts.get(&self.info.fields.get(field)?.number)?;
        Some(crate::index::points::PointsView::new(layout, data).rows(self.info.max_doc))
    }

    /// A point bound's sortable bits: only numeric values carry points.
    const fn to_bits_bound(bound: &std::ops::Bound<SortValue>) -> Option<std::ops::Bound<u64>> {
        match bound {
            std::ops::Bound::Unbounded => Some(std::ops::Bound::Unbounded),
            std::ops::Bound::Included(SortValue::I64(v)) => Some(std::ops::Bound::Included(
                crate::index::doc_values::sortable_i64(*v),
            )),
            std::ops::Bound::Excluded(SortValue::I64(v)) => Some(std::ops::Bound::Excluded(
                crate::index::doc_values::sortable_i64(*v),
            )),
            std::ops::Bound::Included(SortValue::F64(v)) => Some(std::ops::Bound::Included(
                crate::index::doc_values::sortable_f64_bits(v.to_bits()),
            )),
            std::ops::Bound::Excluded(SortValue::F64(v)) => Some(std::ops::Bound::Excluded(
                crate::index::doc_values::sortable_f64_bits(v.to_bits()),
            )),
            _ => None,
        }
    }

    /// Key access over a field's column, in either storage generation.
    pub(crate) fn column_keys(&self, field: &str) -> Option<ColumnKeys<'_>> {
        if let SegmentData::Lucene(data) = &self.data {
            let info = self.info.fields.get(field)?;
            return data.dv_column(info.number).map(ColumnKeys::Ram);
        }
        let number = self.info.fields.get(field)?.number;
        match &self.native().dv {
            DvStore::Ram(columns) => Some(ColumnKeys::Ram(columns.get(&number)?)),
            DvStore::Mmap(layouts) => Some(ColumnKeys::View(doc_values::ColumnView::new(
                layouts.get(&number)?,
                self.native().dvm.as_deref()?,
            ))),
        }
    }

    /// Smallest doc value of a segment-local document (all values are stored ascending).
    #[must_use]
    pub fn doc_value(&self, field: &str, doc: u32) -> Option<SortValue> {
        self.column_keys(field)?.selector_value(doc, false)
    }

    /// All doc values of a segment-local document, ascending.
    pub(crate) fn all_values(&self, field: &str, doc: u32) -> Vec<SortValue> {
        match self.column_keys(field) {
            Some(ColumnKeys::Ram(values)) => {
                values.get(usize_from(doc)).cloned().unwrap_or_default()
            }
            _ => Vec::new(),
        }
    }

    /// Segment-local IDs of documents carrying at least one value for `field`.
    pub(crate) fn docs_with_value(&self, field: &str) -> Vec<u32> {
        if let SegmentData::Lucene(data) = &self.data {
            let Some(info) = self.info.fields.get(field) else {
                return Vec::new();
            };
            return data
                .dv
                .columns
                .get(&info.number)
                .map(|values| {
                    values
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_empty())
                        .filter_map(|(k, _)| u32::try_from(k).ok())
                        .collect()
                })
                .unwrap_or_default();
        }
        let Some(number) = self.info.fields.get(field).map(|f| f.number) else {
            return Vec::new();
        };
        match (&self.native().dv, self.native().dvm.as_deref()) {
            (DvStore::Mmap(layouts), Some(data)) => layouts
                .get(&number)
                .map(|layout| doc_values::ColumnView::new(layout, data).docs_with_values())
                .unwrap_or_default(),
            (DvStore::Ram(columns), _) => columns
                .get(&number)
                .map(|column| {
                    (0..self.info.max_doc)
                        .filter(|&d| column.get(usize_from(d)).is_some_and(|v| !v.is_empty()))
                        .collect()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn range_docs(
        &self,
        field: &str,
        lower: &std::ops::Bound<SortValue>,
        upper: &std::ops::Bound<SortValue>,
    ) -> Vec<u32> {
        // Lucene segments keep columns in RAM: the range scan walks them
        if let SegmentData::Lucene(data) = &self.data {
            let Some(info) = self.info.fields.get(field) else {
                return Vec::new();
            };
            let Some(column) = data.dv_column(info.number) else {
                return Vec::new();
            };
            let in_range = |v: &SortValue| -> bool {
                let lower_ok = match lower {
                    std::ops::Bound::Unbounded => true,
                    std::ops::Bound::Included(b) => v.compare(b) != std::cmp::Ordering::Less,
                    std::ops::Bound::Excluded(b) => v.compare(b) == std::cmp::Ordering::Greater,
                };
                let upper_ok = match upper {
                    std::ops::Bound::Unbounded => true,
                    std::ops::Bound::Included(b) => v.compare(b) != std::cmp::Ordering::Greater,
                    std::ops::Bound::Excluded(b) => v.compare(b) == std::cmp::Ordering::Less,
                };
                lower_ok && upper_ok
            };
            return column
                .iter()
                .enumerate()
                .filter_map(|(doc, values)| {
                    values
                        .iter()
                        .any(in_range)
                        .then_some(u32::try_from(doc).unwrap_or(u32::MAX))
                })
                .collect();
        }
        self.info
            .fields
            .get(field)
            .and_then(|f| self.native().numeric.get(&f.number))
            .map_or_else(Vec::new, |index| index.range(lower, upper))
    }

    /// The term dictionary of `field` by name (for multi-term query expansion).
    pub(crate) fn field_terms_by_name(&self, field: &str) -> Option<&FieldTerms> {
        if let SegmentData::Lucene(_) = &self.data {
            // Lucene segments expose terms through `terms_intersect`
            return None;
        }
        self.field_terms(self.info.fields.get(field)?.number)
    }

    /// Lucene-style count for multi-term queries: the sum of the matching terms' document
    /// frequencies (approximate — overcounts documents matching several terms). Blocks the
    /// automaton fully covers count via their `.tim` v2 aggregate without a decode.
    pub(crate) fn multi_term_doc_freq_sum(
        &self,
        field: &str,
        aut: &crate::automaton::Automaton,
    ) -> u64 {
        if let SegmentData::Lucene(data) = &self.data {
            let Some(info) = self.info.fields.get(field) else {
                return 0;
            };
            if data.terms.field(info.number).is_none() {
                return 0;
            }
            let mut total = 0u64;
            for (term, meta) in data.iter_terms(info.number).unwrap_or_default() {
                if aut.run(&term) {
                    total = total.saturating_add(u64::from(meta.doc_freq));
                }
            }
            return total;
        }
        self.field_terms_by_name(field)
            .map_or(0, |terms| terms.doc_freq_sum(aut, &self.native().tim))
    }

    /// Every (term, meta) whose term the automaton accepts, in dictionary order.
    pub(crate) fn terms_intersect(
        &self,
        field: &str,
        aut: &crate::automaton::Automaton,
    ) -> Vec<(Vec<u8>, TermMeta)> {
        if let SegmentData::Lucene(data) = &self.data {
            let Some(info) = self.info.fields.get(field) else {
                return Vec::new();
            };
            return data
                .iter_terms(info.number)
                .unwrap_or_default()
                .into_iter()
                .filter(|(term, _)| aut.run(term))
                .collect();
        }
        self.field_terms_by_name(field)
            .map_or(Vec::new(), |terms| terms.intersect(aut, &self.native().tim))
    }

    pub(crate) fn field_terms(&self, number: u32) -> Option<&FieldTerms> {
        if let SegmentData::Lucene(_) = &self.data {
            return None;
        }
        self.native().terms.get(&number)
    }

    /// Postings metadata of `term` in `field`, if present.
    #[must_use]
    pub fn term_meta(&self, field: &str, term: &[u8]) -> Option<(FieldInfo, TermMeta)> {
        let f = self.info.fields.get(field)?;
        if let SegmentData::Lucene(data) = &self.data {
            let meta = data.term_meta(f.number, term).ok()??;
            return Some((f.clone(), meta));
        }
        let meta = self
            .field_terms(f.number)?
            .lookup(&self.native().tim, term)?;
        Some((f.clone(), meta))
    }

    pub(crate) fn terms_iter(&self, number: u32) -> Option<TermsIter<'_>> {
        if let SegmentData::Lucene(data) = &self.data {
            let field = data.terms.field(number)?;
            let terms = data.terms.iter_terms(field).ok()?;
            // `current` starts empty: it only serves the lending contract (the
            // returned slice lives until the next call); seeding it from the
            // iterator would swallow the first term of the field
            return Some(TermsIter::Materialized {
                terms: terms.into_iter(),
                current: (Vec::new(), TermMeta::default()),
            });
        }
        Some(self.field_terms(number)?.cursor(&self.native().tim))
    }

    #[must_use]
    pub fn postings(
        &self,
        field: &FieldInfo,
        meta: &TermMeta,
        needs_positions: bool,
        needs_offsets: bool,
    ) -> Box<PostingsEnum<'_>> {
        if let SegmentData::Lucene(data) = &self.data {
            // offsets live in .pay for the Lucene formats (the .pos stream does
            // not carry them); the .pay offset reader has not landed, so offsets
            // requests read positions only
            let features = IndexedFeatures {
                freqs: field.index_options.has_freqs(),
                positions: field.index_options.has_positions(),
                offsets: false,
            };
            let empty: &[u8] = &[];
            return PostingsEnum::new(
                &data.terms.doc,
                data.terms.pos.as_ref().map_or(empty, |p| &p[..]),
                meta,
                features,
                needs_positions,
                false,
            );
        }
        let features = IndexedFeatures {
            freqs: field.index_options.has_freqs(),
            positions: field.index_options.has_positions(),
            offsets: field.index_options.has_offsets(),
            payloads: field.store_payloads && field.index_options.has_positions(),
        };
        let empty: &[u8] = &[];
        PostingsEnum::new(
            &self.native().doc,
            &self.native().pos,
            meta,
            features,
            needs_positions,
            needs_offsets,
        )
    }

    /// One norm byte per document, if the field has norms.
    #[must_use]
    pub fn norms(&self, number: u32) -> Option<&[u8]> {
        if let SegmentData::Lucene(data) = &self.data {
            return data.norms(number);
        }
        self.native().nrm.get(norms_range(
            self.info.field_stats(number)?,
            self.info.max_doc,
        )?)
    }

    pub(crate) fn stored_raw(&self, doc: u32) -> Result<Vec<u8>> {
        if let SegmentData::Lucene(data) = &self.data {
            return data.stored_raw(doc);
        }
        StoredFieldsReader::open(
            &self.native().fdt,
            &self.native().stored_index,
            &self.native().stored_cache,
        )?
        .raw(doc)
    }

    /// The stored fields of `doc` (segment-local ID).
    ///
    /// # Errors
    /// [`Error::Corrupt`](crate::Error::Corrupt) if the stored fields are damaged, or
    /// `IllegalArgument`-style corruption errors for out-of-range doc IDs.
    pub fn document(&self, doc: u32) -> Result<Document> {
        let values = match &self.data {
            SegmentData::Lucene(data) => {
                crate::index::stored::decode_record(&data.stored_raw(doc)?)?
            }
            SegmentData::Native(_) => StoredFieldsReader::open(
                &self.native().fdt,
                &self.native().stored_index,
                &self.native().stored_cache,
            )?
            .document(doc)?,
        };
        let mut d = Document::new();
        for (number, value) in values {
            let name = self
                .info
                .fields
                .by_number(number)
                .ok_or_else(|| corrupt("stored field with unknown number"))?;
            d.add(Field::new(name.name.clone(), value, FieldType::STORED_ONLY));
        }
        Ok(d)
    }

    /// Verifies the checksum of every file of this segment.
    ///
    /// # Errors
    /// [`Error::Corrupt`](crate::Error::Corrupt) naming the first file that fails.
    pub fn check_integrity(&self) -> Result<()> {
        if let SegmentData::Lucene(data) = &self.data {
            return data.check_integrity();
        }
        if let Some(data) = &self.native().dvm {
            verify_checksum(data, &format!("{}.dvm", self.info.name))?;
        }
        if let Some((data, _)) = &self.native().pts {
            verify_checksum(data, &format!("{}.pts", self.info.name))?;
        }
        for (data, ext) in [
            (&self.native().doc, "doc"),
            (&self.native().pos, "pos"),
            (&self.native().tim, "tim"),
            (&self.native().nrm, "nrm"),
            (&self.native().fdt, "fdt"),
            (&self.native().fdx, "fdx"),
        ] {
            verify_checksum(data, &format!("{}.{ext}", self.info.name))?;
        }
        Ok(())
    }
}
