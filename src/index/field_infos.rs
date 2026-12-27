//! Per-index field metadata (Lucene's `FieldInfos`). Field numbers are global to an index so
//! segments can be merged without renumbering.

use crate::document::{DocValuesType, FieldType, IndexOptions, VectorSim};
use crate::error::{Error, Result};
use crate::num::{u32_from, usize_from};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // mirrors Lucene's FieldInfo flags
pub struct FieldInfo {
    pub doc_values: Option<DocValuesType>,
    pub name: String,
    pub number: u32,
    pub index_options: IndexOptions,
    pub has_norms: bool,
    /// The field carries indexed numeric points of this value type (range filters).
    pub point_kind: Option<DocValuesType>,
    /// Point dimension count (1 for single-value points, more for N-dimensional
    /// long points).
    pub point_dims: u32,
    /// Bytes per point dimension (8 for i64/f64 values, 4 for geo halves).
    pub point_num_bytes: u32,
    /// The field carries a dense knn vector: dimension and similarity.
    pub vector: Option<(u32, VectorSim)>,
    /// The knn vectors are scalar-quantized (`Lucene104ScalarQuantizedVectorsFormat`)
    /// instead of the default HNSW format.
    pub vector_quantized: bool,
    /// Some document of the field carries more than one doc value (Lucene's
    /// `SORTED_NUMERIC`/`SORTED_SET` against `NUMERIC`/`SORTED`/`BINARY`). Fixed
    /// for the whole index once any segment was written.
    pub dv_multi: bool,
    /// The field designates Lucene's soft-deletes marker: its per-document value
    /// marks the soft-deleted documents (`.fnm` flags bit 0x8).
    pub soft_deletes: bool,
    /// Per-position payloads ride the postings (`.fnm` flags bit 0x4).
    pub store_payloads: bool,
}

#[derive(Clone, Debug, Default)]
pub struct FieldInfos {
    by_number: Vec<Option<FieldInfo>>,
    by_name: HashMap<String, u32>,
}

impl FieldInfos {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&FieldInfo> {
        self.by_name.get(name).and_then(|&n| self.by_number(n))
    }
    #[must_use]
    pub fn by_number(&self, number: u32) -> Option<&FieldInfo> {
        self.by_number
            .get(usize_from(number))
            .and_then(Option::as_ref)
    }
    pub fn iter(&self) -> impl Iterator<Item = &FieldInfo> {
        self.by_number.iter().flatten()
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_name.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// Adds `info` with its existing number (used when loading segments).
    pub(crate) fn insert(&mut self, info: FieldInfo) -> Result<()> {
        let merged = match self.get(&info.name) {
            Some(existing) if existing.number != info.number => {
                return Err(Error::Corrupt(format!(
                    "field {} has two numbers",
                    info.name
                )));
            }
            Some(existing) => merge_info(existing, &info)?,
            None => {
                self.by_name.insert(info.name.clone(), info.number);
                info
            }
        };
        let n = usize_from(merged.number);
        if self.by_number.len() <= n {
            self.by_number.resize(n.saturating_add(1), None);
        }
        if let Some(slot) = self.by_number.get_mut(n) {
            *slot = Some(merged);
        }
        Ok(())
    }

    /// Returns the number for a field as indexed with `ft`, registering it if new. Errors if the
    /// field was previously indexed with different options (Lucene enforces the same).
    pub(crate) fn get_or_add(&mut self, name: &str, ft: FieldType) -> Result<u32> {
        let number = match self.get(name) {
            Some(existing) => existing.number,
            None => u32_from(self.by_number.len(), "fields")?,
        };
        self.insert(FieldInfo {
            doc_values: ft.doc_values,
            name: name.to_string(),
            number,
            index_options: ft.index_options,
            has_norms: ft.is_indexed() && !ft.omit_norms,
            point_kind: ft.point_kind,
            point_dims: ft.point_dims,
            point_num_bytes: ft.point_num_bytes,
            vector: ft.vector,
            vector_quantized: ft.vector_quantized,
            dv_multi: false,
            soft_deletes: false,
            store_payloads: ft.payloads && ft.index_options.has_positions(),
        })?;
        Ok(number)
    }

    /// Records that the field is multi-valued (Lucene's `SORTED_NUMERIC` /
    /// `SORTED_SET` doc values kinds).
    pub(crate) fn mark_multi(&mut self, number: u32) {
        if let Some(info) = self
            .by_number
            .get_mut(usize_from(number))
            .and_then(Option::as_mut)
        {
            info.dv_multi = true;
        }
    }
}

/// A stored-only use of a field (options None) is compatible with any indexed use; otherwise
/// index options and norms must agree.
fn merge_info(a: &FieldInfo, b: &FieldInfo) -> Result<FieldInfo> {
    if a.doc_values.is_some() && b.doc_values.is_some() && a.doc_values != b.doc_values {
        return Err(Error::IllegalArgument(format!(
            "cannot change doc values type of {}",
            a.name
        )));
    }
    if a.index_options != IndexOptions::None
        && b.index_options != IndexOptions::None
        && (a.index_options != b.index_options || a.has_norms != b.has_norms)
    {
        return Err(Error::IllegalArgument(format!(
            "cannot change field \"{}\" from index options={:?}, norms={} to {:?}, norms={}",
            a.name, a.index_options, a.has_norms, b.index_options, b.has_norms
        )));
    }
    if let (Some(ak), Some(bk)) = (a.point_kind, b.point_kind)
        && ak != bk
    {
        return Err(Error::IllegalArgument(format!(
            "cannot change point value type of {}",
            a.name
        )));
    }
    if a.point_kind.is_some() && b.point_kind.is_some() && a.point_dims != b.point_dims {
        return Err(Error::IllegalArgument(format!(
            "cannot change point dimension count of {}",
            a.name
        )));
    }
    if a.point_kind.is_some() && b.point_kind.is_some() && a.point_num_bytes != b.point_num_bytes {
        return Err(Error::IllegalArgument(format!(
            "cannot change point num bytes of {}",
            a.name
        )));
    }
    if let (Some((ad, asim)), Some((bd, bsim))) = (a.vector, b.vector)
        && (ad != bd || asim != bsim)
    {
        return Err(Error::IllegalArgument(format!(
            "cannot change vector dimension or similarity of {}",
            a.name
        )));
    }
    let mut merged = if a.index_options == IndexOptions::None {
        b.clone()
    } else {
        a.clone()
    };
    merged.doc_values = a.doc_values.or(b.doc_values);
    merged.point_kind = a.point_kind.or(b.point_kind);
    merged.point_dims = if a.point_kind.is_some() {
        a.point_dims
    } else {
        b.point_dims
    };
    merged.point_num_bytes = if a.point_kind.is_some() {
        a.point_num_bytes
    } else {
        b.point_num_bytes
    };
    merged.vector = a.vector.or(b.vector);
    merged.dv_multi = a.dv_multi || b.dv_multi;
    Ok(merged)
}
