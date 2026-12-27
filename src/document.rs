//! Documents and fields, mirroring Lucene's `Document`, `Field`, `FieldType`, `TextField`,
//! `StringField` and `StoredField`.

use crate::index::doc_values::sortable_i64;

/// What an indexed field records in its postings (Lucene's `IndexOptions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexOptions {
    /// Not indexed.
    None,
    /// Doc IDs only: matches, but no term frequencies (scores use freq = 1).
    Docs,
    /// Doc IDs and term frequencies.
    DocsAndFreqs,
    /// Doc IDs, frequencies and positions (needed for phrase queries).
    DocsAndFreqsAndPositions,
    /// Like [`IndexOptions::DocsAndFreqsAndPositions`] plus token start/end byte offsets
    /// (needed for highlighting).
    DocsAndFreqsAndPositionsAndOffsets,
}

impl IndexOptions {
    #[must_use]
    pub fn has_freqs(self) -> bool {
        self >= Self::DocsAndFreqs
    }
    /// Indexed, but without the positions phrase queries need.
    #[must_use]
    pub fn is_indexed_without_positions(self) -> bool {
        self != Self::None && !self.has_positions()
    }
    #[must_use]
    pub fn has_positions(self) -> bool {
        self >= Self::DocsAndFreqsAndPositions
    }
    #[must_use]
    pub const fn has_offsets(self) -> bool {
        matches!(self, Self::DocsAndFreqsAndPositionsAndOffsets)
    }
}

/// How a field is indexed and stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocValuesType {
    /// Per-document 64-bit integers (Lucene `NumericDocValues`/`SortedNumericDocValues`).
    I64,
    /// Per-document finite doubles (Lucene `NumericDocValues`/`SortedNumericDocValues`).
    F64,
    /// Per-document UTF-8 terms with a shared dictionary
    /// (Lucene `SortedDocValues`/`SortedSetDocValues`).
    Keyword,
    /// Per-document raw bytes with a shared dictionary (Lucene `BinaryDocValues`).
    Binary,
}

impl DocValuesType {
    /// Numeric kinds compare by value; the others by their dictionary bytes.
    pub(crate) const fn is_numeric(self) -> bool {
        matches!(self, Self::I64 | Self::F64)
    }
}

/// Postings, storage and single-valued column configuration.
#[allow(clippy::struct_excessive_bools)] // mirrors Lucene's FieldInfo flags
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldType {
    pub doc_values: Option<DocValuesType>,
    pub index_options: IndexOptions,
    /// Run the value through the analyzer (otherwise the whole value is one token).
    pub tokenized: bool,
    /// Keep the original value so it can be retrieved with search results.
    pub stored: bool,
    /// Skip length normalization (one byte per document per field otherwise).
    pub omit_norms: bool,
    /// Index numeric values as points (Lucene's BKD points) for range filters; the
    /// variant selects the value type (`Some(I64)` for `point_i64`, `Some(F64)` for
    /// `point_f64`, `None` for no points).
    pub point_kind: Option<DocValuesType>,
    /// Point dimension count (Lucene's `pointDimensionCount`): 1 for `point_i64`/
    /// `point_f64`, more for N-dimensional long points.
    pub point_dims: u32,
    /// Bytes per point dimension (Lucene's `pointNumBytes`): 8 for i64/f64
    /// values, 4 for the encoded lat/lon halves of geo points.
    pub point_num_bytes: u32,
    /// The field carries a dense knn vector of this dimension with this similarity
    /// (Lucene's `KnnFloatVectorField`).
    pub vector: Option<(u32, VectorSim)>,
    /// The knn vectors are scalar-quantized
    /// (`Lucene104ScalarQuantizedVectorsFormat`) instead of the default HNSW format.
    pub vector_quantized: bool,
    /// Per-position payloads ride the postings (Lucene's `FieldInfo.storePayloads`).
    pub payloads: bool,
}

impl FieldType {
    /// Lucene's `TextField.TYPE_NOT_STORED`: tokenized, with frequencies, positions and norms.
    pub const TEXT: Self = Self {
        doc_values: None,
        index_options: IndexOptions::DocsAndFreqsAndPositions,
        tokenized: true,
        stored: false,
        omit_norms: false,
        point_kind: None,
        point_dims: 1,
        point_num_bytes: 8,
        vector: None,
        vector_quantized: false,
        payloads: false,
    };
    /// Lucene's `StringField.TYPE_NOT_STORED`: the exact value as a single token, docs only.
    pub const STRING: Self = Self {
        doc_values: None,
        index_options: IndexOptions::Docs,
        tokenized: false,
        stored: false,
        omit_norms: true,
        point_kind: None,
        point_dims: 1,
        point_num_bytes: 8,
        vector: None,
        vector_quantized: false,
        payloads: false,
    };
    /// Lucene's `StoredField.TYPE`: stored, not indexed.
    pub const STORED_ONLY: Self = Self {
        doc_values: None,
        index_options: IndexOptions::None,
        tokenized: false,
        stored: true,
        omit_norms: true,
        point_kind: None,
        point_dims: 1,
        point_num_bytes: 8,
        vector: None,
        vector_quantized: false,
        payloads: false,
    };

    #[must_use]
    pub const fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }
    #[must_use]
    pub const fn with_index_options(mut self, options: IndexOptions) -> Self {
        self.index_options = options;
        self
    }
    #[must_use]
    pub const fn with_omit_norms(mut self, omit: bool) -> Self {
        self.omit_norms = omit;
        self
    }
    #[must_use]
    pub const fn with_payloads(mut self, payloads: bool) -> Self {
        self.payloads = payloads;
        self
    }
    #[must_use]
    pub fn is_indexed(&self) -> bool {
        self.index_options != IndexOptions::None
    }
}

/// Whether a convenience field constructor also stores the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Yes,
    No,
}

/// Similarity function for knn vector fields (Lucene's `VectorSimilarityFunction`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorSim {
    /// `1 / (1 + euclidean distance)` (Lucene's `EUCLIDEAN`).
    Euclidean,
    /// `(1 + dot) / 2`, for unit-length vectors (Lucene's `DOT_PRODUCT`).
    DotProduct,
    /// `(1 + cosine) / 2` (Lucene's `COSINE`).
    Cosine,
}

impl VectorSim {
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        match self {
            Self::Euclidean => 0,
            Self::DotProduct => 1,
            Self::Cosine => 2,
        }
    }

    #[must_use]
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Euclidean),
            1 => Some(Self::DotProduct),
            2 => Some(Self::Cosine),
            _ => None,
        }
    }
}

/// A field value. Only `Text` can be indexed; all variants can be stored.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    Text(String),
    Bytes(Vec<u8>),
    I64(i64),
    F64(f64),
}

impl FieldValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }
}

impl From<&str> for FieldValue {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}
impl From<String> for FieldValue {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}
impl From<Vec<u8>> for FieldValue {
    fn from(b: Vec<u8>) -> Self {
        Self::Bytes(b)
    }
}
impl From<i64> for FieldValue {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}
impl From<f64> for FieldValue {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

/// Little-endian f32 bytes (the stored form of a knn vector value).
#[must_use]
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Decodes little-endian f32 bytes ( [`Field::knn_vector`] values).
#[must_use]
#[allow(clippy::chunks_exact_to_as_chunks)] // array_chunks is still unstable
pub fn f32_from_bytes(b: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(b.len() / 4);
    for chunk in b.chunks_exact(4) {
        if let Ok(arr) = <[u8; 4]>::try_from(chunk) {
            out.push(f32::from_le_bytes(arr));
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub value: FieldValue,
    pub field_type: FieldType,
    /// One payload per analyzed token, in token order (Lucene's per-position payloads).
    /// Only used when `field_type.payloads` is set; a token-count mismatch is an
    /// indexing error.
    pub payloads: Vec<Vec<u8>>,
}

impl Field {
    /// Indexed numeric point (Lucene's `LongPoint`): filters by range without doc
    /// values. A document may carry several points of one field (multi-valued). Pair
    /// with [`Field::numeric_i64`] when the field must also sort or serve doc-value
    /// ranges, exactly like Lucene's point-plus-doc-values pattern.
    pub fn point_i64(name: impl Into<String>, value: i64) -> Self {
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.point_kind = Some(DocValuesType::I64);
        Self::new(name, value, ft)
    }

    /// Indexed N-dimensional long point (Lucene's `LongPoint` over several
    /// dimensions): each document point packs one sortable big-endian value per
    /// dimension; range filters span every dimension. One value per dimension is
    /// [`Field::point_i64`].
    pub fn point_i64_nd(name: impl Into<String>, values: &[i64]) -> Self {
        let mut packed = Vec::with_capacity(values.len().saturating_mul(8));
        for v in values {
            packed.extend_from_slice(&sortable_i64(*v).to_be_bytes());
        }
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.point_kind = Some(DocValuesType::I64);
        ft.point_dims = u32::try_from(values.len()).unwrap_or(u32::MAX);
        Self {
            name: name.into(),
            value: FieldValue::Bytes(packed),
            field_type: ft,
            payloads: Vec::new(),
        }
    }

    /// Indexed geo point (Lucene's `LatLonPoint`): one (latitude, longitude)
    /// pair quantized into two 4-byte sortable dimensions, exactly Lucene's
    /// encoding; box and distance queries run over the BKD points.
    pub fn lat_lon(name: impl Into<String>, latitude: f64, longitude: f64) -> Self {
        let mut packed = Vec::with_capacity(8);
        packed.extend_from_slice(&crate::index::points::sortable_i32_bytes(
            crate::index::points::encode_latitude(latitude),
        ));
        packed.extend_from_slice(&crate::index::points::sortable_i32_bytes(
            crate::index::points::encode_longitude(longitude),
        ));
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.point_kind = Some(DocValuesType::I64);
        ft.point_dims = 2;
        ft.point_num_bytes = 4;
        Self {
            name: name.into(),
            value: FieldValue::Bytes(packed),
            field_type: ft,
            payloads: Vec::new(),
        }
    }

    /// Dense knn vector (Lucene's `KnnFloatVectorField`): approximate nearest-neighbor
    /// search over `vector` with `sim`. Not stored; one vector per document per field
    /// (dense in this version, ordinal = document id).
    #[must_use]
    pub fn knn_vector(name: impl Into<String>, vector: &[f32], sim: VectorSim) -> Self {
        let dim = u32::try_from(vector.len()).unwrap_or(u32::MAX);
        Self {
            name: name.into(),
            value: FieldValue::Bytes(f32_bytes(vector)),
            field_type: FieldType {
                doc_values: None,
                index_options: IndexOptions::None,
                tokenized: false,
                stored: false,
                omit_norms: true,
                point_kind: None,
                point_dims: 1,
                point_num_bytes: 8,
                vector: Some((dim, sim)),
                vector_quantized: false,
                payloads: false,
            },
            payloads: Vec::new(),
        }
    }

    /// Indexed double point (Lucene's `DoublePoint`); see [`Field::point_i64`].
    pub fn point_f64(name: impl Into<String>, value: f64) -> Self {
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.point_kind = Some(DocValuesType::F64);
        Self::new(name, value, ft)
    }

    /// Numeric doc value (Lucene `NumericDocValuesField`). A document may carry several
    /// `numeric_i64`/`numeric_f64` fields of the same name; they are kept sorted per document
    /// and sorts read the smallest or largest one (Lucene `SortedNumericDocValues`).
    pub fn numeric_i64(name: impl Into<String>, value: i64, store: Store) -> Self {
        let mut ft = FieldType::STORED_ONLY.stored(store == Store::Yes);
        ft.doc_values = Some(DocValuesType::I64);
        Self::new(name, value, ft)
    }

    /// Numeric doc value; see [`Field::numeric_i64`] for multi-valued documents.
    pub fn numeric_f64(name: impl Into<String>, value: f64, store: Store) -> Self {
        let mut ft = FieldType::STORED_ONLY.stored(store == Store::Yes);
        ft.doc_values = Some(DocValuesType::F64);
        Self::new(name, value, ft)
    }

    /// Keyword doc value (Lucene `SortedDocValuesField`). Repeating the field makes it
    /// multi-valued (Lucene `SortedSetDocValues`).
    pub fn sorted_keyword(name: impl Into<String>, value: impl Into<String>, store: Store) -> Self {
        let mut ft = FieldType::STRING.stored(store == Store::Yes);
        ft.doc_values = Some(DocValuesType::Keyword);
        Self::new(name, value.into(), ft)
    }

    /// Binary doc value (Lucene `BinaryDocValuesField`). Repeating the field makes it
    /// multi-valued, like [`Field::sorted_keyword`].
    pub fn sorted_binary(name: impl Into<String>, value: impl Into<Vec<u8>>, store: Store) -> Self {
        let mut ft = FieldType::STORED_ONLY.stored(store == Store::Yes);
        ft.doc_values = Some(DocValuesType::Binary);
        let bytes: Vec<u8> = value.into();
        Self::new(name, bytes, ft)
    }

    pub fn new(
        name: impl Into<String>,
        value: impl Into<FieldValue>,
        field_type: FieldType,
    ) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
            field_type,
            payloads: Vec::new(),
        }
    }
    /// Full-text field with per-position payloads: `tokens` are indexed at sequential
    /// positions, `payloads[i]` rides token i's position (Lucene's payload-enabled
    /// `TextField`). Not stored; chain `.stored()` via [`Field::new`] for custom setups.
    pub fn payloads(name: impl Into<String>, tokens: &[(&str, &[u8])]) -> Self {
        let value = tokens.iter().map(|(t, _)| *t).collect::<Vec<_>>().join(" ");
        Self {
            name: name.into(),
            value: FieldValue::Text(value),
            field_type: FieldType::TEXT.with_payloads(true),
            payloads: tokens.iter().map(|(_, p)| p.to_vec()).collect(),
        }
    }
    /// Attaches per-token payloads to an existing field (token order; see
    /// [`Field::payloads`]).
    #[must_use]
    pub fn with_token_payloads(mut self, payloads: Vec<Vec<u8>>) -> Self {
        self.field_type.payloads = true;
        self.payloads = payloads;
        self
    }
    /// Full-text field (Lucene `TextField`).
    pub fn text(name: impl Into<String>, value: impl Into<String>, store: Store) -> Self {
        Self::new(
            name,
            value.into(),
            FieldType::TEXT.stored(store == Store::Yes),
        )
    }
    /// Tokenized text indexed with positions AND token byte offsets (highlighting needs
    /// them; Lucene's `DOCS_AND_FREQS_AND_POSITIONS_AND_OFFSETS`).
    #[must_use]
    pub fn text_offsets(name: impl Into<String>, value: impl Into<String>, store: Store) -> Self {
        Self::new(
            name,
            value.into(),
            FieldType::TEXT
                .with_index_options(IndexOptions::DocsAndFreqsAndPositionsAndOffsets)
                .stored(store == Store::Yes),
        )
    }

    /// Exact-match keyword field such as an ID or tag (Lucene `StringField`).
    pub fn string(name: impl Into<String>, value: impl Into<String>, store: Store) -> Self {
        Self::new(
            name,
            value.into(),
            FieldType::STRING.stored(store == Store::Yes),
        )
    }
    /// Stored-only field (Lucene `StoredField`).
    pub fn stored(name: impl Into<String>, value: impl Into<FieldValue>) -> Self {
        Self::new(name, value, FieldType::STORED_ONLY)
    }
}

/// A document: an ordered list of fields. A field name may repeat (multi-valued field).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Document {
    fields: Vec<Field>,
}

impl Document {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, field: Field) -> &mut Self {
        self.fields.push(field);
        self
    }
    /// Builder-style `add`.
    #[must_use]
    pub fn with(mut self, field: Field) -> Self {
        self.fields.push(field);
        self
    }
    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }
    /// First value of a field.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&FieldValue> {
        self.fields
            .iter()
            .find(|f| f.name == name)
            .map(|f| &f.value)
    }
    /// First value of a field, if it is text.
    pub fn get_str(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(FieldValue::as_str)
    }
    pub fn get_all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a FieldValue> + 'a {
        self.fields
            .iter()
            .filter(move |f| f.name == name)
            .map(|f| &f.value)
    }
    #[must_use]
    pub const fn len(&self) -> usize {
        self.fields.len()
    }
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}
