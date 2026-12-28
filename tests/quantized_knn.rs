//! Quantized vector fields are searchable: `Query::knn` over a field written
//! through the quantized format returns the exact nearest neighbors (the raw
//! float delegate is scanned with the field's similarity), and plain HNSW
//! fields in the same segment keep their graph search.

#![allow(clippy::unwrap_used)] // test assertions panic on failure anyway

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::document::FieldValue;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    Document, Field, FieldType, IndexSearcher, IndexWriter, IndexWriterConfig, Query, VectorSim,
};

/// One document carrying both a quantized and a plain vector field plus a
/// stored id (every document must carry every vector field — the dense
/// invariant).
fn add_doc(w: &IndexWriter, id: u32, qv: [f32; 4], hw: [f32; 4]) {
    let doc = Document::new()
        .with(quantized_field(qv))
        .with(plain_field(hw))
        .with(Field::string("id", id.to_string(), lucene_rs::Store::Yes));
    w.add_document(&doc).unwrap();
}

fn quantized_field(vals: [f32; 4]) -> Field {
    let mut ft = FieldType::STORED_ONLY.stored(false);
    ft.vector = Some((4, VectorSim::DotProduct));
    ft.vector_quantized = true;
    let mut bytes = Vec::with_capacity(16);
    for v in &vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Field::new("qv", FieldValue::Bytes(bytes), ft)
}

fn plain_field(vals: [f32; 4]) -> Field {
    let mut ft = FieldType::STORED_ONLY.stored(false);
    ft.vector = Some((4, VectorSim::DotProduct));
    let mut bytes = Vec::with_capacity(16);
    for v in &vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Field::new("hw", FieldValue::Bytes(bytes), ft)
}

fn stored_ids(s: &IndexSearcher, hits: &lucene_rs::TopDocs) -> Vec<String> {
    hits.score_docs
        .iter()
        .map(|h| {
            s.doc(h.doc)
                .unwrap()
                .get_str("id")
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

#[test]
fn quantized_knn_returns_exact_neighbors() {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap();
    // dot products with the query [1, 0, 0, 0]: 0.6, 0.5, 0.5, 0.9, 0.35
    add_doc(&w, 0, [0.6, 0.0, 0.0, 0.09], [0.1, 0.0, 0.0, 0.9]);
    add_doc(&w, 1, [0.5, 0.2, 0.0, 0.08], [0.0, 0.2, 0.0, 0.8]);
    add_doc(&w, 2, [0.5, 0.0, 0.3, 0.07], [0.0, 0.0, 0.3, 0.7]);
    add_doc(&w, 3, [0.9, 0.0, 0.0, 0.06], [0.4, 0.0, 0.0, 0.6]);
    add_doc(&w, 4, [0.35, 0.1, 0.0, 0.05], [0.0, 0.0, 0.0, 1.0]);
    w.commit().unwrap();
    w.close().unwrap();

    let r = lucene_rs::DirectoryReader::open(dir.path()).unwrap();
    let s = IndexSearcher::new(r);
    let hits = s
        .search(&Query::knn("qv", vec![1.0, 0.0, 0.0, 0.0], 3), 10)
        .unwrap();
    assert_eq!(hits.score_docs.len(), 3);
    // the three highest dot products, best first
    assert_eq!(
        stored_ids(&s, &hits),
        ["3", "0", "1"].map(String::from).to_vec()
    );
    // k beyond the matching count returns every document
    let all = s
        .search(&Query::knn("qv", vec![1.0, 0.0, 0.0, 0.0], 10), 10)
        .unwrap();
    assert_eq!(all.score_docs.len(), 5);

    // the plain HNSW field in the same segment keeps its graph search
    let hw_hits = s
        .search(&Query::knn("hw", vec![0.0, 0.0, 0.0, 1.0], 1), 10)
        .unwrap();
    assert_eq!(stored_ids(&s, &hw_hits), ["4"].map(String::from).to_vec());
}

/// Quantized and plain fields keep working after a merge into one segment.
#[test]
fn quantized_knn_survives_merge() {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap();
    add_doc(&w, 0, [0.6, 0.0, 0.0, 0.09], [0.1, 0.0, 0.0, 0.9]);
    w.commit().unwrap();
    add_doc(&w, 1, [0.5, 0.2, 0.0, 0.08], [0.0, 0.2, 0.0, 0.8]);
    w.commit().unwrap();
    add_doc(&w, 2, [0.9, 0.0, 0.0, 0.06], [0.4, 0.0, 0.0, 0.6]);
    w.commit().unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    w.close().unwrap();

    let r = lucene_rs::DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 1);
    let s = IndexSearcher::new(r);
    let hits = s
        .search(&Query::knn("qv", vec![1.0, 0.0, 0.0, 0.0], 2), 10)
        .unwrap();
    assert_eq!(stored_ids(&s, &hits), ["2", "0"].map(String::from).to_vec());
}
