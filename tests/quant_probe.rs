use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{DirectoryReader, Document, Field, FieldType, IndexWriter, IndexWriterConfig};

#[test]
fn probe_file_lengths() {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap();
    for vals in [
        [0.0f32, -1.0, 0.5, 0.0],
        [1.0, -1.0, 0.5, 0.5],
        [2.0, -1.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.5],
    ] {
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.vector = Some((4, lucene_rs::VectorSim::DotProduct));
        ft.vector_quantized = true;
        let mut bytes = Vec::with_capacity(16);
        for v in &vals {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let f = Field::new("qv", lucene_rs::document::FieldValue::Bytes(bytes), ft);
        w.add_document(&Document::new().with(f)).unwrap();
    }
    w.commit().unwrap();
    w.close().unwrap();
    for e in std::fs::read_dir(dir.path()).unwrap() {
        let e = e.unwrap();
        println!(
            "{}: {}",
            e.file_name().to_string_lossy(),
            e.metadata().unwrap().len()
        );
    }
    let r = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 1);
}
