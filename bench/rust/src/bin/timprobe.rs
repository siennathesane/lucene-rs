fn main() {
    let reader = lucene_rs::DirectoryReader::open("bench/idx-rt").unwrap();
    let s = lucene_rs::IndexSearcher::new(reader);
    for t in ["0002", "0000", "003", "010"] {
        println!(
            "term {:?} stats {:?}",
            t,
            s.reader().term_stats("body", t.as_bytes())
        );
    }
}
