import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.core.WhitespaceAnalyzer;
import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.PostingsEnum;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.store.ByteBuffersDirectory;

/** Differential oracle for the offsets tier: builds a small random index with offsets,
 * runs random term queries, and writes docs, queries and per-doc offset spans for
 * bench/rust/src/bin/offdiff.rs to compare against lucene-rs. ASCII-only corpus, so
 * Lucene's char offsets equal byte offsets. */
public class OffDiff {
  public static void main(String[] args) throws Exception {
    String docsPath = args[0];
    String outPath = args[1];
    Random rnd = new Random(7);
    String[] vocab = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"};
    int nDocs = 400;
    List<String[]> docs = new ArrayList<>();
    for (int i = 0; i < nDocs; i++) {
      int len = 5 + rnd.nextInt(10);
      String[] toks = new String[len];
      for (int j = 0; j < len; j++) toks[j] = vocab[rnd.nextInt(vocab.length)];
      docs.add(toks);
    }
    List<String> queries = new ArrayList<>();
    for (int i = 0; i < 60; i++) {
      queries.add(vocab[rnd.nextInt(vocab.length)]);
    }
    try (BufferedWriter w = Files.newBufferedWriter(Paths.get(docsPath), StandardCharsets.UTF_8)) {
      for (String[] d : docs) {
        w.write(String.join(" ", d));
        w.write("\n");
      }
    }
    Analyzer analyzer = new WhitespaceAnalyzer();
    FieldType ft = new FieldType();
    ft.setTokenized(true);
    ft.setIndexOptions(IndexOptions.DOCS_AND_FREQS_AND_POSITIONS_AND_OFFSETS);
    ft.setStoreTermVectors(false);
    ft.freeze();
    try (ByteBuffersDirectory dir = new ByteBuffersDirectory();
        IndexWriter iw = new IndexWriter(dir, new IndexWriterConfig(analyzer))) {
      for (String[] toks : docs) {
        Document doc = new Document();
        doc.add(new Field("body", String.join(" ", toks), ft));
        iw.addDocument(doc);
      }
      iw.forceMerge(1);
      iw.commit();
      try (var reader = org.apache.lucene.index.DirectoryReader.open(dir)) {
        IndexSearcher searcher = new IndexSearcher(reader);
        var leaf = reader.leaves().get(0).reader();
        try (BufferedWriter out =
            Files.newBufferedWriter(Paths.get(outPath), StandardCharsets.UTF_8)) {
          for (String q : queries) {
            // per-doc offset spans straight from the postings (ground truth for our tier)
            PostingsEnum pe = leaf.postings(new Term("body", q), PostingsEnum.OFFSETS);
            StringBuilder sb = new StringBuilder();
            int count = 0;
            while (pe.nextDoc() != DocIdSetIterator.NO_MORE_DOCS) {
              List<int[]> spans = new ArrayList<>();
              for (int k = 0; k < pe.freq(); k++) {
                pe.nextPosition();
                spans.add(new int[] {pe.startOffset(), pe.endOffset()});
              }
              sb.append(pe.docID()).append(':');
              for (int[] span : spans) {
                sb.append(span[0]).append('-').append(span[1]).append(',');
              }
              sb.append(' ');
              count++;
            }
            out.write("T:" + q + "\t" + count + "\t" + sb + "\n");
            if (searcher.search(new TermQuery(new Term("body", q)), 1).scoreDocs.length == 0
                && count != 0) {
              throw new IllegalStateException("postings vs search mismatch for " + q);
            }
          }
        }
      }
    }
    System.out.println("OffDiff done: " + docs.size() + " docs, " + queries.size() + " terms");
  }
}
