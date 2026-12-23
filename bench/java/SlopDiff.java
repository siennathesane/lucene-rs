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
import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.PhraseQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.ByteBuffersDirectory;

/** Differential oracle for sloppy phrase matching: builds a small random index, runs
 * random phrase queries at several slops, and writes docs, queries and matching doc ids
 * for bench/rust/src/bin/slopdiff.rs to compare against lucene-rs. */
public class SlopDiff {
  public static void main(String[] args) throws Exception {
    String docsPath = args[0];
    String outPath = args[1];
    Random rnd = new Random(42);
    String[] vocab = {"a", "b", "c", "d", "e", "f", "g", "h"};
    int nDocs = 400;
    List<String[]> docs = new ArrayList<>();
    for (int i = 0; i < nDocs; i++) {
      int len = 4 + rnd.nextInt(9);
      String[] toks = new String[len];
      for (int j = 0; j < len; j++) toks[j] = vocab[rnd.nextInt(vocab.length)];
      docs.add(toks);
    }
    List<String[]> phrases = new ArrayList<>();
    List<Integer> slops = new ArrayList<>();
    for (int i = 0; i < 300; i++) {
      int len = 2 + rnd.nextInt(2);
      String[] p = new String[len];
      for (int j = 0; j < len; j++) p[j] = vocab[rnd.nextInt(vocab.length)];
      phrases.add(p);
      slops.add(rnd.nextInt(5));
    }
    try (BufferedWriter w = Files.newBufferedWriter(Paths.get(docsPath), StandardCharsets.UTF_8)) {
      for (String[] d : docs) {
        w.write(String.join(" ", d));
        w.write("\n");
      }
    }
    Analyzer analyzer =
        new Analyzer() {
          @Override
          protected TokenStreamComponents createComponents(String fieldName) {
            return new TokenStreamComponents(new WhitespaceTokenizer());
          }
        };
    FieldType ft = new FieldType();
    ft.setTokenized(true);
    ft.setIndexOptions(IndexOptions.DOCS_AND_FREQS_AND_POSITIONS);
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
        try (BufferedWriter out =
            Files.newBufferedWriter(Paths.get(outPath), StandardCharsets.UTF_8)) {
          for (int i = 0; i < phrases.size(); i++) {
            String[] p = phrases.get(i);
            int slop = slops.get(i);
            PhraseQuery.Builder b = new PhraseQuery.Builder();
            b.setSlop(slop);
            for (String t : p) b.add(new org.apache.lucene.index.Term("body", t));
            Query q = b.build();
            TopDocs td = searcher.search(q, nDocs);
            List<Integer> ids = new ArrayList<>();
            for (var sd : td.scoreDocs) ids.add(sd.doc);
            Collections.sort(ids);
            StringBuilder sb = new StringBuilder();
            for (int id : ids) sb.append(id).append(' ');
            out.write("Q" + i + "\t" + slop + "\t" + String.join(" ", p) + "\t" + sb + "\n");
          }
        }
      }
    }
    System.out.println("SlopDiff done: " + docs.size() + " docs, " + phrases.size() + " queries");
  }
}
