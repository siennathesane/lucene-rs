import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.queries.spans.SpanFirstQuery;
import org.apache.lucene.queries.spans.SpanNearQuery;
import org.apache.lucene.queries.spans.SpanOrQuery;
import org.apache.lucene.queries.spans.SpanQuery;
import org.apache.lucene.queries.spans.SpanTermQuery;
import org.apache.lucene.analysis.core.WhitespaceAnalyzer;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** Span-query gate (#34): index a shared corpus with real Apache Lucene 10.6.1 (span
 *  queries from the lucene-queries module), run the shared span query battery, and dump
 *  "querySpec<TAB>count<TAB>docIds<TAB>firstScoreHex" per query for byte comparison with
 *  the lucene-rs spangate tool on the same corpus.
 *
 * Usage: SpanGate <index-dir> <corpus.txt> <queries.txt> <out.txt>
 *   index-dir is created when missing. Query specs: "NEAR<slop>O|U<TAB>terms..." (near,
 *   ordered/unordered), "OR<TAB>terms...", "FIRST<end><TAB>term". Field is "body".
 */
public class SpanGate {
  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    List<String> corpus = Files.readAllLines(Paths.get(args[1]));
    List<String> queries = Files.readAllLines(Paths.get(args[2]));
    Path out = Paths.get(args[3]);

    if (!Files.exists(idx)) {
      try (Directory dir = FSDirectory.open(idx);
          IndexWriter w = new IndexWriter(dir, new IndexWriterConfig(new WhitespaceAnalyzer()))) {
        for (String line : corpus) {
          Document d = new Document();
          d.add(new TextField("body", line, Field.Store.NO));
          w.addDocument(d);
        }
        w.commit();
      }
    }

    StringBuilder sb = new StringBuilder();
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      IndexSearcher searcher = new IndexSearcher(reader);
      if (reader.numDocs() != corpus.size()) {
        throw new AssertionError("numDocs " + reader.numDocs() + " != corpus " + corpus.size());
      }
      for (String spec : queries) {
        if (spec.isBlank()) {
          continue;
        }
        int tab = spec.indexOf('\t');
        String head = spec.substring(0, tab);
        String[] terms = spec.substring(tab + 1).split(" ");
        SpanQuery q;
        if (head.startsWith("NEAR")) {
          int slop = Integer.parseInt(head.substring(4, head.length() - 1));
          boolean inOrder = head.endsWith("O");
          SpanQuery[] clauses = new SpanQuery[terms.length];
          for (int i = 0; i < terms.length; i++) {
            clauses[i] = new SpanTermQuery(new org.apache.lucene.index.Term("body", terms[i]));
          }
          q = new SpanNearQuery(clauses, slop, inOrder);
        } else if (head.startsWith("OR")) {
          SpanQuery[] clauses = new SpanQuery[terms.length];
          for (int i = 0; i < terms.length; i++) {
            clauses[i] = new SpanTermQuery(new org.apache.lucene.index.Term("body", terms[i]));
          }
          q = new SpanOrQuery(clauses);
        } else if (head.startsWith("FIRST")) {
          int end = Integer.parseInt(head.substring(5));
          q = new SpanFirstQuery(
              new SpanTermQuery(new org.apache.lucene.index.Term("body", terms[0])), end);
        } else {
          throw new AssertionError("unknown query spec " + head);
        }
        TopDocs top = searcher.search(q, reader.numDocs()); // exact counts, full lists
        StringBuilder ids = new StringBuilder();
        for (ScoreDoc h : top.scoreDocs) {
          if (ids.length() > 0) {
            ids.append(',');
          }
          ids.append(h.doc);
        }
        float first = top.scoreDocs.length > 0 ? top.scoreDocs[0].score : 0f;
        sb.append(spec).append('\t').append(top.totalHits.value()).append('\t')
            .append(ids).append('\t')
            .append(String.format("%08x", Float.floatToIntBits(first))).append('\n');
      }
    }
    try (BufferedWriter bw = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
      bw.write(sb.toString());
    }
    System.out.println("SpanGate OK " + queries.size() + " queries");
  }
}
