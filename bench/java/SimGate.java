import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.search.similarities.LMDirichletSimilarity;
import org.apache.lucene.search.similarities.PerFieldSimilarityWrapper;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** Similarity gate (#26): index a two-field corpus with real Apache Lucene 10.6.1,
 *  search with per-field similarities (body = LMDirichlet, title = BM25), and dump the
 *  top-10 per query as "query\tN,M,..\t<score hex csv>"; the lucene-rs simgate binary
 *  must produce byte-identical lines.
 *
 * Usage: SimGate <index-dir> <corpus.txt> <out.txt> [write]
 * Corpus: one doc per line; the part before the first '|' is the title, the rest body.
 */
public class SimGate {
  static final class PerField extends PerFieldSimilarityWrapper {
    private final BM25Similarity bm25 = new BM25Similarity();
    private final LMDirichletSimilarity lm = new LMDirichletSimilarity();
    @Override
    public org.apache.lucene.search.similarities.Similarity get(String name) {
      return name.equals("body") ? lm : bm25;
    }
  }

  static final Analyzer ANALYZER =
      new Analyzer() {
        @Override
        public TokenStreamComponents createComponents(String fieldName) {
          WhitespaceTokenizer t = new WhitespaceTokenizer();
          return new TokenStreamComponents(t);
        }
      };

  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    List<String> corpus = Files.readAllLines(Paths.get(args[1]));
    Path out = Paths.get(args[2]);
    boolean write = args.length > 3 && args[3].equals("write");

    if (write && !Files.exists(idx)) {
      try (Directory dir = FSDirectory.open(idx);
          IndexWriter w = new IndexWriter(dir, new IndexWriterConfig(ANALYZER))) {
        for (String line : corpus) {
          if (line.isBlank()) {
            continue;
          }
          String[] parts = line.split("\\|", 2);
          Document d = new Document();
          d.add(new TextField("title", parts[0], Field.Store.NO));
          if (parts.length > 1) {
            d.add(new TextField("body", parts[1], Field.Store.NO));
          }
          w.addDocument(d);
        }
        w.commit();
      }
    }

    String[] terms = {"quick", "fox", "dog", "slow"};
    Query[] queries = {
      new TermQuery(new org.apache.lucene.index.Term("body", terms[0])),
      new TermQuery(new org.apache.lucene.index.Term("body", terms[1])),
      new TermQuery(new org.apache.lucene.index.Term("title", terms[0])),
      new TermQuery(new org.apache.lucene.index.Term("title", terms[2])),
      new BooleanQuery.Builder()
          .add(new TermQuery(new org.apache.lucene.index.Term("body", terms[0])),
              BooleanClause.Occur.SHOULD)
          .add(new TermQuery(new org.apache.lucene.index.Term("title", terms[0])),
              BooleanClause.Occur.SHOULD)
          .build(),
      new BooleanQuery.Builder()
          .add(new TermQuery(new org.apache.lucene.index.Term("body", terms[1])),
              BooleanClause.Occur.SHOULD)
          .add(new TermQuery(new org.apache.lucene.index.Term("title", terms[2])),
              BooleanClause.Occur.SHOULD)
          .build(),
    };
    StringBuilder sb = new StringBuilder();
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      IndexSearcher s = new IndexSearcher(reader);
      s.setSimilarity(new PerField());
      Query[] queriesIn = {
        new TermQuery(new org.apache.lucene.index.Term("body", terms[0])),
        new TermQuery(new org.apache.lucene.index.Term("body", terms[1])),
        new TermQuery(new org.apache.lucene.index.Term("title", terms[0])),
        new TermQuery(new org.apache.lucene.index.Term("title", terms[2])),
        new BooleanQuery.Builder()
            .add(new TermQuery(new org.apache.lucene.index.Term("body", terms[0])),
                BooleanClause.Occur.SHOULD)
            .add(new TermQuery(new org.apache.lucene.index.Term("title", terms[0])),
                BooleanClause.Occur.SHOULD)
            .build(),
        new BooleanQuery.Builder()
            .add(new TermQuery(new org.apache.lucene.index.Term("body", terms[1])),
                BooleanClause.Occur.SHOULD)
            .add(new TermQuery(new org.apache.lucene.index.Term("title", terms[2])),
                BooleanClause.Occur.SHOULD)
            .build(),
      };
      for (Query q : queriesIn) {
        ScoreDoc[] hits = s.search(q, 10).scoreDocs;
        StringBuilder ids = new StringBuilder();
        StringBuilder scores = new StringBuilder();
        for (ScoreDoc h : hits) {
          if (ids.length() > 0) {
            ids.append(',');
            scores.append(',');
          }
          ids.append(h.doc);
          scores.append(String.format("%08x", Float.floatToIntBits(h.score)));
        }
        sb.append(q.toString("f")).append('\t').append(ids).append('\t').append(scores).append('\n');
      }
    }
    Files.writeString(out, sb.toString(), StandardCharsets.UTF_8);
    System.out.println("SimGate OK " + queries.length);
  }
}
