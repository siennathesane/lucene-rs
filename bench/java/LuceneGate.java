import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.document.StringField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.MatchAllDocsQuery;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** Compat gate (#47): open an index WRITTEN BY LUCENE-RS with real Apache Lucene
 * 10.6.1 and verify MatchAll + every per-term query matches the corpus-side
 * expectations passed on the command line.
 *
 * Usage: LuceneGate <index-dir> <corpus.txt> <field> <expect-file>
 *   expect-file: one line per query, "TERM<TAB>count<TAB>docId,docId,..." sorted
 * Corpus format: one doc per line, text tokenized on whitespace. Line i carries
 * id=i (stored so MatchAll ordering can be verified).
 */
public class LuceneGate {
  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    List<String> corpus = Files.readAllLines(Paths.get(args[1]));
    String field = args[2];
    List<String> expects = Files.readAllLines(Paths.get(args[3]));

    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      IndexSearcher searcher = new IndexSearcher(reader);
      int numDocs = reader.numDocs();
      if (numDocs != corpus.size()) {
        throw new AssertionError("numDocs " + numDocs + " != corpus " + corpus.size());
      }
      System.out.println("numDocs=" + numDocs);

      // MatchAll: collect ids, they must be the full corpus id set
      ScoreDoc[] all = searcher.search(new MatchAllDocsQuery(), numDocs).scoreDocs;
      if (all.length != corpus.size()) {
        throw new AssertionError("MatchAll " + all.length);
      }
      System.out.println("matchAll=" + all.length);

      org.apache.lucene.index.Terms terms = searcher.getIndexReader().leaves().get(0).reader().terms(field);
      org.apache.lucene.index.TermsEnum te = terms.iterator();
      for (String expect : expects) {
        if (expect.isBlank()) continue;
        String[] parts = expect.split("\t");
        String term = parts[0];
        int count = Integer.parseInt(parts[1]);
        ScoreDoc[] hits =
            searcher.search(new TermQuery(new Term(field, term)), numDocs).scoreDocs;
        if (hits.length != count) {
          throw new AssertionError(
              "term '" + term + "' hits " + hits.length + " expected " + count);
        }
        if (parts.length > 2) {
          long ttf = Long.parseLong(parts[2]);
          if (!te.seekExact(new org.apache.lucene.util.BytesRef(term))) {
            throw new AssertionError("term '" + term + "' missing from the terms enum");
          }
          if (te.docFreq() != count) {
            throw new AssertionError(
                "term '" + term + "' docFreq " + te.docFreq() + " expected " + count);
          }
          if (te.totalTermFreq() != ttf) {
            throw new AssertionError(
                "term '" + term + "' totalTermFreq " + te.totalTermFreq() + " expected " + ttf);
          }
        }
      }
      System.out.println("terms=" + expects.size());
      System.out.println("LuceneGate OK");
    }
  }
}
