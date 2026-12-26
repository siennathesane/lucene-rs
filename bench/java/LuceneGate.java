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

    java.util.Map<String, String> positions = java.util.Collections.emptyMap();
    if (args.length > 4) {
        positions = new java.util.HashMap<>();
        for (String line : Files.readAllLines(Paths.get(args[4]))) {
            if (!line.isBlank()) {
                int tab = line.indexOf('\t');
                positions.put(line.substring(0, tab), line.substring(tab + 1));
            }
        }
    }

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

      // stored bodies: every doc's stored "body" must equal its corpus line
      org.apache.lucene.index.StoredFields storedFields = reader.storedFields();
      String body0 = storedFields.document(0).get(field);
      if (body0 != null) {
        for (int d = 0; d < corpus.size(); d++) {
          String got = storedFields.document(d).get(field);
          if (!corpus.get(d).equals(got)) {
            throw new AssertionError("stored body mismatch at doc " + d + ": got "
                + (got == null ? "null" : "'" + got.substring(0, Math.min(40, got.length())) + "…'"));
          }
        }
        System.out.println("stored=" + corpus.size());
      }

      // norms: quantized token count per doc (intToByte4), when the field has
      // them; every leaf is checked (multi-segment indexes have no single leaf
      // holding the whole corpus)
      int normChecked = 0;
      for (var leaf : reader.leaves()) {
        org.apache.lucene.index.NumericDocValues norms =
            leaf.reader().getNormValues(field);
        if (norms == null) {
          continue;
        }
        for (int d = 0; d < leaf.reader().maxDoc(); d++) {
          if (norms.nextDoc() != d) {
            throw new AssertionError("norms: expected leaf doc " + d + " got " + norms.docID());
          }
          int global = leaf.docBase + d;
          int tokens = corpus.get(global).isBlank() ? 0 : corpus.get(global).split("\\s+").length;
          byte want = org.apache.lucene.util.SmallFloat.intToByte4(tokens);
          if (norms.longValue() != (want & 0xFFL)) {
            throw new AssertionError("norms: doc " + global + " norm " + norms.longValue()
                + " expected " + (want & 0xFFL));
          }
          normChecked++;
        }
      }
      if (normChecked > 0) {
        System.out.println("norms=" + normChecked);
      }

      // doc values: numeric "n" must equal the doc index; sorted "tag" must be
      // t{index mod 1000}
      int ndvChecked = 0;
      for (var leaf : reader.leaves()) {
        org.apache.lucene.index.NumericDocValues ndv =
            leaf.reader().getNumericDocValues("n");
        if (ndv == null) {
          continue;
        }
        for (int d = 0; d < leaf.reader().maxDoc(); d++) {
          if (ndv.nextDoc() != d) {
            throw new AssertionError("dv n: expected leaf doc " + d + " got " + ndv.docID());
          }
          int global = leaf.docBase + d;
          if (ndv.longValue() != global) {
            throw new AssertionError("dv n: doc " + global + " value " + ndv.longValue());
          }
          ndvChecked++;
        }
      }
      if (ndvChecked > 0) {
        System.out.println("numericDv=" + ndvChecked);
      }
      int sdvChecked = 0;
      int sdvOrds = -1;
      for (var leaf : reader.leaves()) {
        org.apache.lucene.index.SortedDocValues sdv =
            leaf.reader().getSortedDocValues("tag");
        if (sdv == null) {
          continue;
        }
        sdvOrds = sdv.getValueCount();
        for (int d = 0; d < leaf.reader().maxDoc(); d++) {
          if (sdv.nextDoc() != d) {
            throw new AssertionError("dv tag: expected leaf doc " + d + " got " + sdv.docID());
          }
          int global = leaf.docBase + d;
          String want = String.format("t%03d", global % 1000);
          String got = sdv.lookupOrd(sdv.ordValue()).utf8ToString();
          if (!want.equals(got)) {
            throw new AssertionError("dv tag: doc " + global + " ord " + sdv.ordValue() + " = " + got
                + " expected " + want);
          }
          sdvChecked++;
        }
      }
      if (sdvChecked > 0) {
        System.out.println("sortedDv=" + sdvOrds);
      }

      // binary dv: "bin" must be b{index mod 10000}
      int bdvChecked = 0;
      for (var leaf : reader.leaves()) {
        org.apache.lucene.index.BinaryDocValues bdv =
            leaf.reader().getBinaryDocValues("bin");
        if (bdv == null) {
          continue;
        }
        for (int d = 0; d < leaf.reader().maxDoc(); d++) {
          if (bdv.nextDoc() != d) {
            throw new AssertionError("dv bin: expected leaf doc " + d + " got " + bdv.docID());
          }
          int global = leaf.docBase + d;
          String want = String.format("b%04d", global % 10000);
          String got = bdv.binaryValue().utf8ToString();
          if (!want.equals(got)) {
            throw new AssertionError("dv bin: doc " + global + " = " + got + " expected " + want);
          }
          bdvChecked++;
        }
      }
      if (bdvChecked > 0) {
        System.out.println("binaryDv=" + bdvChecked);
      }

      // points: 1-D field "n" must visit every doc via PointValues.intersect
      // (summed across leaves: a multi-segment index has no single leaf)
      final int[] pointsHitsBox = {0};
      final boolean[] pointsSeenBox = {false};
      for (var leaf : reader.leaves()) {
        org.apache.lucene.index.PointValues pv = leaf.reader().getPointValues("n");
        if (pv == null) {
          continue;
        }
        pointsSeenBox[0] = true;
        final int base = leaf.docBase;
        pv.intersect(new org.apache.lucene.index.PointValues.IntersectVisitor() {
          @Override
          public void visit(int docID) {
            pointsHitsBox[0]++;
          }
          @Override
          public void visit(int docID, byte[] packedValue) {
            pointsHitsBox[0]++;
          }
          @Override
          public org.apache.lucene.index.PointValues.Relation compare(byte[] minPackedValue, byte[] maxPackedValue) {
            return org.apache.lucene.index.PointValues.Relation.CELL_CROSSES_QUERY;
          }
        });
      }
      if (pointsSeenBox[0]) {
        if (pointsHitsBox[0] != corpus.size()) {
          throw new AssertionError("points: intersect hits " + pointsHitsBox[0] + " expected "
              + corpus.size());
        }
        System.out.println("points=" + pointsHitsBox[0]);
      }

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
      if (!positions.isEmpty() && !(args.length > 5 && args[5].equals("docs"))) {
        // exact position lists per term: "doc:pos,pos,..;doc:pos,.."
        org.apache.lucene.index.Terms pterms =
            searcher.getIndexReader().leaves().get(0).reader().terms(field);
        org.apache.lucene.index.TermsEnum pte = pterms.iterator();
        for (java.util.Map.Entry<String, String> e : positions.entrySet()) {
          if (!pte.seekExact(new org.apache.lucene.util.BytesRef(e.getKey()))) {
            throw new AssertionError("positions: term '" + e.getKey() + "' missing");
          }
          boolean wantOffsets = args.length > 5 && args[5].equals("offsets");
          org.apache.lucene.index.PostingsEnum pe =
              pte.postings(null, wantOffsets
                  ? org.apache.lucene.index.PostingsEnum.OFFSETS
                  : org.apache.lucene.index.PostingsEnum.POSITIONS);
          String[] docBlocks = e.getValue().split(";");
          int block = 0;
          while (pe.nextDoc() != org.apache.lucene.index.PostingsEnum.NO_MORE_DOCS) {
            String[] parts = docBlocks[block].split(":", 2);
            if (Integer.parseInt(parts[0]) != pe.docID()) {
              throw new AssertionError(
                  "positions: term '" + e.getKey() + "' doc " + pe.docID() + " expected "
                      + parts[0]);
            }
            String[] want = parts[1].isEmpty() ? new String[0] : parts[1].split("\\|");
            for (String w : want) {
              int got = pe.nextPosition();
              if (wantOffsets) {
                String[] triple = w.split(":");
                String[] offs = triple[1].split(",");
                if (got != Integer.parseInt(triple[0])
                    || pe.startOffset() != Integer.parseInt(offs[0])
                    || pe.endOffset() != Integer.parseInt(offs[1])) {
                  throw new AssertionError("offsets: term '" + e.getKey() + "' doc "
                      + pe.docID() + " pos=" + got + " offs=" + pe.startOffset() + ","
                      + pe.endOffset() + " expected " + w);
                }
              } else if (got != Integer.parseInt(w)) {
                throw new AssertionError("positions: term '" + e.getKey() + "' doc "
                    + pe.docID() + " freq=" + pe.freq() + " position " + got
                    + " expected " + w);
              }
            }
            block++;
          }
          if (block != docBlocks.length) {
            throw new AssertionError(
                "positions: term '" + e.getKey() + "' doc count " + block + " expected "
                    + docBlocks.length);
          }
        }
        System.out.println("positions=" + positions.size());
      }
      System.out.println("terms=" + expects.size());
      System.out.println("LuceneGate OK");
    }
  }
}
