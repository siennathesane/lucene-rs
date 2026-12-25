import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

import org.apache.lucene.document.Document;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.NumericDocValues;
import org.apache.lucene.index.SortedDocValues;
import org.apache.lucene.index.SortedNumericDocValues;
import org.apache.lucene.index.SortedSetDocValues;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.Terms;
import org.apache.lucene.index.TermsEnum;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.MatchAllDocsQuery;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.SortedNumericSortField;
import org.apache.lucene.search.SortedNumericSelector;
import org.apache.lucene.search.SortedSetSortField;
import org.apache.lucene.search.SortedSetSelector;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;

/** Fields gate: the shapes the other gates do not cover, against an index WRITTEN BY
 * LUCENE-RS (`index <corpus> <dir> --lucene-format ...`): a second indexed field,
 * sparse and multi-valued doc values, stored numeric/bytes values and the index sort.
 * Every expectation is recomputed here from the corpus with the same functions as
 * bench/rust/src/lib.rs.
 *
 * Usage: FieldsGate <index-dir> <corpus.txt> [--title] [--doc-values] [--dv-sparse]
 *        [--dv-multi] [--dv-large] [--stored-numeric] [--sort-key]
 */
public class FieldsGate {
  static boolean hasSparseDv(long i) {
    return i % 3 == 0;
  }

  static long[] multiNumeric(long i) {
    return i % 2 == 0 ? new long[] {i, i + 7} : new long[] {i};
  }

  static String[] multiTags(long i) {
    TreeSet<String> tags = new TreeSet<>();
    tags.add(String.format("t%02d", i % 10));
    if (i % 3 == 0) {
      tags.add(String.format("s%02d", i % 7));
    }
    return tags.toArray(new String[0]);
  }

  static String titleOf(String line) {
    String[] parts = line.split("\\s+");
    List<String> taken = new ArrayList<>();
    for (int i = 0; i < 3 && i < parts.length; i++) {
      if (!parts[i].isEmpty()) {
        taken.add(parts[i]);
      }
    }
    return String.join(" ", taken);
  }

  static long sortKey(long i) {
    return Long.remainderUnsigned((i * 6364136223846793005L + 1442695040888963407L) >>> 33, 1000003L);
  }

  // bench/rust/src/lib.rs stored_ratio / stored_stamp
  static double storedRatio(long i) {
    double v = (i % 3) * 0.1 + (i % 7) - 1.0;
    return i % 5 == 0 ? -v : v;
  }

  static long storedStamp(long i) {
    return i * 3_600_000L + (i % 2) * 1000L;
  }

  static void fail(String what, int doc, Object got, Object want) {
    throw new AssertionError(what + ": doc " + doc + " got " + got + " expected " + want);
  }

  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    List<String> corpus = Files.readAllLines(Paths.get(args[1]));
    boolean title = false;
    boolean docValues = false;
    boolean sparse = false;
    boolean multi = false;
    boolean large = false;
    boolean storedNumeric = false;
    boolean sortKey = false;
    for (int i = 2; i < args.length; i++) {
      switch (args[i]) {
        case "--title": title = true; break;
        case "--doc-values": docValues = true; break;
        case "--dv-sparse": sparse = true; break;
        case "--dv-multi": multi = true; break;
        case "--dv-large": large = true; break;
        case "--stored-numeric": storedNumeric = true; break;
        case "--sort-key": sortKey = true; break;
        default: throw new AssertionError("unknown flag " + args[i]);
      }
    }
    int n = corpus.size();
    // with an index sort, documents are stored in (sort key, doc ID) order: src[d]
    // is the corpus document at index position d, pos[i] the position of corpus
    // document i
    int[] src = new int[n];
    int[] pos = new int[n];
    for (int d = 0; d < n; d++) {
      src[d] = d;
      pos[d] = d;
    }
    if (sortKey) {
      Integer[] ids = new Integer[n];
      for (int d = 0; d < n; d++) {
        ids[d] = d;
      }
      java.util.Arrays.sort(ids, (a, b) -> {
        int c = Long.compare(sortKey(a), sortKey(b));
        return c != 0 ? c : Integer.compare(a, b);
      });
      for (int d = 0; d < n; d++) {
        src[d] = ids[d];
        pos[ids[d]] = d;
      }
    }
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      if (reader.leaves().size() != 1) {
        throw new AssertionError("expected a single segment, got " + reader.leaves().size());
      }
      LeafReader leaf = reader.leaves().get(0).reader();
      for (FieldInfo fi : leaf.getFieldInfos()) {
        System.out.println("field " + fi.number + " " + fi.name + " dv=" + fi.getDocValuesType()
            + " idx=" + fi.getIndexOptions() + " norms=" + fi.hasNorms());
      }

      // --- second indexed field: every title term's full posting list
      if (title) {
        Map<String, List<Integer>> expect = new TreeMap<>();
        StoredFields storedFields = reader.storedFields();
        for (int d = 0; d < n; d++) {
          String t = titleOf(corpus.get(src[d]));
          String got = storedFields.document(d).get("title");
          if (!t.equals(got)) {
            fail("title stored", d, got, t);
          }
          for (String term : new TreeSet<>(List.of(t.split("\\s+")))) {
            if (!term.isEmpty()) {
              expect.computeIfAbsent(term, k -> new ArrayList<>()).add(d);
            }
          }
        }
        Terms terms = leaf.terms("title");
        if (terms == null) {
          throw new AssertionError("no terms for title");
        }
        TermsEnum te = terms.iterator();
        Set<String> seen = new HashSet<>();
        for (BytesRef term; (term = te.next()) != null; ) {
          String text = term.utf8ToString();
          if (!seen.add(text)) {
            throw new AssertionError("duplicate term " + text);
          }
          List<Integer> want = expect.get(text);
          if (want == null) {
            throw new AssertionError("unexpected title term " + text);
          }
          org.apache.lucene.index.PostingsEnum pe =
              te.postings(null, org.apache.lucene.index.PostingsEnum.POSITIONS);
          int at = 0;
          for (int doc = pe.nextDoc(); doc != org.apache.lucene.index.PostingsEnum.NO_MORE_DOCS;
              doc = pe.nextDoc()) {
            if (at >= want.size() || want.get(at) != doc) {
              fail("title term '" + text + "' doc " + at, doc, doc, at < want.size() ? want.get(at) : null);
            }
            // the title's token offset inside the joined title string
            String[] tokens = titleOf(corpus.get(src[doc])).split("\\s+");
            int wantPos = -1;
            for (int k = 0; k < tokens.length; k++) {
              if (tokens[k].equals(text)) {
                wantPos = k;
              }
            }
            int gotPos = -1;
            for (int k = 0; k < pe.freq(); k++) {
              gotPos = pe.nextPosition();
            }
            if (gotPos != wantPos) {
              fail("title term '" + text + "' position", doc, gotPos, wantPos);
            }
            at++;
          }
          if (at != want.size()) {
            throw new AssertionError("title term '" + text + "' postings " + at + " expected " + want.size());
          }
        }
        if (seen.size() != expect.size()) {
          throw new AssertionError("title terms " + seen.size() + " expected " + expect.size());
        }
        IndexSearcher searcher = new IndexSearcher(reader);
        for (String term : List.of("ubiquitous", "w000", "w001")) {
          if (!expect.containsKey(term)) {
            continue;
          }
          ScoreDoc[] hits = searcher.search(
              new org.apache.lucene.search.TermQuery(new org.apache.lucene.index.Term("title", term)), n).scoreDocs;
          if (hits.length != expect.get(term).size()) {
            throw new AssertionError("title query " + term + ": " + hits.length + " expected " + expect.get(term).size());
          }
        }
        System.out.println("title=" + expect.size() + " terms");
      }

      // --- single-valued doc values, dense or sparse
      if (docValues) {
        NumericDocValues ndv = leaf.getNumericDocValues("n");
        SortedDocValues sdv = leaf.getSortedDocValues("tag");
        if (ndv == null || sdv == null) {
          throw new AssertionError("missing n/tag doc values (numeric=" + (ndv != null) + " sorted=" + (sdv != null) + ")");
        }
        int checked = 0;
        for (int d = 0; d < n; d++) {
          int i = src[d];
          boolean present = !sparse || hasSparseDv(i);
          if (present) {
            if (ndv.nextDoc() != d || sdv.nextDoc() != d) {
              fail("dv doc presence", d, ndv.docID(), d);
            }
            if (ndv.longValue() != i) {
              fail("dv n", d, ndv.longValue(), i);
            }
            String want = String.format("t%03d", i % 1000);
            String got = sdv.lookupOrd(sdv.ordValue()).utf8ToString();
            if (!want.equals(got)) {
              fail("dv tag", d, got, want);
            }
            checked++;
          }
        }
        if (checked != (sparse ? (n + 2) / 3 : n)) {
          throw new AssertionError("dv docs " + checked);
        }
        // random access agrees with iteration (on a fresh iterator: an exhausted
        // DocIdSetIterator cannot move back)
        NumericDocValues randomN = leaf.getNumericDocValues("n");
        for (int d = 0; d < n; d += 7) {
          int i = src[d];
          boolean present = !sparse || hasSparseDv(i);
          if (randomN.advanceExact(d) != present) {
            fail("dv n advanceExact", d, !present, present);
          } else if (present && randomN.longValue() != i) {
            fail("dv n advanceExact value", d, randomN.longValue(), i);
          }
        }
        System.out.println("dvDocs=" + checked + (sparse ? " (sparse)" : " (dense)"));
      }

      // --- multi-valued doc values
      if (multi) {
        SortedNumericDocValues nums = leaf.getSortedNumericDocValues("nums");
        SortedSetDocValues tags = leaf.getSortedSetDocValues("tags");
        if (nums == null || tags == null) {
          throw new AssertionError("missing nums/tags doc values");
        }
        for (int d = 0; d < n; d++) {
          if (nums.nextDoc() != d || tags.nextDoc() != d) {
            fail("multi dv doc presence", d, nums.docID(), d);
          }
          long[] wantNums = multiNumeric(src[d]);
          if (nums.docValueCount() != wantNums.length) {
            fail("nums count", d, nums.docValueCount(), wantNums.length);
          }
          for (long want : wantNums) {
            if (nums.nextValue() != want) {
              fail("nums value", d, "mismatch", want);
            }
          }
          String[] wantTags = multiTags(src[d]);
          if (tags.docValueCount() != wantTags.length) {
            fail("tags count", d, tags.docValueCount(), wantTags.length);
          }
          for (String want : wantTags) {
            if (!tags.lookupOrd(tags.nextOrd()).utf8ToString().equals(want)) {
              fail("tags value", d, "mismatch", want);
            }
          }
          // ords are ascending within a document and the dictionary is sorted
          long prev = -1;
          for (int k = 0; k < wantTags.length; k++) {
            long ord = k == 0 ? tags.lookupTerm(new BytesRef(wantTags[k])) : -2;
            if (k == 0 && ord < 0) {
              fail("tags lookupTerm", d, ord, wantTags[k]);
            }
            if (ord >= 0 && ord < prev) {
              fail("tags ord order", d, ord, prev);
            }
            prev = ord;
          }
        }
        long valueCount = tags.getValueCount();
        for (long ord = 0; ord < valueCount; ord++) {
          // deep copy: lookupOrd hands back the enum's reusable buffer
          BytesRef term = BytesRef.deepCopyOf(tags.lookupOrd(ord));
          if (tags.lookupTerm(term) != ord) {
            throw new AssertionError("tags reverse lookup at ord " + ord);
          }
        }
        System.out.println("multiDv=" + n + " tags=" + valueCount);
        IndexSearcher searcher = new IndexSearcher(reader);
        ScoreDoc[] byNums = searcher.search(new MatchAllDocsQuery(), n,
            new Sort(new SortedNumericSortField("nums", SortField.Type.LONG))).scoreDocs;
        List<Integer> wantOrder = new ArrayList<>();
        for (int d = 0; d < n; d++) {
          wantOrder.add(d);
        }
        // search sorts tie-break by leaf doc ID, i.e. by index position
        wantOrder.sort((a, b) -> {
          int c = Long.compare(multiNumeric(a)[0], multiNumeric(b)[0]);
          return c != 0 ? c : Integer.compare(pos[a], pos[b]);
        });
        for (int k = 0; k < n; k++) {
          if (byNums[k].doc != pos[wantOrder.get(k)]) {
            fail("sort by nums min", byNums[k].doc, k, wantOrder.get(k));
          }
        }
        ScoreDoc[] byTags = searcher.search(new MatchAllDocsQuery(), n,
            new Sort(new SortedSetSortField("tags", false, SortedSetSelector.Type.MAX))).scoreDocs;
        wantOrder.sort((a, b) -> {
          int c = multiTags(a)[multiTags(a).length - 1].compareTo(multiTags(b)[multiTags(b).length - 1]);
          return c != 0 ? c : Integer.compare(pos[a], pos[b]);
        });
        for (int k = 0; k < n; k++) {
          if (byTags[k].doc != pos[wantOrder.get(k)]) {
            fail("sort by tags max", byTags[k].doc, k, wantOrder.get(k));
          }
        }
      }

      // --- a 3000-term sorted field: every ord both ways, and ceiling seeks
      if (large) {
        SortedDocValues cat = leaf.getSortedDocValues("cat");
        if (cat == null || cat.getValueCount() != Math.min(3000, n)) {
          throw new AssertionError("cat value count " + (cat == null ? "none" : cat.getValueCount()));
        }
        for (int d = 0; d < n; d++) {
          int i = src[d];
          if (cat.nextDoc() != d || !cat.lookupOrd(cat.ordValue()).utf8ToString().equals(String.format("c%04d", i % 3000))) {
            fail("cat", d, cat.lookupOrd(cat.ordValue()).utf8ToString(), String.format("c%04d", i % 3000));
          }
        }
        long valueCount = cat.getValueCount();
        for (long ord = 0; ord < valueCount; ord++) {
          BytesRef term = BytesRef.deepCopyOf(cat.lookupOrd((int) ord));
          if (!term.utf8ToString().equals(String.format("c%04d", ord))) {
            fail("cat ord", (int) ord, term.utf8ToString(), ord);
          }
          if (cat.lookupTerm(term) != ord) {
            fail("cat lookupTerm", (int) ord, cat.lookupTerm(term), ord);
          }
        }
        org.apache.lucene.index.TermsEnum ce = cat.termsEnum();
        if (ce.seekCeil(new BytesRef("c9999")) != org.apache.lucene.index.TermsEnum.SeekStatus.END
            || ce.seekCeil(new BytesRef("b")) != org.apache.lucene.index.TermsEnum.SeekStatus.NOT_FOUND
            || !ce.term().utf8ToString().equals("c0000")
            || ce.seekCeil(new BytesRef("c2999x")) != org.apache.lucene.index.TermsEnum.SeekStatus.END) {
          throw new AssertionError("cat seekCeil");
        }
        System.out.println("largeDv=" + n + " terms=" + valueCount);
      }

      // --- stored numeric and bytes values
      if (storedNumeric) {
        StoredFields storedFields = reader.storedFields();
        for (int d = 0; d < n; d++) {
          Document doc = storedFields.document(d);
          int i = src[d];
          long wantNum = i * 1_000_000_007L;
          double wantPrice = i / 8.0 - 125.5;
          BytesRef wantBlob = new BytesRef("blob-" + i);
          Number num = doc.getField("num").numericValue();
          Number price = doc.getField("price").numericValue();
          Number ratio = doc.getField("ratio").numericValue();
          Number stamp = doc.getField("stamp").numericValue();
          if (!(num instanceof Long) || !(price instanceof Double)
              || num.longValue() != wantNum || price.doubleValue() != wantPrice
              || !wantBlob.bytesEquals(doc.getField("blob").binaryValue())) {
            fail("stored numeric", d, num + "/" + price + "/" + doc.getField("blob").binaryValue(),
                wantNum + "/" + wantPrice + "/" + wantBlob.utf8ToString());
          }
          // every writeZDouble / writeTLong layout must decode to the exact bits
          if (!(ratio instanceof Double) || Double.doubleToRawLongBits(ratio.doubleValue())
              != Double.doubleToRawLongBits(storedRatio(i))) {
            fail("stored ratio", d, ratio, storedRatio(i));
          }
          if (!(stamp instanceof Long) || stamp.longValue() != storedStamp(i)) {
            fail("stored stamp", d, stamp, storedStamp(i));
          }
        }
        System.out.println("storedNumeric=" + n);
      }

      // --- the index sort recorded in .si, and the documents actually in that order
      if (sortKey) {
        Sort indexSort = ((org.apache.lucene.index.SegmentReader) leaf).getSegmentInfo().info.getIndexSort();
        if (indexSort == null || indexSort.getSort().length != 1) {
          throw new AssertionError("no index sort recorded");
        }
        SortField sf = indexSort.getSort()[0];
        if (!sf.getField().equals("key") || sf.getType() != SortField.Type.LONG || sf.getReverse()) {
          throw new AssertionError("unexpected index sort " + sf);
        }
        NumericDocValues keys = leaf.getNumericDocValues("key");
        long prev = Long.MIN_VALUE;
        for (int d = 0; d < n; d++) {
          if (keys.nextDoc() != d) {
            fail("key dv", d, keys.docID(), d);
          }
          if (keys.longValue() != sortKey(src[d])) {
            fail("key value", d, keys.longValue(), sortKey(src[d]));
          }
          if (keys.longValue() < prev) {
            throw new AssertionError("segment not sorted by key at doc " + d);
          }
          prev = keys.longValue();
        }
        System.out.println("indexSort=<long: \"key\"> sorted docs=" + n);
      }
      System.out.println("FieldsGate OK");
    }
  }
}
