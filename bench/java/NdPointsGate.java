import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeSet;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.PointValues;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.NumericUtils;

/** N-dimensional BKD points gate (#29, part 1): 2-D LongPoint corpus written by
 * BOTH engines; the masked .kdd/.kdm/.kdi dumps must be byte-identical, and this
 * reader side opens the lucene-rs-written index with real Lucene 10.6.1 and
 * verifies PointValues metadata, exact intersect sets and range-query sets.
 *
 * Usage:
 *   NdPointsGate dump-java <segment-dir> <out-dir> <numDocs> — write the corpus
 *       with Lucene and copy the masked points files to <out-dir>
 *   NdPointsGate read <index-dir> <numDocs> — open the lucene-rs-written index
 *       and verify metadata + per-box intersect and query result sets
 *
 * Masking: the 16-byte segment id in each file header and the 8-byte CRC in each
 * footer differ between writers (random id); both dumpers zero them, so the rest
 * must match byte for byte.
 */
public class NdPointsGate {
  static long splitmix64(long x) {
    long z = x + 0x9E3779B97F4A7C15L;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  // every third document draws from a 64-value cluster (low-cardinality leaves,
  // full-value duplicates); the rest span 2^20 values (high-cardinality leaves)
  static long mask(long i) {
    return i % 3 == 0 ? 0x3FL : 0xFFFFFL;
  }

  static long xOf(long i) {
    return splitmix64(i * 0x9E3779B97F4A7C15L + 1) & mask(i);
  }

  static long yOf(long i) {
    return splitmix64(i ^ 0xA5A5A5A5A5A5A5A5L) & mask(i);
  }

  static List<long[]> pointsOfDoc(long i) {
    List<long[]> pts = new ArrayList<>();
    pts.add(new long[] {xOf(i), yOf(i)});
    if (i % 10 == 0) {
      pts.add(new long[] {yOf(i), xOf(i)}); // multi-valued: the swapped pair
    }
    return pts;
  }

  static long minOf(long dim) {
    long min = Long.MAX_VALUE;
    for (long i = 0; i < NUM_DOCS; i++) {
      for (long[] pt : pointsOfDoc(i)) {
        min = Math.min(min, pt[(int) dim]);
      }
    }
    return min;
  }

  static long maxOf(long dim) {
    long max = Long.MIN_VALUE;
    for (long i = 0; i < NUM_DOCS; i++) {
      for (long[] pt : pointsOfDoc(i)) {
        max = Math.max(max, pt[(int) dim]);
      }
    }
    return max;
  }

  static long NUM_DOCS;

  public static void main(String[] args) throws Exception {
    switch (args[0]) {
      case "dump-java" -> dumpJava(Paths.get(args[1]), Paths.get(args[2]), Long.parseLong(args[3]));
      case "read" -> {
        NUM_DOCS = Long.parseLong(args[2]);
        expectedMinDim0 = minOf(0);
        expectedMinDim1 = minOf(1);
        expectedMaxDim0 = maxOf(0);
        expectedMaxDim1 = maxOf(1);
        read(Paths.get(args[1]));
      }
      default -> throw new AssertionError("unknown mode " + args[0]);
    }
  }

  static void dumpJava(Path segmentDir, Path outDir, long numDocs) throws Exception {
    NUM_DOCS = numDocs;
    IndexWriterConfig config = new IndexWriterConfig();
    config.setUseCompoundFile(false); // raw files, like the lucene-rs writer
    try (Directory dir = FSDirectory.open(segmentDir);
        IndexWriter w = new IndexWriter(dir, config)) {
      for (long i = 0; i < numDocs; i++) {
        Document doc = new Document();
        for (long[] pt : pointsOfDoc(i)) {
          doc.add(new LongPoint("pt", pt[0], pt[1]));
        }
        w.addDocument(doc);
      }
      w.commit();
    }
    dumpPointsFiles(segmentDir, outDir);
  }

  /** Copies the segment's .kdd/.kdm/.kdi to <out-dir> with header id and footer
   * CRC zeroed. Header id offset = 4 (magic) + 1 (vint codec length) + codecLen
   * + 4 (BE version); the footer's last 8 bytes are the CRC. */
  static void dumpPointsFiles(Path segmentDir, Path outDir) throws Exception {
    Files.createDirectories(outDir);
    for (String ext : new String[] {".kdd", ".kdm", ".kdi"}) {
      byte[] data = Files.readAllBytes(segmentDir.resolve("_0" + ext));
      int codecLen = data[4] & 0xFF;
      int idAt = 4 + 1 + codecLen + 4;
      Arrays.fill(data, idAt, idAt + 16, (byte) 0);
      Arrays.fill(data, data.length - 8, data.length, (byte) 0);
      Files.write(outDir.resolve("_0" + ext), data);
    }
    System.out.println("dumped masked points files to " + outDir);
  }

  static void check(String what, List<Integer> want, int[] got) {
    if (want.size() != got.length) {
      throw new AssertionError(what + ": hits " + got.length + " expected " + want.size());
    }
    for (int i = 0; i < got.length; i++) {
      if (want.get(i) != got[i]) {
        throw new AssertionError(
            what + ": hit " + i + " is doc " + got[i] + " expected " + want.get(i));
      }
    }
  }

  /** Documents whose ANY point falls inside the long box, ascending. */
  static List<Integer> expected(long x1, long x2, long y1, long y2) {
    TreeSet<Integer> docs = new TreeSet<>();
    for (int i = 0; i < NUM_DOCS; i++) {
      for (long[] pt : pointsOfDoc(i)) {
        if (x1 <= pt[0] && pt[0] <= x2 && y1 <= pt[1] && pt[1] <= y2) {
          docs.add(i);
          break;
        }
      }
    }
    return new ArrayList<>(docs);
  }

  static void read(Path indexDir) throws Exception {
    try (IndexReader reader = DirectoryReader.open(FSDirectory.open(indexDir))) {
      long size = 0;
      long docCount = 0;
      for (LeafReaderContext leaf : reader.leaves()) {
        PointValues pv = leaf.reader().getPointValues("pt");
        if (pv == null) {
          throw new AssertionError("no point values for pt");
        }
        if (pv.getNumIndexDimensions() != 2 || pv.getNumDimensions() != 2) {
          throw new AssertionError("dims " + pv.getNumDimensions() + "/" + pv.getNumIndexDimensions());
        }
        if (pv.getBytesPerDimension() != 8) {
          throw new AssertionError("bytes per dim " + pv.getBytesPerDimension());
        }
        size += pv.size();
        docCount += pv.getDocCount();
        byte[] min = pv.getMinPackedValue();
        byte[] max = pv.getMaxPackedValue();
        checkMinmax(min, max);
      }
      if (size != NUM_DOCS + NUM_DOCS / 10) {
        throw new AssertionError("size " + size + " expected " + (NUM_DOCS + NUM_DOCS / 10));
      }
      if (docCount != NUM_DOCS) {
        throw new AssertionError("docCount " + docCount + " expected " + NUM_DOCS);
      }

      // six boxes across the value space, plus one full box and one empty box
      long[][] boxes = {
        {100_000, 130_000, 200_000, 245_000},
        {250_000, 280_000, 270_000, 315_000},
        {400_000, 430_000, 340_000, 385_000},
        {550_000, 580_000, 410_000, 455_000},
        {700_000, 730_000, 480_000, 525_000},
        {850_000, 880_000, 550_000, 595_000},
        {minOf(0), maxOf(0), minOf(1), maxOf(1)},
        {5, 6, 5, 6},
      };
      for (long[] box : boxes) {
        List<Integer> want = expected(box[0], box[1], box[2], box[3]);

        // exact intersect: every doc with a point inside the box, per leaf
        // (multi-valued docs arrive once per matching point: collect into a set)
        TreeSet<Integer> gotIntersect = new TreeSet<>();
        for (LeafReaderContext leaf : reader.leaves()) {
          PointValues pv = leaf.reader().getPointValues("pt");
          final int docBase = leaf.docBase;
          pv.intersect(
              new PointValues.IntersectVisitor() {
                @Override
                public void visit(int docID) {
                  // bulk shortcut: compare() declared this cell fully inside the
                  // box, so every doc in it matches
                  gotIntersect.add(docBase + docID);
                }

                @Override
                public void visit(int docID, byte[] packedValue) {
                  long x = NumericUtils.sortableBytesToLong(packedValue, 0);
                  long y = NumericUtils.sortableBytesToLong(packedValue, 8);
                  if (box[0] <= x && x <= box[1] && box[2] <= y && y <= box[3]) {
                    gotIntersect.add(docBase + docID);
                  }
                }

                @Override
                public PointValues.Relation compare(byte[] minPacked, byte[] maxPacked) {
                  long x1 = NumericUtils.sortableBytesToLong(minPacked, 0);
                  long x2 = NumericUtils.sortableBytesToLong(maxPacked, 0);
                  long y1 = NumericUtils.sortableBytesToLong(minPacked, 8);
                  long y2 = NumericUtils.sortableBytesToLong(maxPacked, 8);
                  if (x2 < box[0] || x1 > box[1] || y2 < box[2] || y1 > box[3]) {
                    return PointValues.Relation.CELL_OUTSIDE_QUERY;
                  }
                  if (box[0] <= x1 && x2 <= box[1] && box[2] <= y1 && y2 <= box[3]) {
                    return PointValues.Relation.CELL_INSIDE_QUERY;
                  }
                  return PointValues.Relation.CELL_CROSSES_QUERY;
                }
              });
        }
        check("intersect box " + Arrays.toString(box), want, gotIntersect.stream().mapToInt(Integer::intValue).toArray());

        // the same box through the query stack (docs come back in index order,
        // which is document id order — the corpus was added sequentially)
        try (IndexReader reopen = DirectoryReader.open(FSDirectory.open(indexDir))) {
          IndexSearcher searcher = new IndexSearcher(reopen);
          searcher.setQueryCache(null);
          ScoreDoc[] hits =
              searcher.search(
                      LongPoint.newRangeQuery(
                          "pt",
                          new long[] {box[0], box[2]},
                          new long[] {box[1], box[3]}),
                      Integer.MAX_VALUE)
                  .scoreDocs;
          int[] got = new int[hits.length];
          for (int i = 0; i < hits.length; i++) {
            got[i] = hits[i].doc;
          }
          check("query box " + Arrays.toString(box), want, got);
        }
      }
      System.out.println("NdPointsGate OK");
    }
  }

  static long expectedMinDim0;
  static long expectedMinDim1;
  static long expectedMaxDim0;
  static long expectedMaxDim1;

  static void checkMinmax(byte[] min, byte[] max) {
    long minX = NumericUtils.sortableBytesToLong(min, 0);
    long minY = NumericUtils.sortableBytesToLong(min, 8);
    long maxX = NumericUtils.sortableBytesToLong(max, 0);
    long maxY = NumericUtils.sortableBytesToLong(max, 8);
    if (minX != expectedMinDim0 || minY != expectedMinDim1
        || maxX != expectedMaxDim0 || maxY != expectedMaxDim1) {
      throw new AssertionError(
          "bounds [" + minX + "," + minY + " .. " + maxX + "," + maxY + "] expected ["
              + expectedMinDim0 + "," + expectedMinDim1 + " .. " + expectedMaxDim0 + ","
              + expectedMaxDim1 + "]");
    }
  }
}
