import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.TreeSet;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.LatLonPoint;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** LatLon gate (#29, part 3b): a geo-point corpus written by BOTH engines —
 * the masked .kdd/.kdm/.kdi dumps must be byte-identical (2 dims x 4 bytes),
 * and this reader side opens the lucene-rs-written index with real Lucene
 * 10.6.1 and verifies newBoxQuery result sets, including a date-line crossing.
 *
 * Usage:
 *   LatLonGate dump-java <segment-dir> <out-dir> — write the corpus with Lucene
 *       and copy the masked points files to <out-dir>
 *   LatLonGate read <index-dir> — open the lucene-rs index and verify boxes
 */
public class LatLonGate {
  static long splitmix64(long x) {
    long z = x + 0x9E3779B97F4A7C15L;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  static final int NUM_DOCS = 200;

  static double latOf(long i) {
    // spread over the inhabited range plus a couple of extremes
    if (i == 7) {
      return 89.0;
    }
    if (i == 13) {
      return -89.0;
    }
    return ((splitmix64(i * 2 + 1) & 0x1FFFFF) / 2097151.0) * 160.0 - 80.0;
  }

  static double lonOf(long i) {
    if (i == 9) {
      return 179.9999999;
    }
    if (i == 11) {
      return -179.9999999;
    }
    return ((splitmix64(i * 2) & 0x3FFFFF) / 4194303.0) * 360.0 - 180.0;
  }

  /** documents with ANY point inside the box (no multi-valued docs here) */
  static List<Integer> expected(double minLat, double maxLat, double minLon, double maxLon) {
    TreeSet<Integer> docs = new TreeSet<>();
    for (int i = 0; i < NUM_DOCS; i++) {
      double lat = latOf(i);
      double lon = lonOf(i);
      boolean in;
      if (minLon <= maxLon) {
        in = lat >= minLat && lat <= maxLat && lon >= minLon && lon <= maxLon;
      } else {
        // date line: lon >= minLon OR lon <= maxLon
        in = lat >= minLat && lat <= maxLat && (lon >= minLon || lon <= maxLon);
      }
      if (in) {
        docs.add(i);
      }
    }
    return new ArrayList<>(docs);
  }

  public static void main(String[] args) throws Exception {
    switch (args[0]) {
      case "dump-java" -> dumpJava(Paths.get(args[1]), Paths.get(args[2]));
      case "read" -> read(Paths.get(args[1]));
      case "distance-dump" -> distanceDump(Paths.get(args[1]));
      default -> throw new AssertionError("unknown mode " + args[0]);
    }
  }

  static void dumpJava(Path segmentDir, Path outDir) throws Exception {
    IndexWriterConfig config = new IndexWriterConfig();
    config.setUseCompoundFile(false);
    try (Directory dir = FSDirectory.open(segmentDir);
        IndexWriter w = new IndexWriter(dir, config)) {
      for (long i = 0; i < NUM_DOCS; i++) {
        Document doc = new Document();
        doc.add(new LatLonPoint("loc", latOf(i), lonOf(i)));
        w.addDocument(doc);
      }
      w.commit();
    }
    Files.createDirectories(outDir);
    for (String ext : new String[] {".kdd", ".kdm", ".kdi"}) {
      byte[] data = Files.readAllBytes(segmentDir.resolve("_0" + ext));
      int codecLen = data[4] & 0xFF;
      int idAt = 4 + 1 + codecLen + 4;
      Arrays.fill(data, idAt, idAt + 16, (byte) 0);
      Arrays.fill(data, data.length - 8, data.length, (byte) 0);
      Files.write(outDir.resolve("_0" + ext), data);
    }
    System.out.println("dumped masked geo points files to " + outDir);
  }

  static final double[][] CIRCLES = {
    {41.8919, 12.5113, 1_000_000.0},
    {41.8919, 12.5113, 8_000_000.0},
    {0.0, 0.0, 1_000_000.0},
    {35.6762, 139.6503, 12_000_000.0},
    {0.0, 0.0, 20_016_000.0},
  };

  /** Dumps "index<TAB>docIds" per circle for cross-engine diffing. */
  static void distanceDump(Path indexDir) throws Exception {
    try (IndexReader reader = DirectoryReader.open(FSDirectory.open(indexDir))) {
      IndexSearcher searcher = new IndexSearcher(reader);
      searcher.setQueryCache(null);
      for (int c = 0; c < CIRCLES.length; c++) {
        ScoreDoc[] hits =
            searcher
                .search(
                    LatLonPoint.newDistanceQuery(
                        "loc", CIRCLES[c][0], CIRCLES[c][1], CIRCLES[c][2]),
                    Integer.MAX_VALUE)
                .scoreDocs;
        List<Integer> ids = new ArrayList<>();
        for (ScoreDoc sd : hits) {
          ids.add(sd.doc);
        }
        java.util.Collections.sort(ids);
        System.out.println(c + "\t" + ids);
      }
    }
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

  /** Documents whose QUANTIZED coordinates sit within the radius — the same
   * acceptance predicate the distance query applies to encoded points. */
  static List<Integer> expectedDistance(double qlat, double qlon, double radiusMeters) {
    TreeSet<Integer> docs = new TreeSet<>();
    double sortKey = org.apache.lucene.util.SloppyMath.haversinMeters(Double.MAX_VALUE) <= radiusMeters
        ? org.apache.lucene.util.SloppyMath.haversinMeters(Double.MAX_VALUE)
        : org.apache.lucene.geo.GeoUtils.distanceQuerySortKey(radiusMeters);
    for (int i = 0; i < NUM_DOCS; i++) {
      double lat = org.apache.lucene.geo.GeoEncodingUtils.decodeLatitude(
          org.apache.lucene.geo.GeoEncodingUtils.encodeLatitude(latOf(i)));
      double lon = org.apache.lucene.geo.GeoEncodingUtils.decodeLongitude(
          org.apache.lucene.geo.GeoEncodingUtils.encodeLongitude(lonOf(i)));
      if (org.apache.lucene.util.SloppyMath.haversinSortKey(lat, lon, qlat, qlon) <= sortKey) {
        docs.add(i);
      }
    }
    return new ArrayList<>(docs);
  }

  static void read(Path indexDir) throws Exception {
    try (IndexReader reader = DirectoryReader.open(FSDirectory.open(indexDir))) {
      IndexSearcher searcher = new IndexSearcher(reader);
      searcher.setQueryCache(null);
      double[][] boxes = {
        {30.0, 60.0, 10.0, 45.0}, // Europe
        {-40.0, -20.0, -60.0, -40.0},
        {10.0, 40.0, 100.0, 140.0},
        {65.0, 89.5, -20.0, 20.0},
        {-12.0, 12.0, 178.0, -178.0}, // date line crossing
        {-90.0, 90.0, -180.0, 180.0}, // the whole world (the -89 doc needs a
        // minimum quantizing below its cell: ceil(-89) sits one cell above it)
      };
      for (double[] box : boxes) {
        List<Integer> want = expected(box[0], box[1], box[2], box[3]);
        ScoreDoc[] hits =
            searcher
                .search(
                    LatLonPoint.newBoxQuery("loc", box[0], box[1], box[2], box[3]),
                    Integer.MAX_VALUE)
                .scoreDocs;
        int[] got = new int[hits.length];
        for (int i = 0; i < hits.length; i++) {
          got[i] = hits[i].doc;
        }
        Arrays.sort(got);
        check("box " + Arrays.toString(box), want, got);
      }
      // distance queries: the expected sets use the SAME quantized predicate
      // Lucene applies (encode -> decode per doc coordinate, then the clobbered
      // haversin sort key against distanceQuerySortKey)
      for (double[] c : CIRCLES) {
        List<Integer> want = expectedDistance(c[0], c[1], c[2]);
        ScoreDoc[] hits =
            searcher
                .search(
                    LatLonPoint.newDistanceQuery("loc", c[0], c[1], c[2]),
                    Integer.MAX_VALUE)
                .scoreDocs;
        int[] got = new int[hits.length];
        for (int i = 0; i < hits.length; i++) {
          got[i] = hits[i].doc;
        }
        Arrays.sort(got);
        check("distance " + Arrays.toString(c), want, got);
      }
      System.out.println("LatLonGate OK");
    }
  }
}
