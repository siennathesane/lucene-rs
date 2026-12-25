import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import org.apache.lucene.document.LongPoint;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.PointValues;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** Points gate (#51): point-range queries against a BKD index WRITTEN BY LUCENE-RS
 * (`index <corpus> <dir> --docs-only --lucene-format --points <mode>`).
 *
 * Usage: PointsGate <index-dir> <mode> <numDocs> [--sorted]
 *   mode: dense | sparse | dup | wide (see bench/rust/src/lib.rs point_value)
 *   --sorted: the index has an index sort on "key" (bench `index --sort-key`), so
 *   corpus document i sits at index position pos[i]
 * sparse mode must not be combined with `index --doc-values`: Lucene rewrites a range
 * that covers every point into a FieldExistsQuery, which it answers from the doc
 * values of the same field (present on every document) rather than the points.
 * Every range runs twice: as a query through IndexSearcher and as an exact
 * PointValues.intersect with a real cell comparison; both must equal the expected set.
 */
public class PointsGate {
  static long splitmix64(long x) {
    long z = x + 0x9E3779B97F4A7C15L;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  // the bench index sort key (bench/rust/src/bin/index.rs --sort-key)
  static long sortKey(long i) {
    return Long.remainderUnsigned((i * 6364136223846793005L + 1442695040888963407L) >>> 33, 1000003L);
  }

  static Long value(String mode, long i) {
    switch (mode) {
      case "sparse": return i % 3 == 0 ? i : null;
      case "dup": return i % 100;
      case "wide": return splitmix64(i);
      default: return i;
    }
  }

  static void check(String what, List<Integer> want, int[] got) {
    if (want.size() != got.length) {
      throw new AssertionError(what + ": hits " + got.length + " expected " + want.size());
    }
    for (int i = 0; i < got.length; i++) {
      if (want.get(i) != got[i]) {
        throw new AssertionError(what + ": hit " + i + " is doc " + got[i] + " expected " + want.get(i));
      }
    }
  }

  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    String mode = args[1];
    int n = Integer.parseInt(args[2]);
    boolean sorted = args.length > 3 && args[3].equals("--sorted");
    // corpus document i -> index position
    int[] pos = new int[n];
    for (int d = 0; d < n; d++) {
      pos[d] = d;
    }
    if (sorted) {
      Integer[] ids = new Integer[n];
      for (int d = 0; d < n; d++) {
        ids[d] = d;
      }
      java.util.Arrays.sort(ids, (a, b) -> {
        int c = Long.compare(sortKey(a), sortKey(b));
        return c != 0 ? c : Integer.compare(a, b);
      });
      for (int d = 0; d < n; d++) {
        pos[ids[d]] = d;
      }
    }
    long[][] ranges = mode.equals("wide")
        ? new long[][] {
            {Long.MIN_VALUE, Long.MAX_VALUE}, {0, Long.MAX_VALUE}, {-1, 1}, {-1_000_000, 1_000_000},
            {-1L << 62, -1L << 40}, {Long.MIN_VALUE, Long.MIN_VALUE + (1L << 48)},
            {Long.MAX_VALUE - 5, Long.MAX_VALUE}, {123456789012L, 123456789012L}
        }
        : new long[][] {
            {0, n - 1}, {0, 0}, {n - 1, n - 1}, {10, 19}, {511, 513}, {1000, 1999},
            {n / 2, n / 2 + 7}, {-5, -1}, {n, n + 10}
        };
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      IndexSearcher searcher = new IndexSearcher(reader);
      LeafReader leaf = reader.leaves().get(0).reader();
      PointValues pv = leaf.getPointValues("n");
      if (pv == null) {
        throw new AssertionError("no points for field n");
      }
      long wantCount = 0;
      for (int i = 0; i < n; i++) {
        if (value(mode, i) != null) {
          wantCount++;
        }
      }
      if (pv.size() != wantCount) {
        throw new AssertionError("point count " + pv.size() + " expected " + wantCount);
      }
      for (long[] r : ranges) {
        List<Integer> want = new ArrayList<>();
        for (int i = 0; i < n; i++) {
          Long v = value(mode, i);
          if (v != null && v >= r[0] && v <= r[1]) {
            want.add(pos[i]);
          }
        }
        java.util.Collections.sort(want);
        ScoreDoc[] hits = searcher.search(LongPoint.newRangeQuery("n", r[0], r[1]), n).scoreDocs;
        int[] got = new int[hits.length];
        for (int i = 0; i < hits.length; i++) {
          got[i] = hits[i].doc;
        }
        check("range [" + r[0] + "," + r[1] + "] query", want, got);

        List<Integer> visited = new ArrayList<>();
        final long lo = r[0];
        final long hi = r[1];
        pv.intersect(new PointValues.IntersectVisitor() {
          @Override
          public void visit(int docID) {
            // cells fully inside the query visit doc ids without their packed values
            visited.add(docID);
          }

          @Override
          public void visit(org.apache.lucene.search.DocIdSetIterator iterator) throws IOException {
            for (int d = iterator.nextDoc(); d != org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
                d = iterator.nextDoc()) {
              visited.add(d);
            }
          }

          @Override
          public void visit(org.apache.lucene.util.IntsRef ref) {
            for (int i = 0; i < ref.length; i++) {
              visited.add(ref.ints[ref.offset + i]);
            }
          }

          @Override
          public void visit(int docID, byte[] packedValue) {
            if (matches(packedValue)) {
              visited.add(docID);
            }
          }

          @Override
          public void visit(org.apache.lucene.search.DocIdSetIterator iterator, byte[] packedValue)
              throws IOException {
            if (matches(packedValue)) {
              visit(iterator);
            }
          }

          boolean matches(byte[] packedValue) {
            return compare(packedValue, packedValue) == PointValues.Relation.CELL_INSIDE_QUERY;
          }

          @Override
          public PointValues.Relation compare(byte[] minPackedValue, byte[] maxPackedValue) {
            long cellMin = LongPoint.decodeDimension(minPackedValue, 0);
            long cellMax = LongPoint.decodeDimension(maxPackedValue, 0);
            if (cellMin > hi || cellMax < lo) {
              return PointValues.Relation.CELL_OUTSIDE_QUERY;
            }
            if (cellMin >= lo && cellMax <= hi) {
              return PointValues.Relation.CELL_INSIDE_QUERY;
            }
            return PointValues.Relation.CELL_CROSSES_QUERY;
          }
        });
        // a BKD walk visits points in value order, not doc order
        // corpus documents in position order
        java.util.Collections.sort(visited);
        check("range [" + r[0] + "," + r[1] + "] intersect", want, visited.stream().mapToInt(Integer::intValue).toArray());
        System.out.println("range [" + r[0] + "," + r[1] + "] = " + want.size());
      }
      System.out.println("points=" + pv.size());
      System.out.println("PointsGate OK");
    }
  }
}
