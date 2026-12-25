import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.index.VectorSimilarityFunction;

/**
 * Vector gate (#52): the knn vectors of an index WRITTEN BY LUCENE-RS
 * ({@code index <corpus> <dir> --lucene-format --vectors <dim>}) as Lucene 10.6.1
 * reads them.
 *
 * <p>Usage: VectorsGate &lt;index-dir&gt; &lt;numDocs&gt; &lt;dim&gt; [queries] [k]
 *
 * <p>Every stored vector must equal the bench's {@code docVector(doc, dim)} bit for bit,
 * and Lucene's own approximate search over the written graph is measured against the
 * exact top-k (brute force with Lucene's score function). recall@k is printed for
 * comparison with the same gate over a Lucene-written index (equal recall at equal k
 * is the bar; on random 16-dim vectors over 20k documents both sit near 0.84). Below
 * Lucene's tiny-segment threshold no graph exists and the search is exact.
 */
public class VectorsGate {
  // bench/rust/src/lib.rs doc_vector: fnv1a32("v:<doc>:<j>") in [-0.5, 0.5)
  static float[] docVector(long doc, int dim) {
    float[] v = new float[dim];
    for (int j = 0; j < dim; j++) {
      int hash = (int) 2_166_136_261L;
      for (byte b : ("v:" + doc + ":" + j).getBytes(java.nio.charset.StandardCharsets.UTF_8)) {
        hash ^= b & 0xFF;
        hash *= 16_777_619;
      }
      v[j] = (hash & 0xFFFFF) / 1_048_576.0f - 0.5f;
    }
    return v;
  }

  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    int n = Integer.parseInt(args[1]);
    int dim = Integer.parseInt(args[2]);
    int queries = args.length > 3 ? Integer.parseInt(args[3]) : 200;
    int k = args.length > 4 ? Integer.parseInt(args[4]) : 10;
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      if (reader.leaves().size() != 1) {
        throw new AssertionError("expected a single segment, got " + reader.leaves().size());
      }
      LeafReader leaf = reader.leaves().get(0).reader();
      FloatVectorValues values = ((org.apache.lucene.index.CodecReader) leaf).getVectorReader().getFloatVectorValues("vec");
      if (values == null || values.size() != n || values.dimension() != dim) {
        throw new AssertionError(
            "vectors " + (values == null ? "absent" : values.size() + "x" + values.dimension())
                + " expected " + n + "x" + dim);
      }
      float[][] all = new float[n][];
      for (int ord = 0; ord < n; ord++) {
        // dense field: ordinal == doc ID, so ord doubles as the document id
        float[] got = values.vectorValue(ord);
        float[] want = docVector(ord, dim);
        for (int j = 0; j < dim; j++) {
          if (Float.floatToRawIntBits(got[j]) != Float.floatToRawIntBits(want[j])) {
            throw new AssertionError(
                "vector " + ord + " dim " + j + ": " + got[j] + " expected " + want[j]);
          }
        }
        all[ord] = got.clone(); // vectorValue hands back a reusable buffer
      }
      // dense field: ordinal == doc ID
      var docs = values.iterator();
      for (int ord = 0; ord < n; ord++) {
        if (docs.nextDoc() != ord || docs.index() != ord) {
          throw new AssertionError("ordinal " + ord + " maps to doc " + docs.docID());
        }
      }

      IndexSearcher searcher = new IndexSearcher(reader);
      Random random = new Random(42);
      double recallSum = 0;
      int minHits = Integer.MAX_VALUE;
      for (int q = 0; q < queries; q++) {
        float[] query = new float[dim];
        for (int j = 0; j < dim; j++) {
          query[j] = random.nextFloat() - 0.5f;
        }
        // exact top-k with Lucene's own score function
        long[] exact = new long[k]; // score bits << 32 | ord, kept as the k best
        Arrays.fill(exact, Long.MIN_VALUE);
        for (int ord = 0; ord < n; ord++) {
          float score = VectorSimilarityFunction.EUCLIDEAN.compare(query, all[ord]);
          long packed = ((long) Float.floatToRawIntBits(score) << 32) | ord;
          if (packed > exact[k - 1]) {
            int at = k - 1;
            while (at > 0 && exact[at - 1] < packed) {
              exact[at] = exact[at - 1];
              at--;
            }
            exact[at] = packed;
          }
        }
        Set<Integer> truth = new HashSet<>();
        for (long e : exact) {
          if (e != Long.MIN_VALUE) {
            truth.add((int) (e & 0xFFFFFFFFL));
          }
        }
        ScoreDoc[] hits =
            searcher.search(new KnnFloatVectorQuery("vec", query, Math.min(k, n)), k).scoreDocs;
        if (hits.length != truth.size()) {
          throw new AssertionError("query " + q + ": " + hits.length + " hits, expected " + truth.size());
        }
        int found = 0;
        for (ScoreDoc hit : hits) {
          if (truth.contains(hit.doc)) {
            found++;
          }
        }
        minHits = Math.min(minHits, found);
        recallSum += (double) found / truth.size();
      }
      double recall = recallSum / queries;
      System.out.println("vectors=" + n + " dim=" + dim + " queries=" + queries + " k=" + k);
      System.out.println("recall@" + k + " = " + recall + " (worst query " + minHits + "/" + k + ")");
      // HNSW_GRAPH_THRESHOLD: fewer vectors than ln(n) * 100 means no graph
      boolean graph = n > (int) (Math.log(n) * 100);
      if (!graph && recall < 1.0) {
        throw new AssertionError("a graph-less segment must search exactly, recall " + recall);
      }
      if (graph && recall < 0.7) {
        throw new AssertionError("recall " + recall + " below the 0.7 floor");
      }
      System.out.println("VectorsGate OK");
    }
  }
}
