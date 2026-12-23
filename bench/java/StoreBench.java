import java.nio.file.Paths;
import org.apache.lucene.store.MMapDirectory;

/** Random whole-document stored-field fetches (the compression gate's latency half;
 * the size half is the .fdt file size). Mirrors bench/rust/src/bin/storedbench.rs. */
public class StoreBench {
  public static void main(String[] args) throws Exception {
    String idx = args[0];
    int warmup = args.length > 1 ? Integer.parseInt(args[1]) : 200;
    int timed = args.length > 2 ? Integer.parseInt(args[2]) : 2000;
    long sink = 0;
    try (var dir = MMapDirectory.open(Paths.get(idx));
        var reader = org.apache.lucene.index.DirectoryReader.open(dir)) {
      var stored = reader.storedFields();
      int n = reader.numDocs();
      long[] state = {0x9E3779B97F4A7C15L};
      java.util.function.IntSupplier nextDoc =
          () -> {
            state[0] += 0xA0761D6478BD642FL;
            long z = state[0];
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z ^= z >>> 31;
            return Math.floorMod(z, n);
          };
      for (int i = 0; i < warmup; i++) {
        sink += stored.document(nextDoc.getAsInt()).getFields().size();
      }
      double total = 0;
      for (int i = 0; i < timed; i++) {
        int doc = nextDoc.getAsInt();
        long t0 = System.nanoTime();
        sink += stored.document(doc).getFields().size();
        total += (System.nanoTime() - t0) / 1e3;
      }
      System.out.printf(
          "{\"engine\":\"lucene\",\"docs\":%d,\"us_per_fetch\":%.2f,\"sink\":%d}%n", n, total / timed, sink);
    }
  }
}
