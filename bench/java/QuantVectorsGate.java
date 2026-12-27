import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;

import org.apache.lucene.codecs.KnnVectorsFormat;
import org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat;
import org.apache.lucene.codecs.lucene104.Lucene104Codec;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsFormat;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/** Scalar-quantized vectors gate (#28): the Lucene104ScalarQuantizedVectorsFormat
 * family written by BOTH engines; the masked .veq/.vemq/.vec/.vemf dumps must be
 * byte-identical, and this reader side opens the lucene-rs-written index with real
 * Lucene 10.6.1 and verifies the per-document dequantized vectors equal the ones
 * Lucene itself dequantizes from its own (byte-identical) files.
 *
 * Usage:
 *   QuantVectorsGate dump-java <segment-dir> <out-dir> — write the corpus with
 *       Lucene (per-field dispatch: "qv" quantized flat, others HNSW) and copy the
 *       masked quantized family files to <out-dir>
 *   QuantVectorsGate read <index-dir> <java-index-dir> — open the lucene-rs index
 *       and compare per-doc dequantized vectors against the Lucene index's
 */
public class QuantVectorsGate {
  static long splitmix64(long x) {
    long z = x + 0x9E3779B97F4A7C15L;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  static final int DIM = 8;

  static float[] vectorOf(long i) {
    float[] v = new float[DIM];
    for (int c = 0; c < DIM; c++) {
      v[c] = ((splitmix64(i * 32 + c) & 0xFFFFL) / 32768.0f) - 1.0f;
    }
    return v;
  }

  /** every fifth document reuses the previous vector (duplicate rows) */
  static float[] vectorForDoc(long i) {
    return i % 5 == 0 && i > 0 ? vectorOf(i - 1) : vectorOf(i);
  }

  static final String FIELD = "qv";

  public static void main(String[] args) throws Exception {
    switch (args[0]) {
      case "dump-java" -> dumpJava(Paths.get(args[1]), Paths.get(args[2]));
      case "read" -> read(Paths.get(args[1]), Paths.get(args[2]));
      default -> throw new AssertionError("unknown mode " + args[0]);
    }
  }

  static void dumpJava(Path segmentDir, Path outDir) throws Exception {
    IndexWriterConfig config = new IndexWriterConfig();
    config.setUseCompoundFile(false);
    config.setCodec(
        new Lucene104Codec() {
          @Override
          public KnnVectorsFormat getKnnVectorsFormatForField(String field) {
            return FIELD.equals(field)
                ? new Lucene104ScalarQuantizedVectorsFormat()
                : new Lucene99HnswVectorsFormat();
          }
        });
    try (Directory dir = FSDirectory.open(segmentDir);
        IndexWriter w = new IndexWriter(dir, config)) {
      for (long i = 0; i < NUM_DOCS; i++) {
        Document doc = new Document();
        doc.add(new KnnFloatVectorField(FIELD, vectorForDoc(i), VectorSimilarityFunction.DOT_PRODUCT));
        w.addDocument(doc);
      }
      w.commit();
    }
    dumpFiles(segmentDir, outDir);
  }

  static final long NUM_DOCS = 128;

  /** Copies the quantized family (same suffix, four files) with the header id and
   * footer CRC zeroed. Header id offset = 4 (magic) + 1 (vint codec length) +
   * codecLen + 4 (BE version); the footer's last 8 bytes are the CRC. */
  static void dumpFiles(Path segmentDir, Path outDir) throws Exception {
    Files.createDirectories(outDir);
    for (String ext : new String[] {".veq", ".vemq", ".vec", ".vemf"}) {
      byte[] data =
          Files.readAllBytes(
              segmentDir.resolve("_0_Lucene104ScalarQuantizedVectorsFormat_0" + ext));
      int codecLen = data[4] & 0xFF;
      int idAt = 4 + 1 + codecLen + 4;
      Arrays.fill(data, idAt, idAt + 16, (byte) 0);
      Arrays.fill(data, data.length - 8, data.length, (byte) 0);
      Files.write(
          outDir.resolve("_0_Lucene104ScalarQuantizedVectorsFormat_0" + ext), data);
    }
    System.out.println("dumped masked quantized family files to " + outDir);
  }

  static void read(Path indexDir, Path javaDir) throws Exception {
    try (IndexReader ours = DirectoryReader.open(FSDirectory.open(indexDir));
        IndexReader reference = DirectoryReader.open(FSDirectory.open(javaDir))) {
      for (LeafReaderContext leaf : ours.leaves()) {
        LeafReader r = leaf.reader();
        var values = r.getFloatVectorValues(FIELD);
        if (values == null) {
          throw new AssertionError("no float vector values for " + FIELD);
        }
        if (values.size() != NUM_DOCS) {
          throw new AssertionError("size " + values.size() + " expected " + NUM_DOCS);
        }
        var referenceValues = reference.leaves().get(0).reader().getFloatVectorValues(FIELD);
        for (int i = 0; i < NUM_DOCS; i++) {
          float[] got = values.vectorValue(i);
          float[] want = referenceValues.vectorValue(i);
          for (int c = 0; c < DIM; c++) {
            if (Float.floatToRawIntBits(got[c]) != Float.floatToRawIntBits(want[c])) {
              throw new AssertionError(
                  "doc "
                      + i
                      + " dim "
                      + c
                      + ": dequantized "
                      + got[c]
                      + " expected "
                      + want[c]);
            }
          }
        }
      }
      System.out.println("QuantVectorsGate OK");
    }
  }
}
