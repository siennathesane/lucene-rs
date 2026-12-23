import java.io.BufferedReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.document.NumericDocValuesField;
import org.apache.lucene.document.SortedDocValuesField;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.util.BytesRef;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LogByteSizeMergePolicy;
import org.apache.lucene.store.FSDirectory;

/** Indexes the normalized corpus (one doc per line) into a single-segment Lucene index. */
public class Indexer {
  /** Deterministic per-document vector; mirrored by bench/rust/src/lib.rs doc_vector. */
  static float[] docVector(long doc, int dim) {
    float[] v = new float[dim];
    for (int j = 0; j < dim; j++) {
      int hash = 0x811C9DC5;
      for (byte b : ("v:" + doc + ":" + j).getBytes(StandardCharsets.UTF_8)) {
        hash ^= (b & 0xff);
        hash *= 16777619;
      }
      v[j] = ((hash & 0xFFFFF) / (float) (1 << 20)) - 0.5f;
    }
    return v;
  }

  public static void main(String[] args) throws Exception {
    Analyzer analyzer =
        new Analyzer() {
          @Override
          protected TokenStreamComponents createComponents(String fieldName) {
            Tokenizer t = new WhitespaceTokenizer();
            return new TokenStreamComponents(t);
          }
        };
    FieldType ft = new FieldType();
    ft.setTokenized(true);
    boolean positions = false;
    boolean docValues = false;
    boolean points = false;
    int vectorsDim = 0;
    boolean storedBody = false;
    for (int i = 0; i < args.length; i++) {
      if (args[i].equals("--positions")) positions = true;
      if (args[i].equals("--doc-values")) docValues = true;
      if (args[i].equals("--points")) points = true;
      if (args[i].equals("--stored-body")) storedBody = true;
      if (args[i].equals("--vectors") && i + 1 < args.length) vectorsDim = Integer.parseInt(args[i + 1]);
    }
    ft.setIndexOptions(positions ? IndexOptions.DOCS_AND_FREQS_AND_POSITIONS : IndexOptions.DOCS_AND_FREQS);
    ft.setStored(storedBody);
    ft.freeze();

    IndexWriterConfig iwc = new IndexWriterConfig(analyzer);
    iwc.setOpenMode(IndexWriterConfig.OpenMode.CREATE);
    iwc.setRAMBufferSizeMB(2000);
    iwc.setUseCompoundFile(false);
    // Log merge policy merges adjacent segments only, so doc IDs keep corpus order.
    iwc.setMergePolicy(new LogByteSizeMergePolicy());
    long t0 = System.nanoTime();
    int n = 0;
    try (FSDirectory dir = FSDirectory.open(Paths.get(args[1]));
        IndexWriter w = new IndexWriter(dir, iwc);
        BufferedReader r = Files.newBufferedReader(Paths.get(args[0]), StandardCharsets.UTF_8)) {
      Document doc = new Document();
      Field body = new Field("body", "", ft);
      NumericDocValuesField id = new NumericDocValuesField("id", 0);
      NumericDocValuesField dvN = docValues ? new NumericDocValuesField("n", 0) : null;
      SortedDocValuesField dvTag =
          docValues ? new SortedDocValuesField("tag", new BytesRef("")) : null;
      LongPoint ptN = points ? null : null;
      if (points) ptN = new LongPoint("n", 0);
      KnnFloatVectorField vec = vectorsDim > 0 ? new KnnFloatVectorField("vec", new float[vectorsDim], VectorSimilarityFunction.EUCLIDEAN) : null;
      doc.add(body);
      doc.add(id);
      if (dvN != null) doc.add(dvN);
      if (dvTag != null) doc.add(dvTag);
      if (ptN != null) doc.add(ptN);
      if (vec != null) doc.add(vec);
      for (String line; (line = r.readLine()) != null; ) {
        body.setStringValue(line);
        id.setLongValue(n);
        if (dvN != null) dvN.setLongValue(n);
        if (dvTag != null) dvTag.setBytesValue(new BytesRef(String.format("t%03d", n % 1000)));
        if (ptN != null) ptN.setLongValue(n);
        if (vec != null) vec.setVectorValue(docVector(n, vectorsDim));
        n++;
        w.addDocument(doc);
      }
      double invert = (System.nanoTime() - t0) / 1e9;
      w.forceMerge(1);
      w.commit();
      System.out.printf(
          "{\"engine\":\"lucene\",\"docs\":%d,\"index_secs\":%.2f,\"total_secs_incl_forcemerge\":%.2f}%n",
          n, invert, (System.nanoTime() - t0) / 1e9);
    }
  }
}
