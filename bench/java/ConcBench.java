import java.io.BufferedReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.SearcherFactory;
import org.apache.lucene.search.SearcherManager;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.store.FSDirectory;

/** The concurrency gate: three phases over the same corpus with 4 threads —
 * 1. concurrent indexing throughput (docs/s),
 * 2. NRT refresh visibility (reopen after flush, refresh µs),
 * 3. concurrent search QPS over the flushed multi-segment index.
 * Mirrors bench/rust/src/bin/concbench.rs. */
public class ConcBench {
  public static void main(String[] args) throws Exception {
    String corpus = args[0];
    String idx = args[1];
    int threads = args.length > 2 ? Integer.parseInt(args[2]) : 4;
    Analyzer analyzer =
        new Analyzer() {
          @Override
          protected TokenStreamComponents createComponents(String fieldName) {
            return new TokenStreamComponents(new WhitespaceTokenizer());
          }
        };
    FieldType ft = new FieldType();
    ft.setTokenized(true);
    ft.setIndexOptions(IndexOptions.DOCS_AND_FREQS);
    ft.freeze();

    // read the first 100k lines into memory (shared evenly across threads)
    List<String> lines = new ArrayList<>();
    try (BufferedReader r = Files.newBufferedReader(Paths.get(corpus), StandardCharsets.UTF_8)) {
      String line;
      while ((line = r.readLine()) != null && lines.size() < 100_000) {
        lines.add(line);
      }
    }
    try (FSDirectory dir = FSDirectory.open(Paths.get(idx))) {
      IndexWriterConfig iwc = new IndexWriterConfig(analyzer);
      iwc.setOpenMode(IndexWriterConfig.OpenMode.CREATE);
      iwc.setRAMBufferSizeMB(16);
      iwc.setUseCompoundFile(false);
      IndexWriter w = new IndexWriter(dir, iwc);

      // ---- phase 1: concurrent indexing ----
      long t0 = System.nanoTime();
      ExecutorService pool = Executors.newFixedThreadPool(threads);
      CountDownLatch start = new CountDownLatch(1);
      List<Future<?>> fs = new ArrayList<>();
      int per = lines.size() / threads;
      for (int t = 0; t < threads; t++) {
        int lo = t * per;
        int hi = t == threads - 1 ? lines.size() : lo + per;
        fs.add(
            pool.submit(
                () -> {
                  start.await();
                  for (int i = lo; i < hi; i++) {
                    Document d = new Document();
                    d.add(new Field("body", lines.get(i), ft));
                    d.add(new org.apache.lucene.document.StringField("id", "d" + i, org.apache.lucene.document.Field.Store.NO));
                    w.addDocument(d);
                  }
                  return null;
                }));
      }
      start.countDown();
      for (Future<?> f : fs) f.get();
      long indexNs = System.nanoTime() - t0;
      w.commit();

      // ---- phase 2: NRT refresh visibility ----
      SearcherManager mgr = new SearcherManager(
          w,
          false,
          false,
          new SearcherFactory() {
            public IndexSearcher newSearcher(org.apache.lucene.index.IndexReader r) {
              IndexSearcher s = new IndexSearcher(r);
              s.setQueryCache(null);
              return s;
            }
          });
      Document d = new Document();
      d.add(new Field("body", "nrt marker term unique", ft));
      d.add(new org.apache.lucene.document.StringField("id", "d-nrt", org.apache.lucene.document.Field.Store.NO));
      long addNs = System.nanoTime();
      w.addDocument(d);
      long addUs = (System.nanoTime() - addNs) / 1_000;
      long r0 = System.nanoTime();
      mgr.maybeRefreshBlocking();
      long refreshUs = (System.nanoTime() - r0) / 1_000;
      int seen;
      IndexSearcher snrt = mgr.acquire();
      try {
        seen = snrt.count(new TermQuery(new org.apache.lucene.index.Term("id", "d-nrt")));
      } finally {
        mgr.release(snrt);
      }
      if (seen != 1) throw new IllegalStateException("NRT visibility lost: " + seen);

      // steady-state refresh: two more add+refresh rounds on a warm SearcherManager,
      // report the min (the first refresh above pays one-time reader construction)
      long steadyUs = Long.MAX_VALUE;
      for (int i = 0; i < 2; i++) {
        Document d2 = new Document();
        d2.add(new Field("body", "nrt marker term unique", ft));
        d2.add(new org.apache.lucene.document.StringField("id", "d-nrt-" + i,
            org.apache.lucene.document.Field.Store.NO));
        w.addDocument(d2);
        long r1 = System.nanoTime();
        mgr.maybeRefreshBlocking();
        steadyUs = Math.min(steadyUs, (System.nanoTime() - r1) / 1_000);
      }

      // ---- phase 3: concurrent search QPS ----
      mgr.maybeRefreshBlocking();
      Query[] queries = {
        new TermQuery(new org.apache.lucene.index.Term("body", "the")),
        new TermQuery(new org.apache.lucene.index.Term("body", "of")),
        new TermQuery(new org.apache.lucene.index.Term("body", "wikipedia")),
        new TermQuery(new org.apache.lucene.index.Term("body", "and")),
        new TermQuery(new org.apache.lucene.index.Term("body", "history")),
        new TermQuery(new org.apache.lucene.index.Term("body", "university")),
        new TermQuery(new org.apache.lucene.index.Term("body", "league")),
        new TermQuery(new org.apache.lucene.index.Term("body", "album")),
      };
      AtomicLong sink = new AtomicLong();
      // warmup
      for (int i = 0; i < 3; i++) {
        for (Query q : queries) {
          IndexSearcher sw = mgr.acquire();
          try {
            sink.addAndGet(sw.search(q, 10).scoreDocs.length);
          } finally {
            mgr.release(sw);
          }
        }
      }
      long q0 = System.nanoTime();
      int iters = 60;
      CountDownLatch qstart = new CountDownLatch(1);
      List<Future<?>> qfs = new ArrayList<>();
      for (int t = 0; t < threads; t++) {
        qfs.add(
            pool.submit(
                () -> {
                  qstart.await();
                  for (int i = 0; i < iters / threads; i++) {
                    for (Query q : queries) {
                      IndexSearcher sw = mgr.acquire();
                      try {
                        sink.addAndGet(sw.search(q, 10).scoreDocs.length);
                      } finally {
                        mgr.release(sw);
                      }
                    }
                  }
                  return null;
                }));
      }
      qstart.countDown();
      for (Future<?> f : qfs) f.get();
      long searchNs = System.nanoTime() - q0;
      pool.shutdown();

      int nSeg;
      try (IndexReader r = DirectoryReader.open(dir)) {
        nSeg = r.leaves().size();
      }
      System.out.printf(
          "{\"engine\":\"lucene\",\"docs\":%d,\"threads\":%d,\"index_ms\":%.0f,\"add_us\":%d,"
              + "\"refresh_us\":%d,\"steady_refresh_us\":%d,\"nrt_seen\":%d,\"segments\":%d,"
              + "\"search_qps\":%.0f,\"sink\":%d}%n",
          lines.size(),
          threads,
          indexNs / 1e6,
          addUs,
          refreshUs,
          steadyUs,
          seen,
          nSeg,
          (double) threads * iters / threads * queries.length / (searchNs / 1e9),
          sink.get());
    }
  }
}
