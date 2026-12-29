import java.io.BufferedReader;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.queries.function.FunctionScoreQuery;
import org.apache.lucene.queries.function.FunctionRangeQuery;
import org.apache.lucene.queries.function.valuesource.LongFieldSource;
import org.apache.lucene.search.DoubleValuesSource;
import org.apache.lucene.queries.mlt.MoreLikeThisQuery;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.NumericDocValues;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.FuzzyQuery;
import org.apache.lucene.search.PhraseQuery;
import org.apache.lucene.search.PrefixQuery;
import org.apache.lucene.search.WildcardQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.FieldDoc;
import org.apache.lucene.search.MatchAllDocsQuery;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopFieldDocs;
import org.apache.lucene.util.BytesRef;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.TotalHits;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.store.MMapDirectory;

/** Same protocol as lucene-rs/src/bin/bench.rs. */
public class Bench {
  record Q(String kind, String line, Query query) {}

  static List<Q> load(String path) throws Exception {
    List<Q> out = new ArrayList<>();
    for (String l : Files.readAllLines(Paths.get(path))) {
      if (l.isEmpty()) continue;
      String[] kt = l.split("\t");
      String[] terms = kt[1].split(" ");
      Query q;
      if (kt[0].equals("TERM")) {
        q = new TermQuery(new Term("body", terms[0]));
      } else if (kt[0].equals("PHRASE")) {
        PhraseQuery.Builder pb = new PhraseQuery.Builder();
        for (String t : terms) pb.add(new Term("body", t));
        q = pb.build();
      } else {
        BooleanClause.Occur occur =
            kt[0].equals("AND") ? BooleanClause.Occur.MUST : BooleanClause.Occur.SHOULD;
        BooleanQuery.Builder b = new BooleanQuery.Builder();
        for (String t : terms) b.add(new TermQuery(new Term("body", t)), occur);
        q = b.build();
      }
      out.add(new Q(kt[0], l, q));
    }
    return out;
  }

  static double pct(double[] sorted, double p) {
    return sorted[(int) Math.round((sorted.length - 1) * p)];
  }

  // The point-range gate: same five fixed queries as bench/rust/src/bin/rangebench.rs.
  record RQ(String name, Query query, long lo, long hi) {}

  static Query range(long lo, long hi) {
    return LongPoint.newRangeQuery("n", lo, hi);
  }

  static Query termAndRange(String term, long lo, long hi) {
    return new BooleanQuery.Builder()
        .add(new TermQuery(new Term("body", term)), BooleanClause.Occur.FILTER)
        .add(range(lo, hi), BooleanClause.Occur.FILTER)
        .build();
  }

  static RQ[] rangeQueries() {
    return new RQ[] {
      new RQ("ALL_WIDE", range(0, 468_866), 0, 468_866),
      new RQ("ALL_MID", range(100_000, 200_000), 100_000, 200_000),
      new RQ("ALL_NARROW", range(5_000, 5_100), 5_000, 5_100),
      new RQ("TERM_NARROW", termAndRange("the", 0, 100_000), 0, 100_000),
      new RQ("TERM_TINY", termAndRange("wikipedia", 250_000, 250_010), 250_000, 250_010),
    };
  }

  // The sorted-query gate: same six fixed queries as bench/rust/src/bin/sortbench.rs.
  record SQ(String name, Query filter, String field, boolean reverse, Sort sort) {}

  static SQ[] sortQueries() {
    Query matchAll = new MatchAllDocsQuery();
    Query the = new TermQuery(new Term("body", "the"));
    return new SQ[] {
      new SQ("ALL_N_ASC", matchAll, "n", false, new Sort(new SortField("n", SortField.Type.LONG))),
      new SQ("ALL_N_DESC", matchAll, "n", true, new Sort(new SortField("n", SortField.Type.LONG, true))),
      new SQ("ALL_TAG_ASC", matchAll, "tag", false, new Sort(new SortField("tag", SortField.Type.STRING))),
      new SQ("ALL_TAG_DESC", matchAll, "tag", true, new Sort(new SortField("tag", SortField.Type.STRING, true))),
      new SQ("TERM_N_ASC", the, "n", false, new Sort(new SortField("n", SortField.Type.LONG))),
      new SQ("TERM_TAG_DESC", the, "tag", true, new Sort(new SortField("tag", SortField.Type.STRING, true))),
    };
  }

  public static void main(String[] args) throws Exception {
    long tOpen = System.nanoTime();
    DirectoryReader reader = DirectoryReader.open(new MMapDirectory(Paths.get(args[0])));
    IndexSearcher searcher = new IndexSearcher(reader); // no executor: single-threaded
    searcher.setQueryCache(null);
    double openMs = (System.nanoTime() - tOpen) / 1e6;
    if (reader.leaves().size() != 1) throw new IllegalStateException("expected 1 segment");
    if (args[1].equals("rangedump") || args[1].equals("rangebench")) {
      runRange(searcher, args[1], args[2]);
      return;
    }
    if (args[1].equals("fuzzdump") || args[1].equals("fuzzbench")) {
      runFuzz(searcher, args[1], args[2], null);
      return;
    }
    if (args[1].equals("qtypedump") || args[1].equals("qtypebench")) {
      runQType(searcher, args[1], args[2]);
      return;
    }
    if (args[1].equals("reorderbench")) {
      runReorderBench(args[0]);
      return;
    }
    if (args[1].equals("knndump") || args[1].equals("knnbench")) {
      runKnn(searcher, args[1], null);
      return;
    }
    if (args[1].equals("funcdump") || args[1].equals("funcbench")) {
      runFunctions(searcher, args[1], args[2]);
      return;
    }
    if (args[1].equals("mltbench")) {
      runMlt(searcher, args[2]);
      return;
    }
    if (args[1].equals("filterbench")) {
      runFilterBench(args[2]);
      return;
    }

    if (args[1].equals("sortdump") || args[1].equals("sortbench")) {
      runSort(searcher, args[1], args[2]);
      return;
    }
    String mode = args[2];
    List<Q> queries = load(args[1]);
    if (mode.equals("dump")) {
      LeafReader leaf = reader.leaves().get(0).reader();
      try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(args[3])))) {
        for (Q q : queries) {
          TopDocs td = searcher.search(q.query, 10);
          StringBuilder sb = new StringBuilder();
          for (ScoreDoc sd : td.scoreDocs) {
            NumericDocValues ids = leaf.getNumericDocValues("id");
            ids.advanceExact(sd.doc);
            if (sb.length() > 0) sb.append(' ');
            sb.append(ids.longValue()).append(':').append(String.format(Locale.ROOT, "%.9e", sd.score));
          }
          String relation = td.totalHits.relation() == TotalHits.Relation.EQUAL_TO ? "eq" : "gte";
          out.println(q.line + "\t" + td.totalHits.value() + "\t" + relation + "\t" + sb);
        }
      }
      return;
    }
    int warmup = Integer.parseInt(args[3]);
    int iters = Integer.parseInt(args[4]);
    long sink = 0;
    long t = System.nanoTime();
    for (Q q : queries) sink += searcher.search(q.query, 10).totalHits.value();
    double coldPassMs = (System.nanoTime() - t) / 1e6;
    for (int w = 0; w < warmup; w++)
      for (Q q : queries) sink += searcher.search(q.query, 10).totalHits.value();
    double[][] times = new double[queries.size()][iters];
    for (int it = 0; it < iters; it++) {
      for (int i = 0; i < queries.size(); i++) {
        long s = System.nanoTime();
        sink += searcher.search(queries.get(i).query, 10).totalHits.value();
        times[i][it] = (System.nanoTime() - s) / 1e3;
      }
    }
    double[] medians = new double[queries.size()];
    for (int i = 0; i < medians.length; i++) {
      Arrays.sort(times[i]);
      medians[i] = times[i][iters / 2];
    }
    StringBuilder sb = new StringBuilder();
    sb.append(String.format(Locale.ROOT, "{\"engine\":\"lucene\",\"open_ms\":%.2f,\"cold_pass_ms\":%.2f", openMs, coldPassMs));
    for (String kind : new String[] {"TERM", "AND", "OR", "PHRASE"}) {
      List<Double> m = new ArrayList<>();
      for (int i = 0; i < medians.length; i++) if (queries.get(i).kind.equals(kind)) m.add(medians[i]);
      double[] s = m.stream().mapToDouble(Double::doubleValue).sorted().toArray();
      if (s.length == 0) continue;
      double mean = Arrays.stream(s).sum() / s.length;
      sb.append(String.format(Locale.ROOT,
          ",\"%s\":{\"n\":%d,\"mean_us\":%.2f,\"p50_us\":%.2f,\"p90_us\":%.2f,\"p99_us\":%.2f}",
          kind, s.length, mean, pct(s, 0.5), pct(s, 0.9), pct(s, 0.99)));
    }
    sb.append(",\"per_query_us\":[");
    for (int i = 0; i < medians.length; i++) sb.append(i == 0 ? "" : ",").append(String.format(Locale.ROOT, "%.2f", medians[i]));
    sb.append("],\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  // The BPIndexReorderer gate: time computeDocMap over the index's first
  // segment (executor null = single-threaded, matching the rust port), and
  // sanity-check that the mapping is a permutation.
  static void runReorderBench(String idxPath) throws Exception {
    org.apache.lucene.misc.index.BPIndexReorderer bp =
        new org.apache.lucene.misc.index.BPIndexReorderer();
    java.util.Set<String> fields = java.util.Set.of("body");
    int warmup = 2;
    int timed = 5;
    long docs = 0;
    long sink = 0;
    java.nio.file.Path tmp = java.nio.file.Files.createTempDirectory("bpgate");
    try (org.apache.lucene.index.DirectoryReader r =
        org.apache.lucene.index.DirectoryReader.open(new org.apache.lucene.store.MMapDirectory(java.nio.file.Paths.get(idxPath)))) {
      org.apache.lucene.index.CodecReader leaf =
          (org.apache.lucene.index.CodecReader) r.leaves().get(0).reader();
      docs = leaf.maxDoc();
      // permutation sanity on the mapping
      org.apache.lucene.index.Sorter.DocMap map = bp.computeDocMap(leaf, new org.apache.lucene.store.MMapDirectory(tmp), null);
      boolean[] seen = new boolean[map.size()];
      for (int i = 0; i < map.size(); i++) {
        seen[map.newToOld(i)] = true;
      }
      for (boolean b : seen) {
        if (!b) throw new IllegalStateException("doc map is not a permutation");
      }
      for (int w = 0; w < warmup; w++) {
        bp.computeDocMap(leaf, new org.apache.lucene.store.MMapDirectory(tmp), null);
      }
      long s = System.nanoTime();
      for (int t = 0; t < timed; t++) {
        org.apache.lucene.index.Sorter.DocMap m = bp.computeDocMap(leaf, new org.apache.lucene.store.MMapDirectory(tmp), null);
        sink += m.newToOld(0);
      }
      double ms = (System.nanoTime() - s) / 1e6 / timed;
      System.out.printf(
          java.util.Locale.ROOT,
          "{\"engine\":\"lucene\",\"reorder_ms\":%.2f,\"docs\":%d,\"sink\":%d}%n",
          ms, docs, sink);
    } finally {
      // best effort cleanup of the temp partition files
      try (java.util.stream.Stream<java.nio.file.Path> st = java.nio.file.Files.list(tmp)) {
        st.forEach(p -> p.toFile().delete());
      }
      tmp.toFile().delete();
    }
  }

  // The stable term-query-family gate: same derivation as qtypegate.rs. Constant-score
  // types use the exact boolean rewrite so counts and match sets are exact.
  record QT(String name, Query query) {}

  static List<QT> qtypeQueries(String queriesPath) throws Exception {
    List<QT> out = new ArrayList<>();
    for (String line : Files.readAllLines(Paths.get(queriesPath))) {
      String[] kt = line.split("\t");
      if (kt.length < 2) continue;
      List<String> ws = new ArrayList<>();
      for (String w : kt[1].split(" ")) {
        if (!w.isEmpty() && !ws.contains(w)) ws.add(w);
        if (ws.size() == 4) break;
      }
      if (ws.size() < 2) continue;
      String w1 = ws.get(0);
      String w2 = ws.get(1);
      String w3 = ws.size() > 2 ? ws.get(2) : w1;
      byte[] b1 = w1.getBytes(java.nio.charset.StandardCharsets.UTF_8);
      String upper;
      if (b1.length < 2 || b1[1] == (byte) 0xff) {
        upper = new String(new byte[] {b1[0], 'z'}, java.nio.charset.StandardCharsets.UTF_8);
      } else {
        upper = new String(new byte[] {b1[0], (byte) (b1[1] + 1)}, java.nio.charset.StandardCharsets.UTF_8);
      }
      out.add(new QT(
          "RANGE_" + w1,
          new org.apache.lucene.search.TermRangeQuery("body", new org.apache.lucene.util.BytesRef(w1),
              new org.apache.lucene.util.BytesRef(upper), true, false,
              org.apache.lucene.search.MultiTermQuery.CONSTANT_SCORE_BOOLEAN_REWRITE)));
      List<org.apache.lucene.util.BytesRef> set = new ArrayList<>();
      set.add(new org.apache.lucene.util.BytesRef(w1));
      set.add(new org.apache.lucene.util.BytesRef(w2));
      set.add(new org.apache.lucene.util.BytesRef(w1 + "e"));
      out.add(new QT(
          "IN_SET_" + w1 + "_" + w2,
          new org.apache.lucene.search.TermInSetQuery(org.apache.lucene.search.MultiTermQuery.CONSTANT_SCORE_BOOLEAN_REWRITE,
              "body", set)));
      out.add(new QT(
          "SYNONYM_" + w1 + "_" + w2,
          new org.apache.lucene.search.SynonymQuery.Builder("body").addTerm(new Term("body", w1)).addTerm(new Term("body", w2)).build()));
      out.add(new QT(
          "DISMAX_" + w1 + "_" + w2,
          new org.apache.lucene.search.DisjunctionMaxQuery(
              List.of(new TermQuery(new Term("body", w1)), new TermQuery(new Term("body", w2))), 0.3f)));
      org.apache.lucene.search.MultiPhraseQuery.Builder mpb = new org.apache.lucene.search.MultiPhraseQuery.Builder();
      mpb.add(new Term[] {new Term("body", w1), new Term("body", w2)}, 0);
      mpb.add(new Term[] {new Term("body", w3)}, 1);
      out.add(new QT("MPHRASE_" + w1 + "_" + w2 + "_" + w3, mpb.build()));
      mpb.setSlop(1);
      out.add(new QT("MPHRASE_SLOPPY_" + w1 + "_" + w2 + "_" + w3, mpb.build()));
      if (ws.size() >= 4) {
        PhraseQuery.Builder pb = new PhraseQuery.Builder();
        for (int i = 0; i < 4; i++) {
          pb.add(new Term("body", ws.get(i)), i);
        }
        out.add(new QT("NGRAM_" + w1, new org.apache.lucene.search.NGramPhraseQuery(2, pb.build())));
      }
      if (out.size() >= 42) break;
    }
    return out;
  }

  static void runQType(IndexSearcher searcher, String mode, String queriesPath) throws Exception {
    // the exact boolean rewrites of these term-range queries exceed the default
    // clause cap (our engine has no cap) — raise it so both engines walk the
    // same full expansion
    org.apache.lucene.search.IndexSearcher.setMaxClauseCount(1 << 20);
    List<QT> queries = qtypeQueries(queriesPath);
    if (mode.equals("qtypedump")) {
      // totals from a full walk: exact distinct docs on both engines
      for (QT q : queries) {
        TopDocs td = searcher.search(q.query, 3_000_000);
        long total = td.totalHits.value();
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(10, td.scoreDocs.length); i++) {
          ScoreDoc sd = td.scoreDocs[i];
          if (i > 0) sb.append(' ');
          sb.append(sd.doc).append(':').append(String.format(java.util.Locale.ROOT, "%.4f", sd.score));
        }
        System.out.println(q.name + "\t" + total + "\t" + sb);
      }
      return;
    }
    int warmup = 3;
    int timed = 20;
    long sink = 0;
    for (QT q : queries) sink += searcher.count(q.query);
    for (int w = 0; w < warmup; w++) {
      for (QT q : queries) sink += searcher.count(q.query);
    }
    StringBuilder json = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    boolean first = true;
    for (QT q : queries) {
      long total = 0;
      for (int t = 0; t < timed; t++) {
        long s = System.nanoTime();
        long n = searcher.count(q.query);
        total += System.nanoTime() - s;
        sink += n;
      }
      if (!first) json.append(',');
      first = false;
      json.append('"').append(q.name).append("\":")
          .append(String.format(java.util.Locale.ROOT, "%.2f", total / 1e3 / timed));
    }
    json.append("},\"sink\":").append(sink).append('}');
    System.out.println(json);
  }

  // The multi-term-query gate: same deterministic derivation as fuzzbench.rs.
  record FQ(String name, Query query) {}

  static List<FQ> fuzzQueries(String queriesPath) throws Exception {
    List<FQ> out = new ArrayList<>();
    for (String line : Files.readAllLines(Paths.get(queriesPath))) {
      String[] kt = line.split("\t");
      if (kt.length < 2) continue;
      for (String term : kt[1].split(" ")) {
        if (term.length() < 2) continue;
        out.add(new FQ("PREFIX_" + term,
            new PrefixQuery(new Term("body", term.substring(0, 2)))));
        out.add(new FQ("WILD_" + term,
            new WildcardQuery(new Term("body", term.substring(0, 1) + "*"))));
        // The gate compares EXACT match sets: BLENDED rewrites are ranking-friendly and
        // drop low-df terms (measured: FUZZY_works lost 787 docs vs its own term union),
        // so use the boolean rewrite — exact expansion, no term cap.
        out.add(new FQ("FUZZY_" + term,
            new FuzzyQuery(new Term("body", term), 1, FuzzyQuery.defaultPrefixLength,
                FuzzyQuery.defaultMaxExpansions, true,
                org.apache.lucene.search.MultiTermQuery.CONSTANT_SCORE_BOOLEAN_REWRITE)));
      }
      if (out.size() >= 60) break;
    }
    return out;
  }

  static void runFuzz(IndexSearcher searcher, String mode, String queriesPath, String outPath)
      throws Exception {
    List<FQ> queries = fuzzQueries(queriesPath);
    if (mode.equals("fuzzdump")) {
      java.io.Writer sink =
          outPath != null ? Files.newBufferedWriter(Paths.get(outPath)) : new java.io.OutputStreamWriter(System.out);
      PrintWriter out = new PrintWriter(sink);
      try {
        if (System.getenv("FUZZY_TERMS") != null) {
          String want = System.getenv("FUZZY_TERMS");
          for (var leaf : searcher.getIndexReader().leaves()) {
            org.apache.lucene.index.Terms termsIdx = leaf.reader().terms("body");
            if (termsIdx == null) continue;
            for (FQ q : queries) {
              if (!q.name.equals(want)) continue;
              if (!(q.query instanceof org.apache.lucene.search.FuzzyQuery fq)) continue;
              org.apache.lucene.util.automaton.LevenshteinAutomata lev =
                  new org.apache.lucene.util.automaton.LevenshteinAutomata(
                      fq.getTerm().text(), fq.getTranspositions());
              org.apache.lucene.util.automaton.Automaton aut = lev.toAutomaton(fq.getMaxEdits());
              org.apache.lucene.util.automaton.CompiledAutomaton ca =
                  new org.apache.lucene.util.automaton.CompiledAutomaton(aut, false, false, true);
              org.apache.lucene.index.TermsEnum te = termsIdx.intersect(ca, null);
              while (te.next() != null) {
                System.out.println("DBG term " + te.term().utf8ToString());
              }
            }
          }
        }
        for (FQ q : queries) {
          // exact match-set comparison: Lucene's fuzzy count() is approximate
          TopDocs td = searcher.search(q.query, 3_000_000);
          List<Integer> ids = new ArrayList<>();
          for (ScoreDoc sd : td.scoreDocs) ids.add(sd.doc);
          java.util.Collections.sort(ids);
          StringBuilder sb = new StringBuilder();
          for (int i = 0; i < ids.size(); i++) {
            if (i > 0) sb.append(' ');
            sb.append(ids.get(i));
          }
          out.println(q.name + "\t" + sb);
        }
      } finally {
        out.flush(); // flush ALWAYS: the stdout path buffers, and exit would drop the tail
        if (outPath != null) out.close();
      }
      return;
    }
    int warmup = 3;
    int timed = 20;
    for (FQ q : queries) sink += searcher.count(q.query);
    for (int w = 0; w < warmup; w++)
      for (FQ q : queries) sink += searcher.count(q.query);
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    for (FQ q : queries) {
      double total = 0;
      for (int it = 0; it < timed; it++) {
        long s = System.nanoTime();
        sink += searcher.count(q.query);
        total += (System.nanoTime() - s) / 1e3;
      }
      sb.append(String.format(Locale.ROOT, "\"%s\":%.2f,", q.name, total / timed));
    }
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  // The knn gate: 100 deterministic query vectors (see Indexer.docVector), k=10.
  static final int KNN_DIM = 32;
  static final int KNN_K = 10;
  static final int KNN_QUERIES = 100;

  static float[] knnQueryVector(int i, int nDocs) {
    long doc = (long) i * 9973L % nDocs;
    float[] v = new float[KNN_DIM];
    for (int j = 0; j < KNN_DIM; j++) {
      int hash = 0x811C9DC5;
      for (byte b : ("v:" + doc + ":" + j).getBytes(java.nio.charset.StandardCharsets.UTF_8)) {
        hash ^= (b & 0xff);
        hash *= 16777619;
      }
      v[j] = ((hash & 0xFFFFF) / (float) (1 << 20)) - 0.5f;
    }
    return v;
  }

  static void runKnn(IndexSearcher searcher, String mode, String outPath) throws Exception {
    var leaves = searcher.getIndexReader().leaves();
    if (leaves.size() != 1) throw new IllegalStateException("expected 1 segment");
    FloatVectorValues values = leaves.get(0).reader().getFloatVectorValues("vec");
    int n = (int) values.size();
    if (mode.equals("knndump")) {
      try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(outPath)))) {
        for (int i = 0; i < KNN_QUERIES; i++) {
          float[] q = knnQueryVector(i, n);
          // approximate (HNSW)
          TopDocs td = searcher.search(new KnnFloatVectorQuery("vec", q, KNN_K), KNN_K);
          List<Integer> approx = new ArrayList<>();
          for (ScoreDoc sd : td.scoreDocs) approx.add(sd.doc);
          // exact brute force over every stored vector
          record SV(int doc, float score) {}
          List<SV> exact = new ArrayList<>();
          for (int d = 0; d < n; d++) {
            float score = VectorSimilarityFunction.EUCLIDEAN.compare(q, values.vectorValue(d));
            exact.add(new SV(d, score));
          }
          exact.sort((a, b) -> Float.compare(b.score(), a.score()));
          StringBuilder sb = new StringBuilder();
          for (int d : approx) sb.append(d).append(' ');
          sb.append('\t');
          for (int d = 0; d < KNN_K; d++) sb.append(exact.get(d).doc()).append(' ');
          out.println("Q" + i + "\t" + sb);
        }
      }
      return;
    }
    int warmup = 3;
    int timed = 20;
    KnnFloatVectorQuery[] queries = new KnnFloatVectorQuery[KNN_QUERIES];
    for (int i = 0; i < KNN_QUERIES; i++) {
      queries[i] = new KnnFloatVectorQuery("vec", knnQueryVector(i, n), KNN_K);
    }
    for (KnnFloatVectorQuery q : queries) sink += searcher.search(q, KNN_K).scoreDocs.length;
    for (int w = 0; w < warmup; w++)
      for (KnnFloatVectorQuery q : queries) sink += searcher.search(q, KNN_K).scoreDocs.length;
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    for (int i = 0; i < KNN_QUERIES; i++) {
      double total = 0;
      for (int it = 0; it < timed; it++) {
        long s0 = System.nanoTime();
        sink += searcher.search(queries[i], KNN_K).scoreDocs.length;
        total += (System.nanoTime() - s0) / 1e3;
      }
      sb.append(String.format(Locale.ROOT, "\"Q%d\":%.2f,", i, total / timed));
    }
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  static void runRange(IndexSearcher searcher, String mode, String outPath) throws Exception {
    RQ[] queries = rangeQueries();
    if (mode.equals("rangedump")) {
      try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(outPath)))) {
        for (RQ q : queries) {
          // dump: total hits + top-10 doc ids in doc order (constant-score queries)
          TopDocs td = searcher.search(q.query, 10);
          StringBuilder sb = new StringBuilder();
          for (ScoreDoc sd : td.scoreDocs) {
            if (sb.length() > 0) sb.append(' ');
            sb.append(sd.doc);
          }
          String relation = td.totalHits.relation() == TotalHits.Relation.EQUAL_TO ? "eq" : "gte";
          out.println(q.name + "\t" + q.lo + "\t" + q.hi + "\t" + relation + "\t" + td.totalHits.value() + "\t" + sb);
        }
      }
      return;
    }
    int warmup = 5;
    int timed = 30;
    for (RQ q : queries) sink += searcher.count(q.query);
    for (int w = 0; w < warmup; w++)
      for (RQ q : queries) sink += searcher.count(q.query);
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    for (RQ q : queries) {
      double total = 0;
      for (int it = 0; it < timed; it++) {
        long s = System.nanoTime();
        sink += searcher.count(q.query);
        total += (System.nanoTime() - s) / 1e3;
      }
      sb.append(String.format(Locale.ROOT, "\"%s\":%.2f,", q.name, total / timed));
    }
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  static void runSort(IndexSearcher searcher, String mode, String outPath) throws Exception {
    SQ[] queries = sortQueries();
    if (mode.equals("sortdump")) {
      try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(outPath)))) {
        for (SQ q : queries) {
          TopFieldDocs td = searcher.search(q.filter, 10, q.sort);
          StringBuilder sb = new StringBuilder();
          for (ScoreDoc sd : td.scoreDocs) {
            if (sb.length() > 0) sb.append(' ');
            sb.append(sd.doc);
            if (sd instanceof FieldDoc fd && fd.fields != null && fd.fields.length > 0) {
              Object v = fd.fields[0];
              sb.append(':').append(v instanceof BytesRef br ? br.utf8ToString() : v);
            }
          }
          out.println(q.name + "\t" + sb);
        }
      }
      return;
    }
    int warmup = 5;
    int timed = 30;
    for (SQ q : queries) sink += searcher.search(q.filter, 10, q.sort).totalHits.value();
    for (int w = 0; w < warmup; w++)
      for (SQ q : queries) sink += searcher.search(q.filter, 10, q.sort).totalHits.value();
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    for (SQ q : queries) {
      double total = 0;
      for (int it = 0; it < timed; it++) {
        long s = System.nanoTime();
        sink += searcher.search(q.filter, 10, q.sort).totalHits.value();
        total += (System.nanoTime() - s) / 1e3;
      }
      sb.append(String.format(Locale.ROOT, "\"%s\":%.2f,", q.name, total / timed));
    }
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  // The function-score/range gate: match-all scored by the "n" doc values
  // (REPLACE), plus a function-range over the same values.
  record FSQ(String name, Query query) {}

  static void runFunctions(IndexSearcher searcher, String mode, String outPath) throws Exception {
    DoubleValuesSource dvs = DoubleValuesSource.fromLongField("n");
    Query scoreQuery = new FunctionScoreQuery(new MatchAllDocsQuery(), dvs);
    Query rangeQuery = new FunctionRangeQuery(new LongFieldSource("n"), 100_000L, 200_000L, true, true);
    FSQ[] queries = {
      new FSQ("FUNC_SCORE_ALL", scoreQuery),
      new FSQ("FUNC_RANGE_MID", rangeQuery),
    };
    if (mode.equals("funcdump")) {
      try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(Paths.get(outPath)))) {
        for (FSQ q : queries) {
          TopDocs td = searcher.search(q.query, 10);
          StringBuilder sb = new StringBuilder();
          for (ScoreDoc sd : td.scoreDocs) {
            if (sb.length() > 0) sb.append(' ');
            sb.append(sd.doc);
          }
          out.println(q.name + "\t" + td.totalHits.value() + "\t" + sb);
        }
      }
      return;
    }
    int warmup = 5;
    int timed = 30;
    for (FSQ q : queries) sink += searcher.search(q.query, 10).totalHits.value();
    for (int w = 0; w < warmup; w++)
      for (FSQ q : queries) sink += searcher.search(q.query, 10).totalHits.value();
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    for (FSQ q : queries) {
      double total = 0;
      for (int it = 0; it < timed; it++) {
        long s = System.nanoTime();
        sink += searcher.search(q.query, 10).totalHits.value();
        total += (System.nanoTime() - s) / 1e3;
      }
      sb.append(String.format(Locale.ROOT, "\"%s\":%.2f,", q.name, total / timed));
    }
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  // The more-like-this gate: a fixed like-text over the body field, rewritten
  // once, then searched at 10 hits.
  static void runMlt(IndexSearcher searcher, String outPath) throws Exception {
    MoreLikeThisQuery mlt =
        new MoreLikeThisQuery(
            "rust search engine language compiler",
            new String[] {"body"},
            new org.apache.lucene.analysis.standard.StandardAnalyzer(),
            "body");
    mlt.setMinTermFrequency(1);
    mlt.setMinDocFreq(1);
    mlt.setMaxQueryTerms(5);
    Query q = mlt.rewrite(searcher);
    int warmup = 5;
    int timed = 30;
    sink += searcher.search(q, 10).totalHits.value();
    for (int w = 0; w < warmup; w++) sink += searcher.search(q, 10).totalHits.value();
    StringBuilder sb = new StringBuilder("{\"engine\":\"lucene\",\"per_query_us\":{");
    double total = 0;
    for (int it = 0; it < timed; it++) {
      long s = System.nanoTime();
      sink += searcher.search(q, 10).totalHits.value();
      total += (System.nanoTime() - s) / 1e3;
    }
    sb.append(String.format(Locale.ROOT, "\"MLT\":%.2f,", total / timed));
    sb.setLength(sb.length() - 1);
    sb.append("},\"sink\":").append(sink).append('}');
    System.out.println(sb);
  }

  // The analysis-throughput gate: HTMLStrip + StandardTokenizer + LowerCase +
  // EnglishPossessive over the first 1000 lines of a corpus text file.
  static void runFilterBench(String corpusPath) throws Exception {
    StringBuilder sb = new StringBuilder();
    try (BufferedReader r = Files.newBufferedReader(Paths.get(corpusPath))) {
      String line;
      int n = 0;
      while (n < 1000 && (line = r.readLine()) != null) {
        sb.append(line).append('\n');
        n++;
      }
    }
    String text = sb.toString();
    var strip =
        org.apache.lucene.analysis.CharFilterFactory.forName(
            org.apache.lucene.analysis.charfilter.HTMLStripCharFilterFactory.NAME,
            new HashMap<>());
    var tok =
        org.apache.lucene.analysis.TokenizerFactory.forName(
            org.apache.lucene.analysis.standard.StandardTokenizerFactory.NAME,
            new HashMap<>());
    var lower =
        org.apache.lucene.analysis.TokenFilterFactory.forName(
            org.apache.lucene.analysis.core.LowerCaseFilterFactory.NAME, new HashMap<>());
    var poss =
        org.apache.lucene.analysis.TokenFilterFactory.forName(
            org.apache.lucene.analysis.en.EnglishPossessiveFilterFactory.NAME,
            new HashMap<>());
    var use =
        new org.apache.lucene.analysis.Analyzer() {
          @Override
          protected TokenStreamComponents createComponents(String fieldName) {
            org.apache.lucene.analysis.Tokenizer tk = tok.create();
            org.apache.lucene.analysis.TokenStream ts = lower.create(tk);
            ts = poss.create(ts);
            return new TokenStreamComponents(tk, ts);
          }

          @Override
          protected java.io.Reader initReader(String fieldName, java.io.Reader reader) {
            return strip.create(reader);
          }
        };
    int warmup = 3;
    int timed = 10;
    if (System.getenv("FILTERDUMP") != null) {
      long[] counts = new long[2];
      try (var ts = use.tokenStream("body", text)) {
        var term = ts.addAttribute(org.apache.lucene.analysis.tokenattributes.CharTermAttribute.class);
        ts.reset();
        while (ts.incrementToken()) {
          counts[0]++;
          counts[1] += term.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8).length;
        }
        ts.end();
      }
      System.out.println("tokens\t" + counts[0] + "\tterms\t" + counts[1]);
      return;
    }
    long chars = (long) text.length() * timed;
    for (int w = 0; w < warmup; w++) {
      try (var ts = use.tokenStream("body", text)) {
        ts.reset();
        while (ts.incrementToken()) {}
        ts.end();
      }
    }
    long s = System.nanoTime();
    for (int it = 0; it < timed; it++) {
      try (var ts = use.tokenStream("body", text)) {
        ts.reset();
        while (ts.incrementToken()) {}
        ts.end();
      }
    }
    double ms = (System.nanoTime() - s) / 1e6;
    System.out.printf(
        Locale.ROOT,
        "{\"engine\":\"lucene\",\"filter_ms\":%.2f,\"chars\":%d,\"mchars_per_s\":%.2f}%n",
        ms,
        chars,
        chars / ms / 1000.0);
  }

  static long sink = 0;
}
