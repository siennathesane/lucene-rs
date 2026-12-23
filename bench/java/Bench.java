import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.NumericDocValues;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.PhraseQuery;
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

  static long sink = 0;
}
