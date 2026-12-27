import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.TreeMap;

import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.core.WhitespaceTokenizer;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.TokenFilter;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.analysis.tokenattributes.PayloadAttribute;
import org.apache.lucene.analysis.payloads.IdentityEncoder;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.PostingsEnum;
import org.apache.lucene.index.Terms;
import org.apache.lucene.index.TermsEnum;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;

/** Payload gate (#25): index a "token|payload" delimited corpus with real Apache Lucene
 *  10.6.1 (DelimitedPayloadTokenFilter, identity encoder), then dump every term's
 *  per-doc per-position payload bytes for comparison with the lucene-rs payloadgate
 *  binary on the same corpus — each engine reading BOTH indexes.
 *
 * Usage: PayloadGate <index-dir> <corpus.txt> <out.txt> [write]
 *   with "write" the index is created when missing. Dump lines:
 *   "term<TAB>doc:pos:hex,doc:pos:hex,..." (terms ascending).
 */
public class PayloadGate {
  static final class PayloadAnalyzer extends Analyzer {
    @Override
    public TokenStreamComponents createComponents(String fieldName) {
      Tokenizer source = new WhitespaceTokenizer();
      TokenFilter f = new org.apache.lucene.analysis.payloads.DelimitedPayloadTokenFilter(
          source, '|', new IdentityEncoder());
      return new TokenStreamComponents(source, f);
    }
  }

  public static void main(String[] args) throws Exception {
    Path idx = Paths.get(args[0]);
    List<String> corpus = Files.readAllLines(Paths.get(args[1]));
    Path out = Paths.get(args[2]);
    boolean write = args.length > 3 && args[3].equals("write");

    if (write && !Files.exists(idx)) {
      try (Directory dir = FSDirectory.open(idx);
          IndexWriter w = new IndexWriter(dir, new IndexWriterConfig(new PayloadAnalyzer()))) {
        for (String line : corpus) {
          if (line.isBlank()) {
            continue;
          }
          Document d = new Document();
          d.add(new TextField("body", line, Field.Store.NO));
          w.addDocument(d);
        }
        w.commit();
      }
    }

    TreeMap<String, StringBuilder> rows = new TreeMap<>();
    try (Directory dir = FSDirectory.open(idx);
        IndexReader reader = DirectoryReader.open(dir)) {
      int base = 0;
      for (var leafCtx : reader.leaves()) {
        LeafReader leaf = leafCtx.reader();
        Terms terms = leaf.terms("body");
        if (terms == null) {
          continue;
        }
        TermsEnum te = terms.iterator();
        while (te.next() != null) {
          String term = te.term().utf8ToString();
          PostingsEnum pe = te.postings(null, PostingsEnum.PAYLOADS);
          StringBuilder sb = rows.computeIfAbsent(term, k -> new StringBuilder());
          while (pe.nextDoc() != PostingsEnum.NO_MORE_DOCS) {
            int freq = pe.freq();
            for (int i = 0; i < freq; i++) {
              int pos = pe.nextPosition();
              BytesRef payload = pe.getPayload();
              if (sb.length() > 0) {
                sb.append(',');
              }
              sb.append(base + pe.docID()).append(':').append(pos).append(':');
              if (payload != null) {
                for (int b = payload.offset; b < payload.offset + payload.length; b++) {
                  sb.append(String.format("%02x", payload.bytes[b]));
                }
              }
            }
          }
        }
        base += leaf.maxDoc();
      }
    }
    StringBuilder all = new StringBuilder();
    for (var e : rows.entrySet()) {
      all.append(e.getKey()).append('\t').append(e.getValue()).append('\n');
    }
    Files.writeString(out, all.toString(), StandardCharsets.UTF_8);
    System.out.println("PayloadGate OK " + rows.size() + " terms");
  }
}
