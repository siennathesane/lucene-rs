import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeMap;
import java.util.zip.CRC32;

/** Java reference codec — writers (M7): writes a complete one-segment lucene-rs index
 * (segments_1 v2, _0.si v5, _0.doc, _0.pos v3 empty, _0.tim, _0.nrm, _0.fdt/_0.fdx v2 LZ4,
 * _0.dvm, _0.pts) for a docs-only, norms-omitted body field over the given corpus lines,
 * byte-identical to what `bench/rust/src/bin/index.rs --docs-only --omit-norms
 * --stored-body` writes. The gate: `cmp` every file pair, then Rust opens and searches
 * the Java-written index. */
public class FormatWriter {
  static final int CODEC_MAGIC = 0x3FD76C17;
  static final int FOOTER_MAGIC = ~CODEC_MAGIC;

  static final int BLOCK_SIZE = 256; // this project's postings block size (Lucene: 128)
  static final int TERMS_PER_BLOCK = 32;
  static final int LEVEL1_NUM_DOCS = 32 * BLOCK_SIZE;
  static final int DOCS_PER_CHUNK = 128;
  static final int CHUNK_SIZE = 1 << 14;

  // ---- growable byte buffer with random access (the flag patch needs it) ----
  static final class Buf {
    byte[] b = new byte[1024];
    int n = 0;

    void ensure(int extra) {
      if (n + extra > b.length) {
        int cap = b.length;
        while (cap < n + extra) cap *= 2;
        b = Arrays.copyOf(b, cap);
      }
    }

    void write(int v) {
      ensure(1);
      b[n++] = (byte) v;
    }

    void write(byte[] src, int off, int len) {
      ensure(len);
      System.arraycopy(src, off, b, n, len);
      n += len;
    }

    void write(byte[] src) {
      write(src, 0, src.length);
    }

    void set(int at, int v) {
      b[at] = (byte) v;
    }

    byte[] toArray() {
      return Arrays.copyOf(b, n);
    }

    int size() {
      return n;
    }

    void reset() {
      n = 0;
    }
  }

  static final class Out {
    final Buf buf = new Buf();

    int size() {
      return buf.size();
    }

    void set(int at, int v) {
      buf.set(at, v);
    }

    void writeByte(int v) {
      buf.write(v);
    }

    /** Little-endian u32. */
    void writeInt(int v) {
      for (int i = 0; i < 4; i++) buf.write((v >>> (8 * i)) & 0xFF);
    }

    /** Little-endian u64. */
    void writeLong(long v) {
      for (int i = 0; i < 8; i++) buf.write((int) ((v >>> (8 * i)) & 0xFF));
    }

    /** Little-endian-group varint. */
    void writeVint(long v) {
      while ((v & ~0x7FL) != 0) {
        buf.write((int) ((v & 0x7F) | 0x80));
        v >>>= 7;
      }
      buf.write((int) v);
    }

    void writeVlong(long v) {
      writeVint(v);
    }

    void writeString(String s) {
      byte[] b = s.getBytes(StandardCharsets.UTF_8);
      writeVint(b.length);
      buf.write(b, 0, b.length);
    }

    void write(byte[] src) {
      buf.write(src, 0, src.length);
    }

    void write(byte[] src, int off, int len) {
      buf.write(src, off, len);
    }

    void write(int v) {
      buf.write(v);
    }

    void writeShort(int v) {
      buf.write(v & 0xFF);
      buf.write((v >>> 8) & 0xFF);
    }

    void writeVint15(long v) {
      writeVlong15(v);
    }

    void writeVlong15(long v) {
      if ((v & ~0x7FFFL) == 0) {
        writeShort((int) v);
      } else {
        writeShort((int) (0x8000 | (v & 0x7FFF)));
        writeVint(v >> 15);
      }
    }

    byte[] toArray() {
      return buf.toArray();
    }
  }

  static void writeMagic(Out out, int magic) {
    out.writeByte(magic >>> 24);
    out.writeByte(magic >>> 16);
    out.writeByte(magic >>> 8);
    out.writeByte(magic);
  }

  static void writeHeader(Out out, String codec, int version) {
    writeMagic(out, CODEC_MAGIC);
    out.writeString(codec);
    out.writeInt(version);
  }

  static void writeFooter(Out out) {
    // the CRC covers everything written so far INCLUDING the footer magic + algo id
    writeMagic(out, FOOTER_MAGIC);
    out.writeInt(0);
    CRC32 crc = new CRC32();
    crc.update(out.toArray());
    out.writeLong(crc.getValue());
  }

  // ---- LZ4 block compression, ported byte-exactly from src/codec/lz4.rs ----
  static final int LZ4_HASH_LOG = 16;
  static final int LZ4_HASH_SIZE = 1 << LZ4_HASH_LOG;
  static final int LZ4_MAX_OFFSET = 1 << 16;
  static final int LZ4_MIN_MATCH = 4;
  static final int LZ4_MFLIMIT = 12;

  static int lz4Hash(int seq) {
    return (seq * 0x9E3779B1 >>> (32 - LZ4_HASH_LOG)) & (LZ4_HASH_SIZE - 1);
  }

  static int readU32(byte[] b, int at) {
    return (b[at] & 0xFF)
        | ((b[at + 1] & 0xFF) << 8)
        | ((b[at + 2] & 0xFF) << 16)
        | ((b[at + 3] & 0xFF) << 24);
  }

  static byte[] lz4Compress(byte[] input) {
    Buf out = new Buf();
    if (input.length < LZ4_MFLIMIT + 1) {
      writeLiteralRun(out, input, 0, input.length);
      return out.toArray();
    }
    int[] table = new int[LZ4_HASH_SIZE];
    Arrays.fill(table, -1);
    int n = input.length;
    int matchStop = n - LZ4_MFLIMIT;
    int anchor = 0;
    int pos = 0;
    while (pos <= matchStop) {
      int seq = readU32(input, pos);
      int h = lz4Hash(seq);
      int cand = table[h];
      table[h] = pos;
      if (cand >= 0 && cand < pos && pos - cand <= LZ4_MAX_OFFSET && readU32(input, cand) == seq) {
        int matchLen = LZ4_MIN_MATCH;
        while (pos + matchLen < n && input[cand + matchLen] == input[pos + matchLen]) {
          matchLen++;
        }
        writeSequence(out, input, anchor, pos - anchor, pos - cand, matchLen - LZ4_MIN_MATCH);
        pos += matchLen;
        anchor = pos;
      } else {
        pos++;
      }
    }
    writeLiteralRun(out, input, anchor, n - anchor);
    return out.toArray();
  }

  static void writeLiteralRun(Buf out, byte[] input, int off, int len) {
    if (len < 15) {
      out.write(len << 4);
    } else {
      out.write(0xF0);
      pushLen(out, len - 15);
    }
    out.write(input, off, len);
  }

  static void writeSequence(Buf out, byte[] input, int anchor, int litLen, int offset, int matchCode) {
    int token = 0;
    if (litLen < 15) {
      token |= litLen << 4;
    } else {
      token |= 0xF0;
    }
    if (matchCode < 15) {
      token |= matchCode;
    } else {
      token |= 0x0F;
    }
    out.write(token);
    if (litLen >= 15) pushLen(out, litLen - 15);
    out.write(input, anchor, litLen);
    out.write(offset & 0xFF);
    out.write((offset >>> 8) & 0xFF);
    if (matchCode >= 15) pushLen(out, matchCode - 15);
  }

  static void pushLen(Buf out, int len) {
    while (len >= 255) {
      out.write(255);
      len -= 255;
    }
    out.write(len);
  }

  // ---- packed-bit encode, ported byte-exactly from forutil.rs ----
  static int bitsRequired(int v) {
    return Math.max(32 - Integer.numberOfLeadingZeros(v), 1);
  }

  static int mask(int p, int b) {
    int low = b >= 32 ? -1 : (1 << b) - 1;
    return switch (p) {
      case 8 -> expandMask8(low);
      case 16 -> expandMask16(low);
      default -> low;
    };
  }

  static int expandMask16(int m) {
    return m | (m << 16);
  }

  static int expandMask8(int m) {
    return expandMask16(m | (m << 8));
  }

  static void collapse8(int[] a) {
    for (int i = 0; i < 64; i++) {
      a[i] = (a[i] << 24) | (a[64 + i] << 16) | (a[128 + i] << 8) | a[192 + i];
    }
  }

  static void collapse16(int[] a) {
    for (int i = 0; i < 128; i++) {
      a[i] = (a[i] << 16) | a[128 + i];
    }
  }

  static void encodePacked(int[] ints, int bpv, Out out) {
    int p;
    if (bpv <= 8) {
      collapse8(ints);
      p = 8;
    } else if (bpv <= 16) {
      collapse16(ints);
      p = 16;
    } else {
      p = 32;
    }
    int numInts = BLOCK_SIZE * p / 32;
    int nips = bpv * 8;
    int[] tmp = new int[BLOCK_SIZE];
    int idx = 0;
    int shift = p - bpv;
    for (int t = 0; t < nips; t++) {
      tmp[t] = ints[idx] << shift;
      idx++;
    }
    shift -= bpv;
    while (shift >= 0) {
      for (int t = 0; t < nips; t++) {
        tmp[t] |= ints[idx] << shift;
        idx++;
      }
      shift -= bpv;
    }
    int remBitsPerInt = shift + bpv;
    int maskRem = mask(p, remBitsPerInt);
    int tmpIdx = 0;
    int rbpv = bpv;
    while (idx < numInts) {
      if (rbpv >= remBitsPerInt) {
        rbpv -= remBitsPerInt;
        tmp[tmpIdx] |= (ints[idx] >>> rbpv) & maskRem;
        tmpIdx++;
        if (rbpv == 0) {
          idx++;
          rbpv = bpv;
        }
      } else {
        int mask1 = mask(p, rbpv);
        int mask2 = mask(p, remBitsPerInt - rbpv);
        tmp[tmpIdx] |= (ints[idx] & mask1) << (remBitsPerInt - rbpv);
        idx++;
        rbpv += bpv - remBitsPerInt;
        tmp[tmpIdx] |= (ints[idx] >>> rbpv) & mask2;
        tmpIdx++;
      }
    }
    for (int t = 0; t < nips; t++) {
      out.writeInt(tmp[t]);
    }
  }

  /** Groups of 4 flag-tagged LE-u32 prefixes + trailing plain vints (forutil's writer). */
  static void writeGroupVints(Out out, int[] values, int n) {
    int off = 0;
    while (n - off >= 4) {
      int flagPos = out.buf.n;
      out.writeByte(0);
      int flag = 0;
      int[] shifts = {6, 4, 2, 0};
      for (int shift : shifts) {
        int v = values[off];
        off++;
        int bits = 32 - Integer.numberOfLeadingZeros(v | 1);
        int nb = (bits + 7) / 8;
        for (int i = 0; i < nb; i++) {
          out.write((v >>> (8 * i)) & 0xFF);
        }
        flag |= (nb - 1) << shift;
      }
      out.buf.set(flagPos, flag);
    }
    while (off < n) {
      out.writeVint(values[off]);
      off++;
    }
  }

  // ---- docs-only postings writer (.doc) ----
  static final class PostingsWriter {
    final Out docOut = new Out();

    PostingsWriter() {
      writeHeader(docOut, "LuceneRsPostingsDoc", 1);
    }

    final Out level0 = new Out();
    final Out level1 = new Out();
    final Out scratch = new Out();
    final int[] docDeltaBuffer = new int[BLOCK_SIZE];
    int docBufferUpto = 0;
    int docId = -1;
    int lastDocId = -1;
    int level0LastDocId = -1;
    int level1LastDocId = -1;
    int docCount = 0;
    long docStartFp = 0;

    void startTerm() {
      docStartFp = docOut.buf.n;
      lastDocId = -1;
      level0LastDocId = -1;
      level1LastDocId = -1;
      docBufferUpto = 0;
      docId = -1;
      docCount = 0;
    }

    void startDoc(int id) {
      if (docBufferUpto == BLOCK_SIZE) {
        flushDocBlock(false);
        docBufferUpto = 0;
      }
      int delta = id - lastDocId;
      if (id < 0 || delta <= 0) throw new IllegalStateException("docs out of order");
      docDeltaBuffer[docBufferUpto] = delta;
      docId = id;
    }

    void finishDoc() {
      docBufferUpto++;
      docCount++;
      lastDocId = docId;
    }

    void flushDocBlock(boolean finishTerm) {
      if (docBufferUpto < BLOCK_SIZE) {
        if (!finishTerm) throw new IllegalStateException("tail without finish");
        writeGroupVints(level0, docDeltaBuffer, docBufferUpto);
      } else {
        int or = 0;
        for (int i = 0; i < BLOCK_SIZE; i++) or |= docDeltaBuffer[i];
        int bpv = bitsRequired(or);
        int docRange = docId - level0LastDocId;
        int numBitsetLongs = (docRange + 63) / 64;
        int numBitsNextBpv = Math.min(32, bpv + 1) * BLOCK_SIZE;
        if (docRange == BLOCK_SIZE) {
          level0.writeByte(0);
        } else if (numBitsNextBpv <= docRange) {
          level0.writeByte(bpv);
          encodePacked(docDeltaBuffer, bpv, level0);
        } else {
          long[] bitset = new long[numBitsetLongs];
          long s = -1;
          for (int i = 0; i < BLOCK_SIZE; i++) {
            s += docDeltaBuffer[i];
            bitset[(int) (s >> 6)] |= 1L << (s & 63);
          }
          level0.writeByte(-numBitsetLongs);
          for (long w : bitset) level0.writeLong(w);
        }
        // level-0 skip record (docs-only: payload = the doc block itself)
        scratch.writeVint15(docId - level0LastDocId);
        scratch.writeVlong15(level0.buf.n);
        int numSkipBytes = scratch.buf.n;
        level1.writeVlong((long) numSkipBytes);
        level1.write(scratch.toArray());
        scratch.buf.reset();
      }
      level1.write(level0.toArray());
      level0.buf.reset();
      level0LastDocId = docId;
      if ((docCount & (LEVEL1_NUM_DOCS - 1)) == 0) {
        writeLevel1SkipData();
        level1LastDocId = docId;
      } else if (finishTerm) {
        docOut.write(level1.toArray());
        level1.buf.reset();
      }
    }

    void writeLevel1SkipData() {
      // docs-only: no impacts, no pos skip — just the length and the payload
      docOut.writeVlong(level1.buf.n);
      docOut.write(level1.toArray());
      level1.buf.reset();
    }

    /** The singleton doc id, or −1 for multi-doc terms. */
    int finishTerm() {
      int singleton = -1;
      if (docCount == 1) {
        singleton = docDeltaBuffer[0] - 1;
      } else {
        flushDocBlock(true);
      }
      docBufferUpto = 0;
      lastDocId = -1;
      docCount = 0;
      return singleton;
    }
  }

  // ---- .tim writer (docs-only terms: shared/suffix/docFreq/singleton|fp) ----
  static final class TermsWriter {
    final Out tim = new Out();

    TermsWriter() {
      writeHeader(tim, "LuceneRsTerms", 2); // v2: block-index entries carry a docFreq sum
    }

    final List<byte[]> block = new ArrayList<>();
    final List<Integer> blockDocFreq = new ArrayList<>();
    final List<Integer> blockSingleton = new ArrayList<>();
    final List<Long> blockDocFp = new ArrayList<>();
    final List<byte[]> index = new ArrayList<>();
    final List<Long> indexFp = new ArrayList<>();
    final List<Long> indexDfSum = new ArrayList<>();
    int numTerms = 0;

    void add(byte[] term, int docFreq, int singleton, long docFp) {
      block.add(term);
      blockDocFreq.add(docFreq);
      blockSingleton.add(singleton);
      blockDocFp.add(docFp);
      numTerms++;
      if (block.size() == TERMS_PER_BLOCK) flushBlock();
    }

    void flushBlock() {
      if (block.isEmpty()) return;
      long dfSum = 0;
      for (int i = 0; i < block.size(); i++) {
        dfSum += blockDocFreq.get(i);
      }
      index.add(block.get(0));
      indexFp.add((long) tim.buf.n);
      indexDfSum.add(dfSum);
      tim.writeVint(block.size());
      byte[] prev = new byte[0];
      for (int i = 0; i < block.size(); i++) {
        byte[] term = block.get(i);
        int shared = 0;
        while (shared < prev.length && shared < term.length && prev[shared] == term[shared]) {
          shared++;
        }
        tim.writeVint(shared);
        tim.writeVint(term.length - shared);
        tim.write(term, shared, term.length - shared);
        tim.writeVint(blockDocFreq.get(i));
        if (blockSingleton.get(i) >= 0) {
          tim.writeVint(blockSingleton.get(i));
        } else {
          tim.writeVlong(blockDocFp.get(i));
        }
        prev = term;
      }
      block.clear();
      blockDocFreq.clear();
      blockSingleton.clear();
      blockDocFp.clear();
    }

    long finish() {
      flushBlock();
      long fp = tim.buf.n;
      tim.writeVint(index.size());
      for (int i = 0; i < index.size(); i++) {
        tim.writeVint(index.get(i).length);
        tim.write(index.get(i));
        tim.writeVlong(indexFp.get(i));
        tim.writeVlong(indexDfSum.get(i));
      }
      return fp;
    }
  }

  /** The index-sort key of the document inserted at position i (deterministic scatter;
   * must match bench/rust/src/bin/index.rs --sort-key). */
  static long sortKey(int i) {
    long h = i * 6364136223846793005L + 1442695040888963407L;
    return Long.remainderUnsigned(h >>> 33, 1000003L);
  }

  /** Appends one packed sequence (Rust `encode_seq`): table of <= 16 values, else
   * blocks of 16 compressed against their block minimum. */
  static void writeSeq(Out out, long[] values) {
    long[] distinct = values.clone();
    Arrays.sort(distinct);
    int d = 0;
    for (long v : distinct) {
      if (d == 0 || distinct[d - 1] != v) distinct[d++] = v;
    }
    int n = values.length;
    if (d <= 16) {
      out.writeByte(0); // ENC_TABLE
      out.writeInt(n);
      out.writeByte(d);
      for (int i = 0; i < d; i++) out.writeLong(distinct[i]);
      long[] ords = new long[n];
      for (int i = 0; i < n; i++) {
        int lo = 0;
        int hi = d - 1;
        while (lo < hi) {
          int mid = (lo + hi) >>> 1;
          if (distinct[mid] < values[i]) lo = mid + 1;
          else hi = mid;
        }
        ords[i] = lo;
      }
      packBits(out, ords, 4);
    } else {
      out.writeByte(1); // ENC_BLOCKS
      out.writeInt(n);
      int blocks = (n + 15) / 16;
      int startsPos = out.size();
      for (int b = 0; b < blocks; b++) out.writeInt(0); // patched below
      for (int b = 0; b < blocks; b++) {
        int from = b * 16;
        int to = Math.min(from + 16, n);
        long min = Long.MAX_VALUE;
        long maxDelta = 0;
        for (int i = from; i < to; i++) min = Math.min(min, values[i]);
        for (int i = from; i < to; i++) maxDelta = Math.max(maxDelta, values[i] - min);
        // Rust bits_for: 64 - min(leading zeros, 63) — an all-zero block still gets 1 bit
        int bpv = 64 - Math.min(Long.numberOfLeadingZeros(maxDelta), 63);
        out.set(startsPos + 4 * b, out.size());
        out.writeLong(min);
        out.writeByte(bpv);
        long[] deltas = new long[to - from];
        for (int i = from; i < to; i++) deltas[i - from] = values[i] - min;
        packBits(out, deltas, bpv);
      }
    }
  }

  /** LSB-first bit packing (Rust `pack_bits`). */
  static void packBits(Out out, long[] values, int bpv) {
    if (bpv == 0) return;
    long acc = 0;
    int bits = 0;
    for (long v : values) {
      long mask = bpv >= 64 ? -1L : ((1L << bpv) - 1);
      acc |= (v & mask) << bits;
      bits += bpv;
      while (bits >= 8) {
        out.writeByte((int) (acc & 0xFF));
        acc >>>= 8;
        bits -= 8;
      }
    }
    if (bits > 0) out.writeByte((int) (acc & 0xFF));
  }

  public static void main(String[] args) throws Exception {
    String corpus = args[0];
    String idx = args[1];
    boolean sortedMode = Arrays.asList(args).contains("--sorted");
    int nDocs = 50;
    for (String a : args) {
      if (!a.equals("--sorted") && a.matches("\\d+")) nDocs = Integer.parseInt(a);
    }

    List<String> lines = Files.readAllLines(Paths.get(corpus), StandardCharsets.UTF_8);
    if (lines.size() > nDocs) lines = lines.subList(0, nDocs);
    long[] sortKeys = new long[lines.size()];
    for (int i = 0; i < lines.size(); i++) sortKeys[i] = sortKey(i);
    if (sortedMode) {
      // reorder the documents into key order before anything is written (the Rust side
      // inserts in corpus order and sorts internally at flush)
      final long[] keys = sortKeys;
      List<Integer> order = new ArrayList<>();
      for (int i = 0; i < lines.size(); i++) order.add(i);
      order.sort((a, b) -> Long.compare(keys[a], keys[b]));
      List<String> reordered = new ArrayList<>();
      long[] reorderedKeys = new long[lines.size()];
      for (int i = 0; i < order.size(); i++) {
        reordered.add(lines.get(order.get(i)));
        reorderedKeys[i] = keys[order.get(i)];
      }
      lines = reordered;
      sortKeys = reorderedKeys;
    }

    // term → ascending unique doc ids (docs-only postings: one entry per term+doc)
    TreeMap<String, List<Integer>> postings =
        new TreeMap<>((a, b) -> Arrays.compareUnsigned(a.getBytes(StandardCharsets.UTF_8), b.getBytes(StandardCharsets.UTF_8)));
    for (int d = 0; d < lines.size(); d++) {
      for (String tok : lines.get(d).split("\\p{javaWhitespace}+")) {
        if (tok.isEmpty()) continue;
        List<Integer> docs = postings.computeIfAbsent(tok, k -> new ArrayList<>());
        if (docs.isEmpty() || docs.get(docs.size() - 1) != d) {
          docs.add(d);
        }
      }
    }

    Path dir = Paths.get(idx);
    Files.createDirectories(dir);

    // ---- .doc + .tim ----
    PostingsWriter pw = new PostingsWriter();
    TermsWriter terms = new TermsWriter();
    for (var e : postings.entrySet()) {
      byte[] term = e.getKey().getBytes(StandardCharsets.UTF_8);
      List<Integer> docs = e.getValue();
      pw.startTerm();
      for (int d : docs) {
        pw.startDoc(d);
        pw.finishDoc();
      }
      int singleton = pw.finishTerm();
      terms.add(term, docs.size(), singleton, pw.docStartFp);
    }
    long termsIndexFp = terms.finish();

    // ---- .fdt/.fdx: stored bodies, LZ4 chunks ----
    Out fdt = new Out();
    writeHeader(fdt, "LuceneRsStoredFieldsData", 2);
    List<Long> chunkOff = new ArrayList<>();
    List<Integer> chunkULen = new ArrayList<>();
    List<Integer> docChunk = new ArrayList<>();
    List<Integer> docOff = new ArrayList<>();
    Out current = new Out();
    int docsInChunk = 0;
    for (int d = 0; d < lines.size(); d++) {
      if (docsInChunk == 0) {
        chunkOff.add((long) fdt.buf.n);
      }
      docChunk.add(chunkOff.size() - 1);
      docOff.add(current.buf.n);
      Out rec = new Out();
      rec.writeVint(1); // one stored field
      rec.writeVint(0); // field number: body
      rec.writeByte(0); // T_TEXT
      byte[] body = lines.get(d).getBytes(StandardCharsets.UTF_8);
      rec.writeVint(body.length);
      rec.write(body);
      current.write(rec.toArray());
      docsInChunk++;
      if (docsInChunk >= DOCS_PER_CHUNK || current.buf.n >= CHUNK_SIZE) {
        byte[] compressed = lz4Compress(current.toArray());
        fdt.writeVlong(compressed.length);
        fdt.writeVint(current.buf.n);
        fdt.writeVint(docsInChunk);
        fdt.write(compressed);
        chunkULen.add(current.buf.n);
        current = new Out();
        docsInChunk = 0;
      }
    }
    if (docsInChunk > 0) {
      byte[] compressed = lz4Compress(current.toArray());
      fdt.writeVlong(compressed.length);
      fdt.writeVint(current.buf.n);
      fdt.writeVint(docsInChunk);
      fdt.write(compressed);
      chunkULen.add(current.buf.n);
    }
    writeFooter(fdt);

    Out fdx = new Out();
    writeHeader(fdx, "LuceneRsStoredFieldsIndex", 2);
    fdx.writeVint(lines.size());
    fdx.writeVint(chunkULen.size());
    long prev = 0;
    for (int i = 0; i < chunkULen.size(); i++) {
      fdx.writeVlong(chunkOff.get(i) - prev);
      fdx.writeVint(chunkULen.get(i));
      prev = chunkOff.get(i);
    }
    int pc = 0;
    for (int i = 0; i < lines.size(); i++) {
      fdx.writeVint(docChunk.get(i) - pc);
      fdx.writeVint(docOff.get(i));
      pc = docChunk.get(i);
    }
    writeFooter(fdx);

    // ---- .si v6 ----
    Out si = new Out();
    writeHeader(si, "LuceneRsSegmentInfo", 6);
    si.writeString("_0");
    si.writeVint(lines.size());
    si.writeVint(sortedMode ? 2 : 1); // field count
    si.writeString("body");
    si.writeVint(0); // field number
    si.writeByte(1); // index options: Docs
    si.writeByte(0); // norms
    si.writeByte(0); // doc values
    si.writeByte(0); // point kind
    si.writeByte(0); // no vector
    si.writeByte(1); // stats follow
    long sumPostings = 0;
    for (List<Integer> docs : postings.values()) {
      sumPostings += docs.size();
    }
    si.writeVlong(lines.size()); // doc count (distinct docs with the field)
    si.writeVlong(sumPostings); // sum total term freq (= sum doc freq, docs-only)
    si.writeVlong(sumPostings); // sum doc freq
    si.writeVlong(postings.size()); // num terms
    si.writeVlong(termsIndexFp);
    si.writeVlong(0); // norms offset: none
    if (sortedMode) {
      // the key doc-value field (numeric i64, no indexing, no stats)
      si.writeString("key");
      si.writeVint(1); // field number
      si.writeByte(0); // index options: none
      si.writeByte(0); // norms
      si.writeByte(1); // doc values: i64
      si.writeByte(0); // point kind
      si.writeByte(0); // no vector
      si.writeByte(0); // no stats
    }
    // index sort record (v6): field count, then per field name + order + missing + selector
    si.writeVint(sortedMode ? 1 : 0);
    if (sortedMode) {
      si.writeString("key");
      si.writeByte(0); // asc
      si.writeByte(0); // missing first
      si.writeByte(0); // min selector
    }
    writeFooter(si);

    // ---- segments_1 (v3: empty commit user data) ----
    Out seg = new Out();
    writeHeader(seg, "LuceneRsSegments", 3);
    seg.writeVlong(1); // generation
    seg.writeVlong(1); // counter
    seg.writeVlong(0); // next del gen
    seg.writeVint(1); // one segment
    seg.writeString("_0");
    seg.writeVint(lines.size());
    seg.writeVlong(0); // del gen
    seg.writeVint(0); // del count
    seg.writeVlong(0); // soft del gen
    seg.writeVint(0); // soft del count
    seg.writeVint(0); // user data: none
    writeFooter(seg);

    // ---- empty files: .pos v3, .nrm v1, .dvm v3, .pts v1 ----
    Out pos = new Out();
    writeHeader(pos, "LuceneRsPostingsPos", 3);
    writeFooter(pos);
    Out nrm = new Out();
    writeHeader(nrm, "LuceneRsNorms", 1);
    writeFooter(nrm);
    Out dvm = new Out();
    writeHeader(dvm, "LuceneRsDocValues", 3);
    dvm.writeInt(sortedMode ? 1 : 0);
    dvm.writeInt(lines.size());
    if (sortedMode) {
      // one numeric i64 column (style numeric, every doc single-valued): kind, style,
      // counts flag, total, then the packed flat sequence of per-doc keys
      dvm.writeInt(1); // field number
      dvm.writeByte(1); // kind: i64
      dvm.writeByte(0); // style: numeric
      dvm.writeByte(0); // counts: all single
      dvm.writeInt(lines.size()); // total values
      writeSeq(dvm, sortKeys);
    }
    writeFooter(dvm);
    Out pts = new Out();
    writeHeader(pts, "LuceneRsPoints", 1);
    pts.writeInt(0);
    pts.writeInt(lines.size());
    writeFooter(pts);

    // ---- write files ----
    // .doc ends with 64 bytes of zero slack so fixed-width reads never run off the end
    // (mirrors segment_writer.rs:245), then the standard footer; .tim just gets the footer.
    for (int i = 0; i < 64; i++) pw.docOut.writeByte(0);
    writeFooter(pw.docOut);
    Files.write(dir.resolve("_0.doc"), pw.docOut.toArray());
    Files.write(dir.resolve("_0.pos"), pos.toArray());
    writeFooter(terms.tim);
    Files.write(dir.resolve("_0.tim"), terms.tim.toArray());
    Files.write(dir.resolve("_0.nrm"), nrm.toArray());
    Files.write(dir.resolve("_0.fdt"), fdt.toArray());
    Files.write(dir.resolve("_0.fdx"), fdx.toArray());
    Files.write(dir.resolve("_0.dvm"), dvm.toArray());
    Files.write(dir.resolve("_0.pts"), pts.toArray());
    Files.write(dir.resolve("_0.si"), si.toArray());
    Files.write(dir.resolve("segments_1"), seg.toArray());

    System.out.printf(
        "FormatWriter OK: %d docs, %d terms, %d postings%n",
        lines.size(), postings.size(), sumPostings);
  }
}
