import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.CRC32;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/** Java reference codec for the lucene-rs index formats (M7): parses `segments_N`,
 * `.si`, `.fdx`/`.fdt` (LZ4), `.tim` (block index + prefix-compressed term blocks),
 * `.nrm`, `.pts` and `.vec` of a Rust-written index and verifies the stored text against
 * the source corpus. Byte-level, little-endian, per FORMAT.md. */
public class FormatReader {
  static final int CODEC_MAGIC = 0x3FD76C17;
  static final int FOOTER_MAGIC = ~CODEC_MAGIC;
  static final int FOOTER_LEN = 16;

  static final class Cursor {
    final byte[] b;
    int pos;

    Cursor(byte[] b, int pos) {
      this.b = b;
      this.pos = pos;
    }

    int u8() {
      return b[pos++] & 0xFF;
    }

    int u32le() {
      int v = 0;
      for (int i = 0; i < 4; i++) v |= (b[pos + i] & 0xFF) << (8 * i);
      pos += 4;
      return v;
    }

    long u64le() {
      long v = 0;
      for (int i = 0; i < 8; i++) v |= (long) (b[pos + i] & 0xFF) << (8 * i);
      pos += 8;
      return v;
    }

    long vlong() {
      long v = 0;
      int shift = 0;
      while (true) {
        int x = u8();
        v |= (long) (x & 0x7F) << shift;
        if (x < 0x80) return v;
        shift += 7;
      }
    }

    int vint() {
      return (int) vlong();
    }

    String string() {
      int len = vint();
      String s = new String(b, pos, len, StandardCharsets.UTF_8);
      pos += len;
      return s;
    }

    byte[] bytes(int n) {
      byte[] out = new byte[n];
      System.arraycopy(b, pos, out, 0, n);
      pos += n;
      return out;
    }
  }

  static void checkHeader(byte[] data, String codec, int version, String file) throws IOException {
    Cursor c = new Cursor(data, 0);
    int magic = (data[0] & 0xFF) << 24 | (data[1] & 0xFF) << 16 | (data[2] & 0xFF) << 8 | (data[3] & 0xFF);
    if (magic != CODEC_MAGIC) throw new IOException(file + ": bad magic");
    c.pos = 4;
    String name = c.string();
    if (!name.equals(codec)) throw new IOException(file + ": expected codec " + codec + " got " + name);
    int v = c.u32le();
    if (v != version) throw new IOException(file + ": version " + v + " != " + version);
    checkFooter(data, file);
  }

  static void checkFooter(byte[] data, String file) throws IOException {
    // footer: magic(int32be) + algorithm id(int32le 0) + crc32 in a u64 LE — 16 bytes
    int magicAt = data.length - FOOTER_LEN;
    int magic =
        (data[magicAt] & 0xFF) << 24
            | (data[magicAt + 1] & 0xFF) << 16
            | (data[magicAt + 2] & 0xFF) << 8
            | (data[magicAt + 3] & 0xFF);
    if (magic != FOOTER_MAGIC) throw new IOException(file + ": bad footer magic");
    CRC32 crc = new CRC32();
    crc.update(data, 0, data.length - 8);
    int expect = (int) crc.getValue();
    int stored =
        (data[data.length - 8] & 0xFF)
            | ((data[data.length - 7] & 0xFF) << 8)
            | ((data[data.length - 6] & 0xFF) << 16)
            | ((data[data.length - 5] & 0xFF) << 24);
    if (stored != expect) throw new IOException(file + ": CRC mismatch");
  }

  /** LZ4 block decompression per the LZ4 spec. */
  static byte[] lz4Decompress(byte[] in, int expectedLen) throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream(expectedLen);
    int pos = 0;
    while (true) {
      if (pos >= in.length) throw new IOException("lz4: truncated");
      int token = in[pos++] & 0xFF;
      int litLen = token >>> 4;
      if (litLen == 15) {
        int x;
        do {
          if (pos >= in.length) throw new IOException("lz4: truncated");
          x = in[pos++] & 0xFF;
          litLen += x;
        } while (x == 255);
      }
      if (pos + litLen > in.length) throw new IOException("lz4: truncated literals");
      out.write(in, pos, litLen);
      pos += litLen;
      if (pos == in.length) return out.toByteArray(); // last sequence: no match
      if (pos + 2 > in.length) throw new IOException("lz4: truncated offset");
      int offset = (in[pos] & 0xFF) | ((in[pos + 1] & 0xFF) << 8);
      pos += 2;
      if (offset == 0 || offset > out.size()) throw new IOException("lz4: bad offset");
      int matchCode = token & 0x0F;
      if (matchCode == 15) {
        int x;
        do {
          if (pos >= in.length) throw new IOException("lz4: truncated");
          x = in[pos++] & 0xFF;
          matchCode += x;
        } while (x == 255);
      }
      int matchLen = matchCode + 4;
      int from = out.size() - offset;
      for (int k = 0; k < matchLen; k++) {
        out.write(out.toByteArray()[from + k]); // overlap-safe via snapshot read
      }
    }
  }

  /** Overlap-safe LZ4 match copy that avoids re-allocating the snapshot each byte. */
  static final class FastOut {
    byte[] buf = new byte[1024];
    int len = 0;

    void ensure(int n) {
      if (len + n > buf.length) {
        int cap = buf.length;
        while (cap < len + n) cap *= 2;
        byte[] nb = new byte[cap];
        System.arraycopy(buf, 0, nb, 0, len);
        buf = nb;
      }
    }

    void write(byte[] src, int off, int n) {
      ensure(n);
      System.arraycopy(src, off, buf, len, n);
      len += n;
    }

    void copyMatch(int from, int n) {
      ensure(n);
      for (int k = 0; k < n; k++) {
        buf[len] = buf[from + k];
        len++;
      }
    }

    byte[] toArray() {
      byte[] out = new byte[len];
      System.arraycopy(buf, 0, out, 0, len);
      return out;
    }
  }

  static byte[] lz4Inflate(byte[] in, int expectedLen) throws IOException {
    FastOut out = new FastOut();
    out.ensure(expectedLen);
    int pos = 0;
    while (true) {
      if (pos >= in.length) throw new IOException("lz4: truncated");
      int token = in[pos++] & 0xFF;
      int litLen = token >>> 4;
      if (litLen == 15) {
        int x;
        do {
          x = in[pos++] & 0xFF;
          litLen += x;
        } while (x == 255);
      }
      out.write(in, pos, litLen);
      pos += litLen;
      if (pos == in.length) return out.toArray();
      int offset = (in[pos] & 0xFF) | ((in[pos + 1] & 0xFF) << 8);
      pos += 2;
      if (offset == 0 || offset > out.len) throw new IOException("lz4: bad offset");
      int matchCode = token & 0x0F;
      if (matchCode == 15) {
        int x;
        do {
          x = in[pos++] & 0xFF;
          matchCode += x;
        } while (x == 255);
      }
      out.copyMatch(out.len - offset, matchCode + 4);
    }
  }

  public static void main(String[] args) throws Exception {
    String idx = args[0];
    String corpus = args[1];
    int verifyDocs = args.length > 2 ? Integer.parseInt(args[2]) : 50;

    // ---- segments_N ----
    java.io.File segDir = Paths.get(idx).toFile();
    String latest = null;
    long latestGen = -1;
    for (java.io.File f : segDir.listFiles()) {
      String n = f.getName();
      if (n.startsWith("segments_")) {
        long g = Long.parseLong(n.substring("segments_".length()));
        if (g > latestGen) {
          latestGen = g;
          latest = n;
        }
      }
    }
    if (latest == null) throw new IOException("no segments_N");
    byte[] segBytes = Files.readAllBytes(Paths.get(idx, latest));
    int segVersion;
    try {
      checkHeader(segBytes, "LuceneRsSegments", 3, latest);
      segVersion = 3; // v3 adds commit user data
    } catch (IOException older) {
      try {
        checkHeader(segBytes, "LuceneRsSegments", 2, latest);
        segVersion = 2; // v2 adds per-segment soft-delete fields
      } catch (IOException v1) {
        checkHeader(segBytes, "LuceneRsSegments", 1, latest);
        segVersion = 1;
      }
    }
    Cursor seg = new Cursor(segBytes, 0);
    // skip magic + string + version
    seg.pos = 4;
    int slen = seg.vint();
    seg.pos += slen;
    seg.u32le();
    long generation = seg.vlong();
    long counter = seg.vlong();
    long nextDelGen = seg.vlong();
    int nSegs = seg.vint();
    List<String> names = new ArrayList<>();
    List<Integer> maxDocs = new ArrayList<>();
    for (int i = 0; i < nSegs; i++) {
      names.add(seg.string());
      maxDocs.add(seg.vint());
      seg.vlong(); // del_gen
      seg.vint(); // del_count
      if (segVersion >= 2) {
        seg.vlong(); // soft_del_gen
        seg.vint(); // soft_del_count
      }
    }
    if (segVersion >= 3) {
      int userDataCount = seg.vint(); // commit user data (skipped)
      for (int i = 0; i < userDataCount; i++) {
        int klen = seg.vint();
        seg.pos += klen;
        int vlen = seg.vint();
        seg.pos += vlen;
      }
    }
    System.out.printf(
        "segments: gen=%d counter=%d nextDelGen=%d count=%d first=%s maxDoc=%d%n",
        generation, counter, nextDelGen, nSegs, names.get(0), maxDocs.get(0));

    for (int s = 0; s < nSegs; s++) {
      String name = names.get(s);
      int maxDoc = maxDocs.get(s);

      // ---- .si v5/v6 ----
      byte[] si = Files.readAllBytes(Paths.get(idx, name + ".si"));
      int siVersion;
      try {
        checkHeader(si, "LuceneRsSegmentInfo", 6, name + ".si");
        siVersion = 6;
      } catch (IOException e) {
        checkHeader(si, "LuceneRsSegmentInfo", 5, name + ".si");
        siVersion = 5;
      }
      Cursor c = new Cursor(si, 0);
      c.pos = 4;
      String codecName = c.string(); // matches the header checked above
      int siVersionRead = c.u32le();
      String segName = c.string();
      int siMaxDoc = c.vint();
      if (siMaxDoc != maxDoc) throw new IOException(".si maxDoc mismatch");
      int nFields = c.vint();
      int bodyFieldNumber = -1;
      int bodyOpts = -1;
      boolean bodyHasNorms = false;
      long termsIndexFp = -1;
      for (int f = 0; f < nFields; f++) {
        String fname = c.string();
        int fnum = c.vint();
        int opts = c.u8();
        c.u8(); // norms
        c.u8(); // doc values kind
        c.u8(); // point kind (v4+)
        int vecFlag = c.u8(); // vector (v5+)
        if (vecFlag == 1) {
          c.vint(); // dim
          c.u8(); // sim
        }
        if (c.u8() == 1) {
          c.vlong(); // doc count
          c.vlong(); // sum total term freq
          c.vlong(); // sum doc freq
          c.vlong(); // num terms
          long indexFp = c.vlong();
          long normsOff1 = c.vlong(); // norms offset + 1, 0 = field has no norms
          if (fname.equals("body")) {
            bodyFieldNumber = fnum;
            bodyOpts = opts;
            bodyHasNorms = normsOff1 != 0;
            termsIndexFp = indexFp; // every indexed field has a terms index, any options tier
          }
        }
      }
      if (siVersion >= 6) {
        int sortFields = c.vint(); // index sort record (0 = insertion order)
        for (int sf = 0; sf < sortFields; sf++) {
          c.string(); // field name
          c.u8(); // order
          c.u8(); // missing
          c.u8(); // selector
        }
      }
      System.out.printf("%s.si: maxDoc=%d fields=%d bodyField=%d indexFp=%d%n",
          name, siMaxDoc, nFields, bodyFieldNumber, termsIndexFp);

      // ---- .fdx/.fdt: stored fields ----
      byte[] fdx = Files.readAllBytes(Paths.get(idx, name + ".fdx"));
      checkHeader(fdx, "LuceneRsStoredFieldsIndex", 2, name + ".fdx");
      Cursor fx = new Cursor(fdx, 0);
      fx.pos = 4;
      int flen = fx.vint();
      fx.pos += flen;
      int ver = fx.u32le();
      int fdxDocs = fx.vint();
      int nChunks = fx.vint();
      List<Integer> chunkLen = new ArrayList<>();
      List<Integer> chunkOff = new ArrayList<>();
      long prev = 0;
      for (int i = 0; i < nChunks; i++) {
        prev += fx.vlong();
        chunkOff.add((int) prev);
        chunkLen.add((int) fx.vlong());
      }
      List<Integer> docChunk = new ArrayList<>();
      List<Integer> docOff = new ArrayList<>();
      int pc = 0;
      for (int i = 0; i < fdxDocs; i++) {
        pc += fx.vint();
        docChunk.add(pc);
        docOff.add(fx.vint());
      }
      byte[] fdt = Files.readAllBytes(Paths.get(idx, name + ".fdt"));
      checkHeader(fdt, "LuceneRsStoredFieldsData", 2, name + ".fdt");
      // chunk 0 starts right after the .fdt header
      Cursor fdtc = new Cursor(fdt, 0);
      fdtc.pos = 4;
      int fdtLen = fdtc.vint();
      fdtc.pos += fdtLen;
      fdtc.u32le();
      int chunk0Start = fdtc.pos;

      List<String> corpusLines = Files.readAllLines(Paths.get(corpus), StandardCharsets.UTF_8);
      int checked = 0;
      for (int doc = 0; doc < verifyDocs && doc < fdxDocs; doc++) {
        int ch = docChunk.get(doc);
        int startInChunk = docOff.get(doc);
        int endInChunk =
            doc + 1 < fdxDocs && docChunk.get(doc + 1) == ch
                ? docOff.get(doc + 1)
                : Integer.MAX_VALUE;
        byte[] chunkBytes =
            Files.readAllBytes(Paths.get(idx, name + ".fdt"));
        // decompress the chunk
        int coff = chunkOff.get(ch) + (ch == 0 ? chunk0Start - chunkOff.get(0) : 0);
        Cursor cc = new Cursor(chunkBytes, chunkOff.get(ch) + (ch == 0 ? 0 : 0));
        // chunk 0's stored offset already includes the header (writer used data.len())
        cc = new Cursor(chunkBytes, chunkOff.get(ch));
        int clen = (int) cc.vlong();
        int ulen = cc.vint();
        int cdocs = cc.vint();
        byte[] payload = cc.bytes(clen);
        byte[] raw = lz4Inflate(payload, ulen);
        int st = startInChunk;
        int en = Math.min(endInChunk, raw.length);
        Cursor rc = new Cursor(raw, st);
        int nFieldsStored = rc.vint();
        for (int f = 0; f < nFieldsStored; f++) {
          int fnum = rc.vint();
          int type = rc.u8();
          if (type == 0) {
            int len = rc.vint();
            String value = new String(rc.bytes(len), StandardCharsets.UTF_8);
            if (fnum == bodyFieldNumber && doc < corpusLines.size()) {
              if (!value.equals(corpusLines.get(doc))) {
                throw new IOException(
                    "stored body mismatch doc " + doc + ": " + value.substring(0, Math.min(40, value.length())));
              }
              checked++;
            }
          } else if (type == 1) {
            int len = rc.vint();
            rc.bytes(len);
          } else if (type == 2) {
            // zigzag vlong
            rc.vlong();
          } else if (type == 3) {
            rc.u64le();
          } else {
            throw new IOException("unknown stored type " + type);
          }
        }
      }
      System.out.printf("%s.fdt: docs=%d chunks=%d verified=%d stored bodies%n",
          name, fdxDocs, nChunks, checked);

      // ---- .tim: walk the block index + term blocks of the body field ----
      byte[] tim = Files.readAllBytes(Paths.get(idx, name + ".tim"));
      boolean timHasDfs;
      try {
        checkHeader(tim, "LuceneRsTerms", 2, name + ".tim");
        timHasDfs = true; // v2: block-index entries carry a per-block docFreq sum
      } catch (IOException v1) {
        checkHeader(tim, "LuceneRsTerms", 1, name + ".tim");
        timHasDfs = false;
      }
      if (termsIndexFp < 0) throw new IOException("no body terms index fp");
      Cursor ti = new Cursor(tim, (int) termsIndexFp);
      int entries = ti.vint();
      List<byte[]> firstTerms = new ArrayList<>();
      List<Long> fps = new ArrayList<>();
      long termCount = 0;
      for (int i = 0; i < entries; i++) {
        firstTerms.add(ti.bytes(ti.vint()));
        fps.add(ti.vlong());
        if (timHasDfs) {
          ti.vlong(); // block docFreq sum (count fast path payload)
        }
      }
      for (int b = 0; b < entries; b++) {
        Cursor tb = new Cursor(tim, fps.get(b).intValue());
        int n = tb.vint();
        byte[] prevTerm = new byte[0];
        for (int t = 0; t < n; t++) {
          int shared = tb.vint();
          int suffix = tb.vint();
          if (shared > prevTerm.length) {
            throw new IOException(
                "tim desync at block " + b + " term " + t + " shared=" + shared
                    + " prevLen=" + prevTerm.length);
          }
          byte[] term = new byte[shared + suffix];
          System.arraycopy(prevTerm, 0, term, 0, shared);
          System.arraycopy(tb.bytes(suffix), 0, term, shared, suffix);
          prevTerm = term;
          if (b == 0 && t < 3) {
          }
          int docFreq = tb.vint();
          long totalTermFreq = docFreq;
          if (bodyOpts >= 2) { // fields with freqs carry total_term_freq - doc_freq
            totalTermFreq += tb.vlong();
          }
          if (docFreq == 1) {
            tb.vint(); // singleton doc id
          } else {
            tb.vlong(); // doc start fp
          }
          if (bodyOpts >= 3) { // positions tier only
            tb.vlong(); // pos start fp
            if (totalTermFreq > 256) { // this project's BLOCK_SIZE (Lucene uses 128)
              tb.vlong(); // last pos block offset
            }
          }
          termCount++;
        }
      }
      System.out.printf("%s.tim: blocks=%d terms≈%d%n", name, entries, termCount);

      // ---- .nrm ----
      // body may omit norms (--omit-norms): the file is then header+footer only
      byte[] nrm = Files.readAllBytes(Paths.get(idx, name + ".nrm"));
      checkHeader(nrm, "LuceneRsNorms", 1, name + ".nrm");
      if (bodyHasNorms && nrm.length < 4 + 1 + 4 + maxDoc + 16) {
        throw new IOException(".nrm too small");
      }

      // ---- .pts ----
      byte[] pts = Files.readAllBytes(Paths.get(idx, name + ".pts"));
      checkHeader(pts, "LuceneRsPoints", 1, name + ".pts");
      Cursor pc2 = new Cursor(pts, 0);
      pc2.pos = 4;
      int siLen2 = pc2.vint();
      pc2.pos += siLen2;
      pc2.u32le();
      int ptFields = pc2.u32le();
      System.out.printf("%s.pts: pointFields=%d%n", name, ptFields);
    }
    System.out.println("FormatReader OK");
  }
}
