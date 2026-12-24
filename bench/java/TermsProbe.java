import java.nio.file.Paths;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.Terms;
import org.apache.lucene.index.TermsEnum;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;

/** Dumps field infos + the first terms of one field: layout debugging for the
 *  Lucene write-compat gate. */
public class TermsProbe {
  public static void main(String[] args) throws Exception {
    try (Directory dir = FSDirectory.open(Paths.get(args[0]));
        IndexReader reader = DirectoryReader.open(dir)) {
      LeafReader leaf = reader.leaves().get(0).reader();
      FieldInfos fis = leaf.getFieldInfos();
      for (FieldInfo fi : fis) {
        System.out.println(
            "field="
                + fi.name
                + " number="
                + fi.number
                + " opts="
                + fi.getIndexOptions()
                + " dv="
                + fi.getDocValuesType()
                + " norms="
                + fi.hasNorms()
                + " points="
                + fi.getPointDimensionCount()
                + " vecs="
                + fi.getVectorDimension()
                + " pf="
                + fi.getAttribute("PostingsFormat")
                + " pfs="
                + fi.getAttribute("PostingsFormatSuffix")
                + " attrs="
                + fi.attributes());
      }
      Terms terms = leaf.terms(args[1]);
      System.out.println("terms(" + args[1] + ") = " + terms);
      org.apache.lucene.codecs.FieldsProducer fp =
          ((org.apache.lucene.index.CodecReader) leaf).getPostingsReader();
      System.out.println("postingsReader = " + fp.getClass().getName() + " size=" + fp.size());
      java.util.Iterator<String> it = fp.iterator();
      while (it.hasNext()) {
        System.out.println("  (producer) " + it.next());
      }
      if (terms != null) {
        TermsEnum te = terms.iterator();
        boolean seekOk = te.seekExact(new BytesRef("alpha"));
        System.out.println("seekExact(alpha) = " + seekOk + " df=" + (seekOk ? te.docFreq() : -1));
        TermsEnum te2 = terms.iterator();
        BytesRef t;
        int shown = 0;
        while ((t = te2.next()) != null && shown < 15) {
          System.out.println(
              "  term="
                  + t.utf8ToString()
                  + " off="
                  + t.offset
                  + " len="
                  + t.length
                  + " df="
                  + te2.docFreq());
          shown++;
        }
        System.out.println("  (more=" + (t != null) + ")");
      }
    }
  }
}
