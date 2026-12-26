import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.apache.lucene.codecs.Codec;
import org.apache.lucene.index.MergePolicy;
import org.apache.lucene.index.MergeTrigger;
import org.apache.lucene.index.SegmentCommitInfo;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentInfos;
import org.apache.lucene.index.TieredMergePolicy;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.util.InfoStream;
import org.apache.lucene.util.Version;

/** Tiered merge gate (#32): replay scripted segment sequences through real Apache
 *  Lucene 10.6.1 TieredMergePolicy over in-memory segments and dump the chosen merges;
 *  the lucene-rs tieredgate binary must produce byte-identical decisions.
 *
 * Usage: TieredGate <scenarios.txt> <out.txt>
 * Scenario file: "N <name>", "C <maxMergeAtOnce> <maxMergedSegmentBytes>
 * <floorSegmentBytes> <segsPerTier> <deletesPct> <forceMergeDeletesPct> <concurrency>",
 * "S <name> <rawBytes> <delCount> <maxDoc>", "R <NATURAL|FORCED<n>>".
 */
public class TieredGate {
  /** Merge context with no concurrent merges and the scripted deletion counts. */
  static final MergePolicy.MergeContext CTX =
      new MergePolicy.MergeContext() {
        @Override
        public int numDeletesToMerge(SegmentCommitInfo info) {
          return info.getDelCount();
        }

        @Override
        public int numDeletedDocs(SegmentCommitInfo info) {
          return info.getDelCount();
        }

        @Override
        public InfoStream getInfoStream() {
          return InfoStream.NO_OUTPUT;
        }

        @Override
        public java.util.Set<SegmentCommitInfo> getMergingSegments() {
          return java.util.Set.of();
        }
      };

  public static void main(String[] args) throws Exception {
    List<String> lines = Files.readAllLines(Paths.get(args[0]));
    Path out = Paths.get(args[1]);
    StringBuilder sb = new StringBuilder();

    int i = 0;
    while (i < lines.size()) {
      if (!lines.get(i).startsWith("N ")) {
        i++;
        continue;
      }
      String name = lines.get(i).substring(2);
      i++;
      String[] c = lines.get(i).substring(2).split(" ");
      i++;
      TieredMergePolicy policy = new TieredMergePolicy();
      policy.setMaxMergeAtOnce(Integer.parseInt(c[0]));
      policy.setMaxMergedSegmentMB(Double.parseDouble(c[1]) / 1024.0 / 1024.0);
      policy.setFloorSegmentMB(Double.parseDouble(c[2]) / 1024.0 / 1024.0);
      policy.setSegmentsPerTier(Double.parseDouble(c[3]));
      policy.setDeletesPctAllowed(Double.parseDouble(c[4]));
      policy.setForceMergeDeletesPctAllowed(Double.parseDouble(c[5]));
      policy.setTargetSearchConcurrency(Integer.parseInt(c[6]));

      List<String> segNames = new ArrayList<>();
      Map<String, long[]> segs = new HashMap<>();
      while (i < lines.size() && lines.get(i).startsWith("S ")) {
        String[] s = lines.get(i).substring(2).split(" ");
        segs.put(s[0], new long[] {Long.parseLong(s[1]), Long.parseLong(s[2]),
            Long.parseLong(s[3])});
        segNames.add(s[0]);
        i++;
      }
      List<String> runs = new ArrayList<>();
      while (i < lines.size() && lines.get(i).startsWith("R ")) {
        runs.add(lines.get(i).substring(2));
        i++;
      }

      try (Directory dir = new ByteBuffersDirectory()) {
        SegmentInfos infos = new SegmentInfos(Version.LATEST.major);
        for (String segName : segNames) {
          long[] spec = segs.get(segName);
          int rawBytes = (int) spec[0];
          int delCount = (int) spec[1];
          int maxDoc = (int) spec[2];
          byte[] id = new byte[16];
          for (int b = 0; b < 16; b++) {
            id[b] = (byte) segName.hashCode();
          }
          SegmentInfo info =
              new SegmentInfo(dir, Version.LATEST, Version.LATEST, "_fake_" + segName,
                  maxDoc, false, false, Codec.getDefault(), Map.of(), id, Map.of(), null);
          // setFiles prefixes names with the segment name (namedForThisSegment), so
          // pass relative names and create the prefixed files; deletion-carrying
          // segments get an empty .liv so sizeInBytes resolves (and adds 0 bytes)
          String infoName = "_fake_" + segName;
          try (IndexOutput o = dir.createOutput(infoName + ".dat", IOContext.DEFAULT)) {
            for (int b = 0; b < rawBytes; b++) {
              o.writeByte((byte) 1);
            }
          }
          if (delCount > 0) {
            try (IndexOutput o = dir.createOutput(infoName + "_1.liv", IOContext.DEFAULT)) {
              // empty: no size contribution
            }
          }
          info.setFiles(List.of("_0.dat"));
          infos.add(new SegmentCommitInfo(info, delCount, 0, delCount > 0 ? 1 : -1, -1, -1, id));
        }
        for (String run : runs) {
          MergePolicy.MergeSpecification spec;
          String kind;
          if (run.equals("NATURAL")) {
            kind = "NATURAL";
            spec = policy.findMerges(MergeTrigger.COMMIT, infos, CTX);
          } else if (run.startsWith("FORCED")) {
            int target = Integer.parseInt(run.substring("FORCED".length()));
            kind = "FORCED" + target;
            Map<SegmentCommitInfo, Boolean> toMerge = new HashMap<>();
            for (SegmentCommitInfo sci : infos) {
              toMerge.put(sci, Boolean.TRUE);
            }
            spec = policy.findForcedMerges(infos, target, toMerge, CTX);
          } else {
            throw new AssertionError("unknown run " + run);
          }
          StringBuilder desc = new StringBuilder();
          if (spec != null) {
            for (MergePolicy.OneMerge m : spec.merges) {
              if (desc.length() > 0) {
                desc.append(';');
              }
              desc.append(m.segments.stream().map(sci -> sci.info.name.substring("_fake_".length()))
                  .collect(java.util.stream.Collectors.joining(",")));
            }
          }
          sb.append(name).append('\t').append(kind).append('\t')
              .append(desc.length() == 0 ? "NONE" : desc).append('\n');
        }
      }
    }
    Files.writeString(out, sb.toString(), StandardCharsets.UTF_8);
    System.out.println("TieredGate OK");
  }
}
