"""M7 byte-parity gate: the Java and Rust writers produce byte-identical indexes,
and each side's reference reader verifies the other side's output.

Per FORMAT.md (Reference codecs):
1. `bench/java/FormatWriter.java` and `cargo`'s `index --docs-only --omit-norms
   --stored-body` index the same corpus; every segment file must compare equal.
2. Same, with an index sort: Rust inserts in corpus order and sorts at flush, Java
   writes pre-sorted documents; every segment file must compare equal.
3. `FormatReader` walks the Rust-written index (stored bodies + terms + norms + points).
4. `fmtgate` opens the Java-written index with the Rust reader: doc count, every stored
   body, and term-search counts against corpus-side expectations.

Corpus: the first 50 lines of `data/corpus.txt` when run-all.sh has prepared it,
else a deterministic synthetic 50-line corpus with comparable term variety.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "bench"
RUST_BIN = REPO / "target" / "release" / "fmtgate"
INDEX_BIN = REPO / "target" / "release" / "index"

SEGMENT_FILES = (
    "_0.doc",
    "_0.dvm",
    "_0.fdt",
    "_0.fdx",
    "_0.nrm",
    "_0.pos",
    "_0.pts",
    "_0.si",
    "_0.tim",
    "segments_1",
)


def synthetic_corpus(directory: Path) -> Path:
    """Deterministic 50-line corpus with enough term variety to fill term blocks."""
    words = [
        "anarchism", "apple", "biology", "capital", "delta", "economy", "forest",
        "gravity", "history", "island", "justice", "kernel", "liberty", "market",
        "network", "orbit", "policy", "quartz", "river", "system", "theory",
        "university", "vessel", "wikipedia", "xylophone", "yearly", "zigzag",
        "the", "of", "and", "a", "in", "is", "that", "it",
    ]
    lines = []
    for i in range(50):
        ts = [words[(i * 7 + j * 13) % len(words)] for j in range(12)]
        lines.append(" ".join(ts))
    path = directory / "corpus.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sh(*command: str, cwd: Path = BENCH) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)


class ByteParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.base = base
        prepared = BENCH / "data" / "corpus.txt"
        if prepared.exists():
            corpus = base / "corpus.txt"
            corpus.write_text(
                "".join(prepared.read_text(encoding="utf-8").splitlines(keepends=True)[:50]),
                encoding="utf-8",
            )
        else:
            corpus = synthetic_corpus(base)
        cls.corpus = corpus

        # the two binaries the gate needs; build once (no-op when current)
        build = sh("cargo", "build", "--offline", "--release", "-q",
                   "-p", "lucene-rs-bench", "--bins", cwd=REPO)
        if build.returncode != 0:
            raise AssertionError(f"cargo build failed:\n{build.stderr}")
        cls.compile_java("FormatWriter")
        cls.compile_java("FormatReader")

        cls.idx_rust = base / "idx-rust"
        cls.idx_java = base / "idx-java"
        write = sh("./target/release/index", str(corpus), str(cls.idx_rust),
                   "--docs-only", "--omit-norms", "--stored-body", cwd=REPO)
        if write.returncode != 0:
            raise AssertionError(f"rust index failed:\n{write.stderr}")
        fw = sh("java", "-cp", str(BENCH / "java" / "classes"), "FormatWriter",
                str(corpus), str(cls.idx_java))
        if fw.returncode != 0:
            raise AssertionError(f"FormatWriter failed:\n{fw.stderr}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def compile_java(name: str):
        # FormatWriter/FormatReader are plain JDK sources (LZ4 is hand-ported)
        out = BENCH / "java" / "classes"
        out.mkdir(exist_ok=True)
        result = sh("javac", "-d", str(out), str(BENCH / "java" / f"{name}.java"))
        if result.returncode != 0:
            raise AssertionError(f"javac {name} failed:\n{result.stderr}")

    def test_java_and_rust_writers_are_byte_identical(self):
        for name in SEGMENT_FILES:
            with self.subTest(file=name):
                rust = (self.idx_rust / name).read_bytes()
                java = (self.idx_java / name).read_bytes()
                self.assertEqual(rust, java, f"{name} differs between writers")

    def test_sorted_segments_are_byte_identical(self):
        """Index sort: Rust sorts at flush, Java writes pre-sorted docs — same bytes."""
        idx_rust = self.base / "idx-rust-sorted"
        idx_java = self.base / "idx-java-sorted"
        write = sh("./target/release/index", str(self.corpus), str(idx_rust),
                   "--docs-only", "--omit-norms", "--stored-body", "--sort-key", cwd=REPO)
        if write.returncode != 0:
            raise AssertionError(f"rust sorted index failed:\n{write.stderr}")
        fw = sh("java", "-cp", str(BENCH / "java" / "classes"), "FormatWriter",
                str(self.corpus), str(idx_java), "--sorted")
        if fw.returncode != 0:
            raise AssertionError(f"FormatWriter sorted failed:\n{fw.stderr}")
        for name in SEGMENT_FILES:
            with self.subTest(file=name):
                rust = (idx_rust / name).read_bytes()
                java = (idx_java / name).read_bytes()
                self.assertEqual(rust, java, f"{name} differs between sorted writers")

    def test_format_reader_verifies_rust_index(self):
        result = sh("java", "-cp", str(BENCH / "java" / "classes"), "FormatReader",
                    str(self.idx_rust), str(self.corpus))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FormatReader OK", result.stdout)
        self.assertIn("verified=50 stored bodies", result.stdout)

    def test_fmtgate_verifies_java_index(self):
        result = sh(str(RUST_BIN), str(self.idx_java), str(self.corpus))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"stored_ok":true', result.stdout)

    def test_fmtgate_verifies_rust_index(self):
        result = sh(str(RUST_BIN), str(self.idx_rust), str(self.corpus))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"stored_ok":true', result.stdout)


if __name__ == "__main__":
    unittest.main()
