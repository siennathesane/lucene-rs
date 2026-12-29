//! Text analysis: turning field values into terms with positions and byte offsets.
// Offset spans and position increments are small non-negative integers; the unchecked
// arithmetic keeps the tokenizer loops shaped like their Lucene originals.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::string_slice,
    // the word-boundary scanner walks byte offsets into `text`; every index is
    // a char boundary established by the scan itself
    clippy::indexing_slicing
)]
//!
//! `StandardAnalyzer` follows Lucene's: UAX#29 word segmentation, Java-style per-code-point
//! lowercasing, optional stop words (none by default), tokens split at 255 chars. Segmentation
//! runs a byte-level DFA for the ASCII range (the same rules Lucene's `JFlex`
//! `StandardTokenizerImpl` encodes) and falls back to `unicode-segmentation` in windows around
//! non-ASCII runs; the two agree on ordinary text but can differ on emoji (Lucene emits them as
//! tokens, this does not) and on characters added in newer Unicode versions.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation;

/// Lucene's default maximum token length; longer tokens are split into chunks of this size.
pub const DEFAULT_MAX_TOKEN_LENGTH: usize = 255;

/// Lucene's `EnglishAnalyzer.ENGLISH_STOP_WORDS_SET`.
pub const ENGLISH_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

/// Produces the terms of a field value.
pub mod filters;

pub trait Analyzer: Send + Sync {
    /// Calls `sink(term, position_increment, start_offset, end_offset)` for every token, in
    /// order. The first token of a value normally has increment 1; removed tokens (stop
    /// words) add to the next increment. Offsets are byte spans into `text` (the full
    /// token's span; over-length split chunks repeat it).
    fn analyze(&self, field: &str, text: &str, sink: &mut dyn AnalyzerSink);
}

/// The per-token callback of [`Analyzer::analyze`].
pub trait AnalyzerSink {
    fn token(&mut self, term: &str, increment: u32, start: u32, end: u32);
}

impl<F: FnMut(&str, u32, u32, u32)> AnalyzerSink for &mut F {
    fn token(&mut self, term: &str, increment: u32, start: u32, end: u32) {
        (self)(term, increment, start, end);
    }
}

impl<T: Analyzer + ?Sized> Analyzer for Arc<T> {
    fn analyze(&self, field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        (**self).analyze(field, text, sink);
    }
}

impl<T: Analyzer + ?Sized> Analyzer for Box<T> {
    fn analyze(&self, field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        (**self).analyze(field, text, sink);
    }
}

/// `Character.toLowerCase(int)`: the simple (1:1) Unicode lowercase mapping.
fn push_lowercase(out: &mut String, c: char) {
    if c.is_ascii() {
        out.push(c.to_ascii_lowercase());
    } else if c == '\u{0130}' {
        out.push('i'); // full mapping would be "i\u{307}"; Java's simple mapping is 'i'
    } else {
        out.extend(c.to_lowercase());
    }
}

/// `Character.isWhitespace`: Unicode space separators except no-break spaces, plus controls.
/// The two identical `false` arms document the no-break exceptions verbatim.
#[must_use]
#[allow(clippy::match_same_arms)]
pub const fn java_is_whitespace(c: char) -> bool {
    match c {
        '\u{00A0}' | '\u{2007}' | '\u{202F}' => false,
        '\t' | '\n' | '\u{000B}' | '\u{000C}' | '\r' | '\u{001C}'..='\u{001F}' => true,
        // the Unicode White_Space ranges minus the no-break exclusions above
        // (exactly what `char::is_whitespace` answered, without the tables)
        '\u{0085}'
        | '\u{1680}'
        | '\u{2000}'..='\u{2006}'
        | '\u{2008}'..='\u{200A}'
        | '\u{2028}'
        | '\u{2029}'
        | '\u{205F}'
        | '\u{3000}' => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// UAX#29 word segmentation: ASCII fast path with fallback windows
// ---------------------------------------------------------------------------

/// Word-break classes of the ASCII range (UAX#29 `WordBreakProperty`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wb {
    ALetter,
    Numeric,
    MidLetter,
    MidNumLet,
    MidNum,
    ExtendNumLet,
    SegSpace,
    Cr,
    Lf,
    Other,
}

const fn wb_class(b: u8) -> Wb {
    match b {
        b'a'..=b'z' | b'A'..=b'Z' => Wb::ALetter,
        b'0'..=b'9' => Wb::Numeric,
        b'\'' | b'.' => Wb::MidNumLet,
        b':' => Wb::MidLetter,
        b',' | b';' => Wb::MidNum,
        b'_' => Wb::ExtendNumLet,
        b' ' => Wb::SegSpace,
        b'\r' => Wb::Cr,
        b'\n' | 0x0B | 0x0C => Wb::Lf,
        _ => Wb::Other,
    }
}

/// Whether a segment boundary exists before `cur` (`None` for the classes
/// outside the 3-char window; an unknown side behaves as "no join", which is
/// exact whenever the caller restarts at a true boundary).
fn wb_breaks(prev2: Option<Wb>, prev1: Wb, cur: Wb, next: Option<Wb>) -> bool {
    !((cur == Wb::Lf && prev1 == Wb::Cr) // WB3: CR × LF
        || (cur == Wb::SegSpace && prev1 == Wb::SegSpace) // WB3d: spaces stay together
        || match cur {
            Wb::ALetter => {
                matches!(prev1, Wb::ALetter | Wb::Numeric | Wb::ExtendNumLet) // WB5/WB9/WB13b
                    || (matches!(prev1, Wb::MidLetter | Wb::MidNumLet)
                        && prev2 == Some(Wb::ALetter)) // WB7
            }
            Wb::Numeric => {
                matches!(prev1, Wb::ALetter | Wb::Numeric | Wb::ExtendNumLet) // WB8/WB10/WB13b
                    || (matches!(prev1, Wb::MidNum | Wb::MidNumLet)
                        && prev2 == Some(Wb::Numeric)) // WB12
            }
            Wb::MidLetter => prev1 == Wb::ALetter && next == Some(Wb::ALetter), // WB6
            Wb::MidNumLet => {
                (prev1 == Wb::ALetter && next == Some(Wb::ALetter)) // WB6
                    || (prev1 == Wb::Numeric && next == Some(Wb::Numeric)) // WB11
            }
            Wb::MidNum => prev1 == Wb::Numeric && next == Some(Wb::Numeric), // WB11
            Wb::ExtendNumLet => matches!(prev1, Wb::ALetter | Wb::Numeric | Wb::ExtendNumLet), // WB13a
            _ => false,
        })
}

/// Calls `emit` with every UAX#29 word segment of `text` (same segmentation as
/// `split_word_bounds`). ASCII runs go through the byte-level DFA; each
/// non-ASCII run is resolved with a fallback window over `split_word_bounds`.
fn for_each_word_segment(text: &str, emit: &mut dyn FnMut(&str)) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut seg_start = 0usize;
    let mut prev2: Option<Wb> = None;
    let mut prev1 = Wb::Other;
    let mut j = 0usize;
    while j < len {
        let b = bytes[j];
        // the decision at j consults the next byte; when that is non-ASCII the
        // decision belongs to the fallback window (WB6/WB7/WB11/WB12 may join
        // through it), so hand the pending segment over unresolved
        let seam = if b >= 0x80 {
            j
        } else {
            match bytes.get(j + 1) {
                Some(&nb) if nb >= 0x80 => j + 1,
                _ => usize::MAX,
            }
        };
        if seam != usize::MAX {
            seg_start = fallback_window(text, seg_start, seam, emit);
            if seg_start == len {
                break;
            }
            j = seg_start;
            prev2 = None;
            prev1 = Wb::Other;
            continue;
        }
        let cur = wb_class(b);
        let next = bytes.get(j + 1).map(|&nb| wb_class(nb));
        if j > seg_start && wb_breaks(prev2, prev1, cur, next) {
            emit(&text[seg_start..j]);
            seg_start = j;
        }
        prev2 = Some(prev1);
        prev1 = cur;
        j += 1;
    }
    if seg_start < len {
        emit(&text[seg_start..len]);
    }
}

/// Resolves the segmentation from `from` (a true boundary, before the
/// non-ASCII byte at `seam`) through a fallback window, emitting every segment
/// but the window-final one (whose end is undecided). Returns the resume
/// position: the start of that final segment, or the text end.
fn fallback_window(text: &str, from: usize, seam: usize, emit: &mut dyn FnMut(&str)) -> usize {
    let len = text.len();
    let text_ptr = text.as_ptr() as usize;
    let mut look = 16usize;
    loop {
        let end = text[seam..]
            .char_indices()
            .nth(look)
            .map_or(len, |(off, _)| seam + off);
        let win = &text[from..end];
        let starts: Vec<usize> = win
            .split_word_bounds()
            .map(|seg| seg.as_ptr() as usize - text_ptr)
            .collect();
        if end == len {
            // the window reaches the real text end: every decision is final
            for pair in starts.windows(2) {
                emit(&text[pair[0]..pair[1]]);
            }
            if let Some(&last) = starts.last() {
                emit(&text[last..len]);
            }
            return len;
        }
        // truncated window: a boundary is only decided for real when both its
        // char and the following one are inside the window (otherwise the
        // artificial eot breaks WB6/WB7/WB11/WB12 joins). Certainty shrinks
        // monotonically with position, so keep the last certain segment end.
        let mut jmax = None;
        for j in 0..starts.len().saturating_sub(1) {
            let p = starts[j + 1];
            let Some(c) = text[p..].chars().next() else {
                break;
            };
            if p + c.len_utf8() < end {
                jmax = Some(j);
            } else {
                break;
            }
        }
        if let Some(j) = jmax {
            for pair in starts[..j + 2].windows(2) {
                emit(&text[pair[0]..pair[1]]);
            }
            return starts[j + 1];
        }
        look = look.saturating_mul(2); // nothing emittable: widen the window
    }
}

/// Emits `token` (already lowercased if needed), split into `max_len`-char chunks, applying
/// stop words and accumulating position increments. Chunks repeat the token's offset span.
struct Emitter<'s, 'f> {
    sink: &'s mut dyn AnalyzerSink,
    stop_words: Option<&'f HashSet<String>>,
    max_len: usize,
    pending_inc: u32,
    start: u32,
    end: u32,
}

impl Emitter<'_, '_> {
    fn emit(&mut self, token: &str) {
        let mut rest = token;
        while !rest.is_empty() {
            let split = rest
                .char_indices()
                .nth(self.max_len)
                .map_or(rest.len(), |(i, _)| i);
            let (t, tail) = rest.split_at(split);
            rest = tail;
            self.pending_inc = self.pending_inc.saturating_add(1);
            if self.stop_words.is_some_and(|s| s.contains(t)) {
                continue;
            }
            self.sink.token(t, self.pending_inc, self.start, self.end);
            self.pending_inc = 0;
        }
    }
}

/// Lucene's `StandardAnalyzer`: UAX#29 words, lowercased, optional stop words.
#[derive(Clone, Debug)]
pub struct StandardAnalyzer {
    stop_words: HashSet<String>,
    max_token_length: usize,
}

impl Default for StandardAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardAnalyzer {
    /// No stop words, like Lucene's default `StandardAnalyzer`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stop_words: HashSet::new(),
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }
    pub fn with_stop_words<I, S>(words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            stop_words: words.into_iter().map(Into::into).collect(),
            ..Self::new()
        }
    }
    /// `StandardAnalyzer` with `ENGLISH_STOP_WORDS`.
    #[must_use]
    pub fn english() -> Self {
        Self::with_stop_words(ENGLISH_STOP_WORDS.iter().copied())
    }
    /// Tokens longer than `n` chars are split into chunks of `n` (values below 1 count as 1).
    #[must_use]
    pub fn max_token_length(mut self, n: usize) -> Self {
        self.max_token_length = n.max(1);
        self
    }
}

impl Analyzer for StandardAnalyzer {
    fn analyze(&self, _field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        let mut e = Emitter {
            sink,
            stop_words: (!self.stop_words.is_empty()).then_some(&self.stop_words),
            max_len: self.max_token_length,
            pending_inc: 0,
            start: 0,
            end: 0,
        };
        let mut buf = String::new();
        let mut at = 0usize;
        {
            let e = &mut e;
            let buf = &mut buf;
            for_each_word_segment(text, &mut |word: &str| {
                let start = at;
                at += word.len();
                // one pass: lowercase into `buf`, watching for an alphanumeric
                buf.clear();
                let mut alnum = false;
                for c in word.chars() {
                    alnum |= c.is_alphanumeric();
                    push_lowercase(buf, c);
                }
                if !alnum {
                    return;
                }
                e.start = u32::try_from(start).unwrap_or(u32::MAX);
                e.end = u32::try_from(at).unwrap_or(u32::MAX);
                e.emit(buf);
            });
        }
    }
}

/// Lucene's `WhitespaceAnalyzer`: splits on Java whitespace, no lowercasing.
#[derive(Clone, Debug, Default)]
pub struct WhitespaceAnalyzer;

impl Analyzer for WhitespaceAnalyzer {
    fn analyze(&self, _field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        let mut e = Emitter {
            sink,
            stop_words: None,
            max_len: DEFAULT_MAX_TOKEN_LENGTH,
            pending_inc: 0,
            start: 0,
            end: 0,
        };
        for (start, t) in split_java_ws(text) {
            e.start = u32::try_from(start).unwrap_or(u32::MAX);
            e.end = e.start + u32::try_from(t.len()).unwrap_or(u32::MAX);
            e.emit(t);
        }
    }
}

/// ASCII whitespace bytes per [`java_is_whitespace`] (every Unicode
/// whitespace character's UTF-8 bytes are all >= 0x80, so the byte table
/// answers exactly the ASCII subset inline).
const fn is_ascii_java_ws(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | 0x1C..=0x1F | b' ')
}

/// Splits on [`java_is_whitespace`], yielding each token's byte start and
/// text. Scans bytes: ASCII bytes resolve from the table inline (this is the
/// overwhelming majority even inside Unicode text — UTF-8 encodes every
/// whitespace character above U+007F with all bytes >= 0x80), and only a
/// non-ASCII lead byte decodes the actual character against
/// [`java_is_whitespace`]. Correct for every corpus.
fn split_java_ws(text: &str) -> impl Iterator<Item = (usize, &str)> {
    ByteSplit {
        text,
        bytes: text.as_bytes(),
        pos: 0,
    }
}

struct ByteSplit<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Iterator for ByteSplit<'a> {
    type Item = (usize, &'a str);
    #[allow(clippy::indexing_slicing)] // every read is bounds-checked by the loop condition
    fn next(&mut self) -> Option<Self::Item> {
        // skip one whitespace run
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b < 0x80 {
                if !is_ascii_java_ws(b) {
                    break;
                }
                self.pos += 1;
            } else {
                // decode the character; a valid &str slice never yields an
                // undecodable byte
                let c = self.text[self.pos..].chars().next()?;
                if !java_is_whitespace(c) {
                    break;
                }
                self.pos += c.len_utf8();
            }
        }
        if self.pos >= self.bytes.len() {
            return None;
        }
        // take one non-whitespace run
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b < 0x80 {
                if is_ascii_java_ws(b) {
                    break;
                }
                self.pos += 1;
            } else {
                let c = self.text[self.pos..].chars().next()?;
                if java_is_whitespace(c) {
                    break; // leave pos on the boundary for the next skip run
                }
                self.pos += c.len_utf8();
            }
        }
        Some((start, &self.text[start..self.pos]))
    }
}

/// Lucene's `SimpleAnalyzer`: maximal runs of letters, lowercased.
#[derive(Clone, Debug, Default)]
pub struct SimpleAnalyzer;

impl Analyzer for SimpleAnalyzer {
    fn analyze(&self, _field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        let mut e = Emitter {
            sink,
            stop_words: None,
            max_len: DEFAULT_MAX_TOKEN_LENGTH,
            pending_inc: 0,
            start: 0,
            end: 0,
        };
        let mut buf = String::new();
        let mut run_start = 0usize;
        for (i, c) in text.char_indices() {
            if c.is_alphabetic() {
                if buf.is_empty() {
                    run_start = i;
                }
                push_lowercase(&mut buf, c);
            } else if !buf.is_empty() {
                e.start = u32::try_from(run_start).unwrap_or(u32::MAX);
                e.end = u32::try_from(i).unwrap_or(u32::MAX);
                e.emit(&buf);
                buf.clear();
            }
        }
        if !buf.is_empty() {
            e.start = u32::try_from(run_start).unwrap_or(u32::MAX);
            e.end = u32::try_from(text.len()).unwrap_or(u32::MAX);
            e.emit(&buf);
        }
    }
}

/// Lucene's `KeywordAnalyzer`: the whole value is one token.
#[derive(Clone, Debug, Default)]
pub struct KeywordAnalyzer;

impl Analyzer for KeywordAnalyzer {
    fn analyze(&self, _field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        if !text.is_empty() {
            sink.token(text, 1, 0, u32::try_from(text.len()).unwrap_or(u32::MAX));
        }
    }
}

/// Lucene's `PerFieldAnalyzerWrapper`.
pub struct PerFieldAnalyzer {
    default: Arc<dyn Analyzer>,
    fields: HashMap<String, Arc<dyn Analyzer>>,
}

impl PerFieldAnalyzer {
    pub fn new(default: impl Analyzer + 'static) -> Self {
        Self {
            default: Arc::new(default),
            fields: HashMap::new(),
        }
    }
    #[must_use]
    pub fn field(mut self, name: impl Into<String>, analyzer: impl Analyzer + 'static) -> Self {
        self.fields.insert(name.into(), Arc::new(analyzer));
        self
    }
}

impl Analyzer for PerFieldAnalyzer {
    fn analyze(&self, field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        self.fields
            .get(field)
            .unwrap_or(&self.default)
            .analyze(field, text, sink);
    }
}

/// Collects `(term, position)` pairs; positions start at 0.
pub fn tokenize(analyzer: &dyn Analyzer, field: &str, text: &str) -> Vec<(String, u32)> {
    tokenize_offsets(analyzer, field, text)
        .into_iter()
        .map(|(t, p, _, _)| (t, p))
        .collect()
}

/// Collects `(term, position, start_offset, end_offset)`; positions start at 0 and offsets
/// are byte spans into `text`.
pub fn tokenize_offsets(
    analyzer: &dyn Analyzer,
    field: &str,
    text: &str,
) -> Vec<(String, u32, u32, u32)> {
    struct Collector<'a> {
        out: &'a mut Vec<(String, u32, u32, u32)>,
        next: u32,
    }
    impl AnalyzerSink for Collector<'_> {
        fn token(&mut self, t: &str, inc: u32, start: u32, end: u32) {
            let pos = self.next.saturating_add(inc).saturating_sub(1);
            self.out.push((t.to_string(), pos, start, end));
            self.next = pos.saturating_add(1);
        }
    }

    let mut out = Vec::new();
    let mut sink = Collector {
        out: &mut out,
        next: 0, // position of the next token with increment 1
    };
    analyzer.analyze(field, text, &mut sink);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(a: &dyn Analyzer, s: &str) -> Vec<(String, u32)> {
        tokenize(a, "f", s)
    }

    #[test]
    fn word_segment_matches_split_word_bounds() {
        // the ASCII DFA and its fallback windows must reproduce
        // `split_word_bounds` exactly: targeted seams plus a seeded sweep
        let cases = [
            "a.b",
            "1.2",
            "u.s.a",
            "can't",
            "1'2",
            "a'b'c",
            "a''b",
            "1,2,3",
            "1;2;3",
            "a:b:c",
            "1:2:3",
            "x_a_b",
            "_x",
            "x_",
            "a\r\nb",
            "\r\n",
            "\r",
            "\n\n",
            "ab\u{e9}",
            "ab'\u{e9}",
            "3,14\u{2019}x",
            "\u{2019}\u{2019}",
            "a\u{2019}\u{e9}",
            "\u{6771}\u{4eac}",
            "\u{1f389}\u{1f389}",
            "a\u{1f389}b",
            "don\u{2019}t.",
            "x.\u{e9}y",
            "42\u{e9}7",
            "",
            "a",
            ".",
        ];
        for case in cases {
            let mut fast = Vec::new();
            for_each_word_segment(case, &mut |seg| fast.push(seg.to_string()));
            let slow: Vec<&str> = case.split_word_bounds().collect();
            assert_eq!(fast, slow, "case {case:?}");
        }
        // seeded sweep over a seam-heavy alphabet
        let alphabet: Vec<&str> = [
            "a",
            "B",
            "7",
            ".",
            "'",
            ":",
            ",",
            ";",
            "_",
            "\r",
            "\n",
            " ",
            "-",
            "\u{e9}",
            "\u{2019}",
            "\u{4e9c}",
            "\u{1f389}",
            "\u{10f}",
        ]
        .to_vec();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let n = (next() % 37) as usize;
            let mut s = String::new();
            for _ in 0..n {
                s.push_str(alphabet[(next() % alphabet.len() as u64) as usize]);
            }
            let mut fast = Vec::new();
            for_each_word_segment(&s, &mut |seg| fast.push(seg.to_string()));
            let slow: Vec<&str> = s.split_word_bounds().collect();
            assert_eq!(fast, slow, "input {s:?}");
        }
    }

    #[test]
    #[allow(clippy::mut_mut)] // the closure-sink adapter is `impl AnalyzerSink for &mut F`
    fn analyzer_builders_and_sink_adapters() {
        // stop words remove tokens; later tokens shift position by the gaps
        let a = StandardAnalyzer::with_stop_words(["the", "of"]);
        assert_eq!(
            terms(&a, "the cat of the dog"),
            [("cat".to_string(), 1u32), ("dog".to_string(), 4u32)]
        );
        // the english preset ships Lucene's ENGLISH_STOP_WORDS
        let e = StandardAnalyzer::english();
        assert_eq!(
            terms(&e, "the quick fox"),
            [("quick".to_string(), 1), ("fox".to_string(), 2)]
        );
        // over-length tokens split into chunks of `n` at successive positions
        let m = StandardAnalyzer::new().max_token_length(3);
        assert_eq!(
            terms(&m, "abcdefgh"),
            [
                ("abc".to_string(), 0),
                ("def".to_string(), 1),
                ("gh".to_string(), 2)
            ]
        );
        // an `Arc<T>` analyzer works like the plain one, driven through the
        // closure-sink adapter
        let arc = std::sync::Arc::new(StandardAnalyzer::new());
        let mut got: Vec<(String, u32)> = Vec::new();
        let mut sink = |t: &str, inc: u32, _s: u32, _e: u32| {
            got.push((t.to_string(), inc));
        };
        arc.analyze("f", "a b", &mut &mut sink);
        assert_eq!(got, [("a".to_string(), 1), ("b".to_string(), 1)]);
    }

    #[test]
    fn fallback_widens_when_one_segment_spans_the_window() {
        // a run of non-ASCII letters: every 16-char window is a single
        // segment, forcing the widen-and-retry path
        let text = format!("{}!", "\u{e9}".repeat(20));
        let mut got = Vec::new();
        for_each_word_segment(&text, &mut |seg| got.push(seg.to_string()));
        let slow: Vec<&str> = text.split_word_bounds().collect();
        assert_eq!(got, slow);
    }

    #[test]
    fn standard_uax29() {
        let t: Vec<String> = terms(
            &StandardAnalyzer::new(),
            "The U.S.A. can't wi-fi 3.14 Ünïcode İstanbul, 東京",
        )
        .into_iter()
        .map(|x| x.0)
        .collect();
        assert_eq!(
            t,
            [
                "the",
                "u.s.a",
                "can't",
                "wi",
                "fi",
                "3.14",
                "ünïcode",
                "istanbul",
                "東",
                "京"
            ]
        );
    }

    #[test]
    fn stop_words_leave_position_gaps() {
        let t = terms(&StandardAnalyzer::english(), "the quick and the dead");
        assert_eq!(t, [("quick".to_string(), 1), ("dead".to_string(), 4)]);
    }

    #[test]
    fn long_tokens_are_split() {
        let long = "x".repeat(600);
        let t = terms(&WhitespaceAnalyzer, &long);
        assert_eq!(
            t.iter().map(|x| x.0.len()).collect::<Vec<_>>(),
            [255, 255, 90]
        );
        assert_eq!(t.iter().map(|x| x.1).collect::<Vec<_>>(), [0, 1, 2]);
    }

    /// The byte-scanning splitter must treat Unicode whitespace (all UTF-8
    /// bytes >= 0x80) as boundaries and keep multi-byte non-whitespace
    /// characters inside tokens — one path for every corpus.
    #[test]
    fn whitespace_splitter_is_unicode_correct() {
        let t: Vec<String> = terms(
            &WhitespaceAnalyzer,
            "déjà\u{2003}vu\u{00A0}kept 東京\tتقرير\u{202F}x\u{1680}y\u{0009}\u{85}\u{3000}z",
        )
        .into_iter()
        .map(|x| x.0)
        .collect();
        // U+202F and U+00A0 are no-break (NOT java whitespace, tokens glue);
        // U+1680, U+3000 and U+0085 ARE boundaries
        assert_eq!(
            t,
            ["déjà", "vu\u{00A0}kept", "東京", "تقرير\u{202F}x", "y", "z"]
        );
    }

    #[test]
    fn whitespace_is_java_whitespace() {
        let t: Vec<String> = terms(&WhitespaceAnalyzer, "a\u{00A0}b c\td")
            .into_iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(t, ["a\u{00A0}b", "c", "d"]);
    }

    #[test]
    fn simple_and_keyword() {
        let t: Vec<String> = terms(&SimpleAnalyzer, "Hello, World42x")
            .into_iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(t, ["hello", "world", "x"]);
        assert_eq!(
            terms(&KeywordAnalyzer, "New York"),
            [("New York".to_string(), 0)]
        );
    }
}
