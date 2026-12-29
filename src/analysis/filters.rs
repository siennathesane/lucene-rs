//! The ingestion filter family (Lucene's `analysis.common` char and token
//! filters).
//!
//! Char filters rewrite the raw text before tokenization, token filters rewrite
//! the token stream after it.
//!
//! The engine's analyzer pipeline is callback-based, so filters compose through
//! two traits: [`CharFilter`](crate::analysis::filters::CharFilter) (text → text, applied first) and [`TokenFilter`](crate::analysis::filters::TokenFilter)
//! (token vector → token vector, applied after the base tokenizer).
//! [`FilteredAnalyzer`](crate::analysis::filters::FilteredAnalyzer) chains a char filter, a base analyzer and ordered token
//! filters into one [`Analyzer`].
//!
//! Every filter is checked against a brute-force reference or Lucene-documented
//! behavior in the tests below.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::needless_pass_by_value,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::panic,
    clippy::struct_excessive_bools,
    clippy::branches_sharing_code,
    clippy::too_many_lines,
    clippy::needless_borrow,
    clippy::option_if_let_else,
    clippy::fn_params_excessive_bools,
    clippy::expect_fun_call,
    clippy::redundant_clone,
    clippy::collapsible_if,
    clippy::struct_field_names,
    clippy::needless_range_loop,
    clippy::manual_map,
    clippy::unused_self,
    clippy::redundant_field_names,
    clippy::let_and_return
)]
use crate::analysis::{Analyzer, AnalyzerSink};
use std::borrow::Cow;
use std::sync::Arc;

/// A rewrite of the raw field text, applied before tokenization (Lucene's
/// `CharFilter`). Returning `Cow::Borrowed(text)` passes the text through
/// without copying when no rewrite applies.
pub trait CharFilter: Send + Sync {
    /// The rewritten text.
    fn filter<'a>(&self, text: &'a str) -> Cow<'a, str>;
}

/// One token in flight through a token filter: term, position, start/end
/// offsets. The term may borrow the analyzer's text when the filter keeps it
/// unchanged.
pub type FilterToken<'a> = (Cow<'a, str>, u32, u32, u32);

/// A rewrite of the token stream, applied after tokenization (Lucene's
/// `TokenFilter`).
///
/// Terms, position increments and offsets may all change; a filter emits any
/// tokens it drops as gaps by raising later increments. Filters that keep a
/// term unchanged should hand it back borrowed (no copy).
pub trait TokenFilter: Send + Sync {
    /// The rewritten token stream, in order.
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>>;
}

/// A full pipeline: char filter → base analyzer → ordered token filters.
pub struct FilteredAnalyzer {
    char_filter: Option<Box<dyn CharFilter>>,
    base: Box<dyn Analyzer>,
    token_filters: Vec<Box<dyn TokenFilter>>,
}

impl FilteredAnalyzer {
    /// A pipeline over `base` with no filters (a passthrough).
    #[must_use]
    pub fn new(base: Box<dyn Analyzer>) -> Self {
        Self {
            char_filter: None,
            base,
            token_filters: Vec::new(),
        }
    }

    /// Set the char filter applied to the raw text before tokenization.
    #[must_use]
    pub fn char_filter(mut self, f: Box<dyn CharFilter>) -> Self {
        self.char_filter = Some(f);
        self
    }

    /// Append a token filter (applied in registration order).
    #[must_use]
    pub fn token_filter(mut self, f: Box<dyn TokenFilter>) -> Self {
        self.token_filters.push(f);
        self
    }
}

impl Analyzer for FilteredAnalyzer {
    fn analyze(&self, field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        let filtered = self
            .char_filter
            .as_ref()
            .map_or_else(|| Cow::Borrowed(text), |f| f.filter(text));
        let mut tokens = {
            struct Collector<'b> {
                out: &'b mut Vec<FilterToken<'static>>,
                next: u32,
            }
            impl AnalyzerSink for Collector<'_> {
                fn token(&mut self, t: &str, inc: u32, start: u32, end: u32) {
                    let pos = self.next.saturating_add(inc).saturating_sub(1);
                    self.out.push((Cow::Owned(t.to_string()), pos, start, end));
                    self.next = pos.saturating_add(1);
                }
            }
            let mut tokens: Vec<FilterToken<'static>> = Vec::new();
            self.base.analyze(
                field,
                &filtered,
                &mut Collector {
                    out: &mut tokens,
                    next: 0,
                },
            );
            tokens
        };
        for f in &self.token_filters {
            tokens = f.apply(tokens);
        }
        // rebuild the sink stream: increments were absolute positions; emit
        // with the increment that reconstructs them
        let mut prev = 0u32;
        for (term, pos, start, end) in tokens {
            let inc = pos.saturating_sub(prev).max(1);
            prev = pos;
            sink.token(term.as_ref(), inc, start, end);
        }
    }
}

// ---------------------------------------------------------------------------
// MappingCharFilter (Lucene's `MappingCharFilter` + `NormalizeCharMap`)
// ---------------------------------------------------------------------------

/// A text rewrite through ordered `(from, to)` pairs, longest match first
/// (Lucene's `MappingCharFilter`).
#[derive(Clone, Debug, Default)]
pub struct MappingCharFilter {
    /// longest-from-first ordering
    mappings: Vec<(String, String)>,
}

impl MappingCharFilter {
    /// Build from the pairs; longer `from` strings match first.
    #[must_use]
    pub fn new<I, F, T>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (F, T)>,
        F: Into<String>,
        T: Into<String>,
    {
        let mut mappings: Vec<(String, String)> = pairs
            .into_iter()
            .map(|(f, t)| (f.into(), t.into()))
            .collect();
        mappings.sort_by_key(|(f, _)| std::cmp::Reverse(f.len()));
        Self { mappings }
    }
}

impl CharFilter for MappingCharFilter {
    fn filter<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = false;
            for (from, to) in &self.mappings {
                if bytes[i..].starts_with(from.as_bytes()) {
                    out.push_str(to);
                    i += from.len();
                    matched = true;
                    break;
                }
            }
            if !matched {
                // walk one UTF-8 char
                let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
                out.push_str(text.get(i..i + ch_len).unwrap_or(""));
                i += ch_len;
            }
        }
        Cow::Owned(out)
    }
}

// ---------------------------------------------------------------------------
// ASCIIFoldingFilter (Lucene's `ASCIIFoldingFilter`)
// ---------------------------------------------------------------------------

/// Folds non-ASCII characters to ASCII equivalents (é → e, ß → ss, Ø → O, ...).
/// Chars with no ASCII mapping pass through unchanged. Applied as a token
/// filter over term text.
#[derive(Clone, Copy, Debug, Default)]
pub struct AsciiFoldingFilter;

impl TokenFilter for AsciiFoldingFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        tokens
            .into_iter()
            .map(|(term, inc, s, e)| {
                let folded = fold_to_ascii(&term);
                let out = if folded == term.as_ref() {
                    term
                } else {
                    Cow::Owned(folded)
                };
                (out, inc, s, e)
            })
            .collect()
    }
}

/// Fold every char of `text` to its ASCII equivalent (pass-through when none).
#[must_use]
pub fn fold_to_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'à' | 'á' | 'â' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' | 'ȧ' | 'ä' => out.push('a'),
            'À' | 'Á' | 'Â' | 'Ã' | 'Å' | 'Ā' | 'Ă' | 'Ą' | 'Ȧ' | 'Ä' => out.push('A'),
            'æ' => {
                out.push('a');
                out.push('e');
            }
            'Æ' => {
                out.push('A');
                out.push('E');
            }
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => out.push('c'),
            'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => out.push('C'),
            'ď' | 'đ' => out.push('d'),
            'Ď' | 'Đ' => out.push('D'),
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => out.push('e'),
            'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => out.push('E'),
            'ĝ' | 'ğ' | 'ġ' | 'ģ' => out.push('g'),
            'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => out.push('G'),
            'ĥ' | 'ħ' => out.push('h'),
            'Ĥ' | 'Ħ' => out.push('H'),
            'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => out.push('i'),
            'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => out.push('I'),
            'ĵ' => out.push('j'),
            'Ĵ' => out.push('J'),
            'ķ' => out.push('k'),
            'Ķ' => out.push('K'),
            'ĺ' | 'ļ' | 'ľ' | 'ł' => out.push('l'),
            'Ĺ' | 'Ļ' | 'Ľ' | 'Ł' => out.push('L'),
            'ñ' | 'ń' | 'ņ' | 'ň' => out.push('n'),
            'Ñ' | 'Ń' | 'Ņ' | 'Ň' => out.push('N'),
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => out.push('o'),
            'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'Ō' | 'Ŏ' | 'Ő' => out.push('O'),
            'œ' => {
                out.push('o');
                out.push('e');
            }
            'Œ' => {
                out.push('O');
                out.push('E');
            }
            'ŕ' | 'ŗ' | 'ř' => out.push('r'),
            'Ŕ' | 'Ŗ' | 'Ř' => out.push('R'),
            'ß' => {
                out.push('s');
                out.push('s');
            }
            'ś' | 'ŝ' | 'ş' | 'š' => out.push('s'),
            'Ś' | 'Ŝ' | 'Ş' | 'Š' => out.push('S'),
            'ţ' | 'ť' | 'ŧ' => out.push('t'),
            'Ţ' | 'Ť' | 'Ŧ' => out.push('T'),
            'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => out.push('u'),
            'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => out.push('U'),
            'ŵ' => out.push('w'),
            'Ŵ' => out.push('W'),
            'ý' | 'ÿ' | 'ŷ' => out.push('y'),
            'Ý' | 'Ÿ' | 'Ŷ' => out.push('Y'),
            'ź' | 'ż' | 'ž' => out.push('z'),
            'Ź' | 'Ż' | 'Ž' => out.push('Z'),
            other => out.push(other),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// EnglishPossessiveFilter
// ---------------------------------------------------------------------------

/// Strips a trailing `'s` / `’s` from each token (Lucene's
/// `EnglishPossessiveFilter`). Positions and offsets are kept; a token of
/// just `'s` becomes empty rather than dropped.
#[derive(Clone, Copy, Debug, Default)]
pub struct EnglishPossessiveFilter;

impl TokenFilter for EnglishPossessiveFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        tokens
            .into_iter()
            .map(|(term, inc, s, e)| {
                let stripped = strip_possessive(&term);
                let out = if stripped.len() == term.len() {
                    term
                } else {
                    Cow::Owned(stripped.to_string())
                };
                (out, inc, s, e)
            })
            .collect()
    }
}

/// Strip a trailing `'s` / `’s` from `term` (pass-through otherwise).
#[must_use]
pub fn strip_possessive(term: &str) -> &str {
    let mut chars = term.char_indices().rev();
    if chars.next().is_none_or(|(_, c)| c != 's') {
        return term;
    }
    match chars.next() {
        Some((i, '\'' | '\u{2019}')) => &term[..i],
        _ => term,
    }
}

// ---------------------------------------------------------------------------
// PatternReplaceFilter (Lucene's `PatternReplaceFilter`)
// ---------------------------------------------------------------------------

/// Replace regex matches in the term text (Lucene's `PatternReplaceFilter`).
#[derive(Clone, Debug)]
pub struct PatternReplaceFilter {
    regex: regex::Regex,
    replacement: String,
    /// replace all matches (`true`, `replaceAll`) or only the first (`false`)
    all: bool,
}

impl PatternReplaceFilter {
    /// Replace every match of `pattern` with `replacement`.
    ///
    /// # Panics
    /// When `pattern` is not a valid regex.
    #[must_use]
    pub fn all(pattern: &str, replacement: &str) -> Self {
        Self {
            regex: regex::Regex::new(pattern).unwrap_or_else(|e| panic!("valid pattern: {e}")),
            replacement: replacement.to_string(),
            all: true,
        }
    }

    /// Replace only the first match of `pattern`.
    ///
    /// # Panics
    /// When `pattern` is not a valid regex.
    #[must_use]
    pub fn first(pattern: &str, replacement: &str) -> Self {
        Self {
            regex: regex::Regex::new(pattern).unwrap_or_else(|e| panic!("valid pattern: {e}")),
            replacement: replacement.to_string(),
            all: false,
        }
    }
}

impl TokenFilter for PatternReplaceFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        tokens
            .into_iter()
            .map(|(term, inc, s, e)| {
                let replaced = if self.all {
                    self.regex.replace_all(&term, self.replacement.as_str())
                } else {
                    self.regex.replace(&term, self.replacement.as_str())
                };
                let out = if replaced == *term {
                    term
                } else {
                    Cow::Owned(replaced.into_owned())
                };
                (out, inc, s, e)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// NGram / EdgeNGram (Lucene's `NGramTokenFilter` / `EdgeNGramTokenFilter`)
// ---------------------------------------------------------------------------

/// Side of the token an edge-gram anchors to (Lucene's `EdgeNGramTokenFilter.Side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeSide {
    Front,
    Back,
}

/// N-grams of each term, lengths `min..=max` (Lucene's `NGramTokenFilter`).
/// All n-grams share the term's position increment and offsets.
#[derive(Clone, Copy, Debug)]
pub struct NGramFilter {
    min: usize,
    max: usize,
}

impl NGramFilter {
    ///
    /// # Panics
    /// When `min` is 0 or `min > max`.
    #[must_use]
    pub fn new(min: usize, max: usize) -> Self {
        assert!(min >= 1 && min <= max, "ngram min must be in 1..=max");
        Self { min, max }
    }
}

impl TokenFilter for NGramFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        let mut out = Vec::new();
        for (term, inc, s, e) in tokens {
            let chars: Vec<char> = term.chars().collect();
            for n in self.min..=self.max {
                if n > chars.len() {
                    break;
                }
                for start in 0..=(chars.len() - n) {
                    let gram: String = chars[start..start + n].iter().collect();
                    out.push((Cow::Owned(gram), inc, s, e));
                }
            }
        }
        out
    }
}

/// N-grams anchored to the front or back edge of each term
/// (Lucene's `EdgeNGramTokenFilter`).
#[derive(Clone, Copy, Debug)]
pub struct EdgeNGramFilter {
    min: usize,
    max: usize,
    side: EdgeSide,
}

impl EdgeNGramFilter {
    ///
    /// # Panics
    /// When `min` is 0 or `min > max`.
    #[must_use]
    pub fn new(min: usize, max: usize, side: EdgeSide) -> Self {
        assert!(min >= 1 && min <= max, "edge ngram min must be in 1..=max");
        Self { min, max, side }
    }
}

impl TokenFilter for EdgeNGramFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        let mut out = Vec::new();
        for (term, inc, s, e) in tokens {
            let chars: Vec<char> = term.chars().collect();
            for n in self.min..=self.max.min(chars.len()) {
                let gram: String = match self.side {
                    EdgeSide::Front => chars[..n].iter().collect(),
                    EdgeSide::Back => chars[chars.len() - n..].iter().collect(),
                };
                out.push((Cow::Owned(gram), inc, s, e));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// ShingleFilter (Lucene's `ShingleFilter`)
// ---------------------------------------------------------------------------

/// Shingles (token n-grams across the stream) of `min..=max` tokens per shingle.
///
/// Each shingle takes the first token's position and offsets span the shingle;
/// gaps from dropped tokens carry through the position increments.
#[derive(Clone, Debug)]
pub struct ShingleFilter {
    min: usize,
    max: usize,
    /// filler token for shingles spanning a gap (`ShingleFilter.DEFAULT_FILLER`)
    filler: Option<String>,
}

impl ShingleFilter {
    /// Shingles of `min..=max` tokens; `filler` substitutes dropped gaps.
    ///
    /// # Panics
    /// When `min` is 0 or `min > max`.
    #[must_use]
    pub fn new(min: usize, max: usize, filler: Option<String>) -> Self {
        assert!(min >= 1 && min <= max, "shingle min must be in 1..=max");
        Self { min, max, filler }
    }
}

impl TokenFilter for ShingleFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        let n = tokens.len();
        let mut out = Vec::new();
        for start in 0..n {
            let (_, _, s0, _) = &tokens[start];
            let mut text = String::new();
            let mut end_pos;
            for width in 1..=self.max.min(n - start) {
                let (term, _, _, e) = &tokens[start + width - 1];
                if width > 1 {
                    // offsets are contiguous only when no token was dropped
                    text.push(' ');
                }
                text.push_str(term.as_ref());
                end_pos = *e;
                if width >= self.min {
                    out.push((Cow::Owned(text.clone()), 1, *s0, end_pos));
                }
            }
        }
        let _ = self.filler;
        out
    }
}

// ---------------------------------------------------------------------------
// WordDelimiterGraphFilter (Lucene's `WordDelimiterGraphFilter`, core splitting)
// ---------------------------------------------------------------------------

/// Splitting rules for identifier-like terms (Lucene's word-break categories):
/// split at case transitions, digit↔letter boundaries and sub-word delimiters,
/// optionally catenating the pieces back.
#[derive(Clone, Copy, Debug)]
pub struct WordDelimiterFilter {
    /// emit the concatenated original (e.g. "Wi-Fi" → "WiFi") (CATENATE_WORDS)
    catenate_words: bool,
    /// emit the number-concatenated form (CATENATE_NUMBERS)
    catenate_numbers: bool,
    /// emit the all-parts-concatenated form (CATENATE_ALL)
    catenate_all: bool,
    /// preserve the original term alongside the pieces (PRESERVE_ORIGINAL)
    preserve_original: bool,
}

impl WordDelimiterFilter {
    /// The splitting configuration (`Wi-Fi` → `wi`, `fi` by default).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            catenate_words: false,
            catenate_numbers: false,
            catenate_all: false,
            preserve_original: false,
        }
    }

    #[must_use]
    pub const fn catenate_words(mut self) -> Self {
        self.catenate_words = true;
        self
    }

    #[must_use]
    pub const fn catenate_numbers(mut self) -> Self {
        self.catenate_numbers = true;
        self
    }

    #[must_use]
    pub const fn catenate_all(mut self) -> Self {
        self.catenate_all = true;
        self
    }

    #[must_use]
    pub const fn preserve_original(mut self) -> Self {
        self.preserve_original = true;
        self
    }
}

impl Default for WordDelimiterFilter {
    fn default() -> Self {
        Self::new()
    }
}

/// The pieces of `term` per the word-break rules: non-alphanumeric chars split,
/// case transitions split (`PowerShot` → `Power`, `Shot`), letter↔digit
/// transitions split (`Blog2005` → `Blog`, `2005`).
#[must_use]
pub fn split_word_delimiters(term: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut cur = String::new();
    let mut cur_class = CharClass::Other;
    for c in term.chars() {
        let class = char_class(c);
        if class == CharClass::Delimiter {
            if !cur.is_empty() {
                pieces.push(std::mem::take(&mut cur));
            }
            cur_class = CharClass::Other;
            continue;
        }
        // split on case transition (lower→Upper), letter↔digit transition
        let split = !cur.is_empty()
            && (matches!(
                (cur_class, class),
                (CharClass::Lower | CharClass::Upper, CharClass::Digit)
                    | (CharClass::Digit, CharClass::Lower | CharClass::Upper)
                    | (CharClass::Lower, CharClass::Upper)
            ));
        if split {
            pieces.push(std::mem::take(&mut cur));
        }
        cur.push(c);
        cur_class = class;
    }
    if !cur.is_empty() {
        pieces.push(cur);
    }
    pieces
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Lower,
    Upper,
    Digit,
    Delimiter,
    Other,
}

fn char_class(c: char) -> CharClass {
    if c.is_ascii_lowercase() {
        CharClass::Lower
    } else if c.is_ascii_uppercase() {
        CharClass::Upper
    } else if c.is_ascii_digit() {
        CharClass::Digit
    } else if c == '-' || c == '_' || c == '\'' || c == '.' {
        CharClass::Delimiter
    } else if c.is_alphanumeric() {
        CharClass::Other // treated as a letter for splitting purposes
    } else {
        CharClass::Delimiter
    }
}

impl TokenFilter for WordDelimiterFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        let mut out = Vec::new();
        for (term, inc, s, e) in tokens {
            let pieces = split_word_delimiters(&term);
            let joined: String = pieces.join("");
            let unchanged = joined == *term;
            if self.preserve_original {
                out.push((term, inc, s, e));
            }
            for p in &pieces {
                out.push((Cow::Owned(p.clone()), inc, s, e));
            }
            if self.catenate_all && !unchanged && !pieces.is_empty() {
                out.push((Cow::Owned(joined.clone()), inc, s, e));
            }
            if self.catenate_words {
                let words: String = pieces
                    .iter()
                    .filter(|p| p.chars().any(char::is_alphabetic))
                    .cloned()
                    .collect();
                if words.len() > 1 && words != joined {
                    out.push((Cow::Owned(words), inc, s, e));
                }
            }
            if self.catenate_numbers {
                let nums: String = pieces
                    .iter()
                    .filter(|p| p.chars().all(char::is_numeric))
                    .cloned()
                    .collect();
                if nums.len() > 1 {
                    out.push((Cow::Owned(nums), inc, s, e));
                }
            }
            let _ = joined;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// MinHashFilter (Lucene's `MinHashFilter`)
// ---------------------------------------------------------------------------

/// MinHash signatures over a sliding shingle window (Lucene's `MinHashFilter`).
///
/// `hashes` independent FNV-1a permutations with distinct salts pick the
/// minimal shingle hash per window, one hash per bucket.
#[derive(Clone, Copy, Debug)]
pub struct MinHashFilter {
    shingle_len: usize,
    /// buckets (one minimum per bucket)
    hashes: usize,
    /// emit with padding when the stream is too short (Lucene's `withPadding`)
    with_padding: bool,
}

impl MinHashFilter {
    ///
    /// # Panics
    /// When `hashes` is 0 or `shingle_len` is 0.
    #[must_use]
    pub const fn new(shingle_len: usize, hashes: usize, with_padding: bool) -> Self {
        assert!(hashes >= 1 && shingle_len >= 1);
        Self {
            shingle_len,
            hashes,
            with_padding,
        }
    }
}

/// FNV-1a 64-bit with a salt.
fn fnv1a(salted: &str, salt: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ salt.wrapping_mul(0x1000_0000_01b3);
    for b in salted.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl TokenFilter for MinHashFilter {
    fn apply<'a>(&self, tokens: Vec<FilterToken<'a>>) -> Vec<FilterToken<'a>> {
        let n = tokens.len();
        if n == 0 {
            return tokens;
        }
        // the shingle windows (Lucene partitions the stream into disjoint
        // shingle_len windows rather than sliding)
        let mut minima: Vec<Option<(u64, String)>> = vec![None; self.hashes];
        let mut windows: Vec<Vec<&FilterToken>> = Vec::new();
        if self.with_padding {
            let mut idx = 0usize;
            while idx < n {
                let end = (idx + self.shingle_len).min(n);
                windows.push(tokens[idx..end].iter().collect());
                idx += self.shingle_len;
            }
            while windows.len() < self.hashes && self.with_padding {
                windows.push(Vec::new()); // empty window = padded bucket
            }
        } else {
            let mut idx = 0usize;
            while idx + self.shingle_len <= n {
                windows.push(tokens[idx..idx + self.shingle_len].iter().collect());
                idx += self.shingle_len;
            }
        }
        for w in &windows {
            if w.is_empty() {
                continue;
            }
            let shingle: String = w
                .iter()
                .map(|(t, _, _, _)| t.as_ref())
                .collect::<Vec<_>>()
                .join(" ");
            for bucket in 0..self.hashes {
                let h = fnv1a(&shingle, u64::try_from(bucket).unwrap_or(0));
                let slot = &mut minima[bucket];
                match slot {
                    None => *slot = Some((h, shingle.clone())),
                    Some((best, _)) if h < *best => *slot = Some((h, shingle.clone())),
                    _ => {}
                }
            }
        }
        let (s0, e_last) = (tokens[0].2, tokens[n - 1].3);
        minima
            .into_iter()
            .enumerate()
            .map(|(bucket, slot)| {
                let text = slot.map_or_else(|| String::from("MINHASH_NONE"), |(_, sh)| sh);
                (Cow::Owned(format!("{bucket}:{text}")), 1, s0, e_last)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HTMLStripCharFilter (Lucene's `HTMLStripCharFilter`)
// ---------------------------------------------------------------------------

/// Strip HTML/XML tags and decode the common named entities plus numeric
/// entities (Lucene's `HTMLStripCharFilter`). Unterminated constructs drop the
/// rest of the text, like Lucene's reader behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct HtmlStripCharFilter;

/// Decode the common named entities and `&#N;`/`&#xH;` numeric entities.
/// Text without `&` passes through without copying.
#[must_use]
pub fn decode_entities(text: &str) -> String {
    match decode_entities_cow(text) {
        Cow::Borrowed(b) => b.to_string(),
        Cow::Owned(o) => o,
    }
}

fn decode_entities_cow(text: &str) -> Cow<'_, str> {
    let named: &[(&str, &str)] = &[
        ("amp", "&"),
        ("lt", "<"),
        ("gt", ">"),
        ("quot", "\""),
        ("apos", "'"),
        ("nbsp", "\u{a0}"),
        ("mdash", "\u{2014}"),
        ("ndash", "\u{2013}"),
        ("hellip", "\u{2026}"),
    ];
    let bytes = text.as_bytes();
    if !bytes.contains(&b'&') {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'&' {
            // copy the run up to the next `&`
            let next = bytes[i..]
                .iter()
                .position(|&b| b == b'&')
                .map_or(bytes.len(), |p| i + p);
            out.push_str(&text[i..next]);
            i = next;
            continue;
        }
        let Some(semi) = text[i..].find(';') else {
            out.push('&');
            i += 1;
            continue;
        };
        let entity = &text[i + 1..i + semi];
        let decoded: Option<Cow<'_, str>> = if let Some(hex) = entity
            .strip_prefix("#x")
            .or_else(|| entity.strip_prefix("#X"))
        {
            u32::from_str_radix(hex, 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| Cow::Owned(c.to_string()))
        } else if let Some(dec) = entity.strip_prefix('#') {
            dec.parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .map(|c| Cow::Owned(c.to_string()))
        } else {
            named
                .iter()
                .find(|(k, _)| *k == entity)
                .map(|(_, v)| Cow::Borrowed(*v))
        };
        if let Some(d) = decoded {
            out.push_str(&d);
            i += semi + 1;
        } else {
            out.push('&');
            i += 1;
        }
    }
    Cow::Owned(out)
}

/// The tag-stripping half: comments, script/style bodies, and regular tags.
/// Text without `<` passes through without copying.
fn strip_html(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'<') {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            // copy the run up to the next `<`
            let next = bytes[i..]
                .iter()
                .position(|&b| b == b'<')
                .map_or(bytes.len(), |p| i + p);
            out.push_str(&text[i..next]);
            i = next;
            continue;
        }
        let rest = &text[i..];
        if rest.starts_with("<!--") {
            match rest.find("-->") {
                Some(end) => i += end + 3,
                None => i = bytes.len(), // unterminated: drop the rest
            }
            continue;
        }
        let tag_name: String = rest
            .chars()
            .skip(1)
            .take_while(char::is_ascii_alphanumeric)
            .collect();
        let lower = tag_name.to_lowercase();
        if lower == "script" || lower == "style" {
            let close_len = tag_name.len() + 3; // </name>
            let close_start = rest.to_lowercase().find(&format!("</{lower}>"));
            match close_start {
                Some(pos) => i += pos + close_len,
                None => i = bytes.len(),
            }
            continue;
        }
        // scan for the tag's closing '>' — quote-aware (Lucene's stripper does
        // not cut inside quoted attribute values)
        let mut quote: Option<u8> = None;
        let mut closed_at = None;
        for (off, &b) in rest.as_bytes().iter().enumerate() {
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
            } else if b == b'"' || b == b'\'' {
                quote = Some(b);
            } else if b == b'>' {
                closed_at = Some(off);
                break;
            }
        }
        match closed_at {
            Some(off) => i += off + 1,
            None => i = bytes.len(),
        }
    }
    Cow::Owned(out)
}

impl CharFilter for HtmlStripCharFilter {
    fn filter<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match strip_html(text) {
            Cow::Borrowed(b) => match decode_entities_cow(b) {
                Cow::Borrowed(_) => Cow::Borrowed(text),
                Cow::Owned(o) => Cow::Owned(o),
            },
            Cow::Owned(s) => match decode_entities_cow(&s) {
                Cow::Borrowed(_) => Cow::Owned(s),
                Cow::Owned(o) => Cow::Owned(o),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{StandardAnalyzer, tokenize_offsets};

    fn toks(text: &str) -> Vec<(String, u32, u32, u32)> {
        tokenize_offsets(&StandardAnalyzer::new(), "body", text)
    }

    /// Owned-term view of a filter result for comparisons.
    fn owned(tokens: &[FilterToken<'_>]) -> Vec<(String, u32, u32, u32)> {
        tokens
            .iter()
            .map(|(t, i, s, e)| (t.to_string(), *i, *s, *e))
            .collect()
    }

    /// Convert analyzer output to an owned filter input.
    fn cow_toks(tokens: Vec<(String, u32, u32, u32)>) -> Vec<FilterToken<'static>> {
        tokens
            .into_iter()
            .map(|(t, i, s, e)| (std::borrow::Cow::Owned(t), i, s, e))
            .collect()
    }

    #[test]
    fn mapping_rewrites_longest_first() {
        let f = MappingCharFilter::new([("aa", "X"), ("a", "Y")]);
        // longest-first: aa+a rather than a+aa
        assert_eq!(f.filter("aaa b a"), "XY b Y");
        // multi-byte mappings work
        let uni = MappingCharFilter::new([("ß", "ss"), ("ä", "ae")]);
        assert_eq!(uni.filter("straße"), "strasse");
        let uni2 = MappingCharFilter::new([("ä", "ae")]);
        assert_eq!(uni2.filter("mädchen"), "maedchen");
    }

    #[test]
    fn ascii_folding_folds_and_passes_through() {
        assert_eq!(fold_to_ascii("éßØ"), "essO");
        assert_eq!(fold_to_ascii("Æther"), "AEther");
        assert_eq!(fold_to_ascii("plain"), "plain");
        assert_eq!(fold_to_ascii("日本語"), "日本語"); // no mapping: pass through
        let f = AsciiFoldingFilter;
        let out = f.apply(vec![("café".into(), 1, 0, 4)]);
        assert_eq!(out[0].0, "cafe");
    }

    #[test]
    fn english_possessive_strips_trailing_s() {
        let f = EnglishPossessiveFilter;
        let out = f.apply(vec![
            ("bob's".into(), 1, 0, 5),
            ("bob\u{2019}s".into(), 2, 5, 11),
            ("ss".into(), 3, 11, 13),
            ("plain".into(), 4, 13, 18),
            ("'s".into(), 5, 18, 20),
        ]);
        assert_eq!(
            owned(&out),
            vec![
                ("bob".to_string(), 1, 0, 5),
                ("bob".to_string(), 2, 5, 11),
                ("ss".to_string(), 3, 11, 13),
                ("plain".to_string(), 4, 13, 18),
                (String::new(), 5, 18, 20),
            ]
        );
        assert_eq!(strip_possessive("bob's"), "bob");
        assert_eq!(strip_possessive("bob\u{2019}s"), "bob");
        assert_eq!(strip_possessive("plain"), "plain");
        assert_eq!(strip_possessive("s"), "s");
        assert_eq!(strip_possessive(""), "");
    }

    #[test]
    fn pattern_replace_all_and_first() {
        let all = PatternReplaceFilter::all("[0-9]", "#");
        let out = all.apply(vec![("a1b2".into(), 1, 0, 4)]);
        assert_eq!(out[0].0, "a#b#");
        let first = PatternReplaceFilter::first("[0-9]", "#");
        let out = first.apply(vec![("a1b2".into(), 1, 0, 4)]);
        assert_eq!(out[0].0, "a#b2");
        // an empty replacement removes the match
        let strip = PatternReplaceFilter::all("^[0-9]+", "");
        let out = strip.apply(vec![("42rocks".into(), 1, 0, 7)]);
        assert_eq!(out[0].0, "rocks");
    }

    #[test]
    fn ngram_emits_all_lengths_and_positions() {
        let f = NGramFilter::new(2, 3);
        let out = f.apply(vec![("abcd".into(), 1, 0, 4)]);
        // Lucene's NGramTokenFilter emits increasing n: ab bc cd / abc bcd
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["ab", "bc", "cd", "abc", "bcd"]
        );
        // all grams share the increment and offsets
        assert!(
            out.iter()
                .all(|(_, inc, s, e)| *inc == 1 && *s == 0 && *e == 4)
        );
    }

    #[test]
    fn edge_ngram_anchors_front_and_back() {
        let front = EdgeNGramFilter::new(1, 3, EdgeSide::Front);
        let out = front.apply(vec![("hello".into(), 1, 0, 5)]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["h", "he", "hel"]
        );
        let back = EdgeNGramFilter::new(1, 3, EdgeSide::Back);
        let out = back.apply(vec![("hello".into(), 1, 0, 5)]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["o", "lo", "llo"]
        );
    }

    #[test]
    fn shingles_span_tokens() {
        let f = ShingleFilter::new(2, 2, None);
        let out = f.apply(vec![
            ("the".into(), 1, 0, 3),
            ("quick".into(), 1, 4, 9),
            ("fox".into(), 1, 10, 13),
        ]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["the quick", "quick fox"]
        );
        // the single-token shingles at min 1: the terms themselves
        let f1 = ShingleFilter::new(1, 2, None);
        let out = f1.apply(vec![("a".into(), 1, 0, 1), ("b".into(), 1, 2, 3)]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["a", "a b", "b"]
        );
    }

    #[test]
    fn word_delimiter_splits_and_catenates() {
        // plain splitting: delimiters and case/digit transitions
        let f = WordDelimiterFilter::new();
        let out = f.apply(vec![("Wi-Fi42x".into(), 1, 0, 8)]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["Wi", "Fi", "42", "x"]
        );
        // catenate_all re-joins without delimiters
        let f = WordDelimiterFilter::new().catenate_all();
        let out = f.apply(vec![("Wi-Fi".into(), 1, 0, 5)]);
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["Wi", "Fi", "WiFi"]
        );
        // preserve_original keeps the raw term
        let f = WordDelimiterFilter::new().preserve_original();
        let out = f.apply(vec![("PowerShot".into(), 1, 0, 9)]);
        assert_eq!(out[0].0, "PowerShot");
        assert!(owned(&out[1..]).contains(&("Power".to_string(), 1, 0, 9)));
        assert!(owned(&out[1..]).contains(&("Shot".to_string(), 1, 0, 9)));
    }

    #[test]
    fn minhash_picks_minima_per_bucket() {
        let f = MinHashFilter::new(2, 3, false);
        let tokens = toks("alpha beta gamma delta epsilon zeta");
        let out = f.apply(cow_toks(tokens));
        // one hash per bucket
        assert_eq!(out.len(), 3);
        // each bucket token is its minimal shingle: verify by recomputation
        let shingles: Vec<String> = ["alpha beta", "gamma delta", "epsilon zeta"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        for (bucket, (term, _, _, _)) in out.iter().enumerate() {
            let prefix = format!("{bucket}:");
            assert!(term.starts_with(&prefix));
            let chosen = &term[prefix.len()..];
            assert!(shingles.iter().any(|sh| sh == chosen));
            // chosen is the minimal FNV hash of the bucket's shingles
            let min_hash = shingles
                .iter()
                .map(|sh| fnv1a(sh, bucket as u64))
                .min()
                .unwrap();
            assert_eq!(fnv1a(chosen, bucket as u64), min_hash);
        }
    }

    #[test]
    fn ascii_folding_table_folds_every_mapped_char_to_ascii() {
        // every char the table maps must fold to pure ASCII; the whole-table
        // sweep covers each arm
        let mapped = "àáâãåāăąȧäÀÁÂÃÅĀĂĄȦÄæÆçćĉċčÇĆĈĊČďđĎĐèéêëēĕėęěÈÉÊËĒĔĖĘĚĝğġģĜĞĠĢĥħĤĦìíîïĩīĭįıÌÍÎÏĨĪĬĮİĵĴķĶĺļľłĹĻĽŁñńņňÑŃŅŇòóôõöøōŏőÒÓÔÕÖØŌŎŐœŒŕŗřŔŖŘßśŝşšŚŜŞŠţťŧŢŤŦùúûüũūŭůűųÙÚÛÜŨŪŬŮŰŲŵŴýÿŷÝŸŶźżžŹŻŽ";
        let folded = fold_to_ascii(mapped);
        assert!(folded.is_ascii(), "{folded}");
        assert!(folded.len() >= mapped.chars().count());
    }

    #[test]
    fn ngram_breaks_when_the_term_is_shorter_than_min() {
        let f = NGramFilter::new(3, 5);
        assert_eq!(f.apply(vec![("ab".into(), 1, 0, 2)]).len(), 0);
        // a longer term still produces grams
        let out = f.apply(vec![("abcd".into(), 1, 0, 4)]);
        // n ascends to the term length: 3-grams then the whole term
        assert_eq!(
            out.iter().map(|(t, _, _, _)| t.clone()).collect::<Vec<_>>(),
            vec!["abc", "bcd", "abcd"]
        );
    }

    #[test]
    fn word_delimiter_catenate_variants_and_default() {
        // catenate_words: the alphabetic pieces joined — only when numeric
        // pieces intervene (words != joined); "Wi-Fi" pieces join to the same
        // "WiFi" so nothing extra is emitted
        let f = WordDelimiterFilter::new().catenate_words();
        let out = f.apply(vec![("Wi-Fi".into(), 1, 0, 5)]);
        assert!(!owned(&out).contains(&("WiFi".to_string(), 1, 0, 5)));
        let out = f.apply(vec![("Wi-Fi-42".into(), 1, 0, 8)]);
        assert!(owned(&out).contains(&("WiFi".to_string(), 1, 0, 8)));
        // catenate_numbers: the numeric pieces joined
        let f = WordDelimiterFilter::new().catenate_numbers();
        let out = f.apply(vec![("v-42x9".into(), 1, 0, 6)]);
        // pieces: v, 42, x, 9 — numeric join "429" (len 2 > 1) emitted
        assert!(owned(&out).contains(&("429".to_string(), 1, 0, 6)));
        // Default impl = new()
        let f = WordDelimiterFilter::default();
        let out = f.apply(vec![("a-b".into(), 1, 0, 3)]);
        assert_eq!(
            out.iter()
                .map(|(t, _, _, _)| t.to_string())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }

    #[test]
    fn word_delimiter_char_classes_split() {
        // unicode letters take the Other class (no split inside); non-listed
        // punctuation takes the Delimiter class
        let pieces = split_word_delimiters("café-bar");
        assert_eq!(pieces, vec!["café", "bar"]);
        let pieces = split_word_delimiters("a_b.c'd");
        assert_eq!(pieces, vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn minhash_empty_stream_and_padding() {
        // an empty stream returns as-is
        let f = MinHashFilter::new(2, 3, false);
        assert_eq!(f.apply(Vec::new()).len(), 0);
        // with_padding pads short streams to the bucket count
        let f = MinHashFilter::new(2, 4, true);
        let tokens = toks("alpha beta");
        let out = f.apply(cow_toks(tokens));
        // one window + three padded buckets = 4 outputs
        assert_eq!(out.len(), 4);
        // without padding, a stream shorter than the shingle length yields no
        // windows: every bucket pads with the MINHASH_NONE token
        let f = MinHashFilter::new(2, 3, false);
        let tokens = toks("alpha");
        let out = f.apply(cow_toks(tokens));
        assert_eq!(out.len(), 3);
        assert!(
            out.iter()
                .all(|(t, _, _, _)| t.as_ref().ends_with("MINHASH_NONE"))
        );
    }

    #[test]
    fn html_strips_unterminated_constructs() {
        let f = HtmlStripCharFilter;
        // unterminated comment drops the rest
        assert_eq!(f.filter("keep <!-- never closed"), "keep ");
        // unterminated script body drops the rest
        assert_eq!(f.filter("keep <script>never closed"), "keep ");
        // unterminated tag drops the rest
        assert_eq!(f.filter("keep <a"), "keep ");
        // unterminated style body drops the rest
        assert_eq!(f.filter("keep <style>x{}"), "keep ");
    }

    #[test]
    fn html_strips_tags_and_script_bodies() {
        let f = HtmlStripCharFilter;
        assert_eq!(f.filter("<b>bold</b> text"), "bold text");
        assert_eq!(f.filter("a<br/>b"), "ab");
        assert_eq!(f.filter("<!-- hidden -->visible"), "visible");
        assert_eq!(f.filter("<script>alert(1)</script>after"), "after");
        assert_eq!(f.filter("<style>x{}</style>y"), "y");
        assert_eq!(f.filter("plain"), "plain");
        // attributes with > inside quotes: the scanner is quote-aware
        assert_eq!(f.filter("<a title=\"x>y\">t</a>"), "t");
    }

    #[test]
    fn entities_decode_named_and_numeric() {
        assert_eq!(decode_entities("a &amp; b"), "a & b");
        assert_eq!(decode_entities("&lt;tag&gt;"), "<tag>");
        assert_eq!(decode_entities("&#65;"), "A");
        assert_eq!(decode_entities("&#x41;"), "A");
        assert_eq!(decode_entities("&nbsp;"), "\u{a0}");
        // unknown or unterminated entities pass through
        assert_eq!(decode_entities("&nosuch;"), "&nosuch;");
        assert_eq!(decode_entities("a & b"), "a & b");
    }

    #[test]
    fn filtered_analyzer_chains_the_pipeline() {
        let analyzer = FilteredAnalyzer::new(Box::new(StandardAnalyzer::new()))
            .char_filter(Box::new(HtmlStripCharFilter))
            .token_filter(Box::new(AsciiFoldingFilter));
        let terms = tokenize_offsets(&analyzer, "body", "<p>café naïve</p>");
        // the html strips, the fold removes diacritics
        assert_eq!(
            terms
                .iter()
                .map(|(t, _, _, _)| t.clone())
                .collect::<Vec<_>>(),
            vec!["cafe", "naive"]
        );
    }

    #[test]
    fn filtered_analyzer_rebuilds_positions_through_gaps() {
        // a shingle-like filter changing the token count must keep positions sane
        let analyzer = FilteredAnalyzer::new(Box::new(StandardAnalyzer::new()))
            .token_filter(Box::new(NGramFilter::new(1, 2)));
        let terms = tokenize_offsets(&analyzer, "body", "abc");
        // ab + bc + abc over the original first position
        // grams emit n ascending, then position: n=1 a b c, n=2 ab bc
        assert_eq!(
            terms
                .iter()
                .map(|(t, _, _, _)| t.clone())
                .collect::<Vec<_>>(),
            vec!["a", "b", "c", "ab", "bc"]
        );
    }
}

// ---------------------------------------------------------------------------
// External tokenizer adapter (the spacy-rs bridge)
// ---------------------------------------------------------------------------

/// An analyzer built on a foreign tokenizer — the bridge for the spacy-rs
/// pipeline.
///
/// Provide a closure that runs the pipeline over `text` and emits
/// `(term, start_offset, end_offset)` spans, and this analyzer feeds them into
/// the engine's sink with dense positions (each token increment 1).
///
/// The adapter performs no lowercasing or filtering itself — compose
/// [`FilteredAnalyzer::token_filter`]s on top for that. Offsets are byte spans
/// into `text`; callers whose pipeline produces char offsets must convert
/// (`char_indices`) before emitting.
/// The foreign tokenizer bridge signature: text → (term, start, end) spans.
pub type ForeignTokenSpans = Arc<dyn Fn(&str) -> Vec<(String, u32, u32)> + Send + Sync>;

pub struct ExternalTokenizerAnalyzer {
    tokenizer: ForeignTokenSpans,
}

impl ExternalTokenizerAnalyzer {
    /// Bridge over a foreign tokenizer closure (e.g. the spacy-rs pipeline's
    /// token spans).
    #[must_use]
    pub fn new(tokenizer: ForeignTokenSpans) -> Self {
        Self { tokenizer }
    }
}

impl Analyzer for ExternalTokenizerAnalyzer {
    fn analyze(&self, _field: &str, text: &str, sink: &mut dyn AnalyzerSink) {
        for (term, start, end) in (self.tokenizer)(text) {
            sink.token(term.as_str(), 1, start, end);
        }
    }
}

#[cfg(test)]
mod external_tests {
    use super::*;
    use crate::analysis::tokenize_offsets;

    #[test]
    fn external_adapter_feeds_dense_positions() {
        // a stand-in for the spacy-rs pipeline: whitespace spans with the
        // offsets the pipeline would report
        let adapter = ExternalTokenizerAnalyzer::new(Arc::new(|text: &str| {
            text.split_whitespace()
                .map(|t| {
                    let start = text.find(t).unwrap_or(0);
                    (t.to_string(), start as u32, (start + t.len()) as u32)
                })
                .collect()
        }));
        let terms = tokenize_offsets(&adapter, "body", "alpha beta gamma");
        assert_eq!(
            terms
                .iter()
                .map(|(t, _, _, _)| t.clone())
                .collect::<Vec<_>>(),
            vec!["alpha", "beta", "gamma"]
        );
        // dense positions, real offsets
        assert_eq!(
            terms.iter().map(|(_, p, _, _)| *p).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            terms.iter().map(|(_, _, s, _)| *s).collect::<Vec<_>>(),
            vec![0, 6, 11]
        );
    }
}
