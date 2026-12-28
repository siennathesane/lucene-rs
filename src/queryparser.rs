//! Lucene "classic" query syntax: `title:rust +"exact phrase" -draft (a OR b)^2`.
//!
//! Supported: terms, `field:` prefixes, quoted phrases, `+`/`-`/`!` and `AND`/`OR`/`NOT`/`&&`/
//! `||` with the classic parser's precedence rules, grouping, `^boost`, and `\` escapes.
//! Also supported: wildcards (`rus*`, `rus?ian`), fuzzy terms (`term~`, `term~1`),
//! sloppy phrases (`"a b"~2`), and numeric ranges (`[1 TO 10]`, `{1.5 TO 2.5}`,
//! `*` an open endpoint). Not supported (returns an error): term ranges — the
//! engine has no term-range query, so only numeric endpoints parse.

use crate::analysis::{Analyzer, tokenize};
use crate::error::{Error, Result};
use crate::search::{BooleanQuery, Occur, PhraseQuery, Query};
use std::sync::Arc;

/// Operator applied between clauses that have no explicit `AND`/`OR`/`+`/`-`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operator {
    Or,
    And,
}

pub struct QueryParser {
    default_field: String,
    analyzer: Arc<dyn Analyzer>,
    default_operator: Operator,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Term(String),
    Quoted(String),
    Colon,
    Plus,
    Minus,
    Not,
    And,
    Or,
    LParen,
    RParen,
    Caret,
    Tilde,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
}

#[derive(Clone, Copy, PartialEq)]
enum Conj {
    None,
    And,
    Or,
}

#[derive(Clone, Copy, PartialEq)]
enum Mods {
    None,
    Req,
    Not,
}

fn err(msg: impl Into<String>) -> Error {
    Error::QueryParse(msg.into())
}

/// Characters that end a term (`+` and `-` only when they start one, so "wi-fi" is one term).
const fn ends_term(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '!' | '(' | ')' | ':' | '^' | '"' | '~' | '[' | ']' | '{' | '}'
        )
}

fn lex(s: &str) -> Result<Vec<Tok>> {
    let mut out = Vec::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        let tok = match c {
            c if c.is_whitespace() => continue,
            '+' => Tok::Plus,
            '-' => Tok::Minus,
            '!' => Tok::Not,
            '(' => Tok::LParen,
            ')' => Tok::RParen,
            ':' => Tok::Colon,
            '^' => Tok::Caret,
            '~' => Tok::Tilde,
            '&' if chars.next_if_eq(&'&').is_some() => Tok::And,
            '|' if chars.next_if_eq(&'|').is_some() => Tok::Or,
            '"' => {
                let mut t = String::new();
                loop {
                    match chars.next() {
                        None => return Err(err("unterminated quoted phrase")),
                        Some('"') => break,
                        Some('\\') => t.push(chars.next().ok_or_else(|| err("dangling escape"))?),
                        Some(ch) => t.push(ch),
                    }
                }
                Tok::Quoted(t)
            }
            '[' => Tok::LBracket,
            ']' => Tok::RBracket,
            '{' => Tok::LBrace,
            '}' => Tok::RBrace,
            first => {
                let mut t = String::new();
                let mut next = Some(first);
                while let Some(ch) = next {
                    if ch == '\\' {
                        t.push(chars.next().ok_or_else(|| err("dangling escape"))?);
                    } else {
                        t.push(ch);
                    }
                    next = chars.next_if(|&ch| !ends_term(ch));
                }

                match t.as_str() {
                    "AND" => Tok::And,
                    "OR" => Tok::Or,
                    "NOT" => Tok::Not,
                    _ => Tok::Term(t),
                }
            }
        };
        out.push(tok);
    }
    Ok(out)
}

/// Token cursor for the recursive-descent parser.
struct Cursor {
    toks: std::iter::Peekable<std::vec::IntoIter<Tok>>,
}

impl Cursor {
    fn peek(&mut self) -> Option<&Tok> {
        self.toks.peek()
    }
    fn eat(&mut self, t: &Tok) -> bool {
        self.toks.next_if_eq(t).is_some()
    }
}

impl QueryParser {
    pub fn new(default_field: impl Into<String>, analyzer: impl Analyzer + 'static) -> Self {
        Self::with_shared_analyzer(default_field, Arc::new(analyzer))
    }

    pub fn with_shared_analyzer(
        default_field: impl Into<String>,
        analyzer: Arc<dyn Analyzer>,
    ) -> Self {
        Self {
            default_field: default_field.into(),
            analyzer,
            default_operator: Operator::Or,
        }
    }

    #[must_use]
    pub const fn default_operator(mut self, op: Operator) -> Self {
        self.default_operator = op;
        self
    }

    /// Parses `text` into a query (`MatchNone` if it analyzes to nothing).
    ///
    /// # Errors
    /// [`Error::QueryParse`] for malformed or unsupported syntax.
    pub fn parse(&self, text: &str) -> Result<Query> {
        let mut cur = Cursor {
            toks: lex(text)?.into_iter().peekable(),
        };
        let q = self.parse_query(&mut cur, &self.default_field)?;
        if let Some(t) = cur.peek() {
            return Err(err(format!("unexpected {t:?}")));
        }
        Ok(q.unwrap_or(Query::MatchNone))
    }

    fn parse_query(&self, cur: &mut Cursor, field: &str) -> Result<Option<Query>> {
        let mut clauses: Vec<(Query, Occur)> = Vec::new();
        while cur.peek().is_some_and(|t| *t != Tok::RParen) {
            let conj = if clauses.is_empty() {
                Conj::None
            } else if cur.eat(&Tok::And) {
                Conj::And
            } else if cur.eat(&Tok::Or) {
                Conj::Or
            } else {
                Conj::None
            };
            let mods = if cur.eat(&Tok::Plus) {
                Mods::Req
            } else if cur.eat(&Tok::Minus) || cur.eat(&Tok::Not) {
                Mods::Not
            } else {
                Mods::None
            };
            let q = self.parse_clause(cur, field)?;
            self.add_clause(&mut clauses, conj, mods, q);
        }
        Ok(match clauses.as_slice() {
            [] => None,
            [(q, Occur::Should | Occur::Must)] => Some(q.clone()),
            _ => Some(Query::Boolean(BooleanQuery {
                clauses,
                minimum_should_match: 0,
            })),
        })
    }

    /// `QueryParserBase#addClause`.
    fn add_clause(
        &self,
        clauses: &mut Vec<(Query, Occur)>,
        conj: Conj,
        mods: Mods,
        q: Option<Query>,
    ) {
        if let Some(last) = clauses.last_mut() {
            if conj == Conj::And && last.1 != Occur::MustNot {
                last.1 = Occur::Must;
            }
            if self.default_operator == Operator::And
                && conj == Conj::Or
                && last.1 != Occur::MustNot
            {
                last.1 = Occur::Should;
            }
        }
        let Some(q) = q else { return };
        let prohibited = mods == Mods::Not;
        let required = match self.default_operator {
            Operator::Or => mods == Mods::Req || (conj == Conj::And && !prohibited),
            Operator::And => !prohibited && conj != Conj::Or,
        };
        let occur = if prohibited {
            Occur::MustNot
        } else if required {
            Occur::Must
        } else {
            Occur::Should
        };
        clauses.push((q, occur));
    }

    fn parse_clause(&self, cur: &mut Cursor, default_field: &str) -> Result<Option<Query>> {
        let field = default_field;
        let q = match cur.toks.next() {
            Some(Tok::Term(text)) if cur.eat(&Tok::Colon) => {
                return self.parse_clause_body(cur, &text);
            }
            Some(Tok::Term(text)) => {
                if cur.peek() == Some(&Tok::Tilde) {
                    cur.eat(&Tok::Tilde);
                    let q = Self::fuzzy(cur, field, &text)?;
                    return Self::parse_boost(cur, q);
                }
                self.terms(field, &text)
            }
            Some(t) => return self.parse_clause_body_from(cur, field, t),
            None => return Err(err("unexpected end of query")),
        };
        Self::parse_boost(cur, q)
    }

    fn parse_clause_body(&self, cur: &mut Cursor, field: &str) -> Result<Option<Query>> {
        match cur.toks.next() {
            Some(Tok::Term(text)) => {
                if cur.peek() == Some(&Tok::Tilde) {
                    cur.eat(&Tok::Tilde);
                    let q = Self::fuzzy(cur, field, &text)?;
                    return Self::parse_boost(cur, q);
                }
                let q = self.terms(field, &text);
                Self::parse_boost(cur, q)
            }
            Some(t) => self.parse_clause_body_from(cur, field, t),
            None => Err(err("unexpected end of query")),
        }
    }

    fn parse_clause_body_from(
        &self,
        cur: &mut Cursor,
        field: &str,
        first: Tok,
    ) -> Result<Option<Query>> {
        let q = match first {
            Tok::LParen => {
                let q = self.parse_query(cur, field)?;
                if !cur.eat(&Tok::RParen) {
                    return Err(err("missing closing parenthesis"));
                }
                q
            }
            Tok::Quoted(text) => {
                if cur.eat(&Tok::Tilde) {
                    let slop = Self::parse_slop(cur);
                    let q = self.phrase(field, &text).map(|q| match q {
                        Query::Phrase(_) => q.slop(slop),
                        // a single-token phrase is a term: slop changes nothing
                        other => other,
                    });
                    return Self::parse_boost(cur, q);
                }
                self.phrase(field, &text)
            }
            Tok::LBracket | Tok::LBrace => {
                let inclusive_lower = first == Tok::LBracket;
                Self::range(cur, field, inclusive_lower)?
            }
            t => return Err(err(format!("unexpected {t:?}"))),
        };
        Self::parse_boost(cur, q)
    }

    /// A fuzzy term: `term~` (Lucene's default 2 edits) or `term~1`. The term
    /// reaches the query unanalyzed, like the classic parser's wildcard terms.
    fn fuzzy(cur: &mut Cursor, field: &str, term: &str) -> Result<Option<Query>> {
        let edits = match cur.peek() {
            Some(Tok::Term(n)) => match n.parse::<u8>() {
                Ok(e) => {
                    cur.toks.next();
                    e
                }
                Err(_) => 2,
            },
            _ => 2,
        };
        Ok(Some(Query::fuzzy(field, term, edits)?))
    }

    /// The slop after a quoted phrase: `"...text..."~3`; a bare `~` means 0 and
    /// leaves the next token untouched.
    fn parse_slop(cur: &mut Cursor) -> u32 {
        match cur.peek() {
            Some(Tok::Term(n)) => match n.parse::<u32>() {
                Ok(s) => {
                    cur.toks.next();
                    s
                }
                Err(_) => 0,
            },
            _ => 0,
        }
    }

    /// `[a TO b]` / `{a TO b}` over numeric fields (the classic range syntax;
    /// `[`/`]` inclusive, `{`/`}` exclusive, `*` an open endpoint). Non-numeric
    /// endpoints are not supported — the engine has no term-range query.
    fn range(cur: &mut Cursor, field: &str, inclusive_lower: bool) -> Result<Option<Query>> {
        let lower = match cur.toks.next() {
            Some(Tok::Term(v)) => {
                if inclusive_lower {
                    std::ops::Bound::Included(v)
                } else {
                    std::ops::Bound::Excluded(v)
                }
            }
            _ => return Err(err("range needs a lower endpoint")),
        };
        match cur.toks.next() {
            Some(Tok::Term(t)) if t == "TO" => {}
            _ => return Err(err("range needs TO between the endpoints")),
        }
        let Some(Tok::Term(upper)) = cur.toks.next() else {
            return Err(err("range needs an upper endpoint (use * for open)"));
        };
        let inclusive_upper = cur.eat(&Tok::RBracket);
        if !inclusive_upper && !cur.eat(&Tok::RBrace) {
            return Err(err("range needs ] or } to close"));
        }
        let open_lower = matches!(&lower, std::ops::Bound::Included(v) | std::ops::Bound::Excluded(v) if v == "*");
        let open_upper = upper == "*";
        // the raw endpoint strings (absent when the side is open)
        let lower_v = match &lower {
            std::ops::Bound::Included(v) | std::ops::Bound::Excluded(v) if !open_lower => {
                Some(v.as_str())
            }
            _ => None,
        };
        let upper_v = if open_upper {
            None
        } else {
            Some(upper.as_str())
        };
        // integer first, then float; anything else is a term range (unsupported)
        // open sides carry no value: numeric_bound maps them to Unbounded
        let lower_i = lower_v.and_then(|v| v.parse::<i64>().ok());
        let upper_i = upper_v.and_then(|v| v.parse::<i64>().ok());
        if (open_lower || lower_i.is_some()) && (open_upper || upper_i.is_some()) {
            let lower = Self::numeric_bound(lower_i, inclusive_lower, open_lower);
            let upper = Self::numeric_bound(upper_i, inclusive_upper, open_upper);
            return Ok(Some(Query::I64Range {
                field: field.into(),
                lower,
                upper,
            }));
        }
        let lower_f = lower_v.and_then(|v| v.parse::<f64>().ok());
        let upper_f = upper_v.and_then(|v| v.parse::<f64>().ok());
        if (open_lower || lower_f.is_some()) && (open_upper || upper_f.is_some()) {
            let lower = Self::numeric_bound(lower_f, inclusive_lower, open_lower);
            let upper = Self::numeric_bound(upper_f, inclusive_upper, open_upper);
            return Ok(Some(Query::F64Range {
                field: field.into(),
                lower,
                upper,
            }));
        }
        Err(err("term ranges are not supported (numeric ranges only)"))
    }

    /// A numeric endpoint: open sides go unbounded, present sides take the
    /// parsed value with the bracket's inclusivity.
    fn numeric_bound<N>(value: Option<N>, inclusive: bool, open: bool) -> std::ops::Bound<N> {
        match value {
            None if open => std::ops::Bound::Unbounded,
            Some(v) if inclusive => std::ops::Bound::Included(v),
            Some(v) => std::ops::Bound::Excluded(v),
            None => std::ops::Bound::Unbounded,
        }
    }

    fn parse_boost(cur: &mut Cursor, q: Option<Query>) -> Result<Option<Query>> {
        if !cur.eat(&Tok::Caret) {
            return Ok(q);
        }
        let b = match cur.toks.next() {
            Some(Tok::Term(n)) => n
                .parse::<f32>()
                .map_err(|_| err(format!("bad boost {n}")))?,
            _ => return Err(err("expected a number after ^")),
        };
        Ok(q.map(|q| q.boost(b)))
    }

    /// `QueryBuilder#createFieldQuery` for unquoted text. Terms carrying
    /// wildcard characters reach [`Query::wildcard`] unanalyzed, like the
    /// classic parser.
    fn terms(&self, field: &str, text: &str) -> Option<Query> {
        if text.contains('*') || text.contains('?') {
            return Some(Query::wildcard(field, text));
        }
        let toks = tokenize(&*self.analyzer, field, text);
        match toks.as_slice() {
            [] => None,
            [(t, _)] => Some(Query::term(field, t)),
            _ => {
                let occur = if self.default_operator == Operator::And {
                    Occur::Must
                } else {
                    Occur::Should
                };
                // tokens at the same position are synonyms: OR them together
                let b = toks
                    .chunk_by(|a, b| a.1 == b.1)
                    .fold(BooleanQuery::new(), |b, group| {
                        let q = match group {
                            [(t, _)] => Query::term(field, t),
                            _ => group
                                .iter()
                                .fold(BooleanQuery::new(), |s, (t, _)| {
                                    s.should(Query::term(field, t))
                                })
                                .build(),
                        };
                        b.clause(q, occur)
                    });
                Some(b.build())
            }
        }
    }

    fn phrase(&self, field: &str, text: &str) -> Option<Query> {
        let toks = tokenize(&*self.analyzer, field, text);
        match toks.as_slice() {
            [] => None,
            [(t, _)] => Some(Query::term(field, t)),
            [(_, base), ..] => {
                let base = *base;
                Some(
                    toks.iter()
                        .fold(PhraseQuery::new(field), |p, (t, pos)| {
                            p.term_at(t, pos.saturating_sub(base))
                        })
                        .build(),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{StandardAnalyzer, WhitespaceAnalyzer};

    fn p(s: &str) -> Query {
        QueryParser::new("body", StandardAnalyzer::new())
            .parse(s)
            .unwrap()
    }
    fn t(f: &str, s: &str) -> Query {
        Query::term(f, s)
    }

    #[test]
    fn single_term_and_fields() {
        assert_eq!(p("Rust"), t("body", "rust"));
    }

    #[test]
    fn operators_group() {
        assert_eq!(
            p("+a -b c"),
            BooleanQuery::new()
                .must(t("body", "a"))
                .must_not(t("body", "b"))
                .should(t("body", "c"))
                .build()
        );
        assert_eq!(
            p("a AND b"),
            BooleanQuery::new()
                .must(t("body", "a"))
                .must(t("body", "b"))
                .build()
        );
        assert_eq!(
            p("a && b || c"),
            BooleanQuery::new()
                .must(t("body", "a"))
                .must(t("body", "b"))
                .should(t("body", "c"))
                .build()
        );
        assert_eq!(
            p("a NOT b"),
            BooleanQuery::new()
                .should(t("body", "a"))
                .must_not(t("body", "b"))
                .build()
        );
        let and = QueryParser::new("body", StandardAnalyzer::new()).default_operator(Operator::And);
        assert_eq!(
            and.parse("a b OR c").unwrap(),
            BooleanQuery::new()
                .must(t("body", "a"))
                .should(t("body", "b"))
                .should(t("body", "c"))
                .build()
        );
    }

    #[test]
    fn phrases_groups_boosts() {
        assert_eq!(
            p("\"New York\""),
            PhraseQuery::new("body").term("new").term("york").build()
        );
        assert_eq!(
            p("title:(a b)^2"),
            BooleanQuery::new()
                .should(t("title", "a"))
                .should(t("title", "b"))
                .build()
                .boost(2.0)
        );
        assert_eq!(
            p("wi-fi"),
            BooleanQuery::new()
                .should(t("body", "wi"))
                .should(t("body", "fi"))
                .build()
        );
        let ws = QueryParser::new("body", WhitespaceAnalyzer);
        assert_eq!(ws.parse("a\\:b").unwrap(), t("body", "a:b"));
    }

    #[test]
    fn stop_words_keep_phrase_gaps() {
        let q = QueryParser::new("body", StandardAnalyzer::english())
            .parse("\"lord of the rings\"")
            .unwrap();
        assert_eq!(
            q,
            PhraseQuery::new("body")
                .term_at("lord", 0)
                .term_at("rings", 3)
                .build()
        );
    }

    #[test]
    fn unsupported_syntax_errors() {
        let qp = QueryParser::new("body", StandardAnalyzer::new());
        for s in [
            "[a TO b]", // term ranges: the engine has no term-range query
            "(a", "\"open", "rust~3", // above the engine's 2-edit fuzzy limit
        ] {
            assert!(qp.parse(s).is_err(), "{s}");
        }
    }

    #[test]
    fn wildcards_reach_the_wildcard_query_unanalyzed() {
        assert_eq!(p("rus*"), Query::wildcard("body", "rus*"));
        assert_eq!(p("rus?ian"), Query::wildcard("body", "rus?ian"));
        assert_eq!(p("title:rus*"), Query::wildcard("title", "rus*"));
        // a wildcard takes boosts like any term
        assert_eq!(p("rus*^2"), Query::wildcard("body", "rus*").boost(2.0));
    }

    #[test]
    fn fuzzy_terms_parse_edits() {
        assert_eq!(p("rust~"), Query::fuzzy("body", "rust", 2).unwrap());
        assert_eq!(p("rust~1"), Query::fuzzy("body", "rust", 1).unwrap());
        assert_eq!(
            p("title:rust~2^3"),
            Query::fuzzy("title", "rust", 2).unwrap().boost(3.0)
        );
        // above the engine's 2-edit limit the query constructor rejects
        assert!(
            QueryParser::new("body", StandardAnalyzer::new())
                .parse("rust~3")
                .is_err()
        );
    }

    #[test]
    fn sloppy_phrases_set_slop() {
        let expected = PhraseQuery::new("body")
            .term_at("new", 0)
            .term_at("york", 1);
        assert_eq!(p("\"new york\"~2"), Query::Phrase(expected.slop(2)));
        // a bare ~ leaves slop 0
        assert_eq!(p("\"new york\"~"), p("\"new york\""));
    }

    #[test]
    fn numeric_ranges_parse_bounds() {
        assert_eq!(
            p("[1 TO 10]"),
            Query::I64Range {
                field: "body".into(),
                lower: std::ops::Bound::Included(1),
                upper: std::ops::Bound::Included(10),
            }
        );
        assert_eq!(
            p("{1.5 TO 2.5}"),
            Query::F64Range {
                field: "body".into(),
                lower: std::ops::Bound::Excluded(1.5),
                upper: std::ops::Bound::Excluded(2.5),
            }
        );
        assert_eq!(
            p("[* TO 10]"),
            Query::I64Range {
                field: "body".into(),
                lower: std::ops::Bound::Unbounded,
                upper: std::ops::Bound::Included(10),
            }
        );
        // a mixed bracket pair: [ = inclusive lower, } = exclusive upper
        assert_eq!(
            p("[1 TO 10}"),
            Query::I64Range {
                field: "body".into(),
                lower: std::ops::Bound::Included(1),
                upper: std::ops::Bound::Excluded(10),
            }
        );
        // term ranges are not supported: the error names the gap
        assert!(
            QueryParser::new("body", StandardAnalyzer::new())
                .parse("[a TO c]")
                .is_err()
        );
    }

    #[test]
    fn error_paths_name_the_problem() {
        let qp = QueryParser::new("body", StandardAnalyzer::new());
        // dangling escape in a term and in a quoted phrase
        assert!(qp.parse("a\\").is_err());
        assert!(qp.parse("\"open\\").is_err());
        // a lone `TO` without endpoints, and a missing close bracket
        assert!(qp.parse("[TO]").is_err());
        assert!(qp.parse("[1 TO]").is_err());
        assert!(qp.parse("[1 TO 10").is_err());
        assert!(qp.parse("[1 10]").is_err());
        // a bad boost
        assert!(qp.parse("a^x").is_err());
        // sanity: the group parses
        assert!(qp.parse("(a)").is_ok());
        assert!(qp.parse(":a").is_err());
    }
}
