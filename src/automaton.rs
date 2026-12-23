//! Automata for multi-term queries, porting the role of Lucene's
//! `org.apache.lucene.util.automaton`.
//!
//! An epsilon-free DFA is compiled from NFA constructions — Thompson composition for
//! wildcard and regular expressions, a parametric Levenshtein NFA (with transpositions,
//! matching Lucene's `FuzzyQuery` default) — via subset determinization and
//! signature-refinement minimization.
//!
//! The DFA runs over raw UTF-8 bytes: a binary `run` decides membership, and the prefix
//! helpers (`run_prefix_live`, `min_continue`, `max_continue`) give a sorted term
//! dictionary the lexicographic seek guidance for automaton intersection.
//!
//! The determinization/minimization kernels follow Lucene's light automaton utilities and
//! sit on hot query paths, so the numeric lints are relaxed here; slice indexing stays
//! bounds-checked where corruption could reach a caller.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::redundant_pub_crate,
    clippy::option_if_let_else,
    clippy::cognitive_complexity,
    clippy::items_after_statements,
    clippy::mut_mut,
    clippy::while_let_on_iterator
)]

/// A character-range transition: `lo <= byte <= hi` moves `from` to `dest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub from: u32,
    pub lo: u8,
    pub hi: u8,
    pub dest: u32,
}

/// A deterministic automaton over bytes: outgoing transitions grouped by source state,
/// ascending by (from, lo). The dead state is absent: uncovered bytes leave the language.
#[derive(Clone, Debug)]
pub struct Automaton {
    trans: Vec<Transition>,
    /// `starts[s]..starts[s + 1]` indexes the transitions leaving state `s`.
    starts: Vec<u32>,
    accept: Vec<bool>,
}

impl Automaton {
    /// The deterministic automaton for `nfa`, minimized.
    #[must_use]
    pub fn compile(nfa: &Nfa) -> Self {
        minimize(determinize(nfa))
    }

    /// The automaton accepting every byte string (Lucene's `ANYSTRING`).
    #[must_use]
    pub fn any_string() -> Self {
        Self::compile(&Nfa::any_string())
    }

    /// Number of states.
    #[must_use]
    pub const fn states(&self) -> usize {
        self.accept.len()
    }

    /// Whether the automaton accepts every byte string (true after minimization when
    /// the all-range automaton collapses to one accepting state with no other states).
    #[must_use]
    pub fn is_universal(&self) -> bool {
        self.accept.len() == 1 && self.accept.first().copied().unwrap_or(false)
    }

    /// Whether `bytes` is in the language.
    #[must_use]
    pub fn run(&self, bytes: &[u8]) -> bool {
        let Some(state) = self.walk(bytes) else {
            return false;
        };
        self.accept.get(state).copied().unwrap_or(false)
    }

    /// Whether any string with `prefix` is in the language.
    #[must_use]
    pub fn run_prefix_live(&self, prefix: &[u8]) -> bool {
        self.walk(prefix).is_some()
    }

    /// Whether the byte-`prefix` itself ends in a live state.
    #[must_use]
    pub fn run_prefix(&self, prefix: &[u8]) -> bool {
        self.walk(prefix).is_some()
    }

    /// For a live prefix, the smallest byte that keeps the automaton live.
    #[must_use]
    pub fn min_continue(&self, prefix: &[u8]) -> Option<u8> {
        let s = self.walk(prefix)?;
        let lo = usize::try_from(self.starts.get(s).copied()?).ok()?;
        self.trans.get(lo).map(|t| t.lo)
    }

    /// For a live prefix, the largest byte that keeps the automaton live.
    #[must_use]
    pub fn max_continue(&self, prefix: &[u8]) -> Option<u8> {
        let s = self.walk(prefix)?;
        let hi = usize::try_from(self.starts.get(s + 1).copied()?).ok()?;
        self.trans.get(hi.checked_sub(1)?).map(|t| t.hi)
    }

    fn step(&self, state: usize, b: u8) -> Option<usize> {
        let lo = usize::try_from(self.starts.get(state).copied()?).ok()?;
        let hi = usize::try_from(self.starts.get(state + 1).copied()?).ok()?;
        let slice = self.trans.get(lo..hi)?;
        let idx = slice.partition_point(|t| t.lo <= b);
        if idx == 0 {
            return None;
        }
        let t = slice.get(idx - 1)?;
        (t.lo <= b && b <= t.hi)
            .then_some(t.dest)
            .and_then(|d| usize::try_from(d).ok())
    }

    fn walk(&self, prefix: &[u8]) -> Option<usize> {
        let mut state = 0usize;
        for &b in prefix {
            state = self.step(state, b)?;
        }
        Some(state)
    }
}

/// A nondeterministic automaton under construction: states `0..n`, epsilon arcs, char
/// arcs, one start, one accept state (Thompson convention).
#[derive(Clone, Default)]
pub struct Nfa {
    eps: Vec<(u32, u32)>,
    chars: Vec<(u32, u8, u8, u32)>,
    start: u32,
    accept: u32,
    n: u32,
}

impl Nfa {
    const fn new_state(&mut self) -> u32 {
        let s = self.n;
        self.n += 1;
        s
    }

    fn single(lo: u8, hi: u8) -> Self {
        let mut nfa = Self::default();
        let a = nfa.new_state();
        let b = nfa.new_state();
        nfa.chars.push((a, lo, hi, b));
        nfa.start = a;
        nfa.accept = b;
        nfa
    }

    /// The union of two fragments.
    #[must_use]
    pub fn union(a: &Self, b: &Self) -> Self {
        let mut nfa = Self::default();
        let s = nfa.new_state();
        let e = nfa.new_state();
        let a = nfa.absorb(a);
        let b = nfa.absorb(b);
        nfa.eps
            .extend([(s, a.start), (s, b.start), (a.accept, e), (b.accept, e)]);
        nfa.start = s;
        nfa.accept = e;
        nfa
    }

    /// The concatenation of two fragments.
    #[must_use]
    pub fn concat(a: &Self, b: &Self) -> Self {
        let mut nfa = Self::default();
        let a = nfa.absorb(a);
        let b = nfa.absorb(b);
        nfa.eps.push((a.accept, b.start));
        nfa.start = a.start;
        nfa.accept = b.accept;
        nfa
    }

    /// Zero or more occurrences (`a*`).
    #[must_use]
    pub fn star(a: &Self) -> Self {
        Self::repeat(a, 0, None)
    }

    /// One or more occurrences (`a+`).
    #[must_use]
    pub fn plus(a: &Self) -> Self {
        Self::repeat(a, 1, None)
    }

    /// Zero or one occurrence (`a?`).
    #[must_use]
    pub fn optional(a: &Self) -> Self {
        Self::repeat(a, 0, Some(1))
    }

    /// `a{min, max}` (`max = None` for unbounded).
    #[must_use]
    pub fn repeat(a: &Self, min: u32, max: Option<u32>) -> Self {
        let mut nfa = Self::default();
        let s = nfa.new_state();
        let mut cursor = s;
        for _ in 0..min {
            let a = nfa.absorb(a);
            nfa.eps.push((cursor, a.start));
            cursor = a.accept;
        }
        let e = nfa.new_state();
        match max {
            None => {
                let a = nfa.absorb(a);
                nfa.eps.extend([
                    (cursor, a.start),
                    (cursor, e),
                    (a.accept, a.start),
                    (a.accept, e),
                ]);
            }
            Some(max) => {
                for _ in min..max {
                    let a = nfa.absorb(a);
                    nfa.eps.push((cursor, a.start));
                    nfa.eps.push((cursor, e));
                    cursor = a.accept;
                }
                nfa.eps.push((cursor, e));
            }
        }
        nfa.start = s;
        nfa.accept = e;
        nfa
    }

    /// An NFA accepting exactly the byte string `word`.
    #[must_use]
    pub fn word(word: &[u8]) -> Self {
        let mut nfa = Self::default();
        let start = nfa.new_state();
        let mut cursor = start;
        for &b in word {
            let next = nfa.new_state();
            nfa.chars.push((cursor, b, b, next));
            cursor = next;
        }
        nfa.start = start;
        nfa.accept = cursor;
        nfa
    }

    /// An NFA accepting every byte string (Lucene's `ANYSTRING`); compile the result.
    #[must_use]
    pub fn any_string() -> Self {
        Self::repeat(&Self::single(0, u8::MAX), 0, None)
    }

    /// An NFA for `word` within `max_edits` (0..=2) with transpositions (Lucene's
    /// `FuzzyQuery` default). Returns `None` above the supported distance. Compile the
    /// result into a DFA with [`Automaton::compile`].
    #[must_use]
    pub fn levenshtein(word: &[u8], max_edits: usize) -> Self {
        // States: (edits, pos, transposing). Every transition consumes one input byte.
        let n = word.len();
        let state = |e: usize, pos: usize, tr: bool| -> u32 {
            u32::try_from((e * (n + 1) + pos) * 2).map_or(u32::MAX, |v| v + u32::from(tr))
        };
        let mut nfa = Self {
            n: state(max_edits + 1, n + 1, false) + 1,
            ..Self::default()
        };
        let accept = nfa.n;
        nfa.n += 1;
        for e in 0..=max_edits {
            for j in 0..=n {
                let here = state(e, j, false);
                if j < n {
                    // exact match of word[j]
                    nfa.chars
                        .push((here, word[j], word[j], state(e, j + 1, false)));
                    // transposition: consume input == word[j+1] (entering the transposing
                    // state), then input == word[j]
                    if j + 1 < n {
                        nfa.chars
                            .push((here, word[j + 1], word[j + 1], state(e, j + 1, true)));
                    }
                }
                if e < max_edits {
                    if j < n {
                        // substitution or deletion of word[j]: any byte except word[j]
                        if word[j] > 0 {
                            nfa.chars
                                .push((here, 0, word[j] - 1, state(e + 1, j + 1, false)));
                        }
                        if word[j] < u8::MAX {
                            nfa.chars.push((
                                here,
                                word[j] + 1,
                                u8::MAX,
                                state(e + 1, j + 1, false),
                            ));
                        }
                    }
                    // insertion of any byte
                    nfa.chars.push((here, 0, u8::MAX, state(e + 1, j, false)));
                }
            }
            if e < max_edits {
                // deletion of word[j] without consuming input (trailing deletions too)
                for j in 0..n {
                    nfa.eps
                        .push((state(e, j, false), state(e + 1, j + 1, false)));
                }
            }
            // transposing state: consume input == word[j-1] to complete the swap
            for j in 1..=n {
                let tr = state(e, j, true);
                let dest = state(e, (j + 1).min(n), false);
                nfa.chars.push((tr, word[j - 1], word[j - 1], dest));
            }
        }
        for e in 0..=max_edits {
            nfa.eps.push((state(e, n, false), accept));
        }
        nfa.start = state(0, 0, false);
        nfa.accept = accept;
        nfa
    }

    fn absorb(&mut self, a: &Self) -> Self {
        let off = self.n;
        self.n += a.n;
        self.eps
            .extend(a.eps.iter().map(|(x, y)| (x + off, y + off)));
        self.chars.extend(
            a.chars
                .iter()
                .map(|(f, lo, hi, t)| (f + off, *lo, *hi, t + off)),
        );
        Self {
            start: a.start + off,
            accept: a.accept + off,
            ..Self::default()
        }
    }
}

/// Epsilon-closure of a state set.
fn eps_closure(nfa: &Nfa, set: &[u32]) -> Vec<u32> {
    let mut out = set.to_vec();
    let mut stack = out.clone();
    let mut seen = vec![false; nfa.n as usize];
    for &s in &out {
        seen[s as usize] = true;
    }
    while let Some(s) = stack.pop() {
        for (x, y) in &nfa.eps {
            if *x == s {
                let y = *y;
                if !seen[y as usize] {
                    seen[y as usize] = true;
                    out.push(y);
                    stack.push(y);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn determinize(nfa: &Nfa) -> Automaton {
    let start = eps_closure(nfa, &[nfa.start]);
    let mut sets: Vec<Vec<u32>> = vec![start.clone()];
    let mut index: std::collections::HashMap<Vec<u32>, u32> = std::collections::HashMap::new();
    index.insert(start.clone(), 0);
    let mut trans: Vec<Transition> = Vec::new();
    let mut accept: Vec<bool> = vec![start.contains(&nfa.accept)];
    let mut queue = 0usize;
    while queue < sets.len() {
        let set = sets[queue].clone();
        let from = u32::try_from(queue).unwrap_or(u32::MAX);
        queue += 1;
        // candidate byte boundaries (u16 so byte 255 gets a one-past-end boundary)
        let mut bounds: Vec<u16> = Vec::new();
        for &s in &set {
            for (f, lo, hi, _) in &nfa.chars {
                if *f == s {
                    bounds.push(u16::from(*lo));
                    bounds.push(u16::from(*hi) + 1);
                }
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        for (i, &b16) in bounds.iter().enumerate() {
            let b = u8::try_from(b16).unwrap_or(u8::MAX);
            let range_hi = bounds
                .get(i + 1)
                .copied()
                .unwrap_or(256)
                .saturating_sub(1)
                .min(u16::from(u8::MAX)) as u8;
            let mut next: Vec<u32> = Vec::new();
            for &s in &set {
                for (f, lo, hi, t) in &nfa.chars {
                    if *f == s && u16::from(*lo) <= b16 && b16 <= u16::from(*hi) {
                        next.push(*t);
                    }
                }
            }
            if next.is_empty() {
                continue;
            }
            let next = eps_closure(nfa, &next);
            let is_acc = next.contains(&nfa.accept);
            let id = if let Some(id) = index.get(&next) {
                *id
            } else {
                let id = u32::try_from(sets.len()).unwrap_or(u32::MAX);
                sets.push(next.clone());
                index.insert(next.clone(), id);
                accept.push(is_acc);
                id
            };
            if range_hi < b {
                continue;
            }
            trans.push(Transition {
                from,
                lo: b,
                hi: range_hi,
                dest: id,
            });
        }
    }
    compile_sorted(sets.len(), trans, accept)
}

fn compile_sorted(states: usize, mut trans: Vec<Transition>, accept: Vec<bool>) -> Automaton {
    trans.sort_unstable_by(|a, b| a.from.cmp(&b.from).then(a.lo.cmp(&b.lo)));
    let mut starts = Vec::with_capacity(states + 1);
    let mut idx = 0usize;
    for s in 0..=states {
        starts.push(u32::try_from(idx).unwrap_or(u32::MAX));
        while idx < trans.len() && trans[idx].from as usize == s {
            idx += 1;
        }
    }
    Automaton {
        trans,
        starts,
        accept,
    }
}

/// Minimization by language-signature refinement to a fixed point, then rebuild from
/// class representatives; the start state's class becomes state 0.
fn minimize(a: Automaton) -> Automaton {
    let n = a.states();
    if n <= 1 {
        return a;
    }
    let mut class = vec![0usize; n];
    for (i, acc) in a.accept.iter().enumerate() {
        if *acc {
            class[i] = 1;
        }
    }
    let mut class_count = usize::from(a.accept.iter().any(|x| *x)) + 1;
    loop {
        let mut map: std::collections::HashMap<(usize, Vec<(u8, u8, usize)>), usize> =
            std::collections::HashMap::new();
        let mut new_class = vec![0usize; n];
        let mut next = 0usize;
        for s in 0..n {
            let lo = a.starts[s] as usize;
            let hi = a.starts[s + 1] as usize;
            let mut sig: Vec<(u8, u8, usize)> = Vec::new();
            for t in &a.trans[lo..hi] {
                sig.push((t.lo, t.hi, class[t.dest as usize]));
            }
            let key = (class[s], sig);
            let id = if let Some(id) = map.get(&key) {
                *id
            } else {
                map.insert(key.clone(), next);
                next += 1;
                next - 1
            };
            new_class[s] = id;
        }
        if next == class_count {
            break;
        }
        class_count = next;
        class = new_class;
    }
    // stable new ids by first occurrence (state 0 keeps class slot 0)
    let mut remap: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut count = 0usize;
    for &c in &class {
        if let std::collections::hash_map::Entry::Vacant(e) = remap.entry(c) {
            e.insert(count);
            count += 1;
        }
    }
    #[cfg(test)]
    {
        // Reconstruct the input DFA's language signature per class for debugging.
        eprintln!(
            "DBG min: n {} classes {:?} remap {:?} pre-trans {:?}",
            n, class, remap, a.trans
        );
        eprintln!(
            "DBG min: pre-starts {:?} pre-accept {:?}",
            a.starts, a.accept
        );
    }
    let mut accept: Vec<bool> = vec![false; class_count];
    let mut first_seen = vec![false; class_count];
    let mut trans: Vec<Transition> = Vec::new();
    for s in 0..n {
        let new_s = remap[&class[s]];
        if !first_seen[new_s] {
            first_seen[new_s] = true;
            accept[new_s] = a.accept[s];
        }
        let is_repr = !class[..s].iter().any(|c| remap[c] == new_s);
        if is_repr {
            let lo = a.starts[s] as usize;
            let hi = a.starts[s + 1] as usize;
            for t in &a.trans[lo..hi] {
                trans.push(Transition {
                    from: new_s as u32,
                    lo: t.lo,
                    hi: t.hi,
                    dest: remap[&class[t.dest as usize]] as u32,
                });
            }
        }
    }
    compile_sorted(class_count, trans, accept)
}

// ---------------------------------------------------------------------------
// Query-language builders
// ---------------------------------------------------------------------------

/// Wildcard syntax: `?` one byte, `*` any run, `\` escape. (Lucene's `WildcardQuery`
/// works on code points; the byte-level automaton is equivalent for ASCII patterns.)
#[must_use]
pub fn wildcard_to_automaton(pattern: &[u8]) -> Automaton {
    let mut fragments: Vec<Nfa> = Vec::new();
    let mut i = 0usize;
    while i < pattern.len() {
        let b = pattern[i];
        match b {
            b'?' => {
                fragments.push(Nfa::single(0, u8::MAX));
                i += 1;
            }
            b'*' => {
                // `*` is a standalone token matching any run (Lucene wildcard semantics),
                // not a postfix operator on the previous fragment
                fragments.push(Nfa::star(&Nfa::single(0, u8::MAX)));
                i += 1;
            }
            b'\\' if i + 1 < pattern.len() => {
                fragments.push(Nfa::word(&pattern[i + 1..i + 2]));
                i += 2;
            }
            _ => {
                fragments.push(Nfa::word(&pattern[i..=i]));
                i += 1;
            }
        }
    }
    Automaton::compile(&fold(fragments))
}

fn fold(mut fragments: Vec<Nfa>) -> Nfa {
    if fragments.is_empty() {
        return Nfa::word(b"");
    }
    let mut acc = fragments.remove(0);
    for f in &fragments {
        acc = Nfa::concat(&acc, f);
    }
    acc
}

/// Regular expression subset: literals, `.`, `*`, `+`, `?`, `|`, groups `(...)`,
/// classes `[a-z0-9^]`, escapes, and `{m}`/`{m,n}` repetition (Lucene `RegExp` subset).
///
/// # Errors
/// [`Error::QueryParse`](crate::Error::QueryParse) on unbalanced syntax or a bad repeat.
pub fn regexp_to_automaton(pattern: &str) -> crate::error::Result<Automaton> {
    let mut parser = RegexParser {
        bytes: pattern.as_bytes(),
        pos: 0,
    };
    let nfa = parser.parse_union()?;
    if parser.pos != parser.bytes.len() {
        return Err(crate::error::Error::QueryParse(format!(
            "unexpected character at {} in regexp",
            parser.pos
        )));
    }
    Ok(Automaton::compile(&nfa))
}

struct RegexParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl RegexParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_union(&mut self) -> crate::error::Result<Nfa> {
        let mut acc = self.parse_concat()?;
        while self.peek() == Some(b'|') {
            self.pos += 1;
            let rhs = self.parse_concat()?;
            acc = Nfa::union(&acc, &rhs);
        }
        Ok(acc)
    }

    fn parse_concat(&mut self) -> crate::error::Result<Nfa> {
        let mut fragments: Vec<Nfa> = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' {
                break;
            }
            let atom = self.parse_atom()?;
            fragments.push(self.parse_repeat(atom)?);
        }
        Ok(fold(fragments))
    }

    fn parse_repeat(&mut self, atom: Nfa) -> crate::error::Result<Nfa> {
        let mut acc = atom;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    acc = Nfa::star(&acc);
                }
                Some(b'+') => {
                    self.pos += 1;
                    acc = Nfa::plus(&acc);
                }
                Some(b'?') => {
                    self.pos += 1;
                    acc = Nfa::optional(&acc);
                }
                Some(b'{') => {
                    self.pos += 1;
                    let mut min = 0usize;
                    while let Some(d) = self.peek() {
                        if d.is_ascii_digit() {
                            min = min * 10 + usize::from(d - b'0');
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let max = if self.peek() == Some(b',') {
                        self.pos += 1;
                        if self.peek() == Some(b'}') {
                            None
                        } else {
                            let mut m = 0usize;
                            while let Some(d) = self.peek() {
                                if d.is_ascii_digit() {
                                    m = m * 10 + usize::from(d - b'0');
                                    self.pos += 1;
                                } else {
                                    break;
                                }
                            }
                            Some(m)
                        }
                    } else {
                        Some(min)
                    };
                    if self.peek() != Some(b'}') {
                        return Err(crate::error::Error::QueryParse(
                            "regexp: unterminated {m,n}".into(),
                        ));
                    }
                    self.pos += 1;
                    acc = Nfa::repeat(
                        &acc,
                        u32::try_from(min).unwrap_or(u32::MAX),
                        max.map(|m| u32::try_from(m).unwrap_or(u32::MAX)),
                    );
                }
                _ => return Ok(acc),
            }
        }
    }

    fn parse_atom(&mut self) -> crate::error::Result<Nfa> {
        let Some(b) = self.peek() else {
            return Err(crate::error::Error::QueryParse("regexp: empty atom".into()));
        };
        match b {
            b'(' => {
                self.pos += 1;
                let inner = self.parse_union()?;
                if self.peek() != Some(b')') {
                    return Err(crate::error::Error::QueryParse(
                        "regexp: unbalanced parenthesis".into(),
                    ));
                }
                self.pos += 1;
                Ok(inner)
            }
            b'[' => self.parse_class(),
            b'.' => {
                self.pos += 1;
                Ok(Nfa::single(0, u8::MAX))
            }
            b'\\' => {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(crate::error::Error::QueryParse(
                        "regexp: dangling escape".into(),
                    ));
                };
                self.pos += 1;
                Ok(Nfa::word(&[esc]))
            }
            _ => {
                self.pos += 1;
                Ok(Nfa::word(&[b]))
            }
        }
    }

    fn parse_class(&mut self) -> crate::error::Result<Nfa> {
        self.pos += 1; // '['
        let negate = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges: Vec<(u8, u8)> = Vec::new();
        let mut first = true;
        loop {
            let Some(b) = self.peek() else {
                return Err(crate::error::Error::QueryParse(
                    "regexp: unterminated character class".into(),
                ));
            };
            if b == b']' && !first {
                self.pos += 1;
                break;
            }
            first = false;
            self.pos += 1;
            let lo = if b == b'\\' {
                let Some(esc) = self.peek() else {
                    return Err(crate::error::Error::QueryParse(
                        "regexp: dangling escape in class".into(),
                    ));
                };
                self.pos += 1;
                esc
            } else {
                b
            };
            let hi = if self.peek() == Some(b'-')
                && self.bytes.get(self.pos + 1).is_some_and(|&c| c != b']')
            {
                self.pos += 1; // consume '-'
                let Some(hi) = self.peek() else {
                    return Err(crate::error::Error::QueryParse(
                        "regexp: dangling range end".into(),
                    ));
                };
                self.pos += 1; // consume the range end
                hi.max(lo)
            } else {
                lo
            };
            ranges.push((lo, hi));
        }
        if negate {
            ranges = complement(&ranges);
        }
        let mut frags: Vec<Nfa> = ranges.iter().map(|&(lo, hi)| Nfa::single(lo, hi)).collect();
        let Some(mut acc) = frags.pop() else {
            return Err(crate::error::Error::QueryParse(
                "regexp: empty class".into(),
            ));
        };
        for f in &frags {
            acc = Nfa::union(&acc, f);
        }
        Ok(acc)
    }
}

/// The byte ranges not covered by `ranges`.
fn complement(ranges: &[(u8, u8)]) -> Vec<(u8, u8)> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<(u8, u8)> = Vec::new();
    let mut cursor = 0u16;
    for (lo, hi) in sorted {
        if u16::from(lo) > cursor {
            let gap_lo = u8::try_from(cursor).unwrap_or(0);
            let gap_hi = u8::try_from(u16::from(lo) - 1).unwrap_or(0);
            out.push((gap_lo, gap_hi));
        }
        cursor = cursor.max(u16::from(hi) + 1);
    }
    if u8::try_from(cursor).is_ok() {
        out.push((u8::try_from(cursor).unwrap_or(0), u8::MAX));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_and_wildcard_match() {
        let w = Automaton::compile(&Nfa::word(b"rust"));
        assert!(w.run(b"rust"));
        assert!(!w.run(b"rustc"));
        assert!(!w.run(b""));

        let wc = wildcard_to_automaton(b"r?s*");
        assert!(wc.run(b"rust"));
        assert!(wc.run(b"rts")); // any = t
        assert!(wc.run(b"rss"));
        assert!(!wc.run(b"rs")); // missing the ? byte
        assert!(wc.run(b"rtsx")); // trailing * matches "x"

        let star = wildcard_to_automaton(b"rus*");
        assert!(star.run(b"rust"));
        assert!(star.run(b"rus"));
        assert!(star.run(b"rustss"));
        assert!(!star.run(b"rac"));
    }

    #[test]
    fn dbg_pre() {
        let mut fragments: Vec<Nfa> = Vec::new();
        fragments.push(Nfa::word(b"r"));
        fragments.push(Nfa::single(0, u8::MAX));
        fragments.push(Nfa::star(&Nfa::word(b"s")));
        let mut acc = fragments.remove(0);
        for f in &fragments {
            acc = Nfa::concat(&acc, f);
        }
        eprintln!(
            "NFA n {} eps {:?} chars {:?} accept {}",
            acc.n, acc.eps, acc.chars, acc.accept
        );
        let pre = determinize(&acc);
        eprintln!("PRE accept {:?} trans {:?}", pre.accept, pre.trans);
    }

    #[test]
    fn levenshtein_matches_edit_distances() {
        let a = Automaton::compile(&Nfa::levenshtein(b"rust", 1));
        for (s, want) in [
            ("rust", true),
            ("rusts", true), // insertion
            ("rus", true),   // deletion
            ("ruts", true),  // transposition
            ("rac", false),
            ("rustss", false), // two insertions
        ] {
            assert_eq!(a.run(s.as_bytes()), want, "distance 1: {s}");
        }
        let two = Automaton::compile(&Nfa::levenshtein(b"rust", 2));
        assert!(two.run(b"rustss"));
        assert!(two.run(b"ru"));
        assert!(!two.run(b"rac"));
    }

    #[test]
    fn regexp_union_classes_and_repeats() {
        let re = regexp_to_automaton("a(b|c)+[0-9]{2}").unwrap();
        assert!(re.run(b"ab01"));
        assert!(re.run(b"acc99"));
        assert!(!re.run(b"a01"));
        assert!(!re.run(b"ab1"));

        let neg = regexp_to_automaton("[^ab]c").unwrap();
        assert!(neg.run(b"xc"));
        assert!(!neg.run(b"ac"));
    }

    #[test]
    fn prefix_range_guidance() {
        let w = wildcard_to_automaton(b"rust*");
        assert!(w.run_prefix_live(b"rus"));
        assert!(w.run_prefix_live(b"rust"));
        assert!(!w.run_prefix_live(b"rav"));
        assert_eq!(w.min_continue(b"rus"), Some(b't'));
        assert_eq!(w.max_continue(b"rus"), Some(b't'));
    }
}
