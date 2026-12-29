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

    pub(crate) fn step(&self, state: usize, b: u8) -> Option<usize> {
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

    /// Whether `state` is accepting.
    pub(crate) fn accepts(&self, state: usize) -> bool {
        self.accept.get(state).copied().unwrap_or(false)
    }

    /// The transitions leaving `state`, ascending by byte range (Lucene's
    /// `CompiledAutomaton` transition iteration for the intersect walk).
    pub(crate) fn state_transitions(&self, state: usize) -> &[Transition] {
        let lo = usize::try_from(self.starts.get(state).copied().unwrap_or(0)).unwrap_or(0);
        let hi = usize::try_from(self.starts.get(state + 1).copied().unwrap_or(0))
            .unwrap_or(self.trans.len());
        self.trans.get(lo..hi).unwrap_or(&[])
    }

    fn walk(&self, prefix: &[u8]) -> Option<usize> {
        let mut state = 0usize;
        for &b in prefix {
            state = self.step(state, b)?;
        }
        Some(state)
    }

    /// Whether EVERY byte string `x` with `lo <= x < hi` is in the language (`hi == None`
    /// means unbounded). This is the block-coverage predicate behind the `.tim` index
    /// docFreq aggregates: when a whole term block's key range is covered, its aggregate
    /// counts without decoding the block.
    ///
    /// Walks the interval trie against the DFA. A node tracks whether the decided prefix
    /// is still equal to `lo`'s prefix (tight-low), `hi`'s prefix (tight-high), or strictly
    /// inside the interval (free). A free subtree lies entirely in the range, so covering
    /// it reduces to UNIVERSALITY of the DFA state — acceptance of every continuation —
    /// not mere reachability of an accept ("ab" can reach accept via "abac" yet reject
    /// "abab").
    #[must_use]
    pub fn accepts_all_in_range(&self, lo: &[u8], hi: Option<&[u8]>) -> bool {
        // universality is a per-state property: compute the table once — interval walks
        // hit it hundreds of times per call through the free-branch shortcut
        let universal: Vec<bool> = (0..self.accept.len())
            .map(|s| self.is_universal_state(s))
            .collect();
        self.all_in_range_from(
            lo,
            hi,
            Frame {
                state: 0,
                pos: 0,
                tight_lo: true,
                tight_hi: hi.is_some(),
            },
            &universal,
        )
    }

    /// Whether every byte string is accepted from `start`. The automaton is minimized, so
    /// equivalent states are merged: the state is universal exactly when it is accepting
    /// and its transitions are self-loops covering the whole byte range.
    pub(crate) fn is_universal_state(&self, start: usize) -> bool {
        if !self.accepts(start) {
            return false;
        }
        let (lo, hi) = (
            usize::try_from(self.starts[start]).unwrap_or(0),
            usize::try_from(self.starts[start + 1]).unwrap_or(self.trans.len()),
        );
        let ts = &self.trans[lo..hi];
        let mut next = 0u16;
        for t in ts {
            if usize::try_from(t.dest) != Ok(start) || u16::from(t.lo) != next {
                return false;
            }
            next = u16::from(t.hi) + 1;
        }
        next == 256
    }

    fn all_in_range_from(
        &self,
        lo: &[u8],
        hi: Option<&[u8]>,
        f: Frame,
        universal: &[bool],
    ) -> bool {
        let hi_len = hi.map_or(usize::MAX, <[u8]>::len);
        // is the prefix, ENDING here, inside the interval? tight-low prefixes below
        // `lo.len()` are shorter than `lo` (outside); `hi`-equal prefixes of full length
        // are the excluded upper bound
        let ends_inside = if f.tight_lo {
            f.pos == lo.len()
        } else {
            !f.tight_hi || f.pos < hi_len
        };
        if ends_inside && !self.accepts(f.state) {
            return false;
        }
        if f.tight_hi && f.pos >= hi_len {
            return true; // only x == hi is left, and it is excluded
        }
        let low = if f.tight_lo && f.pos < lo.len() {
            Some(lo[f.pos])
        } else {
            None
        };
        let high = if f.tight_hi && f.pos < hi_len {
            hi.and_then(|h| h.get(f.pos).copied())
        } else {
            None
        };
        if !f.tight_lo && !f.tight_hi {
            // free: the bounds are gone, so the subtree is covered exactly when the
            // state accepts every continuation
            return universal[f.state];
        }
        // Three zones drive the walk, in transition space rather than per byte:
        // - the lower bound byte (when present): recurses tight-low — its branch always
        //   holds interval strings, so a dead DFA branch fails coverage
        // - the strictly-between bytes: all free — every one must step to a universal
        //   state, checked with one scan over the state's transitions
        // - the upper bound byte (when present): recurses tight-high; it is the only
        //   branch that can be EMPTY (it can only produce the excluded bound x == hi,
        //   exactly when the interval ends at the next position)
        let zone_lo = match low {
            Some(lo_b) => {
                let Some(next) = self.step(f.state, lo_b) else {
                    return false;
                };
                let f2 = Frame {
                    state: next,
                    pos: f.pos + 1,
                    tight_lo: true,
                    tight_hi: high == Some(lo_b),
                };
                if !self.all_in_range_from(lo, hi, f2, universal) {
                    return false;
                }
                if high == Some(lo_b) {
                    return true; // single-byte range: the child above settled it
                }
                u16::from(lo_b) + 1
            }
            None => 0,
        };
        if let Some(hi_b) = high {
            let hi16 = u16::from(hi_b);
            if hi16 > zone_lo
                && !self.free_zone_covered(
                    f.state,
                    u8::try_from(zone_lo).unwrap_or(u8::MAX),
                    hi_b - 1,
                    universal,
                )
            {
                return false;
            }
            let Some(next) = self.step(f.state, hi_b) else {
                // the branch is empty only when it can only produce the excluded x == hi —
                // an empty branch is fine (nothing to cover); anything else is a live
                // interval branch dead in the DFA
                return f.tight_hi && f.pos + 1 >= hi_len;
            };
            let f2 = Frame {
                state: next,
                pos: f.pos + 1,
                tight_lo: false,
                tight_hi: true,
            };
            return self.all_in_range_from(lo, hi, f2, universal);
        }
        // no upper bound: the free zone runs to the end of the byte space
        self.free_zone_covered(
            f.state,
            u8::try_from(zone_lo).unwrap_or(u8::MAX),
            u8::MAX,
            universal,
        )
    }

    /// Whether every byte in `[rlo, rhi]` steps from `state` into a universal state
    /// (free bytes: any continuation of the prefix is inside the interval).
    fn free_zone_covered(&self, state: usize, rlo: u8, rhi: u8, universal: &[bool]) -> bool {
        let (mut ti, tend) = (
            usize::try_from(self.starts[state]).unwrap_or(0),
            usize::try_from(self.starts[state + 1]).unwrap_or(self.trans.len()),
        );
        let mut cursor = u16::from(rlo);
        let rhi16 = u16::from(rhi);
        while cursor <= rhi16 {
            if ti >= tend || self.trans.get(ti).is_none() {
                return false; // dead bytes remain in the zone
            }
            let t = &self.trans[ti];
            if u16::from(t.hi) < cursor {
                ti += 1;
                continue;
            }
            if u16::from(t.lo) > cursor {
                return false; // a dead gap inside the zone
            }
            if t.dest >= universal.len() as u32
                || !universal[usize::try_from(t.dest).unwrap_or(usize::MAX)]
            {
                return false;
            }
            cursor = u16::from(t.hi) + 1;
            ti += 1;
        }
        true
    }
}

/// One node of the interval walk in [`Automaton::accepts_all_in_range`].
#[derive(Clone, Copy)]
struct Frame {
    state: usize,
    pos: usize,
    /// the decided prefix still equals `lo`'s prefix
    tight_lo: bool,
    /// the decided prefix still equals `hi`'s prefix
    tight_hi: bool,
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

    /// An NFA accepting nothing: a start state that never reaches accept.
    #[must_use]
    pub fn nothing() -> Self {
        let mut nfa = Self::default();
        let s = nfa.new_state();
        let e = nfa.new_state();
        nfa.start = s;
        nfa.accept = e;
        nfa
    }

    /// An NFA accepting every byte string inside `[lower, upper]` (open where
    /// `None`; endpoint membership per `include_lower`/`include_upper` —
    /// Lucene's `TermRangeQuery` compiles the same interval automaton). Byte
    /// order is unsigned, like `BytesRef` comparison. Compile the result into
    /// a DFA with [`Automaton::compile`].
    #[must_use]
    pub fn byte_range(
        lower: Option<&[u8]>,
        upper: Option<&[u8]>,
        include_lower: bool,
        include_upper: bool,
    ) -> Self {
        match (lower, upper) {
            (None, None) => return Self::any_string(),
            (Some(lo), Some(hi)) => match lo.cmp(hi) {
                std::cmp::Ordering::Greater => return Self::nothing(),
                std::cmp::Ordering::Equal => {
                    return if include_lower && include_upper {
                        Self::word(lo)
                    } else {
                        Self::nothing()
                    };
                }
                std::cmp::Ordering::Less => {}
            },
            _ => {}
        }
        let mut nfa = Self::default();
        nfa.start = nfa.new_state();
        nfa.accept = nfa.new_state();
        // the lower-boundary suffix: consume `suffix` exactly; at every
        // position a greater byte drops into the free zone (the string is then
        // strictly above `lower` and, once the shared prefix with `upper` is
        // behind it, still below `upper`); after the whole suffix any
        // continuation is above `lower`, and the string equal to it is
        // accepted iff `include_lower`
        let lo_path = |nfa: &mut Self, suffix: &[u8], entry: u32| {
            let mut cursor = entry;
            for &b in suffix {
                if b < u8::MAX {
                    let up = nfa.absorb(&Self::concat(
                        &Self::single(b.saturating_add(1), u8::MAX),
                        &Self::star(&Self::single(0, u8::MAX)),
                    ));
                    nfa.eps.push((cursor, up.start));
                    nfa.eps.push((up.accept, nfa.accept));
                }
                let next = nfa.absorb(&Self::single(b, b));
                nfa.eps.push((cursor, next.start));
                cursor = next.accept;
            }
            let cont = nfa.absorb(&Self::concat(
                &Self::single(0, u8::MAX),
                &Self::star(&Self::single(0, u8::MAX)),
            ));
            nfa.eps.push((cursor, cont.start));
            nfa.eps.push((cont.accept, nfa.accept));
            if include_lower {
                nfa.eps.push((cursor, nfa.accept));
            }
        };
        // the upper-boundary suffix: consume `suffix` exactly; at every
        // position a smaller byte drops into the free zone; nothing extends
        // `upper`, and the string equal to it is accepted iff `include_upper`
        // strings ending at a proper prefix of `hi` are strictly below it —
        // and above `lower` (the path only runs once `hi[p] > lo[p]` decided
        // the comparison) — so every non-final position accepts; the final
        // position is the `hi` endpoint and answers to `include_upper`.
        // `accept_entry` covers `hi[..p+1]` when it is still a proper prefix
        // (true once the bounds diverged or `lower` is open; false on the
        // `lower`-prefix path, where that string equals `lower` instead)
        let hi_path = |nfa: &mut Self, suffix: &[u8], entry: u32, accept_entry: bool| {
            let mut cursor = entry;
            if accept_entry {
                nfa.eps.push((cursor, nfa.accept));
            }
            for (i, &b) in suffix.iter().enumerate() {
                if b > 0 {
                    let down = nfa.absorb(&Self::concat(
                        &Self::single(0, b - 1),
                        &Self::star(&Self::single(0, u8::MAX)),
                    ));
                    nfa.eps.push((cursor, down.start));
                    nfa.eps.push((down.accept, nfa.accept));
                }
                let next = nfa.absorb(&Self::single(b, b));
                nfa.eps.push((cursor, next.start));
                cursor = next.accept;
                if i + 1 < suffix.len() {
                    nfa.eps.push((cursor, nfa.accept));
                }
            }
            if include_upper {
                nfa.eps.push((cursor, nfa.accept));
            }
        };
        match (lower, upper) {
            (Some(lo), Some(hi)) => {
                // consume the common prefix exactly, then branch at the first
                // differing byte: strictly-between bytes drop into the free
                // zone, `lo[p]` walks the lower suffix, `hi[p]` walks the
                // upper suffix, anything above `hi[p]` is out of range
                let shared = lo.iter().zip(hi.iter()).take_while(|(a, b)| a == b).count();
                let chain = nfa.absorb(&Self::word(&lo[..shared]));
                nfa.eps.push((nfa.start, chain.start));
                let cursor = chain.accept;
                if shared < lo.len() {
                    let lb = lo[shared];
                    let hb = hi[shared];
                    if lb.saturating_add(1) <= hb.saturating_sub(1) {
                        let mid = nfa.absorb(&Self::concat(
                            &Self::single(lb.saturating_add(1), hb - 1),
                            &Self::star(&Self::single(0, u8::MAX)),
                        ));
                        nfa.eps.push((cursor, mid.start));
                        nfa.eps.push((mid.accept, nfa.accept));
                    }
                    let lo_entry = nfa.absorb(&Self::single(lb, lb));
                    nfa.eps.push((cursor, lo_entry.start));
                    lo_path(&mut nfa, &lo[shared + 1..], lo_entry.accept);
                    let hi_entry = nfa.absorb(&Self::single(hb, hb));
                    nfa.eps.push((cursor, hi_entry.start));
                    hi_path(
                        &mut nfa,
                        &hi[shared + 1..],
                        hi_entry.accept,
                        !hi[shared + 1..].is_empty(),
                    );
                } else {
                    // `lo` is a strict prefix of `hi`: strings equal to `lo`
                    // are in range iff `include_lower`; every continuation is
                    // above `lo`, so the upper boundary path over the rest of
                    // `hi` bounds them
                    if include_lower {
                        nfa.eps.push((cursor, nfa.accept));
                    }
                    hi_path(&mut nfa, &hi[shared..], cursor, false);
                }
            }
            (Some(lo), None) => {
                let start = nfa.start;
                lo_path(&mut nfa, lo, start);
            }
            (None, Some(hi)) => {
                let start = nfa.start;
                hi_path(&mut nfa, hi, start, true);
            }
            (None, None) => return Self::any_string(),
        }
        nfa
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
                    // state at e+1), then input == word[j]
                    if j + 1 < n && e < max_edits {
                        nfa.chars
                            .push((here, word[j + 1], word[j + 1], state(e + 1, j + 1, true)));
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
            // transposing state (at e+1): consume input == word[j-1] to complete the
            // swap without further edits
            for j in 1..=n {
                let tr = state(e + 1, j, true);
                nfa.chars.push((
                    tr,
                    word[j - 1],
                    word[j - 1],
                    state(e + 1, (j + 1).min(n), false),
                ));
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

    /// Soundness check of `accepts_all_in_range` over every interval of a small sorted
    /// universe (alphabet a/b/c, lengths ≤ 4): whenever the predicate claims a range is
    /// covered, every universe string in it must be accepted. This is the property the
    /// `.tim` block-index aggregate fast path needs — a false positive would count a
    /// rejected term's docFreq. (The converse does not hold: an interval can contain
    /// byte strings outside the alphabet — e.g. "001\x05" inside ["001", "0010") —
    /// that the universe never samples, so a false with a fully-accepted slice is exact,
    /// not a bug.)
    #[test]
    fn accepts_all_in_range_is_sound_vs_brute_force() {
        let mut universe: Vec<Vec<u8>> = Vec::new();
        for len in 1..=4usize {
            let n = 3usize.pow(u32::try_from(len).unwrap_or(0));
            for code in 0..n {
                let mut s = Vec::with_capacity(len);
                let mut c = code;
                for _ in 0..len {
                    s.push(b'0' + u8::try_from(c % 3).unwrap_or(0));
                    c /= 3;
                }
                universe.push(s);
            }
        }
        universe.sort();
        universe.dedup();
        let patterns: [&[u8]; 10] = [
            b"*", b"0*", b"0?1", b"????", b"1*", b"02*", b"?2", b"*2", b"00*1", b"12*",
        ];
        for pattern in patterns {
            let aut = wildcard_to_automaton(pattern);
            for lo in &universe {
                for hi in &universe {
                    if hi <= lo {
                        continue;
                    }
                    let covered = aut.accepts_all_in_range(lo, Some(hi));
                    let brute = universe[universe.partition_point(|s| s.as_slice() < lo.as_slice())
                        ..universe.partition_point(|s| s.as_slice() < hi.as_slice())]
                        .iter()
                        .all(|s| aut.run(s));
                    // soundness: covered implies the whole slice is accepted
                    assert!(
                        !covered || brute,
                        "pattern {} lo {} hi {} claims coverage but rejects a universe term",
                        String::from_utf8_lossy(pattern),
                        String::from_utf8_lossy(lo),
                        String::from_utf8_lossy(hi)
                    );
                }
            }
            // unbounded upper range: soundness again — covered implies everything >= lo
            // in the (length ≤ 6) tail universe is accepted
            let mut tail: Vec<Vec<u8>> = Vec::new();
            for len in 5..=6usize {
                let n = 3usize.pow(u32::try_from(len).unwrap_or(0));
                for code in 0..n {
                    let mut s = Vec::with_capacity(len);
                    let mut c = code;
                    for _ in 0..len {
                        s.push(b'0' + u8::try_from(c % 3).unwrap_or(0));
                        c /= 3;
                    }
                    tail.push(s);
                }
            }
            tail.extend(universe.iter().cloned());
            tail.sort();
            tail.dedup();
            for lo in &universe {
                let covered = aut.accepts_all_in_range(lo, None);
                let brute = tail[tail.partition_point(|s| s.as_slice() < lo.as_slice())..]
                    .iter()
                    .all(|s| aut.run(s));
                assert!(
                    !covered || brute,
                    "pattern {} lo {} unbounded claims coverage but rejects a universe term",
                    String::from_utf8_lossy(pattern),
                    String::from_utf8_lossy(lo)
                );
            }
        }
    }

    #[test]
    fn accepts_all_in_range_exact_cases() {
        let aut = Automaton::compile(&Nfa::levenshtein(b"abc", 1));
        // [a, b) contains "aa" — two edits from "abc"
        assert!(!aut.accepts_all_in_range(b"a", Some(b"b")));
        // [abc, abd) contains "abc\x00\x00" — two insertions — because byte 2 ('c' < 'd')
        // decides every longer string below the bound
        assert!(!aut.accepts_all_in_range(b"abc", Some(b"abd")));
        // [ab, abd) contains "abab" — two edits from "abc"
        assert!(!aut.accepts_all_in_range(b"ab", Some(b"abd")));
        // [abc, abc\0) contains exactly "abc"
        assert!(aut.accepts_all_in_range(b"abc", Some(b"abc\x00")));
        let w = wildcard_to_automaton(b"ab*");
        // [ab, ac) is fully inside ab* (every string >= ab and < ac starts with ab)
        assert!(w.accepts_all_in_range(b"ab", Some(b"ac")));
        assert!(w.accepts_all_in_range(b"abc", Some(b"abc\x00")));
        // [abc, abd) contains "abca", which ab* accepts — but "ab\x00..."? no: check a
        // range the star leaves out: [ba, bb) starts with "ba"
        assert!(!w.accepts_all_in_range(b"ba", Some(b"bb")));
        // …and a range whose strings share only the prefix "ab" boundary: [ab, ab\x01)
        // contains exactly "ab" — accepted
        assert!(w.accepts_all_in_range(b"ab", Some(b"ab\x01")));
    }
}

/// `IntersectTermsEnum` over the segment's materialized dictionary: the sorted
/// terms ARE the trie. Automaton states advance incrementally along shared
/// prefixes; a dead prefix skips its whole range (nothing under it can be
/// live); a universal state bulk-accepts its whole range through the prefix
/// docFreq sum — the arc-level pruning that keeps scattered fuzzy counts off
/// the per-term walk (#39).
/// Ranges at or below this size finish with the exact per-term walk: near the
/// leaves the search machinery costs more than stepping the terms.
const SEQUENTIAL_MAX: usize = 32;

/// The per-hit callbacks of the sorted walk. One object per traversal keeps a
/// single mutable borrow through the recursive descent.
trait WalkSink {
    fn on_match(&mut self, i: usize);
    fn on_range(&mut self, from: usize, end: usize);
}

struct SortedWalk<'a> {
    terms: &'a [(Vec<u8>, crate::codec::postings_reader::TermMeta)],
    aut: &'a Automaton,
    /// scratch reused across every leaf-range visit (allocated once per walk,
    /// not per node: the per-node vecs were measurable in the fuzzy profile)
    states: Vec<usize>,
    prev: Vec<u8>,
}

impl<'a> SortedWalk<'a> {
    const fn new(
        terms: &'a [(Vec<u8>, crate::codec::postings_reader::TermMeta)],
        aut: &'a Automaton,
    ) -> Self {
        // the prefix docFreq sums build lazily: scattered patterns (fuzzy at
        // edit distance 1) never produce a universal subtree, and pre-building
        // a 2M-entry table per count() call was the whole query's cost
        Self {
            terms,
            aut,
            states: Vec::new(),
            prev: Vec::new(),
        }
    }

    /// Visits every accepted term: `on_term(i)` per matching term, `on_range(from, end)`
    /// per bulk-accepted universal subtree (already inclusive of every term in it).
    /// Returns the set as (matched indices, bulk ranges) so count and collect share
    /// one traversal.
    ///
    /// The traversal is a depth-first descent over the sorted dictionary guided by
    /// the automaton's transition ranges: every byte of a transition's `lo..=hi`
    /// shares one destination state, so an entire byte-class sub-range descends
    /// with a single state step, and byte classes the automaton rejects skip
    /// their whole subtree without visiting a single term (Lucene's
    /// `IntersectTermsEnum` shape, over the materialized dictionary instead of
    /// the on-disk block tree). A per-term sequential scan degenerates for
    /// scattered patterns — a fuzzy match at edit distance 1 keeps every term
    /// shorter than the target alive, and the walk visited ~90k of 2M terms per
    /// query before this.
    fn visit(&mut self, sink: &mut dyn WalkSink) {
        if !self.terms.is_empty() {
            self.descend(0, self.terms.len(), 0, 0, sink);
        }
    }

    /// One true-byte node: every term in `lo..hi` starts with the node's prefix
    /// (exactly `depth` bytes), `state` is the automaton state after consuming
    /// it, and the node's own term — the one string equal to the prefix — sorts
    /// first, when it exists.
    fn descend(
        &mut self,
        lo: usize,
        hi: usize,
        depth: usize,
        state: usize,
        sink: &mut dyn WalkSink,
    ) {
        if hi - lo <= SEQUENTIAL_MAX {
            // near the leaves the ranges are tiny: per-term stepping is exact
            // and cheaper than the search machinery
            self.sequential(lo, hi, depth, state, sink);
            return;
        }
        let mut lo = lo;
        if self.terms[lo].0.len() == depth {
            if self.aut.accepts(state) {
                sink.on_match(lo);
            }
            lo += 1;
        }
        if lo >= hi {
            return;
        }
        if self.aut.is_universal_state(state) {
            // every continuation from here is accepted: the whole subtree
            // bulk-adds through the prefix docFreq sum
            sink.on_range(lo, hi);
            return;
        }
        for t in self.aut.state_transitions(state) {
            // the class bounds binary-searches compare only the byte at
            // `depth`; length-`depth` terms have no such byte and sort as
            // "less", so they never enter a child range. Bytes outside every
            // transition are dead and sit in contiguous byte-ordered runs.
            let from = self.child_floor(lo, hi, depth, t.lo);
            if from >= hi {
                break; // transitions ascend: later classes start even higher
            }
            let to = self.child_ceiling(from, hi, depth, t.hi);
            // the class's bytes share one destination state, and terms ending
            // inside the class interleave with longer terms by byte order, so
            // the node splits by distinct byte — each byte's group descends
            // with the class's state, and group ends come from galloped
            // single-byte compares (no memcmp, no per-byte binary search)
            let mut cur = from;
            while cur < to {
                let b = self.terms[cur].0[depth];
                let end = self.group_end(cur, to, depth, b);
                self.descend(
                    cur,
                    end,
                    depth + 1,
                    usize::try_from(t.dest).unwrap_or(usize::MAX),
                    sink,
                );
                cur = end;
            }
        }
    }

    /// End of the run of terms whose byte at `depth` is `b`, starting at
    /// `from`: galloped probes with single-byte compares, then a bisect over
    /// the last window — every compare reads one byte, never a memcmp.
    fn group_end(&self, from: usize, to: usize, depth: usize, b: u8) -> usize {
        let byte_at = |i: usize| self.terms[i].0[depth];
        if byte_at(from) != b {
            return from;
        }
        let mut lo = from + 1;
        let mut step = 1usize;
        while lo + step < to && byte_at(lo + step - 1) == b {
            lo += step;
            step *= 2;
        }
        // bisect [lo, min(lo + step, to)) for the first byte != b
        let mut hi = to.min(lo + step);
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if byte_at(mid) == b {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The per-term walk, bounded to a small node range: steps each term's
    /// remaining bytes from the node's entry `state`, skips dead prefix groups
    /// (bounded to the node) and bulk-adds universal subtrees. Terms in the
    /// range share the node's first `depth` bytes, which the entry state
    /// already consumed.
    fn sequential(
        &mut self,
        lo: usize,
        hi: usize,
        depth: usize,
        state: usize,
        sink: &mut dyn WalkSink,
    ) {
        // states[d] = the automaton state after the node's `depth` bytes plus
        // `d` more bytes of the current term's tail context; both buffers are
        // struct-level scratch reused across every node visit
        let states = &mut self.states;
        states.clear();
        states.push(state);
        let prev = &mut self.prev;
        prev.clear();
        let mut i = lo;
        while i < hi {
            let term = self.terms[i].0.as_slice();
            let common = prev
                .iter()
                .zip(term.iter())
                .take_while(|(x, y)| x == y)
                .count()
                .max(depth);
            states.truncate(common - depth + 1);
            let mut dead_at = None;
            for (k, &b) in term.iter().enumerate().skip(common) {
                if let Some(next) = self.aut.step(states[states.len() - 1], b) {
                    states.push(next);
                } else {
                    dead_at = Some(k);
                    break;
                }
            }
            let last = states[states.len() - 1];
            if let Some(k) = dead_at {
                // nothing under term[..=k] can be live: skip the whole group,
                // bounded to this node's range
                let end = range_end_bounded(self.terms, i, hi, &term[..=k]).max(i + 1);
                i = end;
                prev.clear();
                prev.extend_from_slice(&term[..=k]);
                continue;
            }
            if self.aut.is_universal_state(last) {
                let end = range_end_bounded(self.terms, i, hi, term).max(i + 1);
                sink.on_range(i, end);
                i = end;
                prev.clear();
                prev.extend_from_slice(term);
                continue;
            }
            if self.aut.accepts(last) {
                sink.on_match(i);
            }
            i += 1;
            prev.clear();
            prev.extend_from_slice(term);
        }
    }

    /// First index in `[lo, hi)` whose term's byte at `depth` is >= `b`; terms
    /// without such a byte (they end at `depth`) sort as "less".
    fn child_floor(&self, lo: usize, hi: usize, depth: usize, b: u8) -> usize {
        lo + self.terms[lo..hi].partition_point(|(t, _)| t.get(depth).is_none_or(|x| *x < b))
    }

    /// First index in `[lo, hi)` whose term's byte at `depth` is > `b`; terms
    /// without such a byte sort as "not greater" and never enter child ranges.
    fn child_ceiling(&self, lo: usize, hi: usize, depth: usize, b: u8) -> usize {
        lo + self.terms[lo..hi].partition_point(|(t, _)| t.get(depth).is_none_or(|x| *x <= b))
    }

    /// Total docFreq over every accepted term.
    #[must_use]
    pub fn doc_freq_sum(&mut self, df_prefix: &[u64]) -> u64 {
        let mut sink = DfSumSink {
            terms: self.terms,
            df_prefix,
            total: 0,
        };
        self.visit(&mut sink);
        sink.total
    }

    /// Every accepted `(term, meta)` in dictionary order: one merge loop over
    /// singles and bulk ranges by start index (ranges are disjoint and ascending).
    #[must_use]
    pub fn intersect(&mut self) -> Vec<(Vec<u8>, crate::codec::postings_reader::TermMeta)> {
        let mut sink = CollectSink::default();
        self.visit(&mut sink);
        let CollectSink {
            matches, ranges, ..
        } = sink;
        let mut out = Vec::new();
        let mut mi = 0usize;
        let mut ri = 0usize;
        loop {
            let next_match = matches.get(mi).copied();
            let next_range = ranges.get(ri).copied();
            let (Some(m), Some((from, end))) = (next_match, next_range) else {
                break;
            };
            if from <= m {
                out.extend(self.terms[from..end].iter().cloned());
                ri += 1;
                while matches.get(mi).is_some_and(|&x| x < end) {
                    mi += 1;
                }
            } else {
                out.push(self.terms[m].clone());
                mi += 1;
            }
        }
        // tail: singles then remaining bulk ranges (all past the last merge point)
        while let Some(&m) = matches.get(mi) {
            out.push(self.terms[m].clone());
            mi += 1;
        }
        while let Some(&(from, end)) = ranges.get(ri) {
            out.extend(self.terms[from..end].iter().cloned());
            ri += 1;
        }
        out
    }
}

/// First index in `[from, to)` whose term does NOT start with `prefix`.
fn range_end_bounded(
    terms: &[(Vec<u8>, crate::codec::postings_reader::TermMeta)],
    from: usize,
    to: usize,
    prefix: &[u8],
) -> usize {
    let mut lo = from;
    let mut hi = to;
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if terms[mid].0.starts_with(prefix) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Sums docFreq over the visited singles and bulk ranges.
struct DfSumSink<'a> {
    terms: &'a [(Vec<u8>, crate::codec::postings_reader::TermMeta)],
    /// cumulative docFreq over `terms` (empty: scan ranges linearly)
    df_prefix: &'a [u64],
    total: u64,
}

impl WalkSink for DfSumSink<'_> {
    fn on_match(&mut self, i: usize) {
        self.total = self
            .total
            .saturating_add(u64::from(self.terms[i].1.doc_freq));
    }

    fn on_range(&mut self, from: usize, end: usize) {
        if self.df_prefix.is_empty() {
            let sum = self.terms[from..end]
                .iter()
                .map(|(_, meta)| u64::from(meta.doc_freq))
                .sum::<u64>();
            self.total = self.total.saturating_add(sum);
        } else {
            // the prefix sums are monotone: one subtraction per range
            self.total = self
                .total
                .saturating_add(self.df_prefix[end] - self.df_prefix[from]);
        }
    }
}

/// Materializes the visited singles and bulk ranges in dictionary order.
#[derive(Default)]
struct CollectSink {
    matches: Vec<usize>,
    ranges: Vec<(usize, usize)>,
}

impl WalkSink for CollectSink {
    fn on_match(&mut self, i: usize) {
        self.matches.push(i);
    }

    fn on_range(&mut self, from: usize, end: usize) {
        self.ranges.push((from, end));
    }
}

impl Automaton {
    /// The doc-freq sum over the sorted dictionary for the terms this automaton
    /// accepts, pruning dead prefixes and bulk-summing universal subtrees
    /// (Lucene's `IntersectTermsEnum` counting path, #39). `df_prefix` carries
    /// the dictionary's cumulative docFreq (`df_prefix()[i]` = sum of the first
    /// `i` entries); a universal range then costs one subtraction. Pass empty
    /// to sum ranges linearly.
    #[must_use]
    pub fn walk_doc_freqs(
        &self,
        terms: &[(Vec<u8>, crate::codec::postings_reader::TermMeta)],
        df_prefix: &[u64],
    ) -> u64 {
        SortedWalk::new(terms, self).doc_freq_sum(df_prefix)
    }

    /// Every accepted `(term, meta)` from the sorted dictionary, in order, with the
    /// same pruning (match sets must stay exactly equal to the per-term scan).
    #[must_use]
    pub fn intersect_terms(
        &self,
        terms: &[(Vec<u8>, crate::codec::postings_reader::TermMeta)],
    ) -> Vec<(Vec<u8>, crate::codec::postings_reader::TermMeta)> {
        SortedWalk::new(terms, self).intersect()
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;

    fn naive_in_range(t: &[u8], lo: Option<&[u8]>, hi: Option<&[u8]>, il: bool, iu: bool) -> bool {
        if let Some(l) = lo {
            let c = t.cmp(l);
            if c == std::cmp::Ordering::Less || (c == std::cmp::Ordering::Equal && !il) {
                return false;
            }
        }
        if let Some(h) = hi {
            let c = t.cmp(h);
            if c == std::cmp::Ordering::Greater || (c == std::cmp::Ordering::Equal && !iu) {
                return false;
            }
        }
        true
    }

    #[test]
    fn byte_range_agrees_with_a_naive_byte_compare() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alphabet: Vec<u8> = (0x61..=0x66).chain(0x2d..=0x2e).collect();
        let mut terms: Vec<Vec<u8>> = Vec::new();
        for _ in 0..600 {
            let n = (next() % 5) as usize;
            let mut t = Vec::with_capacity(n);
            for _ in 0..n {
                t.push(alphabet[(next() % alphabet.len() as u64) as usize]);
            }
            terms.push(t);
        }
        for _ in 0..4000 {
            let a = &terms[(next() % terms.len() as u64) as usize];
            let b = &terms[(next() % terms.len() as u64) as usize];
            let (lo, hi, il, iu) = if a <= b {
                (
                    Some(a.as_slice()),
                    Some(b.as_slice()),
                    next() % 2 == 0,
                    next() % 2 == 0,
                )
            } else {
                (
                    Some(b.as_slice()),
                    Some(a.as_slice()),
                    next() % 2 == 0,
                    next() % 2 == 0,
                )
            };
            let aut = Automaton::compile(&Nfa::byte_range(lo, hi, il, iu));
            for t in &terms {
                assert_eq!(
                    aut.run(t),
                    naive_in_range(t, lo, hi, il, iu),
                    "range {lo:?}..{hi:?} il={il} iu={iu} term {t:?}"
                );
            }
        }
        // open bounds
        let open_lo = Automaton::compile(&Nfa::byte_range(Some(b"cc"), None, true, false));
        assert!(open_lo.run(b"cc"));
        assert!(open_lo.run(b"ccd"));
        assert!(!open_lo.run(b"cb"));
        let open_hi = Automaton::compile(&Nfa::byte_range(None, Some(b"ce"), false, false));
        assert!(open_hi.run(b""));
        assert!(open_hi.run(b"cd"));
        assert!(!open_hi.run(b"ce"));
        assert!(!open_hi.run(b"cef"));
        // lo == hi
        let point = Automaton::compile(&Nfa::byte_range(Some(b"ab"), Some(b"ab"), true, true));
        assert!(point.run(b"ab"));
        assert!(!point.run(b"aba"));
        assert!(!point.run(b"aa"));
    }
}

#[cfg(test)]
mod walk_tests {
    use super::*;
    use crate::codec::postings_reader::TermMeta;

    fn meta(df: u32) -> TermMeta {
        TermMeta {
            doc_freq: df,
            total_term_freq: u64::from(df),
            doc_start_fp: 0,
            pos_start_fp: 0,
            pay_start_fp: 0,
            last_pos_block_offset: -1,
            singleton_doc_id: -1,
        }
    }

    fn naive_doc_freq(aut: &Automaton, terms: &[(Vec<u8>, TermMeta)]) -> u64 {
        terms
            .iter()
            .filter(|(t, _)| aut.run(t))
            .map(|(_, m)| u64::from(m.doc_freq))
            .sum()
    }

    fn naive_intersect(aut: &Automaton, terms: &[(Vec<u8>, TermMeta)]) -> Vec<Vec<u8>> {
        terms
            .iter()
            .filter(|(t, _)| aut.run(t))
            .map(|(t, _)| t.clone())
            .collect()
    }

    fn check(aut: &Automaton, terms: &[(Vec<u8>, TermMeta)]) {
        // the descent reads the dictionary as the segment writer produces it:
        // sorted; the naive comparators are order-agnostic
        let mut terms = terms.to_vec();
        terms.sort_by(|a, b| a.0.cmp(&b.0));
        let terms = terms.as_slice();
        let mut walk = SortedWalk::new(terms, aut);
        assert_eq!(
            walk.doc_freq_sum(&[]),
            naive_doc_freq(aut, terms),
            "count mismatch for {:?}",
            terms
                .iter()
                .map(|(t, _)| String::from_utf8_lossy(t))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            walk.intersect()
                .iter()
                .map(|(t, _)| t.clone())
                .collect::<Vec<_>>(),
            naive_intersect(aut, terms),
            "match-set mismatch"
        );
    }

    fn dict() -> Vec<(Vec<u8>, TermMeta)> {
        [
            ("bar", 3),
            ("bare", 1),
            ("bark", 2),
            ("car", 5),
            ("care", 7),
            ("carp", 11),
            ("cart", 13),
            ("core", 17),
            ("door", 19),
            ("forest", 23),
            ("formal", 29),
            ("format", 31),
            ("form", 37),
            ("forge", 41),
        ]
        .into_iter()
        .map(|(t, df)| (t.as_bytes().to_vec(), meta(df)))
        .collect()
    }

    #[test]
    fn pruned_walk_equals_per_term_scan() {
        let terms = dict();
        check(&Automaton::compile(&Nfa::word(b"bark")), &terms);
        check(&Automaton::compile(&Nfa::word(b"care")), &terms);
        check(&Automaton::compile(&Nfa::word(b"zzz")), &terms);
        // prefix-like: matches care, carp, cart (b/bare/bark via ?? no)
        check(
            &Automaton::compile(&Nfa::concat(&Nfa::word(b"car"), &Nfa::any_string())),
            &terms,
        );
        // wildcard across shared prefixes
        check(
            &Automaton::compile(&Nfa::concat(&Nfa::word(b"for"), &Nfa::any_string())),
            &terms,
        );
    }

    #[test]
    fn pruned_walk_matches_fuzzy_and_wildcard_automata() {
        let terms = dict();
        let fuzzy = Automaton::compile(&Nfa::levenshtein(b"cart", 1));
        check(&fuzzy, &terms);
        let fuzzy2 = Automaton::compile(&Nfa::levenshtein(b"fore", 2));
        check(&fuzzy2, &terms);
        let wild = Automaton::compile(&Nfa::concat(&Nfa::word(b"c"), &Nfa::any_string()));
        check(&wild, &terms);
    }

    /// Deterministic pseudo-random dictionary: the pruned shortcuts (dead-prefix
    /// skips, universal bulk ranges) must reproduce the naive scan exactly.
    #[test]
    fn pruned_walk_random_dictionaries_match_naive() {
        let mut seed = 0x1234_5678_u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % 97
        };
        for round in 0..8 {
            let alphabet: &[u8] = if round % 2 == 0 { b"abc" } else { b"ab" };
            let mut terms: Vec<(Vec<u8>, TermMeta)> = Vec::new();
            let mut prev: Vec<u8> = Vec::new();
            for _ in 0..200 {
                // mostly extend the previous term: heavy shared prefixes
                let t = if !prev.is_empty() && next() % 3 != 0 {
                    let mut t = prev.clone();
                    t.push(alphabet[(next() as usize) % alphabet.len()]);
                    t
                } else {
                    let len = 1 + (next() as usize) % 4;
                    (0..len)
                        .map(|_| alphabet[(next() as usize) % alphabet.len()])
                        .collect::<Vec<_>>()
                };
                prev = t.clone();
                terms.push((t, meta(u32::try_from(next() % 50).unwrap_or(1) + 1)));
            }
            // the walk's binary-search skips need the dictionary order the segment
            // reader guarantees; the generator doesn't, so restore it here
            terms.sort_by(|a, b| a.0.cmp(&b.0));
            terms.dedup_by(|a, b| a.0 == b.0);
            for pat in ["a", "ab", "abc", "aab", "b", "c"] {
                let aut = Automaton::compile(&Nfa::levenshtein(pat.as_bytes(), 1));
                check(&aut, &terms);
            }
            let wild = Automaton::compile(&Nfa::concat(&Nfa::word(b"a"), &Nfa::any_string()));
            check(&wild, &terms);
        }
    }
}
