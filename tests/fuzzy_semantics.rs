//! Fuzzy query semantics: the automaton must implement Lucene's `FuzzyQuery` defaults —
//! the full term within Damerau-Levenshtein distance `max_edits` (adjacent transpositions
//! counted as one edit), no prefix anchoring — verified against a brute-force DP.
// The DP reference is a test-only oracle: unchecked arithmetic and indexing keep it
// readable next to the textbook recurrence.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::as_conversions,
    clippy::needless_range_loop,
    clippy::byte_char_slices
)]

use lucene_rs::automaton::{Automaton, Nfa};

/// True Damerau-Levenshtein with adjacent transpositions (Lucene semantics).
fn damerau(a: &[u8], b: &[u8]) -> usize {
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = best;
        }
    }
    d[a.len()][b.len()]
}

fn fuzzy_automaton(term: &[u8], max_edits: usize) -> Automaton {
    Automaton::compile(&Nfa::levenshtein(term, max_edits))
}

#[test]
fn fuzzy_automaton_semantics() {
    let a = fuzzy_automaton(b"and", 1);
    for (s, want) in [
        // edit 0
        ("and", true),
        // insertions
        ("ands", true),
        ("anda", true),
        ("annd", true),
        ("xand", true),
        // deletions
        ("ad", true),
        ("an", true),
        ("ans", true),
        ("nd", true),
        // substitutions (including the first byte — no anchoring)
        ("abd", true),
        ("aad", true),
        ("bnd", true),
        ("andd", true),
        ("andy", true),
        // adjacent transpositions
        ("nad", true),
        ("adn", true),
        // two or more edits
        ("andrey", false),
        ("bds", false),
        ("nads", false),
        ("bndd", false),
    ] {
        assert_eq!(a.run(s.as_bytes()), want, "term {s}");
    }
}

#[test]
fn levenshtein_vs_bruteforce_and() {
    let term = b"and";
    let aut = fuzzy_automaton(term, 1);
    // all strings up to length 5 over a small alphabet
    let alphabet = [b'a', b'b', b'd', b'n', b'x'];
    let mut words: Vec<Vec<u8>> = vec![vec![]];
    for _ in 0..5 {
        let mut next = Vec::new();
        for w in &words {
            for &c in &alphabet {
                let mut w2 = w.clone();
                w2.push(c);
                next.push(w2);
            }
        }
        words.extend(next);
    }
    let mut checked = 0usize;
    let mut mismatches = Vec::new();
    for w in &words {
        let got = aut.run(w);
        let want = damerau(w, term) <= 1;
        checked += 1;
        if got != want {
            mismatches.push((String::from_utf8_lossy(w).into_owned(), got, want));
        }
    }
    for m in &mismatches {
        eprintln!("MISMATCH {m:?}");
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatches of {checked}",
        mismatches.len()
    );
}

#[test]
fn levenshtein_vs_bruteforce_usb() {
    let term = b"usb";
    let aut = fuzzy_automaton(term, 1);
    let alphabet = [b'u', b's', b'b', b'x', b'y'];
    let mut words: Vec<Vec<u8>> = vec![vec![]];
    for _ in 0..4 {
        let mut next = Vec::new();
        for w in &words {
            for &c in &alphabet {
                let mut w2 = w.clone();
                w2.push(c);
                next.push(w2);
            }
        }
        words.extend(next);
    }
    let mut mismatches = Vec::new();
    let mut checked = 0usize;
    for w in &words {
        let got = aut.run(w);
        let want = damerau(w, term) <= 1;
        checked += 1;
        if got != want {
            mismatches.push((String::from_utf8_lossy(w).into_owned(), got, want));
        }
    }
    for m in mismatches.iter().take(20) {
        eprintln!("MISMATCH {m:?}");
    }
    eprintln!("checked {checked} mismatches {}", mismatches.len());
    assert!(mismatches.is_empty(), "mismatches: {mismatches:?}");
}

#[test]
fn levenshtein_distance_two() {
    let a = fuzzy_automaton(b"rust", 2);
    for (s, want) in [
        ("rust", true),
        ("rustc", true),
        ("urst", true), // transposition
        ("bust", true),
        ("rrust", true),
        ("st", true), // two deletions
        ("ruby", true),
        ("burst", true),  // "rust" -> "brust" (insert b) -> transpose ru = 2 edits
        ("rocks", false), // 3+ edits
        ("unrelated", false),
    ] {
        assert_eq!(a.run(s.as_bytes()), want, "term {s}");
    }
}

#[test]
fn levenshtein_vs_bruteforce_rust() {
    let term = b"rust";
    let aut = fuzzy_automaton(term, 1);
    let alphabet = [b'r', b'u', b's', b't', b'c', b'x'];
    let mut words: Vec<Vec<u8>> = vec![vec![]];
    for _ in 0..6 {
        let mut next = Vec::new();
        for w in &words {
            for &c in &alphabet {
                let mut w2 = w.clone();
                w2.push(c);
                next.push(w2);
            }
        }
        words.extend(next);
    }
    let mut mismatches = Vec::new();
    for w in &words {
        let got = aut.run(w);
        let want = damerau(w, term) <= 1;
        if got != want {
            mismatches.push((String::from_utf8_lossy(w).into_owned(), got, want));
        }
    }
    for m in mismatches.iter().take(20) {
        eprintln!("MISMATCH {m:?}");
    }
    eprintln!("mismatches {}", mismatches.len());
    assert!(mismatches.is_empty(), "mismatches: {mismatches:?}");
}

#[test]
fn fuzzy_front_edits() {
    let a = fuzzy_automaton(b"rust", 1);
    for (s, want) in [
        ("crust", true),  // front insertion
        ("xrust", true),  // front insertion
        ("ust", true),    // front deletion
        ("rustc", true),  // trailing insertion
        ("rrust", true),  // front doubling
        ("curst", false), // delete c + transpose ur = 2 edits
        ("bust", true),   // front substitution
    ] {
        assert_eq!(a.run(s.as_bytes()), want, "term {s}");
    }
}
