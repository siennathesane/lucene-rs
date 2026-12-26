//! Term dictionary: per field, sorted terms in blocks of up to 32, prefix-compressed, each entry
//! carrying the term's postings metadata. An in-memory index of every block's first term (the
//! role Lucene's `BlockTree` FST plays) makes a lookup one binary search plus one block scan.
// Numeric kernel ported 1:1 from Lucene: indexes, offsets and integer casts mirror the Java
// source and sit on hot paths, so the numeric lints are relaxed here (and only here). Slice
// indexing stays bounds-checked: a corrupt index panics, it never reads out of bounds.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss
)]

use crate::codec::postings_writer::TermMeta;

pub struct TermsIter<'a> {
    terms: std::vec::IntoIter<(Vec<u8>, TermMeta)>,
    current: (Vec<u8>, TermMeta),
    _marker: std::marker::PhantomData<&'a ()>,
}

impl TermsIter<'_> {
    pub(crate) fn materialized(terms: Vec<(Vec<u8>, TermMeta)>) -> Self {
        Self {
            terms: terms.into_iter(),
            current: (Vec::new(), TermMeta::default()),
            _marker: std::marker::PhantomData,
        }
    }

    /// The next term and its metadata (a lending iterator: the slice lives until the next call).
    pub fn next(&mut self) -> Option<(&[u8], TermMeta)> {
        let (term, meta) = self.terms.next()?;
        self.current = (term, meta);
        Some((self.current.0.as_slice(), self.current.1))
    }
}
