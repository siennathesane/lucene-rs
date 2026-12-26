//! Deleted-documents bitset (Lucene's live docs), one generation per file.

use crate::codec::store::{In, Out};
use crate::error::{Result, corrupt};
use crate::index::codec_util::{check_header, write_footer, write_header};
use crate::num::usize_from;

const SOFT_CODEC: &str = "LuceneRsSoftDeletes";
const VERSION: u32 = 1;

/// Soft-deleted documents of one segment (Lucene's `_soft_deletes`): a set bit means
/// the document is marked deleted but its data still lives in the segment.
///
/// Encoded in the same layout as live docs, under its own codec, in
/// `{name}_soft{gen}.sdel` files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoftDeletes {
    words: Vec<u64>,
    max_doc: u32,
}

impl SoftDeletes {
    #[must_use]
    pub fn all_clear(max_doc: u32) -> Self {
        Self {
            words: vec![0; usize_from(max_doc).div_ceil(64)],
            max_doc,
        }
    }
    #[inline]
    #[must_use]
    pub fn get(&self, doc: u32) -> bool {
        self.words
            .get(usize_from(doc >> 6))
            .is_some_and(|w| w >> (doc & 63) & 1 != 0)
    }
    /// Marks `doc` soft-deleted; returns true if it was not yet marked.
    pub fn mark(&mut self, doc: u32) -> bool {
        let Some(w) = self.words.get_mut(usize_from(doc >> 6)) else {
            return false;
        };
        let was = *w >> (doc & 63) & 1 != 0;
        *w |= 1u64 << (doc & 63);
        !was
    }
    #[must_use]
    pub fn num_marked(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
    /// Drops marks at or above `max_doc` (post-merge remap bound).
    pub(crate) fn truncate(&mut self, max_doc: u32) {
        let n = usize_from(max_doc).div_ceil(64);
        self.words.truncate(n);
        if let Some(last) = self.words.last_mut()
            && max_doc & 63 != 0
        {
            *last &= (1u64.wrapping_shl(max_doc & 63)).wrapping_sub(1);
        }
    }
    #[must_use]
    pub const fn max_doc(&self) -> u32 {
        self.max_doc
    }
    #[must_use]
    pub fn iter_marked(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (wi, &w) in self.words.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let b = usize::try_from(u64::from(w.trailing_zeros())).unwrap_or(usize::MAX);
                let doc = wi.saturating_mul(64).saturating_add(b);
                out.push(u32::try_from(doc).unwrap_or(u32::MAX));
                w &= w.wrapping_sub(1);
            }
        }
        out
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Out::new();
        write_header(&mut out, SOFT_CODEC, VERSION);
        out.write_vint(self.max_doc);
        for &w in &self.words {
            out.write_long(w);
        }
        write_footer(&mut out);
        out.buf
    }

    pub(crate) fn decode(data: &[u8], expected_max_doc: u32, file: &str) -> Result<Self> {
        let start = check_header(data, SOFT_CODEC, VERSION, file)?;
        let mut i = In::new(data, start);
        let max_doc = i.read_vint();
        if max_doc != expected_max_doc {
            return Err(corrupt(format!(
                "{file}: maxDoc {max_doc} != {expected_max_doc}"
            )));
        }
        let n = usize_from(max_doc).div_ceil(64);
        if data.len().saturating_sub(i.pos) < n.saturating_mul(8) {
            return Err(corrupt(format!("{file}: truncated")));
        }
        let words = (0..n).map(|_| i.read_long()).collect();
        Ok(Self { words, max_doc })
    }
}

/// Bit set where a set bit means the document is live (not deleted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveDocs {
    words: Vec<u64>,
    max_doc: u32,
}

impl LiveDocs {
    /// From a `.liv` bit set's raw words (the Lucene90 live docs layout).
    pub(crate) const fn from_words(words: Vec<u64>, max_doc: u32) -> Self {
        Self { words, max_doc }
    }

    /// The raw words (set bit = live), the Lucene90 `.liv` body.
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    #[must_use]
    pub fn all_live(max_doc: u32) -> Self {
        let mut words = vec![u64::MAX; usize_from(max_doc).div_ceil(64)];
        if let (Some(last), true) = (words.last_mut(), !max_doc.is_multiple_of(64)) {
            *last = !(u64::MAX << (max_doc & 63));
        }
        Self { words, max_doc }
    }
    #[inline]
    #[must_use]
    pub fn get(&self, doc: u32) -> bool {
        self.words
            .get(usize_from(doc >> 6))
            .is_some_and(|w| w >> (doc & 63) & 1 != 0)
    }
    /// Marks `doc` live again (recovery of a materialized soft delete); returns
    /// false for out-of-range docs.
    pub fn restore(&mut self, doc: u32) -> bool {
        let Some(w) = self.words.get_mut(usize_from(doc >> 6)) else {
            return false;
        };
        let was = *w >> (doc & 63) & 1 == 0;
        *w |= 1u64 << (doc & 63);
        was
    }
    /// Marks `doc` deleted; returns true if it was live (false also for out-of-range docs).
    pub fn delete(&mut self, doc: u32) -> bool {
        let Some(w) = self.words.get_mut(usize_from(doc >> 6)) else {
            return false;
        };
        let was = *w >> (doc & 63) & 1 != 0;
        *w &= !(1u64 << (doc & 63));
        was
    }
    #[must_use]
    pub fn num_live(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
    #[must_use]
    pub const fn max_doc(&self) -> u32 {
        self.max_doc
    }

    pub(crate) fn decode(data: &[u8], expected_max_doc: u32, file: &str) -> Result<Self> {
        let start = check_header(data, CODEC, VERSION, file)?;
        let mut i = In::new(data, start);
        let max_doc = i.read_vint();
        if max_doc != expected_max_doc {
            return Err(corrupt(format!(
                "{file}: maxDoc {max_doc} != {expected_max_doc}"
            )));
        }
        let n = usize_from(max_doc).div_ceil(64);
        if data.len().saturating_sub(i.pos) < n.saturating_mul(8) {
            return Err(corrupt(format!("{file}: truncated")));
        }
        let words = (0..n).map(|_| i.read_long()).collect();
        Ok(Self { words, max_doc })
    }
}
