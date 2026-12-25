//! LZ4 block format, ported from the LZ4 specification (the format Lucene's
//! `Lucene90StoredFieldsFormat` uses for its compressed chunks).
//!
//! A block is a sequence of (literals, match) pairs, each introduced by a token byte with
//! 4-bit literal and match-length fields extended by 0..255 bytes, 16-bit little-endian
//! match offsets, and overlap-safe match copies. The encoder is the classic greedy
//! hash-table matcher with a 64 KB window (the block format's maximum reach).
//!
//! Ported 1:1 where the format dictates (the byte layout is the spec, not a project
//! format — chunks must survive independent tooling and mirror Lucene's compression
//! behavior for the size/latency gates).
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing
)]

const MIN_MATCH: usize = 4;
/// The block format's maximum match offset (u16 reach).
const MAX_OFFSET: usize = 1 << 16;
const HASH_LOG: u32 = 16;
const HASH_SIZE: usize = 1 << HASH_LOG;
const MFLIMIT: usize = 12; // end-of-block match-finding stop

#[inline]
const fn hash(seq: u32) -> usize {
    ((seq.wrapping_mul(2_654_435_761) >> (32 - HASH_LOG)) as usize) & (HASH_SIZE - 1)
}

#[inline]
const fn read_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Compresses one LZ4 block (input must be < 2 GB; callers use ≤ 16 KB chunks).
#[must_use]
pub fn compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + input.len() / 255 + 16);
    if input.len() < MFLIMIT + 1 {
        // too short for any match: all literals
        write_literal_run(&mut out, input);
        return out;
    }
    let mut table = vec![0u32; HASH_SIZE];
    let n = input.len();
    let match_stop = n - MFLIMIT; // positions >= match_stop cannot start a match
    let mut anchor = 0usize;
    let mut pos = 0usize;
    while pos <= match_stop {
        // find a match for the 4 bytes at pos
        let seq = read_u32(input, pos);
        let cand = table[hash(seq)] as usize;
        table[hash(seq)] = pos as u32;
        if cand < pos && pos.saturating_sub(cand) <= MAX_OFFSET && read_u32(input, cand) == seq {
            // extend the match forward
            let mut match_len = MIN_MATCH;
            while pos + match_len < n && input[cand + match_len] == input[pos + match_len] {
                match_len += 1;
            }
            let lit_len = pos - anchor;
            write_sequence(
                &mut out,
                input,
                anchor,
                lit_len,
                pos.saturating_sub(cand),
                match_len - MIN_MATCH,
            );
            pos += match_len;
            anchor = pos;
        } else {
            pos += 1;
        }
    }
    // trailing literals (the last sequence carries no match). When the final match
    // ends exactly at the input end this is a no-op token (lit 0, no match part);
    // the Lucene stored-fields writer strips it via [`compress_block`] because
    // Lucene's streams never carry it and its reader decodes by production size.
    write_literal_run(&mut out, &input[anchor..]);
    out
}

fn write_literal_run(out: &mut Vec<u8>, literals: &[u8]) {
    let lit_len = literals.len();
    if lit_len < 15 {
        out.push((lit_len as u8) << 4);
    } else {
        out.push(0xF0);
        push_len(out, lit_len - 15);
    }
    out.extend_from_slice(literals);
}

fn write_sequence(
    out: &mut Vec<u8>,
    input: &[u8],
    anchor: usize,
    lit_len: usize,
    offset: usize,
    match_code: usize, // match_len - MIN_MATCH
) {
    let mut token = 0u8;
    if lit_len < 15 {
        token |= (lit_len as u8) << 4;
    } else {
        token |= 0xF0;
    }
    if match_code < 15 {
        token |= match_code as u8;
    } else {
        token |= 0x0F;
    }
    out.push(token);
    if lit_len >= 15 {
        push_len(out, lit_len - 15);
    }
    out.extend_from_slice(&input[anchor..anchor + lit_len]);
    out.push(offset as u8);
    out.push((offset >> 8) as u8);
    if match_code >= 15 {
        push_len(out, match_code - 15);
    }
}

fn push_len(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

/// Decompresses one LZ4 block.
///
/// # Errors
/// Errors on truncated, malformed or out-of-range sequences.
pub fn decompress(input: &[u8], expected_len: usize) -> crate::error::Result<Vec<u8>> {
    decompress_with_dict(input, expected_len, &[])
}

/// Decompresses one LZ4 block whose matches may reference a preset dictionary.
///
/// Lucene's `LZ4WithPresetDict` mode seeds every sub block's window with the chunk
/// dictionary. Returns only the newly produced bytes.
///
/// # Errors
/// Errors on truncated, malformed or out-of-range sequences.
pub fn decompress_with_dict(
    input: &[u8],
    expected_len: usize,
    dict: &[u8],
) -> crate::error::Result<Vec<u8>> {
    use crate::error::{Error, corrupt};
    let _ = Error::Corrupt; // keep the import honest if the macro path changes
    let seed_len = dict.len().min(1 << 16);
    let seed = &dict[dict.len() - seed_len..];
    let mut out = Vec::with_capacity(expected_len + seed_len);
    out.extend_from_slice(seed);
    let mut pos = 0usize;
    loop {
        // production complete: stop before any bytes that belong to later
        // structures (an unbounded slice here may trail a footer)
        if out.len() - seed_len == expected_len {
            return Ok(out.split_off(seed_len));
        }
        if pos >= input.len() {
            // the stream ended right after a match: valid LZ4 when the production
            // matches the expected length
            if out.len() == expected_len {
                return Ok(out);
            }
            return Err(corrupt("lz4: truncated block"));
        }
        let token = input[pos];
        pos += 1;
        // literals
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let b = *input
                    .get(pos)
                    .ok_or_else(|| corrupt("lz4: truncated literal length"))?;
                pos += 1;
                lit_len += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }
        if lit_len > 0 {
            let end = pos
                .checked_add(lit_len)
                .filter(|e| *e <= input.len())
                .ok_or_else(|| corrupt("lz4: truncated literals"))?;
            out.extend_from_slice(&input[pos..end]);
            pos = end;
        }
        // production complete: a block's final sequence carries literals only,
        // and the slice here may trail later structures (Lucene decodes by
        // production size, not by slice end)
        if out.len() - seed_len == expected_len {
            return Ok(out.split_off(seed_len));
        }
        if pos == input.len() {
            // the last sequence carried no match; production is complete
            return Ok(out.split_off(seed_len));
        }
        if pos == input.len() {
            // the stream ended with a match whose production completes the block
            // (valid LZ4; Lucene's stored-fields reader decodes such streams)
            if out.len() == expected_len {
                return Ok(out);
            }
            return Err(corrupt("lz4: truncated literals"));
        }
        // match
        let offset = usize::from(
            *input
                .get(pos)
                .ok_or_else(|| corrupt("lz4: truncated offset"))?,
        ) | (usize::from(
            *input
                .get(pos + 1)
                .ok_or_else(|| corrupt("lz4: truncated offset"))?,
        ) << 8);
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(corrupt("lz4: invalid match offset"));
        }
        let mut match_code = usize::from(token & 0x0F);
        if match_code == 15 {
            loop {
                let b = *input
                    .get(pos)
                    .ok_or_else(|| corrupt("lz4: truncated match length"))?;
                pos += 1;
                match_code += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }
        let match_len = match_code + MIN_MATCH;
        let start = out.len().saturating_sub(offset);
        for k in 0..match_len {
            // byte-at-a-time copy handles overlaps safely
            let b = out[start + k];
            out.push(b);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::manual_is_multiple_of
    )]
    use super::*;

    fn roundtrip(input: &[u8]) {
        let compressed = compress(input);
        let out = decompress(&compressed, input.len()).unwrap();
        assert_eq!(out, input);
    }

    #[test]
    fn lz4_roundtrip_basic() {
        roundtrip(b"");
        roundtrip(b"a");
        roundtrip(b"abcabcabcabcabcabcabcabcabcabc");
        roundtrip(b"the quick brown fox jumps over the lazy dog");
    }

    #[test]
    fn lz4_roundtrip_overlap() {
        // long runs exercise overlap copies
        roundtrip(&vec![b'x'; 4096]);
        roundtrip(&[b'a'; 3]); // no match possible
        roundtrip(&[b'a'; 5]);
    }

    #[test]
    fn lz4_roundtrip_random() {
        let mut state = 0x1234_5678u64;
        let mut input = Vec::with_capacity(70_000);
        // compressible body: words of 2-6 identical letters plus noise, like natural text
        while input.len() < 70_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let word_len = 2 + (state >> 40) % 5;
            let letter = b'a' + ((state >> 44) % 8) as u8;
            for _ in 0..word_len {
                input.push(letter);
            }
            input.push(if (state >> 48) % 16 == 0 {
                (state >> 33) as u8
            } else {
                b' '
            });
        }
        roundtrip(&input);
        let c = compress(&input);
        // sanity: compressible input must actually shrink
        assert!(
            c.len() < input.len() * 3 / 4,
            "ratio {}",
            c.len() as f64 / input.len() as f64
        );
    }

    #[test]
    fn lz4_rejects_bad_offsets() {
        // a token claiming a match with no prior output
        let bad = [0x11, b'a', 0x01, 0x00];
        assert!(decompress(&bad, 10).is_err());
    }
}
