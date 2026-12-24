// SPDX-License-Identifier: MIT
//! Compact semantic (`jepa_512`, 512 x IEEE-754 FP16 = 1,024 B) and hashed lexical
//! Key A2 (`<= 32` `(u64_hash, u16_tf)` pairs = `<= 320 B`) indexing & hybrid retrieval.
//!
//! Zero raw source text is ever stored in either representation.

use crate::hash::{f16_to_f32, f32_to_f16};
use std::collections::HashMap;

pub const JEPA_DIM: usize = 512;
pub const KEY_A2_MAX_TERMS: usize = 32;

/// Origin of the stored 512-dim FP16 semantic vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum JepaSourceTag {
    TextSketch512 = 0,
    WsigProjected512 = 1,
    GoodViewJepa512 = 2,
}

impl JepaSourceTag {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::TextSketch512),
            1 => Some(Self::WsigProjected512),
            2 => Some(Self::GoodViewJepa512),
            _ => None,
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic keyed 64-bit hash (one-way; zero raw text stored in index).
pub fn hash_term_64(term: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ 0xa4a3_0002_512a_2026;
    for &b in term.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h)
}

pub(crate) fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "not"
            | "for"
            | "nor"
            | "with"
            | "from"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "this"
            | "that"
            | "these"
            | "those"
            | "is"
            | "am"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "can"
            | "could"
            | "may"
            | "might"
            | "must"
            | "of"
            | "in"
            | "on"
            | "at"
            | "by"
            | "to"
            | "as"
            | "it"
            | "its"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "they"
            | "them"
            | "their"
            | "he"
            | "she"
            | "him"
            | "her"
            | "his"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "when"
            | "where"
            | "why"
            | "how"
            | "all"
            | "any"
            | "some"
            | "no"
            | "if"
            | "then"
            | "else"
            | "about"
            | "just"
            | "only"
            | "very"
            | "also"
            | "than"
            | "such"
            | "pub"
            | "fn"
            | "let"
            | "mut"
            | "const"
            | "var"
            | "def"
            | "return"
            | "true"
            | "false"
            | "none"
            | "null"
    )
}

/// Byte offsets and normalized tokens shared by Key A2, BM25 and viewport matching.
pub(crate) fn terms(text: &str) -> impl Iterator<Item = (usize, String)> + '_ {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|word| word.len() >= 2)
        .filter_map(move |word| {
            let offset = word.as_ptr() as usize - text.as_ptr() as usize;
            let normalized = word.to_ascii_lowercase();
            (!is_stopword(&normalized)).then_some((offset, normalized))
        })
}

fn normalize_tokens(text: &str) -> Vec<String> {
    terms(text).map(|(_, word)| word).collect()
}

/// Computes compact hashed lexical Key A2 signature (`<= 32` `(u64_hash, u16_tf)` pairs).
/// Stripped of stop-words and formatting; stores ONLY one-way hashes + term frequencies.
pub fn extract_key_a2(text: &str) -> Vec<(u64, u16)> {
    let tokens = normalize_tokens(text);
    let mut counts: HashMap<u64, u16> = HashMap::new();
    for tok in &tokens {
        let h = hash_term_64(tok);
        let entry = counts.entry(h).or_insert(0);
        *entry = entry.saturating_add(1);
    }
    let mut pairs: Vec<(u64, u16)> = counts.into_iter().collect();
    // Deterministic ranking: higher TF first, tie-break by hash ascending.
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(KEY_A2_MAX_TERMS);
    pairs
}

fn l2_normalize_to_f16(acc: &[f32; JEPA_DIM]) -> [u16; JEPA_DIM] {
    let mut norm_sq: f64 = 0.0;
    for &v in acc.iter() {
        if v.is_finite() {
            let fv = v as f64;
            norm_sq += fv * fv;
        }
    }
    let inv_norm = if norm_sq > 1e-18 {
        (1.0 / norm_sq.sqrt()) as f32
    } else {
        0.0f32
    };
    let mut out = [0u16; JEPA_DIM];
    for (i, &v) in acc.iter().enumerate() {
        let scaled = if v.is_finite() { v * inv_norm } else { 0.0 };
        out[i] = f32_to_f16(scaled);
    }
    out
}

/// Deterministic sparse Johnson-Lindenstrauss projection of a `fovea-kv` `W_sig` vector
/// (`n_embd` floats) into unit-normalized 512-dim IEEE-754 FP16 (`jepa_512`, 1,024 B).
pub fn project_wsig_to_jepa512(wsig: &[f32]) -> [u16; JEPA_DIM] {
    const FANOUT: usize = 16;
    let mut acc = [0.0f32; JEPA_DIM];
    if wsig.is_empty() {
        return [0u16; JEPA_DIM];
    }
    for (j, &val) in wsig.iter().enumerate() {
        if !val.is_finite() || val == 0.0 {
            continue;
        }
        let base_seed = (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5120_a4a3_0002_f0ea;
        for k in 0..FANOUT {
            let r = splitmix64(base_seed.wrapping_add((k as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)));
            let bucket = (r as usize) & (JEPA_DIM - 1);
            let sign = if ((r >> 63) & 1) == 0 { 1.0f32 } else { -1.0f32 };
            acc[bucket] += sign * val;
        }
    }
    l2_normalize_to_f16(&acc)
}

/// Deterministic text-only 512-dim FP16 semantic sketch (used for cold offline indexing
/// prior to model encoding; zero raw text stored).
pub fn text_to_jepa512_sketch(text: &str) -> [u16; JEPA_DIM] {
    let tokens = normalize_tokens(text);
    let mut acc = [0.0f32; JEPA_DIM];
    for tok in &tokens {
        let h0 = hash_term_64(tok);
        for k in 0..8u64 {
            let r = splitmix64(h0.wrapping_add(k.wrapping_mul(0x94d0_49bb_1331_11eb)));
            let bucket = (r as usize) & (JEPA_DIM - 1);
            let sign = if ((r >> 63) & 1) == 0 { 1.0f32 } else { -1.0f32 };
            acc[bucket] += sign;
        }
        // Character 3-grams for subword resilience
        let b = tok.as_bytes();
        if b.len() >= 3 {
            for win in b.windows(3) {
                let g = ((win[0] as u64) << 16) | ((win[1] as u64) << 8) | (win[2] as u64);
                let r = splitmix64(g ^ 0x7777_3333_aaaa_5555);
                let bucket = (r as usize) & (JEPA_DIM - 1);
                let sign = if ((r >> 63) & 1) == 0 { 0.35f32 } else { -0.35f32 };
                acc[bucket] += sign;
            }
        }
    }
    l2_normalize_to_f16(&acc)
}

/// Cosine similarity between two 512-dim FP16 vectors.
pub fn jepa512_cosine(a: &[u16; JEPA_DIM], b: &[u16; JEPA_DIM]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..JEPA_DIM {
        let fa = f16_to_f32(a[i]) as f64;
        let fb = f16_to_f32(b[i]) as f64;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Key A2 lexical overlap similarity using log-TF cosine between two hashed term-frequency lists.
pub fn key_a2_similarity(query: &[(u64, u16)], doc: &[(u64, u16)], df: &HashMap<u64, usize>, n_docs: usize) -> f32 {
    if query.is_empty() || doc.is_empty() {
        return 0.0;
    }
    let n_f = (n_docs.max(1) as f64) + 1.0;
    let mut doc_map: HashMap<u64, f64> = HashMap::with_capacity(doc.len());
    let mut doc_norm_sq = 0.0f64;
    for &(h, tf) in doc {
        let df_t = df.get(&h).copied().unwrap_or(1) as f64;
        let idf = (n_f / (df_t + 0.5)).ln().max(0.1) + 1.0;
        let w = (1.0 + (tf as f64).ln()) * idf;
        doc_map.insert(h, w);
        doc_norm_sq += w * w;
    }

    let mut dot = 0.0f64;
    let mut q_norm_sq = 0.0f64;
    for &(h, tf) in query {
        let df_t = df.get(&h).copied().unwrap_or(1) as f64;
        let idf = (n_f / (df_t + 0.5)).ln().max(0.1) + 1.0;
        let qw = (1.0 + (tf as f64).ln()) * idf;
        q_norm_sq += qw * qw;
        if let Some(&dw) = doc_map.get(&h) {
            dot += qw * dw;
        }
    }

    let denom = (q_norm_sq * doc_norm_sq).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wsig_jl_projection_preserves_similarity() {
        let mut a = vec![0.0f32; 2560];
        let mut b = vec![0.0f32; 2560];
        let mut c = vec![0.0f32; 2560];
        for i in 0..2560 {
            let x = ((i as f32) * 0.013).sin();
            a[i] = x;
            b[i] = x + 0.1 * ((i as f32) * 0.071).cos();
            c[i] = ((i as f32) * 0.193).cos();
        }
        let ja = project_wsig_to_jepa512(&a);
        let jb = project_wsig_to_jepa512(&b);
        let jc = project_wsig_to_jepa512(&c);
        let sim_ab = jepa512_cosine(&ja, &jb);
        let sim_ac = jepa512_cosine(&ja, &jc);
        assert!(sim_ab > 0.90, "expected high sim_ab, got {sim_ab}");
        assert!(sim_ac.abs() < 0.25, "expected low sim_ac, got {sim_ac}");
    }

    #[test]
    fn test_key_a2_cap_and_no_stopwords() {
        let text = "the and for thermal_shutdown_threshold_mv 1450 reactor_core_alpha coolant_pump";
        let k = extract_key_a2(text);
        assert!(k.len() <= KEY_A2_MAX_TERMS);
        assert!(k.iter().any(|&(h, _)| h == hash_term_64("1450")));
        assert!(!k.iter().any(|&(h, _)| h == hash_term_64("the")));
    }
}
