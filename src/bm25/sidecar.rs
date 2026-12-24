// SPDX-License-Identifier: MIT
//! ANMB0001: ordered corpus digest, varint document lengths, sorted term hashes
//! with delta-coded posting lists, then CRC32 and SHA-256 of the whole body.
use super::{Bm25Index, Bm25Sidecar};
use crate::{crc32_ieee, sha256_bytes, Error, Result, RootPolicy};
use std::io::Read;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"ANMB0001";
fn corrupt() -> Error {
    Error::CorruptFormat("invalid BM25 sidecar".into())
}

fn put(out: &mut Vec<u8>, mut n: usize) {
    while n >= 128 {
        out.push((n as u8) | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).map_err(|_| corrupt())?;
    Ok(bytes)
}

fn number(input: &mut &[u8]) -> Result<usize> {
    let mut n = 0;
    for shift in (0..usize::BITS).step_by(7) {
        let [b] = take(input)?;
        let low = usize::from(b & 127);
        if low > usize::MAX >> shift || (shift > 0 && b == 0) {
            return Err(corrupt());
        }
        n |= low << shift;
        if b < 128 {
            return Ok(n);
        }
    }
    Err(corrupt())
}

impl Bm25Sidecar {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.corpus);
        put(&mut out, self.stats.document_count());
        for &len in &self.stats.lengths {
            put(&mut out, len);
        }
        let mut terms: Vec<_> = self.stats.postings.iter().collect();
        terms.sort_unstable_by_key(|(h, _)| **h);
        for (&h, list) in terms {
            out.extend(h.to_le_bytes());
            put(&mut out, list.len());
            let mut next = 0;
            for &(doc, tf) in list {
                put(&mut out, doc - next);
                put(&mut out, tf);
                next = doc + 1;
            }
        }
        let sha = sha256_bytes(&out);
        out.extend(crc32_ieee(&out).to_le_bytes());
        out.extend(sha);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (mut input, mut trailer) =
            bytes.split_at(bytes.len().checked_sub(36).ok_or_else(corrupt)?);
        if take::<4>(&mut trailer)? != crc32_ieee(input).to_le_bytes()
            || trailer != sha256_bytes(input)
            || &take::<8>(&mut input)? != MAGIC
        {
            return Err(corrupt());
        }
        let corpus = take(&mut input)?;
        let m = number(&mut input)?;
        if m > input.len() {
            return Err(corrupt());
        }
        let mut stats = Bm25Index::default();
        for _ in 0..m {
            stats.lengths.push(number(&mut input)?);
        }
        let mut remaining = stats.lengths.clone();
        let mut prev = None;
        while !input.is_empty() {
            let h = u64::from_le_bytes(take(&mut input)?);
            let df = number(&mut input)?;
            if prev.is_some_and(|p| p >= h) || df == 0 || df > m {
                return Err(corrupt());
            }
            prev = Some(h);
            let mut next = 0usize;
            let mut list = Vec::new();
            for _ in 0..df {
                let doc = next.checked_add(number(&mut input)?).ok_or_else(corrupt)?;
                let tf = number(&mut input)?;
                if doc >= m || tf == 0 {
                    return Err(corrupt());
                }
                remaining[doc] = remaining[doc].checked_sub(tf).ok_or_else(corrupt)?;
                list.push((doc, tf));
                next = doc + 1;
            }
            stats.postings.insert(h, list);
        }
        if remaining.iter().any(|&n| n != 0) {
            return Err(corrupt());
        }
        Ok(Self {
            corpus,
            stats: Arc::new(stats.finish()),
        })
    }

    pub fn save_atomic_under_root(
        &self,
        policy: &RootPolicy,
        root: &str,
        path: &str,
    ) -> Result<usize> {
        match policy.stat_regular_under_root(root, path) {
            Ok(_) | Err(Error::SourceMissing { .. }) => {}
            Err(e) => return Err(e),
        }
        let bytes = self.to_bytes();
        policy.atomic_write_under_root(root, path, &bytes)?;
        Ok(bytes.len())
    }

    pub fn load_verified_under_root(policy: &RootPolicy, root: &str, path: &str) -> Result<Self> {
        Self::from_bytes(&policy.read_all_under_root(root, path)?.0)
    }
}
