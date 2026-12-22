// SPDX-License-Identifier: MIT
//! Compact checksummed `ANMP0002` pointer index (~1.35 KB/entry, strictly `<= 2.0 KB/entry`,
//! zero duplicated source prose/code/conversation text, portable logical root-relative paths,
//! lossless `Option<String>` encoding, and strict bare-filename validation for WarmDiskKv).

use crate::error::{Error, Result};
use crate::hash::{crc32_ieee_parts, hex_encode, sha256_parts};
use crate::jepa::{lex_gated_hybrid_scores, LEX_GATED_ALPHA, LEX_GATED_TAU};
use crate::pointer::{
    ArtifactLifecycle, BirthRole, MountMode, PointerId, PointerRecord, PointerState, SourceRef,
};
use crate::posix_io::{
    normalize_rel_path, validate_bare_filename, RootPolicy, StatHint,
};
use crate::semantic::{
    jepa512_cosine, key_a2_similarity, JepaSourceTag, JEPA_DIM, KEY_A2_MAX_TERMS,
};
use std::collections::HashMap;

pub const ANMP_MAGIC: &[u8; 8] = b"ANMP0002";
pub const ANMP_VERSION: u32 = 4;
pub const ANMP_HEADER_BYTES: usize = 64;

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub pointer_id: PointerId,
    pub hybrid_score: f32,
    pub semantic_score: f32,
    pub key_a2_score: f32,
    /// True when the record's dense vector space (`jepa_source_tag` + `projector_fp`) matched the
    /// active query projection; false when an incompatible record fell back cleanly to Key A2.
    pub dense_space_matched: bool,
}

#[derive(Debug, Default, Clone)]
pub struct PointerIndex {
    records: Vec<PointerRecord>,
    by_id: HashMap<PointerId, usize>,
}

impl PointerIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn records(&self) -> &[PointerRecord] {
        &self.records
    }

    pub fn records_mut(&mut self) -> &mut [PointerRecord] {
        &mut self.records
    }

    pub fn get(&self, id: &PointerId) -> Option<&PointerRecord> {
        self.by_id.get(id).and_then(|&idx| self.records.get(idx))
    }

    pub fn get_mut(&mut self, id: &PointerId) -> Option<&mut PointerRecord> {
        let idx = *self.by_id.get(id)?;
        self.records.get_mut(idx)
    }

    pub fn find_by_page_id(&self, page_id: &str) -> Option<&PointerRecord> {
        self.records.iter().find(|r| match &r.state {
            PointerState::HotKv { page_id: pid, .. } => pid == page_id,
            _ => false,
        })
    }

    pub fn find_by_page_id_mut(&mut self, page_id: &str) -> Option<&mut PointerRecord> {
        self.records.iter_mut().find(|r| match &r.state {
            PointerState::HotKv { page_id: pid, .. } => pid == page_id,
            _ => false,
        })
    }

    pub fn insert(&mut self, mut record: PointerRecord) -> Result<PointerId> {
        if record.source.expected_sha256() != record.source_sha256 {
            return Err(Error::IntegrityMismatch {
                context: "PointerRecord source_sha256 vs SourceRef::expected_sha256".into(),
                expected: hex_encode(&record.source.expected_sha256()),
                observed: hex_encode(&record.source_sha256),
            });
        }
        if let PointerState::WarmDiskKv {
            ref ckvp_filename, ..
        } = record.state
        {
            let _ = validate_bare_filename(ckvp_filename)?;
        }
        if record.key_a2.len() > KEY_A2_MAX_TERMS {
            record.key_a2.truncate(KEY_A2_MAX_TERMS);
        }
        let id = record.pointer_id;
        if let Some(&idx) = self.by_id.get(&id) {
            if let Some(slot) = self.records.get_mut(idx) {
                *slot = record;
            }
        } else {
            let idx = self.records.len();
            self.records.push(record);
            self.by_id.insert(id, idx);
        }
        Ok(id)
    }

    /// Removes all `Tombstoned` records and rebuilds the lookup map. Returns count removed.
    pub fn compact_tombstones(&mut self) -> usize {
        let before = self.records.len();
        self.records
            .retain(|r| !matches!(r.state, PointerState::Tombstoned));
        self.rebuild_map();
        before.saturating_sub(self.records.len())
    }

    fn rebuild_map(&mut self) {
        self.by_id.clear();
        for (idx, rec) in self.records.iter().enumerate() {
            self.by_id.insert(rec.pointer_id, idx);
        }
    }

    /// Hybrid (`W_sig/JEPA + Key A2`) retrieval across all live (non-stale, non-tombstoned) pointers.
    /// Compares dense embeddings ONLY when `(jepa_source_tag, projector_fp)` match the active query
    /// space; incompatible records cleanly fall back to lexical Key A2 scoring (`semantic_score = 0.0`).
    pub fn search_hybrid(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        w_sem: f32,
        w_lex: f32,
        top_k: usize,
    ) -> Vec<SearchHit> {
        let live: Vec<&PointerRecord> = self
            .records
            .iter()
            .filter(|r| !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned))
            .collect();
        if live.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut df: HashMap<u64, usize> = HashMap::new();
        for rec in &live {
            for &(h, _) in &rec.key_a2 {
                *df.entry(h).or_insert(0) += 1;
            }
        }
        let n_docs = live.len();

        let mut hits: Vec<SearchHit> = live
            .iter()
            .map(|rec| {
                let (sem, matched) = match rec.jepa_source_tag {
                    JepaSourceTag::TextSketch512 => (jepa512_cosine(query_jepa_text, &rec.jepa_512), true),
                    tag @ (JepaSourceTag::WsigProjected512 | JepaSourceTag::GoodViewJepa512) => {
                        match query_projector {
                            Some((qv, qtag, qfp)) if qtag == tag && rec.projector_fp == qfp => {
                                (jepa512_cosine(qv, &rec.jepa_512), true)
                            }
                            _ => (0.0, false),
                        }
                    }
                };
                let lex = key_a2_similarity(query_key_a2, &rec.key_a2, &df, n_docs);
                let hybrid = if matched {
                    w_sem * sem + w_lex * lex
                } else {
                    w_lex * lex
                };
                SearchHit {
                    pointer_id: rec.pointer_id,
                    hybrid_score: hybrid,
                    semantic_score: sem,
                    key_a2_score: lex,
                    dense_space_matched: matched,
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.hybrid_score
                .total_cmp(&a.hybrid_score)
                .then_with(|| a.pointer_id.cmp(&b.pointer_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Dev-calibrated Lex-Gated (`tau = 0.16`, `alpha = 0.55`) hybrid retrieval across all live
    /// (non-stale, non-tombstoned) pointers when a Good-View JEPA projector is loaded.
    /// Only computes dense cosine similarity for records whose `(jepa_source_tag, projector_fp)`
    /// match the active query space; incompatible records cleanly fall back to lexical Key A2.
    pub fn search_lex_gated(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        top_k: usize,
    ) -> Vec<SearchHit> {
        let live: Vec<&PointerRecord> = self
            .records
            .iter()
            .filter(|r| !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned))
            .collect();
        if live.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut df: HashMap<u64, usize> = HashMap::new();
        for rec in &live {
            for &(h, _) in &rec.key_a2 {
                *df.entry(h).or_insert(0) += 1;
            }
        }
        let n_docs = live.len();

        let mut dense_scores = Vec::with_capacity(live.len());
        let mut lex_scores = Vec::with_capacity(live.len());
        let mut space_matched = Vec::with_capacity(live.len());
        for rec in &live {
            let (sem, matched) = match rec.jepa_source_tag {
                JepaSourceTag::TextSketch512 => (jepa512_cosine(query_jepa_text, &rec.jepa_512), true),
                tag @ (JepaSourceTag::WsigProjected512 | JepaSourceTag::GoodViewJepa512) => {
                    match query_projector {
                        Some((qv, qtag, qfp)) if qtag == tag && rec.projector_fp == qfp => {
                            (jepa512_cosine(qv, &rec.jepa_512), true)
                        }
                        _ => (0.0, false),
                    }
                }
            };
            let lex = key_a2_similarity(query_key_a2, &rec.key_a2, &df, n_docs);
            dense_scores.push(sem);
            lex_scores.push(lex);
            space_matched.push(matched);
        }

        let fused = if live.len() == 1 && !space_matched[0] {
            vec![lex_scores[0]]
        } else {
            lex_gated_hybrid_scores(&dense_scores, &lex_scores, LEX_GATED_TAU, LEX_GATED_ALPHA)
                .unwrap_or_else(|_| lex_scores.clone())
        };

        let mut hits: Vec<SearchHit> = live
            .iter()
            .enumerate()
            .map(|(i, rec)| SearchHit {
                pointer_id: rec.pointer_id,
                hybrid_score: fused[i],
                semantic_score: dense_scores[i],
                key_a2_score: lex_scores[i],
                dense_space_matched: space_matched[i],
            })
            .collect();

        hits.sort_by(|a, b| {
            b.hybrid_score
                .total_cmp(&a.hybrid_score)
                .then_with(|| a.pointer_id.cmp(&b.pointer_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Serializes the entire index into compact checksummed `ANMP0002` binary bytes
    /// (CRC-32 and SHA-256 authenticate both header prefix `0..28` and payload `64..`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let rec_count = u32::try_from(self.records.len())
            .map_err(|_| Error::ArithmeticOverflow("record_count"))?;
        let mut payload = Vec::with_capacity(self.records.len().saturating_mul(1536));
        for rec in &self.records {
            let rec_bytes = encode_record(rec)?;
            let rlen = u32::try_from(rec_bytes.len())
                .map_err(|_| Error::ArithmeticOverflow("record byte len"))?;
            payload.extend_from_slice(&rlen.to_le_bytes());
            payload.extend_from_slice(&rec_bytes);
        }

        let payload_len = payload.len() as u64;
        let mut header_prefix = Vec::with_capacity(28);
        header_prefix.extend_from_slice(ANMP_MAGIC);
        header_prefix.extend_from_slice(&ANMP_VERSION.to_le_bytes());
        header_prefix.extend_from_slice(&0u32.to_le_bytes()); // flags (must be 0)
        header_prefix.extend_from_slice(&rec_count.to_le_bytes());
        header_prefix.extend_from_slice(&payload_len.to_le_bytes());

        let payload_crc = crc32_ieee_parts(&[&header_prefix, &payload]);
        let payload_sha = sha256_parts(&[&header_prefix, &payload]);

        let total_cap = ANMP_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or(Error::ArithmeticOverflow("anmp total size"))?;
        let mut out = Vec::with_capacity(total_cap);
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&payload_crc.to_le_bytes());
        out.extend_from_slice(&payload_sha);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Deserializes and cryptographically verifies an `ANMP0002` binary buffer
    /// (rejecting non-zero unknown header flags and verifying header+payload CRC-32 & SHA-256).
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < ANMP_HEADER_BYTES {
            return Err(Error::CorruptFormat(format!(
                "ANMP0002 buffer too short: {} < {ANMP_HEADER_BYTES}",
                data.len()
            )));
        }
        if data.get(0..8) != Some(ANMP_MAGIC.as_slice()) {
            return Err(Error::CorruptFormat("invalid ANMP0002 magic".into()));
        }
        let version = read_u32_le(data, 8)?;
        if version != ANMP_VERSION {
            return Err(Error::CorruptFormat(format!(
                "unsupported ANMP version {version}"
            )));
        }
        let flags = read_u32_le(data, 12)?;
        if flags != 0 {
            return Err(Error::CorruptFormat(format!(
                "unsupported ANMP0002 header flags 0x{flags:08x}"
            )));
        }
        let rec_count = read_u32_le(data, 16)? as usize;
        let payload_len = read_u64_le(data, 20)?;
        let expected_crc = read_u32_le(data, 28)?;
        let sha_slice = data
            .get(32..64)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 truncated header sha".into()))?;
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(sha_slice);

        let header_prefix = data
            .get(0..28)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 missing header prefix".into()))?;
        let payload = data
            .get(ANMP_HEADER_BYTES..)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 missing payload".into()))?;
        if (payload.len() as u64) != payload_len {
            return Err(Error::CorruptFormat(format!(
                "ANMP0002 payload_len mismatch: header={payload_len} actual={}",
                payload.len()
            )));
        }
        let actual_crc = crc32_ieee_parts(&[header_prefix, payload]);
        if actual_crc != expected_crc {
            return Err(Error::IntegrityMismatch {
                context: "ANMP0002 CRC32".into(),
                expected: format!("{expected_crc:08x}"),
                observed: format!("{actual_crc:08x}"),
            });
        }
        let actual_sha = sha256_parts(&[header_prefix, payload]);
        if actual_sha != expected_sha {
            return Err(Error::IntegrityMismatch {
                context: "ANMP0002 SHA-256".into(),
                expected: hex_encode(&expected_sha),
                observed: hex_encode(&actual_sha),
            });
        }

        let mut cur = Cursor::new(payload);
        let mut index = Self::new();
        for _ in 0..rec_count {
            let rlen = cur.read_u32()? as usize;
            let rec_slice = cur.read_slice(rlen)?;
            let rec = decode_record(rec_slice)?;
            index.insert(rec)?;
        }
        if cur.remaining() != 0 {
            return Err(Error::CorruptFormat(format!(
                "trailing {} bytes in ANMP0002 payload",
                cur.remaining()
            )));
        }
        Ok(index)
    }

    pub fn save_atomic_under_root(
        &self,
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<usize> {
        let bytes = self.to_bytes()?;
        policy.atomic_write_under_root(root_id, rel_path, &bytes)?;
        Ok(bytes.len())
    }

    pub fn load_verified_under_root(
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<Self> {
        let (bytes, _hint) = policy.read_all_under_root(root_id, rel_path)?;
        Self::from_bytes(&bytes)
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::ArithmeticOverflow("read_u32"))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| Error::CorruptFormat("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let end = off.checked_add(8).ok_or(Error::ArithmeticOverflow("read_u64"))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| Error::CorruptFormat("unexpected EOF reading u64".into()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(Error::ArithmeticOverflow("cursor advance"))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| Error::CorruptFormat("unexpected EOF in ANMP0002 record".into()))?;
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let s = self.read_slice(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let s = self.read_slice(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let s = self.read_slice(8)?;
        Ok(i64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let s = self.read_slice(4)?;
        let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        if !v.is_finite() {
            return Err(Error::CorruptFormat("non-finite f32 in ANMP0002".into()));
        }
        Ok(v)
    }

    fn read_bytes32(&mut self) -> Result<[u8; 32]> {
        let s = self.read_slice(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(s);
        Ok(out)
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u16()? as usize;
        let s = self.read_slice(len)?;
        String::from_utf8(s.to_vec())
            .map_err(|_| Error::CorruptFormat("invalid UTF-8 string in ANMP0002".into()))
    }

    /// Lossless tagged `Option<String>`: `0 = None`, `1 = Some(str)` (preserves `Some("")` vs `None`!).
    fn read_opt_str(&mut self) -> Result<Option<String>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            tag => Err(Error::CorruptFormat(format!(
                "invalid Option<String> tag {tag}"
            ))),
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u16::try_from(s.len()).map_err(|_| Error::InvalidArg("string > 65535 bytes".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_opt_str(out: &mut Vec<u8>, opt: &Option<String>) -> Result<()> {
    match opt {
        None => {
            out.push(0);
            Ok(())
        }
        Some(s) => {
            out.push(1);
            push_str(out, s)
        }
    }
}

fn encode_record(rec: &PointerRecord) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(1536);
    out.extend_from_slice(&rec.pointer_id.0);
    out.push(rec.birth_role as u8);
    out.extend_from_slice(&rec.source_sha256);

    match rec.stat_hint {
        Some(h) => {
            out.push(1);
            out.extend_from_slice(&h.dev.to_le_bytes());
            out.extend_from_slice(&h.ino.to_le_bytes());
            out.extend_from_slice(&h.size.to_le_bytes());
            out.extend_from_slice(&h.mtime_ns.to_le_bytes());
        }
        None => out.push(0),
    }

    out.extend_from_slice(&rec.created_at_ns.to_le_bytes());
    out.extend_from_slice(&rec.created_step.to_le_bytes());
    out.extend_from_slice(&rec.last_access_step.to_le_bytes());
    out.extend_from_slice(&rec.access_count.to_le_bytes());
    let gaze = if rec.peak_gaze_mass.is_finite() {
        rec.peak_gaze_mass
    } else {
        0.0
    };
    out.extend_from_slice(&gaze.to_le_bytes());

    match &rec.source {
        SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            ..
        } => {
            out.push(0);
            push_str(&mut out, root_id)?;
            push_str(&mut out, rel_path)?;
            out.extend_from_slice(&byte_start.to_le_bytes());
            out.extend_from_slice(&byte_end.to_le_bytes());
        }
        SourceRef::GitBlob {
            root_id,
            git_sha,
            rel_path,
            byte_start,
            byte_end,
            ..
        } => {
            out.push(1);
            push_str(&mut out, root_id)?;
            push_str(&mut out, git_sha)?;
            push_str(&mut out, rel_path)?;
            out.extend_from_slice(&byte_start.to_le_bytes());
            out.extend_from_slice(&byte_end.to_le_bytes());
        }
        SourceRef::StateDbTurn {
            root_id,
            db_rel_path,
            turn_id,
            lead_in_k,
            ..
        } => {
            out.push(2);
            push_str(&mut out, root_id)?;
            push_str(&mut out, db_rel_path)?;
            out.extend_from_slice(&turn_id.to_le_bytes());
            out.extend_from_slice(&lead_in_k.to_le_bytes());
        }
        SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            origin_uri,
            captured_at_ns,
            lifecycle,
            ..
        } => {
            out.push(3);
            push_str(&mut out, root_id)?;
            push_str(&mut out, rel_path)?;
            push_opt_str(&mut out, origin_uri)?;
            out.extend_from_slice(&captured_at_ns.to_le_bytes());
            out.push(*lifecycle as u8);
        }
    }

    match &rec.state {
        PointerState::HotKv {
            page_id,
            mode,
            rope_delta,
            n_tokens,
        } => {
            out.push(0);
            push_str(&mut out, page_id)?;
            out.push(*mode as u8);
            out.extend_from_slice(&rope_delta.to_le_bytes());
            out.extend_from_slice(&n_tokens.to_le_bytes());
        }
        PointerState::WarmDiskKv {
            ckvp_filename,
            ckvp_sha256,
            n_tokens,
        } => {
            let bare = validate_bare_filename(ckvp_filename)?;
            out.push(1);
            push_str(&mut out, bare)?;
            out.extend_from_slice(ckvp_sha256);
            out.extend_from_slice(&n_tokens.to_le_bytes());
        }
        PointerState::ColdDormant => out.push(2),
        PointerState::Stale {
            old_sha256,
            observed_sha256,
        } => {
            out.push(3);
            out.extend_from_slice(old_sha256);
            out.extend_from_slice(observed_sha256);
        }
        PointerState::Tombstoned => out.push(4),
    }

    out.push(rec.jepa_source_tag as u8);
    out.extend_from_slice(&rec.projector_fp);
    for &h in &rec.jepa_512 {
        out.extend_from_slice(&h.to_le_bytes());
    }
    let ka2_len = rec.key_a2.len().min(KEY_A2_MAX_TERMS);
    out.push(ka2_len as u8);
    for &(hash, tf) in rec.key_a2.iter().take(ka2_len) {
        out.extend_from_slice(&hash.to_le_bytes());
        out.extend_from_slice(&tf.to_le_bytes());
    }
    Ok(out)
}

fn decode_record(buf: &[u8]) -> Result<PointerRecord> {
    let mut cur = Cursor::new(buf);
    let pid_slice = cur.read_slice(16)?;
    let mut pid = [0u8; 16];
    pid.copy_from_slice(pid_slice);
    let pointer_id = PointerId(pid);

    let birth_role = BirthRole::from_u8(cur.read_u8()?)
        .ok_or_else(|| Error::CorruptFormat("invalid BirthRole".into()))?;
    let source_sha256 = cur.read_bytes32()?;

    let has_stat = cur.read_u8()?;
    let stat_hint = match has_stat {
        0 => None,
        1 => Some(StatHint {
            dev: cur.read_u64()?,
            ino: cur.read_u64()?,
            size: cur.read_u64()?,
            mtime_ns: cur.read_i64()?,
        }),
        _ => return Err(Error::CorruptFormat("invalid stat_hint flag".into())),
    };

    let created_at_ns = cur.read_u64()?;
    let created_step = cur.read_u64()?;
    let last_access_step = cur.read_u64()?;
    let access_count = cur.read_u32()?;
    let peak_gaze_mass = cur.read_f32()?;

    let src_tag = cur.read_u8()?;
    let source = match src_tag {
        0 => {
            let root_id = cur.read_str()?;
            let rel_path = normalize_rel_path(&cur.read_str()?)?;
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start: cur.read_u64()?,
                byte_end: cur.read_u64()?,
                expected_sha256: source_sha256,
            }
        }
        1 => {
            let root_id = cur.read_str()?;
            let git_sha = cur.read_str()?;
            let rel_path = cur.read_str()?;
            SourceRef::GitBlob {
                root_id,
                git_sha,
                rel_path,
                byte_start: cur.read_u64()?,
                byte_end: cur.read_u64()?,
                expected_sha256: source_sha256,
            }
        }
        2 => {
            let root_id = cur.read_str()?;
            let db_rel_path = normalize_rel_path(&cur.read_str()?)?;
            SourceRef::StateDbTurn {
                root_id,
                db_rel_path,
                turn_id: cur.read_u64()?,
                lead_in_k: cur.read_u32()?,
                expected_sha256: source_sha256,
            }
        }
        3 => {
            let root_id = cur.read_str()?;
            let rel_raw = cur.read_str()?;
            let origin_uri = cur.read_opt_str()?;
            let captured_at_ns = cur.read_u64()?;
            let lifecycle = ArtifactLifecycle::from_u8(cur.read_u8()?)
                .ok_or_else(|| Error::CorruptFormat("invalid ArtifactLifecycle".into()))?;
            let rel_path = match lifecycle {
                ArtifactLifecycle::Ephemeral => normalize_rel_path(&rel_raw)?,
                ArtifactLifecycle::PinnedClipping => validate_bare_filename(&rel_raw)?.to_string(),
            };
            SourceRef::EphemeralArtifact {
                root_id,
                rel_path,
                origin_uri,
                captured_at_ns,
                lifecycle,
                expected_sha256: source_sha256,
            }
        }
        _ => return Err(Error::CorruptFormat(format!("invalid SourceRef tag {src_tag}"))),
    };

    let st_tag = cur.read_u8()?;
    let state = match st_tag {
        0 => PointerState::HotKv {
            page_id: cur.read_str()?,
            mode: MountMode::from_u8(cur.read_u8()?)
                .ok_or_else(|| Error::CorruptFormat("invalid MountMode".into()))?,
            rope_delta: cur.read_i32()?,
            n_tokens: cur.read_u32()?,
        },
        1 => {
            let raw_name = cur.read_str()?;
            let ckvp_filename = validate_bare_filename(&raw_name)
                .map_err(|_| Error::CorruptFormat(format!("non-bare WarmDiskKv filename rejected: {raw_name}")))?
                .to_string();
            PointerState::WarmDiskKv {
                ckvp_filename,
                ckvp_sha256: cur.read_bytes32()?,
                n_tokens: cur.read_u32()?,
            }
        }
        2 => PointerState::ColdDormant,
        3 => PointerState::Stale {
            old_sha256: cur.read_bytes32()?,
            observed_sha256: cur.read_bytes32()?,
        },
        4 => PointerState::Tombstoned,
        _ => return Err(Error::CorruptFormat(format!("invalid PointerState tag {st_tag}"))),
    };

    let jepa_source_tag = JepaSourceTag::from_u8(cur.read_u8()?)
        .ok_or_else(|| Error::CorruptFormat("invalid JepaSourceTag".into()))?;
    let fp_slice = cur.read_slice(8)?;
    let mut projector_fp = [0u8; 8];
    projector_fp.copy_from_slice(fp_slice);
    let mut jepa_512 = [0u16; JEPA_DIM];
    for slot in &mut jepa_512 {
        *slot = cur.read_u16()?;
    }
    let ka2_len = cur.read_u8()? as usize;
    if ka2_len > KEY_A2_MAX_TERMS {
        return Err(Error::CorruptFormat(format!(
            "key_a2 length {ka2_len} > {KEY_A2_MAX_TERMS}"
        )));
    }
    let mut key_a2 = Vec::with_capacity(ka2_len);
    for _ in 0..ka2_len {
        let h = cur.read_u64()?;
        let tf = cur.read_u16()?;
        key_a2.push((h, tf));
    }
    if cur.remaining() != 0 {
        return Err(Error::CorruptFormat("trailing bytes inside PointerRecord".into()));
    }

    Ok(PointerRecord {
        pointer_id,
        source,
        birth_role,
        source_sha256,
        stat_hint,
        created_at_ns,
        created_step,
        last_access_step,
        access_count,
        peak_gaze_mass,
        jepa_source_tag,
        projector_fp,
        jepa_512,
        key_a2,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::sha256_bytes;
    use crate::jepa::DETERMINISTIC_PROJECTOR_FP;
    use crate::posix_io::ROOT_EPHEMERAL;

    #[test]
    fn test_option_origin_uri_some_empty_vs_none_and_warm_bare_filename() {
        let sha = sha256_bytes(b"hello");
        let s_none = SourceRef::EphemeralArtifact {
            root_id: ROOT_EPHEMERAL.into(),
            rel_path: "a.txt".into(),
            origin_uri: None,
            captured_at_ns: 10,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256: sha,
        };
        let s_empty = SourceRef::EphemeralArtifact {
            root_id: ROOT_EPHEMERAL.into(),
            rel_path: "b.txt".into(),
            origin_uri: Some(String::new()),
            captured_at_ns: 10,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256: sha,
        };
        let mut idx = PointerIndex::new();
        for src in [s_none, s_empty] {
            let pid = PointerId::derive(&src, BirthRole::External);
            idx.insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: 10,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: [0u16; JEPA_DIM],
                key_a2: Vec::new(),
                state: PointerState::ColdDormant,
            })
            .unwrap();
        }
        assert_eq!(idx.len(), 2);
        let raw = idx.to_bytes().unwrap();
        let reloaded = PointerIndex::from_bytes(&raw).unwrap();
        assert_eq!(reloaded.records(), idx.records());
        assert_eq!(reloaded.to_bytes().unwrap(), raw);

        // Non-zero unknown header flags MUST be rejected!
        let mut bad_flags = raw.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            PointerIndex::from_bytes(&bad_flags),
            Err(Error::CorruptFormat(_))
        ));

        // Non-bare WarmDiskKv filename rejected on insert!
        let bad_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "x.txt".into(),
            byte_start: 0,
            byte_end: 5,
            expected_sha256: sha,
        };
        let bad_rec = PointerRecord {
            pointer_id: PointerId::derive(&bad_src, BirthRole::External),
            source: bad_src,
            birth_role: BirthRole::External,
            source_sha256: sha,
            stat_hint: None,
            created_at_ns: 1,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: [0u16; JEPA_DIM],
            key_a2: Vec::new(),
            state: PointerState::WarmDiskKv {
                ckvp_filename: "../escape.ckvp".into(),
                ckvp_sha256: sha,
                n_tokens: 4,
            },
        };
        assert!(idx.insert(bad_rec).is_err());
    }

    #[test]
    fn test_anmp_header_auth_and_incompatible_projector_fallback() {
        use crate::semantic::{extract_key_a2, text_to_jepa512_sketch};

        let sha_a = sha256_bytes(b"doc_a");
        let sha_b = sha256_bytes(b"doc_b");
        let src_a = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "a.txt".into(),
            byte_start: 0,
            byte_end: 5,
            expected_sha256: sha_a,
        };
        let src_b = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "b.txt".into(),
            byte_start: 0,
            byte_end: 5,
            expected_sha256: sha_b,
        };
        let fp_a = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let fp_b = [0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01];
        let vec_one = text_to_jepa512_sketch("quantum entanglement coherence");

        let mut idx = PointerIndex::new();
        let pid_a = PointerId::derive(&src_a, BirthRole::External);
        let pid_b = PointerId::derive(&src_b, BirthRole::External);
        idx.insert(PointerRecord {
            pointer_id: pid_a,
            source: src_a,
            birth_role: BirthRole::External,
            source_sha256: sha_a,
            stat_hint: None,
            created_at_ns: 1,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp_a,
            jepa_512: vec_one,
            key_a2: extract_key_a2("unique_alpha_token thermal manifold"),
            state: PointerState::ColdDormant,
        })
        .unwrap();
        idx.insert(PointerRecord {
            pointer_id: pid_b,
            source: src_b,
            birth_role: BirthRole::External,
            source_sha256: sha_b,
            stat_hint: None,
            created_at_ns: 2,
            created_step: 2,
            last_access_step: 2,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp_b,
            jepa_512: vec_one,
            key_a2: extract_key_a2("unique_beta_token optical lattice"),
            state: PointerState::ColdDormant,
        })
        .unwrap();

        // Header rec_count tamper without updating CRC/SHA MUST be rejected by IntegrityMismatch
        let mut raw = idx.to_bytes().unwrap();
        raw[16..20].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            PointerIndex::from_bytes(&raw),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Querying with fp_a matches pid_a densely, falls back to lexical on pid_b (semantic=0.0)
        let q_text = text_to_jepa512_sketch("unique_beta_token");
        let q_ka2 = extract_key_a2("unique_beta_token");
        let hits = idx.search_lex_gated(
            Some((&vec_one, JepaSourceTag::GoodViewJepa512, fp_a)),
            &q_text,
            &q_ka2,
            2,
        );
        assert_eq!(hits.len(), 2);
        let ha = hits.iter().find(|h| h.pointer_id == pid_a).unwrap();
        let hb = hits.iter().find(|h| h.pointer_id == pid_b).unwrap();
        assert!(ha.dense_space_matched);
        assert!(ha.semantic_score > 0.9);
        assert!(!hb.dense_space_matched);
        assert_eq!(hb.semantic_score, 0.0);
        // Strong lexical match on pid_b still wins via Key A2 fallback!
        assert_eq!(hits[0].pointer_id, pid_b);
    }
}
