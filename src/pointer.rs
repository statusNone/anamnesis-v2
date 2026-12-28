// SPDX-License-Identifier: MIT
//! Pointer data model (`SourceRef`, `BirthRole`, `ArtifactLifecycle`, `PointerState`, `PointerRecord`)
//! using portable logical root-relative coordinates, deduplicated content-addressed `ANMC0001`
//! clipping blobs (decoupled from per-capture provenance), and panic-free header parsing.

use crate::error::{Error, Result};
use crate::hash::{hex_decode_32, hex_encode, sha256_bytes, Sha256};
use crate::posix_io::{
    normalize_rel_path, validate_bare_filename, RootPolicy, StatHint, MAX_SAFE_READ_BYTES,
};
use crate::semantic::{JepaSourceTag, JEPA_DIM};
use crate::sqlite_store::{format_turn_window, StateDb};
use std::path::{Component, Path};
use std::process::Command;

/// Source-Monitoring Law: every memory pointer permanently records whether it originated
/// from internal reasoning/session state or external files/tools/repos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BirthRole {
    Internal = 0,
    External = 1,
}

impl BirthRole {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Internal),
            1 => Some(Self::External),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Internal => "INTERNAL",
            Self::External => "EXTERNAL",
        }
    }
}

/// Lifecycle state for an `EphemeralArtifact`: starts on trial (`Ephemeral`) and may be
/// promoted (via Ebbinghaus gaze+access reinforcement or explicit `pin_pointer`) to a durable
/// `PinnedClipping` backed by an immutable content-addressed `clippings/<body_sha256>.clip` blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArtifactLifecycle {
    Ephemeral = 0,
    PinnedClipping = 1,
}

impl ArtifactLifecycle {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Ephemeral),
            1 => Some(Self::PinnedClipping),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ephemeral => "Ephemeral",
            Self::PinnedClipping => "PinnedClipping",
        }
    }
}

/// Content-addressed 128-bit pointer identifier (portable across workspace relocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PointerId(pub [u8; 16]);

impl PointerId {
    pub fn derive(source: &SourceRef, birth_role: BirthRole) -> Self {
        let mut h = Sha256::new();
        h.update(b"ANMP0002_PTR_ID_V2:");
        h.update(&[birth_role as u8]);
        match source {
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start,
                byte_end,
                expected_sha256,
                whole_file,
            } => {
                h.update(&[if *whole_file { 4 } else { 0 }]);
                h.update(root_id.as_bytes());
                h.update(&[0u8]);
                h.update(rel_path.as_bytes());
                h.update(&byte_start.to_le_bytes());
                h.update(&byte_end.to_le_bytes());
                h.update(expected_sha256);
            }
            SourceRef::GitBlob {
                root_id,
                git_sha,
                rel_path,
                byte_start,
                byte_end,
                expected_sha256,
            } => {
                h.update(&[1u8]);
                h.update(root_id.as_bytes());
                h.update(&[0u8]);
                h.update(git_sha.as_bytes());
                h.update(&[0u8]);
                h.update(rel_path.as_bytes());
                h.update(&byte_start.to_le_bytes());
                h.update(&byte_end.to_le_bytes());
                h.update(expected_sha256);
            }
            SourceRef::StateDbTurn {
                root_id,
                db_rel_path,
                turn_id,
                lead_in_k,
                expected_sha256,
            } => {
                h.update(&[2u8]);
                h.update(root_id.as_bytes());
                h.update(&[0u8]);
                h.update(db_rel_path.as_bytes());
                h.update(&turn_id.to_le_bytes());
                h.update(&lead_in_k.to_le_bytes());
                h.update(expected_sha256);
            }
            SourceRef::EphemeralArtifact {
                origin_uri,
                captured_at_ns,
                expected_sha256,
                ..
            } => {
                // Bound to per-capture provenance + content hash (stable across Ephemeral -> PinnedClipping
                // and distinct for two captures with identical body bytes but different origin/timestamp!).
                h.update(&[3u8]);
                match origin_uri {
                    None => h.update(&[0u8]),
                    Some(uri) => {
                        h.update(&[1u8]);
                        h.update(uri.as_bytes());
                    }
                }
                h.update(&captured_at_ns.to_le_bytes());
                h.update(expected_sha256);
            }
        }
        let digest = h.finalize();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest[..16]);
        Self(id)
    }

    pub fn to_hex(&self) -> String {
        hex_encode(&self.0)
    }

    /// Stable `fovea-kv` Band-1 page_id derived from this pointer ID.
    pub fn to_page_id(&self) -> String {
        format!("ptr_{}", hex_encode(&self.0[..8]))
    }
}

/// Immutable/verifiable logical root-relative coordinates to external or session-log content.
/// Never stores raw document prose, code bodies, conversation bodies, or hardcoded host mount prefixes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceRef {
    LocalFile {
        whole_file: bool,
        root_id: String,
        rel_path: String,
        byte_start: u64,
        byte_end: u64,
        expected_sha256: [u8; 32],
    },
    GitBlob {
        root_id: String,
        git_sha: String,
        rel_path: String,
        byte_start: u64,
        byte_end: u64,
        expected_sha256: [u8; 32],
    },
    StateDbTurn {
        root_id: String,
        db_rel_path: String,
        turn_id: u64,
        lead_in_k: u32,
        expected_sha256: [u8; 32],
    },
    EphemeralArtifact {
        root_id: String,
        rel_path: String,
        origin_uri: Option<String>,
        captured_at_ns: u64,
        lifecycle: ArtifactLifecycle,
        expected_sha256: [u8; 32],
    },
}

impl SourceRef {
    pub fn expected_sha256(&self) -> [u8; 32] {
        match self {
            SourceRef::LocalFile { expected_sha256, .. }
            | SourceRef::GitBlob { expected_sha256, .. }
            | SourceRef::StateDbTurn { expected_sha256, .. }
            | SourceRef::EphemeralArtifact { expected_sha256, .. } => *expected_sha256,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            SourceRef::LocalFile { .. } => "LocalFile",
            SourceRef::GitBlob { .. } => "GitBlob",
            SourceRef::StateDbTurn { .. } => "StateDbTurn",
            SourceRef::EphemeralArtifact { .. } => "EphemeralArtifact",
        }
    }

    pub fn descriptor(&self) -> String {
        match self {
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start,
                byte_end,
                ..
            } => format!("local:{root_id}/{rel_path}[{byte_start}..{byte_end}]"),
            SourceRef::GitBlob {
                git_sha, rel_path, ..
            } => {
                let short = if git_sha.len() >= 8 {
                    &git_sha[..8]
                } else {
                    git_sha.as_str()
                };
                format!("git:{short}:{rel_path}")
            }
            SourceRef::StateDbTurn {
                turn_id, lead_in_k, ..
            } => format!("state_db:turn={turn_id},lead_in_k={lead_in_k}"),
            SourceRef::EphemeralArtifact {
                rel_path,
                lifecycle,
                ..
            } => format!(
                "{}:{rel_path}",
                match lifecycle {
                    ArtifactLifecycle::Ephemeral => "artifact",
                    ArtifactLifecycle::PinnedClipping => "clipping",
                }
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MountMode {
    Inactive = 0,
    Sharp = 1,
    Bokeh = 2,
}

impl MountMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Inactive),
            1 => Some(Self::Sharp),
            2 => Some(Self::Bokeh),
            _ => None,
        }
    }

    pub fn to_fovea(self) -> fovea_kv::PageMode {
        match self {
            Self::Inactive => fovea_kv::PageMode::Inactive,
            Self::Sharp => fovea_kv::PageMode::Sharp,
            Self::Bokeh => fovea_kv::PageMode::Bokeh,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PointerState {
    HotKv {
        page_id: String,
        mode: MountMode,
        rope_delta: i32,
        n_tokens: u32,
    },
    WarmDiskKv {
        /// Strictly validated bare filename inside the engine's owned `warm_cache` root FD.
        ckvp_filename: String,
        ckvp_sha256: [u8; 32],
        n_tokens: u32,
    },
    ColdDormant,
    Stale {
        old_sha256: [u8; 32],
        observed_sha256: [u8; 32],
    },
    Tombstoned,
}

impl PointerState {
    pub fn name(&self) -> &'static str {
        match self {
            PointerState::HotKv { .. } => "HotKv",
            PointerState::WarmDiskKv { .. } => "WarmDiskKv",
            PointerState::ColdDormant => "ColdDormant",
            PointerState::Stale { .. } => "Stale",
            PointerState::Tombstoned => "Tombstoned",
        }
    }
}

/// Compact persisted pointer record (~1.35 KB serialized; strictly zero raw text).
#[derive(Debug, Clone, PartialEq)]
pub struct PointerRecord {
    pub pointer_id: PointerId,
    pub source: SourceRef,
    pub birth_role: BirthRole,
    pub source_sha256: [u8; 32],
    pub stat_hint: Option<StatHint>,
    pub created_at_ns: u64,
    pub created_step: u64,
    pub last_access_step: u64,
    pub access_count: u32,
    pub peak_gaze_mass: f32,
    pub jepa_source_tag: JepaSourceTag,
    /// 8-byte projector identity fingerprint (`[0u8; 8]` for deterministic `W_sig` / text sketch;
    /// first 8 bytes of canonical weight SHA-256 for trained Good-View JEPA projectors).
    pub projector_fp: [u8; 8],
    pub jepa_512: [u16; JEPA_DIM],
    pub key_a2: Vec<(u64, u16)>,
    pub state: PointerState,
}

impl PointerRecord {
    /// Ebbinghaus / gaze-reinforced retention score (higher = survives Tier-0/Tier-1 eviction longer).
    pub fn retention_score(&self, current_step: u64) -> f64 {
        let age = current_step.saturating_sub(self.last_access_step) as f64;
        let gaze_boost = 1.0 + 12.0 * (self.peak_gaze_mass.max(0.0) as f64);
        let freq_boost = 1.0 + ((self.access_count as f64) + 1.0).ln();
        let decay = (-0.08 * age).exp();
        gaze_boost * freq_boost * decay
    }
}

/// Result of resolving a `SourceRef` directly from its authoritative backing store.
#[derive(Debug, Clone)]
pub struct ResolvedSource {
    pub bytes: Vec<u8>,
    pub observed_sha256: [u8; 32],
    pub stat_hint: Option<StatHint>,
}

pub(crate) fn validate_git_sha(sha: &str) -> Result<()> {
    if sha.len() < 7 || sha.len() > 64 {
        return Err(Error::InvalidArg(format!("invalid git_sha length: {}", sha.len())));
    }
    if !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::InvalidArg("non-hex character in git_sha".into()));
    }
    Ok(())
}

pub(crate) fn validate_git_rel_path(rel_path: &str) -> Result<()> {
    if rel_path.is_empty() {
        return Ok(());
    }
    if rel_path.starts_with('/') || rel_path.starts_with('-') || rel_path.contains('\0') {
        return Err(Error::InvalidArg(format!("unsafe git rel_path: {rel_path}")));
    }
    for comp in Path::new(rel_path).components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(Error::InvalidArg(format!(
                    "disallowed component in git rel_path: {rel_path}"
                )));
            }
        }
    }
    Ok(())
}

/// Classifies a non-zero `git cat-file` exit: ONLY confirmed missing-object diagnostics map to
/// `Error::SourceMissing`; permission denied, unreadable `.git/objects`, and ambiguous failures
/// map to `Error::Io` so coherency/GC never tombstones a healthy git pointer on transient errors.
pub(crate) fn classify_git_cat_file_failure(spec: &str, stderr: &str) -> Error {
    let trimmed = stderr.trim();
    let lower = trimmed.to_ascii_lowercase();
    let has_io_hint = lower.contains("permission denied")
        || lower.contains("unable to open")
        || lower.contains("unable to read")
        || lower.contains("failed to read")
        || lower.contains("input/output error")
        || lower.contains("i/o error")
        || lower.contains("too many open files")
        || lower.contains("not a git repository");
    let confirmed_missing = !has_io_hint
        && (lower.contains("not a valid object name")
            || lower.contains("does not exist in")
            || lower.contains("exists on disk, but not in")
            || lower.contains("fatal: bad object")
            || lower.contains("invalid object name"));
    if confirmed_missing {
        Error::SourceMissing {
            pointer_id: String::new(),
            detail: format!("git cat-file {spec}: {trimmed}"),
        }
    } else {
        Error::Io {
            context: format!("git cat-file {spec}"),
            detail: if trimmed.is_empty() {
                "git cat-file exited with non-zero status".to_string()
            } else {
                trimmed.to_string()
            },
        }
    }
}

/// Resolves live bytes from a `SourceRef` under Dir-FD confined `RootPolicy`.
/// Does NOT compare `observed_sha256` against `expected_sha256` (caller handles coherency/staleness).
pub fn resolve_source_live(source: &SourceRef, policy: &RootPolicy) -> Result<ResolvedSource> {
    match source {
        SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            whole_file,
            ..
        } => {
            let norm = normalize_rel_path(rel_path)?;
            let (bytes, hint) = if *whole_file {
                policy.read_all_under_root(root_id, &norm)?
            } else {
                policy.read_slice_under_root(root_id, &norm, *byte_start, *byte_end)?
            };
            let observed_sha256 = sha256_bytes(&bytes);
            Ok(ResolvedSource {
                bytes,
                observed_sha256,
                stat_hint: Some(hint),
            })
        }
        SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            lifecycle,
            ..
        } => {
            let (raw, hint) = match lifecycle {
                ArtifactLifecycle::Ephemeral => {
                    let norm = normalize_rel_path(rel_path)?;
                    policy.read_all_under_root(root_id, &norm)?
                }
                ArtifactLifecycle::PinnedClipping => {
                    let bare = validate_bare_filename(rel_path)?;
                    policy.read_all_under_root(root_id, bare)?
                }
            };
            let body = match lifecycle {
                ArtifactLifecycle::Ephemeral => raw,
                ArtifactLifecycle::PinnedClipping => {
                    let parsed = parse_pinned_clipping(&raw)?;
                    parsed.body
                }
            };
            let observed_sha256 = sha256_bytes(&body);
            Ok(ResolvedSource {
                bytes: body,
                observed_sha256,
                stat_hint: Some(hint),
            })
        }
        SourceRef::GitBlob {
            root_id,
            git_sha,
            rel_path,
            byte_start,
            byte_end,
            ..
        } => {
            validate_git_sha(git_sha)?;
            validate_git_rel_path(rel_path)?;
            if byte_end < byte_start {
                return Err(Error::InvalidArg("GitBlob byte_end < byte_start".into()));
            }
            let len_u64 = byte_end
                .checked_sub(*byte_start)
                .ok_or(Error::ArithmeticOverflow("GitBlob slice len"))?;
            if len_u64 > MAX_SAFE_READ_BYTES {
                return Err(Error::InvalidArg("GitBlob slice exceeds MAX_SAFE_READ_BYTES".into()));
            }
            let repo_root = policy.root_path(root_id).ok_or_else(|| Error::PathOutsideAllowedRoot {
                path: format!("unregistered git root_id={root_id}"),
            })?;
            let spec = if rel_path.is_empty() {
                git_sha.clone()
            } else {
                format!("{git_sha}:{rel_path}")
            };
            let output = Command::new("git")
                .arg("-C")
                .arg(repo_root)
                .arg("cat-file")
                .arg("blob")
                .arg(&spec)
                .output()
                .map_err(|e| Error::Git {
                    detail: format!("spawn git cat-file failed: {e}"),
                })?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(classify_git_cat_file_failure(&spec, &stderr));
            }
            let full = output.stdout;
            let full_len = full.len() as u64;
            if *byte_end > full_len {
                return Err(Error::SourceTruncated {
                    path: format!("git:{spec}"),
                    expected_end: *byte_end,
                    observed_size: full_len,
                });
            }
            let start = usize::try_from(*byte_start)
                .map_err(|_| Error::ArithmeticOverflow("git byte_start"))?;
            let end = usize::try_from(*byte_end)
                .map_err(|_| Error::ArithmeticOverflow("git byte_end"))?;
            let slice = full
                .get(start..end)
                .ok_or(Error::ArithmeticOverflow("git slice range"))?
                .to_vec();
            let observed_sha256 = sha256_bytes(&slice);
            Ok(ResolvedSource {
                bytes: slice,
                observed_sha256,
                stat_hint: None,
            })
        }
        SourceRef::StateDbTurn {
            root_id,
            db_rel_path,
            turn_id,
            lead_in_k,
            ..
        } => {
            let norm = normalize_rel_path(db_rel_path)?;
            let db = StateDb::open_readonly_under_root(policy, root_id, &norm)?;
            let turns = db.fetch_turn_window(*turn_id, *lead_in_k)?;
            let formatted = format_turn_window(&turns);
            let bytes = formatted.into_bytes();
            let observed_sha256 = sha256_bytes(&bytes);
            Ok(ResolvedSource {
                bytes,
                observed_sha256,
                stat_hint: None,
            })
        }
    }
}

/// Formats resolved bytes with the explicit Source-Monitoring `BirthRole` header before
/// Band-1 `fovea-kv` encoding (`Store-As-Base-KV`).
pub fn format_memory_page(birth_role: BirthRole, source: &SourceRef, raw_bytes: &[u8]) -> String {
    let body = String::from_utf8_lossy(raw_bytes);
    format!(
        "[ANAMNESIS_PAGE role={} source={}]\n{}\n[/ANAMNESIS_PAGE]\n",
        birth_role.as_str(),
        source.descriptor(),
        body.trim_end()
    )
}

pub const CLIPPING_MAGIC: &[u8] = b"ANMC0001\n";

/// Parsed immutable content-addressed `ANMC0001` body container (`clippings/<body_sha256>.clip`).
/// Per-capture provenance (`origin_uri`, `captured_at_ns`) lives strictly in each `PointerRecord`
/// so multiple captures with identical body bytes deduplicate cleanly without clobbering provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedClippingBlob {
    pub source_sha256: [u8; 32],
    pub body: Vec<u8>,
}

/// Encodes an immutable content-addressed `ANMC0001` body blob (`clippings/<body_sha256>.clip`).
pub fn encode_pinned_clipping_blob(source_sha256: &[u8; 32], body: &[u8]) -> Vec<u8> {
    let header = format!(
        "ANMC0001\nsource_sha256: {}\n---\n",
        hex_encode(source_sha256)
    );
    let mut out = Vec::with_capacity(header.len().saturating_add(body.len()));
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Panic-free parser and cryptographic verifier for `ANMC0001` clipping blobs.
/// Searches strictly inside `&raw[CLIPPING_MAGIC.len()..]` with checked `.get(...)` slicing everywhere.
pub fn parse_pinned_clipping(raw: &[u8]) -> Result<ParsedClippingBlob> {
    if raw.get(..CLIPPING_MAGIC.len()) != Some(CLIPPING_MAGIC) {
        return Err(Error::CorruptFormat("invalid ANMC0001 clipping magic".into()));
    }
    let after_magic = raw
        .get(CLIPPING_MAGIC.len()..)
        .ok_or_else(|| Error::CorruptFormat("ANMC0001 truncated after magic".into()))?;

    let sep = b"\n---\n";
    let sep_rel = after_magic
        .windows(sep.len())
        .position(|w| w == sep)
        .ok_or_else(|| Error::CorruptFormat("ANMC0001 clipping missing header separator".into()))?;

    let header_bytes = after_magic
        .get(..sep_rel)
        .ok_or_else(|| Error::CorruptFormat("ANMC0001 invalid header bounds".into()))?;
    let body_offset = sep_rel
        .checked_add(sep.len())
        .ok_or(Error::ArithmeticOverflow("clipping body offset"))?;
    let body = after_magic
        .get(body_offset..)
        .ok_or_else(|| Error::CorruptFormat("ANMC0001 invalid body bounds".into()))?
        .to_vec();

    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|_| Error::CorruptFormat("non-UTF8 ANMC0001 clipping header".into()))?;

    let mut source_sha256: Option<[u8; 32]> = None;
    for line in header_str.lines() {
        if let Some(v) = line.strip_prefix("source_sha256: ") {
            source_sha256 = Some(hex_decode_32(v)?);
        }
    }

    let expected_sha = source_sha256
        .ok_or_else(|| Error::CorruptFormat("missing source_sha256 in clipping".into()))?;
    let actual_sha = sha256_bytes(&body);
    if actual_sha != expected_sha {
        return Err(Error::IntegrityMismatch {
            context: "ANMC0001 clipping payload".into(),
            expected: hex_encode(&expected_sha),
            observed: hex_encode(&actual_sha),
        });
    }

    Ok(ParsedClippingBlob {
        source_sha256: expected_sha,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pinned_clipping_roundtrip_tamper_and_malformed_no_panic() {
        let body = b"Authoritative web snippet: spectral calibration constant = 42.75 nm.\n";
        let sha = sha256_bytes(body);
        let encoded = encode_pinned_clipping_blob(&sha, body);
        let parsed = parse_pinned_clipping(&encoded).unwrap();
        assert_eq!(parsed.source_sha256, sha);
        assert_eq!(parsed.body.as_slice(), body);

        let mut tampered = encoded.clone();
        if let Some(last) = tampered.last_mut() {
            *last ^= 0x01;
        }
        assert!(matches!(
            parse_pinned_clipping(&tampered),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Malformed inputs including separator bytes overlapping magic boundary
        let malformed_cases: &[&[u8]] = &[
            b"",
            b"ANMC0001",
            b"ANMC0001\n",
            b"ANMC0001\n---\n",
            b"ANMC0001\n---\nbody",
            b"ANMC0001\n\n---\n",
            b"ANMC0001\n\xff\xfe\n---\nbody",
            b"ANMC0001\nsource_sha256: nothex\n---\nbody",
            b"ANMC0001\nsource_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n---",
            b"\n---\nANMC0001\n",
        ];
        for &case in malformed_cases {
            assert!(parse_pinned_clipping(case).is_err());
        }
    }
}
