use super::{
    loom::{FocusMode, MemoryGate, MountSpec, PageEntry, RecallMode, MAX_MOUNTS},
    Result,
};
use anamnesis_v2::*;
use fovea_kv::{
    FoveaKv, PageMode, FOVEA_KV_CAP_NOPE_DIMMER, FOVEA_KV_CAP_ROPE_BOKEH, FOVEA_KV_CAP_WSIG_TAP,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
const FILE_CAP: u64 = 1 << 20;
const ANCHOR_WINDOW_TOKENS: usize = 256;
const SHORTLIST_K: usize = 8;
const DISPLAY_TOP_K: usize = 4;
const ADMIT_VOID_THRESHOLD: f32 = -0.15;
const TEMP_WSIG_PAGE_ID: &str = "__anamnesis_wsig_tmp";
const MAX_REFRESH_PER_CALL: usize = 64;

fn is_unreadable_sibling_err(err: &Error) -> bool {
    matches!(
        err,
        Error::SourceMissing { .. }
            | Error::NotRegularFile { .. }
            | Error::PathOutsideAllowedRoot { .. }
    ) || matches!(
        err,
        Error::Io { detail, .. } if detail.to_ascii_lowercase().contains("permission denied")
    )
}
const NOPE_BETA_ERR: &str = "NoPE -beta dimming requires a dimmer-capable backend such as dory2; the loaded backend lacks FOVEA_KV_CAP_NOPE_DIMMER";
const BOKEH_CAP_ERR: &str =
    "BOKEH focus requires FOVEA_KV_CAP_ROPE_BOKEH or FOVEA_KV_CAP_NOPE_DIMMER";
const WSIG_INDEX_ERR: &str =
    "indexing requires a backend advertising FOVEA_KV_CAP_WSIG_TAP";

fn require_wsig(kv: &FoveaKv) -> Result<()> {
    if kv.backend_caps() & FOVEA_KV_CAP_WSIG_TAP == 0 {
        return Err(WSIG_INDEX_ERR.into());
    }
    Ok(())
}

fn apply_explicit_bokeh(
    kv: &mut FoveaKv,
    page: &str,
    delta: i32,
    nope: bool,
    caps: u64,
) -> Result<String> {
    let has_dimmer = caps & FOVEA_KV_CAP_NOPE_DIMMER != 0;
    let has_rope_bokeh = caps & FOVEA_KV_CAP_ROPE_BOKEH != 0;
    if nope || (has_dimmer && !has_rope_bokeh) {
        kv.pool_set_beta(page, 1.0)?;
        Ok("NoPE-1".into())
    } else if has_rope_bokeh {
        let d = if delta > 0 { delta } else { 256 };
        kv.pool_set_state(page, PageMode::Bokeh, d)?;
        Ok(format!("BOKEH+{d}"))
    } else {
        Err(BOKEH_CAP_ERR.into())
    }
}

fn apply_secondary_focus(
    kv: &mut FoveaKv,
    page: &str,
    delta: i32,
    nope: bool,
    caps: u64,
) -> Result<String> {
    let has_dimmer = caps & FOVEA_KV_CAP_NOPE_DIMMER != 0;
    let has_rope_bokeh = caps & FOVEA_KV_CAP_ROPE_BOKEH != 0;
    if nope || (has_dimmer && !has_rope_bokeh) {
        kv.pool_set_beta(page, 1.0)?;
        Ok("NoPE-1".into())
    } else if has_rope_bokeh {
        let d = if delta > 0 { delta } else { 256 };
        kv.pool_set_state(page, PageMode::Bokeh, d)?;
        Ok(format!("BOKEH+{d}"))
    } else {
        // Backend supports neither ROPE_BOKEH nor NOPE_DIMMER; keep secondary page SHARP.
        kv.pool_set_state(page, PageMode::Sharp, 0)?;
        Ok("SHARP".into())
    }
}

#[derive(Debug, Clone)]
pub struct BankMountMeta {
    pub root_path: PathBuf,
    pub exclude_globs: Vec<String>,
    pub kind: BankKind,
    pub bank_file: PathBuf,
    pub single_file_scope: Option<String>,
}

/// Real numeric readout from the latest query ranking pass (zero prose, zero placeholders).
#[derive(Debug, Clone)]
pub struct LiveReadTelemetry {
    pub bank: String,
    pub basin_id: Option<String>,
    pub wpk_norm: f32,
    pub csls_score: f32,
    pub z_score: f32,
    pub ema_cos: f32,
    pub identifier_coverage: Option<f32>,
    pub void_score: Option<f32>,
    pub query_wpk256: [f32; anamnesis_v2::BANK_V2_WPK_DIM],
}

/// Native per-window signature cached for multi-window `SubAnchor` `ANMX` / `JEPA v5` MaxSim.
#[derive(Debug, Clone)]
pub struct NativeWindow {
    pub wsig: Vec<f32>,
    pub wpk256: [f32; anamnesis_v2::BANK_V2_WPK_DIM],
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Default)]
pub struct Library {
    pub catalog: PackCatalog,
    pub pin: Option<PackPointerId>,
    pub pack_roots: BTreeMap<String, PathBuf>,
    pub bank_meta: BTreeMap<String, BankMountMeta>,
    /// Per-`.bank`-file runtime routing index (M10: prevents a second bank from overwriting the first).
    pub bank_runtimes: BTreeMap<PathBuf, anamnesis_v2::BankRuntimeIndex>,
    /// Deduplicates mounted bank leaves by `(canonical_bank_file, leaf_id) -> pack_id` (M9).
    pub mounted_bank_leaves: BTreeMap<(PathBuf, String), String>,
    pub bank_v2_stats: Option<anamnesis_v2::BankV2Stats>,
    pub jepa_v5: Option<std::sync::Arc<anamnesis_v2::JepaV5Projector>>,
    pub rosetta_passport: Option<std::sync::Arc<anamnesis_v2::RosettaPassport>>,
    pub last_read_telemetry: Option<LiveReadTelemetry>,
    pub last_winning_spans: BTreeMap<PackPointerId, u64>,
    pub bank_strict: bool,
    pub hybrid_lexical: bool,
    pub mounted_pages: BTreeMap<String, ([u8; 32], u32)>,
    pub pack_anchor_rows: BTreeMap<String, BTreeMap<PointerId, Vec<[f32; JEPA_DIM]>>>,
    pub pack_wpk256:
        BTreeMap<String, BTreeMap<PointerId, [f32; anamnesis_v2::BANK_V2_WPK_DIM]>>,
    pub pack_window_vecs: BTreeMap<String, BTreeMap<PointerId, Vec<NativeWindow>>>,
}
#[derive(Default)]
pub struct Mounts {
    pub pages: Vec<String>,
    pub ids: Vec<String>,
    pub saved: u32,
    pub reused: usize,
    pub refreshed: Vec<String>,
    pub us: u128,
    pub void: f32,
    pub skipped: bool,
}

#[derive(Debug, Clone)]
pub struct GateReport {
    pub recall: RecallMode,
    pub available_pages: Vec<String>,
    pub available_count: usize,
    pub blocked_count: usize,
    pub valid_mounts: Vec<String>,
    pub blocked_mounts: Vec<(String, String)>,
    pub unmatched_deny: Vec<String>,
}

pub struct GatedMounts {
    pub mount: Mounts,
    pub report: GateReport,
}

#[derive(Debug, Clone)]
pub struct RefreshedPointer(pub PackPointerId, pub String, pub [u8; 32], pub [u8; 32]);

#[derive(Debug, Clone)]
pub struct DirectPagingHopPlan {
    pub id: PackPointerId,
    pub session_id: String,
    pub page_id: String,
    pub rel_path: String,
    pub excerpt: String,
    pub score: f32,
    pub z_score: f32,
    pub date: Option<String>,
    pub byte_start: usize,
    pub byte_end: usize,
    pub doc_len: usize,
    pub line_span: Option<LineSpan>,
}

pub(super) fn read_verified_tab_bytes_in(
    catalog: &PackCatalog,
    id: &PackPointerId,
) -> Result<Vec<u8>> {
    use std::io::Read;
    let pack = catalog
        .pack(&id.pack_id)
        .ok_or_else(|| Error::NotFound(id.pack_id.clone()))?;
    let rec = pack
        .index()
        .get(&id.pointer_id)
        .ok_or_else(|| Error::NotFound(id.pointer_id.to_hex()))?;
    if matches!(
        rec.state,
        PointerState::Stale { .. } | PointerState::Tombstoned
    ) {
        return Err(Error::PointerStale {
            pointer_id: rec.pointer_id.to_hex(),
            old_sha256: hex_encode(&rec.source_sha256),
            observed_sha256: "pointer is stale or tombstoned".into(),
        }
        .into());
    }
    match &rec.source {
        SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            expected_sha256,
            whole_file,
        } => {
            let max_bytes = anamnesis_v2::posix_io::MAX_SAFE_READ_BYTES;
            let (file, hint) = pack.policy().open_regular_under_root(root_id, rel_path)?;
            if hint.size > max_bytes {
                return Err(Error::InvalidArg(format!(
                    "file {root_id}:{rel_path} size {} exceeds max_bytes ({max_bytes})",
                    hint.size
                ))
                .into());
            }
            if (*whole_file && *byte_end != hint.size) || *byte_end > hint.size {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: "file metadata changed".into(),
                }
                .into());
            }
            let cap = usize::try_from(hint.size).map_err(|_| "file size overflow")?;
            let mut bytes = Vec::with_capacity(cap);
            let mut limited = (&file).take(max_bytes.saturating_add(1));
            limited.read_to_end(&mut bytes)?;
            if (bytes.len() as u64) > max_bytes || bytes.len() != cap {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: "file size changed during read".into(),
                }
                .into());
            }
            let s = usize::try_from(*byte_start).map_err(|_| "byte_start overflow")?;
            let e = usize::try_from(*byte_end).map_err(|_| "byte_end overflow")?;
            if s > e || e > bytes.len() {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: "file shrunk below indexed span".into(),
                }
                .into());
            }
            let digest = sha256_bytes(&bytes[s..e]);
            if digest != *expected_sha256 || digest != rec.source_sha256 {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: hex_encode(&digest),
                }
                .into());
            }
            let post_hint = StatHint::from_metadata(&file.metadata()?)?;
            if post_hint != hint {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: "file changed during read".into(),
                }
                .into());
            }
            Ok(bytes)
        }
        other => {
            let resolved = resolve_source_live(other, pack.policy())?;
            if resolved.observed_sha256 != other.expected_sha256()
                || resolved.observed_sha256 != rec.source_sha256
            {
                return Err(Error::PointerStale {
                    pointer_id: rec.pointer_id.to_hex(),
                    old_sha256: hex_encode(&rec.source_sha256),
                    observed_sha256: hex_encode(&resolved.observed_sha256),
                }
                .into());
            }
            Ok(resolved.bytes)
        }
    }
}

fn format_record_page(record: &PointerRecord, is_session: bool, text: &str) -> Result<String> {
    if is_session {
        let rendered = format_session_jsonl_turn_strict(text.as_bytes())?;
        Ok(format_memory_page(
            record.birth_role,
            &record.source,
            rendered.as_bytes(),
        ))
    } else {
        Ok(format_memory_page(
            record.birth_role,
            &record.source,
            text.as_bytes(),
        ))
    }
}

fn is_source_missing_err(err: &(dyn std::error::Error + 'static)) -> bool {
    matches!(err.downcast_ref::<Error>(), Some(Error::SourceMissing { .. }))
}

fn try_relocate_bank_file(
    catalog: &PackCatalog,
    bank_meta: &BTreeMap<String, BankMountMeta>,
    id: &PackPointerId,
) -> Option<(String, Vec<u8>)> {
    let meta = bank_meta.get(&id.pack_id)?;
    // Disable relocation for session leaves and single-file leaves (M8).
    if meta.kind != BankKind::Fs || meta.single_file_scope.is_some() {
        return None;
    }
    let rec = catalog.pack(&id.pack_id)?.index().get(&id.pointer_id)?;
    let SourceRef::LocalFile {
        whole_file: true,
        byte_start,
        byte_end,
        expected_sha256,
        ..
    } = &rec.source
    else {
        return None;
    };
    let expected_size = byte_end.checked_sub(*byte_start)?;
    let (new_rel, bytes, _hint) = find_relocated_file_in_scope(
        &meta.root_path,
        &meta.exclude_globs,
        expected_size,
        expected_sha256,
        BANK_RELOCATE_MAX_ENTRIES,
    )
    .ok()??;
    Some((new_rel, bytes))
}

fn build_relocated_viewport(
    rec: &PointerRecord,
    new_rel: String,
    bytes: &[u8],
    cfg: ViewportConfig,
) -> Result<MaterializedViewport> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| Error::InvalidArg("relocated file is not valid UTF-8".into()))?;
    let total = bytes.len();
    let max_span = cfg.target_bytes.min(total);
    let (s, e) = snap_span_to_utf8_boundaries(bytes, 0, max_span);
    let excerpt = String::from_utf8_lossy(&bytes[s..e]).into_owned();
    let root_id = match &rec.source {
        SourceRef::LocalFile { root_id, .. } => root_id.clone(),
        _ => ROOT_WORKSPACE.into(),
    };
    Ok(MaterializedViewport {
        state: ViewportState {
            pointer_id: rec.pointer_id,
            root_id,
            rel_path: new_rel,
            file_len: total as u64,
            anchor_byte: s as u64,
            center_start: s as u64,
            center_end: e as u64,
        },
        center_text: excerpt,
        has_left: s > 0,
        has_right: e < text.len(),
        left_flank: None,
        right_flank: None,
    })
}

fn read_local_line_span_with_meta(
    catalog: &PackCatalog,
    bank_meta: &BTreeMap<String, BankMountMeta>,
    id: &PackPointerId,
    byte_start: usize,
    byte_end: usize,
) -> Option<LineSpan> {
    let bytes = match read_verified_tab_bytes_in(catalog, id) {
        Ok(b) => b,
        Err(e) if is_source_missing_err(e.as_ref()) => {
            try_relocate_bank_file(catalog, bank_meta, id)?.1
        }
        Err(_) => return None,
    };
    compute_line_span(&bytes, byte_start, byte_end)
}

pub(super) fn pad_sparse_bank_scores(
    scores: &mut Vec<f32>,
    bank_limit: usize,
    use_z_score_field: bool,
) {
    if use_z_score_field && scores.len() < bank_limit {
        scores.resize(bank_limit, 0.0);
    }
}

#[derive(Debug, Clone)]
pub struct DirectPagingPlan {
    pub hops: Vec<DirectPagingHopPlan>,
    pub void_score: f32,
    pub refreshed: Vec<String>,
    pub report: Option<GateReport>,
}

fn session_id_for_record(id: &PackPointerId, rec: &PointerRecord) -> String {
    match &rec.source {
        SourceRef::LocalFile { rel_path, .. } | SourceRef::GitBlob { rel_path, .. } => {
            format!("{}:{rel_path}", id.pack_id)
        }
        SourceRef::StateDbTurn {
            db_rel_path,
            turn_id,
            ..
        } => {
            format!("{}:{db_rel_path}:turn:{turn_id}", id.pack_id)
        }
        SourceRef::EphemeralArtifact {
            origin_uri,
            rel_path,
            ..
        } => match origin_uri.as_deref().filter(|s| !s.is_empty()) {
            Some(uri) => format!("{}:{uri}", id.pack_id),
            None => format!("{}:{rel_path}", id.pack_id),
        },
    }
}

/// Formats a Unix epoch timestamp in nanoseconds as a UTC `YYYY-MM-DD` date
/// using Howard Hinnant's proleptic Gregorian `civil_from_days` algorithm.
pub(super) fn format_utc_date_from_epoch_ns(ns: i64) -> Option<String> {
    if ns < 0 {
        return None;
    }
    let days = ns.div_euclid(1_000_000_000).div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    if !(1970..=9999).contains(&year) {
        return None;
    }
    Some(format!("{year:04}-{m:02}-{d:02}"))
}

fn extract_date_prefix(path: &str) -> Option<String> {
    for candidate in [path, path.rsplit('/').next().unwrap_or(path)] {
        if let Some(prefix) = candidate.get(..10) {
            let b = prefix.as_bytes();
            let valid_sep = b[4] == b'-' && b[7] == b'-';
            let valid_digits = b
                .iter()
                .enumerate()
                .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit());
            if valid_sep && valid_digits {
                let month = prefix[5..7].parse::<u32>().ok()?;
                let day = prefix[8..10].parse::<u32>().ok()?;
                if (1..=12).contains(&month) && (1..=31).contains(&day) {
                    return Some(prefix.to_owned());
                }
            }
        }
    }
    None
}

pub(super) fn record_date(rec: &PointerRecord) -> Option<String> {
    if rec.created_at_ns > 0 {
        if let Ok(ns) = i64::try_from(rec.created_at_ns) {
            if let Some(d) = format_utc_date_from_epoch_ns(ns) {
                return Some(d);
            }
        }
    }
    if let SourceRef::EphemeralArtifact { captured_at_ns, .. } = &rec.source {
        if *captured_at_ns > 0 {
            if let Ok(ns) = i64::try_from(*captured_at_ns) {
                if let Some(d) = format_utc_date_from_epoch_ns(ns) {
                    return Some(d);
                }
            }
        }
    }
    if let Some(hint) = rec.stat_hint.as_ref().filter(|h| h.mtime_ns > 0) {
        if let Some(d) = format_utc_date_from_epoch_ns(hint.mtime_ns) {
            return Some(d);
        }
    }
    match &rec.source {
        SourceRef::LocalFile { rel_path, .. }
        | SourceRef::GitBlob { rel_path, .. }
        | SourceRef::EphemeralArtifact { rel_path, .. } => extract_date_prefix(rel_path),
        SourceRef::StateDbTurn { db_rel_path, .. } => extract_date_prefix(db_rel_path),
    }
}

fn anchor_token_ranges(total: usize, window: usize, max_anchors: usize) -> Vec<(usize, usize)> {
    if total == 0 || window == 0 || max_anchors == 0 {
        return Vec::new();
    }
    if total <= window || max_anchors == 1 {
        return vec![(0, total.min(window))];
    }
    if total <= window.saturating_mul(max_anchors) {
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < total && ranges.len() < max_anchors {
            let end = (start + window).min(total);
            if end - start < 24 && !ranges.is_empty() {
                if ranges.len() >= 2 {
                    ranges.pop();
                }
                ranges.push((total.saturating_sub(window), total));
                break;
            }
            ranges.push((start, end));
            start = end;
        }
        return ranges;
    }
    let span = total - window;
    (0..max_anchors)
        .map(|i| {
            let s = (i * span) / (max_anchors - 1);
            (s, s + window)
        })
        .collect()
}

fn f16_to_unit_f32(v16: &[u16; JEPA_DIM]) -> [f32; JEPA_DIM] {
    let mut out = [0.0f32; JEPA_DIM];
    let mut norm_sq = 0.0f64;
    for i in 0..JEPA_DIM {
        let v = f16_to_f32(v16[i]);
        out[i] = v;
        norm_sq += f64::from(v) * f64::from(v);
    }
    if norm_sq > 1e-12 {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in &mut out {
            *x *= inv;
        }
    }
    out
}

fn unit_f32_to_f16(v: &[f32; JEPA_DIM]) -> [u16; JEPA_DIM] {
    let mut out = [0u16; JEPA_DIM];
    for i in 0..JEPA_DIM {
        out[i] = f32_to_f16(v[i]);
    }
    out
}

/// Dampen massive-activation sink coordinates in a raw hidden-state signature
/// using stateless per-vector median/MAD `asinh` scaling when a single outlier
/// dimension dominates the vector's L2 energy (`>= 25%`).
fn dampen_outlier_dims(wsig: Vec<f32>) -> Vec<f32> {
    let mut sorted: Vec<f32> = wsig.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.len() < 16 {
        return wsig;
    }
    let mut norm_sq = 0.0f64;
    let mut max_sq = 0.0f64;
    for &x in &sorted {
        let sq = f64::from(x) * f64::from(x);
        norm_sq += sq;
        if sq > max_sq {
            max_sq = sq;
        }
    }
    if !(norm_sq > 1e-12 && max_sq / norm_sq >= 0.25) {
        return wsig;
    }
    let mid = sorted.len() / 2;
    sorted.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = sorted[mid];
    let mut dev: Vec<f32> = sorted.iter().map(|&x| (x - med).abs()).collect();
    dev.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let scale = dev[mid] * 1.4826;
    if !(scale.is_finite() && scale > 1e-6) {
        return wsig;
    }
    wsig.into_iter()
        .map(|x| {
            if x.is_finite() {
                ((x - med) / scale).asinh()
            } else {
                0.0
            }
        })
        .collect()
}

fn mean_wsig_text(kv: &mut FoveaKv, text: &str) -> Result<Vec<f32>> {
    let clean = if text.contains('\0') {
        std::borrow::Cow::Owned(text.replace('\0', " "))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    let encoded = kv.pool_encode_page(TEMP_WSIG_PAGE_ID, &clean);
    match encoded {
        Ok(_) => {
            let sig = kv.pool_get_wsig(TEMP_WSIG_PAGE_ID);
            let _ = kv.pool_evict(TEMP_WSIG_PAGE_ID);
            Ok(dampen_outlier_dims(sig?))
        }
        Err(err) => {
            let _ = kv.pool_evict(TEMP_WSIG_PAGE_ID);
            let ids = kv.tokenize(&clean, false)?;
            if ids.is_empty() {
                return Err(err.into());
            }
            if err.message.to_ascii_lowercase().contains("unsupport") {
                Ok(dampen_outlier_dims(
                    kv.query_wsig(&ids[..ids.len().min(ANCHOR_WINDOW_TOKENS)])?,
                ))
            } else {
                Err(err.into())
            }
        }
    }
}

pub(super) fn extract_anchor_wsig(kv: &mut FoveaKv, text: &str) -> Result<Vec<f32>> {
    signature(kv, text)?.ok_or_else(|| "anchor produced empty signature".into())
}

fn transform_wpk256_through_stack(
    wpk_in: &[f32; anamnesis_v2::BANK_V2_WPK_DIM],
    rosetta: Option<&anamnesis_v2::RosettaPassport>,
    jepa: Option<&anamnesis_v2::JepaV5Projector>,
) -> [f32; JEPA_DIM] {
    let mut wpk = *wpk_in;
    if let Some(anamnesis_v2::RosettaPassport::V1(map)) = rosetta {
        if map.dim() == anamnesis_v2::BANK_V2_WPK_DIM {
            if let Ok(mapped) = map.map_forward(&wpk) {
                wpk = anamnesis_v2::to_wpk256_unit(&mapped);
            }
        }
    }
    if let Some(proj) = jepa {
        if let Ok(out) = proj.forward(&wpk) {
            return out;
        }
    }
    let mut out = [0.0f32; JEPA_DIM];
    let inv = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..JEPA_DIM {
        out[i] = wpk[i % anamnesis_v2::BANK_V2_WPK_DIM] * inv;
    }
    out
}

fn transform_raw_through_stack(
    raw_wsig: &[f32],
    wpk_fallback: &[f32; anamnesis_v2::BANK_V2_WPK_DIM],
    rosetta: Option<&anamnesis_v2::RosettaPassport>,
    jepa: Option<&anamnesis_v2::JepaV5Projector>,
) -> [f32; JEPA_DIM] {
    let wpk = if let Some(map) = rosetta {
        map.map_to_wpk256(raw_wsig).unwrap_or(*wpk_fallback)
    } else {
        *wpk_fallback
    };
    if let Some(proj) = jepa {
        if let Ok(out) = proj.forward(&wpk) {
            return out;
        }
    }
    let mut out = [0.0f32; JEPA_DIM];
    let inv = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..JEPA_DIM {
        out[i] = wpk[i % anamnesis_v2::BANK_V2_WPK_DIM] * inv;
    }
    out
}

/// Returns the midpoint byte offset of the highest-scoring native `SubAnchor` window
/// for a document under raw `wsig` cosine (falling back to `wpk256` dot product if
/// query and window widths differ).
fn best_native_window_span(
    windows: &[NativeWindow],
    q_sig: &[f32],
    q_wpk256: &[f32; anamnesis_v2::BANK_V2_WPK_DIM],
) -> Option<u64> {
    let mut best: Option<(f64, u64)> = None;
    for win in windows {
        let score = if !win.wsig.is_empty() && win.wsig.len() == q_sig.len() {
            let mut dot = 0.0f64;
            let mut nq = 0.0f64;
            let mut nw = 0.0f64;
            for (&a, &b) in q_sig.iter().zip(win.wsig.iter()) {
                let fa = f64::from(a);
                let fb = f64::from(b);
                dot += fa * fb;
                nq += fa * fa;
                nw += fb * fb;
            }
            if nq > 0.0 && nw > 0.0 {
                dot / (nq.sqrt() * nw.sqrt())
            } else {
                0.0
            }
        } else {
            q_wpk256
                .iter()
                .zip(win.wpk256.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        let mid = ((win.byte_start.saturating_add(win.byte_end)) / 2) as u64;
        if best.is_none_or(|(b, _)| score > b) {
            best = Some((score, mid));
        }
    }
    best.map(|(_, mid)| mid)
}

/// Computes MaxSim across every cached `SubAnchor` window of a document under the active
/// `ANMX` / `JEPA v5` stack, returning `(best_score, best_window_byte_span)`.
pub(super) fn score_windows_maxsim(
    q_emb: &[f32; JEPA_DIM],
    windows: &[NativeWindow],
    rosetta: Option<&anamnesis_v2::RosettaPassport>,
    jepa: Option<&anamnesis_v2::JepaV5Projector>,
) -> Option<(f32, (usize, usize))> {
    let mut best: Option<(f32, (usize, usize))> = None;
    for win in windows {
        let doc_emb = transform_raw_through_stack(&win.wsig, &win.wpk256, rosetta, jepa);
        let score = dot512(q_emb, &doc_emb);
        if best.is_none_or(|(b, _)| score > b) {
            best = Some((score, (win.byte_start, win.byte_end)));
        }
    }
    best
}

fn unit_l2_norm(v: &[f32]) -> f32 {
    v.iter()
        .filter(|x| x.is_finite())
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt() as f32
}

fn dot512(a: &[f32; JEPA_DIM], b: &[f32; JEPA_DIM]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

fn signature(kv: &mut FoveaKv, text: &str) -> Result<Option<Vec<f32>>> {
    require_wsig(kv)?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    let ids = kv.tokenize(text, false)?;
    if ids.is_empty() {
        return Ok(None);
    }
    if ids.len() <= ANCHOR_WINDOW_TOKENS {
        return Ok(Some(mean_wsig_text(kv, text)?));
    }
    let chunk = kv.detokenize(&ids[..ANCHOR_WINDOW_TOKENS])?;
    if chunk.trim().is_empty() {
        return Ok(Some(mean_wsig_text(kv, text)?));
    }
    Ok(Some(mean_wsig_text(kv, &chunk)?))
}

type DocAnchors = (Vec<[f32; JEPA_DIM]>, Vec<NativeWindow>);

fn locate_window_span(text: &str, slice: &str, cursor: usize, approx_start: usize, approx_end: usize) -> (usize, usize) {
    let total = text.len();
    if total == 0 {
        return (0, 0);
    }
    let needle = slice.trim();
    if !needle.is_empty() {
        if let Some(rel) = text.get(cursor..).and_then(|tail| tail.find(needle)) {
            let s = cursor + rel;
            let e = (s + needle.len()).min(total);
            return (s, e);
        }
        if let Some(abs) = text.find(needle) {
            let e = (abs + needle.len()).min(total);
            return (abs, e);
        }
    }
    let (s, e) = snap_span_to_utf8_boundaries(text.as_bytes(), approx_start.min(total), approx_end.min(total));
    if s < e {
        (s, e)
    } else {
        (0, total)
    }
}

fn file_anchors(kv: &mut FoveaKv, text: &str) -> Result<Option<DocAnchors>> {
    require_wsig(kv)?;
    let ids = kv.tokenize(text, false)?;
    if ids.is_empty() {
        return Ok(None);
    }
    let ranges = anchor_token_ranges(ids.len(), ANCHOR_WINDOW_TOKENS, MAX_LIVE_SUB_ANCHORS);
    let mut anchors = Vec::with_capacity(ranges.len());
    let mut windows = Vec::with_capacity(ranges.len());
    if ranges.len() == 1 && ranges[0] == (0, ids.len()) {
        let wsig = mean_wsig_text(kv, text)?;
        let projected = project_wsig_to_jepa512(&wsig);
        anchors.push(f16_to_unit_f32(&projected));
        let wpk256 = anamnesis_v2::to_wpk256_unit(&wsig);
        windows.push(NativeWindow {
            wsig,
            wpk256,
            byte_start: 0,
            byte_end: text.len(),
        });
        return Ok(Some((anchors, windows)));
    }
    let mut cursor = 0usize;
    let total_toks = ids.len().max(1);
    let text_len = text.len();
    for (s, e) in ranges {
        let slice = kv.detokenize(&ids[s..e])?;
        if slice.trim().is_empty() {
            continue;
        }
        let approx_s = s.saturating_mul(text_len) / total_toks;
        let approx_e = e.saturating_mul(text_len) / total_toks;
        let (byte_start, byte_end) = locate_window_span(text, &slice, cursor, approx_s, approx_e);
        if byte_end > cursor {
            cursor = byte_end.min(text_len);
        }
        let wsig = mean_wsig_text(kv, &slice)?;
        let wpk256 = anamnesis_v2::to_wpk256_unit(&wsig);
        let projected = project_wsig_to_jepa512(&wsig);
        anchors.push(f16_to_unit_f32(&projected));
        windows.push(NativeWindow {
            wsig,
            wpk256,
            byte_start,
            byte_end,
        });
    }
    if windows.is_empty() {
        let wsig = mean_wsig_text(kv, text)?;
        let projected = project_wsig_to_jepa512(&wsig);
        anchors.push(f16_to_unit_f32(&projected));
        let wpk256 = anamnesis_v2::to_wpk256_unit(&wsig);
        windows.push(NativeWindow {
            wsig,
            wpk256,
            byte_start: 0,
            byte_end: text.len(),
        });
    }
    Ok(Some((anchors, windows)))
}

fn build_live_anchor_bank(
    index: &PointerIndex,
    anchor_map: &BTreeMap<PointerId, Vec<[f32; JEPA_DIM]>>,
) -> Result<Option<LiveAnchorBank>> {
    let mut rows = Vec::new();
    for rec in index.records() {
        if matches!(
            rec.state,
            PointerState::Stale { .. } | PointerState::Tombstoned
        ) {
            continue;
        }
        let Some(row) = anchor_map.get(&rec.pointer_id) else {
            return Ok(None);
        };
        rows.push(row.clone());
    }
    if rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(LiveAnchorBank::build(
        index,
        DETERMINISTIC_PROJECTOR_FP,
        &rows,
    )?))
}

#[derive(Debug)]
struct StaleHitError {
    id: PackPointerId,
    source: Error,
}

impl std::fmt::Display for StaleHitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.source)
    }
}

impl std::error::Error for StaleHitError {}

fn dense_distribution_stats(scores: &[f32]) -> (f32, f32) {
    if scores.len() < 2 {
        return (0.0, 0.0);
    }
    let mut sorted: Vec<f32> = scores.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.len() < 2 {
        return (0.0, 0.0);
    }
    sorted.sort_by(|a, b| b.total_cmp(a));
    let n = sorted.len() as f64;
    let mean = sorted.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = sorted
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    let z = if std > 1e-6 {
        ((f64::from(sorted[0]) - mean) / std) as f32
    } else {
        0.0
    };
    let margin = sorted[0] - sorted[1];
    (z, margin)
}

fn should_admit_candidate(
    best_cov: f32,
    signal: &EpistemicVoidSignal,
    dense_z: f32,
    dense_margin: f32,
) -> bool {
    if best_cov < 0.999 {
        return false;
    }
    if signal.bm25_peak > 0.0 {
        return !signal.is_void(ADMIT_VOID_THRESHOLD);
    }
    dense_z >= 1.5 && dense_margin >= 0.05 && !signal.is_void(ADMIT_VOID_THRESHOLD)
}
fn readable<T>(path: &Path, result: std::io::Result<T>) -> std::io::Result<Option<T>> {
    match result {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            eprintln!("warning: skipping {}: {e}", super::ui::path(path));
            Ok(None)
        }
        other => other.map(Some),
    }
}
type RankOutcome = (
    Vec<PackHit>,
    EpistemicVoidSignal,
    Option<LiveReadTelemetry>,
    BTreeMap<PackPointerId, u64>,
);

impl Library {
    fn next(&self) -> String {
        format!("pack{}", self.catalog.mounted_packs().count() + 1)
    }
    pub fn count(&self) -> usize {
        self.catalog.mounted_packs().map(|p| p.index().len()).sum()
    }
    pub fn pack(&mut self, path: &Path) -> Result<()> {
        let path = path.canonicalize()?;
        let root = path.parent().ok_or("pack needs a parent directory")?;
        let pack_id = self.next();
        let mut spec = PackSpec::new(pack_id.clone(), root);
        spec.index_path = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid pack name")?
            .into();
        let mode = if root.join(&spec.bm25_path).is_file() {
            RetrievalMode::Bm25Hybrid
        } else {
            RetrievalMode::DenseOnly
        };
        self.catalog.mount_pack_with_mode(spec, mode)?;
        self.pack_roots.insert(pack_id, root.to_path_buf());
        Ok(())
    }

    /// Resolves multiple `--bank` selectors together, grouping selectors targeting the same
    /// canonical `.bank` file so overlapping groups (`--bank work --bank all`) mount each
    /// leaf strictly once without creating duplicate `work_2` bypasses (M9).
    pub fn bank_selectors(
        &mut self,
        selectors: &[String],
        default_bank_file: Option<&Path>,
    ) -> Result<Vec<String>> {
        let mut grouped: BTreeMap<PathBuf, Vec<Option<String>>> = BTreeMap::new();
        let mut mounted = Vec::new();
        for selector in selectors {
            let sel = selector.trim();
            if sel.is_empty() {
                return Err("empty --bank selector".into());
            }
            if sel.ends_with(".bank") || sel.contains(".bank#") {
                let (file_str, node_opt) = match sel.split_once(".bank#") {
                    Some((prefix, node)) => (format!("{prefix}.bank"), Some(node)),
                    None => (sel.to_owned(), None),
                };
                if let Some(node) = node_opt {
                    if node.is_empty() {
                        return Err(format!("empty node name in --bank selector {sel:?}").into());
                    }
                    validate_bank_id(node)?;
                }
                let bank_path = super::config::expand(&file_str)?;
                let canon = std::fs::canonicalize(&bank_path).unwrap_or(bank_path);
                grouped
                    .entry(canon)
                    .or_default()
                    .push(node_opt.map(str::to_owned));
                continue;
            }
            if let Ok(expanded) = super::config::expand(sel) {
                if expanded.is_dir() && expanded.join("pointers.anmp").is_file() {
                    self.pack(&expanded.join("pointers.anmp"))?;
                    mounted.push(sel.to_owned());
                    continue;
                }
            }
            validate_bank_id(sel)?;
            let bank_path = match default_bank_file {
                Some(p) => p.to_path_buf(),
                None => default_bank_path()?,
            };
            let canon = std::fs::canonicalize(&bank_path).unwrap_or(bank_path);
            grouped
                .entry(canon)
                .or_default()
                .push(Some(sel.to_owned()));
        }
        for (bank_path, node_opts) in grouped {
            let m = self.mount_nodes_from_bank_file(&bank_path, &node_opts)?;
            mounted.extend(m);
        }
        Ok(mounted)
    }

    /// Mounts a single `--bank <selector>` entry once at startup/mount time (zero hot-path SQL).
    #[allow(dead_code)]
    pub fn bank_selector(
        &mut self,
        selector: &str,
        default_bank_file: Option<&Path>,
    ) -> Result<Vec<String>> {
        self.bank_selectors(&[selector.to_owned()], default_bank_file)
    }

    fn mount_nodes_from_bank_file(
        &mut self,
        bank_path: &Path,
        node_opts: &[Option<String>],
    ) -> Result<Vec<String>> {
        let canon_bank = std::fs::canonicalize(bank_path).unwrap_or_else(|_| bank_path.to_path_buf());
        let bank = Bank::open_readonly(&canon_bank)?;
        let want_all = node_opts.iter().any(Option::is_none);
        let mut leaves = Vec::new();
        let mut seen_leaf_ids = BTreeSet::new();
        if want_all {
            for n in bank.list_nodes()? {
                if n.kind.is_leaf() && seen_leaf_ids.insert(n.id.clone()) {
                    leaves.push(n);
                }
            }
        } else {
            let req_ids: Vec<&str> = node_opts
                .iter()
                .filter_map(|o| o.as_deref())
                .collect();
            for n in bank.resolve_wide_net(&req_ids, self.bank_strict)?.leaves {
                if seen_leaf_ids.insert(n.id.clone()) {
                    leaves.push(n);
                }
            }
        }
        // Surface runtime index load errors explicitly and store per bank file (M10).
        let rt = bank.load_runtime_index()?;
        self.bank_runtimes.insert(canon_bank.clone(), rt);
        if let Ok(st) = bank.stats_v2() {
            self.bank_v2_stats = Some(st);
        }

        let mut used_ids: BTreeSet<String> = self
            .catalog
            .mounted_packs()
            .map(|p| p.id().to_owned())
            .collect();
        let mut mounted = Vec::with_capacity(leaves.len());

        for leaf in leaves {
            let dedup_key = (canon_bank.clone(), leaf.id.clone());
            if let Some(existing_pid) = self.mounted_bank_leaves.get(&dedup_key) {
                mounted.push(existing_pid.clone());
                continue;
            }
            let (node, mount_root, index, sidecar) = bank.load_leaf_pack_parts(&leaf.id)?;
            if !mount_root.is_dir() {
                return Err(Error::SourceMissing {
                    pointer_id: node.id.clone(),
                    detail: format!("bank leaf root directory missing: {}", mount_root.display()),
                }
                .into());
            }
            let single_file_scope = bank.single_file_scope(&node.id)?;
            let pack_id = Bank::safe_pack_id(&node.id, &mut used_ids);
            let mode = if sidecar.is_some() {
                RetrievalMode::Bm25Hybrid
            } else {
                RetrievalMode::DenseOnly
            };
            self.catalog.mount_preloaded_pack(
                pack_id.clone(),
                ROOT_WORKSPACE.into(),
                &mount_root,
                index,
                sidecar,
                vec![node.kind.as_str().to_owned()],
                Some(format!("bank:{}", node.id)),
                mode,
            )?;
            self.pack_roots.insert(pack_id.clone(), mount_root.clone());
            self.bank_meta.insert(
                pack_id.clone(),
                BankMountMeta {
                    root_path: mount_root,
                    exclude_globs: node.exclude_globs,
                    kind: node.kind,
                    bank_file: canon_bank.clone(),
                    single_file_scope,
                },
            );
            self.mounted_bank_leaves.insert(dedup_key, pack_id.clone());
            mounted.push(pack_id);
        }
        Ok(mounted)
    }

    /// Refreshes (or newly mounts) a single leaf from `bank_path` into the in-memory `PackCatalog`
    /// once (zero hot-path SQL), returning `(pack_id, doc_count)`.
    pub fn mount_bank_leaf_refresh(
        &mut self,
        bank_path: &Path,
        leaf_id: &str,
    ) -> Result<(String, usize)> {
        let canon_bank = std::fs::canonicalize(bank_path).unwrap_or_else(|_| bank_path.to_path_buf());
        let bank = Bank::open_readonly(&canon_bank)?;
        let (node, mount_root, index, sidecar) = bank.load_leaf_pack_parts(leaf_id)?;
        let rt = bank.load_runtime_index()?;
        self.bank_runtimes.insert(canon_bank.clone(), rt);
        if let Ok(st) = bank.stats_v2() {
            self.bank_v2_stats = Some(st);
        }
        if !mount_root.is_dir() {
            return Err(Error::SourceMissing {
                pointer_id: node.id.clone(),
                detail: format!("bank leaf root directory missing: {}", mount_root.display()),
            }
            .into());
        }
        let single_file_scope = bank.single_file_scope(&node.id)?;
        let doc_count = index.len();
        let dedup_key = (canon_bank.clone(), node.id.clone());
        let existing_pid = self.mounted_bank_leaves.get(&dedup_key).cloned().or_else(|| {
            self.catalog
                .mounted_packs()
                .find(|p| p.card().description.as_deref() == Some(&format!("bank:{}", node.id)))
                .map(|p| p.id().to_owned())
        });
        let pack_id = if let Some(pid) = existing_pid {
            let _ = self.catalog.unmount_pack(&pid);
            pid
        } else {
            let mut used_ids: BTreeSet<String> = self
                .catalog
                .mounted_packs()
                .map(|p| p.id().to_owned())
                .collect();
            Bank::safe_pack_id(&node.id, &mut used_ids)
        };
        let mode = if sidecar.is_some() {
            RetrievalMode::Bm25Hybrid
        } else {
            RetrievalMode::DenseOnly
        };
        self.catalog.mount_preloaded_pack(
            pack_id.clone(),
            ROOT_WORKSPACE.into(),
            &mount_root,
            index,
            sidecar,
            vec![node.kind.as_str().to_owned()],
            Some(format!("bank:{}", node.id)),
            mode,
        )?;
        self.pack_roots.insert(pack_id.clone(), mount_root.clone());
        self.bank_meta.insert(
            pack_id.clone(),
            BankMountMeta {
                root_path: mount_root,
                exclude_globs: node.exclude_globs,
                kind: node.kind,
                bank_file: canon_bank,
                single_file_scope,
            },
        );
        self.mounted_bank_leaves.insert(dedup_key, pack_id.clone());
        Ok((pack_id, doc_count))
    }
    pub fn index(&mut self, kv: &mut FoveaKv, root: &Path) -> Result<()> {
        require_wsig(kv)?;
        let mut policy = RootPolicy::new();
        let root = policy.register_root(ROOT_WORKSPACE, root)?;
        let mut dirs = vec![root.clone()];
        let mut index = PointerIndex::new();
        let mut anchor_map = BTreeMap::new();
        let mut wpk_map = BTreeMap::new();
        let mut win_map = BTreeMap::new();
        while let Some(dir) = dirs.pop() {
            let entries = if dir == root {
                fs::read_dir(&dir)?
            } else {
                let Some(entries) = readable(&dir, fs::read_dir(&dir))? else {
                    continue;
                };
                entries
            };
            let mut files = Vec::new();
            for entry in entries {
                if let Some(entry) = readable(&dir, entry)? {
                    files.push(entry);
                }
            }
            files.sort_by_key(|e| e.file_name());
            for entry in files {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if name.starts_with('.')
                    || matches!(name, "target" | "node_modules" | "__pycache__")
                {
                    continue;
                }
                let path = entry.path();
                let Some(ty) = readable(&path, entry.file_type())? else {
                    continue;
                };
                if ty.is_dir() {
                    dirs.push(path);
                    continue;
                }
                if !ty.is_file()
                    || readable(&path, entry.metadata())?.is_none_or(|m| m.len() > FILE_CAP)
                {
                    continue;
                }
                let Some(rel) = path.strip_prefix(&root)?.to_str() else {
                    continue;
                };
                let (bytes, hint) =
                    match policy.read_all_under_root_bounded(ROOT_WORKSPACE, rel, FILE_CAP) {
                        Ok(file) => file,
                        // RootPolicy preserves OS errors as their display detail.
                        Err(Error::Io { detail, .. })
                            if [1, 13].iter().any(|&n| {
                                detail == std::io::Error::from_raw_os_error(n).to_string()
                            }) =>
                        {
                            eprintln!(
                                "warning: skipping {}: {detail}",
                                super::ui::path(&path)
                            );
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    };
                add_record(
                    kv,
                    &mut index,
                    &mut anchor_map,
                    &mut wpk_map,
                    &mut win_map,
                    rel,
                    &bytes,
                    hint,
                )?;
            }
        }
        if let Some(bank) = build_live_anchor_bank(&index, &anchor_map)? {
            index.set_live_anchors(Some(bank));
        }
        let pack_id = self.next();
        self.catalog
            .mount_live_index(pack_id.clone(), &root, index)?;
        self.pack_roots.insert(pack_id.clone(), root);
        self.pack_anchor_rows.insert(pack_id.clone(), anchor_map);
        self.pack_wpk256.insert(pack_id.clone(), wpk_map);
        self.pack_window_vecs.insert(pack_id, win_map);
        Ok(())
    }
    pub fn ingest(&mut self, kv: &mut FoveaKv, path: &Path, dir_only: bool) -> Result<()> {
        require_wsig(kv)?;
        let ty = fs::symlink_metadata(path)?.file_type();
        if ty.is_dir() {
            return self.index(kv, path);
        }
        if dir_only {
            return Err("expected a directory".into());
        }
        if !ty.is_file() {
            return Err("expected a regular file or directory".into());
        }
        let path = std::path::absolute(path)?;
        let root = path.parent().ok_or("file needs a parent")?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid filename")?;
        let mut policy = RootPolicy::new();
        let root = policy.register_root(ROOT_WORKSPACE, root)?;
        let (bytes, hint) = policy.read_all_under_root_bounded(ROOT_WORKSPACE, name, FILE_CAP)?;
        let mut index = PointerIndex::new();
        let mut anchor_map = BTreeMap::new();
        let mut wpk_map = BTreeMap::new();
        let mut win_map = BTreeMap::new();
        if !add_record(
            kv,
            &mut index,
            &mut anchor_map,
            &mut wpk_map,
            &mut win_map,
            name,
            &bytes,
            hint,
        )? {
            return Err("expected non-empty UTF-8 text".into());
        }
        if let Some(bank) = build_live_anchor_bank(&index, &anchor_map)? {
            index.set_live_anchors(Some(bank));
        }
        let pack_id = self.next();
        self.catalog
            .mount_live_index(pack_id.clone(), &root, index)?;
        self.pack_roots.insert(pack_id.clone(), root);
        self.pack_anchor_rows.insert(pack_id.clone(), anchor_map);
        self.pack_wpk256.insert(pack_id.clone(), wpk_map);
        self.pack_window_vecs.insert(pack_id, win_map);
        Ok(())
    }
    pub fn entries(&self) -> Vec<PageEntry> {
        let mut out = Vec::new();
        for p in self.catalog.mounted_packs() {
            let root = self.pack_roots.get(p.id());
            let pack_slug = root
                .and_then(|r| r.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let pack_root = root
                .map(|r| r.to_string_lossy().into_owned())
                .unwrap_or_default();
            for r in p.index().records() {
                let pointer_hex = r.pointer_id.to_hex();
                let rel_path = match &r.source {
                    SourceRef::LocalFile { rel_path, .. } => rel_path.clone(),
                    _ => pointer_hex.clone(),
                };
                let full_path = if pack_root.is_empty() {
                    rel_path.clone()
                } else {
                    Path::new(&pack_root)
                        .join(&rel_path)
                        .to_string_lossy()
                        .into_owned()
                };
                let orig_bank_id = p
                    .card()
                    .description
                    .as_deref()
                    .and_then(|d| d.strip_prefix("bank:"))
                    .map(str::to_owned);
                let canonical_label = format!("{}:{rel_path}", p.id());
                let pool_id = format!("{}_{pointer_hex}", p.id());
                out.push(PageEntry {
                    pack_id: p.id().to_owned(),
                    pack_slug: pack_slug.clone(),
                    orig_bank_id,
                    pointer_hex,
                    pool_id,
                    rel_path,
                    full_path,
                    canonical_label,
                });
            }
        }
        out.sort_by(|a, b| a.canonical_label.cmp(&b.canonical_label));
        out
    }
    pub fn resolve_mount_entry(&self, target: &str) -> Result<(PageEntry, PackPointerId)> {
        let entries = self.entries();
        let mut exact = Vec::new();
        for e in &entries {
            let slug_match = e
                .pack_slug
                .as_deref()
                .is_some_and(|slug| target == format!("{slug}:{}", e.rel_path));
            if target == e.canonical_label || target == e.pool_id || slug_match {
                exact.push(e);
            }
        }
        let chosen = if !exact.is_empty() {
            exact
        } else {
            entries
                .iter()
                .filter(|e| {
                    target.eq_ignore_ascii_case(&e.pointer_hex)
                        || target == e.rel_path
                        || target == e.full_path
                })
                .collect()
        };
        let entry = match chosen.as_slice() {
            [one] => (*one).clone(),
            [] => return Err(format!("unknown mount page {target:?}").into()),
            _ => return Err(format!("ambiguous mount page {target:?}").into()),
        };
        let pack = self
            .catalog
            .pack(&entry.pack_id)
            .ok_or("missing pack for mount")?;
        let ptr = pack
            .index()
            .records()
            .iter()
            .find(|r| r.pointer_id.to_hex() == entry.pointer_hex)
            .ok_or("missing pointer for mount")?
            .pointer_id;
        Ok((
            entry.clone(),
            PackPointerId {
                pack_id: entry.pack_id,
                pointer_id: ptr,
            },
        ))
    }
    pub fn pack_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for p in self.catalog.mounted_packs() {
            names.push(p.id().to_owned());
            if let Some(orig) = p
                .card()
                .description
                .as_deref()
                .and_then(|d| d.strip_prefix("bank:"))
            {
                names.push(orig.to_owned());
            }
            if let Some(slug) = self
                .pack_roots
                .get(p.id())
                .and_then(|r| r.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
            {
                names.push(slug.to_owned());
            }
        }
        names
    }
    pub fn is_session_pack(&self, pack_id: &str) -> bool {
        self.bank_meta
            .get(pack_id)
            .is_some_and(|m| m.kind == BankKind::Session)
    }
    fn find_unmatched_deny(
        gate: &MemoryGate,
        entries: &[PageEntry],
        pack_names: &[String],
    ) -> Vec<String> {
        let mut unmatched = Vec::new();
        for pat in &gate.deny {
            if !entries.iter().any(|e| e.matches_pattern_in(pat, pack_names)) {
                unmatched.push(pat.clone());
            }
        }
        unmatched
    }
    pub fn validate_gate(&self, backend_caps: u64, gate: &MemoryGate) -> Result<()> {
        let supports_beta = backend_caps & FOVEA_KV_CAP_NOPE_DIMMER != 0;
        let supports_rope_bokeh = backend_caps & FOVEA_KV_CAP_ROPE_BOKEH != 0;
        if gate.mounts.iter().any(|m| m.beta.is_some()) && !supports_beta {
            return Err(NOPE_BETA_ERR.into());
        }
        if gate
            .mounts
            .iter()
            .any(|m| m.focus == FocusMode::Bokeh && m.beta.is_none())
            && !supports_beta
            && !supports_rope_bokeh
        {
            return Err(BOKEH_CAP_ERR.into());
        }
        let pack_names = self.pack_names();
        for spec in &gate.mounts {
            let (entry, _) = self.resolve_mount_entry(&spec.page)?;
            if gate.recall == RecallMode::Off {
                return Err("page blocked by memory gate: recall is off".into());
            }
            if !gate.permits_in(&entry, &pack_names) {
                return Err("page blocked by memory gate".into());
            }
        }
        Ok(())
    }
    pub fn preview_gate(&self, backend_caps: u64, gate: &MemoryGate) -> GateReport {
        let entries = self.entries();
        let pack_names = self.pack_names();
        let mut available_pages = Vec::new();
        let mut blocked_count = 0usize;
        for e in &entries {
            if gate.permits_in(e, &pack_names) {
                available_pages.push(e.canonical_label.clone());
            } else {
                blocked_count += 1;
            }
        }
        let supports_beta = backend_caps & FOVEA_KV_CAP_NOPE_DIMMER != 0;
        let supports_rope_bokeh = backend_caps & FOVEA_KV_CAP_ROPE_BOKEH != 0;
        let mut valid_mounts = Vec::new();
        let mut blocked_mounts = Vec::new();
        for m in &gate.mounts {
            match self.resolve_mount_entry(&m.page) {
                Err(err) => blocked_mounts.push((m.label(), err.to_string())),
                Ok((entry, _)) => {
                    if gate.recall == RecallMode::Off {
                        blocked_mounts.push((
                            m.label(),
                            "page blocked by memory gate: recall is off".into(),
                        ));
                    } else if !gate.permits_in(&entry, &pack_names) {
                        blocked_mounts.push((m.label(), "page blocked by memory gate".into()));
                    } else if m.beta.is_some() && !supports_beta {
                        blocked_mounts.push((m.label(), NOPE_BETA_ERR.into()));
                    } else if m.focus == FocusMode::Bokeh
                        && m.beta.is_none()
                        && !supports_beta
                        && !supports_rope_bokeh
                    {
                        blocked_mounts.push((m.label(), BOKEH_CAP_ERR.into()));
                    } else {
                        valid_mounts.push(m.label());
                    }
                }
            }
        }
        let unmatched_deny = Self::find_unmatched_deny(gate, &entries, &pack_names);
        if !unmatched_deny.is_empty() {
            eprintln!(
                "[gate] warning: unmatched deny pattern(s): {}",
                unmatched_deny.join(", ")
            );
        }
        let available_count = available_pages.len();
        GateReport {
            recall: gate.recall,
            available_pages,
            available_count,
            blocked_count,
            valid_mounts,
            blocked_mounts,
            unmatched_deny,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn rank_in_with_mode(
        catalog: &PackCatalog,
        pack_wpk256: &BTreeMap<String, BTreeMap<PointerId, [f32; anamnesis_v2::BANK_V2_WPK_DIM]>>,
        pack_window_vecs: &BTreeMap<String, BTreeMap<PointerId, Vec<NativeWindow>>>,
        bank_meta: &BTreeMap<String, BankMountMeta>,
        bank_runtimes: &BTreeMap<PathBuf, anamnesis_v2::BankRuntimeIndex>,
        kv: &mut FoveaKv,
        q: &str,
        hybrid_lexical: bool,
        rosetta: Option<&anamnesis_v2::RosettaPassport>,
        jepa: Option<&anamnesis_v2::JepaV5Projector>,
    ) -> Result<RankOutcome> {
        let total: usize = catalog.mounted_packs().map(|p| p.index().len()).sum();
        if total == 0 || q.trim().is_empty() {
            return Ok((Vec::new(), Default::default(), None, BTreeMap::new()));
        }
        let Some(v) = signature(kv, q)? else {
            return Ok((Vec::new(), Default::default(), None, BTreeMap::new()));
        };
        let raw_wpk_norm = unit_l2_norm(&v);
        // Keep query representations strictly separated by document source tag:
        // - `q_wpk256_native`: raw `n_embd`-D `wsig` folded to 256-D (fallback / telemetry).
        // - `q_jl_wpk256`: `JL512(wsig)` folded to 256-D (matches older `WsigProjected512` records & bank JL512).
        // - `q_sketch_wpk256`: `text_to_jepa512_sketch(q)` folded to 256-D (matches offline `TextSketch512` `.bank` leaves).
        let q_wpk256_native = anamnesis_v2::to_wpk256_unit(&v);
        let q_jl_f32: Vec<f32> = project_wsig_to_jepa512(&v)
            .iter()
            .map(|&b| f16_to_f32(b))
            .collect();
        let q_jl_wpk256 = anamnesis_v2::to_wpk256_unit(&q_jl_f32);
        let q_sketch_f32: Vec<f32> = text_to_jepa512_sketch(q)
            .iter()
            .map(|&b| f16_to_f32(b))
            .collect();
        let q_sketch_wpk256 = anamnesis_v2::to_wpk256_unit(&q_sketch_f32);
        let use_stack = jepa.is_some() || rosetta.is_some();
        let q_hub_native = use_stack
            .then(|| transform_raw_through_stack(&v, &q_wpk256_native, rosetta, jepa));
        let q_hub_jl = use_stack.then(|| transform_wpk256_through_stack(&q_jl_wpk256, None, jepa));
        let q_hub_sketch = use_stack.then(|| transform_wpk256_through_stack(&q_sketch_wpk256, None, jepa));
        let shortlist_k = SHORTLIST_K.min(total);
        let dense_hits = catalog.search_packs_with_mode(
            q,
            None,
            Some(&v),
            None,
            RetrievalMode::DenseOnly,
            shortlist_k,
        )?;
        let pre_dense_scores: Vec<f32> = dense_hits.iter().map(|h| h.dense_score).collect();
        let mut hits = if hybrid_lexical {
            let mut merged = dense_hits;
            let mut seen: BTreeSet<PackPointerId> = merged.iter().map(|h| h.id.clone()).collect();
            let lex_hits = catalog.search_packs_with_mode(
                q,
                None,
                None,
                None,
                RetrievalMode::Bm25Only,
                shortlist_k,
            )?;
            for lh in lex_hits {
                if seen.insert(lh.id.clone()) {
                    merged.push(lh);
                }
            }
            merged
        } else if !dense_hits.is_empty() {
            dense_hits
        } else {
            catalog.search_packs_with_mode(
                q,
                None,
                Some(&v),
                None,
                RetrievalMode::Bm25Hybrid,
                shortlist_k,
            )?
        };
        if hits.len() > shortlist_k && !hybrid_lexical {
            hits.truncate(shortlist_k);
        }
        // Apply Rosetta passport -> JEPA v5 projection live in a matched 256-D space per `jepa_source_tag`,
        // using multi-window SubAnchor MaxSim across every cached window of each document.
        // Also populate `winning_spans` in native `SubAnchor + CSLS` mode (`use_stack == false`)
        // so fresh-HOME viewports anchor inside the winning body window (B3).
        let mut winning_spans: BTreeMap<PackPointerId, u64> = BTreeMap::new();
        if use_stack {
            for h in &mut hits {
                if let Some(rec) = catalog
                    .pack(&h.id.pack_id)
                    .and_then(|p| p.index().get(&h.id.pointer_id))
                {
                    let mut updated_dense = false;
                    match rec.jepa_source_tag {
                        JepaSourceTag::WsigProjected512 => {
                            if let Some(q_emb) = q_hub_native.as_ref() {
                                if let Some(windows) = pack_window_vecs
                                    .get(&h.id.pack_id)
                                    .and_then(|m| m.get(&h.id.pointer_id))
                                    .filter(|ws| !ws.is_empty())
                                {
                                    if let Some((best_score, (bs, be))) =
                                        score_windows_maxsim(q_emb, windows, rosetta, jepa)
                                    {
                                        h.dense_score = best_score;
                                        winning_spans.insert(
                                            h.id.clone(),
                                            ((bs.saturating_add(be)) / 2) as u64,
                                        );
                                        updated_dense = true;
                                    }
                                } else if let Some(doc_wpk) = pack_wpk256
                                    .get(&h.id.pack_id)
                                    .and_then(|m| m.get(&h.id.pointer_id))
                                {
                                    let doc_emb = transform_wpk256_through_stack(doc_wpk, rosetta, jepa);
                                    h.dense_score = dot512(q_emb, &doc_emb);
                                    updated_dense = true;
                                } else if let Some(q_emb_jl) = q_hub_jl.as_ref() {
                                    // Backward compatibility for older packs without cached native windows:
                                    // fold both query and doc from JL512 without applying model-space Rosetta.
                                    let doc_f32: Vec<f32> = rec.jepa_512.iter().map(|&b| f16_to_f32(b)).collect();
                                    let doc_wpk = anamnesis_v2::to_wpk256_unit(&doc_f32);
                                    let doc_emb = transform_wpk256_through_stack(&doc_wpk, None, jepa);
                                    h.dense_score = dot512(q_emb_jl, &doc_emb);
                                    updated_dense = true;
                                }
                            }
                        }
                        JepaSourceTag::TextSketch512 => {
                            // Never compare neural `wsig` or model-space Rosetta against offline TextSketch vectors.
                            if let Some(q_emb) = q_hub_sketch.as_ref() {
                                let doc_f32: Vec<f32> = rec.jepa_512.iter().map(|&b| f16_to_f32(b)).collect();
                                let doc_wpk = anamnesis_v2::to_wpk256_unit(&doc_f32);
                                let doc_emb = transform_wpk256_through_stack(&doc_wpk, None, jepa);
                                h.dense_score = dot512(q_emb, &doc_emb);
                                updated_dense = true;
                            }
                        }
                        JepaSourceTag::GoodViewJepa512 => {}
                    }
                    // Keep displayed `/find` score column consistent with live JEPA/Rosetta dense_score
                    // on non-bank shelves (wide-net scoring overwrites `h.z_score` below when active).
                    if updated_dense {
                        h.z_score = f64::from(h.dense_score);
                    }
                }
            }
        }
        // Fill winning window midpoints for native `SubAnchor + CSLS` mode (and any hit without
        // a stack-computed span) directly from cached `pack_window_vecs` (B3).
        for h in &hits {
            if winning_spans.contains_key(&h.id) {
                continue;
            }
            if let Some(windows) = pack_window_vecs
                .get(&h.id.pack_id)
                .and_then(|m| m.get(&h.id.pointer_id))
                .filter(|ws| !ws.is_empty())
            {
                if let Some(mid) = best_native_window_span(windows, &v, &q_wpk256_native) {
                    winning_spans.insert(h.id.clone(), mid);
                }
            }
        }
        // Recompute dense distribution stats AFTER `use_stack` MaxSim rescoring so
        // `should_admit_candidate` reflects the rescored `dense_score` values (B3).
        let (dense_z, dense_margin) = {
            if use_stack {
                let rescored: Vec<f32> = hits.iter().map(|h| h.dense_score).collect();
                dense_distribution_stats(&rescored)
            } else {
                dense_distribution_stats(&pre_dense_scores)
            }
        };
        // Detect mixed vector spaces (e.g. bank TextSketch512 + non-bank neural WsigProjected512)
        // so we never compare incompatible z-scores across spaces (H4).
        let mut hit_spaces = BTreeSet::new();
        for h in &hits {
            if let Some(rec) = catalog
                .pack(&h.id.pack_id)
                .and_then(|p| p.index().get(&h.id.pointer_id))
            {
                hit_spaces.insert((rec.jepa_source_tag as u8, rec.projector_fp));
            }
        }
        let mixed_spaces = hit_spaces.len() > 1;
        // Fetch lexical BM25 scores for apples-to-apples mixed-space comparison (H4).
        let mut lex_scores: BTreeMap<PackPointerId, f64> = BTreeMap::new();
        if mixed_spaces {
            if let Ok(bm_hits) = catalog.search_packs_with_mode(
                q,
                None,
                None,
                None,
                RetrievalMode::Bm25Only,
                shortlist_k.max(total.min(64)),
            ) {
                for bh in bm_hits {
                    if bh.bm25_score > 0.0 {
                        lex_scores.insert(bh.id, bh.bm25_score);
                    }
                }
            }
            for h in &mut hits {
                if let Some(&bs) = lex_scores.get(&h.id) {
                    h.bm25_score = bs;
                }
            }
        }
        // Additive Wide-Net scoring pass using per-bank-file BankRuntimeIndex (M10 + H4).
        // Never compare z-scores across incompatible vector spaces when `mixed_spaces` is true.
        let mut wide_hits_by_id: BTreeMap<PackPointerId, anamnesis_v2::WideNetHit> =
            BTreeMap::new();
        let mut winning_is_text_sketch = false;
        let has_active_runtime = bank_runtimes.values().any(|r| !r.basins.is_empty());
        if has_active_runtime && !mixed_spaces {
            let mut active_slots_by_bank: BTreeMap<&Path, BTreeMap<&str, usize>> = BTreeMap::new();
            for (bp, rt) in bank_runtimes {
                let mut slots = BTreeMap::new();
                let mut active_i = 0usize;
                for b in &rt.basins {
                    if b.status == anamnesis_v2::BasinStatus::Active {
                        slots.insert(b.basin_id.as_str(), active_i);
                        active_i += 1;
                    }
                }
                active_slots_by_bank.insert(bp.as_path(), slots);
            }
            let mut wn_sketch_cands = Vec::new();
            let mut wn_jl_cands = Vec::new();
            let mut id_by_pkey: BTreeMap<String, PackPointerId> = BTreeMap::new();
            for h in &hits {
                let Some(pack) = catalog.pack(&h.id.pack_id) else {
                    continue;
                };
                let Some(rec) = pack.index().get(&h.id.pointer_id) else {
                    continue;
                };
                let bank_id = pack
                    .card()
                    .description
                    .as_deref()
                    .and_then(|d| d.strip_prefix("bank:"))
                    .unwrap_or(h.id.pack_id.as_str())
                    .to_owned();
                let (rel_path, byte_start, byte_end) = match &rec.source {
                    SourceRef::LocalFile {
                        rel_path,
                        byte_start,
                        byte_end,
                        ..
                    } => (rel_path.as_str(), *byte_start, *byte_end),
                    _ => continue,
                };
                let pkey = format!("{bank_id}|{rel_path}|{byte_start}|{byte_end}");
                let doc_f32: Vec<f32> = rec.jepa_512.iter().map(|&b| f16_to_f32(b)).collect();
                let doc_wpk = anamnesis_v2::to_wpk256_unit(&doc_f32);
                let sub_anchors = pack_window_vecs
                    .get(&h.id.pack_id)
                    .and_then(|m| m.get(&h.id.pointer_id))
                    .filter(|ws| !ws.is_empty())
                    .map(|ws| ws.iter().map(|w| w.wpk256).collect::<Vec<_>>())
                    .unwrap_or_else(|| vec![doc_wpk]);
                let meta_rt = bank_meta
                    .get(&h.id.pack_id)
                    .and_then(|m| {
                        bank_runtimes
                            .get(&m.bank_file)
                            .map(|rt| (m.bank_file.as_path(), rt))
                    });
                let (basin_id, basin_centroid, delta_w, mu_cos, sigma_cos, hub_bias) =
                    if let Some((bp, rt)) = meta_rt {
                        let active_slot = active_slots_by_bank.get(bp);
                        if let Some(edge) = rt.pointer_edges.get(&pkey).and_then(|es| es.first()) {
                            let b_opt = rt
                                .basin_by_id
                                .get(&edge.basin_id)
                                .and_then(|&idx| rt.basins.get(idx));
                            let cent = b_opt.map(|b| anamnesis_v2::bank_v2::decode_wpk256_f16(&b.centroid_f16));
                            let dw = Some(anamnesis_v2::bank_v2::decode_wpk256_f16(&edge.delta_w_f16));
                            let mu = b_opt.map_or(0.0, |b| b.mu_cos);
                            let sig = b_opt.map_or(0.04, |b| b.sigma_cos);
                            let hb = active_slot
                                .and_then(|s| s.get(edge.basin_id.as_str()))
                                .and_then(|&si| rt.hub_bias.get(si))
                                .map_or(0.0, |&x| f64::from(x));
                            (Some(edge.basin_id.clone()), cent, dw, mu, sig, hb)
                        } else if let Some(b) = rt.basins.iter().find(|b| b.bank_id == bank_id) {
                            let cent = anamnesis_v2::bank_v2::decode_wpk256_f16(&b.centroid_f16);
                            let hb = active_slot
                                .and_then(|s| s.get(b.basin_id.as_str()))
                                .and_then(|&si| rt.hub_bias.get(si))
                                .map_or(0.0, |&x| f64::from(x));
                            (
                                Some(b.basin_id.clone()),
                                Some(cent),
                                None,
                                b.mu_cos,
                                b.sigma_cos,
                                hb,
                            )
                        } else {
                            (None, None, None, 0.0, 0.04, 0.0)
                        }
                    } else {
                        (None, None, None, 0.0, 0.04, 0.0)
                    };
                id_by_pkey.insert(pkey.clone(), h.id.clone());
                let cand = anamnesis_v2::WideNetCandidate {
                    pointer_key: pkey,
                    bank_id,
                    basin_id,
                    wpk256: doc_wpk,
                    sub_anchors,
                    delta_w,
                    basin_centroid,
                    basin_mu_cos: mu_cos,
                    basin_sigma_cos: sigma_cos,
                    hub_bias,
                };
                match rec.jepa_source_tag {
                    JepaSourceTag::TextSketch512 => wn_sketch_cands.push(cand),
                    JepaSourceTag::WsigProjected512 => wn_jl_cands.push(cand),
                    JepaSourceTag::GoodViewJepa512 => {}
                }
            }
            if !wn_sketch_cands.is_empty() {
                winning_is_text_sketch = true;
                let scored = anamnesis_v2::score_wide_net_additive(
                    &q_sketch_wpk256,
                    &wn_sketch_cands,
                    f64::NEG_INFINITY,
                    wn_sketch_cands.len(),
                );
                for wh in scored {
                    if let Some(id) = id_by_pkey.get(&wh.pointer_key) {
                        wide_hits_by_id.insert(id.clone(), wh);
                    }
                }
            }
            if !wn_jl_cands.is_empty() {
                let scored = anamnesis_v2::score_wide_net_additive(
                    &q_jl_wpk256,
                    &wn_jl_cands,
                    f64::NEG_INFINITY,
                    wn_jl_cands.len(),
                );
                for wh in scored {
                    if let Some(id) = id_by_pkey.get(&wh.pointer_key) {
                        wide_hits_by_id.insert(id.clone(), wh);
                    }
                }
            }
            if !wide_hits_by_id.is_empty() {
                for h in &mut hits {
                    if let Some(wh) = wide_hits_by_id.get(&h.id) {
                        h.z_score = wh.z_score;
                    }
                }
            }
        } else if mixed_spaces {
            for h in &mut hits {
                // Report comparable lexical BM25 score on mixed-space shelves (H4).
                h.z_score = h.bm25_score;
            }
        }
        // SatGate measures query evidence separately from model-driven ranking.
        let (_, signal) = match catalog.search_packs_with_void(q, Some(&v), None, None, 1) {
            Ok(v) => v,
            Err(Error::PointerStale {
                pointer_id,
                old_sha256,
                observed_sha256,
            }) => {
                let stale_pack_id = catalog.mounted_packs().find_map(|p| {
                    p.index()
                        .records()
                        .iter()
                        .find(|r| r.pointer_id.to_hex() == pointer_id)
                        .map(|r| PackPointerId {
                            pack_id: p.id().to_owned(),
                            pointer_id: r.pointer_id,
                        })
                });
                if let Some(id) = stale_pack_id {
                    return Err(Box::new(StaleHitError {
                        id,
                        source: Error::PointerStale {
                            pointer_id,
                            old_sha256,
                            observed_sha256,
                        },
                    }));
                }
                return Err(Error::PointerStale {
                    pointer_id,
                    old_sha256,
                    observed_sha256,
                }
                .into());
            }
            Err(e) => return Err(e.into()),
        };
        // Verify local identifiers within the bounded shortlist.
        let mut candidates = Vec::with_capacity(hits.len());
        let mut first_broken_err: Option<Error> = None;
        for hit in hits {
            let hint = winning_spans.get(&hit.id).copied();
            let is_session = bank_meta
                .get(&hit.id.pack_id)
                .is_some_and(|m| m.kind == BankKind::Session);
            let vp_res = if is_session {
                catalog
                    .pack(&hit.id.pack_id)
                    .ok_or_else(|| Error::NotFound(hit.id.pack_id.clone()))
                    .and_then(|p| p.index().materialize_fixed_span(p.policy(), hit.id.pointer_id))
            } else {
                catalog.materialize_viewport(&hit.id, q, hint, ViewportConfig::default())
            };
            let viewport = match vp_res {
                Ok(vp) => vp,
                Err(source @ Error::PointerStale { .. }) => {
                    return Err(Box::new(StaleHitError {
                        id: hit.id,
                        source,
                    }));
                }
                Err(source) if is_unreadable_sibling_err(&source) => {
                    if first_broken_err.is_none() {
                        first_broken_err = Some(source);
                    }
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let cov = catalog.corpus_identifier_coverage(q, &viewport.center_text);
            let evidence = signal.with_identifier_coverage(cov);
            candidates.push((hit, cov, evidence));
        }
        if candidates.is_empty() {
            if let Some(err) = first_broken_err {
                return Err(err.into());
            }
        }
        let wide_net_active = !wide_hits_by_id.is_empty() && !mixed_spaces;
        if mixed_spaces {
            candidates.sort_by(|(ha, ca, ea), (hb, cb, eb)| {
                cb.total_cmp(ca)
                    .then_with(|| hb.bm25_score.total_cmp(&ha.bm25_score))
                    .then_with(|| ea.void_score.total_cmp(&eb.void_score))
                    .then_with(|| hb.dense_score.total_cmp(&ha.dense_score))
                    .then_with(|| ha.id.cmp(&hb.id))
            });
        } else {
            sort_candidates_by_mode(&mut candidates, wide_net_active);
        }
        let (best_cov, mut best_sig) = candidates
            .first()
            .map_or((0.0, signal), |(_, cov, sig)| (*cov, *sig));
        if best_cov >= 0.999 && best_sig.bm25_peak > 0.0 && best_sig.channels_disagree {
            // Verified identifier match on the winning viewport removes channel-disagreement penalty.
            if let Ok(recomputed) = EpistemicVoidSignal::from_scores(
                best_sig.bm25_peak,
                best_sig.dense_peak,
                best_sig.z_bm25,
                best_sig.z_dense,
                false,
            ) {
                best_sig = recomputed;
            }
        }
        let admitted = should_admit_candidate(best_cov, &best_sig, dense_z, dense_margin);
        if !admitted {
            // If a shortlisted sibling failed verification and no surviving candidate matched
            // the query, fail closed with the broken sibling's error rather than silently skipping.
            if let Some(err) = first_broken_err {
                return Err(err.into());
            }
            if best_sig.void_score < ADMIT_VOID_THRESHOLD {
                best_sig.void_score = 0.0_f32.max(ADMIT_VOID_THRESHOLD + 0.5);
                best_sig.presence_score = -best_sig.void_score;
            }
        }
        candidates.truncate(DISPLAY_TOP_K);
        let telemetry = candidates.first().map(|(hit, cov, sig)| {
            let wh = wide_hits_by_id.get(&hit.id);
            let bank = wh
                .map(|w| w.bank_id.clone())
                .unwrap_or_else(|| hit.id.pack_id.clone());
            let q_telem = if winning_is_text_sketch
                && catalog
                    .pack(&hit.id.pack_id)
                    .and_then(|p| p.index().get(&hit.id.pointer_id))
                    .is_some_and(|r| r.jepa_source_tag == JepaSourceTag::TextSketch512)
            {
                q_sketch_wpk256
            } else {
                q_wpk256_native
            };
            LiveReadTelemetry {
                bank,
                basin_id: wh.and_then(|w| w.basin_id.clone()),
                wpk_norm: raw_wpk_norm,
                csls_score: wh
                    .map(|w| w.csls_score as f32)
                    .unwrap_or(hit.dense_score),
                z_score: wh
                    .map(|w| w.z_score as f32)
                    .unwrap_or(hit.z_score as f32),
                ema_cos: wh.map(|w| w.raw_cos as f32).unwrap_or(hit.dense_score),
                identifier_coverage: Some(*cov),
                void_score: Some(sig.void_score),
                query_wpk256: q_telem,
            }
        });
        Ok((
            candidates.into_iter().map(|(hit, _, _)| hit).collect(),
            best_sig,
            telemetry,
            winning_spans,
        ))
    }
    pub fn refresh_stale_pointer(
        &mut self,
        kv: &mut FoveaKv,
        id: &PackPointerId,
    ) -> Result<Option<RefreshedPointer>> {
        let old_page_id = format!("{}_{}", id.pack_id, id.pointer_id.to_hex());
        // Persistent .bank routing atlas leaves remain SHA-256 pinned until explicit `bank sync`;
        // fail closed on on-disk tamper instead of silently refreshing them in RAM.
        if self.bank_meta.contains_key(&id.pack_id) {
            let _ = kv.pool_evict(&old_page_id);
            self.mounted_pages.remove(&old_page_id);
            return Ok(None);
        }
        let pack = self
            .catalog
            .pack(&id.pack_id)
            .ok_or_else(|| Error::NotFound(id.pack_id.clone()))?;
        let old_rec = pack
            .index()
            .get(&id.pointer_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(id.pointer_id.to_hex()))?;
        let SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            whole_file,
            ..
        } = &old_rec.source
        else {
            let _ = kv.pool_evict(&old_page_id);
            self.mounted_pages.remove(&old_page_id);
            return Ok(None);
        };
        let pack_root = self
            .pack_roots
            .get(&id.pack_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("pack root {}", id.pack_id)))?;
        let tags = pack.card().tags.clone();
        let description = pack.card().description.clone();
        let mode = if pack.has_lexical() {
            RetrievalMode::Bm25Hybrid
        } else {
            RetrievalMode::DenseOnly
        };
        // Strictly re-verify O_NOFOLLOW, regular-file, allowed-root containment, and size cap.
        let read_res = if *whole_file {
            pack.policy()
                .read_all_under_root_bounded(root_id, rel_path, FILE_CAP)
        } else {
            pack.policy()
                .read_slice_under_root(root_id, rel_path, *byte_start, *byte_end)
        };
        let (bytes, hint) = match read_res {
            Ok(v) => v,
            Err(err) => {
                // Fail closed on deleted, symlink-escaped, non-regular, or out-of-scope files.
                let _ = kv.pool_evict(&old_page_id);
                self.mounted_pages.remove(&old_page_id);
                return Err(err.into());
            }
        };
        let text = match std::str::from_utf8(&bytes) {
            Ok(s)
                if !s.trim().is_empty()
                    && !s.chars().any(|c| c.is_control() && !c.is_whitespace()) =>
            {
                s
            }
            _ => {
                let _ = kv.pool_evict(&old_page_id);
                self.mounted_pages.remove(&old_page_id);
                return Err("refreshed file is empty, binary, or invalid UTF-8".into());
            }
        };
        let new_hash = sha256_bytes(&bytes);
        let new_source = SourceRef::LocalFile {
            root_id: root_id.clone(),
            rel_path: rel_path.clone(),
            byte_start: if *whole_file { 0 } else { *byte_start },
            byte_end: if *whole_file {
                bytes.len() as u64
            } else {
                *byte_end
            },
            expected_sha256: new_hash,
            whole_file: *whole_file,
        };
        let new_pid = PointerId::derive(&new_source, old_rec.birth_role);
        let Some((anchors, windows)) = file_anchors(kv, text)? else {
            return Err("refreshed file produced zero tokens".into());
        };
        let wpk = windows[0].wpk256;
        let new_rec = PointerRecord {
            pointer_id: new_pid,
            source: new_source,
            birth_role: old_rec.birth_role,
            source_sha256: new_hash,
            stat_hint: Some(hint),
            created_at_ns: old_rec.created_at_ns,
            created_step: old_rec.created_step,
            last_access_step: old_rec.last_access_step,
            access_count: old_rec.access_count,
            peak_gaze_mass: old_rec.peak_gaze_mass,
            jepa_source_tag: JepaSourceTag::WsigProjected512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: unit_f32_to_f16(&anchors[0]),
            key_a2: extract_key_a2(text),
            state: PointerState::ColdDormant,
        };
        let mut next_index = PointerIndex::new();
        let mut anchor_map = self
            .pack_anchor_rows
            .get(&id.pack_id)
            .cloned()
            .unwrap_or_default();
        anchor_map.remove(&id.pointer_id);
        anchor_map.insert(new_pid, anchors);
        let mut wpk_map = self
            .pack_wpk256
            .get(&id.pack_id)
            .cloned()
            .unwrap_or_default();
        wpk_map.remove(&id.pointer_id);
        wpk_map.insert(new_pid, wpk);
        let mut win_map = self
            .pack_window_vecs
            .get(&id.pack_id)
            .cloned()
            .unwrap_or_default();
        win_map.remove(&id.pointer_id);
        win_map.insert(new_pid, windows);
        let mut inserted_new = false;
        for rec in pack.index().records() {
            if rec.pointer_id == id.pointer_id || rec.pointer_id == new_pid {
                if !inserted_new {
                    next_index.insert(new_rec.clone())?;
                    inserted_new = true;
                }
            } else {
                next_index.insert(rec.clone())?;
            }
        }
        if !inserted_new {
            next_index.insert(new_rec)?;
        }
        if let Some(bank) = build_live_anchor_bank(&next_index, &anchor_map)? {
            next_index.set_live_anchors(Some(bank));
        }
        let sidecar = if matches!(mode, RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid) {
            Some(Bm25Sidecar::rebuild_replacing_pointer(
                pack.index(),
                &next_index,
                id.pointer_id,
                new_pid,
                text,
            )?)
        } else {
            None
        };
        let _ = kv.pool_evict(&old_page_id);
        self.mounted_pages.remove(&old_page_id);
        self.catalog.unmount_pack(&id.pack_id);
        self.catalog.mount_preloaded_pack(
            id.pack_id.clone(),
            root_id.clone(),
            &pack_root,
            next_index,
            sidecar,
            tags,
            description,
            mode,
        )?;
        self.pack_anchor_rows.insert(id.pack_id.clone(), anchor_map);
        self.pack_wpk256.insert(id.pack_id.clone(), wpk_map);
        self.pack_window_vecs.insert(id.pack_id.clone(), win_map);
        let new_id = PackPointerId {
            pack_id: id.pack_id.clone(),
            pointer_id: new_pid,
        };
        if self.pin.as_ref() == Some(id) {
            self.pin = Some(new_id.clone());
        }
        Ok(Some(RefreshedPointer(
            new_id,
            rel_path.clone(),
            old_rec.source_sha256,
            new_hash,
        )))
    }

    fn max_refresh_budget(&self) -> usize {
        self.catalog
            .mounted_packs()
            .map(|p| p.index().len())
            .sum::<usize>()
            .clamp(32, MAX_REFRESH_PER_CALL)
    }

    pub fn rank_with_refresh(
        &mut self,
        kv: &mut FoveaKv,
        q: &str,
    ) -> Result<(Vec<PackHit>, EpistemicVoidSignal, Vec<String>)> {
        let mut refreshed = Vec::new();
        let mut seen_stale = BTreeSet::new();
        let budget = self.max_refresh_budget();
        for _ in 0..budget {
            match Self::rank_in_with_mode(
                &self.catalog,
                &self.pack_wpk256,
                &self.pack_window_vecs,
                &self.bank_meta,
                &self.bank_runtimes,
                kv,
                q,
                self.hybrid_lexical,
                self.rosetta_passport.as_deref(),
                self.jepa_v5.as_deref(),
            ) {
                Ok((hits, sig, telem, spans)) => {
                    self.last_read_telemetry = telem;
                    self.last_winning_spans = spans;
                    return Ok((hits, sig, refreshed));
                }
                Err(err) => {
                    if let Some(stale) = err.downcast_ref::<StaleHitError>() {
                        if !seen_stale.insert(stale.id.clone()) {
                            return Err(err);
                        }
                        if let Some(RefreshedPointer(_new_id, rel, _old_sha, _new_sha)) =
                            self.refresh_stale_pointer(kv, &stale.id)?
                        {
                            refreshed.push(format!("{}:{rel}", stale.id.pack_id));
                            continue;
                        }
                    }
                    return Err(err);
                }
            }
        }
        let (hits, sig, telem, spans) = Self::rank_in_with_mode(
            &self.catalog,
            &self.pack_wpk256,
            &self.pack_window_vecs,
            &self.bank_meta,
            &self.bank_runtimes,
            kv,
            q,
            self.hybrid_lexical,
            self.rosetta_passport.as_deref(),
            self.jepa_v5.as_deref(),
        )?;
        self.last_read_telemetry = telem;
        self.last_winning_spans = spans;
        Ok((hits, sig, refreshed))
    }
    pub fn read_verified_tab_bytes(&self, id: &PackPointerId) -> Result<Vec<u8>> {
        match read_verified_tab_bytes_in(&self.catalog, id) {
            Ok(b) => Ok(b),
            Err(e) if is_source_missing_err(e.as_ref()) => {
                if let Some((_new_rel, bytes)) =
                    try_relocate_bank_file(&self.catalog, &self.bank_meta, id)
                {
                    Ok(bytes)
                } else {
                    Err(e)
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Materializes a Band-1 viewport, falling back to a strictly read-only, `O_NOFOLLOW`-confined
    /// in-scope `(size, sha256)` relocation check if a bank FS leaf file returns `ENOENT`.
    pub fn materialize_viewport_bank(
        &self,
        catalog: &PackCatalog,
        id: &PackPointerId,
        q: &str,
        hint: Option<u64>,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        // H3: Session turn records ALWAYS materialize strictly their fixed [byte_start, byte_end] span.
        if self.is_session_pack(&id.pack_id) {
            let pack = catalog
                .pack(&id.pack_id)
                .ok_or_else(|| Error::NotFound(id.pack_id.clone()))?;
            return pack
                .index()
                .materialize_fixed_span(pack.policy(), id.pointer_id)
                .map_err(Into::into);
        }
        match catalog.materialize_viewport(id, q, hint, cfg) {
            Ok(vp) => Ok(vp),
            Err(Error::SourceMissing { .. }) => {
                let Some((new_rel, bytes)) =
                    try_relocate_bank_file(catalog, &self.bank_meta, id)
                else {
                    return catalog
                        .materialize_viewport(id, q, hint, cfg)
                        .map_err(Into::into);
                };
                let rec = catalog
                    .pack(&id.pack_id)
                    .and_then(|p| p.index().get(&id.pointer_id))
                    .ok_or("missing pointer")?;
                build_relocated_viewport(rec, new_rel, &bytes, cfg)
            }
            Err(e) => Err(e.into()),
        }
    }
    pub fn session_id_and_date(&self, id: &PackPointerId) -> Option<(String, Option<String>, String)> {
        let rec = self
            .catalog
            .pack(&id.pack_id)
            .and_then(|p| p.index().get(&id.pointer_id))?;
        let rel = match &rec.source {
            SourceRef::LocalFile { rel_path, .. } => rel_path.clone(),
            _ => id.pointer_id.to_hex(),
        };
        Some((session_id_for_record(id, rec), record_date(rec), rel))
    }
    pub fn pin(&mut self, kv: &mut FoveaKv, q: &str) -> Result<()> {
        if q.trim().is_empty() {
            return Err("usage: /mount <file-or-query>".into());
        }
        let qualified = q
            .split_once(':')
            .filter(|(id, _)| self.catalog.pack(id).is_some());
        let name = qualified.map_or(q, |(_, name)| name);
        for p in self.catalog.mounted_packs() {
            if qualified.is_some_and(|(id, _)| p.id() != id) {
                continue;
            }
            for r in p.index().records() {
                if matches!(&r.source,SourceRef::LocalFile{rel_path,..} if rel_path==name) {
                    self.pin = Some(PackPointerId {
                        pack_id: p.id().into(),
                        pointer_id: r.pointer_id,
                    });
                    return Ok(());
                }
            }
        }
        if qualified.is_some() {
            return Err("unknown page in specified pack".into());
        }
        self.pin = Some(
            self.rank_with_refresh(kv, q)?
                .0
                .into_iter()
                .next()
                .ok_or("no matching page")?
                .id,
        );
        Ok(())
    }
    pub fn mount(&mut self, kv: &mut FoveaKv, q: &str, delta: i32, nope: bool) -> Result<Mounts> {
        let (hits, signal, refreshed) = self.rank_with_refresh(kv, q)?;
        let mut ids = Vec::new();
        if let Some(pin) = &self.pin {
            ids.push(pin.clone());
        }
        if !signal.is_void(ADMIT_VOID_THRESHOLD) {
            for hit in hits {
                if !ids.contains(&hit.id) {
                    ids.push(hit.id);
                }
            }
        }
        let start = Instant::now();
        let mut metrics = Mounts {
            void: signal.void_score,
            refreshed,
            skipped: ids.is_empty(),
            ..Default::default()
        };
        let mut planned = Vec::new();
        let mut wanted_ids = BTreeSet::new();
        for (i, id) in ids.iter().take(2).enumerate() {
            let hint = self.last_winning_spans.get(id).copied();
            let vp = self.materialize_viewport_bank(
                &self.catalog,
                id,
                q,
                hint,
                ViewportConfig::default(),
            )?;
            let record = self
                .catalog
                .pack(&id.pack_id)
                .and_then(|p| p.index().get(&id.pointer_id))
                .ok_or("missing pointer")?;
            let page = format!("{}_{}", id.pack_id, id.pointer_id.to_hex());
            let formatted = format_record_page(record, self.is_session_pack(&id.pack_id), &vp.center_text)?;
            wanted_ids.insert(page.clone());
            planned.push((i, id.clone(), vp.state.rel_path, page, formatted));
        }
        // Evict only pages no longer selected so warm Band-1 KV pages stay resident across turns.
        let to_evict: Vec<String> = self
            .mounted_pages
            .keys()
            .filter(|pid| !wanted_ids.contains(*pid))
            .cloned()
            .collect();
        for old_pid in to_evict {
            let _ = kv.pool_evict(&old_pid);
            self.mounted_pages.remove(&old_pid);
        }
        let caps = kv.backend_caps();
        for (i, id, rel_path, page, formatted) in planned {
            let digest = sha256_bytes(formatted.as_bytes());
            let n_tokens = if let Some(&(_, cached_tokens)) = self
                .mounted_pages
                .get(&page)
                .filter(|(cached_hash, _)| *cached_hash == digest)
            {
                if kv.pool_get_page_meta(&page).is_ok() {
                    metrics.reused += 1;
                    cached_tokens
                } else {
                    let meta = kv.pool_encode_page(&page, &formatted)?;
                    self.mounted_pages.insert(page.clone(), (digest, meta.n_tokens));
                    meta.n_tokens
                }
            } else {
                let _ = kv.pool_evict(&page);
                let meta = kv.pool_encode_page(&page, &formatted)?;
                self.mounted_pages.insert(page.clone(), (digest, meta.n_tokens));
                meta.n_tokens
            };
            let focus = if i == 0 {
                kv.pool_set_state(&page, PageMode::Sharp, 0)?;
                "SHARP".into()
            } else {
                apply_secondary_focus(kv, &page, delta, nope, caps)?
            };
            metrics.ids.push(page);
            metrics.saved += n_tokens;
            metrics
                .pages
                .push(format!("{}:{rel_path}@{focus}", id.pack_id));
        }
        metrics.us = start.elapsed().as_micros();
        Ok(metrics)
    }

    fn build_filtered_catalog(&self, permitted: &BTreeSet<PackPointerId>) -> Result<PackCatalog> {
        let mut filtered = PackCatalog::default();
        for pack in self.catalog.mounted_packs() {
            let Some(root) = self.pack_roots.get(pack.id()) else {
                continue;
            };
            let mut idx = PointerIndex::new();
            let mut sub_anchors = BTreeMap::new();
            let full_anchors = self.pack_anchor_rows.get(pack.id());
            let mut kept = 0usize;
            for r in pack.index().records() {
                let id = PackPointerId {
                    pack_id: pack.id().to_owned(),
                    pointer_id: r.pointer_id,
                };
                if permitted.contains(&id) {
                    if let Some(row) = full_anchors.and_then(|m| m.get(&r.pointer_id)) {
                        sub_anchors.insert(r.pointer_id, row.clone());
                    }
                    idx.insert(r.clone())?;
                    kept += 1;
                }
            }
            if kept > 0 {
                if let Some(bank) = build_live_anchor_bank(&idx, &sub_anchors)? {
                    idx.set_live_anchors(Some(bank));
                }
                let mode = if pack.has_lexical() {
                    RetrievalMode::Bm25Hybrid
                } else {
                    RetrievalMode::DenseOnly
                };
                // Filter the BM25 sidecar purely in memory so filtered Loom gates never
                // abort on stale sibling/permitted files before the refresh retry loops run.
                let sidecar = if pack.has_lexical() {
                    Some(Bm25Sidecar::rebuild_subset(pack.index(), &idx)?)
                } else {
                    None
                };
                filtered.mount_preloaded_pack(
                    pack.id().to_owned(),
                    ROOT_WORKSPACE.into(),
                    root,
                    idx,
                    sidecar,
                    pack.card().tags.clone(),
                    pack.card().description.clone(),
                    mode,
                )?;
            }
        }
        Ok(filtered)
    }

    pub fn mount_gated(
        &mut self,
        kv: &mut FoveaKv,
        q: &str,
        delta: i32,
        nope: bool,
        gate: &MemoryGate,
    ) -> Result<GatedMounts> {
        let entries = self.entries();
        let pack_names = self.pack_names();
        let mut available_pages = Vec::new();
        let mut permitted_ids = BTreeSet::new();
        let mut blocked_count = 0usize;
        for e in &entries {
            if gate.permits_in(e, &pack_names) {
                if let Some(pack) = self.catalog.pack(&e.pack_id) {
                    if let Some(rec) = pack
                        .index()
                        .records()
                        .iter()
                        .find(|r| r.pointer_id.to_hex() == e.pointer_hex)
                    {
                        permitted_ids.insert(PackPointerId {
                            pack_id: e.pack_id.clone(),
                            pointer_id: rec.pointer_id,
                        });
                    }
                }
                available_pages.push(e.canonical_label.clone());
            } else {
                blocked_count += 1;
            }
        }
        // Strictly validate every requested manual mount before any mutation.
        self.validate_gate(kv.backend_caps(), gate)?;
        let mut validated_mounts: Vec<(MountSpec, PageEntry, PackPointerId)> = Vec::new();
        let mut suppressed_ids: BTreeSet<PackPointerId> = BTreeSet::new();
        let mut valid_mounts = Vec::new();
        for spec in &gate.mounts {
            let (entry, id) = self.resolve_mount_entry(&spec.page)?;
            if spec.focus == FocusMode::Off {
                suppressed_ids.insert(id.clone());
            }
            valid_mounts.push(spec.label());
            validated_mounts.push((spec.clone(), entry, id));
        }

        let unmatched_deny = Self::find_unmatched_deny(gate, &entries, &pack_names);
        if !unmatched_deny.is_empty() {
            eprintln!(
                "[gate] warning: unmatched deny pattern(s): {}",
                unmatched_deny.join(", ")
            );
        }
        let report = GateReport {
            recall: gate.recall,
            available_count: available_pages.len(),
            available_pages,
            blocked_count,
            valid_mounts,
            blocked_mounts: Vec::new(),
            unmatched_deny,
        };

        let start = Instant::now();
        if gate.recall == RecallMode::Off {
            self.evict_unwanted_pages(kv, &BTreeSet::new());
            return Ok(GatedMounts {
                mount: Mounts {
                    skipped: true,
                    us: start.elapsed().as_micros(),
                    ..Default::default()
                },
                report,
            });
        }

        let mut plan: Vec<(PackPointerId, FocusMode, Option<f32>)> = Vec::new();
        let mut planned_ids = BTreeSet::new();
        for (spec, _, id) in &validated_mounts {
            if spec.focus != FocusMode::Off && planned_ids.insert(id.clone()) {
                plan.push((id.clone(), spec.focus, spec.beta));
            }
        }

        let caps = kv.backend_caps();
        let has_dimmer = caps & FOVEA_KV_CAP_NOPE_DIMMER != 0;
        let has_rope_bokeh = caps & FOVEA_KV_CAP_ROPE_BOKEH != 0;
        let mut void_score = 0.0f32;
        let mut refreshed = Vec::new();
        if gate.recall == RecallMode::Auto && !permitted_ids.is_empty() {
            let (hits, signal) = if blocked_count == 0 {
                let (h, s, r) = self.rank_with_refresh(kv, q)?;
                refreshed.extend(r);
                (h, s)
            } else {
                let mut seen_stale = BTreeSet::new();
                let mut result = None;
                let budget = self.max_refresh_budget();
                for _ in 0..budget {
                    let filtered = self.build_filtered_catalog(&permitted_ids)?;
                    match Self::rank_in_with_mode(
                        &filtered,
                        &self.pack_wpk256,
                        &self.pack_window_vecs,
                        &self.bank_meta,
                        &self.bank_runtimes,
                        kv,
                        q,
                        self.hybrid_lexical,
                        self.rosetta_passport.as_deref(),
                        self.jepa_v5.as_deref(),
                    ) {
                        Ok((h, s, telem, spans)) => {
                            self.last_read_telemetry = telem;
                            self.last_winning_spans = spans;
                            result = Some((h, s));
                            break;
                        }
                        Err(err) => {
                            if let Some(stale) = err.downcast_ref::<StaleHitError>() {
                                let stale_id = stale.id.clone();
                                if !seen_stale.insert(stale_id.clone()) {
                                    return Err(err);
                                }
                                if let Some(RefreshedPointer(new_id, rel, _, _)) =
                                    self.refresh_stale_pointer(kv, &stale_id)?
                                {
                                    permitted_ids.remove(&stale_id);
                                    permitted_ids.insert(new_id.clone());
                                    if suppressed_ids.remove(&stale_id) {
                                        suppressed_ids.insert(new_id.clone());
                                    }
                                    if planned_ids.remove(&stale_id) {
                                        planned_ids.insert(new_id.clone());
                                    }
                                    for (pid, _, _) in &mut plan {
                                        if *pid == stale_id {
                                            *pid = new_id.clone();
                                        }
                                    }
                                    refreshed.push(format!("{}:{rel}", stale_id.pack_id));
                                    continue;
                                }
                            }
                            return Err(err);
                        }
                    }
                }
                match result {
                    Some(v) => v,
                    None => {
                        let filtered = self.build_filtered_catalog(&permitted_ids)?;
                        let (h, s, telem, spans) = Self::rank_in_with_mode(
                            &filtered,
                            &self.pack_wpk256,
                            &self.pack_window_vecs,
                            &self.bank_meta,
                            &self.bank_runtimes,
                            kv,
                            q,
                            self.hybrid_lexical,
                            self.rosetta_passport.as_deref(),
                            self.jepa_v5.as_deref(),
                        )?;
                        self.last_read_telemetry = telem;
                        self.last_winning_spans = spans;
                        (h, s)
                    }
                }
            };
            void_score = signal.void_score;
            if !signal.is_void(ADMIT_VOID_THRESHOLD) {
                let mut auto_added = 0usize;
                for hit in hits {
                    if auto_added >= 2 || plan.len() >= MAX_MOUNTS {
                        break;
                    }
                    if suppressed_ids.contains(&hit.id) || !planned_ids.insert(hit.id.clone()) {
                        continue;
                    }
                    let (focus, beta) = if plan.is_empty() {
                        (FocusMode::Sharp, None)
                    } else if nope || (has_dimmer && !has_rope_bokeh) {
                        (FocusMode::Bokeh, Some(1.0))
                    } else if has_rope_bokeh {
                        (FocusMode::Bokeh, None)
                    } else {
                        (FocusMode::Sharp, None)
                    };
                    plan.push((hit.id, focus, beta));
                    auto_added += 1;
                }
            }
        }

        let mut planned_pages = Vec::with_capacity(plan.len());
        let mut wanted_ids = BTreeSet::new();
        for (mut id, focus, beta) in plan {
            let hint = self.last_winning_spans.get(&id).copied();
            let vp = match self.materialize_viewport_bank(
                &self.catalog,
                &id,
                q,
                hint,
                ViewportConfig::default(),
            ) {
                Ok(v) => v,
                Err(err)
                    if matches!(
                        err.downcast_ref::<Error>(),
                        Some(Error::PointerStale { .. })
                    ) =>
                {
                    let Some(RefreshedPointer(new_id, rel, _, _)) =
                        self.refresh_stale_pointer(kv, &id)?
                    else {
                        return Err(err);
                    };
                    refreshed.push(format!("{}:{rel}", new_id.pack_id));
                    id = new_id;
                    self.materialize_viewport_bank(
                        &self.catalog,
                        &id,
                        q,
                        None,
                        ViewportConfig::default(),
                    )?
                }
                Err(err) => return Err(err),
            };
            let record = self
                .catalog
                .pack(&id.pack_id)
                .and_then(|p| p.index().get(&id.pointer_id))
                .ok_or("missing pointer")?;
            // M8/B1: If relocation changed the file's path, re-evaluate the Loom gate against the
            // NEW relocated path BEFORE encoding or mounting into Band-1!
            if !self
                .permits_materialized_viewport(&id, &vp.state.rel_path, gate, &pack_names)
                .ok_or("missing pointer")?
            {
                continue;
            }
            let page = format!("{}_{}", id.pack_id, id.pointer_id.to_hex());
            let formatted = format_record_page(record, self.is_session_pack(&id.pack_id), &vp.center_text)?;
            wanted_ids.insert(page.clone());
            planned_pages.push((id, vp.state.rel_path, page, formatted, focus, beta));
        }

        self.evict_unwanted_pages(kv, &wanted_ids);
        let mut metrics = Mounts {
            void: void_score,
            refreshed,
            skipped: planned_pages.is_empty(),
            ..Default::default()
        };
        for (id, rel_path, page, formatted, focus, beta) in planned_pages {
            let digest = sha256_bytes(formatted.as_bytes());
            let _ = kv.pool_evict(&page);
            let meta = kv.pool_encode_page(&page, &formatted)?;
            self.mounted_pages
                .insert(page.clone(), (digest, meta.n_tokens));
            let label = if let Some(b) = beta {
                kv.pool_set_beta(&page, b)?;
                format!("NoPE-{b}")
            } else {
                match focus {
                    FocusMode::Sharp => {
                        kv.pool_set_state(&page, PageMode::Sharp, 0)?;
                        "SHARP".into()
                    }
                    FocusMode::Bokeh => apply_explicit_bokeh(kv, &page, delta, nope, caps)?,
                    FocusMode::Off => continue,
                }
            };
            metrics.ids.push(page);
            metrics.saved += meta.n_tokens;
            metrics.pages.push(format!("{}:{rel_path}@{label}", id.pack_id));
        }
        metrics.us = start.elapsed().as_micros();
        Ok(GatedMounts {
            mount: metrics,
            report,
        })
    }

    /// Re-evaluates the Loom gate against a materialized viewport's path when in-scope
    /// relocation changed `rel_path` relative to the indexed `SourceRef::LocalFile` path (M8/B1).
    /// Returns `None` if the pointer is missing from the catalog, `Some(true)` if permitted,
    /// and `Some(false)` if denied.
    fn permits_materialized_viewport(
        &self,
        id: &PackPointerId,
        rel_path: &str,
        gate: &MemoryGate,
        pack_names: &[String],
    ) -> Option<bool> {
        let record = self
            .catalog
            .pack(&id.pack_id)
            .and_then(|p| p.index().get(&id.pointer_id))?;
        let orig_rel = match &record.source {
            SourceRef::LocalFile { rel_path, .. } => rel_path.as_str(),
            _ => "",
        };
        if !orig_rel.is_empty() && rel_path != orig_rel {
            let pack_root = self
                .pack_roots
                .get(&id.pack_id)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let pack_slug = self
                .pack_roots
                .get(&id.pack_id)
                .and_then(|r| r.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let orig_bank_id = self
                .catalog
                .pack(&id.pack_id)
                .and_then(|p| p.card().description.as_deref())
                .and_then(|d| d.strip_prefix("bank:"))
                .map(str::to_owned);
            let new_full = if pack_root.is_empty() {
                rel_path.to_owned()
            } else {
                Path::new(&pack_root)
                    .join(rel_path)
                    .to_string_lossy()
                    .into_owned()
            };
            let new_entry = PageEntry {
                pack_id: id.pack_id.clone(),
                pack_slug,
                orig_bank_id,
                pointer_hex: id.pointer_id.to_hex(),
                pool_id: format!("{}_{}", id.pack_id, id.pointer_id.to_hex()),
                rel_path: rel_path.to_owned(),
                full_path: new_full,
                canonical_label: format!("{}:{}", id.pack_id, rel_path),
            };
            return Some(gate.permits_in(&new_entry, pack_names));
        }
        Some(true)
    }

    pub fn evict_unwanted_pages(&mut self, kv: &mut FoveaKv, wanted: &BTreeSet<String>) {
        let to_evict: Vec<String> = self
            .mounted_pages
            .keys()
            .filter(|pid| !wanted.contains(*pid))
            .cloned()
            .collect();
        for old_pid in to_evict {
            let _ = kv.pool_evict(&old_pid);
            self.mounted_pages.remove(&old_pid);
        }
    }

    /// Plans up to `cfg.max_hops` deduplicated cross-session (`S1 -> S2 -> S3`) Band-1 viewports
    /// scored against the full (gate-filtered) corpus bank.
    ///
    /// Returns `Ok(None)` when explicit manual state owns the turn (pinned page in ungated mode,
    /// or non-`Auto` / explicit manual mounts in Loom gate mode).
    pub fn plan_direct_paging(
        &mut self,
        kv: &mut FoveaKv,
        q: &str,
        cfg: &DirectPagingConfig,
        gate: Option<&MemoryGate>,
    ) -> Result<Option<DirectPagingPlan>> {
        if gate.is_none() && self.pin.is_some() {
            return Ok(None);
        }
        let pack_names = self.pack_names();
        let (has_filter, report, mut permitted_ids) = if let Some(g) = gate {
            if g.recall != RecallMode::Auto || !g.mounts.is_empty() {
                return Ok(None);
            }
            let entries = self.entries();
            let mut available_pages = Vec::new();
            let mut permitted = BTreeSet::new();
            let mut blocked_count = 0usize;
            for e in &entries {
                if g.permits_in(e, &pack_names) {
                    if let Some(pack) = self.catalog.pack(&e.pack_id) {
                        if let Some(rec) = pack
                            .index()
                            .records()
                            .iter()
                            .find(|r| r.pointer_id.to_hex() == e.pointer_hex)
                        {
                            permitted.insert(PackPointerId {
                                pack_id: e.pack_id.clone(),
                                pointer_id: rec.pointer_id,
                            });
                        }
                    }
                    available_pages.push(e.canonical_label.clone());
                } else {
                    blocked_count += 1;
                }
            }
            self.validate_gate(kv.backend_caps(), g)?;
            let unmatched_deny = Self::find_unmatched_deny(g, &entries, &pack_names);
            if !unmatched_deny.is_empty() {
                eprintln!(
                    "[gate] warning: unmatched deny pattern(s): {}",
                    unmatched_deny.join(", ")
                );
            }
            let rep = GateReport {
                recall: g.recall,
                available_count: available_pages.len(),
                available_pages,
                blocked_count,
                valid_mounts: Vec::new(),
                blocked_mounts: Vec::new(),
                unmatched_deny,
            };
            (blocked_count > 0, Some(rep), permitted)
        } else {
            let mut all = BTreeSet::new();
            for p in self.catalog.mounted_packs() {
                for r in p.index().records() {
                    all.insert(PackPointerId {
                        pack_id: p.id().to_owned(),
                        pointer_id: r.pointer_id,
                    });
                }
            }
            (false, None, all)
        };
        let total = permitted_ids.len();
        if total == 0 || q.trim().is_empty() {
            return Ok(Some(DirectPagingPlan {
                hops: Vec::new(),
                void_score: 0.0,
                refreshed: Vec::new(),
                report,
            }));
        }
        // Single-document active banks have undefined population variance (z = 0.0);
        // delegate to standard positive lexical/void gating rather than collapsing to 0 mounts.
        if should_delegate_single_doc(total, 0, false) {
            return Ok(None);
        }
        let Some(v) = signature(kv, q)? else {
            return Ok(Some(DirectPagingPlan {
                hops: Vec::new(),
                void_score: 0.0,
                refreshed: Vec::new(),
                report,
            }));
        };
        let bank_limit = total.min(65536);
        let mut seen_stale = BTreeSet::new();
        let mut refreshed = Vec::new();
        let budget = self.max_refresh_budget();
        for _ in 0..budget {
            let filtered_owned = if has_filter {
                Some(self.build_filtered_catalog(&permitted_ids)?)
            } else {
                None
            };
            let active_catalog = filtered_owned.as_ref().unwrap_or(&self.catalog);
            // Check if active packs mix incomparable vector spaces (e.g. bank TextSketch512 +
            // ephemeral --temp WsigProjected512); never compare raw cosines across different spaces.
            let mut spaces = BTreeSet::new();
            for p in active_catalog.mounted_packs() {
                for r in p.index().records() {
                    if !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned) {
                        spaces.insert((r.jepa_source_tag as u8, r.projector_fp));
                    }
                }
            }
            let mixed_spaces = spaces.len() > 1;
            let dense_hits = if mixed_spaces {
                Vec::new()
            } else {
                active_catalog.search_packs_with_mode(
                    q,
                    None,
                    Some(&v),
                    None,
                    RetrievalMode::DenseOnly,
                    bank_limit,
                )?
            };
            let (hits, use_z_score_field) = if !dense_hits.is_empty() {
                (dense_hits, false)
            } else if mixed_spaces {
                let bm25_only_hits = active_catalog.search_packs_with_mode(
                    q,
                    None,
                    None,
                    None,
                    RetrievalMode::Bm25Only,
                    bank_limit,
                )?;
                if !bm25_only_hits.is_empty() {
                    (bm25_only_hits, true)
                } else {
                    let key_hits = active_catalog.search_packs_with_mode(
                        q,
                        None,
                        None,
                        None,
                        RetrievalMode::KeyA2Hybrid,
                        bank_limit,
                    )?;
                    (key_hits, true)
                }
            } else {
                let bm25_hits = active_catalog.search_packs_with_mode(
                    q,
                    None,
                    Some(&v),
                    None,
                    RetrievalMode::Bm25Hybrid,
                    bank_limit,
                )?;
                if !bm25_hits.is_empty() {
                    (bm25_hits, true)
                } else {
                    let key_hits = active_catalog.search_packs_with_mode(
                        q,
                        None,
                        Some(&v),
                        None,
                        RetrievalMode::KeyA2Hybrid,
                        bank_limit,
                    )?;
                    (key_hits, true)
                }
            };
            if should_delegate_single_doc(total, hits.len(), use_z_score_field) {
                return Ok(None);
            }
            let (_, signal) = match active_catalog.search_packs_with_void(q, Some(&v), None, None, 1) {
                Ok(res) => res,
                Err(Error::PointerStale {
                    pointer_id,
                    old_sha256,
                    observed_sha256,
                }) => {
                    let stale_id = active_catalog.mounted_packs().find_map(|p| {
                        p.index()
                            .records()
                            .iter()
                            .find(|r| r.pointer_id.to_hex() == pointer_id)
                            .map(|r| PackPointerId {
                                pack_id: p.id().to_owned(),
                                pointer_id: r.pointer_id,
                            })
                    });
                    if let Some(sid) = stale_id {
                        if seen_stale.insert(sid.clone()) {
                            if let Some(RefreshedPointer(new_id, rel, _, _)) =
                                self.refresh_stale_pointer(kv, &sid)?
                            {
                                refreshed.push(format!("{}:{rel}", sid.pack_id));
                                permitted_ids.remove(&sid);
                                permitted_ids.insert(new_id);
                                continue;
                            }
                        }
                    }
                    return Err(Error::PointerStale {
                        pointer_id,
                        old_sha256,
                        observed_sha256,
                    }
                    .into());
                }
                Err(e) => return Err(e.into()),
            };
            let score_of = |h: &PackHit| {
                if use_z_score_field {
                    h.z_score as f32
                } else {
                    h.dense_score
                }
            };
            let mut bank_scores: Vec<f32> = hits.iter().map(score_of).collect();
            pad_sparse_bank_scores(&mut bank_scores, bank_limit, use_z_score_field);
            let mut raw_candidates = Vec::with_capacity(hits.len());
            let mut hit_records = Vec::with_capacity(hits.len());
            for hit in &hits {
                let Some(rec) = active_catalog
                    .pack(&hit.id.pack_id)
                    .and_then(|p| p.index().get(&hit.id.pointer_id))
                else {
                    continue;
                };
                let session_id = session_id_for_record(&hit.id, rec);
                raw_candidates.push(DirectPagingCandidate {
                    session_id,
                    excerpt: String::new(),
                    score: score_of(hit),
                    z_score: None,
                    date: record_date(rec),
                    line_span: None,
                });
                hit_records.push((&hit.id, rec));
            }
            let selected = select_direct_candidates(&raw_candidates, Some(&bank_scores), cfg);
            let q_wpk256_native = anamnesis_v2::to_wpk256_unit(&v);
            let mut computed_spans: BTreeMap<PackPointerId, u64> = BTreeMap::new();
            for &(id, _) in &hit_records {
                if let Some(windows) = self
                    .pack_window_vecs
                    .get(&id.pack_id)
                    .and_then(|m| m.get(&id.pointer_id))
                    .filter(|ws| !ws.is_empty())
                {
                    if let Some(mid) = best_native_window_span(windows, &v, &q_wpk256_native) {
                        computed_spans.insert(id.clone(), mid);
                    }
                }
            }
            let mut hops = Vec::with_capacity(selected.len());
            let mut refreshed_any = false;
            for sel in selected {
                let (id, rec) = hit_records[sel.source_index];
                let hint = computed_spans.get(id).copied();
                let vp = match self.materialize_viewport_bank(
                    active_catalog,
                    id,
                    q,
                    hint,
                    ViewportConfig::default(),
                ) {
                    Ok(v) => v,
                    Err(err)
                        if matches!(
                            err.downcast_ref::<Error>(),
                            Some(Error::PointerStale { .. })
                        ) =>
                    {
                        let sid = id.clone();
                        if !seen_stale.insert(sid.clone()) {
                            return Err(err);
                        }
                        if let Some(RefreshedPointer(new_id, rel, _, _)) =
                            self.refresh_stale_pointer(kv, &sid)?
                        {
                            refreshed.push(format!("{}:{rel}", sid.pack_id));
                            permitted_ids.remove(&sid);
                            permitted_ids.insert(new_id);
                            refreshed_any = true;
                            break;
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                };
                // B1/M8: Re-evaluate the Loom gate against the relocated path BEFORE
                // returning/encoding this hop into Band-1 (fail closed if missing).
                if let Some(g) = gate {
                    if !self
                        .permits_materialized_viewport(id, &vp.state.rel_path, g, &pack_names)
                        .unwrap_or(false)
                    {
                        continue;
                    }
                }
                let (byte_start, byte_end, doc_len) =
                    if matches!(rec.source, SourceRef::LocalFile { .. }) {
                        (
                            vp.state.center_start as usize,
                            vp.state.center_end as usize,
                            vp.state.file_len as usize,
                        )
                    } else {
                        let slice_len =
                            vp.state.center_end.saturating_sub(vp.state.center_start) as usize;
                        (0, slice_len, slice_len)
                    };
                let line_span = read_local_line_span_with_meta(
                    active_catalog,
                    &self.bank_meta,
                    id,
                    byte_start,
                    byte_end,
                );
                let page_id = format!("{}_{}", id.pack_id, id.pointer_id.to_hex());
                let excerpt = if self.is_session_pack(&id.pack_id) {
                    format_session_jsonl_turn_strict(vp.center_text.as_bytes())?
                } else {
                    vp.center_text
                };
                hops.push(DirectPagingHopPlan {
                    id: id.clone(),
                    session_id: sel.session_id,
                    page_id,
                    rel_path: vp.state.rel_path,
                    excerpt,
                    score: sel.score,
                    z_score: sel.z_score,
                    date: sel.date,
                    byte_start,
                    byte_end,
                    doc_len,
                    line_span,
                });
            }
            if refreshed_any {
                continue;
            }
            self.last_winning_spans = computed_spans;
            return Ok(Some(DirectPagingPlan {
                hops,
                void_score: signal.void_score,
                refreshed,
                report,
            }));
        }
        Err("exceeded stale-pointer refresh limit during direct paging".into())
    }
}

fn sort_candidates_by_mode(
    candidates: &mut [(PackHit, f32, EpistemicVoidSignal)],
    wide_net_active: bool,
) {
    candidates.sort_by(|(ha, ca, ea), (hb, cb, eb)| {
        cb.total_cmp(ca)
            .then_with(|| {
                if wide_net_active {
                    hb.z_score.total_cmp(&ha.z_score)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| ea.void_score.total_cmp(&eb.void_score))
            .then_with(|| hb.dense_score.total_cmp(&ha.dense_score))
            .then_with(|| ha.id.cmp(&hb.id))
    });
}

fn should_delegate_single_doc(total: usize, hits_len: usize, use_z_score_field: bool) -> bool {
    total == 1 || (!use_z_score_field && hits_len == 1)
}

#[allow(clippy::too_many_arguments)]
fn add_record(
    kv: &mut FoveaKv,
    index: &mut PointerIndex,
    anchor_map: &mut BTreeMap<PointerId, Vec<[f32; JEPA_DIM]>>,
    wpk_map: &mut BTreeMap<PointerId, [f32; anamnesis_v2::BANK_V2_WPK_DIM]>,
    win_map: &mut BTreeMap<PointerId, Vec<NativeWindow>>,
    rel: &str,
    bytes: &[u8],
    hint: StatHint,
) -> Result<bool> {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Ok(false);
    };
    if text.trim().is_empty() || text.chars().any(|c| c.is_control() && !c.is_whitespace()) {
        return Ok(false);
    }
    let hash = sha256_bytes(bytes);
    let source = SourceRef::LocalFile {
        whole_file: true,
        root_id: ROOT_WORKSPACE.into(),
        rel_path: rel.into(),
        byte_start: 0,
        byte_end: bytes.len() as u64,
        expected_sha256: hash,
    };
    let birth_role = BirthRole::External;
    let pointer_id = PointerId::derive(&source, birth_role);
    let Some((anchors, windows)) = file_anchors(kv, text)? else {
        return Ok(false);
    };
    let primary_f16 = unit_f32_to_f16(&anchors[0]);
    let wpk = windows[0].wpk256;
    anchor_map.insert(pointer_id, anchors);
    wpk_map.insert(pointer_id, wpk);
    win_map.insert(pointer_id, windows);
    index.insert(PointerRecord {
        pointer_id,
        source,
        birth_role,
        source_sha256: hash,
        stat_hint: Some(hint),
        created_at_ns: 0,
        created_step: 0,
        last_access_step: 0,
        access_count: 0,
        peak_gaze_mass: 0.0,
        jepa_source_tag: JepaSourceTag::WsigProjected512,
        projector_fp: DETERMINISTIC_PROJECTOR_FP,
        jepa_512: primary_f16,
        key_a2: extract_key_a2(text),
        state: PointerState::ColdDormant,
    })?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_date_formatting_and_state_db_session_id() {
        // M2: Howard Hinnant civil_from_days edge cases
        assert_eq!(
            format_utc_date_from_epoch_ns(0).as_deref(),
            Some("1970-01-01")
        );
        // 2024-02-29T12:00:00Z = 1_709_208_000 s
        assert_eq!(
            format_utc_date_from_epoch_ns(1_709_208_000 * 1_000_000_000).as_deref(),
            Some("2024-02-29")
        );
        // 2027-01-01T00:00:00Z = 1_798_761_600 s
        assert_eq!(
            format_utc_date_from_epoch_ns(1_798_761_600 * 1_000_000_000).as_deref(),
            Some("2027-01-01")
        );
        assert_eq!(format_utc_date_from_epoch_ns(-1), None);

        // Filename prefix fallback
        assert_eq!(
            extract_date_prefix("notes/2026-05-14-standup.md").as_deref(),
            Some("2026-05-14")
        );
        assert_eq!(extract_date_prefix("notes/2026-13-01.md"), None);

        // M4: StateDbTurn session IDs include turn_id so distinct turns never collapse
        let make_turn = |turn_id: u64| {
            let src = SourceRef::StateDbTurn {
                root_id: ROOT_STATE_DB.into(),
                db_rel_path: "state.db".into(),
                turn_id,
                lead_in_k: 0,
                expected_sha256: [0; 32],
            };
            let id = PackPointerId {
                pack_id: "pack1".into(),
                pointer_id: PointerId::derive(&src, BirthRole::Internal),
            };
            let rec = PointerRecord {
                pointer_id: id.pointer_id,
                source: src,
                birth_role: BirthRole::Internal,
                source_sha256: [0; 32],
                stat_hint: None,
                created_at_ns: 1_798_761_600 * 1_000_000_000,
                created_step: 0,
                last_access_step: 0,
                access_count: 0,
                peak_gaze_mass: 0.0,
                jepa_source_tag: JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: text_to_jepa512_sketch("turn"),
                key_a2: extract_key_a2("turn"),
                state: PointerState::ColdDormant,
            };
            (id, rec)
        };
        let (id1, rec1) = make_turn(1);
        let (id2, rec2) = make_turn(2);
        assert_ne!(
            session_id_for_record(&id1, &rec1),
            session_id_for_record(&id2, &rec2)
        );
        assert!(session_id_for_record(&id1, &rec1).ends_with(":turn:1"));
        assert!(session_id_for_record(&id2, &rec2).ends_with(":turn:2"));
        assert_eq!(record_date(&rec1).as_deref(), Some("2027-01-01"));
    }

    #[test]
    fn single_doc_bank_delegates_to_standard_mount_path() -> Result<()> {
        // H2: verify a 1-doc catalog does NOT collapse to empty DirectPagingPlan (returns Ok(None))
        let dir = std::env::temp_dir().join(format!("anamnesis-h2-single-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let text = b"Single document secret code is MAPLE-101.";
        let hash = sha256_bytes(text);
        let src = SourceRef::LocalFile {
            whole_file: true,
            root_id: ROOT_WORKSPACE.into(),
            rel_path: "solo.txt".into(),
            byte_start: 0,
            byte_end: text.len() as u64,
            expected_sha256: hash,
        };
        fs::write(dir.join("solo.txt"), text)?;
        let mut idx = PointerIndex::new();
        idx.insert(PointerRecord {
            pointer_id: PointerId::derive(&src, BirthRole::External),
            source: src,
            birth_role: BirthRole::External,
            source_sha256: hash,
            stat_hint: None,
            created_at_ns: 0,
            created_step: 0,
            last_access_step: 0,
            access_count: 0,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: text_to_jepa512_sketch("Single document secret code is MAPLE-101."),
            key_a2: extract_key_a2("Single document secret code is MAPLE-101."),
            state: PointerState::ColdDormant,
        })?;
        let mut lib = Library::default();
        lib.catalog.mount_live_index("pack1".into(), &dir, idx)?;
        lib.pack_roots.insert("pack1".into(), dir.clone());
        let total: usize = lib.catalog.mounted_packs().map(|p| p.index().len()).sum();
        assert_eq!(total, 1);
        assert!(should_delegate_single_doc(total, 0, false));
        assert!(should_delegate_single_doc(3, 1, false));
        // A2-M1: multi-pack projector-mismatch lexical single hit MUST NOT delegate to DenseOnly rank_in
        assert!(!should_delegate_single_doc(4, 1, true));
        assert!(should_delegate_single_doc(1, 1, true));
        assert!(!should_delegate_single_doc(0, 0, false));
        assert!(!should_delegate_single_doc(2, 2, false));
        let mut sparse = vec![5.0f32];
        pad_sparse_bank_scores(&mut sparse, 4, true);
        assert_eq!(sparse, vec![5.0, 0.0, 0.0, 0.0]);
        let z = compute_z_scores(&sparse);
        assert!(z[0] > 1.7 && z[0] < 1.74, "expected sqrt(3), got {}", z[0]);
        let mut tied_sparse = vec![5.0f32, 5.0];
        pad_sparse_bank_scores(&mut tied_sparse, 4, true);
        let z_tied = compute_z_scores(&tied_sparse);
        assert!((z_tied[0] - 1.0).abs() < 1e-5 && (z_tied[1] - 1.0).abs() < 1e-5);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn read_verified_tab_bytes_rejects_tamper_shrink_and_stale() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("anamnesis-a1h1-verify-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let original = b"Original verified content 1234567890.";
        let hash = sha256_bytes(original);
        let src = SourceRef::LocalFile {
            whole_file: true,
            root_id: ROOT_WORKSPACE.into(),
            rel_path: "report.txt".into(),
            byte_start: 0,
            byte_end: original.len() as u64,
            expected_sha256: hash,
        };
        let pid = PointerId::derive(&src, BirthRole::External);
        fs::write(dir.join("report.txt"), original)?;
        let mut idx = PointerIndex::new();
        idx.insert(PointerRecord {
            pointer_id: pid,
            source: src,
            birth_role: BirthRole::External,
            source_sha256: hash,
            stat_hint: None,
            created_at_ns: 0,
            created_step: 0,
            last_access_step: 0,
            access_count: 0,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: text_to_jepa512_sketch("Original verified content"),
            key_a2: extract_key_a2("Original verified content"),
            state: PointerState::ColdDormant,
        })?;
        let mut lib = Library::default();
        lib.catalog.mount_live_index("pack1".into(), &dir, idx)?;
        lib.pack_roots.insert("pack1".into(), dir.clone());
        let id = PackPointerId {
            pack_id: "pack1".into(),
            pointer_id: pid,
        };
        // Clean read succeeds
        assert_eq!(lib.read_verified_tab_bytes(&id)?, original);
        // Same-length tamper fails closed with PointerStale
        let tampered = b"Tampered injected payload 9999999999!";
        assert_eq!(tampered.len(), original.len());
        fs::write(dir.join("report.txt"), tampered)?;
        let err = lib
            .read_verified_tab_bytes(&id)
            .expect_err("tamper must fail closed");
        assert!(err.to_string().to_ascii_lowercase().contains("stale"), "{err}");
        // Shrunk file fails closed cleanly with PointerStale
        fs::write(dir.join("report.txt"), b"short")?;
        let err = lib
            .read_verified_tab_bytes(&id)
            .expect_err("shrink must fail closed");
        assert!(err.to_string().to_ascii_lowercase().contains("stale"), "{err}");
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn wide_net_sort_prefers_higher_z_score_over_raw_dense() -> Result<()> {
        let pid = PointerId::derive(
            &SourceRef::LocalFile {
                whole_file: true,
                root_id: ROOT_WORKSPACE.into(),
                rel_path: "x.md".into(),
                byte_start: 0,
                byte_end: 1,
                expected_sha256: [0; 32],
            },
            BirthRole::External,
        );
        let make_hit = |pack: &str, dense: f32, z: f64| PackHit {
            id: PackPointerId {
                pack_id: pack.into(),
                pointer_id: pid,
            },
            bm25_score: 0.0,
            dense_score: dense,
            z_score: z,
        };
        let sig = EpistemicVoidSignal::from_scores(0.0, 0.9, 0.0, 1.0, false)?;
        // Wide-net active: crisp 3-doc basin (z=2.8, dense=0.89) MUST beat noisy 50-doc hub (z=0.4, dense=0.92)!
        let mut cands = vec![
            (make_hit("noisy50", 0.92, 0.4), 1.0f32, sig),
            (make_hit("crisp3", 0.89, 2.8), 1.0f32, sig),
        ];
        sort_candidates_by_mode(&mut cands, true);
        assert_eq!(cands[0].0.id.pack_id, "crisp3");
        assert_eq!(cands[1].0.id.pack_id, "noisy50");

        // Wide-net inactive: preserve original dense_score fallback ordering.
        let mut cands_fallback = vec![
            (make_hit("noisy50", 0.92, 0.4), 1.0f32, sig),
            (make_hit("crisp3", 0.89, 2.8), 1.0f32, sig),
        ];
        sort_candidates_by_mode(&mut cands_fallback, false);
        assert_eq!(cands_fallback[0].0.id.pack_id, "noisy50");
        assert_eq!(cands_fallback[1].0.id.pack_id, "crisp3");
        Ok(())
    }

    #[test]
    fn anchor_ranges_cover_start_interior_and_tail() {
        assert_eq!(anchor_token_ranges(100, 256, 12), vec![(0, 100)]);
        let tail = anchor_token_ranges(345, 256, 12);
        assert_eq!(tail, vec![(0, 256), (256, 345)]);
        // Tiny trailing remainder (<24 tokens) merges cleanly back to tail window.
        let tiny = anchor_token_ranges(265, 256, 12);
        assert_eq!(tiny, vec![(0, 256), (9, 265)]);
        // Long files stride evenly across start, interior, and exact tail.
        let long = anchor_token_ranges(10_000, 256, 12);
        assert_eq!(long.len(), 12);
        assert_eq!(long[0], (0, 256));
        assert_eq!(long[11], (10_000 - 256, 10_000));
        assert!(long.windows(2).all(|w| w[0].0 < w[1].0));
    }

    #[test]
    fn admission_gate_rejects_missing_identifiers_and_admits_verified_hits() {
        let strong = EpistemicVoidSignal::from_scores(4.0, 0.2, 1.5, 1.8, false).unwrap();
        assert!(should_admit_candidate(1.0, &strong, 2.0, 0.1));
        // Missing identifier MUST be skipped even with strong bm25/dense peak.
        assert!(!should_admit_candidate(0.0, &strong, 2.0, 0.1));
        assert!(!should_admit_candidate(0.5, &strong, 2.0, 0.1));
        // Pure dense semantic hit requires sharp z-score and margin.
        let semantic_only = EpistemicVoidSignal::from_scores(0.0, 0.3, 0.0, 2.0, false).unwrap();
        assert!(should_admit_candidate(1.0, &semantic_only, 2.0, 0.12));
        assert!(!should_admit_candidate(1.0, &semantic_only, 0.8, 0.01));
    }

    #[test]
    fn multi_window_maxsim_recovers_12_shared_header_docs_and_body_spans() {
        // 12 long docs share an IDENTICAL 256-token header window (bytes 0..1024),
        // while each doc's body window (bytes 1024..2048) encodes a distinct orthogonal direction.
        let dim = 64usize;
        let mut header_wsig = vec![0.0f32; dim];
        header_wsig[0] = 1.0;
        let header_wpk = anamnesis_v2::to_wpk256_unit(&header_wsig);
        let jepa = anamnesis_v2::JepaV5Projector::deterministic_for_test(42);

        let docs: Vec<Vec<NativeWindow>> = (0..12)
            .map(|i| {
                let mut body_wsig = vec![0.0f32; dim];
                body_wsig[1 + i] = 1.0;
                let body_wpk = anamnesis_v2::to_wpk256_unit(&body_wsig);
                vec![
                    NativeWindow {
                        wsig: header_wsig.clone(),
                        wpk256: header_wpk,
                        byte_start: 0,
                        byte_end: 1024,
                    },
                    NativeWindow {
                        wsig: body_wsig,
                        wpk256: body_wpk,
                        byte_start: 1024,
                        byte_end: 2048,
                    },
                ]
            })
            .collect();

        let mut recovered = 0usize;
        for (gold, _) in docs.iter().enumerate() {
            let mut q_wsig = vec![0.0f32; dim];
            q_wsig[1 + gold] = 1.0;
            let q_wpk = anamnesis_v2::to_wpk256_unit(&q_wsig);
            let q_emb = transform_raw_through_stack(&q_wsig, &q_wpk, None, Some(&jepa));
            let (best_idx, _best_score, best_span) = docs
                .iter()
                .enumerate()
                .map(|(idx, ws)| {
                    let (s, span) = score_windows_maxsim(&q_emb, ws, None, Some(&jepa)).unwrap();
                    (idx, s, span)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert_eq!(best_idx, gold, "failed doc recovery for gold={gold}");
            assert_eq!(best_span, (1024, 2048), "winning window must be body, not shared header");
            recovered += 1;
        }
        assert_eq!(recovered, 12);
    }

    #[test]
    fn best_native_window_span_prefers_body_and_dense_stats_reflect_rescore() {
        let mut header_wsig = vec![0.0f32; 16];
        header_wsig[0] = 1.0;
        let mut body_wsig = vec![0.0f32; 16];
        body_wsig[7] = 1.0;
        let windows = vec![
            NativeWindow {
                wsig: header_wsig.clone(),
                wpk256: anamnesis_v2::to_wpk256_unit(&header_wsig),
                byte_start: 0,
                byte_end: 1024,
            },
            NativeWindow {
                wsig: body_wsig.clone(),
                wpk256: anamnesis_v2::to_wpk256_unit(&body_wsig),
                byte_start: 3200,
                byte_end: 4800,
            },
        ];
        let q_wpk = anamnesis_v2::to_wpk256_unit(&body_wsig);
        assert_eq!(
            best_native_window_span(&windows, &body_wsig, &q_wpk),
            Some(4000)
        );
        // Tied/flat pre-rescore distribution vs sharp post-rescore distribution (B3).
        let (z_pre, m_pre) = dense_distribution_stats(&[0.50, 0.50, 0.49, 0.49]);
        let (z_post, m_post) = dense_distribution_stats(&[0.92, 0.12, 0.11, 0.10]);
        assert!(z_post > z_pre && m_post > m_pre);
        assert!(z_pre < 1.5 && m_pre < 0.05);
        assert!(z_post >= 1.5 && m_post >= 0.05);
    }
}
