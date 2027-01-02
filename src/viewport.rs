// SPDX-License-Identifier: MIT
//! Transient, byte-addressed SHARP and BOKEH slices of verified sources.
use crate::bm25::{active, verified_span};
use crate::posix_io::MAX_SAFE_READ_BYTES;
use crate::semantic::terms;
use crate::{
    hash_term_64, hex_encode, sha256_bytes, AnamnesisEngine, Bm25Index, Error, PointerId,
    PointerIndex, PointerRecord, PointerState, Result, RootPolicy, SourceRef, StatHint,
};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const MAX_VIEWPORT_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct ViewportConfig {
    pub target_bytes: usize,
    pub max_bytes: usize,
    pub snap_to_sentence: bool,
    pub flank_bytes: usize,
    pub pan_step_bytes: usize,
}
impl Default for ViewportConfig {
    fn default() -> Self {
        Self {
            target_bytes: 1400,
            max_bytes: 3200,
            snap_to_sentence: true,
            flank_bytes: 1200,
            pan_step_bytes: 700,
        }
    }
}

impl ViewportConfig {
    fn checked(self) -> Result<Self> {
        if self.max_bytes < 4
            || self.max_bytes > MAX_VIEWPORT_BYTES
            || self.target_bytes == 0
            || self.target_bytes > self.max_bytes
            || self.flank_bytes > MAX_VIEWPORT_BYTES
        {
            return Err(Error::InvalidArg("invalid viewport byte limits".into()));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportAction {
    Widen,
    PanLeft,
    PanRight,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportState {
    pub pointer_id: PointerId,
    pub root_id: String,
    pub rel_path: String,
    pub file_len: u64,
    pub center_start: u64,
    pub center_end: u64,
    pub anchor_byte: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportFlank {
    pub start: u64,
    pub end: u64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterializedViewport {
    pub state: ViewportState,
    pub center_text: String,
    pub has_left: bool,
    pub has_right: bool,
    pub left_flank: Option<ViewportFlank>,
    pub right_flank: Option<ViewportFlank>,
}

/// Score matching token starts by IDF-weighted density within 96 bytes.
/// A triangular kernel favors the center of a cluster over its edges.
pub struct AnchorLocator;
impl AnchorLocator {
    pub fn locate(
        stats: &Bm25Index,
        query: &str,
        neighborhood: &str,
        base: u64,
        midpoint: u64,
    ) -> u64 {
        let mut weights = HashMap::new();
        for (_, token) in terms(query) {
            let h = hash_term_64(&token);
            *weights.entry(h).or_insert(0.) += stats.idf(h);
        }
        let mut best = (0., midpoint);
        let mut hits = std::collections::VecDeque::new();
        // Keep only the current density neighborhood, even for large spans.
        let mut matches = terms(neighborhood)
            .filter_map(|(offset, word)| {
                weights
                    .get(&hash_term_64(&word))
                    .map(|&w| (base.saturating_add(offset as u64), w))
            })
            .peekable();
        let mut cursor = 0;
        while cursor < hits.len() || matches.peek().is_some() {
            if cursor == hits.len() {
                if let Some(hit) = matches.next() {
                    hits.push_back(hit);
                }
            }
            let (at, _) = hits[cursor];
            while matches.peek().is_some_and(|(p, _)| p.abs_diff(at) <= 96) {
                if let Some(hit) = matches.next() {
                    hits.push_back(hit);
                }
            }
            while hits.front().is_some_and(|(p, _)| p.abs_diff(at) > 96) {
                hits.pop_front();
                cursor -= 1;
            }
            let score = hits
                .iter()
                .map(|(p, w)| w * (97 - at.abs_diff(*p)) as f64)
                .sum::<f64>();
            if score > best.0
                || (score == best.0 && at.abs_diff(midpoint) < best.1.abs_diff(midpoint))
            {
                best = (score, at);
            }
            cursor += 1;
        }
        best.1
    }
}

fn io(e: std::io::Error) -> Error {
    Error::Io {
        context: "viewport".into(),
        detail: e.to_string(),
    }
}
fn invalid() -> Error {
    Error::InvalidArg("invalid viewport range or UTF-8".into())
}

struct Local<'a> {
    file: File,
    hint: StatHint,
    record: &'a PointerRecord,
    root: &'a str,
    path: &'a str,
    start: u64,
    end: u64,
}

fn read(file: &File, start: u64, end: u64) -> Result<Vec<u8>> {
    let n = end.checked_sub(start).ok_or_else(invalid)?;
    if n > MAX_SAFE_READ_BYTES {
        return Err(invalid());
    }
    let mut bytes = vec![0; n as usize];
    file.read_exact_at(&mut bytes, start).map_err(io)?;
    Ok(bytes)
}

fn stale(record: &PointerRecord, observed: String) -> Error {
    Error::PointerStale {
        pointer_id: record.pointer_id.to_hex(),
        old_sha256: hex_encode(&record.source_sha256),
        observed_sha256: observed,
    }
}

impl<'a> Local<'a> {
    fn open(record: &'a PointerRecord, policy: &RootPolicy) -> Result<Self> {
        let SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            expected_sha256,
            whole_file,
        } = &record.source
        else {
            return Err(invalid());
        };
        let (file, hint) = policy.open_regular_under_root(root_id, rel_path)?;
        if (*whole_file && *byte_end != hint.size) || *byte_end > hint.size {
            return Err(stale(record, "file metadata changed".into()));
        }
        let digest = sha256_bytes(&read(&file, *byte_start, *byte_end)?);
        if digest != *expected_sha256 || digest != record.source_sha256 {
            return Err(stale(record, hex_encode(&digest)));
        }
        Ok(Self {
            file,
            hint,
            record,
            root: root_id,
            path: rel_path,
            start: *byte_start,
            end: *byte_end,
        })
    }

    /// Read three bytes of padding at both ends, discarding only split edge scalars.
    fn region(&self, start: u64, end: u64) -> Result<(u64, String)> {
        let base = start.saturating_sub(3);
        let limit = end.saturating_add(3).min(self.hint.size);
        let bytes = read(&self.file, base, limit)?;
        let skip = if base == 0 {
            0
        } else {
            bytes
                .iter()
                .take(3)
                .take_while(|&&b| b & 0xc0 == 0x80)
                .count()
        };
        let slice = &bytes[skip..];
        let text = match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(e) if limit < self.hint.size && e.error_len().is_none() => {
                std::str::from_utf8(&slice[..e.valid_up_to()]).map_err(|_| invalid())?
            }
            Err(_) => return Err(invalid()),
        };
        Ok((base + skip as u64, text.to_owned()))
    }

    fn locate(&self, stats: &Bm25Index, query: &str, cfg: ViewportConfig) -> Result<u64> {
        let radius = cfg.target_bytes as u64 / 2;
        let mid = self.start + (self.end - self.start) / 2;
        let (base, text) = self.region(
            self.start.saturating_sub(radius),
            self.end.saturating_add(radius),
        )?;
        Ok(AnchorLocator::locate(stats, query, &text, base, mid))
    }

    fn render(
        &self,
        anchor: u64,
        start: u64,
        end: u64,
        cfg: ViewportConfig,
        snap: bool,
    ) -> Result<MaterializedViewport> {
        let len = self.hint.size;
        if (start == end && len != 0)
            || start > end
            || end > len
            || anchor < start
            || anchor > end
            || end - start > cfg.max_bytes as u64
        {
            return Err(invalid());
        }
        let margin = if snap && cfg.snap_to_sentence {
            ((end - start) / 6).min(160)
        } else {
            0
        };
        let padding = cfg.flank_bytes as u64 + margin + 4;
        let (base, text) =
            self.region(start.saturating_sub(padding), end.saturating_add(padding))?;
        let anchor = floor(&text, (anchor - base) as usize);
        let mut a = ceil(&text, (start - base) as usize).min(anchor);
        let mut b = floor(&text, (end - base) as usize);
        if b <= anchor && anchor < text.len() {
            b = ceil(&text, anchor + 1);
        }
        if b - a > cfg.max_bytes {
            a = ceil(&text, b - cfg.max_bytes);
        }
        if margin > 0 {
            let m = margin as usize;
            if start > 0 {
                a = nearest(&text, a, m, b.saturating_sub(cfg.max_bytes), anchor);
            }
            if end < len {
                b = nearest(&text, b, m, anchor + 1, (a + cfg.max_bytes).min(text.len()));
            }
        }
        let flank = |x: usize, y: usize| {
            (x < y).then(|| ViewportFlank {
                start: base + x as u64,
                end: base + y as u64,
                text: text[x..y].to_owned(),
            })
        };
        let state = ViewportState {
            pointer_id: self.record.pointer_id,
            root_id: self.root.into(),
            rel_path: self.path.into(),
            file_len: len,
            anchor_byte: base + anchor as u64,
            center_start: base + a as u64,
            center_end: base + b as u64,
        };
        if StatHint::from_metadata(&self.file.metadata().map_err(io)?)? != self.hint {
            return Err(stale(self.record, "file changed during read".into()));
        }
        Ok(MaterializedViewport {
            has_left: state.center_start > 0,
            has_right: state.center_end < len,
            center_text: text[a..b].to_owned(),
            left_flank: flank(ceil(&text, a.saturating_sub(cfg.flank_bytes)), a),
            right_flank: flank(b, floor(&text, (b + cfg.flank_bytes).min(text.len()))),
            state,
        })
    }
}

fn floor(s: &str, mut p: usize) -> usize {
    p = p.min(s.len());
    while !s.is_char_boundary(p) {
        p -= 1;
    }
    p
}
fn ceil(s: &str, mut p: usize) -> usize {
    p = p.min(s.len());
    while !s.is_char_boundary(p) {
        p += 1;
    }
    p
}

fn nearest(s: &str, edge: usize, margin: usize, lo: usize, hi: usize) -> usize {
    let bytes = s.as_bytes();
    (lo.max(edge.saturating_sub(margin)).max(1)..=hi.min(edge + margin).min(s.len()))
        .filter(|&p| {
            bytes[p - 1] == b'\n'
                || (p >= 2 && bytes[p - 1] == b' ' && matches!(bytes[p - 2], b'.' | b'?' | b'!'))
        })
        .min_by_key(|&p| p.abs_diff(edge))
        .unwrap_or(edge)
}

fn fixed(r: &PointerRecord, policy: &RootPolicy) -> Result<MaterializedViewport> {
    let (root, path, start) = match &r.source {
        SourceRef::GitBlob {
            root_id,
            rel_path,
            byte_start,
            ..
        } => (root_id, rel_path, *byte_start),
        SourceRef::EphemeralArtifact {
            root_id, rel_path, ..
        } => (root_id, rel_path, 0),
        SourceRef::StateDbTurn {
            root_id,
            db_rel_path,
            ..
        } => (root_id, db_rel_path, 0),
        _ => return Err(invalid()),
    };
    let center_text = String::from_utf8(verified_span(r, policy)?).map_err(|_| invalid())?;
    let end = start
        .checked_add(center_text.len() as u64)
        .ok_or_else(invalid)?;
    Ok(MaterializedViewport {
        state: ViewportState {
            pointer_id: r.pointer_id,
            root_id: root.clone(),
            rel_path: path.clone(),
            file_len: end,
            center_start: start,
            center_end: end,
            anchor_byte: start + floor(&center_text, center_text.len() / 2) as u64,
        },
        center_text,
        has_left: false,
        has_right: false,
        left_flank: None,
        right_flank: None,
    })
}

impl PointerIndex {
    fn view_record(&self, id: PointerId) -> Result<&PointerRecord> {
        let r = self.get(&id).ok_or_else(|| Error::NotFound(id.to_hex()))?;
        if let PointerState::Stale {
            observed_sha256, ..
        } = r.state
        {
            return Err(stale(r, hex_encode(&observed_sha256)));
        }
        if !active(r) {
            return Err(Error::PointerTombstoned {
                pointer_id: id.to_hex(),
            });
        }
        Ok(r)
    }

    /// Materializes a strict fixed span reading ONLY `[byte_start, byte_end]` with SHA-256
    /// verification and zero chunkless expansion (used for session JSONL turns so adjacent
    /// or denied turns can never leak into Band-1).
    pub fn materialize_fixed_span(
        &self,
        policy: &RootPolicy,
        id: PointerId,
    ) -> Result<MaterializedViewport> {
        let record = self.view_record(id)?;
        match &record.source {
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start,
                byte_end,
                ..
            } => {
                let bytes = verified_span(record, policy)?;
                let center_text = String::from_utf8(bytes).map_err(|_| invalid())?;
                Ok(MaterializedViewport {
                    state: ViewportState {
                        pointer_id: record.pointer_id,
                        root_id: root_id.clone(),
                        rel_path: rel_path.clone(),
                        file_len: *byte_end,
                        center_start: *byte_start,
                        center_end: *byte_end,
                        anchor_byte: byte_start
                            .saturating_add(floor(&center_text, center_text.len() / 2) as u64),
                    },
                    center_text,
                    has_left: false,
                    has_right: false,
                    left_flank: None,
                    right_flank: None,
                })
            }
            _ => fixed(record, policy),
        }
    }

    /// Offline equivalent of the engine method. The optional hint is an absolute file offset.
    pub fn materialize_viewport(
        &self,
        policy: &RootPolicy,
        id: PointerId,
        query: &str,
        hint: Option<u64>,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        let record = self.view_record(id)?;
        if !matches!(record.source, SourceRef::LocalFile { .. }) {
            return fixed(record, policy);
        }
        let cfg = cfg.checked()?;
        let local = Local::open(record, policy)?;
        let len = local.hint.size;
        let width = len.min(cfg.target_bytes as u64);
        let anchor = match hint {
            Some(p) => p.min(len.saturating_sub(1)),
            None => local
                .locate(&self.bm25_index(), query, cfg)?
                .min(len.saturating_sub(1)),
        };
        let start = anchor.saturating_sub(width / 2).min(len - width);
        local.render(anchor, start, start + width, cfg, true)
    }

    fn reopen(
        &self,
        policy: &RootPolicy,
        state: &ViewportState,
        cfg: ViewportConfig,
    ) -> Result<Local<'_>> {
        let local = Local::open(self.view_record(state.pointer_id)?, policy)?;
        if state.file_len != local.hint.size
            || state.root_id != local.root
            || state.rel_path != local.path
            || state.center_end > state.file_len
            || (state.center_start == state.center_end && state.file_len != 0)
            || state.center_start > state.anchor_byte
            || state.anchor_byte > state.center_end
            || state.center_end - state.center_start > cfg.max_bytes as u64
        {
            return Err(invalid());
        }
        Ok(local)
    }

    pub fn adjust_viewport(
        &self,
        policy: &RootPolicy,
        s: &ViewportState,
        action: ViewportAction,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        let record = self.view_record(s.pointer_id)?;
        if !matches!(record.source, SourceRef::LocalFile { .. }) {
            return fixed(record, policy);
        }
        let cfg = cfg.checked()?;
        let local = self.reopen(policy, s, cfg)?;
        let len = s.file_len;
        let width = s.center_end - s.center_start;
        let step = cfg.pan_step_bytes as u64;
        let (anchor, start, end) = match action {
            ViewportAction::Widen => {
                let next = (width + cfg.target_bytes.max(8) as u64)
                    .min(cfg.max_bytes as u64)
                    .min(len);
                let start = s
                    .center_start
                    .saturating_sub((next - width) / 2)
                    .min(len - next);
                (s.anchor_byte, start, start + next)
            }
            ViewportAction::PanLeft | ViewportAction::PanRight => {
                // Round in the direction of motion. Rounding both edges inward
                // repeatedly would shrink a CJK window and can stall a 1-byte pan.
                let left = action == ViewportAction::PanLeft;
                let desired = if left {
                    s.center_start.saturating_sub(step)
                } else {
                    s.center_start.saturating_add(step).min(len - width)
                };
                if desired == s.center_start {
                    (s.anchor_byte, desired, desired + width)
                } else {
                    let (base, text) = local.region(
                        desired.saturating_sub(4),
                        (desired + width).saturating_add(4),
                    )?;
                    let pos = (desired - base) as usize;
                    let edge = if left {
                        floor(&text, pos)
                    } else {
                        ceil(&text, pos).min(floor(&text, text.len().saturating_sub(1)))
                    };
                    let right = ceil(&text, (edge + width as usize).min(text.len()))
                        .min(floor(&text, edge + cfg.max_bytes));
                    let start = base + edge as u64;
                    let end = base + right as u64;
                    (start + (end - start) / 2, start, end)
                }
            }
        };
        local.render(anchor, start, end, cfg, false)
    }

    /// Merge a pair in retrieval order. When the union exceeds the cap,
    /// keep the entire higher-ranked center and extend toward the second.
    pub fn merge_or_dedup_viewports(
        &self,
        policy: &RootPolicy,
        a: &ViewportState,
        b: &ViewportState,
        cfg: ViewportConfig,
    ) -> Result<Vec<MaterializedViewport>> {
        let cfg = cfg.checked()?;
        let restore = |s: &ViewportState| {
            let r = self.view_record(s.pointer_id)?;
            if !matches!(r.source, SourceRef::LocalFile { .. }) {
                return fixed(r, policy);
            }
            self.reopen(policy, s, cfg)?.render(
                s.anchor_byte,
                s.center_start,
                s.center_end,
                cfg,
                false,
            )
        };
        let first = restore(a)?;
        let second = restore(b)?;
        let a = &first.state;
        let b = &second.state;
        if a == b {
            return Ok(vec![first]);
        }
        if a.root_id != b.root_id
            || a.rel_path != b.rel_path
            || a.center_start >= b.center_end
            || b.center_start >= a.center_end
            || !matches!(
                self.view_record(a.pointer_id)?.source,
                SourceRef::LocalFile { .. }
            )
            || !matches!(
                self.view_record(b.pointer_id)?.source,
                SourceRef::LocalFile { .. }
            )
        {
            return Ok(vec![first, second]);
        }
        let max = cfg.max_bytes as u64;
        let start = a
            .center_start
            .min(b.center_start)
            .max(a.center_end.saturating_sub(max));
        let end = a
            .center_end
            .max(b.center_end)
            .min(start.saturating_add(max));
        Ok(vec![self.reopen(policy, a, cfg)?.render(
            a.anchor_byte,
            start,
            end,
            cfg,
            false,
        )?])
    }
}

impl<B: crate::FoveaBackend> AnamnesisEngine<B> {
    pub fn materialize_viewport(
        &self,
        id: PointerId,
        query: &str,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        self.index()
            .materialize_viewport(self.policy(), id, query, None, cfg)
    }
    pub fn materialize_viewport_at(
        &self,
        id: PointerId,
        anchor_byte: u64,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        self.index()
            .materialize_viewport(self.policy(), id, "", Some(anchor_byte), cfg)
    }
    pub fn adjust_viewport(
        &self,
        state: &ViewportState,
        action: ViewportAction,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        self.index()
            .adjust_viewport(self.policy(), state, action, cfg)
    }
    pub fn merge_or_dedup_viewports(
        &self,
        a: &ViewportState,
        b: &ViewportState,
        cfg: ViewportConfig,
    ) -> Result<Vec<MaterializedViewport>> {
        self.index()
            .merge_or_dedup_viewports(self.policy(), a, b, cfg)
    }
}
