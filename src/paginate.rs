// SPDX-License-Identifier: MIT
//! Clean layer-owned pagination primitives for `anamnesis-v2`:
//! - `PaginatePolicy` (`Off` default so higher-level controllers never double-paginate; `Auto` for
//!   standalone `AnamnesisV2Engine` callers),
//! - `ChunkPosition` & `PagedSearchResult` data structures,
//! - Loop-proof `Paginator` state machine with hard visited-set and `max_hops` circuit breakers.

use crate::error::{Error, Result};
use crate::index::{PointerIndex, SearchHit};
use crate::pointer::PointerState;
use std::collections::HashSet;

pub const DEFAULT_MAX_PAGINATE_HOPS: usize = 4;
pub const HARD_MAX_PAGINATE_HOPS: usize = 16;
pub const DEFAULT_COLD_GAZE_THRESHOLD: f32 = 0.08;
pub const MAX_SEARCH_PAGE_SIZE: usize = 64;

/// Detect explicit admissions of missing evidence using whole words, including
/// common contractions. A bare "unknown" is a sentinel, while e.g. a book
/// entitled "The Unknown Soldier" is a substantive answer.
pub fn is_abstention_response(text: &str) -> bool {
    let answer = text
        .rsplit_once("</think>")
        .map_or(text, |(_, answer)| answer);
    let normalized = answer.to_ascii_lowercase().replace('’', "'");
    let words: Vec<_> = normalized
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|word| !word.is_empty())
        .collect();
    if matches!(
        words.as_slice(),
        ["unknown"] | ["unknown", "from" | "based" | "the" | "because", ..]
    ) {
        return true;
    }
    for i in 0..words.len() {
        let tail = &words[i..];
        match tail {
            ["is" | "are" | "remains" | "answer", "unknown", ..] => return true,
            ["not", "mentioned" | "found" | "provided" | "stated" | "specified" | "included"
            | "available", ..]
            | ["cannot" | "can't", "determine" | "find", ..]
            | ["unable", "to", "find" | "determine", ..]
            | ["no", "record" | "information", ..]
            | ["no", "mention", "of", ..]
            | ["i", "don't", "know", ..]
            | ["i", "do", "not", "know", ..] => return true,
            ["not", "explicitly", ..] if i == 0 || !matches!(words[i - 1], "does" | "do") => {
                return true
            }
            _ => {}
        }
        let rest = match tail {
            ["does" | "do", "not", rest @ ..] | ["doesn't" | "don't", rest @ ..] => rest,
            _ => continue,
        };
        let mut verbs = rest.iter().copied();
        for _ in 0..=2 {
            match verbs.next() {
                Some("explicitly" | "clearly" | "directly" | "specifically" | "actually") => {
                    continue
                }
                Some(
                    "mention" | "name" | "state" | "specify" | "identify" | "indicate" | "provide"
                    | "contain" | "include" | "answer" | "say" | "describe" | "give" | "record"
                    | "appear",
                ) => return true,
                _ => break,
            }
        }
    }
    false
}

/// Engine-level pagination policy configured on `EngineConfig`.
/// Defaults to `PaginatePolicy::Off` so external orchestrators (such as `fovea-os`) own
/// pagination exclusively without hidden background hops.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PaginatePolicy {
    #[default]
    Off,
    Auto {
        max_hops: usize,
        cold_gaze_threshold: f32,
        prefer_adjacent_on_seam: bool,
    },
}

impl PaginatePolicy {
    /// Conservative standalone automatic pagination policy (`max_hops = 4`, `cold_gaze_threshold = 0.08`,
    /// `prefer_adjacent_on_seam = true`).
    pub fn auto_default() -> Self {
        Self::Auto {
            max_hops: DEFAULT_MAX_PAGINATE_HOPS,
            cold_gaze_threshold: DEFAULT_COLD_GAZE_THRESHOLD,
            prefer_adjacent_on_seam: true,
        }
    }

    /// Validates finite bounds and constructs a bounded `PaginatePolicy::Auto`.
    pub fn auto_bounded(
        max_hops: usize,
        cold_gaze_threshold: f32,
        prefer_adjacent_on_seam: bool,
    ) -> Result<Self> {
        let p = Self::Auto {
            max_hops,
            cold_gaze_threshold,
            prefer_adjacent_on_seam,
        };
        p.validate()?;
        Ok(Self::Auto {
            max_hops: max_hops.min(HARD_MAX_PAGINATE_HOPS),
            cold_gaze_threshold,
            prefer_adjacent_on_seam,
        })
    }

    /// Validates policy bounds (finite `cold_gaze_threshold` in `0.0..=1.0`, `max_hops <= HARD_MAX_PAGINATE_HOPS`).
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Off => Ok(()),
            Self::Auto {
                max_hops,
                cold_gaze_threshold,
                ..
            } => {
                if max_hops > HARD_MAX_PAGINATE_HOPS {
                    return Err(Error::InvalidArg(format!(
                        "paginate max_hops ({max_hops}) exceeds hard cap ({HARD_MAX_PAGINATE_HOPS})"
                    )));
                }
                if !cold_gaze_threshold.is_finite()
                    || !(0.0..=1.0).contains(&cold_gaze_threshold)
                {
                    return Err(Error::InvalidArg(format!(
                        "paginate cold_gaze_threshold must be finite in 0.0..=1.0, got {cold_gaze_threshold}"
                    )));
                }
                Ok(())
            }
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Deterministic position of a live pointer within its logical source chunk chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPosition {
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub has_prev: bool,
    pub has_next: bool,
}

impl ChunkPosition {
    /// Returns 1-based `(chunk_number, total_chunks)` coordinates for prompts and diagnostics.
    pub fn display_one_based(&self) -> (usize, usize) {
        (self.chunk_index.saturating_add(1), self.total_chunks)
    }
}

/// Paginated search response returned by `PointerIndex::search_paged` and `AnamnesisV2Engine::search_paged`.
#[derive(Debug, Clone)]
pub struct PagedSearchResult {
    pub hits: Vec<SearchHit>,
    pub page: usize,
    pub page_size: usize,
    pub total_hits: usize,
    pub total_pages: usize,
    pub has_more: bool,
}

/// Terminal stop reason emitted by `Paginator::step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Disabled,
    BudgetExhausted,
    GazeSufficient,
    NoUnvisitedCandidates,
}

impl StopReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::BudgetExhausted => "BudgetExhausted",
            Self::GazeSufficient => "GazeSufficient",
            Self::NoUnvisitedCandidates => "NoUnvisitedCandidates",
        }
    }
}

/// Reason a next pointer was selected by `Paginator::step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaginateStepKind {
    AdjacentNext,
    AdjacentPrev,
    NextRankedHit,
}

impl PaginateStepKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AdjacentNext => "AdjacentNext",
            Self::AdjacentPrev => "AdjacentPrev",
            Self::NextRankedHit => "NextRankedHit",
        }
    }
}

/// Single step decision returned by `Paginator::step`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaginateDecision {
    Stop(StopReason),
    Mount {
        pointer_id: String,
        kind: PaginateStepKind,
    },
}

/// Outcome returned by `AnamnesisV2Engine::paginate_step`.
#[derive(Debug, Clone)]
pub struct PaginateStepOutcome {
    pub decision: PaginateDecision,
    pub mounted: Option<crate::engine::RecallOutcome>,
}

/// Loop-proof pagination state machine with hard visited-set and `max_hops` circuit breakers.
#[derive(Debug, Clone)]
pub struct Paginator {
    enabled: bool,
    visited: HashSet<String>,
    hops_used: usize,
    max_hops: usize,
    ranked_candidates: Vec<String>,
    cold_gaze_threshold: f32,
    prefer_adjacent_on_seam: bool,
}

impl Paginator {
    pub fn new(policy: PaginatePolicy, initial_candidates: Vec<String>) -> Self {
        let mut deduped = Vec::with_capacity(initial_candidates.len());
        let mut seen = HashSet::with_capacity(initial_candidates.len());
        for raw in initial_candidates {
            let norm = normalize_pointer_key(&raw);
            if !norm.is_empty() && seen.insert(norm.clone()) {
                deduped.push(norm);
            }
        }
        match policy {
            PaginatePolicy::Off => Self {
                enabled: false,
                visited: HashSet::new(),
                hops_used: 0,
                max_hops: 0,
                ranked_candidates: deduped,
                cold_gaze_threshold: 0.0,
                prefer_adjacent_on_seam: false,
            },
            PaginatePolicy::Auto {
                max_hops,
                cold_gaze_threshold,
                prefer_adjacent_on_seam,
            } => {
                let safe_thresh = if cold_gaze_threshold.is_finite() {
                    cold_gaze_threshold.clamp(0.0, 1.0)
                } else {
                    DEFAULT_COLD_GAZE_THRESHOLD
                };
                Self {
                    enabled: true,
                    visited: HashSet::new(),
                    hops_used: 0,
                    max_hops: max_hops.min(HARD_MAX_PAGINATE_HOPS),
                    ranked_candidates: deduped,
                    cold_gaze_threshold: safe_thresh,
                    prefer_adjacent_on_seam,
                }
            }
        }
    }

    /// Marks `pointer_id` as visited immediately. Returns `true` if it was not previously visited.
    pub fn mark_visited(&mut self, pointer_id: &str) -> bool {
        let norm = normalize_pointer_key(pointer_id);
        if norm.is_empty() {
            return false;
        }
        self.visited.insert(norm)
    }

    /// Index-aware variant of `mark_visited` that resolves aliases (e.g. `ptr_<16hex>`) to
    /// canonical hex `PointerId` identity and canonicalizes any prior alias entries in `visited`.
    pub fn mark_visited_in(&mut self, index: &PointerIndex, pointer_id: &str) -> bool {
        self.canonicalize_visited(index);
        let key = canonical_or_normalized(index, pointer_id);
        if key.is_empty() {
            return false;
        }
        self.visited.insert(key)
    }

    pub fn is_visited(&self, pointer_id: &str) -> bool {
        let norm = normalize_pointer_key(pointer_id);
        !norm.is_empty() && self.visited.contains(&norm)
    }

    /// Index-aware variant of `is_visited` that treats canonical hex IDs and `ptr_<16hex>`
    /// page-ID aliases as the exact same identity.
    pub fn is_visited_in(&self, index: &PointerIndex, pointer_id: &str) -> bool {
        let norm = normalize_pointer_key(pointer_id);
        if norm.is_empty() {
            return false;
        }
        if self.visited.contains(&norm) {
            return true;
        }
        if let Some(pid) = index.resolve_pointer_id(&norm) {
            let canon = pid.to_hex();
            let page_alias = pid.to_page_id();
            return self.visited.contains(&canon) || self.visited.contains(&page_alias);
        }
        false
    }

    fn canonicalize_visited(&mut self, index: &PointerIndex) {
        if self.visited.is_empty() {
            return;
        }
        let mut rebuilt = HashSet::with_capacity(self.visited.len());
        for entry in self.visited.drain() {
            if let Some(pid) = index.resolve_pointer_id(&entry) {
                rebuilt.insert(pid.to_hex());
            } else {
                rebuilt.insert(entry);
            }
        }
        self.visited = rebuilt;
    }

    pub fn visited_count(&self) -> usize {
        self.visited.len()
    }

    pub fn hops_used(&self) -> usize {
        self.hops_used
    }

    pub fn max_hops(&self) -> usize {
        self.max_hops
    }

    pub fn remaining_hops(&self) -> usize {
        self.max_hops.saturating_sub(self.hops_used)
    }

    pub fn cold_gaze_threshold(&self) -> f32 {
        self.cold_gaze_threshold
    }

    /// Appends additional ranked candidates (deduplicating against existing ranked entries).
    pub fn extend_candidates<I, S>(&mut self, candidates: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for raw in candidates {
            let norm = normalize_pointer_key(raw.as_ref());
            if !norm.is_empty() && !self.ranked_candidates.iter().any(|c| c == &norm) {
                self.ranked_candidates.push(norm);
            }
        }
    }

    /// Records a caller-initiated page-turn hop under the exact same visited-set and `max_hops`
    /// circuit breakers used by `step`. Returns `Err(StopReason::BudgetExhausted)` when the hop
    /// budget is spent or `Err(StopReason::NoUnvisitedCandidates)` if `pointer_id` was already visited.
    pub fn try_consume_manual_hop(&mut self, pointer_id: &str) -> std::result::Result<(), StopReason> {
        if self.hops_used >= self.max_hops {
            return Err(StopReason::BudgetExhausted);
        }
        let norm = normalize_pointer_key(pointer_id);
        if norm.is_empty() || self.visited.contains(&norm) {
            return Err(StopReason::NoUnvisitedCandidates);
        }
        self.visited.insert(norm);
        self.hops_used = self.hops_used.saturating_add(1);
        Ok(())
    }

    /// Index-aware variant of `try_consume_manual_hop` that canonicalizes both prior visited
    /// aliases and the incoming `pointer_id` via `index.resolve_pointer_id`.
    pub fn try_consume_manual_hop_in(
        &mut self,
        index: &PointerIndex,
        pointer_id: &str,
    ) -> std::result::Result<(), StopReason> {
        self.canonicalize_visited(index);
        if self.hops_used >= self.max_hops {
            return Err(StopReason::BudgetExhausted);
        }
        let key = canonical_or_normalized(index, pointer_id);
        if key.is_empty() || self.visited.contains(&key) {
            return Err(StopReason::NoUnvisitedCandidates);
        }
        self.visited.insert(key);
        self.hops_used = self.hops_used.saturating_add(1);
        Ok(())
    }

    /// Apply the same bounded transition using the generated answer as evidence.
    pub fn step_for_response(
        &mut self,
        index: &PointerIndex,
        current_pointer: &str,
        band1_gaze: f32,
        response: &str,
    ) -> PaginateDecision {
        self.step(
            index,
            current_pointer,
            band1_gaze,
            is_abstention_response(response),
        )
    }

    /// Evaluates the next pagination transition with strict loop-proof circuit breakers:
    /// - Canonicalizes all previously recorded visited aliases against `index`,
    /// - Marks `current_pointer` (and any emitted `pointer_id`) visited immediately in canonical form,
    /// - Never returns a `pointer_id` already in `visited` (under any spelling/alias),
    /// - Never emits more than `max_hops` total `Mount` decisions,
    /// - Sanitizes non-finite `band1_gaze` (`NaN` / `-Inf` treated as `0.0`, `+Inf` as sufficient).
    pub fn step(
        &mut self,
        index: &PointerIndex,
        current_pointer: &str,
        band1_gaze: f32,
        seam_or_abstain: bool,
    ) -> PaginateDecision {
        self.canonicalize_visited(index);
        let cur_canon = canonicalize_if_live(index, current_pointer);
        if let Some(ref c) = cur_canon {
            self.visited.insert(c.clone());
        } else {
            let key = canonical_or_normalized(index, current_pointer);
            if !key.is_empty() {
                self.visited.insert(key);
            }
        }

        if !self.enabled {
            return PaginateDecision::Stop(StopReason::Disabled);
        }
        if self.hops_used >= self.max_hops {
            return PaginateDecision::Stop(StopReason::BudgetExhausted);
        }

        let safe_gaze = sanitize_gaze(band1_gaze);
        let gaze_is_cold = safe_gaze < self.cold_gaze_threshold;
        if !seam_or_abstain && !gaze_is_cold {
            return PaginateDecision::Stop(StopReason::GazeSufficient);
        }

        let chosen = if seam_or_abstain && self.prefer_adjacent_on_seam {
            self.pick_adjacent(index, cur_canon.as_deref(), 1, PaginateStepKind::AdjacentNext)
                .or_else(|| {
                    self.pick_adjacent(
                        index,
                        cur_canon.as_deref(),
                        -1,
                        PaginateStepKind::AdjacentPrev,
                    )
                })
                .or_else(|| self.pick_next_ranked(index))
        } else {
            self.pick_next_ranked(index)
                .or_else(|| {
                    self.pick_adjacent(
                        index,
                        cur_canon.as_deref(),
                        1,
                        PaginateStepKind::AdjacentNext,
                    )
                })
                .or_else(|| {
                    self.pick_adjacent(
                        index,
                        cur_canon.as_deref(),
                        -1,
                        PaginateStepKind::AdjacentPrev,
                    )
                })
        };

        match chosen {
            Some((next_id, kind)) => {
                self.visited.insert(next_id.clone());
                self.hops_used = self.hops_used.saturating_add(1);
                PaginateDecision::Mount {
                    pointer_id: next_id,
                    kind,
                }
            }
            None => PaginateDecision::Stop(StopReason::NoUnvisitedCandidates),
        }
    }

    fn pick_adjacent(
        &self,
        index: &PointerIndex,
        current_canon: Option<&str>,
        delta: isize,
        kind: PaginateStepKind,
    ) -> Option<(String, PaginateStepKind)> {
        let cur = current_canon?;
        let next = index.adjacent_chunk(cur, delta)?;
        if self.visited.contains(&next) {
            return None;
        }
        Some((next, kind))
    }

    fn pick_next_ranked(&self, index: &PointerIndex) -> Option<(String, PaginateStepKind)> {
        for cand in &self.ranked_candidates {
            if let Some(canon) = canonicalize_if_live(index, cand) {
                if !self.visited.contains(&canon) {
                    return Some((canon, PaginateStepKind::NextRankedHit));
                }
            }
        }
        None
    }
}

fn normalize_pointer_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn canonical_or_normalized(index: &PointerIndex, raw: &str) -> String {
    let norm = normalize_pointer_key(raw);
    if norm.is_empty() {
        return norm;
    }
    index
        .resolve_pointer_id(&norm)
        .map(|pid| pid.to_hex())
        .unwrap_or(norm)
}

fn sanitize_gaze(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.max(0.0)
    } else if raw.is_infinite() && raw.is_sign_positive() {
        f32::MAX
    } else {
        0.0
    }
}

fn canonicalize_if_live(index: &PointerIndex, raw: &str) -> Option<String> {
    let pid = index.resolve_pointer_id(raw)?;
    let rec = index.get(&pid)?;
    if matches!(rec.state, PointerState::Stale { .. } | PointerState::Tombstoned) {
        return None;
    }
    Some(pid.to_hex())
}

// ============================================================================
// Item #369: 3-Hop Cross-Session Direct-Answer Band-1 Pagination
// ============================================================================

/// Default maximum cross-session hops for direct-answer Band-1 pagination (`S1 -> S2 -> S3`).
pub const DEFAULT_DIRECT_MAX_HOPS: usize = 3;
/// Default natural corpus-relative silence guard (`z > 0.0`).
pub const DEFAULT_DIRECT_MIN_Z: f32 = 0.0;

/// Calm lowercase closeness tier derived from corpus-relative `z-score`.
///
/// Thresholds match Item `#368`:
/// - `z >= 2.5` -> `Strong`
/// - `1.5 <= z < 2.5` -> `Moderate`
/// - `min_z < z < 1.5` -> `Tentative`
/// - `!z.is_finite() || z <= min_z` -> `None` (silenced)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClosenessTier {
    Strong,
    Moderate,
    Tentative,
}

impl ClosenessTier {
    /// Classifies a corpus-relative `z-score` against `min_z`.
    /// Returns `None` when either value is non-finite or `z <= min_z`.
    pub fn from_z(z: f32, min_z: f32) -> Option<Self> {
        if !z.is_finite() || !min_z.is_finite() || z <= min_z {
            return None;
        }
        if z >= 2.5 {
            Some(Self::Strong)
        } else if z >= 1.5 {
            Some(Self::Moderate)
        } else {
            Some(Self::Tentative)
        }
    }

    /// Lowercase tier label for calm headers and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Strong => "strong",
            Self::Moderate => "moderate",
            Self::Tentative => "tentative",
        }
    }
}

/// Framing style for Band-1 viewport headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportHeaderStyle {
    /// Calm lowercase closeness header: `[excerpt {k}/{total} | {date} | match: {tier} (+{z:.1}σ)]`.
    #[default]
    CalmCloseness,
    /// Minimal plain header without closeness annotation: `[excerpt {k}/{total} | {date}]`.
    Plain,
}

impl ViewportHeaderStyle {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CalmCloseness => "calm_closeness",
            Self::Plain => "plain",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "calm_closeness" => Some(Self::CalmCloseness),
            "plain" => Some(Self::Plain),
            _ => None,
        }
    }
}

/// Configuration for direct-answer cross-session Band-1 pagination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectPagingConfig {
    pub max_hops: usize,
    pub min_z: f32,
    pub header_style: ViewportHeaderStyle,
    pub dedupe_by_session: bool,
}

impl Default for DirectPagingConfig {
    fn default() -> Self {
        Self {
            max_hops: DEFAULT_DIRECT_MAX_HOPS,
            min_z: DEFAULT_DIRECT_MIN_Z,
            header_style: ViewportHeaderStyle::CalmCloseness,
            dedupe_by_session: true,
        }
    }
}

impl DirectPagingConfig {
    /// Validates `max_hops` (`1..=HARD_MAX_PAGINATE_HOPS`) and finite `min_z`.
    pub fn validate(&self) -> Result<()> {
        if self.max_hops == 0 {
            return Err(Error::InvalidArg(
                "direct paging max_hops must be >= 1".into(),
            ));
        }
        if self.max_hops > HARD_MAX_PAGINATE_HOPS {
            return Err(Error::InvalidArg(format!(
                "direct paging max_hops ({}) exceeds hard cap ({HARD_MAX_PAGINATE_HOPS})",
                self.max_hops
            )));
        }
        if !self.min_z.is_finite() {
            return Err(Error::InvalidArg(format!(
                "direct paging min_z must be finite, got {}",
                self.min_z
            )));
        }
        Ok(())
    }
}

/// 1-indexed inclusive line span of an excerpt within its source document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineSpan {
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
}

impl LineSpan {
    /// Formats a calm lowercase spatial label: `"line 42 of 1120"` for single-line spans
    /// or `"lines 410-458 of 1120"` for multi-line ranges.
    pub fn format_label(&self) -> String {
        if self.start_line == self.end_line {
            format!("line {} of {}", self.start_line, self.total_lines)
        } else {
            format!(
                "lines {}-{} of {}",
                self.start_line, self.end_line, self.total_lines
            )
        }
    }
}

/// Computes the exact 1-indexed inclusive [`LineSpan`] of `[byte_start..byte_end]` in `doc_bytes`.
///
/// - Returns `None` if `doc_bytes` is empty, `byte_start >= doc_bytes.len()`, or
///   `byte_end <= byte_start`.
/// - Clamps `end = byte_end.min(doc_bytes.len())`.
/// - Does not invent an extra trailing line for a final `\n` at EOF, and does not advance
///   `end_line` into the next line when the slice ends right at `\n`.
/// - Always preserves `1 <= start_line <= end_line <= total_lines`.
pub fn compute_line_span(doc_bytes: &[u8], byte_start: usize, byte_end: usize) -> Option<LineSpan> {
    if doc_bytes.is_empty() || byte_start >= doc_bytes.len() || byte_end <= byte_start {
        return None;
    }
    let end = byte_end.min(doc_bytes.len());
    let total_nl = doc_bytes.iter().filter(|&&b| b == b'\n').count();
    let total_lines = (total_nl + usize::from(!doc_bytes.ends_with(b"\n"))).max(1);
    let start_nl = doc_bytes[..byte_start]
        .iter()
        .filter(|&&b| b == b'\n')
        .count();
    let start_line = (1 + start_nl).clamp(1, total_lines);
    let end_nl = doc_bytes[..end - 1].iter().filter(|&&b| b == b'\n').count();
    let end_line = (1 + end_nl).clamp(start_line, total_lines);
    Some(LineSpan {
        start_line,
        end_line,
        total_lines,
    })
}

/// Snaps a `[start..end]` byte range outward to UTF-8 code-point boundaries without ever
/// splitting a multi-byte character.
pub fn snap_span_to_utf8_boundaries(doc: &[u8], start: usize, end: usize) -> (usize, usize) {
    let len = doc.len();
    if len == 0 {
        return (0, 0);
    }
    let mut s = start.min(len);
    let mut e = end.min(len).max(s);
    while s > 0 && s < len && (doc[s] & 0xC0) == 0x80 {
        s -= 1;
    }
    while e < len && (doc[e] & 0xC0) == 0x80 {
        e += 1;
    }
    if e < s {
        e = s;
    }
    (s, e)
}

/// Ranked candidate input to cross-session direct-answer pagination.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectPagingCandidate {
    pub session_id: String,
    pub excerpt: String,
    pub score: f32,
    pub z_score: Option<f32>,
    pub date: Option<String>,
    pub line_span: Option<LineSpan>,
}

impl DirectPagingCandidate {
    /// Sets an optional spatial [`LineSpan`] on this candidate.
    pub fn with_line_span(mut self, line_span: Option<LineSpan>) -> Self {
        self.line_span = line_span;
        self
    }
}

/// Eligible, deduplicated candidate selected for Band-1 direct-answer paging.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedDirectCandidate {
    pub source_index: usize,
    pub session_id: String,
    pub excerpt: String,
    pub score: f32,
    pub z_score: f32,
    pub tier: ClosenessTier,
    pub date: Option<String>,
    pub line_span: Option<LineSpan>,
}

/// Telemetry for a single mounted Band-1 direct-answer hop.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectPagingHop {
    pub hop_one_based: usize,
    pub total_hops: usize,
    pub source_index: usize,
    pub session_id: String,
    pub score: f32,
    pub z_score: f32,
    pub tier: ClosenessTier,
    pub header: String,
    pub is_swap: bool,
    pub answer: String,
    pub refused: bool,
    pub op_us: f64,
    pub line_span: Option<LineSpan>,
}

/// Final outcome of `run_direct_paging`.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectPagingOutcome {
    pub answer: String,
    pub answered: bool,
    pub abstained: bool,
    /// 0-based index into `hops` of the first non-refusal hop, if any.
    pub winning_hop: Option<usize>,
    pub hops: Vec<DirectPagingHop>,
}

/// Computes population `(mean, std)` over finite entries using `f64` accumulators.
/// Returns `None` when fewer than 2 finite values exist, all finite values are equal,
/// or variance/std is non-finite or non-positive.
fn finite_mean_std(scores: &[f32]) -> Option<(f64, f64)> {
    let mut count = 0usize;
    let mut sum = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &raw in scores {
        if raw.is_finite() {
            let v = f64::from(raw);
            sum += v;
            count += 1;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if count < 2 || min_v == max_v {
        return None;
    }
    let mean = sum / count as f64;
    if !mean.is_finite() {
        return None;
    }
    let mut var_sum = 0.0f64;
    for &raw in scores {
        if raw.is_finite() {
            let d = f64::from(raw) - mean;
            var_sum += d * d;
        }
    }
    let var = var_sum / count as f64;
    if !var.is_finite() || var <= 0.0 {
        return None;
    }
    let std = var.sqrt();
    if !std.is_finite() || std <= 0.0 {
        return None;
    }
    Some((mean, std))
}

fn z_from_stats(score: f32, stats: Option<(f64, f64)>) -> f32 {
    let Some((mean, std)) = stats else {
        return 0.0;
    };
    if !score.is_finite() {
        return 0.0;
    }
    let z = ((f64::from(score) - mean) / std) as f32;
    if !z.is_finite() || z == 0.0 {
        0.0
    } else {
        z
    }
}

/// Computes corpus-relative z-scores using `f64` accumulators.
/// Non-finite entries are ignored when computing mean/std and mapped to `0.0`.
/// Returns all `0.0` when `scores` is empty, has constant finite values, or `std <= 0.0`.
pub fn compute_z_scores(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let stats = finite_mean_std(scores);
    scores.iter().map(|&s| z_from_stats(s, stats)).collect()
}

/// Selects up to `cfg.max_hops` eligible candidates for direct-answer Band-1 pagination:
/// 1. Uses pre-populated `z_score` if `Some`, otherwise computes corpus-relative `z` from
///    `bank_scores` (or across `candidates` when `bank_scores` is `None`).
/// 2. Applies the natural silence guard (`!z.is_finite() || z <= cfg.min_z` skipped).
/// 3. Sorts deterministically by descending `(z_score, score)` with tie-breaks on
///    `(session_id, source_index)`.
/// 4. Deduplicates by `session_id` (keeping the best viewport per session) when
///    `cfg.dedupe_by_session` is `true`, then caps at `cfg.max_hops`.
pub fn select_direct_candidates(
    candidates: &[DirectPagingCandidate],
    bank_scores: Option<&[f32]>,
    cfg: &DirectPagingConfig,
) -> Vec<SelectedDirectCandidate> {
    let max_hops = cfg.max_hops.min(HARD_MAX_PAGINATE_HOPS);
    if candidates.is_empty() || max_hops == 0 || !cfg.min_z.is_finite() {
        return Vec::new();
    }
    let needs_stats = candidates.iter().any(|c| c.z_score.is_none());
    let fallback_scores;
    let stats = if needs_stats {
        match bank_scores {
            Some(bank) => finite_mean_std(bank),
            None => {
                fallback_scores = candidates.iter().map(|c| c.score).collect::<Vec<_>>();
                finite_mean_std(&fallback_scores)
            }
        }
    } else {
        None
    };

    let mut eligible = Vec::new();
    for (source_index, cand) in candidates.iter().enumerate() {
        let z_score = cand
            .z_score
            .unwrap_or_else(|| z_from_stats(cand.score, stats));
        let Some(tier) = ClosenessTier::from_z(z_score, cfg.min_z) else {
            continue;
        };
        eligible.push(SelectedDirectCandidate {
            source_index,
            session_id: cand.session_id.clone(),
            excerpt: cand.excerpt.clone(),
            score: cand.score,
            z_score,
            tier,
            date: cand.date.clone(),
            line_span: cand.line_span,
        });
    }

    let score_key = |s: f32| if s.is_finite() { s } else { f32::NEG_INFINITY };
    eligible.sort_by(|a, b| {
        b.z_score
            .total_cmp(&a.z_score)
            .then_with(|| score_key(b.score).total_cmp(&score_key(a.score)))
            .then_with(|| a.session_id.cmp(&b.session_id))
            .then_with(|| a.source_index.cmp(&b.source_index))
    });

    if !cfg.dedupe_by_session {
        eligible.truncate(max_hops);
        return eligible;
    }

    let mut seen = HashSet::with_capacity(max_hops.min(eligible.len()));
    let mut selected = Vec::with_capacity(max_hops.min(eligible.len()));
    for cand in eligible {
        let keep = cand.session_id.trim().is_empty() || seen.insert(cand.session_id.clone());
        if keep {
            selected.push(cand);
            if selected.len() >= max_hops {
                break;
            }
        }
    }
    selected
}

fn sanitize_header_date(date: Option<&str>) -> Option<String> {
    let raw = date?.trim();
    if raw.is_empty() {
        return None;
    }
    let cleaned: String = raw
        .chars()
        .filter(|&c| !c.is_control() && c != '[' && c != ']' && c != '|')
        .collect();
    let trimmed = cleaned.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn format_sigma(z_score: f32) -> String {
    let z = if z_score.is_finite() { z_score } else { 0.0 };
    if z.abs() < 0.05 {
        "+0.0σ".into()
    } else if z > 0.0 {
        format!("+{z:.1}σ")
    } else {
        format!("{z:.1}σ")
    }
}

/// Formats a calm lowercase viewport header (or minimal plain header).
/// Omits ` | {date}` cleanly when `date` is `None` or empty.
pub fn format_viewport_header(
    hop_one_based: usize,
    total_hops: usize,
    date: Option<&str>,
    z_score: f32,
    tier: ClosenessTier,
    style: ViewportHeaderStyle,
) -> String {
    format_viewport_header_with_lines(
        hop_one_based,
        total_hops,
        date,
        None,
        z_score,
        tier,
        style,
    )
}

/// Formats a calm lowercase viewport header with optional spatial `lines A-B of N` position.
/// Preserves the exact `#368`/`#369` header string byte-for-byte when `line_span` is `None`.
pub fn format_viewport_header_with_lines(
    hop_one_based: usize,
    total_hops: usize,
    date: Option<&str>,
    line_span: Option<LineSpan>,
    z_score: f32,
    tier: ClosenessTier,
    style: ViewportHeaderStyle,
) -> String {
    let mut parts = vec![format!("excerpt {hop_one_based}/{total_hops}")];
    if let Some(d) = sanitize_header_date(date) {
        parts.push(d);
    }
    if let Some(span) = line_span {
        parts.push(span.format_label());
    }
    if matches!(style, ViewportHeaderStyle::CalmCloseness) {
        let sigma = format_sigma(z_score);
        let match_note = match tier {
            ClosenessTier::Strong => format!("match: strong ({sigma})"),
            ClosenessTier::Moderate => format!("match: moderate ({sigma})"),
            ClosenessTier::Tentative => format!("match: tentative (closest found, {sigma})"),
        };
        parts.push(match_note);
    }
    format!("[{}]", parts.join(" | "))
}

/// Formats a viewport header immediately above its excerpt text.
pub fn format_framed_viewport(
    hop_one_based: usize,
    total_hops: usize,
    date: Option<&str>,
    z_score: f32,
    tier: ClosenessTier,
    style: ViewportHeaderStyle,
    excerpt: &str,
) -> String {
    format_framed_viewport_with_lines(
        hop_one_based,
        total_hops,
        date,
        None,
        z_score,
        tier,
        style,
        excerpt,
    )
}

/// Formats a viewport header (with optional spatial [`LineSpan`]) immediately above its excerpt.
#[allow(clippy::too_many_arguments)]
pub fn format_framed_viewport_with_lines(
    hop_one_based: usize,
    total_hops: usize,
    date: Option<&str>,
    line_span: Option<LineSpan>,
    z_score: f32,
    tier: ClosenessTier,
    style: ViewportHeaderStyle,
    excerpt: &str,
) -> String {
    let header = format_viewport_header_with_lines(
        hop_one_based,
        total_hops,
        date,
        line_span,
        z_score,
        tier,
        style,
    );
    format!("{header}\n{}", excerpt.trim_end())
}

/// Strict refusal detector for direct-answer Band-1 pagination.
///
/// Strips any completed `<think>...</think>` prefix, trims Unicode whitespace and trailing
/// `.`/`!`, collapses internal Unicode whitespace, lowercases, and matches strictly against
/// known standalone abstention phrasings (such as `"unknown"`, `"not present"`,
/// `"not mentioned"`, `"not provided"`, `"cannot determine"`, `"no information"`,
/// `"doesn't mention"`, `"does not contain"`, and close short variants) as the full
/// normalized answer. Sentences that supply concrete answers or extra clauses such as
/// `"The unknown port is 8080"` or `"The value is not present in the excerpt."` return `false`.
pub fn is_refusal_answer(text: &str) -> bool {
    let answer = text
        .rsplit_once("</think>")
        .map_or(text, |(_, tail)| tail);
    let mut trimmed = answer.trim_matches(char::is_whitespace);
    loop {
        let next = trimmed
            .trim_end_matches(['.', '!'])
            .trim_end_matches(char::is_whitespace);
        if next.len() == trimmed.len() {
            break;
        }
        trimmed = next;
    }
    let mut normalized = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space && !normalized.is_empty() {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.extend(ch.to_lowercase());
            prev_space = false;
        }
    }
    let normalized = normalized
        .strip_prefix("sorry, ")
        .or_else(|| normalized.strip_prefix("unfortunately, "))
        .unwrap_or(normalized.as_str());
    let normalized = normalized.replace('\u{2019}', "'");
    matches!(
        normalized.as_str(),
        "unknown"
            | "not present"
            | "not mentioned"
            | "not provided"
            | "not found"
            | "not stated"
            | "not specified"
            | "not available"
            | "n/a"
            | "no information"
            | "no information available"
            | "no information provided"
            | "no information found"
            | "no mention"
            | "cannot determine"
            | "can't determine"
            | "cannot be determined"
            | "unable to determine"
            | "cannot determine from the excerpt"
            | "can't determine from the excerpt"
            | "cannot determine from the provided text"
            | "cannot determine from the context"
            | "doesn't mention"
            | "does not mention"
            | "doesn't mention it"
            | "does not mention it"
            | "doesn't contain"
            | "does not contain"
            | "doesn't contain it"
            | "does not contain it"
            | "doesn't contain the answer"
            | "does not contain the answer"
            | "the excerpt doesn't mention it"
            | "the excerpt does not mention it"
            | "the excerpt doesn't contain it"
            | "the excerpt does not contain it"
            | "the excerpt doesn't contain the answer"
            | "the excerpt does not contain the answer"
            | "the provided text does not mention it"
            | "the provided text doesn't mention it"
            | "the provided text does not contain it"
            | "the provided text doesn't contain it"
            | "not in the excerpt"
            | "not in excerpt"
            | "not in the context"
            | "not in the provided text"
            | "not in the record"
            | "i don't know"
            | "i do not know"
    )
}

/// Executes 3-hop cross-session (`S1 -> S2 -> S3`) direct-answer Band-1 pagination.
///
/// - Mounts Hop `0` fresh (`is_swap = false`) and subsequent hops as swaps (`is_swap = true`).
/// - Stops on the first non-refusal answer (`!is_refusal_answer(&completion)`).
/// - When `0` candidates pass the `z > min_z` silence guard, abstains immediately with `0` calls
///   to `mount_and_answer`.
/// - Propagates any backend error from `mount_and_answer` fail-closed.
pub fn run_direct_paging<F, E>(
    candidates: &[DirectPagingCandidate],
    bank_scores: Option<&[f32]>,
    cfg: &DirectPagingConfig,
    mut mount_and_answer: F,
) -> std::result::Result<DirectPagingOutcome, E>
where
    F: FnMut(usize, bool, &str, &SelectedDirectCandidate) -> std::result::Result<(String, f64), E>,
{
    let selected = select_direct_candidates(candidates, bank_scores, cfg);
    if selected.is_empty() {
        return Ok(DirectPagingOutcome {
            answer: String::new(),
            answered: false,
            abstained: true,
            winning_hop: None,
            hops: Vec::new(),
        });
    }

    let total_hops = selected.len();
    let mut hops = Vec::with_capacity(total_hops);
    let mut last_answer = String::new();

    for (hop_idx, cand) in selected.iter().enumerate() {
        let is_swap = hop_idx > 0;
        let hop_one_based = hop_idx + 1;
        let header = format_viewport_header_with_lines(
            hop_one_based,
            total_hops,
            cand.date.as_deref(),
            cand.line_span,
            cand.z_score,
            cand.tier,
            cfg.header_style,
        );
        let framed = format_framed_viewport_with_lines(
            hop_one_based,
            total_hops,
            cand.date.as_deref(),
            cand.line_span,
            cand.z_score,
            cand.tier,
            cfg.header_style,
            &cand.excerpt,
        );
        let (raw_answer, op_us) = mount_and_answer(hop_idx, is_swap, &framed, cand)?;
        let refused = is_refusal_answer(&raw_answer);
        hops.push(DirectPagingHop {
            hop_one_based,
            total_hops,
            source_index: cand.source_index,
            session_id: cand.session_id.clone(),
            score: cand.score,
            z_score: cand.z_score,
            tier: cand.tier,
            header,
            is_swap,
            answer: raw_answer.clone(),
            refused,
            op_us,
            line_span: cand.line_span,
        });
        if !refused {
            return Ok(DirectPagingOutcome {
                answer: raw_answer,
                answered: true,
                abstained: false,
                winning_hop: Some(hop_idx),
                hops,
            });
        }
        last_answer = raw_answer;
    }

    Ok(DirectPagingOutcome {
        answer: last_answer,
        answered: false,
        // Distinguish exhausted multi-hop refusal (`abstained: false`, `hops.len() > 0`)
        // from the 0-mount silence guard (`abstained: true`, `hops.is_empty()`).
        abstained: false,
        winning_hop: None,
        hops,
    })
}

// ============================================================================
// Item #372: Tabbed Viewport Bookmarks (ViewportTabSet)
// ============================================================================

/// Default maximum open tabs retained in [`ViewportTabSet`] before LRU eviction.
pub const DEFAULT_MAX_VIEWPORT_TABS: usize = 32;
/// Default maximum entries retained on the back-navigation stack.
pub const DEFAULT_MAX_TAB_HISTORY: usize = 64;

/// Bookmarked viewport cursor for a single session/document tab.
/// Maintains `byte_start <= byte_end <= doc_len` and `window_bytes >= 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct TabCursor {
    pub session_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub doc_len: usize,
    pub window_bytes: usize,
    pub line_span: Option<LineSpan>,
    pub date: Option<String>,
    pub label: Option<String>,
    pub last_z_score: Option<f32>,
}

impl TabCursor {
    fn normalized(mut self) -> Self {
        self.byte_end = self.byte_end.min(self.doc_len);
        self.byte_start = self.byte_start.min(self.byte_end);
        self.window_bytes = self.window_bytes.max(1);
        self
    }
}

/// Deterministic, bounded tabbed cursor manager storing per-session viewport bookmarks
/// with zero VRAM overhead for inactive tabs.
#[derive(Debug, Clone)]
pub struct ViewportTabSet {
    tabs: Vec<TabCursor>,
    lru: Vec<String>,
    active: Option<String>,
    history: Vec<String>,
    max_tabs: usize,
    max_history: usize,
}

impl Default for ViewportTabSet {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_VIEWPORT_TABS, DEFAULT_MAX_TAB_HISTORY)
    }
}

impl ViewportTabSet {
    /// Creates a new tab set with default capacity (`32` tabs, `64` history entries).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new tab set with bounded tab capacity (`>= 1`) and history depth.
    pub fn with_capacity(max_tabs: usize, max_history: usize) -> Self {
        Self {
            tabs: Vec::new(),
            lru: Vec::new(),
            active: None,
            history: Vec::new(),
            max_tabs: max_tabs.max(1),
            max_history,
        }
    }

    /// Opens a new tab (or updates an existing tab's cursor) and focuses it.
    /// Pushes the previous active tab onto the back stack when switching sessions,
    /// and evicts the least-recently-used inactive tab when exceeding `max_tabs`.
    pub fn open_or_focus(&mut self, cursor: TabCursor) -> &TabCursor {
        let cursor = cursor.normalized();
        let id = cursor.session_id.clone();
        if let Some(prev) = self.active.clone() {
            if prev != id {
                self.push_history(prev);
            }
        }
        if let Some(pos) = self.tabs.iter().position(|t| t.session_id == id) {
            self.tabs[pos] = cursor;
        } else {
            while self.tabs.len() >= self.max_tabs {
                if !self.evict_one_lru() {
                    break;
                }
            }
            self.tabs.push(cursor);
        }
        self.active = Some(id.clone());
        self.touch_lru(&id);
        let idx = self
            .tabs
            .iter()
            .position(|t| t.session_id == id)
            .unwrap_or(0);
        &self.tabs[idx]
    }

    /// Alias for [`Self::open_or_focus`].
    pub fn focus_tab(&mut self, cursor: TabCursor) -> &TabCursor {
        self.open_or_focus(cursor)
    }

    /// Switches focus directly to an existing tab's saved bookmark without resetting its cursor.
    /// Returns `None` if `session_id` is not currently open.
    pub fn switch_tab(&mut self, session_id: &str) -> Option<&TabCursor> {
        let pos = self.tabs.iter().position(|t| t.session_id == session_id)?;
        let id = self.tabs[pos].session_id.clone();
        if let Some(prev) = self.active.clone() {
            if prev != id {
                self.push_history(prev);
            }
        }
        self.active = Some(id.clone());
        self.touch_lru(&id);
        self.tabs.get(pos)
    }

    /// Alias for [`Self::switch_tab`].
    pub fn focus_existing(&mut self, session_id: &str) -> Option<&TabCursor> {
        self.switch_tab(session_id)
    }

    /// Slides the active tab's viewport upward by `step_bytes.unwrap_or(window_bytes / 2).max(1)`,
    /// clamping at byte `0` while preserving `window_bytes` width where `doc_len >= window_bytes`.
    /// Returns `None` when no tab is active or the active tab is already pinned at byte `0`.
    pub fn pan_up(&mut self, step_bytes: Option<usize>) -> Option<&TabCursor> {
        let active_id = self.active.as_deref()?;
        let pos = self.tabs.iter().position(|t| t.session_id == active_id)?;
        let tab = &mut self.tabs[pos];
        if tab.byte_start == 0 {
            return None;
        }
        let step = step_bytes.unwrap_or(tab.window_bytes / 2).max(1);
        let width = tab.window_bytes.min(tab.doc_len);
        let new_start = tab.byte_start.saturating_sub(step);
        let new_end = new_start
            .saturating_add(width)
            .min(tab.doc_len)
            .min(tab.byte_end);
        if new_start == tab.byte_start && new_end == tab.byte_end {
            return None;
        }
        tab.byte_start = new_start;
        tab.byte_end = new_end;
        Some(&self.tabs[pos])
    }

    /// Slides the active tab's viewport downward by `step_bytes.unwrap_or(window_bytes / 2).max(1)`,
    /// clamping at `doc_len` while preserving `window_bytes` width where `doc_len >= window_bytes`
    /// and never retreating `byte_start` backwards (`R3-L1` monotonicity).
    /// Returns `None` when no tab is active or the active tab is already pinned at `doc_len`.
    pub fn pan_down(&mut self, step_bytes: Option<usize>) -> Option<&TabCursor> {
        let active_id = self.active.as_deref()?;
        let pos = self.tabs.iter().position(|t| t.session_id == active_id)?;
        let tab = &mut self.tabs[pos];
        if tab.byte_end >= tab.doc_len {
            return None;
        }
        let step = step_bytes.unwrap_or(tab.window_bytes / 2).max(1);
        let width = tab.window_bytes.min(tab.doc_len);
        let new_end = tab.byte_end.saturating_add(step).min(tab.doc_len);
        let new_start = new_end.saturating_sub(width).max(tab.byte_start);
        if new_start == tab.byte_start && new_end == tab.byte_end {
            return None;
        }
        tab.byte_start = new_start;
        tab.byte_end = new_end;
        Some(&self.tabs[pos])
    }

    /// Updates the active tab's byte span (e.g. after UTF-8 boundary snapping) and optional [`LineSpan`].
    pub fn update_active_span(
        &mut self,
        byte_start: usize,
        byte_end: usize,
        line_span: Option<LineSpan>,
    ) -> Option<&TabCursor> {
        let active_id = self.active.as_deref()?;
        let pos = self.tabs.iter().position(|t| t.session_id == active_id)?;
        let tab = &mut self.tabs[pos];
        tab.byte_end = byte_end.min(tab.doc_len);
        tab.byte_start = byte_start.min(tab.byte_end);
        tab.line_span = line_span;
        Some(&self.tabs[pos])
    }

    /// Updates the active tab's document length, byte span, window size, and optional [`LineSpan`]
    /// after an in-place source edit.
    pub fn update_active_document(
        &mut self,
        doc_len: usize,
        byte_start: usize,
        byte_end: usize,
        window_bytes: usize,
        line_span: Option<LineSpan>,
    ) -> Option<&TabCursor> {
        let active_id = self.active.as_deref()?;
        let pos = self.tabs.iter().position(|t| t.session_id == active_id)?;
        let tab = &mut self.tabs[pos];
        tab.doc_len = doc_len;
        tab.byte_end = byte_end.min(doc_len);
        tab.byte_start = byte_start.min(tab.byte_end);
        tab.window_bytes = window_bytes.max(1);
        tab.line_span = line_span;
        Some(&self.tabs[pos])
    }

    /// Pops the most recent live prior tab from the back stack and restores its exact bookmark.
    pub fn back_tab(&mut self) -> Option<&TabCursor> {
        while let Some(prev_id) = self.history.pop() {
            if self.active.as_deref() == Some(prev_id.as_str()) {
                continue;
            }
            if let Some(pos) = self.tabs.iter().position(|t| t.session_id == prev_id) {
                let id = self.tabs[pos].session_id.clone();
                self.active = Some(id.clone());
                self.touch_lru(&id);
                return self.tabs.get(pos);
            }
        }
        None
    }

    /// Closes `session_id`, removes dangling history references, and falls back to
    /// [`Self::back_tab`] (or `None`) when closing the active tab.
    pub fn close_tab(&mut self, session_id: &str) -> bool {
        let Some(pos) = self.tabs.iter().position(|t| t.session_id == session_id) else {
            return false;
        };
        self.tabs.remove(pos);
        self.lru.retain(|id| id != session_id);
        self.history.retain(|id| id != session_id);
        if self.active.as_deref() == Some(session_id) {
            self.active = None;
            let _ = self.back_tab();
        }
        true
    }

    /// Returns the currently active tab cursor, if any.
    pub fn active(&self) -> Option<&TabCursor> {
        let active_id = self.active.as_deref()?;
        self.tabs.iter().find(|t| t.session_id == active_id)
    }

    /// Returns all open tabs in deterministic order.
    pub fn tabs(&self) -> Vec<&TabCursor> {
        self.tabs.iter().collect()
    }

    pub fn len(&self) -> usize {
        self.tabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tabs.is_empty()
    }

    /// Removes all open tabs, LRU entries, and back-navigation history.
    pub fn clear(&mut self) {
        self.tabs.clear();
        self.lru.clear();
        self.active = None;
        self.history.clear();
    }

    fn push_history(&mut self, id: String) {
        if self.max_history == 0 {
            return;
        }
        if self.history.last().is_some_and(|last| last == &id) {
            return;
        }
        if self.history.len() >= self.max_history {
            let overflow = self.history.len() - self.max_history + 1;
            self.history.drain(..overflow);
        }
        self.history.push(id);
    }

    fn touch_lru(&mut self, id: &str) {
        self.lru.retain(|existing| existing != id);
        self.lru.push(id.to_owned());
    }

    fn evict_one_lru(&mut self) -> bool {
        let victim_idx = self
            .lru
            .iter()
            .position(|id| self.active.as_deref() != Some(id.as_str()))
            .or_else(|| (self.max_tabs == 1 && !self.lru.is_empty()).then_some(0));
        let Some(victim_idx) = victim_idx else {
            return false;
        };
        let victim = self.lru.remove(victim_idx);
        self.tabs.retain(|t| t.session_id != victim);
        self.history.retain(|id| id != &victim);
        true
    }
}
