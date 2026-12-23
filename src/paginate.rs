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
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PaginatePolicy {
    Off,
    Auto {
        max_hops: usize,
        cold_gaze_threshold: f32,
        prefer_adjacent_on_seam: bool,
    },
}

impl Default for PaginatePolicy {
    fn default() -> Self {
        Self::Off
    }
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
