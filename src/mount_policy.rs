// SPDX-License-Identifier: MIT
//! Diversity scheduling over ranked, verified page spans.
use crate::engine::{DiffPageEntry, ProtectedPages};
use crate::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NearDupAction {
    #[default]
    DemoteOptical,
    SwapMmr,
    OpticalDiff,
}
#[derive(Debug, Clone, Copy)]
pub struct MountPolicyConfig {
    pub near_dup_jaccard_threshold: f32,
    pub near_dup_cos_threshold: f32,
    pub near_dup_cos_min_jaccard: f32,
    pub near_dup_action: NearDupAction,
    pub max_sharp_slots: usize,
    pub mmr_lambda: f32,
}
impl Default for MountPolicyConfig {
    fn default() -> Self {
        Self {
            near_dup_jaccard_threshold: 0.8,
            near_dup_cos_threshold: 0.94,
            near_dup_cos_min_jaccard: 0.55,
            near_dup_action: NearDupAction::DemoteOptical,
            max_sharp_slots: 2,
            mmr_lambda: 0.7,
        }
    }
}
impl MountPolicyConfig {
    pub fn validate(&self) -> Result<()> {
        if [
            self.near_dup_jaccard_threshold,
            self.near_dup_cos_min_jaccard,
            self.mmr_lambda,
        ]
        .iter()
        .any(|x| !(0.0..=1.0).contains(x))
            || !(-1.0..=1.0).contains(&self.near_dup_cos_threshold)
        {
            return Err(Error::InvalidArg("invalid mount policy threshold".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountAction {
    MountedSharp,
    DemotedBokeh,
    DemotedNopeDimmer,
    SwappedForDiversity,
    MountedOpticalDiff,
    BlockedByEpistemicVoid,
    Offstage,
}
#[derive(Debug, Clone)]
pub struct MountDecision {
    pub pointer_id: PointerId,
    pub compared_to: Option<PointerId>,
    pub action: MountAction,
    pub lexical_jaccard: f32,
    pub vector_cos: Option<f32>,
    pub optical_focus: Option<OpticalFocus>,
    pub reason: &'static str,
}
#[derive(Debug, Default, Clone)]
pub struct MountPlan {
    pub decisions: Vec<MountDecision>,
    pub diffs: Vec<OpticalDiff>,
    pub void_signal: Option<EpistemicVoidSignal>,
    pub void_gated: bool,
    /// True when an advisory or blocking threshold was crossed.
    pub threshold_crossed: bool,
    pub abstention: Option<String>,
}
#[derive(Debug, Clone, Default)]
pub struct RecallMountOptions {
    pub policy: MountPolicyConfig,
    pub void_gate: VoidGatePolicy,
    pub diff: DiffConfig,
    /// Explicit earlier and updated pointers for sources outside registered lineage.
    pub revision_pairs: Vec<(PointerId, PointerId)>,
    pub capture_query_wsig: bool,
    /// Optional page projections from WpkBasis::project_f16 paired with their spine identifier.
    pub wpk_projections: HashMap<PointerId, (String, Vec<u16>)>,
}
pub struct MountGeneration {
    pub plan: MountPlan,
    pub text: String,
    pub generation: Option<fovea_kv::GenResult>,
}

/// Prepare once per candidate. The scheduler itself needs no source I/O.
pub struct MountCandidate<'a> {
    rec: &'a PointerRecord,
    score: f32,
    terms: HashSet<String>,
    wpk: Option<(&'a str, &'a [u16])>,
}
impl<'a> MountCandidate<'a> {
    pub fn new(rec: &'a PointerRecord, score: f32, text: &str) -> Self {
        Self {
            rec,
            score,
            wpk: None,
            terms: text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .map(str::to_lowercase)
                .collect(),
        }
    }
    pub fn with_wpk(mut self, spine: &'a str, projected: &'a [u16]) -> Result<Self> {
        crate::wpk::validate_spine(spine)?;
        cosine_f16(projected, projected)?;
        self.wpk = Some((spine, projected));
        Ok(self)
    }
    fn overlap(&self, other: &Self) -> (f32, Option<f32>) {
        let common = self.terms.intersection(&other.terms).count();
        let union = self.terms.len() + other.terms.len() - common;
        let jac = common as f32 / union.max(1) as f32;
        if let (Some((left, a)), Some((right, b))) = (self.wpk, other.wpk) {
            if left == right && a.len() == b.len() {
                return (jac, cosine_f16(a, b).ok());
            }
        }
        let cos = (self.rec.jepa_source_tag != JepaSourceTag::TextSketch512
            && self.rec.jepa_source_tag == other.rec.jepa_source_tag
            && self.rec.projector_fp == other.rec.projector_fp)
            .then(|| jepa512_cosine(&self.rec.jepa_512, &other.rec.jepa_512));
        (jac, cos)
    }
}
impl MountDecision {
    fn new(id: PointerId) -> Self {
        Self {
            pointer_id: id,
            compared_to: None,
            action: MountAction::Offstage,
            lexical_jaccard: 0.,
            vector_cos: None,
            optical_focus: None,
            reason: "Foreground slots filled",
        }
    }
    fn set(&mut self, action: MountAction, focus: Option<OpticalFocus>, reason: &'static str) {
        self.action = action;
        self.optical_focus = focus;
        self.reason = reason;
    }
}
/// Candidates are supplied in relevance order. MMR uses min-max normalized relevance.
pub fn plan_mounts(
    rows: &[MountCandidate<'_>],
    cfg: MountPolicyConfig,
    dim: Option<OpticalFocus>,
    slots: usize,
) -> Result<MountPlan> {
    use MountAction::*;
    let mut ids = HashSet::new();
    cfg.validate()?;
    if rows
        .iter()
        .any(|r| !r.score.is_finite() || !ids.insert(r.rec.pointer_id))
    {
        return Err(Error::InvalidArg(
            "invalid mount candidates or thresholds".into(),
        ));
    }
    let mut decisions: Vec<_> = rows
        .iter()
        .map(|r| MountDecision::new(r.rec.pointer_id))
        .collect();
    let mut available = vec![true; rows.len()];
    let mut penalties = vec![0.0f32; rows.len()];
    let mut diff_anchors = HashSet::new();
    let lo = rows.iter().map(|r| r.score).fold(f32::INFINITY, f32::min);
    let hi = rows
        .iter()
        .map(|r| r.score)
        .fold(f32::NEG_INFINITY, f32::max);
    for step in 0..slots.min(cfg.max_sharp_slots) {
        let mut best = None;
        let mut best_score = f32::NEG_INFINITY;
        for (i, row) in rows.iter().enumerate().filter(|(i, _)| available[*i]) {
            let relevance = if hi > lo {
                ((row.score as f64 - lo as f64) / (hi as f64 - lo as f64)) as f32
            } else {
                1.
            };
            let score = cfg.mmr_lambda * relevance - (1. - cfg.mmr_lambda) * penalties[i];
            if best.is_none() || score > best_score {
                best = Some(i);
                best_score = score;
            }
            if step == 0 || cfg.near_dup_action != NearDupAction::SwapMmr {
                break;
            }
        }
        let Some(i) = best else { break };
        available[i] = false;
        decisions[i].set(
            MountedSharp,
            Some(OpticalFocus::Sharp),
            "Selected foreground evidence",
        );
        for j in 0..rows.len() {
            if !available[j] {
                continue;
            }
            let (jac, cos) = rows[j].overlap(&rows[i]);
            let dup = jac >= cfg.near_dup_jaccard_threshold
                || (jac >= cfg.near_dup_cos_min_jaccard
                    && cos.is_some_and(|c| c >= cfg.near_dup_cos_threshold));
            let penalty = jac.max(cos.unwrap_or_default() * jac.sqrt());
            if dup || decisions[j].compared_to.is_none() || penalty > penalties[j] {
                decisions[j].compared_to = Some(rows[i].rec.pointer_id);
                decisions[j].lexical_jaccard = jac;
                decisions[j].vector_cos = cos;
                penalties[j] = penalty;
            }
            if !dup {
                continue;
            }
            available[j] = false;
            match cfg.near_dup_action {
                NearDupAction::OpticalDiff if diff_anchors.insert(i) => {
                    decisions[i].set(Offstage, None, "Represented by the diff viewport");
                    decisions[j].set(
                        MountedOpticalDiff,
                        Some(OpticalFocus::Sharp),
                        "One viewport compares both passages",
                    );
                }
                NearDupAction::SwapMmr => decisions[j].set(
                    SwappedForDiversity,
                    None,
                    "Excluded from MMR selection as a near duplicate",
                ),
                NearDupAction::DemoteOptical => match dim {
                    Some(OpticalFocus::RopeBokeh(_)) => {
                        decisions[j].set(DemotedBokeh, dim, "Near duplicate in calibrated bokeh")
                    }
                    Some(OpticalFocus::NopeDimmer(_)) => decisions[j].set(
                        DemotedNopeDimmer,
                        dim,
                        "Near duplicate with reduced attention",
                    ),
                    _ => decisions[j].set(Offstage, None, "No secondary focus available"),
                },
                _ => decisions[j].set(Offstage, None, "Twin already represented by diff"),
            }
        }
    }
    let foreground = decisions
        .iter()
        .filter(|d| d.optical_focus == Some(OpticalFocus::Sharp))
        .count();
    for d in decisions
        .iter_mut()
        .filter(|d| matches!(d.action, DemotedBokeh | DemotedNopeDimmer))
        .skip(slots.saturating_sub(foreground))
    {
        d.set(Offstage, None, "Foreground pages need the remaining slots");
    }
    Ok(MountPlan {
        decisions,
        ..Default::default()
    })
}

impl<B: FoveaBackend> AnamnesisV2Engine<B> {
    fn policy_record(&self, id: PointerId) -> Result<&PointerRecord> {
        self.index()
            .get(&id)
            .filter(|r| crate::bm25::active(r))
            .ok_or_else(|| Error::NotFound(id.to_hex()))
    }
    fn diff_source(&self, id: PointerId) -> Result<(String, String)> {
        let rec = self.policy_record(id)?;
        let name = match &rec.source {
            SourceRef::LocalFile { rel_path, .. }
            | SourceRef::EphemeralArtifact { rel_path, .. } => rel_path.clone(),
            SourceRef::GitBlob {
                rel_path, git_sha, ..
            } => format!("{rel_path} revision {git_sha}"),
            SourceRef::StateDbTurn { turn_id, .. } => format!("conversation turn {turn_id}"),
        };
        Ok((
            name,
            String::from_utf8_lossy(&crate::bm25::verified_span(rec, self.policy())?).into_owned(),
        ))
    }
    fn encode_diff(
        &mut self,
        a: PointerId,
        b: PointerId,
        cfg: DiffConfig,
        ordered: bool,
        protected: &mut ProtectedPages,
    ) -> Result<OpticalDiff> {
        let (an, at) = self.diff_source(a)?;
        let (bn, bt) = self.diff_source(b)?;
        let diff = crate::optical_diff::render(&an, &at, &bn, &bt, cfg, ordered);
        let tokens = self.fovea.tokenize(&diff.text, false)?.len() as u32;
        self.ensure_hot_capacity(tokens, protected)?;
        let label = format!("diff_{}", self.next_diff_seq);
        self.next_diff_seq = self
            .next_diff_seq
            .checked_add(1)
            .ok_or(Error::ArithmeticOverflow("diff page sequence"))?;
        self.fovea.pool_encode_page(&label, &diff.text)?;
        protected.diffs.insert(label.clone());
        self.diff_pages.push(DiffPageEntry {
            label: label.clone(),
            sources: (a, b),
        });
        self.fovea.focus(&label, OpticalFocus::Sharp)?;
        Ok(diff)
    }
    /// Replace the current viewport with a single ordered comparison.
    pub fn mount_optical_diff(
        &mut self,
        earlier: PointerId,
        updated: PointerId,
        cfg: DiffConfig,
    ) -> Result<OpticalDiff> {
        self.unmount_all_hot()?;
        let result = self.encode_diff(earlier, updated, cfg, true, &mut ProtectedPages::default());
        if result.is_err() {
            self.unmount_all_hot()?;
        }
        result
    }
    /// Show the diff beside the complete updated page in a second foreground slot.
    pub fn mount_diff_sandwich(
        &mut self,
        earlier: PointerId,
        updated: PointerId,
        cfg: DiffConfig,
    ) -> Result<(OpticalDiff, RecallOutcome)> {
        self.unmount_all_hot()?;
        let mut protected = ProtectedPages::default();
        let result = self
            .encode_diff(earlier, updated, cfg, true, &mut protected)
            .and_then(|diff| {
                self.recall_protected(updated, MountMode::Sharp, 0, &mut protected)
                    .map(|latest| (diff, latest))
            });
        match result {
            Ok(pair) => Ok(pair),
            Err(e) => {
                self.unmount_all_hot()?;
                Err(e)
            }
        }
    }

    fn apply_policy(
        &mut self,
        ranked: &[SearchHit],
        opts: &RecallMountOptions,
    ) -> Result<MountPlan> {
        let mut rows = Vec::with_capacity(ranked.len());
        for hit in ranked {
            let rec = self.policy_record(hit.pointer_id)?;
            let bytes = crate::bm25::verified_span(rec, self.policy())?;
            let mut candidate =
                MountCandidate::new(rec, hit.hybrid_score, &String::from_utf8_lossy(&bytes));
            if let Some((spine, vector)) = opts.wpk_projections.get(&hit.pointer_id) {
                candidate = candidate.with_wpk(spine, vector)?;
            }
            rows.push(candidate);
        }
        let caps = self.fovea.capabilities();
        let dim = if caps.rope_bokeh
            && self.fovea.arch_info()?.rope_bokeh_supported
            && self.bokeh_delta() > 0
        {
            Some(OpticalFocus::RopeBokeh(self.bokeh_delta() as u32))
        } else if caps.nope_dimmer {
            Some(OpticalFocus::NopeDimmer(1.))
        } else {
            None
        };
        let backend_slots = self.fovea.pool_stats()?.slots_max;
        let slots = self.hot_slot_limit(backend_slots);
        let mut plan = plan_mounts(&rows, opts.policy, dim, slots as usize)?;
        self.unmount_all_hot()?;
        if let Err(error) = self.mount_decisions(&mut plan, opts) {
            self.unmount_all_hot()?;
            return Err(error);
        }
        Ok(plan)
    }

    fn mount_decisions(&mut self, plan: &mut MountPlan, opts: &RecallMountOptions) -> Result<()> {
        let mut protected = ProtectedPages::default();
        let mut order: Vec<_> = plan.decisions.iter_mut().collect();
        order.sort_by_key(|d| d.optical_focus != Some(OpticalFocus::Sharp));
        for d in order {
            let id = d.pointer_id;
            match (d.action, d.optical_focus) {
                (MountAction::MountedOpticalDiff, _) => {
                    let peer = d
                        .compared_to
                        .ok_or_else(|| Error::InvalidArg("missing diff peer".into()))?;
                    let (a, b, ordered) = if opts.revision_pairs.contains(&(id, peer))
                        || self.index.lineage.supersedes(peer, id)
                    {
                        (id, peer, true)
                    } else {
                        (
                            peer,
                            id,
                            opts.revision_pairs.contains(&(peer, id))
                                || self.index.lineage.supersedes(id, peer),
                        )
                    };
                    plan.diffs
                        .push(self.encode_diff(a, b, opts.diff, ordered, &mut protected)?);
                }
                (_, Some(OpticalFocus::Sharp)) => {
                    self.recall_protected(id, MountMode::Sharp, 0, &mut protected)?;
                }
                (_, Some(OpticalFocus::RopeBokeh(delta))) => {
                    match self.recall_protected(id, MountMode::Bokeh, delta as i32, &mut protected)
                    {
                        Ok(_) => (),
                        Err(Error::Fovea(e)) if e.status == fovea_kv::Status::CtxFull => {
                            protected.pointers.remove(&id);
                            d.set(
                                MountAction::Offstage,
                                None,
                                "Insufficient context for the calibrated bokeh offset",
                            );
                        }
                        Err(e) => return Err(e),
                    }
                }
                (_, Some(OpticalFocus::NopeDimmer(beta))) => {
                    self.recall_with_focus(id, MountMode::Sharp, 0, Some(beta), &mut protected)?;
                }
                _ => (),
            }
        }
        Ok(())
    }
    pub fn plan_and_mount(
        &mut self,
        ranked: &[SearchHit],
        cfg: MountPolicyConfig,
    ) -> Result<MountPlan> {
        self.apply_policy(
            ranked,
            &RecallMountOptions {
                policy: cfg,
                ..Default::default()
            },
        )
    }
    pub fn plan_and_mount_with_void(
        &mut self,
        query: &str,
        depth: usize,
        opts: &RecallMountOptions,
    ) -> Result<MountPlan> {
        opts.policy.validate()?;
        let threshold = match &opts.void_gate {
            VoidGatePolicy::Off => None,
            VoidGatePolicy::Advisory { threshold }
            | VoidGatePolicy::AbstainOnVoid { threshold, .. } => Some(*threshold),
        };
        if threshold.is_some_and(|t| !t.is_finite()) || depth == 0 {
            return Err(Error::InvalidArg(
                "invalid evidence threshold or search depth".into(),
            ));
        }
        let (ranked, signal): (Vec<SearchHit>, _) = if threshold.is_some() {
            let projection = self.capture_projection(query, opts.capture_query_wsig)?;
            let (mut hits, mut sig) =
                self.index
                    .hybrid_with_void(query, projection.as_ref(), depth)?;
            // A sibling can win the lexical tie when punctuation splits a catalog
            // number. Check the candidate pool before committing to that winner.
            if crate::void::compound_ids(query).next().is_some() {
                let mut best = None;
                for (i, hit) in hits.iter().enumerate() {
                    let evidence = sig.verify_compounds(
                        query,
                        &self.index,
                        hit.hit.pointer_id,
                        self.policy(),
                        None,
                    )?;
                    if best.is_none_or(|(_, prev): (_, EpistemicVoidSignal)| {
                        evidence.presence_score > prev.presence_score
                    }) {
                        best = Some((i, evidence));
                    }
                }
                if let Some((i, evidence)) = best {
                    hits[..=i].rotate_right(1);
                    sig = evidence;
                }
            }
            (hits.into_iter().map(|h| h.result.hit).collect(), Some(sig))
        } else {
            (
                self.search_saturated(query, opts.capture_query_wsig, Default::default(), depth)?
                    .into_iter()
                    .map(|h| h.hit)
                    .collect(),
                None,
            )
        };
        if let (
            Some(s),
            VoidGatePolicy::AbstainOnVoid {
                threshold,
                abstain_text,
            },
        ) = (signal, &opts.void_gate)
        {
            if s.is_likely_void(*threshold) {
                self.unmount_all_hot()?;
                let decisions = ranked
                    .iter()
                    .map(|h| {
                        let mut d = MountDecision::new(h.pointer_id);
                        d.set(
                            MountAction::BlockedByEpistemicVoid,
                            None,
                            "Insufficient verified evidence for this query",
                        );
                        d
                    })
                    .collect();
                return Ok(MountPlan {
                    decisions,
                    void_signal: signal,
                    void_gated: true,
                    threshold_crossed: true,
                    abstention: Some(abstain_text.clone()),
                    ..Default::default()
                });
            }
        }
        let mut plan = self.apply_policy(&ranked, opts)?;
        plan.void_signal = signal;
        plan.threshold_crossed = signal
            .zip(threshold)
            .is_some_and(|(s, t)| s.is_likely_void(t));
        Ok(plan)
    }
    pub fn generate_with_mount_policy(
        &mut self,
        query: &str,
        prompt: &str,
        depth: usize,
        opts: &RecallMountOptions,
        gen: &fovea_kv::GenConfig,
    ) -> Result<MountGeneration> {
        let plan = self.plan_and_mount_with_void(query, depth, opts)?;
        if let Some(text) = plan.abstention.clone() {
            return Ok(MountGeneration {
                plan,
                text,
                generation: None,
            });
        }
        let (generation, _) = self.generate_and_reinforce(prompt, gen)?;
        Ok(MountGeneration {
            text: generation.text.clone(),
            generation: Some(generation),
            plan,
        })
    }
}
