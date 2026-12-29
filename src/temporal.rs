// SPDX-License-Identifier: MIT
//! Explicit, in-memory metadata. Replaying revisions leaves ANMP bytes unchanged.
use crate::{AnamnesisEngine, Error, MountMode, PointerId, PointerIndex, RecallOutcome, Result};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Revision {
    pub lineage_id: String,
    pub supersedes: Option<PointerId>,
    pub captured_at_ns: u64,
}

#[derive(Debug, Default, Clone)]
pub struct TemporalLineage {
    revisions: BTreeMap<PointerId, Revision>,
    tips: BTreeMap<String, PointerId>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SupersessionPlan {
    pub sharp: Vec<PointerId>,
    pub bokeh: Vec<PointerId>,
    pub offstage_superseded: Vec<PointerId>,
}

impl TemporalLineage {
    /// Walk explicit revision edges to establish provenance independent of ranking.
    pub(crate) fn supersedes(&self, updated: PointerId, earlier: PointerId) -> bool {
        let mut parent = self.revisions.get(&updated).and_then(|r| r.supersedes);
        while let Some(id) = parent {
            if id == earlier { return true; }
            parent = self.revisions.get(&id).and_then(|r| r.supersedes);
        }
        false
    }

    /// Append only at a tip. No missing parents, rewrites, forks or cycles.
    pub fn append(&mut self, id: PointerId, revision: Revision) -> Result<()> {
        if revision.lineage_id.trim().is_empty()
            || self.revisions.contains_key(&id)
            || revision.supersedes == Some(id)
            || self.tips.get(&revision.lineage_id).copied() != revision.supersedes
        {
            return Err(Error::InvalidArg("invalid supersession chain".into()));
        }
        self.tips.insert(revision.lineage_id.clone(), id);
        self.revisions.insert(id, revision);
        Ok(())
    }

    pub fn revisions(&self) -> impl Iterator<Item = (PointerId, &Revision)> {
        let mut rows: Vec<_> = self.revisions.iter().map(|(&id, r)| (id, r)).collect();
        rows.sort_by_key(|(id, r)| (&r.lineage_id, r.captured_at_ns, *id));
        rows.into_iter()
    }

    pub fn resolve(
        &self,
        index: &PointerIndex,
        hit_ids: &[PointerId],
        rope_bokeh_supported: bool,
    ) -> SupersessionPlan {
        self.resolve_with_capacity(index, hit_ids, rope_bokeh_supported, usize::MAX)
    }

    /// Give foreground hits priority when the backend has fewer slots than revisions.
    pub fn resolve_with_capacity(
        &self,
        index: &PointerIndex,
        hit_ids: &[PointerId],
        rope_bokeh_supported: bool,
        slots: usize,
    ) -> SupersessionPlan {
        let mut plan = SupersessionPlan::default();
        let mut seen = HashSet::new();
        let mut chains = HashSet::new();
        let active = |id: &PointerId| index.get(id).is_some_and(crate::bm25::active);
        for &hit in hit_ids {
            let Some(rev) = self.revisions.get(&hit) else {
                if active(&hit) && seen.insert(hit) {
                    plan.sharp.push(hit);
                }
                continue;
            };
            if !chains.insert(&rev.lineage_id) {
                continue;
            }
            // Walk through inactive intermediate links. Explicit edges outrank clock skew.
            let mut cur = self.tips.get(&rev.lineage_id).copied();
            let mut first = true;
            while let Some(id) = cur {
                cur = self.revisions.get(&id).and_then(|r| r.supersedes);
                if !active(&id) {
                    continue;
                }
                if first {
                    plan.sharp.push(id);
                    first = false;
                } else if rope_bokeh_supported {
                    plan.bokeh.push(id);
                } else {
                    plan.offstage_superseded.push(id);
                }
            }
        }
        let sharp = slots.min(plan.sharp.len());
        plan.offstage_superseded.extend(plan.sharp.drain(sharp..));
        let bokeh = (slots - sharp).min(plan.bokeh.len());
        plan.offstage_superseded.extend(plan.bokeh.drain(bokeh..));
        plan
    }
}

impl<B: crate::FoveaBackend> AnamnesisEngine<B> {
    pub fn register_revision(&mut self, id: PointerId, revision: Revision) -> Result<()> {
        if self.index.get(&id).is_none() {
            return Err(Error::NotFound(id.to_hex()));
        }
        self.index.lineage.append(id, revision)
    }

    pub fn resolve_supersession(&self, hit_ids: &[PointerId]) -> SupersessionPlan {
        let optics = (self.bokeh_delta() > 0
            && self.fovea.arch_info().is_ok_and(|a| a.rope_bokeh_supported))
            || self.fovea.capabilities().nope_dimmer;
        let slots = self.fovea.pool_stats().ok().map(|s| s.slots_max)
            .filter(|&n| n > 0).unwrap_or(self.band1_max_slots);
        self.index.lineage.resolve_with_capacity(&self.index, hit_ids, optics, slots as usize)
    }

    pub fn recall_with_supersession(
        &mut self,
        hit_ids: &[PointerId],
    ) -> Result<(SupersessionPlan, Vec<RecallOutcome>)> {
        let plan = self.resolve_supersession(hit_ids);
        self.clear_diff_pages()?;
        let mut protected = crate::engine::ProtectedPages::default();
        let mut mounted = Vec::new();
        // A previous explicit lookup may have left an older page SHARP on NoPE.
        for id in &plan.offstage_superseded {
            if let Some(crate::PointerState::HotKv {
                page_id,
                mode,
                rope_delta,
                ..
            }) = self.index.get_mut(id).map(|r| &mut r.state)
            {
                self.fovea
                    .pool_set_state(page_id, fovea_kv::PageMode::Inactive, 0)?;
                *mode = MountMode::Inactive;
                *rope_delta = 0;
            }
        }
        for &id in &plan.sharp {
            mounted.push(self.recall_protected(id, MountMode::Sharp, 0, &mut protected)?);
        }
        for &id in &plan.bokeh {
            let outcome = if self.bokeh_delta() > 0 && self.fovea.arch_info()?.rope_bokeh_supported {
                self.recall_protected(id, MountMode::Bokeh, self.bokeh_delta(), &mut protected)?
            } else {
                self.recall_with_focus(id, MountMode::Sharp, 0, Some(1.0), &mut protected)?
            };
            mounted.push(outcome);
        }
        Ok((plan, mounted))
    }
}
