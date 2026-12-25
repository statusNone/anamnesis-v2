// SPDX-License-Identifier: MIT
//! Portable, independently scored collections of content pointers.
use crate::{
    index::{decode_unit_f32, dot_512, project_signature, Projection},
    semantic::terms,
    *,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Debug, Clone)]
pub struct PackSpec {
    pub pack_id: String,
    pub root: PathBuf,
    /// Logical root recorded by the pack's source pointers.
    pub source_root: String,
    pub index_path: String,
    pub bm25_path: String,
    /// Relative path and expected projector fingerprint.
    pub sub_anchors: Option<(String, [u8; 8])>,
    pub aliases: Option<String>,
    pub tags: Vec<String>,
    pub description: Option<String>,
}
impl PackSpec {
    pub fn new(id: impl Into<String>, root: impl Into<PathBuf>) -> Self {
        Self {
            pack_id: id.into(),
            root: root.into(),
            source_root: ROOT_WORKSPACE.into(),
            index_path: "pointers.anmp".into(),
            bm25_path: "terms.anmb".into(),
            sub_anchors: None,
            aliases: None,
            tags: Vec::new(),
            description: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackPointerId {
    pub pack_id: String,
    pub pointer_id: PointerId,
}

pub type RealizedAliasSidecar = RealizedConceptSidecar;
type Space = (u8, [u8; 8]);

pub struct PackCard {
    pub pointer_count: usize,
    pub signature_terms: Vec<(u64, f64)>,
    /// Unit centroids keyed by (source tag, projector fingerprint).
    pub centroids: BTreeMap<(u8, [u8; 8]), [f32; JEPA_DIM]>,
    pub tags: Vec<String>,
    pub description: Option<String>,
}

impl PackCard {
    fn build(
        index: &PointerIndex,
        tags: Vec<String>,
        description: Option<String>,
        mode: RetrievalMode,
    ) -> Self {
        let mut centroids = BTreeMap::<Space, [f32; JEPA_DIM]>::new();
        for rec in index.live() {
            let center = centroids
                .entry((rec.jepa_source_tag as u8, rec.projector_fp))
                .or_insert([0.; JEPA_DIM]);
            for (a, b) in center.iter_mut().zip(decode_unit_f32(&rec.jepa_512)) {
                *a += b;
            }
        }
        centroids.retain(|_, v| {
            let norm = dot_512(v, v).sqrt();
            if norm > 0. {
                for x in v {
                    *x /= norm;
                }
            }
            norm > 0.
        });
        Self {
            pointer_count: index.live().count(),
            signature_terms: if matches!(mode, RetrievalMode::Bm25Hybrid | RetrievalMode::Bm25Only)
            {
                index.bm25_index().signature_terms(64)
            } else {
                Vec::new()
            },
            centroids,
            tags,
            description,
        }
    }
    fn score(&self, query: &BTreeSet<u64>, space: Option<&(Space, [f32; JEPA_DIM])>) -> f64 {
        let max_idf = self.signature_terms.first().map_or(1., |x| x.1);
        let lexical: f64 = self
            .signature_terms
            .iter()
            .filter(|(h, _)| query.contains(h))
            .map(|x| x.1)
            .sum();
        let cosine = space
            .and_then(|(key, q)| self.centroids.get(key).map(|v| dot_512(q, v)))
            .unwrap_or_default();
        lexical / (max_idf * query.len().max(1) as f64) + f64::from(cosine.max(0.))
    }
}
pub struct MountedPack {
    id: String,
    policy: RootPolicy,
    index: PointerIndex,
    card: PackCard,
}
impl MountedPack {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn index(&self) -> &PointerIndex {
        &self.index
    }
    pub fn card(&self) -> &PackCard {
        &self.card
    }
}

#[derive(Debug, Clone)]
pub struct PackHit {
    pub id: PackPointerId,
    /// Pack-normalized fusion in hybrid modes, raw active score in single-channel modes.
    pub z_score: f64,
    pub bm25_score: f64,
    pub dense_score: f32,
}

#[derive(Default)]
pub struct PackCatalog {
    packs: BTreeMap<String, MountedPack>,
}
pub type MultiPackIndex = PackCatalog;

fn safe_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}
fn projection(
    sig: Option<&[f32]>,
    projector: Option<&JepaProjector>,
) -> Result<Option<Projection>> {
    if sig.is_some_and(|v| v.iter().any(|x| !x.is_finite())) {
        return Err(Error::InvalidArg("nonfinite query signature".into()));
    }
    sig.filter(|v| !v.is_empty())
        .map(|v| project_signature(v, projector))
        .transpose()
}

/// Use the strongest 32 positive signals with zero padding as a common
/// reference depth. A missing modality contributes zero evidence.
fn normalizer(scores: impl Iterator<Item = f64>) -> impl Fn(f64) -> f64 {
    let mut peaks: Vec<_> = scores.filter(|x| *x > 0.).collect();
    if peaks.len() > 32 {
        peaks.select_nth_unstable_by(32, |a, b| b.total_cmp(a));
    }
    peaks.resize(32, 0.);
    let mean = peaks.iter().sum::<f64>() / 32.;
    let constant = peaks.iter().all(|x| *x == peaks[0]);
    let sd = (peaks.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 32.).sqrt();
    move |score| {
        if score > 0. && !constant && sd > 0. {
            (score - mean) / sd
        } else {
            0.
        }
    }
}

impl PackCatalog {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn mount_pack(&mut self, spec: PackSpec) -> Result<()> {
        self.mount_pack_with_mode(spec, RetrievalMode::Bm25Hybrid)
    }
    /// Dense and Key A2 packs may omit the full-term BM25 sidecar.
    pub fn mount_pack_with_mode(&mut self, spec: PackSpec, mode: RetrievalMode) -> Result<()> {
        if !safe_id(&spec.pack_id)
            || !safe_id(&spec.source_root)
            || self.packs.contains_key(&spec.pack_id)
        {
            return Err(Error::InvalidArg(
                "invalid or duplicate pack identifier".into(),
            ));
        }
        let root = &spec.source_root;
        let policy = RootPolicy::pack_scope(root, &spec.root)?;
        let mut index = PointerIndex::load_verified_under_root(&policy, root, &spec.index_path)?;
        for r in index.records_mut() {
            let (source, path) = match &r.source {
                SourceRef::LocalFile {
                    root_id, rel_path, ..
                }
                | SourceRef::GitBlob {
                    root_id, rel_path, ..
                }
                | SourceRef::EphemeralArtifact {
                    root_id, rel_path, ..
                } => (root_id, rel_path),
                SourceRef::StateDbTurn {
                    root_id,
                    db_rel_path,
                    ..
                } => (root_id, db_rel_path),
            };
            if source != root {
                return Err(Error::InvalidArg("pointer outside pack root".into()));
            }
            validate_rel_path(path)?;
            if crate::bm25::active(r) && matches!(r.source, SourceRef::LocalFile { .. }) {
                let hint = policy.stat_regular_under_root(root, path)?;
                if r.stat_hint != Some(hint) {
                    // Rebind metadata after a copy only if the original span verifies.
                    crate::bm25::verified_span(r, &policy)?;
                    r.stat_hint = Some(hint);
                }
            }
        }
        if matches!(mode, RetrievalMode::Bm25Hybrid | RetrievalMode::Bm25Only) {
            index.set_bm25_sidecar(Some(Bm25Sidecar::load_verified_under_root(
                &policy,
                root,
                &spec.bm25_path,
            )?))?;
        }
        if let Some((path, fp)) = spec.sub_anchors {
            let bank =
                SubAnchorSidecar::load_verified_under_root(&policy, root, &path, &index, fp, true)?
                    .ok_or_else(|| Error::InvalidArg("incompatible sub-anchor bank".into()))?;
            index.set_sub_anchors(Some(bank));
        }
        if let Some(path) = spec.aliases {
            index.realized =
                RealizedConceptSidecar::load_verified_under_root(&policy, root, &path, &index)?;
        }
        let card = PackCard::build(&index, spec.tags, spec.description, mode);
        let id = spec.pack_id;
        self.packs.insert(
            id.clone(),
            MountedPack {
                id,
                policy,
                index,
                card,
            },
        );
        Ok(())
    }
    pub fn unmount_pack(&mut self, id: &str) -> Option<MountedPack> {
        self.packs.remove(id)
    }
    pub fn mounted_packs(&self) -> impl Iterator<Item = &MountedPack> {
        self.packs.values()
    }
    pub fn pack(&self, id: &str) -> Option<&MountedPack> {
        self.packs.get(id)
    }
    fn require(&self, id: &str) -> Result<&MountedPack> {
        self.pack(id).ok_or_else(|| Error::NotFound(id.into()))
    }
    pub fn materialize_viewport(
        &self,
        id: &PackPointerId,
        query: &str,
        hint: Option<u64>,
        cfg: ViewportConfig,
    ) -> Result<MaterializedViewport> {
        let pack = self.require(&id.pack_id)?;
        let rec = pack
            .index
            .get(&id.pointer_id)
            .ok_or_else(|| Error::NotFound(id.pointer_id.to_hex()))?;
        if !matches!(rec.source, SourceRef::LocalFile { .. }) {
            return Err(Error::InvalidArg(
                "dynamic pack viewports require a local file".into(),
            ));
        }
        pack.index
            .materialize_viewport(&pack.policy, id.pointer_id, query, hint, cfg)
    }
    pub fn route_packs(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        max_packs: usize,
    ) -> Result<Vec<&str>> {
        self.route_packs_with_projector(text, wsig, None, max_packs)
    }
    pub fn route_packs_with_projector(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        max_packs: usize,
    ) -> Result<Vec<&str>> {
        let hashes = terms(text).map(|(_, s)| hash_term_64(&s)).collect();
        let space =
            projection(wsig, projector)?.map(|(v, t, fp)| ((t as u8, fp), decode_unit_f32(&v)));
        let mut scores: Vec<_> = self
            .mounted_packs()
            .map(|p| (p.id(), p.card.score(&hashes, space.as_ref())))
            .collect();
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        Ok(scores.into_iter().take(max_packs).map(|x| x.0).collect())
    }
    pub fn search_packs(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        allowlist: Option<&[&str]>,
        k: usize,
    ) -> Result<Vec<PackHit>> {
        self.search_selected(
            text,
            None,
            wsig,
            projector,
            allowlist,
            RetrievalMode::Bm25Hybrid,
            k,
        )
    }

    /// Search all packs. A projected signature carries its source space and fingerprint.
    pub fn search_packs_with_mode(
        &self,
        text: &str,
        query_jepa: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<PackHit>> {
        self.search_selected(text, query_jepa, wsig, projector, None, mode, k)
    }
    fn search_selected(
        &self,
        text: &str,
        query_jepa: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        allowlist: Option<&[&str]>,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<PackHit>> {
        let packs = match allowlist {
            Some(ids) => ids
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|id| self.require(id))
                .collect::<Result<Vec<_>>>()?,
            None => self.mounted_packs().collect(),
        };
        let projected = match (mode, query_jepa) {
            (RetrievalMode::Bm25Only, _) => None,
            (_, Some((v, t, fp))) => {
                if v.iter().any(|&x| !f16_to_f32(x).is_finite()) {
                    return Err(Error::InvalidArg("invalid projected signature".into()));
                }
                Some((*v, t, fp))
            }
            _ => projection(wsig, projector)?,
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        let text_sketch = (mode != RetrievalMode::Bm25Only).then(|| match &projected {
            Some((sketch, JepaSourceTag::TextSketch512, _)) => *sketch,
            _ => text_to_jepa512_sketch(text),
        });
        let keys = (mode == RetrievalMode::KeyA2Hybrid).then(|| extract_key_a2(text));
        let mut all = Vec::new();
        for pack in packs {
            let live: Vec<_> = pack.index.live().collect();
            let lexical = match mode {
                RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid => {
                    pack.index.bm25_index().scores(text, Default::default())?
                }
                RetrievalMode::DenseOnly => vec![0.; live.len()],
                RetrievalMode::KeyA2Hybrid => {
                    PointerIndex::key_scores(&live, keys.as_deref().unwrap_or_default())
                        .into_iter()
                        .map(f64::from)
                        .collect()
                }
            };
            let (dense, matched, _) = if let Some(sketch) = text_sketch
                .as_ref()
                .filter(|_| projected.is_some() || mode != RetrievalMode::Bm25Hybrid)
            {
                pack.index.compute_debiased_dense_scores(
                    &live,
                    projected.as_ref().map(|(v, t, f)| (v, *t, *f)),
                    sketch,
                )
            } else {
                (vec![0.; live.len()], vec![false; live.len()], Vec::new())
            };
            let hybrid = matches!(mode, RetrievalMode::Bm25Hybrid | RetrievalMode::KeyA2Hybrid);
            let normalize = hybrid.then(|| {
                (
                    normalizer(lexical.iter().copied()),
                    normalizer(dense.iter().copied().map(f64::from)),
                )
            });
            for (i, record) in live.into_iter().enumerate() {
                let score = f64::from(dense[i]);
                let z_score = match &normalize {
                    Some((lex, sem)) if lexical[i] > 0. || (matched[i] && score > 0.) => {
                        lex(lexical[i]) + sem(score)
                    }
                    None if mode == RetrievalMode::DenseOnly && matched[i] => score,
                    None if mode == RetrievalMode::Bm25Only && lexical[i] > 0. => lexical[i],
                    _ => continue,
                };
                all.push(PackHit {
                    id: PackPointerId {
                        pack_id: pack.id.clone(),
                        pointer_id: record.pointer_id,
                    },
                    z_score,
                    bm25_score: if mode == RetrievalMode::KeyA2Hybrid {
                        0.
                    } else {
                        lexical[i]
                    },
                    dense_score: dense[i],
                });
            }
        }
        all.sort_unstable_by(|a, b| b.z_score.total_cmp(&a.z_score).then(a.id.cmp(&b.id)));
        all.truncate(k);
        Ok(all)
    }
}
