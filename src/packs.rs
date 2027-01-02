// SPDX-License-Identifier: MIT
//! Portable, independently scored collections of content pointers.
use crate::{
    index::{decode_unit_f32, dot_512, projection},
    semantic::terms,
    *,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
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
/// A PackCard with an optional compact centroid and its embedding-space identifier.
pub struct WpkPackCard {
    pub card: PackCard,
    wpk: Option<(String, WpkCentroid)>,
}
impl WpkPackCard {
    pub fn wpk_centroid(&self) -> Option<(&str, &WpkCentroid)> {
        self.wpk.as_ref().map(|(s, c)| (s.as_str(), c))
    }
    fn set(&mut self, spine: &str, centroid: WpkCentroid) -> Result<()> {
        crate::wpk::validate_spine(spine)?;
        centroid.validate()?;
        self.wpk = Some((spine.to_owned(), centroid));
        Ok(())
    }
}
impl PackCard {
    pub fn with_wpk_centroid(self, spine: &str, centroid: WpkCentroid) -> Result<WpkPackCard> {
        let mut card = WpkPackCard {
            card: self,
            wpk: None,
        };
        card.set(spine, centroid)?;
        Ok(card)
    }
}
pub struct MountedPack {
    id: String,
    policy: RootPolicy,
    index: PointerIndex,
    card: WpkPackCard,
    lexical: Arc<Bm25Index>,
    contributes_terms: bool,
}
impl MountedPack {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn index(&self) -> &PointerIndex {
        &self.index
    }
    pub fn card(&self) -> &PackCard {
        &self.card.card
    }
    pub fn wpk_card(&self) -> &WpkPackCard {
        &self.card
    }
    pub fn policy(&self) -> &RootPolicy {
        &self.policy
    }
    pub fn has_lexical(&self) -> bool {
        self.contributes_terms
    }
}

#[derive(Debug, Clone)]
pub struct PackHit {
    pub id: PackPointerId,
    /// Catalog-wide fusion or active single-channel score. Includes any requested affinity prior.
    pub z_score: f64,
    pub bm25_score: f64,
    pub dense_score: f32,
}

#[derive(Default)]
pub struct PackCatalog {
    packs: BTreeMap<String, MountedPack>,
    corpus: crate::bm25::CorpusStats,
}
pub type MultiPackIndex = PackCatalog;

fn safe_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}
/// Optional additive PackCard affinity. Zero preserves the default ranking.
#[derive(Clone, Copy, Default, Debug)]
pub struct PackSearchOptions {
    pub pack_affinity_weight: f64,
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
        if let Some((path, fp)) = &spec.sub_anchors {
            let bank =
                SubAnchorSidecar::load_verified_under_root(&policy, root, path, &index, *fp, true)?
                    .ok_or_else(|| Error::InvalidArg("incompatible sub-anchor bank".into()))?;
            index.set_sub_anchors(Some(bank));
        }
        if let Some(path) = &spec.aliases {
            index.realized =
                RealizedConceptSidecar::load_verified_under_root(&policy, root, path, &index)?;
        }
        self.attach_index(spec, policy, index, mode)
    }

    /// Attach a freshly indexed source directory without writing sidecars into it.
    pub fn mount_live_index(
        &mut self,
        id: String,
        root: &std::path::Path,
        index: PointerIndex,
    ) -> Result<()> {
        if !safe_id(&id) || self.packs.contains_key(&id) {
            return Err(Error::InvalidArg("invalid or duplicate pack identifier".into()));
        }
        let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, root)?;
        index.set_bm25_sidecar(Some(Bm25Sidecar::build(&index, &policy)?))?;
        self.attach_index(
            PackSpec::new(id, root),
            policy,
            index,
            RetrievalMode::Bm25Hybrid,
        )
    }

    /// Attach a preloaded in-memory pointer index and optional precomputed BM25 sidecar
    /// (e.g. materialized once at mount time from `anamnesis.bank` with zero hot-path SQL).
    #[allow(clippy::too_many_arguments)]
    pub fn mount_preloaded_pack(
        &mut self,
        pack_id: String,
        source_root: String,
        root: &std::path::Path,
        index: PointerIndex,
        sidecar: Option<Bm25Sidecar>,
        tags: Vec<String>,
        description: Option<String>,
        mode: RetrievalMode,
    ) -> Result<()> {
        if !safe_id(&pack_id)
            || !safe_id(&source_root)
            || self.packs.contains_key(&pack_id)
        {
            return Err(Error::InvalidArg(
                "invalid or duplicate pack identifier".into(),
            ));
        }
        let policy = RootPolicy::pack_scope(&source_root, root)?;
        if let Some(sc) = sidecar {
            index.set_bm25_sidecar(Some(sc))?;
        }
        let mut spec = PackSpec::new(pack_id, root);
        spec.source_root = source_root;
        spec.tags = tags;
        spec.description = description;
        self.attach_index(spec, policy, index, mode)
    }

    fn attach_index(
        &mut self,
        spec: PackSpec,
        policy: RootPolicy,
        index: PointerIndex,
        mode: RetrievalMode,
    ) -> Result<()> {
        let card = PackCard::build(&index, spec.tags, spec.description, mode);
        let lexical = index.bm25_index();
        let contributes_terms = matches!(mode, RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid);
        if contributes_terms {
            self.corpus.add(&lexical);
        }
        let id = spec.pack_id;
        self.packs.insert(
            id.clone(),
            MountedPack {
                id,
                policy,
                lexical,
                contributes_terms,
                index,
                card: WpkPackCard { card, wpk: None },
            },
        );
        Ok(())
    }
    pub fn unmount_pack(&mut self, id: &str) -> Option<MountedPack> {
        let pack = self.packs.remove(id)?;
        if pack.contributes_terms {
            self.corpus.remove(&pack.lexical);
        }
        Some(pack)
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
            .map(|p| (p.id(), p.card().score(&hashes, space.as_ref())))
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
        self.search_packs_with_options(text, wsig, projector, allowlist, k, Default::default())
    }
    pub fn search_packs_with_options(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        allowlist: Option<&[&str]>,
        k: usize,
        options: PackSearchOptions,
    ) -> Result<Vec<PackHit>> {
        self.search_selected(
            text,
            None,
            wsig,
            projector,
            allowlist,
            RetrievalMode::Bm25Hybrid,
            k,
            options,
            None,
        )
    }
    pub fn search_packs_with_void(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        allowlist: Option<&[&str]>,
        k: usize,
    ) -> Result<(Vec<PackHit>, EpistemicVoidSignal)> {
        let mut signal = EpistemicVoidSignal::default();
        let mut hits = self.search_selected(
            text,
            None,
            wsig,
            projector,
            allowlist,
            RetrievalMode::Bm25Hybrid,
            k.max(1),
            Default::default(),
            Some(&mut signal),
        )?;
        if let Some(hit) = hits.first() {
            let pack = self.require(&hit.id.pack_id)?;
            if crate::void::compound_ids(text).next().is_some() {
                let mut stats = crate::bm25::CorpusStats::default();
                for p in self.mounted_packs().filter(|p| p.contributes_terms) {
                    stats.add(&p.index.bm25_index());
                }
                let corpus = (self.packs.len() > 1).then(|| stats.query(text));
                signal = signal.verify_compounds(
                    text,
                    &pack.index,
                    hit.id.pointer_id,
                    &pack.policy,
                    corpus.as_ref(),
                )?;
            }
        }
        hits.truncate(k);
        Ok((hits, signal))
    }

    /// Attach a compact centroid to a mounted card without changing public PackCard literals.
    pub fn set_wpk_centroid(&mut self, id: &str, spine: &str, centroid: WpkCentroid) -> Result<()> {
        self.packs
            .get_mut(id)
            .ok_or_else(|| Error::NotFound(id.into()))?
            .card
            .set(spine, centroid)
    }
    /// Rank cards compatible with the query spine or either end of the supplied map.
    pub fn route_wpk(
        &self,
        query_spine: &str,
        query: &[f32],
        map: Option<&ProcrustesMap>,
        k: usize,
    ) -> Result<Vec<&str>> {
        crate::wpk::validate_spine(query_spine)?;
        if query.is_empty()
            || query.iter().all(|x| *x == 0.)
            || query.iter().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidArg("invalid routing vector".into()));
        }
        let aligned = match map {
            Some(m) if query_spine == m.source_spine() => {
                Some((m.target_spine(), m.map_forward(query)?))
            }
            Some(m) if query_spine == m.target_spine() => {
                Some((m.source_spine(), m.map_inverse(query)?))
            }
            Some(_) => {
                return Err(Error::InvalidArg(
                    "query spine does not match map endpoints".into(),
                ))
            }
            None => None,
        };
        let mut ranks = Vec::new();
        for pack in self.mounted_packs() {
            let Some((spine, centroid)) = &pack.card.wpk else {
                continue;
            };
            let vector = if spine == query_spine {
                query
            } else if let Some((_, v)) = aligned.as_ref().filter(|(s, _)| *s == spine) {
                v
            } else {
                continue;
            };
            ranks.push((pack.id(), centroid.similarity(vector)?));
        }
        ranks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        Ok(ranks.into_iter().take(k).map(|(id, _)| id).collect())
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
        self.search_selected(
            text,
            query_jepa,
            wsig,
            projector,
            None,
            mode,
            k,
            Default::default(),
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn search_selected(
        &self,
        text: &str,
        query_jepa: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        allowlist: Option<&[&str]>,
        mode: RetrievalMode,
        k: usize,
        options: PackSearchOptions,
        signal: Option<&mut EpistemicVoidSignal>,
    ) -> Result<Vec<PackHit>> {
        if !options.pack_affinity_weight.is_finite()
            || options.pack_affinity_weight < 0.
            || options.pack_affinity_weight > f32::MAX as f64
        {
            return Err(Error::InvalidArg("invalid pack affinity weight".into()));
        }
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
        let single_selected = packs.len() == 1;
        let projected = match (mode, query_jepa) {
            (RetrievalMode::Bm25Only, _) => None,
            (_, Some((v, t, fp))) => {
                if v.iter().any(|&x| (x & 0x7c00) == 0x7c00) {
                    return Err(Error::InvalidArg("invalid projected signature".into()));
                }
                Some((*v, t, fp))
            }
            _ => projection(wsig, projector)?,
        };
        if k == 0 && signal.is_none() {
            return Ok(Vec::new());
        }
        let affinity_query = (options.pack_affinity_weight > 0.).then(|| {
            let words = terms(text).map(|(_, s)| hash_term_64(&s)).collect();
            let space = projected
                .as_ref()
                .map(|(v, t, f)| ((*t as u8, *f), decode_unit_f32(v)));
            (words, space)
        });
        let affinity = |pack: &MountedPack| {
            affinity_query.as_ref().map_or(0., |(words, space)| {
                options.pack_affinity_weight * pack.card().score(words, space.as_ref())
            })
        };
        if let Some(pack) = packs.first().filter(|_| self.packs.len() == 1) {
            let prior = affinity(pack);
            let hits = if let Some(dest) = signal {
                let (hits, evidence) = pack.index.hybrid_with_void(text, projected.as_ref(), k)?;
                *dest = evidence;
                hits
            } else {
                pack.index.saturated_projected(
                    text,
                    projected.as_ref(),
                    GateOptions::default(),
                    mode,
                    k,
                )?
            };
            return Ok(hits
                .into_iter()
                .map(|r| {
                    let h = r.result.hit;
                    PackHit {
                        id: PackPointerId {
                            pack_id: pack.id.clone(),
                            pointer_id: h.pointer_id,
                        },
                        z_score: if prior == 0. {
                            f64::from(h.hybrid_score)
                        } else {
                            f64::from(h.hybrid_score) + prior
                        },
                        bm25_score: if matches!(
                            mode,
                            RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid
                        ) {
                            f64::from(h.key_a2_score)
                        } else {
                            0.
                        },
                        dense_score: h.semantic_score,
                    }
                })
                .collect());
        }
        let text_sketch = (mode != RetrievalMode::Bm25Only)
            .then(|| crate::index::query_sketch(text, projected.as_ref()));
        let keys = (mode == RetrievalMode::KeyA2Hybrid).then(|| extract_key_a2(text));
        // A caller can replace a mounted index's verified sidecar through its
        // shared reference. Pin all query banks and refresh the corpus view
        // together if any such replacement has occurred.
        let bm25 = matches!(mode, RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid);
        let banks: BTreeMap<_, _> = self
            .mounted_packs()
            .map(|p| {
                (
                    p.id(),
                    if bm25 {
                        p.index.bm25_index()
                    } else {
                        Arc::clone(&p.lexical)
                    },
                )
            })
            .collect();
        let refreshed = self
            .mounted_packs()
            .any(|p| !Arc::ptr_eq(&p.lexical, &banks[p.id()]))
            .then(|| {
                let mut stats = crate::bm25::CorpusStats::default();
                for pack in self.mounted_packs().filter(|p| p.contributes_terms) {
                    stats.add(&banks[pack.id()]);
                }
                stats
            });
        let corpus = bm25.then(|| refreshed.as_ref().unwrap_or(&self.corpus).query(text));
        let mut all = Vec::new();
        for pack in packs {
            let bank = &banks[pack.id()];
            let live: Vec<_> = pack.index.live().collect();
            let lexical = match mode {
                RetrievalMode::Bm25Only | RetrievalMode::Bm25Hybrid => {
                    bank.corpus_scores(text, Default::default(), corpus.as_ref())?
                }
                RetrievalMode::DenseOnly => vec![0.; live.len()],
                RetrievalMode::KeyA2Hybrid => {
                    PointerIndex::key_scores(&live, keys.as_deref().unwrap_or_default())
                        .into_iter()
                        .map(f64::from)
                        .collect()
                }
            };
            let (dense, matched, _) = if let Some(sketch) = text_sketch.as_ref() {
                pack.index.compute_debiased_dense_scores(
                    &live,
                    projected.as_ref().map(|(v, t, f)| (v, *t, *f)),
                    sketch,
                )
            } else {
                (vec![0.; live.len()], vec![false; live.len()], Vec::new())
            };
            let prior = affinity(pack);
            for (i, r) in live.into_iter().enumerate() {
                let lexical = lexical[i];
                let hit = PackHit {
                    id: PackPointerId {
                        pack_id: pack.id.clone(),
                        pointer_id: r.pointer_id,
                    },
                    bm25_score: if bm25 { lexical } else { 0. },
                    dense_score: dense[i],
                    z_score: prior,
                };
                all.push((hit, lexical, matched[i], bank, i));
            }
        }
        // Row ordinals after this sort encode the compound ID tie-break, including collisions.
        all.sort_unstable_by(|a, b| a.0.id.cmp(&b.0.id));
        let mut hits = Vec::new();
        if matches!(mode, RetrievalMode::Bm25Hybrid | RetrievalMode::KeyA2Hybrid) {
            let ids: Vec<_> = (0..all.len())
                .map(|i| PointerId((i as u128).to_be_bytes()))
                .collect();
            let bm: Vec<_> = all.iter().map(|row| row.1).collect();
            let dense: Vec<_> = all.iter().map(|row| row.0.dense_score).collect();
            let matched: Vec<_> = all.iter().map(|row| row.2).collect();
            let aliases = vec![false; all.len()];
            let ranked = GateOptions::default().fuse_with_coverage(
                &ids,
                &bm,
                &dense,
                Some((&matched, &aliases)),
                all.len(),
                |i| {
                    (mode == RetrievalMode::Bm25Hybrid)
                        .then(|| all[i].3.coverage(all[i].4, text, corpus.as_ref()))
                },
            )?;
            if let Some(dest) = signal {
                *dest = EpistemicVoidSignal::from_rows(
                    &bm,
                    &dense,
                    &matched,
                    ranked.first().map(|r| r.trace),
                )?;
                if let Some(hit) = ranked.first() {
                    let row = &all[u128::from_be_bytes(hit.hit.pointer_id.0) as usize];
                    dest.apply_identifier_coverage(row.3.identifier_coverage(
                        row.4,
                        text,
                        corpus.as_ref(),
                    ));
                }
            }
            for row in ranked {
                let i = u128::from_be_bytes(row.hit.pointer_id.0) as usize;
                if single_selected || bm[i] > 0. || (matched[i] && dense[i] > 0.) {
                    let mut h = all[i].0.clone();
                    h.z_score += f64::from(row.hit.hybrid_score);
                    hits.push(h);
                }
            }
        } else {
            for (mut h, lexical, matched, _, _) in all {
                match mode {
                    RetrievalMode::DenseOnly if matched => h.z_score += f64::from(h.dense_score),
                    RetrievalMode::Bm25Only if lexical > 0. => h.z_score += lexical,
                    _ => continue,
                }
                hits.push(h);
            }
        }
        hits.sort_unstable_by(|a, b| b.z_score.total_cmp(&a.z_score).then(a.id.cmp(&b.id)));
        hits.truncate(k);
        Ok(hits)
    }

    /// Compute literal identifier coverage for `query` against `evidence` using
    /// this catalog's aggregate document frequencies so rare corpus terms remain
    /// discriminative on multi-document shelves without penalizing single-doc checks.
    pub fn corpus_identifier_coverage(&self, query: &str, evidence: &str) -> f32 {
        let doc_count = self.corpus.document_count();
        let corpus = (doc_count > 0).then(|| self.corpus.query(query));
        let bank = Bm25Index::from_single_text(evidence);
        bank.identifier_coverage_with_text(0, query, corpus.as_ref(), Some(evidence), doc_count > 1)
    }
}
