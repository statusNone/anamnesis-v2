use super::Result;
use anamnesis_v2::*;
use fovea_kv::{FoveaKv, PageMode};
use std::{fs, path::Path, time::Instant};
const FILE_CAP: u64 = 1 << 20;

#[derive(Default)]
pub struct Library {
    pub catalog: PackCatalog,
    pub pin: Option<PackPointerId>,
}
#[derive(Default)]
pub struct Mounts {
    pub pages: Vec<String>,
    pub ids: Vec<String>,
    pub saved: u32,
    pub us: u128,
    pub void: f32,
    pub skipped: bool,
}

fn signature(kv: &mut FoveaKv, text: &str) -> Result<Option<Vec<f32>>> {
    let ids = kv.tokenize(text, false)?;
    if ids.is_empty() {
        return Ok(None);
    }
    Ok(Some(kv.query_wsig(&ids[..ids.len().min(256)])?))
}
fn readable<T>(path: &Path, result: std::io::Result<T>) -> std::io::Result<Option<T>> {
    match result {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            eprintln!("warning: skipping {}: {e}", super::ui::path(path.as_ref()));
            Ok(None)
        }
        other => other.map(Some),
    }
}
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
        let mut spec = PackSpec::new(self.next(), root);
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
        Ok(self.catalog.mount_pack_with_mode(spec, mode)?)
    }
    pub fn index(&mut self, kv: &mut FoveaKv, root: &Path) -> Result<()> {
        let mut policy = RootPolicy::new();
        let root = policy.register_root(ROOT_WORKSPACE, root)?;
        let mut dirs = vec![root.clone()];
        let mut index = PointerIndex::new();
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
                                super::ui::path(path.as_ref())
                            );
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    };
                add_record(kv, &mut index, rel, &bytes, hint)?;
            }
        }
        Ok(self.catalog.mount_live_index(self.next(), &root, index)?)
    }
    pub fn ingest(&mut self, kv: &mut FoveaKv, path: &Path, dir_only: bool) -> Result<()> {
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
        if !add_record(kv, &mut index, name, &bytes, hint)? {
            return Err("expected non-empty UTF-8 text".into());
        }
        Ok(self.catalog.mount_live_index(self.next(), &root, index)?)
    }
    pub fn rank(&self, kv: &mut FoveaKv, q: &str) -> Result<(Vec<PackHit>, EpistemicVoidSignal)> {
        if self.count() == 0 || q.trim().is_empty() {
            return Ok((Vec::new(), Default::default()));
        }
        let Some(v) = signature(kv, q)? else {
            return Ok((Vec::new(), Default::default()));
        };
        let hits = self.catalog.search_packs_with_mode(
            q,
            None,
            Some(&v),
            None,
            RetrievalMode::DenseOnly,
            4,
        )?;
        // SatGate measures query evidence separately from model-driven ranking.
        let (_, signal) = self
            .catalog
            .search_packs_with_void(q, Some(&v), None, None, 1)?;
        // Verify local identifiers within the model's bounded shortlist. A
        // terminal signature alone can favor an unrelated short document.
        let mut candidates = Vec::new();
        for hit in hits {
            let viewport =
                self.catalog
                    .materialize_viewport(&hit.id, q, None, ViewportConfig::default())?;
            let evidence = signal.with_identifier_text(q, &viewport.center_text);
            candidates.push((hit, evidence));
        }
        candidates.sort_by(|(_, a), (_, b)| a.void_score.total_cmp(&b.void_score));
        let best = candidates.first().map_or(signal, |(_, score)| *score);
        Ok((candidates.into_iter().map(|(hit, _)| hit).collect(), best))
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
            self.rank(kv, q)?
                .0
                .into_iter()
                .next()
                .ok_or("no matching page")?
                .id,
        );
        Ok(())
    }
    pub fn mount(&self, kv: &mut FoveaKv, q: &str, delta: i32, nope: bool) -> Result<Mounts> {
        let (hits, signal) = self.rank(kv, q)?;
        let mut ids = Vec::new();
        if let Some(pin) = &self.pin {
            ids.push(pin.clone());
        }
        // With tiny packs BM25's magnitude is corpus-dependent. Require positive evidence.
        if !signal.is_void(-0.15) && signal.bm25_peak > 0.0 {
            for hit in hits {
                if !ids.contains(&hit.id) {
                    ids.push(hit.id);
                }
            }
        }
        let start = Instant::now();
        let mut metrics = Mounts {
            void: signal.void_score,
            skipped: ids.is_empty(),
            ..Default::default()
        };
        for (i, id) in ids.iter().take(2).enumerate() {
            let vp = self
                .catalog
                .materialize_viewport(id, q, None, ViewportConfig::default())?;
            let record = self
                .catalog
                .pack(&id.pack_id)
                .and_then(|p| p.index().get(&id.pointer_id))
                .ok_or("missing pointer")?;
            let page = format!("{}_{}", id.pack_id, id.pointer_id.to_hex());
            let formatted =
                format_memory_page(record.birth_role, &record.source, vp.center_text.as_bytes());
            let meta = kv.pool_encode_page(&page, &formatted)?;
            let focus = if i == 0 {
                kv.pool_set_state(&page, PageMode::Sharp, 0)?;
                "SHARP".into()
            } else if nope {
                kv.pool_set_beta(&page, 1.0)?;
                "NoPE-1".into()
            } else {
                kv.pool_set_state(&page, PageMode::Bokeh, delta)?;
                format!("BOKEH+{delta}")
            };
            metrics.ids.push(page);
            metrics.saved += meta.n_tokens;
            metrics
                .pages
                .push(format!("{}:{}@{focus}", id.pack_id, vp.state.rel_path));
        }
        metrics.us = start.elapsed().as_micros();
        Ok(metrics)
    }
}

fn add_record(
    kv: &mut FoveaKv,
    index: &mut PointerIndex,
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
    let Some(wsig) = signature(kv, text)? else {
        return Ok(false);
    };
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
        jepa_512: project_wsig_to_jepa512(&wsig),
        key_a2: extract_key_a2(text),
        state: PointerState::ColdDormant,
    })?;
    Ok(true)
}
