// SPDX-License-Identifier: MIT
//! CPU proof against the C adapter built by the sibling fovea-kv test build.
use anamnesis_v2::{
    check_coherency, fovea_kv, AnamnesisV2Engine, BirthRole, CBackendAdapter, CoherencyStatus,
    EngineConfig, MountMode, ROOT_WORKSPACE,
};
use std::{
    env,
    ffi::{c_char, c_int, c_void, CString},
    fs,
    path::PathBuf,
};

extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(lib: *mut c_void) -> c_int;
}
struct Library(*mut c_void);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0);
        }
    }
}
struct Workspace(PathBuf);
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const SINK: &str = "<|im_start|>system\nAnswer concisely with the single value word only.<|im_end|>\n<|im_start|>user\nReference entries:\n";
const QUERY: &str = "Question: What is the hull plating of vessel Kestrel-7? Answer with the single value word only.<|im_end|>\n<|im_start|>assistant\n<think></think>";

fn answer(
    engine: &mut AnamnesisV2Engine,
    closed: bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let driver = engine.fovea_mut();
    let gen = fovea_kv::GenConfig {
        max_tokens: [" Wave.", " Steel."]
            .iter()
            .map(|s| driver.tokenize(s, false).map(|v| v.len()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .unwrap() as u32
            + 16,
        ..Default::default()
    };
    let (res, reinforced) = engine.generate_and_reinforce(QUERY, &gen)?;
    for row in &reinforced {
        let gaze = res
            .page_gaze
            .iter()
            .find(|g| g.label == row.page_id)
            .unwrap();
        assert_eq!(row.norm_mass, gaze.norm_mass);
    }
    if !closed {
        assert!(!reinforced.is_empty());
        let before = engine.fovea().pool_stats()?;
        let logits = engine.fovea().get_logits()?;
        engine.hybrid_retrieve("plating", true, 1)?;
        assert_eq!(
            engine.fovea().pool_stats()?.band2_tokens,
            before.band2_tokens
        );
        assert_eq!(engine.fovea().get_logits()?, logits);
    }
    assert_eq!(res.query_wsig.len(), 3072);
    assert!(
        res.query_wsig.iter().all(|x| x.is_finite())
            && res.query_wsig.iter().any(|x| x.abs() > 0.0)
    );
    if !closed {
        assert!(res.page_gaze.iter().any(|row| row.raw_mass > 0.0));
    }
    if closed {
        assert!(!res.text.contains("Wave") && !res.text.contains("Steel"));
    }
    Ok(res
        .text
        .trim_start()
        .chars()
        .take_while(char::is_ascii_alphabetic)
        .collect())
}

#[test]
fn dory_file_recall_and_supersession() -> Result<(), Box<dyn std::error::Error>> {
    let (lib, gguf) = match (
        env::var_os("FOVEA_DORY_LIB"),
        env::var_os("FOVEA_DORY_GGUF"),
    ) {
        (None, None) => {
            eprintln!("[SKIPPED: missing model fixture] set FOVEA_DORY_LIB and FOVEA_DORY_GGUF");
            return Ok(());
        }
        (Some(l), Some(g)) => (l, g),
        _ => return Err("set both FOVEA_DORY_LIB and FOVEA_DORY_GGUF".into()),
    };
    let adapter_path = env::var_os("FOVEA_KV_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fovea-kv/build"))
        .join("libfovea_dory_adapter.so");
    let path = CString::new(adapter_path.as_os_str().as_encoded_bytes())?;
    let library = unsafe { dlopen(path.as_ptr(), 2) };
    if library.is_null() {
        return Err(format!("cannot load {}", adapter_path.display()).into());
    }
    let library = Library(library);
    let symbol = unsafe { dlsym(library.0, c"dory_adapter_open".as_ptr()) };
    if symbol.is_null() {
        return Err("missing dory_adapter_open".into());
    }
    type Open = unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *mut fovea_kv::sys::fovea_kv_backend_v1_t,
        *mut *mut c_void,
    ) -> c_int;
    let open: Open = unsafe { std::mem::transmute(symbol) };
    let gguf = CString::new(gguf.as_encoded_bytes())?;
    let lib = CString::new(lib.as_encoded_bytes())?;
    let mut table = std::mem::MaybeUninit::uninit();
    let mut ctx = std::ptr::null_mut();
    if unsafe { open(lib.as_ptr(), gguf.as_ptr(), table.as_mut_ptr(), &mut ctx) } != 0 {
        return Err("Dory CPU load failed".into());
    }
    let table = unsafe { table.assume_init() };
    let config = fovea_kv::Config::new("");
    let backend =
        unsafe { CBackendAdapter::with_backend(&config, &table, ctx) }.inspect_err(|_| {
            if let Some(destroy) = table.destroy {
                unsafe { destroy(ctx) }
            }
        })?;
    let root = Workspace(env::temp_dir().join(format!("anamnesis-dory-{}", std::process::id())));
    fs::create_dir(&root.0)?;
    let mut cfg = EngineConfig::cpu_default(config, root.0.join("warm"));
    cfg.allowed_roots.push(root.0.clone());
    let mut engine = AnamnesisV2Engine::with_backend(cfg, backend)?;
    assert_eq!(engine.model_info().open_nvidia_fds, 0);
    engine.set_sinks_text(SINK)?;
    let closed = answer(&mut engine, true)?;
    assert_ne!(closed, "Wave");
    assert_ne!(closed, "Steel");
    engine.fovea_mut().stream_reset()?;
    let path = root.0.join("vessel.txt");
    fs::write(
        &path,
        "Entry: The hull plating of vessel Kestrel-7 is Wave.\n",
    )?;
    let id = engine.ingest_local_file_rel(
        ROOT_WORKSPACE,
        "vessel.txt",
        None,
        BirthRole::External,
        true,
    )?;
    let hits =
        engine.search_saturated("hull plating vessel Kestrel-7", true, Default::default(), 1)?;
    assert_eq!(hits[0].hit.pointer_id, id);
    let hot = engine.recall_and_mount(hits[0].hit.pointer_id, MountMode::Sharp, 0)?;
    let sharp = answer(&mut engine, false)?;
    assert_eq!(sharp, "Wave");
    fs::write(
        &path,
        "Entry: The hull plating of vessel Kestrel-7 is Steel.\n",
    )?;
    let stale = check_coherency(engine.index().get(&id).unwrap(), engine.policy(), true)?;
    assert!(matches!(stale, CoherencyStatus::Stale { .. }));
    let refreshed = engine
        .refresh_if_stale(id, true)?
        .ok_or("expected changed source")?;
    assert_eq!(
        refreshed.old_bokeh_page_id.as_deref(),
        Some(hot.page_id.as_str())
    );
    let updated = answer(&mut engine, false)?;
    println!("open_nvidia_fds=0 closed={closed} sharp={sharp} updated={updated} stale_us={} excerpt_tokens=0",stale.elapsed_us());
    assert_eq!(updated, "Steel");
    fs::write(
        &path,
        "Entry: The hull plating of vessel Kestrel-7 is Wave.\n",
    )?;
    let reverted = engine
        .refresh_if_stale(refreshed.new_pointer_id, true)?
        .ok_or("expected reverted source")?;
    assert_eq!(reverted.new_pointer_id, id);
    assert_eq!(reverted.new_page_id, hot.page_id);
    assert_eq!(reverted.old_bokeh_delta, None);
    assert_eq!(
        engine.fovea().pool_get_page_meta(&hot.page_id)?.mode,
        fovea_kv::PageMode::Sharp
    );
    Ok(())
}
