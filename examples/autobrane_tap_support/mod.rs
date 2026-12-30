//! Local publisher and synthetic model used by the demo and integration tests.
use anamnesis_v2::{autobrane_tap::*, *};
use std::{
    fs, io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{ffi::OsStrExt, fs::DirBuilderExt, net::UnixListener},
    },
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub struct Scratch(pub PathBuf);
impl Scratch {
    pub fn new() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "autobrane-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub fn listen(path: &Path) -> io::Result<UnixListener> {
    #[repr(C)]
    struct Address {
        family: u16,
        path: [u8; 108],
    }
    unsafe extern "C" {
        fn socket(domain: i32, kind: i32, protocol: i32) -> i32;
        fn bind(fd: i32, addr: *const Address, len: u32) -> i32;
        fn listen(fd: i32, backlog: i32) -> i32;
    }
    let mut address = Address {
        family: 1,
        path: [0; 108],
    };
    let bytes = path.as_os_str().as_bytes();
    if bytes.is_empty() || bytes.contains(&0) || bytes.len() >= 108 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid socket path",
        ));
    }
    address.path[..bytes.len()].copy_from_slice(bytes);
    let raw = unsafe { socket(1, 5 | 0o2000000, 0) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    if unsafe { bind(fd.as_raw_fd(), &address, (3 + bytes.len()) as u32) } < 0
        || unsafe { listen(raw, 8) } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(UnixListener::from(fd))
}
pub fn frames() -> Vec<TapFrame> {
    let phase = TapPhase::Decode;
    let meta = TapMetaFrame {
        flags: TapMetaFlags(31),
        stream_epoch: 9,
        num_layers: 12,
        hidden_dim: 2,
        vocab_size: 4096,
        wpk_dim: 2,
        wpk_tap_index: 1,
        timestamp_us: 101,
        tap_layers: vec![3, 7],
        model_id: "demo-source".into(),
        family: "demo".into(),
        tap_labels: vec!["early".into(), "late".into()],
    };
    let residual = TapResidualFrame {
        phase,
        num_taps: 2,
        hidden_dim: 2,
        seq: 42,
        token_id: 17,
        pos: 5,
        spec_accepted: 1,
        spec_width: 3,
        reserved: pack_tap_meta(0.75, true, 7.),
        timestamp_us: 103,
        values: vec![0x3f80, 0xc000, 0x3f00, 0],
    };
    let wpk = TapWpkFrame {
        phase,
        seq: 42,
        token_id: 17,
        pos: 5,
        dtype: TapWpkDtype::Float32,
        source_layer: 7,
        source_tap_index: 1,
        flags: TapWpkFlags(1),
        brane_explained_var: 0.75,
        out_of_brane_ratio: 0.5,
        timestamp_us: 105,
        values: vec![1., 0.],
    };
    vec![
        TapFrame::Meta(meta),
        TapFrame::Token(TapTokenFrame {
            phase,
            tokens: vec![23, 17],
            reserved: 0,
            pos: 5,
            timestamp_us: 102,
        }),
        TapFrame::Residual(residual),
        TapFrame::Logit(TapLogitFrame {
            phase,
            seq: 42,
            token_id: 17,
            pos: 5,
            flags: TapLogitFlags(127),
            entropy_nats: 3.5,
            top1_prob: 0.5,
            top2_margin: 0.25,
            varentropy: 1.5,
            eff_temp: 0.75,
            selected_prob: 0.125,
            timestamp_us: 104,
        }),
        TapFrame::Wpk(wpk.clone()),
        TapFrame::Wpk(TapWpkFrame {
            dtype: TapWpkDtype::BFloat16,
            timestamp_us: 106,
            ..wpk
        }),
        TapFrame::Attn(TapAttnFrame {
            phase,
            seq: 42,
            token_id: 17,
            pos: 5,
            num_layers: 1,
            num_bands: 2,
            timestamp_us: 107,
            masses: vec![0.25, 0.75],
        }),
    ]
}
pub fn routing(
    root: &Path,
) -> std::result::Result<(PackCatalog, ProcrustesMap), Box<dyn std::error::Error>> {
    fs::write(root.join("pointers.anmp"), PointerIndex::new().to_bytes()?)?;
    let mut catalog = PackCatalog::new();
    for (id, spine, v) in [
        ("source", "demo-source", [0., 1.]),
        ("aligned", "demo-target", [0., 1.]),
    ] {
        catalog.mount_pack_with_mode(PackSpec::new(id, root), RetrievalMode::DenseOnly)?;
        catalog.set_wpk_centroid(id, spine, WpkCentroid::I8(WpkQuantI8::quantize(&v)?))?;
    }
    let map = ProcrustesMap::new(
        2,
        "demo-source".into(),
        "demo-target".into(),
        vec![0., -1., 1., 0.],
    )?;
    Ok((catalog, map))
}
