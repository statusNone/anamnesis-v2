// SPDX-License-Identifier: MIT
use anamnesis_v2::{count_open_nvidia_fds, sha256_bytes, JepaProjector, JEPA_DIM};
use std::{env, fs, path::Path, time::Instant};

// Read the stored, little-endian FP32 NumPy v1 arrays in the reference NPZ.
// Use central directory sizes since NumPy can write ZIP64 local headers.
fn reference_shape(npz: &[u8], name: &str, shape: &[usize]) -> Vec<f32> {
    let u16_at = |i| u16::from_le_bytes([npz[i], npz[i + 1]]) as usize;
    let u32_at = |i| u32::from_le_bytes(npz[i..i + 4].try_into().unwrap()) as usize;
    let end = npz.len() - 22;
    assert_eq!(u32_at(end), 0x06054b50);
    let mut pos = u32_at(end + 16);
    for _ in 0..u16_at(end + 10) {
        assert_eq!(u32_at(pos), 0x02014b50);
        let name_end = pos + 46 + u16_at(pos + 28);
        if &npz[pos + 46..name_end] == name.as_bytes() {
            assert_eq!(u16_at(pos + 10), 0, "expected uncompressed NPZ");
            let local = u32_at(pos + 42);
            assert_eq!(u32_at(local), 0x04034b50);
            let start = local + 30 + u16_at(local + 26) + u16_at(local + 28);
            let data = &npz[start..start + u32_at(pos + 24)];
            assert_eq!(anamnesis_v2::crc32_ieee(data), u32_at(pos + 16) as u32);
            assert_eq!(&data[..8], b"\x93NUMPY\x01\x00");
            let offset = 10 + u16_at(start + 8);
            let header = std::str::from_utf8(&data[10..offset]).unwrap();
            assert!(header.contains("'descr': '<f4'"));
            assert!(header.contains("'fortran_order': False"));
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let suffix = if shape.len() == 1 { "," } else { "" };
            assert!(header.contains(&format!("'shape': ({dims}{suffix})")));
            assert_eq!(data.len() - offset, shape.iter().product::<usize>() * 4);
            return data[offset..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
        }
        pos = name_end + u16_at(pos + 30) + u16_at(pos + 32);
    }
    panic!("missing reference array {name}")
}

#[test]
fn live_dense_parity() {
    let (Some(weights), Some(vectors)) = (
        env::var_os("ANAMNESIS_TEST_DENSE_JEPA_V2_PATH"),
        env::var_os("ANAMNESIS_TEST_PARITY_NPZ"),
    ) else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_DENSE_JEPA_V2_PATH or ANAMNESIS_TEST_PARITY_NPZ not set");
        return;
    };
    assert_eq!(count_open_nvidia_fds(), 0);
    let proj = JepaProjector::load_from_path(Path::new(&weights)).unwrap();
    assert_eq!(
        proj.fingerprint(),
        sha256_bytes(&fs::read(weights).unwrap())[..8]
    );
    let npz = fs::read(vectors).unwrap();
    let x = reference_shape(&npz, "x_in.npy", &[100, 2560]);
    let y = reference_shape(&npz, "y_dense.npy", &[100, JEPA_DIM]);
    let mut max_err = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut times = Vec::new();
    for (input, expected) in x
        .as_chunks::<2560>()
        .0
        .iter()
        .zip(y.as_chunks::<JEPA_DIM>().0.iter())
    {
        let start = Instant::now();
        let out = proj.project_f32(input).unwrap();
        times.push(start.elapsed());
        let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (&a, &b) in out.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            max_err = max_err.max((a - b).abs());
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        assert!((aa - 1.0).abs() < 1e-6 && bb > 0.0);
        min_cos = min_cos.min(dot / (aa * bb).sqrt());
    }
    assert_eq!(times.len(), 100);
    times.sort();
    eprintln!(
        "dense n=100 max_abs_err={max_err:.9e} min_cos={min_cos:.15} median={:?} p95={:?}",
        (times[49] + times[50]) / 2,
        times[94]
    );
    assert!(max_err <= 1e-5 && min_cos >= 0.999999);
    assert_eq!(count_open_nvidia_fds(), 0);
}

fn synthetic() -> (String, Vec<u8>) {
    let mut fields = Vec::new();
    let mut data = Vec::new();
    for (name, shape, init) in [
        ("in_norm.weight", vec![2560], 1.0f32),
        ("in_norm.bias", vec![2560], 0.0),
        ("ffn.w_gate.weight", vec![128, 2560], 0.0),
        ("ffn.w_up.weight", vec![128, 2560], 0.0),
        ("ffn.w_down.weight", vec![512, 128], 0.0),
        ("skip.weight", vec![512, 2560], 0.0),
        ("out_norm.weight", vec![512], 1.0),
        ("out_norm.bias", vec![512], 0.0),
    ] {
        let start = data.len();
        let mut weights = vec![init; shape.iter().product()];
        match name {
            "ffn.w_gate.weight" => weights[0] = 1.0,
            "ffn.w_up.weight" => weights[1] = 1.0,
            "ffn.w_down.weight" => weights[128] = 2.0,
            "skip.weight" => weights[0] = 1.0,
            _ => {}
        }
        data.extend(weights.into_iter().flat_map(f32::to_le_bytes));
        let end = data.len();
        fields.push(format!(
            r#""{name}":{{"dtype":"F32","shape":{shape:?},"data_offsets":[{start},{end}]}}"#
        ));
    }
    (format!("{{{}}}", fields.join(",")), data)
}

fn checkpoint(header: &str, data: &[u8]) -> Vec<u8> {
    [
        &(header.len() as u64).to_le_bytes()[..],
        header.as_bytes(),
        data,
    ]
    .concat()
}

#[test]
fn dense_synthetic_skip_and_swiglu() {
    let (header, data) = synthetic();
    let bytes = checkpoint(&header, &data);
    let proj = JepaProjector::from_bytes(&bytes).unwrap();
    assert_eq!(
        (proj.in_dim(), proj.hidden_dim(), proj.out_dim()),
        (2560, 128, 512)
    );
    assert_eq!(proj.fingerprint(), sha256_bytes(&bytes)[..8]);
    assert!(proj.to_anmj_bytes(false).is_err());
    assert!(proj.project_f32(&[0.0; 2560]).is_err());
    assert!(proj.project_f32(&[f32::NAN; 2560]).is_err());
    assert!(proj.project_f32(&[1.0; 512]).is_err());

    // For alternating inputs only the skip at 0 and the FFN at 1 survive.
    // The final L2 normalization cancels the common LayerNorm scale.
    let out = proj.project_f32(&[1.0, -1.0].repeat(1280)).unwrap();
    let x = (1.0f64 + 1e-5).sqrt().recip();
    let mut expected = [0.0; 512];
    expected[0] = x;
    expected[1] = -2.0 * x * x / (1.0 + (-x).exp());
    let mean = expected.iter().sum::<f64>() / 512.0;
    let norm = expected
        .iter()
        .map(|v| (v - mean).powi(2))
        .sum::<f64>()
        .sqrt();
    for (v, e) in out.iter().zip(expected) {
        assert!((*v as f64 - (e - mean) / norm).abs() < 1e-6);
    }
}

#[test]
fn dense_rejects_invalid_layout_and_values() {
    let (header, mut data) = synthetic();
    for bad in [
        header.replace("[128, 2560]", "[2560, 128]"),
        header.replace("F32", "BF16"),
        header.replacen('{', r#"{"__metadata__":{"arch":"unknown"},"#, 1),
        header.replacen('{', r#"{"__metadata__":{"hidden_dim":"512"},"#, 1),
        header.replacen(
            '{',
            r#"{"__metadata__":{"arch":"dense_swiglu_v2","arch":"dense_swiglu_v2"},"#,
            1,
        ),
        header.replace("skip.weight", "ffn.w_up.weight"),
        header.replace("[0,10240]", "[1,10240]"),
        header.replace("[0,10240]", "[0,10241]"),
        header.replacen(r#""dtype":"F32""#, r#""dtype":"F32","dtype":"F32""#, 1),
    ] {
        assert_ne!(bad, header);
        assert!(JepaProjector::from_bytes(&checkpoint(&bad, &data)).is_err());
    }
    assert!(JepaProjector::from_bytes(&checkpoint(&header, &data[1..])).is_err());
    data.push(0);
    assert!(JepaProjector::from_bytes(&checkpoint(&header, &data)).is_err());
    data.pop();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        data[..4].copy_from_slice(&bad.to_le_bytes());
        assert!(JepaProjector::from_bytes(&checkpoint(&header, &data)).is_err());
    }
    data.fill(0);
    assert!(JepaProjector::from_bytes(&checkpoint(&header, &data)).is_err());
}

#[test]
fn dense_file_rejects_symlink_fifo_and_device_without_blocking() {
    let dir = env::temp_dir().join(format!("dense_test_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let file = dir.join("weights.safetensors");
    let (header, data) = synthetic();
    fs::write(&file, checkpoint(&header, &data)).unwrap();
    JepaProjector::load_from_path(&file).unwrap();
    let link = dir.join("link");
    let fifo = dir.join("fifo");
    std::os::unix::fs::symlink(&file, &link).unwrap();
    assert!(std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    for path in [link.as_path(), fifo.as_path(), Path::new("/dev/null")] {
        let start = Instant::now();
        assert!(JepaProjector::load_from_path(path).is_err());
        assert!(start.elapsed().as_millis() < 500);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn live_maxsim_parity_and_cpu_scan() {
    let Some(root) = env::var_os("ANAMNESIS_TEST_MAXSIM_DIR") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MAXSIM_DIR not set");
        return;
    };
    let root = Path::new(&root);
    assert_eq!(count_open_nvidia_fds(), 0);
    let proj = JepaProjector::load_from_path(&root.join("v31_maxsim_std.safetensors")).unwrap();
    let npz = fs::read(root.join("rust_parity_vectors_100.npz")).unwrap();
    let mut err = 0f32;
    let mut cos = 1f64;
    let mut project = |x: &str, y: &str, sub: bool| {
        let shape = |d| if sub { vec![100, 4, d] } else { vec![100, d] };
        let inputs = reference_shape(&npz, x, &shape(2560));
        let expected = reference_shape(&npz, y, &shape(512));
        inputs
            .as_chunks::<2560>()
            .0
            .iter()
            .zip(expected.as_chunks::<512>().0.iter())
            .map(|(input, row)| {
                let actual = proj.project_f32(input).unwrap();
                let (mut dot, mut aa, mut bb) = (0., 0., 0.);
                for (&a, &b) in actual.iter().zip(row) {
                    err = err.max((a - b).abs());
                    let (a, b) = (a as f64, b as f64);
                    dot += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                cos = cos.min(dot / (aa * bb).sqrt());
                actual
            })
            .collect::<Vec<_>>()
    };
    let queries = project("x_q.npy", "v31_maxsim_std_yq.npy", false);
    project("x_d.npy", "v31_maxsim_std_yd.npy", false);
    let subs = project("x_sub4.npy", "v31_maxsim_std_ysub4.npy", true);
    let diag = reference_shape(&npz, "v31_maxsim_std_maxsim_diag.npy", &[100]);
    let mut maxsim_err = 0f32;
    for ((q, anchors), gold) in queries.iter().zip(subs.as_chunks::<4>().0.iter()).zip(diag) {
        let score = anamnesis_v2::maxsim_scores(q, anchors, &[0.; 4], &[4]).unwrap()[0];
        maxsim_err = maxsim_err.max((score - gold).abs());
    }
    eprintln!("600 vectors err={err:e} cosine={cos:.12} diagonal={maxsim_err:e}");
    assert!(err <= 1e-5 && cos >= 0.999999 && maxsim_err <= 1e-5);
    let bank = fs::read(root.join("v31_winner_maxsim_30book_bank_f32.npz")).unwrap();
    let queries = reference_shape(&bank, "q_l30_f32.npy", &[40, 2560]);
    let anchors: Vec<[f32; 512]> = reference_shape(&bank, "u_cent.npy", &[21776, 512])
        .as_chunks::<512>()
        .0
        .to_vec();
    let penalties = reference_shape(&bank, "pen.npy", &[21776]);
    let gold = reference_shape(&bank, "scores_ref.npy", &[40, 5444]);
    let mut times = vec![];
    let mut score_err = 0f32;
    let mut exact = 0;
    for (x, y) in queries
        .as_chunks::<2560>()
        .0
        .iter()
        .zip(gold.as_chunks::<5444>().0.iter())
    {
        let q = proj.project_f32(x).unwrap();
        let start = Instant::now();
        let scores = anamnesis_v2::maxsim_scores(&q, &anchors, &penalties, &[4; 5444]).unwrap();
        times.push(start.elapsed());
        for (s, g) in scores.iter().zip(y) {
            score_err = score_err.max((s - g).abs());
        }
        let top = |v: &[f32]| {
            let mut ord: Vec<_> = (0..v.len()).collect();
            ord.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            ord.truncate(5);
            ord
        };
        exact += usize::from(top(&scores) == top(y));
    }
    times.sort();
    eprintln!(
        "bank 21776 median={:?} p95={:?} err={score_err:e} exact_top5={exact}/40",
        (times[19] + times[20]) / 2,
        times[37]
    );
    assert!(score_err <= 1e-5);
    assert_eq!(exact, 40);
    assert_eq!(count_open_nvidia_fds(), 0);
}
