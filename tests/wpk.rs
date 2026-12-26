// SPDX-License-Identifier: MIT
use anamnesis_v2::*;
use std::{
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("wpk-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn projected_cosines_agree_across_precisions() -> Result<()> {
    let ties = WpkQuantI8::quantize(&[127., 0.5, 1.5, -2.5])?;
    assert_eq!(ties.values(), &[127, 0, 2, -2]);
    assert!(WpkQuantI8::quantize(&[f32::MAX]).is_err());
    let n = 256;
    let mut weights = vec![0.; n * (n + 1)];
    for i in 0..n {
        weights[i * (n + 1) + i] = 1.;
    }
    let basis = WpkBasis::new(n + 1, n, weights, Some(vec![1.; n + 1]))?;
    let a: Vec<_> = (0..=n).map(|i| (i as f32 * 0.12).sin() + 1.).collect();
    let b: Vec<_> = (0..=n)
        .map(|i| (i as f32 * 0.12 + 0.4).sin() + 1.)
        .collect();
    let x = basis.project_f32(&a)?;
    let y = basis.project_f32(&b)?;
    let exact = x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
    let hx = basis.project_f16(&a)?;
    let qx = basis.project_i8(&a)?;
    assert_eq!(hx.len() * 2, 512);
    assert_eq!(qx.values().len(), 256);
    assert!((cosine_f16(&hx, &basis.project_f16(&b)?)? - exact).abs() < 0.01);
    assert!((cosine_i8(&qx, &basis.project_i8(&b)?)? - exact).abs() < 0.01);
    assert!(x
        .iter()
        .zip(qx.dequantize())
        .all(|(x, q)| (x - q).abs() <= qx.scale() * 0.501));
    assert!(basis.project_i8(&vec![1.; n + 1]).is_err());
    assert!(basis.project_f32(&[0.]).is_err());
    assert!(basis.project_f16(&vec![f32::NAN; n + 1]).is_err());
    assert!(cosine_f16(&[0], &[0]).is_err());
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}
#[test]
fn rotated_maps_round_trip_at_storage_precision() -> Result<()> {
    let dir = Scratch::new("rotation");
    let path = dir.0.join("rotation.anmx");
    let dim = 256;
    let mut weights = vec![0.; dim * dim];
    let s = std::f32::consts::FRAC_1_SQRT_2;
    for i in (0..dim).step_by(2) {
        weights[i * dim + i] = s;
        weights[i * dim + i + 1] = -s;
        weights[(i + 1) * dim + i] = s;
        weights[(i + 1) * dim + i + 1] = s;
    }
    let basis = WpkBasis::new(dim, dim, weights.clone(), None)?;
    let map = ProcrustesMap::new(dim, "left".into(), "right".into(), weights)?;
    let mut x = vec![0.; dim];
    x[0] = 1.;
    for format in [WeightFormat::F32, WeightFormat::F16] {
        map.save_with_format(&path, format)?;
        let loaded = ProcrustesMap::load(&path)?;
        let y = loaded.map_forward(&x)?;
        assert!((y[1] - s).abs() < 0.001);
        let z = loaded.map_inverse(&y)?;
        let err = x
            .iter()
            .zip(z)
            .map(|(u, v)| (u - v).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            err < if format == WeightFormat::F32 {
                1e-5
            } else {
                5e-3
            }
        );
        basis.save_with_format(&path, format)?;
        let projected = WpkBasis::load(&path)?.project_f32(&x)?;
        assert!((projected[1] - s).abs() < 1e-6);
    }
    assert!(map.map_inverse(&[]).is_err());
    assert!(map.map_forward(&vec![f32::INFINITY; dim]).is_err());
    Ok(())
}

fn corrupt_files(map: bool) -> Result<()> {
    let dir = Scratch::new(if map { "map" } else { "basis" });
    let path = dir.0.join("matrix");
    let load = |p: &Path| {
        if map {
            ProcrustesMap::load(p).map(|_| ())
        } else {
            WpkBasis::load(p).map(|_| ())
        }
    };
    let p = ProcrustesMap::new(2, "A".into(), "B".into(), vec![0., -1., 1., 0.])?;
    let w = WpkBasis::new(2, 2, vec![0., -1., 1., 0.], Some(vec![3., 4.]))?;
    for fmt in [WeightFormat::F32, WeightFormat::F16] {
        if map {
            p.save_with_format(&path, fmt)?;
        } else {
            w.save_with_format(&path, fmt)?;
        }
        load(&path)?;
        let valid = fs::read(&path).unwrap();
        let end = valid.len() - 4;
        let good = &valid[..end];
        let mut bad_crc = valid.clone();
        bad_crc[end] ^= 1;
        fs::write(&path, &bad_crc).unwrap();
        assert!(load(&path).is_err());
        let reject = |mut body: Vec<u8>| {
            body.extend(crc32_ieee(&body).to_le_bytes());
            fs::write(&path, body).unwrap();
            assert!(load(&path).is_err());
        };
        let change = |offset: usize, bytes: &[u8]| {
            let mut body = good.to_vec();
            body[offset..offset + bytes.len()].copy_from_slice(bytes);
            reject(body);
        };
        change(0, b"BADMAGIC");
        change(8, &[0; 4]);
        change(if map { 12 } else { 16 }, &u32::MAX.to_le_bytes());
        reject(good[..end - 1].to_vec());
        let mut long = good.to_vec();
        long.push(0);
        reject(long);
        if map {
            change(20, &[0xff]);
            change(20, &[0]);
            change(16, &u32::MAX.to_le_bytes());
        }
        let start = if map { 26 } else { 28 };
        match fmt {
            WeightFormat::F16 => {
                for bits in [0x7c00u16, 0xfc00, 0x7e00, 0x7fff, 0x7c01, 0xffff, 0x4000] {
                    change(start, &bits.to_le_bytes());
                }
            }
            WeightFormat::F32 => {
                for val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.] {
                    change(start, &val.to_le_bytes());
                }
            }
        }
        fs::write(&path, &valid).unwrap();
    }
    let link = dir.0.join("link");
    symlink(&path, &link).unwrap();
    assert!(load(&link).is_err());
    assert!(load(&dir.0).is_err());
    let fifo = dir.0.join("fifo");
    assert!(Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    let start = Instant::now();
    assert!(load(&fifo).is_err());
    assert!(start.elapsed() < Duration::from_millis(500));
    fs::File::create(&path)
        .unwrap()
        .set_len((64 << 20) + 1)
        .unwrap();
    assert!(load(&path).is_err());
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}
#[test]
fn reject_damaged_basis_files() -> Result<()> {
    corrupt_files(false)
}
#[test]
fn reject_damaged_map_files() -> Result<()> {
    corrupt_files(true)
}

#[test]
fn void_scores_follow_peak_and_disagreement_formula() -> Result<()> {
    let present = EpistemicVoidSignal::from_scores(24., 0.5, 2., 1., false)?;
    let disputed = EpistemicVoidSignal::from_scores(24., 0.5, 2., 1., true)?;
    assert_eq!(present.presence_score, 3.);
    assert_eq!(disputed.presence_score, 2.5);
    assert!(!present.is_likely_void(DEFAULT_HEURISTIC_VOID_THRESHOLD));
    assert!(EpistemicVoidSignal::default().is_likely_void(DEFAULT_HEURISTIC_VOID_THRESHOLD));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..4 {
            let mut a = [1.; 4];
            a[i] = bad;
            assert!(EpistemicVoidSignal::from_scores(a[0], a[1], a[2], a[3], false).is_err());
        }
    }
    Ok(())
}
