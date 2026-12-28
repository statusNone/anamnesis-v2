// SPDX-License-Identifier: MIT
use anamnesis_v2::{optical_diff, DiffConfig};

#[test]
fn bounded_diff_edge_cases() {
    for (a, b, counts) in [
        ("", "", (0, 0, 0)),
        ("alpha", "alpha", (0, 0, 1)),
        ("", "a", (1, 0, 0)),
        ("a", "", (0, 1, 0)),
        ("abc", "abd", (1, 1, 0)),
        ("看雪。春到！🍑", "看雪。夏到！🍑", (1, 1, 2)),
        ("One. Old. Last.", "One. New. Last.", (1, 1, 2)),
        ("a\nb\nc", "d\ne\nf", (3, 3, 0)),
    ] {
        let d = optical_diff("first", a, "last", b, Default::default());
        assert_eq!(
            (d.added_units, d.removed_units, d.unchanged_units),
            counts,
            "{a} {b}"
        );
        assert!(!d.fell_back_to_summary);
    }
    for (a, b) in [
        ("🐶".repeat(100_000), "x".into()),
        ("a\n".repeat(80), "b\n".repeat(80)),
        ("z\n".repeat(10_000), "".into()),
    ] {
        let d = optical_diff("a", &a, "b", &b, Default::default());
        assert!(d.fell_back_to_summary && d.text.len() < 1024);
    }
}

#[test]
fn myers_matches_small_lcs_oracle() {
    for a in 1..64u32 {
        for b in 1..64u32 {
            let words = |n: u32| {
                (0..31 - n.leading_zeros())
                    .map(|k| if n & (1 << k) == 0 { "a" } else { "b" })
                    .collect::<Vec<_>>()
            };
            let (aa, bb) = (words(a), words(b));
            let mut lcs = vec![vec![0; bb.len() + 1]; aa.len() + 1];
            for (i, x) in aa.iter().enumerate() {
                for (j, y) in bb.iter().enumerate() {
                    lcs[i + 1][j + 1] = if x == y {
                        lcs[i][j] + 1
                    } else {
                        lcs[i][j + 1].max(lcs[i + 1][j])
                    };
                }
            }
            let d = optical_diff("a", &aa.join("\n"), "b", &bb.join("\n"), Default::default());
            assert_eq!(d.unchanged_units, lcs[aa.len()][bb.len()]);
            assert_eq!(d.unchanged_units + d.added_units, bb.len());
            assert_eq!(d.unchanged_units + d.removed_units, aa.len());
        }
    }
}

#[test]
fn typical_diff_latency() {
    let a=(0..20).map(|i|format!("The inspection record for station {i} lists the annual service interval as sixteen weeks.")).collect::<Vec<_>>().join("\n");
    let b = a.replacen("sixteen", "twelve", 1);
    let mut times = Vec::new();
    for _ in 0..201 {
        let d = optical_diff("manual one", &a, "manual two", &b, DiffConfig::default());
        assert_eq!(d.unchanged_units, 19);
        times.push(d.diff_us);
    }
    times.sort_unstable();
    println!("Myers median {} us", times[100]);
    assert!(times[100] < 50);
}
