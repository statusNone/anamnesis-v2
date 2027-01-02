// SPDX-License-Identifier: MIT
//! Optional, read-only replay of precomputed score rows. See README for layout.
use anamnesis_v2::*;
use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
};

fn take<const N: usize>(r: &mut &[u8]) -> [u8; N] {
    let mut bytes = [0; N];
    r.read_exact(&mut bytes).unwrap();
    bytes
}
#[test]
fn replay_cpu_gate() {
    let Some(path) = std::env::var_os("ANAMNESIS_TEST_SCORE_ROWS") else {
        eprintln!("[SKIPPED: missing score rows fixture] set ANAMNESIS_TEST_SCORE_ROWS");
        return;
    };
    assert_eq!(count_open_nvidia_fds(), 0);
    let data = std::fs::read(path).unwrap();
    let mut r = &data[..];
    let mut suites = BTreeMap::<u8, ([usize; 3], [usize; 3], [usize; 3], [f64; 3])>::new();
    let mut ceilings = BTreeMap::<u8, usize>::new();
    let mut top_two = [0usize; 3];
    let mut divided_first = 0;
    let mut divided_rr = 0.;
    while !r.is_empty() {
        let suite = take::<1>(&mut r)[0];
        let n = u32::from_le_bytes(take(&mut r)) as usize;
        let mut ids = Vec::new();
        let mut bm = Vec::new();
        let mut dense = Vec::new();
        let mut gold = HashSet::new();
        for _ in 0..n {
            let id = PointerId(take(&mut r));
            ids.push(id);
            bm.push(f64::from_le_bytes(take(&mut r)));
            dense.push(f32::from_le_bytes(take(&mut r)));
            if take::<1>(&mut r) == [1] {
                gold.insert(id);
            }
        }
        assert!(!gold.is_empty());
        let hits = SaturationGateConfig::default()
            .rank(&ids, &bm, &dense, n)
            .unwrap();
        let (regimes, top1, top5, mrr) = suites.entry(suite).or_default();
        regimes[hits[0].regime as usize] += 1;
        let mut lexical: Vec<_> = (0..n).collect();
        lexical.sort_by(|&a, &b| bm[b].total_cmp(&bm[a]).then(ids[a].cmp(&ids[b])));
        let mut semantic = lexical.clone();
        semantic.sort_by(|&a, &b| dense[b].total_cmp(&dense[a]).then(ids[a].cmp(&ids[b])));
        let divided = SaturationGateConfig::default()
            .with_top2_diversity(true)
            .rank(&ids, &bm, &dense, n)
            .unwrap();
        let within_pool = hits
            .iter()
            .max_by(|a, b| {
                a.hit
                    .semantic_score
                    .total_cmp(&b.hit.semantic_score)
                    .then(b.hit.pointer_id.cmp(&a.hit.pointer_id))
            })
            .unwrap();
        let can_win = gold.contains(&ids[lexical[0]])
            || (hits[0].regime != RetrievalRegime::Sharp
                && gold.contains(&within_pool.hit.pointer_id));
        *ceilings.entry(suite).or_default() += usize::from(can_win);
        let divided_rank = divided
            .iter()
            .position(|h| gold.contains(&h.hit.pointer_id));
        divided_first += usize::from(divided_rank == Some(0));
        divided_rr += divided_rank.map_or(0., |r| 1. / (1 + r) as f64);
        for (total, rank) in top_two.iter_mut().zip([
            lexical.iter().position(|&i| gold.contains(&ids[i])),
            hits.iter().position(|h| gold.contains(&h.hit.pointer_id)),
            divided_rank,
        ]) {
            *total += usize::from(rank.is_some_and(|r| r < 2));
        }
        for (j, rank) in [
            lexical.iter().position(|&i| gold.contains(&ids[i])),
            semantic.iter().position(|&i| gold.contains(&ids[i])),
            hits.iter().position(|h| gold.contains(&h.hit.pointer_id)),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(k) = rank {
                top1[j] += usize::from(k == 0);
                top5[j] += usize::from(k < 5);
                mrr[j] += 1. / (1 + k) as f64;
            }
        }
    }
    assert_eq!(
        ceilings,
        BTreeMap::from([(30, 27), (5, 27), (1, 60), (2, 35)])
    );
    assert_eq!(top_two, [159, 170, 170]);
    assert_eq!(divided_first, 150);
    assert!((divided_rr / 189. - 0.867535443).abs() < 1e-9);
    assert_eq!(suites.len(), 4);
    for (s, (regimes, t1, t5, mrr)) in suites {
        let n = regimes.iter().sum::<usize>();
        let expected = match s {
            30 => (40, [27, 7, 27], [38, 22, 36]),
            5 => (35, [26, 16, 29], [34, 26, 34]),
            1 => (66, [59, 54, 61], [65, 63, 66]),
            2 => (48, [24, 37, 33], [40, 44, 45]),
            _ => panic!("unknown reference suite"),
        };
        assert_eq!((n, t1, t5), expected);
        eprintln!(
            "suite {s} n={n} regimes={regimes:?} top1={t1:?} top5={t5:?} mrr={:.6?}",
            mrr.map(|x| x / n as f64)
        );
    }
    assert_eq!(count_open_nvidia_fds(), 0);
}
