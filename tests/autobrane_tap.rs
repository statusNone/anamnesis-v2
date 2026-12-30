// SPDX-License-Identifier: MIT
#![cfg(target_os = "linux")]
#[path = "../examples/autobrane_tap_support/mod.rs"]
mod publisher;
use anamnesis_v2::autobrane_tap::*;
use publisher::{frames, listen, routing, Scratch};
use std::{io::Write, time::Duration};
fn all() -> Vec<TapFrame> {
    let mut known = frames();
    if let TapFrame::Residual(f) = &known[2] {
        known.push(TapFrame::Xeno(f.clone()))
    }
    known
}

#[test]
fn every_wire_header_and_payload() {
    for f in all() {
        let bytes = encode_frame(&f).unwrap();
        let (header, payload) = match &f {
            TapFrame::Meta(m) => (
                48,
                4 * m.tap_layers.len()
                    + m.model_id.len()
                    + m.family.len()
                    + m.tap_labels.join("\0").len(),
            ),
            TapFrame::Residual(r) | TapFrame::Xeno(r) => (40, r.values.len() * 2),
            TapFrame::Token(t) => (24, t.tokens.len() * 4),
            TapFrame::Logit(_) => (56, 0),
            TapFrame::Wpk(w) => (
                48,
                w.values.len()
                    * if w.dtype == TapWpkDtype::Float32 {
                        4
                    } else {
                        2
                    },
            ),
            TapFrame::Attn(a) => (32, 4 * a.masses.len()),
            _ => unreachable!(),
        };
        assert_eq!(bytes.len(), header + payload);
        assert_eq!(decode_frame(&bytes).unwrap(), f);
        for end in 0..bytes.len() {
            assert!(decode_frame(&bytes[..end]).is_err(), "{f:?} cut at {end}")
        }
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(decode_frame(&bad).is_err());
        for v in [0, 2] {
            let mut bad = bytes.clone();
            bad[4] = v;
            assert!(decode_frame(&bad).is_err())
        }
        if !matches!(f, TapFrame::Meta(_)) {
            let mut bad = bytes;
            bad[6] = 3;
            assert!(decode_frame(&bad).is_err())
        }
    }
}
#[test]
fn meta_and_unknown() {
    let TapFrame::Meta(mut m) = frames().remove(0) else {
        panic!()
    };
    m.model_id.clear();
    m.family.clear();
    m.tap_labels.clear();
    m.tap_layers.clear();
    let f = TapFrame::Meta(m);
    let bytes = encode_frame(&f).unwrap();
    assert_eq!(bytes.len(), 48);
    assert_eq!(decode_frame(&bytes).unwrap(), f);
    let bytes = b"NEXT\xff\xffbody";
    assert_eq!(
        decode_frame(bytes).unwrap(),
        TapFrame::Unknown {
            magic: *b"NEXT",
            version: 65535,
            raw_len: 10
        }
    );
    let mut bad = encode_frame(&frames()[0]).unwrap();
    for pos in [56, 67, 71] {
        let mut b = bad.clone();
        b[pos] = 0xff;
        assert!(decode_frame(&b).is_err())
    }
    bad[24..26].fill(255);
    assert!(decode_frame(&bad).is_err());
}
#[test]
fn fields_shapes_and_finite_vectors() {
    let frames = frames();
    for (idx, offset) in [(2, 8), (6, 20)] {
        let mut bad = encode_frame(&frames[idx]).unwrap();
        bad[offset..offset + 4].fill(255);
        assert!(decode_frame(&bad).is_err())
    }
    let mut dtype = encode_frame(&frames[4]).unwrap();
    dtype[22] = 2;
    assert!(decode_frame(&dtype).is_err());
    for (idx, offset) in [(4, 32), (4, 36), (4, 48), (6, 32)] {
        for val in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut bad = encode_frame(&frames[idx]).unwrap();
            bad[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
            assert!(decode_frame(&bad).is_err())
        }
    }
    let mut bf = encode_frame(&frames[5]).unwrap();
    bf[48..50].copy_from_slice(&0x7fc1u16.to_le_bytes());
    assert!(decode_frame(&bf).is_err());
    let TapFrame::Wpk(mut w) = frames[5].clone() else {
        panic!()
    };
    w.values[0] = f32::MAX;
    assert!(encode_frame(&TapFrame::Wpk(w)).is_err());
}
#[test]
fn partial_logit_validity() {
    let TapFrame::Logit(mut l) = frames().remove(3) else {
        panic!()
    };
    l.flags = TapLogitFlags(1 | 4 | 8 | 16);
    l.varentropy = f32::NAN;
    l.selected_prob = f32::NEG_INFINITY;
    l.eff_temp = f32::INFINITY;
    let b = encode_frame(&TapFrame::Logit(l)).unwrap();
    let TapFrame::Logit(l) = decode_frame(&b).unwrap() else {
        panic!()
    };
    assert_eq!(l.entropy_nats(), Some(3.5));
    assert_eq!(l.top1_prob(), None);
    assert_eq!(l.top2_margin(), Some(0.25));
    assert_eq!(l.varentropy(), None);
    assert_eq!(l.selected_prob(), None);
    assert_eq!(l.eff_temp(), None);
    assert!(is_epistemic_spike(&l, 3., 0.));
    assert!(!is_epistemic_spike(&l, 4., 0.));
    assert_eq!(encode_frame(&TapFrame::Logit(l)).unwrap(), b);
}
#[test]
fn concurrent_subscribers_and_routing() {
    let tmp = Scratch::new().unwrap();
    let path = tmp.0.join("sock");
    let server = listen(&path).unwrap();
    let (catalog, map) = routing(&tmp.0).unwrap();
    let mut clients = Vec::new();
    let mut peers = Vec::new();
    for _ in 0..2 {
        clients.push(AutobraneTapClient::connect(&path).unwrap());
        peers.push(server.accept().unwrap().0)
    }
    for f in frames() {
        let packet = encode_frame(&f).unwrap();
        for peer in &mut peers {
            assert_eq!(peer.write(&packet).unwrap(), packet.len())
        }
    }
    drop(peers);
    for mut client in clients {
        let mut session = AutobraneTapSession::default();
        for f in frames() {
            let received = client
                .recv_frame_timeout(Some(Duration::from_secs(1)))
                .unwrap()
                .unwrap();
            assert_eq!(received, f);
            session.observe(received)
        }
        assert!(client.recv_frame_timeout(None).unwrap().is_none());
        let p = session.paired(42, 5);
        assert!(p.token.is_some() && p.logit.is_some() && p.attn.is_some());
        let w = p.wpk.unwrap();
        assert!(session.paired(41, 5).logit.is_none());
        assert!(session.paired(42, 6).token.is_none());
        assert_eq!(session.route_wpk(&catalog, w, None, 1).unwrap(), ["source"]);
        assert_eq!(
            session.route_wpk(&catalog, w, Some(&map), 1).unwrap(),
            ["aligned"]
        );
        for values in [vec![0., 0.], vec![1.], vec![f32::NAN, 1.]] {
            let mut bad = w.clone();
            bad.values = values;
            assert!(session.route_wpk(&catalog, &bad, Some(&map), 1).is_err())
        }
        session.observe(frames().remove(0));
        assert!(session.paired(42, 5).wpk.is_none());
    }
}
#[test]
fn socket_failures_and_recovery() {
    for p in ["", "bad\0path", &"a".repeat(108)] {
        assert!(matches!(
            AutobraneTapClient::connect(p),
            Err(TapError::Invalid(_))
        ))
    }
    let tmp = Scratch::new().unwrap();
    let path = tmp.0.join("sock");
    let server = listen(&path).unwrap();
    let mut c = AutobraneTapClient::connect_with_buffers(path, 1 << 20, 6).unwrap();
    let mut peer = server.accept().unwrap().0;
    assert!(c
        .recv_frame_timeout(Some(Duration::from_millis(7)))
        .unwrap()
        .is_none());
    assert_eq!(peer.write(b"NEXT\x01\0long").unwrap(), 10);
    assert_eq!(peer.write(b"NEXT\x01\0").unwrap(), 6);
    drop(peer);
    assert!(matches!(
        c.recv_frame_timeout(None),
        Err(TapError::FrameTruncated)
    ));
    assert!(matches!(
        c.recv_frame_timeout(None),
        Ok(Some(TapFrame::Unknown { raw_len: 6, .. }))
    ));
    assert!(c.recv_frame_timeout(None).unwrap().is_none());
}

#[test]
fn mutated_known_packets_fail_or_remain_lossless() {
    // Systematically corrupt each byte. If a mutation still represents a known
    // frame, its header and complete payload must survive Rust re-encoding.
    for frame in all() {
        let bytes = encode_frame(&frame).unwrap();
        for i in 4..bytes.len() {
            for delta in [1, 0x80, 0xff] {
                let mut mutated = bytes.clone();
                mutated[i] ^= delta;
                if let Ok(valid) = decode_frame(&mutated) {
                    assert_eq!(encode_frame(&valid).unwrap(), mutated);
                }
            }
        }
    }
}

#[test]
fn unload_clears_telemetry_and_rejects_routing() {
    let tmp = Scratch::new().unwrap();
    let (catalog, _) = routing(&tmp.0).unwrap();
    for unload_id in ["demo-source", ""] {
        let mut session = AutobraneTapSession::default();
        for frame in frames() {
            session.observe(frame);
        }
        let paired = session.paired(42, 5);
        assert!(paired.logit.is_some() && paired.token.is_some() && paired.attn.is_some());
        let stale = paired.wpk.unwrap().clone();
        assert_eq!(
            session.route_wpk(&catalog, &stale, None, 1).unwrap(),
            ["source"]
        );

        let mut unload = session.meta.clone().unwrap();
        unload.flags = TapMetaFlags(0);
        unload.model_id = unload_id.into();
        unload.wpk_dim = 0;
        session.observe(TapFrame::Meta(unload));
        let cleared = session.paired(42, 5);
        assert!(
            cleared.wpk.is_none()
                && cleared.logit.is_none()
                && cleared.token.is_none()
                && cleared.attn.is_none()
        );
        assert!(matches!(
            session.route_wpk(&catalog, &stale, None, 1),
            Err(TapError::Invalid("no active model loaded"))
        ));
    }
}

#[test]
fn empty_catalog_uses_advertised_wpk_dimension() {
    let mut session = AutobraneTapSession::default();
    for frame in frames() {
        session.observe(frame);
    }
    let wpk = session.wpk.clone().unwrap();
    let catalog = anamnesis_v2::PackCatalog::new();
    assert_eq!(wpk.values.len(), 2);
    assert!(session
        .route_wpk(&catalog, &wpk, None, 1)
        .unwrap()
        .is_empty());
    let mut meta = session.meta.clone().unwrap();
    meta.wpk_dim = 3;
    session.observe(TapFrame::Meta(meta.clone()));
    assert!(session.route_wpk(&catalog, &wpk, None, 1).is_err());
    meta.wpk_dim = 0;
    session.observe(TapFrame::Meta(meta));
    assert!(session.route_wpk(&catalog, &wpk, None, 1).is_err());
}

#[test]
fn optional_wpk_tap_index_preserves_zero() {
    let TapFrame::Meta(mut meta) = frames().remove(0) else {
        panic!("expected IMET")
    };
    for (index, expected) in [(0, Some(0)), (1, Some(1)), (NO_WPK_TAP_INDEX, None)] {
        meta.wpk_tap_index = index;
        assert_eq!(meta.wpk_tap_index_opt(), expected);
    }
}

#[test]
fn studio_paths_and_absent_listener() -> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::net::UnixDatagram;
    for path in ["", "inside\0nul", &"a".repeat(108)] {
        assert!(matches!(
            AutobraneTapPublisher::new(path),
            Err(TapError::Invalid(_))
        ));
    }
    AutobraneTapPublisher::new("a".repeat(107))?;
    let scratch = Scratch::new()?;
    let path = scratch.0.join("studio.sock");
    let publisher = AutobraneTapPublisher::new(&path)?;
    assert!(!publisher.send_bytes(b"missing")?);
    drop(UnixDatagram::bind(&path)?);
    assert!(!publisher.send_bytes(b"unbound")?);
    Ok(())
}

#[test]
fn studio_packet_delivery_and_backpressure() -> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::net::UnixDatagram;
    let scratch = Scratch::new()?;
    let path = scratch.0.join("studio.sock");
    let receiver = UnixDatagram::bind(&path)?;
    receiver.set_read_timeout(Some(Duration::from_secs(2)))?;
    let publisher = AutobraneTapPublisher::new(path)?;
    let mut buffer = [0; 1024];
    for frame in all() {
        let wire = encode_frame(&frame)?;
        assert!(publisher.send_frame(&frame)?);
        let len = receiver.recv(&mut buffer)?;
        assert_eq!(&buffer[..len], wire);
        assert_eq!(decode_frame(&buffer[..len])?, frame);
    }
    assert!(matches!(
        publisher.send_bytes(&[]),
        Err(TapError::Invalid(_))
    ));
    assert!(matches!(
        publisher.send_bytes(&vec![0; 9 << 20]),
        Err(TapError::Invalid(_))
    ));
    assert!(matches!(
        publisher.send_frame(&TapFrame::Unknown {
            magic: *b"TEST",
            version: 1,
            raw_len: 6
        }),
        Err(TapError::Invalid(_))
    ));
    let max_queue: usize = std::fs::read_to_string("/proc/sys/net/unix/max_dgram_qlen")?
        .trim()
        .parse()?;
    for _ in 0..max_queue + 2 {
        if !publisher.send_bytes(b"fill")? {
            receiver.recv(&mut buffer)?;
            assert!(publisher.send_bytes(b"resumed")?);
            return Ok(());
        }
    }
    Err("queue did not apply backpressure".into())
}
