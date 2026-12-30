// SPDX-License-Identifier: MIT
#[cfg(target_os = "linux")]
mod autobrane_tap_support;
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use anamnesis_v2::{autobrane_tap::*, count_open_nvidia_fds};
    use autobrane_tap_support::{frames, listen, routing, Scratch};
    use std::{io::Write, path::PathBuf};
    let mut args = std::env::args_os().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "--emit-studio") {
        args.next();
        let publisher = match args.next() {
            Some(path) if !path.as_encoded_bytes().starts_with(b"--") => {
                AutobraneTapPublisher::new(path)?
            }
            None => AutobraneTapPublisher::default_studio()?,
            _ => return Err("--emit-studio takes only an optional socket path".into()),
        };
        if args.next().is_some() {
            return Err("--emit-studio takes only an optional socket path".into());
        }
        return emit_studio(publisher);
    }
    let mut path = None;
    let mut live = false;
    let mut test = false;
    while let Some(arg) = args.next() {
        if arg == "--socket" {
            path = Some(PathBuf::from(
                args.next().ok_or("--socket requires a path")?,
            ))
        } else if arg == "--live" {
            live = true
        } else if arg == "--self-test" {
            test = true
        } else {
            return Err("usage: autobrane_tap_demo [--self-test | --live | --socket PATH | --emit-studio [PATH]]".into());
        }
    }
    if test && (path.is_some() || live) {
        return Err("conflicting socket and self-test options".into());
    }
    let scratch;
    let peer;
    let fixture;
    let mut client = if live || path.is_some() {
        fixture = None;
        AutobraneTapClient::connect(path.unwrap_or_else(|| DEFAULT_TAP_PUB_SOCKET.into()))?
    } else {
        scratch = Scratch::new()?;
        let path = scratch.0.join("pub.sock");
        let server = listen(&path)?;
        let client = AutobraneTapClient::connect(path)?;
        peer = server.accept()?.0;
        let mut sender = &peer;
        for frame in frames() {
            let packet = encode_frame(&frame)?;
            if sender.write(&packet)? != packet.len() {
                return Err("short seqpacket send".into());
            }
        }
        peer.shutdown(std::net::Shutdown::Write)?;
        fixture = Some(routing(&scratch.0)?);
        client
    };
    let mut session = AutobraneTapSession::default();
    while let Some(frame) = client.recv_frame_timeout(None)? {
        match &frame {
            TapFrame::Meta(m) => println!(
                "IMET epoch={} model={} layers={} taps={:?} W_PK={}D",
                m.stream_epoch, m.model_id, m.num_layers, m.tap_layers, m.wpk_dim
            ),
            TapFrame::Token(t) => println!("ITOK pos={} tokens={:?}", t.pos, t.tokens),
            TapFrame::Residual(r) | TapFrame::Xeno(r) => println!(
                "{} seq={} pos={} {}x{} BF16",
                if matches!(frame, TapFrame::Residual(_)) {
                    "ITAP"
                } else {
                    "IXEN"
                },
                r.seq,
                r.pos,
                r.num_taps,
                r.hidden_dim
            ),
            TapFrame::Logit(l) => println!(
                "ILOG seq={} pos={} H={:?} varentropy={:?} spike={}",
                l.seq,
                l.pos,
                l.entropy_nats(),
                l.varentropy(),
                is_epistemic_spike(l, 3., 2.)
            ),
            TapFrame::Wpk(w) => {
                print!(
                    "IXPK seq={} pos={} {:?} {}D",
                    w.seq,
                    w.pos,
                    w.dtype,
                    w.values.len()
                );
                if let Some((catalog, map)) = &fixture {
                    print!(" top-1={:?}", session.route_wpk(catalog, w, Some(map), 1)?)
                }
                println!()
            }
            TapFrame::Attn(a) => println!(
                "IATN seq={} pos={} {}x{} masses={:?}",
                a.seq,
                a.pos,
                a.num_layers,
                a.num_bands,
                &a.masses[..a.masses.len().min(8)]
            ),
            TapFrame::Unknown { .. } => continue,
        }
        session.observe(frame)
    }
    if fixture.is_some() {
        println!("open_nvidia_fds={}", count_open_nvidia_fds())
    }
    Ok(())
}
#[cfg(target_os = "linux")]
fn emit_studio(
    publisher: anamnesis_v2::autobrane_tap::AutobraneTapPublisher,
) -> Result<(), Box<dyn std::error::Error>> {
    use anamnesis_v2::autobrane_tap::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    let mut delivered = 0;
    let mut dropped = 0;
    let mut publish = |frame| -> Result<(), TapError> {
        if publisher.send_frame(&frame)? {
            delivered += 1;
        } else {
            dropped += 1;
        }
        Ok(())
    };
    let now = || -> Result<u64, Box<dyn std::error::Error>> {
        Ok(SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_micros()
            .try_into()?)
    };
    let phase = TapPhase::Decode;
    let hidden_dim = 128u16;
    let layers = vec![2, 5, 8, 11];
    let num_taps = layers.len() as u16;
    publish(TapFrame::Meta(TapMetaFrame {
        flags: TapMetaFlags(
            TapMetaFlags::LOADED
                | TapMetaFlags::HAS_LOGITS
                | TapMetaFlags::HAS_WPK
                | TapMetaFlags::HAS_ATTN
                | TapMetaFlags::GEN_START,
        ),
        stream_epoch: 1,
        num_layers: 12,
        hidden_dim: hidden_dim.into(),
        vocab_size: 4096,
        wpk_dim: 2,
        wpk_tap_index: 3,
        timestamp_us: now()?,
        tap_layers: layers,
        model_id: "anamnesis-demo".into(),
        family: "synthetic".into(),
        tap_labels: (0..num_taps).map(|d| format!("D{d}")).collect(),
    }))?;
    for (index, token_id) in [17, 339, 52, 123, 78, 21, 437, 83].into_iter().enumerate() {
        let pos = index as i32;
        let seq = index as u32 + 1;
        let timestamp_us = now()?;
        let angle = index as f32 * 0.3;
        let values = (0..usize::from(num_taps) * usize::from(hidden_dim))
            .map(|i| f32_to_bf16_rne((angle + i as f32 * 0.07).sin()))
            .collect();
        publish(TapFrame::Token(TapTokenFrame {
            phase,
            tokens: vec![token_id],
            reserved: 0,
            pos,
            timestamp_us,
        }))?;
        publish(TapFrame::Residual(TapResidualFrame {
            phase,
            seq,
            pos,
            token_id,
            timestamp_us,
            hidden_dim,
            num_taps,
            values,
            spec_accepted: 0,
            spec_width: 0,
            reserved: pack_tap_meta(0.75, false, 0.0),
        }))?;
        publish(TapFrame::Logit(TapLogitFrame {
            phase,
            seq,
            pos,
            token_id,
            timestamp_us,
            flags: TapLogitFlags(
                TapLogitFlags::VALID_ENTROPY
                    | TapLogitFlags::VALID_TOP1
                    | TapLogitFlags::VALID_MARGIN,
            ),
            entropy_nats: 2.0 + angle.sin(),
            top1_prob: 0.5,
            top2_margin: 0.25,
            varentropy: 0.0,
            eff_temp: 0.75,
            selected_prob: 0.5,
        }))?;
        publish(TapFrame::Wpk(TapWpkFrame {
            phase,
            seq,
            pos,
            token_id,
            timestamp_us,
            dtype: TapWpkDtype::Float32,
            source_layer: 11,
            source_tap_index: 3,
            flags: TapWpkFlags(TapWpkFlags::UNIT_NORM),
            brane_explained_var: 0.75,
            out_of_brane_ratio: 0.5,
            values: vec![angle.cos(), angle.sin()],
        }))?;
        publish(TapFrame::Attn(TapAttnFrame {
            phase,
            seq,
            pos,
            token_id,
            timestamp_us,
            num_layers: 12,
            num_bands: 2,
            masses: [0.25, 0.75].repeat(12),
        }))?;
        std::thread::sleep(Duration::from_millis(40));
    }
    println!(
        "delivered={delivered} dropped={dropped} open_nvidia_fds={}",
        anamnesis_v2::count_open_nvidia_fds()
    );
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("the live seqpacket demo requires Linux");
}
