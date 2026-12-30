// SPDX-License-Identifier: MIT
#[cfg(target_os = "linux")]
mod autobrane_tap_support;
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use anamnesis_v2::{autobrane_tap::*, count_open_nvidia_fds};
    use autobrane_tap_support::{frames, listen, routing, Scratch};
    use std::{io::Write, path::PathBuf};
    let mut args = std::env::args_os().skip(1);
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
            return Err("usage: autobrane_tap_demo [--self-test | --live | --socket PATH]".into());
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
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("the live seqpacket demo requires Linux");
}
