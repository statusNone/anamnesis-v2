use super::Result;
use anamnesis_v2::autobrane_tap::*;
use fovea_kv::{GenResult, ModelInfo};
use std::{
    fs::File,
    io::{BufReader, Read, Seek},
    time::Instant,
};

// Read GGUF metadata structurally. Never infer the architecture from a filename.
fn word<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn string(r: &mut impl Read) -> Result<String> {
    let n = u64::from_le_bytes(word(r)?);
    if n > 65536 {
        return Err("oversized GGUF metadata string".into());
    }
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8(b)?)
}
fn skip(r: &mut (impl Read + Seek), kind: u32, count: u64, depth: u8) -> Result<()> {
    if depth > 8 {
        return Err("GGUF metadata array nesting too deep".into());
    }
    let size = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                let n = i64::try_from(u64::from_le_bytes(word(r)?))?;
                r.seek_relative(n)?;
            }
            return Ok(());
        }
        9 => {
            for _ in 0..count {
                let item = u32::from_le_bytes(word(r)?);
                let inner = u64::from_le_bytes(word(r)?);
                skip(r, item, inner, depth + 1)?;
            }
            return Ok(());
        }
        _ => return Err("invalid GGUF metadata type".into()),
    };
    r.seek_relative(i64::try_from(
        count.checked_mul(size).ok_or("GGUF size overflow")?,
    )?)?;
    Ok(())
}
pub fn metadata_string(path: &str, wanted: &str) -> Result<Option<String>> {
    let mut r = BufReader::new(File::open(path)?);
    if word::<4>(&mut r)? != *b"GGUF" || !matches!(u32::from_le_bytes(word(&mut r)?), 2 | 3) {
        return Err("unsupported GGUF header".into());
    }
    let _ = word::<8>(&mut r)?;
    let n = u64::from_le_bytes(word(&mut r)?);
    for _ in 0..n {
        let key = string(&mut r)?;
        let kind = u32::from_le_bytes(word(&mut r)?);
        if key == wanted && kind == 8 {
            return Ok(Some(string(&mut r)?));
        }
        if kind == 9 {
            let item = u32::from_le_bytes(word(&mut r)?);
            let count = u64::from_le_bytes(word(&mut r)?);
            skip(&mut r, item, count, 1)?;
        } else {
            skip(&mut r, kind, 1, 0)?;
        }
    }
    Ok(None)
}
pub fn metadata_u32(path: &str, wanted: &str) -> Result<Option<u32>> {
    let mut r = BufReader::new(File::open(path)?);
    if word::<4>(&mut r)? != *b"GGUF" || !matches!(u32::from_le_bytes(word(&mut r)?), 2 | 3) {
        return Err("unsupported GGUF header".into());
    }
    let _ = word::<8>(&mut r)?;
    let n = u64::from_le_bytes(word(&mut r)?);
    for _ in 0..n {
        let key = string(&mut r)?;
        let kind = u32::from_le_bytes(word(&mut r)?);
        if key == wanted && kind == 4 {
            return Ok(Some(u32::from_le_bytes(word(&mut r)?)));
        }
        if kind == 9 {
            let item = u32::from_le_bytes(word(&mut r)?);
            let count = u64::from_le_bytes(word(&mut r)?);
            skip(&mut r, item, count, 1)?;
        } else {
            skip(&mut r, kind, 1, 0)?;
        }
    }
    Ok(None)
}
fn timestamp_us() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

fn next_stream_epoch() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static STREAM_EPOCH: AtomicU32 = AtomicU32::new(1);
    STREAM_EPOCH.fetch_add(1, Ordering::Relaxed)
}

pub struct Tap {
    publisher: AutobraneTapPublisher,

    pub dropped: u64,
    pub sent: u64,
    seq: u32,
}
impl Tap {
    pub fn new(
        path: &str,
        model: &str,
        info: ModelInfo,
        fallback_family: Option<&str>,
    ) -> Result<Self> {
        let stream_epoch = next_stream_epoch();
        let mut t = Self {
            publisher: AutobraneTapPublisher::new(path)?,

            dropped: 0,
            sent: 0,
            seq: 0,
        };
        let family = match fallback_family {
            Some(fb) => metadata_string(model, "general.architecture")
                .ok()
                .flatten()
                .unwrap_or_else(|| fb.to_owned()),
            None => metadata_string(model, "general.architecture")?
                .ok_or("missing GGUF architecture")?,
        };
        t.send(TapFrame::Meta(TapMetaFrame {
            flags: TapMetaFlags(TapMetaFlags::LOADED | TapMetaFlags::HAS_LOGITS),
            stream_epoch,
            num_layers: info.n_layer,
            hidden_dim: info.n_embd,
            vocab_size: info.vocab_size,
            wpk_dim: 0,
            wpk_tap_index: NO_WPK_TAP_INDEX,
            timestamp_us: timestamp_us(),
            tap_layers: vec![info.resolved_wsig_layer as i32],
            model_id: model.into(),
            family,
            tap_labels: vec!["W_sig".into()],
        }))?;
        Ok(t)
    }
    fn send(&mut self, frame: TapFrame) -> Result<()> {
        if self.publisher.send_frame(&frame)? {
            self.sent += 1;
        } else {
            self.dropped += 1;
        }
        Ok(())
    }
    pub fn token(&mut self, id: i32, g: &GenResult, logits: &[f32], temp: f32) -> Result<()> {
        let pos = i32::try_from(g.logical_pos)? - 1;
        let time = timestamp_us();
        self.seq = self.seq.wrapping_add(1);
        self.send(TapFrame::Token(TapTokenFrame {
            phase: TapPhase::Decode,
            reserved: 0,
            pos,
            timestamp_us: time,
            tokens: vec![id],
        }))?;
        if !g.query_wsig.is_empty() {
            self.send(TapFrame::Residual(TapResidualFrame {
                phase: TapPhase::Decode,
                num_taps: 1,
                hidden_dim: g.query_wsig.len().try_into()?,
                seq: self.seq,
                token_id: id,
                pos,
                spec_accepted: 0,
                spec_width: 0,
                reserved: 0,
                timestamp_us: time,
                values: g.query_wsig.iter().copied().map(f32_to_bf16_rne).collect(),
            }))?;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
        if sum.is_finite() && sum > 0.0 {
            let entropy = logits
                .iter()
                .map(|&x| {
                    let lp = x as f64 - max - sum.ln();
                    if lp.is_finite() {
                        -lp * lp.exp()
                    } else {
                        0.
                    }
                })
                .sum::<f64>();
            let flags = TapLogitFlags::VALID_ENTROPY
                | TapLogitFlags::VALID_TOP1
                | TapLogitFlags::VALID_SELECTED_PROB
                | TapLogitFlags::EXACT_FULL_VOCAB;
            let selected = logits.get(id as usize).ok_or("invalid sampled token")?;
            self.send(TapFrame::Logit(TapLogitFrame {
                phase: TapPhase::Decode,
                seq: self.seq,
                token_id: id,
                pos,
                flags: TapLogitFlags(flags),
                entropy_nats: entropy as f32,
                top1_prob: (1. / sum) as f32,
                top2_margin: f32::NAN,
                varentropy: f32::NAN,
                eff_temp: temp,
                selected_prob: ((*selected as f64 - max).exp() / sum) as f32,
                timestamp_us: time,
            }))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn nested_gguf_array_skip_and_depth_limit() -> Result<()> {
        // Array of 1 nested array of 2 u32s (8 bytes).
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u32.to_le_bytes()); // inner item type = UINT32
        buf.extend_from_slice(&2u64.to_le_bytes()); // inner count = 2
        buf.extend_from_slice(&42u32.to_le_bytes());
        buf.extend_from_slice(&99u32.to_le_bytes());
        let mut cur = Cursor::new(buf);
        skip(&mut cur, 9, 1, 1)?;
        assert_eq!(cur.position(), cur.get_ref().len() as u64);

        // Depth > 8 rejected cleanly.
        let mut deep = Cursor::new(vec![0u8; 16]);
        assert!(skip(&mut deep, 9, 1, 9).is_err());
        Ok(())
    }

    #[test]
    fn stream_epoch_monotonic() {
        let e1 = next_stream_epoch();
        let e2 = next_stream_epoch();
        assert!(e1 >= 1 && e2 == e1 + 1);
    }
}
