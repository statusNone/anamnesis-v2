// SPDX-License-Identifier: MIT
//! Autobrane v1 telemetry. Each packet contains one little-endian frame.
use crate::{PackCatalog, ProcrustesMap};
use std::{fmt, io};

#[cfg(target_os = "linux")]
mod socket;
#[cfg(target_os = "linux")]
pub use socket::{AutobraneTapClient, AutobraneTapPublisher};

pub const TAP_PROTOCOL_VERSION: u16 = 1;
pub const NO_WPK_TAP_INDEX: u32 = u32::MAX;
pub const DEFAULT_TAP_PUB_SOCKET: &str = "/tmp/autobrane-taps-pub.sock";
pub const DEFAULT_TAP_DGRAM_SOCKET: &str = "/tmp/autobrane-taps.sock";
pub const IMET: [u8; 4] = *b"IMET";
pub const ITAP: [u8; 4] = *b"ITAP";
pub const IXEN: [u8; 4] = *b"IXEN";
pub const ITOK: [u8; 4] = *b"ITOK";
pub const ILOG: [u8; 4] = *b"ILOG";
pub const IXPK: [u8; 4] = *b"IXPK";
pub const IATN: [u8; 4] = *b"IATN";
#[derive(Debug)]
pub enum TapError {
    Invalid(&'static str),
    FrameTruncated,
    Io(io::Error),
    Routing(crate::Error),
}
impl fmt::Display for TapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => f.write_str(s),
            Self::FrameTruncated => f.write_str("packet exceeds receive buffer"),
            Self::Io(e) => e.fmt(f),
            Self::Routing(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for TapError {}
impl From<io::Error> for TapError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
type Result<T> = std::result::Result<T, TapError>;
use TapError::Invalid;
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapPhase {
    Prefill = 0,
    Decode = 1,
    Idle = 2,
}
impl TryFrom<u16> for TapPhase {
    type Error = TapError;
    fn try_from(x: u16) -> Result<Self> {
        match x {
            0 => Ok(Self::Prefill),
            1 => Ok(Self::Decode),
            2 => Ok(Self::Idle),
            _ => Err(Invalid("invalid TapPhase")),
        }
    }
}
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapWpkDtype {
    Float32 = 0,
    BFloat16 = 1,
}
impl TryFrom<u16> for TapWpkDtype {
    type Error = TapError;
    fn try_from(x: u16) -> Result<Self> {
        match x {
            0 => Ok(Self::Float32),
            1 => Ok(Self::BFloat16),
            _ => Err(Invalid("invalid TapWpkDtype")),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapMetaFlags(pub u16);
impl TapMetaFlags {
    pub const LOADED: u16 = 1 << 0;
    pub const HAS_LOGITS: u16 = 1 << 1;
    pub const HAS_WPK: u16 = 1 << 2;
    pub const HAS_ATTN: u16 = 1 << 3;
    pub const GEN_START: u16 = 1 << 4;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapWpkFlags(pub u16);
impl TapWpkFlags {
    pub const UNIT_NORM: u16 = 1 << 0;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapLogitFlags(pub u32);
impl TapLogitFlags {
    pub const VALID_ENTROPY: u32 = 1 << 0;
    pub const VALID_TOP1: u32 = 1 << 1;
    pub const VALID_MARGIN: u32 = 1 << 2;
    pub const VALID_VARENTROPY: u32 = 1 << 3;
    pub const VALID_SELECTED_PROB: u32 = 1 << 4;
    pub const IN_THINKING: u32 = 1 << 5;
    pub const EXACT_FULL_VOCAB: u32 = 1 << 6;
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapMetaFrame {
    pub flags: TapMetaFlags,
    pub stream_epoch: u32,
    pub num_layers: u32,
    pub hidden_dim: u32,
    pub vocab_size: u32,
    pub wpk_dim: u32,
    pub wpk_tap_index: u32,
    pub timestamp_us: u64,
    pub tap_layers: Vec<i32>,
    pub model_id: String,
    pub family: String,
    pub tap_labels: Vec<String>,
}
impl TapMetaFrame {
    pub fn wpk_tap_index_opt(&self) -> Option<u32> {
        (self.wpk_tap_index != NO_WPK_TAP_INDEX).then_some(self.wpk_tap_index)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapResidualFrame {
    pub phase: TapPhase,
    pub num_taps: u16,
    pub hidden_dim: u16,
    pub seq: u32,
    pub token_id: i32,
    pub pos: i32,
    pub spec_accepted: u16,
    pub spec_width: u16,
    pub reserved: u32,
    pub timestamp_us: u64,
    pub values: Vec<u16>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapTokenFrame {
    pub phase: TapPhase,
    pub reserved: u16,
    pub pos: i32,
    pub timestamp_us: u64,
    pub tokens: Vec<i32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapLogitFrame {
    pub phase: TapPhase,
    pub seq: u32,
    pub token_id: i32,
    pub pos: i32,
    pub flags: TapLogitFlags,
    pub entropy_nats: f32,
    pub top1_prob: f32,
    pub top2_margin: f32,
    pub varentropy: f32,
    pub eff_temp: f32,
    pub selected_prob: f32,
    pub timestamp_us: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapWpkFrame {
    pub phase: TapPhase,
    pub seq: u32,
    pub token_id: i32,
    pub pos: i32,
    pub dtype: TapWpkDtype,
    pub source_layer: i32,
    pub source_tap_index: u16,
    pub flags: TapWpkFlags,
    pub brane_explained_var: f32,
    pub out_of_brane_ratio: f32,
    pub timestamp_us: u64,
    pub values: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TapAttnFrame {
    pub phase: TapPhase,
    pub seq: u32,
    pub token_id: i32,
    pub pos: i32,
    pub num_layers: u16,
    pub num_bands: u16,
    pub timestamp_us: u64,
    pub masses: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum TapFrame {
    Meta(TapMetaFrame),
    Residual(TapResidualFrame),
    Token(TapTokenFrame),
    Logit(TapLogitFrame),
    Wpk(TapWpkFrame),
    Attn(TapAttnFrame),
    Xeno(TapResidualFrame),
    Unknown {
        magic: [u8; 4],
        version: u16,
        raw_len: usize,
    },
}
pub fn bf16_to_f32(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return (bits >> 16) as u16 | 0x40;
    }
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}
impl TapResidualFrame {
    pub fn values_f32(&self) -> impl Iterator<Item = f32> + '_ {
        self.values.iter().copied().map(bf16_to_f32)
    }
}
pub fn pack_tap_meta(eff_temp: f32, in_thinking: bool, accept_or_boost: f32) -> u32 {
    let temp = (eff_temp.clamp(0., 65.) * 1000. + 0.5) as u32;
    let accept = (accept_or_boost.clamp(0., 255.) + 0.5) as u32;
    0x80000000 | ((in_thinking as u32) << 30) | (accept << 16) | temp
}
pub fn unpack_tap_meta(reserved: u32) -> Option<(f32, bool, u8)> {
    (reserved >> 31 != 0).then_some((
        (reserved as u16) as f32 / 1000.,
        reserved & (1 << 30) != 0,
        (reserved >> 16) as u8,
    ))
}
impl TapLogitFrame {
    pub fn entropy_nats(&self) -> Option<f32> {
        (self.flags.0 & TapLogitFlags::VALID_ENTROPY != 0 && self.entropy_nats.is_finite())
            .then_some(self.entropy_nats)
    }
    pub fn top1_prob(&self) -> Option<f32> {
        (self.flags.0 & TapLogitFlags::VALID_TOP1 != 0 && self.top1_prob.is_finite())
            .then_some(self.top1_prob)
    }
    pub fn top2_margin(&self) -> Option<f32> {
        (self.flags.0 & TapLogitFlags::VALID_MARGIN != 0 && self.top2_margin.is_finite())
            .then_some(self.top2_margin)
    }
    pub fn varentropy(&self) -> Option<f32> {
        (self.flags.0 & TapLogitFlags::VALID_VARENTROPY != 0 && self.varentropy.is_finite())
            .then_some(self.varentropy)
    }
    pub fn selected_prob(&self) -> Option<f32> {
        (self.flags.0 & TapLogitFlags::VALID_SELECTED_PROB != 0 && self.selected_prob.is_finite())
            .then_some(self.selected_prob)
    }
    pub fn eff_temp(&self) -> Option<f32> {
        (self.eff_temp.is_finite()).then_some(self.eff_temp)
    }
}
/// Either available statistic can trigger a spike.
pub fn is_epistemic_spike(
    logit: &TapLogitFrame,
    h_threshold: f32,
    varentropy_threshold: f32,
) -> bool {
    logit.entropy_nats().is_some_and(|x| x >= h_threshold)
        || logit
            .varentropy()
            .is_some_and(|x| x >= varentropy_threshold)
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(Invalid("short frame"))?;
        self.0 = tail;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| Invalid("short field"))
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }
    fn string(&mut self, n: u16) -> Result<String> {
        Ok(std::str::from_utf8(self.take(n.into())?)
            .map_err(|_| Invalid("invalid UTF-8"))?
            .to_owned())
    }
    fn vector<const N: usize, T>(
        &mut self,
        count: usize,
        decode: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<T>> {
        let bytes = self.take(
            count
                .checked_mul(N)
                .ok_or(Invalid("payload size overflow"))?,
        )?;
        Ok(bytes
            .as_chunks::<N>()
            .0
            .iter()
            .copied()
            .map(decode)
            .collect())
    }
}
fn product(a: u16, b: u16) -> Result<usize> {
    usize::from(a)
        .checked_mul(b.into())
        .ok_or(Invalid("shape overflow"))
}
fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Invalid("non-finite telemetry"))
    }
}
pub fn decode_frame(bytes: &[u8]) -> Result<TapFrame> {
    let mut r = Reader(bytes);
    let magic = r.array()?;
    let version = r.u16()?;
    if !matches!(magic, IMET | ITAP | IXEN | ITOK | ILOG | IXPK | IATN) {
        return Ok(TapFrame::Unknown {
            magic,
            version,
            raw_len: bytes.len(),
        });
    }
    if version != TAP_PROTOCOL_VERSION {
        return Err(Invalid("unsupported tap version"));
    }
    let frame = match magic {
        IMET => {
            let flags = TapMetaFlags(r.u16()?);
            let stream_epoch = r.u32()?;
            let num_layers = r.u32()?;
            let hidden_dim = r.u32()?;
            let vocab_size = r.u32()?;
            let num_taps = r.u16()?;
            let model_id_len = r.u16()?;
            let family_len = r.u16()?;
            let labels_len = r.u16()?;
            let wpk_dim = r.u32()?;
            let wpk_tap_index = r.u32()?;
            let timestamp_us = r.u64()?;
            let tap_layers = r.vector(num_taps.into(), i32::from_le_bytes)?;
            let model_id = r.string(model_id_len)?;
            let family = r.string(family_len)?;
            let labels = r.string(labels_len)?;
            let tap_labels = if labels.is_empty() {
                vec![]
            } else {
                labels.split('\0').map(str::to_owned).collect()
            };
            let f = TapMetaFrame {
                flags,
                stream_epoch,
                num_layers,
                hidden_dim,
                vocab_size,
                wpk_dim,
                wpk_tap_index,
                timestamp_us,
                tap_layers,
                model_id,
                family,
                tap_labels,
            };
            TapFrame::Meta(f)
        }
        ITAP | IXEN => {
            let phase = TapPhase::try_from(r.u16()?)?;
            let num_taps = r.u16()?;
            let hidden_dim = r.u16()?;
            let seq = r.u32()?;
            let token_id = r.i32()?;
            let pos = r.i32()?;
            let spec_accepted = r.u16()?;
            let spec_width = r.u16()?;
            let reserved = r.u32()?;
            let timestamp_us = r.u64()?;
            let values = r.vector(product(num_taps, hidden_dim)?, u16::from_le_bytes)?;
            let f = TapResidualFrame {
                phase,
                num_taps,
                hidden_dim,
                seq,
                token_id,
                pos,
                spec_accepted,
                spec_width,
                reserved,
                timestamp_us,
                values,
            };
            if magic == IXEN {
                TapFrame::Xeno(f)
            } else {
                TapFrame::Residual(f)
            }
        }
        ITOK => {
            let phase = TapPhase::try_from(r.u16()?)?;
            let num_tokens = r.u16()?;
            let reserved = r.u16()?;
            let pos = r.i32()?;
            let timestamp_us = r.u64()?;
            if reserved != 0 {
                return Err(Invalid("ITOK reserved field must be zero"));
            }
            let tokens = r.vector(num_tokens.into(), i32::from_le_bytes)?;
            let f = TapTokenFrame {
                phase,
                reserved,
                pos,
                timestamp_us,
                tokens,
            };
            TapFrame::Token(f)
        }
        ILOG => {
            let phase = TapPhase::try_from(r.u16()?)?;
            let seq = r.u32()?;
            let token_id = r.i32()?;
            let pos = r.i32()?;
            let flags = TapLogitFlags(r.u32()?);
            let entropy_nats = r.f32()?;
            let top1_prob = r.f32()?;
            let top2_margin = r.f32()?;
            let varentropy = r.f32()?;
            let eff_temp = r.f32()?;
            let selected_prob = r.f32()?;
            let timestamp_us = r.u64()?;
            let f = TapLogitFrame {
                phase,
                seq,
                token_id,
                pos,
                flags,
                entropy_nats,
                top1_prob,
                top2_margin,
                varentropy,
                eff_temp,
                selected_prob,
                timestamp_us,
            };
            TapFrame::Logit(f)
        }
        IXPK => {
            let phase = TapPhase::try_from(r.u16()?)?;
            let seq = r.u32()?;
            let token_id = r.i32()?;
            let pos = r.i32()?;
            let k_dim = r.u16()?;
            let dtype = TapWpkDtype::try_from(r.u16()?)?;
            let source_layer = r.i32()?;
            let source_tap_index = r.u16()?;
            let flags = TapWpkFlags(r.u16()?);
            let brane_explained_var = r.f32()?;
            let out_of_brane_ratio = r.f32()?;
            let timestamp_us = r.u64()?;
            finite(&[brane_explained_var, out_of_brane_ratio])?;
            let values = match dtype {
                TapWpkDtype::Float32 => r.vector(k_dim.into(), f32::from_le_bytes)?,
                TapWpkDtype::BFloat16 => {
                    r.vector(k_dim.into(), |b| bf16_to_f32(u16::from_le_bytes(b)))?
                }
            };
            finite(&values)?;
            let f = TapWpkFrame {
                phase,
                seq,
                token_id,
                pos,
                dtype,
                source_layer,
                source_tap_index,
                flags,
                brane_explained_var,
                out_of_brane_ratio,
                timestamp_us,
                values,
            };
            TapFrame::Wpk(f)
        }
        IATN => {
            let phase = TapPhase::try_from(r.u16()?)?;
            let seq = r.u32()?;
            let token_id = r.i32()?;
            let pos = r.i32()?;
            let num_layers = r.u16()?;
            let num_bands = r.u16()?;
            let timestamp_us = r.u64()?;
            let masses = r.vector(product(num_layers, num_bands)?, f32::from_le_bytes)?;
            finite(&masses)?;
            let f = TapAttnFrame {
                phase,
                seq,
                token_id,
                pos,
                num_layers,
                num_bands,
                timestamp_us,
                masses,
            };
            TapFrame::Attn(f)
        }
        _ => return Err(Invalid("invalid magic")),
    };
    if !r.0.is_empty() {
        return Err(Invalid("trailing bytes"));
    }
    Ok(frame)
}
fn count(n: usize) -> Result<u16> {
    u16::try_from(n).map_err(|_| Invalid("wire length exceeds u16"))
}
/// Unknown packets retain no payload and cannot be re-encoded.
pub fn encode_frame(frame: &TapFrame) -> Result<Vec<u8>> {
    let magic = match frame {
        TapFrame::Meta(_) => IMET,
        TapFrame::Residual(_) => ITAP,
        TapFrame::Token(_) => ITOK,
        TapFrame::Logit(_) => ILOG,
        TapFrame::Wpk(_) => IXPK,
        TapFrame::Attn(_) => IATN,
        TapFrame::Xeno(_) => IXEN,
        TapFrame::Unknown { .. } => return Err(Invalid("unknown payload unavailable")),
    };
    let mut out = magic.to_vec();
    out.extend(TAP_PROTOCOL_VERSION.to_le_bytes());
    match frame {
        TapFrame::Meta(f) => {
            if f.tap_labels.iter().any(|x| x.contains('\0')) || f.tap_labels == [""] {
                return Err(Invalid("ambiguous tap label"));
            }
            let mut label_len = f.tap_labels.len().saturating_sub(1);
            for label in &f.tap_labels {
                label_len = label_len
                    .checked_add(label.len())
                    .ok_or(Invalid("label length overflow"))?;
            }
            count(label_len)?;
            let labels = f.tap_labels.join("\0");
            out.extend(f.flags.0.to_le_bytes());
            out.extend(f.stream_epoch.to_le_bytes());
            out.extend(f.num_layers.to_le_bytes());
            out.extend(f.hidden_dim.to_le_bytes());
            out.extend(f.vocab_size.to_le_bytes());
            out.extend(count(f.tap_layers.len())?.to_le_bytes());
            out.extend(count(f.model_id.len())?.to_le_bytes());
            out.extend(count(f.family.len())?.to_le_bytes());
            out.extend(count(labels.len())?.to_le_bytes());
            out.extend(f.wpk_dim.to_le_bytes());
            out.extend(f.wpk_tap_index.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
            for x in &f.tap_layers {
                out.extend(x.to_le_bytes())
            }
            out.extend(f.model_id.as_bytes());
            out.extend(f.family.as_bytes());
            out.extend(labels.as_bytes());
        }
        TapFrame::Residual(f) | TapFrame::Xeno(f) => {
            if product(f.num_taps, f.hidden_dim)? != f.values.len() {
                return Err(Invalid("residual shape mismatch"));
            }
            out.extend((f.phase as u16).to_le_bytes());
            out.extend(f.num_taps.to_le_bytes());
            out.extend(f.hidden_dim.to_le_bytes());
            out.extend(f.seq.to_le_bytes());
            out.extend(f.token_id.to_le_bytes());
            out.extend(f.pos.to_le_bytes());
            out.extend(f.spec_accepted.to_le_bytes());
            out.extend(f.spec_width.to_le_bytes());
            out.extend(f.reserved.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
            for x in &f.values {
                out.extend(x.to_le_bytes())
            }
        }
        TapFrame::Token(f) => {
            if f.reserved != 0 {
                return Err(Invalid("ITOK reserved field must be zero"));
            }
            out.extend((f.phase as u16).to_le_bytes());
            out.extend(count(f.tokens.len())?.to_le_bytes());
            out.extend(f.reserved.to_le_bytes());
            out.extend(f.pos.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
            for x in &f.tokens {
                out.extend(x.to_le_bytes())
            }
        }
        TapFrame::Logit(f) => {
            out.extend((f.phase as u16).to_le_bytes());
            out.extend(f.seq.to_le_bytes());
            out.extend(f.token_id.to_le_bytes());
            out.extend(f.pos.to_le_bytes());
            out.extend(f.flags.0.to_le_bytes());
            out.extend(f.entropy_nats.to_le_bytes());
            out.extend(f.top1_prob.to_le_bytes());
            out.extend(f.top2_margin.to_le_bytes());
            out.extend(f.varentropy.to_le_bytes());
            out.extend(f.eff_temp.to_le_bytes());
            out.extend(f.selected_prob.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
        }
        TapFrame::Wpk(f) => {
            finite(&[f.brane_explained_var, f.out_of_brane_ratio])?;
            finite(&f.values)?;
            out.extend((f.phase as u16).to_le_bytes());
            out.extend(f.seq.to_le_bytes());
            out.extend(f.token_id.to_le_bytes());
            out.extend(f.pos.to_le_bytes());
            out.extend(count(f.values.len())?.to_le_bytes());
            out.extend((f.dtype as u16).to_le_bytes());
            out.extend(f.source_layer.to_le_bytes());
            out.extend(f.source_tap_index.to_le_bytes());
            out.extend(f.flags.0.to_le_bytes());
            out.extend(f.brane_explained_var.to_le_bytes());
            out.extend(f.out_of_brane_ratio.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
            for &x in &f.values {
                match f.dtype {
                    TapWpkDtype::Float32 => out.extend(x.to_le_bytes()),
                    TapWpkDtype::BFloat16 => {
                        let b = f32_to_bf16_rne(x);
                        if !bf16_to_f32(b).is_finite() {
                            return Err(Invalid("bf16 overflow"));
                        }
                        out.extend(b.to_le_bytes())
                    }
                }
            }
        }
        TapFrame::Attn(f) => {
            if product(f.num_layers, f.num_bands)? != f.masses.len() {
                return Err(Invalid("attention shape mismatch"));
            }
            finite(&f.masses)?;
            out.extend((f.phase as u16).to_le_bytes());
            out.extend(f.seq.to_le_bytes());
            out.extend(f.token_id.to_le_bytes());
            out.extend(f.pos.to_le_bytes());
            out.extend(f.num_layers.to_le_bytes());
            out.extend(f.num_bands.to_le_bytes());
            out.extend(f.timestamp_us.to_le_bytes());
            for x in &f.masses {
                out.extend(x.to_le_bytes())
            }
        }
        TapFrame::Unknown { .. } => return Err(Invalid("unknown payload unavailable")),
    }
    Ok(out)
}

/// Bounded session state. A metadata epoch change or generation boundary
/// invalidates all token associations. ITOK carries position but no sequence.
#[derive(Default, Debug)]
pub struct AutobraneTapSession {
    pub meta: Option<TapMetaFrame>,
    pub logit: Option<TapLogitFrame>,
    pub wpk: Option<TapWpkFrame>,
    pub token: Option<TapTokenFrame>,
    pub attn: Option<TapAttnFrame>,
}
#[derive(Debug)]
pub struct PairedTelemetry<'a> {
    pub logit: Option<&'a TapLogitFrame>,
    pub wpk: Option<&'a TapWpkFrame>,
    pub token: Option<&'a TapTokenFrame>,
    pub attn: Option<&'a TapAttnFrame>,
}
impl AutobraneTapSession {
    pub fn observe(&mut self, frame: TapFrame) {
        match frame {
            TapFrame::Meta(f) => {
                if self
                    .meta
                    .as_ref()
                    .is_none_or(|m| m.stream_epoch != f.stream_epoch || m.model_id != f.model_id)
                    || f.flags.0 & TapMetaFlags::GEN_START != 0
                    || f.flags.0 & TapMetaFlags::LOADED == 0
                {
                    *self = Self::default()
                }
                self.meta = Some(f)
            }
            TapFrame::Logit(f) => self.logit = Some(f),
            TapFrame::Wpk(f) => self.wpk = Some(f),
            TapFrame::Token(f) => self.token = Some(f),
            TapFrame::Attn(f) => self.attn = Some(f),
            _ => (),
        }
    }
    pub fn paired(&self, seq: u32, pos: i32) -> PairedTelemetry<'_> {
        PairedTelemetry {
            logit: self
                .logit
                .as_ref()
                .filter(|x| seq != 0 && x.seq == seq && x.pos == pos),
            wpk: self.wpk.as_ref().filter(|x| x.seq == seq && x.pos == pos),
            attn: self.attn.as_ref().filter(|x| x.seq == seq && x.pos == pos),
            token: self.token.as_ref().filter(|x| x.pos == pos),
        }
    }
    /// IMET's model_id names the catalog spine. PackCatalog applies the
    /// alignment in the correct direction for each mounted centroid.
    pub fn route_wpk<'c>(
        &self,
        catalog: &'c PackCatalog,
        xpk: &TapWpkFrame,
        procrustes: Option<&ProcrustesMap>,
        top_k: usize,
    ) -> Result<Vec<&'c str>> {
        let meta = self.meta.as_ref().ok_or(Invalid("routing requires IMET"))?;
        if meta.flags.0 & TapMetaFlags::LOADED == 0 {
            return Err(Invalid("no active model loaded"));
        }
        let dim = xpk.values.len();
        if dim == 0
            || (meta.wpk_dim != 0 && meta.wpk_dim as usize != dim)
            || procrustes.is_some_and(|m| m.dim() != dim)
        {
            return Err(Invalid("W_PK dimension mismatch"));
        }
        finite(&xpk.values)?;
        if xpk.values.iter().all(|&x| x == 0.) {
            return Err(Invalid("zero W_PK norm"));
        }
        if meta.wpk_dim == 0
            && dim != 256
            && procrustes.is_none()
            && !catalog.mounted_packs().any(|p| {
                p.wpk_card()
                    .wpk_centroid()
                    .is_some_and(|(s, _)| s == meta.model_id)
            })
        {
            return Err(Invalid(
                "nonstandard W_PK dimension needs a compatible centroid or map",
            ));
        }
        catalog
            .route_wpk(&meta.model_id, &xpk.values, procrustes, top_k)
            .map_err(TapError::Routing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_rounding_and_special_values() {
        for word in 0..=u16::MAX {
            let v = bf16_to_f32(word);
            if !v.is_nan() {
                assert_eq!(f32_to_bf16_rne(v), word)
            } else {
                assert!(bf16_to_f32(f32_to_bf16_rne(v)).is_nan())
            }
        }
        for (bits, expected) in [
            (0x3f808000, 0x3f80),
            (0x3f818000, 0x3f82),
            (0xbf808001, 0xbf81),
        ] {
            assert_eq!(f32_to_bf16_rne(f32::from_bits(bits)), expected)
        }
    }
    #[test]
    fn thermal_bit_fields() {
        assert_eq!(pack_tap_meta(0.75, true, 7.), 0xc00702ee);
        assert_eq!(unpack_tap_meta(0xc00702ee), Some((0.75, true, 7)));
        assert_eq!(unpack_tap_meta(0), None);
        assert_eq!(
            unpack_tap_meta(pack_tap_meta(100., false, 300.)),
            Some((65., false, 255))
        )
    }
}
