//! Linux socket ABI. OwnedFd calls close on every exit path.
use super::{decode_frame, encode_frame, Result, TapError, TapFrame, DEFAULT_TAP_DGRAM_SOCKET};
use std::{
    ffi::{c_int, c_short, c_ulong, c_void},
    fmt, io, mem,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::ffi::OsStrExt,
    },
    path::Path,
    time::{Duration, Instant},
};
#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "arm",
    target_arch = "aarch64",
    target_arch = "riscv32",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_arch = "loongarch64"
)))]
compile_error!("Autobrane seqpacket constants are unverified for this Linux architecture");

const AF_UNIX: u16 = 1;
const SOCK_DGRAM: c_int = 2;
const MSG_NOSIGNAL: c_int = 0x4000;
const SOCK_SEQPACKET: c_int = 5;
const SOCK_CLOEXEC: c_int = 0o2000000;
const SOL_SOCKET: c_int = 1;
const SO_SNDBUF: c_int = 7;
const SO_RCVBUF: c_int = 8;
const POLLIN: c_short = 1;
const MSG_TRUNC: c_int = 0x20;
const MSG_DONTWAIT: c_int = 0x40;

#[repr(C)]
struct Address {
    family: u16,
    path: [u8; 108],
}
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}
unsafe extern "C" {
    fn socket(domain: c_int, kind: c_int, protocol: c_int) -> c_int;
    fn connect(fd: c_int, addr: *const Address, len: u32) -> c_int;
    fn sendto(
        fd: c_int,
        src: *const c_void,
        len: usize,
        flags: c_int,
        addr: *const Address,
        addr_len: u32,
    ) -> isize;
    fn recv(fd: c_int, dst: *mut c_void, len: usize, flags: c_int) -> isize;
    fn setsockopt(fd: c_int, level: c_int, name: c_int, val: *const c_void, len: u32) -> c_int;
    fn poll(fds: *mut PollFd, n: c_ulong, ms: c_int) -> c_int;
}
fn address(path: &Path) -> Result<(Address, u32)> {
    let path = path.as_os_str().as_bytes();
    let mut addr = Address {
        family: AF_UNIX,
        path: [0; 108],
    };
    if path.is_empty() || path.contains(&0) || path.len() >= addr.path.len() {
        return Err(TapError::Invalid("invalid Unix socket pathname"));
    }
    addr.path[..path.len()].copy_from_slice(path);
    Ok((addr, (mem::size_of::<u16>() + path.len() + 1) as u32))
}

/// Non-blocking datagram publisher for Studio's tap collector.
pub struct AutobraneTapPublisher {
    fd: OwnedFd,
    target: Address,
    addr_len: u32,
}

impl fmt::Debug for AutobraneTapPublisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutobraneTapPublisher")
            .field("fd", &self.fd)
            .finish_non_exhaustive()
    }
}

impl AutobraneTapPublisher {
    pub fn new(target_path: impl AsRef<Path>) -> Result<Self> {
        let (target, addr_len) = address(target_path.as_ref())?;
        let raw = unsafe { socket(AF_UNIX.into(), SOCK_DGRAM | SOCK_CLOEXEC, 0) };
        if raw < 0 {
            return Err(io::Error::last_os_error().into());
        }
        // SAFETY: socket returned a new, exclusively owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // Match the upstream TapStreamer request. Linux may clamp this to wmem_max.
        let size: c_int = 4 << 20;
        if unsafe {
            setsockopt(
                raw,
                SOL_SOCKET,
                SO_SNDBUF,
                (&size as *const c_int).cast(),
                mem::size_of_val(&size) as u32,
            )
        } < 0
        {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Self {
            fd,
            target,
            addr_len,
        })
    }

    pub fn default_studio() -> Result<Self> {
        Self::new(DEFAULT_TAP_DGRAM_SOCKET)
    }

    /// True if queued. A missing Studio or a full queue drops the datagram.
    pub fn send_bytes(&self, payload: &[u8]) -> Result<bool> {
        if payload.is_empty() {
            return Err(TapError::Invalid("empty datagram"));
        }
        loop {
            let sent = unsafe {
                sendto(
                    self.fd.as_raw_fd(),
                    payload.as_ptr().cast(),
                    payload.len(),
                    MSG_DONTWAIT | MSG_NOSIGNAL,
                    &self.target,
                    self.addr_len,
                )
            };
            if sent >= 0 {
                if sent as usize == payload.len() {
                    return Ok(true);
                }
                return Err(io::Error::new(io::ErrorKind::WriteZero, "short datagram send").into());
            }
            let error = io::Error::last_os_error();
            match error.kind() {
                io::ErrorKind::Interrupted => continue,
                io::ErrorKind::NotFound
                | io::ErrorKind::ConnectionRefused
                | io::ErrorKind::WouldBlock => return Ok(false),
                _ => match error.raw_os_error() {
                    Some(105) => return Ok(false), // Linux ENOBUFS
                    Some(90) => return Err(TapError::Invalid("datagram too large")), // EMSGSIZE
                    _ => return Err(error.into()),
                },
            }
        }
    }

    pub fn send_frame(&self, frame: &TapFrame) -> Result<bool> {
        self.send_bytes(&encode_frame(frame)?)
    }
}

pub struct AutobraneTapClient {
    fd: OwnedFd,
    packet: Vec<u8>,
}
impl fmt::Debug for AutobraneTapClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutobraneTapClient")
            .field("fd", &self.fd)
            .field("max_packet", &self.packet.len())
            .finish()
    }
}

fn deadline_expired(timeout: Option<Duration>, elapsed: Duration) -> bool {
    timeout.is_some_and(|d| elapsed >= d)
}

impl AutobraneTapClient {
    pub fn connect(path: impl AsRef<Path>) -> Result<Self> {
        Self::connect_with_buffers(path, 1 << 20, 1 << 20)
    }
    /// Kernel SO_RCVBUF request and maximum accepted packet size, both in bytes.
    pub fn connect_with_buffers(
        path: impl AsRef<Path>,
        receive_bytes: usize,
        max_packet: usize,
    ) -> Result<Self> {
        let (addr, addr_len) = address(path.as_ref())?;
        let size = c_int::try_from(receive_bytes)
            .map_err(|_| TapError::Invalid("receive buffer too large"))?;
        if size == 0 || max_packet == 0 {
            return Err(TapError::Invalid("zero socket buffer size"));
        }
        // Set close-on-exec atomically at creation.
        let raw = unsafe { socket(AF_UNIX.into(), SOCK_SEQPACKET | SOCK_CLOEXEC, 0) };
        if raw < 0 {
            return Err(io::Error::last_os_error().into());
        }
        // SAFETY: socket returned a fresh descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        if unsafe {
            setsockopt(
                raw,
                SOL_SOCKET,
                SO_RCVBUF,
                (&size as *const c_int).cast(),
                mem::size_of_val(&size) as u32,
            )
        } < 0
            || unsafe { connect(raw, &addr, addr_len) } < 0
        {
            return Err(io::Error::last_os_error().into());
        }
        let mut packet = Vec::new();
        packet
            .try_reserve_exact(max_packet)
            .map_err(|_| TapError::Invalid("cannot allocate packet buffer"))?;
        packet.resize(max_packet, 0);
        Ok(Self { fd, packet })
    }
    /// Returns None on timeout or orderly shutdown. A truncated packet is consumed.
    pub fn recv_frame_timeout(&mut self, timeout: Option<Duration>) -> Result<Option<TapFrame>> {
        let start = Instant::now();
        loop {
            let ms = timeout.map_or(-1, |d| {
                let ns = d.saturating_sub(start.elapsed()).as_nanos();
                ns.div_ceil(1_000_000).min(c_int::MAX as u128) as c_int
            });
            let mut p = PollFd {
                fd: self.fd.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            };
            let ready = unsafe { poll(&mut p, 1, ms) };
            if ready == 0 {
                if deadline_expired(timeout, start.elapsed()) {
                    return Ok(None);
                }
                continue;
            }
            if ready < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e.into());
            }
            // Linux MSG_TRUNC returns the full packet length, even if the copy was short.
            // MSG_DONTWAIT keeps poll's timeout binding across spurious readiness.
            let n = unsafe {
                recv(
                    p.fd,
                    self.packet.as_mut_ptr().cast(),
                    self.packet.len(),
                    MSG_TRUNC | MSG_DONTWAIT,
                )
            };
            if n < 0 {
                let e = io::Error::last_os_error();
                match e.kind() {
                    io::ErrorKind::Interrupted => continue,
                    io::ErrorKind::WouldBlock => {
                        if deadline_expired(timeout, start.elapsed()) {
                            return Ok(None);
                        }
                        continue;
                    }
                    _ => return Err(e.into()),
                }
            }
            if n == 0 {
                return Ok(None);
            }
            let bytes = self
                .packet
                .get(..n as usize)
                .ok_or(TapError::FrameTruncated)?;
            return decode_frame(bytes).map(Some);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_closes_its_cloexec_descriptor(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let publisher = AutobraneTapPublisher::default_studio()?;
        let fd = publisher.fd.as_raw_fd();
        let link = format!("/proc/self/fd/{fd}");
        let socket = std::fs::read_link(&link)?;
        let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{fd}"))?;
        let flags = info
            .lines()
            .find_map(|line| line.strip_prefix("flags:"))
            .ok_or("missing fd flags")?;
        assert_ne!(
            u32::from_str_radix(flags.trim(), 8)? & SOCK_CLOEXEC as u32,
            0
        );
        drop(publisher);
        assert_ne!(std::fs::read_link(link).ok().as_ref(), Some(&socket));
        Ok(())
    }

    #[test]
    fn would_block_only_times_out_at_deadline() {
        let budget = Duration::from_secs(1);
        assert!(!deadline_expired(None, Duration::MAX));
        assert!(!deadline_expired(
            Some(budget),
            budget - Duration::from_nanos(1)
        ));
        assert!(deadline_expired(Some(budget), budget));
        assert!(deadline_expired(Some(Duration::ZERO), Duration::ZERO));
    }
}
