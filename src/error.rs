// SPDX-License-Identifier: MIT
//! Error types for Anamnesis v2 Pointer Architecture (zero panics / unwraps in runtime paths).

use std::fmt;

#[derive(Debug, Clone)]
pub enum Error {
    InvalidArg(String),
    NotFound(String),
    PathOutsideAllowedRoot {
        path: String,
    },
    NotRegularFile {
        path: String,
        kind: String,
    },
    SourceMissing {
        pointer_id: String,
        detail: String,
    },
    SourceTruncated {
        path: String,
        expected_end: u64,
        observed_size: u64,
    },
    PointerStale {
        pointer_id: String,
        old_sha256: String,
        observed_sha256: String,
    },
    PointerTombstoned {
        pointer_id: String,
    },
    IntegrityMismatch {
        context: String,
        expected: String,
        observed: String,
    },
    CorruptFormat(String),
    ArithmeticOverflow(&'static str),
    Io {
        context: String,
        detail: String,
    },
    Sqlite {
        code: i32,
        detail: String,
    },
    Git {
        detail: String,
    },
    Fovea(fovea_kv::FoveaKvError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArg(m) => write!(f, "InvalidArg: {m}"),
            Error::NotFound(m) => write!(f, "NotFound: {m}"),
            Error::PathOutsideAllowedRoot { path } => {
                write!(f, "PathOutsideAllowedRoot: {path}")
            }
            Error::NotRegularFile { path, kind } => {
                write!(f, "NotRegularFile({kind}): {path}")
            }
            Error::SourceMissing { pointer_id, detail } => {
                write!(f, "SourceMissing({pointer_id}): {detail}")
            }
            Error::SourceTruncated {
                path,
                expected_end,
                observed_size,
            } => write!(
                f,
                "SourceTruncated({path}): expected_end={expected_end} > observed_size={observed_size}"
            ),
            Error::PointerStale {
                pointer_id,
                old_sha256,
                observed_sha256,
            } => write!(
                f,
                "PointerStale({pointer_id}): old={old_sha256} observed={observed_sha256}"
            ),
            Error::PointerTombstoned { pointer_id } => {
                write!(f, "PointerTombstoned({pointer_id})")
            }
            Error::IntegrityMismatch {
                context,
                expected,
                observed,
            } => write!(
                f,
                "IntegrityMismatch({context}): expected={expected} observed={observed}"
            ),
            Error::CorruptFormat(m) => write!(f, "CorruptFormat: {m}"),
            Error::ArithmeticOverflow(op) => write!(f, "ArithmeticOverflow: {op}"),
            Error::Io { context, detail } => write!(f, "Io({context}): {detail}"),
            Error::Sqlite { code, detail } => write!(f, "Sqlite({code}): {detail}"),
            Error::Git { detail } => write!(f, "Git: {detail}"),
            Error::Fovea(e) => write!(f, "Fovea: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<fovea_kv::FoveaKvError> for Error {
    fn from(e: fovea_kv::FoveaKvError) -> Self {
        Error::Fovea(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
