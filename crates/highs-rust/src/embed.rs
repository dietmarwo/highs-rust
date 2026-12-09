//! Guard for embedding calls that must stay within the ported domain.

use crate::cxx::ub;
use std::fmt;
use std::panic::{catch_unwind, UnwindSafe};

/// A call left the domain covered by the Rust port.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outside {
    /// The operation requires a later phase.
    NotPorted(String),
    /// The original does not terminate for these inputs.
    Endless(String),
    /// The original has undefined behaviour. Notes preserve observation order.
    Undefined(Vec<&'static str>),
    /// An unexpected panic with no preceding undefined-behaviour note.
    Panic(String),
}

impl fmt::Display for Outside {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPorted(what) => write!(out, "not yet ported: {what}"),
            Self::Endless(what) => write!(out, "the original does not end: {what}"),
            Self::Undefined(notes) => {
                write!(out, "undefined in the original: {}", notes.join("; "))
            }
            Self::Panic(what) => write!(out, "{what}"),
        }
    }
}

impl std::error::Error for Outside {}

/// Rejects a result if the operation panics or records an upstream hazard.
/// With panic unwinding enabled, the active panic hook still runs. When
/// wrapping a mutable HiGHS instance in `AssertUnwindSafe`, discard the
/// instance after an error.
pub fn guarded<T>(work: impl FnOnce() -> T + UnwindSafe) -> Result<T, Outside> {
    let (result, notes) = ub::observe_embedding(|| catch_unwind(work));
    let failure = match result {
        Ok(value) if notes.is_empty() => return Ok(value),
        Ok(_) => return Err(Outside::Undefined(notes)),
        Err(payload) => payload,
    };
    let text = failure
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| failure.downcast_ref::<&str>().copied())
        .unwrap_or("(no message)");
    if let Some(what) = text.strip_prefix("not yet ported: ") {
        Err(Outside::NotPorted(what.to_owned()))
    } else if let Some(what) = text.strip_prefix("the original does not end: ") {
        Err(Outside::Endless(what.to_owned()))
    } else if !notes.is_empty() {
        Err(Outside::Undefined(notes))
    } else {
        Err(Outside::Panic(text.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_exits_and_restores_the_capture() {
        assert_eq!(guarded(|| 5), Ok(5));
        assert_eq!(
            guarded(|| ub::not_ported("phase")),
            Err(Outside::NotPorted("phase".into()))
        );
        assert_eq!(
            guarded(|| ub::endless("loop")),
            Err(Outside::Endless("loop".into()))
        );
        assert_eq!(
            guarded(|| ub::note("hazard")),
            Err(Outside::Undefined(vec!["hazard"]))
        );
        assert_eq!(
            guarded(|| {
                ub::note("first");
                ub::note("second");
                panic!("after the note")
            }),
            Err::<(), _>(Outside::Undefined(vec!["first", "second"]))
        );
        assert_eq!(
            guarded(|| panic!("bug")),
            Err::<(), _>(Outside::Panic("bug".into()))
        );
        assert_eq!(
            ub::capture(|| ub::not_ported("gate stub")),
            ((), vec!["gate stub"])
        );
        assert_eq!(guarded(|| 6), Ok(6));
    }
}
