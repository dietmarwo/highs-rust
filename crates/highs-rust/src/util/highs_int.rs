//! Port of `highs/util/HighsInt.h`: the integer type used for indexing.
//!
//! The original selects `int`/`unsigned int` or, with the CMake option
//! `HIGHSINT64`, `int64_t`/`uint64_t`. The cargo feature `highsint64` does the
//! same here.

#[cfg(not(feature = "highsint64"))]
pub type HighsInt = i32;
#[cfg(not(feature = "highsint64"))]
pub type HighsUInt = u32;

#[cfg(feature = "highsint64")]
pub type HighsInt = i64;
#[cfg(feature = "highsint64")]
pub type HighsUInt = u64;

/// `HIGHSINT_FORMAT`: the printf conversion for a `HighsInt`.
#[cfg(not(feature = "highsint64"))]
pub const HIGHSINT_FORMAT: &str = "d";
#[cfg(feature = "highsint64")]
pub const HIGHSINT_FORMAT: &str = "ld";
