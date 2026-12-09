//! C and C++ runtime semantics that HiGHS depends on.
//!
//! The reference is HiGHS built with GCC and libstdc++ on x86-64 Linux with
//! glibc. Wherever Rust's own primitives behave differently from what that
//! build does (NaN and signed-zero rules of `std::min`, out-of-range
//! float-to-integer conversion, `frexp` on infinities), the port calls the
//! functions here instead. Every function is checked bit for bit against the
//! compiled C++ in `highs-oracle`.

pub mod algo;
pub mod cast;
pub mod cstdlib;
pub mod heap;
pub mod istream;
pub mod libm;
pub mod math;
pub mod printf;
pub mod ub;

/// `std::min(a, b)`: returns `b` only if `b < a`, otherwise `a`.
///
/// Differs from `f64::min` for NaN (returns `a` when either is NaN in the
/// comparison) and for signed zeros (`std::min(0.0, -0.0)` is `0.0`).
#[inline(always)]
pub fn min<T: PartialOrd>(a: T, b: T) -> T {
    if b < a {
        b
    } else {
        a
    }
}

/// `std::max(a, b)`: returns `b` only if `a < b`, otherwise `a`.
#[inline(always)]
pub fn max<T: PartialOrd>(a: T, b: T) -> T {
    if a < b {
        b
    } else {
        a
    }
}
