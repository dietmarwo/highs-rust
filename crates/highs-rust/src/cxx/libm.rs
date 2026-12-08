//! Transcendental functions of the platform C library (rule R5, hazard H6).
//!
//! `log`, `log2`, `pow` and friends are not correctly rounded, so different
//! implementations differ in the last bit. HiGHS calls glibc's; the port calls
//! the same functions through FFI instead of Rust's own (which may be inlined,
//! constant-folded or taken from a different math library).

mod sys {
    extern "C" {
        pub fn log(x: f64) -> f64;
        pub fn log2(x: f64) -> f64;
        pub fn log10(x: f64) -> f64;
        pub fn exp(x: f64) -> f64;
        pub fn pow(x: f64, y: f64) -> f64;
        pub fn fmod(x: f64, y: f64) -> f64;
    }
}

/// `std::log`.
#[inline]
pub fn log(x: f64) -> f64 {
    unsafe { sys::log(x) }
}

/// `std::log2`.
#[inline]
pub fn log2(x: f64) -> f64 {
    unsafe { sys::log2(x) }
}

/// `std::log10`.
#[inline]
pub fn log10(x: f64) -> f64 {
    unsafe { sys::log10(x) }
}

/// `std::exp`.
#[inline]
pub fn exp(x: f64) -> f64 {
    unsafe { sys::exp(x) }
}

/// `std::pow`.
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    unsafe { sys::pow(x, y) }
}

/// `std::fmod` (exact, but taken from libc so NaN handling is glibc's).
#[inline]
pub fn fmod(x: f64, y: f64) -> f64 {
    unsafe { sys::fmod(x, y) }
}
