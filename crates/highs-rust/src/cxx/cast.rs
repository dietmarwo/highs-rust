//! Float-to-integer conversions as GCC compiles them for x86-64.
//!
//! In C++ a conversion of a NaN or out-of-range `double` to an integer type is
//! undefined behaviour. On the reference platform GCC emits `cvttsd2si`, which
//! truncates toward zero and returns the "integer indefinite" value (the
//! minimum of the destination width) for NaN and out-of-range inputs. Rust's
//! `as` saturates instead. These helpers reproduce the reference so that the
//! port matches even where HiGHS strays outside the defined domain.
//!
//! For values in range every helper equals Rust's `as` (truncation toward
//! zero), which is also what the C++ standard specifies.

const TWO63: f64 = 9_223_372_036_854_775_808.0; // 2^63
const TWO31: f64 = 2_147_483_648.0; // 2^31

/// `(int64_t)x`: `cvttsd2si` with a 64-bit destination.
#[inline(always)]
pub fn f64_to_i64(x: f64) -> i64 {
    if x >= -TWO63 && x < TWO63 {
        x as i64
    } else {
        i64::MIN
    }
}

/// `(int32_t)x` / `(int)x`: `cvttsd2si` with a 32-bit destination.
#[inline(always)]
pub fn f64_to_i32(x: f64) -> i32 {
    if x > -TWO31 - 1.0 && x < TWO31 {
        x as i32
    } else {
        i32::MIN
    }
}

/// `(int16_t)x`: GCC converts with the 32-bit `cvttsd2si` and keeps the low
/// 16 bits.
#[inline(always)]
pub fn f64_to_i16(x: f64) -> i16 {
    f64_to_i32(x) as i16
}

/// `(uint64_t)x`: GCC compares with 2^63 (`comisd`, unordered counts as
/// below), converts directly below it, and converts `x - 2^63` and flips the
/// top bit otherwise.
#[inline(always)]
pub fn f64_to_u64(x: f64) -> u64 {
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(x >= TWO63) {
        f64_to_i64(x) as u64
    } else {
        (f64_to_i64(x - TWO63) as u64) ^ (1u64 << 63)
    }
}

/// `HighsInt(x)` for the configured integer width.
#[inline(always)]
pub fn f64_to_highs_int(x: f64) -> crate::util::highs_int::HighsInt {
    #[cfg(not(feature = "highsint64"))]
    {
        f64_to_i32(x)
    }
    #[cfg(feature = "highsint64")]
    {
        f64_to_i64(x)
    }
}
