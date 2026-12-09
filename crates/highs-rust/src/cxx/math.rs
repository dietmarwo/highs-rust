//! Exact C math functions that Rust's standard library lacks.
//!
//! `frexp` and `ldexp` are exact operations (apart from the correctly rounded
//! result of `ldexp` in the subnormal range), so a correct implementation
//! agrees bit for bit with glibc. The special cases follow glibc, which the
//! reference links: `frexp` of zero, infinity or NaN returns `x + x` and an
//! exponent of 0. Both functions are checked against the compiled C++.
//!
//! Functions that Rust provides with IEEE-exact semantics (`sqrt`, `floor`,
//! `ceil`, `trunc`, `abs`, `copysign`, `%` as `fmod`) are used directly.
//! Transcendental functions (`log`, `exp`, `pow`, ...) are not exact and are
//! not in this module: later phases call the platform libm through FFI.

const TWO54: f64 = 18_014_398_509_481_984.0; // 2^54

/// `std::frexp(x, &e)`: returns `(m, e)` with `x = m * 2^e` and
/// `0.5 <= |m| < 1` for finite non-zero `x`.
#[inline]
pub fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0x7ff || (bits << 1) == 0 {
        // zero, infinity or NaN (glibc: return x + x, *exp = 0)
        return (x + x, 0);
    }
    if biased == 0 {
        // subnormal: scale into the normal range first
        let (m, e) = frexp(x * TWO54);
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000);
    (m, biased - 1022)
}

/// `std::ldexp(x, n)`: `x * 2^n`, correctly rounded.
///
/// Scales in at most three exact steps so that only the last multiplication
/// can round; in the subnormal range the intermediate exponent is kept low
/// enough that this single rounding is the correctly rounded result (the same
/// scheme as musl's `scalbn`).
#[inline]
pub fn ldexp(x: f64, n: i32) -> f64 {
    const P1023: f64 = f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
    const PM969: f64 = f64::from_bits(0x0360_0000_0000_0000); // 2^-969 = 2^-1022 * 2^53
    let mut y = x;
    let mut n = n;
    if n > 1023 {
        y *= P1023;
        n -= 1023;
        if n > 1023 {
            y *= P1023;
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        y *= PM969;
        n += 969;
        if n < -1022 {
            y *= PM969;
            n += 969;
            if n < -1022 {
                n = -1022;
            }
        }
    }
    y * f64::from_bits(((0x3ff + n) as u64) << 52)
}
