//! Port of `highs/util/HighsIntegers.h`: integer arithmetic helpers used by
//! presolve and cut generation.

use crate::cxx::{self, cast, math};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

pub struct HighsIntegers;

impl HighsIntegers {
    /// `mod(int64_t a, int64_t m)`: remainder in `[0, m)` for `m > 0`.
    #[inline]
    pub fn mod_i64(a: i64, m: i64) -> i64 {
        let r = a.wrapping_rem(m);
        r.wrapping_add(((r < 0) as i64).wrapping_mul(m))
    }

    /// `mod(double a, double m)`: `trunc(fmod(a, m)) + (a < 0) * m`.
    #[inline]
    pub fn mod_f64(a: f64, m: f64) -> f64 {
        (a % m).trunc() + ((a < 0.0) as i32 as f64) * m
    }

    /// `nearestInteger(x)`: `(int64_t)(x + copysign(0.5, x))`.
    #[inline]
    pub fn nearest_integer(x: f64) -> i64 {
        cast::f64_to_i64(x + 0.5f64.copysign(x))
    }

    /// `isIntegral(x, eps)`.
    #[inline]
    pub fn is_integral(x: f64, eps: f64) -> bool {
        let y = (x - x.trunc()).abs();
        cxx::min(y, 1.0 - y) <= eps
    }

    /// `modularInverse(a, m)` by the extended Euclidean algorithm.
    pub fn modular_inverse(a: i64, m: i64) -> i64 {
        let mut a = a;
        let mut m = m;
        let mut y: i64 = 0;
        let mut x: i64 = 1;

        if m == 1 {
            return 0;
        }

        a = Self::mod_i64(a, m);

        while a > 1 {
            // quotient q = a / m and remainder r = a % m
            let q = a / m;
            let mut r = a.wrapping_sub(q.wrapping_mul(m));

            // (a, m) = (m, r)
            a = m;
            m = r;

            // update x and y
            r = x.wrapping_sub(q.wrapping_mul(y));
            x = y;
            y = r;
        }

        x
    }

    /// `gcd(a, b)`; both must differ from `INT64_MIN`.
    pub fn gcd(a: i64, b: i64) -> i64 {
        debug_assert!(a != i64::MIN);
        debug_assert!(b != i64::MIN);
        let mut a = a;
        let mut b = b;
        if a < 0 {
            a = -a;
        }
        if b < 0 {
            b = -b;
        }
        if a == 0 {
            return b;
        }
        if b == 0 {
            return a;
        }
        loop {
            let h = a % b;
            a = b;
            b = h;
            if b == 0 {
                break;
            }
        }
        a
    }

    /// `denominator(x, eps, maxdenom)`: denominator of a rational
    /// approximation of `x` by continued fractions.
    pub fn denominator(x: f64, eps: f64, maxdenom: i64) -> i64 {
        let mut ai: i64 = cast::f64_to_i64(x);
        let mut m: [i64; 4] = [ai, 1, 1, 0];

        let mut xi = HighsCDouble::new(x);
        let mut fraction = xi - (ai as f64);

        while fraction > eps {
            xi = 1.0 / fraction;
            if xi.to_f64() > ((1i64 << 53) as f64) {
                break;
            }

            ai = cast::f64_to_i64(xi.to_f64());
            let mut t = m[2].wrapping_mul(ai).wrapping_add(m[3]);
            if t > maxdenom {
                break;
            }

            m[3] = m[2];
            m[2] = t;

            t = m[0].wrapping_mul(ai).wrapping_add(m[1]);
            m[1] = m[0];
            m[0] = t;

            fraction = xi - (ai as f64);
        }

        ai = (maxdenom - m[3]) / m[2];
        m[1] = m[1].wrapping_add(m[0].wrapping_mul(ai));
        m[3] = m[3].wrapping_add(m[2].wrapping_mul(ai));

        let x0 = m[0] as f64 / m[2] as f64;
        let x1 = m[1] as f64 / m[3] as f64;
        let x = x.abs();
        let err0 = (x - x0).abs();
        let err1 = (x - x1).abs();

        if err0 < err1 {
            return m[2];
        }
        m[3]
    }

    /// `integralScale(vals, numVals, deltadown, deltaup)`: a scale that makes
    /// all values integral, or 0.0 if none is found.
    pub fn integral_scale(vals: &[f64], deltadown: f64, deltaup: f64) -> f64 {
        let num_vals = vals.len() as HighsInt;
        if num_vals == 0 {
            return 0.0;
        }

        // std::minmax_element with |a| < |b|: first smallest, last largest
        // (hazard H13: the guarantee assumes no NaN)
        let (minval, maxval) = minmax_abs(vals);

        let mut expshift: i32 = 0;

        // denominator 75 * 2^n so that the smallest value is not below 0.5,
        // ignoring tiny values
        if minval < -deltadown || minval > deltaup {
            expshift = math::frexp(minval).1;
        }
        expshift = cxx::max(-expshift, 0) + 3;

        // guard against making the largest value too big
        let mut exp_max_val = math::frexp(maxval).1;
        exp_max_val = cxx::min(exp_max_val, 32);
        if exp_max_val + expshift > 32 {
            expshift = 32 - exp_max_val;
        }

        let mut denom: u64 = 75u64 << expshift;
        let mut startdenom: i64 = denom as i64;
        // check integrality; otherwise compute a common denominator
        let mut val = HighsCDouble::new(vals[0]) * (startdenom as f64);
        let mut downval = (val + deltaup).floor();
        let mut fraction = val - downval;

        if fraction > deltadown {
            // continued fractions for small missing denominators
            denom = denom.wrapping_mul(Self::denominator(fraction.to_f64(), deltaup, 1000) as u64);
            val = HighsCDouble::new(vals[0]) * (denom as f64);
            downval = (val + deltaup).floor();
            fraction = val - downval;

            if fraction > deltadown {
                return 0.0;
            }
        }

        let mut currgcd: u64 = cast::f64_to_u64(downval.to_f64().abs());

        for i in 1..num_vals as usize {
            val = HighsCDouble::new(vals[i]) * (denom as f64);
            downval = (val + deltaup).floor();
            fraction = val - downval;

            if fraction > deltadown {
                val = HighsCDouble::new(vals[i]) * (startdenom as f64);
                fraction = val - val.floor();
                denom = denom.wrapping_mul(Self::denominator(fraction.to_f64(), deltaup, 1000) as u64);
                val = HighsCDouble::new(vals[i]) * (denom as f64);
                downval = (val + deltaup).floor();
                fraction = val - downval;

                if fraction > deltadown {
                    return 0.0;
                }
            }

            if currgcd != 1 {
                currgcd = Self::gcd(currgcd as i64, cast::f64_to_i64(downval.to_f64())) as u64;

                // divide by the gcd if the denominator gets large
                if denom > u32::MAX as u64 {
                    denom /= currgcd;
                    if startdenom != 1 {
                        startdenom /= Self::gcd(currgcd as i64, startdenom);
                    }
                    currgcd = 1;
                }
            }
        }

        denom as f64 / currgcd as f64
    }
}

/// `std::minmax_element` with the comparator `|a| < |b|`, as the standard
/// specifies it: the first smallest and the last largest element.
fn minmax_abs(vals: &[f64]) -> (f64, f64) {
    let mut imin = 0usize;
    let mut imax = 0usize;
    for (i, v) in vals.iter().enumerate().skip(1) {
        if v.abs() < vals[imin].abs() {
            imin = i;
        }
        if !(v.abs() < vals[imax].abs()) {
            imax = i;
        }
    }
    (vals[imin], vals[imax])
}
