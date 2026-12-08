//! Port of `highs/util/HighsCDouble.h`: a compensated double (value plus
//! error term) giving roughly quad precision for the supported operations.
//!
//! Every operation repeats the original's floating-point operations in the
//! same order. Mathematically equivalent rewrites (swapping the arguments of
//! `two_sum`, merging steps) are not allowed: they change results for
//! overflow, NaN payloads and signed zeros, and for unnormalised values.
//!
//! Aliasing (hazard H9 in PLAN.md): C++ passes the right operand of the
//! compound assignments by reference, so `x += x` and `x -= x` read a low word
//! that the high-word step may already have changed, while Rust's `x += x`
//! uses a copy. The gate checks all four self-assignments against the C++
//! reference: they agree, because doubling (`x += x`) and cancelling
//! (`x -= x`) the high word are exact and leave the low word unchanged, and
//! `*=` and `/=` read both words before writing.

use crate::cxx::math;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsCDouble {
    hi: f64,
    lo: f64,
}

impl HighsCDouble {
    // Rump, "High precision evaluation of nonlinear functions", 2005.

    /// Exact transformation with `x + y = a + b` and `x = fl(a + b)`.
    #[inline(always)]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let x = a + b;
        let z = x - a;
        let y = (a - (x - z)) + (b - z);
        (x, y)
    }

    /// Splits a 53-bit double into two 26-bit halves with `x + y = a`.
    #[inline(always)]
    fn split(a: f64) -> (f64, f64) {
        const FACTOR: f64 = ((1i32 << 27) + 1) as f64;
        let c = FACTOR * a;
        let x = c - (c - a);
        let y = a - x;
        (x, y)
    }

    /// Exact transformation with `x + y = a * b` and `x = fl(a * b)`.
    #[inline(always)]
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        let x = a * b;
        let (a1, a2) = Self::split(a);
        let (b1, b2) = Self::split(b);
        let y = a2 * b2 - (((x - a1 * b1) - a2 * b1) - a1 * b2);
        (x, y)
    }

    /// Private two-word constructor of the original.
    #[inline(always)]
    const fn from_parts(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// `HighsCDouble(double val)`.
    #[inline(always)]
    pub const fn new(val: f64) -> Self {
        Self { hi: val, lo: 0.0 }
    }

    /// Builds a value from its raw words. Not part of the original API: the
    /// differential tests use it to load arbitrary (also unnormalised) states.
    #[inline(always)]
    pub const fn from_raw_parts(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// The raw words `(hi, lo)`. Not part of the original API.
    #[inline(always)]
    pub const fn raw_parts(&self) -> (f64, f64) {
        (self.hi, self.lo)
    }

    /// `explicit operator double()`: `hi + lo`.
    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// `operator+=(double)`.
    #[inline(always)]
    pub fn add_assign_f64(&mut self, v: f64) {
        let (hi, c) = Self::two_sum(v, self.hi);
        self.hi = hi;
        self.lo += c;
    }

    /// `operator+=(const HighsCDouble&)` with `v` a distinct object.
    #[inline(always)]
    pub fn add_assign_cd(&mut self, v: HighsCDouble) {
        self.add_assign_f64(v.hi);
        self.lo += v.lo;
    }

    /// `operator-=(double)`.
    #[inline(always)]
    pub fn sub_assign_f64(&mut self, v: f64) {
        self.add_assign_f64(-v);
    }

    /// `operator-=(const HighsCDouble&)`.
    #[inline(always)]
    pub fn sub_assign_cd(&mut self, v: HighsCDouble) {
        self.sub_assign_f64(v.hi);
        self.lo -= v.lo;
    }

    /// `operator*=(double)`.
    #[inline(always)]
    pub fn mul_assign_f64(&mut self, v: f64) {
        let c = self.lo * v;
        let (hi, lo) = Self::two_product(self.hi, v);
        self.hi = hi;
        self.lo = lo;
        self.add_assign_f64(c);
    }

    /// `operator*=(const HighsCDouble&)`.
    #[inline(always)]
    pub fn mul_assign_cd(&mut self, v: HighsCDouble) {
        let c1 = self.hi * v.lo;
        let c2 = self.lo * v.hi;
        let (hi, lo) = Self::two_product(self.hi, v.hi);
        self.hi = hi;
        self.lo = lo;
        self.add_assign_f64(c1);
        self.add_assign_f64(c2);
    }

    /// `operator/=(double)`. Renormalises first (upstream issue #3604).
    #[inline(always)]
    pub fn div_assign_f64(&mut self, v: f64) {
        self.renormalize();
        let d = Self::from_parts(self.hi / v, self.lo / v);
        let mut c = d.mul_f64(v).sub_cd(*self);
        c.hi /= v;
        c.lo /= v;
        *self = d.sub_cd(c);
    }

    /// `operator/=(const HighsCDouble&)`.
    #[inline(always)]
    pub fn div_assign_cd(&mut self, v: HighsCDouble) {
        let mut vn = v;
        vn.renormalize();
        self.renormalize();
        let d = Self::from_parts(self.hi / vn.hi, self.lo / vn.hi);
        let mut c = d.mul_cd(vn).sub_cd(*self);
        c.hi /= vn.hi;
        c.lo /= vn.hi;
        *self = d.sub_cd(c);
    }

    /// Unary `operator-`.
    #[inline(always)]
    pub fn neg_cd(self) -> Self {
        Self::from_parts(-self.hi, -self.lo)
    }

    /// `operator+(double) const`.
    #[inline(always)]
    pub fn add_f64(self, v: f64) -> Self {
        let (hi, lo) = Self::two_sum(self.hi, v);
        let mut res = Self::from_parts(hi, lo);
        res.lo += self.lo;
        res
    }

    /// `operator+(const HighsCDouble&) const`.
    #[inline(always)]
    pub fn add_cd(self, v: HighsCDouble) -> Self {
        let mut res = self.add_f64(v.hi);
        res.lo += v.lo;
        res
    }

    /// `operator-(double) const`.
    #[inline(always)]
    pub fn sub_f64(self, v: f64) -> Self {
        let (hi, lo) = Self::two_sum(self.hi, -v);
        let mut res = Self::from_parts(hi, lo);
        res.lo += self.lo;
        res
    }

    /// `operator-(const HighsCDouble&) const`.
    #[inline(always)]
    pub fn sub_cd(self, v: HighsCDouble) -> Self {
        let mut res = self.sub_f64(v.hi);
        res.lo -= v.lo;
        res
    }

    /// `operator*(double) const`.
    #[inline(always)]
    pub fn mul_f64(self, v: f64) -> Self {
        let (hi, lo) = Self::two_product(self.hi, v);
        let mut res = Self::from_parts(hi, lo);
        res.add_assign_f64(self.lo * v);
        res
    }

    /// `operator*(const HighsCDouble&) const`.
    #[inline(always)]
    pub fn mul_cd(self, v: HighsCDouble) -> Self {
        let mut res = self.mul_f64(v.hi);
        res.add_assign_f64(self.hi * v.lo);
        res
    }

    /// `operator/(double) const`.
    #[inline(always)]
    pub fn div_f64(self, v: f64) -> Self {
        let mut res = self;
        res.div_assign_f64(v);
        res
    }

    /// `operator/(const HighsCDouble&) const`.
    #[inline(always)]
    pub fn div_cd(self, v: HighsCDouble) -> Self {
        let mut res = self;
        res.div_assign_cd(v);
        res
    }

    /// `renormalize()`.
    #[inline(always)]
    pub fn renormalize(&mut self) {
        let (hi, lo) = Self::two_sum(self.hi, self.lo);
        self.hi = hi;
        self.lo = lo;
    }

    /// Friend `abs`: `v < 0 ? -v : v`.
    #[inline(always)]
    pub fn abs(self) -> Self {
        if self.to_f64() < 0.0 {
            self.neg_cd()
        } else {
            self
        }
    }

    /// Friend `sqrt`: double square root refined by one Newton step.
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        let c = (self.hi + self.lo).sqrt();
        // guard against division by zero
        if c == 0.0 {
            return Self::new(0.0);
        }
        let mut res = self.div_f64(c);
        res.add_assign_f64(c);
        // multiplication by 0.5 is exact
        res.hi *= 0.5;
        res.lo *= 0.5;
        res
    }

    /// Friend `floor`, with |x| < 1 as a special case (upstream #2041).
    #[inline(always)]
    pub fn floor(self) -> Self {
        if self.abs().to_f64() < 1.0 {
            if self.to_f64() == 0.0 || self.to_f64() > 0.0 {
                return Self::new(0.0);
            }
            return Self::new(-1.0);
        }
        let floor_x = self.to_f64().floor();
        let (hi, lo) = Self::two_sum(floor_x, self.sub_f64(floor_x).to_f64().floor());
        Self::from_parts(hi, lo)
    }

    /// Friend `ceil`, with |x| < 1 as a special case (upstream #2041).
    #[inline(always)]
    pub fn ceil(self) -> Self {
        if self.abs().to_f64() < 1.0 {
            if self.to_f64() == 0.0 || self.to_f64() < 0.0 {
                return Self::new(0.0);
            }
            return Self::new(1.0);
        }
        let ceil_x = self.to_f64().ceil();
        let (hi, lo) = Self::two_sum(ceil_x, self.sub_f64(ceil_x).to_f64().ceil());
        Self::from_parts(hi, lo)
    }

    /// Friend `round`: `floor(x + 0.5)`.
    #[inline(always)]
    pub fn round(self) -> Self {
        self.add_f64(0.5).floor()
    }

    /// Friend `ldexp`: scales both words.
    #[inline(always)]
    pub fn ldexp(self, exp: i32) -> Self {
        Self::from_parts(math::ldexp(self.hi, exp), math::ldexp(self.lo, exp))
    }
}

/// Friend `min`: `a < b ? a : b`.
#[inline(always)]
pub fn min(a: HighsCDouble, b: HighsCDouble) -> HighsCDouble {
    if a < b {
        a
    } else {
        b
    }
}

/// Friend `max`: `a > b ? a : b`.
#[inline(always)]
pub fn max(a: HighsCDouble, b: HighsCDouble) -> HighsCDouble {
    if a > b {
        a
    } else {
        b
    }
}

impl From<f64> for HighsCDouble {
    #[inline(always)]
    fn from(v: f64) -> Self {
        Self::new(v)
    }
}

impl From<HighsCDouble> for f64 {
    #[inline(always)]
    fn from(v: HighsCDouble) -> f64 {
        v.to_f64()
    }
}

// ---- operator overloads: each delegates to the named method above ----

impl Neg for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn neg(self) -> HighsCDouble {
        self.neg_cd()
    }
}

macro_rules! binop {
    ($tr:ident, $f:ident, $cd:ident, $d:ident, $d_cd:expr) => {
        impl $tr<HighsCDouble> for HighsCDouble {
            type Output = HighsCDouble;
            #[inline(always)]
            fn $f(self, v: HighsCDouble) -> HighsCDouble {
                self.$cd(v)
            }
        }
        impl $tr<f64> for HighsCDouble {
            type Output = HighsCDouble;
            #[inline(always)]
            fn $f(self, v: f64) -> HighsCDouble {
                self.$d(v)
            }
        }
        impl $tr<HighsCDouble> for f64 {
            type Output = HighsCDouble;
            #[inline(always)]
            fn $f(self, b: HighsCDouble) -> HighsCDouble {
                let f: fn(f64, HighsCDouble) -> HighsCDouble = $d_cd;
                f(self, b)
            }
        }
    };
}

// friend operator+(double a, const HighsCDouble& b) { return b + a; }
binop!(Add, add, add_cd, add_f64, |a, b| b.add_f64(a));
// friend operator-(double a, const HighsCDouble& b) { return -b + a; }
binop!(Sub, sub, sub_cd, sub_f64, |a, b| b.neg_cd().add_f64(a));
// friend operator*(double a, const HighsCDouble& b) { return b * a; }
binop!(Mul, mul, mul_cd, mul_f64, |a, b| b.mul_f64(a));
// friend operator/(double a, const HighsCDouble& b) { return HighsCDouble(a) / b; }
binop!(Div, div, div_cd, div_f64, |a, b| HighsCDouble::new(a).div_cd(b));

macro_rules! assignop {
    ($tr:ident, $f:ident, $cd:ident, $d:ident) => {
        impl $tr<HighsCDouble> for HighsCDouble {
            #[inline(always)]
            fn $f(&mut self, v: HighsCDouble) {
                self.$cd(v)
            }
        }
        impl $tr<f64> for HighsCDouble {
            #[inline(always)]
            fn $f(&mut self, v: f64) {
                self.$d(v)
            }
        }
    };
}

assignop!(AddAssign, add_assign, add_assign_cd, add_assign_f64);
assignop!(SubAssign, sub_assign, sub_assign_cd, sub_assign_f64);
assignop!(MulAssign, mul_assign, mul_assign_cd, mul_assign_f64);
assignop!(DivAssign, div_assign, div_assign_cd, div_assign_f64);

// ---- comparisons: all compare double(*this) with double(other) ----

impl PartialEq for HighsCDouble {
    #[inline(always)]
    fn eq(&self, other: &HighsCDouble) -> bool {
        self.to_f64() == other.to_f64()
    }
}

impl PartialEq<f64> for HighsCDouble {
    #[inline(always)]
    fn eq(&self, other: &f64) -> bool {
        self.to_f64() == *other
    }
}

impl PartialEq<HighsCDouble> for f64 {
    #[inline(always)]
    fn eq(&self, other: &HighsCDouble) -> bool {
        *self == other.to_f64()
    }
}

macro_rules! ord_impl {
    ($lhs:ty, $rhs:ty, $l:expr, $r:expr) => {
        impl PartialOrd<$rhs> for $lhs {
            #[inline(always)]
            fn partial_cmp(&self, other: &$rhs) -> Option<std::cmp::Ordering> {
                let (a, b): (f64, f64) = ($l(self), $r(other));
                a.partial_cmp(&b)
            }
            #[inline(always)]
            fn lt(&self, other: &$rhs) -> bool {
                $l(self) < $r(other)
            }
            #[inline(always)]
            fn le(&self, other: &$rhs) -> bool {
                $l(self) <= $r(other)
            }
            #[inline(always)]
            fn gt(&self, other: &$rhs) -> bool {
                $l(self) > $r(other)
            }
            #[inline(always)]
            fn ge(&self, other: &$rhs) -> bool {
                $l(self) >= $r(other)
            }
        }
    };
}

ord_impl!(HighsCDouble, HighsCDouble, |x: &HighsCDouble| x.to_f64(), |y: &HighsCDouble| y.to_f64());
ord_impl!(HighsCDouble, f64, |x: &HighsCDouble| x.to_f64(), |y: &f64| *y);
ord_impl!(f64, HighsCDouble, |x: &f64| *x, |y: &HighsCDouble| y.to_f64());
