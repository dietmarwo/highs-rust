//! Port of `highs/util/HVectorBase.{h,cpp}` and `highs/util/HVector.h`: the
//! sparse work vector of the simplex solvers, over `double` (`HVector`) or
//! `HighsCDouble` (`HVectorQuad`).
//!
//! `size`, `count`, `packCount` and `synthetic_tick` have no initialisers
//! in the original and are zero here; a vector is used only after
//! `setup`. The PAMI link pointer `next` is set to null by `setup` and
//! `clearScalars` and read only by the parallel dual simplex; it is kept as
//! a flag (`next_set`, false for null) until that layer is ported.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::lp_data::hconst::{K_HIGHS_TINY, K_HIGHS_ZERO};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;

/// A value of either real type, for the mixed arithmetic of `saxpy`.
#[derive(Clone, Copy, Debug)]
pub enum Num {
    D(f64),
    C(HighsCDouble),
}

impl Num {
    /// `a * b` with the C++ overload: `double * double` is a double, any
    /// product with a `HighsCDouble` is one (`double * cd` is `cd * double`).
    fn mul(a: Num, b: Num) -> Num {
        match (a, b) {
            (Num::D(x), Num::D(y)) => Num::D(x * y),
            (Num::D(x), Num::C(y)) => Num::C(y.mul_f64(x)),
            (Num::C(x), Num::D(y)) => Num::C(x.mul_f64(y)),
            (Num::C(x), Num::C(y)) => Num::C(x.mul_cd(y)),
        }
    }

    /// `a + b` likewise (`double + cd` is `cd + double`).
    fn add(a: Num, b: Num) -> Num {
        match (a, b) {
            (Num::D(x), Num::D(y)) => Num::D(x + y),
            (Num::D(x), Num::C(y)) => Num::C(y.add_f64(x)),
            (Num::C(x), Num::D(y)) => Num::C(x.add_f64(y)),
            (Num::C(x), Num::C(y)) => Num::C(x.add_cd(y)),
        }
    }
}

/// The real type of an `HVectorBase`: `f64` or `HighsCDouble`.
pub trait Real: Copy + Default + std::fmt::Debug {
    fn zero() -> Self;
    fn from_num(n: Num) -> Self;
    fn to_num(self) -> Num;
    /// `(double)x`.
    fn to_f64(self) -> f64;
    /// `abs(x)` compared with `double`s (`HighsCDouble` compares through
    /// `double(*this)`).
    fn abs_f64(self) -> f64;
    /// `x == Real{0}`.
    fn is_zero(self) -> bool;
    /// `x * x`.
    fn square(self) -> Self;
    /// `x += y`.
    fn add_assign(&mut self, y: Self);
    /// `a == b` as `std::vector::operator==` compares elements.
    fn equal(self, other: Self) -> bool;
}

impl Real for f64 {
    fn zero() -> Self {
        0.0
    }
    fn from_num(n: Num) -> Self {
        match n {
            Num::D(x) => x,
            Num::C(c) => c.to_f64(),
        }
    }
    fn to_num(self) -> Num {
        Num::D(self)
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn abs_f64(self) -> f64 {
        self.abs()
    }
    fn is_zero(self) -> bool {
        self == 0.0
    }
    fn square(self) -> Self {
        self * self
    }
    fn add_assign(&mut self, y: Self) {
        *self += y;
    }
    fn equal(self, other: Self) -> bool {
        self == other
    }
}

impl Real for HighsCDouble {
    fn zero() -> Self {
        HighsCDouble::new(0.0)
    }
    fn from_num(n: Num) -> Self {
        match n {
            Num::D(x) => HighsCDouble::new(x),
            Num::C(c) => c,
        }
    }
    fn to_num(self) -> Num {
        Num::C(self)
    }
    fn to_f64(self) -> f64 {
        HighsCDouble::to_f64(self)
    }
    fn abs_f64(self) -> f64 {
        HighsCDouble::abs(self).to_f64()
    }
    fn is_zero(self) -> bool {
        HighsCDouble::to_f64(self) == 0.0
    }
    fn square(self) -> Self {
        self.mul_cd(self)
    }
    fn add_assign(&mut self, y: Self) {
        self.add_assign_cd(y);
    }
    fn equal(self, other: Self) -> bool {
        HighsCDouble::to_f64(self) == HighsCDouble::to_f64(other)
    }
}

/// `HVectorBase<Real>`.
#[derive(Clone, Debug, Default)]
pub struct HVectorBase<R: Real> {
    pub size: HighsInt,
    pub count: HighsInt,
    pub index: Vec<HighsInt>,
    pub array: Vec<R>,
    pub synthetic_tick: f64,
    pub cwork: Vec<HighsBool>,
    pub iwork: Vec<HighsInt>,
    /// `next != nullptr` (see the module comment).
    pub next_set: bool,
    pub pack_flag: bool,
    pub pack_count: HighsInt,
    pub pack_index: Vec<HighsInt>,
    pub pack_value: Vec<R>,
}

/// `HVector`.
pub type HVector = HVectorBase<f64>;
/// `HVectorQuad`.
pub type HVectorQuad = HVectorBase<HighsCDouble>;

impl<R: Real> HVectorBase<R> {
    /// `setup(size_)`. `index`, `packIndex` and `packValue` are resized, so
    /// they keep their leading entries, as `std::vector::resize` does.
    pub fn setup(&mut self, size_: HighsInt) {
        self.size = size_;
        self.count = 0;
        let n = self.size as usize;
        self.index.resize(n, 0);
        self.array = vec![R::zero(); n];
        self.cwork = vec![0; n + 6400];
        self.iwork = vec![0; n * 4];
        self.pack_count = 0;
        self.pack_index.resize(n, 0);
        self.pack_value.resize(n, R::zero());
        self.pack_flag = false;
        self.synthetic_tick = 0.0;
        self.next_set = false;
    }

    /// `clear()`: dense when the count is unknown or above 30% of the size.
    pub fn clear(&mut self) {
        let dense_clear = self.count < 0 || self.count as f64 > self.size as f64 * 0.3;
        if dense_clear {
            self.array = vec![R::zero(); self.size as usize];
        } else {
            for i in 0..self.count as usize {
                self.array[self.index[i] as usize] = R::zero();
            }
        }
        self.clear_scalars();
    }

    /// `clearScalars()`.
    pub fn clear_scalars(&mut self) {
        self.pack_flag = false;
        self.count = 0;
        self.synthetic_tick = 0.0;
        self.next_set = false;
    }

    /// `tight()`: zero the entries below `kHighsTiny` in magnitude, keeping
    /// the index if the count is known.
    pub fn tight(&mut self) {
        let mut total_count: HighsInt = 0;
        if self.count < 0 {
            for val in self.array.iter_mut() {
                if val.abs_f64() < K_HIGHS_TINY {
                    *val = R::zero();
                }
            }
        } else {
            for i in 0..self.count as usize {
                let my_index = self.index[i];
                let value = self.array[my_index as usize];
                if value.abs_f64() >= K_HIGHS_TINY {
                    self.index[total_count as usize] = my_index;
                    total_count += 1;
                } else {
                    self.array[my_index as usize] = R::zero();
                }
            }
            self.count = total_count;
        }
    }

    /// `pack()`.
    pub fn pack(&mut self) {
        if !self.pack_flag {
            return;
        }
        self.pack_flag = false;
        self.pack_count = 0;
        // `for (i = 0; i < count; i++)`: nothing when the count is unknown (-1).
        for i in 0..self.count.max(0) as usize {
            let ipack = self.index[i];
            let k = self.pack_count as usize;
            self.pack_index[k] = ipack;
            self.pack_value[k] = self.array[ipack as usize];
            self.pack_count += 1;
        }
    }

    /// `reIndex()`: rebuild the index if the count is unknown or above 10%
    /// of the size. `(double)array[i]` is true for NaN.
    pub fn re_index(&mut self) {
        if self.count >= 0 && self.count as f64 <= self.size as f64 * 0.1 {
            return;
        }
        self.count = 0;
        for i in 0..self.size {
            if self.array[i as usize].to_f64() != 0.0 {
                self.index[self.count as usize] = i;
                self.count += 1;
            }
        }
    }

    /// `copy(from)` from a vector of either real type.
    pub fn copy_from<F: Real>(&mut self, from: &HVectorBase<F>) {
        self.clear();
        self.synthetic_tick = from.synthetic_tick;
        let from_count = from.count;
        self.count = from_count;
        for i in 0..from_count.max(0) as usize {
            let i_from = from.index[i];
            let x_from = from.array[i_from as usize];
            self.index[i] = i_from;
            self.array[i_from as usize] = R::from_num(x_from.to_num());
        }
    }

    /// `norm2()`: the squared 2-norm over the indexed entries.
    pub fn norm2(&self) -> R {
        let mut result = R::zero();
        for i in 0..self.count.max(0) as usize {
            let value = self.array[self.index[i] as usize];
            result.add_assign(value.square());
        }
        result
    }

    /// `saxpy(pivotX, pivot)`: add `pivotX * pivot`, indexing new nonzeros
    /// without tracking cancellation; results below `kHighsTiny` become
    /// `kHighsZero`.
    pub fn saxpy<X: Real, P: Real>(&mut self, pivot_x: X, pivot: &HVectorBase<P>) {
        let mut work_count = self.count;
        for k in 0..pivot.count.max(0) as usize {
            let i_row = pivot.index[k];
            let x0 = self.array[i_row as usize];
            let x1 = R::from_num(Num::add(x0.to_num(), Num::mul(pivot_x.to_num(), pivot.array[i_row as usize].to_num())));
            if x0.is_zero() {
                self.index[work_count as usize] = i_row;
                work_count += 1;
            }
            self.array[i_row as usize] = if x1.abs_f64() < K_HIGHS_TINY { R::from_num(Num::D(K_HIGHS_ZERO)) } else { x1 };
        }
        self.count = work_count;
    }

    /// `isEqual(v0)`.
    pub fn is_equal(&self, v0: &HVectorBase<R>) -> bool {
        if self.size != v0.size {
            return false;
        }
        if self.count != v0.count {
            return false;
        }
        if self.index != v0.index {
            return false;
        }
        if self.array.len() != v0.array.len() || !self.array.iter().zip(&v0.array).all(|(a, b)| a.equal(*b)) {
            return false;
        }
        if self.synthetic_tick != v0.synthetic_tick {
            return false;
        }
        true
    }
}
