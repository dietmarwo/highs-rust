//! Port of `highs/util/HighsSparseVectorSum.h`: a sparse accumulator of
//! `HighsCDouble` values. An entry that cancels to zero is kept as the
//! smallest normal double so that it stays in the nonzero list.

use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug, Default)]
pub struct HighsSparseVectorSum {
    pub values: Vec<HighsCDouble>,
    pub nonzeroinds: Vec<HighsInt>,
}

impl HighsSparseVectorSum {
    pub fn new(dimension: HighsInt) -> Self {
        let mut s = Self::default();
        s.set_dimension(dimension);
        s
    }

    pub fn set_dimension(&mut self, dimension: HighsInt) {
        self.values.resize(dimension as usize, HighsCDouble::default());
        self.nonzeroinds.reserve(dimension as usize);
    }

    /// `add(index, double value)`.
    pub fn add(&mut self, index: HighsInt, value: f64) {
        let i = index as usize;
        if self.values[i] != 0.0 {
            self.values[i] += value;
        } else {
            self.values[i] = HighsCDouble::new(value);
            self.nonzeroinds.push(index);
        }
        if self.values[i] == 0.0 {
            self.values[i] = HighsCDouble::new(f64::MIN_POSITIVE);
        }
    }

    /// `add(index, HighsCDouble value)`.
    pub fn add_cd(&mut self, index: HighsInt, value: HighsCDouble) {
        let i = index as usize;
        if self.values[i] != 0.0 {
            self.values[i] += value;
        } else {
            self.values[i] = value;
            self.nonzeroinds.push(index);
        }
        if self.values[i] == 0.0 {
            self.values[i] = HighsCDouble::new(f64::MIN_POSITIVE);
        }
    }

    pub fn get_nonzeros(&self) -> &[HighsInt] {
        &self.nonzeroinds
    }

    /// `getValue<double>(index)`.
    pub fn get_value(&self, index: HighsInt) -> f64 {
        self.values[index as usize].to_f64()
    }

    /// `getValue<HighsCDouble>(index)`.
    pub fn get_value_cd(&self, index: HighsInt) -> HighsCDouble {
        self.values[index as usize]
    }

    pub fn clear(&mut self) {
        if 10 * self.nonzeroinds.len() < 3 * self.values.len() {
            for &i in &self.nonzeroinds {
                self.values[i as usize] = HighsCDouble::new(0.0);
            }
        } else {
            let n = self.values.len();
            self.values.clear();
            self.values.resize(n, HighsCDouble::new(0.0));
        }
        self.nonzeroinds.clear();
    }

    /// `partition(pred)`: `std::partition` on the nonzero indices.
    pub fn partition<P: FnMut(&HighsInt) -> bool>(&mut self, pred: P) -> HighsInt {
        crate::cxx::algo::partition(&mut self.nonzeroinds, pred) as HighsInt
    }

    /// `cleanup(isZero)`: drops entries for which `is_zero(pos, value)`.
    pub fn cleanup<F: FnMut(HighsInt, f64) -> bool>(&mut self, mut is_zero: F) {
        let mut num_nz = self.nonzeroinds.len() as HighsInt;
        let mut i = num_nz - 1;
        while i >= 0 {
            let pos = self.nonzeroinds[i as usize];
            let val = self.values[pos as usize].to_f64();
            if is_zero(pos, val) {
                self.values[pos as usize] = HighsCDouble::new(0.0);
                num_nz -= 1;
                self.nonzeroinds.swap(num_nz as usize, i as usize);
            }
            i -= 1;
        }
        self.nonzeroinds.truncate(num_nz as usize);
    }
}
