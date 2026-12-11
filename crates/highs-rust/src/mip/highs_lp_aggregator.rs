//! Sparse weighted row aggregation from `highs/mip/HighsLpAggregator.cpp` (MIT).

use super::highs_lp_relaxation::HighsLpRelaxation;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::term_is_zero;

pub struct HighsLpAggregator {
    rows: HighsSparseMatrix,
    sum: HighsSparseVectorSum,
}

impl HighsLpAggregator {
    pub fn new(lp: &HighsLpRelaxation) -> Self {
        let model = lp.solver().get_lp();
        let mut rows = HighsSparseMatrix::default();
        rows.create_rowwise(&model.a_matrix_);
        Self {
            rows,
            sum: HighsSparseVectorSum::new(model.num_col_ + model.num_row_),
        }
    }

    pub fn add_row(&mut self, row: HighsInt, weight: f64) {
        let begin = self.rows.start_[row as usize] as usize;
        let end = self.rows.start_[row as usize + 1] as usize;
        for entry in begin..end {
            self.sum
                .add(self.rows.index_[entry], weight * self.rows.value_[entry]);
        }
        self.sum.add(self.rows.num_col_ + row, -weight);
    }

    pub(crate) fn row_maximum_coefficient(&self, row: HighsInt) -> f64 {
        let row = row as usize;
        self.rows.value_[self.rows.start_[row] as usize..self.rows.start_[row + 1] as usize]
            .iter().map(|coefficient| coefficient.abs()).fold(0.0, f64::max)
    }

    pub fn aggregation(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        epsilon: f64,
        negate: bool,
    ) -> (Vec<HighsInt>, Vec<f64>) {
        let columns = self.rows.num_col_;
        self.sum.cleanup(|col, value| {
            col < columns && term_is_zero(value, lower[col as usize], upper[col as usize], epsilon)
        });
        let indices = self.sum.get_nonzeros().to_vec();
        let values = indices
            .iter()
            .map(|&index| {
                let value = self.sum.get_value(index);
                if negate {
                    -value
                } else {
                    value
                }
            })
            .collect();
        (indices, values)
    }

    pub fn clear(&mut self) {
        self.sum.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.sum.get_nonzeros().is_empty()
    }
}
