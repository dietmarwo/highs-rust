//! Port of `simplex/HEkkInterface.cpp`.

use crate::lp_data::highs_lp_utils::{append_cols_to_lp_vectors, append_rows_to_lp_vectors};
use crate::simplex::hekk::HEkk;
use crate::util::highs_int::HighsInt;

impl HEkk {
    /// `appendColsToVectors(num_new_col, colCost, colLower, colUpper)`.
    pub fn append_cols_to_vectors(&mut self, num_new_col: HighsInt, col_cost: &[f64], col_lower: &[f64], col_upper: &[f64]) {
        append_cols_to_lp_vectors(&mut self.lp_, num_new_col, col_cost, col_lower, col_upper);
    }

    /// `appendRowsToVectors(num_new_row, rowLower, rowUpper)`.
    pub fn append_rows_to_vectors(&mut self, num_new_row: HighsInt, row_lower: &[f64], row_upper: &[f64]) {
        append_rows_to_lp_vectors(&mut self.lp_, num_new_row, row_lower, row_upper);
    }
}
