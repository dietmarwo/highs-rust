//! Final MIP scaling from HiGHS v1.16.1 HPresolve.cpp (MIT).

use super::initial_sweep::Reduction;
use crate::cxx::{libm::log2, math::ldexp};
use crate::lp_data::hconst::HighsVarType;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;

fn power_of_two_scale(maximum: f64) -> f64 {
    if maximum == 0.0 {
        1.0
    } else {
        ldexp(1.0, (-log2(maximum)).round() as i32)
    }
}

/// `scaleMIP` operates at the successful `presolveReturn` boundary, where the
/// next operation publishes CSC. The sparse slots therefore suffice here.
/// Row scaling has no postsolve record. Each transformed column has one.
pub(super) fn scale_mip(
    lp: &mut HighsLp,
    original_columns: &[HighsInt],
    reductions: &mut Vec<Reduction>,
    small_matrix_value: f64,
) {
    let matrix = &mut lp.a_matrix_;
    let mut row_scale = vec![0.0_f64; lp.num_row_ as usize];
    for (col, &kind) in lp.integrality_.iter().enumerate() {
        if kind == HighsVarType::Continuous {
            for slot in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                let row = matrix.index_[slot] as usize;
                row_scale[row] = row_scale[row].max(matrix.value_[slot].abs());
            }
        }
    }
    for (row, scale) in row_scale.iter_mut().enumerate() {
        *scale = power_of_two_scale(*scale);
        if *scale == 1.0 {
            continue;
        }
        if lp.row_upper_[row] == f64::INFINITY {
            *scale = -*scale;
        }
        lp.row_lower_[row] *= *scale;
        lp.row_upper_[row] *= *scale;
        if *scale < 0.0 {
            std::mem::swap(&mut lp.row_lower_[row], &mut lp.row_upper_[row]);
        }
    }

    // Rewrite in place, preserving the original relative order of sparse slots.
    let mut read_start = 0;
    let mut write = 0;
    for (col, &original) in original_columns.iter().enumerate() {
        let read_end = matrix.start_[col + 1] as usize;
        matrix.start_[col] = write as HighsInt;
        for read in read_start..read_end {
            let row = matrix.index_[read];
            let scale = row_scale[row as usize];
            let value = matrix.value_[read] * scale;
            if scale == 1.0 || value.abs() > small_matrix_value {
                matrix.index_[write] = row;
                matrix.value_[write] = value;
                write += 1;
            }
        }
        read_start = read_end;
        if lp.integrality_[col] != HighsVarType::Continuous {
            continue;
        }
        let values = &mut matrix.value_[matrix.start_[col] as usize..write];
        let maximum = values
            .iter()
            .fold(0.0_f64, |max, value| max.max(value.abs()));
        let scale = power_of_two_scale(maximum);
        if scale == 1.0 {
            continue;
        }
        reductions.push(Reduction::LinearTransform {
            col: original as usize,
            scale,
            constant: 0.0,
        });
        let bound_scale = 1.0 / scale;
        lp.col_lower_[col] *= bound_scale;
        lp.col_upper_[col] *= bound_scale;
        lp.offset_ += lp.col_cost_[col] * 0.0;
        lp.col_cost_[col] *= scale;
        for slot in matrix.start_[col] as usize..write {
            let row = matrix.index_[slot] as usize;
            let row_constant = matrix.value_[slot] * 0.0;
            if lp.row_lower_[row] != f64::NEG_INFINITY {
                lp.row_lower_[row] -= row_constant;
            }
            if lp.row_upper_[row] != f64::INFINITY {
                lp.row_upper_[row] -= row_constant;
            }
            matrix.value_[slot] *= scale;
        }
    }
    matrix.start_[lp.num_col_ as usize] = write as HighsInt;
    matrix.index_.truncate(write);
    matrix.value_.truncate(write);
}
