//! Numeric utilities from HiGHS v1.16.1 presolve/ICrashUtil.cpp (MIT).

use crate::cxx;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::hstruct::HighsSolution;

pub(super) fn vector_product(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

pub(super) fn initial_solution(lp: &HighsLp) -> Option<HighsSolution> {
    let mut solution = HighsSolution::default();
    for (col, (&lower, &upper)) in lp.col_lower_.iter().zip(&lp.col_upper_).enumerate() {
        let value = if lower <= 0.0 && upper >= 0.0 {
            0.0
        } else if lower > 0.0 {
            lower
        } else if upper < 0.0 {
            upper
        } else {
            crate::cxx::printf::printf(
                "ICrash error: setting initial value for column %d\n",
                &[crate::cxx::printf::Arg::I(col as i64)],
            );
            return None;
        };
        solution.col_value.push(value);
    }
    Some(solution)
}

/// With multipliers this is minimizeComponentIca, otherwise it is
/// minimizeComponentQP. Both use the same coefficient accumulation order.
pub(super) fn minimize_component(
    col: usize,
    mu: f64,
    lambda: Option<&[f64]>,
    lp: &HighsLp,
    residual: &mut [f64],
    solution: &mut HighsSolution,
) {
    let matrix = &lp.a_matrix_;
    let entries = matrix.start_[col] as usize..matrix.start_[col + 1] as usize;
    let mut a = 0.0;
    let mut b = 0.0;
    for k in entries.clone() {
        let row = matrix.index_[k] as usize;
        let coefficient = matrix.value_[k];
        a += coefficient * coefficient;
        let mut bracket = -residual[row] - coefficient * solution.col_value[col];
        if let Some(lambda) = lambda {
            bracket += lambda[row];
        }
        b += coefficient * bracket;
    }
    a *= 0.5 / mu;
    b = (0.5 / mu) * b + 0.5 * lp.col_cost_[col];
    let theta = -b / a;
    let new_x = if theta > 0.0 {
        cxx::min(theta, lp.col_upper_[col])
    } else {
        cxx::max(theta, lp.col_lower_[col])
    };
    let delta_x = new_x - solution.col_value[col];
    solution.col_value[col] += delta_x;
    for k in entries {
        let row = matrix.index_[k] as usize;
        let delta = matrix.value_[k] * delta_x;
        if lambda.is_some() {
            residual[row] -= delta;
            solution.row_value[row] += delta;
        } else {
            solution.row_value[row] += delta;
            residual[row] = (lp.row_upper_[row] - solution.row_value[row]).abs();
        }
    }
}

pub(super) fn residual(lp: &HighsLp, solution: &HighsSolution, signed: bool) -> Vec<f64> {
    lp.row_upper_
        .iter()
        .zip(&solution.row_value)
        .map(|(&upper, &value)| {
            let r = upper - value;
            if signed {
                r
            } else {
                r.abs()
            }
        })
        .collect()
}
