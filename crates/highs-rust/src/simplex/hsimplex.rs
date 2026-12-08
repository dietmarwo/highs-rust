//! Port of `highs/simplex/HSimplex.cpp` (the `SimplexBasis` methods are in
//! `simplex_struct.rs`).

use crate::cxx::libm::{log, pow};
use crate::cxx::printf::{printf, Arg};
use crate::cxx::{max, min};
use crate::io::highs_io::highs_log_user;
use crate::lp_data::hconst::*;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsScale};
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::{HighsSimplexInfo, SimplexBasis};
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_is_infinity;

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

/// `appendNonbasicColsToBasis(lp, highs_basis, XnumNewCol)`.
pub fn append_nonbasic_cols_to_highs_basis(lp: &HighsLp, highs_basis: &mut HighsBasis, xnum_new_col: HighsInt) {
    if !highs_basis.valid {
        printf("\n!!Appending columns to invalid basis!!\n\n", &[]);
    }
    if xnum_new_col == 0 {
        return;
    }
    let new_num_col = lp.num_col_ + xnum_new_col;
    highs_basis.col_status.resize(u(new_num_col), HighsBasisStatus::Lower);
    for i_col in lp.num_col_..new_num_col {
        highs_basis.col_status[u(i_col)] = if !highs_is_infinity(-lp.col_lower_[u(i_col)]) {
            HighsBasisStatus::Lower
        } else if !highs_is_infinity(lp.col_upper_[u(i_col)]) {
            HighsBasisStatus::Upper
        } else {
            HighsBasisStatus::Zero
        };
    }
}

/// `appendNonbasicColsToBasis(lp, basis, XnumNewCol)`.
pub fn append_nonbasic_cols_to_basis(lp: &HighsLp, basis: &mut SimplexBasis, xnum_new_col: HighsInt) {
    if xnum_new_col == 0 {
        return;
    }
    let new_num_col = lp.num_col_ + xnum_new_col;
    let new_num_tot = new_num_col + lp.num_row_;
    basis.nonbasic_flag_.resize(u(new_num_tot), 0);
    basis.nonbasic_move_.resize(u(new_num_tot), 0);
    let mut i_row = lp.num_row_ - 1;
    while i_row >= 0 {
        let i_col = basis.basic_index_[u(i_row)];
        if i_col >= lp.num_col_ {
            basis.basic_index_[u(i_row)] += xnum_new_col;
        }
        basis.nonbasic_flag_[u(new_num_col + i_row)] = basis.nonbasic_flag_[u(lp.num_col_ + i_row)];
        basis.nonbasic_move_[u(new_num_col + i_row)] = basis.nonbasic_move_[u(lp.num_col_ + i_row)];
        i_row -= 1;
    }
    for i_col in lp.num_col_..new_num_col {
        basis.nonbasic_flag_[u(i_col)] = K_NONBASIC_FLAG_TRUE;
        let lower = lp.col_lower_[u(i_col)];
        let upper = lp.col_upper_[u(i_col)];
        let mv = if lower == upper {
            K_NONBASIC_MOVE_ZE
        } else if !highs_is_infinity(-lower) {
            if !highs_is_infinity(upper) {
                if lower.abs() < upper.abs() {
                    K_NONBASIC_MOVE_UP
                } else {
                    K_NONBASIC_MOVE_DN
                }
            } else {
                K_NONBASIC_MOVE_UP
            }
        } else if !highs_is_infinity(upper) {
            K_NONBASIC_MOVE_DN
        } else {
            K_NONBASIC_MOVE_ZE
        };
        basis.nonbasic_move_[u(i_col)] = mv;
    }
}

/// `appendBasicRowsToBasis(lp, highs_basis, XnumNewRow)`.
pub fn append_basic_rows_to_highs_basis(lp: &HighsLp, highs_basis: &mut HighsBasis, xnum_new_row: HighsInt) {
    if !highs_basis.valid {
        printf("\n!!Appending rows to invalid basis!!\n\n", &[]);
    }
    if xnum_new_row == 0 {
        return;
    }
    let new_num_row = lp.num_row_ + xnum_new_row;
    highs_basis.row_status.resize(u(new_num_row), HighsBasisStatus::Lower);
    for i_row in lp.num_row_..new_num_row {
        highs_basis.row_status[u(i_row)] = HighsBasisStatus::Basic;
    }
}

/// `appendBasicRowsToBasis(lp, basis, XnumNewRow)`.
pub fn append_basic_rows_to_basis(lp: &HighsLp, basis: &mut SimplexBasis, xnum_new_row: HighsInt) {
    if xnum_new_row == 0 {
        return;
    }
    let new_num_row = lp.num_row_ + xnum_new_row;
    let new_num_tot = lp.num_col_ + new_num_row;
    basis.nonbasic_flag_.resize(u(new_num_tot), 0);
    basis.nonbasic_move_.resize(u(new_num_tot), 0);
    basis.basic_index_.resize(u(new_num_row), 0);
    for i_row in lp.num_row_..new_num_row {
        basis.nonbasic_flag_[u(lp.num_col_ + i_row)] = K_NONBASIC_FLAG_FALSE;
        basis.nonbasic_move_[u(lp.num_col_ + i_row)] = 0;
        basis.basic_index_[u(i_row)] = lp.num_col_ + i_row;
    }
}

/// `getUnscaledInfeasibilities(options, scale, basis, info, highs_info)`.
pub fn get_unscaled_infeasibilities(options: &HighsOptions, scale: &HighsScale, basis: &SimplexBasis, info: &HighsSimplexInfo, highs_info: &mut HighsInfo) {
    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    highs_info.num_primal_infeasibilities = 0;
    highs_info.max_primal_infeasibility = 0.0;
    highs_info.sum_primal_infeasibilities = 0.0;
    highs_info.num_dual_infeasibilities = 0;
    highs_info.max_dual_infeasibility = 0.0;
    highs_info.sum_dual_infeasibilities = 0.0;
    let mut scale_mu;
    for i_var in 0..scale.num_col + scale.num_row {
        if basis.nonbasic_flag_[u(i_var)] == K_NONBASIC_FLAG_FALSE {
            continue;
        }
        if info.work_lower_[u(i_var)] == info.work_upper_[u(i_var)] {
            continue;
        }
        if i_var < scale.num_col {
            scale_mu = 1.0 / (scale.col[u(i_var)] / scale.cost);
        } else {
            let i_row = i_var - scale.num_col;
            scale_mu = scale.row[u(i_row)] * scale.cost;
        }
        let dual = info.work_dual_[u(i_var)];
        let lower = info.work_lower_[u(i_var)];
        let upper = info.work_upper_[u(i_var)];
        let unscaled_dual = dual * scale_mu;
        let dual_infeasibility = if highs_is_infinity(-lower) && highs_is_infinity(upper) {
            unscaled_dual.abs()
        } else {
            (-(basis.nonbasic_move_[u(i_var)] as i32)) as f64 * unscaled_dual
        };
        if dual_infeasibility > 0.0 {
            if dual_infeasibility >= dual_feasibility_tolerance {
                highs_info.num_dual_infeasibilities += 1;
            }
            highs_info.max_dual_infeasibility = max(dual_infeasibility, highs_info.max_dual_infeasibility);
            highs_info.sum_dual_infeasibilities += dual_infeasibility;
        }
    }
    for ix in 0..scale.num_row {
        let i_var = basis.basic_index_[u(ix)];
        if i_var < scale.num_col {
            scale_mu = scale.col[u(i_var)];
        } else {
            let i_row = i_var - scale.num_col;
            scale_mu = 1.0 / scale.row[u(i_row)];
        }
        let unscaled_lower = info.base_lower_[u(ix)] * scale_mu;
        let unscaled_value = info.base_value_[u(ix)] * scale_mu;
        let unscaled_upper = info.base_upper_[u(ix)] * scale_mu;
        let mut primal_infeasibility = 0.0;
        if unscaled_value < unscaled_lower - primal_feasibility_tolerance {
            primal_infeasibility = unscaled_lower - unscaled_value;
        } else if unscaled_value > unscaled_upper + primal_feasibility_tolerance {
            primal_infeasibility = unscaled_value - unscaled_upper;
        }
        if primal_infeasibility > 0.0 {
            highs_info.num_primal_infeasibilities += 1;
            highs_info.max_primal_infeasibility = max(primal_infeasibility, highs_info.max_primal_infeasibility);
            highs_info.sum_primal_infeasibilities += primal_infeasibility;
        }
    }
    set_solution_status(highs_info);
}

/// `setSolutionStatus(highs_info)`.
pub fn set_solution_status(highs_info: &mut HighsInfo) {
    highs_info.primal_solution_status = if highs_info.num_primal_infeasibilities < 0 {
        K_SOLUTION_STATUS_NONE
    } else if highs_info.num_primal_infeasibilities == 0 {
        K_SOLUTION_STATUS_FEASIBLE
    } else {
        K_SOLUTION_STATUS_INFEASIBLE
    } as HighsInt;
    highs_info.dual_solution_status = if highs_info.num_dual_infeasibilities < 0 {
        K_SOLUTION_STATUS_NONE
    } else if highs_info.num_dual_infeasibilities == 0 {
        K_SOLUTION_STATUS_FEASIBLE
    } else {
        K_SOLUTION_STATUS_INFEASIBLE
    } as HighsInt;
}

/// `scaleSimplexCost(options, lp, cost_scale)`.
pub fn scale_simplex_cost(options: &HighsOptions, lp: &mut HighsLp, cost_scale: &mut f64) {
    let max_allowed_cost_scale = pow(2.0, options.allowed_cost_scale_factor as f64);
    let mut max_nonzero_cost = 0.0;
    for i_col in 0..lp.num_col_ {
        if lp.col_cost_[u(i_col)] != 0.0 {
            max_nonzero_cost = max(lp.col_cost_[u(i_col)].abs(), max_nonzero_cost);
        }
    }
    *cost_scale = 1.0;
    let ln2 = log(2.0);
    if max_nonzero_cost > 0.0 && (max_nonzero_cost < (1.0 / 16.0) || max_nonzero_cost > 16.0) {
        *cost_scale = max_nonzero_cost;
        *cost_scale = pow(2.0, (log(*cost_scale) / ln2 + 0.5).floor());
        *cost_scale = min(*cost_scale, max_allowed_cost_scale);
    }
    if *cost_scale == 1.0 {
        highs_log_user(&options.log_options, HighsLogType::Info, "LP cost vector not scaled down: max cost is %g\n", &[Arg::F(max_nonzero_cost)]);
        return;
    }
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[u(i_col)] /= *cost_scale;
    }
    max_nonzero_cost /= *cost_scale;
    highs_log_user(
        &options.log_options,
        HighsLogType::Info,
        "LP cost vector scaled down by %g: max cost is %g\n",
        &[Arg::F(*cost_scale), Arg::F(max_nonzero_cost)],
    );
}

/// `unscaleSimplexCost(lp, cost_scale)`.
pub fn unscale_simplex_cost(lp: &mut HighsLp, cost_scale: f64) {
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[u(i_col)] *= cost_scale;
    }
}

/// `isBasisRightSize(lp, basis)`.
pub fn is_basis_right_size(lp: &HighsLp, basis: &SimplexBasis) -> bool {
    let mut right_size = true;
    right_size = basis.nonbasic_flag_.len() as HighsInt == lp.num_col_ + lp.num_row_ && right_size;
    right_size = basis.nonbasic_move_.len() as HighsInt == lp.num_col_ + lp.num_row_ && right_size;
    right_size = basis.basic_index_.len() as HighsInt == lp.num_row_ && right_size;
    right_size
}
