//! Port of `simplex/HSimplexDebug.cpp`: the CHUZC failure reports of the
//! dual row and the free-function nonbasic flag check.

use crate::cxx::printf::Arg;
use crate::io::highs_io::highs_log_dev;
use crate::lp_data::hconst::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::SimplexBasis;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};

/// `debugDualChuzcFailNorms(workCount, workData, workDataNorm, numVar,
/// workDual, workDualNorm)`.
pub fn debug_dual_chuzc_fail_norms(
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    work_data_norm: &mut f64,
    num_var: HighsInt,
    work_dual: &[f64],
    work_dual_norm: &mut f64,
) {
    *work_data_norm = 0.0;
    for i in 0..work_count.max(0) as usize {
        let value = work_data[i].1;
        *work_data_norm += value * value;
    }
    *work_data_norm = work_data_norm.sqrt();
    *work_dual_norm = 0.0;
    for i_var in 0..num_var.max(0) as usize {
        let value = work_dual[i_var];
        *work_dual_norm += value * value;
    }
    *work_dual_norm = work_dual_norm.sqrt();
}

/// The common report of the three failure checks.
fn report_chuzc_fail(
    options: &HighsOptions,
    headline: &str,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    remain_theta: Option<f64>,
) {
    let lo = &options.log_options;
    highs_log_dev(lo, HighsLogType::Info, headline, &[]);
    let mut work_data_norm = 0.0;
    let mut work_dual_norm = 0.0;
    debug_dual_chuzc_fail_norms(work_count, work_data, &mut work_data_norm, num_var, work_dual, &mut work_dual_norm);
    let f = HIGHSINT_FORMAT;
    match remain_theta {
        Some(remain_theta) => highs_log_dev(
            lo,
            HighsLogType::Info,
            &format!("DualChuzC:     workCount = %{f}; selectTheta=%g; remainTheta=%g\n"),
            &[Arg::I(work_count as i64), Arg::F(select_theta), Arg::F(remain_theta)],
        ),
        None => highs_log_dev(
            lo,
            HighsLogType::Info,
            &format!("DualChuzC:     workCount = %{f}; selectTheta=%g\n"),
            &[Arg::I(work_count as i64), Arg::F(select_theta)],
        ),
    }
    highs_log_dev(
        lo,
        HighsLogType::Info,
        "DualChuzC:     workDataNorm = %g; workDualNorm = %g\n",
        &[Arg::F(work_data_norm), Arg::F(work_dual_norm)],
    );
}

/// `debugDualChuzcFailQuad0(options, workCount, workData, numVar, workDual,
/// selectTheta, remainTheta, force)`.
#[allow(clippy::too_many_arguments)]
pub fn debug_dual_chuzc_fail_quad0(
    options: &HighsOptions,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    remain_theta: f64,
    force: bool,
) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt && !force {
        return HighsDebugStatus::NotChecked;
    }
    report_chuzc_fail(
        options,
        "DualChuzC:     No change in loop 2 so return error\n",
        work_count,
        work_data,
        num_var,
        work_dual,
        select_theta,
        Some(remain_theta),
    );
    HighsDebugStatus::Ok
}

/// `debugDualChuzcFailQuad1(options, workCount, workData, numVar, workDual,
/// selectTheta, force)`.
pub fn debug_dual_chuzc_fail_quad1(
    options: &HighsOptions,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    force: bool,
) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt && !force {
        return HighsDebugStatus::NotChecked;
    }
    report_chuzc_fail(
        options,
        "DualChuzC:     No group identified in quad search so return error\n",
        work_count,
        work_data,
        num_var,
        work_dual,
        select_theta,
        None,
    );
    HighsDebugStatus::Ok
}

/// `debugDualChuzcFailHeap(options, workCount, workData, numVar, workDual,
/// selectTheta, force)`.
pub fn debug_dual_chuzc_fail_heap(
    options: &HighsOptions,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    force: bool,
) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt && !force {
        return HighsDebugStatus::NotChecked;
    }
    report_chuzc_fail(
        options,
        "DualChuzC:     No entries in heap so return error\n",
        work_count,
        work_data,
        num_var,
        work_dual,
        select_theta,
        None,
    );
    HighsDebugStatus::Ok
}

/// `debugNonbasicFlagConsistent(options, lp, basis)`.
pub fn debug_nonbasic_flag_consistent(options: &HighsOptions, lp: &HighsLp, basis: &SimplexBasis) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return HighsDebugStatus::NotChecked;
    }
    let mut return_status = HighsDebugStatus::Ok;
    let num_tot = lp.num_col_ + lp.num_row_;
    let right_size = basis.nonbasic_flag_.len() as HighsInt == num_tot;
    let lo = &options.log_options;
    if !right_size {
        highs_log_dev(lo, HighsLogType::Error, "nonbasicFlag size error\n", &[]);
        return_status = HighsDebugStatus::LogicalError;
    }
    let mut num_basic_variables: HighsInt = 0;
    for var in 0..num_tot.max(0) as usize {
        if basis.nonbasic_flag_[var] == K_NONBASIC_FLAG_FALSE {
            num_basic_variables += 1;
        }
    }
    let right_num_basic_variables = num_basic_variables == lp.num_row_;
    if !right_num_basic_variables {
        let f = HIGHSINT_FORMAT;
        highs_log_dev(
            lo,
            HighsLogType::Error,
            &format!("nonbasicFlag has %{f}, not %{f} basic variables\n"),
            &[Arg::I(num_basic_variables as i64), Arg::I(lp.num_row_ as i64)],
        );
        return_status = HighsDebugStatus::LogicalError;
    }
    return_status
}
