//! Port of `highs/lp_data/HighsSolutionDebug.{h,cpp}`.
//! `debugHighsLpSolution`, which takes a solver object, came with the
//! simplex solver (stage 7f).

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_debug::debug_worse_status;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution::*;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::model::highs_hessian::HighsHessian;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::{hf, highs_relative_difference};

const LARGE_RELATIVE_SOLUTION_PARAM_ERROR: f64 = 1e-12;
const LARGE_RESIDUAL_ERROR: f64 = 1e-12;

/// `sqrt(large_relative_solution_param_error)`.
fn excessive_relative_solution_param_error() -> f64 {
    LARGE_RELATIVE_SOLUTION_PARAM_ERROR.sqrt()
}

/// `sqrt(large_residual_error)`.
fn excessive_residual_error() -> f64 {
    LARGE_RESIDUAL_ERROR.sqrt()
}

/// `debugHighsLpSolution(message, solver_object)`: checks the solver
/// object's model status and info against its solution (an LP: empty
/// Hessian).
pub fn debug_highs_lp_solution(message: &[u8], solver_object: &HighsLpSolverObject) -> HighsDebugStatus {
    // Non-trivially expensive analysis of a solution to a model
    //
    // Called to check the unscaled model status and solution params
    let check_model_status_and_highs_info = true;
    // Define an empty Hessian
    let hessian = HighsHessian::new();
    debug_highs_solution_full(
        message,
        &solver_object.options_.borrow(),
        solver_object.lp_,
        &hessian,
        solver_object.solution_,
        solver_object.basis_,
        solver_object.model_status_,
        solver_object.highs_info_,
        check_model_status_and_highs_info,
    )
}

/// `debugHighsSolution(message, options, model, solution, basis)`: checks
/// the solution alone.
pub fn debug_highs_solution(
    message: &[u8],
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
) -> HighsDebugStatus {
    let mut dummy_model_status = HighsModelStatus::Notset;
    let mut dummy_highs_info = HighsInfo::default();
    reset_model_status_and_highs_info(&mut dummy_model_status, &mut dummy_highs_info);
    debug_highs_solution_full(
        message,
        options,
        &model.lp_,
        &model.hessian_,
        solution,
        basis,
        dummy_model_status,
        &dummy_highs_info,
        false,
    )
}

/// `debugHighsSolution(message, options, model, solution, basis,
/// model_status, info)`: checks the solution against a model status and
/// info.
#[allow(clippy::too_many_arguments)]
pub fn debug_highs_solution_with_status(
    message: &[u8],
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
    model_status: HighsModelStatus,
    info: &HighsInfo,
) -> HighsDebugStatus {
    debug_highs_solution_full(message, options, &model.lp_, &model.hessian_, solution, basis, model_status, info, true)
}

/// `debugHighsSolution(message, options, lp, hessian, solution, basis,
/// model_status, highs_info, check_model_status_and_highs_info)`.
#[allow(clippy::too_many_arguments)]
pub fn debug_highs_solution_full(
    message: &[u8],
    options: &HighsOptions,
    lp: &HighsLp,
    hessian: &HighsHessian,
    solution: &HighsSolution,
    basis: &HighsBasis,
    model_status: HighsModelStatus,
    highs_info: &HighsInfo,
    check_model_status_and_highs_info: bool,
) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return HighsDebugStatus::NotChecked;
    }
    let mut local_model_status = HighsModelStatus::Notset;
    let mut local_highs_info = HighsInfo::default();
    if check_model_status_and_highs_info {
        let mut local_objective_function_value = 0.0;
        if solution.value_valid {
            local_objective_function_value = lp.objective_value(&solution.col_value) + hessian.objective_value(&solution.col_value);
        }
        local_highs_info.objective_function_value = local_objective_function_value;
    }
    let mut primal_dual_errors = HighsPrimalDualErrors::default();
    let get_residuals = true;
    let mut gradient: Vec<f64> = Vec::new();
    let is_qp = hessian.dim_ > 0;
    if is_qp {
        hessian.product(&solution.col_value, &mut gradient);
    } else {
        gradient = vec![0.0; lp.num_col_ as usize];
    }
    for c in 0..lp.num_col_ as usize {
        gradient[c] += lp.col_cost_[c];
    }
    get_kkt_failures(options, is_qp, lp, &gradient, solution, &mut local_highs_info, get_residuals);
    get_primal_dual_basis_errors(options, lp, solution, basis, &mut primal_dual_errors);
    get_primal_dual_glpsol_errors(options, lp, &gradient, solution, &mut primal_dual_errors);
    let num_primal_infeasibility = local_highs_info.num_primal_infeasibilities;
    let num_dual_infeasibility = local_highs_info.num_dual_infeasibilities;
    if check_model_status_and_highs_info {
        local_model_status = model_status;
        let return_status = debug_compare_highs_info(options, highs_info, &local_highs_info);
        if return_status != HighsDebugStatus::Ok {
            return return_status;
        }
    } else if num_primal_infeasibility == 0 && num_dual_infeasibility == 0 {
        local_model_status = HighsModelStatus::Optimal;
    }
    if check_model_status_and_highs_info && model_status == HighsModelStatus::Optimal {
        let mut error_found = false;
        let status_text = util_model_status_to_string(model_status).as_bytes();
        if num_primal_infeasibility > 0 {
            error_found = true;
            highs_log_dev(
                &options.log_options,
                HighsLogType::Error,
                &hf("debugHighsLpSolution: %{H} primal infeasibilities but model status is %s\n"),
                &[Arg::I(num_primal_infeasibility as i64), Arg::S(status_text)],
            );
        }
        if num_dual_infeasibility > 0 {
            error_found = true;
            highs_log_dev(
                &options.log_options,
                HighsLogType::Error,
                &hf("debugHighsLpSolution: %{H} dual infeasibilities but model status is %s\n"),
                &[Arg::I(num_dual_infeasibility as i64), Arg::S(status_text)],
            );
        }
        if error_found {
            return HighsDebugStatus::LogicalError;
        }
    }
    debug_report_highs_solution(message, &options.log_options, &local_highs_info, local_model_status);
    debug_analyse_primal_dual_errors(options, &mut primal_dual_errors)
}

/// `debugReportHighsSolution(message, log_options, highs_info,
/// model_status)`.
pub fn debug_report_highs_solution(message: &[u8], log_options: &HighsLogOptions, highs_info: &HighsInfo, model_status: HighsModelStatus) {
    let i = HighsLogType::Info;
    highs_log_dev(log_options, i, "\nHiGHS solution: %s\n", &[Arg::S(message)]);
    if highs_info.num_primal_infeasibilities >= 0 || highs_info.num_dual_infeasibilities >= 0 {
        highs_log_dev(log_options, i, "Infeas:                ", &[]);
    }
    if highs_info.num_primal_infeasibilities >= 0 {
        highs_log_dev(
            log_options,
            i,
            &hf("Pr %{H}(Max %.4g, Sum %.4g); "),
            &[
                Arg::I(highs_info.num_primal_infeasibilities as i64),
                Arg::F(highs_info.max_primal_infeasibility),
                Arg::F(highs_info.sum_primal_infeasibilities),
            ],
        );
    }
    if highs_info.num_dual_infeasibilities >= 0 {
        highs_log_dev(
            log_options,
            i,
            &hf("Du %{H}(Max %.4g, Sum %.4g); "),
            &[
                Arg::I(highs_info.num_dual_infeasibilities as i64),
                Arg::F(highs_info.max_dual_infeasibility),
                Arg::F(highs_info.sum_dual_infeasibilities),
            ],
        );
    }
    highs_log_dev(log_options, i, "Status: %s\n", &[Arg::S(util_model_status_to_string(model_status).as_bytes())]);
}

/// A size or consistency check at debug level cheap and above.
fn debug_check(options: &HighsOptions, ok: bool, what: &str) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return HighsDebugStatus::NotChecked;
    }
    if ok {
        return HighsDebugStatus::Ok;
    }
    highs_log_user(&options.log_options, HighsLogType::Error, what, &[]);
    HighsDebugStatus::LogicalError
}

/// `debugHighsBasisConsistent(options, lp, basis)`.
pub fn debug_highs_basis_consistent(options: &HighsOptions, lp: &HighsLp, basis: &HighsBasis) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return HighsDebugStatus::NotChecked;
    }
    if !basis.valid {
        return HighsDebugStatus::Ok;
    }
    debug_check(options, is_basis_consistent(lp, basis), "HiGHS basis inconsistency\n")
}

/// `debugBasisRightSize(options, lp, basis)`.
pub fn debug_basis_right_size(options: &HighsOptions, lp: &HighsLp, basis: &HighsBasis) -> HighsDebugStatus {
    debug_check(options, is_basis_right_size(lp, basis), "HiGHS basis size error\n")
}

/// `debugPrimalSolutionRightSize(options, lp, solution)`.
pub fn debug_primal_solution_right_size(options: &HighsOptions, lp: &HighsLp, solution: &HighsSolution) -> HighsDebugStatus {
    debug_check(options, is_primal_solution_right_size(lp, solution), "HiGHS primal solution size error\n")
}

/// `debugDualSolutionRightSize(options, lp, solution)`.
pub fn debug_dual_solution_right_size(options: &HighsOptions, lp: &HighsLp, solution: &HighsSolution) -> HighsDebugStatus {
    debug_check(options, is_dual_solution_right_size(lp, solution), "HiGHS dual solution size error\n")
}

/// `debugAnalysePrimalDualErrors(options, primal_dual_errors)`: reports the
/// basis and residual errors; the status of the last report is returned.
pub fn debug_analyse_primal_dual_errors(options: &HighsOptions, e: &mut HighsPrimalDualErrors) -> HighsDebugStatus {
    let mut return_status = HighsDebugStatus::Ok;
    let force_report = options.highs_debug_level >= K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt;
    let lo = &options.log_options;
    let count_report = |num: HighsInt, max_v: f64, sum_v: f64, what: &str, status: &mut HighsDebugStatus| {
        let (adjective, mut level): (&[u8], HighsLogType) = if num > 0 {
            *status = HighsDebugStatus::LogicalError;
            (b"Error", HighsLogType::Error)
        } else {
            *status = HighsDebugStatus::Ok;
            (b"", HighsLogType::Verbose)
        };
        if force_report {
            level = HighsLogType::Info;
        }
        highs_log_dev(
            lo,
            level,
            &hf(&format!("PrDuErrors : %-9s {what} num = %7{{H}}; max = %9.4g; sum = %9.4g\n")),
            &[Arg::S(adjective), Arg::I(num as i64), Arg::F(max_v), Arg::F(sum_v)],
        );
    };
    if e.num_nonzero_basic_duals >= 0 {
        count_report(e.num_nonzero_basic_duals, e.max_nonzero_basic_dual, e.sum_nonzero_basic_duals, "Nonzero basic duals:      ", &mut return_status);
    }
    if e.num_off_bound_nonbasic >= 0 {
        count_report(e.num_off_bound_nonbasic, e.max_off_bound_nonbasic, e.sum_off_bound_nonbasic, "Off-bound nonbasic values:", &mut return_status);
    }
    let residual_report = |num: HighsInt, max_v: f64, what: &str, status: &mut HighsDebugStatus| {
        let (adjective, mut level): (&[u8], HighsLogType) = if max_v > excessive_residual_error() {
            *status = HighsDebugStatus::Error;
            (b"Excessive", HighsLogType::Error)
        } else if max_v > LARGE_RESIDUAL_ERROR {
            *status = HighsDebugStatus::Warning;
            (b"Large", HighsLogType::Detailed)
        } else {
            *status = HighsDebugStatus::Ok;
            (b"", HighsLogType::Verbose)
        };
        if force_report {
            level = HighsLogType::Info;
        }
        highs_log_dev(
            lo,
            level,
            &hf(&format!("PrDuErrors : %-9s {what} num = %7{{H}}; max = %9.4g\n")),
            &[Arg::S(adjective), Arg::I(num as i64), Arg::F(max_v)],
        );
    };
    if e.glpsol_num_primal_residual_errors >= 0 {
        residual_report(
            e.glpsol_num_primal_residual_errors,
            e.glpsol_max_primal_residual.absolute_value,
            "Primal residual:          ",
            &mut return_status,
        );
    }
    if e.glpsol_num_dual_residual_errors >= 0 {
        residual_report(
            e.glpsol_num_dual_residual_errors,
            e.glpsol_max_dual_residual.absolute_value,
            "Dual residual:            ",
            &mut return_status,
        );
    }
    return_status
}

/// `debugCompareHighsInfo(options, highs_info0, highs_info1)`.
pub fn debug_compare_highs_info(options: &HighsOptions, i0: &HighsInfo, i1: &HighsInfo) -> HighsDebugStatus {
    let mut s = HighsDebugStatus::Ok;
    s = debug_worse_status(debug_compare_highs_info_objective(options, i0, i1), s);
    s = debug_worse_status(debug_compare_highs_info_status(options, i0, i1), s);
    debug_worse_status(debug_compare_highs_info_infeasibility(options, i0, i1), s)
}

/// `debugCompareHighsInfoObjective(options, highs_info0, highs_info1)`.
pub fn debug_compare_highs_info_objective(options: &HighsOptions, i0: &HighsInfo, i1: &HighsInfo) -> HighsDebugStatus {
    debug_compare_highs_info_double(b"objective_function_value", options, i0.objective_function_value, i1.objective_function_value)
}

/// `debugCompareHighsInfoStatus(options, highs_info0, highs_info1)`.
pub fn debug_compare_highs_info_status(options: &HighsOptions, i0: &HighsInfo, i1: &HighsInfo) -> HighsDebugStatus {
    let mut s = HighsDebugStatus::Ok;
    s = debug_worse_status(
        debug_compare_highs_info_integer(b"primal_status", options, i0.primal_solution_status, i1.primal_solution_status),
        s,
    );
    debug_worse_status(debug_compare_highs_info_integer(b"dual_status", options, i0.dual_solution_status, i1.dual_solution_status), s)
}

/// `debugCompareHighsInfoInfeasibility(options, highs_info0, highs_info1)`.
pub fn debug_compare_highs_info_infeasibility(options: &HighsOptions, i0: &HighsInfo, i1: &HighsInfo) -> HighsDebugStatus {
    let mut s = HighsDebugStatus::Ok;
    s = debug_worse_status(
        debug_compare_highs_info_integer(b"num_primal_infeasibility", options, i0.num_primal_infeasibilities, i1.num_primal_infeasibilities),
        s,
    );
    s = debug_worse_status(
        debug_compare_highs_info_double(b"sum_primal_infeasibility", options, i0.sum_primal_infeasibilities, i1.sum_primal_infeasibilities),
        s,
    );
    s = debug_worse_status(
        debug_compare_highs_info_double(b"max_primal_infeasibility", options, i0.max_primal_infeasibility, i1.max_primal_infeasibility),
        s,
    );
    s = debug_worse_status(
        debug_compare_highs_info_integer(b"num_dual_infeasibility", options, i0.num_dual_infeasibilities, i1.num_dual_infeasibilities),
        s,
    );
    s = debug_worse_status(
        debug_compare_highs_info_double(b"sum_dual_infeasibility", options, i0.sum_dual_infeasibilities, i1.sum_dual_infeasibilities),
        s,
    );
    debug_worse_status(
        debug_compare_highs_info_double(b"max_dual_infeasibility", options, i0.max_dual_infeasibility, i1.max_dual_infeasibility),
        s,
    )
}

/// `debugCompareHighsInfoDouble(name, options, v0, v1)`.
pub fn debug_compare_highs_info_double(name: &[u8], options: &HighsOptions, v0: f64, v1: f64) -> HighsDebugStatus {
    if v0 == v1 {
        return HighsDebugStatus::Ok;
    }
    let delta = highs_relative_difference(v0, v1);
    let (adjective, level, status): (&[u8], HighsLogType, HighsDebugStatus) = if delta > excessive_relative_solution_param_error() {
        (b"Excessive", HighsLogType::Error, HighsDebugStatus::Error)
    } else if delta > LARGE_RELATIVE_SOLUTION_PARAM_ERROR {
        (b"Large", HighsLogType::Detailed, HighsDebugStatus::Warning)
    } else {
        (b"OK", HighsLogType::Verbose, HighsDebugStatus::Ok)
    };
    highs_log_dev(
        &options.log_options,
        level,
        "SolutionPar:  %-9s relative difference of %9.4g for %s\n",
        &[Arg::S(adjective), Arg::F(delta), Arg::S(name)],
    );
    status
}

/// `debugCompareHighsInfoInteger(name, options, v0, v1)`.
pub fn debug_compare_highs_info_integer(name: &[u8], options: &HighsOptions, v0: HighsInt, v1: HighsInt) -> HighsDebugStatus {
    if v0 == v1 {
        return HighsDebugStatus::Ok;
    }
    highs_log_dev(
        &options.log_options,
        HighsLogType::Error,
        &hf("SolutionPar:  difference of %{H} for %s\n"),
        &[Arg::I(v1.wrapping_sub(v0) as i64), Arg::S(name)],
    );
    HighsDebugStatus::LogicalError
}
