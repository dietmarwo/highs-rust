//! Port of `highs/lp_data/HighsInfoDebug.{h,cpp}`: consistency checks of
//! the information against the model status, solution and basis.

use crate::cxx::printf::{printf, Arg};
use crate::io::highs_io::highs_log_dev;
use crate::lp_data::hconst::*;
use crate::lp_data::highs_info::{HighsInfo, INFO_RECORDS};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_records::RecordValue;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};

/// `debugInfo(options, lp, basis, solution, info, model_status)`: the
/// solution statuses must agree with the infeasibility counts.
pub fn debug_info(
    options: &HighsOptions,
    _lp: &HighsLp,
    basis: &HighsBasis,
    solution: &HighsSolution,
    info: &HighsInfo,
    model_status: HighsModelStatus,
) -> HighsDebugStatus {
    if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
        return HighsDebugStatus::NotChecked;
    }
    let _ = basis;
    let have_primal_solution = solution.value_valid;
    let have_dual_solution = solution.dual_valid;
    let lo = &options.log_options;
    let f = HIGHSINT_FORMAT;
    let err = |fmt: String, v: HighsInt| {
        highs_log_dev(lo, HighsLogType::Error, &fmt, &[Arg::I(v as i64)]);
        HighsDebugStatus::LogicalError
    };
    use HighsModelStatus as S;
    match model_status {
        S::Notset
        | S::LoadError
        | S::ModelError
        | S::PresolveError
        | S::SolveError
        | S::PostsolveError
        | S::ModelEmpty
        | S::MemoryLimit => {
            let call_status = debug_no_info(info);
            if call_status != HighsDebugStatus::Ok {
                return call_status;
            }
            HighsDebugStatus::Ok
        }
        _ => {
            if have_primal_solution {
                if info.num_primal_infeasibilities < 0 {
                    return err(
                        format!("Have primal solution but num_primal_infeasibilities = %{f}\n"),
                        info.num_primal_infeasibilities,
                    );
                } else if info.num_primal_infeasibilities == 0 {
                    if info.primal_solution_status != K_SOLUTION_STATUS_FEASIBLE as HighsInt {
                        return err(
                            format!("Have primal solution and no infeasibilities but primal status = %{f}\n"),
                            info.primal_solution_status,
                        );
                    }
                } else if info.primal_solution_status != K_SOLUTION_STATUS_INFEASIBLE as HighsInt {
                    return err(
                        format!("Have primal solution and infeasibilities but primal status = %{f}\n"),
                        info.primal_solution_status,
                    );
                }
            } else if info.primal_solution_status != K_SOLUTION_STATUS_NONE as HighsInt {
                return err(format!("Have no primal solution but primal status = %{f}\n"), info.primal_solution_status);
            }
            if have_dual_solution {
                if info.num_dual_infeasibilities < 0 {
                    return err(
                        format!("Have dual solution but num_dual_infeasibilities = %{f}\n"),
                        info.num_dual_infeasibilities,
                    );
                } else if info.num_dual_infeasibilities == 0 {
                    if info.dual_solution_status != K_SOLUTION_STATUS_FEASIBLE as HighsInt {
                        return err(
                            format!("Have dual solution and no infeasibilities but dual status = %{f}\n"),
                            info.dual_solution_status,
                        );
                    }
                } else if info.dual_solution_status != K_SOLUTION_STATUS_INFEASIBLE as HighsInt {
                    return err(
                        format!("Have dual solution and infeasibilities but dual status = %{f}\n"),
                        info.dual_solution_status,
                    );
                }
            } else if info.dual_solution_status != K_SOLUTION_STATUS_NONE as HighsInt {
                return err(format!("Have no dual solution but dual status = %{f}\n"), info.dual_solution_status);
            }
            HighsDebugStatus::Ok
        }
    }
}

/// `debugNoInfo(info)`: the information must be that of an invalidated
/// `HighsInfo`. The original's report compares each value with itself, so
/// it prints only for NaN doubles ("nan != nan").
pub fn debug_no_info(info: &HighsInfo) -> HighsDebugStatus {
    let mut no_info = HighsInfo::new();
    no_info.invalidate();
    let mut error_found = false;
    let f = HIGHSINT_FORMAT;
    for index in 0..INFO_RECORDS.len() {
        match (info.record_value(index), no_info.record_value(index)) {
            (RecordValue::Int64(v), RecordValue::Int64(n)) => {
                error_found = v != n || error_found;
            }
            (RecordValue::Int(v), RecordValue::Int(n)) => {
                error_found = v != n || error_found;
            }
            (RecordValue::Double(v), RecordValue::Double(n)) => {
                if v != v {
                    printf(
                        &format!("debugNoInfo: Index %{f} has %g != %g \n"),
                        &[Arg::I(index as i64), Arg::F(v), Arg::F(v)],
                    );
                }
                error_found = v != n || error_found;
            }
            _ => unreachable!(),
        }
    }
    error_found = (info.valid != no_info.valid) || error_found;
    if error_found {
        return HighsDebugStatus::LogicalError;
    }
    HighsDebugStatus::Ok
}
