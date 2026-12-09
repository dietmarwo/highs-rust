//! Port of `highs/simplex/HSimplexReport.cpp`.

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::simplex::simplex_struct::HighsSimplexInfo;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};

/// `reportSimplexPhaseIterations(log_options, iteration_count, info,
/// initialise)`.
pub fn report_simplex_phase_iterations(log_options: &HighsLogOptions, iteration_count: HighsInt, info: &mut HighsSimplexInfo, initialise: bool) {
    if info.run_quiet {
        return;
    }
    if initialise {
        info.iteration_count0 = iteration_count;
        info.dual_phase1_iteration_count0 = info.dual_phase1_iteration_count;
        info.dual_phase2_iteration_count0 = info.dual_phase2_iteration_count;
        info.primal_phase1_iteration_count0 = info.primal_phase1_iteration_count;
        info.primal_phase2_iteration_count0 = info.primal_phase2_iteration_count;
        info.primal_bound_swap0 = info.primal_bound_swap;
        return;
    }
    let delta_iteration_count = iteration_count - info.iteration_count0;
    let d_du1 = info.dual_phase1_iteration_count - info.dual_phase1_iteration_count0;
    let d_du2 = info.dual_phase2_iteration_count - info.dual_phase2_iteration_count0;
    let d_pr1 = info.primal_phase1_iteration_count - info.primal_phase1_iteration_count0;
    let d_pr2 = info.primal_phase2_iteration_count - info.primal_phase2_iteration_count0;
    let d_swap = info.primal_bound_swap - info.primal_bound_swap0;
    let check_delta_iteration_count = d_du1 + d_du2 + d_pr1 + d_pr2;
    let hi = |v: HighsInt| Arg::I(v as i64);
    if check_delta_iteration_count != delta_iteration_count {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            &format!("Iteration total error %{f} + %{f} + %{f} + %{f} = %{f} != %{f}\n", f = HIGHSINT_FORMAT),
            &[hi(d_du1), hi(d_du2), hi(d_pr1), hi(d_pr2), hi(check_delta_iteration_count), hi(delta_iteration_count)],
        );
    }
    // std::stringstream << HighsInt prints the decimal integer.
    let mut iteration_report = String::new();
    if d_du1 != 0 {
        iteration_report.push_str(&format!("DuPh1 {}; ", d_du1));
    }
    if d_du2 != 0 {
        iteration_report.push_str(&format!("DuPh2 {}; ", d_du2));
    }
    if d_pr1 != 0 {
        iteration_report.push_str(&format!("PrPh1 {}; ", d_pr1));
    }
    if d_pr2 != 0 {
        iteration_report.push_str(&format!("PrPh2 {}; ", d_pr2));
    }
    if d_swap != 0 {
        iteration_report.push_str(&format!("PrSwap {}; ", d_swap));
    }
    highs_log_dev(
        log_options,
        HighsLogType::Info,
        &format!("Simplex iterations: %sTotal %{f}\n", f = HIGHSINT_FORMAT),
        &[Arg::S(iteration_report.as_bytes()), hi(delta_iteration_count)],
    );
}
