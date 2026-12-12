//! Port of `highs/lp_data/HighsSolve.cpp` (and `HighsSolve.h`):
//! `solveLp` with the automatic solver selection, both
//! `solveUnconstrainedLp`, `assessExcessiveObjectiveBoundScaling`,
//! `useHipo`, `solveQp`, `checkOptimality` and `solveMip`.
//!
//! # Solvers of later phases
//!
//! Where these functions call a solver that a later phase ports, the port
//! calls `cxx::ub::not_ported` at the point of the call: inside a gate's
//! capture a note that rejects the operation, outside a panic. The stubbed
//! call returns `HighsStatus::Error`, and the code around it is the
//! original's, so that the later phase only fills in the call:
//!
//! - `solveLpHipo` (Phase 14), `solveLpIpx` (Phase 10), `solveLpCupdlp` and
//!   `solveLpHiPdlp` (Phase 13) in `solveLp`;
//! - `solveQpHipo` (Phase 14) and `solveQpAsm` (Phase 12) in `solveQp`;
//! - the root and tree of `HighsMipSolver` (Phase 11) in `solveMip`.
//!
//! # Differences in form (not in behaviour)
//!
//! - `solveCatchCall` runs the solve. The original converts a C++
//!   exception (or a task interrupt) into an error with the model status
//!   set; the port's solvers throw none (an allocation failure aborts), so
//!   that conversion is not reachable here.
//! - `solveLpWithSelection` restores the options (`RestoreOptions`) on its
//!   one return path; the original's destructor also covers exceptions.
//! - Messages are `&str`: `solveLp` passes its message to `highsLogUser` as
//!   a format string. A message with a conversion other than `%%` makes the
//!   original read arguments that were never passed: noted (`cxx::ub`).
//! - `profiling_` is dereferenced without a check where the original does
//!   (the PDLP clock in `solveLp`): a null pointer is noted.
//! - `HighsUndoStack` (`solveMip`) is first used after the MIP solver is
//!   constructed, so it does not appear.
//! - `%d` with a `HighsInt` argument (the user scale options in
//!   `assessExcessiveObjectiveBoundScaling`) prints the low 32 bits in a
//!   64-bit build (H28): the port passes `as i32`.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx;
use crate::cxx::cast::f64_to_highs_int;
use crate::cxx::libm;
use crate::cxx::printf::Arg;
use crate::cxx::ub;
use crate::highs_external_api::HighsExternalApi;
use crate::io::highs_io::{highs_format_to_string, highs_log_dev, highs_log_user};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::{assess_lp, without_semi_variables};
use crate::lp_data::highs_mip_solver_object::HighsMipSolverObject;
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_options::{
    use_ipm, use_pdlp, HighsOptions, K_HIPO_STRING, K_IPM_STRING, K_IPX_STRING, K_MIP_IPM_SOLVER_STRING, K_MIP_LP_SOLVER_STRING,
    K_PDLP_STRING, K_SIMPLEX_STRING, K_SOLVER_STRING,
};
use crate::lp_data::highs_qp_solver_object::HighsQpSolverObject;
use crate::lp_data::highs_solution::{get_effective_costs, get_qp_kkt_failures, is_solution_right_size, reset_model_status_and_highs_info, reset_model_status_and_highs_info_object};
use crate::lp_data::highs_solution_debug::debug_highs_lp_solution;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::lp_data::hstruct::{HighsBasis, HighsSolution, HighsUserScaleData};
use crate::model::highs_model::HighsModel;
use crate::simplex::happ::solve_lp_simplex;
use crate::simplex::hsimplex::set_solution_status;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select::{select_solver, use_solver_selection, HighsSolverSelect};
use crate::util::highs_utils::{hf, highs_is_infinity};

/// Whether `format`, used as a `printf` format without arguments, has a
/// conversion that reads one (anything but `%%`).
fn format_reads_arguments(format: &str) -> bool {
    let b = format.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            if i + 1 < b.len() && b[i + 1] == b'%' {
                i += 2;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `solveLpWithSelection(solver_object, message)` (`static`): automatic
/// solver selection, solving by recursion so that the IPM fallback and
/// clean-up logic in `solveLp` is shared with explicit solver choices.
fn solve_lp_with_selection(solver_object: &mut HighsLpSolverObject, message: &str) -> HighsStatus {
    let options_rc = solver_object.options_.clone();
    // Highs::run skips presolve if there is a basis, on the basis that
    // solver = "choose" will use it, so simplex must be used. If a basis is
    // required, IPM only yields one via crossover. An LP without
    // constraints is solved directly. In these cases there's nothing to
    // select
    let (use_simplex, strategy) = {
        let options = options_rc.borrow();
        let lp = &*solver_object.lp_;
        let use_simplex = solver_object.basis_.useful
            || (options.solver_select_require_basis && options.run_crossover == K_HIGHS_OFF_STRING)
            || lp.num_row_ == 0
            || lp.num_nz() == 0;
        (use_simplex, options.solver_select_strategy)
    };
    let mut selected_solver =
        if use_simplex { HighsSolverSelect::DualSimplex } else { select_solver(solver_object.lp_, strategy) };
    if selected_solver == HighsSolverSelect::Hipo && !HighsExternalApi::is_available_hipo() {
        selected_solver = HighsSolverSelect::Ipx;
    }
    let selected_ipm = selected_solver != HighsSolverSelect::DualSimplex;

    // Restore the user's options however this returns (RestoreOptions)
    let restore_hipo_stop_if_no_memory = options_rc.borrow().hipo_stop_if_no_memory;
    // With IPX to fall back on, HiPO shouldn't try what won't fit in memory
    options_rc.borrow_mut().hipo_stop_if_no_memory = true;
    let solve_with = |solver_object: &mut HighsLpSolverObject, solver: &str| -> HighsStatus {
        options_rc.borrow_mut().solver = solver.to_string();
        solve_lp(solver_object, message)
    };
    let selected_solver_string = match selected_solver {
        HighsSolverSelect::Ipx => K_IPX_STRING,
        HighsSolverSelect::Hipo => K_HIPO_STRING,
        HighsSolverSelect::DualSimplex => K_SIMPLEX_STRING,
    };
    if !use_simplex {
        let options = options_rc.borrow();
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            "Solver selection (strategy %d) chose \"%s\"\n",
            &[Arg::I(options.solver_select_strategy as i32 as i64), Arg::S(selected_solver_string.as_bytes())],
        );
    }
    let simplex_iteration_count = solver_object.highs_info_.simplex_iteration_count;
    let mut status = solve_with(solver_object, selected_solver_string);

    // IPX needs far less memory than HiPO, whose factorisation can fill in
    if selected_solver == HighsSolverSelect::Hipo && solver_object.model_status_ == HighsModelStatus::MemoryLimit {
        highs_log_user(&options_rc.borrow().log_options, HighsLogType::Warning, "Selected HiPO ran out of memory, so use IPX\n", &[]);
        status = solve_with(solver_object, K_IPX_STRING);
    }

    // The user didn't ask for IPM, so its failure must not end the solve.
    // It can also end without a basis, as when crossover isn't run. If one
    // is required, simplex must find it and confirm any claim of
    // infeasibility. Presolve assumed that crossover would yield a basis
    // if it's on, so duals from IPM alone can't be trusted either. Without
    // crossover, IPM may not tell unbounded from infeasible, which is only
    // an answer if allow_unbounded_or_infeasible is set. An imprecise IPM
    // result, which solveLp only cleans up when crossover is allowed, is no
    // answer
    let model_status = solver_object.model_status_;
    let (undecided, claim_needs_basis, optimal_needs_basis, used_ipm_budget) = {
        let options = options_rc.borrow();
        let undecided = (model_status == HighsModelStatus::UnboundedOrInfeasible && !options.allow_unbounded_or_infeasible)
            || model_status == HighsModelStatus::Unknown;
        let claim_needs_basis = options.solver_select_require_basis
            && (model_status == HighsModelStatus::Optimal
                || model_status == HighsModelStatus::Infeasible
                || model_status == HighsModelStatus::Unbounded
                || model_status == HighsModelStatus::UnboundedOrInfeasible);
        let optimal_needs_basis = options.run_crossover == K_HIGHS_ON_STRING && model_status == HighsModelStatus::Optimal;
        // With solver_select_require_basis, as in the MIP solver, IPM's
        // iteration limit is a budget, after which simplex continues within
        // the LP's own limit
        let used_ipm_budget = options.solver_select_require_basis && model_status == HighsModelStatus::IterationLimit;
        (undecided, claim_needs_basis, optimal_needs_basis, used_ipm_budget)
    };
    let solved_without_basis = undecided || (!solver_object.basis_.valid && (claim_needs_basis || optimal_needs_basis));
    // If solveLp has already cleaned up with simplex, its result stands,
    // rather than run simplex a second time
    let simplex_ran = solver_object.highs_info_.simplex_iteration_count > simplex_iteration_count;
    if selected_ipm && !simplex_ran && (status == HighsStatus::Error || solved_without_basis || used_ipm_budget) {
        highs_log_user(
            &options_rc.borrow().log_options,
            HighsLogType::Warning,
            "Selected IPM ended with model status \"%s\" and %s basis, so use simplex\n",
            &[
                Arg::S(util_model_status_to_string(model_status).as_bytes()),
                Arg::S(if solver_object.basis_.valid { b"a" } else { b"no" }),
            ],
        );
        status = solve_with(solver_object, K_SIMPLEX_STRING);
    }
    // ~RestoreOptions
    {
        let mut options = options_rc.borrow_mut();
        options.solver = K_HIGHS_CHOOSE_STRING.to_string();
        options.hipo_stop_if_no_memory = restore_hipo_stop_if_no_memory;
    }
    status
}

/// `solveLp(solver_object, message)`: runs the simplex, IPX, HiPO or PDLP
/// solver on the LP.
pub fn solve_lp(solver_object: &mut HighsLpSolverObject, message: &str) -> HighsStatus {
    let mut return_status = HighsStatus::Ok;
    let mut call_status: HighsStatus;
    let options_rc = solver_object.options_.clone();
    let profiling = solver_object.profiling_.clone();

    // The analytic centre calculation always uses IPX
    {
        let options = options_rc.borrow();
        if options.solver == K_HIGHS_CHOOSE_STRING && use_solver_selection(options.solver_select_strategy) && !options.run_centring {
            drop(options);
            return solve_lp_with_selection(solver_object, message);
        }
    }

    // Reset unscaled model status and solution params - except for
    // iteration counts
    reset_model_status_and_highs_info_object(solver_object);
    {
        if format_reads_arguments(message) {
            ub::note("solveLp: the message is a format string with a conversion");
        }
        let options = options_rc.borrow();
        if options.log_options.output_flag() {
            let format = format!("{message}\n");
            highs_log_user(&options.log_options, HighsLogType::Info, &format, &[]);
        }
    }
    if options_rc.borrow().highs_debug_level > K_HIGHS_DEBUG_LEVEL_MIN as HighsInt {
        // Shouldn't have to check validity of the LP since this is done when
        // it is loaded or modified
        let options = options_rc.borrow();
        call_status = assess_lp(solver_object.lp_, &options);
        // If any errors have been found or normalisation carried out,
        // call_status will be ERROR or WARNING, so only valid return is OK.
        // (asserted)
        return_status = interpret_call_status(&options.log_options, call_status, return_status, "assessLp");
        if return_status == HighsStatus::Error {
            return return_status;
        }
    }
    let (use_only_ipm, use_hipo_solver, solver) = {
        let options = options_rc.borrow();
        let use_only_ipm = use_ipm(&options.solver) || options.run_centring;
        let use_hipo_solver = use_hipo(&options, K_SOLVER_STRING, solver_object.lp_, false);
        (use_only_ipm, use_hipo_solver, options.solver.clone())
    };

    let use_ipx = use_only_ipm && !use_hipo_solver;
    // Now actually solve LPs!
    //
    // lambda for solving LP by simplex
    let simplex_solve = |solver_object: &mut HighsLpSolverObject, return_status: &mut HighsStatus| -> HighsStatus {
        *return_status = HighsStatus::Ok;
        // solveCatchCall(options.log_options, "Simplex", ...)
        let call_status = solve_lp_simplex(solver_object);
        let options = options_rc.borrow();
        *return_status = interpret_call_status(&options.log_options, call_status, *return_status, "solveLpSimplex");
        if *return_status == HighsStatus::Error {
            return *return_status;
        }
        if !is_solution_right_size(solver_object.lp_, solver_object.solution_) {
            highs_log_user(&options.log_options, HighsLogType::Error, "Inconsistent solution returned from solver\n", &[]);
            *return_status = HighsStatus::Error;
        }
        *return_status
    };
    if solver_object.lp_.num_row_ == 0 || solver_object.lp_.num_nz() == 0 {
        // LP is unconstrained due to having no rows or a zero constraint
        // matrix, so solve directly
        call_status = solve_unconstrained_lp_object(solver_object);
        return_status =
            interpret_call_status(&options_rc.borrow().log_options, call_status, return_status, "solveUnconstrainedLp");
        if return_status == HighsStatus::Error {
            return return_status;
        }
    } else if use_only_ipm || use_pdlp(&solver) {
        // Use IPM or PDLP
        if use_only_ipm {
            // Use IPM to solve the LP
            if use_hipo_solver {
                // Use HiPO to solve the LP:
                // solveCatchCall(options.log_options, "HiPO(LP)", ...,
                // solveLpHipo(solver_object))
                call_status = {
                    ub::not_ported("solveLpHipo (Phase 14)");
                    HighsStatus::Error
                };
                return_status = interpret_call_status(&options_rc.borrow().log_options, call_status, return_status, "solveLpHipo");
            } else if use_ipx {
                // Use IPX to solve the LP:
                // solveCatchCall(options.log_options, "IPX", ...,
                // solveLpIpx(solver_object))
                call_status = crate::ipm::ipx_wrapper::solve_lp_ipx(solver_object);
                return_status = interpret_call_status(&options_rc.borrow().log_options, call_status, return_status, "solveLpIpx");
            }
        } else {
            // Use cuPDLP-C or HiPDLP to solve the LP
            match &profiling {
                Some(p) => p.borrow_mut().start(K_SUB_SOLVER_PDLP as HighsInt, false),
                None => ub::note("solveLp dereferences a null profiling pointer (PDLP)"),
            }
            if solver == K_PDLP_STRING {
                // solveCatchCall(options.log_options, "cuPDLP-C", ...,
                // solveLpCupdlp(solver_object))
                call_status = {
                    ub::not_ported("solveLpCupdlp (Phase 13)");
                    HighsStatus::Error
                };
            } else {
                // solveCatchCall(options.log_options, "HiPDLP", ...,
                // solveLpHiPdlp(solver_object))
                call_status = {
                    ub::not_ported("solveLpHiPdlp (Phase 13)");
                    HighsStatus::Error
                };
            }
            match &profiling {
                Some(p) => p.borrow_mut().stop(K_SUB_SOLVER_PDLP as HighsInt),
                None => ub::note("solveLp dereferences a null profiling pointer (PDLP)"),
            }
            return_status = interpret_call_status(&options_rc.borrow().log_options, call_status, return_status, "solveLp-Pdlp");
        }
        // Check for error return
        if return_status == HighsStatus::Error {
            return return_status;
        }

        // Non-error return requires a primal solution (asserted)

        let (use_ipm_now, run_centring, allow_unbounded_or_infeasible, run_crossover) = {
            let options = options_rc.borrow();
            (
                use_ipm(&options.solver) || options.run_centring,
                options.run_centring,
                options.allow_unbounded_or_infeasible,
                options.run_crossover.clone(),
            )
        };
        if use_ipm_now {
            // Setting the IPM-specific values of (highs_)info_ has been done
            // in solveLpHipo/Ipx
            let unwelcome_ipx_status = solver_object.model_status_ == HighsModelStatus::Unknown
                || (solver_object.model_status_ == HighsModelStatus::UnboundedOrInfeasible && !allow_unbounded_or_infeasible);
            if unwelcome_ipx_status {
                // When performing an analytic centre calculation, the
                // setting of options.run_crossover is ignored, so simplex
                // clean-up is not possible - or desirable, anyway!
                highs_log_user(
                    &options_rc.borrow().log_options,
                    HighsLogType::Warning,
                    "Unwelcome IPX status of %s: basis is %svalid; solution is %svalid; run_crossover is \"%s\"\n",
                    &[
                        Arg::S(util_model_status_to_string(solver_object.model_status_).as_bytes()),
                        Arg::S(if solver_object.basis_.valid { b"" } else { b"not " }),
                        Arg::S(if solver_object.solution_.value_valid { b"" } else { b"not " }),
                        Arg::S(if run_centring { K_HIGHS_OFF_STRING.as_bytes() } else { run_crossover.as_bytes() }),
                    ],
                );
                let allow_simplex_cleanup = run_crossover != K_HIGHS_OFF_STRING && !run_centring;
                if allow_simplex_cleanup {
                    // IPX has returned a model status that HiGHS would rather
                    // avoid, so perform simplex clean-up if crossover was
                    // allowed.
                    highs_log_user(
                        &options_rc.borrow().log_options,
                        HighsLogType::Warning,
                        "IPM solution is imprecise, so clean up with simplex\n",
                        &[],
                    );
                    return_status = simplex_solve(solver_object, &mut return_status);
                    if return_status == HighsStatus::Error {
                        return return_status;
                    }
                }
            }
        }
    } else {
        // Use Simplex
        return_status = simplex_solve(solver_object, &mut return_status);
        if return_status == HighsStatus::Error {
            return return_status;
        }
    }
    // Analyse the HiGHS (basic) solution
    if debug_highs_lp_solution(message.as_bytes(), solver_object) == HighsDebugStatus::LogicalError {
        return_status = HighsStatus::Error;
    }
    return_status
}

/// `solveUnconstrainedLp(solver_object)`: solves an unconstrained LP
/// without scaling, setting `HighsBasis`, `HighsSolution` and `HighsInfo`.
pub fn solve_unconstrained_lp_object(solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    let options = solver_object.options_.borrow();
    solve_unconstrained_lp(
        &options,
        solver_object.lp_,
        &mut solver_object.model_status_,
        solver_object.highs_info_,
        solver_object.solution_,
        solver_object.basis_,
    )
}

/// `solveUnconstrainedLp(options, lp, model_status, highs_info, solution,
/// basis)`.
pub fn solve_unconstrained_lp(
    options: &HighsOptions,
    lp: &HighsLp,
    model_status: &mut HighsModelStatus,
    highs_info: &mut HighsInfo,
    solution: &mut HighsSolution,
    basis: &mut HighsBasis,
) -> HighsStatus {
    // Aliase to model status and solution parameters
    reset_model_status_and_highs_info(model_status, highs_info);

    // Check that the LP really is unconstrained! (asserted)
    if lp.num_row_ > 0 {
        // LP has rows, but should only be here if the constraint matrix
        // is zero
        if lp.num_nz() > 0 {
            return HighsStatus::Error;
        }
    }

    highs_log_user(
        &options.log_options,
        HighsLogType::Info,
        &hf("Solving an unconstrained LP with %{H} columns\n"),
        &[Arg::I(lp.num_col_ as i64)],
    );
    let num_col = lp.num_col_ as usize;
    solution.col_value.clear();
    solution.col_value.resize(num_col, 0.0);
    solution.col_dual.clear();
    solution.col_dual.resize(num_col, 0.0);
    basis.col_status.clear();
    basis.col_status.resize(num_col, HighsBasisStatus::Nonbasic);
    // No rows for primal solution, dual solution or basis
    solution.row_value.clear();
    solution.row_dual.clear();
    basis.row_status.clear();

    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let dual_feasibility_tolerance = options.dual_feasibility_tolerance;

    // Initialise the objective value calculation. Done using
    // HighsSolution so offset is vanilla
    let mut objective = lp.offset_;

    highs_info.num_primal_infeasibilities = 0;
    highs_info.max_primal_infeasibility = 0.0;
    highs_info.sum_primal_infeasibilities = 0.0;
    highs_info.num_dual_infeasibilities = 0;
    highs_info.max_dual_infeasibility = 0.0;
    highs_info.sum_dual_infeasibilities = 0.0;

    if lp.num_row_ > 0 {
        // Assign primal, dual and basis status for rows, checking for
        // infeasibility
        for i_row in 0..lp.num_row_ as usize {
            let mut primal_infeasibility = 0.0;
            let lower = lp.row_lower_[i_row];
            let upper = lp.row_upper_[i_row];
            if lower > primal_feasibility_tolerance {
                // Lower bound too large for zero activity
                primal_infeasibility = lower;
            } else if upper < -primal_feasibility_tolerance {
                // Upper bound too small for zero activity
                primal_infeasibility = -upper;
            }
            solution.row_value.push(0.0);
            solution.row_dual.push(0.0);
            basis.row_status.push(HighsBasisStatus::Basic);
            if primal_infeasibility > primal_feasibility_tolerance {
                highs_info.num_primal_infeasibilities += 1;
            }
            highs_info.sum_primal_infeasibilities += primal_infeasibility;
            highs_info.max_primal_infeasibility = cxx::max(primal_infeasibility, highs_info.max_primal_infeasibility);
        }
    }

    let sense = (lp.sense_ as HighsInt) as f64;
    for i_col in 0..num_col {
        let cost = lp.col_cost_[i_col];
        let dual = sense * cost;
        let lower = lp.col_lower_[i_col];
        let upper = lp.col_upper_[i_col];
        let value;
        let mut primal_infeasibility = 0.0;
        let dual_infeasibility;
        let status;
        if lower > upper {
            // Inconsistent bounds, so set the variable to lower bound,
            // unless it's infinite. Otherwise set the variable to upper
            // bound, unless it's infinite. Otherwise set the variable to
            // zero.
            if highs_is_infinity(lower) {
                // Lower bound of +inf
                if highs_is_infinity(-upper) {
                    // Upper bound of -inf
                    value = 0.0;
                    status = HighsBasisStatus::Zero;
                    primal_infeasibility = K_HIGHS_INF;
                    dual_infeasibility = dual.abs();
                } else {
                    // Finite upper bound - since lower exceeds it
                    value = upper;
                    status = HighsBasisStatus::Upper;
                    primal_infeasibility = lower - value;
                    dual_infeasibility = cxx::max(dual, 0.0);
                }
            } else {
                // Finite lower bound
                value = lower;
                status = HighsBasisStatus::Lower;
                primal_infeasibility = value - upper;
                dual_infeasibility = cxx::max(-dual, 0.0);
            }
        } else if highs_is_infinity(-lower) && highs_is_infinity(upper) {
            // Free column: set to zero and record dual infeasibility
            value = 0.0;
            status = HighsBasisStatus::Zero;
            dual_infeasibility = dual.abs();
        } else if dual >= dual_feasibility_tolerance {
            // Column with sufficiently positive dual
            if !highs_is_infinity(-lower) {
                // Set to this finite lower bound
                value = lower;
                status = HighsBasisStatus::Lower;
                dual_infeasibility = 0.0;
            } else {
                // Infinite lower bound so set to upper bound and record dual
                // infeasibility
                value = upper;
                status = HighsBasisStatus::Upper;
                dual_infeasibility = dual;
            }
        } else if dual <= -dual_feasibility_tolerance {
            // Column with sufficiently negative dual
            if !highs_is_infinity(upper) {
                // Set to this finite upper bound
                value = upper;
                status = HighsBasisStatus::Upper;
                dual_infeasibility = 0.0;
            } else {
                // Infinite upper bound so set to lower bound and record dual
                // infeasibility
                value = lower;
                status = HighsBasisStatus::Lower;
                dual_infeasibility = -dual;
            }
        } else {
            // Column with sufficiently small dual: set to lower bound (if
            // finite) otherwise upper bound
            if highs_is_infinity(-lower) {
                value = upper;
                status = HighsBasisStatus::Upper;
            } else {
                value = lower;
                status = HighsBasisStatus::Lower;
            }
            dual_infeasibility = dual.abs();
        }
        // (status is not kNonbasic and dual_infeasibility >= 0: asserted)
        solution.col_value[i_col] = value;
        solution.col_dual[i_col] = sense * dual;
        basis.col_status[i_col] = status;
        objective += value * cost;
        if primal_infeasibility > primal_feasibility_tolerance {
            highs_info.num_primal_infeasibilities += 1;
        }
        highs_info.sum_primal_infeasibilities += primal_infeasibility;
        highs_info.max_primal_infeasibility = cxx::max(primal_infeasibility, highs_info.max_primal_infeasibility);
        if dual_infeasibility > dual_feasibility_tolerance {
            highs_info.num_dual_infeasibilities += 1;
        }
        highs_info.sum_dual_infeasibilities += dual_infeasibility;
        highs_info.max_dual_infeasibility = cxx::max(dual_infeasibility, highs_info.max_dual_infeasibility);
    }
    highs_info.objective_function_value = objective;
    solution.value_valid = true;
    solution.dual_valid = true;
    basis.valid = true;
    basis.useful = true;
    highs_info.basis_validity = K_BASIS_VALIDITY_VALID as HighsInt;
    set_solution_status(highs_info);
    if highs_info.num_primal_infeasibilities != 0 {
        // Primal infeasible
        *model_status = HighsModelStatus::Infeasible;
    } else if highs_info.num_dual_infeasibilities != 0 {
        // Dual infeasible => primal unbounded for unconstrained LP
        *model_status = HighsModelStatus::Unbounded;
    } else {
        *model_status = HighsModelStatus::Optimal;
    }

    HighsStatus::Ok
}

/// `assessFiniteNonzero(value, min_value, max_value)` (a lambda of
/// `assessExcessiveObjectiveBoundScaling`).
fn assess_finite_nonzero(value: f64, min_value: &mut f64, max_value: &mut f64) {
    let abs_value = value.abs();
    if abs_value > 0.0 && abs_value < K_HIGHS_INF {
        *min_value = cxx::min(abs_value, *min_value);
        *max_value = cxx::max(abs_value, *max_value);
    }
}

/// `suggestScaling(min_value, max_value, small_value, large_value)` (a
/// lambda): the recommended user scaling ratio.
fn suggest_scaling(_min_value: f64, max_value: f64, small_value: f64, large_value: f64) -> f64 {
    let mut ratio = 1.0;
    if max_value > large_value {
        // Max scalable value is large, so suggest scaling values down so
        // that the max value is large_value
        ratio = large_value / max_value;
    } else if 0.0 < max_value && max_value < small_value {
        // All scalable values are small, so suggest scaling them up so the
        // max value is small_value
        ratio = small_value / max_value;
    }
    // (ratio is nonzero: asserted)
    ratio
}

/// `outerRoundedLog(value, base)` (a lambda): the log of `value`, rounded
/// outwards. Domain (asserted): `value > 0`, base 2 or 10.
fn outer_rounded_log(value: f64, base: HighsInt) -> HighsInt {
    let rounded_log = if base == 2 {
        if value < 1.0 {
            libm::log2(value).floor()
        } else {
            libm::log2(value).ceil()
        }
    } else if value < 1.0 {
        libm::log10(value).floor()
    } else {
        libm::log10(value).ceil()
    };
    f64_to_highs_int(rounded_log)
}

/// `assessExcessiveObjectiveBoundScaling(options, model,
/// user_scale_data)`: assuming that any user scaling in `user_scale_data`
/// has been applied, determines the model coefficient ranges, assesses it
/// for values outside the [small, large] range, and gives scaling
/// recommendations (in the log and in `user_scale_data`).
///
/// Domain: a column-wise matrix (`getEffectiveCosts`), and integrality
/// empty or one entry per column.
// (The original's assignments are kept, also where the value is not read
// again.)
#[allow(unused_assignments)]
pub fn assess_excessive_objective_bound_scaling(options: &HighsOptions, model: &HighsModel, user_scale_data: &mut HighsUserScaleData) {
    let log_options = &options.log_options;
    let lp = &model.lp_;
    if lp.num_col_ == 0 || lp.num_row_ == 0 {
        return;
    }
    let effective_cost = get_effective_costs(lp, options);
    let user_cost_or_bound_scale = user_scale_data.user_objective_scale != 0 || user_scale_data.user_bound_scale != 0;
    let small_objective_coefficient = K_EXCESSIVELY_SMALL_OBJECTIVE_COEFFICIENT;
    let large_objective_coefficient = K_EXCESSIVELY_LARGE_OBJECTIVE_COEFFICIENT;
    let small_bound = K_EXCESSIVELY_SMALL_BOUND_VALUE;
    let large_bound = K_EXCESSIVELY_LARGE_BOUND_VALUE;
    let large_integer_bound = K_EXCESSIVELY_LARGE_INTEGER_BOUND_VALUE;
    let mut message: Vec<u8> = Vec::new();
    if user_cost_or_bound_scale {
        if user_scale_data.user_objective_scale != 0 {
            message.extend(highs_format_to_string(
                " user_objective_scale option value of %d",
                &[Arg::I(user_scale_data.user_objective_scale as i32 as i64)],
            ));
        }
        if user_scale_data.user_bound_scale != 0 {
            if user_scale_data.user_objective_scale != 0 {
                message.extend_from_slice(b" and");
            }
            message.extend(highs_format_to_string(
                " user_bound_scale option value of %d",
                &[Arg::I(user_scale_data.user_bound_scale as i32 as i64)],
            ));
        }
        highs_log_user(log_options, HighsLogType::Info, "Assessing costs and bounds after applying%s\n", &[Arg::S(&message)]);
    }
    let mut min_continuous_col_cost = K_HIGHS_INF;
    let mut min_noncontinuous_col_cost = K_HIGHS_INF;
    let mut max_continuous_col_cost = -K_HIGHS_INF;
    let mut max_noncontinuous_col_cost = -K_HIGHS_INF;
    let mut min_effective_continuous_col_cost = K_HIGHS_INF;
    let mut min_effective_noncontinuous_col_cost = K_HIGHS_INF;
    let mut max_effective_continuous_col_cost = -K_HIGHS_INF;
    let mut max_effective_noncontinuous_col_cost = -K_HIGHS_INF;
    let mut min_continuous_col_bound = K_HIGHS_INF;
    let mut min_noncontinuous_col_bound = K_HIGHS_INF;
    let mut max_continuous_col_bound = -K_HIGHS_INF;
    let mut max_noncontinuous_col_bound = -K_HIGHS_INF;
    let is_mip = !lp.integrality_.is_empty();
    let mut num_continuous_variable: HighsInt = 0;
    let mut num_noncontinuous_variable: HighsInt = 0;
    for i_col in 0..lp.num_col_ as usize {
        if is_mip && lp.integrality_[i_col] != HighsVarType::Continuous {
            assess_finite_nonzero(lp.col_cost_[i_col], &mut min_noncontinuous_col_cost, &mut max_noncontinuous_col_cost);
            assess_finite_nonzero(
                effective_cost[i_col],
                &mut min_effective_noncontinuous_col_cost,
                &mut max_effective_noncontinuous_col_cost,
            );
            assess_finite_nonzero(lp.col_lower_[i_col], &mut min_noncontinuous_col_bound, &mut max_noncontinuous_col_bound);
            assess_finite_nonzero(lp.col_upper_[i_col], &mut min_noncontinuous_col_bound, &mut max_noncontinuous_col_bound);
            num_noncontinuous_variable += 1;
        } else {
            assess_finite_nonzero(lp.col_cost_[i_col], &mut min_continuous_col_cost, &mut max_continuous_col_cost);
            assess_finite_nonzero(
                effective_cost[i_col],
                &mut min_effective_continuous_col_cost,
                &mut max_effective_continuous_col_cost,
            );
            assess_finite_nonzero(lp.col_lower_[i_col], &mut min_continuous_col_bound, &mut max_continuous_col_bound);
            assess_finite_nonzero(lp.col_upper_[i_col], &mut min_continuous_col_bound, &mut max_continuous_col_bound);
            num_continuous_variable += 1;
        }
    }
    let mut min_col_cost = cxx::min(min_continuous_col_cost, min_noncontinuous_col_cost);
    let mut max_col_cost = cxx::max(max_continuous_col_cost, max_noncontinuous_col_cost);

    let mut min_effective_col_cost = cxx::min(min_effective_continuous_col_cost, min_effective_noncontinuous_col_cost);
    let mut max_effective_col_cost = cxx::max(max_effective_continuous_col_cost, max_effective_noncontinuous_col_cost);

    let mut min_matrix_value = K_HIGHS_INF;
    let mut max_matrix_value = -K_HIGHS_INF;
    let num_matrix_nz = lp.num_nz();
    for i_el in 0..num_matrix_nz.max(0) as usize {
        assess_finite_nonzero(lp.a_matrix_.value_[i_el], &mut min_matrix_value, &mut max_matrix_value);
    }

    let mut min_row_bound = K_HIGHS_INF;
    let mut max_row_bound = -K_HIGHS_INF;
    for i_row in 0..lp.num_row_ as usize {
        assess_finite_nonzero(lp.row_lower_[i_row], &mut min_row_bound, &mut max_row_bound);
        assess_finite_nonzero(lp.row_upper_[i_row], &mut min_row_bound, &mut max_row_bound);
    }

    let mut min_continuous_hessian_value = K_HIGHS_INF;
    let mut max_continuous_hessian_value = -K_HIGHS_INF;
    let num_hessian_nz = model.hessian_.num_nz();
    for i_el in 0..num_hessian_nz.max(0) as usize {
        assess_finite_nonzero(model.hessian_.value_[i_el], &mut min_continuous_hessian_value, &mut max_continuous_hessian_value);
    }

    // Determine the minimum and maximum overall bounds that can be scaled
    // with user_bound_scale before zeroing extrema due to absence of finite
    // nonzero bounds

    let mut min_scalable_bound = cxx::min(min_continuous_col_bound, min_row_bound);
    let mut max_scalable_bound = cxx::max(max_continuous_col_bound, max_row_bound);
    if min_scalable_bound == K_HIGHS_INF {
        min_scalable_bound = 0.0;
    }
    if max_scalable_bound == -K_HIGHS_INF {
        max_scalable_bound = 0.0;
    }

    if min_col_cost == K_HIGHS_INF {
        min_col_cost = 0.0;
    }
    if max_col_cost == -K_HIGHS_INF {
        max_col_cost = 0.0;
    }
    if min_effective_col_cost == K_HIGHS_INF {
        min_effective_col_cost = 0.0;
    }
    if max_effective_col_cost == -K_HIGHS_INF {
        max_effective_col_cost = 0.0;
    }
    if min_continuous_col_bound == K_HIGHS_INF {
        min_continuous_col_bound = 0.0;
    }
    if max_continuous_col_bound == -K_HIGHS_INF {
        max_continuous_col_bound = 0.0;
    }
    if min_noncontinuous_col_bound == K_HIGHS_INF {
        min_noncontinuous_col_bound = 0.0;
    }
    if max_noncontinuous_col_bound == -K_HIGHS_INF {
        max_noncontinuous_col_bound = 0.0;
    }
    if min_row_bound == K_HIGHS_INF {
        min_row_bound = 0.0;
    }
    if max_row_bound == -K_HIGHS_INF {
        max_row_bound = 0.0;
    }

    let mut min_hessian_value = min_continuous_hessian_value;
    let mut max_hessian_value = max_continuous_hessian_value;
    if min_hessian_value == K_HIGHS_INF {
        min_hessian_value = 0.0;
    }
    if max_hessian_value == -K_HIGHS_INF {
        max_hessian_value = 0.0;
    }

    // Report on the coefficient ranges
    highs_log_user(log_options, HighsLogType::Info, "Coefficient ranges:\n", &[]);
    if num_matrix_nz != 0 {
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "  Matrix  [%5.0e, %5.0e]\n",
            &[Arg::F(min_matrix_value), Arg::F(max_matrix_value)],
        );
    }
    if lp.num_col_ != 0 {
        highs_log_user(log_options, HighsLogType::Info, "  Cost    [%5.0e, %5.0e]\n", &[Arg::F(min_col_cost), Arg::F(max_col_cost)]);
        if min_effective_col_cost != min_col_cost || max_effective_col_cost != max_col_cost {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "  Cost    [%5.0e, %5.0e] (effective)\n",
                &[Arg::F(min_effective_col_cost), Arg::F(max_effective_col_cost)],
            );
        }
        if num_hessian_nz != 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "  Hessian [%5.0e, %5.0e]\n",
                &[Arg::F(min_hessian_value), Arg::F(max_hessian_value)],
            );
        }
        if num_continuous_variable != 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "  Bound   [%5.0e, %5.0e]%s\n",
                &[
                    Arg::F(min_continuous_col_bound),
                    Arg::F(max_continuous_col_bound),
                    Arg::S(if num_noncontinuous_variable > 0 { b" (continuous)" } else { b"" }),
                ],
            );
        }
        if num_noncontinuous_variable != 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "  Bound   [%5.0e, %5.0e]%s\n",
                &[
                    Arg::F(min_noncontinuous_col_bound),
                    Arg::F(max_noncontinuous_col_bound),
                    Arg::S(if num_continuous_variable > 0 { b" (non-continuous)" } else { b"" }),
                ],
            );
        }
    }
    if lp.num_row_ != 0 {
        highs_log_user(log_options, HighsLogType::Info, "  RHS     [%5.0e, %5.0e]\n", &[Arg::F(min_row_bound), Arg::F(max_row_bound)]);
    }

    // (max_col_cost, max_continuous_col_bound, max_noncontinuous_col_bound
    // and max_row_bound are >= 0: asserted)

    let problem: &[u8] = if user_cost_or_bound_scale { b"User-scaled problem" } else { b"Problem" };

    // If the effective costs aren't small or large, don't report costs
    // that are small or large
    if 0.0 < min_col_cost
        && min_col_cost < small_objective_coefficient
        && 0.0 < min_effective_col_cost
        && min_effective_col_cost < small_objective_coefficient
    {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively small costs\n", &[Arg::S(problem)]);
    }
    if max_col_cost > large_objective_coefficient && max_effective_col_cost > large_objective_coefficient {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively large costs\n", &[Arg::S(problem)]);
    }

    // If extreme effective costs aren't different from extreme costs,
    // don't report extreme costs
    if 0.0 < min_effective_col_cost && min_effective_col_cost != min_col_cost && min_effective_col_cost < small_objective_coefficient {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively small effective costs\n", &[Arg::S(problem)]);
    }
    if max_effective_col_cost != max_col_cost && max_effective_col_cost > large_objective_coefficient {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively large effective costs\n", &[Arg::S(problem)]);
    }

    if 0.0 < min_hessian_value && min_hessian_value < small_objective_coefficient {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively small Hessian values\n", &[Arg::S(problem)]);
    }
    if max_hessian_value > large_objective_coefficient {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively large Hessian values\n", &[Arg::S(problem)]);
    }
    let continuous: &[u8] = if is_mip { b" continuous" } else { b"" };
    if 0.0 < min_continuous_col_bound && min_continuous_col_bound < small_bound {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%s has some excessively small bounds on%s variables\n",
            &[Arg::S(problem), Arg::S(continuous)],
        );
    }
    if max_continuous_col_bound > large_bound {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%s has some excessively large bounds on%s variables\n",
            &[Arg::S(problem), Arg::S(continuous)],
        );
    }
    if 0.0 < min_noncontinuous_col_bound && min_noncontinuous_col_bound < small_bound {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%s has some excessively small bounds on non-continuous variables\n",
            &[Arg::S(problem)],
        );
    }
    if max_noncontinuous_col_bound > large_integer_bound {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%s has some excessively large bounds on non-continuous variables\n",
            &[Arg::S(problem)],
        );
    }
    if 0.0 < min_row_bound && min_row_bound < small_bound {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively small bounds on constraints\n", &[Arg::S(problem)]);
    }
    if max_row_bound > large_bound {
        highs_log_user(log_options, HighsLogType::Warning, "%s has some excessively large bounds on constraints\n", &[Arg::S(problem)]);
    }

    let suggested_bound_scaling = suggest_scaling(min_scalable_bound, max_scalable_bound, small_bound, large_bound);
    // Determine the suggested (new) value for user_bound_scale, allowing
    // for the fact that the current value has been applied
    let dl_user_bound_scale = outer_rounded_log(suggested_bound_scaling, 2);
    user_scale_data.suggested_user_bound_scale = user_scale_data.user_bound_scale + dl_user_bound_scale;
    // Determine the order of magnitude of the suggested bound scaling -
    // just for logging
    let suggested_bound_scale_order_of_magnitude = outer_rounded_log(suggested_bound_scaling, 10);
    // Applying the suggested bound scaling requires the costs and matrix
    // columns of non-continuous variables to be scaled, and any Hessian
    // entries are also scaled
    //
    // Determine the corresponding extreme non-continuous costs and update
    // the extreme costs so that objective scaling can be suggested
    let suggested_user_bound_scale_value = libm::pow(2.0, user_scale_data.suggested_user_bound_scale as f64);
    min_effective_noncontinuous_col_cost *= suggested_user_bound_scale_value;
    max_effective_noncontinuous_col_cost *= suggested_user_bound_scale_value;
    min_hessian_value /= suggested_user_bound_scale_value;
    max_hessian_value /= suggested_user_bound_scale_value;

    min_effective_col_cost = cxx::min(min_effective_continuous_col_cost, min_effective_noncontinuous_col_cost);
    max_effective_col_cost = cxx::max(max_effective_continuous_col_cost, max_effective_noncontinuous_col_cost);
    let mut min_objective_coefficient = cxx::min(min_effective_col_cost, min_continuous_hessian_value);
    let mut max_objective_coefficient = cxx::max(max_effective_col_cost, max_continuous_hessian_value);
    if min_objective_coefficient == K_HIGHS_INF {
        min_objective_coefficient = 0.0;
    }
    if max_objective_coefficient == -K_HIGHS_INF {
        max_objective_coefficient = 0.0;
    }

    let suggested_objective_scaling = suggest_scaling(
        min_objective_coefficient,
        max_objective_coefficient,
        small_objective_coefficient,
        large_objective_coefficient,
    );
    // Determine the suggested (new) value for user_objective_scale,
    // allowing for the fact that the current value has been applied
    let dl_user_objective_scale = outer_rounded_log(suggested_objective_scaling, 2);
    user_scale_data.suggested_user_objective_scale = user_scale_data.user_objective_scale + dl_user_objective_scale;
    // Determine the order of magnitude of the suggested objective scaling -
    // just for logging
    let suggested_objective_scale_order_of_magnitude = outer_rounded_log(suggested_objective_scaling, 10);

    let mut warning_issued = false;
    // Only report the order of magnitude scaling if there is no user
    // scaling
    let mut order_of_magnitude_message =
        suggested_objective_scale_order_of_magnitude != 0 && user_scale_data.user_objective_scale == 0;
    message.clear();
    if order_of_magnitude_message {
        message.extend(highs_format_to_string(
            "   Consider scaling the objective by 1e%+1d",
            &[Arg::I(suggested_objective_scale_order_of_magnitude as i32 as i64)],
        ));
    }
    if dl_user_objective_scale != 0 {
        if !order_of_magnitude_message {
            message.extend_from_slice(b"   Consider");
        } else {
            message.extend_from_slice(b", or");
        }
        message.extend(highs_format_to_string(
            " setting the user_objective_scale option to %d",
            &[Arg::I(user_scale_data.suggested_user_objective_scale as i32 as i64)],
        ));
    }
    if order_of_magnitude_message || dl_user_objective_scale != 0 {
        highs_log_user(log_options, HighsLogType::Warning, "%s\n", &[Arg::S(&message)]);
        warning_issued = true;
    }

    message.clear();
    order_of_magnitude_message = suggested_bound_scale_order_of_magnitude != 0 && user_scale_data.user_bound_scale == 0;
    message.clear();
    if order_of_magnitude_message {
        message.extend(highs_format_to_string(
            "   Consider scaling the    bounds by 1e%+1d",
            &[Arg::I(suggested_bound_scale_order_of_magnitude as i32 as i64)],
        ));
    }
    if dl_user_bound_scale != 0 {
        if !order_of_magnitude_message {
            message.extend_from_slice(b"   Consider");
        } else {
            message.extend_from_slice(b", or");
        }
        message.extend(highs_format_to_string(
            " setting the user_bound_scale option to %d",
            &[Arg::I(user_scale_data.suggested_user_bound_scale as i32 as i64)],
        ));
    }
    if order_of_magnitude_message || dl_user_bound_scale != 0 {
        highs_log_user(log_options, HighsLogType::Warning, "%s\n", &[Arg::S(&message)]);
        warning_issued = true;
    }

    // Assess the reationship between extreme objective/bound values and
    // feasibility tolerances
    let use_mip_feasibility_tolerances = model.is_mip() && !options.solve_relaxation;
    let use_primal_feasibility_tolerance = if use_mip_feasibility_tolerances {
        options.mip_feasibility_tolerance
    } else {
        options.primal_feasibility_tolerance
    };
    let use_dual_feasibility_tolerance = if use_mip_feasibility_tolerances {
        options.mip_feasibility_tolerance * 0.1
    } else {
        options.dual_feasibility_tolerance
    };
    let max_objective = cxx::max(max_effective_col_cost, max_hessian_value);
    let max_bound = cxx::max(max_continuous_col_bound, cxx::max(max_noncontinuous_col_bound, max_row_bound));
    let primal_ratio = max_bound / use_primal_feasibility_tolerance;
    let dual_ratio = max_objective / use_dual_feasibility_tolerance;
    let primal_fragile = primal_ratio > 1e-1 / K_HIGHS_MACHEPS;
    let dual_fragile = dual_ratio > 1e-1 / K_HIGHS_MACHEPS;
    let numerically_fragile = primal_fragile || dual_fragile;
    if numerically_fragile {
        let blanks = vec![b' '; problem.len()];
        if primal_fragile {
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "%s has excessively large ratio (%.1g) between max variable or constraint bound (%.1g) and primal feasibility tolerance (%.1g)\n",
                &[Arg::S(problem), Arg::F(primal_ratio), Arg::F(max_bound), Arg::F(use_primal_feasibility_tolerance)],
            );
        }
        if dual_fragile {
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "%s has excessively large ratio (%.1g) between max objective coefficient (%.1g) and dual feasibility tolerance (%.1g)\n",
                &[
                    Arg::S(if primal_fragile { &blanks } else { problem }),
                    Arg::F(dual_ratio),
                    Arg::F(max_objective),
                    Arg::F(use_dual_feasibility_tolerance),
                ],
            );
        }
        highs_log_user(log_options, HighsLogType::Warning, "   Improve scaling and/or increase tolerance\n", &[]);
        warning_issued = true;
    }
    // Give a scary warning to users asking too much of HiGHS!
    if warning_issued {
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%s is badly scaled, %swhich may compromise the speed, accuracy and reliability of solvers in HiGHS\n",
            &[
                Arg::S(problem),
                Arg::S(if numerically_fragile { b"particularly relative to tolerances, " } else { b"" }),
            ],
        );
    }
}

/// `useHipo(options, specific_solver_option, lp, logging)`: whether to use
/// the HiPO IPM solver. `specific_solver_option` is "solver",
/// "mip_lp_solver" or "mip_ipm_solver" (asserted).
pub fn use_hipo(options: &HighsOptions, specific_solver_option: &str, _lp: &HighsLp, _logging: bool) -> bool {
    let specific_solver_option_value: &str = if specific_solver_option == K_SOLVER_STRING {
        &options.solver
    } else if specific_solver_option == K_MIP_LP_SOLVER_STRING {
        &options.mip_lp_solver
    } else {
        &options.mip_ipm_solver
    };
    // In the MIP solver there are situations where IPM must be used
    let force_ipm = specific_solver_option == K_MIP_IPM_SOLVER_STRING;

    // Initialize to value for valgrind.
    let mut use_hipo = false;

    if specific_solver_option_value == K_IPX_STRING {
        use_hipo = false;
    } else if specific_solver_option_value == K_IPM_STRING || specific_solver_option_value == K_HIPO_STRING || force_ipm {
        use_hipo = HighsExternalApi::is_available_hipo();
    }
    if options.run_centring {
        use_hipo = false;
    }
    // Later decide between HiPO and IPX based on LP properties
    if specific_solver_option == K_MIP_IPM_SOLVER_STRING {
        return use_hipo;
    }
    // Later decide between simplex, HiPO and IPX based on LP properties
    use_hipo
}

/// `solveQp(solver_object, message)`.
///
/// Domain (asserted): a column-wise matrix; a triangular Hessian without
/// an oracle, or no Hessian and a valid oracle.
pub fn solve_qp(solver_object: &mut HighsQpSolverObject, _message: &str) -> HighsStatus {
    let options_rc = solver_object.options_.clone();
    let profiling = solver_object.profiling_.clone();

    // Check that the model is column-wise (asserted)
    let mut dim = solver_object.model_.hessian_.dim_;
    if dim <= 0 {
        // (the Hessian is an oracle with a valid callback: asserted)
        dim = solver_object.model_.hessian_.oracle_.dim_;
    }
    let num_col = solver_object.model_.lp_.num_col_;
    if dim != num_col {
        highs_log_dev(
            &options_rc.borrow().log_options,
            HighsLogType::Error,
            "Hessian dimension = %d is incompatible with matrix dimension = %d\n",
            &[Arg::I(dim as i32 as i64), Arg::I(num_col as i32 as i64)],
        );
        solver_object.model_status_ = HighsModelStatus::ModelError;
        solver_object.solution_.value_valid = false;
        solver_object.solution_.dual_valid = false;
        return HighsStatus::Error;
    }

    let call_status: HighsStatus;

    // Choose solver
    let use_hipo_solver = {
        let options = options_rc.borrow();
        (options.solver == K_HIPO_STRING || options.solver == K_IPM_STRING) && HighsExternalApi::is_available_hipo()
    };

    if use_hipo_solver {
        // Need to convert oracle to an explicit Hessian without an oracle
        let hessian = &mut solver_object.model_.hessian_;
        let was_oracle = hessian.is_oracle();
        let oracle_call = hessian.oracle_.call_.clone();
        if was_oracle {
            hessian.form_from_oracle();
            hessian.oracle_.call_ = None;
        }
        // Run HiPO
        if let Some(p) = &profiling {
            p.borrow_mut().start(K_SUB_SOLVER_HIPO as HighsInt, false);
        }
        // solveCatchCall(options.log_options, "HiPO(QP)", ...,
        // solveQpHipo(solver_object))
        call_status = {
            ub::not_ported("solveQpHipo (Phase 14)");
            HighsStatus::Error
        };
        if let Some(p) = &profiling {
            p.borrow_mut().stop(K_SUB_SOLVER_HIPO as HighsInt);
        }
        // Restore any oracle call;
        solver_object.model_.hessian_.oracle_.call_ = oracle_call;
    } else {
        // Run the active set QP solver
        if let Some(p) = &profiling {
            p.borrow_mut().start(K_SUB_SOLVER_QP_ASM as HighsInt, false);
        }
        // solveCatchCall(options.log_options, "active set QP solver", ...,
        // solveQpAsm(solver_object))
        call_status = {
            ub::not_ported("solveQpAsm (Phase 12)");
            HighsStatus::Error
        };
        if let Some(p) = &profiling {
            p.borrow_mut().stop(K_SUB_SOLVER_QP_ASM as HighsInt);
        }
    }
    let return_status = call_status;
    if return_status == HighsStatus::Error {
        return return_status;
    }

    // Get the objective and any KKT failures
    let options = options_rc.borrow();
    solver_object.highs_info_.objective_function_value = solver_object.model_.objective_value(&solver_object.solution_.col_value);
    get_qp_kkt_failures(&options, solver_object.model_, solver_object.solution_, solver_object.highs_info_);
    solver_object.highs_info_.valid = true;
    if solver_object.model_status_ == HighsModelStatus::Optimal {
        return check_optimality("QP", &options, solver_object.highs_info_, &mut solver_object.model_status_);
    }
    return_status
}

/// `checkOptimality(solver_type, options, info, model_status)`: checks for
/// infeasibility measures incompatible with optimality (the original
/// asserts that the model status is optimal).
pub fn check_optimality(solver_type: &str, options: &HighsOptions, info: &HighsInfo, model_status: &mut HighsModelStatus) -> HighsStatus {
    let log_options = &options.log_options;
    // Cannot expect to have no dual_infeasibilities since the QP solver
    // (and, of course, the MIP solver) give no dual information
    if info.num_primal_infeasibilities == 0 && info.num_dual_infeasibilities <= 0 {
        // Consider semi-continuous infeasibilities
        if info.num_semi_infeasibilities > 0 {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "%s solver claims optimality, but with num/max/sum %d/%g/%g semi-variable infeasibilities: consider solving with smaller mip_feasibility_tolerance\n",
                &[
                    Arg::S(solver_type.as_bytes()),
                    Arg::I(info.num_semi_infeasibilities as i32 as i64),
                    Arg::F(info.max_semi_infeasibility),
                    Arg::F(info.sum_semi_infeasibilities),
                ],
            );
            *model_status = HighsModelStatus::SolveError;
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Setting model status to %s\n",
                &[Arg::S(util_model_status_to_string(*model_status).as_bytes())],
            );
            return HighsStatus::Error;
        }
        return HighsStatus::Ok;
    }
    *model_status = HighsModelStatus::SolveError;
    let mut ss: Vec<u8> = Vec::new();
    ss.extend(highs_format_to_string(
        "%s solver claims optimality, but with num/max/sum primal(%d/%g/%g)",
        &[
            Arg::S(solver_type.as_bytes()),
            Arg::I(info.num_primal_infeasibilities as i32 as i64),
            Arg::F(info.max_primal_infeasibility),
            Arg::F(info.sum_primal_infeasibilities),
        ],
    ));
    if info.num_dual_infeasibilities > 0 {
        ss.extend(highs_format_to_string(
            "and dual(%d/%g/%g)",
            &[
                Arg::I(info.num_dual_infeasibilities as i32 as i64),
                Arg::F(info.max_dual_infeasibility),
                Arg::F(info.sum_dual_infeasibilities),
            ],
        ));
    }
    ss.extend_from_slice(b" infeasibilities\n");
    highs_log_user(log_options, HighsLogType::Error, "%s", &[Arg::S(&ss)]);
    highs_log_user(
        log_options,
        HighsLogType::Error,
        "Setting model status to %s\n",
        &[Arg::S(util_model_status_to_string(*model_status).as_bytes())],
    );
    HighsStatus::Error
}

/// `solveMip(solver_object, message)`. Presolve and serial root closures
/// check the lifted solution against the incumbent model.
///
/// Domain (asserted): the matrix is not row-wise.
pub fn solve_mip(solver_object: &mut HighsMipSolverObject, message: &str) -> HighsStatus {
    solve_mip_with_context(solver_object, message, false, false, None)
}

pub(crate) fn solve_mip_with_context(
    solver_object: &mut HighsMipSolverObject, _message: &str, serial: bool, subproblem: bool,
    incumbent_tolerances: Option<(f64, f64)>,
) -> HighsStatus {
    #[cfg(feature = "structure-trace")]
    let _trace_scope = crate::study_trace::enter_mip();
    #[cfg(feature = "structure-trace")]
    use crate::study_trace::{mip_event, Event};
    let options_rc = solver_object.options_.clone();

    // Run the MIP solver
    // (HighsUndoStack options_undo: first used after the solve)
    let has_semi_variables = solver_object.lp_.has_semi_variables();
    let mut use_lp = HighsLp::default();
    if has_semi_variables {
        // Replace any semi-variables by a continuous/integer variable and a
        // (temporary) binary. Any initial solution must accommodate this.
        let primal_feasibility_tolerance = options_rc.borrow().primal_feasibility_tolerance;
        use_lp = without_semi_variables(solver_object.lp_, solver_object.solution_, primal_feasibility_tolerance);
    }
    let mip: &HighsLp = if has_semi_variables { &use_lp } else { solver_object.lp_ };
    // For issue-3726-mip unit test, the following lines ensure that solving
    // the MIP yields HighsModelStatus::kOptimal with objective of 13, but
    // without them it yields HighsModelStatus::kInfeasible
    {
        let options = options_rc.borrow();
        if options.objective_bound < K_HIGHS_INF {
            highs_log_user(
                &options.log_options,
                HighsLogType::Warning,
                "The objective_bound option is for the dual simplex solver, and is currently interpreted incorrectly in the MIP solver\n",
                &[],
            );
            highs_log_user(
                &options.log_options,
                HighsLogType::Warning,
                "Resetting the objective_bound value of %g to the default of %g for the duration of the MIP solve\n",
                &[Arg::F(options.objective_bound), Arg::F(K_HIGHS_INF)],
            );
        }
    }
    // The serial solver has its own detailed diagnostics and does not provide
    // the reference's MIP progress log or improving-solution file.
    let (supported_output, controlled) = {
        let options = options_rc.borrow();
        // The serial search does not yet replay the reference's tree, so it
        // runs only when the port-only option `rust_serial_mip` asks for it.
        let controlled = serial && controlled_serial_mip(&options);
        let detailed = options.log_options.log_dev_level()
            >= crate::io::highs_io::K_HIGHS_LOG_DEV_LEVEL_DETAILED;
        (options.mip_improving_solution_file.is_empty()
            && (!options.log_options.output_flag() || (controlled && detailed)), controlled)
    };
    if supported_output
        && !has_semi_variables
        && (!solver_object.solution_.value_valid || controlled)
        && !(K_CALLBACK_MIP_SOLUTION..=K_CALLBACK_MIP_USER_SOLUTION).any(|kind| {
            kind != K_CALLBACK_MIP_INTERRUPT && solver_object.callback_.borrow().callback_active(kind)
        })
    {
        let mut options = options_rc.borrow().clone();
        options.objective_bound = K_HIGHS_INF;
        let incumbent_tolerances = incumbent_tolerances.unwrap_or((
            options.mip_feasibility_tolerance, options.mip_feasibility_tolerance,
        ));
        let mut data = crate::highs::PresolveComponentData::default();
        let timer = &solver_object.timer_;
        let started_at = timer.borrow().read(0);
        let elapsed = || timer.borrow().read(0) - started_at;
        let interrupt = solver_object.callback_.borrow().callback_active(K_CALLBACK_MIP_INTERRUPT);
        if controlled && interrupt && !options.time_limit.is_finite() {
            // Keep the presolver's periodic clock checks enabled on untimed
            // interruptible solves.
            options.time_limit = f64::MAX;
        }
        let cancelled = std::rc::Rc::new(std::cell::Cell::new(false));
        let poll_interrupt: Option<std::rc::Rc<dyn Fn() -> bool>> = (controlled && interrupt).then(|| {
            let callback = solver_object.callback_.clone();
            let timer = solver_object.timer_.clone();
            let cancelled = cancelled.clone();
            let sense = mip.sense_ as i8 as f64;
            std::rc::Rc::new(move || {
                if !cancelled.get() {
                    let time = timer.borrow().read(0) - started_at;
                    cancelled.set(mip_interrupt(&mut callback.borrow_mut(), sense, time));
                }
                cancelled.get()
            }) as std::rc::Rc<dyn Fn() -> bool>
        });
        let elapsed_or_interrupted = || {
            if poll_interrupt.as_ref().is_some_and(|poll| poll()) {
                f64::INFINITY
            } else {
                elapsed()
            }
        };
        let mut inference = None;
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Model { name: "presolve_enter", status: None, lp: mip });
        let status = crate::presolve::h_presolve::presolve_mip(
            &mut data, mip, &options, elapsed_or_interrupted,
            Some(&mut inference), subproblem,
        );
        #[cfg(feature = "structure-trace")]
        mip_event(|| Event::Model {
            name: "presolve_exit", status: Some(presolve_trace_status(status)), lp: &data.reduced_lp_,
        });
        if cancelled.get() {
            return finish_mip_before_search(solver_object, &mut options, HighsModelStatus::Interrupt, f64::NEG_INFINITY, incumbent_tolerances);
        }
        if matches!(status, HighsPresolveStatus::Infeasible | HighsPresolveStatus::UnboundedOrInfeasible) {
            let status = if status == HighsPresolveStatus::Infeasible {
                HighsModelStatus::Infeasible
            } else {
                HighsModelStatus::UnboundedOrInfeasible
            };
            return finish_mip_before_search(solver_object, &mut options, status, f64::NEG_INFINITY, incumbent_tolerances);
        }
        let simplex_root = options.mip_lp_solver == K_SIMPLEX_STRING
            || (options.mip_lp_solver == K_HIGHS_CHOOSE_STRING
                && !use_solver_selection(options.solver_select_strategy));
        // A pre-root heuristic can close a zero-cost model before the LP.
        // Its incumbent choice and work counters are observable.
        let costed_root = data.reduced_lp_.col_cost_.iter().any(|&cost| cost != 0.0);
        let feasibility_jump = options.mip_heuristic_run_feasibility_jump && !cfg!(feature = "highsint64");
        let mut solution = HighsSolution::default();
        let mut work = (0, 0);
        let proven = if status == HighsPresolveStatus::ReducedToEmpty && data.reduced_lp_.num_row_ == 0 {
            true
        } else if serial
            && simplex_root
            && matches!(status, HighsPresolveStatus::NotReduced | HighsPresolveStatus::Reduced)
            && data.reduced_lp_.num_col_ > 0
        {
            // Root and tree closures (and the serial search) differ from the
            // reference on some models, so they also need `rust_serial_mip`.
            use crate::mip::highs_lp_relaxation::LpStatus;
            use crate::mip::highs_feasibility_jump::FeasibilityJumpResult;
            use crate::mip::highs_mip_solver_data::RootRelaxation;
            RootRelaxation::round_integral_row_bounds(&mut data.reduced_lp_, &options);
            if let Ok(mut root) = RootRelaxation::with_presolved_inference(&data.reduced_lp_, &options, inference) {
                let limit = if options.mip_max_nodes == 0 || options.mip_max_leaves == 0 {
                    Some(HighsModelStatus::SolutionLimit)
                } else if elapsed() >= options.time_limit {
                    Some(HighsModelStatus::TimeLimit)
                } else {
                    None
                };
                if limit.is_some() || interrupt {
                    if !root.prepare_domain() {
                        return finish_mip_before_search(solver_object, &mut options, HighsModelStatus::Infeasible, f64::INFINITY, incumbent_tolerances);
                    }
                    if interrupt && check_mip_setup_interrupt(solver_object, elapsed()) {
                        return finish_mip_before_search(solver_object, &mut options, HighsModelStatus::Interrupt, f64::NEG_INFINITY, incumbent_tolerances);
                    }
                    if let Some(limit) = limit {
                        return finish_mip_before_search(solver_object, &mut options, limit, f64::NEG_INFINITY, incumbent_tolerances);
                    }
                    if interrupt && !controlled {
                        ub::not_ported("HighsMipSolver (Phase 11)");
                        return HighsStatus::Error;
                    }
                }
                if controlled {
                    let stack = &data.post_solve_stack;
                    let Some(reductions) = stack.initial_sweep.as_deref() else {
                        return HighsStatus::Error;
                    };
                    let tolerance = options.mip_feasibility_tolerance;
                    let original_domain = crate::mip::highs_domain::BoundHistory::new(
                        mip.col_lower_.clone(), mip.col_upper_.clone(), &mip.integrality_, tolerance,
                    );
                    let original = crate::mip::highs_lp_relaxation::LpResolveModel::new(mip, &original_domain);
                    let reduced_offset = data.reduced_lp_.offset_;
                    let sense = mip.sense_ as i8 as f64;
                    let start = solver_object.solution_.value_valid
                        .then(|| solver_object.solution_.col_value.as_slice())
                        .filter(|point| original.verify_original_point(point, incumbent_tolerances))
                        .map(|point| crate::presolve::initial_sweep::project_primal(point, &stack.orig_col_index, reductions));
                    let mut invalid_lift = false;
                    let mut repair_pivots = 0;
                    let run = root.solve_serial(&options, subproblem, start.as_deref(), poll_interrupt.as_ref(), || {
                        let time = elapsed_or_interrupted();
                        if cancelled.get() { 0.0 } else { options.time_limit - time }
                    }, |point, value, incumbent, _origin| {
                        #[cfg(feature = "structure-trace")]
                        mip_event(|| Event::Candidate { origin: _origin });
                        let mut candidate = HighsSolution { col_value: point.to_vec(), ..HighsSolution::default() };
                        crate::presolve::initial_sweep::undo(
                            mip, &options, &stack.orig_col_index, &stack.orig_row_index, reductions,
                            &mut candidate, &mut HighsBasis::default(),
                        );
                        let mut original_value = sense * (original.objective(&candidate.col_value) + mip.offset_);
                        let reduced_value = value + reduced_offset;
                        if !original_value.is_finite() || !reduced_value.is_finite()
                            || (original_value - reduced_value).abs() > tolerance.max(reduced_value.abs() * 1e-10)
                        {
                            invalid_lift = true;
                            return None;
                        }
                        let mut accepted_value = value;
                        if !original.verify_original_point(&candidate.col_value, incumbent_tolerances) {
                            if !snap_mip_integer_columns(mip, &mut candidate.col_value, tolerance) {
                                invalid_lift = true;
                                return None;
                            }
                            if !original.verify_original_point(&candidate.col_value, incumbent_tolerances) {
                                let repaired = repair_mip_incumbent(mip, &candidate.col_value, &options,
                                    incumbent_tolerances.0, options.time_limit - elapsed_or_interrupted(),
                                    poll_interrupt.as_ref(), &mut repair_pivots);
                                let Some(repaired) = repaired.filter(|point| original.verify_original_point(point, incumbent_tolerances)) else {
                                    invalid_lift = true;
                                    return None;
                                };
                                candidate.col_value = repaired;
                            }
                            original_value = sense * (original.objective(&candidate.col_value) + mip.offset_);
                            // The repaired original point determines the new
                            // cutoff. Its value in the reduced objective
                            // excludes the offset removed from the tree LP.
                            accepted_value = original_value - reduced_offset;
                        }
                        if !accepted_value.is_finite() || accepted_value >= incumbent {
                            return None;
                        }
                        solution = candidate;
                        #[cfg(feature = "structure-trace")]
                        mip_event(|| Event::Incumbent {
                            origin: _origin, objective: sense * original_value, point: &solution.col_value,
                        });
                        Some(accepted_value)
                    });
                    if let Ok(mut run) = run {
                        run.pivots += repair_pivots;
                        if cancelled.get() {
                            run.status = HighsModelStatus::Interrupt;
                        }
                        if invalid_lift && matches!(run.status, HighsModelStatus::Optimal | HighsModelStatus::Infeasible) {
                            solver_object.model_status_ = HighsModelStatus::SolveError;
                            return HighsStatus::Error;
                        }
                        let bound = run.lower_bound + reduced_offset;
                        if solution.col_value.is_empty() {
                            return finish_mip_without_point(solver_object, &mut options, run.status, bound, (run.nodes, run.pivots));
                        }
                        let result = finish_mip_with_optimum(
                            mip, &mut options, &mut solution, solver_object.highs_info_, &mut solver_object.model_status_,
                        );
                        if result != HighsStatus::Ok {
                            return result;
                        }
                        let info = &mut solver_object.highs_info_;
                        if run.status != HighsModelStatus::Optimal {
                            let incumbent = info.objective_function_value;
                            let bound = bound.min(sense * incumbent);
                            let gap = sense * incumbent - bound;
                            info.mip_dual_bound = sense * bound;
                            info.mip_gap = if gap == 0.0 { 0.0 } else if incumbent == 0.0 { f64::INFINITY } else { gap / incumbent.abs() };
                        }
                        info.mip_node_count = run.nodes;
                        info.simplex_iteration_count = HighsInt::try_from(run.pivots).unwrap_or(-1);
                        solver_object.model_status_ = run.status;
                        *solver_object.solution_ = solution;
                        return crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(run.status);
                    }
                    solver_object.model_status_ = HighsModelStatus::SolveError;
                    return HighsStatus::Error;
                } else if !costed_root && feasibility_jump {
                    if !root.prepare_domain() {
                        return finish_mip_without_point(solver_object, &mut options,
                            HighsModelStatus::Infeasible, f64::INFINITY, (0, 0));
                    }
                    match root.zero_objective_incumbent(&options, || elapsed() >= options.time_limit) {
                        FeasibilityJumpResult::Feasible { point, .. } => {
                            solution.col_value = point;
                            work = (1, 0);
                            true
                        }
                        FeasibilityJumpResult::InconsistentBounds => {
                            return finish_mip_without_point(solver_object, &mut options,
                                HighsModelStatus::Infeasible, f64::INFINITY, (0, 0));
                        }
                        FeasibilityJumpResult::NoPoint => false,
                    }
                } else {
                    let box_bound = root.lower_bound;
                    let mut roundable = false;
                    let lp_status = root.evaluate(|| options.time_limit - elapsed(), |_, _| roundable = true);
                    if lp_status == LpStatus::Infeasible {
                        let nodes = i64::from(!root.domain.infeasible());
                        let pivots = root.lp.simplex_iterations;
                        return finish_mip_without_point(
                            solver_object, &mut options, HighsModelStatus::Infeasible,
                            f64::INFINITY, (nodes, pivots),
                        );
                    }
                    // Pre-root heuristics can already attain the independent
                    // objective bound. Compare that path before admitting it.
                    let pre_root_proof = root.lp.objective <= box_bound + options.mip_feasibility_tolerance;
                    if lp_status == LpStatus::Optimal && pre_root_proof && !feasibility_jump && root.lp.simplex_iterations == 0 {
                        root.trivial_heuristics(|_, point, value| {
                            if solution.col_value.is_empty() && value == box_bound && root.check_reduced_point(point) {
                                solution.col_value.extend_from_slice(point);
                            }
                        });
                        work = (1, 0);
                        !solution.col_value.is_empty()
                    } else if lp_status == LpStatus::Optimal && root.lp.fractional.is_empty() && !pre_root_proof {
                        solution.col_value.clone_from(&root.lp.solver().get_solution().col_value);
                        work = (1, root.lp.simplex_iterations as HighsInt);
                        true
                    } else if lp_status == LpStatus::Optimal && !root.lp.fractional.is_empty() && !roundable
                        && !feasibility_jump && options.presolve == K_HIGHS_OFF_STRING
                        && !options.mip_detect_symmetry && !options.mip_heuristic_run_zi_round
                        && !options.mip_heuristic_run_shifting
                    {
                        if let Some((point, pivots)) = root.prove_fractional_root(&options, options.time_limit - elapsed()) {
                            solution.col_value = point;
                            work = (1, HighsInt::try_from(pivots).unwrap_or(-1));
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        if proven {
            let proof_time = timer.borrow().read(0) - started_at;
            let stack = &data.post_solve_stack;
            let reductions = stack.initial_sweep.as_deref().expect("completed presolve");
            crate::presolve::initial_sweep::undo(
                mip, &options, &stack.orig_col_index, &stack.orig_row_index,
                reductions, &mut solution, &mut HighsBasis::default(),
            );
            if controlled {
                use crate::mip::{highs_domain::BoundHistory, highs_lp_relaxation::LpResolveModel};
                let tolerance = options.mip_feasibility_tolerance;
                let domain = BoundHistory::new(
                    mip.col_lower_.clone(), mip.col_upper_.clone(), &mip.integrality_, tolerance,
                );
                let original = LpResolveModel::new(mip, &domain);
                if !original.verify_original_point(&solution.col_value, incumbent_tolerances) {
                    let bound = original.objective(&solution.col_value);
                    if !snap_mip_integer_columns(mip, &mut solution.col_value, tolerance)
                        || !original.verify_original_point(&solution.col_value, incumbent_tolerances)
                        || (bound - original.objective(&solution.col_value)).abs() > tolerance
                    {
                        solver_object.model_status_ = HighsModelStatus::SolveError;
                        return HighsStatus::Error;
                    }
                }
            }
            let result = finish_mip_with_optimum(
                mip, &mut options, &mut solution, solver_object.highs_info_,
                &mut solver_object.model_status_,
            );
            if result == HighsStatus::Ok {
                #[cfg(feature = "structure-trace")]
                mip_event(|| Event::Incumbent {
                    origin: "presolve", objective: solver_object.highs_info_.objective_function_value,
                    point: &solution.col_value,
                });
                solver_object.highs_info_.mip_node_count = work.0;
                solver_object.highs_info_.simplex_iteration_count = work.1;
                // The supported closures have no certified finite gap
                // before the proof. The capped gap contributes one per
                // second until that transition.
                solver_object.highs_info_.primal_dual_integral = proof_time;
                solution.col_dual = std::mem::take(&mut solver_object.solution_.col_dual);
                solution.row_dual = std::mem::take(&mut solver_object.solution_.row_dual);
            }
            *solver_object.solution_ = solution;
            return result;
        }
    }
    ub::not_ported("HighsMipSolver (Phase 11)");
    HighsStatus::Error
}

#[cfg(feature = "structure-trace")]
pub(crate) fn presolve_trace_status(status: HighsPresolveStatus) -> &'static str {
    match status {
        HighsPresolveStatus::NotPresolved => "NotPresolved",
        HighsPresolveStatus::NotReduced => "NotReduced",
        HighsPresolveStatus::Reduced => "Reduced",
        HighsPresolveStatus::ReducedToEmpty => "ReducedToEmpty",
        HighsPresolveStatus::Infeasible => "Infeasible",
        HighsPresolveStatus::UnboundedOrInfeasible => "UnboundedOrInfeasible",
        HighsPresolveStatus::Timeout => "Timeout",
        _ => "Error",
    }
}

fn snap_mip_integer_columns(model: &HighsLp, point: &mut [f64], tolerance: f64) -> bool {
    point.iter_mut().zip(&model.integrality_).all(|(value, &kind)| {
        if kind == HighsVarType::Integer {
            let integer = value.round();
            if !value.is_finite() || (*value - integer).abs() > tolerance {
                return false;
            }
            *value = integer;
        }
        true
    })
}

fn repair_mip_incumbent(
    model: &HighsLp, point: &[f64], options: &HighsOptions, feasibility_tolerance: f64, remaining_time: f64,
    interrupt: Option<&std::rc::Rc<dyn Fn() -> bool>>, pivots: &mut u64,
) -> Option<Vec<f64>> {
    let started = std::time::Instant::now();
    if remaining_time <= 0.0 {
        return None;
    }
    let mut lp = model.clone();
    for (column, &kind) in model.integrality_.iter().enumerate() {
        if kind == HighsVarType::Integer {
            let fixed = point[column].round();
            if fixed < lp.col_lower_[column] || fixed > lp.col_upper_[column] {
                return None;
            }
            lp.col_lower_[column] = fixed;
            lp.col_upper_[column] = fixed;
        }
    }
    lp.integrality_.clear();
    let mut solver = crate::highs::Highs::new();
    solver.pass_options(options);
    solver.set_option_value_string("presolve", "on");
    solver.set_option_value_string("solver", K_SIMPLEX_STRING);
    let tolerance = (0.1 * feasibility_tolerance)
        .min(options.primal_feasibility_tolerance).max(1e-10);
    solver.set_option_value_double("primal_feasibility_tolerance", tolerance);
    solver.set_option_value_int("simplex_iteration_limit", options.simplex_iteration_limit.min(10_000));
    if solver.pass_model_lp(lp) == HighsStatus::Error {
        return None;
    }
    if let Some(interrupt) = interrupt.cloned() {
        solver.set_callback(Some(std::rc::Rc::new(move |_, _, _, input| input.user_interrupt = interrupt())));
        solver.start_callback(K_CALLBACK_SIMPLEX_INTERRUPT);
    }
    let available = remaining_time - started.elapsed().as_secs_f64();
    if available <= 0.0 {
        return None;
    }
    solver.set_option_value_double("time_limit", available);
    if solver.run() == HighsStatus::Error {
        return None;
    }
    *pivots += solver.get_info().simplex_iteration_count.max(0) as u64;
    let solution = solver.get_solution();
    solution.value_valid.then(|| solution.col_value.clone())
}

fn controlled_serial_mip(options: &HighsOptions) -> bool {
    !options.mip_heuristic_run_shifting
        && options.mip_max_improving_sols == K_HIGHS_I_INF && !options.mip_improving_solution_save
        && options.mip_rel_gap == 0.0 && options.mip_abs_gap == 0.0
}

fn check_mip_setup_interrupt(solver: &HighsMipSolverObject, running_time: f64) -> bool {
    let sense = solver.lp_.sense_ as i8 as f64;
    mip_interrupt(&mut solver.callback_.borrow_mut(), sense, running_time)
}

fn mip_interrupt(callback: &mut HighsCallback, sense: f64, running_time: f64) -> bool {
    callback.clear_highs_callback_output();
    let output = &mut callback.data_out;
    output.running_time = running_time;
    output.objective_function_value = f64::INFINITY;
    output.mip_node_count = 0;
    output.mip_total_lp_iterations = 0;
    output.mip_primal_bound = sense * f64::INFINITY;
    output.mip_dual_bound = sense * f64::NEG_INFINITY;
    output.mip_gap = f64::INFINITY;
    callback.callback_action(K_CALLBACK_MIP_INTERRUPT, b"MIP check limits")
}

fn finish_mip_before_search(
    solver: &mut HighsMipSolverObject, options: &mut HighsOptions,
    status: HighsModelStatus, empty_bound: f64, incumbent_tolerances: (f64, f64),
) -> HighsStatus {
    if solver.solution_.value_valid {
        let model = &*solver.lp_;
        let tolerance = options.mip_feasibility_tolerance;
        let domain = crate::mip::highs_domain::BoundHistory::new(
            model.col_lower_.clone(), model.col_upper_.clone(), &model.integrality_, tolerance,
        );
        let index = crate::mip::highs_lp_relaxation::LpResolveModel::new(model, &domain);
        if index.verify_original_point(&solver.solution_.col_value, incumbent_tolerances) {
            let call = finish_mip_with_optimum(model, options, solver.solution_, solver.highs_info_, &mut solver.model_status_);
            if call == HighsStatus::Error {
                return call;
            }
            #[cfg(feature = "structure-trace")]
            crate::study_trace::mip_event(|| crate::study_trace::Event::Incumbent {
                origin: "supplied_start", objective: solver.highs_info_.objective_function_value,
                point: &solver.solution_.col_value,
            });
            solver.highs_info_.mip_dual_bound = -(model.sense_ as i8 as f64) * f64::INFINITY;
            solver.highs_info_.mip_gap = f64::INFINITY;
            solver.model_status_ = match status {
                HighsModelStatus::Infeasible | HighsModelStatus::UnboundedOrInfeasible => HighsModelStatus::Unknown,
                _ => status,
            };
            return crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(solver.model_status_);
        }
    }
    finish_mip_without_point(solver, options, status, empty_bound, (0, 0))
}

fn finish_mip_without_point(
    solver: &mut HighsMipSolverObject,
    options: &mut HighsOptions,
    status: HighsModelStatus,
    minimization_bound: f64,
    (nodes, pivots): (i64, u64),
) -> HighsStatus {
    solver.solution_.clear();
    options.primal_feasibility_tolerance = options.mip_feasibility_tolerance;
    crate::lp_data::highs_solution::get_lp_kkt_failures(
        options, solver.lp_, solver.solution_, &HighsBasis::default(), solver.highs_info_, None, false,
    );
    let maximize = solver.lp_.sense_ == crate::lp_data::hconst::ObjSense::Maximize;
    let info = &mut solver.highs_info_;
    info.objective_function_value = f64::INFINITY;
    info.mip_dual_bound = if maximize { -minimization_bound } else { minimization_bound };
    info.mip_gap = if maximize { f64::NAN } else { f64::INFINITY };
    info.mip_node_count = nodes;
    info.simplex_iteration_count = HighsInt::try_from(pivots).unwrap_or(-1);
    info.primal_dual_integral = 0.0;
    info.valid = true;
    solver.model_status_ = status;
    crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(status)
}

fn finish_mip_with_optimum(
    model: &HighsLp,
    options: &mut HighsOptions,
    solution: &mut HighsSolution,
    info: &mut HighsInfo,
    status: &mut HighsModelStatus,
) -> HighsStatus {
    model.a_matrix_.product_quad(&mut solution.row_value, &solution.col_value, -1);
    let mut integrality_violation: f64 = 0.0;
    for (col, &value) in solution.col_value.iter().enumerate() {
        if model.integrality_[col] != HighsVarType::Continuous {
            integrality_violation =
                integrality_violation.max(crate::util::highs_utils::fractionality(value).0);
        }
    }
    let objective = crate::lp_data::highs_solution::compute_objective_value(model, solution);
    if !objective.is_finite()
        || !solution.col_value.iter().chain(&solution.row_value).all(|x| x.is_finite())
        || integrality_violation > options.mip_feasibility_tolerance
    {
        solution.clear();
        *status = HighsModelStatus::SolveError;
        return HighsStatus::Error;
    }
    solution.value_valid = true;
    options.primal_feasibility_tolerance = options.mip_feasibility_tolerance;
    // solveMip calls getLpKktFailures with its defaults: no residuals.
    crate::lp_data::highs_solution::get_lp_kkt_failures(
        options, model, solution, &HighsBasis::default(), info, None, false,
    );
    *status = HighsModelStatus::Optimal;
    let call_status = check_optimality("MIP", options, info, status);
    if call_status == HighsStatus::Error {
        solution.clear();
        return call_status;
    }
    info.objective_function_value = objective;
    info.mip_dual_bound = objective;
    info.mip_gap = 0.0;
    info.mip_node_count = 0;
    info.max_integrality_violation = integrality_violation;
    info.primal_dual_integral = 0.0;
    info.simplex_iteration_count = 0;
    info.valid = true;
    HighsStatus::Ok
}
