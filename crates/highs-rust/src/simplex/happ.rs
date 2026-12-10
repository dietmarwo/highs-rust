//! Port of `highs/simplex/HApp.h`: `solveLpSimplex`, the single method that
//! solves an LP with the simplex method, and `returnFromSolveLpSimplex`.
//! Without a scaled LP it solves the LP directly; with one it solves the
//! scaled LP, analyses the unscaled solution and, if that misses the
//! tolerances (or the strategy says so), solves the unscaled LP with the
//! scaled NLA.
//!
//! # Differences in form (not in behaviour)
//!
//! - The solver object is `HighsLpSolverObject` (borrows and shared
//!   handles, see its module).
//! - `HighsUndoStack` (Phase 8) saves three values here; they are restored
//!   from locals, which is what its `reset` does.
//! - The NLA's LP pointer: after `setNlaPointersForLpAndScale(incumbent_lp)`
//!   the original's NLA reads the incumbent LP. The port's NLA is given an
//!   LP per call, so the incumbent is passed to the one check that follows
//!   (`debugNlaCheckInvert`), and `HEkk::nla_lp_incumbent_` records the
//!   state for later callers (`debugRetainedDataOk`, `getRangingData`).
//! - H47: `HEkk::solve` is called here from a frame that earlier calls have
//!   written, so the solvers it builds find indeterminate values in their
//!   members without initialisers (in the gates' reference too: the shim
//!   cannot zero the stack between these calls). `solve_lp_simplex` sets
//!   `HEkk::solve_frame_indeterminate_` for its duration, and the dual
//!   simplex notes the one read of such a member that decides something
//!   (`dualInfeasCount`). The other members are only copied into the
//!   analysis.
//! - `returnFromSolveLpSimplex` dereferences the profiling pointer without
//!   a check (every caller in HiGHS sets it): a null pointer is a
//!   `cxx::ub` note here.

use crate::cxx::libm;
use crate::cxx::printf::Arg;
use crate::cxx::ub;
use crate::io::highs_io::{highs_log_dev, highs_log_user};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::simplex::hekk::HEkk;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::{consider_scaling, unscale_solution};
use crate::lp_data::highs_model_utils::{highs_status_from_highs_model_status, util_model_status_to_string};
use crate::lp_data::highs_solution::{form_simplex_lp_basis_and_factor, refine_basis, reset_model_status_and_highs_info_object};
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::hsimplex::{get_unscaled_infeasibilities, set_solution_status};
use crate::simplex::simplex_const::*;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::hf;

/// `returnFromSolveLpSimplex(solver_object, return_status)`.
pub fn return_from_solve_lp_simplex(solver_object: &mut HighsLpSolverObject, mut return_status: HighsStatus) -> HighsStatus {
    // Copy the simplex iteration count to highs_info_ from ekk_instance
    solver_object.highs_info_.simplex_iteration_count = solver_object.ekk_instance_.iteration_count_;
    // Stop whichever clock was running
    match &solver_object.profiling_ {
        Some(profiling) => {
            let mut profiling = profiling.borrow_mut();
            if profiling.sub_solver_ {
                let mut profiling_clock: HighsInt = -1;
                let thread_record = profiling.get_highs_profiling_record(K_CHOOSE_RECORD as HighsInt);
                let running = |k: i32| thread_record.start_time[k as usize].is_sign_negative();
                if running(K_SUB_SOLVER_DU_SIMPLEX_BASIS) {
                    profiling_clock = K_SUB_SOLVER_DU_SIMPLEX_BASIS as HighsInt;
                }
                if running(K_SUB_SOLVER_DU_SIMPLEX_NO_BASIS) {
                    profiling_clock = K_SUB_SOLVER_DU_SIMPLEX_NO_BASIS as HighsInt;
                }
                if running(K_SUB_SOLVER_PR_SIMPLEX_BASIS) {
                    profiling_clock = K_SUB_SOLVER_PR_SIMPLEX_BASIS as HighsInt;
                }
                if running(K_SUB_SOLVER_PR_SIMPLEX_NO_BASIS) {
                    profiling_clock = K_SUB_SOLVER_PR_SIMPLEX_NO_BASIS as HighsInt;
                }
                profiling.stop(profiling_clock);
            }
        }
        None => ub::note("returnFromSolveLpSimplex dereferences a null profiling pointer"),
    }
    // (The incumbent LP is neither moved nor scaled: asserted.)
    // Cannot expect any more with an error return, and safer to clear
    // HEkk than try to retain any data
    if return_status == HighsStatus::Error {
        solver_object.ekk_instance_.clear();
        return return_status;
    }
    // (There is an invert for the current LP and the NLA is set up:
    // asserted.)
    // Set the simplex NLA scaling
    let incumbent_lp = &*solver_object.lp_;
    let ekk_instance = &mut *solver_object.ekk_instance_;
    ekk_instance.set_nla_pointers_for_lp_and_scale_with(incumbent_lp);
    let alt_debug_level: HighsInt = -1;
    if ekk_instance.debug_nla_check_invert_on(incumbent_lp, "HApp: returnFromSolveLpSimplex", alt_debug_level) == HighsDebugStatus::Error {
        let options = solver_object.options_.borrow();
        highs_log_user(&options.log_options, HighsLogType::Error, "Error in basis matrix inverse after solving the LP\n", &[]);
        return_status = HighsStatus::Error;
    }
    if solver_object.model_status_ == HighsModelStatus::Optimal {
        solver_object.highs_info_.num_complementarity_violations = 0;
        solver_object.highs_info_.max_complementarity_violation = 0.0;
    }
    return_status
}

/// Restore the unscaled incumbent. The retained buffer contains only
/// coefficients, since bounds and costs are allowed to change every solve.
fn restore_incumbent(lp: &mut HighsLp, ekk: &mut HEkk, original: &mut Option<Vec<f64>>) {
    if let Some(original) = original.take() {
        ekk.node_scaled_coefficients = std::mem::replace(&mut ekk.lp_.a_matrix_.value_, original);
        *lp = ekk.lp_.move_out();
        lp.unscale_bounds_and_costs();
        lp.is_scaled_ = false;
    } else {
        lp.move_back_lp_and_unapply_scaling(&mut ekk.lp_);
    }
}

/// `solveLpSimplex(solver_object)`.
pub fn solve_lp_simplex(solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    // (Port only, H47: see the module comment.)
    solver_object.ekk_instance_.solve_frame_indeterminate_ = true;
    let return_status = solve_lp_simplex_body(solver_object);
    solver_object.ekk_instance_.solve_frame_indeterminate_ = false;
    return_status
}

/// `options.log_options` of the solver object, for a log call.
macro_rules! log_options {
    ($so:expr) => {
        &$so.options_.borrow().log_options
    };
}

// The original's initial values of the locals are kept, also where every
// path overwrites them.
#[allow(unused_assignments)]
fn solve_lp_simplex_body(solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    let mut return_status = HighsStatus::Ok;
    let mut scaled_model_status = HighsModelStatus::Unknown;

    // Check that any retained Ekk data - basis and NLA - are OK on entry
    let retained_ekk_data_ok = solver_object.ekk_instance_.debug_retained_data_ok(solver_object.lp_) != HighsDebugStatus::LogicalError;
    if !retained_ekk_data_ok {
        highs_log_user(log_options!(solver_object), HighsLogType::Error, "solveLpSimplex: Retained Ekk data not OK on entry\n", &[]);
        return_status = HighsStatus::Error;
    }
    if let Some(profiling) = &solver_object.profiling_ {
        let simplex_strategy = solver_object.options_.borrow().simplex_strategy;
        let profiling_clock = if simplex_strategy == K_SIMPLEX_STRATEGY_PRIMAL {
            if solver_object.basis_.valid {
                K_SUB_SOLVER_PR_SIMPLEX_BASIS
            } else {
                K_SUB_SOLVER_PR_SIMPLEX_NO_BASIS
            }
        } else if solver_object.basis_.valid {
            K_SUB_SOLVER_DU_SIMPLEX_BASIS
        } else {
            K_SUB_SOLVER_DU_SIMPLEX_NO_BASIS
        };
        profiling.borrow_mut().start(profiling_clock as HighsInt, false);
    }
    // Copy the simplex iteration count from highs_info_ to ekk_instance, just
    // for convenience
    solver_object.ekk_instance_.iteration_count_ = solver_object.highs_info_.simplex_iteration_count;

    // Reset the model status and HighsInfo values in case of premature
    // return
    reset_model_status_and_highs_info_object(solver_object);

    // Initialise the simplex stats
    solver_object.ekk_instance_.initialise_simplex_stats();

    // Assumes that the LP has a positive number of rows, since
    // unconstrained LPs should be solved in solveLp
    let positive_num_row = solver_object.lp_.num_row_ > 0;
    if !positive_num_row {
        highs_log_user(
            log_options!(solver_object),
            HighsLogType::Error,
            &hf("solveLpSimplex called for LP with non-positive (%{H}) number of constraints\n"),
            &[Arg::I(solver_object.lp_.num_row_ as i64)],
        );
        return return_from_solve_lp_simplex(solver_object, HighsStatus::Error);
    }
    // On entry to solveLpSimplex, the incumbent LP is assumed to be
    // unscaled and not moved (asserted).
    //
    // Consider scaling the LP - either with any existing scaling, or by
    // considering computing scaling factors if there are none - and then
    // move to EKK
    let mut original_coefficients = None;
    {
        let options = solver_object.options_.borrow();
        let lp = &mut *solver_object.lp_;
        let ekk = &mut *solver_object.ekk_instance_;
        // A valid incumbent basis rules out dualizing or permuting the
        // matrix between the two swaps. Matrix edits invalidate the cache.
        let cacheable = ekk.node_reoptimization && solver_object.basis_.valid
            && lp.a_matrix_.value_.len() <= 100_000 && options.highs_analysis_level == 0;
        if cacheable && !ekk.node_scaled_coefficients.is_empty() && lp.scale_.has_scaling {
            let scaled = std::mem::take(&mut ekk.node_scaled_coefficients);
            original_coefficients = Some(std::mem::replace(&mut lp.a_matrix_.value_, scaled));
            lp.scale_bounds_and_costs();
            lp.is_scaled_ = true;
        } else {
            consider_scaling(&options, lp);
            if cacheable && lp.is_scaled_ {
                ekk.node_scaled_coefficients.clone_from(&lp.a_matrix_.value_);
            }
        }
    }
    //
    let _was_scaled = solver_object.lp_.is_scaled_;
    if !solver_object.ekk_instance_.status_.has_basis && !solver_object.basis_.valid && solver_object.basis_.useful {
        // There is no simplex basis, but there is a useful HiGHS basis that
        // is not validated (its dimensions are asserted)
        let return_status = form_simplex_lp_basis_and_factor(solver_object, false);
        if return_status != HighsStatus::Ok {
            return return_from_solve_lp_simplex(solver_object, HighsStatus::Error);
        }
        // formSimplexLpBasisAndFactor may introduce variables with
        // HighsBasisStatus::kNonbasic, so refine it
        refine_basis(solver_object.lp_, solver_object.solution_, solver_object.basis_);
        solver_object.basis_.valid = true;
    }
    // (Scaling has not been removed: asserted.)
    //
    // Move the LP to EKK, updating other EKK pointers and any simplex NLA
    // pointers, since they may have moved if the LP has been modified
    solver_object.move_lp_to_ekk();
    if !solver_object.ekk_instance_.status_.has_basis {
        // There is no simplex basis, so use any HiGHS basis
        if solver_object.basis_.valid {
            let call_status = solver_object.ekk_instance_.set_basis_from(solver_object.basis_);
            if call_status == HighsStatus::Error {
                restore_incumbent(solver_object.lp_, solver_object.ekk_instance_, &mut original_coefficients);
                return return_from_solve_lp_simplex(solver_object, call_status);
            }
        } else {
            // Starting from a logical basis, so consider dualizing and/or
            // permuting the LP
            let (dualize_strategy, permute_strategy) = {
                let options = solver_object.options_.borrow();
                (options.simplex_dualize_strategy, options.simplex_permute_strategy)
            };
            if dualize_strategy == K_HIGHS_OPTION_CHOOSE as HighsInt || dualize_strategy == K_HIGHS_OPTION_ON as HighsInt {
                // Dualize unless we choose not to
                let mut dualize_lp = true;
                if dualize_strategy == K_HIGHS_OPTION_CHOOSE as HighsInt {
                    // (The incumbent LP has been moved: its dimensions are
                    // kept.)
                    let incumbent_lp = &*solver_object.lp_;
                    if incumbent_lp.num_row_ < 10 * incumbent_lp.num_col_ {
                        dualize_lp = false;
                    }
                }
                if dualize_lp {
                    solver_object.ekk_instance_.dualize();
                }
            }
            if permute_strategy == K_HIGHS_OPTION_CHOOSE as HighsInt || permute_strategy == K_HIGHS_OPTION_ON as HighsInt {
                // Permute the LP
                solver_object.ekk_instance_.permute();
            }
        }
    }
    // These local illegal values are over-written with correct values if
    // the scaled LP is solved in order to take correct algorithmic
    // decisions if the unscaled LP is solved later
    let mut num_unscaled_primal_infeasibilities: HighsInt = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
    let mut num_unscaled_dual_infeasibilities: HighsInt = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
    // Record whether the unscaled LP is to be solved, and has been solved.
    // It's not solved if it's proved to be infeasible using the ray from the
    // scaled LP, in which case the solution (FWIW) and basis are taken from
    // the unscaled solution of the scaled LP.
    let mut solve_unscaled_lp = false;
    let mut solved_unscaled_lp = false;
    if !solver_object.lp_.scale_.has_scaling {
        //
        // Solve the unscaled LP with unscaled NLA
        //
        solve_unscaled_lp = true;
        return_status = solver_object.ekk_instance_.solve(false);
        solved_unscaled_lp = true;
        solver_object.ekk_instance_.unpermute();
        solver_object.ekk_instance_.undualize();
        // (Neither permuted nor dualized: asserted.)
        let cost_scale_factor_option = solver_object.options_.borrow().cost_scale_factor;
        if cost_scale_factor_option != 0 {
            let cost_scale_factor = libm::pow(2.0, -(cost_scale_factor_option as f64));
            highs_log_dev(
                log_options!(solver_object),
                HighsLogType::Info,
                "Objective = %11.4g\n",
                &[Arg::F(cost_scale_factor * solver_object.ekk_instance_.info_.dual_objective_value)],
            );
            solver_object.ekk_instance_.model_status_ = HighsModelStatus::Notset;
            return_status = HighsStatus::Error;
        }
        //
    } else {
        // Indicate that there is no (current) need to refine the solution by
        // solving the unscaled LP with scaled NLA
        let mut refine_solution = false;
        let unscaled_solution_strategy = solver_object.options_.borrow().simplex_unscaled_solution_strategy;
        if unscaled_solution_strategy == K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_NONE
            || unscaled_solution_strategy == K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_REFINE
        {
            // (The incumbent LP has scaling and is scaled: asserted.)
            //
            // Solve the scaled LP!
            //
            return_status = solver_object.ekk_instance_.solve(false);
            solver_object.ekk_instance_.unpermute();
            solver_object.ekk_instance_.undualize();
            // (Neither permuted nor dualized: asserted.)
            //
            let cost_scale_factor_option = solver_object.options_.borrow().cost_scale_factor;
            if cost_scale_factor_option != 0 {
                let cost_scale_factor = libm::pow(2.0, -(cost_scale_factor_option as f64));
                highs_log_dev(
                    log_options!(solver_object),
                    HighsLogType::Info,
                    "Objective = %11.4g\n",
                    &[Arg::F(cost_scale_factor * solver_object.ekk_instance_.info_.dual_objective_value)],
                );
                solver_object.ekk_instance_.model_status_ = HighsModelStatus::Notset;
                return_status = HighsStatus::Error;
            }
            if return_status == HighsStatus::Error {
                restore_incumbent(solver_object.lp_, solver_object.ekk_instance_, &mut original_coefficients);
                return return_from_solve_lp_simplex(solver_object, return_status);
            }
            // Copy solution data from the EKK instance
            {
                let ekk_instance = &mut *solver_object.ekk_instance_;
                let highs_info = &mut *solver_object.highs_info_;
                scaled_model_status = ekk_instance.model_status_;
                highs_info.objective_function_value = ekk_instance.info_.primal_objective_value;
                highs_info.simplex_iteration_count = ekk_instance.iteration_count_;
                ekk_instance.get_solution_into(solver_object.solution_);
                ekk_instance.get_highs_basis_into(&ekk_instance.lp_, solver_object.basis_);
                // (The basis is valid: asserted.)
                highs_info.basis_validity = K_BASIS_VALIDITY_VALID as HighsInt;
                restore_incumbent(solver_object.lp_, ekk_instance, &mut original_coefficients);
                // Now that the incumbent LP is unscaled, to use the simplex
                // NLA requires scaling to be applied
                ekk_instance.set_nla_pointers_for_lp_and_scale_with(solver_object.lp_);
                unscale_solution(solver_object.solution_, &solver_object.lp_.scale_);
                // Determine whether the unscaled LP has been solved
                let options = solver_object.options_.borrow();
                get_unscaled_infeasibilities(&options, &solver_object.lp_.scale_, &ekk_instance.basis_, &ekk_instance.info_, highs_info);
            }
            let highs_info = &*solver_object.highs_info_;
            num_unscaled_primal_infeasibilities = highs_info.num_primal_infeasibilities;
            num_unscaled_dual_infeasibilities = highs_info.num_dual_infeasibilities;
            // Determine whether the unscaled solution has infeasibilities
            // after the scaled LP has been solved to optimality
            let scaled_optimality_but_unscaled_infeasibilities = scaled_model_status == HighsModelStatus::Optimal
                && (num_unscaled_primal_infeasibilities != 0 || num_unscaled_dual_infeasibilities != 0);
            // Determine whether the unscaled solution has primal
            // infeasibilities after the scaled LP has been solved to the
            // objective target
            let scaled_objective_target_but_unscaled_primal_infeasibilities =
                scaled_model_status == HighsModelStatus::ObjectiveTarget && highs_info.num_primal_infeasibilities > 0;
            // Determine whether the unscaled solution has dual
            // infeasibilities after the scaled LP has been solved to the
            // objective bound
            let scaled_objective_bound_but_unscaled_dual_infeasibilities =
                scaled_model_status == HighsModelStatus::ObjectiveBound && highs_info.num_dual_infeasibilities > 0;
            if scaled_optimality_but_unscaled_infeasibilities
                || scaled_objective_target_but_unscaled_primal_infeasibilities
                || scaled_objective_bound_but_unscaled_dual_infeasibilities
            {
                highs_log_dev(
                    log_options!(solver_object),
                    HighsLogType::Info,
                    &hf("After unscaling with status %s, have num/max/sum primal (%{H}/%g/%g) and dual (%{H}/%g/%g) unscaled infeasibilities\n"),
                    &[
                        Arg::S(util_model_status_to_string(scaled_model_status).as_bytes()),
                        Arg::I(highs_info.num_primal_infeasibilities as i64),
                        Arg::F(highs_info.max_primal_infeasibility),
                        Arg::F(highs_info.sum_primal_infeasibilities),
                        Arg::I(highs_info.num_dual_infeasibilities as i64),
                        Arg::F(highs_info.max_dual_infeasibility),
                        Arg::F(highs_info.sum_dual_infeasibilities),
                    ],
                );
            }
            // Determine whether refinement will take place
            refine_solution = unscaled_solution_strategy == K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_REFINE
                && (scaled_optimality_but_unscaled_infeasibilities
                    || scaled_model_status == HighsModelStatus::Infeasible
                    || scaled_model_status == HighsModelStatus::UnboundedOrInfeasible
                    || scaled_model_status == HighsModelStatus::Unbounded
                    || scaled_objective_bound_but_unscaled_dual_infeasibilities
                    || scaled_objective_target_but_unscaled_primal_infeasibilities
                    || scaled_model_status == HighsModelStatus::Unknown);
            // Handle the case when refinement will not take place
            if !refine_solution {
                solver_object.model_status_ = scaled_model_status;
                return_status = highs_status_from_highs_model_status(solver_object.model_status_);
                return return_from_solve_lp_simplex(solver_object, return_status);
            }
        } else {
            // LP is scaled, but simplex_unscaled_solution_strategy is
            // kSimplexUnscaledSolutionStrategyDirect, so have to move back
            // the LP and unscale it
            //
            // (Port only. A dualized LP is moved back as the incumbent here
            // (H52); its scale factors are the primal's, so unapplyScale
            // reads past them when the dual has more columns.)
            let ekk_lp = &solver_object.ekk_instance_.lp_;
            if ekk_lp.is_scaled_ && (ekk_lp.scale_.col.len() < ekk_lp.num_col_ as usize || ekk_lp.scale_.row.len() < ekk_lp.num_row_ as usize) {
                ub::note("H52: solveLpSimplex moves back the dual LP and unscales it with the primal's scale factors");
            }
            restore_incumbent(solver_object.lp_, solver_object.ekk_instance_, &mut original_coefficients);
        }
        // (The strategy is direct or the solution is refined: asserted.)
        let _ = refine_solution;
        // Solve the unscaled LP using scaled NLA. This requires pointers of a
        // scaled matrix to be passed to the HFactor instance. Use the
        // incumbent LP for this.
        //
        // (The incumbent LP has been moved back and is unscaled: asserted.)
        // Move the incumbent LP
        solver_object.move_lp_to_ekk();
        // If refining after proving primal infeasibility of the scaled LP,
        // see whether the proof still holds for the unscaled LP. If it
        // does, then there's no need to solve the unscaled LP
        solve_unscaled_lp = true;
        // (A dual exit with an infeasible model has a dual ray: asserted.)
        if scaled_model_status == HighsModelStatus::Infeasible && solver_object.ekk_instance_.dual_ray_record_.index != K_NO_RAY_INDEX {
            solver_object.ekk_instance_.set_nla_pointers_for_lp_and_scale();
            if solver_object.ekk_instance_.proof_of_primal_infeasibility() {
                solve_unscaled_lp = false;
            }
        }
        if solve_unscaled_lp {
            // Save options/strategies that may be changed (HighsUndoStack)
            let (saved_simplex_strategy, saved_cost_perturbation_multiplier) = {
                let options = solver_object.options_.borrow();
                (options.simplex_strategy, options.dual_simplex_cost_perturbation_multiplier)
            };
            let saved_dual_edge_weight_strategy = solver_object.ekk_instance_.info_.dual_edge_weight_strategy;
            // #1865 exposed that this should not be
            // HighsModelStatus::kObjectiveBound, but
            // HighsModelStatus::kObjectiveTarget, since if the latter is the
            // model status for the scaled LP, any primal infeasibilities
            // should be small, but must be cleaned up before (hopefully) a
            // few phase 2 primal simplex iterations are required to attain
            // the target for the unscaled LP
            //
            // In #1865, phase 2 primal simplex was forced with large primal
            // infeasibilities
            if num_unscaled_primal_infeasibilities == 0 || scaled_model_status == HighsModelStatus::ObjectiveTarget {
                // Only dual infeasibilities, or objective target reached (in
                // primal phase 2) - so primal infeasibilities should be small
                // - so use primal simplex phase 2
                solver_object.options_.borrow_mut().simplex_strategy = K_SIMPLEX_STRATEGY_PRIMAL;
                if scaled_model_status == HighsModelStatus::ObjectiveTarget {
                    let ekk_instance = &*solver_object.ekk_instance_;
                    highs_log_dev(
                        log_options!(solver_object),
                        HighsLogType::Info,
                        "solveLpSimplex: Calling primal simplex after scaled_model_status == HighsModelStatus::kObjectiveTarget: solve = %d; tick = %d; iter = %d\n",
                        &[
                            Arg::I(ekk_instance.debug_solve_call_num_ as i32 as i64),
                            Arg::I(ekk_instance.debug_initial_build_synthetic_tick_ as i32 as i64),
                            Arg::I(ekk_instance.iteration_count_ as i32 as i64),
                        ],
                    );
                }
            } else {
                // There are unscaled primal infeasibilities, so use dual
                // simplex
                let simplex_strategy = solver_object.options_.borrow().simplex_strategy;
                if simplex_strategy != K_SIMPLEX_STRATEGY_DUAL {
                    let ekk_instance = &*solver_object.ekk_instance_;
                    highs_log_dev(
                        log_options!(solver_object),
                        HighsLogType::Info,
                        "Forcing change from %s to %s\n",
                        &[
                            Arg::S(ekk_instance.simplex_strategy_to_string(simplex_strategy).as_bytes()),
                            Arg::S(ekk_instance.simplex_strategy_to_string(K_SIMPLEX_STRATEGY_DUAL).as_bytes()),
                        ],
                    );
                }
                solver_object.options_.borrow_mut().simplex_strategy = K_SIMPLEX_STRATEGY_DUAL;
                // Using dual simplex, so force Devex if starting from an
                // advanced basis with no steepest edge weights
                let status = &solver_object.ekk_instance_.status_;
                if (status.has_basis || solver_object.basis_.valid) && !status.has_dual_steepest_edge_weights {
                    solver_object.ekk_instance_.info_.dual_edge_weight_strategy = K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DEVEX;
                }
            }
            //
            // Solve the unscaled LP with scaled NLA
            //
            // Force the simplex solver to start in phase 1 if solving the LP
            // directly as unscaled, or using primal simplex to clean up small
            // dual infeasibilities after the scaled LP yielded model status
            // HighsModelStatus::kObjectiveTarget. Otherwise force the simplex
            // solver to start in phase 2
            //
            let force_phase2 = (unscaled_solution_strategy != K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_DIRECT)
                && (scaled_model_status != HighsModelStatus::ObjectiveTarget);
            return_status = solver_object.ekk_instance_.solve(force_phase2);
            solved_unscaled_lp = true;
            if scaled_model_status != HighsModelStatus::ObjectiveBound
                && solver_object.ekk_instance_.model_status_ == HighsModelStatus::ObjectiveBound
            {
                // it may happen that the unscaled LP detected status
                // kObjectiveBound for the first time in which case we again
                // call solve with primal simplex if not dual feasible
                let objective_bound_refinement = solver_object.ekk_instance_.info_.num_dual_infeasibilities > 0;
                if objective_bound_refinement {
                    solver_object.options_.borrow_mut().simplex_strategy = K_SIMPLEX_STRATEGY_PRIMAL;
                    return_status = solver_object.ekk_instance_.solve(force_phase2);
                }
            }
            // Restore the options/strategies that may have been changed
            {
                let mut options = solver_object.options_.borrow_mut();
                options.simplex_strategy = saved_simplex_strategy;
                options.dual_simplex_cost_perturbation_multiplier = saved_cost_perturbation_multiplier;
            }
            solver_object.ekk_instance_.info_.dual_edge_weight_strategy = saved_dual_edge_weight_strategy;
        }
    }
    if solved_unscaled_lp {
        // Copy solution data from the EKK istance
        let ekk_instance = &mut *solver_object.ekk_instance_;
        let highs_info = &mut *solver_object.highs_info_;
        scaled_model_status = ekk_instance.model_status_;
        highs_info.objective_function_value = ekk_instance.info_.primal_objective_value;
        highs_info.simplex_iteration_count = ekk_instance.iteration_count_;
        ekk_instance.get_solution_into(solver_object.solution_);
        ekk_instance.get_highs_basis_into(&ekk_instance.lp_, solver_object.basis_);
        // (The basis is valid: asserted.)
        highs_info.basis_validity = K_BASIS_VALIDITY_VALID as HighsInt;
    }
    // Move the incumbent LP back from Ekk
    *solver_object.lp_ = solver_object.ekk_instance_.lp_.move_out();
    solver_object.lp_.is_moved_ = false;
    solver_object.ekk_instance_.set_nla_pointers_for_lp_and_scale_with(solver_object.lp_);
    if return_status == HighsStatus::Error {
        // Error return, so make sure that the unscaled and scaled model
        // status values are the same, and that they correspond to an error
        // return
        solver_object.model_status_ = scaled_model_status;
        // (The status is an error: asserted.)
        let _ = highs_status_from_highs_model_status(solver_object.model_status_);
        return return_from_solve_lp_simplex(solver_object, HighsStatus::Error);
    }
    if solved_unscaled_lp {
        // The unscaled LP has been solved - either directly, or because
        // there was no scaling. Copy values into HighsInfo from solving the
        // scaled LP.
        let ekk_info = &solver_object.ekk_instance_.info_;
        let highs_info = &mut *solver_object.highs_info_;
        highs_info.num_primal_infeasibilities = ekk_info.num_primal_infeasibilities;
        highs_info.max_primal_infeasibility = ekk_info.max_primal_infeasibility;
        highs_info.sum_primal_infeasibilities = ekk_info.sum_primal_infeasibilities;
        highs_info.num_dual_infeasibilities = ekk_info.num_dual_infeasibilities;
        highs_info.max_dual_infeasibility = ekk_info.max_dual_infeasibility;
        highs_info.sum_dual_infeasibilities = ekk_info.sum_dual_infeasibilities;
    } else {
        // The unscaled LP has not been solved because the scaled LP was
        // infeasible and the proof of infeasibility held for the unscaled
        // LP. Hence the values in HighsInfo that are set (above) by the call
        // to getUnscaledInfeasibilities are correct (asserted).
        let _ = solve_unscaled_lp;
    }
    set_solution_status(solver_object.highs_info_);
    solver_object.model_status_ = scaled_model_status;
    return_status = highs_status_from_highs_model_status(solver_object.model_status_);
    return_from_solve_lp_simplex(solver_object, return_status)
}
