//! Port of `simplex/HEkkDual.cpp` and `HEkkDual.h`: the dual simplex solver.
//! The PAMI iteration (`HEkkDualMulti.cpp`) is in `hekk_dual_multi.rs`.
//!
//! # Differences in form (not in behaviour)
//!
//! - The original holds a reference to the `HEkk` instance and pointers into
//!   its arrays; the port holds `&mut HEkk` and reads the arrays directly.
//! - Where a method takes an `HVector*` that is one of the solver's own
//!   vectors (`row_ep`, `col_DSE`, a PAMI choice's `row_ep`), the port takes
//!   a selector and moves the vector out for the call.
//! - **Tasks run in the reference's order.** With one thread,
//!   `highs::parallel::spawn` defers a task until the matching `sync`, which
//!   runs the most recent task first, and `for_each` runs its chunks in
//!   ascending order. The port runs the same work in that order (R11).
//! - **Members without initialisers** (H47). `row_out`, `variable_out`,
//!   `variable_in`, the steps and pivots, `numericalTrouble` and
//!   `dualInfeasCount` have none; the first rebuild report copies the step
//!   and pivot values into the analysis before an iteration sets them, and
//!   `solve` reads `dualInfeasCount` without setting it when the duals are
//!   feasible and the solution is near-optimal. The port starts them at
//!   zero; the gate's shim zeroes the stack where the original builds its
//!   solver.

use crate::cxx::printf::Arg;
use crate::cxx::{max, min};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::hconst::*;
use crate::lp_data::highs_lp_utils::is_less_infeasible_dse_candidate;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::simplex::hekk::{h47, u, HEkk};
use crate::simplex::hekk_dual_rhs::HEkkDualRHS;
use crate::simplex::hekk_dual_row::HEkkDualRow;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::hfactor_const::K_NUMERICAL_TROUBLE_TOLERANCE;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_sparse_matrix::{HighsSparseMatrix, K_DEBUG_REPORT_OFF, K_HYPER_PRICE_DENSITY};
use crate::util::highs_utils::highs_is_infinity;
use crate::util::hvector::HVector;

/// `kHighsSlicedLimit`.
pub const K_HIGHS_SLICED_LIMIT: HighsInt = K_SIMPLEX_CONCURRENCY_LIMIT;

/// Multiple CHUZR data (`MChoice`).
#[derive(Clone, Debug, Default)]
pub struct MChoice {
    pub row_out: HighsInt,
    pub base_value: f64,
    pub base_lower: f64,
    pub base_upper: f64,
    pub infeas_value: f64,
    pub infeas_ed_wt: f64,
    pub infeas_limit: f64,
    pub row_ep: HVector,
    pub col_aq: HVector,
    pub col_bfrt: HVector,
}

/// Multiple minor iteration data (`MFinish`). The original's `row_ep`,
/// `col_aq` and `col_BFRT` point into one `MChoice`; `choice` is its index.
#[derive(Clone, Debug, Default)]
pub struct MFinish {
    pub move_in: i8,
    pub shift_out: f64,
    pub flip_list: Vec<HighsInt>,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub variable_in: HighsInt,
    pub alpha_row: f64,
    pub theta_primal: f64,
    pub basic_bound: f64,
    pub basic_value: f64,
    pub ed_wt: f64,
    pub choice: usize,
}

/// Which of the solver's vectors a method works on (the original passes a
/// pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecSel {
    RowEp,
    ColDse,
    /// The `row_ep` of a PAMI choice.
    ChoiceRowEp(usize),
}

pub struct HEkkDual<'a> {
    pub ekk: &'a mut HEkk,
    pub algorithm: SimplexAlgorithm,
    pub num_devex_iterations: HighsInt,
    pub new_devex_framework: bool,
    pub minor_new_devex_framework: bool,
    pub solver_num_row: HighsInt,
    pub solver_num_col: HighsInt,
    pub solver_num_tot: HighsInt,
    pub inv_solver_num_row: f64,
    pub initial_basis_is_logical_: bool,
    pub edge_weight_mode: EdgeWeightMode,
    pub allow_dual_steepest_edge_to_devex_switch: bool,
    pub tp: f64,
    pub td: f64,
    pub objective_bound_: f64,
    pub force_phase2: bool,
    pub solve_phase: HighsInt,
    pub rebuild_reason: HighsInt,
    pub num_exact_objective_bound_call_: HighsInt,
    pub row_ep: HVector,
    pub row_ap: HVector,
    pub col_aq: HVector,
    pub col_bfrt: HVector,
    pub col_dse: HVector,
    pub dev_row_ep: HVector,
    pub dev_col_dse: HVector,
    pub dual_row: HEkkDualRow,
    pub dual_infeas_count: HighsInt,
    pub dual_rhs: HEkkDualRHS,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub move_out: HighsInt,
    pub variable_in: HighsInt,
    pub delta_primal: f64,
    pub theta_dual: f64,
    pub theta_primal: f64,
    pub alpha_col: f64,
    pub alpha_row: f64,
    pub numerical_trouble: f64,
    pub computed_edge_weight: f64,
    pub check_invert_condition: bool,
    pub slice_num: HighsInt,
    pub slice_price: HighsInt,
    pub slice_start: Vec<HighsInt>,
    pub slice_a_matrix: Vec<HighsSparseMatrix>,
    pub slice_ar_matrix: Vec<HighsSparseMatrix>,
    pub slice_row_ap: Vec<HVector>,
    pub slice_dual_row: Vec<HEkkDualRow>,
    pub multi_num: HighsInt,
    pub multi_chosen: HighsInt,
    pub multi_i_choice: HighsInt,
    pub multi_n_finish: HighsInt,
    pub multi_iteration: HighsInt,
    pub multi_choose_again: HighsInt,
    /// Port only (H47): `multi_chooseAgain` has no initialiser; whether it
    /// has been set in this solver (a read before that is noted where the
    /// frame is indeterminate, see `note_multi_choose_again`).
    pub(crate) multi_choose_again_set: bool,
    pub multi_choice: Vec<MChoice>,
    pub multi_finish: Vec<MFinish>,
    /// Port only: the highest iteration count of the solver's loops, and
    /// the passes since it was reached (see `stalled`).
    reuse_workspace: bool,
    prepared_duals: bool,
    prepared_first_rebuild: bool,
    stall_iteration: HighsInt,
    stall_passes: u32,
    /// Port only (H47): built while another solver's `solve` runs (the
    /// primal's cleanup, in its frame, where the original's members without
    /// initialisers hold what earlier calls left); and the `h47` bits of
    /// those members set so far.
    pub(crate) nested: bool,
    pub(crate) set: u32,
}

/// Passes of the solver's loops without an iteration after which the
/// solve is taken not to end (H48).
const K_STALL_PASS_LIMIT: u32 = 10_000;

impl Drop for HEkkDual<'_> {
    fn drop(&mut self) {
        if self.reuse_workspace {
            self.ekk.dual_workspace = [
                std::mem::take(&mut self.row_ep),
                std::mem::take(&mut self.row_ap),
                std::mem::take(&mut self.col_aq),
                std::mem::take(&mut self.col_bfrt),
                std::mem::take(&mut self.col_dse),
                std::mem::take(&mut self.dev_row_ep),
                std::mem::take(&mut self.dev_col_dse),
            ];
            self.ekk.dual_pricing_workspace = (
                HEkkDualRow {
                    pack_index: std::mem::take(&mut self.dual_row.pack_index),
                    pack_value: std::mem::take(&mut self.dual_row.pack_value),
                    work_data: std::mem::take(&mut self.dual_row.work_data),
                    work_group: std::mem::take(&mut self.dual_row.work_group),
                    ..HEkkDualRow::default()
                },
                HEkkDualRHS {
                    work_mark: std::mem::take(&mut self.dual_rhs.work_mark),
                    work_index: std::mem::take(&mut self.dual_rhs.work_index),
                    work_infeasibility: std::mem::take(&mut self.dual_rhs.work_infeasibility),
                    ..HEkkDualRHS::default()
                },
            );
            self.ekk.dual_pricing_workspace.0.work_group.clear();
        }
    }
}

impl<'a> HEkkDual<'a> {
    /// The constructor `HEkkDual(simplex)`.
    pub fn new(ekk: &'a mut HEkk) -> Self {
        let nested = ekk.solver_depth_ > 0;
        let reuse_workspace = ekk.node_reoptimization && !nested
            && ekk.info_.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_PLAIN;
        let limit = if reuse_workspace { 0 } else { u(K_HIGHS_SLICED_LIMIT) };
        let [row_ep, row_ap, col_aq, col_bfrt, col_dse, dev_row_ep, dev_col_dse] = if reuse_workspace {
            std::mem::take(&mut ekk.dual_workspace)
        } else {
            Default::default()
        };
        let (dual_row, dual_rhs) = if reuse_workspace {
            std::mem::take(&mut ekk.dual_pricing_workspace)
        } else {
            Default::default()
        };
        let mut d = HEkkDual {
            ekk,
            algorithm: SimplexAlgorithm::Dual,
            num_devex_iterations: 0,
            new_devex_framework: false,
            minor_new_devex_framework: false,
            solver_num_row: 0,
            solver_num_col: 0,
            solver_num_tot: 0,
            inv_solver_num_row: 0.0,
            initial_basis_is_logical_: false,
            edge_weight_mode: EdgeWeightMode::Dantzig,
            allow_dual_steepest_edge_to_devex_switch: false,
            tp: 0.0,
            td: 0.0,
            objective_bound_: 0.0,
            force_phase2: false,
            solve_phase: 0,
            rebuild_reason: 0,
            num_exact_objective_bound_call_: 0,
            row_ep,
            row_ap,
            col_aq,
            col_bfrt,
            col_dse,
            dev_row_ep,
            dev_col_dse,
            dual_row,
            dual_infeas_count: 0,
            dual_rhs,
            row_out: 0,
            variable_out: 0,
            move_out: 0,
            variable_in: 0,
            delta_primal: 0.0,
            theta_dual: 0.0,
            theta_primal: 0.0,
            alpha_col: 0.0,
            alpha_row: 0.0,
            numerical_trouble: 0.0,
            computed_edge_weight: 0.0,
            check_invert_condition: false,
            slice_num: 0,
            slice_price: 0,
            slice_start: vec![0; limit + 1],
            slice_a_matrix: vec![HighsSparseMatrix::default(); limit],
            slice_ar_matrix: vec![HighsSparseMatrix::default(); limit],
            slice_row_ap: vec![HVector::default(); limit],
            slice_dual_row: Vec::new(),
            multi_num: 0,
            multi_chosen: 0,
            multi_i_choice: 0,
            multi_n_finish: 0,
            multi_iteration: 0,
            multi_choose_again: 0,
            multi_choose_again_set: false,
            multi_choice: vec![MChoice::default(); limit],
            multi_finish: vec![MFinish::default(); limit],
            reuse_workspace,
            prepared_duals: reuse_workspace,
            prepared_first_rebuild: false,
            stall_iteration: 0,
            stall_passes: 0,
            nested,
            set: 0,
        };
        d.stall_iteration = d.ekk.iteration_count_;
        d.initialise_instance();
        if d.ekk.info_.simplex_strategy != K_SIMPLEX_STRATEGY_DUAL_PLAIN {
            d.initialise_instance_parallel();
        }
        d
    }

    fn log_dev(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        self.ekk.log_dev(t, format, args);
    }

    fn log_user(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        self.ekk.log_user(t, format, args);
    }

    fn timer_start(&self, clock: HighsInt) {
        self.ekk.analysis_.simplex_timer_start(clock, 0);
    }

    fn timer_stop(&self, clock: HighsInt) {
        self.ekk.analysis_.simplex_timer_stop(clock, 0);
    }

    fn summary_data(&self) -> bool {
        self.ekk.analysis_.analyse_simplex_summary_data
    }

    /// Moves the selected vector out (see the module comment).
    pub(crate) fn take_vec(&mut self, sel: VecSel) -> HVector {
        match sel {
            VecSel::RowEp => std::mem::take(&mut self.row_ep),
            VecSel::ColDse => std::mem::take(&mut self.col_dse),
            VecSel::ChoiceRowEp(k) => std::mem::take(&mut self.multi_choice[k].row_ep),
        }
    }

    pub(crate) fn put_vec(&mut self, sel: VecSel, v: HVector) {
        match sel {
            VecSel::RowEp => self.row_ep = v,
            VecSel::ColDse => self.col_dse = v,
            VecSel::ChoiceRowEp(k) => self.multi_choice[k].row_ep = v,
        }
    }

    /// `updateOperationResultDensity` on one of the info densities.
    fn update_density(&mut self, local_density: f64, which: fn(&mut HEkk) -> &mut f64) {
        let mut d = *which(self.ekk);
        self.ekk.update_operation_result_density(local_density, &mut d);
        *which(self.ekk) = d;
    }

    /// `solve(force_phase2)`.
    pub fn solve(&mut self, pass_force_phase2: bool) -> HighsStatus {
        // (Port only, H47: a solver this one builds is nested.)
        self.ekk.solver_depth_ += 1;
        let status = self.solve_inner(pass_force_phase2);
        self.ekk.solver_depth_ -= 1;
        status
    }

    fn solve_inner(&mut self, pass_force_phase2: bool) -> HighsStatus {
        let hf = HIGHSINT_FORMAT;
        self.initialise_solve();
        if self.debug_dual_simplex("Initialise", true) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        // Assumes that the LP has a positive number of rows
        if self.ekk.is_unconstrained_lp() {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        if !self.dual_info_ok() {
            self.log_dev(HighsLogType::Error, "HPrimalDual::solve has error in dual information\n", &[]);
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        self.possibly_use_li_dual_steepest_edge();
        if !self.ekk.status_.has_invert {
            self.log_dev(HighsLogType::Error, "HDual:: Should enter solve with INVERT\n", &[]);
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        // The serial node entry already computed unperturbed duals for
        // this factor and objective. No basis or cost changed on entry.
        let prepared_duals = std::mem::take(&mut self.prepared_duals);
        if !prepared_duals {
            self.ekk.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE_UNKNOWN, false);
            self.ekk.compute_dual();
            self.ekk.compute_simplex_dual_infeasible();
        }
        let dual_feasible_with_unperturbed_costs = self.ekk.info_.num_dual_infeasibilities == 0;
        let dual_feasibility_tolerance = self.ekk.opt().dual_feasibility_tolerance;
        self.force_phase2 =
            pass_force_phase2 || self.ekk.info_.max_dual_infeasibility * self.ekk.info_.max_dual_infeasibility < dual_feasibility_tolerance;
        if self.ekk.debug_dual_feasible && !dual_feasible_with_unperturbed_costs {
            let info = &self.ekk.info_;
            self.log_dev(
                HighsLogType::Warning,
                "Basis should be dual feasible, but duals without cost perturbation have num / max / sum = %4d / %g / %g infeasibilities",
                &[Arg::I(info.num_dual_infeasibilities as i32 as i64), Arg::F(info.max_dual_infeasibility), Arg::F(info.sum_dual_infeasibilities)],
            );
            if !self.force_phase2 {
                let basis = &self.ekk.basis_;
                self.log_dev(
                    HighsLogType::Warning,
                    " !!Not forcing phase 2!! basis Id = %d; update count = %d; name = %s\n",
                    &[Arg::I(basis.debug_id as i32 as i64), Arg::I(basis.debug_update_count as i32 as i64), Arg::S(&basis.debug_origin_name)],
                );
            } else {
                self.log_dev(HighsLogType::Warning, "\n", &[]);
            }
        }
        // Near-optimal: no dual infeasibilities (or phase 2 forced) and few
        // small primal infeasibilities
        let no_simplex_dual_infeasibilities = dual_feasible_with_unperturbed_costs || self.force_phase2;
        let near_optimal = no_simplex_dual_infeasibilities
            && self.ekk.info_.num_primal_infeasibilities < 1000
            && self.ekk.info_.max_primal_infeasibility < 1e-3;
        if near_optimal && self.ekk.opt().log_options.output_flag() {
            let info = &self.ekk.info_;
            self.log_dev(
                HighsLogType::Detailed,
                &format!("Dual feasible with unperturbed costs and num / max / sum primal infeasibilities of %{hf} / %g / %g, so near-optimal\n"),
                &[Arg::I(info.num_primal_infeasibilities as i64), Arg::F(info.max_primal_infeasibility), Arg::F(info.sum_primal_infeasibilities)],
            );
        }
        // The carried state is already unperturbed and dual feasible.
        // Begin phase 2 directly so a small bound move does not cause a
        // new pricing pass and a full primal reconstruction before pivot 1.
        self.prepared_first_rebuild = self.reuse_workspace
            && std::mem::take(&mut self.ekk.prepared_node_phase2)
            && dual_feasible_with_unperturbed_costs;
        let perturb_costs = !near_optimal && !self.prepared_first_rebuild;
        if !perturb_costs {
            self.log_dev(HighsLogType::Detailed, "Near-optimal, so don't use cost perturbation\n", &[]);
        }
        if perturb_costs || !prepared_duals {
            self.ekk.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE_UNKNOWN, perturb_costs);
        }
        // First point at which a non-error return can occur
        if self.ekk.bailout() {
            return self.ekk.return_from_solve(HighsStatus::Warning);
        }
        // Consider initialising edge weights
        if self.ekk.status_.has_dual_steepest_edge_weights {
            self.ekk.dev_debug_dual_steepest_edge_weights("before solve");
        } else {
            // Unit weights: right for Dantzig and Devex, and for steepest
            // edge when B = I
            self.ekk.dual_edge_weight_.clear();
            self.ekk.dual_edge_weight_.resize(u(self.solver_num_row), 1.0);
            self.ekk.scattered_dual_edge_weight_.resize(u(self.solver_num_tot), 0.0);
            if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
                if self.ekk.logical_basis() {
                    self.ekk.status_.has_dual_steepest_edge_weights = true;
                } else if near_optimal {
                    self.log_dev(
                        HighsLogType::Detailed,
                        "Basis is not logical, but near-optimal, so use Devex rather than compute steepest edge weights\n",
                        &[],
                    );
                    self.edge_weight_mode = EdgeWeightMode::Devex;
                } else {
                    self.log_dev(HighsLogType::Detailed, "Basis is not logical, so compute steepest edge weights\n", &[]);
                    self.ekk.compute_dual_steepest_edge_weights(true);
                    self.ekk.status_.has_dual_steepest_edge_weights = true;
                }
            }
            if self.edge_weight_mode == EdgeWeightMode::Devex {
                self.initialise_devex_framework();
            }
        }
        // The copy of scattered edge weights for backtracking
        self.ekk.info_.backtracking_basis_edge_weight_.resize(u(self.solver_num_tot), 0.0);
        if perturb_costs {
            self.ekk.compute_dual();
            self.compute_dual_infeasibilities_with_fixed_variable_flips();
            self.dual_infeas_count = self.ekk.info_.num_dual_infeasibilities;
        }
        // Determine the solve phase
        if self.force_phase2 {
            self.solve_phase = K_SOLVE_PHASE2;
        } else {
            if !perturb_costs && (self.nested || self.ekk.solve_frame_indeterminate_) {
                // (Port only, H47: dualInfeasCount has not been set, and
                // this solver's frame holds what earlier calls left.)
                crate::cxx::ub::note("H47: HEkkDual::solve reads dualInfeasCount before setting it");
            }
            self.solve_phase = if self.dual_infeas_count > 0 { K_SOLVE_PHASE1 } else { K_SOLVE_PHASE2 };
        }
        if self.ekk.debug_ok_for_solve(SimplexAlgorithm::Dual, self.solve_phase) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        // The major solving loop
        while self.solve_phase != 0 {
            if self.stalled() {
                return self.ekk.return_from_solve(HighsStatus::Error);
            }
            let it0 = self.ekk.iteration_count_;
            self.ekk.status_.has_dual_objective_value = false;
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                // Reset the phase 2 bounds to count the true dual
                // infeasibilities
                self.ekk.initialise_bound(SimplexAlgorithm::Dual, K_SOLVE_PHASE_UNKNOWN, false);
                self.ekk.initialise_nonbasic_value_and_move();
                self.compute_dual_infeasibilities_with_fixed_variable_flips();
                self.dual_infeas_count = self.ekk.info_.num_dual_infeasibilities;
                self.solve_phase = if self.dual_infeas_count > 0 { K_SOLVE_PHASE1 } else { K_SOLVE_PHASE2 };
                if self.ekk.info_.backtracking_ {
                    self.ekk.initialise_bound(SimplexAlgorithm::Dual, self.solve_phase, false);
                    self.ekk.initialise_nonbasic_value_and_move();
                    self.ekk.info_.backtracking_ = false;
                }
            }
            if self.solve_phase == K_SOLVE_PHASE1 {
                self.timer_start(SIMPLEX_DUAL_PHASE1_CLOCK);
                self.solve_phase1();
                self.timer_stop(SIMPLEX_DUAL_PHASE1_CLOCK);
                self.ekk.info_.dual_phase1_iteration_count += self.ekk.iteration_count_ - it0;
            } else if self.solve_phase == K_SOLVE_PHASE2 {
                self.timer_start(SIMPLEX_DUAL_PHASE2_CLOCK);
                self.solve_phase2();
                self.timer_stop(SIMPLEX_DUAL_PHASE2_CLOCK);
                self.ekk.info_.dual_phase2_iteration_count += self.ekk.iteration_count_ - it0;
            } else {
                self.ekk.model_status_ = HighsModelStatus::SolveError;
                return self.ekk.return_from_solve(HighsStatus::Error);
            }
            if self.ekk.solve_bailout_ {
                return self.ekk.return_from_solve(HighsStatus::Warning);
            }
            if self.solve_phase == K_SOLVE_PHASE_TABOO_BASIS {
                self.ekk.model_status_ = HighsModelStatus::Unknown;
                return self.ekk.return_from_solve(HighsStatus::Warning);
            }
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                return self.ekk.return_from_solve(HighsStatus::Error);
            }
            if self.solve_phase == K_SOLVE_PHASE_EXIT {
                break;
            }
            if self.solve_phase == K_SOLVE_PHASE_OPTIMAL_CLEANUP || self.solve_phase == K_SOLVE_PHASE_PRIMAL_INFEASIBLE_CLEANUP {
                break;
            }
        }
        if self.solve_phase == K_SOLVE_PHASE_OPTIMAL_CLEANUP || self.solve_phase == K_SOLVE_PHASE_PRIMAL_INFEASIBLE_CLEANUP {
            self.ekk.dual_simplex_cleanup_level_ += 1;
            if self.solve_phase == K_SOLVE_PHASE_PRIMAL_INFEASIBLE_CLEANUP {
                self.ekk.compute_simplex_infeasible();
            }
            let max_dual_simplex_cleanup_level = self.ekk.opt().max_dual_simplex_cleanup_level;
            if self.ekk.dual_simplex_cleanup_level_ > max_dual_simplex_cleanup_level {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!("HEkkDual:: Cannot use level %{hf} primal simplex cleanup for %{hf} dual infeasibilities\n"),
                    &[Arg::I(self.ekk.dual_simplex_cleanup_level_ as i64), Arg::I(self.ekk.info_.num_dual_infeasibilities as i64)],
                );
                self.ekk.model_status_ = if self.solve_phase == K_SOLVE_PHASE_OPTIMAL_CLEANUP {
                    HighsModelStatus::Optimal
                } else {
                    HighsModelStatus::Infeasible
                };
            } else {
                // Use primal simplex to clean up
                {
                    let info = &self.ekk.info_;
                    self.log_dev(
                        HighsLogType::Info,
                        &format!("HEkkDual:: Using primal simplex to try to clean up num / max / sum = %{hf} / %g / %g dual infeasibilities\n"),
                        &[Arg::I(info.num_dual_infeasibilities as i64), Arg::F(info.max_dual_infeasibility), Arg::F(info.sum_dual_infeasibilities)],
                    );
                }
                let mut return_status = HighsStatus::Ok;
                self.timer_start(SIMPLEX_PRIMAL_PHASE2_CLOCK);
                // Switch off any bound perturbation
                let save = self.ekk.info_.primal_simplex_bound_perturbation_multiplier;
                self.ekk.info_.primal_simplex_bound_perturbation_multiplier = 0.0;
                let call_status = crate::simplex::hekk_primal::HEkkPrimal::new(self.ekk).solve(true);
                self.ekk.info_.primal_simplex_bound_perturbation_multiplier = save;
                self.timer_stop(SIMPLEX_PRIMAL_PHASE2_CLOCK);
                return_status = {
                    let opt = self.ekk.opt();
                    interpret_call_status(&opt.log_options, call_status, return_status, "HEkkPrimal::solve")
                };
                self.ekk.called_return_from_solve_ = false;
                if return_status != HighsStatus::Ok {
                    return self.ekk.return_from_solve(return_status);
                }
                let info = &self.ekk.info_;
                if self.ekk.model_status_ == HighsModelStatus::Optimal && info.num_primal_infeasibilities + info.num_dual_infeasibilities != 0 {
                    self.log_dev(
                        HighsLogType::Warning,
                        &format!(
                            "HEkkDual:: Primal simplex clean up yields optimality, but with %{hf} (max %g) primal infeasibilities and %{hf} (max %g) dual infeasibilities\n"
                        ),
                        &[
                            Arg::I(info.num_primal_infeasibilities as i64),
                            Arg::F(info.max_primal_infeasibility),
                            Arg::I(info.num_dual_infeasibilities as i64),
                            Arg::F(info.max_dual_infeasibility),
                        ],
                    );
                }
            }
        }
        if self.ekk.debug_ok_for_solve(SimplexAlgorithm::Dual, self.solve_phase) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        self.ekk.return_from_solve(HighsStatus::Ok)
    }

    /// `initialiseInstance()`.
    pub fn initialise_instance(&mut self) {
        self.solver_num_col = self.ekk.lp_.num_col_;
        self.solver_num_row = self.ekk.lp_.num_row_;
        self.solver_num_tot = self.solver_num_col + self.solver_num_row;
        self.inv_solver_num_row = 1.0 / self.solver_num_row as f64;
        let nr = self.solver_num_row;
        self.col_dse.setup(nr);
        self.col_bfrt.setup(nr);
        self.col_aq.setup(nr);
        self.row_ep.setup(nr);
        self.row_ap.setup(self.solver_num_col);
        self.dev_row_ep.setup(nr);
        self.dev_col_dse.setup(nr);
        self.dual_row.setup(self.ekk);
        self.dual_rhs.setup(self.ekk);
    }

    /// `initialiseInstanceParallel(simplex)`.
    pub fn initialise_instance_parallel(&mut self) {
        let hf = HIGHSINT_FORMAT;
        if self.ekk.info_.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_PLAIN {
            return;
        }
        let num_concurrency = self.ekk.info_.num_concurrency;
        let pass_num_slice;
        if self.ekk.info_.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_TASKS {
            pass_num_slice = num_concurrency - 2;
            if pass_num_slice <= 0 {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!("SIP trying to use using %{hf} slices due to concurrency (%{hf}) being too small: results unpredictable\n"),
                    &[Arg::I(pass_num_slice as i64), Arg::I(num_concurrency as i64)],
                );
            }
        } else {
            self.multi_num = num_concurrency;
            if self.multi_num < 1 {
                self.multi_num = 1;
            }
            if self.multi_num > K_SIMPLEX_CONCURRENCY_LIMIT {
                self.multi_num = K_SIMPLEX_CONCURRENCY_LIMIT;
            }
            let nr = self.solver_num_row;
            for i in 0..u(self.multi_num) {
                self.multi_choice[i].row_out = -1;
                self.multi_choice[i].row_ep.setup(nr);
                self.multi_choice[i].col_aq.setup(nr);
                self.multi_choice[i].col_bfrt.setup(nr);
            }
            pass_num_slice = max(self.multi_num - 1, 1);
            if pass_num_slice <= 0 {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!("PAMI trying to use using %{hf} slices due to concurrency (%{hf}) being too small: results unpredictable\n"),
                    &[Arg::I(pass_num_slice as i64), Arg::I(num_concurrency as i64)],
                );
            }
        }
        for _ in 0..pass_num_slice.max(0) {
            self.slice_dual_row.push(HEkkDualRow::default());
        }
        self.init_slice(pass_num_slice);
        self.multi_iteration = 0;
    }

    /// `initSlice(initial_num_slice)`.
    pub fn init_slice(&mut self, initial_num_slice: HighsInt) {
        let hf = HIGHSINT_FORMAT;
        self.slice_num = initial_num_slice;
        if self.slice_num < 1 {
            self.slice_num = 1;
        }
        if self.slice_num > K_HIGHS_SLICED_LIMIT {
            self.log_dev(
                HighsLogType::Warning,
                &format!("WARNING: %{hf} = slice_num > kHighsSlicedLimit = %{hf} so truncating slice_num\n"),
                &[Arg::I(self.slice_num as i64), Arg::I(K_HIGHS_SLICED_LIMIT as i64)],
            );
            self.slice_num = K_HIGHS_SLICED_LIMIT;
        }
        let a_start = self.ekk.lp_.a_matrix_.start_.clone();
        let num_col = self.solver_num_col;
        let a_count_x = a_start[u(num_col)];
        let sliced_count_x = a_count_x as f64 / self.slice_num as f64;
        self.slice_start[0] = 0;
        let mut i = 0;
        while i < self.slice_num - 1 {
            let mut end_column = self.slice_start[u(i)] + 1;
            if u(end_column) >= a_start.len() {
                crate::cxx::ub::note("HEkkDual::initSlice reads past the matrix starts");
                self.slice_num = i;
                break;
            }
            let mut end_x = a_start[u(end_column)];
            let stop_x = crate::cxx::cast::f64_to_highs_int((i + 1) as f64 * sliced_count_x);
            while end_x < stop_x {
                end_column += 1;
                end_x = a_start[u(end_column)];
            }
            self.slice_start[u(i) + 1] = end_column;
            if end_column >= num_col {
                self.slice_num = i;
                break;
            }
            i += 1;
        }
        self.slice_start[u(self.slice_num)] = num_col;
        if self.slice_dual_row.len() < u(self.slice_num) {
            // The original writes to dual rows that it did not create.
            crate::cxx::ub::note("HEkkDual::initSlice: more slices than slice dual rows");
            self.slice_dual_row.resize(u(self.slice_num), HEkkDualRow::default());
        }
        for i in 0..u(self.slice_num) {
            let from_col = self.slice_start[i];
            let to_col = self.slice_start[i + 1] - 1;
            let slice_num_col = self.slice_start[i + 1] - from_col;
            self.slice_a_matrix[i].create_slice(&self.ekk.lp_.a_matrix_, from_col, to_col);
            let sliced = self.slice_a_matrix[i].clone();
            self.slice_ar_matrix[i].create_rowwise(&sliced);
            self.slice_row_ap[i].setup(slice_num_col);
            self.slice_dual_row[i].setup_slice(slice_num_col);
        }
    }

    /// `initialiseSolve()`.
    pub fn initialise_solve(&mut self) {
        let (objective_bound, tp, td) = {
            let o = self.ekk.opt();
            (o.objective_bound, o.primal_feasibility_tolerance, o.dual_feasibility_tolerance)
        };
        // The bound is for the minimization the solver does
        self.objective_bound_ = if objective_bound < K_HIGHS_INF {
            (self.ekk.lp_.sense_ as HighsInt) as f64 * objective_bound
        } else {
            K_HIGHS_INF
        };
        self.tp = tp;
        self.td = td;
        self.num_exact_objective_bound_call_ = 0;
        self.initial_basis_is_logical_ = true;
        for i_row in 0..u(self.solver_num_row) {
            if self.ekk.basis_.basic_index_[i_row] < self.solver_num_col {
                self.initial_basis_is_logical_ = false;
                break;
            }
        }
        let strategy = self.ekk.info_.dual_edge_weight_strategy;
        self.interpret_dual_edge_weight_strategy(strategy);
        self.ekk.model_status_ = HighsModelStatus::Notset;
        self.ekk.solve_bailout_ = false;
        self.ekk.called_return_from_solve_ = false;
        self.ekk.exit_algorithm_ = SimplexAlgorithm::Dual;
        self.rebuild_reason = K_REBUILD_REASON_NO;
    }

    /// `solvePhase1()`.
    pub fn solve_phase1(&mut self) {
        self.ekk.status_.has_primal_objective_value = false;
        self.ekk.status_.has_dual_objective_value = false;
        self.rebuild_reason = K_REBUILD_REASON_NO;
        if self.ekk.bailout() {
            return;
        }
        self.log_dev(HighsLogType::Detailed, "dual-phase-1-start\n", &[]);
        // Switch to dual phase 1 bounds
        self.ekk.initialise_bound(SimplexAlgorithm::Dual, self.solve_phase, false);
        self.ekk.initialise_nonbasic_value_and_move();
        // Free variables are boxed in phase 1, so a free list from an
        // earlier phase 2 must not be used (#2300)
        self.dual_row.free_list.clear();
        if !self.ekk.info_.valid_backtracking_basis_ {
            self.ekk.put_backtracking_basis();
        }
        self.timer_start(ITERATE_CLOCK);
        loop {
            if self.stalled() {
                return;
            }
            self.timer_start(ITERATE_DUAL_REBUILD_CLOCK);
            self.rebuild();
            self.timer_stop(ITERATE_DUAL_REBUILD_CLOCK);
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                self.ekk.model_status_ = HighsModelStatus::SolveError;
                return;
            }
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                self.timer_stop(ITERATE_CLOCK);
                return;
            }
            if self.ekk.bailout() {
                break;
            }
            loop {
                if self.stalled() {
                    return;
                }
                if self.debug_dual_simplex("Before iteration", false) == HighsDebugStatus::LogicalError {
                    self.solve_phase = K_SOLVE_PHASE_ERROR;
                    return;
                }
                self.iterate_by_strategy();
                if self.ekk.bailout() {
                    break;
                }
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            if self.ekk.solve_bailout_ {
                break;
            }
            let finished = self.ekk.status_.has_fresh_rebuild && !self.ekk.rebuild_refactor(self.rebuild_reason);
            if finished && self.ekk.taboo_bad_basis_change() {
                self.solve_phase = K_SOLVE_PHASE_TABOO_BASIS;
                return;
            }
            if finished {
                break;
            }
        }
        self.timer_stop(ITERATE_CLOCK);
        if self.ekk.solve_bailout_ {
            return;
        }
        // Assess the outcome of dual phase 1
        if self.row_out == K_NO_ROW_CHOSEN {
            self.log_dev(HighsLogType::Detailed, "dual-phase-1-optimal\n", &[]);
            if self.ekk.info_.dual_objective_value == 0.0 {
                // Zero phase 1 objective so go to phase 2
                self.solve_phase = K_SOLVE_PHASE2;
            } else {
                self.assess_phase1_optimality();
            }
        } else if self.rebuild_reason == K_REBUILD_REASON_CHOOSE_COLUMN_FAIL || self.rebuild_reason == K_REBUILD_REASON_EXCESSIVE_PRIMAL_VALUE {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            if self.rebuild_reason == K_REBUILD_REASON_CHOOSE_COLUMN_FAIL {
                self.log_user(
                    HighsLogType::Error,
                    "Dual simplex ratio test failed due to excessive dual values: consider scaling down the LP objective coefficients\n",
                    &[],
                );
            } else {
                self.log_user(HighsLogType::Error, "Dual simplex detected excessive primal values: consider scaling down the LP bounds\n", &[]);
            }
            self.log_dev(HighsLogType::Info, "dual-phase-1-not-solved\n", &[]);
            self.ekk.model_status_ = HighsModelStatus::SolveError;
        } else if self.variable_in == -1 {
            // Dual phase 1 unbounded - strange
            self.log_dev(HighsLogType::Info, "dual-phase-1-unbounded\n", &[]);
            if self.ekk.info_.costs_perturbed {
                self.cleanup();
                self.log_dev(HighsLogType::Warning, "Cleaning up cost perturbation when unbounded in phase 1\n", &[]);
                if self.dual_infeas_count == 0 {
                    self.solve_phase = K_SOLVE_PHASE2;
                }
            } else {
                self.solve_phase = K_SOLVE_PHASE_ERROR;
                self.log_dev(HighsLogType::Info, "dual-phase-1-not-solved\n", &[]);
                self.ekk.model_status_ = HighsModelStatus::SolveError;
            }
        }
        // Debug unless the LP may legitimately be dual infeasible here
        let no_debug = self.ekk.info_.num_dual_infeasibilities > 0 && self.ekk.model_status_ == HighsModelStatus::Notset;
        if !no_debug && self.debug_dual_simplex("End of solvePhase1", false) == HighsDebugStatus::LogicalError {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            return;
        }
        let solve_phase_ok = self.solve_phase == K_SOLVE_PHASE1
            || self.solve_phase == K_SOLVE_PHASE2
            || self.solve_phase == K_SOLVE_PHASE_EXIT
            || self.solve_phase == K_SOLVE_PHASE_ERROR;
        if !solve_phase_ok {
            self.log_dev(
                HighsLogType::Info,
                "HEkkDual::solvePhase1 solve_phase == %d (solve call %d; iter %d)\n",
                &[
                    Arg::I(self.solve_phase as i32 as i64),
                    Arg::I(self.ekk.debug_solve_call_num_ as i32 as i64),
                    Arg::I(self.ekk.iteration_count_ as i32 as i64),
                ],
            );
        }
        if self.solve_phase == K_SOLVE_PHASE2 || self.solve_phase == K_SOLVE_PHASE_EXIT || self.solve_phase == K_SOLVE_PHASE_ERROR {
            // Bounds and nonbasic values of the LP for phase 2 or exit
            self.ekk.initialise_bound(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
            self.ekk.initialise_nonbasic_value_and_move();
            if self.solve_phase == K_SOLVE_PHASE2 {
                let max_level = self.ekk.opt().max_dual_simplex_phase1_cleanup_level;
                if self.ekk.dual_simplex_phase1_cleanup_level_ < max_level {
                    self.ekk.info_.allow_cost_shifting = true;
                    self.ekk.info_.allow_cost_perturbation = true;
                }
                if !self.ekk.info_.allow_cost_perturbation {
                    self.log_dev(HighsLogType::Warning, "Moving to phase 2, but not allowing cost perturbation\n", &[]);
                }
            }
        }
    }

    /// Port only: whether the solver's loops have made `K_STALL_PASS_LIMIT`
    /// passes without a new iteration. The original then repeats them without
    /// end (H48: PAMI chooses a row made taboo by a failed infeasibility
    /// proof again and again); the port stops, with `ub::endless`, so that
    /// a gate rejects the input.
    fn stalled(&mut self) -> bool {
        // (PAMI rolls iterations back: progress is a new highest count.)
        if self.ekk.iteration_count_ > self.stall_iteration {
            self.stall_iteration = self.ekk.iteration_count_;
            self.stall_passes = 0;
            return false;
        }
        self.stall_passes += 1;
        if self.stall_passes > K_STALL_PASS_LIMIT {
            crate::cxx::ub::endless("H48: the dual simplex repeats without an iteration");
            self.ekk.model_status_ = HighsModelStatus::SolveError;
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            return true;
        }
        false
    }

    /// One iteration by the simplex strategy.
    fn iterate_by_strategy(&mut self) {
        match self.ekk.info_.simplex_strategy {
            K_SIMPLEX_STRATEGY_DUAL_TASKS => self.iterate_tasks(),
            K_SIMPLEX_STRATEGY_DUAL_MULTI => self.iterate_multi(),
            _ => self.iterate(),
        }
    }

    /// `solvePhase2()`.
    pub fn solve_phase2(&mut self) {
        // May come in at 0 from phase 1 (see the original's comment)
        self.multi_choose_again = 1;
        self.multi_choose_again_set = true;
        self.ekk.status_.has_primal_objective_value = false;
        self.ekk.status_.has_dual_objective_value = false;
        self.rebuild_reason = K_REBUILD_REASON_NO;
        self.solve_phase = K_SOLVE_PHASE2;
        self.ekk.solve_bailout_ = false;
        if self.ekk.bailout() {
            return;
        }
        self.log_dev(HighsLogType::Detailed, "dual-phase-2-start\n", &[]);
        self.dual_row.create_freelist(self.ekk);
        if !self.ekk.info_.valid_backtracking_basis_ {
            self.ekk.put_backtracking_basis();
        }
        self.timer_start(ITERATE_CLOCK);
        loop {
            if self.stalled() {
                return;
            }
            self.timer_start(ITERATE_DUAL_REBUILD_CLOCK);
            self.rebuild();
            self.timer_stop(ITERATE_DUAL_REBUILD_CLOCK);
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                self.ekk.model_status_ = HighsModelStatus::SolveError;
                return;
            }
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                self.timer_stop(ITERATE_CLOCK);
                return;
            }
            if self.ekk.bailout() {
                break;
            }
            if self.bailout_on_dual_objective() {
                break;
            }
            if self.dual_infeas_count > 0 {
                break;
            }
            loop {
                if self.stalled() {
                    return;
                }
                if self.debug_dual_simplex("Before iteration", false) == HighsDebugStatus::LogicalError {
                    self.solve_phase = K_SOLVE_PHASE_ERROR;
                    return;
                }
                self.iterate_by_strategy();
                if self.ekk.bailout() {
                    break;
                }
                if self.bailout_on_dual_objective() {
                    break;
                }
                if self.rebuild_reason == K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED {
                    self.assess_possibly_dual_unbounded();
                }
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            if self.ekk.solve_bailout_ {
                break;
            }
            if self.rebuild_reason == K_REBUILD_REASON_POSSIBLY_OPTIMAL
                && !self.ekk.status_.has_fresh_rebuild
                && self.try_certify_node_optimum()
            {
                if !self.ekk.bailout() {
                    self.ekk.status_.has_fresh_rebuild = true;
                    self.ekk.reset_synthetic_clock();
                }
                break;
            }
            let finished = self.ekk.status_.has_fresh_rebuild && !self.ekk.rebuild_refactor(self.rebuild_reason);
            if finished && self.ekk.taboo_bad_basis_change() {
                self.solve_phase = K_SOLVE_PHASE_TABOO_BASIS;
                return;
            }
            if finished {
                break;
            }
        }
        self.timer_stop(ITERATE_CLOCK);
        if self.ekk.solve_bailout_ {
            return;
        }
        // Assess the outcome of dual phase 2
        if self.dual_infeas_count > 0 {
            self.log_dev(HighsLogType::Detailed, "dual-phase-2-found-free\n", &[]);
            self.solve_phase = K_SOLVE_PHASE1;
        } else if self.row_out == K_NO_ROW_CHOSEN {
            self.log_dev(HighsLogType::Detailed, "dual-phase-2-optimal\n", &[]);
            // Remove any cost perturbations and see if still dual feasible
            self.cleanup();
            if self.dual_infeas_count > 0 {
                self.solve_phase = K_SOLVE_PHASE_OPTIMAL_CLEANUP;
            } else {
                self.solve_phase = K_SOLVE_PHASE_OPTIMAL;
                self.log_dev(HighsLogType::Detailed, "problem-optimal\n", &[]);
                self.ekk.model_status_ = HighsModelStatus::Optimal;
            }
        } else if self.rebuild_reason == K_REBUILD_REASON_CHOOSE_COLUMN_FAIL || self.rebuild_reason == K_REBUILD_REASON_EXCESSIVE_PRIMAL_VALUE {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            if self.rebuild_reason == K_REBUILD_REASON_CHOOSE_COLUMN_FAIL {
                self.log_user(
                    HighsLogType::Error,
                    "Dual simplex ratio test failed due to excessive dual values: consider scaling down the LP objective coefficients\n",
                    &[],
                );
            } else {
                self.log_user(HighsLogType::Error, "Dual simplex detected excessive primal values: consider scaling down the LP bounds\n", &[]);
            }
            self.log_dev(HighsLogType::Info, "dual-phase-2-not-solved\n", &[]);
            self.ekk.model_status_ = HighsModelStatus::SolveError;
        } else {
            // Primal infeasibility has been detected
            self.log_dev(HighsLogType::Info, "problem-primal-infeasible\n", &[]);
        }
        if self.solve_phase != K_SOLVE_PHASE_OPTIMAL_CLEANUP && self.debug_dual_simplex("End of solvePhase2", false) == HighsDebugStatus::LogicalError {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
        }
    }

    /// Check a short, unperturbed node solve on its original simplex
    /// matrix. Replace the final rebuild only when both updated vectors
    /// pass the checks. The usual rebuild is still used for uncertain
    /// solutions, large values, taboo pivots and non-optimal terminations.
    fn try_certify_node_optimum(&mut self) -> bool {
        let ekk = &mut *self.ekk;
        let info = &mut ekk.info_;
        if !self.reuse_workspace
            || ekk.iteration_count_ > 16
            || ekk.lp_.num_col_ > 1024
            || ekk.lp_.num_row_ > 1024
            || info.bounds_shifted
            || info.bounds_perturbed
            || (info.costs_shifted && info.work_shift_.iter().any(|&shift| shift != 0.0))
            || info.costs_perturbed
            || !ekk.bad_basis_change_.is_empty()
        {
            return false;
        }
        let (primal_tol, dual_tol) = {
            let options = ekk.options_.as_ref().expect("simplex options").borrow();
            if options.highs_debug_level != 0 || options.highs_analysis_level != 0
                || !options.no_unnecessary_rebuild_refactor || options.log_options.output_flag()
            {
                return false;
            }
            (options.primal_feasibility_tolerance, options.dual_feasibility_tolerance)
        };
        let nc = u(ekk.lp_.num_col_);
        let nr = u(ekk.lp_.num_row_);
        for (row, &basic) in ekk.basis_.basic_index_.iter().enumerate() {
            info.work_value_[u(basic)] = info.base_value_[row];
        }
        for j in 0..nc + nr {
            let x = info.work_value_[j];
            let dual = info.work_dual_[j];
            let lo = info.work_lower_[j];
            let hi = info.work_upper_[j];
            if !x.is_finite() || !dual.is_finite() || x < lo - primal_tol * 0.75 || x > hi + primal_tol * 0.75 {
                return false;
            }
            let movement = ekk.basis_.nonbasic_move_[j];
            let slack = if ekk.basis_.nonbasic_flag_[j] == 0 {
                dual.abs()
            } else if lo == hi {
                0.0
            } else if movement == K_NONBASIC_MOVE_UP && (x - lo).abs() <= primal_tol * 0.125 {
                -dual
            } else if movement == K_NONBASIC_MOVE_DN && (x - hi).abs() <= primal_tol * 0.125 {
                dual
            } else {
                // A zero/free move cannot justify a nonzero price. Also
                // reject an off-bound value if the selected side is known.
                if movement != K_NONBASIC_MOVE_ZE {
                    return false;
                }
                dual.abs()
            };
            if slack > dual_tol * 0.75 {
                return false;
            }
        }
        let residual = &mut ekk.node_residual_workspace;
        residual.resize(nr, (0.0, 0.0));
        for (row, &x) in residual.iter_mut().zip(&info.work_value_[nc..nc + nr]) {
            *row = (x, x.abs());
        }
        let matrix = &ekk.lp_.a_matrix_;
        for j in 0..nc {
            let x = info.work_value_[j];
            let cost = info.work_cost_[j];
            let dual = info.work_dual_[j];
            let mut stationarity = cost - dual;
            let mut magnitude = cost.abs() + dual.abs();
            let start = u(matrix.start_[j]);
            let end = u(matrix.start_[j + 1]);
            for (&row, &a) in matrix.index_[start..end].iter().zip(&matrix.value_[start..end]) {
                let row = u(row);
                let price_term = a * info.work_dual_[nc + row];
                stationarity += price_term;
                magnitude += price_term.abs();
                let primal_term = a * x;
                residual[row].0 += primal_term;
                residual[row].1 += primal_term.abs();
            }
            let roundoff = f64::EPSILON * (end - start + 2) as f64 * magnitude;
            if !(stationarity.abs() + roundoff <= dual_tol * 0.125) {
                return false;
            }
        }
        let roundoff_factor = f64::EPSILON * (nc + 1) as f64;
        if !residual.iter().all(|&(value, magnitude)| value.abs() + roundoff_factor * magnitude <= primal_tol * 0.125) {
            return false;
        }
        // Degenerate zero shifts, or shifts already undone when their
        // variables left the basis, do not change the checked prices.
        ekk.info_.costs_shifted = false;
        ekk.compute_simplex_primal_infeasible();
        self.dual_infeas_count = 0;
        ekk.node_reopt_stats.optimal_checks += 1;
        true
    }

    /// `rebuild()`.
    pub fn rebuild(&mut self) {
        self.ekk.clear_bad_basis_change_taboo_flag();
        let refactor_basis_matrix = self.ekk.rebuild_refactor(self.rebuild_reason);
        let local_rebuild_reason = self.rebuild_reason;
        self.rebuild_reason = K_REBUILD_REASON_NO;
        if refactor_basis_matrix {
            if !self.ekk.get_nonsingular_inverse(self.solve_phase) {
                self.solve_phase = K_SOLVE_PHASE_ERROR;
                return;
            }
            self.ekk.reset_synthetic_clock();
        }
        let alt_debug_level: HighsInt = -1;
        self.ekk.debug_nla_check_invert("HEkkDual::rebuild", alt_debug_level);
        if !self.ekk.status_.has_ar_matrix {
            // Only when backtracking
            self.ekk.initialise_partitioned_rowwise_matrix();
        }
        let check_updated_objective_value = self.ekk.status_.has_dual_objective_value;
        let mut previous_dual_objective_value = -K_HIGHS_INF;
        if check_updated_objective_value {
            previous_dual_objective_value = self.ekk.info_.updated_dual_objective_value;
        }
        let use_prepared = std::mem::take(&mut self.prepared_first_rebuild)
            && !refactor_basis_matrix
            && !self.ekk.info_.backtracking_
            && self.solve_phase == K_SOLVE_PHASE2;
        if use_prepared {
            self.dual_infeas_count = 0;
            self.ekk.node_reopt_stats.first_rebuilds_saved += 1;
        } else {
            self.ekk.compute_dual();
            if self.ekk.info_.backtracking_ {
                self.solve_phase = K_SOLVE_PHASE_UNKNOWN;
                return;
            }
            self.timer_start(CORRECT_DUAL_CLOCK);
            let mut count = 0;
            self.correct_dual_infeasibilities(&mut count);
            self.dual_infeas_count = count;
            self.timer_stop(CORRECT_DUAL_CLOCK);
            self.ekk.compute_primal();
        }
        self.timer_start(COLLECT_PR_IFS_CLOCK);
        self.dual_rhs.create_array_of_primal_infeasibilities(self.ekk);
        let col_aq_density = self.ekk.info_.col_aq_density;
        self.dual_rhs.create_infeas_list(self.ekk, col_aq_density);
        self.timer_stop(COLLECT_PR_IFS_CLOCK);
        self.ekk.compute_dual_objective_value(self.solve_phase);
        if check_updated_objective_value {
            let correction = self.ekk.info_.dual_objective_value - previous_dual_objective_value;
            self.ekk.info_.updated_dual_objective_value += correction;
        }
        self.ekk.info_.updated_dual_objective_value = self.ekk.info_.dual_objective_value;
        if !self.ekk.info_.run_quiet && (!self.reuse_workspace || self.ekk.analysis_.analyse_simplex_data) {
            self.ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::Dual, self.solve_phase);
            self.report_rebuild(local_rebuild_reason);
        }
        self.ekk.reset_synthetic_clock();
        // The dual simplex keeps neither infeasibility count
        self.ekk.invalidate_primal_infeasibility_record();
        self.ekk.invalidate_dual_infeasibility_record();
        self.ekk.status_.has_fresh_rebuild = true;
    }

    /// `cleanup()`.
    pub fn cleanup(&mut self) {
        if self.solve_phase == K_SOLVE_PHASE1 {
            self.ekk.dual_simplex_phase1_cleanup_level_ += 1;
            let max_level = self.ekk.opt().max_dual_simplex_phase1_cleanup_level;
            if self.ekk.dual_simplex_phase1_cleanup_level_ > max_level {
                self.log_dev(HighsLogType::Error, "Dual simplex cleanup level has exceeded limit of %d\n", &[Arg::I(max_level as i32 as i64)]);
            }
        }
        self.log_dev(HighsLogType::Detailed, "dual-cleanup-shift\n", &[]);
        // When the final rebuild already used original costs and bounds,
        // its reduced costs are valid for the optimality check.
        let info = &self.ekk.info_;
        let reuse_prices = self.reuse_workspace && self.solve_phase == K_SOLVE_PHASE2
            && self.ekk.status_.has_fresh_rebuild && !info.costs_shifted && !info.costs_perturbed
            && !info.bounds_shifted && !info.bounds_perturbed;
        if !reuse_prices {
            self.ekk.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE_UNKNOWN, false);
            self.ekk.initialise_bound(SimplexAlgorithm::Dual, self.solve_phase, false);
        }
        self.ekk.info_.allow_cost_perturbation = false;
        // (A copy of the duals for an analysis that is commented out.)
        let _original_work_dual = if self.ekk.opt().highs_debug_level > K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            self.ekk.info_.work_dual_.clone()
        } else {
            Vec::new()
        };
        if !reuse_prices {
            self.ekk.compute_dual();
        }
        self.ekk.compute_simplex_dual_infeasible();
        self.dual_infeas_count = self.ekk.info_.num_dual_infeasibilities;
        self.ekk.compute_dual_objective_value(self.solve_phase);
        self.ekk.info_.updated_dual_objective_value = self.ekk.info_.dual_objective_value;
        if !self.ekk.info_.run_quiet {
            self.ekk.compute_simplex_primal_infeasible();
            if self.reuse_workspace && !self.ekk.analysis_.analyse_simplex_data {
                return;
            }
            if self.solve_phase == K_SOLVE_PHASE1 {
                self.ekk.compute_simplex_lp_dual_infeasible();
            }
            self.report_rebuild(K_REBUILD_REASON_CLEANUP);
        }
    }

    /// `iterate()`: one serial dual simplex iteration.
    pub fn iterate(&mut self) {
        let from_check_iter: HighsInt = 0;
        let to_check_iter = from_check_iter + 100;
        if self.ekk.debug_solve_report_ {
            self.ekk.debug_iteration_report_ = self.ekk.iteration_count_ >= from_check_iter && self.ekk.iteration_count_ <= to_check_iter;
            if self.ekk.debug_iteration_report_ {
                crate::cxx::printf::printf("HEkkDual::iterate Debug iteration %d\n", &[Arg::I(self.ekk.iteration_count_ as i32 as i64)]);
            }
        }
        self.timer_start(ITERATE_CHUZR_CLOCK);
        self.choose_row();
        self.timer_stop(ITERATE_CHUZR_CLOCK);
        self.timer_start(ITERATE_CHUZC_CLOCK);
        self.choose_column(VecSel::RowEp);
        self.timer_stop(ITERATE_CHUZC_CLOCK);
        if self.is_bad_basis_change() {
            return;
        }
        self.timer_start(ITERATE_FTRAN_CLOCK);
        self.update_ftran_bfrt();
        self.update_ftran();
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            self.update_ftran_dse(VecSel::RowEp);
        }
        self.timer_stop(ITERATE_FTRAN_CLOCK);
        self.timer_start(ITERATE_VERIFY_CLOCK);
        self.update_verify();
        self.timer_stop(ITERATE_VERIFY_CLOCK);
        self.timer_start(ITERATE_DUAL_CLOCK);
        self.update_dual();
        self.timer_stop(ITERATE_DUAL_CLOCK);
        self.timer_start(ITERATE_PRIMAL_CLOCK);
        self.update_primal(VecSel::RowEp);
        self.timer_stop(ITERATE_PRIMAL_CLOCK);
        self.ekk.status_.has_primal_objective_value = false;
        self.timer_start(ITERATE_PIVOTS_CLOCK);
        self.update_pivots();
        self.timer_stop(ITERATE_PIVOTS_CLOCK);
        if self.new_devex_framework {
            self.timer_start(ITERATE_DEVEX_IZ_CLOCK);
            self.initialise_devex_framework();
            self.timer_stop(ITERATE_DEVEX_IZ_CLOCK);
        }
        self.iteration_analysis();
    }

    /// `iterateTasks()`. With one thread the spawned tasks run at their
    /// `sync`, the most recent first: PRICE and CHUZC, the pivotal column,
    /// then FTRAN-BFRT, then FTRAN-DSE.
    pub fn iterate_tasks(&mut self) {
        self.slice_price = 1;
        // Group 1
        self.choose_row();
        // Disable slices when too sparse
        if self.row_ep.count as f64 * self.inv_solver_num_row < 0.01 {
            self.slice_price = 0;
        }
        self.timer_start(GROUP1_CLOCK);
        if self.slice_price != 0 {
            self.choose_column_slice(VecSel::RowEp);
        } else {
            self.choose_column(VecSel::RowEp);
        }
        self.update_ftran();
        self.update_ftran_bfrt();
        self.col_dse.copy_from(&self.row_ep);
        self.update_ftran_dse(VecSel::ColDse);
        self.timer_stop(GROUP1_CLOCK);
        self.update_verify();
        self.update_dual();
        self.update_primal(VecSel::ColDse);
        self.update_pivots();
    }

    /// `iterationAnalysisData()`.
    pub fn iteration_analysis_data(&mut self) {
        let cost_scale_factor = crate::cxx::libm::pow(2.0, -(self.ekk.opt().cost_scale_factor as f64));
        // (Port only, H47.)
        self.ekk.analysis_indeterminate_ = if self.nested { h47::DUAL & !self.set } else { 0 };
        let ekk = &mut *self.ekk;
        let info = &ekk.info_;
        let a = &mut ekk.analysis_;
        a.simplex_strategy = info.simplex_strategy;
        a.edge_weight_mode = self.edge_weight_mode;
        a.solve_phase = self.solve_phase;
        a.simplex_iteration_count = ekk.iteration_count_;
        a.devex_iteration_count = self.num_devex_iterations;
        a.pivotal_row_index = self.row_out;
        a.leaving_variable = self.variable_out;
        a.entering_variable = self.variable_in;
        a.rebuild_reason = self.rebuild_reason;
        a.reduced_rhs_value = 0.0;
        a.reduced_cost_value = 0.0;
        a.edge_weight = 0.0;
        a.primal_delta = self.delta_primal;
        a.primal_step = self.theta_primal;
        a.dual_step = self.theta_dual * cost_scale_factor;
        a.pivot_value_from_column = self.alpha_col;
        a.pivot_value_from_row = self.alpha_row;
        a.factor_pivot_threshold = info.factor_pivot_threshold;
        a.numerical_trouble = self.numerical_trouble;
        a.edge_weight_error = ekk.edge_weight_error_;
        a.objective_value = info.updated_dual_objective_value;
        // Phase 2 minimizes the LP with negated costs for maximization
        if self.solve_phase == K_SOLVE_PHASE2 {
            a.objective_value *= (ekk.lp_.sense_ as HighsInt) as f64;
        }
        a.num_primal_infeasibility = info.num_primal_infeasibilities;
        a.sum_primal_infeasibility = info.sum_primal_infeasibilities;
        if self.solve_phase == K_SOLVE_PHASE1 {
            a.num_dual_infeasibility = a.num_dual_phase_1_lp_dual_infeasibility;
            a.sum_dual_infeasibility = a.sum_dual_phase_1_lp_dual_infeasibility;
        } else {
            a.num_dual_infeasibility = info.num_dual_infeasibilities;
            a.sum_dual_infeasibility = info.sum_dual_infeasibilities;
        }
        if self.edge_weight_mode == EdgeWeightMode::Devex && self.num_devex_iterations == 0 {
            a.num_devex_framework += 1;
        }
        a.col_aq_density = info.col_aq_density;
        a.row_ep_density = info.row_ep_density;
        a.row_ap_density = info.row_ap_density;
        a.row_dse_density = info.row_dse_density;
        a.col_basic_feasibility_change_density = info.col_basic_feasibility_change_density;
        a.row_basic_feasibility_change_density = info.row_basic_feasibility_change_density;
        a.col_bfrt_density = info.col_bfrt_density;
        a.primal_col_density = info.primal_col_density;
        a.dual_col_density = info.dual_col_density;
        a.num_costly_dse_iteration = info.num_costly_dse_iteration;
        a.costly_dse_measure = info.costly_dse_measure;
    }

    /// `iterationAnalysis()`.
    pub fn iteration_analysis(&mut self) {
        let log_dev_level = self.ekk.opt().log_dev_level.get();
        let make_iteration_report =
            self.ekk.analysis_.analyse_simplex_runtime_data && log_dev_level >= crate::simplex::highs_simplex_analysis::K_ITERATION_REPORT_LOG_TYPE as HighsInt;
        if make_iteration_report {
            self.ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::Dual, self.solve_phase);
        }
        self.iteration_analysis_data();
        self.ekk.analysis_.iteration_report();
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge && self.ekk.switch_to_devex() {
            self.edge_weight_mode = EdgeWeightMode::Devex;
            self.initialise_devex_framework();
        }
        if self.summary_data() {
            self.ekk.analysis_.iteration_record();
        }
    }

    /// `reportRebuild(reason_for_rebuild)`.
    pub fn report_rebuild(&mut self, reason_for_rebuild: HighsInt) {
        self.timer_start(REPORT_REBUILD_CLOCK);
        self.iteration_analysis_data();
        self.ekk.analysis_.rebuild_reason = reason_for_rebuild;
        self.ekk.analysis_.rebuild_reason_string = self.ekk.rebuild_reason(reason_for_rebuild).as_bytes().to_vec();
        if self.ekk.opt().output_flag.get() {
            self.ekk.analysis_.invert_report();
        }
        self.timer_stop(REPORT_REBUILD_CLOCK);
    }

    /// `chooseRow()`: CHUZR.
    pub fn choose_row(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        // Zero the infeasibility of any taboo rows
        self.ekk.apply_taboo_row_out(&mut self.dual_rhs.work_infeasibility, 0.0);
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            self.ekk.dev_debug_dual_steepest_edge_weights("chooseRow");
        }
        loop {
            let mut row_out = self.row_out;
            self.dual_rhs.choose_normal(self.ekk, &mut row_out);
            self.row_out = row_out;
            self.set |= h47::ROW_OUT;
            if self.row_out == K_NO_ROW_CHOSEN {
                // Possibly dual optimal (the taboo rows stay zeroed, as in
                // the original)
                self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_OPTIMAL;
                return;
            }
            // pi_p = B^{-T}e_p
            self.timer_start(BTRAN_CLOCK);
            let r = u(self.row_out);
            self.row_ep.clear();
            self.row_ep.count = 1;
            self.row_ep.index[0] = self.row_out;
            self.row_ep.array[r] = 1.0;
            self.row_ep.pack_flag = true;
            if self.summary_data() {
                let d = self.ekk.info_.row_ep_density;
                self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_BTRAN_EP, &self.row_ep, d);
            }
            {
                let e = &*self.ekk;
                e.simplex_nla_.btran(&e.lp_, &e.basis_.basic_index_, &mut self.row_ep, e.info_.row_ep_density, e.factor_clock());
            }
            if self.summary_data() {
                self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_BTRAN_EP, &self.row_ep);
            }
            self.timer_stop(BTRAN_CLOCK);
            if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
                let updated_edge_weight = self.ekk.dual_edge_weight_[r];
                let computed = if self.ekk.simplex_in_scaled_space_ {
                    self.row_ep.norm2()
                } else {
                    let e = &*self.ekk;
                    e.simplex_nla_.row_ep_2norm_in_scaled_space(&e.lp_, &e.basis_.basic_index_, self.row_out, &self.row_ep)
                };
                self.ekk.dual_edge_weight_[r] = computed;
                self.computed_edge_weight = computed;
                if self.accept_dual_steepest_edge_weight(updated_edge_weight) {
                    break;
                }
            } else {
                break;
            }
        }
        // Recover the infeasibility of any taboo rows
        self.ekk.unapply_taboo_row_out(&mut self.dual_rhs.work_infeasibility);
        let r = u(self.row_out);
        self.variable_out = self.ekk.basis_.basic_index_[r];
        self.set |= h47::VARIABLE_OUT;
        let info = &self.ekk.info_;
        if info.base_value_[r] < info.base_lower_[r] {
            self.delta_primal = info.base_value_[r] - info.base_lower_[r];
            self.set |= h47::DELTA_PRIMAL;
        } else {
            self.delta_primal = info.base_value_[r] - info.base_upper_[r];
            self.set |= h47::DELTA_PRIMAL;
        }
        self.move_out = if self.delta_primal < 0.0 { -1 } else { 1 };
        let local_row_ep_density = self.row_ep.count as f64 * self.inv_solver_num_row;
        self.update_density(local_row_ep_density, |e| &mut e.info_.row_ep_density);
    }

    /// `acceptDualSteepestEdgeWeight(updated_edge_weight)`.
    pub fn accept_dual_steepest_edge_weight(&mut self, updated_edge_weight: f64) -> bool {
        let accept_weight = updated_edge_weight >= K_ACCEPT_DSE_WEIGHT_THRESHOLD * self.computed_edge_weight;
        self.ekk.assess_dse_weight_error(self.computed_edge_weight, updated_edge_weight);
        self.ekk.analysis_.dual_steepest_edge_weight_error(self.computed_edge_weight, updated_edge_weight);
        accept_weight
    }

    /// `newDevexFramework(updated_edge_weight)`.
    pub fn new_devex_framework(&self, updated_edge_weight: f64) -> bool {
        const K_MIN_ABS_NUMBER_DEVEX_ITERATIONS: HighsInt = 25;
        const K_MIN_RLV_NUMBER_DEVEX_ITERATIONS: f64 = 1e-2;
        const K_MAX_ALLOWED_DEVEX_WEIGHT_RATIO: f64 = 3.0;
        let devex_ratio = max(updated_edge_weight / self.computed_edge_weight, self.computed_edge_weight / updated_edge_weight);
        let mut i_te = crate::cxx::cast::f64_to_highs_int(self.solver_num_row as f64 / K_MIN_RLV_NUMBER_DEVEX_ITERATIONS);
        i_te = max(K_MIN_ABS_NUMBER_DEVEX_ITERATIONS, i_te);
        let accept_ratio_threshold = K_MAX_ALLOWED_DEVEX_WEIGHT_RATIO * K_MAX_ALLOWED_DEVEX_WEIGHT_RATIO;
        let accept_ratio = devex_ratio <= accept_ratio_threshold;
        let accept_it = self.num_devex_iterations <= i_te;
        !accept_ratio || !accept_it
    }

    /// `chooseColumn(row_ep)`: PRICE and CHUZC.
    pub fn choose_column(&mut self, sel: VecSel) {
        if self.rebuild_reason != 0 {
            return;
        }
        let mut row_ep = self.take_vec(sel);
        self.choose_column_with(&mut row_ep);
        self.put_vec(sel, row_ep);
    }

    fn choose_column_with(&mut self, row_ep: &mut HVector) {
        // (The debug reports are switched off by constants.)
        let debug_price_report = K_DEBUG_REPORT_OFF;
        // PRICE
        let quad_precision = false;
        self.ekk.tableau_row_price(quad_precision, row_ep, &mut self.row_ap, debug_price_report);
        // CHUZC
        // Section 0: clear, and set nonbasicMove for the free columns
        self.timer_start(CHUZC0_CLOCK);
        self.dual_row.clear();
        self.dual_row.work_delta = self.delta_primal;
        self.dual_row.create_freemove(self.ekk, row_ep);
        self.timer_stop(CHUZC0_CLOCK);
        // Section 1: pack row_ap and row_ep
        self.timer_start(CHUZC1_CLOCK);
        self.dual_row.choose_makepack(&self.row_ap, 0);
        self.dual_row.choose_makepack(row_ep, self.solver_num_col);
        let row_ep_scale = self.ekk.get_value_scale(self.dual_row.pack_count, &self.dual_row.pack_value);
        self.timer_stop(CHUZC1_CLOCK);
        // Each pass finds a pivot, suspects unboundedness, or reduces the
        // packed values
        let mut chuzc_pass: HighsInt = 0;
        loop {
            // Section 2: the candidates
            self.timer_start(CHUZC2_CLOCK);
            self.dual_row.choose_possible(self.ekk);
            self.timer_stop(CHUZC2_CLOCK);
            self.variable_in = -1;
            self.set |= h47::VARIABLE_IN;
            if self.dual_row.work_theta <= 0.0 || self.dual_row.work_count == 0 {
                self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED;
                return;
            }
            // Sections 3 and 4: the bound-flipping ratio test
            let choose_column_fail = self.dual_row.choose_final(self.ekk) != 0;
            if choose_column_fail {
                self.rebuild_reason = K_REBUILD_REASON_CHOOSE_COLUMN_FAIL;
                return;
            }
            if self.dual_row.work_pivot >= 0 {
                let growth_tolerance = self.ekk.opt().dual_simplex_pivot_growth_tolerance;
                let alpha_row = self.dual_row.work_alpha;
                let scaled_value = row_ep_scale * alpha_row;
                if scaled_value.abs() <= growth_tolerance {
                    if chuzc_pass == 0 {
                        // Make the pivotal row more accurate
                        self.ekk.analysis_.num_improve_choose_column_row_call += 1;
                        self.improve_choose_column_row(row_ep);
                    } else {
                        // Remove the pivot
                        self.ekk.analysis_.num_remove_pivot_from_pack += 1;
                        let dr = &mut self.dual_row;
                        for i in 0..u(dr.pack_count) {
                            if dr.pack_index[i] == dr.work_pivot {
                                let last = u(dr.pack_count - 1);
                                dr.pack_index[i] = dr.pack_index[last];
                                dr.pack_value[i] = dr.pack_value[last];
                                dr.pack_count -= 1;
                                break;
                            }
                        }
                    }
                    self.dual_row.work_pivot = -1;
                }
            } else {
                break;
            }
            if self.dual_row.work_pivot >= 0 || self.dual_row.pack_count <= 0 {
                break;
            }
            chuzc_pass += 1;
        }
        // Section 5: reset nonbasicMove of the free columns
        self.timer_start(CHUZC5_CLOCK);
        self.dual_row.delete_freemove(self.ekk);
        self.timer_stop(CHUZC5_CLOCK);
        self.variable_in = self.dual_row.work_pivot;
        self.set |= h47::VARIABLE_IN;
        self.alpha_row = self.dual_row.work_alpha;
        self.set |= h47::ALPHA_ROW;
        self.theta_dual = self.dual_row.work_theta;
        self.set |= h47::THETA_DUAL;
        if self.edge_weight_mode == EdgeWeightMode::Devex && !self.new_devex_framework {
            // The exact Devex weight of the pivotal row
            self.timer_start(DEVEX_WT_CLOCK);
            self.dual_row.compute_devex_weight(self.ekk, -1);
            self.computed_edge_weight = self.dual_row.computed_edge_weight;
            self.computed_edge_weight = max(1.0, self.computed_edge_weight);
            self.timer_stop(DEVEX_WT_CLOCK);
        }
    }

    /// `improveChooseColumnRow(row_ep)`.
    pub fn improve_choose_column_row(&mut self, row_ep: &mut HVector) {
        let debug_price_report = K_DEBUG_REPORT_OFF;
        self.timer_start(CHUZC5_CLOCK);
        self.dual_row.delete_freemove(self.ekk);
        self.timer_stop(CHUZC5_CLOCK);
        self.ekk.unit_btran_iterative_refinement(self.row_out, row_ep);
        let quad_precision = true;
        self.ekk.tableau_row_price(quad_precision, row_ep, &mut self.row_ap, debug_price_report);
        self.timer_start(CHUZC0_CLOCK);
        self.dual_row.clear();
        self.dual_row.work_delta = self.delta_primal;
        self.dual_row.create_freemove(self.ekk, row_ep);
        self.timer_stop(CHUZC0_CLOCK);
        self.timer_start(CHUZC1_CLOCK);
        self.dual_row.choose_makepack(&self.row_ap, 0);
        self.dual_row.choose_makepack(row_ep, self.solver_num_col);
        self.timer_stop(CHUZC1_CLOCK);
    }

    /// `chooseColumnSlice(row_ep)`: PRICE and CHUZC by slices (SIP and
    /// PAMI). With one thread the slices run first (in order), then the
    /// spawned packing of `row_ep`.
    pub fn choose_column_slice(&mut self, sel: VecSel) {
        if self.rebuild_reason != 0 {
            return;
        }
        let row_ep = self.take_vec(sel);
        self.choose_column_slice_with(&row_ep);
        self.put_vec(sel, row_ep);
    }

    fn choose_column_slice_with(&mut self, row_ep: &HVector) {
        self.timer_start(CHUZC0_CLOCK);
        self.dual_row.clear();
        self.dual_row.work_delta = self.delta_primal;
        self.dual_row.create_freemove(self.ekk, row_ep);
        self.timer_stop(CHUZC0_CLOCK);
        let local_density = row_ep.count as f64 * self.inv_solver_num_row;
        let price_strategy = self.ekk.info_.price_strategy;
        let (use_col_price, use_row_price_w_switch) = self.ekk.choose_price_technique(price_strategy, local_density);
        if self.summary_data() {
            let row_ep_count = row_ep.count;
            let density = self.ekk.info_.row_ep_density;
            let a = &mut self.ekk.analysis_;
            if use_col_price {
                a.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep_count, 0.0);
                a.num_col_price += 1;
            } else if use_row_price_w_switch {
                a.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep_count, density);
                a.num_row_price_with_switch += 1;
            } else {
                a.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep_count, density);
                a.num_row_price += 1;
            }
        }
        self.timer_start(PRICE_CHUZC1_CLOCK);
        // Row_ap: PRICE + PACK + CC1 by slice
        let quad_precision = false;
        let row_ap_density = self.ekk.info_.row_ap_density;
        for i in 0..u(self.slice_num) {
            self.slice_row_ap[i].clear();
            if use_col_price {
                self.slice_a_matrix[i].price_by_column(quad_precision, &mut self.slice_row_ap[i], row_ep, K_DEBUG_REPORT_OFF);
            } else if use_row_price_w_switch {
                self.slice_ar_matrix[i].price_by_row_with_switch(
                    quad_precision,
                    &mut self.slice_row_ap[i],
                    row_ep,
                    row_ap_density,
                    0,
                    K_HYPER_PRICE_DENSITY,
                    K_DEBUG_REPORT_OFF,
                );
            } else {
                self.slice_ar_matrix[i].price_by_row(quad_precision, &mut self.slice_row_ap[i], row_ep, K_DEBUG_REPORT_OFF);
            }
            let slice_dual_row = &mut self.slice_dual_row[i];
            slice_dual_row.clear();
            slice_dual_row.work_delta = self.delta_primal;
            slice_dual_row.choose_makepack(&self.slice_row_ap[i], self.slice_start[i]);
            slice_dual_row.choose_possible(self.ekk);
        }
        // Row_ep: PACK + CC1 (the spawned task)
        self.dual_row.choose_makepack(row_ep, self.solver_num_col);
        self.dual_row.choose_possible(self.ekk);
        if self.summary_data() {
            let mut row_ap_count: HighsInt = 0;
            for i in 0..u(self.slice_num) {
                row_ap_count += self.slice_row_ap[i].count;
            }
            self.ekk.analysis_.operation_record_after(K_SIMPLEX_NLA_PRICE_AP, row_ap_count);
        }
        // Join the CC1 results
        for i in 0..u(self.slice_num) {
            let other = std::mem::take(&mut self.slice_dual_row[i]);
            self.dual_row.choose_joinpack(&other);
            self.slice_dual_row[i] = other;
        }
        self.timer_stop(PRICE_CHUZC1_CLOCK);
        self.variable_in = -1;
        self.set |= h47::VARIABLE_IN;
        if self.dual_row.work_theta <= 0.0 || self.dual_row.work_count == 0 {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED;
            return;
        }
        let return_code = self.dual_row.choose_final(self.ekk);
        if return_code != 0 {
            self.rebuild_reason = if return_code < 0 { K_REBUILD_REASON_CHOOSE_COLUMN_FAIL } else { K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED };
            return;
        }
        if self.slice_num == 0 {
            // Only for serial code: packIndex/Value is distributed otherwise
            let num_infeasibility = self.dual_row.debug_choose_column_infeasibilities(self.ekk);
            if num_infeasibility != 0 {
                self.log_dev(
                    HighsLogType::Error,
                    "chooseFinal would create %d dual infeasibilities\n",
                    &[Arg::I(num_infeasibility as i32 as i64)],
                );
                self.timer_stop(CHUZC4D_CLOCK);
                self.rebuild_reason = K_REBUILD_REASON_CHOOSE_COLUMN_FAIL;
                return;
            }
        }
        self.timer_start(CHUZC5_CLOCK);
        self.dual_row.delete_freemove(self.ekk);
        self.timer_stop(CHUZC5_CLOCK);
        self.variable_in = self.dual_row.work_pivot;
        self.set |= h47::VARIABLE_IN;
        self.alpha_row = self.dual_row.work_alpha;
        self.set |= h47::ALPHA_ROW;
        self.theta_dual = self.dual_row.work_theta;
        self.set |= h47::THETA_DUAL;
        if self.edge_weight_mode == EdgeWeightMode::Devex && !self.new_devex_framework {
            self.timer_start(DEVEX_WT_CLOCK);
            self.dual_row.compute_devex_weight(self.ekk, -1);
            for i in 0..u(self.slice_num) {
                self.slice_dual_row[i].compute_devex_weight(self.ekk, i as HighsInt);
            }
            self.computed_edge_weight = self.dual_row.computed_edge_weight;
            for i in 0..u(self.slice_num) {
                self.computed_edge_weight += self.slice_dual_row[i].computed_edge_weight;
            }
            self.computed_edge_weight = max(1.0, self.computed_edge_weight);
            self.timer_stop(DEVEX_WT_CLOCK);
        }
    }

    /// `updateFtran()`: the pivotal column.
    pub fn update_ftran(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        self.timer_start(FTRAN_CLOCK);
        self.col_aq.clear();
        self.col_aq.pack_flag = true;
        self.ekk.lp_.a_matrix_.collect_aj(&mut self.col_aq, self.variable_in, 1.0);
        if self.summary_data() {
            let d = self.ekk.info_.col_aq_density;
            self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_FTRAN, &self.col_aq, d);
        }
        {
            let e = &*self.ekk;
            e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, &mut self.col_aq, e.info_.col_aq_density, e.factor_clock());
        }
        if self.summary_data() {
            self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_FTRAN, &self.col_aq);
        }
        let local_col_aq_density = self.col_aq.count as f64 * self.inv_solver_num_row;
        self.update_density(local_col_aq_density, |e| &mut e.info_.col_aq_density);
        self.alpha_col = self.col_aq.array[u(self.row_out)];
        self.set |= h47::ALPHA_COL;
        self.timer_stop(FTRAN_CLOCK);
    }

    /// `updateFtranBFRT()`.
    pub fn update_ftran_bfrt(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        let time_update_ftran_bfrt = self.dual_row.work_count > 0;
        if time_update_ftran_bfrt {
            self.timer_start(FTRAN_BFRT_CLOCK);
        }
        self.dual_row.update_flip(self.ekk, &mut self.col_bfrt);
        if self.col_bfrt.count != 0 {
            if self.summary_data() {
                let d = self.ekk.info_.col_bfrt_density;
                self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_FTRAN_BFRT, &self.col_bfrt, d);
            }
            {
                let e = &*self.ekk;
                e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, &mut self.col_bfrt, e.info_.col_bfrt_density, e.factor_clock());
            }
            if self.summary_data() {
                self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_FTRAN_BFRT, &self.col_bfrt);
            }
        }
        if time_update_ftran_bfrt {
            self.timer_stop(FTRAN_BFRT_CLOCK);
        }
        let local_col_bfrt_density = self.col_bfrt.count as f64 * self.inv_solver_num_row;
        self.update_density(local_col_bfrt_density, |e| &mut e.info_.col_bfrt_density);
    }

    /// `updateFtranDSE(DSE_Vector)`.
    pub fn update_ftran_dse(&mut self, sel: VecSel) {
        if self.rebuild_reason != 0 {
            return;
        }
        let mut dse = self.take_vec(sel);
        self.timer_start(FTRAN_DSE_CLOCK);
        if self.summary_data() {
            let d = self.ekk.info_.row_dse_density;
            self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_FTRAN_DSE, &dse, d);
        }
        {
            let e = &*self.ekk;
            // Apply R^{-1}
            e.simplex_nla_.unapply_basis_matrix_row_scale(&e.lp_, &mut dse);
            e.simplex_nla_.ftran_in_scaled_space(&mut dse, e.info_.row_dse_density, e.factor_clock());
        }
        if self.summary_data() {
            self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_FTRAN_DSE, &dse);
        }
        self.timer_stop(FTRAN_DSE_CLOCK);
        let local_row_dse_density = dse.count as f64 * self.inv_solver_num_row;
        self.update_density(local_row_dse_density, |e| &mut e.info_.row_dse_density);
        self.put_vec(sel, dse);
    }

    /// `updateVerify()`.
    pub fn update_verify(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        let mut trouble = self.numerical_trouble;
        let reinvert = self.ekk.reinvert_on_numerical_trouble(
            "HEkkDual::updateVerify",
            &mut trouble,
            self.alpha_col,
            self.alpha_row,
            K_NUMERICAL_TROUBLE_TOLERANCE,
        );
        self.numerical_trouble = trouble;
        self.set |= h47::NUMERICAL_TROUBLE;
        if reinvert {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
        }
    }

    /// `updateDual()`.
    pub fn update_dual(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        let vi = u(self.variable_in);
        if self.theta_dual == 0.0 {
            let amount = -self.ekk.info_.work_dual_[vi];
            self.shift_cost(self.variable_in, amount);
        } else {
            self.dual_row.update_dual(self.ekk, self.theta_dual);
            if self.ekk.info_.simplex_strategy != K_SIMPLEX_STRATEGY_DUAL_PLAIN && self.slice_price != 0 {
                for i in 0..u(self.slice_num) {
                    self.slice_dual_row[i].update_dual(self.ekk, self.theta_dual);
                }
            }
        }
        // The changes in the dual objective
        let variable_in_delta_dual = self.ekk.info_.work_dual_[vi];
        let variable_in_value = self.ekk.info_.work_value_[vi];
        let variable_in_nonbasic_flag = self.ekk.basis_.nonbasic_flag_[vi] as HighsInt;
        let mut dual_objective_value_change = variable_in_nonbasic_flag as f64 * (-variable_in_value * variable_in_delta_dual);
        dual_objective_value_change *= self.ekk.cost_scale_;
        self.ekk.info_.updated_dual_objective_value += dual_objective_value_change;
        let vo = u(self.variable_out);
        let variable_out_nonbasic_flag = self.ekk.basis_.nonbasic_flag_[vo] as HighsInt;
        if variable_out_nonbasic_flag != 0 {
            let variable_out_delta_dual = self.ekk.info_.work_dual_[vo] - self.theta_dual;
            let variable_out_value = self.ekk.info_.work_value_[vo];
            dual_objective_value_change = variable_out_nonbasic_flag as f64 * (-variable_out_value * variable_out_delta_dual);
            dual_objective_value_change *= self.ekk.cost_scale_;
            self.ekk.info_.updated_dual_objective_value += dual_objective_value_change;
        }
        self.ekk.info_.work_dual_[vi] = 0.0;
        self.ekk.info_.work_dual_[vo] = -self.theta_dual;
        self.shift_back(self.variable_out);
    }

    /// `updatePrimal(DSE_Vector)`: the primal values and edge weights.
    pub fn update_primal(&mut self, sel: VecSel) {
        if self.rebuild_reason != 0 {
            return;
        }
        let dse = self.take_vec(sel);
        self.update_primal_with(&dse);
        self.put_vec(sel, dse);
    }

    fn update_primal_with(&mut self, dse: &HVector) {
        let r = u(self.row_out);
        if self.edge_weight_mode == EdgeWeightMode::Devex {
            let updated_edge_weight = self.ekk.dual_edge_weight_[r];
            self.ekk.dual_edge_weight_[r] = self.computed_edge_weight;
            self.new_devex_framework = self.new_devex_framework(updated_edge_weight);
        }
        self.dual_rhs.update_primal(self.ekk, &self.col_bfrt, 1.0);
        self.dual_rhs.update_infeas_list(self.ekk, &self.col_bfrt);
        let info = &self.ekk.info_;
        let x_out = info.base_value_[r];
        let l_out = info.base_lower_[r];
        let u_out = info.base_upper_[r];
        self.theta_primal = (x_out - if self.delta_primal < 0.0 { l_out } else { u_out }) / self.alpha_col;
        self.set |= h47::THETA_PRIMAL;
        let ok_update_primal = self.dual_rhs.update_primal(self.ekk, &self.col_aq, self.theta_primal);
        if !ok_update_primal {
            self.rebuild_reason = K_REBUILD_REASON_EXCESSIVE_PRIMAL_VALUE;
            return;
        }
        self.ekk.update_bad_basis_change(&self.col_aq, self.theta_primal);
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            let pivot_in_scaled_space = {
                let e = &*self.ekk;
                e.simplex_nla_.pivot_in_scaled_space(&e.lp_, &e.basis_.basic_index_, &self.col_aq, self.variable_in, self.row_out)
            };
            let new_pivotal_edge_weight = self.ekk.dual_edge_weight_[r] / (pivot_in_scaled_space * pivot_in_scaled_space);
            let kai = -2.0 / pivot_in_scaled_space;
            self.ekk.update_dual_steepest_edge_weights(self.row_out, self.variable_in, &self.col_aq, new_pivotal_edge_weight, kai, &dse.array);
            self.ekk.dual_edge_weight_[r] = new_pivotal_edge_weight;
        } else if self.edge_weight_mode == EdgeWeightMode::Devex {
            // The weight for the next basis: the current (exact) weight over
            // the pivot squared
            let mut new_pivotal_edge_weight = self.ekk.dual_edge_weight_[r] / (self.alpha_col * self.alpha_col);
            new_pivotal_edge_weight = max(1.0, new_pivotal_edge_weight);
            self.ekk.update_dual_devex_weights(&self.col_aq, new_pivotal_edge_weight);
            self.ekk.dual_edge_weight_[r] = new_pivotal_edge_weight;
            self.num_devex_iterations += 1;
        }
        self.dual_rhs.update_infeas_list(self.ekk, &self.col_aq);
        // The ticks of forming the pivotal column and row_ep
        self.ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
        self.ekk.total_synthetic_tick_ += dse.synthetic_tick;
    }

    /// `shiftCost(iCol, amount)`.
    pub fn shift_cost(&mut self, i_col: HighsInt, amount: f64) {
        if amount == 0.0 && self.reuse_workspace {
            return;
        }
        self.ekk.info_.costs_shifted = true;
        if amount == 0.0 {
            return;
        }
        self.ekk.info_.work_shift_[u(i_col)] = amount;
        let shift = amount.abs();
        let a = &mut self.ekk.analysis_;
        a.net_num_single_cost_shift += 1;
        a.num_single_cost_shift += 1;
        a.sum_single_cost_shift += shift;
        a.max_single_cost_shift = max(shift, a.max_single_cost_shift);
    }

    /// `shiftBack(iCol)`.
    pub fn shift_back(&mut self, i_col: HighsInt) {
        let c = u(i_col);
        let info = &mut self.ekk.info_;
        if info.work_shift_[c] == 0.0 {
            return;
        }
        info.work_dual_[c] -= info.work_shift_[c];
        info.work_shift_[c] = 0.0;
        self.ekk.analysis_.net_num_single_cost_shift -= 1;
    }

    /// `updatePivots()`.
    pub fn update_pivots(&mut self) {
        if self.rebuild_reason != 0 {
            return;
        }
        self.ekk.transform_for_update(&mut self.col_aq, &mut self.row_ep, self.variable_in, self.row_out);
        self.ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        self.ekk.iteration_count_ += 1;
        let mut rebuild_reason = self.rebuild_reason;
        self.ekk.update_factor(&self.col_aq, &self.row_ep, self.row_out, &mut rebuild_reason);
        self.rebuild_reason = rebuild_reason;
        self.ekk.update_matrix(self.variable_in, self.variable_out);
        self.dual_row.delete_freelist(self.variable_in);
        let value = self.ekk.info_.work_value_[u(self.variable_in)] + self.theta_primal;
        self.dual_rhs.update_pivots(self.ekk, self.row_out, value);
    }

    /// `initialiseDevexFramework()`: the reference set is the basic
    /// variables.
    pub fn initialise_devex_framework(&mut self) {
        if self.ekk.node_reoptimization {
            self.ekk.status_.has_dual_steepest_edge_weights = false;
        }
        self.timer_start(DEVEX_IZ_CLOCK);
        let nt = u(self.solver_num_tot);
        self.ekk.info_.devex_index_.resize(nt, 0);
        for vr_n in 0..nt {
            let flag = self.ekk.basis_.nonbasic_flag_[vr_n] as HighsInt;
            self.ekk.info_.devex_index_[vr_n] = 1 - flag * flag;
        }
        self.ekk.dual_edge_weight_.clear();
        self.ekk.dual_edge_weight_.resize(u(self.solver_num_row), 1.0);
        self.num_devex_iterations = 0;
        self.set |= h47::NUM_DEVEX_ITERATIONS;
        self.new_devex_framework = false;
        self.minor_new_devex_framework = false;
        self.timer_stop(DEVEX_IZ_CLOCK);
    }

    /// `interpretDualEdgeWeightStrategy(strategy)`.
    pub fn interpret_dual_edge_weight_strategy(&mut self, dual_edge_weight_strategy: HighsInt) {
        let hf = HIGHSINT_FORMAT;
        if dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_CHOOSE {
            self.edge_weight_mode = EdgeWeightMode::SteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = true;
        } else if dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DANTZIG {
            self.edge_weight_mode = EdgeWeightMode::Dantzig;
        } else if dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DEVEX {
            self.edge_weight_mode = EdgeWeightMode::Devex;
        } else if dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_STEEPEST_EDGE {
            self.edge_weight_mode = EdgeWeightMode::SteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = false;
        } else {
            self.log_dev(
                HighsLogType::Info,
                &format!(
                    "HEkkDual::interpretDualEdgeWeightStrategy: unrecognised dual_edge_weight_strategy = %{hf} - using dual steepest edge with possible switch to Devex\n"
                ),
                &[Arg::I(dual_edge_weight_strategy as i64)],
            );
            self.edge_weight_mode = EdgeWeightMode::SteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = true;
        }
    }

    /// `possiblyUseLiDualSteepestEdge()`.
    pub fn possibly_use_li_dual_steepest_edge(&mut self) {
        self.ekk.info_.store_squared_primal_infeasibility = true;
        let (check, choose_row) = {
            let o = self.ekk.opt();
            (o.less_infeasible_DSE_check, o.less_infeasible_DSE_choose_row)
        };
        if check {
            let candidate = {
                let o = self.ekk.opt();
                is_less_infeasible_dse_candidate(&o.log_options, &self.ekk.lp_)
            };
            if candidate && choose_row {
                self.ekk.info_.store_squared_primal_infeasibility = false;
            }
        }
    }

    /// `computeDualInfeasibilitiesWithFixedVariableFlips()`.
    pub fn compute_dual_infeasibilities_with_fixed_variable_flips(&mut self) {
        let mut num_dual_infeasibility: HighsInt = 0;
        let mut max_dual_infeasibility = 0.0;
        let mut sum_dual_infeasibility = 0.0;
        let tolerance = self.ekk.opt().dual_feasibility_tolerance;
        let num_tot = u(self.ekk.lp_.num_col_ + self.ekk.lp_.num_row_);
        {
            let basis = &self.ekk.basis_;
            let info = &self.ekk.info_;
            for i_var in 0..num_tot {
                if basis.nonbasic_flag_[i_var] == 0 {
                    continue;
                }
                let lower = info.work_lower_[i_var];
                let upper = info.work_upper_[i_var];
                let dual = info.work_dual_[i_var];
                let dual_infeasibility = if lower == -K_HIGHS_INF && upper == K_HIGHS_INF {
                    dual.abs()
                } else {
                    -(basis.nonbasic_move_[i_var] as HighsInt) as f64 * dual
                };
                if dual_infeasibility > 0.0 {
                    if dual_infeasibility >= tolerance {
                        num_dual_infeasibility += 1;
                    }
                    max_dual_infeasibility = max(dual_infeasibility, max_dual_infeasibility);
                    sum_dual_infeasibility += dual_infeasibility;
                }
            }
        }
        let info = &mut self.ekk.info_;
        info.num_dual_infeasibilities = num_dual_infeasibility;
        info.max_dual_infeasibility = max_dual_infeasibility;
        info.sum_dual_infeasibilities = sum_dual_infeasibility;
    }

    /// `correctDualInfeasibilities(free_infeasibility_count)`: flips for
    /// fixed (and, unless phase 2 is forced, boxed) variables, cost shifts
    /// for the rest; free variables are only counted.
    pub fn correct_dual_infeasibilities(&mut self, free_infeasibility_count: &mut HighsInt) {
        let hf = HIGHSINT_FORMAT;
        *free_infeasibility_count = 0;
        let dual_feasibility_tolerance = self.ekk.opt().dual_feasibility_tolerance;
        let mut flip_dual_objective_value_change = 0.0;
        let mut shift_dual_objective_value_change = 0.0;
        let mut num_flip: HighsInt = 0;
        let mut num_shift: HighsInt = 0;
        let mut sum_flip = 0.0;
        let mut sum_shift = 0.0;
        let mut max_flip = 0.0;
        let mut max_shift = 0.0;
        let mut min_dual_infeasibility_for_flip = K_HIGHS_INF;
        let mut max_dual_infeasibility_for_flip = 0.0;
        let mut num_dual_infeasibilities_for_flip: HighsInt = 0;
        let mut sum_dual_infeasibilities_for_flip = 0.0;
        let mut num_dual_infeasibilities_for_shift: HighsInt = 0;
        let mut max_dual_infeasibility_for_shift = 0.0;
        let mut sum_dual_infeasibilities_for_shift = 0.0;
        let num_tot = self.ekk.lp_.num_col_ + self.ekk.lp_.num_row_;
        for i_var in 0..num_tot {
            let v = u(i_var);
            if self.ekk.basis_.nonbasic_flag_[v] == 0 {
                continue;
            }
            let lower = self.ekk.info_.work_lower_[v];
            let upper = self.ekk.info_.work_upper_[v];
            let current_dual = self.ekk.info_.work_dual_[v];
            let mv = self.ekk.basis_.nonbasic_move_[v] as HighsInt;
            let fixed = lower == upper;
            let boxed = lower > -K_HIGHS_INF && upper < K_HIGHS_INF;
            let free = lower == -K_HIGHS_INF && upper == K_HIGHS_INF;
            if free {
                if current_dual.abs() >= dual_feasibility_tolerance {
                    *free_infeasibility_count += 1;
                }
                continue;
            }
            let dual_infeasibility = -mv as f64 * current_dual;
            if dual_infeasibility < dual_feasibility_tolerance {
                continue;
            }
            // force_phase2 prevents flipping boxed variables when
            // correcting the first duals after cost perturbation
            if fixed || (boxed && !self.force_phase2) {
                self.ekk.flip_bound(i_var);
                let flip = upper - lower;
                let mut local_dual_objective_change = mv as f64 * flip * current_dual;
                local_dual_objective_change *= self.ekk.cost_scale_;
                flip_dual_objective_value_change += local_dual_objective_change;
                num_flip += 1;
                max_flip = max(flip.abs(), max_flip);
                sum_flip += flip.abs();
                if !fixed {
                    min_dual_infeasibility_for_flip = min(dual_infeasibility, min_dual_infeasibility_for_flip);
                    if dual_infeasibility >= dual_feasibility_tolerance {
                        num_dual_infeasibilities_for_flip += 1;
                    }
                    sum_dual_infeasibilities_for_flip += dual_infeasibility;
                    max_dual_infeasibility_for_flip = max(dual_infeasibility, max_dual_infeasibility_for_flip);
                }
                continue;
            }
            // Boxed but not fixed, or one-sided: shift
            if dual_infeasibility >= dual_feasibility_tolerance {
                num_dual_infeasibilities_for_shift += 1;
            }
            sum_dual_infeasibilities_for_shift += dual_infeasibility;
            max_dual_infeasibility_for_shift = max(dual_infeasibility, max_dual_infeasibility_for_shift);
            self.ekk.info_.costs_shifted = true;
            let shift;
            if mv == K_NONBASIC_MOVE_UP as HighsInt {
                let new_dual = (1.0 + self.ekk.random_.fraction()) * dual_feasibility_tolerance;
                shift = new_dual - current_dual;
                self.ekk.info_.work_dual_[v] = new_dual;
                self.ekk.info_.work_cost_[v] += shift;
            } else {
                let new_dual = -(1.0 + self.ekk.random_.fraction()) * dual_feasibility_tolerance;
                shift = new_dual - current_dual;
                self.ekk.info_.work_dual_[v] = new_dual;
                self.ekk.info_.work_cost_[v] += shift;
            }
            let mut local_dual_objective_change = shift * self.ekk.info_.work_value_[v];
            local_dual_objective_change *= self.ekk.cost_scale_;
            shift_dual_objective_value_change += local_dual_objective_change;
            num_shift += 1;
            max_shift = max(shift.abs(), max_shift);
            sum_shift += shift.abs();
            let direction: &[u8] = if mv == K_NONBASIC_MOVE_UP as HighsInt { b"  up" } else { b"down" };
            self.log_dev(
                HighsLogType::Verbose,
                "Move %s: cost shift = %g; objective change = %g\n",
                &[Arg::S(direction), Arg::F(shift), Arg::F(local_dual_objective_change)],
            );
        }
        {
            let a = &mut self.ekk.analysis_;
            a.num_correct_dual_primal_flip += num_flip;
            a.max_correct_dual_primal_flip = max(max_flip, a.max_correct_dual_primal_flip);
            a.min_correct_dual_primal_flip_dual_infeasibility = min(min_dual_infeasibility_for_flip, a.min_correct_dual_primal_flip_dual_infeasibility);
        }
        if num_flip != 0 && self.force_phase2 {
            self.log_dev(
                HighsLogType::Detailed,
                &format!(
                    "Performed num / max / sum = %{hf} / %g / %g flip(s) for num / min / max / sum dual infeasibility of %{hf} / %g / %g / %g; objective change = %g\n"
                ),
                &[
                    Arg::I(num_flip as i64),
                    Arg::F(max_flip),
                    Arg::F(sum_flip),
                    Arg::I(num_dual_infeasibilities_for_flip as i64),
                    Arg::F(min_dual_infeasibility_for_flip),
                    Arg::F(max_dual_infeasibility_for_flip),
                    Arg::F(sum_dual_infeasibilities_for_flip),
                    Arg::F(flip_dual_objective_value_change),
                ],
            );
        }
        {
            let a = &mut self.ekk.analysis_;
            a.num_correct_dual_cost_shift += num_shift;
            a.max_correct_dual_cost_shift = max(max_shift, a.max_correct_dual_cost_shift);
            a.max_correct_dual_cost_shift_dual_infeasibility = max(max_dual_infeasibility_for_shift, a.max_correct_dual_cost_shift_dual_infeasibility);
        }
        if num_shift != 0 {
            self.log_dev(
                HighsLogType::Detailed,
                &format!(
                    "Performed num / max / sum = %{hf} / %g / %g shift(s) for num / max / sum dual infeasibility of %{hf} / %g / %g; objective change = %g\n"
                ),
                &[
                    Arg::I(num_shift as i64),
                    Arg::F(max_shift),
                    Arg::F(sum_shift),
                    Arg::I(num_dual_infeasibilities_for_shift as i64),
                    Arg::F(max_dual_infeasibility_for_shift),
                    Arg::F(sum_dual_infeasibilities_for_shift),
                    Arg::F(shift_dual_objective_value_change),
                ],
            );
        }
        self.force_phase2 = false;
    }

    /// `proofOfPrimalInfeasibility()`.
    pub fn proof_of_primal_infeasibility(&mut self) -> bool {
        self.ekk.proof_of_primal_infeasibility_with(&mut self.row_ep, self.move_out, self.row_out)
    }

    /// `saveDualRay()`.
    pub fn save_dual_ray(&mut self) {
        self.ekk.dual_ray_record_.clear();
        self.ekk.dual_ray_record_.index = self.row_out;
        self.ekk.dual_ray_record_.sign = self.move_out;
    }

    /// `assessPhase1Optimality()`.
    pub fn assess_phase1_optimality(&mut self) {
        let hf = HIGHSINT_FORMAT;
        self.log_dev(
            HighsLogType::Info,
            &format!("Optimal in phase 1 but not jumping to phase 2 since dual objective is %10.4g: Costs perturbed = %{hf}\n"),
            &[
                Arg::F(self.ekk.info_.dual_objective_value),
                crate::simplex::hekk_debug::int_for_highsint_format(self.ekk.info_.costs_perturbed as i32),
            ],
        );
        if self.ekk.info_.costs_perturbed {
            self.cleanup();
            self.assess_phase1_optimality_unperturbed();
        } else {
            self.assess_phase1_optimality_unperturbed();
        }
        if self.dual_infeas_count <= 0 && self.solve_phase == K_SOLVE_PHASE2 {
            self.exit_phase1_reset_duals();
        }
    }

    /// `assessPhase1OptimalityUnperturbed()`.
    pub fn assess_phase1_optimality_unperturbed(&mut self) {
        let dual_objective_value = self.ekk.info_.dual_objective_value;
        if self.dual_infeas_count == 0 {
            if dual_objective_value == 0.0 {
                self.log_dev(
                    HighsLogType::Info,
                    "LP is dual feasible wrt Phase 2 bounds after removing cost perturbations so go to phase 2\n",
                    &[],
                );
                self.solve_phase = K_SOLVE_PHASE2;
            } else {
                self.log_dev(
                    HighsLogType::Info,
                    "LP is dual feasible wrt Phase 1 bounds after removing cost perturbations: dual objective is %10.4g\n",
                    &[Arg::F(dual_objective_value)],
                );
                self.ekk.compute_simplex_lp_dual_infeasible();
                let num_lp_dual_infeasibilities = self.ekk.analysis_.num_dual_phase_1_lp_dual_infeasibility;
                if num_lp_dual_infeasibilities == 0 {
                    self.log_dev(
                        HighsLogType::Info,
                        "LP is dual feasible wrt Phase 2 bounds after removing cost perturbations so go to phase 2\n",
                        &[],
                    );
                    self.solve_phase = K_SOLVE_PHASE2;
                } else {
                    // Dual infeasible: primal unbounded or infeasible
                    self.report_on_possible_lp_dual_infeasibility();
                    self.ekk.model_status_ = HighsModelStatus::UnboundedOrInfeasible;
                    self.solve_phase = K_SOLVE_PHASE_EXIT;
                }
            }
        } else {
            self.log_dev(
                HighsLogType::Info,
                "LP has %d dual feasibilities wrt Phase 1 bounds after removing cost perturbations so return to phase 1\n",
                &[Arg::I(self.dual_infeas_count as i32 as i64)],
            );
        }
    }

    /// `exitPhase1ResetDuals()`.
    pub fn exit_phase1_reset_duals(&mut self) {
        let hf = HIGHSINT_FORMAT;
        if self.ekk.info_.costs_perturbed {
            self.log_dev(HighsLogType::Info, "Costs are already perturbed in exitPhase1ResetDuals\n", &[]);
        } else {
            self.log_dev(HighsLogType::Detailed, "Re-perturbing costs when optimal in phase 1\n", &[]);
            self.ekk.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, true);
            self.ekk.compute_dual();
        }
        let num_col = self.ekk.lp_.num_col_;
        let num_tot = num_col + self.ekk.lp_.num_row_;
        let mut num_shift: HighsInt = 0;
        let mut sum_shift = 0.0;
        for i_var in 0..num_tot {
            let v = u(i_var);
            if self.ekk.basis_.nonbasic_flag_[v] == 0 {
                continue;
            }
            let lp = &self.ekk.lp_;
            let (lp_lower, lp_upper) = if i_var < num_col {
                (lp.col_lower_[v], lp.col_upper_[v])
            } else {
                let i_row = u(i_var - num_col);
                (lp.row_lower_[i_row], lp.row_upper_[i_row])
            };
            if lp_lower <= -K_HIGHS_INF && lp_upper >= K_HIGHS_INF {
                let shift = -self.ekk.info_.work_dual_[v];
                self.ekk.info_.work_dual_[v] = 0.0;
                self.ekk.info_.work_cost_[v] += shift;
                num_shift += 1;
                sum_shift += shift.abs();
                self.log_dev(
                    HighsLogType::Verbose,
                    &format!("Variable %{hf} is free: shift cost to zero dual of %g\n"),
                    &[Arg::I(i_var as i64), Arg::F(shift)],
                );
            }
        }
        if num_shift != 0 {
            self.log_dev(
                HighsLogType::Detailed,
                &format!("Performed %{hf} cost shift(s) for free variables to zero dual values: total = %g\n"),
                &[Arg::I(num_shift as i64), Arg::F(sum_shift)],
            );
            self.ekk.info_.costs_shifted = true;
        }
    }

    /// `reportOnPossibleLpDualInfeasibility()`.
    pub fn report_on_possible_lp_dual_infeasibility(&self) {
        let hf = HIGHSINT_FORMAT;
        let a = &self.ekk.analysis_;
        let lp_dual_status: &[u8] = if a.num_dual_phase_1_lp_dual_infeasibility != 0 { b"infeasible" } else { b"feasible" };
        self.log_dev(
            HighsLogType::Info,
            &format!("LP is dual %s with dual phase 1 objective %10.4g and num / max / sum dual infeasibilities = %{hf} / %9.4g / %9.4g\n"),
            &[
                Arg::S(lp_dual_status),
                Arg::F(self.ekk.info_.dual_objective_value),
                Arg::I(a.num_dual_phase_1_lp_dual_infeasibility as i64),
                Arg::F(a.max_dual_phase_1_lp_dual_infeasibility),
                Arg::F(a.sum_dual_phase_1_lp_dual_infeasibility),
            ],
        );
    }

    /// `dualInfoOk(lp)`: the dimensions of the LP, the solver and the
    /// factor agree. (The factor's are the NLA's LP's, which is the
    /// solver's in the port.)
    pub fn dual_info_ok(&self) -> bool {
        let hf = HIGHSINT_FORMAT;
        let lp = &self.ekk.lp_;
        let (lp_num_col, lp_num_row) = (lp.num_col_, lp.num_row_);
        let dimensions_ok = lp_num_col == self.solver_num_col && lp_num_row == self.solver_num_row;
        if !dimensions_ok {
            self.log_dev(
                HighsLogType::Error,
                &format!("LP-Solver dimension incompatibility (%{hf}, %{hf}) != (%{hf}, %{hf})\n"),
                &[
                    Arg::I(lp_num_col as i64),
                    Arg::I(self.solver_num_col as i64),
                    Arg::I(lp_num_row as i64),
                    Arg::I(self.solver_num_row as i64),
                ],
            );
            return false;
        }
        true
    }

    /// `bailoutOnDualObjective()`.
    pub fn bailout_on_dual_objective(&mut self) -> bool {
        if self.ekk.solve_bailout_ {
            // Already decided (time, iterations or objective bound)
        } else if self.solve_phase == K_SOLVE_PHASE2 && self.ekk.info_.updated_dual_objective_value > self.objective_bound_ {
            self.ekk.solve_bailout_ = self.reached_exact_objective_bound();
        }
        self.ekk.solve_bailout_
    }

    /// `reachedExactObjectiveBound()`.
    pub fn reached_exact_objective_bound(&mut self) -> bool {
        let hf = HIGHSINT_FORMAT;
        let use_row_ap_density = min(max(self.ekk.info_.row_ap_density, 0.01), 1.0);
        let check_frequency = crate::cxx::cast::f64_to_highs_int(1.0 / use_row_ap_density);
        let check_exact_dual_objective_value = self.num_exact_objective_bound_call_ % check_frequency == 0;
        self.num_exact_objective_bound_call_ += 1;
        if !check_exact_dual_objective_value {
            return false;
        }
        let mut reached_exact_objective_bound = false;
        let perturbed_dual_objective_value = self.ekk.info_.updated_dual_objective_value;
        let perturbed_value_residual = perturbed_dual_objective_value - self.objective_bound_;
        let mut dual_col = HVector::default();
        let mut dual_row = HVector::default();
        let exact_dual_objective_value = self.compute_exact_dual_objective_value(&mut dual_col, &mut dual_row);
        let exact_value_residual = exact_dual_objective_value - self.objective_bound_;
        let action: &[u8];
        if exact_dual_objective_value > self.objective_bound_ {
            self.log_dev(
                HighsLogType::Detailed,
                "HEkkDual::solvePhase2: %12g = Objective > ObjectiveUB = %12g\n",
                &[Arg::F(self.ekk.info_.updated_dual_objective_value), Arg::F(self.objective_bound_)],
            );
            action = b"Have DualUB bailout";
            if self.ekk.info_.costs_perturbed || self.ekk.info_.costs_shifted {
                // Remove cost perturbation and shifts
                self.ekk.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
            }
            // The duals as computed for the exact objective
            for i in 0..u(self.solver_num_col) {
                self.ekk.info_.work_dual_[i] = self.ekk.info_.work_cost_[i] - dual_row.array[i];
            }
            for i in u(self.solver_num_col)..u(self.solver_num_tot) {
                self.ekk.info_.work_dual_[i] = -dual_col.array[i - u(self.solver_num_col)];
            }
            // Any dual infeasibilities can be removed by a bound flip
            self.force_phase2 = false;
            let mut count = 0;
            self.correct_dual_infeasibilities(&mut count);
            self.dual_infeas_count = count;
            reached_exact_objective_bound = true;
            self.ekk.model_status_ = HighsModelStatus::ObjectiveBound;
        } else {
            action = b"No   DualUB bailout";
        }
        self.log_dev(
            HighsLogType::Info,
            &format!("%s on iteration %{hf}: Density %11.4g; Frequency %{hf}: Residual(Perturbed = %g; Exact = %g)\n"),
            &[
                Arg::S(action),
                Arg::I(self.ekk.iteration_count_ as i64),
                Arg::F(use_row_ap_density),
                Arg::I(check_frequency as i64),
                Arg::F(perturbed_value_residual),
                Arg::F(exact_value_residual),
            ],
        );
        reached_exact_objective_bound
    }

    /// `computeExactDualObjectiveValue(dual_col, dual_row)`.
    pub fn compute_exact_dual_objective_value(&mut self, dual_col: &mut HVector, dual_row: &mut HVector) -> f64 {
        let hf = HIGHSINT_FORMAT;
        // As if the objective had been negated for a maximization
        let sense: HighsInt = if self.ekk.lp_.sense_ == ObjSense::Minimize { 1 } else { -1 };
        let (num_col, num_row) = (self.ekk.lp_.num_col_, self.ekk.lp_.num_row_);
        dual_col.setup(num_row);
        dual_col.clear();
        for i_row in 0..num_row {
            let i_var = self.ekk.basis_.basic_index_[u(i_row)];
            if i_var < num_col {
                let value = sense as f64 * self.ekk.lp_.col_cost_[u(i_var)];
                if value != 0.0 {
                    dual_col.array[u(i_row)] = value;
                    dual_col.index[u(dual_col.count)] = i_row;
                    dual_col.count += 1;
                }
            }
        }
        let num_tot = num_col + num_row;
        dual_row.setup(num_col);
        dual_row.clear();
        if dual_col.count != 0 {
            let quad_precision = false;
            let expected_density = 1.0;
            {
                let e = &*self.ekk;
                e.simplex_nla_.btran(&e.lp_, &e.basis_.basic_index_, dual_col, expected_density, None);
            }
            self.ekk.lp_.a_matrix_.price_by_column(quad_precision, dual_row, dual_col, K_DEBUG_REPORT_OFF);
        }
        self.ekk.compute_simplex_dual_infeasible();
        if self.ekk.info_.num_dual_infeasibilities > 0 {
            let info = &self.ekk.info_;
            self.log_dev(
                HighsLogType::Info,
                "When computing exact dual objective, the unperturbed costs yield num / max / sum dual infeasibilities = %d / %g / %g\n",
                &[Arg::I(info.num_dual_infeasibilities as i32 as i64), Arg::F(info.max_dual_infeasibility), Arg::F(info.sum_dual_infeasibilities)],
            );
        }
        let small_matrix_value = self.ekk.opt().small_matrix_value;
        let lp = &self.ekk.lp_;
        let basis = &self.ekk.basis_;
        let info = &self.ekk.info_;
        let mut dual_objective = HighsCDouble::from(sense as f64 * lp.offset_);
        let mut norm_dual = 0.0;
        let mut norm_delta_dual = 0.0;
        for i_col in 0..u(num_col) {
            if basis.nonbasic_flag_[i_col] == 0 {
                continue;
            }
            let exact_dual = sense as f64 * lp.col_cost_[i_col] - dual_row.array[i_col];
            let active_value = if exact_dual > small_matrix_value {
                lp.col_lower_[i_col]
            } else if exact_dual < -small_matrix_value {
                lp.col_upper_[i_col]
            } else {
                info.work_value_[i_col]
            };
            if highs_is_infinity(active_value.abs()) {
                return -K_HIGHS_INF;
            }
            let residual = (exact_dual - info.work_dual_[i_col]).abs();
            norm_dual += exact_dual.abs();
            norm_delta_dual += residual;
            if residual > 1e10 {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!("Col %4{hf}: ExactDual = %11.4g; WorkDual = %11.4g; Residual = %11.4g\n"),
                    &[Arg::I(i_col as i64), Arg::F(exact_dual), Arg::F(info.work_dual_[i_col]), Arg::F(residual)],
                );
            }
            dual_objective += active_value * exact_dual;
        }
        for i_var in num_col..num_tot {
            let v = u(i_var);
            if basis.nonbasic_flag_[v] == 0 {
                continue;
            }
            let i_row = u(i_var - num_col);
            let exact_dual = dual_col.array[i_row];
            let active_value = if exact_dual > small_matrix_value {
                lp.row_lower_[i_row]
            } else if exact_dual < -small_matrix_value {
                lp.row_upper_[i_row]
            } else {
                -info.work_value_[v]
            };
            if highs_is_infinity(active_value.abs()) {
                return -K_HIGHS_INF;
            }
            let residual = (exact_dual + info.work_dual_[v]).abs();
            norm_dual += exact_dual.abs();
            norm_delta_dual += residual;
            if residual > 1e10 {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!("Row %4{hf}: ExactDual = %11.4g; WorkDual = %11.4g; Residual = %11.4g\n"),
                    &[Arg::I(i_row as i64), Arg::F(exact_dual), Arg::F(info.work_dual_[v]), Arg::F(residual)],
                );
            }
            dual_objective += active_value * exact_dual;
        }
        let relative_delta = norm_delta_dual / max(norm_dual, 1.0);
        if relative_delta > 1e-3 {
            self.log_dev(
                HighsLogType::Warning,
                "||exact dual vector|| = %g; ||delta dual vector|| = %g: ratio = %g\n",
                &[Arg::F(norm_dual), Arg::F(norm_delta_dual), Arg::F(relative_delta)],
            );
        }
        f64::from(dual_objective)
    }

    /// `debugDualSimplex(message, initialise)`.
    pub fn debug_dual_simplex(&self, message: &str, initialise: bool) -> HighsDebugStatus {
        let return_status = self.ekk.debug_simplex(message, self.algorithm, self.solve_phase, initialise);
        if return_status == HighsDebugStatus::LogicalError {
            return return_status;
        }
        if initialise {
            return return_status;
        }
        HighsDebugStatus::Ok
    }

    /// `isBadBasisChange()`.
    pub fn is_bad_basis_change(&mut self) -> bool {
        self.ekk.is_bad_basis_change(SimplexAlgorithm::Dual, self.variable_in, self.row_out, self.rebuild_reason)
    }

    /// `assessPossiblyDualUnbounded()`: dual unbounded in phase 2 after a
    /// fresh rebuild means primal infeasibility, if it can be proved.
    pub fn assess_possibly_dual_unbounded(&mut self) {
        if self.solve_phase != K_SOLVE_PHASE2 {
            return;
        }
        if !self.ekk.status_.has_fresh_rebuild {
            return;
        }
        let proof_of_infeasibility = self.proof_of_primal_infeasibility();
        if proof_of_infeasibility {
            self.solve_phase = K_SOLVE_PHASE_EXIT;
            self.save_dual_ray();
            self.ekk.model_status_ = HighsModelStatus::Infeasible;
        } else {
            // A spurious claim: make the row taboo, and prevent a rebuild
            self.ekk.add_bad_basis_change(
                self.row_out,
                self.variable_out,
                self.variable_in,
                BadBasisChangeReason::FailedInfeasibilityProof,
                true,
            );
            self.rebuild_reason = K_REBUILD_REASON_NO;
        }
    }
}
