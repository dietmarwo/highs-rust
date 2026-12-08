//! Port of `simplex/HEkkPrimal.cpp` and `HEkkPrimal.h`: the primal simplex
//! solver.
//!
//! # Differences in form (not in behaviour)
//!
//! - The original holds a reference to the `HEkk` instance and a pointer to
//!   its analysis; the port holds `&mut HEkk` and reads both directly.
//! - Where a method takes an `HVector&` that is one of the solver's own
//!   vectors (`col_steepest_edge`), the port moves the vector out for the
//!   call.
//! - **Members without initialisers** (H47). `solve_phase`, the pivot data
//!   (`row_out`, `variable_in`, `variable_out`, `theta_primal`,
//!   `theta_dual`, `alpha_col`, `alpha_row`, `numericalTrouble`) and
//!   `num_devex_iterations_` (set only for Devex) have none. The first
//!   rebuild report copies them into the analysis before an iteration sets
//!   them; after bound flips only, `alpha_row` is still unset; and with
//!   Dantzig or steepest edge weights every report copies
//!   `num_devex_iterations_`. They decide nothing. The port starts them at
//!   zero, as the original's are where `HEkk::solve` builds its solvers
//!   (the gate's shim zeroes the stack). A solver built inside another
//!   solver's `solve` (the dual's primal cleanup, the primal's dual cleanup)
//!   finds there what earlier calls left: the port records which of these
//!   members it has set (`set`), and `HEkk::solve` notes an analysis that
//!   still holds unset ones when it returns, so that gates reject the case.
//! - **Hyper-sparse CHUZC** is ported but not used: `rebuild` sets
//!   `use_hyper_chuzc` to false in both phases, as the original does.
//! - **The steepest edge weight check** runs at every update with steepest
//!   edge weights whatever the debug level: the original forces it with a
//!   constant. It draws from the solver's own `random_`, FTRANs a few
//!   columns (updating `col_aq_density`) and may print.

use crate::cxx::printf::{printf, Arg};
use crate::cxx::{max, min};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::hconst::*;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::simplex::hekk::{h47, u, HEkk};
use crate::simplex::hekk_dual::HEkkDual;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sort::{add_to_decreasing_heap, sort_decreasing_heap};
use crate::util::highs_sparse_matrix::K_HYPER_PRICE_DENSITY;
use crate::util::hset::HSet;
use crate::util::hvector::HVector;

/// `algorithm` of `HEkkPrimal.h`.
const ALGORITHM: SimplexAlgorithm = SimplexAlgorithm::Primal;
/// `max_num_hyper_chuzc_candidates`.
const MAX_NUM_HYPER_CHUZC_CANDIDATES: HighsInt = 50;
/// `report_hyper_chuzc`.
const REPORT_HYPER_CHUZC: bool = false;
/// `primal_correction_strategy`.
const PRIMAL_CORRECTION_STRATEGY: HighsInt = K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_ALWAYS;
/// `check_iter`.
const CHECK_ITER: HighsInt = 9999999;
/// `check_column`.
const CHECK_COLUMN: HighsInt = -2133;

/// `std::pair<double, HighsInt>`'s `operator<`.
fn pair_less(a: &(f64, HighsInt), b: &(f64, HighsInt)) -> bool {
    a.0 < b.0 || (!(b.0 < a.0) && a.1 < b.1)
}

/// `-int8 * double` as the original evaluates it (the flag or move is
/// promoted to `int`, negated, then converted).
fn neg_i8_times(m: i8, v: f64) -> f64 {
    (-(m as HighsInt)) as f64 * v
}

pub struct HEkkPrimal<'a> {
    pub ekk: &'a mut HEkk,
    pub num_col: HighsInt,
    pub num_row: HighsInt,
    pub num_tot: HighsInt,
    pub solve_phase: HighsInt,
    pub edge_weight_mode: EdgeWeightMode,
    pub primal_feasibility_tolerance: f64,
    pub dual_feasibility_tolerance: f64,
    pub objective_target_: f64,
    pub rebuild_reason: HighsInt,
    pub variable_in: HighsInt,
    pub move_in: HighsInt,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub move_out: HighsInt,
    pub theta_dual: f64,
    pub theta_primal: f64,
    pub value_in: f64,
    pub alpha_col: f64,
    pub alpha_row: f64,
    pub numerical_trouble: f64,
    pub num_flip_since_rebuild: HighsInt,
    pub ph1_sorter_r: Vec<(f64, HighsInt)>,
    pub ph1_sorter_t: Vec<(f64, HighsInt)>,
    pub edge_weight_: Vec<f64>,
    pub num_devex_iterations_: HighsInt,
    pub num_bad_devex_weight_: HighsInt,
    pub devex_index_: Vec<HighsInt>,
    pub num_free_col: HighsInt,
    pub nonbasic_free_col_set: HSet,
    pub use_hyper_chuzc: bool,
    pub initialise_hyper_chuzc: bool,
    pub done_next_chuzc: bool,
    pub num_hyper_chuzc_candidates: HighsInt,
    pub hyper_chuzc_candidate: Vec<HighsInt>,
    pub hyper_chuzc_measure: Vec<f64>,
    pub hyper_chuzc_candidate_set: HSet,
    pub max_hyper_chuzc_non_candidate_measure: f64,
    pub max_changed_measure_value: f64,
    pub max_changed_measure_column: HighsInt,
    pub row_ep: HVector,
    pub row_ap: HVector,
    pub col_aq: HVector,
    pub col_basic_feasibility_change: HVector,
    pub row_basic_feasibility_change: HVector,
    pub col_steepest_edge: HVector,
    pub random_: HighsRandom,
    pub max_max_local_primal_infeasibility_: f64,
    pub max_max_ignored_violation_: f64,
    pub max_max_primal_correction_: f64,
    pub last_header_iteration_count_: HighsInt,
    pub debug_max_relative_primal_steepest_edge_weight_error: f64,
    /// Port only (H47): built while another solver's `solve` runs (in its
    /// frame, where the original's members without initialisers hold what
    /// earlier calls left); and the `h47` bits of those members set so far.
    nested: bool,
    set: u32,
}

impl<'a> HEkkPrimal<'a> {
    /// The constructor `HEkkPrimal(simplex)`.
    pub fn new(ekk: &'a mut HEkk) -> Self {
        let nested = ekk.solver_depth_ > 0;
        let mut p = HEkkPrimal {
            ekk,
            num_col: 0,
            num_row: 0,
            num_tot: 0,
            solve_phase: 0,
            edge_weight_mode: EdgeWeightMode::Dantzig,
            primal_feasibility_tolerance: 0.0,
            dual_feasibility_tolerance: 0.0,
            objective_target_: 0.0,
            rebuild_reason: 0,
            variable_in: 0,
            move_in: 0,
            row_out: 0,
            variable_out: 0,
            move_out: 0,
            theta_dual: 0.0,
            theta_primal: 0.0,
            value_in: 0.0,
            alpha_col: 0.0,
            alpha_row: 0.0,
            numerical_trouble: 0.0,
            num_flip_since_rebuild: 0,
            ph1_sorter_r: Vec::new(),
            ph1_sorter_t: Vec::new(),
            edge_weight_: Vec::new(),
            num_devex_iterations_: 0,
            num_bad_devex_weight_: 0,
            devex_index_: Vec::new(),
            num_free_col: 0,
            nonbasic_free_col_set: HSet::new(),
            use_hyper_chuzc: false,
            initialise_hyper_chuzc: false,
            done_next_chuzc: false,
            num_hyper_chuzc_candidates: 0,
            hyper_chuzc_candidate: Vec::new(),
            hyper_chuzc_measure: Vec::new(),
            hyper_chuzc_candidate_set: HSet::new(),
            max_hyper_chuzc_non_candidate_measure: 0.0,
            max_changed_measure_value: 0.0,
            max_changed_measure_column: 0,
            row_ep: HVector::default(),
            row_ap: HVector::default(),
            col_aq: HVector::default(),
            col_basic_feasibility_change: HVector::default(),
            row_basic_feasibility_change: HVector::default(),
            col_steepest_edge: HVector::default(),
            random_: HighsRandom::default(),
            max_max_local_primal_infeasibility_: 0.0,
            max_max_ignored_violation_: 0.0,
            max_max_primal_correction_: 0.0,
            last_header_iteration_count_: 0,
            debug_max_relative_primal_steepest_edge_weight_error: 0.0,
            nested,
            set: 0,
        };
        p.initialise_instance();
        p
    }

    fn log_dev(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        self.ekk.log_dev(t, format, args);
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
        // Assumes that the LP has a positive number of rows
        if self.ekk.is_unconstrained_lp() {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        if !self.ekk.status_.has_invert {
            self.log_dev(HighsLogType::Error, "HEkkPrimal::solve called without INVERT\n", &[]);
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        if self.debug_primal_simplex("Initialise", true) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        // Get the nonbasic free column set
        self.get_nonbasic_free_column_set();
        let primal_feasibility_tolerance_option = self.ekk.opt().primal_feasibility_tolerance;
        let primal_feasible_with_unperturbed_bounds = self.ekk.info_.num_primal_infeasibilities == 0;
        let force_phase2 = pass_force_phase2
            || self.ekk.info_.max_primal_infeasibility * self.ekk.info_.max_primal_infeasibility < primal_feasibility_tolerance_option;
        // Near-optimal: few small dual infeasibilities and no primal
        // infeasibilities (or phase 2 forced, when any are shifted)
        let no_simplex_primal_infeasibilities = primal_feasible_with_unperturbed_bounds || force_phase2;
        let near_optimal = self.ekk.info_.num_dual_infeasibilities < 1000
            && self.ekk.info_.max_dual_infeasibility < 1e-3
            && no_simplex_primal_infeasibilities;
        // (The unperturbed primal infeasibility data are for a report that
        // a constant switches off.)
        if near_optimal {
            let info = &self.ekk.info_;
            self.log_dev(
                HighsLogType::Detailed,
                &format!("Primal feasible and num / max / sum dual infeasibilities of %{hf} / %g / %g, so near-optimal\n"),
                &[Arg::I(info.num_dual_infeasibilities as i64), Arg::F(info.max_dual_infeasibility), Arg::F(info.sum_dual_infeasibilities)],
            );
        }
        // Perturb bounds according to whether the solution is near-optimal
        let perturb_bounds = !near_optimal;
        if !perturb_bounds {
            self.log_dev(HighsLogType::Detailed, "Near-optimal, so don't use bound perturbation\n", &[]);
        }
        if perturb_bounds && self.ekk.info_.primal_simplex_bound_perturbation_multiplier != 0.0 {
            self.ekk.initialise_bound(SimplexAlgorithm::Primal, K_SOLVE_PHASE_UNKNOWN, perturb_bounds);
            self.ekk.initialise_nonbasic_value_and_move();
            self.ekk.compute_primal();
            self.ekk.compute_simplex_primal_infeasible();
        }
        // First point at which a non-error return can occur
        if self.ekk.bailout() {
            return self.ekk.return_from_solve(HighsStatus::Warning);
        }
        let mut num_primal_infeasibility = self.ekk.info_.num_primal_infeasibilities;
        self.solve_phase = if num_primal_infeasibility > 0 { K_SOLVE_PHASE1 } else { K_SOLVE_PHASE2 };
        if force_phase2 {
            // Any primal infeasibilities are small, so are shifted
            self.solve_phase = K_SOLVE_PHASE2;
            // (A report on forcing phase 2 is switched off by a constant.)
        }
        if self.ekk.debug_ok_for_solve(ALGORITHM, self.solve_phase) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        // The copy of scattered edge weights for backtracking
        self.ekk.info_.backtracking_basis_edge_weight_.resize(u(self.num_tot), 0.0);
        // The column header for iteration reports, and the records for
        // primal correction reporting
        self.local_report_iter(true);
        self.correct_primal(true);
        while self.solve_phase != 0 {
            let it0 = self.ekk.iteration_count_;
            // The updated objective value is not known in a new phase
            self.ekk.status_.has_primal_objective_value = false;
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                // The phase from the number of primal infeasibilities
                self.ekk.compute_simplex_primal_infeasible();
                num_primal_infeasibility = self.ekk.info_.num_primal_infeasibilities;
                self.solve_phase = if num_primal_infeasibility > 0 { K_SOLVE_PHASE1 } else { K_SOLVE_PHASE2 };
                if self.ekk.info_.backtracking_ {
                    // Backtracking
                    self.ekk.initialise_cost(SimplexAlgorithm::Primal, self.solve_phase, false);
                    self.ekk.initialise_nonbasic_value_and_move();
                    self.ekk.info_.backtracking_ = false;
                }
            }
            if self.solve_phase == K_SOLVE_PHASE1 {
                self.solve_phase1();
                self.ekk.info_.primal_phase1_iteration_count += self.ekk.iteration_count_ - it0;
            } else if self.solve_phase == K_SOLVE_PHASE2 {
                self.solve_phase2();
                self.ekk.info_.primal_phase2_iteration_count += self.ekk.iteration_count_ - it0;
            } else {
                // Should only be phase 1 or 2
                self.ekk.model_status_ = HighsModelStatus::SolveError;
                return self.ekk.return_from_solve(HighsStatus::Error);
            }
            // Return if bailing out from solve
            if self.ekk.solve_bailout_ {
                return self.ekk.return_from_solve(HighsStatus::Warning);
            }
            if self.solve_phase == K_SOLVE_PHASE_TABOO_BASIS {
                // Only basis change is taboo
                self.log_dev(HighsLogType::Info, "HEkkPrimal::solve Only basis change is taboo\n", &[]);
                self.ekk.model_status_ = HighsModelStatus::Unknown;
                return self.ekk.return_from_solve(HighsStatus::Warning);
            }
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                self.ekk.model_status_ = HighsModelStatus::SolveError;
                return self.ekk.return_from_solve(HighsStatus::Error);
            }
            if self.solve_phase == K_SOLVE_PHASE_EXIT {
                // No optimal solution: if infeasible, save the phase 1 duals
                // before they are overwritten
                if self.ekk.model_status_ == HighsModelStatus::Infeasible {
                    self.ekk.primal_phase1_dual_ = self.ekk.info_.work_dual_.clone();
                }
                break;
            }
            if self.solve_phase == K_SOLVE_PHASE_OPTIMAL_CLEANUP {
                // Primal infeasibilities after phase 2: the dual simplex
                // cleans up
                break;
            }
        }
        if self.solve_phase == K_SOLVE_PHASE_OPTIMAL {
            self.ekk.model_status_ = HighsModelStatus::Optimal;
        }
        if self.solve_phase == K_SOLVE_PHASE_OPTIMAL_CLEANUP {
            {
                let info = &self.ekk.info_;
                self.log_dev(
                    HighsLogType::Info,
                    &format!("HEkkPrimal:: Using dual simplex to try to clean up num / max / sum = %{hf} / %g / %g primal infeasibilities\n"),
                    &[Arg::I(info.num_primal_infeasibilities as i64), Arg::F(info.max_primal_infeasibility), Arg::F(info.sum_primal_infeasibilities)],
                );
            }
            self.ekk.compute_primal_objective_value();
            let mut return_status = HighsStatus::Ok;
            // Switch off any cost perturbation
            let save_dual_simplex_cost_perturbation_multiplier = self.ekk.info_.dual_simplex_cost_perturbation_multiplier;
            self.ekk.info_.dual_simplex_cost_perturbation_multiplier = 0.0;
            let simplex_strategy = self.ekk.info_.simplex_strategy;
            self.ekk.info_.simplex_strategy = K_SIMPLEX_STRATEGY_DUAL_PLAIN;
            let call_status = HEkkDual::new(self.ekk).solve(true);
            // Restore any cost perturbation
            self.ekk.info_.dual_simplex_cost_perturbation_multiplier = save_dual_simplex_cost_perturbation_multiplier;
            self.ekk.info_.simplex_strategy = simplex_strategy;
            return_status = {
                let opt = self.ekk.opt();
                interpret_call_status(&opt.log_options, call_status, return_status, "HEkkDual::solve")
            };
            // Reset called_return_from_solve_: it is called for this solve
            self.ekk.called_return_from_solve_ = false;
            if return_status != HighsStatus::Ok {
                return self.ekk.return_from_solve(return_status);
            }
            let info = &self.ekk.info_;
            if self.ekk.model_status_ == HighsModelStatus::Optimal && info.num_primal_infeasibilities + info.num_dual_infeasibilities != 0 {
                self.log_dev(
                    HighsLogType::Warning,
                    &format!(
                        "HEkkPrimal:: Dual simplex clean up yields  optimality, but with %{hf} (max %g) primal infeasibilities and %{hf} (max %g) dual infeasibilities\n"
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
        if self.ekk.debug_ok_for_solve(ALGORITHM, self.solve_phase) == HighsDebugStatus::LogicalError {
            return self.ekk.return_from_solve(HighsStatus::Error);
        }
        self.ekk.return_from_solve(HighsStatus::Ok)
    }

    /// `initialiseInstance()`.
    pub fn initialise_instance(&mut self) {
        let hf = HIGHSINT_FORMAT;
        self.num_col = self.ekk.lp_.num_col_;
        self.num_row = self.ekk.lp_.num_row_;
        self.num_tot = self.num_col + self.num_row;
        // Set up the local vectors
        let (nr, nc) = (self.num_row, self.num_col);
        self.col_aq.setup(nr);
        self.row_ep.setup(nr);
        self.row_ap.setup(nc);
        self.col_basic_feasibility_change.setup(nr);
        self.row_basic_feasibility_change.setup(nc);
        self.col_steepest_edge.setup(nr);
        self.ph1_sorter_r.reserve(u(nr));
        self.ph1_sorter_t.reserve(u(nr));
        self.num_free_col = 0;
        for i_col in 0..u(self.num_tot) {
            if self.ekk.info_.work_lower_[i_col] == -K_HIGHS_INF && self.ekk.info_.work_upper_[i_col] == K_HIGHS_INF {
                // Free column
                self.num_free_col += 1;
            }
        }
        // The HSet instances, with the debug option
        let (debug, output_flag) = {
            let o = self.ekk.opt();
            (o.highs_debug_level > K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt, o.output_flag.get())
        };
        if self.num_free_col != 0 {
            self.log_dev(HighsLogType::Info, &format!("HEkkPrimal:: LP has %{hf} free columns\n"), &[Arg::I(self.num_free_col as i64)]);
            self.nonbasic_free_col_set.setup(self.num_free_col, self.num_tot, output_flag, None, debug, true);
        }
        // The hyper-sparse CHUZC data
        self.hyper_chuzc_candidate.resize(u(1 + MAX_NUM_HYPER_CHUZC_CANDIDATES), 0);
        self.hyper_chuzc_measure.resize(u(1 + MAX_NUM_HYPER_CHUZC_CANDIDATES), 0.0);
        self.hyper_chuzc_candidate_set.setup(MAX_NUM_HYPER_CHUZC_CANDIDATES, self.num_tot, output_flag, None, debug, true);
    }

    /// `initialiseSolve()`.
    pub fn initialise_solve(&mut self) {
        let (pft, dft, objective_target, edge_weight_strategy) = {
            let o = self.ekk.opt();
            (o.primal_feasibility_tolerance, o.dual_feasibility_tolerance, o.objective_target, o.simplex_primal_edge_weight_strategy)
        };
        self.primal_feasibility_tolerance = pft;
        self.dual_feasibility_tolerance = dft;
        self.objective_target_ = (self.ekk.lp_.sense_ as HighsInt) as f64 * objective_target;
        self.ekk.status_.has_primal_objective_value = false;
        self.ekk.status_.has_dual_objective_value = false;
        self.ekk.model_status_ = HighsModelStatus::Notset;
        self.ekk.solve_bailout_ = false;
        self.ekk.called_return_from_solve_ = false;
        self.ekk.exit_algorithm_ = SimplexAlgorithm::Primal;
        self.rebuild_reason = K_REBUILD_REASON_NO;
        if !self.ekk.status_.has_dual_steepest_edge_weights {
            // No dual weights to maintain, but the vectors are used around
            // factorization and backtracking
            self.ekk.dual_edge_weight_.clear();
            self.ekk.dual_edge_weight_.resize(u(self.num_row), 1.0);
            self.ekk.scattered_dual_edge_weight_.resize(u(self.num_tot), 0.0);
        }
        if edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_CHOOSE || edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DEVEX {
            // By default, use Devex
            self.edge_weight_mode = EdgeWeightMode::Devex;
        } else if edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DANTZIG {
            self.edge_weight_mode = EdgeWeightMode::Dantzig;
        } else {
            // (Only steepest edge is left: asserted in the original.)
            self.edge_weight_mode = EdgeWeightMode::SteepestEdge;
        }
        if self.edge_weight_mode == EdgeWeightMode::Dantzig {
            self.edge_weight_.clear();
            self.edge_weight_.resize(u(self.num_tot), 1.0);
        } else if self.edge_weight_mode == EdgeWeightMode::Devex {
            self.initialise_devex_framework();
        } else if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            self.compute_primal_steepest_edge_weights();
        }
    }

    /// `solvePhase1()`.
    pub fn solve_phase1(&mut self) {
        // The updated objective value is not known in a new phase
        self.ekk.status_.has_primal_objective_value = false;
        self.ekk.status_.has_dual_objective_value = false;
        // Possibly bail out at once if the iteration limit is the count
        if self.ekk.bailout() {
            return;
        }
        self.log_dev(HighsLogType::Detailed, "primal-phase1-start\n", &[]);
        // Save the initial basis in case of backtracking
        if !self.ekk.info_.valid_backtracking_basis_ {
            self.ekk.put_backtracking_basis();
        }
        loop {
            // solve_phase = error if the basis matrix is singular
            self.rebuild();
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                return;
            }
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                return;
            }
            if self.ekk.bailout() {
                return;
            }
            // No primal infeasibilities found in rebuild: phase 2
            if self.solve_phase == K_SOLVE_PHASE2 {
                break;
            }
            loop {
                self.iterate();
                if self.ekk.bailout() {
                    return;
                }
                if self.solve_phase == K_SOLVE_PHASE_ERROR {
                    return;
                }
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            // Fresh data from rebuild and no flips: possibly done
            let finished = self.ekk.status_.has_fresh_rebuild && self.num_flip_since_rebuild == 0 && !self.ekk.rebuild_refactor(self.rebuild_reason);
            if finished && self.ekk.taboo_bad_basis_change() {
                // The only basis change possible is taboo
                self.solve_phase = K_SOLVE_PHASE_TABOO_BASIS;
                return;
            }
            if finished {
                break;
            }
        }
        if self.debug_primal_simplex("End of solvePhase1", false) == HighsDebugStatus::LogicalError {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            return;
        }
        if self.solve_phase == K_SOLVE_PHASE1 {
            // Whether primal infeasibility has been identified
            if self.variable_in < 0 {
                // Optimal in phase 1, so there are primal infeasibilities
                if self.ekk.info_.bounds_shifted || self.ekk.info_.bounds_perturbed {
                    // Remove any bound shifts or perturbations and return to
                    // phase 1
                    self.cleanup();
                } else {
                    self.ekk.model_status_ = HighsModelStatus::Infeasible;
                    self.solve_phase = K_SOLVE_PHASE_EXIT;
                }
            }
        }
        if self.solve_phase == K_SOLVE_PHASE2 {
            // Bound perturbation may have been prevented to avoid
            // cleanup-perturbation loops
            if !self.ekk.info_.allow_bound_perturbation {
                self.log_dev(HighsLogType::Warning, "Moving to phase 2, but not allowing bound perturbation\n", &[]);
            }
        }
    }

    /// `solvePhase2()`.
    pub fn solve_phase2(&mut self) {
        // The updated objective value is not known in a new phase
        self.ekk.status_.has_primal_objective_value = false;
        self.ekk.status_.has_dual_objective_value = false;
        // Possibly bail out at once if the iteration limit is the count
        if self.ekk.bailout() {
            return;
        }
        self.log_dev(HighsLogType::Detailed, "primal-phase2-start\n", &[]);
        self.phase2_update_primal(true);
        // Save the initial basis in case of backtracking
        if !self.ekk.info_.valid_backtracking_basis_ {
            self.ekk.put_backtracking_basis();
        }
        loop {
            // solve_phase = error if the basis matrix is singular
            self.rebuild();
            if self.solve_phase == K_SOLVE_PHASE_ERROR {
                return;
            }
            if self.solve_phase == K_SOLVE_PHASE_UNKNOWN {
                return;
            }
            if self.ekk.bailout() {
                return;
            }
            // Primal infeasibilities found in rebuild: phase 1
            if self.solve_phase == K_SOLVE_PHASE1 {
                break;
            }
            loop {
                self.iterate();
                if self.ekk.bailout() {
                    return;
                }
                if self.solve_phase == K_SOLVE_PHASE_ERROR {
                    return;
                }
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            // Fresh data from rebuild and no flips: possibly done
            let finished = self.ekk.status_.has_fresh_rebuild && self.num_flip_since_rebuild == 0 && !self.ekk.rebuild_refactor(self.rebuild_reason);
            if finished && self.ekk.taboo_bad_basis_change() {
                // The only basis change possible is taboo
                self.solve_phase = K_SOLVE_PHASE_TABOO_BASIS;
                return;
            }
            if finished {
                break;
            }
        }
        if self.debug_primal_simplex("End of solvePhase2", false) == HighsDebugStatus::LogicalError {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            return;
        }
        if self.solve_phase == K_SOLVE_PHASE1 {
            self.log_dev(HighsLogType::Detailed, "primal-return-phase1\n", &[]);
        } else if self.variable_in == -1 {
            // No candidate in CHUZC, even after rebuild: probably optimal
            self.log_dev(HighsLogType::Detailed, "primal-phase-2-optimal\n", &[]);
            // Remove any bound perturbations and see if still primal feasible
            self.cleanup();
            if self.ekk.info_.num_primal_infeasibilities > 0 {
                // Primal infeasibilities: the dual simplex may clean up
                self.solve_phase = K_SOLVE_PHASE_OPTIMAL_CLEANUP;
            } else {
                // No primal infeasibilities, so optimal
                self.solve_phase = K_SOLVE_PHASE_OPTIMAL;
                self.log_dev(HighsLogType::Detailed, "problem-optimal\n", &[]);
                self.ekk.model_status_ = HighsModelStatus::Optimal;
                self.ekk.compute_dual_objective_value(K_SOLVE_PHASE2);
            }
        } else if self.row_out == K_NO_ROW_SOUGHT {
            // CHUZR was not performed (the chosen reduced cost was
            // unattractive when computed from scratch, and no rebuild was
            // needed)
            printf(
                "HEkkPrimal::solvePhase2 row_out = %d solve %d\n",
                &[Arg::I(self.row_out as i32 as i64), Arg::I(self.ekk.debug_solve_call_num_ as i32 as i64)],
            );
        } else {
            // No candidate in CHUZR
            if self.row_out >= 0 {
                printf(
                    "HEkkPrimal::solvePhase2 row_out = %d solve %d\n",
                    &[Arg::I(self.row_out as i32 as i64), Arg::I(self.ekk.debug_solve_call_num_ as i32 as i64)],
                );
            }
            // No candidate in CHUZR, so probably primal unbounded
            self.log_dev(HighsLogType::Info, "primal-phase-2-unbounded\n", &[]);
            if self.ekk.info_.bounds_shifted || self.ekk.info_.bounds_perturbed {
                // Bounds shifted or perturbed: clean up and return
                self.cleanup();
                // Primal infeasibilities: back to phase 1
                if self.ekk.info_.num_primal_infeasibilities > 0 {
                    self.solve_phase = K_SOLVE_PHASE1;
                }
            } else {
                // The bounds are not perturbed, so primal unbounded
                self.solve_phase = K_SOLVE_PHASE_EXIT;
                self.save_primal_ray();
                self.log_dev(HighsLogType::Info, "problem-primal-unbounded\n", &[]);
                self.ekk.model_status_ = HighsModelStatus::Unbounded;
            }
        }
    }

    /// `cleanup()`.
    pub fn cleanup(&mut self) {
        if !self.ekk.info_.bounds_shifted && !self.ekk.info_.bounds_perturbed {
            return;
        }
        self.log_dev(HighsLogType::Detailed, "primal-cleanup-shift\n", &[]);
        // Remove perturbation and don't permit further perturbation
        self.ekk.initialise_bound(SimplexAlgorithm::Primal, self.solve_phase, false);
        self.ekk.initialise_nonbasic_value_and_move();
        self.ekk.info_.allow_bound_perturbation = false;
        // The primal values and infeasibilities
        self.ekk.compute_primal();
        self.ekk.compute_simplex_primal_infeasible();
        // The primal objective value, and the updated value reset to it
        self.ekk.compute_primal_objective_value();
        self.ekk.info_.updated_primal_objective_value = self.ekk.info_.primal_objective_value;
        // Report the dual infeasibilities
        self.ekk.compute_simplex_dual_infeasible();
        self.report_rebuild(K_REBUILD_REASON_CLEANUP);
    }

    /// `rebuild()`.
    pub fn rebuild(&mut self) {
        // Clear the taboo flag of any bad basis changes
        self.ekk.clear_bad_basis_change_taboo_flag();
        // Whether the updated objective value is checked (before INVERT,
        // which permutes the basic variables)
        let check_updated_objective_value = self.ekk.status_.has_primal_objective_value;
        let mut previous_primal_objective_value = -K_HIGHS_INF;
        if check_updated_objective_value {
            previous_primal_objective_value = self.ekk.info_.updated_primal_objective_value;
        }
        // Whether to refactorize
        let refactor_basis_matrix = self.ekk.rebuild_refactor(self.rebuild_reason);
        // A local copy of the rebuild reason, and reset the global one
        let local_rebuild_reason = self.rebuild_reason;
        self.rebuild_reason = K_REBUILD_REASON_NO;
        if refactor_basis_matrix {
            if !self.ekk.get_nonsingular_inverse(self.solve_phase) {
                self.solve_phase = K_SOLVE_PHASE_ERROR;
                return;
            }
            // The synthetic clock for INVERT, zeroed for UPDATE
            self.ekk.reset_synthetic_clock();
        }
        if !self.ekk.status_.has_ar_matrix {
            // Only when backtracking
            self.ekk.initialise_partitioned_rowwise_matrix();
        }
        if self.ekk.info_.backtracking_ {
            // Backtracking may change the phase, so drop out
            self.solve_phase = K_SOLVE_PHASE_UNKNOWN;
            return;
        }
        self.ekk.compute_primal();
        if self.solve_phase == K_SOLVE_PHASE2 {
            // (The result is only asserted in development builds.)
            let _correct_primal_ok = self.correct_primal(false);
        }
        self.get_basic_primal_infeasibility();
        if self.ekk.info_.num_primal_infeasibilities > 0 {
            // Primal infeasibilities: phase 1
            if self.solve_phase == K_SOLVE_PHASE2 {
                self.log_dev(HighsLogType::Warning, "HEkkPrimal::rebuild switching back to phase 1 from phase 2\n", &[]);
                self.solve_phase = K_SOLVE_PHASE1;
            }
            self.phase1_compute_dual();
        } else {
            // No primal infeasibilities: phase 2, with the costs reset if
            // in phase 1
            if self.solve_phase == K_SOLVE_PHASE1 {
                self.ekk.initialise_cost(SimplexAlgorithm::Primal, self.solve_phase, false);
                self.solve_phase = K_SOLVE_PHASE2;
            }
            self.ekk.compute_dual();
        }
        self.ekk.compute_simplex_dual_infeasible();
        self.ekk.compute_primal_objective_value();
        if check_updated_objective_value {
            // The correction for primal values computed from scratch
            let primal_objective_value_correction = self.ekk.info_.primal_objective_value - previous_primal_objective_value;
            self.ekk.info_.updated_primal_objective_value += primal_objective_value_correction;
        }
        // Reset the updated value to the new one
        self.ekk.info_.updated_primal_objective_value = self.ekk.info_.primal_objective_value;
        self.report_rebuild(local_rebuild_reason);
        // The synthetic clock for INVERT, zeroed for UPDATE
        self.ekk.reset_synthetic_clock();
        // Whether to use hyper-sparse CHUZC: never, in either phase
        if self.solve_phase == K_SOLVE_PHASE1 {
            self.use_hyper_chuzc = false;
        } else {
            self.use_hyper_chuzc = false;
        }
        self.hyper_choose_column_clear();
        self.num_flip_since_rebuild = 0;
        // Data are fresh from rebuild
        self.ekk.status_.has_fresh_rebuild = true;
    }

    /// `iterate()`.
    pub fn iterate(&mut self) {
        let from_check_iter: HighsInt = 15;
        let to_check_iter = from_check_iter + 10;
        if self.ekk.debug_solve_report_ {
            self.ekk.debug_iteration_report_ = self.ekk.iteration_count_ >= from_check_iter && self.ekk.iteration_count_ <= to_check_iter;
            if self.ekk.debug_iteration_report_ {
                printf("HEkkPrimal::iterate Debug iteration %d\n", &[Arg::I(self.ekk.iteration_count_ as i32 as i64)]);
            }
        }
        if self.debug_primal_simplex("Before iteration", false) == HighsDebugStatus::LogicalError {
            self.solve_phase = K_SOLVE_PHASE_ERROR;
            return;
        }
        // An abort before CHUZR can be spotted
        self.row_out = K_NO_ROW_SOUGHT;
        self.set |= h47::ROW_OUT;
        // CHUZC
        self.chuzc();
        if self.variable_in == -1 {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_OPTIMAL;
            return;
        }
        // FTRAN, and the dual cross-check that decides whether to use the
        // variable (a rebuild reason if there is numerical trouble)
        if !self.use_variable_in() {
            return;
        }
        // CHUZR
        if self.solve_phase == K_SOLVE_PHASE1 {
            self.phase1_choose_row();
            if self.row_out == K_NO_ROW_CHOSEN {
                self.log_dev(HighsLogType::Error, "Primal phase 1 choose row failed\n", &[]);
                self.solve_phase = K_SOLVE_PHASE_ERROR;
                return;
            }
        } else {
            self.choose_row();
        }
        // A bound swap if it is shorter than the pivoting step (a rebuild
        // reason in phase 2 if there is neither)
        self.consider_bound_swap();
        if self.rebuild_reason == K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED {
            return;
        }
        if self.row_out >= 0 {
            // Unit BTRAN and PRICE for the pivotal row, and a numerical
            // check
            self.assess_pivot();
            if self.rebuild_reason != 0 {
                return;
            }
        }
        if self.is_bad_basis_change() {
            return;
        }
        // The pivoting is numerically acceptable: update
        self.update();
        // Force a rebuild if there are no infeasibilities in phase 1
        if self.ekk.info_.num_primal_infeasibilities == 0 && self.solve_phase == K_SOLVE_PHASE1 {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE;
        }
        let ok_rebuild_reason = self.rebuild_reason == K_REBUILD_REASON_NO
            || self.rebuild_reason == K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE
            || self.rebuild_reason == K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX
            || self.rebuild_reason == K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT
            || self.rebuild_reason == K_REBUILD_REASON_UPDATE_LIMIT_REACHED;
        if !ok_rebuild_reason {
            printf(
                "HEkkPrimal::rebuild Solve %d; Iter %d: rebuild_reason = %d\n",
                &[
                    Arg::I(self.ekk.debug_solve_call_num_ as i32 as i64),
                    Arg::I(self.ekk.iteration_count_ as i32 as i64),
                    Arg::I(self.rebuild_reason as i32 as i64),
                ],
            );
        }
    }

    /// `chuzc()`.
    pub fn chuzc(&mut self) {
        let mut work_dual = std::mem::take(&mut self.ekk.info_.work_dual_);
        self.ekk.apply_taboo_variable_in(&mut work_dual, 0.0);
        self.ekk.info_.work_dual_ = work_dual;
        if self.use_hyper_chuzc {
            // Hyper-sparse CHUZC, checked by a full CHUZC
            if !self.done_next_chuzc {
                self.choose_column(true);
            }
            let check_hyper_chuzc = true;
            if check_hyper_chuzc {
                let hyper_sparse_variable_in = self.variable_in;
                self.choose_column(false);
                let work_dual = &self.ekk.info_.work_dual_;
                let mut hyper_sparse_measure = 0.0;
                if hyper_sparse_variable_in >= 0 {
                    let v = u(hyper_sparse_variable_in);
                    let squared_dual_infeasibility = work_dual[v] * work_dual[v];
                    hyper_sparse_measure = squared_dual_infeasibility / self.edge_weight_[v];
                }
                let mut measure = 0.0;
                if self.variable_in >= 0 {
                    let v = u(self.variable_in);
                    let squared_dual_infeasibility = work_dual[v] * work_dual[v];
                    measure = squared_dual_infeasibility / self.edge_weight_[v];
                }
                let abs_measure_error = (hyper_sparse_measure - measure).abs();
                // (Asserted to be small in the original.)
                let _measure_error = abs_measure_error > 1e-12;
                self.variable_in = hyper_sparse_variable_in;
            }
        } else {
            self.choose_column(false);
        }
        let mut work_dual = std::mem::take(&mut self.ekk.info_.work_dual_);
        self.ekk.unapply_taboo_variable_in(&mut work_dual);
        self.ekk.info_.work_dual_ = work_dual;
    }

    /// `chooseColumn(hyper_sparse)`.
    pub fn choose_column(&mut self, hyper_sparse: bool) {
        let mut best_measure = 0.0;
        self.variable_in = -1;
        self.set |= h47::VARIABLE_IN;
        let local_use_hyper_chuzc = hyper_sparse;
        // Nonbasic free columns first
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        let dual_feasibility_tolerance = self.dual_feasibility_tolerance;
        if local_use_hyper_chuzc {
            if !self.initialise_hyper_chuzc {
                self.hyper_choose_column();
            }
            if self.initialise_hyper_chuzc {
                self.timer_start(CHUZC_HYPER_INITIALISEL_CLOCK);
                self.num_hyper_chuzc_candidates = 0;
                let nonbasic_move = &self.ekk.basis_.nonbasic_move_;
                let work_dual = &self.ekk.info_.work_dual_;
                if num_nonbasic_free_col != 0 {
                    let entry = self.nonbasic_free_col_set.entry();
                    for ix in 0..u(num_nonbasic_free_col) {
                        let i_col = entry[ix];
                        let dual_infeasibility = work_dual[u(i_col)].abs();
                        if dual_infeasibility > dual_feasibility_tolerance {
                            let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[u(i_col)];
                            add_to_decreasing_heap(
                                &mut self.num_hyper_chuzc_candidates,
                                MAX_NUM_HYPER_CHUZC_CANDIDATES,
                                &mut self.hyper_chuzc_measure,
                                &mut self.hyper_chuzc_candidate,
                                measure,
                                i_col,
                            );
                        }
                    }
                }
                // Now the other columns
                for i_col in 0..self.num_tot {
                    let c = u(i_col);
                    let dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                    if dual_infeasibility > dual_feasibility_tolerance {
                        let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                        add_to_decreasing_heap(
                            &mut self.num_hyper_chuzc_candidates,
                            MAX_NUM_HYPER_CHUZC_CANDIDATES,
                            &mut self.hyper_chuzc_measure,
                            &mut self.hyper_chuzc_candidate,
                            measure,
                            i_col,
                        );
                    }
                }
                // Sort the heap
                sort_decreasing_heap(self.num_hyper_chuzc_candidates, &mut self.hyper_chuzc_measure, &mut self.hyper_chuzc_candidate);
                self.initialise_hyper_chuzc = false;
                self.timer_stop(CHUZC_HYPER_INITIALISEL_CLOCK);
                // The first entry, if there is one
                if self.num_hyper_chuzc_candidates != 0 {
                    self.variable_in = self.hyper_chuzc_candidate[1];
                    best_measure = self.hyper_chuzc_measure[1];
                    self.max_hyper_chuzc_non_candidate_measure = self.hyper_chuzc_measure[u(self.num_hyper_chuzc_candidates)];
                    if REPORT_HYPER_CHUZC {
                        printf(
                            &format!(
                                "Full CHUZC: Max         measure is %9.4g for column %4{}, and max non-candidate measure of  %9.4g\n",
                                HIGHSINT_FORMAT
                            ),
                            &[Arg::F(best_measure), Arg::I(self.variable_in as i64), Arg::F(self.max_hyper_chuzc_non_candidate_measure)],
                        );
                    }
                }
            }
        } else {
            self.timer_start(CHUZC_PRIMAL_CLOCK);
            let nonbasic_move = &self.ekk.basis_.nonbasic_move_;
            let work_dual = &self.ekk.info_.work_dual_;
            let edge_weight = &self.edge_weight_;
            let mut variable_in = self.variable_in;
            // Any attractive nonbasic free column
            if num_nonbasic_free_col != 0 {
                let entry = self.nonbasic_free_col_set.entry();
                for ix in 0..u(num_nonbasic_free_col) {
                    let i_col = entry[ix];
                    let c = u(i_col);
                    let dual_infeasibility = work_dual[c].abs();
                    if dual_infeasibility > dual_feasibility_tolerance && dual_infeasibility * dual_infeasibility > best_measure * edge_weight[c] {
                        variable_in = i_col;
                        best_measure = dual_infeasibility * dual_infeasibility / edge_weight[c];
                    }
                }
            }
            // Now the other columns
            for i_col in 0..self.num_tot {
                let c = u(i_col);
                let dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                if dual_infeasibility > dual_feasibility_tolerance && dual_infeasibility * dual_infeasibility > best_measure * edge_weight[c] {
                    variable_in = i_col;
                    best_measure = dual_infeasibility * dual_infeasibility / edge_weight[c];
                }
            }
            self.variable_in = variable_in;
            self.timer_stop(CHUZC_PRIMAL_CLOCK);
        }
    }

    /// `useVariableIn()`: FTRAN and the check of the entering dual. Sets
    /// a rebuild reason on numerical trouble.
    pub fn use_variable_in(&mut self) -> bool {
        let hf = HIGHSINT_FORMAT;
        let vi = u(self.variable_in);
        let updated_theta_dual = self.ekk.info_.work_dual_[vi];
        // The move direction (not nonbasicMove, because of free columns)
        self.move_in = if updated_theta_dual > 0.0 { -1 } else { 1 };
        // FTRAN: the pivotal column
        self.ekk.pivot_column_ftran(self.variable_in, &mut self.col_aq);
        // The dual of the pivotal column, compared with the updated value
        let computed_theta_dual = self.ekk.compute_dual_for_tableau_column(self.variable_in, &self.col_aq);
        self.ekk.debug_updated_dual(updated_theta_dual, computed_theta_dual);
        // Feed in the computed dual value
        self.ekk.info_.work_dual_[vi] = computed_theta_dual;
        self.theta_dual = self.ekk.info_.work_dual_[vi];
        self.set |= h47::THETA_DUAL;
        // Whether theta_dual is too small or has changed sign
        let theta_dual_small = self.theta_dual.abs() <= self.dual_feasibility_tolerance;
        let theta_dual_sign_error = updated_theta_dual * computed_theta_dual <= 0.0;
        // A small dual is no longer a dual infeasibility
        if theta_dual_small {
            self.ekk.info_.num_dual_infeasibilities -= 1;
        }
        if theta_dual_small || theta_dual_sign_error {
            // Don't use it
            let theta_dual_size: &[u8] = if theta_dual_small { b"; too small" } else { b"" };
            let theta_dual_sign: &[u8] = if theta_dual_sign_error { b"; sign error" } else { b"" };
            self.log_dev(
                HighsLogType::Info,
                &format!(
                    "Chosen entering variable %{hf} (Iter = %{hf}; Update = %{hf}) has computed (updated) dual of %10.4g (%10.4g) so don't use it%s%s\n"
                ),
                &[
                    Arg::I(self.variable_in as i64),
                    Arg::I(self.ekk.iteration_count_ as i64),
                    Arg::I(self.ekk.info_.update_count as i64),
                    Arg::F(computed_theta_dual),
                    Arg::F(updated_theta_dual),
                    Arg::S(theta_dual_size),
                    Arg::S(theta_dual_sign),
                ],
            );
            // A significant computed dual with a sign error: consider
            // reinverting
            if !theta_dual_small && self.ekk.info_.update_count > 0 {
                self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
            }
            self.hyper_choose_column_clear();
            return false;
        }
        true
    }

    /// `phase1ChooseRow()`.
    pub fn phase1_choose_row(&mut self) {
        self.timer_start(CHUZR1_CLOCK);
        let info = &self.ekk.info_;
        let base_lower = &info.base_lower_;
        let base_upper = &info.base_upper_;
        let base_value = &info.base_value_;
        let pft = self.primal_feasibility_tolerance;
        let num_row = self.num_row;
        // The phase 1 theta lists
        let d_pivot_tol = if info.update_count < 10 {
            1e-9
        } else if info.update_count < 20 {
            1e-8
        } else {
            1e-7
        };
        self.ph1_sorter_r.clear();
        self.ph1_sorter_t.clear();
        for i in 0..u(self.col_aq.count) {
            let i_row = self.col_aq.index[i];
            let r = u(i_row);
            let d_alpha = self.col_aq.array[r] * self.move_in as f64;
            // The basic variable decreases
            if d_alpha > d_pivot_tol {
                // Whether it can become feasible by going below its upper
                // bound
                if base_value[r] > base_upper[r] + pft {
                    let d_feas_theta = (base_value[r] - base_upper[r] - pft) / d_alpha;
                    self.ph1_sorter_r.push((d_feas_theta, i_row));
                    self.ph1_sorter_t.push((d_feas_theta, i_row));
                }
                // Whether it can become infeasible (again) by going below
                // its lower bound
                if base_value[r] > base_lower[r] - pft && base_lower[r] > -K_HIGHS_INF {
                    let d_relax_theta = (base_value[r] - base_lower[r] + pft) / d_alpha;
                    let d_tight_theta = (base_value[r] - base_lower[r]) / d_alpha;
                    self.ph1_sorter_r.push((d_relax_theta, i_row - num_row));
                    self.ph1_sorter_t.push((d_tight_theta, i_row - num_row));
                }
            }
            // The basic variable increases
            if d_alpha < -d_pivot_tol {
                // Whether it can become feasible by going above its lower
                // bound
                if base_value[r] < base_lower[r] - pft {
                    let d_feas_theta = (base_value[r] - base_lower[r] + pft) / d_alpha;
                    self.ph1_sorter_r.push((d_feas_theta, i_row - num_row));
                    self.ph1_sorter_t.push((d_feas_theta, i_row - num_row));
                }
                // Whether it can become infeasible (again) by going above
                // its upper bound
                if base_value[r] < base_upper[r] + pft && base_upper[r] < K_HIGHS_INF {
                    let d_relax_theta = (base_value[r] - base_upper[r] - pft) / d_alpha;
                    let d_tight_theta = (base_value[r] - base_upper[r]) / d_alpha;
                    self.ph1_sorter_r.push((d_relax_theta, i_row));
                    self.ph1_sorter_t.push((d_tight_theta, i_row));
                }
            }
        }
        self.timer_stop(CHUZR1_CLOCK);
        self.set |= h47::VARIABLE_OUT;
        // No candidates at all
        if self.ph1_sorter_r.is_empty() {
            self.row_out = K_NO_ROW_CHOSEN;
            self.variable_out = -1;
            return;
        }
        // Sort the relaxed theta to find the final break point
        self.timer_start(CHUZR2_CLOCK);
        crate::ext::pdqsort::pdqsort(&mut self.ph1_sorter_r, pair_less);
        let mut d_max_theta = self.ph1_sorter_r[0].0;
        let mut d_gradient = self.theta_dual.abs();
        for candidate in self.ph1_sorter_r.iter() {
            let d_my_theta = candidate.0;
            let index = candidate.1;
            let i_row = if index >= 0 { index } else { index + num_row };
            d_gradient -= self.col_aq.array[u(i_row)].abs();
            // Stop when the gradient starts to decrease
            if d_gradient <= 0.0 {
                break;
            }
            d_max_theta = d_my_theta;
        }
        // The biggest possible alpha for a pivot
        crate::ext::pdqsort::pdqsort(&mut self.ph1_sorter_t, pair_less);
        let mut d_max_alpha = 0.0;
        let mut i_last = self.ph1_sorter_t.len();
        for i in 0..self.ph1_sorter_t.len() {
            let d_my_theta = self.ph1_sorter_t[i].0;
            let index = self.ph1_sorter_t[i].1;
            let i_row = if index >= 0 { index } else { index + num_row };
            let d_abs_alpha = self.col_aq.array[u(i_row)].abs();
            // Stop when theta is too large
            if d_my_theta > d_max_theta {
                i_last = i;
                break;
            }
            // The maximal possible alpha
            if d_max_alpha < d_abs_alpha {
                d_max_alpha = d_abs_alpha;
            }
        }
        // A pivot with a good enough alpha, working backwards
        self.row_out = K_NO_ROW_CHOSEN;
        self.variable_out = -1;
        self.move_out = 0;
        let mut i = i_last;
        while i > 0 {
            let index = self.ph1_sorter_t[i - 1].1;
            let i_row = if index >= 0 { index } else { index + num_row };
            let d_abs_alpha = self.col_aq.array[u(i_row)].abs();
            if d_abs_alpha > d_max_alpha * 0.1 {
                self.row_out = i_row;
                self.move_out = if index >= 0 { 1 } else { -1 };
                break;
            }
            i -= 1;
        }
        self.timer_stop(CHUZR2_CLOCK);
    }

    /// `chooseRow()`.
    pub fn choose_row(&mut self) {
        self.timer_start(CHUZR1_CLOCK);
        let info = &self.ekk.info_;
        let base_lower = &info.base_lower_;
        let base_upper = &info.base_upper_;
        let base_value = &info.base_value_;
        let pft = self.primal_feasibility_tolerance;
        let move_in = self.move_in as f64;
        self.row_out = K_NO_ROW_CHOSEN;
        // Pass 1
        let alpha_tol = if info.update_count < 10 {
            1e-9
        } else if info.update_count < 20 {
            1e-8
        } else {
            1e-7
        };
        let mut relax_theta = 1e100;
        let mut relax_space;
        for i in 0..u(self.col_aq.count) {
            let r = u(self.col_aq.index[i]);
            let alpha = self.col_aq.array[r] * move_in;
            if alpha > alpha_tol {
                relax_space = base_value[r] - base_lower[r] + pft;
                if relax_space < relax_theta * alpha {
                    relax_theta = relax_space / alpha;
                }
            } else if alpha < -alpha_tol {
                relax_space = base_value[r] - base_upper[r] - pft;
                if relax_space > relax_theta * alpha {
                    relax_theta = relax_space / alpha;
                }
            }
        }
        self.timer_stop(CHUZR1_CLOCK);
        self.timer_start(CHUZR2_CLOCK);
        let info = &self.ekk.info_;
        let base_lower = &info.base_lower_;
        let base_upper = &info.base_upper_;
        let base_value = &info.base_value_;
        let mut best_alpha = 0.0;
        for i in 0..u(self.col_aq.count) {
            let i_row = self.col_aq.index[i];
            let r = u(i_row);
            let alpha = self.col_aq.array[r] * move_in;
            if alpha > alpha_tol {
                // Positive pivotal column entry
                let tight_space = base_value[r] - base_lower[r];
                if tight_space < relax_theta * alpha && best_alpha < alpha {
                    best_alpha = alpha;
                    self.row_out = i_row;
                }
            } else if alpha < -alpha_tol {
                // Negative pivotal column entry
                let tight_space = base_value[r] - base_upper[r];
                if tight_space > relax_theta * alpha && best_alpha < -alpha {
                    best_alpha = -alpha;
                    self.row_out = i_row;
                }
            }
        }
        self.timer_stop(CHUZR2_CLOCK);
    }

    /// `considerBoundSwap()`.
    pub fn consider_bound_swap(&mut self) {
        let info = &self.ekk.info_;
        if self.row_out == K_NO_ROW_CHOSEN {
            // No binding ratio in CHUZR: flip or unbounded
            self.theta_primal = self.move_in as f64 * K_HIGHS_INF;
            self.move_out = 0;
        } else {
            // The step to the leaving bound
            let r = u(self.row_out);
            self.alpha_col = self.col_aq.array[r];
            self.set |= h47::ALPHA_COL;
            // In phase 1, move_out depends on whether the leaving variable
            // becomes feasible, so is set by CHUZR
            if self.solve_phase == K_SOLVE_PHASE2 {
                self.move_out = if self.alpha_col * self.move_in as f64 > 0.0 { -1 } else { 1 };
            }
            self.theta_primal = 0.0;
            if self.move_out == 1 {
                self.theta_primal = (info.base_value_[r] - info.base_upper_[r]) / self.alpha_col;
            } else {
                self.theta_primal = (info.base_value_[r] - info.base_lower_[r]) / self.alpha_col;
            }
        }
        self.set |= h47::THETA_PRIMAL;
        // Whether there is a bound flip
        let mut flipped = false;
        let vi = u(self.variable_in);
        let lower_in = info.work_lower_[vi];
        let upper_in = info.work_upper_[vi];
        self.value_in = info.work_value_[vi] + self.theta_primal;
        if self.move_in > 0 {
            if self.value_in > upper_in + self.primal_feasibility_tolerance {
                flipped = true;
                self.row_out = K_NO_ROW_CHOSEN;
                self.value_in = upper_in;
                self.theta_primal = upper_in - lower_in;
            }
        } else if self.value_in < lower_in - self.primal_feasibility_tolerance {
            flipped = true;
            self.row_out = K_NO_ROW_CHOSEN;
            self.value_in = lower_in;
            self.theta_primal = lower_in - upper_in;
        }
        let pivot_or_flipped = self.row_out >= 0 || flipped;
        if self.solve_phase == K_SOLVE_PHASE2 {
            // Possibly unbounded
            if !pivot_or_flipped {
                self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED;
            }
        }
    }

    /// `assessPivot()`.
    pub fn assess_pivot(&mut self) {
        // The pivotal entry
        self.alpha_col = self.col_aq.array[u(self.row_out)];
        self.variable_out = self.ekk.basis_.basic_index_[u(self.row_out)];
        self.set |= h47::ALPHA_COL | h47::VARIABLE_OUT;
        // BTRAN: the unit BTRAN for the tableau row and the update
        self.ekk.unit_btran(self.row_out, &mut self.row_ep);
        // PRICE
        let quad_precision = false;
        self.ekk.tableau_row_price(quad_precision, &self.row_ep, &mut self.row_ap, crate::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF);
        // The row-wise pivot against the column-wise pivot
        self.update_verify();
    }

    /// `update()`.
    pub fn update(&mut self) {
        let flipped = self.row_out < 0;
        let vi = u(self.variable_in);
        if flipped {
            self.variable_out = self.variable_in;
            self.alpha_col = 0.0;
            self.numerical_trouble = 0.0;
            self.set |= h47::VARIABLE_OUT | h47::ALPHA_COL | h47::NUMERICAL_TROUBLE;
            self.ekk.info_.work_value_[vi] = self.value_in;
            self.ekk.basis_.nonbasic_move_[vi] = -self.move_in as i8;
        } else {
            // Adjust the perturbation of a leaving equation
            self.adjust_perturbed_equation_out();
        }
        // Start hyper-sparse CHUZC
        self.hyper_choose_column_start();
        if self.solve_phase == K_SOLVE_PHASE1 {
            // The primal values
            self.phase1_update_primal();
            // The duals for the feasibility changes
            self.basic_feasibility_change_update_dual();
            // For hyper-sparse CHUZC, the duals that have changed
            self.hyper_choose_column_basic_feasibility_change();
        } else {
            // The primal values, shifting bounds for any infeasibilities
            self.phase2_update_primal(false);
        }
        if flipped {
            self.ekk.info_.primal_bound_swap += 1;
            self.ekk.invalidate_dual_infeasibility_record();
            self.iteration_analysis();
            self.local_report_iter(false);
            self.num_flip_since_rebuild += 1;
            // The synthetic clock for UPDATE
            self.ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
            return;
        }
        // The value of the entering variable
        self.ekk.info_.base_value_[u(self.row_out)] = self.value_in;
        // Whether the entering value is feasible (in phase 2, a rebuild
        // reason if not)
        self.consider_infeasible_value_in();
        // The duals
        self.theta_dual = self.ekk.info_.work_dual_[vi];
        self.update_dual();
        // Any non-unit primal edge weights
        if self.edge_weight_mode == EdgeWeightMode::Devex {
            self.update_devex();
        } else if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            self.debug_primal_steepest_edge_weights_message("before update");
            self.update_primal_steepest_edge_weights();
        }
        // An entering nonbasic free column leaves the set
        self.remove_nonbasic_free_column();
        // For hyper-sparse CHUZC, the duals and weights that have changed
        self.hyper_choose_column_dual_change();
        if self.ekk.status_.has_dual_steepest_edge_weights {
            self.ekk.dev_debug_dual_steepest_edge_weights("before update");
            self.update_dual_steepest_edge_weights();
        }
        // Pivoting: transform the vectors for the update if the NLA scales
        self.ekk.transform_for_update(&mut self.col_aq, &mut self.row_ep, self.variable_in, self.row_out);
        // The basic and nonbasic index sets
        self.ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        // The invertible representation of the basis matrix
        let mut rebuild_reason = self.rebuild_reason;
        self.ekk.update_factor(&self.col_aq, &self.row_ep, self.row_out, &mut rebuild_reason);
        self.rebuild_reason = rebuild_reason;
        if self.ekk.status_.has_dual_steepest_edge_weights {
            self.ekk.dev_debug_dual_steepest_edge_weights("after  update");
        }
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            self.debug_primal_steepest_edge_weights_message("after update");
        }
        // The row-wise representation of the nonbasic columns
        self.ekk.update_matrix(self.variable_in, self.variable_out);
        if self.ekk.info_.update_count >= self.ekk.info_.update_limit {
            self.rebuild_reason = K_REBUILD_REASON_UPDATE_LIMIT_REACHED;
        }
        // The iteration count
        self.ekk.iteration_count_ += 1;
        // Reset Devex when there are too many errors
        if self.edge_weight_mode == EdgeWeightMode::Devex && self.num_bad_devex_weight_ > K_ALLOWED_NUM_BAD_DEVEX_WEIGHT {
            self.initialise_devex_framework();
        }
        // Report on the iteration
        self.iteration_analysis();
        self.local_report_iter(false);
        // The synthetic clock for UPDATE
        self.ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
        self.ekk.total_synthetic_tick_ += self.row_ep.synthetic_tick;
        // Hyper-sparse CHUZC
        self.hyper_choose_column();
    }

    /// `hyperChooseColumn()`.
    pub fn hyper_choose_column(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        if self.initialise_hyper_chuzc {
            return;
        }
        self.timer_start(CHUZC_HYPER_CLOCK);
        let hf = HIGHSINT_FORMAT;
        if REPORT_HYPER_CHUZC {
            printf(
                &format!("H-S  CHUZC: Max changed measure is %9.4g for column %4{hf}"),
                &[Arg::F(self.max_changed_measure_value), Arg::I(self.max_changed_measure_column as i64)],
            );
        }
        let mut best_measure = self.max_changed_measure_value;
        self.variable_in = -1;
        {
            let nonbasic_move = &self.ekk.basis_.nonbasic_move_;
            let nonbasic_flag = &self.ekk.basis_.nonbasic_flag_;
            let work_dual = &self.ekk.info_.work_dual_;
            if self.max_changed_measure_column >= 0 {
                // Use max_changed_measure_column if its dual is nonzero (it
                // may have been zeroed because it is taboo)
                if work_dual[u(self.max_changed_measure_column)] != 0.0 {
                    self.variable_in = self.max_changed_measure_column;
                }
            }
            let consider_nonbasic_free_column = self.nonbasic_free_col_set.count() != 0;
            if self.num_hyper_chuzc_candidates != 0 {
                for i_entry in 1..=u(self.num_hyper_chuzc_candidates) {
                    let i_col = self.hyper_chuzc_candidate[i_entry];
                    let c = u(i_col);
                    if nonbasic_flag[c] == K_NONBASIC_FLAG_FALSE {
                        continue;
                    }
                    // Any dual infeasibility
                    let mut dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                    if consider_nonbasic_free_column && self.nonbasic_free_col_set.contains(i_col) {
                        dual_infeasibility = work_dual[c].abs();
                    }
                    if dual_infeasibility > self.dual_feasibility_tolerance
                        && dual_infeasibility * dual_infeasibility > best_measure * self.edge_weight_[c]
                    {
                        best_measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                        self.variable_in = i_col;
                    }
                }
            }
        }
        if self.variable_in != self.max_changed_measure_column {
            if REPORT_HYPER_CHUZC {
                printf(
                    &format!(", and after HS CHUZC set it is now %9.4g for column %4{hf}"),
                    &[Arg::F(best_measure), Arg::I(self.variable_in as i64)],
                );
            }
            self.max_hyper_chuzc_non_candidate_measure = max(self.max_changed_measure_value, self.max_hyper_chuzc_non_candidate_measure);
        }
        if best_measure >= self.max_hyper_chuzc_non_candidate_measure {
            // The candidate is at least as good as any unknown column
            self.done_next_chuzc = true;
            if REPORT_HYPER_CHUZC {
                printf(", and no       has  measure >  %9.4g\n", &[Arg::F(self.max_hyper_chuzc_non_candidate_measure)]);
            }
        } else {
            // Not as good as the best unknown column: a full CHUZC
            self.done_next_chuzc = false;
            self.initialise_hyper_chuzc = true;
            if REPORT_HYPER_CHUZC {
                printf(", but some may have measure >= %9.4g\n", &[Arg::F(self.max_hyper_chuzc_non_candidate_measure)]);
            }
        }
        self.timer_stop(CHUZC_HYPER_CLOCK);
    }

    /// `hyperChooseColumnStart()`.
    pub fn hyper_choose_column_start(&mut self) {
        self.max_changed_measure_value = 0.0;
        self.max_changed_measure_column = -1;
        self.done_next_chuzc = false;
    }

    /// `hyperChooseColumnClear()`.
    pub fn hyper_choose_column_clear(&mut self) {
        self.initialise_hyper_chuzc = self.use_hyper_chuzc;
        self.max_hyper_chuzc_non_candidate_measure = -1.0;
        self.done_next_chuzc = false;
    }

    /// `hyperChooseColumnChangedInfeasibility(infeasibility, iCol)`.
    pub fn hyper_choose_column_changed_infeasibility(&mut self, infeasibility: f64, i_col: HighsInt) {
        let w = self.edge_weight_[u(i_col)];
        if infeasibility * infeasibility > self.max_changed_measure_value * w {
            self.max_hyper_chuzc_non_candidate_measure = max(self.max_changed_measure_value, self.max_hyper_chuzc_non_candidate_measure);
            self.max_changed_measure_value = infeasibility * infeasibility / w;
            self.max_changed_measure_column = i_col;
        } else if infeasibility * infeasibility > self.max_hyper_chuzc_non_candidate_measure * w {
            self.max_hyper_chuzc_non_candidate_measure = infeasibility * infeasibility / w;
        }
    }

    /// `hyperChooseColumnBasicFeasibilityChange()`.
    pub fn hyper_choose_column_basic_feasibility_change(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        self.timer_start(CHUZC_HYPER_BASIC_FEASIBILITY_CHANGE_CLOCK);
        let tol = self.dual_feasibility_tolerance;
        let (use_row_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.row_basic_feasibility_change.count, self.num_col);
        for i_entry in 0..u(to_entry) {
            let i_col = if use_row_indices { self.row_basic_feasibility_change.index[i_entry] } else { i_entry as HighsInt };
            let c = u(i_col);
            let dual_infeasibility = neg_i8_times(self.ekk.basis_.nonbasic_move_[c], self.ekk.info_.work_dual_[c]);
            if dual_infeasibility > tol {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        let (use_col_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.col_basic_feasibility_change.count, self.num_row);
        for i_entry in 0..u(to_entry) {
            let i_row = if use_col_indices { self.col_basic_feasibility_change.index[i_entry] } else { i_entry as HighsInt };
            let i_col = self.num_col + i_row;
            let c = u(i_col);
            let dual_infeasibility = neg_i8_times(self.ekk.basis_.nonbasic_move_[c], self.ekk.info_.work_dual_[c]);
            if dual_infeasibility > tol {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // Nonbasic free columns are handled in hyperChooseColumnDualChange,
        // so only here when flipping
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        if self.row_out < 0 && num_nonbasic_free_col != 0 {
            for i_entry in 0..u(num_nonbasic_free_col) {
                let i_col = self.nonbasic_free_col_set.entry()[i_entry];
                let dual_infeasibility = self.ekk.info_.work_dual_[u(i_col)].abs();
                if dual_infeasibility > tol {
                    self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
                }
            }
        }
        self.timer_stop(CHUZC_HYPER_BASIC_FEASIBILITY_CHANGE_CLOCK);
    }

    /// `hyperChooseColumnDualChange()`.
    pub fn hyper_choose_column_dual_change(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        self.timer_start(CHUZC_HYPER_DUAL_CLOCK);
        let hf = HIGHSINT_FORMAT;
        let tol = self.dual_feasibility_tolerance;
        // The changes in the columns
        let (use_row_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.row_ap.count, self.num_col);
        for i_entry in 0..u(to_entry) {
            let i_col = if use_row_indices { self.row_ap.index[i_entry] } else { i_entry as HighsInt };
            let c = u(i_col);
            let dual_infeasibility = neg_i8_times(self.ekk.basis_.nonbasic_move_[c], self.ekk.info_.work_dual_[c]);
            if i_col == CHECK_COLUMN && self.ekk.iteration_count_ >= CHECK_ITER {
                let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                if REPORT_HYPER_CHUZC {
                    printf(&format!("Changing column %{hf}: measure = %g \n"), &[Arg::I(CHECK_COLUMN as i64), Arg::F(measure)]);
                }
            }
            if dual_infeasibility > tol {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // The changes in the rows
        let (use_col_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.row_ep.count, self.num_row);
        for i_entry in 0..u(to_entry) {
            let i_row = if use_col_indices { self.row_ep.index[i_entry] } else { i_entry as HighsInt };
            let i_col = i_row + self.num_col;
            let c = u(i_col);
            let dual_infeasibility = neg_i8_times(self.ekk.basis_.nonbasic_move_[c], self.ekk.info_.work_dual_[c]);
            if i_col == CHECK_COLUMN && self.ekk.iteration_count_ >= CHECK_ITER {
                let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                if REPORT_HYPER_CHUZC {
                    printf(&format!("Changing column %{hf}: measure = %g \n"), &[Arg::I(CHECK_COLUMN as i64), Arg::F(measure)]);
                }
            }
            if dual_infeasibility > tol {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // The nonbasic free columns
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        if num_nonbasic_free_col != 0 {
            for i_entry in 0..u(num_nonbasic_free_col) {
                let i_col = self.nonbasic_free_col_set.entry()[i_entry];
                let dual_infeasibility = self.ekk.info_.work_dual_[u(i_col)].abs();
                if dual_infeasibility > tol {
                    self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
                }
            }
        }
        // The leaving column should be dual feasible
        let i_col = self.variable_out;
        let c = u(i_col);
        let dual_infeasibility = neg_i8_times(self.ekk.basis_.nonbasic_move_[c], self.ekk.info_.work_dual_[c]);
        if dual_infeasibility > tol {
            printf("Dual infeasibility %g for leaving column!\n", &[Arg::F(dual_infeasibility)]);
            self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
        }
        self.timer_stop(CHUZC_HYPER_DUAL_CLOCK);
    }

    /// `updateDual()`.
    pub fn update_dual(&mut self) {
        self.timer_start(UPDATE_DUAL_CLOCK);
        let num_col = self.num_col;
        let work_dual = &mut self.ekk.info_.work_dual_;
        // The duals
        self.theta_dual = work_dual[u(self.variable_in)] / self.alpha_col;
        for i_el in 0..u(self.row_ap.count) {
            let i_col = u(self.row_ap.index[i_el]);
            work_dual[i_col] -= self.theta_dual * self.row_ap.array[i_col];
        }
        for i_el in 0..u(self.row_ep.count) {
            let i_row = self.row_ep.index[i_el];
            let i_col = u(i_row + num_col);
            work_dual[i_col] -= self.theta_dual * self.row_ep.array[u(i_row)];
        }
        // The duals of the pivot
        work_dual[u(self.variable_in)] = 0.0;
        work_dual[u(self.variable_out)] = -self.theta_dual;
        self.ekk.invalidate_dual_infeasibility_record();
        // The dual objective value is not known after the update
        self.ekk.status_.has_dual_objective_value = false;
        self.timer_stop(UPDATE_DUAL_CLOCK);
    }

    /// `phase1ComputeDual()`.
    pub fn phase1_compute_dual(&mut self) {
        let num_tot = u(self.num_tot);
        let mut buffer = HVector::default();
        buffer.setup(self.num_row);
        buffer.clear();
        buffer.count = 0;
        // Costs accumulated for checking
        self.ekk.info_.work_cost_.clear();
        self.ekk.info_.work_cost_.resize(num_tot, 0.0);
        // Zero duals
        self.ekk.info_.work_dual_.clear();
        self.ekk.info_.work_dual_.resize(num_tot, 0.0);
        // The base value for cost perturbation
        let base = self.ekk.info_.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        let pft = self.primal_feasibility_tolerance;
        for i_row in 0..u(self.num_row) {
            let info = &self.ekk.info_;
            let value = info.base_value_[i_row];
            let lower = info.base_lower_[i_row];
            let upper = info.base_upper_[i_row];
            let mut bound_violated: HighsInt = 0;
            if value < lower - pft {
                bound_violated = -1;
            } else if value > upper + pft {
                bound_violated = 1;
            }
            if bound_violated == 0 {
                continue;
            }
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * info.num_tot_random_value_[i_row];
            }
            buffer.array[i_row] = cost;
            buffer.index[u(buffer.count)] = i_row as HighsInt;
            buffer.count += 1;
        }
        if buffer.count <= 0 {
            // Strange: the RHS should be nontrivial
            return;
        }
        for i_row in 0..u(self.num_row) {
            let b = u(self.ekk.basis_.basic_index_[i_row]);
            self.ekk.info_.work_cost_[b] = buffer.array[i_row];
        }
        // Full BTRAN
        self.ekk.full_btran(&mut buffer);
        // Full PRICE
        let mut buffer_long = HVector::default();
        buffer_long.setup(self.num_col);
        self.ekk.full_price(&buffer, &mut buffer_long);
        let num_col = u(self.num_col);
        for i_col in 0..num_col {
            let flag = self.ekk.basis_.nonbasic_flag_[i_col];
            self.ekk.info_.work_dual_[i_col] = neg_i8_times(flag, buffer_long.array[i_col]);
        }
        for i_row in 0..u(self.num_row) {
            let i_col = num_col + i_row;
            let flag = self.ekk.basis_.nonbasic_flag_[i_col];
            self.ekk.info_.work_dual_[i_col] = neg_i8_times(flag, buffer.array[i_row]);
        }
    }

    /// `phase1UpdatePrimal()`.
    pub fn phase1_update_primal(&mut self) {
        self.timer_start(UPDATE_PRIMAL_CLOCK);
        self.col_basic_feasibility_change.clear();
        // The basic primal values, with the feasibility changes in
        // col_basic_feasibility_change for the dual update
        let base = self.ekk.info_.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        let pft = self.primal_feasibility_tolerance;
        let num_col = self.num_col;
        for i_el in 0..u(self.col_aq.count) {
            let i_row = self.col_aq.index[i_el];
            let r = u(i_row);
            let info = &mut self.ekk.info_;
            info.base_value_[r] -= self.theta_primal * self.col_aq.array[r];
            let i_col = self.ekk.basis_.basic_index_[r];
            let c = u(i_col);
            let was_cost = info.work_cost_[c];
            let value = info.base_value_[r];
            let lower = info.base_lower_[r];
            let upper = info.base_upper_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - pft {
                bound_violated = -1;
            } else if value > upper + pft {
                bound_violated = 1;
            }
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * info.num_tot_random_value_[r];
            }
            info.work_cost_[c] = cost;
            if was_cost != 0.0 {
                if cost == 0.0 {
                    info.num_primal_infeasibilities -= 1;
                }
            } else if cost != 0.0 {
                info.num_primal_infeasibilities += 1;
            }
            let delta_cost = cost - was_cost;
            if delta_cost != 0.0 {
                let v = &mut self.col_basic_feasibility_change;
                v.array[r] = delta_cost;
                v.index[u(v.count)] = i_row;
                v.count += 1;
                if i_col >= num_col {
                    info.work_dual_[c] += delta_cost;
                }
            }
        }
        // (baseValue[row_out] is not set yet, so that the dual update for
        // the feasibility changes is right.)
        self.ekk.invalidate_primal_max_sum_infeasibility_record();
        self.timer_stop(UPDATE_PRIMAL_CLOCK);
    }

    /// `considerInfeasibleValueIn()`.
    pub fn consider_infeasible_value_in(&mut self) {
        let vi = u(self.variable_in);
        let base = self.ekk.info_.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        let lower = self.ekk.info_.work_lower_[vi];
        let upper = self.ekk.info_.work_upper_[vi];
        let pft = self.primal_feasibility_tolerance;
        let mut bound_violated: HighsInt = 0;
        if self.value_in < lower - pft {
            bound_violated = -1;
        } else if self.value_in > upper + pft {
            bound_violated = 1;
        }
        if bound_violated == 0 {
            return;
        }
        // The value of the entering variable is infeasible
        if self.solve_phase == K_SOLVE_PHASE1 {
            let info = &mut self.ekk.info_;
            info.num_primal_infeasibilities += 1;
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * info.num_tot_random_value_[u(self.row_out)];
            }
            info.work_cost_[vi] = cost;
            info.work_dual_[vi] += cost;
        } else if PRIMAL_CORRECTION_STRATEGY == K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_NONE {
            let primal_infeasibility = if bound_violated < 0 { lower - self.value_in } else { self.value_in - upper };
            self.ekk.info_.num_primal_infeasibilities += 1;
            self.log_dev(
                HighsLogType::Warning,
                "Entering variable has primal infeasibility of %g for [%g, %g, %g]\n",
                &[Arg::F(primal_infeasibility), Arg::F(lower), Arg::F(self.value_in), Arg::F(upper)],
            );
            self.rebuild_reason = K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX;
        } else {
            let mut bound_shift = 0.0;
            let random_value = self.ekk.info_.num_tot_random_value_[vi];
            if bound_violated > 0 {
                // Perturb the upper bound to accommodate the infeasibility
                let mut bound = self.ekk.info_.work_upper_[vi];
                self.shift_bound(false, self.variable_in, self.value_in, random_value, &mut bound, &mut bound_shift);
                self.ekk.info_.work_upper_[vi] = bound;
                self.ekk.info_.work_upper_shift_[vi] += bound_shift;
            } else {
                // Perturb the lower bound to accommodate the infeasibility
                let mut bound = self.ekk.info_.work_lower_[vi];
                self.shift_bound(true, self.variable_in, self.value_in, random_value, &mut bound, &mut bound_shift);
                self.ekk.info_.work_lower_[vi] = bound;
                self.ekk.info_.work_lower_shift_[vi] += bound_shift;
            }
            // (bounds_shifted is not recorded here in the original.)
            self.ekk.info_.bounds_perturbed = true;
        }
        self.ekk.invalidate_primal_max_sum_infeasibility_record();
    }

    /// `phase2UpdatePrimal(initialise)`.
    pub fn phase2_update_primal(&mut self, initialise: bool) {
        if initialise {
            self.max_max_local_primal_infeasibility_ = 0.0;
            self.max_max_ignored_violation_ = 0.0;
            return;
        }
        self.timer_start(UPDATE_PRIMAL_CLOCK);
        let mut primal_infeasible = false;
        let mut max_local_primal_infeasibility = 0.0;
        let mut max_ignored_violation = 0.0;
        // Bounds are ignored only if shifts are made in rebuild()
        let ignore_bounds = PRIMAL_CORRECTION_STRATEGY == K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_IN_REBUILD;
        let pft = self.primal_feasibility_tolerance;
        let (use_col_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.col_aq.count, self.num_row);
        for i_entry in 0..u(to_entry) {
            let r = if use_col_indices { u(self.col_aq.index[i_entry]) } else { i_entry };
            self.ekk.info_.base_value_[r] -= self.theta_primal * self.col_aq.array[r];
            // Whether a bound is violated
            let lower = self.ekk.info_.base_lower_[r];
            let upper = self.ekk.info_.base_upper_[r];
            let value = self.ekk.info_.base_value_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - pft {
                bound_violated = -1;
            } else if value > upper + pft {
                bound_violated = 1;
            }
            if bound_violated == 0 {
                continue;
            }
            // A bound is violated
            if PRIMAL_CORRECTION_STRATEGY == K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_NONE {
                // Not used
                let primal_infeasibility = if bound_violated < 0 { lower - value } else { value - upper };
                max_local_primal_infeasibility = max(primal_infeasibility, max_local_primal_infeasibility);
                if primal_infeasibility > pft {
                    self.ekk.info_.num_primal_infeasibilities += 1;
                    primal_infeasible = true;
                }
            } else if ignore_bounds {
                // Not used
                let ignored_violation = if bound_violated < 0 { lower - value } else { value - upper };
                max_ignored_violation = max(ignored_violation, max_ignored_violation);
            } else {
                let i_col = self.ekk.basis_.basic_index_[r];
                let c = u(i_col);
                let mut bound_shift = 0.0;
                let base_value = self.ekk.info_.base_value_[r];
                let random_value = self.ekk.info_.num_tot_random_value_[c];
                if bound_violated > 0 {
                    // Perturb the upper bound to accommodate the
                    // infeasibility
                    let mut bound = self.ekk.info_.work_upper_[c];
                    self.shift_bound(false, i_col, base_value, random_value, &mut bound, &mut bound_shift);
                    self.ekk.info_.work_upper_[c] = bound;
                    self.ekk.info_.base_upper_[r] = self.ekk.info_.work_upper_[c];
                    self.ekk.info_.work_upper_shift_[c] += bound_shift;
                } else {
                    // Perturb the lower bound to accommodate the
                    // infeasibility
                    let mut bound = self.ekk.info_.work_lower_[c];
                    self.shift_bound(true, i_col, base_value, random_value, &mut bound, &mut bound_shift);
                    self.ekk.info_.work_lower_[c] = bound;
                    self.ekk.info_.base_lower_[r] = self.ekk.info_.work_lower_[c];
                    self.ekk.info_.work_lower_shift_[c] += bound_shift;
                }
                self.ekk.info_.bounds_shifted = true;
            }
        }
        if primal_infeasible {
            self.rebuild_reason = K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX;
            if max_local_primal_infeasibility > self.max_max_local_primal_infeasibility_ * 2.0 {
                self.max_max_local_primal_infeasibility_ = max_local_primal_infeasibility;
                printf("phase2UpdatePrimal: max_local_primal_infeasibility = %g\n", &[Arg::F(max_local_primal_infeasibility)]);
            }
            self.ekk.invalidate_primal_max_sum_infeasibility_record();
        }
        if max_ignored_violation > self.max_max_ignored_violation_ * 2.0 {
            self.max_max_ignored_violation_ = max_ignored_violation;
            printf("phase2UpdatePrimal: max_ignored_violation = %g\n", &[Arg::F(max_ignored_violation)]);
        }
        let info = &mut self.ekk.info_;
        info.updated_primal_objective_value += info.work_dual_[u(self.variable_in)] * self.theta_primal;
        self.timer_stop(UPDATE_PRIMAL_CLOCK);
    }

    /// `correctPrimal(initialise)`.
    pub fn correct_primal(&mut self, initialise: bool) -> bool {
        let hf = HIGHSINT_FORMAT;
        if PRIMAL_CORRECTION_STRATEGY == K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_NONE {
            return true;
        }
        if initialise {
            self.max_max_primal_correction_ = 0.0;
            return true;
        }
        let pft = self.primal_feasibility_tolerance;
        let mut num_primal_correction: HighsInt = 0;
        let mut max_primal_correction = 0.0;
        let mut sum_primal_correction = 0.0;
        let mut num_primal_correction_skipped: HighsInt = 0;
        for r in 0..u(self.num_row) {
            let lower = self.ekk.info_.base_lower_[r];
            let upper = self.ekk.info_.base_upper_[r];
            let value = self.ekk.info_.base_value_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - pft {
                bound_violated = -1;
            } else if value > upper + pft {
                bound_violated = 1;
            }
            if bound_violated != 0 {
                if self.ekk.info_.allow_bound_perturbation {
                    let i_col = self.ekk.basis_.basic_index_[r];
                    let c = u(i_col);
                    let mut bound_shift = 0.0;
                    let base_value = self.ekk.info_.base_value_[r];
                    let random_value = self.ekk.info_.num_tot_random_value_[c];
                    if bound_violated > 0 {
                        // Perturb the upper bound to accommodate the
                        // infeasibility
                        let mut bound = self.ekk.info_.work_upper_[c];
                        self.shift_bound(false, i_col, base_value, random_value, &mut bound, &mut bound_shift);
                        self.ekk.info_.work_upper_[c] = bound;
                        self.ekk.info_.base_upper_[r] = self.ekk.info_.work_upper_[c];
                        self.ekk.info_.work_upper_shift_[c] += bound_shift;
                    } else {
                        // Perturb the lower bound to accommodate the
                        // infeasibility
                        let mut bound = self.ekk.info_.work_lower_[c];
                        self.shift_bound(true, i_col, base_value, random_value, &mut bound, &mut bound_shift);
                        self.ekk.info_.work_lower_[c] = bound;
                        self.ekk.info_.base_lower_[r] = self.ekk.info_.work_lower_[c];
                        self.ekk.info_.work_lower_shift_[c] += bound_shift;
                    }
                    num_primal_correction += 1;
                    max_primal_correction = max(bound_shift, max_primal_correction);
                    sum_primal_correction += bound_shift;
                    // (bounds_shifted is not recorded here in the original.)
                    self.ekk.info_.bounds_perturbed = true;
                } else {
                    // Bound perturbation is not permitted
                    num_primal_correction_skipped += 1;
                }
            }
        }
        if num_primal_correction_skipped != 0 {
            // (A HighsInt for %d: the low 32 bits.)
            self.log_dev(
                HighsLogType::Error,
                "correctPrimal: Missed %d bound shifts\n",
                &[Arg::I(num_primal_correction_skipped as i32 as i64)],
            );
            return false;
        }
        if max_primal_correction > 2.0 * self.max_max_primal_correction_ {
            self.log_dev(
                HighsLogType::Info,
                &format!("phase2CorrectPrimal: num / max / sum primal corrections = %{hf} / %g / %g\n"),
                &[Arg::I(num_primal_correction as i64), Arg::F(max_primal_correction), Arg::F(sum_primal_correction)],
            );
            self.max_max_primal_correction_ = max_primal_correction;
        }
        true
    }

    /// `basicFeasibilityChangeUpdateDual()`.
    pub fn basic_feasibility_change_update_dual(&mut self) {
        self.timer_start(UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK);
        // (See the original's comment: the change in the basic cost of a
        // logical is subtracted below, and was added in
        // phase1UpdatePrimal.)
        self.basic_feasibility_change_btran();
        self.basic_feasibility_change_price();
        let num_col = self.num_col;
        let (use_row_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.row_basic_feasibility_change.count, num_col);
        for i_entry in 0..u(to_entry) {
            let i_col = if use_row_indices { u(self.row_basic_feasibility_change.index[i_entry]) } else { i_entry };
            self.ekk.info_.work_dual_[i_col] -= self.row_basic_feasibility_change.array[i_col];
        }
        let (use_col_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.col_basic_feasibility_change.count, self.num_row);
        for i_entry in 0..u(to_entry) {
            let i_row = if use_col_indices { u(self.col_basic_feasibility_change.index[i_entry]) } else { i_entry };
            let i_col = u(num_col) + i_row;
            self.ekk.info_.work_dual_[i_col] -= self.col_basic_feasibility_change.array[i_row];
        }
        self.ekk.invalidate_dual_infeasibility_record();
        self.timer_stop(UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK);
    }

    /// `basicFeasibilityChangeBtran()`.
    pub fn basic_feasibility_change_btran(&mut self) {
        self.timer_start(BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK);
        let solver_num_row = self.ekk.lp_.num_row_;
        if self.summary_data() {
            let d = self.ekk.info_.col_basic_feasibility_change_density;
            self.ekk
                .analysis_
                .operation_record_before_vector(K_SIMPLEX_NLA_BTRAN_BASIC_FEASIBILITY_CHANGE, &self.col_basic_feasibility_change, d);
        }
        {
            let e = &*self.ekk;
            e.simplex_nla_.btran(
                &e.lp_,
                &e.basis_.basic_index_,
                &mut self.col_basic_feasibility_change,
                e.info_.col_basic_feasibility_change_density,
                e.factor_clock(),
            );
        }
        if self.summary_data() {
            self.ekk
                .analysis_
                .operation_record_after_vector(K_SIMPLEX_NLA_BTRAN_BASIC_FEASIBILITY_CHANGE, &self.col_basic_feasibility_change);
        }
        let local_col_basic_feasibility_change_density = self.col_basic_feasibility_change.count as f64 / solver_num_row as f64;
        self.update_density(local_col_basic_feasibility_change_density, |e| &mut e.info_.col_basic_feasibility_change_density);
        self.timer_stop(BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK);
    }

    /// `basicFeasibilityChangePrice()`.
    pub fn basic_feasibility_change_price(&mut self) {
        self.timer_start(PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK);
        let local_density = 1.0 * self.col_basic_feasibility_change.count as f64 / self.num_row as f64;
        let price_strategy = self.ekk.info_.price_strategy;
        let (use_col_price, use_row_price_w_switch) = self.ekk.choose_price_technique(price_strategy, local_density);
        if self.summary_data() {
            let density = self.ekk.info_.col_basic_feasibility_change_density;
            let v = &self.col_basic_feasibility_change;
            let a = &mut self.ekk.analysis_;
            if use_col_price {
                let expected_density = 1.0;
                a.operation_record_before_vector(K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE, v, expected_density);
                a.num_col_price += 1;
            } else if use_row_price_w_switch {
                a.operation_record_before_vector(K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE, v, density);
                a.num_row_price_with_switch += 1;
            } else {
                a.operation_record_before_vector(K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE, v, density);
                a.num_row_price += 1;
            }
        }
        self.row_basic_feasibility_change.clear();
        let quad_precision = false;
        let report = crate::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF;
        if use_col_price {
            // Column-wise PRICE
            self.ekk
                .lp_
                .a_matrix_
                .price_by_column(quad_precision, &mut self.row_basic_feasibility_change, &self.col_basic_feasibility_change, report);
        } else if use_row_price_w_switch {
            // Hyper-sparse row-wise PRICE, switching if the result becomes
            // dense
            let switch_density = K_HYPER_PRICE_DENSITY;
            let density = self.ekk.info_.row_basic_feasibility_change_density;
            self.ekk.ar_matrix_.price_by_row_with_switch(
                quad_precision,
                &mut self.row_basic_feasibility_change,
                &self.col_basic_feasibility_change,
                density,
                0,
                switch_density,
                report,
            );
        } else {
            // Hyper-sparse row-wise PRICE
            self.ekk
                .ar_matrix_
                .price_by_row(quad_precision, &mut self.row_basic_feasibility_change, &self.col_basic_feasibility_change, report);
        }
        if use_col_price {
            // Zero the components of basic variables (nonbasicFlag is 0)
            for i_col in 0..u(self.num_col) {
                self.row_basic_feasibility_change.array[i_col] *= self.ekk.basis_.nonbasic_flag_[i_col] as f64;
            }
        }
        // The average density
        let local_row_basic_feasibility_change_density = self.row_basic_feasibility_change.count as f64 / self.num_col as f64;
        self.update_density(local_row_basic_feasibility_change_density, |e| &mut e.info_.row_basic_feasibility_change_density);
        if self.summary_data() {
            self.ekk
                .analysis_
                .operation_record_after_vector(K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE, &self.row_basic_feasibility_change);
        }
        self.timer_stop(PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK);
    }

    /// `initialiseDevexFramework()`.
    pub fn initialise_devex_framework(&mut self) {
        let num_tot = u(self.num_tot);
        self.edge_weight_.clear();
        self.edge_weight_.resize(num_tot, 1.0);
        self.devex_index_.clear();
        self.devex_index_.resize(num_tot, 0);
        for i_col in 0..num_tot {
            let nonbasic_flag = self.ekk.basis_.nonbasic_flag_[i_col] as HighsInt;
            self.devex_index_[i_col] = nonbasic_flag * nonbasic_flag;
        }
        self.num_devex_iterations_ = 0;
        self.num_bad_devex_weight_ = 0;
        self.set |= h47::NUM_DEVEX_ITERATIONS;
        if REPORT_HYPER_CHUZC {
            printf("initialiseDevexFramework\n", &[]);
        }
        self.hyper_choose_column_clear();
    }

    /// `updateDevex()`.
    pub fn update_devex(&mut self) {
        self.timer_start(DEVEX_UPDATE_WEIGHT_CLOCK);
        // The pivot weight from the reference set
        let mut d_pivot_weight = 0.0;
        let (use_col_indices, to_entry) = self.ekk.simplex_nla_.sparse_loop_style(self.col_aq.count, self.num_row);
        for i_entry in 0..u(to_entry) {
            let r = if use_col_indices { u(self.col_aq.index[i_entry]) } else { i_entry };
            let i_col = u(self.ekk.basis_.basic_index_[r]);
            let d_alpha = self.devex_index_[i_col] as f64 * self.col_aq.array[r];
            d_pivot_weight += d_alpha * d_alpha;
        }
        d_pivot_weight += self.devex_index_[u(self.variable_in)] as f64 * 1.0;
        // Whether the saved weight is too large
        if self.edge_weight_[u(self.variable_in)] > K_BAD_DEVEX_WEIGHT_FACTOR * d_pivot_weight {
            self.num_bad_devex_weight_ += 1;
        }
        // The Devex weights of all
        let d_pivot = self.col_aq.array[u(self.row_out)];
        d_pivot_weight /= d_pivot * d_pivot;
        for i_el in 0..u(self.row_ap.count) {
            let i_col = u(self.row_ap.index[i_el]);
            let alpha = self.row_ap.array[i_col];
            let mut devex = d_pivot_weight * alpha * alpha;
            devex += self.devex_index_[i_col] as f64 * 1.0;
            if self.edge_weight_[i_col] < devex {
                self.edge_weight_[i_col] = devex;
            }
        }
        for i_el in 0..u(self.row_ep.count) {
            let i_row = u(self.row_ep.index[i_el]);
            let i_col = i_row + u(self.num_col);
            let alpha = self.row_ep.array[i_row];
            let mut devex = d_pivot_weight * alpha * alpha;
            devex += self.devex_index_[i_col] as f64 * 1.0;
            if self.edge_weight_[i_col] < devex {
                self.edge_weight_[i_col] = devex;
            }
        }
        // The Devex weights of the pivots
        self.edge_weight_[u(self.variable_out)] = max(1.0, d_pivot_weight);
        self.edge_weight_[u(self.variable_in)] = 1.0;
        self.num_devex_iterations_ += 1;
        self.timer_stop(DEVEX_UPDATE_WEIGHT_CLOCK);
    }

    /// `computePrimalSteepestEdgeWeights()`.
    pub fn compute_primal_steepest_edge_weights(&mut self) {
        let report_var: HighsInt = -16;
        self.edge_weight_.resize(u(self.num_tot), 0.0);
        if self.ekk.logical_basis() {
            let a_matrix = &self.ekk.lp_.a_matrix_;
            for i_col in 0..u(self.num_col) {
                self.edge_weight_[i_col] = 1.0;
                for i_el in u(a_matrix.start_[i_col])..u(a_matrix.start_[i_col + 1]) {
                    self.edge_weight_[i_col] += a_matrix.value_[i_el] * a_matrix.value_[i_el];
                }
            }
        } else {
            let mut local_col_aq = HVector::default();
            local_col_aq.setup(self.num_row);
            for i_var in 0..self.num_tot {
                if self.ekk.basis_.nonbasic_flag_[u(i_var)] != 0 {
                    self.edge_weight_[u(i_var)] = self.compute_primal_steepest_edge_weight(i_var, &mut local_col_aq);
                    if i_var == report_var {
                        printf("Tableau column %d\nRow       Value\n", &[Arg::I(report_var as i32 as i64)]);
                        for i_row in 0..u(self.num_row) {
                            if local_col_aq.array[i_row] != 0.0 {
                                printf("%3d  %10.7g\n", &[Arg::I(i_row as i32 as i64), Arg::F(local_col_aq.array[i_row])]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// `computePrimalSteepestEdgeWeight(iVar, local_col_aq)`.
    pub fn compute_primal_steepest_edge_weight(&mut self, i_var: HighsInt, local_col_aq: &mut HVector) -> f64 {
        local_col_aq.clear();
        self.ekk.lp_.a_matrix_.collect_aj(local_col_aq, i_var, 1.0);
        local_col_aq.pack_flag = false;
        {
            let e = &*self.ekk;
            e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, local_col_aq, e.info_.col_aq_density, e.factor_clock());
        }
        let local_col_aq_density = (1.0 * local_col_aq.count as f64) / self.ekk.lp_.num_row_ as f64;
        self.update_density(local_col_aq_density, |e| &mut e.info_.col_aq_density);
        1.0 + local_col_aq.norm2()
    }

    /// `updatePrimalSteepestEdgeWeights()`.
    pub fn update_primal_steepest_edge_weights(&mut self) {
        // (See the original's comment for the update formula: the weights
        // need mu = B^{-T} hat{a}_q.)
        self.col_steepest_edge.copy_from(&self.col_aq);
        let mut cse = std::mem::take(&mut self.col_steepest_edge);
        self.update_btran_pse(&mut cse);
        self.col_steepest_edge = cse;
        let col_aq_squared_2norm = self.col_aq.norm2();
        let report_col_aq = false;
        if report_col_aq {
            printf(
                "updatePrimalSteepestEdgeWeights: in = %d; out = %d; ||col_aq||^2 = %g\n",
                &[Arg::I(self.variable_in as i32 as i64), Arg::I(self.variable_out as i32 as i64), Arg::F(col_aq_squared_2norm)],
            );
            printf("Pivotal column %d\nRow       Value\n", &[Arg::I(self.variable_in as i32 as i64)]);
            for i_row in 0..u(self.num_row) {
                if self.col_aq.array[i_row] != 0.0 {
                    printf("%3d  %10.7g\n", &[Arg::I(i_row as i32 as i64), Arg::F(self.col_aq.array[i_row])]);
                }
            }
        }
        let a_matrix = &self.ekk.lp_.a_matrix_;
        let nonbasic_flag = &self.ekk.basis_.nonbasic_flag_;
        let num_col = self.num_col;
        let mut i_var: HighsInt;
        let mut pivotal_row_value: f64;
        for i_x in 0..u(self.row_ap.count + self.row_ep.count) {
            if (i_x as HighsInt) < self.row_ap.count {
                i_var = self.row_ap.index[i_x];
                pivotal_row_value = self.row_ap.array[u(i_var)];
            } else {
                let i_row = self.row_ep.index[i_x - u(self.row_ap.count)];
                i_var = num_col + i_row;
                pivotal_row_value = self.row_ep.array[u(i_row)];
            }
            if i_var == self.variable_in {
                continue;
            }
            let v = u(i_var);
            if nonbasic_flag[v] == 0 {
                continue;
            }
            let lambda = pivotal_row_value / self.alpha_col;
            let mut mu_aj = 0.0;
            if i_var < num_col {
                for i_el in u(a_matrix.start_[v])..u(a_matrix.start_[v + 1]) {
                    mu_aj += self.col_steepest_edge.array[u(a_matrix.index_[i_el])] * a_matrix.value_[i_el];
                }
            } else {
                mu_aj = self.col_steepest_edge.array[u(i_var - num_col)];
            }
            let min_weight = 1.0 + lambda * lambda;
            self.edge_weight_[v] += lambda * lambda * col_aq_squared_2norm - 2.0 * lambda * mu_aj;
            self.edge_weight_[v] += lambda * lambda;
            if self.edge_weight_[v] < min_weight {
                self.edge_weight_[v] = min_weight;
            }
        }
        // The weight of the leaving variable: (||col_aq||^2 + 1) / pivot^2
        self.edge_weight_[u(self.variable_out)] = (1.0 + col_aq_squared_2norm) / (self.alpha_col * self.alpha_col);
        self.edge_weight_[u(self.variable_in)] = 0.0;
    }

    /// `updateDualSteepestEdgeWeights()`.
    pub fn update_dual_steepest_edge_weights(&mut self) {
        self.col_steepest_edge.copy_from(&self.row_ep);
        let mut cse = std::mem::take(&mut self.col_steepest_edge);
        self.update_ftran_dse(&mut cse);
        self.col_steepest_edge = cse;
        let r = u(self.row_out);
        // The weight from row_ep over-writes the updated weight
        if self.ekk.simplex_in_scaled_space_ {
            self.ekk.dual_edge_weight_[r] = self.row_ep.norm2();
        } else {
            let e = &*self.ekk;
            let w = e.simplex_nla_.row_ep_2norm_in_scaled_space(&e.lp_, &e.basis_.basic_index_, self.row_out, &self.row_ep);
            self.ekk.dual_edge_weight_[r] = w;
        }
        let pivot_in_scaled_space = {
            let e = &*self.ekk;
            e.simplex_nla_.pivot_in_scaled_space(&e.lp_, &e.basis_.basic_index_, &self.col_aq, self.variable_in, self.row_out)
        };
        let new_pivotal_edge_weight = self.ekk.dual_edge_weight_[r] / (pivot_in_scaled_space * pivot_in_scaled_space);
        let kai = -2.0 / pivot_in_scaled_space;
        self.ekk.update_dual_steepest_edge_weights(
            self.row_out,
            self.variable_in,
            &self.col_aq,
            new_pivotal_edge_weight,
            kai,
            &self.col_steepest_edge.array,
        );
        self.ekk.dual_edge_weight_[r] = new_pivotal_edge_weight;
    }

    /// `updateFtranDSE(col_steepest_edge)`.
    pub fn update_ftran_dse(&mut self, col_steepest_edge: &mut HVector) {
        // (For the scaling, see HEkkDual::updateFtranDSE.)
        self.timer_start(FTRAN_DSE_CLOCK);
        if self.summary_data() {
            let d = self.ekk.info_.row_dse_density;
            self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_FTRAN_DSE, col_steepest_edge, d);
        }
        {
            let e = &*self.ekk;
            // Apply R^{-1}
            e.simplex_nla_.unapply_basis_matrix_row_scale(&e.lp_, col_steepest_edge);
            // FTRAN-DSE
            e.simplex_nla_.ftran_in_scaled_space(col_steepest_edge, e.info_.row_dse_density, e.factor_clock());
        }
        if self.summary_data() {
            self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_FTRAN_DSE, col_steepest_edge);
        }
        self.timer_stop(FTRAN_DSE_CLOCK);
        let local_row_dse_density = (1.0 * col_steepest_edge.count as f64) / self.num_row as f64;
        self.update_density(local_row_dse_density, |e| &mut e.info_.row_dse_density);
    }

    /// `updateBtranPSE(col_steepest_edge)`.
    pub fn update_btran_pse(&mut self, col_steepest_edge: &mut HVector) {
        self.timer_start(BTRAN_PSE_CLOCK);
        if self.summary_data() {
            let d = self.ekk.info_.col_steepest_edge_density;
            self.ekk.analysis_.operation_record_before_vector(K_SIMPLEX_NLA_BTRAN_PSE, col_steepest_edge, d);
        }
        {
            let e = &*self.ekk;
            e.simplex_nla_.btran(&e.lp_, &e.basis_.basic_index_, col_steepest_edge, e.info_.col_steepest_edge_density, e.factor_clock());
        }
        if self.summary_data() {
            self.ekk.analysis_.operation_record_after_vector(K_SIMPLEX_NLA_BTRAN_PSE, col_steepest_edge);
        }
        self.timer_stop(BTRAN_PSE_CLOCK);
        let local_col_steepest_edge_density = (1.0 * col_steepest_edge.count as f64) / self.num_row as f64;
        self.update_density(local_col_steepest_edge_density, |e| &mut e.info_.col_steepest_edge_density);
    }

    /// `updateVerify()`.
    pub fn update_verify(&mut self) {
        let hf = HIGHSINT_FORMAT;
        let numerical_trouble_tolerance = 1e-7;
        self.numerical_trouble = 0.0;
        self.set |= h47::NUMERICAL_TROUBLE | h47::ALPHA_ROW;
        let abs_alpha_from_col = self.alpha_col.abs();
        let alpha_row_source: &[u8];
        if self.variable_in < self.num_col {
            self.alpha_row = self.row_ap.array[u(self.variable_in)];
            alpha_row_source = b"Col";
        } else {
            self.alpha_row = self.row_ep.array[u(self.variable_in - self.num_col)];
            alpha_row_source = b"Row";
        }
        let abs_alpha_from_row = self.alpha_row.abs();
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        let min_abs_alpha = min(abs_alpha_from_col, abs_alpha_from_row);
        self.numerical_trouble = abs_alpha_diff / min_abs_alpha;
        if self.numerical_trouble > numerical_trouble_tolerance {
            self.log_dev(
                HighsLogType::Info,
                &format!("Numerical check: Iter %4{hf}: alpha_col = %12g, (From %3s alpha_row = %12g), aDiff = %12g: measure = %12g\n"),
                &[
                    Arg::I(self.ekk.iteration_count_ as i64),
                    Arg::F(self.alpha_col),
                    Arg::S(alpha_row_source),
                    Arg::F(self.alpha_row),
                    Arg::F(abs_alpha_diff),
                    Arg::F(self.numerical_trouble),
                ],
            );
        }
        // Reinvert if the relative difference is large enough and there
        // have been updates
        if self.numerical_trouble > 1e-7 && self.ekk.info_.update_count > 0 {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
        }
    }

    /// `iterationAnalysisData()`.
    pub fn iteration_analysis_data(&mut self) {
        // Possibly the infeasibility data
        if self.ekk.analysis_.analyse_simplex_runtime_data {
            self.ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::Primal, K_SOLVE_PHASE2);
        }
        // (Port only, H47.)
        self.ekk.analysis_indeterminate_ = if self.nested { h47::PRIMAL & !self.set } else { 0 };
        let ekk = &mut *self.ekk;
        let info = &ekk.info_;
        let a = &mut ekk.analysis_;
        a.simplex_strategy = K_SIMPLEX_STRATEGY_PRIMAL;
        a.edge_weight_mode = self.edge_weight_mode;
        a.solve_phase = self.solve_phase;
        a.simplex_iteration_count = ekk.iteration_count_;
        a.devex_iteration_count = self.num_devex_iterations_;
        a.pivotal_row_index = self.row_out;
        a.leaving_variable = self.variable_out;
        a.entering_variable = self.variable_in;
        a.rebuild_reason = self.rebuild_reason;
        a.reduced_rhs_value = 0.0;
        a.reduced_cost_value = 0.0;
        a.edge_weight = 0.0;
        a.primal_delta = 0.0;
        a.primal_step = self.theta_primal;
        a.dual_step = self.theta_dual;
        a.pivot_value_from_column = self.alpha_col;
        a.pivot_value_from_row = self.alpha_row;
        a.numerical_trouble = self.numerical_trouble;
        a.edge_weight_error = ekk.edge_weight_error_;
        a.objective_value = info.updated_primal_objective_value;
        a.num_primal_infeasibility = info.num_primal_infeasibilities;
        a.num_dual_infeasibility = info.num_dual_infeasibilities;
        a.sum_primal_infeasibility = info.sum_primal_infeasibilities;
        a.sum_dual_infeasibility = info.sum_dual_infeasibilities;
        if self.edge_weight_mode == EdgeWeightMode::Devex && self.num_devex_iterations_ == 0 {
            a.num_devex_framework += 1;
        }
        a.col_aq_density = info.col_aq_density;
        a.row_ep_density = info.row_ep_density;
        a.row_ap_density = info.row_ap_density;
        a.row_dse_density = info.row_dse_density;
        a.col_steepest_edge_density = info.col_steepest_edge_density;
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
        self.iteration_analysis_data();
        self.ekk.analysis_.iteration_report();
        if self.summary_data() {
            self.ekk.analysis_.iteration_record();
        }
    }

    /// `localReportIterHeader()`.
    pub fn local_report_iter_header(&self) {
        printf(" Iter ColIn Row_Out ColOut\n", &[]);
    }

    /// `localReportIter(header)`: switched off by `report_hyper_chuzc`.
    pub fn local_report_iter(&mut self, header: bool) {
        if !REPORT_HYPER_CHUZC {
            return;
        }
        let hf = HIGHSINT_FORMAT;
        let iteration_count = self.ekk.iteration_count_;
        if header {
            self.local_report_iter_header();
            self.last_header_iteration_count_ = iteration_count;
        } else {
            if self.ekk.iteration_count_ > self.last_header_iteration_count_ + 10 {
                self.local_report_iter_header();
                self.last_header_iteration_count_ = iteration_count;
            }
            if self.row_out >= 0 {
                printf(
                    &format!("%5{hf} %5{hf}  %5{hf}  %5{hf}"),
                    &[Arg::I(iteration_count as i64), Arg::I(self.variable_in as i64), Arg::I(self.row_out as i64), Arg::I(self.variable_out as i64)],
                );
            } else {
                printf(&format!("%5{hf} %5{hf} Bound flip   "), &[Arg::I(iteration_count as i64), Arg::I(self.variable_in as i64)]);
            }
            if CHECK_COLUMN >= 0 && iteration_count >= CHECK_ITER {
                let cc = u(CHECK_COLUMN);
                let info = &self.ekk.info_;
                let flag = self.ekk.basis_.nonbasic_flag_[cc] as HighsInt;
                let mv = self.ekk.basis_.nonbasic_move_[cc] as HighsInt;
                let lower = info.work_lower_[cc];
                let upper = info.work_upper_[cc];
                let value;
                if flag == K_NONBASIC_FLAG_TRUE as HighsInt {
                    value = info.work_value_[cc];
                } else {
                    let mut i_row = 0;
                    while i_row < u(self.num_row) {
                        if self.ekk.basis_.basic_index_[i_row] == CHECK_COLUMN {
                            break;
                        }
                        i_row += 1;
                    }
                    value = info.base_value_[i_row];
                }
                printf(
                    &format!(": Var %2{hf} (%1{hf}, %2{hf}) [%9.4g, %9.4g, %9.4g]"),
                    &[Arg::I(CHECK_COLUMN as i64), Arg::I(flag as i64), Arg::I(mv as i64), Arg::F(lower), Arg::F(value), Arg::F(upper)],
                );
                if flag == K_NONBASIC_FLAG_TRUE as HighsInt {
                    let dual = info.work_dual_[cc];
                    let weight = self.edge_weight_[cc];
                    let mut infeasibility = (-mv) as f64 * dual;
                    if lower == -K_HIGHS_INF && upper == K_HIGHS_INF {
                        infeasibility = dual.abs();
                    }
                    if infeasibility < self.dual_feasibility_tolerance {
                        infeasibility = 0.0;
                    }
                    let measure = infeasibility * infeasibility / weight;
                    printf(" Du = %9.4g; Wt = %9.4g; Ms = %9.4g", &[Arg::F(dual), Arg::F(weight), Arg::F(measure)]);
                }
            }
            printf("\n", &[]);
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

    /// `getNonbasicFreeColumnSet()`.
    pub fn get_nonbasic_free_column_set(&mut self) {
        if self.num_free_col == 0 {
            return;
        }
        self.nonbasic_free_col_set.clear();
        for i_col in 0..self.num_tot {
            let c = u(i_col);
            let nonbasic_free = self.ekk.basis_.nonbasic_flag_[c] == K_NONBASIC_FLAG_TRUE
                && self.ekk.info_.work_lower_[c] <= -K_HIGHS_INF
                && self.ekk.info_.work_upper_[c] >= K_HIGHS_INF;
            if nonbasic_free {
                self.nonbasic_free_col_set.add(i_col);
            }
        }
    }

    /// `removeNonbasicFreeColumn()`.
    pub fn remove_nonbasic_free_column(&mut self) {
        let hf = HIGHSINT_FORMAT;
        let remove_nonbasic_free_column = self.ekk.basis_.nonbasic_move_[u(self.variable_in)] == 0;
        if remove_nonbasic_free_column {
            let removed_nonbasic_free_column = self.nonbasic_free_col_set.remove(self.variable_in);
            if !removed_nonbasic_free_column {
                self.log_dev(
                    HighsLogType::Error,
                    &format!("HEkkPrimal::phase1update failed to remove nonbasic free column %{hf}\n"),
                    &[Arg::I(self.variable_in as i64)],
                );
            }
        }
    }

    /// `adjustPerturbedEquationOut()`.
    pub fn adjust_perturbed_equation_out(&mut self) {
        if !self.ekk.info_.bounds_perturbed {
            return;
        }
        let lp = &self.ekk.lp_;
        let vo = self.variable_out;
        let (lp_lower, lp_upper) = if vo < self.num_col {
            (lp.col_lower_[u(vo)], lp.col_upper_[u(vo)])
        } else {
            let r = u(vo - self.num_col);
            (-lp.row_upper_[r], -lp.row_lower_[r])
        };
        if lp_lower < lp_upper {
            return;
        }
        // The leaving variable is fixed
        let true_fixed_value = lp_lower;
        // theta_primal so that the variable leaves at its fixed value
        let info = &mut self.ekk.info_;
        self.theta_primal = (info.base_value_[u(self.row_out)] - true_fixed_value) / self.alpha_col;
        info.work_lower_[u(vo)] = true_fixed_value;
        info.work_upper_[u(vo)] = true_fixed_value;
        info.work_range_[u(vo)] = 0.0;
        self.value_in = info.work_value_[u(self.variable_in)] + self.theta_primal;
    }

    /// `getBasicPrimalInfeasibility()`: the num/max/sum of basic primal
    /// infeasibilities.
    pub fn get_basic_primal_infeasibility(&mut self) {
        self.timer_start(COMPUTE_PR_IFS_CLOCK);
        let primal_feasibility_tolerance = self.ekk.opt().primal_feasibility_tolerance;
        let info = &mut self.ekk.info_;
        let updated_num_primal_infeasibility = info.num_primal_infeasibilities;
        let mut num_primal_infeasibility: HighsInt = 0;
        let mut max_primal_infeasibility = 0.0;
        let mut sum_primal_infeasibility = 0.0;
        for i_row in 0..u(self.num_row) {
            let value = info.base_value_[i_row];
            let lower = info.base_lower_[i_row];
            let upper = info.base_upper_[i_row];
            let mut primal_infeasibility = 0.0;
            if value < lower - primal_feasibility_tolerance {
                primal_infeasibility = lower - value;
            } else if value > upper + primal_feasibility_tolerance {
                primal_infeasibility = value - upper;
            }
            if primal_infeasibility > 0.0 {
                if primal_infeasibility > primal_feasibility_tolerance {
                    num_primal_infeasibility += 1;
                }
                max_primal_infeasibility = max(primal_infeasibility, max_primal_infeasibility);
                sum_primal_infeasibility += primal_infeasibility;
            }
        }
        info.num_primal_infeasibilities = num_primal_infeasibility;
        info.max_primal_infeasibility = max_primal_infeasibility;
        info.sum_primal_infeasibilities = sum_primal_infeasibility;
        // (The original asserts that a valid updated count is right.)
        let _ = updated_num_primal_infeasibility;
        self.timer_stop(COMPUTE_PR_IFS_CLOCK);
    }

    /// `shiftBound(lower, iVar, value, random_value, bound, shift)`.
    pub fn shift_bound(&self, lower: bool, i_var: HighsInt, value: f64, random_value: f64, bound: &mut f64, shift: &mut f64) {
        // (Very large infeasibilities may leave new_infeasibility positive,
        // see #1144: degeneracy is accepted then.)
        let pft = self.primal_feasibility_tolerance;
        let feasibility = (1.0 + random_value) * pft;
        let old_bound = *bound;
        let type_: &[u8];
        let infeasibility;
        let new_infeasibility;
        if lower {
            // The lower bound is shifted
            type_ = b"lower";
            infeasibility = *bound - value;
            // The amount by which value becomes feasible, so that it is
            // (ideally) not degenerate
            *shift = infeasibility + feasibility;
            *bound -= *shift;
            new_infeasibility = *bound - value;
        } else {
            // The upper bound is shifted
            type_ = b"upper";
            infeasibility = value - *bound;
            *shift = infeasibility + feasibility;
            *bound += *shift;
            new_infeasibility = value - *bound;
        }
        if new_infeasibility > 0.0 {
            // new_infeasibility should not be positive
            let error = (new_infeasibility + feasibility).abs();
            self.log_dev(
                HighsLogType::Info,
                "HEkkPrimal::shiftBound Value(%4d) = %10.4g exceeds %s: old_bound = %g; random_value = %g; value = %g; feasibility = %g; infeasibility = %g; shift = %g; bound = %g; new_infeasibility = %g with error %g\n",
                &[
                    Arg::I(i_var as i32 as i64),
                    Arg::F(value),
                    Arg::S(type_),
                    Arg::F(old_bound),
                    Arg::F(random_value),
                    Arg::F(value),
                    Arg::F(feasibility),
                    Arg::F(infeasibility),
                    Arg::F(*shift),
                    Arg::F(*bound),
                    Arg::F(new_infeasibility),
                    Arg::F(error),
                ],
            );
        }
    }

    /// `savePrimalRay()`.
    pub fn save_primal_ray(&mut self) {
        self.ekk.primal_ray_record_.clear();
        self.ekk.primal_ray_record_.index = self.variable_in;
        self.ekk.primal_ray_record_.sign = -self.move_in;
    }

    /// `debugPrimalSimplex(message, initialise)`.
    pub fn debug_primal_simplex(&mut self, message: &str, initialise: bool) -> HighsDebugStatus {
        let mut return_status = self.ekk.debug_simplex(message, ALGORITHM, self.solve_phase, initialise);
        if return_status == HighsDebugStatus::LogicalError {
            return return_status;
        }
        if initialise {
            return return_status;
        }
        return_status = self.ekk.debug_nonbasic_free_column_set(self.num_free_col, &mut self.nonbasic_free_col_set);
        if return_status == HighsDebugStatus::LogicalError {
            return return_status;
        }
        HighsDebugStatus::Ok
    }

    /// `debugPrimalSteepestEdgeWeights(message)`.
    pub fn debug_primal_steepest_edge_weights_message(&mut self, _message: &str) -> HighsDebugStatus {
        // The expensive check is forced for development work by a constant
        let check_primal_edge_weights = true;
        if check_primal_edge_weights {
            let check_all_primal_edge_weights = false;
            let alt_debug_level = if check_all_primal_edge_weights {
                K_HIGHS_DEBUG_LEVEL_EXPENSIVE as HighsInt
            } else {
                K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt
            };
            self.debug_primal_steepest_edge_weights(alt_debug_level)
        } else {
            self.debug_primal_steepest_edge_weights(-1)
        }
    }

    /// `debugPrimalSteepestEdgeWeights(alt_debug_level)`.
    pub fn debug_primal_steepest_edge_weights(&mut self, alt_debug_level: HighsInt) -> HighsDebugStatus {
        let use_debug_level = if alt_debug_level >= 0 { alt_debug_level } else { self.ekk.opt().highs_debug_level };
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let num_row = self.ekk.lp_.num_row_;
        let nonbasic_flag = self.ekk.basis_.nonbasic_flag_.clone();
        let mut primal_steepest_edge_weight_norm = 0.0;
        let mut primal_steepest_edge_weight_error = 0.0;
        let num_check_weight: HighsInt;
        let mut local_col_aq = HVector::default();
        local_col_aq.setup(num_row);
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_EXPENSIVE as HighsInt {
            for i_var in 0..u(self.num_tot) {
                primal_steepest_edge_weight_norm += (nonbasic_flag[i_var] as f64 * self.edge_weight_[i_var]).abs();
            }
            // Just check a few weights
            num_check_weight = std::cmp::max(1, std::cmp::min(10, self.num_tot / 10));
            if !nonbasic_flag[..u(self.num_tot)].iter().any(|&f| f != 0) {
                // The original draws for a nonbasic variable without end.
                crate::cxx::ub::endless("HEkkPrimal::debugPrimalSteepestEdgeWeights: no nonbasic variable to draw");
                return HighsDebugStatus::Ok;
            }
            for _ in 0..num_check_weight {
                let mut i_var;
                loop {
                    i_var = self.random_.integer_sup(self.num_tot);
                    if nonbasic_flag[u(i_var)] != 0 {
                        break;
                    }
                }
                let true_weight = self.compute_primal_steepest_edge_weight(i_var, &mut local_col_aq);
                primal_steepest_edge_weight_error += (self.edge_weight_[u(i_var)] - true_weight).abs();
            }
        } else {
            // Check all weights
            num_check_weight = self.num_col;
            let updated_primal_edge_weight = self.edge_weight_.clone();
            self.compute_primal_steepest_edge_weights();
            for i_var in 0..u(self.num_tot) {
                if nonbasic_flag[i_var] == 0 {
                    continue;
                }
                primal_steepest_edge_weight_norm += self.edge_weight_[i_var].abs();
                let error = (updated_primal_edge_weight[i_var] - self.edge_weight_[i_var]).abs();
                if error > 1e-4 {
                    printf(
                        "debugPrimalSteepestEdgeWeights: var = %2d; weight (true = %10.4g; updated = %10.4g) error = %10.4g\n",
                        &[Arg::I(i_var as i32 as i64), Arg::F(self.edge_weight_[i_var]), Arg::F(updated_primal_edge_weight[i_var]), Arg::F(error)],
                    );
                }
                primal_steepest_edge_weight_error += error;
            }
            self.edge_weight_ = updated_primal_edge_weight;
        }
        // The relative error
        let relative_primal_steepest_edge_weight_error = primal_steepest_edge_weight_error / primal_steepest_edge_weight_norm;
        let large_relative_primal_steepest_edge_weight_error = 1e-3;
        if relative_primal_steepest_edge_weight_error > 10.0 * self.debug_max_relative_primal_steepest_edge_weight_error {
            printf(
                "HEkk::debugPrimalSteepestEdgeWeights Iteration %5d: Checked %2d weights: error = %10.4g; norm = %10.4g; relative error = %10.4g\n",
                &[
                    Arg::I(self.ekk.iteration_count_ as i32 as i64),
                    Arg::I(num_check_weight as i32 as i64),
                    Arg::F(primal_steepest_edge_weight_error),
                    Arg::F(primal_steepest_edge_weight_norm),
                    Arg::F(relative_primal_steepest_edge_weight_error),
                ],
            );
            self.debug_max_relative_primal_steepest_edge_weight_error = relative_primal_steepest_edge_weight_error;
            if relative_primal_steepest_edge_weight_error > large_relative_primal_steepest_edge_weight_error {
                return HighsDebugStatus::LargeError;
            }
        }
        HighsDebugStatus::Ok
    }

    /// `isBadBasisChange()`.
    pub fn is_bad_basis_change(&mut self) -> bool {
        self.ekk.is_bad_basis_change(SimplexAlgorithm::Primal, self.variable_in, self.row_out, self.rebuild_reason)
    }
}
