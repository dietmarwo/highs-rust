//! Port of `highs/simplex/HEkk.h` and `HEkk.cpp`: the simplex solver's
//! data and the operations that the dual and primal solvers share.
//!
//! # Differences in form (see docs/logs/phase7.md, stage 7b)
//!
//! - `callback_`, `options_` and `timer_` are shared handles
//!   (`Option<Rc<RefCell<…>>>`), the original's pointers.
//! - The NLA (Phase 6) takes the LP, the basic variables and the factor's
//!   matrix per call. `factor_matrix_scaled` records which matrix the
//!   factor was set up with: `lp_.a_matrix_`, or `scaled_a_matrix_` (what
//!   `getScaledAMatrixPointer` returns for a scaled LP not yet scaled).
//! - `iteration_trace` is a port-only hook for the gates; see `bailout`.
//!
//! The file is ported in parts; docs/logs/phase7.md lists what is still to come.

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution_debug::debug_highs_basis_consistent;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::{HighsBasis, HighsSimplexStats, HighsSolution, HotStart};
use crate::simplex::hekk_dual_rhs::HEkkDualRHS;
use crate::simplex::hekk_dual_row::HEkkDualRow;
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::hsimplex_nla::HSimplexNla;
use crate::simplex::node_basis::{NodeBoundChanges, NodeReoptStats};
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::*;
use crate::util::hfactor::FactorMatrix;
use crate::util::highs_hash::{HighsHashHelpers, HighsHashTable};
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_utils::highs_is_infinity;
use crate::util::hvector::HVector;
use std::cell::{Ref, RefCell};
use std::rc::Rc;

#[inline]
pub(crate) fn u(i: HighsInt) -> usize {
    i as usize
}

/// `HEkk`.
#[derive(Clone)]
pub struct HEkk {
    pub callback_: Option<Rc<RefCell<HighsCallback>>>,
    pub options_: Option<Rc<RefCell<HighsOptions>>>,
    pub timer_: Option<Rc<RefCell<HighsTimer>>>,
    pub analysis_: HighsSimplexAnalysis,
    pub lp_: HighsLp,
    pub lp_name_: Vec<u8>,
    pub status_: HighsSimplexStatus,
    pub info_: HighsSimplexInfo,
    pub model_status_: HighsModelStatus,
    pub basis_: SimplexBasis,
    pub visited_basis_: HighsHashTable<u64>,
    pub random_: HighsRandom,
    pub dual_edge_weight_: Vec<f64>,
    pub scattered_dual_edge_weight_: Vec<f64>,
    pub simplex_in_scaled_space_: bool,
    pub ar_matrix_: HighsSparseMatrix,
    pub scaled_a_matrix_: HighsSparseMatrix,
    pub simplex_nla_: HSimplexNla,
    pub(crate) node_reoptimization: bool,
    pub(super) exact_node_values: bool,
    pub(super) node_delta_count: u8,
    pub(super) prepared_node_phase2: bool,
    pub(crate) keep_parent_basis: bool,
    pub(super) node_factor_error: Option<f64>,
    pub(crate) node_reopt_stats: NodeReoptStats,
    pub(super) dual_workspace: [HVector; 7],
    pub(super) dual_pricing_workspace: (HEkkDualRow, HEkkDualRHS),
    rhs_workspace: HVector,
    price_workspace: HVector,
    factor_check_workspace: (HVector, Vec<f64>),
    pub(super) node_residual_workspace: Vec<(f64, f64)>,
    pub(super) node_scaled_coefficients: Vec<f64>,
    factor_check_sample: Option<(HighsInt, [f64; 50], [HighsInt; 50])>,
    pub(super) node_bases: std::collections::VecDeque<super::node_basis::NodeBasis>,
    pub hot_start_: HotStart,
    pub cost_scale_: f64,
    pub cost_perturbation_base_: f64,
    pub cost_perturbation_max_abs_cost_: f64,
    pub iteration_count_: HighsInt,
    pub dual_simplex_cleanup_level_: HighsInt,
    pub dual_simplex_phase1_cleanup_level_: HighsInt,
    pub previous_iteration_cycling_detected: HighsInt,
    pub solve_bailout_: bool,
    pub called_return_from_solve_: bool,
    pub exit_algorithm_: SimplexAlgorithm,
    pub return_primal_solution_status_: HighsInt,
    pub return_dual_solution_status_: HighsInt,
    pub proof_index_: Vec<HighsInt>,
    pub proof_value_: Vec<f64>,
    pub dual_ray_record_: HighsRayRecord,
    pub primal_ray_record_: HighsRayRecord,
    pub original_num_col_: HighsInt,
    pub original_num_row_: HighsInt,
    pub original_num_nz_: HighsInt,
    pub original_offset_: f64,
    pub original_col_cost_: Vec<f64>,
    pub original_col_lower_: Vec<f64>,
    pub original_col_upper_: Vec<f64>,
    pub original_row_lower_: Vec<f64>,
    pub original_row_upper_: Vec<f64>,
    pub upper_bound_col_: Vec<HighsInt>,
    pub upper_bound_row_: Vec<HighsInt>,
    pub edge_weight_error_: f64,
    pub build_synthetic_tick_: f64,
    pub total_synthetic_tick_: f64,
    pub debug_solve_call_num_: HighsInt,
    pub debug_basis_id_: HighsInt,
    pub time_report_: bool,
    pub debug_initial_build_synthetic_tick_: HighsInt,
    pub debug_solve_report_: bool,
    pub debug_iteration_report_: bool,
    pub debug_basis_report_: bool,
    pub debug_dual_feasible: bool,
    pub debug_max_relative_dual_steepest_edge_weight_error: f64,
    pub bad_basis_change_: Vec<HighsSimplexBadBasisChangeRecord>,
    pub primal_phase1_dual_: Vec<f64>,
    pub simplex_stats_: HighsSimplexStats,
    /// Port only: whether the factor reads `scaled_a_matrix_` (else
    /// `lp_.a_matrix_`).
    pub factor_matrix_scaled: bool,
    /// Port only: called in `bailout` just before the simplex-interrupt
    /// callback, under the same conditions, so that gates can trace the
    /// solver (the original's callback reads `HEkk` through its user data).
    pub iteration_trace: Option<Rc<dyn Fn(&HEkk)>>,
    /// Port only (H47): the solvers' `solve` calls in progress. The
    /// original builds a solver that one of them calls (the dual's primal
    /// cleanup, the primal's dual cleanup) in that solver's frame, which
    /// earlier calls have written; the solvers built in `HEkk::solve`'s own
    /// frame start where the gate's shim has zeroed the stack.
    pub solver_depth_: u32,
    /// Port only (H47): the analysis fields (`h47` bits) that a nested
    /// solver copied from members it had not set yet. They hold indeterminate
    /// values in the original; `HEkk::solve` notes them when it returns.
    pub analysis_indeterminate_: u32,
    /// Port only: the NLA's LP pointer is the incumbent LP of a solver
    /// object (`setNlaPointersForLpAndScale(incumbent_lp)` in `HApp.h`), not
    /// `lp_`. The port's NLA calls read `lp_`; callers that use the NLA in
    /// this state pass the incumbent instead (see `simplex::happ`). Any
    /// set-up, `setPointers` or clear of the NLA resets it.
    pub nla_lp_incumbent_: bool,
    /// Port only (H47): `solve` is called from a frame whose stack earlier
    /// calls have written (`solveLpSimplex`), so the solvers it builds find
    /// indeterminate values in their members without initialisers, as nested
    /// solvers do.
    pub solve_frame_indeterminate_: bool,
    /// Port only (stage 8e): `clearRayRecords` has run. The ray records'
    /// `index` and `sign` have no initialisers in the original, and the
    /// constructor does not clear them: `Highs::getDualRaySparse` reads
    /// them first on an object that never had a model.
    pub ray_records_set_: bool,
}

/// Port only (H47): the solver members without initialisers that the
/// iteration analysis copies, as bits of `HEkk::analysis_indeterminate_`.
pub mod h47 {
    pub const ROW_OUT: u32 = 1 << 0;
    pub const VARIABLE_OUT: u32 = 1 << 1;
    pub const VARIABLE_IN: u32 = 1 << 2;
    pub const DELTA_PRIMAL: u32 = 1 << 3;
    pub const THETA_PRIMAL: u32 = 1 << 4;
    pub const THETA_DUAL: u32 = 1 << 5;
    pub const ALPHA_COL: u32 = 1 << 6;
    pub const ALPHA_ROW: u32 = 1 << 7;
    pub const NUMERICAL_TROUBLE: u32 = 1 << 8;
    pub const NUM_DEVEX_ITERATIONS: u32 = 1 << 9;
    /// What the primal solver copies (its primal delta is the constant 0).
    pub const PRIMAL: u32 = ROW_OUT
        | VARIABLE_OUT
        | VARIABLE_IN
        | THETA_PRIMAL
        | THETA_DUAL
        | ALPHA_COL
        | ALPHA_ROW
        | NUMERICAL_TROUBLE
        | NUM_DEVEX_ITERATIONS;
    /// What the dual solver copies.
    pub const DUAL: u32 = PRIMAL | DELTA_PRIMAL;
}

impl Default for HEkk {
    /// The original's constructor; members it leaves out start at zero.
    fn default() -> Self {
        HEkk {
            callback_: None,
            options_: None,
            timer_: None,
            analysis_: HighsSimplexAnalysis::default(),
            lp_: HighsLp::new(),
            lp_name_: Vec::new(),
            status_: HighsSimplexStatus::default(),
            info_: HighsSimplexInfo::default(),
            model_status_: HighsModelStatus::Notset,
            basis_: SimplexBasis::default(),
            visited_basis_: HighsHashTable::new(),
            random_: HighsRandom::default(),
            dual_edge_weight_: Vec::new(),
            scattered_dual_edge_weight_: Vec::new(),
            simplex_in_scaled_space_: false,
            ar_matrix_: HighsSparseMatrix::new(),
            scaled_a_matrix_: HighsSparseMatrix::new(),
            simplex_nla_: HSimplexNla::new(),
            node_reoptimization: false,
            exact_node_values: false,
            node_delta_count: 0,
            prepared_node_phase2: false,
            keep_parent_basis: false,
            node_factor_error: None,
            node_reopt_stats: NodeReoptStats::default(),
            dual_workspace: Default::default(),
            dual_pricing_workspace: Default::default(),
            rhs_workspace: HVector::default(),
            price_workspace: HVector::default(),
            factor_check_workspace: Default::default(),
            node_residual_workspace: Vec::new(),
            node_scaled_coefficients: Vec::new(),
            factor_check_sample: None,
            node_bases: std::collections::VecDeque::new(),
            hot_start_: HotStart::default(),
            cost_scale_: 1.0,
            cost_perturbation_base_: 0.0,
            cost_perturbation_max_abs_cost_: 0.0,
            iteration_count_: 0,
            dual_simplex_cleanup_level_: 0,
            dual_simplex_phase1_cleanup_level_: 0,
            previous_iteration_cycling_detected: -K_HIGHS_I_INF,
            solve_bailout_: false,
            called_return_from_solve_: false,
            exit_algorithm_: SimplexAlgorithm::None,
            return_primal_solution_status_: 0,
            return_dual_solution_status_: 0,
            proof_index_: Vec::new(),
            proof_value_: Vec::new(),
            dual_ray_record_: HighsRayRecord::default(),
            primal_ray_record_: HighsRayRecord::default(),
            original_num_col_: 0,
            original_num_row_: 0,
            original_num_nz_: 0,
            original_offset_: 0.0,
            original_col_cost_: Vec::new(),
            original_col_lower_: Vec::new(),
            original_col_upper_: Vec::new(),
            original_row_lower_: Vec::new(),
            original_row_upper_: Vec::new(),
            upper_bound_col_: Vec::new(),
            upper_bound_row_: Vec::new(),
            edge_weight_error_: 0.0,
            build_synthetic_tick_: 0.0,
            total_synthetic_tick_: 0.0,
            debug_solve_call_num_: 0,
            debug_basis_id_: 0,
            time_report_: false,
            debug_initial_build_synthetic_tick_: 0,
            debug_solve_report_: false,
            debug_iteration_report_: false,
            debug_basis_report_: false,
            debug_dual_feasible: false,
            debug_max_relative_dual_steepest_edge_weight_error: 0.0,
            bad_basis_change_: Vec::new(),
            primal_phase1_dual_: Vec::new(),
            simplex_stats_: HighsSimplexStats::default(),
            factor_matrix_scaled: false,
            iteration_trace: None,
            solver_depth_: 0,
            analysis_indeterminate_: 0,
            nla_lp_incumbent_: false,
            solve_frame_indeterminate_: false,
            ray_records_set_: false,
        }
    }
}

impl HighsSimplexStats {
    /// `initialise(iteration_count)` (in HEkk.cpp).
    pub fn initialise(&mut self, iteration_count_: HighsInt) {
        self.valid = false;
        self.iteration_count = -iteration_count_;
        self.num_invert = 0;
        self.last_invert_num_el = 0;
        self.last_factored_basis_num_el = 0;
        self.col_aq_density = 0.0;
        self.row_ep_density = 0.0;
        self.row_ap_density = 0.0;
        self.row_dse_density = 0.0;
    }
}

impl HEkk {
    pub fn new() -> Self {
        Self::default()
    }

    /// `*options_`.
    pub fn opt(&self) -> Ref<'_, HighsOptions> {
        self.options_.as_ref().expect("options_").borrow()
    }

    /// The factor's matrix (see `factor_matrix_scaled`).
    pub fn factor_a(&self) -> FactorMatrix<'_> {
        if self.factor_matrix_scaled {
            FactorMatrix::of(&self.scaled_a_matrix_)
        } else {
            FactorMatrix::of(&self.lp_.a_matrix_)
        }
    }

    /// The factor clock that the NLA takes from the analysis.
    pub fn factor_clock(&self) -> Option<&HighsTimerClock> {
        self.analysis_.get_thread_factor_timer_clock_pointer()
    }

    // ------------------------------------------------------------------
    // Clearing and status

    /// `clear()`.
    pub fn clear(&mut self) {
        self.clear_ekk_lp();
        self.clear_ekk_dualize();
        self.clear_ekk_data();
        self.clear_ekk_dual_edge_weight_data();
        self.clear_ekk_pointers();
        self.basis_.clear();
        self.simplex_nla_.clear();
        self.clear_node_bases();
        self.dual_workspace = Default::default();
        self.dual_pricing_workspace = Default::default();
        self.rhs_workspace = HVector::default();
        self.price_workspace = HVector::default();
        self.factor_check_workspace = Default::default();
        self.nla_lp_incumbent_ = false;
        self.clear_ekk_all_status();
        self.clear_ray_records();
    }

    /// `clearEkkAllStatus()`.
    pub fn clear_ekk_all_status(&mut self) {
        self.status_.initialised_for_new_lp = false;
        self.status_.initialised_for_solve = false;
        self.clear_nla_status();
        self.clear_ekk_data_status();
    }

    /// `clearEkkDataStatus()`.
    pub fn clear_ekk_data_status(&mut self) {
        let s = &mut self.status_;
        s.has_ar_matrix = false;
        s.has_dual_steepest_edge_weights = false;
        s.has_fresh_rebuild = false;
        s.has_dual_objective_value = false;
        s.has_primal_objective_value = false;
    }

    /// `clearNlaStatus()`.
    pub fn clear_nla_status(&mut self) {
        self.exact_node_values = false;
        self.status_.has_basis = false;
        self.status_.has_nla = false;
        self.clear_nla_invert_status();
    }

    /// `clearNlaInvertStatus()`.
    pub fn clear_nla_invert_status(&mut self) {
        self.node_factor_error = None;
        self.status_.has_invert = false;
        self.status_.has_fresh_invert = false;
    }

    /// `clearRayRecords()`.
    pub fn clear_ray_records(&mut self) {
        self.dual_ray_record_.clear();
        self.primal_ray_record_.clear();
        self.ray_records_set_ = true;
    }

    /// `clearEkkPointers()`.
    pub fn clear_ekk_pointers(&mut self) {
        self.callback_ = None;
        self.options_ = None;
        self.timer_ = None;
    }

    /// `clearEkkLp()`.
    pub fn clear_ekk_lp(&mut self) {
        self.lp_.clear();
        self.lp_name_.clear();
    }

    /// `clearEkkDualize()`.
    pub fn clear_ekk_dualize(&mut self) {
        self.original_col_cost_.clear();
        self.original_col_lower_.clear();
        self.original_col_upper_.clear();
        self.original_row_lower_.clear();
        self.original_row_upper_.clear();
        self.upper_bound_col_.clear();
        self.upper_bound_row_.clear();
    }

    /// `clearEkkDualEdgeWeightData()`.
    pub fn clear_ekk_dual_edge_weight_data(&mut self) {
        self.dual_edge_weight_.clear();
        self.scattered_dual_edge_weight_.clear();
    }

    /// `clearEkkData()`.
    pub fn clear_ekk_data(&mut self) {
        self.clear_ekk_data_info();
        self.model_status_ = HighsModelStatus::Notset;
        self.simplex_in_scaled_space_ = false;
        self.ar_matrix_.clear();
        self.scaled_a_matrix_.clear();
        self.cost_scale_ = 1.0;
        self.iteration_count_ = 0;
        self.dual_simplex_cleanup_level_ = 0;
        self.dual_simplex_phase1_cleanup_level_ = 0;
        self.previous_iteration_cycling_detected = -K_HIGHS_I_INF;
        self.solve_bailout_ = false;
        self.called_return_from_solve_ = false;
        self.exit_algorithm_ = SimplexAlgorithm::None;
        self.return_primal_solution_status_ = 0;
        self.return_dual_solution_status_ = 0;
        self.proof_index_.clear();
        self.proof_value_.clear();
        self.clear_ray_records();
        self.build_synthetic_tick_ = 0.0;
        self.total_synthetic_tick_ = 0.0;
        self.debug_solve_call_num_ = 0;
        self.debug_basis_id_ = 0;
        self.time_report_ = false;
        self.debug_initial_build_synthetic_tick_ = 0;
        self.debug_solve_report_ = false;
        self.debug_iteration_report_ = false;
        self.debug_basis_report_ = false;
        self.debug_dual_feasible = false;
        self.debug_max_relative_dual_steepest_edge_weight_error = 0.0;
        self.clear_bad_basis_change(BadBasisChangeReason::All);
        self.primal_phase1_dual_.clear();
    }

    /// `clearEkkDataInfo()`.
    pub fn clear_ekk_data_info(&mut self) {
        let info = &mut self.info_;
        info.work_cost_.clear();
        info.work_dual_.clear();
        info.work_shift_.clear();
        info.work_lower_.clear();
        info.work_upper_.clear();
        info.work_range_.clear();
        info.work_value_.clear();
        info.work_lower_shift_.clear();
        info.work_upper_shift_.clear();
        info.base_lower_.clear();
        info.base_upper_.clear();
        info.base_value_.clear();
        info.num_tot_random_value_.clear();
        info.num_tot_permutation_.clear();
        info.num_col_permutation_.clear();
        info.devex_index_.clear();
        info.pivot_.clear();
        info.index_chosen_.clear();
        info.phase1_backtracking_test_done = 0;
        info.phase2_backtracking_test_done = 0;
        info.backtracking_ = false;
        info.valid_backtracking_basis_ = false;
        info.backtracking_basis_.clear();
        info.backtracking_basis_costs_shifted_ = 0;
        info.backtracking_basis_costs_perturbed_ = 0;
        info.backtracking_basis_bounds_shifted_ = 0;
        info.backtracking_basis_bounds_perturbed_ = 0;
        info.backtracking_basis_work_shift_.clear();
        info.backtracking_basis_work_lower_shift_.clear();
        info.backtracking_basis_work_upper_shift_.clear();
        info.backtracking_basis_edge_weight_.clear();
        info.simplex_strategy = 0;
        info.dual_edge_weight_strategy = 0;
        info.primal_edge_weight_strategy = 0;
        info.price_strategy = 0;
        info.dual_simplex_cost_perturbation_multiplier = 1.0;
        info.primal_simplex_phase1_cost_perturbation_multiplier = 1.0;
        info.primal_simplex_bound_perturbation_multiplier = 1.0;
        info.allow_dual_steepest_edge_to_devex_switch = false;
        info.dual_steepest_edge_weight_log_error_threshold = 0.0;
        info.run_quiet = false;
        info.store_squared_primal_infeasibility = false;
        info.report_simplex_inner_clock = false;
        info.report_simplex_outer_clock = false;
        info.report_simplex_phases_clock = false;
        info.report_hfactor_clock = false;
        info.analyse_lp = false;
        info.analyse_iterations = false;
        info.analyse_invert_form = false;
        info.allow_cost_shifting = true;
        info.allow_cost_perturbation = true;
        info.allow_bound_perturbation = true;
        info.costs_shifted = false;
        info.costs_perturbed = false;
        info.bounds_shifted = false;
        info.bounds_perturbed = false;
        info.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        info.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        info.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        info.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        info.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        info.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        info.dual_phase1_iteration_count = 0;
        info.dual_phase2_iteration_count = 0;
        info.primal_phase1_iteration_count = 0;
        info.primal_phase2_iteration_count = 0;
        info.primal_bound_swap = 0;
        info.min_concurrency = 1;
        info.num_concurrency = 1;
        info.max_concurrency = K_SIMPLEX_CONCURRENCY_LIMIT;
        info.multi_iteration = 0;
        info.update_count = 0;
        info.dual_objective_value = 0.0;
        info.primal_objective_value = 0.0;
        info.updated_dual_objective_value = 0.0;
        info.updated_primal_objective_value = 0.0;
        info.num_basic_logicals = 0;
        info.last_callback_iteration_count = -1;
    }

    /// `clearEkkControlInfo()`.
    pub fn clear_ekk_control_info(&mut self) {
        let info = &mut self.info_;
        info.control_iteration_count0 = 0;
        info.col_aq_density = 0.0;
        info.row_ep_density = 0.0;
        info.row_ap_density = 0.0;
        info.row_dse_density = 0.0;
        info.col_steepest_edge_density = 0.0;
        info.col_basic_feasibility_change_density = 0.0;
        info.row_basic_feasibility_change_density = 0.0;
        info.col_bfrt_density = 0.0;
        info.primal_col_density = 0.0;
        info.dual_col_density = 0.0;
        info.costly_dse_frequency = 0.0;
        info.num_costly_dse_iteration = 0;
        info.costly_dse_measure = 0.0;
        info.average_log_low_dse_weight_error = 0.0;
        info.average_log_high_dse_weight_error = 0.0;
    }

    /// `clearEkkNlaInfo()`.
    pub fn clear_ekk_nla_info(&mut self) {
        self.info_.factor_pivot_threshold = 0.0;
        self.info_.update_limit = 0;
    }

    /// `invalidate()`.
    pub fn invalidate(&mut self) {
        self.status_.initialised_for_new_lp = false;
        self.status_.initialised_for_solve = false;
        self.invalidate_basis_matrix();
        self.simplex_stats_.initialise(0);
    }

    /// `invalidateBasisMatrix()`.
    pub fn invalidate_basis_matrix(&mut self) {
        self.clear_node_bases();
        self.status_.has_nla = false;
        self.invalidate_basis();
    }

    /// `invalidateBasis()`.
    pub fn invalidate_basis(&mut self) {
        self.status_.has_basis = false;
        self.invalidate_basis_artifacts();
    }

    /// `invalidateBasisArtifacts()`.
    pub fn invalidate_basis_artifacts(&mut self) {
        self.node_factor_error = None;
        self.exact_node_values = false;
        let s = &mut self.status_;
        s.has_ar_matrix = false;
        s.has_dual_steepest_edge_weights = false;
        s.has_invert = false;
        s.has_fresh_invert = false;
        s.has_fresh_rebuild = false;
        s.has_dual_objective_value = false;
        s.has_primal_objective_value = false;
        self.clear_ray_records();
    }

    /// `updateStatus(action)`. `kDelRowsBasisOk` asserts in the original and
    /// does nothing in its release build.
    pub fn update_status(&mut self, action: LpAction) {
        match action {
            LpAction::Scale => self.invalidate_basis_matrix(),
            LpAction::NewCosts | LpAction::NewBounds => {
                self.status_.has_fresh_rebuild = false;
                self.status_.has_dual_objective_value = false;
                self.status_.has_primal_objective_value = false;
            }
            LpAction::NewBasis => self.invalidate_basis(),
            LpAction::NewCols => self.clear(),
            LpAction::NewRows => {
                self.clear_node_bases();
                if K_EXTEND_INVERT_WHEN_ADDING_ROWS {
                    self.clear_ekk_data();
                } else {
                    self.clear();
                }
            }
            LpAction::DelCols | LpAction::DelNonbasicCols | LpAction::DelRows => self.clear(),
            LpAction::DelRowsBasisOk => self.clear_node_bases(),
            LpAction::ScaledCol | LpAction::ScaledRow => self.invalidate_basis_matrix(),
            LpAction::Backtracking => {
                self.exact_node_values = false;
                self.status_.has_ar_matrix = false;
                self.status_.has_fresh_rebuild = false;
                self.status_.has_dual_objective_value = false;
                self.status_.has_primal_objective_value = false;
            }
        }
    }

    /// `setNlaPointersForLpAndScale(lp)` for the solver's own LP.
    pub fn set_nla_pointers_for_lp_and_scale(&mut self) {
        let lp = &self.lp_;
        self.simplex_nla_.set_lp_and_scale_pointers(lp);
        self.nla_lp_incumbent_ = false;
    }

    /// `setNlaPointersForLpAndScale(lp)` for an LP outside the solver (the
    /// incumbent LP of a solver object): see `nla_lp_incumbent_`.
    pub fn set_nla_pointers_for_lp_and_scale_with(&mut self, lp: &HighsLp) {
        self.simplex_nla_.set_lp_and_scale_pointers(lp);
        self.nla_lp_incumbent_ = true;
    }

    /// `setNlaRefactorInfo()`.
    pub fn set_nla_refactor_info(&mut self) {
        self.simplex_nla_.factor_.refactor_info_ = self.hot_start_.refactor_info.clone();
        self.simplex_nla_.factor_.refactor_info_.use_ = true;
    }

    /// `btran(rhs, expected_density)`.
    pub fn btran(&self, rhs: &mut HVector, expected_density: f64) {
        self.simplex_nla_.btran(&self.lp_, &self.basis_.basic_index_, rhs, expected_density, self.factor_clock());
    }

    /// `ftran(rhs, expected_density)`.
    pub fn ftran(&self, rhs: &mut HVector, expected_density: f64) {
        self.simplex_nla_.ftran(&self.lp_, &self.basis_.basic_index_, rhs, expected_density, self.factor_clock());
    }

    /// `moveLp(solver_object)` with the solver object's parts: the LP is
    /// moved in (the incumbent is left marked as moved).
    pub fn move_lp(
        &mut self,
        incumbent_lp: &mut HighsLp,
        callback: Rc<RefCell<HighsCallback>>,
        options: Rc<RefCell<HighsOptions>>,
        timer: Rc<RefCell<HighsTimer>>,
    ) {
        // std::move: the incumbent keeps its scalars, its containers are
        // left empty (libstdc++).
        self.lp_ = incumbent_lp.move_out();
        incumbent_lp.is_moved_ = true;
        if !self.node_reoptimization || self.simplex_in_scaled_space_ != self.lp_.is_scaled_ {
            self.node_factor_error = None;
            self.status_.has_ar_matrix = false;
            self.exact_node_values = false;
        }
        self.simplex_in_scaled_space_ = self.lp_.is_scaled_;
        self.set_pointers(Some(callback), Some(options), Some(timer));
        self.initialise_ekk();
    }

    /// `setPointers(callback, options, timer)`.
    pub fn set_pointers(
        &mut self,
        callback: Option<Rc<RefCell<HighsCallback>>>,
        options: Option<Rc<RefCell<HighsOptions>>>,
        timer: Option<Rc<RefCell<HighsTimer>>>,
    ) {
        self.callback_ = callback;
        self.options_ = options;
        self.timer_ = timer;
        self.analysis_.timer_ = self.timer_.clone();
    }

    /// `getScaledAMatrixPointer()`: whether the scaled copy is the one
    /// (after refreshing it); false means `lp_.a_matrix_`.
    pub fn get_scaled_a_matrix_pointer(&mut self) -> bool {
        if self.lp_.scale_.has_scaling && !self.lp_.is_scaled_ {
            self.scaled_a_matrix_ = self.lp_.a_matrix_.clone();
            self.scaled_a_matrix_.apply_scale(&self.lp_.scale_);
            true
        } else {
            false
        }
    }

    // ------------------------------------------------------------------
    // Basis, model changes and results

    /// `setBasis()`: the logical basis.
    pub fn set_basis(&mut self) -> HighsStatus {
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        self.basis_.setup(num_col, num_row);
        self.basis_.debug_origin_name = b"HEkk::setBasis - logical".to_vec();
        for i_col in 0..num_col {
            self.basis_.nonbasic_flag_[u(i_col)] = K_NONBASIC_FLAG_TRUE;
            let lower = self.lp_.col_lower_[u(i_col)];
            let upper = self.lp_.col_upper_[u(i_col)];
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
            self.basis_.nonbasic_move_[u(i_col)] = mv;
        }
        for i_row in 0..num_row {
            let i_var = num_col + i_row;
            self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_FALSE;
            HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var);
            self.basis_.basic_index_[u(i_row)] = i_var;
        }
        self.info_.num_basic_logicals = num_row;
        self.status_.has_basis = true;
        HighsStatus::Ok
    }

    /// `setBasis(highs_basis)`.
    pub fn set_basis_from(&mut self, highs_basis: &HighsBasis) -> HighsStatus {
        {
            let options = self.opt();
            if debug_highs_basis_consistent(&options, &self.lp_, highs_basis) == HighsDebugStatus::LogicalError {
                highs_log_dev(&options.log_options, HighsLogType::Error, "Supposed to be a Highs basis, but not valid\n", &[]);
                return HighsStatus::Error;
            }
        }
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        self.basis_.setup(num_col, num_row);
        self.basis_.debug_id = highs_basis.debug_id;
        self.basis_.debug_update_count = highs_basis.debug_update_count;
        self.basis_.debug_origin_name = highs_basis.debug_origin_name.clone();
        let mut num_basic_variables: HighsInt = 0;
        for i_col in 0..num_col {
            let i_var = i_col;
            let lower = self.lp_.col_lower_[u(i_col)];
            let upper = self.lp_.col_upper_[u(i_col)];
            let st = highs_basis.col_status[u(i_col)];
            if st == HighsBasisStatus::Basic {
                self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_FALSE;
                self.basis_.nonbasic_move_[u(i_var)] = 0;
                self.basis_.basic_index_[u(num_basic_variables)] = i_var;
                num_basic_variables += 1;
                HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var);
            } else {
                self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_TRUE;
                self.basis_.nonbasic_move_[u(i_var)] = if lower == upper {
                    K_NONBASIC_MOVE_ZE
                } else if st == HighsBasisStatus::Lower {
                    K_NONBASIC_MOVE_UP
                } else if st == HighsBasisStatus::Upper {
                    K_NONBASIC_MOVE_DN
                } else {
                    K_NONBASIC_MOVE_ZE
                };
            }
        }
        for i_row in 0..num_row {
            let i_var = num_col + i_row;
            let lower = self.lp_.row_lower_[u(i_row)];
            let upper = self.lp_.row_upper_[u(i_row)];
            let st = highs_basis.row_status[u(i_row)];
            if st == HighsBasisStatus::Basic {
                self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_FALSE;
                self.basis_.nonbasic_move_[u(i_var)] = 0;
                self.basis_.basic_index_[u(num_basic_variables)] = i_var;
                num_basic_variables += 1;
                HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var);
            } else {
                self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_TRUE;
                self.basis_.nonbasic_move_[u(i_var)] = if lower == upper {
                    K_NONBASIC_MOVE_ZE
                } else if st == HighsBasisStatus::Lower {
                    K_NONBASIC_MOVE_DN
                } else if st == HighsBasisStatus::Upper {
                    K_NONBASIC_MOVE_UP
                } else {
                    K_NONBASIC_MOVE_ZE
                };
            }
        }
        self.status_.has_basis = true;
        HighsStatus::Ok
    }

    /// `addCols(lp, scaled_a_matrix)`.
    pub fn add_cols(&mut self, lp: &HighsLp, _scaled_a_matrix: &HighsSparseMatrix) {
        if self.status_.has_nla {
            self.simplex_nla_.add_cols(lp);
        }
        self.update_status(LpAction::NewCols);
    }

    /// `addRows(lp, scaled_ar_matrix)`. `kExtendInvertWhenAddingRows` is
    /// false, so only the row count changes before the status update.
    pub fn add_rows(&mut self, lp: &HighsLp, _scaled_ar_matrix: &HighsSparseMatrix) {
        self.lp_.num_row_ = lp.num_row_;
        self.update_status(LpAction::NewRows);
    }

    /// `deleteCols(index_collection)`.
    pub fn delete_cols(&mut self) {
        self.update_status(LpAction::DelCols);
    }

    /// `deleteRows(index_collection)`.
    pub fn delete_rows(&mut self) {
        self.update_status(LpAction::DelRows);
    }

    /// `unscaleSimplex(incumbent_lp)`.
    pub fn unscale_simplex(&mut self, incumbent_lp: &HighsLp) {
        if !self.simplex_in_scaled_space_ {
            return;
        }
        let num_col = incumbent_lp.num_col_;
        let num_row = incumbent_lp.num_row_;
        let col_scale = &incumbent_lp.scale_.col;
        let row_scale = &incumbent_lp.scale_.row;
        let info = &mut self.info_;
        for i_col in 0..num_col {
            let v = u(i_col);
            let factor = col_scale[u(i_col)];
            info.work_cost_[v] /= factor;
            info.work_dual_[v] /= factor;
            info.work_shift_[v] /= factor;
            info.work_lower_[v] *= factor;
            info.work_upper_[v] *= factor;
            info.work_range_[v] *= factor;
            info.work_value_[v] *= factor;
            info.work_lower_shift_[v] *= factor;
            info.work_upper_shift_[v] *= factor;
        }
        for i_row in 0..num_row {
            let v = u(num_col + i_row);
            let factor = row_scale[u(i_row)];
            info.work_cost_[v] *= factor;
            info.work_dual_[v] *= factor;
            info.work_shift_[v] *= factor;
            info.work_lower_[v] /= factor;
            info.work_upper_[v] /= factor;
            info.work_range_[v] /= factor;
            info.work_value_[v] /= factor;
            info.work_lower_shift_[v] /= factor;
            info.work_upper_shift_[v] /= factor;
        }
        for i_row in 0..num_row {
            let i_var = self.basis_.basic_index_[u(i_row)];
            let factor = if i_var < num_col { col_scale[u(i_var)] } else { 1.0 / row_scale[u(i_var - num_col)] };
            info.base_lower_[u(i_row)] *= factor;
            info.base_upper_[u(i_row)] *= factor;
            info.base_value_[u(i_row)] *= factor;
        }
        self.simplex_in_scaled_space_ = false;
    }

    /// `getSolution()`.
    pub fn get_solution(&mut self) -> HighsSolution {
        let mut solution = HighsSolution::default();
        self.get_solution_into(&mut solution);
        solution
    }

    pub(super) fn get_solution_into(&mut self, solution: &mut HighsSolution) {
        let num_row = self.lp_.num_row_;
        let num_col = self.lp_.num_col_;
        for i_row in 0..num_row {
            let v = self.basis_.basic_index_[u(i_row)];
            self.info_.work_value_[u(v)] = self.info_.base_value_[u(i_row)];
        }
        for i_row in 0..num_row {
            let v = self.basis_.basic_index_[u(i_row)];
            self.info_.work_dual_[u(v)] = 0.0;
        }
        solution.col_value.resize(u(num_col), 0.0);
        solution.col_dual.resize(u(num_col), 0.0);
        solution.row_value.resize(u(num_row), 0.0);
        solution.row_dual.resize(u(num_row), 0.0);
        let sense = self.lp_.sense_ as HighsInt as f64;
        for i_col in 0..num_col {
            solution.col_value[u(i_col)] = self.info_.work_value_[u(i_col)];
            solution.col_dual[u(i_col)] = sense * self.info_.work_dual_[u(i_col)];
        }
        for i_row in 0..num_row {
            solution.row_value[u(i_row)] = -self.info_.work_value_[u(num_col + i_row)];
            solution.row_dual[u(i_row)] = -(self.lp_.sense_ as HighsInt) as f64 * self.info_.work_dual_[u(num_col + i_row)];
        }
        solution.value_valid = true;
        solution.dual_valid = true;
    }

    /// `getHighsBasis(use_lp)`.
    pub fn get_highs_basis(&self, use_lp: &HighsLp) -> HighsBasis {
        let mut basis = HighsBasis::default();
        self.get_highs_basis_into(use_lp, &mut basis);
        basis
    }

    pub(super) fn get_highs_basis_into(&self, use_lp: &HighsLp, highs_basis: &mut HighsBasis) {
        let num_col = use_lp.num_col_;
        let num_row = use_lp.num_row_;
        highs_basis.col_status.resize(u(num_col), HighsBasisStatus::Lower);
        highs_basis.row_status.resize(u(num_row), HighsBasisStatus::Lower);
        highs_basis.valid = false;
        let sense = self.lp_.sense_ as HighsInt as f64;
        let status_of = |i_var: HighsInt, lower: f64, upper: f64, is_row: bool| -> HighsBasisStatus {
            let mv = self.basis_.nonbasic_move_[u(i_var)];
            if self.basis_.nonbasic_flag_[u(i_var)] == 0 {
                HighsBasisStatus::Basic
            } else if mv == K_NONBASIC_MOVE_UP {
                if is_row { HighsBasisStatus::Upper } else { HighsBasisStatus::Lower }
            } else if mv == K_NONBASIC_MOVE_DN {
                if is_row { HighsBasisStatus::Lower } else { HighsBasisStatus::Upper }
            } else if mv == K_NONBASIC_MOVE_ZE {
                if lower == upper {
                    let dual = sense * self.info_.work_dual_[u(i_var)];
                    if dual >= 0.0 { HighsBasisStatus::Lower } else { HighsBasisStatus::Upper }
                } else {
                    HighsBasisStatus::Zero
                }
            } else {
                HighsBasisStatus::Nonbasic
            }
        };
        for i_col in 0..num_col {
            highs_basis.col_status[u(i_col)] = status_of(i_col, use_lp.col_lower_[u(i_col)], use_lp.col_upper_[u(i_col)], false);
        }
        for i_row in 0..num_row {
            highs_basis.row_status[u(i_row)] = status_of(num_col + i_row, use_lp.row_lower_[u(i_row)], use_lp.row_upper_[u(i_row)], true);
        }
        highs_basis.valid = true;
        highs_basis.alien = false;
        highs_basis.useful = true;
        highs_basis.was_alien = false;
        highs_basis.debug_id =
            crate::cxx::cast::f64_to_highs_int(crate::cxx::min(self.build_synthetic_tick_ + self.total_synthetic_tick_, K_HIGHS_I_INF as f64));
        highs_basis.debug_update_count = self.info_.update_count;
        highs_basis.debug_origin_name.clone_from(&self.basis_.debug_origin_name);
    }

    /// `initialiseSimplexLpBasisAndFactor(only_from_known_basis)`.
    pub fn initialise_simplex_lp_basis_and_factor(&mut self, only_from_known_basis: bool) -> HighsStatus {
        if !self.status_.has_basis {
            self.set_basis();
        }
        let scaled = self.get_scaled_a_matrix_pointer();
        self.factor_matrix_scaled = scaled;
        self.nla_lp_incumbent_ = false;
        if self.status_.has_nla {
            let lp = &self.lp_;
            self.simplex_nla_.set_pointers(lp, true);
        } else {
            let options = self.options_.clone().expect("options_");
            let options = options.borrow();
            let fm = if scaled { FactorMatrix::of(&self.scaled_a_matrix_) } else { FactorMatrix::of(&self.lp_.a_matrix_) };
            self.simplex_nla_.setup(&self.lp_, &options, fm, self.info_.factor_pivot_threshold);
            self.status_.has_nla = true;
        }
        self.simplex_nla_.factor_.small_node_triangular_solve =
            self.node_reoptimization && self.lp_.num_row_ <= 1000 && {
                let options = self.opt();
                options.highs_debug_level == 0 && options.highs_analysis_level == 0
            };
        if !self.status_.has_invert {
            let rank_deficiency = self.compute_factor();
            if rank_deficiency != 0 {
                {
                    let options = self.opt();
                    highs_log_dev(
                        &options.log_options,
                        HighsLogType::Info,
                        "HEkk::initialiseSimplexLpBasisAndFactor (%s) Rank_deficiency %d: Id = %d; UpdateCount = %d\n",
                        &[
                            Arg::S(&self.basis_.debug_origin_name),
                            Arg::I(rank_deficiency as i32 as i64),
                            Arg::I(self.basis_.debug_id as i32 as i64),
                            Arg::I(self.basis_.debug_update_count as i32 as i64),
                        ],
                    );
                    if only_from_known_basis {
                        highs_log_dev(&options.log_options, HighsLogType::Error, "Supposed to be a full-rank basis, but incorrect\n", &[]);
                        return HighsStatus::Error;
                    }
                }
                self.handle_rank_deficiency();
                self.update_status(LpAction::NewBasis);
                self.set_nonbasic_move();
                self.status_.has_basis = true;
                self.status_.has_invert = true;
                self.status_.has_fresh_invert = true;
            }
            self.reset_synthetic_clock();
        }
        HighsStatus::Ok
    }

    /// `handleRankDeficiency()`.
    pub fn handle_rank_deficiency(&mut self) {
        let rank_deficiency = self.simplex_nla_.factor_.rank_deficiency;
        for k in 0..rank_deficiency {
            let row_in = self.simplex_nla_.factor_.row_with_no_pivot[u(k)];
            let variable_in = self.lp_.num_col_ + row_in;
            let variable_out = self.simplex_nla_.factor_.var_with_no_pivot[u(k)];
            self.basis_.nonbasic_flag_[u(variable_in)] = K_NONBASIC_FLAG_FALSE;
            self.basis_.nonbasic_flag_[u(variable_out)] = K_NONBASIC_FLAG_TRUE;
            let row_out = row_in;
            {
                let options = self.opt();
                let is_col = variable_out < self.lp_.num_col_;
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::Info,
                    "HEkk::handleRankDeficiency: %4d: Basic row of leaving variable (%4d is %s %4d) is %4d; Entering logical = %4d is variable %d)\n",
                    &[
                        Arg::I(k as i32 as i64),
                        Arg::I(variable_out as i32 as i64),
                        Arg::S(if is_col { b" column" } else { b"logical" }),
                        Arg::I(if is_col { variable_out } else { variable_out - self.lp_.num_col_ } as i32 as i64),
                        Arg::I(row_out as i32 as i64),
                        Arg::I(row_in as i32 as i64),
                        Arg::I(variable_in as i32 as i64),
                    ],
                );
            }
            self.add_bad_basis_change(row_out, variable_in, variable_out, BadBasisChangeReason::Singular, true);
        }
        self.status_.has_ar_matrix = false;
    }

    /// `initialiseEkk()`.
    pub fn initialise_ekk(&mut self) {
        if self.status_.initialised_for_new_lp {
            return;
        }
        self.set_simplex_options();
        self.initialise_control();
        self.initialise_simplex_lp_random_vectors();
        self.simplex_nla_.clear();
        self.nla_lp_incumbent_ = false;
        self.exact_node_values = false;
        self.clear_bad_basis_change(BadBasisChangeReason::All);
        self.status_.initialised_for_new_lp = true;
    }

    /// `isUnconstrainedLp()`.
    pub fn is_unconstrained_lp(&self) -> bool {
        let is_unconstrained_lp = self.lp_.num_row_ <= 0;
        if is_unconstrained_lp {
            let options = self.opt();
            highs_log_dev(
                &options.log_options,
                HighsLogType::Error,
                &format!(
                    "HEkkDual::solve called for LP with non-positive (%{}) number of constraints\n",
                    crate::util::highs_int::HIGHSINT_FORMAT
                ),
                &[Arg::I(self.lp_.num_row_ as i64)],
            );
        }
        is_unconstrained_lp
    }

    /// Logs at user level (helper for the many `highsLogUser` calls).
    pub(crate) fn log_user(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        let options = self.opt();
        highs_log_user(&options.log_options, t, format, args);
    }

    /// Logs at dev level (helper for the many `highsLogDev` calls).
    pub(crate) fn log_dev(&self, t: HighsLogType, format: &str, args: &[Arg]) {
        let options = self.opt();
        highs_log_dev(&options.log_options, t, format, args);
    }
}

// ----------------------------------------------------------------------
// Solve initialisation, options and strategy

impl HEkk {
    /// `initialiseForSolve()`.
    pub fn initialise_for_solve(&mut self) {
        let reuse_values = self.node_reoptimization && self.status_.has_invert
            && std::mem::take(&mut self.exact_node_values);
        let _ = self.initialise_simplex_lp_basis_and_factor(false);
        self.update_simplex_options();
        self.initialise_simplex_lp_random_vectors();
        if !self.node_reoptimization {
            self.initialise_partitioned_rowwise_matrix();
        }
        self.allocate_work_and_base_arrays();
        let same_cost = reuse_values && self.info_.work_cost_.iter().zip(&self.lp_.col_cost_)
            .all(|(&old, &cost)| old == self.lp_.sense_ as HighsInt as f64 * cost);
        self.initialise_cost(SimplexAlgorithm::Primal, K_SOLVE_PHASE_UNKNOWN, false);
        self.initialise_bound(SimplexAlgorithm::Primal, K_SOLVE_PHASE_UNKNOWN, false);
        let mut changes = NodeBoundChanges::default();
        if reuse_values {
            self.initialise_nonbasic_values(Some(&mut changes));
        } else {
            self.initialise_nonbasic_value_and_move();
        }
        let reused_primal = reuse_values
            && (changes.is_empty() || self.try_update_node_primal(&changes));
        if reused_primal {
            self.node_reopt_stats.primal_reuses += 1;
            for (row, &basic) in self.basis_.basic_index_.iter().enumerate() {
                self.info_.base_lower_[row] = self.info_.work_lower_[u(basic)];
                self.info_.base_upper_[row] = self.info_.work_upper_[u(basic)];
            }
        } else {
            self.node_reopt_stats.primal_rebuilds += u64::from(self.node_reoptimization);
            self.compute_primal();
        }
        if same_cost {
            self.node_reopt_stats.dual_reuses += 1;
        } else {
            self.node_reopt_stats.dual_rebuilds += u64::from(self.node_reoptimization);
            self.compute_dual();
        }
        self.prepared_node_phase2 = reused_primal && same_cost;
        self.compute_simplex_infeasible();
        self.compute_dual_objective_value(2);
        self.compute_primal_objective_value();
        self.status_.initialised_for_solve = true;
        let primal_feasible = self.info_.num_primal_infeasibilities == 0;
        let dual_feasible = self.info_.num_dual_infeasibilities == 0;
        self.visited_basis_.clear();
        self.visited_basis_.insert_key(self.basis_.hash);
        self.model_status_ = HighsModelStatus::Notset;
        if primal_feasible && dual_feasible {
            self.model_status_ = HighsModelStatus::Optimal;
        }
    }

    /// `setSimplexOptions()`.
    pub fn set_simplex_options(&mut self) {
        let options = self.options_.clone().expect("options_");
        let o = options.borrow();
        self.info_.dual_edge_weight_strategy = o.simplex_dual_edge_weight_strategy;
        self.info_.price_strategy = o.simplex_price_strategy;
        self.info_.dual_simplex_cost_perturbation_multiplier = o.dual_simplex_cost_perturbation_multiplier;
        self.info_.primal_simplex_bound_perturbation_multiplier = o.primal_simplex_bound_perturbation_multiplier;
        self.info_.factor_pivot_threshold = o.factor_pivot_threshold;
        self.info_.update_limit = o.simplex_update_limit;
        self.random_.initialise(o.random_seed as crate::util::highs_int::HighsUInt);
        self.info_.store_squared_primal_infeasibility = true;
    }

    /// `updateSimplexOptions()`.
    pub fn update_simplex_options(&mut self) {
        let options = self.options_.clone().expect("options_");
        let o = options.borrow();
        if self.node_reoptimization && self.info_.dual_edge_weight_strategy != o.simplex_dual_edge_weight_strategy {
            self.info_.dual_edge_weight_strategy = o.simplex_dual_edge_weight_strategy;
            self.status_.has_dual_steepest_edge_weights = false;
        }
        self.info_.dual_simplex_cost_perturbation_multiplier = o.dual_simplex_cost_perturbation_multiplier;
        self.info_.primal_simplex_bound_perturbation_multiplier = o.primal_simplex_bound_perturbation_multiplier;
    }

    /// `initialiseSimplexLpRandomVectors()`.
    pub fn initialise_simplex_lp_random_vectors(&mut self) {
        let num_col = self.lp_.num_col_;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        if num_tot == 0 {
            return;
        }
        if num_col != 0 {
            let p = &mut self.info_.num_col_permutation_;
            p.resize(u(num_col), 0);
            for i in 0..num_col {
                p[u(i)] = i;
            }
            self.random_.shuffle(&mut p[..u(num_col)]);
        }
        let p = &mut self.info_.num_tot_permutation_;
        p.resize(u(num_tot), 0);
        for i in 0..num_tot {
            p[u(i)] = i;
        }
        self.random_.shuffle(&mut p[..u(num_tot)]);
        self.info_.num_tot_random_value_.resize(u(num_tot), 0.0);
        for i in 0..num_tot {
            self.info_.num_tot_random_value_[u(i)] = self.random_.fraction();
        }
    }

    /// `chooseSimplexStrategyThreads(options, info)`. Serial semantics:
    /// `num_threads()` is 1.
    pub fn choose_simplex_strategy_threads(options: &HighsOptions, info: &mut HighsSimplexInfo) {
        let hf = crate::util::highs_int::HIGHSINT_FORMAT;
        info.simplex_strategy = options.simplex_strategy;
        if info.simplex_strategy == K_SIMPLEX_STRATEGY_CHOOSE {
            info.simplex_strategy = if info.num_primal_infeasibilities > 0 { K_SIMPLEX_STRATEGY_DUAL } else { K_SIMPLEX_STRATEGY_PRIMAL };
        }
        info.min_concurrency = 1;
        info.max_concurrency = 1;
        let simplex_min_concurrency = options.simplex_min_concurrency;
        let simplex_max_concurrency = options.simplex_max_concurrency;
        let max_threads: HighsInt = 1;
        if info.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_TASKS {
            info.min_concurrency = crate::cxx::max(K_DUAL_TASKS_MIN_CONCURRENCY, simplex_min_concurrency);
            info.max_concurrency = crate::cxx::max(info.min_concurrency, simplex_max_concurrency);
        } else if info.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_MULTI {
            info.min_concurrency = crate::cxx::max(K_DUAL_MULTI_MIN_CONCURRENCY, simplex_min_concurrency);
            info.max_concurrency = crate::cxx::max(info.min_concurrency, simplex_max_concurrency);
        }
        info.num_concurrency = info.max_concurrency;
        let lo = &options.log_options;
        if info.num_concurrency < simplex_min_concurrency {
            highs_log_user(
                lo,
                HighsLogType::Warning,
                &format!("Using concurrency of %{hf} for parallel strategy rather than minimum number (%{hf}) specified in options\n"),
                &[Arg::I(info.num_concurrency as i64), Arg::I(simplex_min_concurrency as i64)],
            );
        }
        if info.num_concurrency > simplex_max_concurrency {
            highs_log_user(
                lo,
                HighsLogType::Warning,
                &format!("Using concurrency of %{hf} for parallel strategy rather than maximum number (%{hf}) specified in options\n"),
                &[Arg::I(info.num_concurrency as i64), Arg::I(simplex_max_concurrency as i64)],
            );
        }
        if info.num_concurrency > max_threads {
            highs_log_user(
                lo,
                HighsLogType::Warning,
                &format!(
                    "Number of threads available = %{hf} < %{hf} = Simplex concurrency to be used: Parallel performance may be less than anticipated\n"
                ),
                &[Arg::I(max_threads as i64), Arg::I(info.num_concurrency as i64)],
            );
        }
    }

    /// `getNonsingularInverse(solve_phase)`. (Its artificial rank
    /// deficiency is switched off by a constant.)
    pub fn get_nonsingular_inverse(&mut self, _solve_phase: HighsInt) -> bool {
        let basic_index_before_compute_factor = self.basis_.basic_index_.clone();
        let simplex_update_count = self.info_.update_count;
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        for i in 0..self.lp_.num_row_ {
            self.scattered_dual_edge_weight_[u(self.basis_.basic_index_[u(i)])] = self.dual_edge_weight_[u(i)];
        }
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        let rank_deficiency = self.compute_factor();
        if rank_deficiency != 0 {
            self.log_dev(
                HighsLogType::Info,
                "HEkk::getNonsingularInverse Rank_deficiency: solve %d (Iteration %d)\n",
                &[Arg::I(self.debug_solve_call_num_ as i32 as i64), Arg::I(self.iteration_count_ as i32 as i64)],
            );
        }
        if rank_deficiency != 0 {
            let deficient_hash = self.basis_.hash;
            if !self.get_backtracking_basis() {
                return false;
            }
            self.info_.backtracking_ = true;
            self.visited_basis_.clear();
            self.visited_basis_.insert_key(self.basis_.hash);
            self.visited_basis_.insert_key(deficient_hash);
            self.update_status(LpAction::Backtracking);
            let backtrack_rank_deficiency = self.compute_factor();
            if backtrack_rank_deficiency != 0 {
                return false;
            }
            if simplex_update_count <= 1 {
                return false;
            }
            let use_simplex_update_limit = self.info_.update_limit;
            let new_simplex_update_limit = simplex_update_count / 2;
            self.info_.update_limit = new_simplex_update_limit;
            let hf = crate::util::highs_int::HIGHSINT_FORMAT;
            self.log_dev(
                HighsLogType::Warning,
                &format!("Rank deficiency of %{hf} after %{hf} simplex updates, so backtracking: max updates reduced from %{hf} to %{hf}\n"),
                &[
                    Arg::I(rank_deficiency as i64),
                    Arg::I(simplex_update_count as i64),
                    Arg::I(use_simplex_update_limit as i64),
                    Arg::I(new_simplex_update_limit as i64),
                ],
            );
        } else {
            self.put_backtracking_basis_with(basic_index_before_compute_factor);
            self.info_.backtracking_ = false;
            let update_limit = self.opt().simplex_update_limit;
            self.info_.update_limit = update_limit;
        }
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        for i in 0..self.lp_.num_row_ {
            self.dual_edge_weight_[u(i)] = self.scattered_dual_edge_weight_[u(self.basis_.basic_index_[u(i)])];
        }
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        true
    }

    /// `getBacktrackingBasis()`.
    pub fn get_backtracking_basis(&mut self) -> bool {
        if !self.info_.valid_backtracking_basis_ {
            return false;
        }
        self.basis_ = self.info_.backtracking_basis_.clone();
        self.info_.costs_shifted = self.info_.backtracking_basis_costs_shifted_ != 0;
        self.info_.costs_perturbed = self.info_.backtracking_basis_costs_perturbed_ != 0;
        self.info_.bounds_shifted = self.info_.backtracking_basis_bounds_shifted_ != 0;
        self.info_.bounds_perturbed = self.info_.backtracking_basis_bounds_perturbed_ != 0;
        self.info_.work_shift_ = self.info_.backtracking_basis_work_shift_.clone();
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        for i_var in 0..num_tot {
            self.scattered_dual_edge_weight_[u(i_var)] = self.info_.backtracking_basis_edge_weight_[u(i_var)];
        }
        true
    }

    /// `putBacktrackingBasis()`.
    pub fn put_backtracking_basis(&mut self) {
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        for i in 0..self.lp_.num_row_ {
            self.scattered_dual_edge_weight_[u(self.basis_.basic_index_[u(i)])] = self.dual_edge_weight_[u(i)];
        }
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::PERM_WT_CLOCK, 0);
        self.put_backtracking_basis_state();
    }

    /// `putBacktrackingBasis(basicIndex_before_compute_factor)`.
    pub fn put_backtracking_basis_with(&mut self, basic_index_before_compute_factor: Vec<HighsInt>) {
        self.put_backtracking_basis_state();
        self.info_.backtracking_basis_.basic_index_ = basic_index_before_compute_factor;
    }

    fn put_backtracking_basis_state(&mut self) {
        self.info_.valid_backtracking_basis_ = true;
        self.info_.backtracking_basis_.clone_from(&self.basis_);
        self.info_.backtracking_basis_costs_shifted_ = self.info_.costs_shifted as HighsInt;
        self.info_.backtracking_basis_costs_perturbed_ = self.info_.costs_perturbed as HighsInt;
        self.info_.backtracking_basis_bounds_shifted_ = self.info_.bounds_shifted as HighsInt;
        self.info_.backtracking_basis_bounds_perturbed_ = self.info_.bounds_perturbed as HighsInt;
        self.info_.backtracking_basis_work_shift_.clone_from(&self.info_.work_shift_);
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        for i_var in 0..num_tot {
            self.info_.backtracking_basis_edge_weight_[u(i_var)] = self.scattered_dual_edge_weight_[u(i_var)];
        }
    }

    /// `computePrimalObjectiveValue()`.
    pub fn compute_primal_objective_value(&mut self) {
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::COMPUTE_PR_OBJ_CLOCK, 0);
        let info = &mut self.info_;
        info.primal_objective_value = 0.0;
        for i_row in 0..self.lp_.num_row_ {
            let i_var = self.basis_.basic_index_[u(i_row)];
            if i_var < self.lp_.num_col_ {
                info.primal_objective_value += info.base_value_[u(i_row)] * self.lp_.col_cost_[u(i_var)];
            }
        }
        for i_col in 0..self.lp_.num_col_ {
            if self.basis_.nonbasic_flag_[u(i_col)] != 0 {
                info.primal_objective_value += info.work_value_[u(i_col)] * self.lp_.col_cost_[u(i_col)];
            }
        }
        info.primal_objective_value *= self.cost_scale_;
        info.primal_objective_value += self.lp_.offset_;
        self.status_.has_primal_objective_value = true;
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::COMPUTE_PR_OBJ_CLOCK, 0);
    }

    /// `computeDualObjectiveValue(phase)`.
    pub fn compute_dual_objective_value(&mut self, phase: HighsInt) {
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::COMPUTE_DU_OBJ_CLOCK, 0);
        let info = &mut self.info_;
        info.dual_objective_value = 0.0;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        for i_col in 0..num_tot {
            if self.basis_.nonbasic_flag_[u(i_col)] != 0 {
                info.dual_objective_value += info.work_value_[u(i_col)] * info.work_dual_[u(i_col)];
            }
        }
        info.dual_objective_value *= self.cost_scale_;
        if phase != 1 {
            info.dual_objective_value += (self.lp_.sense_ as HighsInt) as f64 * self.lp_.offset_;
        }
        self.status_.has_dual_objective_value = true;
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::COMPUTE_DU_OBJ_CLOCK, 0);
    }
}

// ----------------------------------------------------------------------
// Factorization and edge weights

impl HEkk {
    /// `rebuildRefactor(rebuild_reason)`. (Its report is switched off by a
    /// constant.)
    pub fn rebuild_refactor(&mut self, rebuild_reason: HighsInt) -> bool {
        if self.info_.update_count == 0 {
            return false;
        }
        let mut refactor = true;
        let (no_unnecessary, error_tolerance) = {
            let o = self.opt();
            (o.no_unnecessary_rebuild_refactor, o.rebuild_refactor_solution_error_tolerance)
        };
        if no_unnecessary
            && (rebuild_reason == K_REBUILD_REASON_NO
                || rebuild_reason == K_REBUILD_REASON_POSSIBLY_OPTIMAL
                || rebuild_reason == K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE
                || rebuild_reason == K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED
                || rebuild_reason == K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED
                || rebuild_reason == K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX)
        {
            refactor = false;
            if error_tolerance > 0.0 {
                // A well-separated check is still valid for the same
                // factor. Close cases are checked in the current solve.
                let reuse_check = self.node_reoptimization
                    && self.node_factor_error.is_some_and(|error| error <= error_tolerance / 8.0);
                if reuse_check {
                    self.node_reopt_stats.factor_checks_reused += 1;
                } else {
                    let solution_error = self.factor_solve_error();
                    if self.node_reoptimization {
                        self.node_reopt_stats.factor_checks += 1;
                        self.node_factor_error = solution_error.is_finite().then_some(solution_error);
                    }
                    refactor = solution_error > error_tolerance;
                }
            }
        }
        refactor
    }

    /// `computeFactor()`: the rank deficiency.
    pub fn compute_factor(&mut self) -> HighsInt {
        if self.status_.has_fresh_invert {
            return 0;
        }
        self.node_factor_error = None;
        self.clear_bad_basis_change(BadBasisChangeReason::All);
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::INVERT_CLOCK, 0);
        let rank_deficiency = {
            let fm = if self.factor_matrix_scaled { FactorMatrix::of(&self.scaled_a_matrix_) } else { FactorMatrix::of(&self.lp_.a_matrix_) };
            let clock = self.analysis_.get_thread_factor_timer_clock_pointer();
            self.simplex_nla_.invert(fm, &mut self.basis_.basic_index_, clock)
        };
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::INVERT_CLOCK, 0);
        self.hot_start_.refactor_info = self.simplex_nla_.factor_.refactor_info_.clone();
        self.hot_start_.nonbasic_move = self.basis_.nonbasic_move_.clone();
        self.hot_start_.valid = true;
        if self.analysis_.analyse_factor_data {
            self.analysis_.update_invert_form_data(&self.simplex_nla_.factor_);
        }
        let alt_debug_level = if rank_deficiency != 0 { K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt } else { -1 };
        self.debug_nla_check_invert("HEkk::computeFactor - original", alt_debug_level);
        if rank_deficiency != 0 {
            self.status_.has_invert = false;
            self.status_.has_fresh_invert = false;
        } else {
            self.status_.has_invert = true;
            self.status_.has_fresh_invert = true;
        }
        self.info_.update_count = 0;
        self.simplex_stats_.num_invert += 1;
        self.node_reopt_stats.factorizations += u64::from(self.node_reoptimization);
        rank_deficiency
    }

    /// `debugNlaCheckInvert(message, alt_debug_level)` (HEkkDebug.cpp).
    pub fn debug_nla_check_invert(&self, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        let options = self.opt();
        self.simplex_nla_.debug_check_invert(&self.lp_, &self.basis_.basic_index_, &options, message, alt_debug_level)
    }

    /// `debugNlaCheckInvert(message, alt_debug_level)` with the NLA's LP
    /// pointer at `lp` (see `nla_lp_incumbent_`).
    pub fn debug_nla_check_invert_on(&self, lp: &HighsLp, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        let options = self.opt();
        self.simplex_nla_.debug_check_invert(lp, &self.basis_.basic_index_, &options, message, alt_debug_level)
    }

    /// `computeDualSteepestEdgeWeights(initial)`.
    pub fn compute_dual_steepest_edge_weights(&mut self, initial: bool) {
        use crate::simplex::simplex_timer::{DSE_IZ_CLOCK, SIMPLEX_IZ_DSE_WT_CLOCK};
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_start(SIMPLEX_IZ_DSE_WT_CLOCK, 0);
            self.analysis_.simplex_timer_start(DSE_IZ_CLOCK, 0);
        }
        let num_row = self.lp_.num_row_;
        let fast_weights = self.node_reoptimization && !self.analysis_.analyse_factor_time;
        let row_counts = if fast_weights {
            self.simplex_nla_.factor_.small_inverse_row_norms(&mut self.dual_edge_weight_)
        } else {
            None
        };
        if let Some(row_counts) = row_counts {
            for count in row_counts {
                let mut density = self.info_.row_ep_density;
                self.update_operation_result_density(count as f64 / num_row as f64, &mut density);
                self.info_.row_ep_density = density;
            }
        } else {
            let mut row_ep = HVector::default();
            row_ep.setup(num_row);
            for i_row in 0..num_row {
                let single_weight = if fast_weights {
                    self.simplex_nla_.factor_.single_row_weight(i_row)
                } else {
                    None
                };
                self.dual_edge_weight_[u(i_row)] = if let Some(weight) = single_weight {
                    let mut density = self.info_.row_ep_density;
                    self.update_operation_result_density(1.0 / num_row as f64, &mut density);
                    self.info_.row_ep_density = density;
                    weight
                } else {
                    self.node_reopt_stats.edge_weight_btrans += u64::from(self.node_reoptimization);
                    self.compute_dual_steepest_edge_weight(i_row, &mut row_ep)
                };
            }
        }
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_stop(SIMPLEX_IZ_DSE_WT_CLOCK, 0);
            self.analysis_.simplex_timer_stop(DSE_IZ_CLOCK, 0);
            if initial {
                let iz_dse_wt_tt = self.analysis_.simplex_timer_read(SIMPLEX_IZ_DSE_WT_CLOCK, 0);
                self.log_dev(
                    HighsLogType::Detailed,
                    &format!("Computed %{} initial DSE weights in %gs\n", crate::util::highs_int::HIGHSINT_FORMAT),
                    &[Arg::I(num_row as i64), Arg::F(iz_dse_wt_tt)],
                );
            }
        }
    }

    /// `computeDualSteepestEdgeWeight(iRow, row_ep)`.
    pub fn compute_dual_steepest_edge_weight(&mut self, i_row: HighsInt, row_ep: &mut HVector) -> f64 {
        row_ep.clear();
        row_ep.count = 1;
        row_ep.index[0] = i_row;
        row_ep.array[u(i_row)] = 1.0;
        row_ep.pack_flag = false;
        self.simplex_nla_.btran_in_scaled_space(row_ep, self.info_.row_ep_density, self.analysis_.get_thread_factor_timer_clock_pointer());
        let local_row_ep_density = (1.0 * row_ep.count as f64) / self.lp_.num_row_ as f64;
        let mut d = self.info_.row_ep_density;
        self.update_operation_result_density(local_row_ep_density, &mut d);
        self.info_.row_ep_density = d;
        row_ep.norm2()
    }

    /// `updateDualSteepestEdgeWeights(row_out, variable_in, column,
    /// new_pivotal_edge_weight, Kai, dual_steepest_edge_array)`. (Its
    /// `DSE_check` is switched off by a constant.)
    pub fn update_dual_steepest_edge_weights(
        &mut self,
        row_out: HighsInt,
        variable_in: HighsInt,
        column: &HVector,
        new_pivotal_edge_weight: f64,
        kai: f64,
        dual_steepest_edge_array: &[f64],
    ) {
        use crate::simplex::simplex_timer::DSE_UPDATE_WEIGHT_CLOCK;
        self.analysis_.simplex_timer_start(DSE_UPDATE_WEIGHT_CLOCK, 0);
        let num_row = self.lp_.num_row_;
        let column_count = column.count;
        let col_aq_scale = self.simplex_nla_.variable_scale_factor(&self.lp_, variable_in);
        let col_ap_scale = self.simplex_nla_.basic_col_scale_factor(&self.lp_, &self.basis_.basic_index_, row_out);
        let inv_col_ap_scale = 1.0 / col_ap_scale;
        if (self.dual_edge_weight_.len() as HighsInt) < num_row {
            crate::cxx::printf::printf(
                "HEkk::updateDualSteepestEdgeWeights solve %d: dual_edge_weight_.size() = %d < %d\n",
                &[
                    Arg::I(self.debug_solve_call_num_ as i32 as i64),
                    Arg::I(self.dual_edge_weight_.len() as i32 as i64),
                    Arg::I(num_row as i32 as i64),
                ],
            );
        }
        let (use_row_indices, to_entry) = self.simplex_nla_.sparse_loop_style(column_count, num_row);
        let convert_to_scaled_space = !self.simplex_in_scaled_space_;
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { column.index[u(i_entry)] } else { i_entry };
            let mut aa_i_row = column.array[u(i_row)];
            if aa_i_row == 0.0 {
                continue;
            }
            let mut dse_value = dual_steepest_edge_array[u(i_row)];
            if convert_to_scaled_space {
                let basic_col_scale = self.simplex_nla_.basic_col_scale_factor(&self.lp_, &self.basis_.basic_index_, i_row);
                aa_i_row /= basic_col_scale;
                aa_i_row *= col_aq_scale;
                dse_value *= inv_col_ap_scale;
            }
            let w = &mut self.dual_edge_weight_[u(i_row)];
            *w += aa_i_row * (new_pivotal_edge_weight * aa_i_row + kai * dse_value);
            *w = crate::cxx::max(K_MIN_DUAL_STEEPEST_EDGE_WEIGHT, *w);
        }
        self.analysis_.simplex_timer_stop(DSE_UPDATE_WEIGHT_CLOCK, 0);
    }

    /// `updateDualDevexWeights(column, new_pivotal_edge_weight)`.
    pub fn update_dual_devex_weights(&mut self, column: &HVector, new_pivotal_edge_weight: f64) {
        use crate::simplex::simplex_timer::DEVEX_UPDATE_WEIGHT_CLOCK;
        self.analysis_.simplex_timer_start(DEVEX_UPDATE_WEIGHT_CLOCK, 0);
        let num_row = self.lp_.num_row_;
        if (self.dual_edge_weight_.len() as HighsInt) < num_row {
            crate::cxx::printf::printf(
                "HEkk::updateDualDevexWeights solve %d: dual_edge_weight_.size() = %d < %d\n",
                &[
                    Arg::I(self.debug_solve_call_num_ as i32 as i64),
                    Arg::I(self.dual_edge_weight_.len() as i32 as i64),
                    Arg::I(num_row as i32 as i64),
                ],
            );
        }
        let (use_row_indices, to_entry) = self.simplex_nla_.sparse_loop_style(column.count, num_row);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { column.index[u(i_entry)] } else { i_entry };
            let aa_i_row = column.array[u(i_row)];
            self.dual_edge_weight_[u(i_row)] =
                crate::cxx::max(self.dual_edge_weight_[u(i_row)], new_pivotal_edge_weight * aa_i_row * aa_i_row);
        }
        self.analysis_.simplex_timer_stop(DEVEX_UPDATE_WEIGHT_CLOCK, 0);
    }

    /// `resetSyntheticClock()`.
    pub fn reset_synthetic_clock(&mut self) {
        self.build_synthetic_tick_ = self.simplex_nla_.build_synthetic_tick_;
        self.total_synthetic_tick_ = 0.0;
    }
}

// ----------------------------------------------------------------------
// Matrices, nonbasic moves, work arrays and bounds

impl HEkk {
    /// `initialisePartitionedRowwiseMatrix()`. (Its checks are asserts.)
    pub fn initialise_partitioned_rowwise_matrix(&mut self) {
        if self.status_.has_ar_matrix {
            return;
        }
        self.analysis_.simplex_timer_start(crate::simplex::simplex_timer::MATRIX_SETUP_CLOCK, 0);
        self.ar_matrix_.create_rowwise_partitioned(&self.lp_.a_matrix_, Some(&self.basis_.nonbasic_flag_));
        self.ar_matrix_.name_ = b"partitioned row-wise constraint".to_vec();
        self.analysis_.simplex_timer_stop(crate::simplex::simplex_timer::MATRIX_SETUP_CLOCK, 0);
        self.status_.has_ar_matrix = true;
    }

    /// `lpFactorRowCompatible()`.
    pub fn lp_factor_row_compatible(&self) -> bool {
        self.lp_factor_row_compatible_with(self.lp_.num_row_)
    }

    /// `lpFactorRowCompatible(expectedNumRow)`. The original passes the
    /// uncast `HighsInt` to `%6d` (H28).
    pub fn lp_factor_row_compatible_with(&self, expected_num_row: HighsInt) -> bool {
        let consistent_num_row = self.simplex_nla_.factor_.num_row == expected_num_row;
        if !consistent_num_row {
            self.log_dev(
                HighsLogType::Error,
                "HEkk::initialiseSimplexLpBasisAndFactor: LP(%6d, %6d) has factor_num_row = %d\n",
                &[
                    Arg::I(self.lp_.num_col_ as i32 as i64),
                    Arg::I(expected_num_row as i32 as i64),
                    Arg::I(self.simplex_nla_.factor_.num_row as i32 as i64),
                ],
            );
        }
        consistent_num_row
    }

    /// `simplexStrategyToString(simplex_strategy)`. Strategy 1 is both
    /// `kSimplexStrategyDual` and `...DualPlain`: the first test wins.
    pub fn simplex_strategy_to_string(&self, simplex_strategy: HighsInt) -> &'static str {
        match simplex_strategy {
            K_SIMPLEX_STRATEGY_CHOOSE => "choose simplex solver",
            K_SIMPLEX_STRATEGY_DUAL => "dual simplex solver",
            K_SIMPLEX_STRATEGY_DUAL_TASKS => "parallel dual simplex solver - SIP",
            K_SIMPLEX_STRATEGY_DUAL_MULTI => "parallel dual simplex solver - PAMI",
            K_SIMPLEX_STRATEGY_PRIMAL => "primal simplex solver",
            _ => "Unknown",
        }
    }

    /// `zeroBasicDuals()`.
    pub fn zero_basic_duals(&mut self) {
        for i_row in 0..self.lp_.num_row_ {
            let v = self.basis_.basic_index_[u(i_row)];
            self.info_.work_dual_[u(v)] = 0.0;
        }
    }

    /// `setNonbasicMove()`. (`have_solution` is a constant false.)
    pub fn set_nonbasic_move(&mut self) {
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        self.basis_.nonbasic_move_.resize(u(num_tot), 0);
        for i_var in 0..num_tot {
            if self.basis_.nonbasic_flag_[u(i_var)] == 0 {
                self.basis_.nonbasic_move_[u(i_var)] = K_NONBASIC_MOVE_ZE;
                continue;
            }
            let (lower, upper) = if i_var < self.lp_.num_col_ {
                (self.lp_.col_lower_[u(i_var)], self.lp_.col_upper_[u(i_var)])
            } else {
                let i_row = i_var - self.lp_.num_col_;
                (-self.lp_.row_upper_[u(i_row)], -self.lp_.row_lower_[u(i_row)])
            };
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
            self.basis_.nonbasic_move_[u(i_var)] = mv;
        }
    }

    /// `allocateWorkAndBaseArrays()`.
    pub fn allocate_work_and_base_arrays(&mut self) {
        let num_tot = u(self.lp_.num_col_ + self.lp_.num_row_);
        let nr = u(self.lp_.num_row_);
        let info = &mut self.info_;
        info.work_cost_.resize(num_tot, 0.0);
        info.work_dual_.resize(num_tot, 0.0);
        info.work_shift_.resize(num_tot, 0.0);
        info.work_lower_.resize(num_tot, 0.0);
        info.work_upper_.resize(num_tot, 0.0);
        info.work_range_.resize(num_tot, 0.0);
        info.work_value_.resize(num_tot, 0.0);
        info.work_lower_shift_.resize(num_tot, 0.0);
        info.work_upper_shift_.resize(num_tot, 0.0);
        info.devex_index_.resize(num_tot, 0);
        info.base_lower_.resize(nr, 0.0);
        info.base_upper_.resize(nr, 0.0);
        info.base_value_.resize(nr, 0.0);
    }

    /// `initialiseLpColBound()`.
    pub fn initialise_lp_col_bound(&mut self) {
        let info = &mut self.info_;
        for i_col in 0..u(self.lp_.num_col_) {
            info.work_lower_[i_col] = self.lp_.col_lower_[i_col];
            info.work_upper_[i_col] = self.lp_.col_upper_[i_col];
            info.work_range_[i_col] = info.work_upper_[i_col] - info.work_lower_[i_col];
            info.work_lower_shift_[i_col] = 0.0;
            info.work_upper_shift_[i_col] = 0.0;
        }
    }

    /// `initialiseLpRowBound()`.
    pub fn initialise_lp_row_bound(&mut self) {
        let info = &mut self.info_;
        for i_row in 0..u(self.lp_.num_row_) {
            let i_col = u(self.lp_.num_col_) + i_row;
            info.work_lower_[i_col] = -self.lp_.row_upper_[i_row];
            info.work_upper_[i_col] = -self.lp_.row_lower_[i_row];
            info.work_range_[i_col] = info.work_upper_[i_col] - info.work_lower_[i_col];
            info.work_lower_shift_[i_col] = 0.0;
            info.work_upper_shift_[i_col] = 0.0;
        }
    }
}

// ----------------------------------------------------------------------
// Costs, bounds and nonbasic values

impl HEkk {
    /// `initialiseCost(algorithm, solve_phase, perturb)`. Domain for the
    /// perturbation: `num_col > 0` (the original divides by it).
    pub fn initialise_cost(&mut self, algorithm: SimplexAlgorithm, _solve_phase: HighsInt, perturb: bool) {
        use crate::cxx::{max, min};
        let hf = crate::util::highs_int::HIGHSINT_FORMAT;
        self.initialise_lp_col_cost();
        self.initialise_lp_row_cost();
        self.info_.costs_shifted = false;
        self.info_.costs_perturbed = false;
        self.analysis_.net_num_single_cost_shift = 0;
        if algorithm == SimplexAlgorithm::Primal {
            return;
        }
        if !perturb || self.info_.dual_simplex_cost_perturbation_multiplier == 0.0 {
            return;
        }
        if self.lp_.num_col_ == 0 {
            crate::cxx::ub::note("HEkk::initialiseCost: integer division by num_col = 0");
            return;
        }
        let mut num_original_nonzero_cost: HighsInt = 0;
        self.log_dev(HighsLogType::Info, "Cost perturbation for %s\n", &[Arg::S(&self.lp_.model_name_)]);
        let mut min_abs_cost = K_HIGHS_INF;
        let mut max_abs_cost = 0.0;
        let mut sum_abs_cost = 0.0;
        for i in 0..u(self.lp_.num_col_) {
            let abs_cost = self.info_.work_cost_[i].abs();
            if abs_cost != 0.0 {
                num_original_nonzero_cost += 1;
                min_abs_cost = min(min_abs_cost, abs_cost);
            }
            sum_abs_cost += abs_cost;
            max_abs_cost = max(max_abs_cost, abs_cost);
        }
        let pct0 = (100 * num_original_nonzero_cost) / self.lp_.num_col_;
        self.log_dev(
            HighsLogType::Info,
            &format!("   Initially have %{hf} nonzero costs (%3{hf}%%)"),
            &[Arg::I(num_original_nonzero_cost as i64), Arg::I(pct0 as i64)],
        );
        if num_original_nonzero_cost != 0 {
            self.log_dev(
                HighsLogType::Info,
                " with min / average / max = %g / %g / %g\n",
                &[Arg::F(min_abs_cost), Arg::F(sum_abs_cost / num_original_nonzero_cost as f64), Arg::F(max_abs_cost)],
            );
        } else {
            max_abs_cost = 1.0;
            self.log_dev(HighsLogType::Info, " but perturb as if max cost was 1\n", &[]);
        }
        if max_abs_cost > 100.0 {
            max_abs_cost = max_abs_cost.sqrt().sqrt();
            self.log_dev(HighsLogType::Info, "   Large so set max_abs_cost = sqrt(sqrt(max_abs_cost)) = %g\n", &[Arg::F(max_abs_cost)]);
        }
        let mut boxed_rate = 0.0;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        for i in 0..u(num_tot) {
            boxed_rate += (self.info_.work_range_[i] < 1e30) as i32 as f64;
        }
        boxed_rate /= num_tot as f64;
        if boxed_rate < 0.01 {
            max_abs_cost = min(max_abs_cost, 1.0);
            self.log_dev(
                HighsLogType::Info,
                "   Small boxedRate (%g) so set max_abs_cost = min(max_abs_cost, 1.0) = %g\n",
                &[Arg::F(boxed_rate), Arg::F(max_abs_cost)],
            );
        }
        self.cost_perturbation_max_abs_cost_ = max_abs_cost;
        self.cost_perturbation_base_ = self.info_.dual_simplex_cost_perturbation_multiplier * 5e-7 * max_abs_cost;
        self.log_dev(HighsLogType::Info, "   Perturbation column base = %g\n", &[Arg::F(self.cost_perturbation_base_)]);
        for i in 0..u(self.lp_.num_col_) {
            let lower = self.lp_.col_lower_[i];
            let upper = self.lp_.col_upper_[i];
            let xpert = (1.0 + self.info_.num_tot_random_value_[i]) * (self.info_.work_cost_[i].abs() + 1.0) * self.cost_perturbation_base_;
            let c = &mut self.info_.work_cost_[i];
            if lower <= -K_HIGHS_INF && upper >= K_HIGHS_INF {
                // Free: no perturbation
            } else if upper >= K_HIGHS_INF {
                *c += xpert;
            } else if lower <= -K_HIGHS_INF {
                *c += -xpert;
            } else if lower != upper {
                *c += if *c >= 0.0 { xpert } else { -xpert };
            }
        }
        let row_cost_perturbation_base_ = self.info_.dual_simplex_cost_perturbation_multiplier * 1e-12;
        self.log_dev(HighsLogType::Info, "   Perturbation row    base = %g\n", &[Arg::F(row_cost_perturbation_base_)]);
        for i in u(self.lp_.num_col_)..u(num_tot) {
            let perturbation2 = (0.5 - self.info_.num_tot_random_value_[i]) * row_cost_perturbation_base_;
            self.info_.work_cost_[i] += perturbation2;
        }
        self.info_.costs_perturbed = true;
    }

    /// `initialiseBound(algorithm, solve_phase, perturb)`.
    pub fn initialise_bound(&mut self, algorithm: SimplexAlgorithm, solve_phase: HighsInt, perturb: bool) {
        use crate::cxx::{max, min};
        self.initialise_lp_col_bound();
        self.initialise_lp_row_bound();
        self.info_.bounds_shifted = false;
        self.info_.bounds_perturbed = false;
        if algorithm == SimplexAlgorithm::Primal {
            if !perturb || self.info_.primal_simplex_bound_perturbation_multiplier == 0.0 {
                return;
            }
            let num_col = self.lp_.num_col_;
            let num_row = self.lp_.num_row_;
            let num_tot = num_col + num_row;
            let info = &mut self.info_;
            // (The original computes these extremes and does not use them.)
            let mut min_abs_lower = K_HIGHS_INF;
            let mut max_abs_lower = -1.0;
            let mut min_abs_upper = K_HIGHS_INF;
            let mut max_abs_upper = -1.0;
            for i_var in 0..u(num_tot) {
                let abs_lower = info.work_lower_[i_var].abs();
                let abs_upper = info.work_upper_[i_var].abs();
                if abs_lower != 0.0 && abs_lower < K_HIGHS_INF {
                    min_abs_lower = min(abs_lower, min_abs_lower);
                    max_abs_lower = max(abs_lower, max_abs_lower);
                }
                if abs_upper != 0.0 && abs_upper < K_HIGHS_INF {
                    min_abs_upper = min(abs_upper, min_abs_upper);
                    max_abs_upper = max(abs_upper, max_abs_upper);
                }
            }
            let _ = (min_abs_lower, max_abs_lower, min_abs_upper, max_abs_upper);
            let base = info.primal_simplex_bound_perturbation_multiplier * 5e-7;
            for i_var in 0..u(num_tot) {
                let mut lower = info.work_lower_[i_var];
                let mut upper = info.work_upper_[i_var];
                let fixed = lower == upper;
                if self.basis_.nonbasic_flag_[i_var] == K_NONBASIC_FLAG_TRUE && fixed {
                    continue;
                }
                let random_value = info.num_tot_random_value_[i_var];
                if lower > -K_HIGHS_INF {
                    if lower < -1.0 {
                        lower -= random_value * base * (-lower);
                    } else if lower < 1.0 {
                        lower -= random_value * base;
                    } else {
                        lower -= random_value * base * lower;
                    }
                    info.work_lower_[i_var] = lower;
                }
                if upper < K_HIGHS_INF {
                    if upper < -1.0 {
                        upper += random_value * base * (-upper);
                    } else if upper < 1.0 {
                        upper += random_value * base;
                    } else {
                        upper += random_value * base * upper;
                    }
                    info.work_upper_[i_var] = upper;
                }
                info.work_range_[i_var] = info.work_upper_[i_var] - info.work_lower_[i_var];
                if self.basis_.nonbasic_flag_[i_var] == K_NONBASIC_FLAG_FALSE {
                    continue;
                }
                if self.basis_.nonbasic_move_[i_var] > 0 {
                    info.work_value_[i_var] = lower;
                } else if self.basis_.nonbasic_move_[i_var] < 0 {
                    info.work_value_[i_var] = upper;
                }
            }
            for i_row in 0..u(num_row) {
                let i_var = u(self.basis_.basic_index_[i_row]);
                info.base_lower_[i_row] = info.work_lower_[i_var];
                info.base_upper_[i_row] = info.work_upper_[i_var];
            }
            info.bounds_perturbed = true;
            return;
        }
        if solve_phase == K_SOLVE_PHASE2 {
            return;
        }
        let inf = K_HIGHS_INF;
        let num_tot = u(self.lp_.num_col_ + self.lp_.num_row_);
        let info = &mut self.info_;
        for i_col in 0..num_tot {
            if info.work_lower_[i_col] == -inf && info.work_upper_[i_col] == inf {
                info.work_lower_[i_col] = -1000.0;
                info.work_upper_[i_col] = 1000.0;
            } else if info.work_lower_[i_col] == -inf {
                info.work_lower_[i_col] = -1.0;
                info.work_upper_[i_col] = 0.0;
            } else if info.work_upper_[i_col] == inf {
                info.work_lower_[i_col] = 0.0;
                info.work_upper_[i_col] = 1.0;
            } else {
                info.work_lower_[i_col] = 0.0;
                info.work_upper_[i_col] = 0.0;
            }
            info.work_range_[i_col] = info.work_upper_[i_col] - info.work_lower_[i_col];
        }
    }

    /// `initialiseLpColCost()`.
    pub fn initialise_lp_col_cost(&mut self) {
        let cost_scale_factor = crate::cxx::libm::pow(2.0, self.opt().cost_scale_factor as f64);
        let sense = (self.lp_.sense_ as HighsInt) as f64;
        for i_col in 0..u(self.lp_.num_col_) {
            self.info_.work_cost_[i_col] = sense * cost_scale_factor * self.lp_.col_cost_[i_col];
            self.info_.work_shift_[i_col] = 0.0;
        }
    }

    /// `initialiseLpRowCost()`.
    pub fn initialise_lp_row_cost(&mut self) {
        for i_col in u(self.lp_.num_col_)..u(self.lp_.num_col_ + self.lp_.num_row_) {
            self.info_.work_cost_[i_col] = 0.0;
            self.info_.work_shift_[i_col] = 0.0;
        }
    }

    /// `initialiseNonbasicValueAndMove()`.
    pub fn initialise_nonbasic_value_and_move(&mut self) {
        self.initialise_nonbasic_values(None);
    }

    fn initialise_nonbasic_values(&mut self, mut changes: Option<&mut NodeBoundChanges>) {
        let num_tot = u(self.lp_.num_col_ + self.lp_.num_row_);
        for i_var in 0..num_tot {
            if self.basis_.nonbasic_flag_[i_var] == 0 {
                self.basis_.nonbasic_move_[i_var] = K_NONBASIC_MOVE_ZE;
                continue;
            }
            let lower = self.info_.work_lower_[i_var];
            let upper = self.info_.work_upper_[i_var];
            let original_move = self.basis_.nonbasic_move_[i_var];
            let (value, mv) = if lower == upper {
                (lower, K_NONBASIC_MOVE_ZE)
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if original_move == K_NONBASIC_MOVE_UP {
                        (lower, K_NONBASIC_MOVE_UP)
                    } else if original_move == K_NONBASIC_MOVE_DN {
                        (upper, K_NONBASIC_MOVE_DN)
                    } else {
                        (lower, K_NONBASIC_MOVE_UP)
                    }
                } else {
                    (lower, K_NONBASIC_MOVE_UP)
                }
            } else if !highs_is_infinity(upper) {
                (upper, K_NONBASIC_MOVE_DN)
            } else {
                (0.0, K_NONBASIC_MOVE_ZE)
            };
            self.basis_.nonbasic_move_[i_var] = mv;
            if let Some(changes) = &mut changes {
                let previous = self.info_.work_value_[i_var];
                if previous != value {
                    changes.push(i_var, value - previous);
                }
            }
            self.info_.work_value_[i_var] = value;
        }
    }
}

// ----------------------------------------------------------------------
// Solves, pricing and the primal and dual values

impl HEkk {
    fn record_before(&mut self, op: HighsInt, count: HighsInt, density: f64) {
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_before(op, count, density);
        }
    }

    fn record_after(&mut self, op: HighsInt, count: HighsInt) {
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(op, count);
        }
    }

    /// `pivotColumnFtran(iCol, col_aq)`.
    pub fn pivot_column_ftran(&mut self, i_col: HighsInt, col_aq: &mut HVector) {
        use crate::simplex::simplex_timer::FTRAN_CLOCK;
        self.analysis_.simplex_timer_start(FTRAN_CLOCK, 0);
        col_aq.clear();
        col_aq.pack_flag = true;
        self.lp_.a_matrix_.collect_aj(col_aq, i_col, 1.0);
        self.record_before(K_SIMPLEX_NLA_FTRAN, col_aq.count, self.info_.col_aq_density);
        self.simplex_nla_.ftran(&self.lp_, &self.basis_.basic_index_, col_aq, self.info_.col_aq_density, self.analysis_.get_thread_factor_timer_clock_pointer());
        self.record_after(K_SIMPLEX_NLA_FTRAN, col_aq.count);
        let local = col_aq.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.col_aq_density;
        self.update_operation_result_density(local, &mut d);
        self.info_.col_aq_density = d;
        self.analysis_.simplex_timer_stop(FTRAN_CLOCK, 0);
    }

    /// `unitBtran(iRow, row_ep)`.
    pub fn unit_btran(&mut self, i_row: HighsInt, row_ep: &mut HVector) {
        use crate::simplex::simplex_timer::BTRAN_CLOCK;
        self.analysis_.simplex_timer_start(BTRAN_CLOCK, 0);
        row_ep.clear();
        row_ep.count = 1;
        row_ep.index[0] = i_row;
        row_ep.array[u(i_row)] = 1.0;
        row_ep.pack_flag = true;
        self.record_before(K_SIMPLEX_NLA_BTRAN_EP, row_ep.count, self.info_.row_ep_density);
        self.simplex_nla_.btran(&self.lp_, &self.basis_.basic_index_, row_ep, self.info_.row_ep_density, self.analysis_.get_thread_factor_timer_clock_pointer());
        self.record_after(K_SIMPLEX_NLA_BTRAN_EP, row_ep.count);
        let local = row_ep.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.row_ep_density;
        self.update_operation_result_density(local, &mut d);
        self.info_.row_ep_density = d;
        self.analysis_.simplex_timer_stop(BTRAN_CLOCK, 0);
    }

    /// `fullBtran(buffer)`.
    pub fn full_btran(&mut self, buffer: &mut HVector) {
        use crate::simplex::simplex_timer::BTRAN_FULL_CLOCK;
        self.analysis_.simplex_timer_start(BTRAN_FULL_CLOCK, 0);
        self.record_before(K_SIMPLEX_NLA_BTRAN_FULL, buffer.count, self.info_.dual_col_density);
        self.simplex_nla_.btran(&self.lp_, &self.basis_.basic_index_, buffer, self.info_.dual_col_density, self.analysis_.get_thread_factor_timer_clock_pointer());
        self.record_after(K_SIMPLEX_NLA_BTRAN_FULL, buffer.count);
        let local = buffer.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.dual_col_density;
        self.update_operation_result_density(local, &mut d);
        self.info_.dual_col_density = d;
        self.analysis_.simplex_timer_stop(BTRAN_FULL_CLOCK, 0);
    }

    /// `choosePriceTechnique(price_strategy, row_ep_density)`:
    /// (use_col_price, use_row_price_w_switch).
    pub fn choose_price_technique(&self, price_strategy: HighsInt, row_ep_density: f64) -> (bool, bool) {
        let density_for_column_price_switch = 0.75;
        let use_col_price = price_strategy == K_SIMPLEX_PRICE_STRATEGY_COL
            || (price_strategy == K_SIMPLEX_PRICE_STRATEGY_ROW_SWITCH_COL_SWITCH && row_ep_density > density_for_column_price_switch);
        let use_row_price_w_switch =
            price_strategy == K_SIMPLEX_PRICE_STRATEGY_ROW_SWITCH || price_strategy == K_SIMPLEX_PRICE_STRATEGY_ROW_SWITCH_COL_SWITCH;
        (use_col_price, use_row_price_w_switch)
    }

    /// `tableauRowPrice(quad_precision, row_ep, row_ap, debug_report)`.
    pub fn tableau_row_price(&mut self, quad_precision: bool, row_ep: &HVector, row_ap: &mut HVector, debug_report: HighsInt) {
        use crate::simplex::simplex_timer::PRICE_CLOCK;
        self.analysis_.simplex_timer_start(PRICE_CLOCK, 0);
        let solver_num_row = self.lp_.num_row_;
        let solver_num_col = self.lp_.num_col_;
        let local_density = 1.0 * row_ep.count as f64 / solver_num_row as f64;
        let (use_col_price, use_row_price_w_switch) = self.choose_price_technique(self.info_.price_strategy, local_density);
        if self.analysis_.analyse_simplex_summary_data {
            if use_col_price {
                self.analysis_.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep.count, 1.0);
                self.analysis_.num_col_price += 1;
            } else if use_row_price_w_switch {
                self.analysis_.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep.count, self.info_.row_ep_density);
                self.analysis_.num_row_price_with_switch += 1;
            } else {
                self.analysis_.operation_record_before(K_SIMPLEX_NLA_PRICE_AP, row_ep.count, self.info_.row_ep_density);
                self.analysis_.num_row_price += 1;
            }
        }
        row_ap.clear();
        if use_col_price {
            self.lp_.a_matrix_.price_by_column(quad_precision, row_ap, row_ep, debug_report);
        } else if use_row_price_w_switch {
            let switch_density = crate::util::highs_sparse_matrix::K_HYPER_PRICE_DENSITY;
            self.ar_matrix_.price_by_row_with_switch(quad_precision, row_ap, row_ep, self.info_.row_ap_density, 0, switch_density, debug_report);
        } else {
            self.ar_matrix_.price_by_row(quad_precision, row_ap, row_ep, debug_report);
        }
        if use_col_price {
            for i_col in 0..u(solver_num_col) {
                row_ap.array[i_col] *= self.basis_.nonbasic_flag_[i_col] as f64;
            }
        }
        let local = row_ap.count as f64 / solver_num_col as f64;
        let mut d = self.info_.row_ap_density;
        self.update_operation_result_density(local, &mut d);
        self.info_.row_ap_density = d;
        self.record_after(K_SIMPLEX_NLA_PRICE_AP, row_ap.count);
        self.analysis_.simplex_timer_stop(PRICE_CLOCK, 0);
    }

    /// `fullPrice(full_col, full_row)`.
    pub fn full_price(&mut self, full_col: &HVector, full_row: &mut HVector) {
        use crate::simplex::simplex_timer::PRICE_FULL_CLOCK;
        self.analysis_.simplex_timer_start(PRICE_FULL_CLOCK, 0);
        full_row.clear();
        self.record_before(K_SIMPLEX_NLA_PRICE_FULL, full_col.count, 1.0);
        self.lp_.a_matrix_.price_by_column(false, full_row, full_col, crate::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF);
        self.record_after(K_SIMPLEX_NLA_PRICE_FULL, full_row.count);
        self.analysis_.simplex_timer_stop(PRICE_FULL_CLOCK, 0);
    }

    /// Update the basic values from a small change in nonbasic values.
    /// Full reconstruction periodically bounds drift across a node path.
    fn try_update_node_primal(&mut self, changes: &NodeBoundChanges) -> bool {
        const MAX_UPDATES_WITHOUT_REBUILD: u8 = 8;
        let Some(changes) = changes.as_slice() else { return false };
        if self.node_delta_count >= MAX_UPDATES_WITHOUT_REBUILD {
            return false;
        }
        let num_col = u(self.lp_.num_col_);
        let matrix = &self.lp_.a_matrix_;
        let mut delta = std::mem::take(&mut self.rhs_workspace);
        delta.reset_rhs(self.lp_.num_row_);
        for &(col, change) in changes {
            if col < num_col {
                for k in u(matrix.start_[col])..u(matrix.start_[col + 1]) {
                    delta.array[u(matrix.index_[k])] += matrix.value_[k] * change;
                }
            } else {
                delta.array[col - num_col] += change;
            }
        }
        delta.count = -1;
        delta.re_index();
        if delta.count != 0 {
            self.ftran(&mut delta, self.info_.primal_col_density);
            self.node_reopt_stats.delta_ftrans += 1;
        }
        let tolerance = self.opt().primal_feasibility_tolerance;
        let safe = self.info_.base_value_.iter().zip(&delta.array).all(|(&x, &dx)| {
            dx.is_finite() && (x - dx).is_finite()
                && f64::EPSILON * f64::from(MAX_UPDATES_WITHOUT_REBUILD) * (x.abs() + dx.abs())
                    <= tolerance * 0.125
        });
        if safe {
            for (x, &dx) in self.info_.base_value_.iter_mut().zip(&delta.array) {
                *x -= dx;
            }
            self.node_delta_count += 1;
        }
        self.rhs_workspace = delta;
        safe
    }

    /// `computePrimal()`.
    pub fn compute_primal(&mut self) {
        self.node_delta_count = 0;
        use crate::simplex::simplex_timer::COMPUTE_PRIMAL_CLOCK;
        self.analysis_.simplex_timer_start(COMPUTE_PRIMAL_CLOCK, 0);
        let num_row = self.lp_.num_row_;
        let num_col = self.lp_.num_col_;
        let mut primal_col = std::mem::take(&mut self.rhs_workspace);
        primal_col.reset_rhs(num_row);
        for i in 0..num_col + num_row {
            if self.basis_.nonbasic_flag_[u(i)] != 0 && self.info_.work_value_[u(i)] != 0.0 {
                self.lp_.a_matrix_.collect_aj(&mut primal_col, i, self.info_.work_value_[u(i)]);
            }
        }
        if primal_col.count != 0 {
            self.simplex_nla_.ftran(
                &self.lp_,
                &self.basis_.basic_index_,
                &mut primal_col,
                self.info_.primal_col_density,
                self.analysis_.get_thread_factor_timer_clock_pointer(),
            );
            let local = primal_col.count as f64 / num_row as f64;
            let mut d = self.info_.primal_col_density;
            self.update_operation_result_density(local, &mut d);
            self.info_.primal_col_density = d;
        }
        for i in 0..u(num_row) {
            let i_col = u(self.basis_.basic_index_[i]);
            self.info_.base_value_[i] = -primal_col.array[i];
            self.info_.base_lower_[i] = self.info_.work_lower_[i_col];
            self.info_.base_upper_[i] = self.info_.work_upper_[i_col];
        }
        self.info_.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.info_.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.info_.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.rhs_workspace = primal_col;
        self.analysis_.simplex_timer_stop(COMPUTE_PRIMAL_CLOCK, 0);
    }

    /// `computeDual()`. (`debug_compute_dual` is a constant false.)
    pub fn compute_dual(&mut self) {
        use crate::simplex::simplex_timer::COMPUTE_DUAL_CLOCK;
        self.analysis_.simplex_timer_start(COMPUTE_DUAL_CLOCK, 0);
        let mut dual_col = std::mem::take(&mut self.rhs_workspace);
        dual_col.reset_rhs(self.lp_.num_row_);
        for i_row in 0..self.lp_.num_row_ {
            let v = u(self.basis_.basic_index_[u(i_row)]);
            let value = self.info_.work_cost_[v] + self.info_.work_shift_[v];
            if value != 0.0 {
                dual_col.index[u(dual_col.count)] = i_row;
                dual_col.count += 1;
                dual_col.array[u(i_row)] = value;
            }
        }
        let num_tot = u(self.lp_.num_col_ + self.lp_.num_row_);
        for i in 0..num_tot {
            self.info_.work_dual_[i] = self.info_.work_cost_[i] + self.info_.work_shift_[i];
        }
        if dual_col.count != 0 {
            self.full_btran(&mut dual_col);
            let mut dual_row = std::mem::take(&mut self.price_workspace);
            dual_row.reset_rhs(self.lp_.num_col_);
            self.full_price(&dual_col, &mut dual_row);
            let nc = u(self.lp_.num_col_);
            for i in 0..nc {
                self.info_.work_dual_[i] -= dual_row.array[i];
            }
            for i in nc..num_tot {
                self.info_.work_dual_[i] -= dual_col.array[i - nc];
            }
            self.price_workspace = dual_row;
        }
        self.rhs_workspace = dual_col;
        self.info_.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.info_.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.info_.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.analysis_.simplex_timer_stop(COMPUTE_DUAL_CLOCK, 0);
    }

    /// `computeDualForTableauColumn(iVar, tableau_column)`.
    pub fn compute_dual_for_tableau_column(&self, i_var: HighsInt, tableau_column: &HVector) -> f64 {
        let mut dual = self.info_.work_cost_[u(i_var)];
        for i in 0..u(tableau_column.count.max(0)) {
            let i_row = tableau_column.index[i];
            dual -= tableau_column.array[u(i_row)] * self.info_.work_cost_[u(self.basis_.basic_index_[u(i_row)])];
        }
        dual
    }

    /// `reinvertOnNumericalTrouble(method_name, numerical_trouble_measure,
    /// alpha_from_col, alpha_from_row, numerical_trouble_tolerance)`.
    pub fn reinvert_on_numerical_trouble(
        &mut self,
        method_name: &str,
        numerical_trouble_measure: &mut f64,
        alpha_from_col: f64,
        alpha_from_row: f64,
        numerical_trouble_tolerance: f64,
    ) -> bool {
        use crate::cxx::min;
        use crate::util::hfactor_const::*;
        let abs_alpha_from_col = alpha_from_col.abs();
        let abs_alpha_from_row = alpha_from_row.abs();
        let min_abs_alpha = min(abs_alpha_from_col, abs_alpha_from_row);
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        *numerical_trouble_measure = abs_alpha_diff / min_abs_alpha;
        let update_count = self.info_.update_count;
        let numerical_trouble = *numerical_trouble_measure > numerical_trouble_tolerance;
        let reinvert = numerical_trouble && update_count > 0;
        self.debug_report_reinvert_on_numerical_trouble(
            method_name,
            *numerical_trouble_measure,
            alpha_from_col,
            alpha_from_row,
            numerical_trouble_tolerance,
            reinvert,
        );
        if reinvert {
            let current_pivot_threshold = self.info_.factor_pivot_threshold;
            let mut new_pivot_threshold = 0.0;
            if current_pivot_threshold < K_DEFAULT_PIVOT_THRESHOLD {
                new_pivot_threshold = min(current_pivot_threshold * K_PIVOT_THRESHOLD_CHANGE_FACTOR, K_DEFAULT_PIVOT_THRESHOLD);
            } else if current_pivot_threshold < K_MAX_PIVOT_THRESHOLD && update_count < 10 {
                new_pivot_threshold = min(current_pivot_threshold * K_PIVOT_THRESHOLD_CHANGE_FACTOR, K_MAX_PIVOT_THRESHOLD);
            }
            if new_pivot_threshold != 0.0 {
                self.log_user(HighsLogType::Warning, "   Increasing Markowitz threshold to %g\n", &[Arg::F(new_pivot_threshold)]);
                self.info_.factor_pivot_threshold = new_pivot_threshold;
                self.simplex_nla_.set_pivot_threshold(new_pivot_threshold);
            }
        }
        reinvert
    }
}

// ----------------------------------------------------------------------
// Basis changes and infeasibilities

impl HEkk {
    /// `transformForUpdate(column, row_ep, variable_in, row_out)`.
    pub fn transform_for_update(&self, column: &mut HVector, row_ep: &mut HVector, variable_in: HighsInt, row_out: HighsInt) {
        self.simplex_nla_.transform_for_update(&self.lp_, &self.basis_.basic_index_, column, row_ep, variable_in, row_out);
    }

    /// `flipBound(iCol)`.
    pub fn flip_bound(&mut self, i_col: HighsInt) {
        let mv = -self.basis_.nonbasic_move_[u(i_col)];
        self.basis_.nonbasic_move_[u(i_col)] = mv;
        self.info_.work_value_[u(i_col)] = if mv == 1 { self.info_.work_lower_[u(i_col)] } else { self.info_.work_upper_[u(i_col)] };
    }

    /// `updateFactor(column, row_ep, iRow, hint)`.
    pub fn update_factor(&mut self, column: &HVector, row_ep: &HVector, i_row: HighsInt, hint: &mut HighsInt) {
        self.update_factor_chain(&[column], &[row_ep], &[i_row], hint);
    }

    /// `updateFactor(column, row_ep, iRows, hint)` with the vectors chained
    /// by `next` (PAMI): one entry for each basis change.
    pub fn update_factor_chain(&mut self, columns: &[&HVector], row_eps: &[&HVector], i_rows: &[HighsInt], hint: &mut HighsInt) {
        use crate::simplex::simplex_timer::UPDATE_FACTOR_CLOCK;
        use crate::util::hfactor_const::K_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT;
        self.node_factor_error = None;
        self.analysis_.simplex_timer_start(UPDATE_FACTOR_CLOCK, 0);
        {
            let fm = if self.factor_matrix_scaled { FactorMatrix::of(&self.scaled_a_matrix_) } else { FactorMatrix::of(&self.lp_.a_matrix_) };
            if columns.len() == 1 {
                self.simplex_nla_.update(&self.lp_, columns[0], row_eps[0], i_rows[0], hint, fm, &self.basis_.basic_index_);
            } else {
                self.simplex_nla_.update_multi(&self.lp_, columns, row_eps, i_rows, hint);
            }
        }
        self.status_.has_invert = true;
        if self.info_.update_count >= self.info_.update_limit {
            *hint = K_REBUILD_REASON_UPDATE_LIMIT_REACHED;
        }
        let reinvert_synthetic_clock = self.total_synthetic_tick_ >= self.build_synthetic_tick_;
        let performed_min_updates = self.info_.update_count >= K_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT;
        if reinvert_synthetic_clock && performed_min_updates {
            *hint = K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT;
        }
        self.analysis_.simplex_timer_stop(UPDATE_FACTOR_CLOCK, 0);
        let alt_debug_level = self.opt().highs_debug_level - 1;
        let debug_status = self.debug_nla_check_invert("HEkk::updateFactor", alt_debug_level);
        if debug_status == HighsDebugStatus::Error {
            *hint = K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
        }
    }

    /// `updatePivots(variable_in, row_out, move_out)`.
    pub fn update_pivots(&mut self, variable_in: HighsInt, row_out: HighsInt, move_out: HighsInt) {
        use crate::simplex::simplex_timer::UPDATE_PIVOTS_CLOCK;
        self.analysis_.simplex_timer_start(UPDATE_PIVOTS_CLOCK, 0);
        let variable_out = self.basis_.basic_index_[u(row_out)];
        HighsHashHelpers::sparse_inverse_combine_index(&mut self.basis_.hash, variable_out);
        HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, variable_in);
        self.visited_basis_.insert_key(self.basis_.hash);
        self.basis_.basic_index_[u(row_out)] = variable_in;
        self.basis_.nonbasic_flag_[u(variable_in)] = 0;
        self.basis_.nonbasic_move_[u(variable_in)] = 0;
        let info = &mut self.info_;
        info.base_lower_[u(row_out)] = info.work_lower_[u(variable_in)];
        info.base_upper_[u(row_out)] = info.work_upper_[u(variable_in)];
        self.basis_.nonbasic_flag_[u(variable_out)] = 1;
        let vo = u(variable_out);
        if info.work_lower_[vo] == info.work_upper_[vo] {
            info.work_value_[vo] = info.work_lower_[vo];
            self.basis_.nonbasic_move_[vo] = 0;
        } else if move_out == -1 {
            info.work_value_[vo] = info.work_lower_[vo];
            self.basis_.nonbasic_move_[vo] = 1;
        } else {
            info.work_value_[vo] = info.work_upper_[vo];
            self.basis_.nonbasic_move_[vo] = -1;
        }
        let nw_value = info.work_value_[vo];
        let vr_dual = info.work_dual_[vo];
        info.updated_dual_objective_value += nw_value * vr_dual;
        info.update_count += 1;
        if variable_out < self.lp_.num_col_ {
            info.num_basic_logicals += 1;
        }
        if variable_in < self.lp_.num_col_ {
            info.num_basic_logicals -= 1;
        }
        self.status_.has_invert = false;
        self.status_.has_fresh_invert = false;
        self.status_.has_fresh_rebuild = false;
        self.analysis_.simplex_timer_stop(UPDATE_PIVOTS_CLOCK, 0);
    }

    /// `isBadBasisChange(algorithm, variable_in, row_out, rebuild_reason)`.
    pub fn is_bad_basis_change(&mut self, algorithm: SimplexAlgorithm, variable_in: HighsInt, row_out: HighsInt, rebuild_reason: HighsInt) -> bool {
        if rebuild_reason != 0 {
            return false;
        }
        if variable_in == -1 || row_out == -1 {
            return false;
        }
        let mut currhash = self.basis_.hash;
        let variable_out = self.basis_.basic_index_[u(row_out)];
        HighsHashHelpers::sparse_inverse_combine_index(&mut currhash, variable_out);
        HighsHashHelpers::sparse_combine_index(&mut currhash, variable_in);
        let mut cycling_detected = false;
        let posible_cycling = self.visited_basis_.find(&currhash).is_some();
        if posible_cycling {
            if self.iteration_count_ == self.previous_iteration_cycling_detected.wrapping_add(1) {
                cycling_detected = true;
            } else {
                self.previous_iteration_cycling_detected = self.iteration_count_;
            }
        }
        if cycling_detected {
            if algorithm == SimplexAlgorithm::Dual {
                self.analysis_.num_dual_cycling_detections += 1;
            } else {
                self.analysis_.num_primal_cycling_detections += 1;
            }
            self.log_dev(
                HighsLogType::Warning,
                " basis change (%d out; %d in) is bad\n",
                &[Arg::I(variable_out as i32 as i64), Arg::I(variable_in as i32 as i64)],
            );
            self.add_bad_basis_change(row_out, variable_out, variable_in, BadBasisChangeReason::Cycling, true);
            return true;
        } else {
            for change in self.bad_basis_change_.iter_mut() {
                if change.variable_out == variable_out && change.variable_in == variable_in && change.row_out == row_out {
                    change.taboo = true;
                    return true;
                }
            }
        }
        false
    }

    /// `updateMatrix(variable_in, variable_out)`.
    pub fn update_matrix(&mut self, variable_in: HighsInt, variable_out: HighsInt) {
        use crate::simplex::simplex_timer::UPDATE_MATRIX_CLOCK;
        self.analysis_.simplex_timer_start(UPDATE_MATRIX_CLOCK, 0);
        self.ar_matrix_.update(variable_in, variable_out, &self.lp_.a_matrix_);
        self.analysis_.simplex_timer_stop(UPDATE_MATRIX_CLOCK, 0);
    }

    /// `computeInfeasibilitiesForReporting(algorithm, solve_phase)`.
    pub fn compute_infeasibilities_for_reporting(&mut self, algorithm: SimplexAlgorithm, solve_phase: HighsInt) {
        if algorithm == SimplexAlgorithm::Primal {
            self.compute_simplex_infeasible();
        } else {
            self.compute_simplex_primal_infeasible();
            if solve_phase == K_SOLVE_PHASE1 {
                self.compute_simplex_lp_dual_infeasible();
            } else {
                self.compute_simplex_dual_infeasible();
            }
        }
    }

    /// `computeSimplexInfeasible()`.
    pub fn compute_simplex_infeasible(&mut self) {
        self.compute_simplex_primal_infeasible();
        self.compute_simplex_dual_infeasible();
    }

    /// `computeSimplexPrimalInfeasible()`.
    pub fn compute_simplex_primal_infeasible(&mut self) {
        use crate::simplex::simplex_timer::COMPUTE_PR_IFS_CLOCK;
        self.analysis_.simplex_timer_start(COMPUTE_PR_IFS_CLOCK, 0);
        let tol = self.opt().primal_feasibility_tolerance;
        let info = &mut self.info_;
        let mut num: HighsInt = 0;
        let mut mx = 0.0;
        let mut sum = 0.0;
        let mut add = |value: f64, lower: f64, upper: f64| {
            let mut primal_infeasibility = 0.0;
            if value < lower - tol {
                primal_infeasibility = lower - value;
            } else if value > upper + tol {
                primal_infeasibility = value - upper;
            }
            if primal_infeasibility > 0.0 {
                if primal_infeasibility > tol {
                    num += 1;
                }
                mx = crate::cxx::max(primal_infeasibility, mx);
                sum += primal_infeasibility;
            }
        };
        for i in 0..u(self.lp_.num_col_ + self.lp_.num_row_) {
            if self.basis_.nonbasic_flag_[i] != 0 {
                add(info.work_value_[i], info.work_lower_[i], info.work_upper_[i]);
            }
        }
        for i in 0..u(self.lp_.num_row_) {
            add(info.base_value_[i], info.base_lower_[i], info.base_upper_[i]);
        }
        info.num_primal_infeasibilities = num;
        info.max_primal_infeasibility = mx;
        info.sum_primal_infeasibilities = sum;
        self.analysis_.simplex_timer_stop(COMPUTE_PR_IFS_CLOCK, 0);
    }

    /// `computeSimplexDualInfeasible()`.
    pub fn compute_simplex_dual_infeasible(&mut self) {
        use crate::simplex::simplex_timer::COMPUTE_DU_IFS_CLOCK;
        self.analysis_.simplex_timer_start(COMPUTE_DU_IFS_CLOCK, 0);
        let tol = self.opt().dual_feasibility_tolerance;
        let info = &mut self.info_;
        let mut num: HighsInt = 0;
        let mut mx = 0.0;
        let mut sum = 0.0;
        for i_col in 0..u(self.lp_.num_col_ + self.lp_.num_row_) {
            if self.basis_.nonbasic_flag_[i_col] == 0 {
                continue;
            }
            let dual = info.work_dual_[i_col];
            let lower = info.work_lower_[i_col];
            let upper = info.work_upper_[i_col];
            let dual_infeasibility = if highs_is_infinity(-lower) && highs_is_infinity(upper) {
                dual.abs()
            } else {
                (-(self.basis_.nonbasic_move_[i_col] as i32)) as f64 * dual
            };
            if dual_infeasibility > 0.0 {
                if dual_infeasibility >= tol {
                    num += 1;
                }
                mx = crate::cxx::max(dual_infeasibility, mx);
                sum += dual_infeasibility;
            }
        }
        info.num_dual_infeasibilities = num;
        info.max_dual_infeasibility = mx;
        info.sum_dual_infeasibilities = sum;
        self.analysis_.simplex_timer_stop(COMPUTE_DU_IFS_CLOCK, 0);
    }

    /// `computeSimplexLpDualInfeasible()`.
    pub fn compute_simplex_lp_dual_infeasible(&mut self) {
        let tol = self.opt().dual_feasibility_tolerance;
        let mut num: HighsInt = 0;
        let mut mx = 0.0;
        let mut sum = 0.0;
        let mut add = |dual: f64, lower: f64, upper: f64| {
            let dual_infeasibility = if highs_is_infinity(upper) {
                if highs_is_infinity(-lower) {
                    dual.abs()
                } else {
                    -dual
                }
            } else if highs_is_infinity(-lower) {
                dual
            } else {
                0.0
            };
            if dual_infeasibility > 0.0 {
                if dual_infeasibility >= tol {
                    num += 1;
                }
                mx = crate::cxx::max(dual_infeasibility, mx);
                sum += dual_infeasibility;
            }
        };
        for i_col in 0..u(self.lp_.num_col_) {
            if self.basis_.nonbasic_flag_[i_col] == 0 {
                continue;
            }
            add(self.info_.work_dual_[i_col], self.lp_.col_lower_[i_col], self.lp_.col_upper_[i_col]);
        }
        for i_row in 0..u(self.lp_.num_row_) {
            let i_var = u(self.lp_.num_col_) + i_row;
            if self.basis_.nonbasic_flag_[i_var] == 0 {
                continue;
            }
            add(-self.info_.work_dual_[i_var], self.lp_.row_lower_[i_row], self.lp_.row_upper_[i_row]);
        }
        self.analysis_.num_dual_phase_1_lp_dual_infeasibility = num;
        self.analysis_.max_dual_phase_1_lp_dual_infeasibility = mx;
        self.analysis_.sum_dual_phase_1_lp_dual_infeasibility = sum;
    }

    /// `invalidatePrimalMaxSumInfeasibilityRecord()`.
    pub fn invalidate_primal_max_sum_infeasibility_record(&mut self) {
        self.info_.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.info_.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    }

    /// `invalidatePrimalInfeasibilityRecord()`.
    pub fn invalidate_primal_infeasibility_record(&mut self) {
        self.info_.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.invalidate_primal_max_sum_infeasibility_record();
    }

    /// `invalidateDualMaxSumInfeasibilityRecord()`.
    pub fn invalidate_dual_max_sum_infeasibility_record(&mut self) {
        self.info_.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.info_.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
    }

    /// `invalidateDualInfeasibilityRecord()`.
    pub fn invalidate_dual_infeasibility_record(&mut self) {
        self.info_.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        self.invalidate_dual_max_sum_infeasibility_record();
    }
}

// ----------------------------------------------------------------------
// Bailout and return from solve

impl HEkk {
    /// `bailout()`. The callback is called once per iteration when active,
    /// as in the original; `iteration_trace` (port only) just before it.
    pub fn bailout(&mut self) -> bool {
        if self.solve_bailout_ {
            // Already decided (time or iteration limit, objective bound or
            // target): asserted in the original.
        } else {
            let (time_limit, iteration_limit, frequency) = {
                let o = self.opt();
                (o.time_limit, o.simplex_iteration_limit, o.simplex_callback_frequency)
            };
            if time_limit < K_HIGHS_INF && self.timer_.as_ref().expect("timer_").borrow().read(0) > time_limit {
                self.solve_bailout_ = true;
                self.model_status_ = HighsModelStatus::TimeLimit;
            } else if self.iteration_count_ >= iteration_limit {
                self.solve_bailout_ = true;
                self.model_status_ = HighsModelStatus::IterationLimit;
            } else {
                let callback = self.callback_.clone();
                if let Some(cb) = callback {
                    let active = {
                        let c = cb.borrow();
                        c.user_callback.is_some() && c.active[K_CALLBACK_SIMPLEX_INTERRUPT as usize]
                    };
                    if active
                        && self.iteration_count_ > self.info_.last_callback_iteration_count
                        && self.iteration_count_ % frequency == 0
                    {
                        if let Some(trace) = self.iteration_trace.clone() {
                            trace(self);
                        }
                        let interrupt = {
                            let mut c = cb.borrow_mut();
                            c.clear_highs_callback_output();
                            c.data_out.simplex_iteration_count = self.iteration_count_;
                            c.callback_action(K_CALLBACK_SIMPLEX_INTERRUPT, b"Simplex interrupt")
                        };
                        if interrupt {
                            self.log_dev(HighsLogType::Info, "User interrupt\n", &[]);
                            self.solve_bailout_ = true;
                            self.model_status_ = HighsModelStatus::Interrupt;
                        }
                        self.info_.last_callback_iteration_count = self.iteration_count_;
                    }
                }
            }
        }
        self.solve_bailout_
    }

    /// `returnFromEkkSolve(return_status)`.
    pub fn return_from_ekk_solve(&mut self, return_status: HighsStatus) -> HighsStatus {
        use crate::simplex::simplex_timer::SIMPLEX_TOTAL_CLOCK;
        if self.analysis_indeterminate_ != 0 && !self.solve_frame_indeterminate_ {
            // (Port only: the analysis keeps values that a nested solver
            // copied from members it had not set. Called from
            // solveLpSimplex, even the top-level solvers copy indeterminate
            // values into the analysis (solve_frame_indeterminate_): its
            // pivot data is then indeterminate whatever this records, and
            // callers must not read it.)
            crate::cxx::ub::note("H47: the analysis holds members a nested solver did not set");
        }
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_stop(SIMPLEX_TOTAL_CLOCK, 0);
        }
        if self.debug_solve_report_ {
            self.debug_reporting(1, crate::io::highs_io::K_HIGHS_LOG_DEV_LEVEL_DETAILED);
        }
        if self.time_report_ {
            self.time_reporting(1);
        }
        if self.analysis_.analyse_simplex_time {
            self.analysis_.report_simplex_timer();
        }
        let s = &mut self.simplex_stats_;
        s.valid = true;
        s.iteration_count += self.iteration_count_;
        s.last_invert_num_el = self.simplex_nla_.factor_.invert_num_el;
        s.last_factored_basis_num_el = self.simplex_nla_.factor_.basis_matrix_num_el;
        s.col_aq_density = self.analysis_.col_aq_density;
        s.row_ep_density = self.analysis_.row_ep_density;
        s.row_ap_density = self.analysis_.row_ap_density;
        s.row_dse_density = self.analysis_.row_dse_density;
        return_status
    }

    /// `returnFromSolve(return_status)`.
    pub fn return_from_solve(&mut self, return_status: HighsStatus) -> HighsStatus {
        self.called_return_from_solve_ = true;
        self.info_.valid_backtracking_basis_ = false;
        self.return_primal_solution_status_ = K_SOLUTION_STATUS_NONE as HighsInt;
        self.return_dual_solution_status_ = K_SOLUTION_STATUS_NONE as HighsInt;
        if return_status == HighsStatus::Error {
            return return_status;
        }
        if self.model_status_ != HighsModelStatus::Optimal {
            self.invalidate_primal_infeasibility_record();
            self.invalidate_dual_infeasibility_record();
        }
        match self.model_status_ {
            HighsModelStatus::Optimal => {
                self.return_primal_solution_status_ =
                    if self.info_.num_primal_infeasibilities != 0 { K_SOLUTION_STATUS_INFEASIBLE } else { K_SOLUTION_STATUS_FEASIBLE } as HighsInt;
                self.return_dual_solution_status_ =
                    if self.info_.num_dual_infeasibilities != 0 { K_SOLUTION_STATUS_INFEASIBLE } else { K_SOLUTION_STATUS_FEASIBLE } as HighsInt;
            }
            HighsModelStatus::Infeasible => {
                if self.exit_algorithm_ == SimplexAlgorithm::Primal {
                    self.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
                    self.compute_dual();
                }
                self.compute_simplex_infeasible();
            }
            HighsModelStatus::UnboundedOrInfeasible => {
                self.initialise_bound(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
                self.compute_primal();
                self.compute_simplex_infeasible();
            }
            HighsModelStatus::Unbounded => {
                self.compute_simplex_infeasible();
            }
            HighsModelStatus::ObjectiveBound
            | HighsModelStatus::ObjectiveTarget
            | HighsModelStatus::TimeLimit
            | HighsModelStatus::IterationLimit
            | HighsModelStatus::Interrupt
            | HighsModelStatus::Unknown => {
                self.initialise_bound(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
                self.initialise_nonbasic_value_and_move();
                self.compute_primal();
                self.initialise_cost(SimplexAlgorithm::Dual, K_SOLVE_PHASE2, false);
                self.compute_dual();
                self.compute_simplex_infeasible();
            }
            _ => {
                let status_string = crate::lp_data::highs_model_utils::util_model_status_to_string(self.model_status_);
                self.log_dev(
                    HighsLogType::Error,
                    "%s simplex solver returns status %s\n",
                    &[
                        Arg::S(if self.exit_algorithm_ == SimplexAlgorithm::Primal { b"primal" } else { b"dual" }),
                        Arg::S(status_string.as_bytes()),
                    ],
                );
                return HighsStatus::Error;
            }
        }
        self.zero_basic_duals();
        self.return_primal_solution_status_ =
            if self.info_.num_primal_infeasibilities == 0 { K_SOLUTION_STATUS_FEASIBLE } else { K_SOLUTION_STATUS_INFEASIBLE } as HighsInt;
        self.return_dual_solution_status_ =
            if self.info_.num_dual_infeasibilities == 0 { K_SOLUTION_STATUS_FEASIBLE } else { K_SOLUTION_STATUS_INFEASIBLE } as HighsInt;
        self.compute_primal_objective_value();
        if self.opt().log_dev_level.get() == 0 {
            let force = true;
            self.analysis_.user_invert_report(force);
        }
        return_status
    }
}

// ----------------------------------------------------------------------
// Condition, iterates, solve error, bad basis changes, infeasibility proof

impl HEkk {
    /// `computeBasisCondition(lp, exact, report)`.
    pub fn compute_basis_condition(&self, lp: &HighsLp, exact: bool, report: bool) -> f64 {
        use crate::cxx::max;
        let solver_num_row = lp.num_row_;
        let solver_num_col = lp.num_col_;
        let n = u(solver_num_row);
        let mut row_ep = HVector::default();
        row_ep.setup(solver_num_row);
        let a_start = &lp.a_matrix_.start_;
        let a_value = &lp.a_matrix_.value_;
        // The NLA's LP: the incumbent passed by Highs::getKappa after
        // solveLpSimplex or setNlaPointersForLpAndScale (nla_lp_incumbent_)
        let nla_lp: &HighsLp = if self.nla_lp_incumbent_ { lp } else { &self.lp_ };
        let ftran = |v: &mut HVector, d: f64| self.simplex_nla_.ftran(nla_lp, &self.basis_.basic_index_, v, d, None);
        let btran = |v: &mut HVector, d: f64| self.simplex_nla_.btran(nla_lp, &self.basis_.basic_index_, v, d, None);
        let mut exact_norm_binv = 0.0;
        if exact {
            for r_n in 0..solver_num_row {
                row_ep.clear();
                row_ep.index[u(row_ep.count)] = r_n;
                row_ep.array[u(r_n)] = 1.0;
                row_ep.count += 1;
                row_ep.pack_flag = false;
                ftran(&mut row_ep, 0.1);
                let mut c_norm = 0.0;
                for ix in 0..u(row_ep.count) {
                    c_norm += row_ep.array[u(row_ep.index[ix])].abs();
                }
                exact_norm_binv = max(c_norm, exact_norm_binv);
            }
        }
        let expected_density = 1.0;
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut z = vec![0.0; n];
        let mut w = vec![0.0; n];
        let mu = 1.0 / solver_num_row as f64;
        let mut norm_binv = 0.0;
        for v in x.iter_mut() {
            *v = mu;
        }
        row_ep.clear();
        for r_n in 0..n {
            let value = x[r_n];
            if value != 0.0 {
                row_ep.index[u(row_ep.count)] = r_n as HighsInt;
                row_ep.array[r_n] = value;
                row_ep.count += 1;
            }
        }
        for _ps_n in 1..=5 {
            row_ep.pack_flag = false;
            ftran(&mut row_ep, expected_density);
            for r_n in 0..n {
                y[r_n] = row_ep.array[r_n];
                w[r_n] = if y[r_n] > 0.0 {
                    1.0
                } else if y[r_n] < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            }
            row_ep.clear();
            for r_n in 0..n {
                let value = w[r_n];
                if value != 0.0 {
                    row_ep.index[u(row_ep.count)] = r_n as HighsInt;
                    row_ep.array[r_n] = value;
                    row_ep.count += 1;
                }
            }
            row_ep.pack_flag = false;
            btran(&mut row_ep, expected_density);
            let mut norm_z = 0.0;
            let mut ztx = 0.0;
            norm_binv = 0.0;
            let mut argmax_z: HighsInt = -1;
            for r_n in 0..n {
                z[r_n] = row_ep.array[r_n];
                let abs_z_v = z[r_n].abs();
                if abs_z_v > norm_z {
                    norm_z = abs_z_v;
                    argmax_z = r_n as HighsInt;
                }
                ztx += z[r_n] * x[r_n];
                norm_binv += y[r_n].abs();
            }
            if norm_z <= ztx {
                break;
            }
            for v in x.iter_mut() {
                *v = 0.0;
            }
            row_ep.clear();
            row_ep.count = 1;
            row_ep.index[0] = argmax_z;
            row_ep.array[u(argmax_z)] = 1.0;
            x[u(argmax_z)] = 1.0;
        }
        let mut norm_b = 0.0;
        for r_n in 0..n {
            let vr_n = self.basis_.basic_index_[r_n];
            let mut c_norm = 0.0;
            if vr_n < solver_num_col {
                for el_n in a_start[u(vr_n)]..a_start[u(vr_n) + 1] {
                    c_norm += a_value[u(el_n)].abs();
                }
            } else {
                c_norm += 1.0;
            }
            norm_b = max(c_norm, norm_b);
        }
        let cond_b = norm_binv * norm_b;
        let exact_cond_b = exact_norm_binv * norm_b;
        if exact {
            if report {
                self.log_user(
                    HighsLogType::Info,
                    "HEkk::computeBasisCondition: grep_kappa model,||B||_1,approx ||B^{-1}||_1,approx_kappa,||B^{-1}||_1,kappa = ,%s,%g,%g,%g,%g,%g\n",
                    &[Arg::S(&lp.model_name_), Arg::F(norm_b), Arg::F(norm_binv), Arg::F(cond_b), Arg::F(exact_norm_binv), Arg::F(exact_cond_b)],
                );
            }
            return exact_cond_b;
        }
        cond_b
    }

    /// `initialiseAnalysis()`.
    pub fn initialise_analysis(&mut self) {
        let options = self.options_.clone().expect("options_");
        let o = options.borrow();
        self.analysis_.setup(&self.lp_name_, &self.lp_, &o, self.iteration_count_);
    }

    /// `rebuildReason(rebuild_reason)`. (`kRebuildReasonForceRefactor` is
    /// "Unidentified", asserted against in the original.)
    pub fn rebuild_reason(&self, rebuild_reason: HighsInt) -> &'static str {
        match rebuild_reason {
            K_REBUILD_REASON_CLEANUP => "Perturbation cleanup",
            K_REBUILD_REASON_NO => "No reason",
            K_REBUILD_REASON_UPDATE_LIMIT_REACHED => "Update limit reached",
            K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT => "Synthetic clock",
            K_REBUILD_REASON_POSSIBLY_OPTIMAL => "Possibly optimal",
            K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE => "Possibly phase 1 feasible",
            K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED => "Possibly primal unbounded",
            K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED => "Possibly dual unbounded",
            K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS => "Possibly singular basis",
            K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX => "Primal infeasible in primal simplex",
            K_REBUILD_REASON_CHOOSE_COLUMN_FAIL => "Choose column failure",
            K_REBUILD_REASON_EXCESSIVE_PRIMAL_VALUE => "Excessive primal value",
            _ => "Unidentified",
        }
    }

    /// `putIterate()`.
    pub fn put_iterate(&mut self) {
        self.simplex_nla_.put_invert();
        self.simplex_nla_.simplex_iterate_.basis_ = self.basis_.clone();
        if self.status_.has_dual_steepest_edge_weights {
            self.simplex_nla_.simplex_iterate_.dual_edge_weight_ = self.dual_edge_weight_.clone();
        } else {
            self.simplex_nla_.simplex_iterate_.dual_edge_weight_.clear();
        }
    }

    /// `getIterate()`.
    pub fn get_iterate(&mut self) -> HighsStatus {
        if !self.simplex_nla_.simplex_iterate_.valid_ {
            return HighsStatus::Error;
        }
        self.simplex_nla_.get_invert();
        self.node_factor_error = None;
        self.exact_node_values = false;
        self.basis_ = self.simplex_nla_.simplex_iterate_.basis_.clone();
        if !self.simplex_nla_.simplex_iterate_.dual_edge_weight_.is_empty() {
            self.dual_edge_weight_ = self.simplex_nla_.simplex_iterate_.dual_edge_weight_.clone();
        } else {
            self.status_.has_dual_steepest_edge_weights = false;
        }
        self.status_.has_invert = true;
        HighsStatus::Ok
    }

    /// `factorSolveError()`. Domain: `num_row > 0` (asserted).
    pub fn factor_solve_error(&mut self) -> f64 {
        use crate::cxx::{max, min};
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        let reuse = self.node_reoptimization;
        let (mut ftran_rhs, (mut btran_rhs, mut btran_scattered_rhs)) = if reuse {
            (std::mem::take(&mut self.rhs_workspace), std::mem::take(&mut self.factor_check_workspace))
        } else {
            Default::default()
        };
        btran_rhs.reset_rhs(num_row);
        ftran_rhs.reset_rhs(num_row);
        let ideal_solution_num_nz: HighsInt = 50;
        let solution_num_nz = min(ideal_solution_num_nz, (num_row + 1) / 2);
        // This probe draws the same vector for every factor of this size.
        let (values, indices) = if let Some((rows, values, indices)) =
            self.factor_check_sample.as_ref().filter(|(rows, _, _)| reuse && *rows == num_row)
        {
            debug_assert_eq!(*rows, num_row);
            (*values, *indices)
        } else {
            let mut random = HighsRandom::new(1);
            let mut values = [0.0; 50];
            let mut indices = [0; 50];
            ftran_rhs.cwork[..u(num_row)].fill(0);
            for (index, sample) in indices[..u(solution_num_nz)].iter_mut()
                .zip(&mut values[..u(solution_num_nz)])
            {
                let mut row = random.integer_sup(num_row);
                while ftran_rhs.cwork[u(row)] != 0 {
                    row = random.integer_sup(num_row);
                }
                *index = row;
                *sample = random.fraction();
                ftran_rhs.cwork[u(row)] = 1;
            }
            for &row in &indices[..u(solution_num_nz)] {
                ftran_rhs.cwork[u(row)] = 0;
            }
            if reuse {
                self.factor_check_sample = Some((num_row, values, indices));
            }
            (values, indices)
        };
        let solution_value = &values[..u(solution_num_nz)];
        let solution_index = &indices[..u(solution_num_nz)];
        for (&row, &value) in solution_index.iter().zip(solution_value) {
            let column = self.basis_.basic_index_[u(row)];
            self.lp_.a_matrix_.collect_aj(&mut ftran_rhs, column, value);
        }
        btran_rhs.clear();
        btran_scattered_rhs.resize(u(num_col + num_row), 0.0);
        btran_scattered_rhs.fill(0.0);
        for ix in 0..solution_value.len() {
            let i_row = solution_index[ix];
            let ar = &self.ar_matrix_;
            for i_el in ar.p_end_[u(i_row)]..ar.start_[u(i_row) + 1] {
                let i_col = ar.index_[u(i_el)];
                btran_scattered_rhs[u(i_col)] += ar.value_[u(i_el)] * solution_value[ix];
            }
            let i_col = num_col + i_row;
            if self.basis_.nonbasic_flag_[u(i_col)] == 0 {
                btran_scattered_rhs[u(i_col)] = solution_value[ix];
            }
        }
        for i_row in 0..num_row {
            let i_col = self.basis_.basic_index_[u(i_row)];
            if btran_scattered_rhs[u(i_col)] == 0.0 {
                continue;
            }
            btran_rhs.array[u(i_row)] = btran_scattered_rhs[u(i_col)];
            btran_rhs.index[u(btran_rhs.count)] = i_row;
            btran_rhs.count += 1;
        }
        let expected_density = solution_num_nz as f64 * self.info_.col_aq_density;
        self.ftran(&mut ftran_rhs, expected_density);
        self.btran(&mut btran_rhs, expected_density);
        let mut ftran_solution_error = 0.0;
        for ix in 0..solution_value.len() {
            ftran_solution_error = max((ftran_rhs.array[u(solution_index[ix])] - solution_value[ix]).abs(), ftran_solution_error);
        }
        let mut btran_solution_error = 0.0;
        for ix in 0..solution_value.len() {
            btran_solution_error = max((btran_rhs.array[u(solution_index[ix])] - solution_value[ix]).abs(), btran_solution_error);
        }
        if reuse {
            self.rhs_workspace = ftran_rhs;
            self.factor_check_workspace = (btran_rhs, btran_scattered_rhs);
        }
        max(ftran_solution_error, btran_solution_error)
    }

    /// `clearBadBasisChange(reason)`.
    pub fn clear_bad_basis_change(&mut self, reason: BadBasisChangeReason) {
        if reason == BadBasisChangeReason::All {
            self.bad_basis_change_.clear();
        } else {
            self.bad_basis_change_.retain(|record| record.reason != reason);
        }
    }

    /// `updateBadBasisChange(col_aq, theta_primal)`.
    pub fn update_bad_basis_change(&mut self, col_aq: &HVector, theta_primal: f64) {
        if !self.bad_basis_change_.is_empty() {
            let tol = self.opt().primal_feasibility_tolerance;
            self.bad_basis_change_.retain(|record| !((col_aq.array[u(record.row_out)] * theta_primal).abs() >= tol));
        }
    }

    /// `addBadBasisChange(row_out, variable_out, variable_in, reason, taboo)`.
    pub fn add_bad_basis_change(
        &mut self,
        row_out: HighsInt,
        variable_out: HighsInt,
        variable_in: HighsInt,
        reason: BadBasisChangeReason,
        taboo: bool,
    ) -> HighsInt {
        let mut bad_basis_change_num: HighsInt = -1;
        for (ix, record) in self.bad_basis_change_.iter().enumerate() {
            if record.row_out == row_out && record.variable_out == variable_out && record.variable_in == variable_in && record.reason == reason {
                bad_basis_change_num = ix as HighsInt;
                break;
            }
        }
        if bad_basis_change_num < 0 {
            self.bad_basis_change_.push(HighsSimplexBadBasisChangeRecord {
                taboo,
                row_out,
                variable_out,
                variable_in,
                reason,
                save_value: 0.0,
            });
            bad_basis_change_num = self.bad_basis_change_.len() as HighsInt - 1;
        } else {
            self.bad_basis_change_[u(bad_basis_change_num)].taboo = taboo;
        }
        bad_basis_change_num
    }

    /// `clearBadBasisChangeTabooFlag()`.
    pub fn clear_bad_basis_change_taboo_flag(&mut self) {
        for change in self.bad_basis_change_.iter_mut() {
            change.taboo = false;
        }
    }

    /// `tabooBadBasisChange()`.
    pub fn taboo_bad_basis_change(&self) -> bool {
        self.bad_basis_change_.iter().any(|c| c.taboo)
    }

    /// `applyTabooRowOut(values, overwrite_with)`.
    pub fn apply_taboo_row_out(&mut self, values: &mut [f64], overwrite_with: f64) {
        for change in self.bad_basis_change_.iter_mut() {
            if change.taboo {
                let i_row = u(change.row_out);
                change.save_value = values[i_row];
                values[i_row] = overwrite_with;
            }
        }
    }

    /// `unapplyTabooRowOut(values)`.
    pub fn unapply_taboo_row_out(&self, values: &mut [f64]) {
        for change in self.bad_basis_change_.iter().rev() {
            if change.taboo {
                values[u(change.row_out)] = change.save_value;
            }
        }
    }

    /// `applyTabooVariableIn(values, overwrite_with)`.
    pub fn apply_taboo_variable_in(&mut self, values: &mut [f64], overwrite_with: f64) {
        for change in self.bad_basis_change_.iter_mut() {
            if change.taboo {
                let i_col = u(change.variable_in);
                change.save_value = values[i_col];
                values[i_col] = overwrite_with;
            }
        }
    }

    /// `unapplyTabooVariableIn(values)`.
    pub fn unapply_taboo_variable_in(&self, values: &mut [f64]) {
        for change in self.bad_basis_change_.iter().rev() {
            if change.taboo {
                values[u(change.variable_in)] = change.save_value;
            }
        }
    }

    /// `logicalBasis()`.
    pub fn logical_basis(&self) -> bool {
        (0..u(self.lp_.num_row_)).all(|i_row| self.basis_.basic_index_[i_row] >= self.lp_.num_col_)
    }

    /// `proofOfPrimalInfeasibility()`: from the dual ray record.
    pub fn proof_of_primal_infeasibility(&mut self) -> bool {
        let move_out = self.dual_ray_record_.sign;
        let row_out = self.dual_ray_record_.index;
        let mut row_ep = HVector::default();
        row_ep.setup(self.lp_.num_row_);
        self.unit_btran(row_out, &mut row_ep);
        self.proof_of_primal_infeasibility_with(&mut row_ep, move_out, row_out)
    }

    /// `proofOfPrimalInfeasibility(row_ep, move_out, row_out)`. The debug
    /// reports run under `debug_iteration_report_`;
    /// `use_iterative_refinement` and `local_report` are constant false.
    pub fn proof_of_primal_infeasibility_with(&mut self, row_ep: &mut HVector, move_out: HighsInt, _row_out: HighsInt) -> bool {
        use crate::cxx::printf::printf;
        use crate::util::highs_cdouble::HighsCDouble;
        let debug_product_report = crate::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF;
        let debug_proof_report_on = true;
        let mut debug_rows_report = false;
        let mut debug_proof_report = false;
        if self.debug_iteration_report_ {
            debug_rows_report = debug_proof_report_on;
            debug_proof_report = debug_proof_report_on;
        }
        let (small_matrix_value, primal_feasibility_tolerance) = {
            let o = self.opt();
            (o.small_matrix_value, o.primal_feasibility_tolerance)
        };
        let use_row_wise_matrix = self.status_.has_ar_matrix;
        let row_ep_scale = 0.0;
        let mut proof_lower = HighsCDouble::from(0.0);
        let max_num_basic_proof_report: HighsInt = 25;
        let max_num_zeroed_report: HighsInt = 25;
        let mut zeroed = [(0 as HighsInt, 0.0f64); 3];
        let mut report_zeroed = |which: usize, i_row: HighsInt, row_ep_value: f64, why: &str| {
            let abs_row_ep_value = row_ep_value.abs();
            let (num, max_value) = &mut zeroed[which];
            if *num < max_num_zeroed_report && *max_value < abs_row_ep_value {
                printf(
                    &format!("Zeroed row_ep.array[%6d] = %11.4g due to {why}\n"),
                    &[Arg::I(i_row as i32 as i64), Arg::F(row_ep_value)],
                );
                *num += 1;
                *max_value = abs_row_ep_value;
            }
        };
        for ix in 0..u(row_ep.count.max(0)) {
            let i_row = row_ep.index[ix];
            let row_ep_value = row_ep.array[u(i_row)];
            if (row_ep_value * self.get_max_abs_row_value(i_row)).abs() <= small_matrix_value {
                if debug_proof_report {
                    report_zeroed(0, i_row, row_ep_value, "being small in contribution");
                }
                row_ep.array[u(i_row)] = 0.0;
                continue;
            }
            row_ep.array[u(i_row)] *= move_out as f64;
            let row_bound;
            if row_ep.array[u(i_row)] > 0.0 {
                row_bound = self.lp_.row_lower_[u(i_row)];
                if highs_is_infinity(-row_bound) {
                    if debug_proof_report {
                        report_zeroed(1, i_row, row_ep_value, "infinite lower bound");
                    }
                    row_ep.array[u(i_row)] = 0.0;
                    continue;
                }
            } else {
                row_bound = self.lp_.row_upper_[u(i_row)];
                if highs_is_infinity(row_bound) {
                    if debug_proof_report {
                        report_zeroed(2, i_row, row_ep_value, "infinite upper bound");
                    }
                    row_ep.array[u(i_row)] = 0.0;
                    continue;
                }
            }
            proof_lower += row_ep.array[u(i_row)] * row_bound;
        }
        self.proof_value_.clear();
        self.proof_index_.clear();
        {
            let (pv, pi) = (&mut self.proof_value_, &mut self.proof_index_);
            if use_row_wise_matrix {
                self.ar_matrix_.product_transpose_quad_sparse(pv, pi, row_ep, debug_product_report);
            } else {
                self.lp_.a_matrix_.product_transpose_quad_sparse(pv, pi, row_ep, debug_product_report);
            }
        }
        let proof_num_nz = self.proof_index_.len();
        if debug_rows_report {
            self.simplex_nla_.report_array(&self.lp_, "Row e_p", self.lp_.num_col_, row_ep, true);
            self.simplex_nla_.report_vector(&self.lp_, "Proof", proof_num_nz as HighsInt, &self.proof_value_, &self.proof_index_, true);
        }
        if debug_proof_report {
            printf(
                "HEkk::proofOfPrimalInfeasibility row_ep.count = %d; proof_num_nz = %d; row_ep_scale = %g\n",
                &[Arg::I(row_ep.count as i32 as i64), Arg::I(proof_num_nz as i32 as i64), Arg::F(row_ep_scale)],
            );
            let mut num_basic_proof_report: HighsInt = 0;
            let mut max_basic_proof_value = 0.0;
            for i in 0..proof_num_nz {
                let i_col = self.proof_index_[i];
                let value = self.proof_value_[i];
                let abs_value = value.abs();
                if self.basis_.nonbasic_flag_[u(i_col)] == 0
                    && max_basic_proof_value < abs_value
                    && num_basic_proof_report < max_num_basic_proof_report
                {
                    printf(
                        "Proof entry %6d (Column %6d) is basic with value %11.4g\n",
                        &[Arg::I(i as i32 as i64), Arg::I(i_col as i32 as i64), Arg::F(value)],
                    );
                    max_basic_proof_value = abs_value;
                    num_basic_proof_report += 1;
                }
            }
        }
        let mut implied_upper = HighsCDouble::from(0.0);
        let mut sum_inf = HighsCDouble::from(0.0);
        for i in 0..proof_num_nz {
            let i_col = u(self.proof_index_[i]);
            let value = self.proof_value_[i];
            if value > 0.0 {
                if highs_is_infinity(self.lp_.col_upper_[i_col]) {
                    sum_inf += value;
                    if sum_inf > small_matrix_value {
                        break;
                    }
                    continue;
                }
                implied_upper += value * self.lp_.col_upper_[i_col];
            } else {
                if highs_is_infinity(-self.lp_.col_lower_[i_col]) {
                    sum_inf += -value;
                    if sum_inf > small_matrix_value {
                        break;
                    }
                    continue;
                }
                implied_upper += value * self.lp_.col_lower_[i_col];
            }
        }
        let infinite_implied_upper = sum_inf > small_matrix_value;
        let gap = f64::from(proof_lower - implied_upper);
        let gap_ok = gap > primal_feasibility_tolerance;
        let proof_of_primal_infeasibility = !infinite_implied_upper && gap_ok;
        if debug_proof_report {
            printf(
                "HEkk::proofOfPrimalInfeasibility has %sfinite implied upper bound",
                &[Arg::S(if infinite_implied_upper { b"in" } else { b"" })],
            );
            if !infinite_implied_upper {
                printf(" and gap = %g", &[Arg::F(gap)]);
            }
            printf(" so proof is %s\n", &[Arg::S(if proof_of_primal_infeasibility { b"true" } else { b"false" })]);
        }
        proof_of_primal_infeasibility
    }

    /// `getValueScale(count, value)`.
    pub fn get_value_scale(&self, count: HighsInt, value: &[f64]) -> f64 {
        if count <= 0 {
            return 1.0;
        }
        let mut max_abs_value = 0.0;
        for ix in 0..u(count) {
            max_abs_value = crate::cxx::max(value[ix].abs(), max_abs_value);
        }
        crate::util::highs_utils::nearest_power_of_two_scale(max_abs_value)
    }

    /// `getMaxAbsRowValue(row)`.
    pub fn get_max_abs_row_value(&mut self, row: HighsInt) -> f64 {
        if !self.status_.has_ar_matrix {
            self.initialise_partitioned_rowwise_matrix();
        }
        let mut val = -1.0;
        for i in self.ar_matrix_.start_[u(row)]..self.ar_matrix_.start_[u(row) + 1] {
            val = crate::cxx::max(val, self.ar_matrix_.value_[u(i)].abs());
        }
        val
    }

    /// `unitBtranIterativeRefinement(row_out, row_ep)`. (Its reports are
    /// switched off by a constant.)
    pub fn unit_btran_iterative_refinement(&mut self, row_out: HighsInt, row_ep: &mut HVector) {
        let num_row = self.lp_.num_row_;
        let mut residual = HVector::default();
        let mut residual_norm = 0.0;
        let expected_density = 1.0;
        residual.setup(num_row);
        self.unit_btran_residual(row_out, row_ep, &mut residual, &mut residual_norm);
        if residual_norm == 0.0 {
            return;
        }
        let residual_scale = crate::util::highs_utils::nearest_power_of_two_scale(residual_norm);
        for i_el in 0..u(residual.count.max(0)) {
            let i = u(residual.index[i_el]);
            residual.array[i] *= residual_scale;
        }
        self.btran(&mut residual, expected_density);
        row_ep.count = 0;
        let mut correction_norm = 0.0;
        for i_row in 0..u(num_row) {
            if residual.array[i_row] != 0.0 {
                let correction_value = residual.array[i_row] / residual_scale;
                correction_norm = crate::cxx::max(correction_value.abs(), correction_norm);
                row_ep.array[i_row] -= correction_value;
            }
            if row_ep.array[i_row].abs() < K_HIGHS_TINY {
                row_ep.array[i_row] = 0.0;
            } else {
                row_ep.index[u(row_ep.count)] = i_row as HighsInt;
                row_ep.count += 1;
            }
        }
        let _ = correction_norm;
    }

    /// `unitBtranResidual(row_out, row_ep, residual, residual_norm)`.
    pub fn unit_btran_residual(&self, row_out: HighsInt, row_ep: &HVector, residual: &mut HVector, residual_norm: &mut f64) {
        use crate::util::highs_cdouble::HighsCDouble;
        let lp = &self.lp_;
        let mut quad_residual = vec![HighsCDouble::from(0.0); u(lp.num_row_)];
        quad_residual[u(row_out)] = HighsCDouble::from(-1.0);
        for i_row in 0..u(lp.num_row_) {
            let i_var = self.basis_.basic_index_[i_row];
            let mut value = quad_residual[i_row];
            if i_var < lp.num_col_ {
                for i_el in lp.a_matrix_.start_[u(i_var)]..lp.a_matrix_.start_[u(i_var) + 1] {
                    value += lp.a_matrix_.value_[u(i_el)] * row_ep.array[u(lp.a_matrix_.index_[u(i_el)])];
                }
            } else {
                value += row_ep.array[u(i_var - lp.num_col_)];
            }
            quad_residual[i_row] = value;
        }
        residual.clear();
        residual.pack_flag = false;
        *residual_norm = 0.0;
        for i_row in 0..u(lp.num_row_) {
            let value = f64::from(quad_residual[i_row]);
            if value != 0.0 {
                residual.array[i_row] = value;
                residual.index[u(residual.count)] = i_row as HighsInt;
                residual.count += 1;
            }
            *residual_norm = crate::cxx::max(residual.array[i_row].abs(), *residual_norm);
        }
    }
}

impl HighsSimplexStats {
    /// `report(file, message)`.
    pub fn report(&self, file: &crate::io::highs_io::LogStream, message: &str) {
        use crate::cxx::printf::format_bytes;
        let w = |fmt: &str, args: &[Arg]| file.write_all(&format_bytes(fmt, args));
        w("\nSimplex stats: %s\n", &[Arg::S(message.as_bytes())]);
        w("   valid                      = %d\n", &[Arg::I(self.valid as i64)]);
        w("   iteration_count            = %d\n", &[Arg::I(self.iteration_count as i32 as i64)]);
        w("   num_invert                 = %d\n", &[Arg::I(self.num_invert as i32 as i64)]);
        w("   last_invert_num_el         = %d\n", &[Arg::I(self.last_invert_num_el as i32 as i64)]);
        w("   last_factored_basis_num_el = %d\n", &[Arg::I(self.last_factored_basis_num_el as i32 as i64)]);
        w("   col_aq_density             = %g\n", &[Arg::F(self.col_aq_density)]);
        w("   row_ep_density             = %g\n", &[Arg::F(self.row_ep_density)]);
        w("   row_ap_density             = %g\n", &[Arg::F(self.row_ap_density)]);
        w("   row_DSE_density            = %g\n", &[Arg::F(self.row_dse_density)]);
    }
}

// ----------------------------------------------------------------------
// Dualize, undualize, permute (HEkk.cpp lines 386-1003)

impl HEkk {
    /// `setNlaPointersForTrans(lp)`.
    pub fn set_nla_pointers_for_trans(&mut self, lp: &HighsLp) {
        self.simplex_nla_.set_lp_and_scale_pointers(lp);
        self.nla_lp_incumbent_ = false;
    }

    /// `reportSimplexStats(file, message)` (in HEkk.h).
    pub fn report_simplex_stats(&self, file: &crate::io::highs_io::LogStream, message: &str) {
        self.simplex_stats_.report(file, message);
    }

    /// `dualize()`: replace `lp_` by its simple dual.
    pub fn dualize(&mut self) -> HighsStatus {
        use crate::lp_data::hconst::ObjSense;
        use crate::lp_data::hconst::MatrixFormat;
        self.original_num_col_ = self.lp_.num_col_;
        self.original_num_row_ = self.lp_.num_row_;
        self.original_num_nz_ = self.lp_.num_nz();
        self.original_offset_ = self.lp_.offset_;
        self.original_col_cost_ = self.lp_.col_cost_.clone();
        self.original_col_lower_ = self.lp_.col_lower_.clone();
        self.original_col_upper_ = self.lp_.col_upper_.clone();
        self.original_row_lower_ = self.lp_.row_lower_.clone();
        self.original_row_upper_ = self.lp_.row_upper_.clone();
        self.lp_.col_cost_.clear();
        self.lp_.col_lower_.clear();
        self.lp_.col_upper_.clear();
        self.lp_.row_lower_.clear();
        self.lp_.row_upper_.clear();
        let mut dual_matrix = self.lp_.a_matrix_.clone();
        dual_matrix.num_row_ = self.original_num_col_;
        dual_matrix.num_col_ = self.original_num_row_;
        dual_matrix.format_ = MatrixFormat::Rowwise;
        let mut primal_bound_value: Vec<f64> = Vec::new();
        let mut primal_bound_index: Vec<HighsInt> = Vec::new();
        let inf = K_HIGHS_INF;
        for i_col in 0..self.original_num_col_ {
            let cost = self.original_col_cost_[u(i_col)];
            let lower = self.original_col_lower_[u(i_col)];
            let upper = self.original_col_upper_[u(i_col)];
            let primal_bound;
            let row_lower;
            let row_upper;
            if lower == upper {
                primal_bound = lower;
                row_lower = -inf;
                row_upper = inf;
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    primal_bound = lower;
                    row_lower = -inf;
                    row_upper = cost;
                    self.upper_bound_col_.push(i_col);
                } else {
                    primal_bound = lower;
                    row_lower = -inf;
                    row_upper = cost;
                }
            } else if !highs_is_infinity(upper) {
                primal_bound = upper;
                row_lower = cost;
                row_upper = inf;
            } else {
                primal_bound = 0.0;
                row_lower = cost;
                row_upper = cost;
            }
            self.lp_.row_lower_.push(row_lower);
            self.lp_.row_upper_.push(row_upper);
            if primal_bound != 0.0 {
                primal_bound_value.push(primal_bound);
                primal_bound_index.push(i_col);
            }
        }
        for i_row in 0..self.original_num_row_ {
            let lower = self.original_row_lower_[u(i_row)];
            let upper = self.original_row_upper_[u(i_row)];
            let col_cost;
            let col_lower;
            let col_upper;
            if lower == upper {
                col_cost = lower;
                col_lower = -inf;
                col_upper = inf;
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    col_cost = lower;
                    col_lower = 0.0;
                    col_upper = inf;
                    self.upper_bound_row_.push(i_row);
                } else {
                    col_cost = lower;
                    col_lower = 0.0;
                    col_upper = inf;
                }
            } else if !highs_is_infinity(upper) {
                col_cost = upper;
                col_lower = -inf;
                col_upper = 0.0;
            } else {
                col_cost = 0.0;
                col_lower = 0.0;
                col_upper = 0.0;
            }
            self.lp_.col_cost_.push(col_cost);
            self.lp_.col_lower_.push(col_lower);
            self.lp_.col_upper_.push(col_upper);
        }
        let start = self.lp_.a_matrix_.start_.clone();
        let index = self.lp_.a_matrix_.index_.clone();
        let value = self.lp_.a_matrix_.value_.clone();
        let mut extra_columns = HighsSparseMatrix::default();
        extra_columns.ensure_colwise();
        extra_columns.num_row_ = self.original_num_col_;
        let num_upper_bound_col = self.upper_bound_col_.len() as HighsInt;
        let num_upper_bound_row = self.upper_bound_row_.len() as HighsInt;
        let one = 1.0;
        for ix in 0..u(num_upper_bound_col) {
            let i_col = self.upper_bound_col_[ix];
            let upper = self.original_col_upper_[u(i_col)];
            extra_columns.add_vec(1, &[i_col], &[one], 1.0);
            self.lp_.col_cost_.push(upper);
            self.lp_.col_lower_.push(-inf);
            self.lp_.col_upper_.push(0.0);
        }
        if num_upper_bound_row != 0 {
            let dummy_row = num_upper_bound_row;
            let mut indirection = vec![dummy_row; u(self.original_num_row_)];
            let mut count = vec![0 as HighsInt; u(num_upper_bound_row + 1)];
            let mut extra_i_row: HighsInt = 0;
            for ix in 0..u(num_upper_bound_row) {
                let i_row = self.upper_bound_row_[ix];
                indirection[u(i_row)] = extra_i_row;
                extra_i_row += 1;
                let upper = self.original_row_upper_[u(i_row)];
                self.lp_.col_cost_.push(upper);
                self.lp_.col_lower_.push(-inf);
                self.lp_.col_upper_.push(0.0);
            }
            for i_el in 0..u(self.original_num_nz_) {
                count[u(indirection[u(index[i_el])])] += 1;
            }
            extra_columns.start_.resize(u(num_upper_bound_col + num_upper_bound_row + 1), 0);
            for i_row in 0..u(num_upper_bound_row) {
                let b = u(num_upper_bound_col) + i_row;
                extra_columns.start_[b + 1] = extra_columns.start_[b] + count[i_row];
                count[i_row] = extra_columns.start_[b];
            }
            let extra_columns_num_nz = extra_columns.start_[u(num_upper_bound_col + num_upper_bound_row)];
            extra_columns.index_.resize(u(extra_columns_num_nz), 0);
            extra_columns.value_.resize(u(extra_columns_num_nz), 0.0);
            for i_col in 0..self.original_num_col_ {
                for i_el in start[u(i_col)]..start[u(i_col) + 1] {
                    let i_row = indirection[u(index[u(i_el)])];
                    if i_row < num_upper_bound_row {
                        let extra_columns_i_el = u(count[u(i_row)]);
                        extra_columns.index_[extra_columns_i_el] = i_col;
                        extra_columns.value_[extra_columns_i_el] = value[u(i_el)];
                        count[u(i_row)] += 1;
                    }
                }
            }
            extra_columns.num_col_ += num_upper_bound_row;
        }
        let mut delta_offset = 0.0;
        for ix in 0..primal_bound_index.len() {
            let i_col = primal_bound_index[ix];
            let multiplier = primal_bound_value[ix];
            delta_offset += multiplier * self.original_col_cost_[u(i_col)];
            for i_el in start[u(i_col)]..start[u(i_col) + 1] {
                self.lp_.col_cost_[u(index[u(i_el)])] -= multiplier * value[u(i_el)];
            }
        }
        if extra_columns.num_col_ != 0 {
            let mut primal_bound = vec![0.0; u(self.original_num_col_)];
            for ix in 0..primal_bound_index.len() {
                primal_bound[u(primal_bound_index[ix])] = primal_bound_value[ix];
            }
            for i_col in 0..extra_columns.num_col_ {
                let k = u(self.original_num_row_ + i_col);
                let mut cost = self.lp_.col_cost_[k];
                for i_el in extra_columns.start_[u(i_col)]..extra_columns.start_[u(i_col) + 1] {
                    cost -= primal_bound[u(extra_columns.index_[u(i_el)])] * extra_columns.value_[u(i_el)];
                }
                self.lp_.col_cost_[k] = cost;
            }
        }
        self.lp_.offset_ += delta_offset;
        self.lp_.a_matrix_ = dual_matrix.get_colwise();
        self.lp_.a_matrix_.add_cols(&extra_columns, None);
        let dual_num_col = self.original_num_row_ + num_upper_bound_col + num_upper_bound_row;
        let dual_num_row = self.original_num_col_;
        // ignore_scaling is constant true: the scale factors are not flipped.
        self.lp_.sense_ = if self.lp_.sense_ == ObjSense::Minimize { ObjSense::Maximize } else { ObjSense::Minimize };
        self.lp_.num_col_ = dual_num_col;
        self.lp_.num_row_ = dual_num_row;
        self.status_.is_dualized = true;
        self.status_.has_basis = false;
        self.status_.has_ar_matrix = false;
        self.status_.has_nla = false;
        let d = |v: HighsInt| Arg::I(v as i32 as i64);
        self.log_user(HighsLogType::Info, "Solving dual LP with %d columns", &[d(dual_num_col)]);
        if num_upper_bound_col + num_upper_bound_row != 0 {
            // `(int)dual_num_col - original_num_row_` is a HighsInt passed for
            // %d: in 64-bit builds the low 32 bits are read (as here).
            self.log_user(HighsLogType::Info, " [%d extra from", &[d(dual_num_col - self.original_num_row_)]);
            if num_upper_bound_col != 0 {
                self.log_user(HighsLogType::Info, " %d boxed variable(s)", &[d(num_upper_bound_col)]);
            }
            if num_upper_bound_col != 0 && num_upper_bound_row != 0 {
                self.log_user(HighsLogType::Info, " and", &[]);
            }
            if num_upper_bound_row != 0 {
                self.log_user(HighsLogType::Info, " %d boxed constraint(s)", &[d(num_upper_bound_row)]);
            }
            self.log_user(HighsLogType::Info, "]", &[]);
        }
        self.log_user(HighsLogType::Info, " and %d rows\n", &[d(dual_num_row)]);
        HighsStatus::Ok
    }

    /// `undualize()`: the basis and LP of the primal from those of its
    /// dual, then a primal solve from that basis. Port: the first part is
    /// `undualize_basis_and_lp`, gated on its own; `solve` is stage 7d.
    pub fn undualize(&mut self) -> HighsStatus {
        if !self.status_.is_dualized {
            return HighsStatus::Ok;
        }
        self.undualize_basis_and_lp();
        let mut primal_solve_iteration_count = -self.iteration_count_;
        let return_status = self.solve(false);
        primal_solve_iteration_count += self.iteration_count_;
        let model_name = self.lp_.model_name_.clone();
        self.log_user(
            HighsLogType::Info,
            "Solving the primal LP (%s) using the optimal basis of its dual required %d simplex iterations\n",
            &[Arg::S(&model_name), Arg::I(primal_solve_iteration_count as i32 as i64)],
        );
        return_status
    }

    /// Port only: `undualize()` up to (not including) its `solve()`.
    /// Domain: `status_.is_dualized`.
    pub fn undualize_basis_and_lp(&mut self) {
        use crate::lp_data::hconst::ObjSense;
        use crate::lp_data::hconst::MatrixFormat;
        let dual_num_col = self.lp_.num_col_;
        let original_num_col = self.original_num_col_;
        let original_num_row = self.original_num_row_;
        let primal_num_tot = original_num_col + original_num_row;
        let dual_nonbasic_flag = self.basis_.nonbasic_flag_.clone();
        self.basis_.nonbasic_flag_ = vec![K_ILLEGAL_FLAG_VALUE; u(primal_num_tot)];
        self.basis_.nonbasic_move_ = vec![K_ILLEGAL_MOVE_VALUE; u(primal_num_tot)];
        self.basis_.basic_index_.clear();
        let mut upper_bound_col = original_num_row;
        // One pass over the columns (`is_row` false) then the rows: the
        // moves for a basic dual are mirrored between them.
        for pass in 0..2 {
            let is_row = pass == 1;
            let num = if is_row { original_num_row } else { original_num_col };
            for i in 0..num {
                let (lower, upper) = if is_row {
                    (self.original_row_lower_[u(i)], self.original_row_upper_[u(i)])
                } else {
                    (self.original_col_lower_[u(i)], self.original_col_upper_[u(i)])
                };
                let (move_up, move_dn) = if is_row {
                    (K_NONBASIC_MOVE_DN, K_NONBASIC_MOVE_UP)
                } else {
                    (K_NONBASIC_MOVE_UP, K_NONBASIC_MOVE_DN)
                };
                let mut mv = K_ILLEGAL_MOVE_VALUE;
                let mut dual_variable = if is_row { i } else { dual_num_col + i };
                let mut dual_basic = dual_nonbasic_flag[u(dual_variable)] == K_NONBASIC_FLAG_FALSE;
                if lower == upper {
                    if dual_basic {
                        mv = K_NONBASIC_MOVE_ZE;
                    }
                } else if !highs_is_infinity(-lower) {
                    if !highs_is_infinity(upper) {
                        if dual_basic {
                            mv = move_up;
                        } else {
                            dual_variable = upper_bound_col;
                            dual_basic = dual_nonbasic_flag[u(dual_variable)] == K_NONBASIC_FLAG_FALSE;
                            if dual_basic {
                                mv = move_dn;
                            }
                        }
                        upper_bound_col += 1;
                    } else if dual_basic {
                        mv = move_up;
                    }
                } else if !highs_is_infinity(upper) {
                    if dual_basic {
                        mv = move_dn;
                    }
                } else if dual_basic {
                    mv = K_NONBASIC_MOVE_ZE;
                }
                let i_var = if is_row { original_num_col + i } else { i };
                if dual_basic {
                    self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_TRUE;
                    self.basis_.nonbasic_move_[u(i_var)] = mv;
                } else {
                    self.basis_.basic_index_.push(i_var);
                    self.basis_.nonbasic_flag_[u(i_var)] = K_NONBASIC_FLAG_FALSE;
                    self.basis_.nonbasic_move_[u(i_var)] = 0;
                }
            }
        }
        // ignore_scaling is constant true: the scale factors are not flipped.
        self.lp_.sense_ = if self.lp_.sense_ == ObjSense::Minimize { ObjSense::Maximize } else { ObjSense::Minimize };
        self.lp_.num_col_ = original_num_col;
        self.lp_.num_row_ = original_num_row;
        self.lp_.offset_ = self.original_offset_;
        self.lp_.col_cost_ = self.original_col_cost_.clone();
        self.lp_.col_lower_ = self.original_col_lower_.clone();
        self.lp_.col_upper_ = self.original_col_upper_.clone();
        self.lp_.row_lower_ = self.original_row_lower_.clone();
        self.lp_.row_upper_ = self.original_row_upper_.clone();
        let nz = u(self.original_num_nz_);
        let mut primal_matrix = HighsSparseMatrix::default();
        primal_matrix.start_ = self.lp_.a_matrix_.start_[..u(original_num_row + 1)].to_vec();
        primal_matrix.index_ = self.lp_.a_matrix_.index_[..nz].to_vec();
        primal_matrix.value_ = self.lp_.a_matrix_.value_[..nz].to_vec();
        primal_matrix.num_col_ = original_num_col;
        primal_matrix.num_row_ = original_num_row;
        primal_matrix.format_ = MatrixFormat::Rowwise;
        self.lp_.a_matrix_ = primal_matrix.get_colwise();
        let num_basic_variables = self.basis_.basic_index_.len() as HighsInt;
        if num_basic_variables != original_num_row {
            crate::cxx::printf::printf(
                "HEkk::undualize: Have %d basic variables, not %d\n",
                &[Arg::I(num_basic_variables as i32 as i64), Arg::I(original_num_row as i32 as i64)],
            );
        }
        // (Port only.) The original keeps two things of the dual LP that the
        // primal solve then reads with the primal's dimensions: the dual
        // steepest edge weights (has_dual_steepest_edge_weights stays set),
        // read past their end with more primal rows than dual rows; and a
        // fresh invert (has_fresh_invert stays set, so computeFactor does
        // not factor the primal basis), whose arrays the solves index past
        // when the row counts differ (H51).
        let dual_num_row = self.dual_edge_weight_.len() as HighsInt;
        if self.status_.has_dual_steepest_edge_weights && dual_num_row < original_num_row {
            crate::cxx::ub::note("H51: undualize keeps the dual LP's steepest edge weights");
        }
        if self.status_.has_fresh_invert && self.simplex_nla_.factor_.num_row != original_num_row {
            crate::cxx::ub::note("H51: undualize keeps the dual LP's fresh invert");
        }
        self.clear_ekk_dualize();
        self.status_.is_dualized = false;
        self.status_.has_basis = true;
        self.status_.has_ar_matrix = false;
        self.status_.has_nla = false;
        self.status_.has_invert = false;
    }

    /// `permute()`: asserted unreachable in the original.
    pub fn permute(&mut self) -> HighsStatus {
        HighsStatus::Error
    }

    /// `unpermute()`.
    pub fn unpermute(&mut self) -> HighsStatus {
        if !self.status_.is_permuted {
            return HighsStatus::Ok;
        }
        HighsStatus::Error
    }

    /// `solve(force_phase2)`.
    pub fn solve(&mut self, force_phase2: bool) -> HighsStatus {
        use crate::io::highs_io::highs_format_to_string;
        use crate::lp_data::highs_model_utils::util_model_status_to_string;
        use crate::lp_data::highs_status::interpret_call_status;
        use crate::simplex::hekk_dual::HEkkDual;
        use crate::simplex::hekk_primal::HEkkPrimal;
        use crate::simplex::simplex_timer::SIMPLEX_TOTAL_CLOCK;
        self.debug_initialise();
        self.initialise_analysis();
        self.initialise_control();
        // (Port only, H47.)
        self.solver_depth_ = 0;
        self.analysis_indeterminate_ = 0;
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_start(SIMPLEX_TOTAL_CLOCK, 0);
        }
        self.dual_simplex_cleanup_level_ = 0;
        self.dual_simplex_phase1_cleanup_level_ = 0;
        self.previous_iteration_cycling_detected = -K_HIGHS_I_INF;
        self.initialise_for_solve();
        let simplex_nla_status = {
            let opt = self.opt();
            self.simplex_nla_.debug_check_data(&self.lp_, self.factor_a(), &opt, "Before HEkk::solve()")
        };
        let simplex_nla_ok = simplex_nla_status == HighsDebugStatus::Ok;
        if !simplex_nla_ok {
            self.log_user(HighsLogType::Error, "Error in simplex NLA data\n", &[]);
            return self.return_from_ekk_solve(HighsStatus::Error);
        }
        let keep_parent_basis = std::mem::take(&mut self.keep_parent_basis);
        // (report_initial_basis is false in the original.)
        if self.model_status_ == HighsModelStatus::Optimal {
            self.remember_node_values();
            return self.return_from_ekk_solve(HighsStatus::Ok);
        }
        if self.node_reoptimization {
            self.initialise_partitioned_rowwise_matrix();
            if keep_parent_basis && self.prepared_node_phase2 && self.info_.num_dual_infeasibilities == 0 {
                self.remember_prepared_node();
            }
        }
        let mut return_status = HighsStatus::Ok;
        let algorithm_name: &[u8];
        // Dual and primal rays are not known
        self.clear_ray_records();
        // Allow perturbations, in case a block hangs over from an earlier
        // call
        self.info_.allow_cost_shifting = true;
        self.info_.allow_cost_perturbation = true;
        self.info_.allow_bound_perturbation = true;
        {
            let opt = self.options_.as_ref().expect("options_").clone();
            let o = opt.borrow();
            Self::choose_simplex_strategy_threads(&o, &mut self.info_);
        }
        let simplex_strategy = self.info_.simplex_strategy;
        if simplex_strategy == K_SIMPLEX_STRATEGY_PRIMAL {
            algorithm_name = b"primal";
            self.report_phase_iterations(true);
            self.log_user(HighsLogType::Info, "Using %s\n", &[Arg::S(self.simplex_strategy_to_string(K_SIMPLEX_STRATEGY_PRIMAL).as_bytes())]);
            let call_status = HEkkPrimal::new(self).solve(force_phase2);
            return_status = {
                let opt = self.opt();
                interpret_call_status(&opt.log_options, call_status, return_status, "HEkkPrimal::solve")
            };
        } else {
            algorithm_name = b"dual";
            self.report_phase_iterations(true);
            if simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_TASKS || simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_MULTI {
                self.log_user(
                    HighsLogType::Info,
                    "Using %s with concurrency of %d\n",
                    &[
                        Arg::S(self.simplex_strategy_to_string(simplex_strategy).as_bytes()),
                        Arg::I(self.info_.num_concurrency as i32 as i64),
                    ],
                );
            } else if self.opt().log_options.output_flag() {
                let parallel_on = self.opt().parallel == K_HIGHS_ON_STRING;
                let dual_name = self.simplex_strategy_to_string(K_SIMPLEX_STRATEGY_DUAL);
                let serial: &[u8] = if parallel_on { b"serial " } else { b"" };
                let mut ss = highs_format_to_string("Choosing to use %s%s", &[Arg::S(serial), Arg::S(dual_name.as_bytes())]);
                if parallel_on {
                    ss.extend(highs_format_to_string(" despite setting parallel = on\n", &[]));
                    ss.extend(highs_format_to_string(
                        "To force parallel dual simplex, set simplex_strategy to kSimplexStrategyDualTasks = %d or (preferably) kSimplexStrategyDualMulti = %d\n",
                        &[Arg::I(K_SIMPLEX_STRATEGY_DUAL_TASKS as i32 as i64), Arg::I(K_SIMPLEX_STRATEGY_DUAL_MULTI as i32 as i64)],
                    ));
                }
                self.log_user(HighsLogType::Info, "%s\n", &[Arg::S(&ss)]);
                self.log_user(HighsLogType::Info, "Using %s\n", &[Arg::S(dual_name.as_bytes())]);
            }
            let call_status = HEkkDual::new(self).solve(force_phase2);
            return_status = {
                let opt = self.opt();
                interpret_call_status(&opt.log_options, call_status, return_status, "HEkkDual::solve")
            };
            // Highs::run() may not allow kUnboundedOrInfeasible, so the
            // primal simplex distinguishes
            if self.model_status_ == HighsModelStatus::UnboundedOrInfeasible && !self.opt().allow_unbounded_or_infeasible {
                let call_status = HEkkPrimal::new(self).solve(false);
                return_status = {
                    let opt = self.opt();
                    interpret_call_status(&opt.log_options, call_status, return_status, "HEkkPrimal::solve")
                };
            }
        }
        self.report_phase_iterations(false);
        if return_status == HighsStatus::Error {
            return self.return_from_ekk_solve(return_status);
        }
        if self.opt().log_options.output_flag() {
            self.log_dev(
                HighsLogType::Info,
                &format!(
                    "%s simplex solver returns %{hf} primal and %{hf} dual infeasibilities: Status %s\n",
                    hf = crate::util::highs_int::HIGHSINT_FORMAT
                ),
                &[
                    Arg::S(algorithm_name),
                    Arg::I(self.info_.num_primal_infeasibilities as i64),
                    Arg::I(self.info_.num_dual_infeasibilities as i64),
                    Arg::S(util_model_status_to_string(self.model_status_).as_bytes()),
                ],
            );
        }
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.summary_report();
        }
        if self.analysis_.analyse_factor_data {
            self.analysis_.report_invert_form_data();
        }
        if self.analysis_.analyse_factor_time {
            self.analysis_.report_factor_timer();
        }
        if return_status == HighsStatus::Ok
            && self.model_status_ == HighsModelStatus::Optimal
            && self.exit_algorithm_ == SimplexAlgorithm::Dual
            && self.status_.has_fresh_rebuild
        {
            self.remember_node_values();
        }
        self.return_from_ekk_solve(return_status)
    }

    fn remember_node_values(&mut self) {
        self.exact_node_values = self.node_reoptimization
            && self.status_.has_invert
            && !self.status_.is_dualized
            && !self.status_.is_permuted
            && !self.info_.bounds_shifted
            && !self.info_.bounds_perturbed
            && !self.info_.costs_shifted
            && !self.info_.costs_perturbed;
    }

    /// `reportSimplexPhaseIterations(options_->log_options, iteration_count_,
    /// info_, initialise)`.
    fn report_phase_iterations(&mut self, initialise: bool) {
        let opt = self.options_.as_ref().expect("options_").clone();
        let o = opt.borrow();
        crate::simplex::hsimplex_report::report_simplex_phase_iterations(&o.log_options, self.iteration_count_, &mut self.info_, initialise);
    }
}

// ----------------------------------------------------------------------
// Inline accessors of HEkk.h

impl HEkk {
    /// `getSimplexBasis()`.
    pub fn get_simplex_basis(&self) -> &SimplexBasis {
        &self.basis_
    }

    /// `getSimplexStats()`.
    pub fn get_simplex_stats(&self) -> &HighsSimplexStats {
        &self.simplex_stats_
    }

    /// `initialiseSimplexStats()`.
    pub fn initialise_simplex_stats(&mut self) {
        let iteration_count = self.iteration_count_;
        self.simplex_stats_.initialise(iteration_count);
    }
}
