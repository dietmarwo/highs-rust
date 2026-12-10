//! Port of `highs/simplex/SimplexStruct.h`, with the `SimplexBasis` methods
//! (in HSimplex.cpp) and the `HighsRayRecord` methods (in HEkk.cpp).
//!
//! Members without an initialiser in the original (H42) start at zero or
//! false here; the shim allocates its objects zero-filled to match.

use crate::lp_data::hconst::K_SIMPLEX_CONCURRENCY_LIMIT;
use crate::simplex::simplex_const::*;
use crate::util::highs_int::HighsInt;

/// `SimplexBasis`. `hash` has no initialiser in the original; the port
/// starts it at 0.
#[derive(Debug, PartialEq)]
pub struct SimplexBasis {
    pub basic_index_: Vec<HighsInt>,
    pub nonbasic_flag_: Vec<i8>,
    pub nonbasic_move_: Vec<i8>,
    pub hash: u64,
    pub debug_id: HighsInt,
    pub debug_update_count: HighsInt,
    pub debug_origin_name: Vec<u8>,
}

impl Clone for SimplexBasis {
    fn clone(&self) -> Self {
        let mut basis = Self::default();
        basis.clone_from(self);
        basis
    }

    fn clone_from(&mut self, source: &Self) {
        self.basic_index_.clone_from(&source.basic_index_);
        self.nonbasic_flag_.clone_from(&source.nonbasic_flag_);
        self.nonbasic_move_.clone_from(&source.nonbasic_move_);
        self.hash = source.hash;
        self.debug_id = source.debug_id;
        self.debug_update_count = source.debug_update_count;
        self.debug_origin_name.clone_from(&source.debug_origin_name);
    }
}

impl Default for SimplexBasis {
    fn default() -> Self {
        SimplexBasis {
            basic_index_: Vec::new(),
            nonbasic_flag_: Vec::new(),
            nonbasic_move_: Vec::new(),
            hash: 0,
            debug_id: -1,
            debug_update_count: -1,
            debug_origin_name: Vec::new(),
        }
    }
}

impl SimplexBasis {
    /// `clear()` (HSimplex.cpp).
    pub fn clear(&mut self) {
        self.hash = 0;
        self.basic_index_.clear();
        self.nonbasic_flag_.clear();
        self.nonbasic_move_.clear();
        self.debug_id = -1;
        self.debug_update_count = -1;
        self.debug_origin_name = b"None".to_vec();
    }

    /// `setup(num_col, num_row)` (HSimplex.cpp): resizes, keeping existing
    /// entries.
    pub fn setup(&mut self, num_col: HighsInt, num_row: HighsInt) {
        self.hash = 0;
        self.basic_index_.resize(num_row as usize, 0);
        self.nonbasic_flag_.resize((num_col + num_row) as usize, 0);
        self.nonbasic_move_.resize((num_col + num_row) as usize, 0);
        self.debug_id = -1;
        self.debug_update_count = -1;
        self.debug_origin_name = b"None".to_vec();
    }
}

/// `HighsSimplexStatus`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsSimplexStatus {
    pub initialised_for_new_lp: bool,
    pub is_dualized: bool,
    pub is_permuted: bool,
    pub initialised_for_solve: bool,
    pub has_basis: bool,
    pub has_ar_matrix: bool,
    pub has_nla: bool,
    pub has_dual_steepest_edge_weights: bool,
    pub has_invert: bool,
    pub has_fresh_invert: bool,
    pub has_fresh_rebuild: bool,
    pub has_dual_objective_value: bool,
    pub has_primal_objective_value: bool,
}

/// `HighsSimplexInfo`. Field names follow the original in snake case
/// (`workCost_` is `work_cost_`).
#[derive(Clone, Debug, PartialEq)]
pub struct HighsSimplexInfo {
    pub work_cost_: Vec<f64>,
    pub work_dual_: Vec<f64>,
    pub work_shift_: Vec<f64>,
    pub work_lower_: Vec<f64>,
    pub work_upper_: Vec<f64>,
    pub work_range_: Vec<f64>,
    pub work_value_: Vec<f64>,
    pub work_lower_shift_: Vec<f64>,
    pub work_upper_shift_: Vec<f64>,
    pub base_lower_: Vec<f64>,
    pub base_upper_: Vec<f64>,
    pub base_value_: Vec<f64>,
    pub num_tot_random_value_: Vec<f64>,
    pub num_tot_permutation_: Vec<HighsInt>,
    pub num_col_permutation_: Vec<HighsInt>,
    pub devex_index_: Vec<HighsInt>,
    pub index_chosen_: Vec<HighsInt>,
    pub pivot_: Vec<f64>,
    pub phase1_backtracking_test_done: HighsInt,
    pub phase2_backtracking_test_done: HighsInt,
    pub backtracking_: bool,
    pub valid_backtracking_basis_: bool,
    pub backtracking_basis_: SimplexBasis,
    pub backtracking_basis_costs_shifted_: HighsInt,
    pub backtracking_basis_costs_perturbed_: HighsInt,
    pub backtracking_basis_bounds_shifted_: HighsInt,
    pub backtracking_basis_bounds_perturbed_: HighsInt,
    pub backtracking_basis_work_shift_: Vec<f64>,
    pub backtracking_basis_work_lower_shift_: Vec<f64>,
    pub backtracking_basis_work_upper_shift_: Vec<f64>,
    pub backtracking_basis_edge_weight_: Vec<f64>,
    pub simplex_strategy: HighsInt,
    pub dual_edge_weight_strategy: HighsInt,
    pub primal_edge_weight_strategy: HighsInt,
    pub price_strategy: HighsInt,
    pub dual_simplex_cost_perturbation_multiplier: f64,
    pub primal_simplex_phase1_cost_perturbation_multiplier: f64,
    pub primal_simplex_bound_perturbation_multiplier: f64,
    pub factor_pivot_threshold: f64,
    pub update_limit: HighsInt,
    pub control_iteration_count0: HighsInt,
    pub col_aq_density: f64,
    pub row_ep_density: f64,
    pub row_ap_density: f64,
    pub row_dse_density: f64,
    pub col_steepest_edge_density: f64,
    pub col_basic_feasibility_change_density: f64,
    pub row_basic_feasibility_change_density: f64,
    pub col_bfrt_density: f64,
    pub primal_col_density: f64,
    pub dual_col_density: f64,
    pub allow_dual_steepest_edge_to_devex_switch: bool,
    pub dual_steepest_edge_weight_log_error_threshold: f64,
    pub costly_dse_frequency: f64,
    pub num_costly_dse_iteration: HighsInt,
    pub costly_dse_measure: f64,
    pub average_log_low_dse_weight_error: f64,
    pub average_log_high_dse_weight_error: f64,
    pub run_quiet: bool,
    pub store_squared_primal_infeasibility: bool,
    pub report_simplex_inner_clock: bool,
    pub report_simplex_outer_clock: bool,
    pub report_simplex_phases_clock: bool,
    pub report_hfactor_clock: bool,
    pub analyse_lp: bool,
    pub analyse_iterations: bool,
    pub analyse_invert_form: bool,
    pub allow_cost_shifting: bool,
    pub allow_cost_perturbation: bool,
    pub allow_bound_perturbation: bool,
    pub costs_shifted: bool,
    pub costs_perturbed: bool,
    pub bounds_shifted: bool,
    pub bounds_perturbed: bool,
    pub num_primal_infeasibilities: HighsInt,
    pub max_primal_infeasibility: f64,
    pub sum_primal_infeasibilities: f64,
    pub num_dual_infeasibilities: HighsInt,
    pub max_dual_infeasibility: f64,
    pub sum_dual_infeasibilities: f64,
    pub dual_phase1_iteration_count: HighsInt,
    pub dual_phase2_iteration_count: HighsInt,
    pub primal_phase1_iteration_count: HighsInt,
    pub primal_phase2_iteration_count: HighsInt,
    pub primal_bound_swap: HighsInt,
    pub iteration_count0: HighsInt,
    pub dual_phase1_iteration_count0: HighsInt,
    pub dual_phase2_iteration_count0: HighsInt,
    pub primal_phase1_iteration_count0: HighsInt,
    pub primal_phase2_iteration_count0: HighsInt,
    pub primal_bound_swap0: HighsInt,
    pub min_concurrency: HighsInt,
    pub num_concurrency: HighsInt,
    pub max_concurrency: HighsInt,
    pub multi_iteration: HighsInt,
    pub update_count: HighsInt,
    pub dual_objective_value: f64,
    pub primal_objective_value: f64,
    pub updated_dual_objective_value: f64,
    pub updated_primal_objective_value: f64,
    pub num_basic_logicals: HighsInt,
    pub last_callback_iteration_count: HighsInt,
}

impl Default for HighsSimplexInfo {
    fn default() -> Self {
        HighsSimplexInfo {
            work_cost_: Vec::new(),
            work_dual_: Vec::new(),
            work_shift_: Vec::new(),
            work_lower_: Vec::new(),
            work_upper_: Vec::new(),
            work_range_: Vec::new(),
            work_value_: Vec::new(),
            work_lower_shift_: Vec::new(),
            work_upper_shift_: Vec::new(),
            base_lower_: Vec::new(),
            base_upper_: Vec::new(),
            base_value_: Vec::new(),
            num_tot_random_value_: Vec::new(),
            num_tot_permutation_: Vec::new(),
            num_col_permutation_: Vec::new(),
            devex_index_: Vec::new(),
            index_chosen_: Vec::new(),
            pivot_: Vec::new(),
            phase1_backtracking_test_done: 0,
            phase2_backtracking_test_done: 0,
            backtracking_: false,
            valid_backtracking_basis_: false,
            backtracking_basis_: SimplexBasis::default(),
            backtracking_basis_costs_shifted_: 0,
            backtracking_basis_costs_perturbed_: 0,
            backtracking_basis_bounds_shifted_: 0,
            backtracking_basis_bounds_perturbed_: 0,
            backtracking_basis_work_shift_: Vec::new(),
            backtracking_basis_work_lower_shift_: Vec::new(),
            backtracking_basis_work_upper_shift_: Vec::new(),
            backtracking_basis_edge_weight_: Vec::new(),
            simplex_strategy: 0,
            dual_edge_weight_strategy: 0,
            primal_edge_weight_strategy: 0,
            price_strategy: 0,
            dual_simplex_cost_perturbation_multiplier: 0.0,
            primal_simplex_phase1_cost_perturbation_multiplier: 1.0,
            primal_simplex_bound_perturbation_multiplier: 0.0,
            factor_pivot_threshold: 0.0,
            update_limit: 0,
            control_iteration_count0: 0,
            col_aq_density: 0.0,
            row_ep_density: 0.0,
            row_ap_density: 0.0,
            row_dse_density: 0.0,
            col_steepest_edge_density: 0.0,
            col_basic_feasibility_change_density: 0.0,
            row_basic_feasibility_change_density: 0.0,
            col_bfrt_density: 0.0,
            primal_col_density: 0.0,
            dual_col_density: 0.0,
            allow_dual_steepest_edge_to_devex_switch: false,
            dual_steepest_edge_weight_log_error_threshold: 0.0,
            costly_dse_frequency: 0.0,
            num_costly_dse_iteration: 0,
            costly_dse_measure: 0.0,
            average_log_low_dse_weight_error: 0.0,
            average_log_high_dse_weight_error: 0.0,
            run_quiet: false,
            store_squared_primal_infeasibility: false,
            report_simplex_inner_clock: false,
            report_simplex_outer_clock: false,
            report_simplex_phases_clock: false,
            report_hfactor_clock: false,
            analyse_lp: false,
            analyse_iterations: false,
            analyse_invert_form: false,
            allow_cost_shifting: true,
            allow_cost_perturbation: true,
            allow_bound_perturbation: true,
            costs_shifted: false,
            costs_perturbed: false,
            bounds_shifted: false,
            bounds_perturbed: false,
            num_primal_infeasibilities: -1,
            max_primal_infeasibility: 0.0,
            sum_primal_infeasibilities: 0.0,
            num_dual_infeasibilities: -1,
            max_dual_infeasibility: 0.0,
            sum_dual_infeasibilities: 0.0,
            dual_phase1_iteration_count: 0,
            dual_phase2_iteration_count: 0,
            primal_phase1_iteration_count: 0,
            primal_phase2_iteration_count: 0,
            primal_bound_swap: 0,
            iteration_count0: 0,
            dual_phase1_iteration_count0: 0,
            dual_phase2_iteration_count0: 0,
            primal_phase1_iteration_count0: 0,
            primal_phase2_iteration_count0: 0,
            primal_bound_swap0: 0,
            min_concurrency: 1,
            num_concurrency: 1,
            max_concurrency: K_SIMPLEX_CONCURRENCY_LIMIT,
            multi_iteration: 0,
            update_count: 0,
            dual_objective_value: 0.0,
            primal_objective_value: 0.0,
            updated_dual_objective_value: 0.0,
            updated_primal_objective_value: 0.0,
            num_basic_logicals: 0,
            last_callback_iteration_count: 0,
        }
    }
}

/// `HighsSimplexBadBasisChangeRecord`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsSimplexBadBasisChangeRecord {
    pub taboo: bool,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub variable_in: HighsInt,
    pub reason: BadBasisChangeReason,
    pub save_value: f64,
}

/// `HighsRayRecord` (its methods are in HEkk.cpp). `index` and `sign` have
/// no initialisers in the original; the port starts them at 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsRayRecord {
    pub index: HighsInt,
    pub sign: HighsInt,
    pub value: Vec<f64>,
}

impl HighsRayRecord {
    /// `getRayRecord()`.
    pub fn get_ray_record(&self) -> HighsRayRecord {
        HighsRayRecord { index: self.index, sign: self.sign, value: self.value.clone() }
    }

    /// `setRayRecord(from_record)`.
    pub fn set_ray_record(&mut self, from_record: &HighsRayRecord) {
        self.index = from_record.index;
        self.sign = from_record.sign;
        self.value = from_record.value.clone();
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.index = K_NO_RAY_INDEX;
        self.sign = K_NO_RAY_SIGN;
        self.value.clear();
    }
}
