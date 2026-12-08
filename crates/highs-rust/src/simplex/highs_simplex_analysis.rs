//! Port of `highs/simplex/HighsSimplexAnalysis.h` and `.cpp`: the simplex
//! solver's iteration log, run-time records and summary reports.
//!
//! # Differences in form
//!
//! - `timer_` is the shared timer (`Option<Rc<RefCell<HighsTimer>>>`), as
//!   in `HighsTimerClock`.
//! - `pointer_serial_factor_clocks` (a pointer to the first thread's factor
//!   clocks, or null) is a flag; `get_thread_factor_timer_clock_pointer`
//!   gives the clock.
//! - `analysis_log` (a `std::stringstream`) is a byte buffer.
//! - Threads follow the serial semantics of R11: `num_threads()` is 1 and
//!   `thread_num()` is 0.
//! - Dead diagnostics (`simple_report`, `rp`, `report_kernel` and
//!   `report_weight_error`, all constant false) are left out.
//!
//! The user log (`userInvertReport`) reads the wall clock to decide whether
//! to print, unless `timeless_log` is set (H10): gates set it.

use crate::cxx::cast::{f64_to_highs_int, f64_to_i32};
use crate::cxx::libm::{log, pow};
use crate::cxx::max;
use crate::cxx::printf::{printf, Arg};
use crate::io::highs_io::{highs_format_to_string, highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::SimplexTimer;
use crate::util::factor_timer::{FactorTimer, FACTOR_NUM_CLOCK};
use crate::util::hfactor::HFactor;
use crate::util::hfactor_const::*;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_utils::*;
use crate::util::hvector::HVector;
use std::cell::RefCell;
use std::rc::Rc;

// TRAN_STAGE
pub const TRAN_STAGE_FTRAN_LOWER: HighsInt = 0;
pub const TRAN_STAGE_FTRAN_UPPER_FT: HighsInt = 1;
pub const TRAN_STAGE_FTRAN_UPPER: HighsInt = 2;
pub const TRAN_STAGE_BTRAN_UPPER: HighsInt = 3;
pub const TRAN_STAGE_BTRAN_UPPER_FT: HighsInt = 4;
pub const TRAN_STAGE_BTRAN_LOWER: HighsInt = 5;
pub const NUM_TRAN_STAGE_TYPE: HighsInt = 6;

/// `TranStageAnalysis`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranStageAnalysis {
    pub name_: Vec<u8>,
    pub rhs_density_: HighsScatterData,
    pub num_decision_: HighsInt,
    pub num_wrong_original_sparse_decision_: HighsInt,
    pub num_wrong_original_hyper_decision_: HighsInt,
    pub num_wrong_new_sparse_decision_: HighsInt,
    pub num_wrong_new_hyper_decision_: HighsInt,
}

pub const K_AN_ITER_TRACE_MAX_NUM_REC: HighsInt = 20;
pub const K_ITERATION_REPORT_LOG_TYPE: HighsLogType = HighsLogType::Verbose;

/// `AnIterOpRec`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnIterOpRec {
    pub an_iter_op_hyper_cancel: f64,
    pub an_iter_op_hyper_tran: f64,
    pub an_iter_op_rs_dim: HighsInt,
    pub an_iter_op_num_ca: HighsInt,
    pub an_iter_op_num_hyper_op: HighsInt,
    pub an_iter_op_num_hyper_rs: HighsInt,
    pub an_iter_op_sum_log10_rs_density: f64,
    pub an_iter_op_rs_mx_nnz: HighsInt,
    pub an_iter_op_name: Vec<u8>,
    pub an_iter_op_density: HighsValueDistribution,
}

/// `AnIterTraceRec`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnIterTraceRec {
    pub an_iter_trace_time: f64,
    pub an_iter_trace_multi: f64,
    pub an_iter_trace_density: [f64; K_NUM_SIMPLEX_NLA_OPERATION as usize],
    pub an_iter_trace_costly_dse: f64,
    pub an_iter_trace_iter: HighsInt,
    pub an_iter_trace_simplex_strategy: HighsInt,
    pub an_iter_trace_edge_weight_mode: HighsInt,
}

const N_TRACE: usize = 1 + K_AN_ITER_TRACE_MAX_NUM_REC as usize + 1;

/// `HighsSimplexAnalysis`.
#[derive(Clone)]
pub struct HighsSimplexAnalysis {
    pub timer_: Option<Rc<RefCell<HighsTimer>>>,
    pub thread_simplex_clocks: Vec<HighsTimerClock>,
    pub thread_factor_clocks: Vec<HighsTimerClock>,
    pub pointer_serial_factor_clocks: bool,
    pub num_row: HighsInt,
    pub num_col: HighsInt,
    pub num_tot: HighsInt,
    pub model_name_: Vec<u8>,
    pub lp_name_: Vec<u8>,
    pub log_options: HighsLogOptions,
    pub analyse_lp_data: bool,
    pub analyse_simplex_summary_data: bool,
    pub analyse_simplex_runtime_data: bool,
    pub analyse_simplex_time: bool,
    pub analyse_factor_data: bool,
    pub analyse_factor_time: bool,
    pub analyse_simplex_data: bool,
    pub simplex_strategy: HighsInt,
    pub edge_weight_mode: EdgeWeightMode,
    pub solve_phase: HighsInt,
    pub simplex_iteration_count: HighsInt,
    pub devex_iteration_count: HighsInt,
    pub pivotal_row_index: HighsInt,
    pub leaving_variable: HighsInt,
    pub entering_variable: HighsInt,
    pub rebuild_reason: HighsInt,
    pub rebuild_reason_string: Vec<u8>,
    pub reduced_rhs_value: f64,
    pub reduced_cost_value: f64,
    pub edge_weight: f64,
    pub edge_weight_error: f64,
    pub primal_delta: f64,
    pub primal_step: f64,
    pub dual_step: f64,
    pub pivot_value_from_column: f64,
    pub pivot_value_from_row: f64,
    pub factor_pivot_threshold: f64,
    pub numerical_trouble: f64,
    pub objective_value: f64,
    pub num_primal_infeasibility: HighsInt,
    pub num_dual_infeasibility: HighsInt,
    pub sum_primal_infeasibility: f64,
    pub sum_dual_infeasibility: f64,
    pub num_dual_phase_1_lp_dual_infeasibility: HighsInt,
    pub max_dual_phase_1_lp_dual_infeasibility: f64,
    pub sum_dual_phase_1_lp_dual_infeasibility: f64,
    pub num_devex_framework: HighsInt,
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
    pub num_costly_dse_iteration: HighsInt,
    pub costly_dse_measure: f64,
    pub multi_iteration_count: HighsInt,
    pub multi_chosen: HighsInt,
    pub multi_finished: HighsInt,
    pub min_concurrency: HighsInt,
    pub num_concurrency: HighsInt,
    pub max_concurrency: HighsInt,
    pub num_col_price: HighsInt,
    pub num_row_price: HighsInt,
    pub num_row_price_with_switch: HighsInt,
    pub before_ftran_upper_sparse_density: HighsValueDistribution,
    pub ftran_upper_sparse_density: HighsValueDistribution,
    pub before_ftran_upper_hyper_density: HighsValueDistribution,
    pub ftran_upper_hyper_density: HighsValueDistribution,
    pub cost_perturbation1_distribution: HighsValueDistribution,
    pub cost_perturbation2_distribution: HighsValueDistribution,
    pub cleanup_dual_change_distribution: HighsValueDistribution,
    pub cleanup_primal_step_distribution: HighsValueDistribution,
    pub cleanup_dual_step_distribution: HighsValueDistribution,
    pub cleanup_primal_change_distribution: HighsValueDistribution,
    pub num_primal_cycling_detections: HighsInt,
    pub num_dual_cycling_detections: HighsInt,
    pub num_quad_chuzc: HighsInt,
    pub num_heap_chuzc: HighsInt,
    pub sum_quad_chuzc_size: f64,
    pub sum_heap_chuzc_size: f64,
    pub max_quad_chuzc_size: HighsInt,
    pub max_heap_chuzc_size: HighsInt,
    pub num_improve_choose_column_row_call: HighsInt,
    pub num_remove_pivot_from_pack: HighsInt,
    pub num_correct_dual_primal_flip: HighsInt,
    pub min_correct_dual_primal_flip_dual_infeasibility: f64,
    pub max_correct_dual_primal_flip: f64,
    pub num_correct_dual_cost_shift: HighsInt,
    pub max_correct_dual_cost_shift_dual_infeasibility: f64,
    pub max_correct_dual_cost_shift: f64,
    pub net_num_single_cost_shift: HighsInt,
    pub num_single_cost_shift: HighsInt,
    pub max_single_cost_shift: f64,
    pub sum_single_cost_shift: f64,
    pub original_start_density_tolerance: Vec<f64>,
    pub new_start_density_tolerance: Vec<f64>,
    pub historical_density_tolerance: Vec<f64>,
    pub predicted_density_tolerance: Vec<f64>,
    pub tran_stage: Vec<TranStageAnalysis>,
    pub analysis_log: Vec<u8>,
    // Private in the original.
    pub num_dual_steepest_edge_weight_check: HighsInt,
    pub num_dual_steepest_edge_weight_reject: HighsInt,
    pub num_wrong_low_dual_steepest_edge_weight: HighsInt,
    pub num_wrong_high_dual_steepest_edge_weight: HighsInt,
    pub average_frequency_low_dual_steepest_edge_weight: f64,
    pub average_frequency_high_dual_steepest_edge_weight: f64,
    pub average_log_low_dual_steepest_edge_weight_error: f64,
    pub average_log_high_dual_steepest_edge_weight_error: f64,
    pub max_average_frequency_low_dual_steepest_edge_weight: f64,
    pub max_average_frequency_high_dual_steepest_edge_weight: f64,
    pub max_sum_average_frequency_extreme_dual_steepest_edge_weight: f64,
    pub max_average_log_low_dual_steepest_edge_weight_error: f64,
    pub max_average_log_high_dual_steepest_edge_weight_error: f64,
    pub max_sum_average_log_extreme_dual_steepest_edge_weight_error: f64,
    pub num_invert_report_since_last_header: HighsInt,
    pub num_iteration_report_since_last_header: HighsInt,
    pub highs_run_time: f64,
    pub last_user_log_time: f64,
    pub delta_user_log_time: f64,
    pub timeless_log: bool,
    pub average_concurrency: f64,
    pub average_fraction_of_possible_minor_iterations_performed: f64,
    pub sum_multi_chosen: HighsInt,
    pub sum_multi_finished: HighsInt,
    pub num_invert: HighsInt,
    pub num_kernel: HighsInt,
    pub num_major_kernel: HighsInt,
    pub max_kernel_dim: f64,
    pub sum_kernel_dim: f64,
    pub running_average_kernel_dim: f64,
    pub sum_invert_fill_factor: f64,
    pub sum_kernel_fill_factor: f64,
    pub sum_major_kernel_fill_factor: f64,
    pub running_average_invert_fill_factor: f64,
    pub running_average_kernel_fill_factor: f64,
    pub running_average_major_kernel_fill_factor: f64,
    pub an_iter_it0: HighsInt,
    pub an_iter_prev_it: HighsInt,
    pub an_iter_op: Vec<AnIterOpRec>,
    pub an_iter_trace_num_rec: HighsInt,
    pub an_iter_trace_iter_dl: HighsInt,
    pub an_iter_trace: [AnIterTraceRec; N_TRACE],
    pub an_iter_num_invert: [HighsInt; K_REBUILD_REASON_COUNT as usize],
    pub an_iter_num_ed_wt_it: [HighsInt; EdgeWeightMode::Count as usize],
    pub primal_step_distribution: HighsValueDistribution,
    pub dual_step_distribution: HighsValueDistribution,
    pub simplex_pivot_distribution: HighsValueDistribution,
    pub numerical_trouble_distribution: HighsValueDistribution,
    pub factor_pivot_threshold_distribution: HighsValueDistribution,
    pub edge_weight_error_distribution: HighsValueDistribution,
}

impl Default for HighsSimplexAnalysis {
    /// The original's constructor: its initialiser list, with the members
    /// it leaves out (H42) at zero.
    fn default() -> Self {
        let vd = HighsValueDistribution::default;
        HighsSimplexAnalysis {
            timer_: None,
            thread_simplex_clocks: Vec::new(),
            thread_factor_clocks: Vec::new(),
            pointer_serial_factor_clocks: false,
            num_row: 0,
            num_col: 0,
            num_tot: 0,
            model_name_: Vec::new(),
            lp_name_: Vec::new(),
            log_options: HighsLogOptions::default(),
            analyse_lp_data: false,
            analyse_simplex_summary_data: false,
            analyse_simplex_runtime_data: false,
            analyse_simplex_time: false,
            analyse_factor_data: false,
            analyse_factor_time: false,
            analyse_simplex_data: false,
            simplex_strategy: 0,
            edge_weight_mode: EdgeWeightMode::SteepestEdge,
            solve_phase: 0,
            simplex_iteration_count: 0,
            devex_iteration_count: 0,
            pivotal_row_index: 0,
            leaving_variable: 0,
            entering_variable: 0,
            rebuild_reason: 0,
            rebuild_reason_string: Vec::new(),
            reduced_rhs_value: 0.0,
            reduced_cost_value: 0.0,
            edge_weight: 0.0,
            edge_weight_error: 0.0,
            primal_delta: 0.0,
            primal_step: 0.0,
            dual_step: 0.0,
            pivot_value_from_column: 0.0,
            pivot_value_from_row: 0.0,
            factor_pivot_threshold: 0.0,
            numerical_trouble: 0.0,
            objective_value: 0.0,
            num_primal_infeasibility: 0,
            num_dual_infeasibility: 0,
            sum_primal_infeasibility: 0.0,
            sum_dual_infeasibility: 0.0,
            num_dual_phase_1_lp_dual_infeasibility: 0,
            max_dual_phase_1_lp_dual_infeasibility: 0.0,
            sum_dual_phase_1_lp_dual_infeasibility: 0.0,
            num_devex_framework: 0,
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
            num_costly_dse_iteration: 0,
            costly_dse_measure: 0.0,
            multi_iteration_count: 0,
            multi_chosen: 0,
            multi_finished: 0,
            min_concurrency: 0,
            num_concurrency: 0,
            max_concurrency: 0,
            num_col_price: 0,
            num_row_price: 0,
            num_row_price_with_switch: 0,
            before_ftran_upper_sparse_density: vd(),
            ftran_upper_sparse_density: vd(),
            before_ftran_upper_hyper_density: vd(),
            ftran_upper_hyper_density: vd(),
            cost_perturbation1_distribution: vd(),
            cost_perturbation2_distribution: vd(),
            cleanup_dual_change_distribution: vd(),
            cleanup_primal_step_distribution: vd(),
            cleanup_dual_step_distribution: vd(),
            cleanup_primal_change_distribution: vd(),
            num_primal_cycling_detections: 0,
            num_dual_cycling_detections: 0,
            num_quad_chuzc: 0,
            num_heap_chuzc: 0,
            sum_quad_chuzc_size: 0.0,
            sum_heap_chuzc_size: 0.0,
            max_quad_chuzc_size: 0,
            max_heap_chuzc_size: 0,
            num_improve_choose_column_row_call: 0,
            num_remove_pivot_from_pack: 0,
            num_correct_dual_primal_flip: 0,
            min_correct_dual_primal_flip_dual_infeasibility: K_HIGHS_INF,
            max_correct_dual_primal_flip: 0.0,
            num_correct_dual_cost_shift: 0,
            max_correct_dual_cost_shift_dual_infeasibility: 0.0,
            max_correct_dual_cost_shift: 0.0,
            net_num_single_cost_shift: 0,
            num_single_cost_shift: 0,
            max_single_cost_shift: 0.0,
            sum_single_cost_shift: 0.0,
            original_start_density_tolerance: Vec::new(),
            new_start_density_tolerance: Vec::new(),
            historical_density_tolerance: Vec::new(),
            predicted_density_tolerance: Vec::new(),
            tran_stage: Vec::new(),
            analysis_log: Vec::new(),
            num_dual_steepest_edge_weight_check: 0,
            num_dual_steepest_edge_weight_reject: 0,
            num_wrong_low_dual_steepest_edge_weight: 0,
            num_wrong_high_dual_steepest_edge_weight: 0,
            average_frequency_low_dual_steepest_edge_weight: 0.0,
            average_frequency_high_dual_steepest_edge_weight: 0.0,
            average_log_low_dual_steepest_edge_weight_error: 0.0,
            average_log_high_dual_steepest_edge_weight_error: 0.0,
            max_average_frequency_low_dual_steepest_edge_weight: 0.0,
            max_average_frequency_high_dual_steepest_edge_weight: 0.0,
            max_sum_average_frequency_extreme_dual_steepest_edge_weight: 0.0,
            max_average_log_low_dual_steepest_edge_weight_error: 0.0,
            max_average_log_high_dual_steepest_edge_weight_error: 0.0,
            max_sum_average_log_extreme_dual_steepest_edge_weight_error: 0.0,
            num_invert_report_since_last_header: -1,
            num_iteration_report_since_last_header: -1,
            highs_run_time: 0.0,
            last_user_log_time: -K_HIGHS_INF,
            delta_user_log_time: 1e0,
            timeless_log: false,
            average_concurrency: 0.0,
            average_fraction_of_possible_minor_iterations_performed: 0.0,
            sum_multi_chosen: 0,
            sum_multi_finished: 0,
            num_invert: 0,
            num_kernel: 0,
            num_major_kernel: 0,
            max_kernel_dim: 0.0,
            sum_kernel_dim: 0.0,
            running_average_kernel_dim: 0.0,
            sum_invert_fill_factor: 0.0,
            sum_kernel_fill_factor: 0.0,
            sum_major_kernel_fill_factor: 0.0,
            running_average_invert_fill_factor: 1.0,
            running_average_kernel_fill_factor: 1.0,
            running_average_major_kernel_fill_factor: 1.0,
            an_iter_it0: 0,
            an_iter_prev_it: 0,
            an_iter_op: vec![AnIterOpRec::default(); K_NUM_SIMPLEX_NLA_OPERATION as usize],
            an_iter_trace_num_rec: 0,
            an_iter_trace_iter_dl: 0,
            an_iter_trace: [AnIterTraceRec::default(); N_TRACE],
            an_iter_num_invert: [0; K_REBUILD_REASON_COUNT as usize],
            an_iter_num_ed_wt_it: [0; EdgeWeightMode::Count as usize],
            primal_step_distribution: vd(),
            dual_step_distribution: vd(),
            simplex_pivot_distribution: vd(),
            numerical_trouble_distribution: vd(),
            factor_pivot_threshold_distribution: vd(),
            edge_weight_error_distribution: vd(),
        }
    }
}

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

/// `highs::parallel::num_threads()` under serial semantics (R11).
const NUM_THREADS: HighsInt = 1;

fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

impl HighsSimplexAnalysis {
    pub fn new() -> Self {
        Self::default()
    }

    fn wall_time(&self) -> f64 {
        self.timer_.as_ref().expect("timer_").borrow().get_wall_time()
    }

    /// `setup(lp_name, lp, options, simplex_iteration_count)`.
    pub fn setup(&mut self, lp_name: &[u8], lp: &HighsLp, options: &HighsOptions, simplex_iteration_count_: HighsInt) {
        self.num_row = lp.num_row_;
        self.num_col = lp.num_col_;
        self.num_tot = self.num_row + self.num_col;
        self.model_name_ = lp.model_name_.clone();
        self.lp_name_ = lp_name.to_vec();
        let level = options.highs_analysis_level;
        self.analyse_lp_data = (K_HIGHS_ANALYSIS_LEVEL_MODEL_DATA as HighsInt & level) != 0;
        self.analyse_simplex_summary_data = (K_HIGHS_ANALYSIS_LEVEL_SOLVER_SUMMARY_DATA as HighsInt & level) != 0;
        self.analyse_simplex_runtime_data = (K_HIGHS_ANALYSIS_LEVEL_SOLVER_RUNTIME_DATA as HighsInt & level) != 0;
        self.analyse_factor_data = (K_HIGHS_ANALYSIS_LEVEL_NLA_DATA as HighsInt & level) != 0;
        self.analyse_simplex_data = self.analyse_simplex_summary_data || self.analyse_simplex_runtime_data;
        self.highs_run_time = 0.0;
        self.last_user_log_time = -K_HIGHS_INF;
        self.delta_user_log_time = 5e0;
        self.setup_simplex_time(options);
        self.setup_factor_time(options);
        self.an_iter_it0 = simplex_iteration_count_;
        self.messaging(&options.log_options);
        self.timeless_log = options.timeless_log;
        self.col_aq_density = 0.0;
        self.row_ep_density = 0.0;
        self.row_ap_density = 0.0;
        self.row_dse_density = 0.0;
        self.col_steepest_edge_density = 0.0;
        self.col_basic_feasibility_change_density = 0.0;
        self.row_basic_feasibility_change_density = 0.0;
        self.col_bfrt_density = 0.0;
        self.primal_col_density = 0.0;
        self.dual_col_density = 1.0;
        self.tran_stage.resize(u(NUM_TRAN_STAGE_TYPE), TranStageAnalysis::default());
        let names: [&[u8]; 6] = [b"FTRAN lower", b"FTRAN upper FT", b"FTRAN upper", b"BTRAN upper", b"BTRAN upper FT", b"BTRAN lower"];
        for (k, name) in names.iter().enumerate() {
            self.tran_stage[k].name_ = name.to_vec();
        }
        for stage in self.tran_stage.iter_mut() {
            initialise_scatter_data(20, &mut stage.rhs_density_);
            stage.num_decision_ = 0;
            stage.num_wrong_original_sparse_decision_ = 0;
            stage.num_wrong_original_hyper_decision_ = 0;
            stage.num_wrong_new_sparse_decision_ = 0;
            stage.num_wrong_new_hyper_decision_ = 0;
        }
        let n = u(NUM_TRAN_STAGE_TYPE);
        self.original_start_density_tolerance.resize(n, 0.0);
        self.new_start_density_tolerance.resize(n, 0.0);
        self.historical_density_tolerance.resize(n, 0.0);
        self.predicted_density_tolerance.resize(n, 0.0);
        for t in 0..n {
            self.original_start_density_tolerance[t] = 0.05;
            self.new_start_density_tolerance[t] = 0.05;
        }
        self.historical_density_tolerance[u(TRAN_STAGE_FTRAN_LOWER)] = 0.15;
        self.historical_density_tolerance[u(TRAN_STAGE_FTRAN_UPPER)] = 0.10;
        self.historical_density_tolerance[u(TRAN_STAGE_BTRAN_UPPER)] = 0.10;
        self.historical_density_tolerance[u(TRAN_STAGE_BTRAN_LOWER)] = 0.15;
        self.predicted_density_tolerance[u(TRAN_STAGE_FTRAN_LOWER)] = 0.10;
        self.predicted_density_tolerance[u(TRAN_STAGE_FTRAN_UPPER)] = 0.10;
        self.predicted_density_tolerance[u(TRAN_STAGE_BTRAN_UPPER)] = 0.10;
        self.predicted_density_tolerance[u(TRAN_STAGE_BTRAN_LOWER)] = 0.10;
        let dual_edge_weight_strategy = options.simplex_dual_edge_weight_strategy;
        if dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_CHOOSE
            || dual_edge_weight_strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_STEEPEST_EDGE
        {
            self.num_dual_steepest_edge_weight_check = 0;
            self.num_dual_steepest_edge_weight_reject = 0;
            self.num_wrong_low_dual_steepest_edge_weight = 0;
            self.num_wrong_high_dual_steepest_edge_weight = 0;
            self.average_frequency_low_dual_steepest_edge_weight = 0.0;
            self.average_frequency_high_dual_steepest_edge_weight = 0.0;
            self.average_log_low_dual_steepest_edge_weight_error = 0.0;
            self.average_log_high_dual_steepest_edge_weight_error = 0.0;
            self.max_average_frequency_low_dual_steepest_edge_weight = 0.0;
            self.max_average_frequency_high_dual_steepest_edge_weight = 0.0;
            self.max_sum_average_frequency_extreme_dual_steepest_edge_weight = 0.0;
            self.max_average_log_low_dual_steepest_edge_weight_error = 0.0;
            self.max_average_log_high_dual_steepest_edge_weight_error = 0.0;
            self.max_sum_average_log_extreme_dual_steepest_edge_weight_error = 0.0;
        }
        self.num_devex_framework = 0;
        self.num_iteration_report_since_last_header = -1;
        self.num_invert_report_since_last_header = -1;
        self.entering_variable = -1;
        self.pivotal_row_index = -1;
        self.average_concurrency = -1.0;
        self.average_fraction_of_possible_minor_iterations_performed = -1.0;
        self.sum_multi_chosen = 0;
        self.sum_multi_finished = 0;
        if self.analyse_simplex_summary_data {
            self.an_iter_prev_it = simplex_iteration_count_;
            let op_names: [(HighsInt, &[u8]); 10] = [
                (K_SIMPLEX_NLA_BTRAN_FULL, b"BTRAN Full"),
                (K_SIMPLEX_NLA_PRICE_FULL, b"PRICE Full"),
                (K_SIMPLEX_NLA_BTRAN_BASIC_FEASIBILITY_CHANGE, b"BTRAN BcFsCg"),
                (K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE, b"PRICE BcFsCg"),
                (K_SIMPLEX_NLA_BTRAN_EP, b"BTRAN e_p"),
                (K_SIMPLEX_NLA_PRICE_AP, b"PRICE a_p"),
                (K_SIMPLEX_NLA_FTRAN, b"FTRAN"),
                (K_SIMPLEX_NLA_FTRAN_BFRT, b"FTRAN BFRT"),
                (K_SIMPLEX_NLA_FTRAN_DSE, b"FTRAN DSE"),
                (K_SIMPLEX_NLA_BTRAN_PSE, b"BTRAN PSE"),
            ];
            for (k, name) in op_names {
                self.an_iter_op[u(k)].an_iter_op_name = name.to_vec();
            }
            for k in 0..K_NUM_SIMPLEX_NLA_OPERATION {
                let num_col = self.num_col;
                let num_row = self.num_row;
                let an_iter = &mut self.an_iter_op[u(k)];
                if k == K_SIMPLEX_NLA_PRICE_AP || k == K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE || k == K_SIMPLEX_NLA_PRICE_FULL {
                    an_iter.an_iter_op_hyper_cancel = 1.0;
                    an_iter.an_iter_op_hyper_tran = 1.0;
                    an_iter.an_iter_op_rs_dim = num_col;
                } else {
                    if k == K_SIMPLEX_NLA_BTRAN_EP || k == K_SIMPLEX_NLA_BTRAN_BASIC_FEASIBILITY_CHANGE || k == K_SIMPLEX_NLA_BTRAN_FULL {
                        an_iter.an_iter_op_hyper_cancel = K_HYPER_CANCEL;
                        an_iter.an_iter_op_hyper_tran = K_HYPER_BTRAN_U;
                    } else {
                        an_iter.an_iter_op_hyper_cancel = K_HYPER_CANCEL;
                        an_iter.an_iter_op_hyper_tran = K_HYPER_FTRAN_L;
                    }
                    an_iter.an_iter_op_rs_dim = num_row;
                }
                an_iter.an_iter_op_num_ca = 0;
                an_iter.an_iter_op_num_hyper_op = 0;
                an_iter.an_iter_op_num_hyper_rs = 0;
                an_iter.an_iter_op_sum_log10_rs_density = 0.0;
                initialise_value_distribution(b"", b"density ", 1e-8, 1.0, 10.0, &mut an_iter.an_iter_op_density);
            }
            let last_rebuild_reason = K_REBUILD_REASON_COUNT - 1;
            for k in 1..=last_rebuild_reason {
                self.an_iter_num_invert[u(k)] = 0;
            }
            self.num_col_price = 0;
            self.num_row_price = 0;
            self.num_row_price_with_switch = 0;
            self.num_primal_cycling_detections = 0;
            self.num_dual_cycling_detections = 0;
            self.num_quad_chuzc = 0;
            self.num_heap_chuzc = 0;
            self.sum_quad_chuzc_size = 0.0;
            self.sum_heap_chuzc_size = 0.0;
            self.max_quad_chuzc_size = 0;
            self.max_heap_chuzc_size = 0;
            self.num_improve_choose_column_row_call = 0;
            self.num_remove_pivot_from_pack = 0;
            self.num_correct_dual_primal_flip = 0;
            self.min_correct_dual_primal_flip_dual_infeasibility = K_HIGHS_INF;
            self.max_correct_dual_primal_flip = 0.0;
            self.num_correct_dual_cost_shift = 0;
            self.max_correct_dual_cost_shift_dual_infeasibility = 0.0;
            self.max_correct_dual_cost_shift = 0.0;
            self.net_num_single_cost_shift = 0;
            self.num_single_cost_shift = 0;
            self.max_single_cost_shift = 0.0;
            self.sum_single_cost_shift = 0.0;
            let last_edge_weight_mode = EdgeWeightMode::SteepestEdge as HighsInt;
            for k in 0..=last_edge_weight_mode {
                self.an_iter_num_ed_wt_it[u(k)] = 0;
            }
            self.an_iter_trace_num_rec = 0;
            self.an_iter_trace_iter_dl = 1;
            self.an_iter_trace[0].an_iter_trace_iter = self.an_iter_it0;
            self.an_iter_trace[0].an_iter_trace_time = self.wall_time();
            initialise_value_distribution(b"Primal step summary", b"", 1e-16, 1e16, 10.0, &mut self.primal_step_distribution);
            initialise_value_distribution(b"Dual step summary", b"", 1e-16, 1e16, 10.0, &mut self.dual_step_distribution);
            initialise_value_distribution(b"Simplex pivot summary", b"", 1e-8, 1e16, 10.0, &mut self.simplex_pivot_distribution);
            initialise_value_distribution(
                b"Factor pivot threshold summary",
                b"",
                K_MIN_PIVOT_THRESHOLD,
                K_MAX_PIVOT_THRESHOLD,
                K_PIVOT_THRESHOLD_CHANGE_FACTOR,
                &mut self.factor_pivot_threshold_distribution,
            );
            initialise_value_distribution(b"Numerical trouble summary", b"", 1e-16, 1.0, 10.0, &mut self.numerical_trouble_distribution);
            initialise_value_distribution(b"Edge weight error summary", b"", 1e-16, 1.0, 10.0, &mut self.edge_weight_error_distribution);
            initialise_value_distribution(b"", b"1 ", 1e-16, 1e16, 10.0, &mut self.cost_perturbation1_distribution);
            initialise_value_distribution(b"", b"2 ", 1e-16, 1e16, 10.0, &mut self.cost_perturbation2_distribution);
            initialise_value_distribution(b"FTRAN upper sparse summary - before", b"", 1e-8, 1.0, 10.0, &mut self.before_ftran_upper_sparse_density);
            // The original names these two "after" and "before" the other
            // way round from the members they initialise.
            initialise_value_distribution(b"FTRAN upper sparse summary - after", b"", 1e-8, 1.0, 10.0, &mut self.before_ftran_upper_hyper_density);
            initialise_value_distribution(b"FTRAN upper hyper-sparse summary - before", b"", 1e-8, 1.0, 10.0, &mut self.ftran_upper_sparse_density);
            initialise_value_distribution(b"FTRAN upper hyper-sparse summary - after", b"", 1e-8, 1.0, 10.0, &mut self.ftran_upper_hyper_density);
            initialise_value_distribution(b"Cleanup dual change summary", b"", 1e-16, 1e16, 10.0, &mut self.cleanup_dual_change_distribution);
            initialise_value_distribution(b"Cleanup primal change summary", b"", 1e-16, 1e16, 10.0, &mut self.cleanup_primal_step_distribution);
            initialise_value_distribution(b"Cleanup primal step summary", b"", 1e-16, 1e16, 10.0, &mut self.cleanup_primal_change_distribution);
            initialise_value_distribution(b"Cleanup dual step summary", b"", 1e-16, 1e16, 10.0, &mut self.cleanup_dual_step_distribution);
        }
    }

    /// `setupSimplexTime(options)`.
    pub fn setup_simplex_time(&mut self, options: &HighsOptions) {
        self.analyse_simplex_time = (K_HIGHS_ANALYSIS_LEVEL_SOLVER_TIME as HighsInt & options.highs_analysis_level) != 0;
        if self.analyse_simplex_time {
            self.thread_simplex_clocks.clear();
            for _ in 0..NUM_THREADS {
                self.thread_simplex_clocks.push(HighsTimerClock { timer_pointer_: self.timer_.clone(), clock_: Vec::new() });
            }
            let simplex_timer = SimplexTimer;
            for clock in self.thread_simplex_clocks.iter_mut() {
                simplex_timer.initialise_simplex_clocks(clock);
            }
        }
    }

    /// `setupFactorTime(options)`.
    pub fn setup_factor_time(&mut self, options: &HighsOptions) {
        self.analyse_factor_time = (K_HIGHS_ANALYSIS_LEVEL_NLA_TIME as HighsInt & options.highs_analysis_level) != 0;
        if self.analyse_factor_time {
            self.thread_factor_clocks.clear();
            for _ in 0..NUM_THREADS {
                self.thread_factor_clocks.push(HighsTimerClock { timer_pointer_: self.timer_.clone(), clock_: Vec::new() });
            }
            self.pointer_serial_factor_clocks = true;
            let factor_timer = FactorTimer;
            for clock in self.thread_factor_clocks.iter_mut() {
                factor_timer.initialise_factor_clocks(clock);
            }
        } else {
            self.pointer_serial_factor_clocks = false;
        }
    }

    /// `messaging(log_options)`.
    pub fn messaging(&mut self, log_options_: &HighsLogOptions) {
        self.log_options = log_options_.clone();
    }

    /// `iterationReport()`.
    pub fn iteration_report(&mut self) {
        if self.log_options.log_dev_level() < K_ITERATION_REPORT_LOG_TYPE as HighsInt {
            return;
        }
        let header = self.num_iteration_report_since_last_header < 0 || self.num_iteration_report_since_last_header > 49;
        if header {
            self.iteration_report_header(header);
            self.num_iteration_report_since_last_header = 0;
        }
        self.iteration_report_header(false);
    }

    /// `invertReport()`.
    pub fn invert_report(&mut self) {
        if self.log_options.log_dev_level() != 0 {
            let header = self.num_invert_report_since_last_header < 0
                || self.num_invert_report_since_last_header > 49
                || self.num_iteration_report_since_last_header >= 0;
            if header {
                self.invert_report_header(header);
                self.num_invert_report_since_last_header = 0;
            }
            self.invert_report_header(false);
            if self.rebuild_reason == 0 {
                self.num_iteration_report_since_last_header = -1;
            }
        } else {
            let force = false;
            self.user_invert_report(force);
        }
    }

    /// `invertReport(header)`.
    pub fn invert_report_header(&mut self, header: bool) {
        self.analysis_log.clear();
        self.report_algorithm_phase(header);
        self.report_iteration_objective(header);
        if self.analyse_simplex_runtime_data {
            if self.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_MULTI {
                self.report_threads(header);
                self.report_multi(header);
            }
            self.report_density(header);
        }
        self.report_infeasibility(header);
        self.report_invert(header);
        highs_log_dev(&self.log_options, HighsLogType::Info, "%s\n", &[Arg::S(&self.analysis_log)]);
        if !header {
            self.num_invert_report_since_last_header += 1;
        }
    }

    /// `userInvertReport(force)`.
    pub fn user_invert_report(&mut self, force: bool) {
        if self.last_user_log_time < 0.0 {
            let header = true;
            self.user_invert_report_header(header, force);
        }
        self.user_invert_report_header(false, force);
    }

    /// `userInvertReport(header, force)`.
    pub fn user_invert_report_header(&mut self, header: bool, force: bool) {
        self.highs_run_time = if self.timeless_log {
            self.highs_run_time + 1.0
        } else {
            self.timer_.as_ref().expect("timer_").borrow().read(0)
        };
        if !force && self.highs_run_time < self.last_user_log_time + self.delta_user_log_time {
            return;
        }
        self.analysis_log.clear();
        self.report_iteration_objective(header);
        self.report_infeasibility(header);
        if !self.timeless_log {
            self.report_run_time(header, self.highs_run_time);
        }
        highs_log_user(&self.log_options, HighsLogType::Info, "%s\n", &[Arg::S(&self.analysis_log)]);
        if !header {
            self.last_user_log_time = self.highs_run_time;
        }
        if self.highs_run_time > 200.0 * self.delta_user_log_time {
            self.delta_user_log_time *= 10.0;
        }
    }

    /// `dualSteepestEdgeWeightError(computed_edge_weight, updated_edge_weight)`.
    pub fn dual_steepest_edge_weight_error(&mut self, computed_edge_weight: f64, updated_edge_weight: f64) {
        let k_weight_error_threshold = 4.0;
        let accept_weight = updated_edge_weight >= K_ACCEPT_DSE_WEIGHT_THRESHOLD * computed_edge_weight;
        let mut low_weight_error: HighsInt = 0;
        let mut high_weight_error: HighsInt = 0;
        let weight_error;
        self.num_dual_steepest_edge_weight_check += 1;
        if !accept_weight {
            self.num_dual_steepest_edge_weight_reject += 1;
        }
        if updated_edge_weight < computed_edge_weight {
            weight_error = computed_edge_weight / updated_edge_weight;
            if weight_error > k_weight_error_threshold {
                low_weight_error = 1;
            }
            self.average_log_low_dual_steepest_edge_weight_error =
                0.99 * self.average_log_low_dual_steepest_edge_weight_error + 0.01 * log(weight_error);
        } else {
            weight_error = updated_edge_weight / computed_edge_weight;
            if weight_error > k_weight_error_threshold {
                high_weight_error = 1;
            }
            self.average_log_high_dual_steepest_edge_weight_error =
                0.99 * self.average_log_high_dual_steepest_edge_weight_error + 0.01 * log(weight_error);
        }
        self.average_frequency_low_dual_steepest_edge_weight =
            0.99 * self.average_frequency_low_dual_steepest_edge_weight + 0.01 * low_weight_error as f64;
        self.average_frequency_high_dual_steepest_edge_weight =
            0.99 * self.average_frequency_high_dual_steepest_edge_weight + 0.01 * high_weight_error as f64;
        self.max_average_frequency_low_dual_steepest_edge_weight =
            max(self.max_average_frequency_low_dual_steepest_edge_weight, self.average_frequency_low_dual_steepest_edge_weight);
        self.max_average_frequency_high_dual_steepest_edge_weight =
            max(self.max_average_frequency_high_dual_steepest_edge_weight, self.average_frequency_high_dual_steepest_edge_weight);
        self.max_sum_average_frequency_extreme_dual_steepest_edge_weight = max(
            self.max_sum_average_frequency_extreme_dual_steepest_edge_weight,
            self.average_frequency_low_dual_steepest_edge_weight + self.average_frequency_high_dual_steepest_edge_weight,
        );
        self.max_average_log_low_dual_steepest_edge_weight_error =
            max(self.max_average_log_low_dual_steepest_edge_weight_error, self.average_log_low_dual_steepest_edge_weight_error);
        self.max_average_log_high_dual_steepest_edge_weight_error =
            max(self.max_average_log_high_dual_steepest_edge_weight_error, self.average_log_high_dual_steepest_edge_weight_error);
        self.max_sum_average_log_extreme_dual_steepest_edge_weight_error = max(
            self.max_sum_average_log_extreme_dual_steepest_edge_weight_error,
            self.average_log_low_dual_steepest_edge_weight_error + self.average_log_high_dual_steepest_edge_weight_error,
        );
        // (The original's report here is guarded by a constant false.)
    }

    /// `predictEndDensity(tran_stage_id, start_density, end_density)`.
    pub fn predict_end_density(&self, tran_stage_type: HighsInt, start_density: f64, end_density: &mut f64) -> bool {
        predict_from_scatter_data(&self.tran_stage[u(tran_stage_type)].rhs_density_, start_density, end_density, false)
    }

    /// `afterTranStage(...)`. (Its reports are guarded by a constant false
    /// in the original.)
    #[allow(clippy::too_many_arguments)]
    pub fn after_tran_stage(
        &mut self,
        tran_stage_type: HighsInt,
        start_density: f64,
        end_density: f64,
        _historical_density: f64,
        predicted_end_density: f64,
        use_solve_sparse_original_hfactor_logic: bool,
        use_solve_sparse_new_hfactor_logic: bool,
    ) {
        let stage = &mut self.tran_stage[u(tran_stage_type)];
        let k_max_hyper_density = 0.1;
        if predicted_end_density > 0.0 {
            stage.num_decision_ += 1;
            if end_density <= k_max_hyper_density {
                if use_solve_sparse_original_hfactor_logic {
                    stage.num_wrong_original_sparse_decision_ += 1;
                }
                if use_solve_sparse_new_hfactor_logic {
                    stage.num_wrong_new_sparse_decision_ += 1;
                }
            } else {
                if !use_solve_sparse_original_hfactor_logic {
                    stage.num_wrong_original_hyper_decision_ += 1;
                }
                if !use_solve_sparse_new_hfactor_logic {
                    stage.num_wrong_new_hyper_decision_ += 1;
                }
            }
        }
        update_scatter_data(start_density, end_density, &mut stage.rhs_density_);
        regress_scatter_data(&mut stage.rhs_density_);
    }

    /// `simplexTimerStart(simplex_clock, thread_id)`.
    pub fn simplex_timer_start(&self, simplex_clock: HighsInt, thread_id: HighsInt) {
        if !self.analyse_simplex_time {
            return;
        }
        let c = &self.thread_simplex_clocks[u(thread_id)];
        c.timer_pointer_.as_ref().expect("timer_pointer_").borrow_mut().start(c.clock_[u(simplex_clock)]);
    }

    /// `simplexTimerStop(simplex_clock, thread_id)`.
    pub fn simplex_timer_stop(&self, simplex_clock: HighsInt, thread_id: HighsInt) {
        if !self.analyse_simplex_time {
            return;
        }
        let c = &self.thread_simplex_clocks[u(thread_id)];
        c.timer_pointer_.as_ref().expect("timer_pointer_").borrow_mut().stop(c.clock_[u(simplex_clock)]);
    }

    /// `simplexTimerRunning(simplex_clock, thread_id)`.
    pub fn simplex_timer_running(&self, simplex_clock: HighsInt, thread_id: HighsInt) -> bool {
        if !self.analyse_simplex_time {
            return false;
        }
        let c = &self.thread_simplex_clocks[u(thread_id)];
        c.timer_pointer_.as_ref().expect("timer_pointer_").borrow().clock_start[u(c.clock_[u(simplex_clock)])] < 0.0
    }

    /// `simplexTimerNumCall(simplex_clock, thread_id)`.
    pub fn simplex_timer_num_call(&self, simplex_clock: HighsInt, thread_id: HighsInt) -> HighsInt {
        if !self.analyse_simplex_time {
            return -1;
        }
        let c = &self.thread_simplex_clocks[u(thread_id)];
        c.timer_pointer_.as_ref().expect("timer_pointer_").borrow().clock_num_call[u(c.clock_[u(simplex_clock)])]
    }

    /// `simplexTimerRead(simplex_clock, thread_id)`.
    pub fn simplex_timer_read(&self, simplex_clock: HighsInt, thread_id: HighsInt) -> f64 {
        if !self.analyse_simplex_time {
            return -1.0;
        }
        let c = &self.thread_simplex_clocks[u(thread_id)];
        c.timer_pointer_.as_ref().expect("timer_pointer_").borrow().read(c.clock_[u(simplex_clock)])
    }

    /// `getThreadFactorTimerClockPointer()`.
    pub fn get_thread_factor_timer_clock_pointer(&self) -> Option<&HighsTimerClock> {
        if self.analyse_factor_time {
            // thread_num() is 0 under serial semantics.
            Some(&self.thread_factor_clocks[0])
        } else {
            None
        }
    }

    /// `iterationRecord()`.
    pub fn iteration_record(&mut self) {
        let an_iter_cu_it = self.simplex_iteration_count;
        if self.rebuild_reason > 0 {
            self.an_iter_num_invert[u(self.rebuild_reason)] += 1;
        }
        if an_iter_cu_it > self.an_iter_prev_it {
            self.an_iter_num_ed_wt_it[self.edge_weight_mode as usize] += an_iter_cu_it - self.an_iter_prev_it;
        }
        let num_rec = u(self.an_iter_trace_num_rec);
        if self.simplex_iteration_count == self.an_iter_trace[num_rec].an_iter_trace_iter + self.an_iter_trace_iter_dl {
            if self.an_iter_trace_num_rec == K_AN_ITER_TRACE_MAX_NUM_REC {
                for rec in 1..=u(K_AN_ITER_TRACE_MAX_NUM_REC / 2) {
                    self.an_iter_trace[rec] = self.an_iter_trace[2 * rec];
                }
                self.an_iter_trace_num_rec /= 2;
                self.an_iter_trace_iter_dl *= 2;
            } else {
                self.an_iter_trace_num_rec += 1;
                let rec = self.new_trace_record();
                self.an_iter_trace[u(self.an_iter_trace_num_rec)] = rec;
            }
        }
        self.an_iter_prev_it = an_iter_cu_it;
        update_value_distribution(self.primal_step, &mut self.cleanup_primal_step_distribution);
        update_value_distribution(self.dual_step, &mut self.cleanup_dual_step_distribution);
        update_value_distribution(self.primal_step, &mut self.primal_step_distribution);
        update_value_distribution(self.dual_step, &mut self.dual_step_distribution);
        update_value_distribution(self.pivot_value_from_column, &mut self.simplex_pivot_distribution);
        update_value_distribution(self.factor_pivot_threshold, &mut self.factor_pivot_threshold_distribution);
        if self.numerical_trouble >= 0.0 {
            update_value_distribution(self.numerical_trouble, &mut self.numerical_trouble_distribution);
        }
        update_value_distribution(self.edge_weight_error, &mut self.edge_weight_error_distribution);
    }

    /// The trace record that `iterationRecord` and `summaryReport` fill in:
    /// the original writes the fields of the next record in place. Entries
    /// it does not set keep their old values, so this starts from the
    /// record being overwritten.
    fn new_trace_record(&self) -> AnIterTraceRec {
        let mut rec = self.an_iter_trace[u(self.an_iter_trace_num_rec)];
        rec.an_iter_trace_iter = self.simplex_iteration_count;
        rec.an_iter_trace_time = self.wall_time();
        rec.an_iter_trace_multi = if self.average_fraction_of_possible_minor_iterations_performed > 0.0 {
            self.average_fraction_of_possible_minor_iterations_performed
        } else {
            0.0
        };
        rec.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN)] = self.col_aq_density;
        rec.an_iter_trace_density[u(K_SIMPLEX_NLA_BTRAN_EP)] = self.row_ep_density;
        rec.an_iter_trace_density[u(K_SIMPLEX_NLA_PRICE_AP)] = self.row_ap_density;
        rec.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN_BFRT)] = self.col_aq_density;
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            rec.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN_DSE)] = self.row_dse_density;
            rec.an_iter_trace_density[u(K_SIMPLEX_NLA_BTRAN_PSE)] = self.col_steepest_edge_density;
            rec.an_iter_trace_costly_dse = self.costly_dse_measure;
        } else {
            rec.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN_DSE)] = 0.0;
            rec.an_iter_trace_costly_dse = 0.0;
        }
        rec.an_iter_trace_simplex_strategy = self.simplex_strategy;
        rec.an_iter_trace_edge_weight_mode = self.edge_weight_mode as HighsInt;
        rec
    }

    /// `iterationRecordMajor()`. Domain: `multi_chosen > 0`.
    pub fn iteration_record_major(&mut self) {
        self.sum_multi_chosen += self.multi_chosen;
        self.sum_multi_finished += self.multi_finished;
        let fraction = 1.0 * self.multi_finished as f64 / self.multi_chosen as f64;
        if self.average_fraction_of_possible_minor_iterations_performed < 0.0 {
            self.average_fraction_of_possible_minor_iterations_performed = fraction;
        } else {
            self.average_fraction_of_possible_minor_iterations_performed = K_RUNNING_AVERAGE_MULTIPLIER * fraction
                + (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * self.average_fraction_of_possible_minor_iterations_performed;
        }
        if self.average_concurrency < 0.0 {
            self.average_concurrency = self.num_concurrency as f64;
        } else {
            self.average_concurrency = K_RUNNING_AVERAGE_MULTIPLIER * self.num_concurrency as f64
                + (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * self.average_concurrency;
        }
    }

    /// `operationRecordBefore(operation_type, vector, historical_density)`.
    pub fn operation_record_before_vector(&mut self, operation_type: HighsInt, vector: &HVector, historical_density: f64) {
        self.operation_record_before(operation_type, vector.count, historical_density);
    }

    /// `operationRecordBefore(operation_type, current_count, historical_density)`.
    pub fn operation_record_before(&mut self, operation_type: HighsInt, current_count: HighsInt, historical_density: f64) {
        let current_density = 1.0 * current_count as f64 / self.num_row as f64;
        let an_iter = &mut self.an_iter_op[u(operation_type)];
        an_iter.an_iter_op_num_ca += 1;
        if current_density <= an_iter.an_iter_op_hyper_cancel && historical_density <= an_iter.an_iter_op_hyper_tran {
            an_iter.an_iter_op_num_hyper_op += 1;
        }
    }

    /// `operationRecordAfter(operation_type, vector)`.
    pub fn operation_record_after_vector(&mut self, operation_type: HighsInt, vector: &HVector) {
        self.operation_record_after(operation_type, vector.count);
    }

    /// `operationRecordAfter(operation_type, result_count)`.
    pub fn operation_record_after(&mut self, operation_type: HighsInt, result_count: HighsInt) {
        let an_iter = &mut self.an_iter_op[u(operation_type)];
        let result_density = 1.0 * result_count as f64 / an_iter.an_iter_op_rs_dim as f64;
        if result_density <= K_HYPER_RESULT {
            an_iter.an_iter_op_num_hyper_rs += 1;
        }
        if result_density > 0.0 {
            an_iter.an_iter_op_sum_log10_rs_density += log(result_density) / log(10.0);
        }
        update_value_distribution(result_density, &mut an_iter.an_iter_op_density);
    }

    /// `summaryReport()`.
    pub fn summary_report(&mut self) {
        let f = HIGHSINT_FORMAT;
        let an_iter_num_iter = self.simplex_iteration_count - self.an_iter_it0;
        if an_iter_num_iter <= 0 {
            return;
        }
        printf(
            &format!("\nAnalysis of %{f} iterations (%{f} to %{f})\n"),
            &[hi(an_iter_num_iter), hi(self.an_iter_it0 + 1), hi(self.simplex_iteration_count)],
        );
        for (mode, name) in [(EdgeWeightMode::SteepestEdge, "DSE"), (EdgeWeightMode::Devex, "Dvx"), (EdgeWeightMode::Dantzig, "Dan")] {
            let lc = self.an_iter_num_ed_wt_it[mode as usize];
            if lc > 0 {
                printf(&format!("{name} for %12{f} (%3{f}%%) iterations\n"), &[hi(lc), hi((100 * lc) / an_iter_num_iter)]);
            }
        }
        for k in 0..u(K_NUM_SIMPLEX_NLA_OPERATION) {
            let an_iter = &self.an_iter_op[k];
            let lc_num_ca = an_iter.an_iter_op_num_ca;
            printf(&format!("\n%-10s performed %{f} times\n"), &[Arg::S(&an_iter.an_iter_op_name), hi(an_iter.an_iter_op_num_ca)]);
            if lc_num_ca > 0 {
                let lc_hyper_op = an_iter.an_iter_op_num_hyper_op;
                let lc_hyper_rs = an_iter.an_iter_op_num_hyper_rs;
                let pct_hyper_op = (100 * lc_hyper_op) / lc_num_ca;
                let pct_hyper_rs = (100 * lc_hyper_rs) / lc_num_ca;
                let lc_rs_density = pow(10.0, an_iter.an_iter_op_sum_log10_rs_density / lc_num_ca as f64);
                let lc_an_iter_op_rs_dim = an_iter.an_iter_op_rs_dim;
                let lc_num_nnz = f64_to_highs_int(lc_rs_density * lc_an_iter_op_rs_dim as f64);
                printf(&format!("%12{f} hyper-sparse operations (%3{f}%%)\n"), &[hi(lc_hyper_op), hi(pct_hyper_op)]);
                printf(&format!("%12{f} hyper-sparse results    (%3{f}%%)\n"), &[hi(lc_hyper_rs), hi(pct_hyper_rs)]);
                printf(
                    &format!("%12g density of result (%{f} / %{f} nonzeros)\n"),
                    &[Arg::F(lc_rs_density), hi(lc_num_nnz), hi(lc_an_iter_op_rs_dim)],
                );
                log_value_distribution(&self.log_options, &an_iter.an_iter_op_density, an_iter.an_iter_op_rs_dim);
            }
        }
        let mut num_invert: HighsInt = 0;
        let last_rebuild_reason = K_REBUILD_REASON_COUNT - 1;
        for k in 1..=last_rebuild_reason {
            num_invert += self.an_iter_num_invert[u(k)];
        }
        if num_invert > 0 {
            printf(
                &format!("\nInvert    performed %{f} times: average frequency = %{f}\n"),
                &[hi(num_invert), hi(an_iter_num_iter / num_invert)],
            );
            let reasons: [(HighsInt, &str); 7] = [
                (K_REBUILD_REASON_UPDATE_LIMIT_REACHED, "update limit reached"),
                (K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT, "pseudo-clock"),
                (K_REBUILD_REASON_POSSIBLY_OPTIMAL, "possibly optimal"),
                (K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED, "possibly primal unbounded"),
                (K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED, "possibly dual unbounded"),
                (K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS, "possibly singular basis"),
                (K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX, "primal infeasible in primal simplex"),
            ];
            for (reason, text) in reasons {
                let lc = self.an_iter_num_invert[u(reason)];
                if lc > 0 {
                    printf(
                        &format!("%12{f} (%3{f}%%) Invert operations due to {text}\n"),
                        &[hi(lc), hi((100 * lc) / num_invert)],
                    );
                }
            }
        }
        let su_price = self.num_col_price + self.num_row_price + self.num_row_price_with_switch;
        if su_price > 0 {
            printf(&format!("\n%12{f} Price operations:\n"), &[hi(su_price)]);
            printf(&format!("%12{f} Col Price      (%3{f}%%)\n"), &[hi(self.num_col_price), hi((100 * self.num_col_price) / su_price)]);
            printf(&format!("%12{f} Row Price      (%3{f}%%)\n"), &[hi(self.num_row_price), hi((100 * self.num_row_price) / su_price)]);
            printf(
                &format!("%12{f} Row PriceWSw   (%3{f}%%)\n"),
                &[hi(self.num_row_price_with_switch), hi(100 * self.num_row_price_with_switch / su_price)],
            );
        }
        printf(
            &format!("\n%12{f} (%3{f}%%) costly DSE        iterations\n"),
            &[hi(self.num_costly_dse_iteration), hi((100 * self.num_costly_dse_iteration) / an_iter_num_iter)],
        );
        if self.num_devex_framework != 0 {
            printf("\nDevex summary\n", &[]);
            printf(&format!("%12{f} Devex frameworks\n"), &[hi(self.num_devex_framework)]);
            printf(
                &format!("%12{f} average number of iterations\n"),
                &[hi(self.an_iter_num_ed_wt_it[EdgeWeightMode::Devex as usize] / self.num_devex_framework)],
            );
        }
        if self.num_primal_cycling_detections + self.num_dual_cycling_detections != 0 {
            printf(&format!("\nCycling detected %{f} times:"), &[hi(self.num_primal_cycling_detections + self.num_dual_cycling_detections)]);
            if self.num_primal_cycling_detections != 0 {
                printf(&format!("%{f} in primal simplex"), &[hi(self.num_primal_cycling_detections)]);
                if self.num_dual_cycling_detections != 0 {
                    printf("; ", &[]);
                }
            }
            if self.num_dual_cycling_detections != 0 {
                printf(&format!("%{f} in dual simplex"), &[hi(self.num_dual_cycling_detections)]);
            }
            printf("\n", &[]);
        }
        let average_quad_chuzc_size = if self.num_quad_chuzc != 0 { self.sum_quad_chuzc_size / self.num_quad_chuzc as f64 } else { 0.0 };
        let average_heap_chuzc_size = if self.num_heap_chuzc != 0 { self.sum_heap_chuzc_size / self.num_heap_chuzc as f64 } else { 0.0 };
        if self.num_quad_chuzc + self.num_heap_chuzc != 0 {
            printf("\nQuad/heap CHUZC summary\n", &[]);
            if self.num_quad_chuzc != 0 {
                printf(
                    &format!("%12{f} quad CHUZC: average / max = %d / %{f}\n"),
                    &[hi(self.num_quad_chuzc), Arg::I(f64_to_i32(average_quad_chuzc_size) as i64), hi(self.max_quad_chuzc_size)],
                );
            }
            if self.num_heap_chuzc != 0 {
                printf(
                    &format!("%12{f} heap CHUZC: average / max = %d / %{f}\n"),
                    &[hi(self.num_heap_chuzc), Arg::I(f64_to_i32(average_heap_chuzc_size) as i64), hi(self.max_heap_chuzc_size)],
                );
            }
        }
        printf(
            &format!("\ngrepQuadHeapChuzc,%s,%s, %{f}, ,%d,%{f}, %{f}, ,%d,%{f}\n"),
            &[
                Arg::S(&self.model_name_),
                Arg::S(&self.lp_name_),
                hi(self.num_quad_chuzc),
                Arg::I(f64_to_i32(average_quad_chuzc_size) as i64),
                hi(self.max_quad_chuzc_size),
                hi(self.num_heap_chuzc),
                Arg::I(f64_to_i32(average_heap_chuzc_size) as i64),
                hi(self.max_heap_chuzc_size),
            ],
        );
        if self.num_improve_choose_column_row_call >= 0 {
            printf("\nDual_CHUZC: Number of improve CHUZC row calls =  %d\n", &[Arg::I(self.num_improve_choose_column_row_call as i32 as i64)]);
            printf("Dual_CHUZC: Number of pivots removed from pack = %d\n", &[Arg::I(self.num_remove_pivot_from_pack as i32 as i64)]);
        }
        if self.num_correct_dual_primal_flip + self.num_correct_dual_cost_shift + self.num_single_cost_shift != 0 {
            printf("\nFlip/shift summary\n", &[]);
            if self.num_correct_dual_primal_flip != 0 {
                printf(
                    &format!("%12{f}   correct dual primal flips (max = %g) for min dual infeasibility = %g\n"),
                    &[
                        hi(self.num_correct_dual_primal_flip),
                        Arg::F(self.max_correct_dual_primal_flip),
                        Arg::F(self.min_correct_dual_primal_flip_dual_infeasibility),
                    ],
                );
            }
            if self.num_correct_dual_cost_shift != 0 {
                printf(
                    &format!("%12{f}   correct dual  cost shifts (max = %g) for max dual infeasibility = %g\n"),
                    &[
                        hi(self.num_correct_dual_cost_shift),
                        Arg::F(self.max_correct_dual_cost_shift),
                        Arg::F(self.max_correct_dual_cost_shift_dual_infeasibility),
                    ],
                );
            }
            if self.num_single_cost_shift != 0 {
                printf(
                    &format!("%12{f}   single        cost shifts (sum / max = %g / %g)\n"),
                    &[hi(self.num_single_cost_shift), Arg::F(self.sum_single_cost_shift), Arg::F(self.max_single_cost_shift)],
                );
            }
        }
        printf(
            &format!("\ngrepFlipShift,%s,%s,%{f},%g,%g,%{f},%g,%g,%{f},%g,%g\n"),
            &[
                Arg::S(&self.model_name_),
                Arg::S(&self.lp_name_),
                hi(self.num_correct_dual_primal_flip),
                Arg::F(self.max_correct_dual_primal_flip),
                Arg::F(self.min_correct_dual_primal_flip_dual_infeasibility),
                hi(self.num_correct_dual_cost_shift),
                Arg::F(self.max_correct_dual_cost_shift),
                Arg::F(self.max_correct_dual_cost_shift_dual_infeasibility),
                hi(self.num_single_cost_shift),
                Arg::F(self.sum_single_cost_shift),
                Arg::F(self.max_single_cost_shift),
            ],
        );
        if self.sum_multi_chosen > 0 {
            let pct_minor_iterations_performed = (100 * self.sum_multi_finished) / self.sum_multi_chosen;
            printf("\nPAMI summary: for average of %0.1g threads \n", &[Arg::F(self.average_concurrency)]);
            printf(&format!("%12{f} Major iterations\n"), &[hi(self.multi_iteration_count)]);
            printf(&format!("%12{f} Minor iterations\n"), &[hi(self.sum_multi_finished)]);
            printf(
                &format!("%12{f} Total rows chosen: performed %3{f}%% of possible minor iterations\n\n"),
                &[hi(self.sum_multi_chosen), hi(pct_minor_iterations_performed)],
            );
        }
        highs_log_dev(&self.log_options, HighsLogType::Info, "\nCost perturbation summary\n", &[]);
        let lo = &self.log_options;
        log_value_distribution(lo, &self.cost_perturbation1_distribution, 0);
        log_value_distribution(lo, &self.cost_perturbation2_distribution, 0);
        log_value_distribution(lo, &self.before_ftran_upper_sparse_density, self.num_row);
        log_value_distribution(lo, &self.ftran_upper_sparse_density, self.num_row);
        log_value_distribution(lo, &self.before_ftran_upper_hyper_density, self.num_row);
        log_value_distribution(lo, &self.ftran_upper_hyper_density, self.num_row);
        log_value_distribution(lo, &self.primal_step_distribution, 0);
        log_value_distribution(lo, &self.dual_step_distribution, 0);
        log_value_distribution(lo, &self.simplex_pivot_distribution, 0);
        log_value_distribution(lo, &self.factor_pivot_threshold_distribution, 0);
        log_value_distribution(lo, &self.numerical_trouble_distribution, 0);
        log_value_distribution(lo, &self.edge_weight_error_distribution, 0);
        log_value_distribution(lo, &self.cleanup_dual_change_distribution, 0);
        log_value_distribution(lo, &self.cleanup_primal_step_distribution, 0);
        log_value_distribution(lo, &self.cleanup_dual_step_distribution, 0);
        log_value_distribution(lo, &self.cleanup_primal_change_distribution, 0);
        if self.an_iter_trace_iter_dl >= 100 {
            let add_extra_record = self.simplex_iteration_count > self.an_iter_trace[u(self.an_iter_trace_num_rec)].an_iter_trace_iter;
            if add_extra_record {
                self.an_iter_trace_num_rec += 1;
                let rec = self.new_trace_record();
                self.an_iter_trace[u(self.an_iter_trace_num_rec)] = rec;
            }
            let mut su_multi_values = 0.0;
            let mut su_dse_values = 0.0;
            let mut su_pse_values = 0.0;
            for rec in 1..=u(self.an_iter_trace_num_rec) {
                let r = &self.an_iter_trace[rec];
                su_multi_values += r.an_iter_trace_multi.abs();
                su_dse_values += r.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN_DSE)].abs();
                su_pse_values += r.an_iter_trace_density[u(K_SIMPLEX_NLA_BTRAN_PSE)].abs();
            }
            let report_multi = su_multi_values > 0.0;
            let rp_dual_steepest_edge = su_dse_values > 0.0;
            let rp_primal_steepest_edge = su_pse_values > 0.0;
            printf("\n Iteration speed analysis\n", &[]);
            let mut fm_iter = self.an_iter_trace[0].an_iter_trace_iter;
            let mut fm_time = self.an_iter_trace[0].an_iter_trace_time;
            printf("        Iter (      FmIter:      ToIter)      Time      Iter/sec ", &[]);
            if report_multi {
                printf("| PAMI ", &[]);
            }
            printf("| C_Aq R_Ep R_Ap ", &[]);
            if rp_dual_steepest_edge {
                printf(" DSE ", &[]);
            }
            if rp_primal_steepest_edge {
                printf(" PSE ", &[]);
            }
            printf("| EdWt ", &[]);
            if rp_dual_steepest_edge {
                printf("| CostlyDse\n", &[]);
            } else {
                printf("\n", &[]);
            }
            for rec in 1..=u(self.an_iter_trace_num_rec) {
                let r = self.an_iter_trace[rec];
                let to_iter = r.an_iter_trace_iter;
                let to_time = r.an_iter_trace_time;
                let dl_iter = to_iter - fm_iter;
                if rec < u(self.an_iter_trace_num_rec) && dl_iter != self.an_iter_trace_iter_dl {
                    printf(&format!("STRANGE: %{f} = dlIter != AnIterTraceIterDl = %{f}\n"), &[hi(dl_iter), hi(self.an_iter_trace_iter_dl)]);
                }
                let dl_time = to_time - fm_time;
                let mut iter_speed: HighsInt = 0;
                if dl_time > 0.0 {
                    iter_speed = f64_to_highs_int(dl_iter as f64 / dl_time);
                }
                let lc_edge_weight_mode = r.an_iter_trace_edge_weight_mode;
                let str_edge_weight_mode: &[u8] = if lc_edge_weight_mode == EdgeWeightMode::SteepestEdge as HighsInt {
                    b"DSE"
                } else if lc_edge_weight_mode == EdgeWeightMode::Devex as HighsInt {
                    b"Dvx"
                } else if lc_edge_weight_mode == EdgeWeightMode::Dantzig as HighsInt {
                    b"Dan"
                } else {
                    b"XXX"
                };
                printf(
                    &format!("%12{f} (%12{f}:%12{f}) %9.4f  %12{f} "),
                    &[hi(dl_iter), hi(fm_iter), hi(to_iter), Arg::F(dl_time), hi(iter_speed)],
                );
                if report_multi {
                    let pct = f64_to_highs_int(100.0 * r.an_iter_trace_multi);
                    printf(&format!("|  %3{f} "), &[hi(pct)]);
                }
                printf("|", &[]);
                self.print_one_density(r.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN)]);
                self.print_one_density(r.an_iter_trace_density[u(K_SIMPLEX_NLA_BTRAN_EP)]);
                self.print_one_density(r.an_iter_trace_density[u(K_SIMPLEX_NLA_PRICE_AP)]);
                if rp_dual_steepest_edge {
                    let use_dse_density = if lc_edge_weight_mode == EdgeWeightMode::SteepestEdge as HighsInt {
                        r.an_iter_trace_density[u(K_SIMPLEX_NLA_FTRAN_DSE)]
                    } else {
                        0.0
                    };
                    self.print_one_density(use_dse_density);
                }
                printf(" |  %3s ", &[Arg::S(str_edge_weight_mode)]);
                if rp_dual_steepest_edge {
                    printf("|     ", &[]);
                    let use_costly_dse =
                        if lc_edge_weight_mode == EdgeWeightMode::SteepestEdge as HighsInt { r.an_iter_trace_costly_dse } else { 0.0 };
                    self.print_one_density(use_costly_dse);
                }
                printf("\n", &[]);
                fm_iter = to_iter;
                fm_time = to_time;
            }
            printf("\n", &[]);
            if add_extra_record {
                self.an_iter_trace_num_rec -= 1;
            }
        }
    }

    /// `summaryReportFactor()`.
    pub fn summary_report_factor(&self) {
        let f = HIGHSINT_FORMAT;
        for stage in &self.tran_stage {
            print_scatter_data_regression_comparison(&stage.name_, &stage.rhs_density_);
            if stage.num_decision_ == 0 {
                return;
            }
            printf(&format!("Of %10{f} Sps/Hyper decisions made using regression:\n"), &[hi(stage.num_decision_)]);
            printf(
                &format!("   %10{f} wrong sparseTRAN; %10{f} wrong hyperTRAN: using original logic\n"),
                &[hi(stage.num_wrong_original_sparse_decision_), hi(stage.num_wrong_original_hyper_decision_)],
            );
            printf(
                &format!("   %10{f} wrong sparseTRAN; %10{f} wrong hyperTRAN: using new      logic\n"),
                &[hi(stage.num_wrong_new_sparse_decision_), hi(stage.num_wrong_new_hyper_decision_)],
            );
        }
    }

    /// `reportSimplexTimer()`. Domain: `analyse_simplex_time`.
    pub fn report_simplex_timer(&self) {
        let simplex_timer = SimplexTimer;
        simplex_timer.report_simplex_inner_clock(&self.thread_simplex_clocks[0], -1.0);
    }

    /// `reportFactorTimer()`. Domain: `analyse_factor_time`. With one thread
    /// the all-threads report is skipped, as in the original.
    pub fn report_factor_timer(&mut self) {
        let f = HIGHSINT_FORMAT;
        let factor_timer = FactorTimer;
        let max_threads = NUM_THREADS;
        for i in 0..max_threads {
            printf(&format!("reportFactorTimer: HFactor clocks for thread %{f} / %{f}\n"), &[hi(i), hi(max_threads - 1)]);
            factor_timer.report_factor_clock(&self.thread_factor_clocks[u(i)]);
        }
        if max_threads > 1 {
            let timer_pointer = self.thread_factor_clocks[0].timer_pointer_.clone();
            let mut all_factor_clocks = HighsTimerClock { timer_pointer_: timer_pointer.clone(), clock_: Vec::new() };
            factor_timer.initialise_factor_clocks(&mut all_factor_clocks);
            let t = timer_pointer.expect("timer_pointer_");
            {
                let mut timer = t.borrow_mut();
                for i in 0..max_threads {
                    let thread_clock = &self.thread_factor_clocks[u(i)].clock_;
                    for clock_id in 0..u(FACTOR_NUM_CLOCK) {
                        let all_i = u(all_factor_clocks.clock_[clock_id]);
                        let thread_i = u(thread_clock[clock_id]);
                        timer.clock_num_call[all_i] += timer.clock_num_call[thread_i];
                        timer.clock_time[all_i] += timer.clock_time[thread_i];
                    }
                }
            }
            printf(&format!("reportFactorTimer: HFactor clocks for all %{f} threads\n"), &[hi(max_threads)]);
            factor_timer.report_factor_clock(&all_factor_clocks);
        }
    }

    /// `updateInvertFormData(factor)`. Domain: `basis_matrix_num_el != 0`.
    pub fn update_invert_form_data(&mut self, factor: &HFactor) {
        self.num_invert += 1;
        let invert_fill_factor = (1.0 * factor.invert_num_el as f64) / factor.basis_matrix_num_el as f64;
        self.sum_invert_fill_factor += invert_fill_factor;
        self.running_average_invert_fill_factor = 0.95 * self.running_average_invert_fill_factor + 0.05 * invert_fill_factor;
        let kernel_relative_dim = (1.0 * factor.kernel_dim as f64) / self.num_row as f64;
        if factor.kernel_dim != 0 {
            self.num_kernel += 1;
            self.max_kernel_dim = max(kernel_relative_dim, self.max_kernel_dim);
            self.sum_kernel_dim += kernel_relative_dim;
            self.running_average_kernel_dim = 0.95 * self.running_average_kernel_dim + 0.05 * kernel_relative_dim;
            let kernel_invert_num_el = factor.invert_num_el - (factor.basis_matrix_num_el - factor.kernel_num_el) - factor.kernel_dim;
            let kernel_fill_factor = (1.0 * kernel_invert_num_el as f64) / (factor.kernel_num_el + factor.kernel_dim) as f64;
            self.sum_kernel_fill_factor += kernel_fill_factor;
            self.running_average_kernel_fill_factor = 0.95 * self.running_average_kernel_fill_factor + 0.05 * kernel_fill_factor;
            let k_major_kernel_relative_dim_threshold = 0.1;
            if kernel_relative_dim > k_major_kernel_relative_dim_threshold {
                self.num_major_kernel += 1;
                self.sum_major_kernel_fill_factor += kernel_fill_factor;
                self.running_average_major_kernel_fill_factor =
                    0.95 * self.running_average_major_kernel_fill_factor + 0.05 * kernel_fill_factor;
            }
        }
    }

    /// `reportInvertFormData()`.
    pub fn report_invert_form_data(&self) {
        let f = HIGHSINT_FORMAT;
        printf(
            &format!("grep_kernel,%s,%s,%{f},%{f},%{f},"),
            &[Arg::S(&self.model_name_), Arg::S(&self.lp_name_), hi(self.num_invert), hi(self.num_kernel), hi(self.num_major_kernel)],
        );
        if self.num_kernel != 0 {
            printf("%g", &[Arg::F(self.sum_kernel_dim / self.num_kernel as f64)]);
        }
        printf(",%g,%g,", &[Arg::F(self.running_average_kernel_dim), Arg::F(self.max_kernel_dim)]);
        if self.num_invert != 0 {
            printf("Fill-in,%g", &[Arg::F(self.sum_invert_fill_factor / self.num_invert as f64)]);
        }
        printf(",", &[]);
        if self.num_kernel != 0 {
            printf("%g", &[Arg::F(self.sum_kernel_fill_factor / self.num_kernel as f64)]);
        }
        printf(",", &[]);
        if self.num_major_kernel != 0 {
            printf("%g", &[Arg::F(self.sum_major_kernel_fill_factor / self.num_major_kernel as f64)]);
        }
        printf(
            ",%g,%g,%g\n",
            &[
                Arg::F(self.running_average_invert_fill_factor),
                Arg::F(self.running_average_kernel_fill_factor),
                Arg::F(self.running_average_major_kernel_fill_factor),
            ],
        );
    }

    /// `iterationReport(header)` (private in the original).
    pub fn iteration_report_header(&mut self, header: bool) {
        self.analysis_log.clear();
        if !header {
            if self.dual_algorithm() {
                if self.pivotal_row_index < 0 {
                    return;
                }
            } else if self.entering_variable < 0 {
                return;
            }
        }
        self.report_algorithm_phase(header);
        self.report_iteration_objective(header);
        if self.analyse_simplex_runtime_data {
            self.report_density(header);
            self.report_iteration_data(header);
            self.report_infeasibility(header);
        }
        highs_log_dev(&self.log_options, K_ITERATION_REPORT_LOG_TYPE, "%s\n", &[Arg::S(&self.analysis_log)]);
        if !header {
            self.num_iteration_report_since_last_header += 1;
        }
    }

    fn push_fmt(&mut self, format: &str, args: &[Arg]) {
        let s = highs_format_to_string(format, args);
        self.analysis_log.extend_from_slice(&s);
    }

    fn report_algorithm_phase(&mut self, header: bool) {
        if header {
            self.analysis_log.extend_from_slice(b"     ");
        } else {
            let algorithm_name: &[u8] = if self.dual_algorithm() { b"Du" } else { b"Pr" };
            let phase = self.solve_phase;
            self.push_fmt(&format!("%2sPh%1{}", HIGHSINT_FORMAT), &[Arg::S(algorithm_name), hi(phase)]);
        }
    }

    fn report_iteration_objective(&mut self, header: bool) {
        if header {
            self.analysis_log.extend_from_slice(b"  Iteration        Objective    ");
        } else {
            let (it, obj) = (self.simplex_iteration_count, self.objective_value);
            self.push_fmt(&format!(" %10{} %20.10e", HIGHSINT_FORMAT), &[hi(it), Arg::F(obj)]);
        }
    }

    fn report_infeasibility(&mut self, header: bool) {
        let f = HIGHSINT_FORMAT;
        if header {
            self.analysis_log.extend_from_slice(b" Infeasibilities num(sum)");
        } else {
            if self.num_primal_infeasibility <= K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT
                || self.sum_primal_infeasibility >= K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE
            {
                return;
            }
            let (np, sp) = (self.num_primal_infeasibility, self.sum_primal_infeasibility);
            if self.solve_phase == 1 {
                self.push_fmt(&format!(" Ph1: %{f}(%g)"), &[hi(np), Arg::F(sp)]);
            } else {
                self.push_fmt(&format!(" Pr: %{f}(%g)"), &[hi(np), Arg::F(sp)]);
            }
            if self.sum_dual_infeasibility > 0.0 {
                let (nd, sd) = (self.num_dual_infeasibility, self.sum_dual_infeasibility);
                self.push_fmt(&format!("; Du: %{f}(%g)"), &[hi(nd), Arg::F(sd)]);
            }
        }
    }

    fn report_threads(&mut self, header: bool) {
        let f = HIGHSINT_FORMAT;
        if header {
            self.push_fmt(" Concurr.", &[]);
        } else if self.num_concurrency > 0 {
            let (a, b, c) = (self.min_concurrency, self.num_concurrency, self.max_concurrency);
            self.push_fmt(&format!(" %2{f}|%2{f}|%2{f}"), &[hi(a), hi(b), hi(c)]);
        } else {
            self.push_fmt("   |  |  ", &[]);
        }
    }

    fn report_multi(&mut self, header: bool) {
        if header {
            self.push_fmt("  Multi", &[]);
        } else if self.average_fraction_of_possible_minor_iterations_performed >= 0.0 {
            let v = f64_to_highs_int(100.0 * self.average_fraction_of_possible_minor_iterations_performed);
            self.push_fmt(&format!("   %3{}%%", HIGHSINT_FORMAT), &[hi(v)]);
        } else {
            self.push_fmt("       ", &[]);
        }
    }

    fn report_one_density(&mut self, density: f64) {
        let log_10_density = self.int_log10(density);
        if log_10_density > -99 {
            self.push_fmt(&format!(" %4{}", HIGHSINT_FORMAT), &[hi(log_10_density)]);
        } else {
            self.push_fmt("     ", &[]);
        }
    }

    fn print_one_density(&self, density: f64) {
        let log_10_density = self.int_log10(density);
        if log_10_density > -99 {
            printf(&format!(" %4{}", HIGHSINT_FORMAT), &[hi(log_10_density)]);
        } else {
            printf("     ", &[]);
        }
    }

    fn report_density(&mut self, header: bool) {
        let rp_steepest_edge = self.edge_weight_mode == EdgeWeightMode::SteepestEdge;
        if header {
            self.push_fmt(" C_Aq R_Ep R_Ap", &[]);
            if rp_steepest_edge {
                self.push_fmt(" S_Ed", &[]);
            } else {
                self.push_fmt("     ", &[]);
            }
        } else {
            self.report_one_density(self.col_aq_density);
            self.report_one_density(self.row_ep_density);
            self.report_one_density(self.row_ap_density);
            let use_steepest_edge_density = if rp_steepest_edge {
                if self.simplex_strategy == K_SIMPLEX_STRATEGY_PRIMAL {
                    self.col_steepest_edge_density
                } else {
                    self.row_dse_density
                }
            } else {
                0.0
            };
            self.report_one_density(use_steepest_edge_density);
        }
    }

    fn report_invert(&mut self, header: bool) {
        if header {
            return;
        }
        self.analysis_log.push(b' ');
        let s = self.rebuild_reason_string.clone();
        self.analysis_log.extend_from_slice(&s);
    }

    fn report_iteration_data(&mut self, header: bool) {
        let f = HIGHSINT_FORMAT;
        if header {
            self.push_fmt("     EnC     LvC     LvR        ThDu        ThPr        DlPr       NumCk          Aa", &[]);
        } else if self.pivotal_row_index >= 0 {
            let (e, l, p) = (self.entering_variable, self.leaving_variable, self.pivotal_row_index);
            self.push_fmt(&format!(" %7{f} %7{f} %7{f}"), &[hi(e), hi(l), hi(p)]);
            if self.entering_variable >= 0 {
                let args =
                    [Arg::F(self.dual_step), Arg::F(self.primal_step), Arg::F(self.primal_delta), Arg::F(self.numerical_trouble), Arg::F(self.pivot_value_from_column)];
                self.push_fmt(" %11.4g %11.4g %11.4g %11.4g %11.4g", &args);
            } else {
                let d = self.primal_delta;
                self.push_fmt("                         %11.4g                        ", &[Arg::F(d)]);
            }
        } else {
            let args = [hi(self.entering_variable), hi(self.leaving_variable), hi(self.pivotal_row_index), Arg::F(self.dual_step), Arg::F(self.primal_step)];
            self.push_fmt(&format!(" %7{f} %7{f} %7{f} %11.4g %11.4g                                    "), &args);
        }
    }

    /// `reportRunTime`: the release build (`NDEBUG`) prints `%.1fs`.
    fn report_run_time(&mut self, header: bool, run_time: f64) {
        if header {
            return;
        }
        self.push_fmt(" %.1fs", &[Arg::F(run_time)]);
    }

    fn int_log10(&self, v: f64) -> HighsInt {
        f64_to_highs_int(if v > 0.0 { -2.0 * log(v) / log(10.0) } else { 99.0 })
    }

    fn dual_algorithm(&self) -> bool {
        self.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL
            || self.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_TASKS
            || self.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL_MULTI
    }
}
