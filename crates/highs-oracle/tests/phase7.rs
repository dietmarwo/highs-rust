//! Phase 7 equivalence gate: the simplex solver against the reference
//! library. As in Phases 5 and 6, each test builds programs (streams of
//! operations with their arguments); the shim (`shim/phase7.cpp`) runs a
//! program with the reference library, the functions below run it with the
//! port, and the dumps, logs and standard outputs must be equal.
//!
//! Stage 7a: `HighsSimplexAnalysis` (program 1), the `HSimplex` utilities
//! and simplex structs (program 2), the `SimplexTimer` clocks (program 3).

mod harness;
#[path = "phase7_mods/lp_solver.rs"] mod lp_solver;
#[path = "phase7_mods/lp_solver_mutant_edges.rs"] mod lp_solver_mutant_edges;
#[path = "phase7_mods/solve_lp_mutant_edges.rs"] mod solve_lp_mutant_edges;

use harness::*;
use highs_oracle::dump::Dump;
use highs_oracle::ffi5::{Prog, Reader};
use highs_oracle::ffi7::run;
use highs_oracle::{Gen, Tally};
use highs_rust::cxx::printf::capture_printf;
use highs_rust::cxx::ub;
use highs_rust::lp_data::hconst::HighsBasisStatus;
use highs_rust::lp_data::highs_info::HighsInfo;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::lp_data::hstruct::{HighsBasis, HighsScale};
use highs_rust::simplex::highs_simplex_analysis::*;
use highs_rust::simplex::hsimplex::*;
use highs_rust::simplex::hsimplex_debug::{debug_dual_chuzc_fail_heap, debug_dual_chuzc_fail_quad0, debug_dual_chuzc_fail_quad1};
use highs_rust::util::hset::HSet;
use highs_rust::simplex::hsimplex_report::report_simplex_phase_iterations;
use highs_rust::simplex::simplex_const::*;
use highs_rust::simplex::simplex_struct::*;
use highs_rust::simplex::simplex_timer::SimplexTimer;
use highs_rust::lp_data::highs_analysis::HighsTimerClock;
use highs_rust::util::hfactor::HFactor;
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_timer::HighsTimer;
use highs_rust::util::highs_utils::{HighsScatterData, HighsValueDistribution};
use std::cell::RefCell;
use std::rc::Rc;

fn pick<T: Copy>(g: &mut Gen, v: &[T]) -> T {
    v[g.below(v.len() as u64) as usize]
}

fn s_of(r: &mut Reader) -> Vec<u8> {
    r.s()
}

// ---------------------------------------------------------------------
// Program 1: HighsSimplexAnalysis

fn dump_vd(o: &mut Dump, k: &str, v: &HighsValueDistribution) {
    o.str(&format!("{k}.distribution_name"), &v.distribution_name_);
    o.str(&format!("{k}.value_name"), &v.value_name_);
    o.i(&format!("{k}.num_count"), v.num_count_ as i64);
    o.i(&format!("{k}.num_zero"), v.num_zero_ as i64);
    o.i(&format!("{k}.num_one"), v.num_one_ as i64);
    o.d(&format!("{k}.min_value"), v.min_value_);
    o.d(&format!("{k}.max_value"), v.max_value_);
    o.vd(&format!("{k}.limit"), &v.limit_);
    o.vi(&format!("{k}.count"), &v.count_);
    o.i(&format!("{k}.sum_count"), v.sum_count_ as i64);
}

fn dump_sd(o: &mut Dump, k: &str, v: &HighsScatterData) {
    o.i(&format!("{k}.max_num_point"), v.max_num_point_ as i64);
    o.i(&format!("{k}.num_point"), v.num_point_ as i64);
    o.i(&format!("{k}.last_point"), v.last_point_ as i64);
    o.vd(&format!("{k}.value0"), &v.value0_);
    o.vd(&format!("{k}.value1"), &v.value1_);
    o.i(&format!("{k}.have_regression_coeff"), v.have_regression_coeff_ as i64);
    o.d(&format!("{k}.linear_coeff0"), v.linear_coeff0_);
    o.d(&format!("{k}.linear_coeff1"), v.linear_coeff1_);
    o.d(&format!("{k}.linear_regression_error"), v.linear_regression_error_);
    o.d(&format!("{k}.log_coeff0"), v.log_coeff0_);
    o.d(&format!("{k}.log_coeff1"), v.log_coeff1_);
    o.d(&format!("{k}.log_regression_error"), v.log_regression_error_);
    for (name, x) in [
        ("num_error_comparison", v.num_error_comparison_),
        ("num_awful_linear", v.num_awful_linear_),
        ("num_awful_log", v.num_awful_log_),
        ("num_bad_linear", v.num_bad_linear_),
        ("num_bad_log", v.num_bad_log_),
        ("num_fair_linear", v.num_fair_linear_),
        ("num_fair_log", v.num_fair_log_),
        ("num_better_linear", v.num_better_linear_),
        ("num_better_log", v.num_better_log_),
    ] {
        o.i(&format!("{k}.{name}"), x as i64);
    }
}

/// Mirror of the shim's `dump_analysis`.
fn dump_analysis(o: &mut Dump, a: &HighsSimplexAnalysis) {
    o.i("numRow", a.num_row as i64);
    o.i("numCol", a.num_col as i64);
    o.i("numTot", a.num_tot as i64);
    o.str("model_name_", &a.model_name_);
    o.str("lp_name_", &a.lp_name_);
    o.i("analyse_lp_data", a.analyse_lp_data as i64);
    o.i("analyse_simplex_summary_data", a.analyse_simplex_summary_data as i64);
    o.i("analyse_simplex_runtime_data", a.analyse_simplex_runtime_data as i64);
    o.i("analyse_simplex_time", a.analyse_simplex_time as i64);
    o.i("analyse_factor_data", a.analyse_factor_data as i64);
    o.i("analyse_factor_time", a.analyse_factor_time as i64);
    o.i("analyse_simplex_data", a.analyse_simplex_data as i64);
    o.i("pointer_serial_factor_clocks", a.pointer_serial_factor_clocks as i64);
    o.i("simplex_strategy", a.simplex_strategy as i64);
    o.i("edge_weight_mode", a.edge_weight_mode as i64);
    o.i("solve_phase", a.solve_phase as i64);
    o.i("simplex_iteration_count", a.simplex_iteration_count as i64);
    o.i("devex_iteration_count", a.devex_iteration_count as i64);
    o.i("pivotal_row_index", a.pivotal_row_index as i64);
    o.i("leaving_variable", a.leaving_variable as i64);
    o.i("entering_variable", a.entering_variable as i64);
    o.i("rebuild_reason", a.rebuild_reason as i64);
    o.str("rebuild_reason_string", &a.rebuild_reason_string);
    let ds = [
        a.reduced_rhs_value,
        a.reduced_cost_value,
        a.edge_weight,
        a.edge_weight_error,
        a.primal_delta,
        a.primal_step,
        a.dual_step,
        a.pivot_value_from_column,
        a.pivot_value_from_row,
        a.factor_pivot_threshold,
        a.numerical_trouble,
        a.objective_value,
        a.sum_primal_infeasibility,
        a.sum_dual_infeasibility,
        a.max_dual_phase_1_lp_dual_infeasibility,
        a.sum_dual_phase_1_lp_dual_infeasibility,
        a.col_aq_density,
        a.row_ep_density,
        a.row_ap_density,
        a.row_dse_density,
        a.col_steepest_edge_density,
        a.col_basic_feasibility_change_density,
        a.row_basic_feasibility_change_density,
        a.col_bfrt_density,
        a.primal_col_density,
        a.dual_col_density,
        a.costly_dse_measure,
        a.sum_quad_chuzc_size,
        a.sum_heap_chuzc_size,
        a.min_correct_dual_primal_flip_dual_infeasibility,
        a.max_correct_dual_primal_flip,
        a.max_correct_dual_cost_shift_dual_infeasibility,
        a.max_correct_dual_cost_shift,
        a.max_single_cost_shift,
        a.sum_single_cost_shift,
        a.average_frequency_low_dual_steepest_edge_weight,
        a.average_frequency_high_dual_steepest_edge_weight,
        a.average_log_low_dual_steepest_edge_weight_error,
        a.average_log_high_dual_steepest_edge_weight_error,
        a.max_average_frequency_low_dual_steepest_edge_weight,
        a.max_average_frequency_high_dual_steepest_edge_weight,
        a.max_sum_average_frequency_extreme_dual_steepest_edge_weight,
        a.max_average_log_low_dual_steepest_edge_weight_error,
        a.max_average_log_high_dual_steepest_edge_weight_error,
        a.max_sum_average_log_extreme_dual_steepest_edge_weight_error,
        a.highs_run_time,
        a.last_user_log_time,
        a.delta_user_log_time,
        a.average_concurrency,
        a.average_fraction_of_possible_minor_iterations_performed,
        a.max_kernel_dim,
        a.sum_kernel_dim,
        a.running_average_kernel_dim,
        a.sum_invert_fill_factor,
        a.sum_kernel_fill_factor,
        a.sum_major_kernel_fill_factor,
        a.running_average_invert_fill_factor,
        a.running_average_kernel_fill_factor,
        a.running_average_major_kernel_fill_factor,
    ];
    for (k, d) in ds.iter().enumerate() {
        o.d(&format!("d{k}"), *d);
    }
    let is: [i64; 42] = [
        a.num_primal_infeasibility as i64,
        a.num_dual_infeasibility as i64,
        a.num_dual_phase_1_lp_dual_infeasibility as i64,
        a.num_devex_framework as i64,
        a.num_costly_dse_iteration as i64,
        a.multi_iteration_count as i64,
        a.multi_chosen as i64,
        a.multi_finished as i64,
        a.min_concurrency as i64,
        a.num_concurrency as i64,
        a.max_concurrency as i64,
        a.num_col_price as i64,
        a.num_row_price as i64,
        a.num_row_price_with_switch as i64,
        a.num_primal_cycling_detections as i64,
        a.num_dual_cycling_detections as i64,
        a.num_quad_chuzc as i64,
        a.num_heap_chuzc as i64,
        a.max_quad_chuzc_size as i64,
        a.max_heap_chuzc_size as i64,
        a.num_improve_choose_column_row_call as i64,
        a.num_remove_pivot_from_pack as i64,
        a.num_correct_dual_primal_flip as i64,
        a.num_correct_dual_cost_shift as i64,
        a.net_num_single_cost_shift as i64,
        a.num_single_cost_shift as i64,
        a.num_dual_steepest_edge_weight_check as i64,
        a.num_dual_steepest_edge_weight_reject as i64,
        a.num_wrong_low_dual_steepest_edge_weight as i64,
        a.num_wrong_high_dual_steepest_edge_weight as i64,
        a.num_invert_report_since_last_header as i64,
        a.num_iteration_report_since_last_header as i64,
        a.timeless_log as i64,
        a.sum_multi_chosen as i64,
        a.sum_multi_finished as i64,
        a.num_invert as i64,
        a.num_kernel as i64,
        a.num_major_kernel as i64,
        a.an_iter_it0 as i64,
        a.an_iter_prev_it as i64,
        a.an_iter_trace_num_rec as i64,
        a.an_iter_trace_iter_dl as i64,
    ];
    for (k, x) in is.iter().enumerate() {
        o.i(&format!("i{k}"), *x);
    }
    let vds: [(&str, &HighsValueDistribution); 16] = [
        ("before_ftran_upper_sparse_density", &a.before_ftran_upper_sparse_density),
        ("ftran_upper_sparse_density", &a.ftran_upper_sparse_density),
        ("before_ftran_upper_hyper_density", &a.before_ftran_upper_hyper_density),
        ("ftran_upper_hyper_density", &a.ftran_upper_hyper_density),
        ("cost_perturbation1_distribution", &a.cost_perturbation1_distribution),
        ("cost_perturbation2_distribution", &a.cost_perturbation2_distribution),
        ("cleanup_dual_change_distribution", &a.cleanup_dual_change_distribution),
        ("cleanup_primal_step_distribution", &a.cleanup_primal_step_distribution),
        ("cleanup_dual_step_distribution", &a.cleanup_dual_step_distribution),
        ("cleanup_primal_change_distribution", &a.cleanup_primal_change_distribution),
        ("primal_step_distribution", &a.primal_step_distribution),
        ("dual_step_distribution", &a.dual_step_distribution),
        ("simplex_pivot_distribution", &a.simplex_pivot_distribution),
        ("numerical_trouble_distribution", &a.numerical_trouble_distribution),
        ("factor_pivot_threshold_distribution", &a.factor_pivot_threshold_distribution),
        ("edge_weight_error_distribution", &a.edge_weight_error_distribution),
    ];
    for (k, v) in vds {
        dump_vd(o, k, v);
    }
    o.vd("original_start_density_tolerance", &a.original_start_density_tolerance);
    o.vd("new_start_density_tolerance", &a.new_start_density_tolerance);
    o.vd("historical_density_tolerance", &a.historical_density_tolerance);
    o.vd("predicted_density_tolerance", &a.predicted_density_tolerance);
    o.i("tran_stage.size", a.tran_stage.len() as i64);
    for (k, t) in a.tran_stage.iter().enumerate() {
        let p = format!("tran_stage{k}");
        o.str(&format!("{p}.name"), &t.name_);
        dump_sd(o, &format!("{p}.rhs_density"), &t.rhs_density_);
        o.i(&format!("{p}.num_decision"), t.num_decision_ as i64);
        o.i(&format!("{p}.nwos"), t.num_wrong_original_sparse_decision_ as i64);
        o.i(&format!("{p}.nwoh"), t.num_wrong_original_hyper_decision_ as i64);
        o.i(&format!("{p}.nwns"), t.num_wrong_new_sparse_decision_ as i64);
        o.i(&format!("{p}.nwnh"), t.num_wrong_new_hyper_decision_ as i64);
    }
    o.str("analysis_log", &a.analysis_log);
    for (k, r) in a.an_iter_op.iter().enumerate() {
        let p = format!("AnIterOp{k}");
        o.d(&format!("{p}.HyperCANCEL"), r.an_iter_op_hyper_cancel);
        o.d(&format!("{p}.HyperTRAN"), r.an_iter_op_hyper_tran);
        o.i(&format!("{p}.RsDim"), r.an_iter_op_rs_dim as i64);
        o.i(&format!("{p}.NumCa"), r.an_iter_op_num_ca as i64);
        o.i(&format!("{p}.NumHyperOp"), r.an_iter_op_num_hyper_op as i64);
        o.i(&format!("{p}.NumHyperRs"), r.an_iter_op_num_hyper_rs as i64);
        o.d(&format!("{p}.SumLog10RsDensity"), r.an_iter_op_sum_log10_rs_density);
        o.i(&format!("{p}.RsMxNNZ"), r.an_iter_op_rs_mx_nnz as i64);
        o.str(&format!("{p}.Name"), &r.an_iter_op_name);
        dump_vd(o, &format!("{p}.density"), &r.an_iter_op_density);
    }
    for (k, r) in a.an_iter_trace.iter().enumerate() {
        let p = format!("AnIterTrace{k}");
        o.d(&format!("{p}.Multi"), r.an_iter_trace_multi);
        for (j, d) in r.an_iter_trace_density.iter().enumerate() {
            o.d(&format!("{p}.Density{j}"), *d);
        }
        o.d(&format!("{p}.CostlyDse"), r.an_iter_trace_costly_dse);
        o.i(&format!("{p}.Iter"), r.an_iter_trace_iter as i64);
        o.i(&format!("{p}.strategy"), r.an_iter_trace_simplex_strategy as i64);
        o.i(&format!("{p}.edge_weight_mode"), r.an_iter_trace_edge_weight_mode as i64);
    }
    for (k, x) in a.an_iter_num_invert.iter().enumerate() {
        o.i(&format!("AnIterNumInvert{k}"), *x as i64);
    }
    for (k, x) in a.an_iter_num_ed_wt_it.iter().enumerate() {
        o.i(&format!("AnIterNumEdWtIt{k}"), *x as i64);
    }
}

struct AState {
    a: HighsSimplexAnalysis,
    factor: HFactor,
    opt: HighsOptions,
}

impl AState {
    fn new(opt: &HighsOptions) -> Self {
        let mut a = HighsSimplexAnalysis::new();
        a.timer_ = Some(Rc::new(RefCell::new(HighsTimer::new())));
        AState { a, factor: HFactor::default(), opt: opt.clone() }
    }
}

fn edge_mode(v: i64) -> EdgeWeightMode {
    match v {
        0 => EdgeWeightMode::Dantzig,
        1 => EdgeWeightMode::Devex,
        _ => EdgeWeightMode::SteepestEdge,
    }
}

fn step_analysis(st: &mut AState, r: &mut Reader, o: &mut Dump, dump_every: bool) {
    let op = r.i();
    o.i("op", op);
    let a = &mut st.a;
    match op {
        0 => {
            let mut lp = HighsLp::new();
            let lp_name = s_of(r);
            lp.model_name_ = s_of(r);
            lp.num_col_ = hint(r);
            lp.num_row_ = hint(r);
            st.opt.highs_analysis_level = hint(r);
            st.opt.simplex_dual_edge_weight_strategy = hint(r);
            st.opt.timeless_log = r.i() != 0;
            let it = hint(r);
            a.setup(&lp_name, &lp, &st.opt, it);
        }
        1 => {
            a.simplex_strategy = hint(r);
            a.edge_weight_mode = edge_mode(r.i());
            a.solve_phase = hint(r);
            a.simplex_iteration_count = hint(r);
            a.pivotal_row_index = hint(r);
            a.leaving_variable = hint(r);
            a.entering_variable = hint(r);
            a.rebuild_reason = hint(r);
            a.rebuild_reason_string = s_of(r);
            a.num_primal_infeasibility = hint(r);
            a.num_dual_infeasibility = hint(r);
            a.multi_chosen = hint(r);
            a.multi_finished = hint(r);
            a.min_concurrency = hint(r);
            a.num_concurrency = hint(r);
            a.max_concurrency = hint(r);
            a.num_col_price = hint(r);
            a.num_row_price = hint(r);
            a.num_row_price_with_switch = hint(r);
            a.num_costly_dse_iteration = hint(r);
            a.num_devex_framework = hint(r);
            a.num_primal_cycling_detections = hint(r);
            a.num_dual_cycling_detections = hint(r);
            a.num_quad_chuzc = hint(r);
            a.num_heap_chuzc = hint(r);
            a.max_quad_chuzc_size = hint(r);
            a.max_heap_chuzc_size = hint(r);
            a.num_improve_choose_column_row_call = hint(r);
            a.num_remove_pivot_from_pack = hint(r);
            a.num_correct_dual_primal_flip = hint(r);
            a.num_correct_dual_cost_shift = hint(r);
            a.num_single_cost_shift = hint(r);
            a.multi_iteration_count = hint(r);
            a.objective_value = r.d();
            a.sum_primal_infeasibility = r.d();
            a.sum_dual_infeasibility = r.d();
            a.col_aq_density = r.d();
            a.row_ep_density = r.d();
            a.row_ap_density = r.d();
            a.row_dse_density = r.d();
            a.col_steepest_edge_density = r.d();
            a.primal_delta = r.d();
            a.primal_step = r.d();
            a.dual_step = r.d();
            a.numerical_trouble = r.d();
            a.pivot_value_from_column = r.d();
            a.factor_pivot_threshold = r.d();
            a.edge_weight_error = r.d();
            a.costly_dse_measure = r.d();
            a.sum_quad_chuzc_size = r.d();
            a.sum_heap_chuzc_size = r.d();
            a.max_correct_dual_primal_flip = r.d();
            a.min_correct_dual_primal_flip_dual_infeasibility = r.d();
            a.max_correct_dual_cost_shift = r.d();
            a.max_correct_dual_cost_shift_dual_infeasibility = r.d();
            a.sum_single_cost_shift = r.d();
            a.max_single_cost_shift = r.d();
        }
        2 => a.iteration_report(),
        3 => a.invert_report(),
        4 => a.user_invert_report(r.i() != 0),
        5 => {
            let c = r.d();
            a.dual_steepest_edge_weight_error(c, r.d());
        }
        6 => {
            let t = hint(r);
            let (s, e, h, p) = (r.d(), r.d(), r.d(), r.d());
            let og = r.i() != 0;
            a.after_tran_stage(t, s, e, h, p, og, r.i() != 0);
        }
        7 => {
            let t = hint(r);
            let mut end = -1.0;
            o.i("predictEndDensity", a.predict_end_density(t, r.d(), &mut end) as i64);
            o.d("end_density", end);
        }
        8 => a.iteration_record(),
        9 => a.iteration_record_major(),
        10 => {
            let t = hint(r);
            let c = hint(r);
            a.operation_record_before(t, c, r.d());
        }
        11 => {
            let t = hint(r);
            a.operation_record_after(t, hint(r));
        }
        12 => a.summary_report(),
        13 => a.summary_report_factor(),
        14 => {
            st.factor.basis_matrix_num_el = hint(r);
            st.factor.invert_num_el = hint(r);
            st.factor.kernel_dim = hint(r);
            st.factor.kernel_num_el = hint(r);
            a.update_invert_form_data(&st.factor);
        }
        15 => a.report_invert_form_data(),
        16 => st.opt.log_dev_level.set(hint(r)),
        17 => a.messaging(&st.opt.log_options),
        _ => unreachable!("op {op}"),
    }
    if dump_every || !r.more() {
        dump_analysis(o, &st.a);
    }
}

fn run_analysis(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = AState::new(opt);
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_analysis(&mut st, &mut r, &mut o, true);
    }
    o
}

/// Appends `one` after running it on the generator's own copy of the
/// port's state (the analysis has no undefined behaviour to avoid; the
/// state answers the generator's domain questions).
fn apply(st: &mut AState, p: &mut Prog, one: Prog) {
    capture_printf(|| {
        let mut r = Reader::new(&one);
        while r.more() {
            step_analysis(st, &mut r, &mut Dump::default(), false);
        }
    });
    p.ia.extend_from_slice(&one.ia);
    p.da.extend_from_slice(&one.da);
    p.sa.extend_from_slice(&one.sa);
}

fn small_density(g: &mut Gen) -> f64 {
    pick(g, &[0.0, 1e-4, 0.003, 0.02, 0.05, 0.1, 0.12, 0.3, 0.7, 1.0])
}

fn gen_state_op(g: &mut Gen, one: &mut Prog, nr: HighsInt) {
    let it = g.below(200) as i64;
    one.i(1)
        .i(pick(g, &[1, 1, 2, 3, 4]))
        .i(g.below(3) as i64)
        .i(pick(g, &[1, 2, 2, -1, 0, 3]))
        .i(it)
        .i(pick(g, &[-1, 0, 1, 3, nr as i64]))
        .i(g.range_i64(-1, 10))
        .i(pick(g, &[-1, 0, 2, 7]))
        .i(pick(g, &[0, 0, 1, 2, 3, 7, 11]));
    let reasons: [&[u8]; 4] = [b"Possibly optimal", b"Update limit reached", b"", b"Synthetic clock"];
    one.s(pick(g, &reasons));
    one.i(pick(g, &[-1, 0, 3, 17])).i(pick(g, &[-1, 0, 2])).i(g.below(5) as i64).i(g.below(5) as i64);
    one.i(g.below(3) as i64).i(g.below(4) as i64).i(g.below(9) as i64);
    for _ in 0..16 {
        one.i(g.below(30) as i64);
    }
    one.i(g.below(10) as i64);
    one.d(pick(g, &[0.0, -1.5, 123.456789, 1e10, -3e-7]));
    one.d(pick(g, &[0.0, 2.5, 1e-9, 1e300, f64::INFINITY]));
    one.d(pick(g, &[0.0, 0.25, 3.0]));
    for _ in 0..5 {
        one.d(small_density(g));
    }
    for _ in 0..7 {
        one.d(pick(g, &[0.0, 1e-12, 0.5, 3.0, 1e8, -2.0]));
    }
    one.d(pick(g, &[0.0, 0.3, 0.9]));
    for _ in 0..8 {
        one.d(pick(g, &[0.0, 1.0, 4.5, 1e-3]));
    }
}

fn gen_analysis_program(g: &mut Gen, opt: &HighsOptions) -> Prog {
    let mut st = AState::new(opt);
    let mut p = Prog::default();
    let nr = pick(g, &[0, 1, 5, 40]);
    let nc = pick(g, &[0, 3, 30]);
    let level = pick(g, &[0, 0, 1, 2, 2, 4, 6, 16, 18, 22, 23]);
    let mut one = Prog::default();
    one.i(0)
        .s(pick(g, &[b"lp".as_slice(), b"".as_slice()]))
        .s(pick(g, &[b"model".as_slice(), b"".as_slice()]))
        .i(nc)
        .i(nr)
        .i(level)
        .i(pick(g, &[-1, 0, 1, 2]))
        .i(1)
        .i(g.below(50) as i64);
    apply(&mut st, &mut p, one);
    for _ in 0..g.below(40) {
        let mut one = Prog::default();
        let summary = st.a.analyse_simplex_summary_data;
        match g.below(18) {
            0 | 1 => gen_state_op(g, &mut one, nr as HighsInt),
            2 => {
                one.i(2);
            }
            3 => {
                one.i(3);
            }
            4 => {
                one.i(4).i(g.coin(50) as i64);
            }
            5 => {
                let c = pick(g, &[1.0, 0.5, 2.0, 100.0]);
                one.i(5).d(c).d(c * pick(g, &[1.0, 0.1, 10.0, 0.2, 5.0, 0.25]));
            }
            6 => {
                one.i(6)
                    .i(g.below(6) as i64)
                    .d(small_density(g))
                    .d(small_density(g))
                    .d(small_density(g))
                    .d(pick(g, &[0.0, -1.0, 0.05, 0.3]))
                    .i(g.coin(50) as i64)
                    .i(g.coin(50) as i64);
            }
            7 => {
                one.i(7).i(g.below(6) as i64).d(small_density(g));
            }
            8 if summary => {
                // An iteration count that sometimes extends the trace.
                let next = st.a.an_iter_trace[st.a.an_iter_trace_num_rec as usize].an_iter_trace_iter + st.a.an_iter_trace_iter_dl;
                let mut s = Prog::default();
                gen_state_op(g, &mut s, nr as HighsInt);
                if g.coin(60) {
                    s.ia[4] = next as i64;
                }
                apply(&mut st, &mut p, s);
                one.i(8);
            }
            9 if st.a.multi_chosen > 0 => {
                one.i(9);
            }
            10 if summary => {
                one.i(10).i(g.below(10) as i64).i(g.below(50) as i64).d(small_density(g));
            }
            11 if summary => {
                one.i(11).i(g.below(10) as i64).i(g.below(50) as i64);
            }
            12 if summary && st.a.an_iter_trace_iter_dl < 100 => {
                one.i(12);
            }
            13 => {
                one.i(13);
            }
            14 => {
                let b = 1 + g.below(100) as i64;
                let k = pick(g, &[0, 0, 3, 20]);
                one.i(14).i(b).i(b + g.below(50) as i64).i(k).i(if k > 0 { 1 + g.below(40) as i64 } else { 0 });
            }
            15 => {
                one.i(15);
            }
            16 => {
                one.i(16).i(pick(g, &[0, 1, 2, 3]));
            }
            17 => {
                one.i(17);
            }
            _ => {}
        }
        if !one.ia.is_empty() {
            apply(&mut st, &mut p, one);
        }
    }
    p
}

#[test]
fn analysis_operations_match() {
    let mut g = Gen::new(0x616e_616c);
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, 0);
    for case in 0..n(1500) {
        let dev: i32 = pick(&mut g, &[0, 1, 3]);
        gen_opt.log_dev_level.set(dev as HighsInt);
        let p = gen_analysis_program(&mut g, &gen_opt);
        check_opt(run, "analysis", case, 1, &p, dev, |p, opt| run_analysis(p, opt));
        t.cases += 1;
    }
    report(&t, "HighsSimplexAnalysis");
}

// ---------------------------------------------------------------------
// Program 2: HSimplex utilities and simplex structs

fn status(v: HighsInt) -> HighsBasisStatus {
    match v {
        0 => HighsBasisStatus::Lower,
        1 => HighsBasisStatus::Basic,
        2 => HighsBasisStatus::Upper,
        3 => HighsBasisStatus::Zero,
        _ => HighsBasisStatus::Nonbasic,
    }
}

fn dump_basis(o: &mut Dump, b: &SimplexBasis) {
    o.vi("basis.basicIndex_", &b.basic_index_);
    o.vi("basis.nonbasicFlag_", &b.nonbasic_flag_);
    o.vi("basis.nonbasicMove_", &b.nonbasic_move_);
    o.i("basis.hash", b.hash as i64);
    o.i("basis.debug_id", b.debug_id as i64);
    o.i("basis.debug_update_count", b.debug_update_count as i64);
    o.str("basis.debug_origin_name", &b.debug_origin_name);
}

fn dump_ray(o: &mut Dump, k: &str, r: &HighsRayRecord) {
    o.i(&format!("{k}.index"), r.index as i64);
    o.i(&format!("{k}.sign"), r.sign as i64);
    o.vd(&format!("{k}.value"), &r.value);
}

#[derive(Default)]
struct HState {
    lp: HighsLp,
    basis: SimplexBasis,
    hbasis: HighsBasis,
    info: HighsSimplexInfo,
    scale: HighsScale,
    highs_info: HighsInfo,
    r1: HighsRayRecord,
    r2: HighsRayRecord,
    cost_scale: f64,
}

fn step_hsimplex(st: &mut HState, r: &mut Reader, o: &mut Dump, opt: &mut HighsOptions, dump_every: bool) {
    let op = r.i();
    o.i("op", op);
    match op {
        0 => {
            st.lp.num_col_ = hint(r);
            st.lp.num_row_ = hint(r);
            st.lp.col_lower_ = r.vd();
            st.lp.col_upper_ = r.vd();
            st.lp.col_cost_ = r.vd();
        }
        1 => {
            st.basis.basic_index_ = r.vi();
            st.basis.nonbasic_flag_ = r.vi::<i64>().into_iter().map(|v| v as i8).collect();
            st.basis.nonbasic_move_ = r.vi::<i64>().into_iter().map(|v| v as i8).collect();
        }
        2 => {
            st.hbasis.valid = r.i() != 0;
            st.hbasis.col_status = r.vi::<HighsInt>().into_iter().map(status).collect();
            st.hbasis.row_status = r.vi::<HighsInt>().into_iter().map(status).collect();
        }
        3 => append_nonbasic_cols_to_highs_basis(&st.lp, &mut st.hbasis, hint(r)),
        4 => append_nonbasic_cols_to_basis(&st.lp, &mut st.basis, hint(r)),
        5 => append_basic_rows_to_highs_basis(&st.lp, &mut st.hbasis, hint(r)),
        6 => append_basic_rows_to_basis(&st.lp, &mut st.basis, hint(r)),
        7 => {
            st.info.work_lower_ = r.vd();
            st.info.work_upper_ = r.vd();
            st.info.work_dual_ = r.vd();
            st.info.base_lower_ = r.vd();
            st.info.base_upper_ = r.vd();
            st.info.base_value_ = r.vd();
            st.scale.num_col = hint(r);
            st.scale.num_row = hint(r);
            st.scale.cost = r.d();
            st.scale.col = r.vd();
            st.scale.row = r.vd();
        }
        8 => {
            opt.primal_feasibility_tolerance = r.d();
            opt.dual_feasibility_tolerance = r.d();
            get_unscaled_infeasibilities(opt, &st.scale, &st.basis, &st.info, &mut st.highs_info);
        }
        9 => {
            st.highs_info.num_primal_infeasibilities = hint(r);
            st.highs_info.num_dual_infeasibilities = hint(r);
            set_solution_status(&mut st.highs_info);
        }
        10 => {
            opt.allowed_cost_scale_factor = hint(r);
            scale_simplex_cost(opt, &mut st.lp, &mut st.cost_scale);
        }
        11 => unscale_simplex_cost(&mut st.lp, r.d()),
        12 => o.i("isBasisRightSize", is_basis_right_size(&st.lp, &st.basis) as i64),
        13 => {
            let nc = hint(r);
            st.basis.setup(nc, hint(r));
        }
        14 => st.basis.clear(),
        15 => match r.i() {
            0 => {
                st.r1.index = hint(r);
                st.r1.sign = hint(r);
                st.r1.value = r.vd();
            }
            1 => st.r2 = st.r1.get_ray_record(),
            2 => st.r2.set_ray_record(&st.r1),
            _ => st.r1.clear(),
        },
        16 => {
            st.info.dual_phase1_iteration_count = hint(r);
            st.info.dual_phase2_iteration_count = hint(r);
            st.info.primal_phase1_iteration_count = hint(r);
            st.info.primal_phase2_iteration_count = hint(r);
            st.info.primal_bound_swap = hint(r);
            st.info.run_quiet = r.i() != 0;
            let it = hint(r);
            let init = r.i() != 0;
            report_simplex_phase_iterations(&opt.log_options, it, &mut st.info, init);
        }
        _ => unreachable!("op {op}"),
    }
    if dump_every || !r.more() {
        o.i("lp.num_col_", st.lp.num_col_ as i64);
        o.vd("lp.col_cost_", &st.lp.col_cost_);
        dump_basis(o, &st.basis);
        o.i("hbasis.valid", st.hbasis.valid as i64);
        let cs: Vec<i64> = st.hbasis.col_status.iter().map(|s| *s as i64).collect();
        let rs: Vec<i64> = st.hbasis.row_status.iter().map(|s| *s as i64).collect();
        o.vi("hbasis.col_status", &cs);
        o.vi("hbasis.row_status", &rs);
        let hi = &st.highs_info;
        o.i("hi.num_primal_infeasibilities", hi.num_primal_infeasibilities as i64);
        o.d("hi.max_primal_infeasibility", hi.max_primal_infeasibility);
        o.d("hi.sum_primal_infeasibilities", hi.sum_primal_infeasibilities);
        o.i("hi.num_dual_infeasibilities", hi.num_dual_infeasibilities as i64);
        o.d("hi.max_dual_infeasibility", hi.max_dual_infeasibility);
        o.d("hi.sum_dual_infeasibilities", hi.sum_dual_infeasibilities);
        o.i("hi.primal_solution_status", hi.primal_solution_status as i64);
        o.i("hi.dual_solution_status", hi.dual_solution_status as i64);
        o.d("cost_scale", st.cost_scale);
        dump_ray(o, "r1", &st.r1);
        dump_ray(o, "r2", &st.r2);
        let i = &st.info;
        o.i("info.iteration_count0", i.iteration_count0 as i64);
        o.i("info.dual_phase1_iteration_count0", i.dual_phase1_iteration_count0 as i64);
        o.i("info.dual_phase2_iteration_count0", i.dual_phase2_iteration_count0 as i64);
        o.i("info.primal_phase1_iteration_count0", i.primal_phase1_iteration_count0 as i64);
        o.i("info.primal_phase2_iteration_count0", i.primal_phase2_iteration_count0 as i64);
        o.i("info.primal_bound_swap0", i.primal_bound_swap0 as i64);
    }
}

fn run_hsimplex(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = HState::default();
    let mut opt = opt.clone();
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_hsimplex(&mut st, &mut r, &mut o, &mut opt, true);
    }
    o
}

fn bound_pair(g: &mut Gen) -> (f64, f64) {
    let inf = f64::INFINITY;
    if g.coin(15) {
        let x = pick(g, &[1.0, 2.5]);
        return (-x, x);
    }
    let l = pick(g, &[-inf, 0.0, -1.0, 2.0, -3.5, 1e30]);
    let u = match g.below(4) {
        0 => l,
        1 => inf,
        _ => pick(g, &[0.0f64, 1.0, 4.0, 2.5, 1e31]).max(l),
    };
    (l, u)
}

fn gen_basis(g: &mut Gen, one: &mut Prog, nc: HighsInt, nr: HighsInt) {
    let n = (nc + nr) as usize;
    let mut vars: Vec<i64> = (0..n as i64).collect();
    for k in (1..n).rev() {
        let j = g.below(k as u64 + 1) as usize;
        vars.swap(k, j);
    }
    let basic: Vec<i64> = vars[..nr as usize].to_vec();
    let mut flag = vec![1i64; n];
    for &b in &basic {
        flag[b as usize] = 0;
    }
    let mv: Vec<i64> = (0..n).map(|_| pick(g, &[-1, 0, 1])).collect();
    one.i(1).vi(&basic).vi(&flag).vi(&mv);
}

fn gen_hsimplex_program(g: &mut Gen) -> Prog {
    let mut p = Prog::default();
    let mut nc: HighsInt = 0;
    let mut nr: HighsInt = 0;
    let mut lp_loaded = false;
    for _ in 0..1 + g.below(12) {
        let one = &mut p;
        match g.below(12) {
            0 => {
                lp_loaded = true;
                // An LP with room for up to three new columns.
                nc = g.below(6) as HighsInt;
                nr = g.below(6) as HighsInt;
                let extra = 3;
                let b: Vec<(f64, f64)> = (0..nc + extra).map(|_| bound_pair(g)).collect();
                let cost: Vec<f64> = (0..nc + extra).map(|_| pick(g, &[0.0, 1.0, -0.01, 300.0, 1e-5, 17.0, 1e7])).collect();
                one.i(0)
                    .i(nc as i64)
                    .i(nr as i64)
                    .vd(&b.iter().map(|x| x.0).collect::<Vec<_>>())
                    .vd(&b.iter().map(|x| x.1).collect::<Vec<_>>())
                    .vd(&cost);
            }
            1 => {
                gen_basis(g, one, nc, nr);
                one.i(pick(g, &[4, 6])).i(if lp_loaded { g.below(4) as i64 } else { 0 });
                one.i(12);
            }
            2 => {
                let c: Vec<i64> = (0..nc).map(|_| g.below(5) as i64).collect();
                let r: Vec<i64> = (0..nr).map(|_| g.below(5) as i64).collect();
                one.i(2).i(g.coin(80) as i64).vi(&c).vi(&r);
                one.i(pick(g, &[3, 5])).i(if lp_loaded { g.below(4) as i64 } else { 0 });
            }
            3 => {
                // An infeasibility count on a consistent basis and info.
                let (sc, sr) = (g.below(5) as HighsInt, 1 + g.below(5) as HighsInt);
                gen_basis(g, one, sc, sr);
                let tot = (sc + sr) as usize;
                let b: Vec<(f64, f64)> = (0..tot).map(|_| bound_pair(g)).collect();
                let wd: Vec<f64> = (0..tot).map(|_| pick(g, &[0.0, 1e-8, -1e-8, -0.5, 2.0, -3e-6])).collect();
                let bb: Vec<(f64, f64)> = (0..sr).map(|_| bound_pair(g)).collect();
                let bv: Vec<f64> = (0..sr as usize)
                    .map(|k| {
                        let (l, u) = bb[k];
                        match g.below(7) {
                            0 if l.is_finite() => l - 5e-10,
                            1 if u.is_finite() => u + 5e-10,
                            _ => pick(g, &[0.0, -2.0, 5.0, 1e-9, 3.0]),
                        }
                    })
                    .collect();
                let scol: Vec<f64> = (0..sc).map(|_| pick(g, &[1.0, 0.5, 4.0, 0.125])).collect();
                let srow: Vec<f64> = (0..sr).map(|_| pick(g, &[1.0, 2.0, 0.25])).collect();
                one.i(7)
                    .vd(&b.iter().map(|x| x.0).collect::<Vec<_>>())
                    .vd(&b.iter().map(|x| x.1).collect::<Vec<_>>())
                    .vd(&wd)
                    .vd(&bb.iter().map(|x| x.0).collect::<Vec<_>>())
                    .vd(&bb.iter().map(|x| x.1).collect::<Vec<_>>())
                    .vd(&bv)
                    .i(sc as i64)
                    .i(sr as i64)
                    .d(pick(g, &[1.0, 2.0, 0.5]))
                    .vd(&scol)
                    .vd(&srow);
                one.i(8).d(pick(g, &[1e-7, 1e-9])).d(pick(g, &[1e-7, 1e-9, 1e-8]));
            }
            4 => {
                one.i(9).i(g.range_i64(-1, 3)).i(g.range_i64(-1, 3));
            }
            5 => {
                one.i(10).i(pick(g, &[0, 0, 3, 20]));
            }
            6 => {
                one.i(11).d(pick(g, &[1.0, 0.5, 64.0, 3.0]));
            }
            7 => {
                one.i(13).i(g.below(5) as i64).i(g.below(5) as i64);
                one.i(12);
            }
            8 => {
                one.i(14);
            }
            9 => {
                one.i(15).i(0).i(g.range_i64(-1, 9)).i(g.range_i64(-1, 1));
                let v: Vec<f64> = (0..g.below(5)).map(|_| pick(g, &[0.0, 1.5, -2.0])).collect();
                one.vd(&v);
                one.i(15).i(g.range_i64(1, 3));
            }
            _ => {
                one.i(16);
                for _ in 0..5 {
                    one.i(g.below(20) as i64);
                }
                one.i(g.coin(20) as i64).i(g.below(100) as i64).i(g.coin(40) as i64);
            }
        }
    }
    p
}

#[test]
fn hsimplex_operations_match() {
    let mut g = Gen::new(0x6873_696d);
    let mut t = Tally::default();
    for case in 0..n(2000) {
        let p = gen_hsimplex_program(&mut g);
        if p.ia.is_empty() {
            continue;
        }
        let dev: i32 = pick(&mut g, &[0, 1]);
        check_opt(run, "hsimplex", case, 2, &p, dev, |p, opt| run_hsimplex(p, opt));
        t.cases += 1;
    }
    report(&t, "HSimplex utilities");
}

// ---------------------------------------------------------------------
// Program 3: SimplexTimer

#[test]
fn simplex_timer_clocks_match() {
    let mut t = Tally::default();
    check(run, "simplex timer", 0, 3, &Prog::default(), |_| {
        let timer = Rc::new(RefCell::new(HighsTimer::new()));
        let mut clock = HighsTimerClock { timer_pointer_: Some(timer.clone()), clock_: Vec::new() };
        SimplexTimer.initialise_simplex_clocks(&mut clock);
        let mut o = Dump::default();
        o.vi("clock_", &clock.clock_);
        let tm = timer.borrow();
        o.i("num_clock", tm.num_clock as i64);
        for k in 0..tm.num_clock as usize {
            o.str(&format!("clock_names{k}"), tm.clock_names[k].as_bytes());
        }
        o
    });
    t.cases += 1;
    report(&t, "SimplexTimer clocks");
}

/// Cases the generator reaches too rarely: more than 50 iteration reports
/// (the header is repeated), more than 20 trace records (the trace is
/// compacted and its interval doubled), and density predictions after the
/// regression has coefficients.
#[test]
fn analysis_edges_match() {
    let mut t = Tally::default();
    let set_iteration = |p: &mut Prog, it: i64, row: i64| {
        let mut g = Gen::new(it as u64 + 1);
        let mut s = Prog::default();
        gen_state_op(&mut g, &mut s, 10);
        s.ia[1] = 1; // dual
        s.ia[4] = it;
        s.ia[5] = row;
        p.ia.extend_from_slice(&s.ia);
        p.da.extend_from_slice(&s.da);
        p.sa.extend_from_slice(&s.sa);
    };
    // 60 iteration reports, then 60 invert reports, at log-dev level 3.
    let mut p = Prog::default();
    p.i(0).s(b"lp").s(b"m").i(5).i(10).i(4).i(-1).i(1).i(0);
    for it in 0..60 {
        set_iteration(&mut p, it, 3);
        p.i(2);
    }
    for _ in 0..60 {
        p.i(3);
    }
    check_opt(run, "analysis edge", 0, 1, &p, 3, |p, opt| run_analysis(p, opt));
    t.cases += 1;
    // 40 iteration records, each at the next trace point: the trace is
    // compacted twice (the interval stays below 100, where the summary
    // report would print wall-clock speeds); then the summary report.
    let mut p = Prog::default();
    p.i(0).s(b"lp").s(b"m").i(5).i(10).i(2).i(-1).i(1).i(0);
    let mut st = AState::new(&rust_options(&Rc::new(RefCell::new(Vec::new())), 0));
    capture_printf(|| {
        let mut r = Reader::new(&p);
        while r.more() {
            step_analysis(&mut st, &mut r, &mut Dump::default(), false);
        }
    });
    for _ in 0..40 {
        let a = &st.a;
        let it = (a.an_iter_trace[a.an_iter_trace_num_rec as usize].an_iter_trace_iter + a.an_iter_trace_iter_dl) as i64;
        let mut q = Prog::default();
        set_iteration(&mut q, it, 3);
        q.i(8);
        capture_printf(|| {
            let mut r = Reader::new(&q);
            while r.more() {
                step_analysis(&mut st, &mut r, &mut Dump::default(), false);
            }
        });
        p.ia.extend_from_slice(&q.ia);
        p.da.extend_from_slice(&q.da);
        p.sa.extend_from_slice(&q.sa);
    }
    assert!(st.a.an_iter_trace_iter_dl >= 4, "trace not compacted");
    p.i(12);
    check_opt(run, "analysis edge", 1, 1, &p, 0, |p, opt| run_analysis(p, opt));
    t.cases += 1;
    // A regression on each transformation stage, then predictions.
    let mut p = Prog::default();
    p.i(0).s(b"lp").s(b"m").i(5).i(10).i(0).i(-1).i(1).i(0);
    for stage in 0..6 {
        for k in 1..=8 {
            let start = 0.01 * k as f64;
            p.i(6).i(stage).d(start).d(start * (1.5 + 0.1 * stage as f64)).d(0.05).d(0.1).i(0).i(1);
        }
        p.i(7).i(stage).d(0.03);
        p.i(7).i(stage).d(0.2);
    }
    p.i(13);
    check_opt(run, "analysis edge", 2, 1, &p, 0, |p, opt| run_analysis(p, opt));
    t.cases += 1;
    report(&t, "HighsSimplexAnalysis edges");
}

// ---------------------------------------------------------------------
// Program 4: HEkk (stage 7b)

use harness::hekk_dump::dump_ekk;
use harness::nla_dump::{dump_hvector, dump_nla};
use highs_rust::lp_data::hconst::{HighsModelStatus, MatrixFormat, ObjSense, K_CALLBACK_SIMPLEX_INTERRUPT};
use highs_rust::lp_data::highs_callback::HighsCallback;
use highs_rust::lp_data::highs_status::HighsStatus;
use highs_rust::lp_data::hstruct::HighsSolution;
use highs_rust::simplex::hekk::HEkk;
use highs_rust::util::hvector::HVector;
use std::cell::Cell;

const MODEL_STATUS: [HighsModelStatus; 20] = [
    HighsModelStatus::Notset,
    HighsModelStatus::LoadError,
    HighsModelStatus::ModelError,
    HighsModelStatus::PresolveError,
    HighsModelStatus::SolveError,
    HighsModelStatus::PostsolveError,
    HighsModelStatus::ModelEmpty,
    HighsModelStatus::Optimal,
    HighsModelStatus::Infeasible,
    HighsModelStatus::UnboundedOrInfeasible,
    HighsModelStatus::Unbounded,
    HighsModelStatus::ObjectiveBound,
    HighsModelStatus::ObjectiveTarget,
    HighsModelStatus::TimeLimit,
    HighsModelStatus::IterationLimit,
    HighsModelStatus::Unknown,
    HighsModelStatus::SolutionLimit,
    HighsModelStatus::Interrupt,
    HighsModelStatus::MemoryLimit,
    HighsModelStatus::HighsInterrupt,
];

const LP_ACTIONS: [LpAction; 13] = [
    LpAction::Scale,
    LpAction::NewCosts,
    LpAction::NewBounds,
    LpAction::NewBasis,
    LpAction::NewCols,
    LpAction::NewRows,
    LpAction::DelCols,
    LpAction::DelNonbasicCols,
    LpAction::DelRows,
    LpAction::DelRowsBasisOk,
    LpAction::ScaledCol,
    LpAction::ScaledRow,
    LpAction::Backtracking,
];

const BBC_REASONS: [BadBasisChangeReason; 4] = [
    BadBasisChangeReason::All,
    BadBasisChangeReason::Singular,
    BadBasisChangeReason::Cycling,
    BadBasisChangeReason::FailedInfeasibilityProof,
];

fn algorithm_of(v: i64) -> SimplexAlgorithm {
    match v {
        1 => SimplexAlgorithm::Primal,
        2 => SimplexAlgorithm::Dual,
        _ => SimplexAlgorithm::None,
    }
}

fn status_of(v: i64) -> HighsStatus {
    if v < 0 {
        HighsStatus::Error
    } else if v > 0 {
        HighsStatus::Warning
    } else {
        HighsStatus::Ok
    }
}

/// Mirror of the shim's `EState`.
#[derive(Clone)]
struct EState {
    options: Rc<RefCell<HighsOptions>>,
    timer: Rc<RefCell<HighsTimer>>,
    callback: Rc<RefCell<HighsCallback>>,
    saved_lp: HighsLp,
    ekk: HEkk,
    reg: Vec<HVector>,
    /// What the callback and the trace hook write: appended to the dump
    /// where the shim's callback writes into it.
    trace: Rc<RefCell<Dump>>,
    interrupt: Rc<Cell<i64>>,
    /// The solve operation's interrupt: at this iteration count (0: never).
    interrupt_at: Rc<Cell<i64>>,
}

impl EState {
    fn new(opt: &HighsOptions) -> Self {
        let mut opt = opt.clone();
        opt.timeless_log = true;
        let trace = Rc::new(RefCell::new(Dump::default()));
        let mut ekk = HEkk::new();
        let t = trace.clone();
        ekk.iteration_trace = Some(Rc::new(move |e: &HEkk| dump_ekk(&mut t.borrow_mut(), e)));
        EState {
            options: Rc::new(RefCell::new(opt)),
            timer: Rc::new(RefCell::new(HighsTimer::new())),
            callback: Rc::new(RefCell::new(HighsCallback::new())),
            saved_lp: HighsLp::default(),
            ekk,
            reg: (0..4)
                .map(|_| {
                    let mut v = HVector::default();
                    v.setup(0);
                    v
                })
                .collect(),
            trace,
            interrupt: Rc::new(Cell::new(0)),
            interrupt_at: Rc::new(Cell::new(0)),
        }
    }
}

fn read_lp(r: &mut Reader) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = hint(r);
    lp.num_row_ = hint(r);
    lp.col_cost_ = r.vd();
    lp.col_lower_ = r.vd();
    lp.col_upper_ = r.vd();
    lp.row_lower_ = r.vd();
    lp.row_upper_ = r.vd();
    lp.a_matrix_.format_ = MatrixFormat::Colwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = r.vi();
    lp.a_matrix_.index_ = r.vi();
    lp.a_matrix_.value_ = r.vd();
    lp.sense_ = if r.i() < 0 { ObjSense::Maximize } else { ObjSense::Minimize };
    lp.offset_ = r.d();
    lp.model_name_ = s_of(r);
    let scale_mode = r.i();
    if scale_mode != 0 {
        lp.scale_.strategy = hint(r);
        lp.scale_.has_scaling = true;
        lp.scale_.num_col = lp.num_col_;
        lp.scale_.num_row = lp.num_row_;
        lp.scale_.cost = r.d();
        lp.scale_.col = r.vd();
        lp.scale_.row = r.vd();
        lp.is_scaled_ = scale_mode == 2;
    }
    lp
}

fn set_option(r: &mut Reader, o: &mut HighsOptions) {
    match r.i() {
        0 => o.simplex_strategy = hint(r),
        1 => o.simplex_dual_edge_weight_strategy = hint(r),
        2 => o.simplex_price_strategy = hint(r),
        3 => o.simplex_update_limit = hint(r),
        4 => o.primal_feasibility_tolerance = r.d(),
        5 => o.dual_feasibility_tolerance = r.d(),
        6 => o.factor_pivot_threshold = r.d(),
        7 => o.time_limit = r.d(),
        8 => o.simplex_iteration_limit = hint(r),
        9 => o.simplex_callback_frequency = hint(r),
        10 => o.dual_simplex_cost_perturbation_multiplier = r.d(),
        11 => o.primal_simplex_bound_perturbation_multiplier = r.d(),
        12 => o.random_seed = hint(r),
        13 => o.rebuild_refactor_solution_error_tolerance = r.d(),
        14 => o.no_unnecessary_rebuild_refactor = r.i() != 0,
        15 => o.dual_steepest_edge_weight_log_error_threshold = r.d(),
        16 => o.dual_steepest_edge_weight_error_tolerance = r.d(),
        17 => o.cost_scale_factor = hint(r),
        18 => o.small_matrix_value = r.d(),
        19 => o.simplex_min_concurrency = hint(r),
        20 => o.simplex_max_concurrency = hint(r),
        21 => o.allow_unbounded_or_infeasible = r.i() != 0,
        22 => o.factor_pivot_tolerance = r.d(),
        23 => o.parallel = String::from_utf8(s_of(r)).unwrap(),
        25 => o.max_dual_simplex_cleanup_level = hint(r),
        26 => o.max_dual_simplex_phase1_cleanup_level = hint(r),
        27 => o.objective_bound = r.d(),
        28 => o.dual_simplex_pivot_growth_tolerance = r.d(),
        29 => o.less_infeasible_DSE_check = r.i() != 0,
        30 => o.less_infeasible_DSE_choose_row = r.i() != 0,
        31 => o.highs_analysis_level = hint(r),
        32 => o.simplex_primal_edge_weight_strategy = hint(r),
        _ => o.highs_debug_level = hint(r),
    }
}

fn step_simple(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => e.compute_primal(),
        1 => e.compute_dual(),
        2 => e.compute_simplex_infeasible(),
        3 => e.compute_simplex_primal_infeasible(),
        4 => e.compute_simplex_dual_infeasible(),
        5 => e.compute_simplex_lp_dual_infeasible(),
        6 => e.compute_dual_objective_value(hint(r)),
        7 => e.compute_primal_objective_value(),
        8 => {
            let a = algorithm_of(r.i());
            e.compute_infeasibilities_for_reporting(a, hint(r));
        }
        9 => e.zero_basic_duals(),
        10 => e.initialise_nonbasic_value_and_move(),
        11 => e.set_nonbasic_move(),
        12 => e.allocate_work_and_base_arrays(),
        13 => e.initialise_lp_col_bound(),
        14 => e.initialise_lp_row_bound(),
        15 => e.initialise_lp_col_cost(),
        16 => e.initialise_lp_row_cost(),
        17 | 18 => {
            let a = algorithm_of(r.i());
            let phase = hint(r);
            let perturb = r.i() != 0;
            if sub == 17 {
                e.initialise_cost(a, phase, perturb);
            } else {
                e.initialise_bound(a, phase, perturb);
            }
        }
        19 => e.initialise_simplex_lp_random_vectors(),
        20 => e.initialise_partitioned_rowwise_matrix(),
        21 => e.compute_dual_steepest_edge_weights(r.i() != 0),
        22 => e.reset_synthetic_clock(),
        23 => e.invalidate_primal_infeasibility_record(),
        24 => e.invalidate_primal_max_sum_infeasibility_record(),
        25 => e.invalidate_dual_infeasibility_record(),
        26 => e.invalidate_dual_max_sum_infeasibility_record(),
        27 => e.set_simplex_options(),
        28 => e.update_simplex_options(),
        29 => e.initialise_control(),
        30 => {
            let v = e.switch_to_devex();
            o.i("switchToDevex", v as i64);
        }
        31 => e.initialise_analysis(),
        32 => e.initialise_ekk(),
        33 => {
            let opt = st.options.borrow();
            HEkk::choose_simplex_strategy_threads(&opt, &mut e.info_);
        }
        34 => e.update_status(LP_ACTIONS[r.i() as usize]),
        35 => e.clear(),
        36 => e.clear_ekk_lp(),
        37 => e.clear_ekk_data(),
        38 => e.clear_ekk_dualize(),
        39 => e.clear_ekk_dual_edge_weight_data(),
        40 => e.clear_ekk_data_info(),
        41 => e.clear_ekk_control_info(),
        42 => e.clear_ekk_nla_info(),
        43 => e.clear_ekk_all_status(),
        44 => e.clear_ekk_data_status(),
        45 => e.clear_nla_status(),
        46 => e.clear_nla_invert_status(),
        47 => e.clear_ray_records(),
        48 => e.invalidate(),
        49 => e.invalidate_basis_matrix(),
        50 => e.invalidate_basis(),
        51 => e.invalidate_basis_artifacts(),
        52 => e.set_nla_pointers_for_lp_and_scale(),
        53 => e.initialise_simplex_stats(),
        54 => e.clear_bad_basis_change_taboo_flag(),
        55 => {
            let num_row = e.lp_.num_row_;
            let num_tot = (e.lp_.num_col_ + num_row) as usize;
            e.dual_edge_weight_ = vec![1.0; num_row as usize];
            e.scattered_dual_edge_weight_.resize(num_tot, 0.0);
            e.info_.backtracking_basis_edge_weight_.resize(num_tot, 0.0);
        }
        56 => match r.i() {
            0 => e.iteration_count_ = hint(r),
            1 => e.info_.update_count = hint(r),
            2 => e.info_.update_limit = hint(r),
            3 => e.total_synthetic_tick_ = r.d(),
            4 => e.build_synthetic_tick_ = r.d(),
            5 => e.info_.costs_shifted = r.i() != 0,
            6 => e.info_.costs_perturbed = r.i() != 0,
            7 => e.info_.bounds_perturbed = r.i() != 0,
            8 => e.previous_iteration_cycling_detected = hint(r),
            9 => e.status_.has_dual_steepest_edge_weights = r.i() != 0,
            10 => e.status_.has_fresh_invert = r.i() != 0,
            11 => e.info_.allow_cost_perturbation = r.i() != 0,
            12 => e.info_.allow_bound_perturbation = r.i() != 0,
            13 => e.dual_simplex_cleanup_level_ = hint(r),
            14 => e.info_.store_squared_primal_infeasibility = r.i() != 0,
            15 => e.info_.num_primal_infeasibilities = hint(r),
            16 => e.info_.num_dual_infeasibilities = hint(r),
            17 => e.debug_iteration_report_ = r.i() != 0,
            18 => e.debug_solve_report_ = r.i() != 0,
            19 => e.basis_.debug_id = hint(r),
            20 => e.info_.primal_simplex_phase1_cost_perturbation_multiplier = r.d(),
            21 => e.info_.max_primal_infeasibility = r.d(),
            22 => e.info_.sum_primal_infeasibilities = r.d(),
            23 => e.info_.max_dual_infeasibility = r.d(),
            24 => e.info_.sum_dual_infeasibilities = r.d(),
            25 => e.model_status_ = MODEL_STATUS[r.i() as usize],
            26 => e.info_.bounds_shifted = r.i() != 0,
            27 => e.status_.has_fresh_rebuild = r.i() != 0,
            _ => {
                let arr = r.i();
                let k = hint(r) as usize;
                let v = r.d();
                match arr {
                    0 => e.basis_.nonbasic_move_[k] = v as i8,
                    1 => e.basis_.nonbasic_flag_[k] = v as i8,
                    2 => e.basis_.basic_index_[k] = v as HighsInt,
                    3 => e.info_.work_value_[k] = v,
                    4 => e.info_.work_lower_[k] = v,
                    5 => e.info_.work_upper_[k] = v,
                    6 => e.info_.work_dual_[k] = v,
                    7 => e.info_.work_cost_[k] = v,
                    8 => e.info_.work_range_[k] = v,
                    9 => e.info_.work_shift_[k] = v,
                    10 => e.info_.base_value_[k] = v,
                    11 => e.info_.base_lower_[k] = v,
                    _ => e.dual_edge_weight_[k] = v,
                }
            }
        },
        57 => e.flip_bound(hint(r)),
        _ => unreachable!("simple {sub}"),
    }
}

/// Two distinct registers.
fn two(reg: &mut [HVector], a: usize, b: usize) -> (&mut HVector, &mut HVector) {
    assert_ne!(a, b);
    if a < b {
        let (x, y) = reg.split_at_mut(b);
        (&mut x[a], &mut y[0])
    } else {
        let (x, y) = reg.split_at_mut(a);
        (&mut y[0], &mut x[b])
    }
}

fn step_reg(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => {
            let k = r.i() as usize;
            st.reg[k].setup(hint(r));
        }
        1 => {
            let v = &mut st.reg[r.i() as usize];
            v.clear();
            let index: Vec<HighsInt> = r.vi();
            let value = r.vd();
            for x in 0..index.len() {
                v.index[v.count as usize] = index[x];
                v.count += 1;
                v.array[index[x] as usize] = value[x];
            }
            v.pack_flag = r.i() != 0;
        }
        2 => {
            let k = r.i() as usize;
            e.ftran(&mut st.reg[k], r.d());
        }
        3 => {
            let k = r.i() as usize;
            e.btran(&mut st.reg[k], r.d());
        }
        4 => {
            let col = hint(r);
            e.pivot_column_ftran(col, &mut st.reg[r.i() as usize]);
        }
        5 => {
            let row = hint(r);
            e.unit_btran(row, &mut st.reg[r.i() as usize]);
        }
        6 => e.full_btran(&mut st.reg[r.i() as usize]),
        7 => {
            let quad = r.i() != 0;
            let ep = r.i() as usize;
            let ap = r.i() as usize;
            let (ep, ap) = two(&mut st.reg, ep, ap);
            e.tableau_row_price(quad, ep, ap, highs_rust::util::highs_sparse_matrix::K_DEBUG_REPORT_OFF);
        }
        8 => {
            let col = r.i() as usize;
            let row = r.i() as usize;
            let (col, row) = two(&mut st.reg, col, row);
            e.full_price(col, row);
        }
        9 => {}
        10 => {
            let var = hint(r);
            let v = e.compute_dual_for_tableau_column(var, &st.reg[r.i() as usize]);
            o.d("dual", v);
        }
        11 => {
            let k = r.i() as usize;
            e.update_bad_basis_change(&st.reg[k], r.d());
        }
        12 => {
            let k = r.i() as usize;
            let move_out = hint(r);
            let row_out = hint(r);
            let v = e.proof_of_primal_infeasibility_with(&mut st.reg[k], move_out, row_out);
            o.i("proof", v as i64);
        }
        13 => {
            let row_out = hint(r);
            e.unit_btran_iterative_refinement(row_out, &mut st.reg[r.i() as usize]);
        }
        14 => {
            let row_out = hint(r);
            let ep = r.i() as usize;
            let res = r.i() as usize;
            let (ep, res) = two(&mut st.reg, ep, res);
            let mut norm = -1.0;
            e.unit_btran_residual(row_out, ep, res, &mut norm);
            o.d("residual_norm", norm);
        }
        15 => {
            let row = hint(r);
            let w = e.compute_dual_steepest_edge_weight(row, &mut st.reg[r.i() as usize]);
            o.d("weight", w);
        }
        16 => {
            let k = r.i() as usize;
            e.update_dual_devex_weights(&st.reg[k], r.d());
        }
        17 => {
            let row_out = hint(r);
            let variable_in = hint(r);
            let col = r.i() as usize;
            let w = r.d();
            let kai = r.d();
            let dse = r.i() as usize;
            let dse_array = st.reg[dse].array.clone();
            e.update_dual_steepest_edge_weights(row_out, variable_in, &st.reg[col], w, kai, &dse_array);
        }
        _ => unreachable!("reg {sub}"),
    }
    for k in 0..4 {
        dump_hvector(o, "reg", &st.reg[k]);
    }
}

fn step_iteration(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let variable_in = hint(r);
    let row_out = hint(r);
    let move_out = hint(r);
    let edge_mode = r.i();
    let update_matrix = r.i() != 0;
    let (col_aq, rest) = st.reg.split_at_mut(1);
    let col_aq = &mut col_aq[0];
    let (row_ep, rest) = rest.split_at_mut(1);
    let row_ep = &mut row_ep[0];
    let col_dse = &mut rest[0];
    e.pivot_column_ftran(variable_in, col_aq);
    e.unit_btran(row_out, row_ep);
    let alpha_col = col_aq.array[row_out as usize];
    o.d("alpha_col", alpha_col);
    let ro = row_out as usize;
    if edge_mode == 1 {
        col_dse.copy_from(row_ep);
        let density = e.info_.row_dse_density;
        e.ftran(col_dse, density);
        let w = e.dual_edge_weight_[ro] / (alpha_col * alpha_col);
        let kai = -2.0 / alpha_col;
        e.update_dual_steepest_edge_weights(row_out, variable_in, col_aq, w, kai, &col_dse.array);
        e.dual_edge_weight_[ro] = w;
    } else if edge_mode == 2 {
        let w = highs_rust::cxx::max(1.0, e.dual_edge_weight_[ro] / (alpha_col * alpha_col));
        e.update_dual_devex_weights(col_aq, w);
        e.dual_edge_weight_[ro] = w;
    }
    let variable_out = e.basis_.basic_index_[ro];
    e.transform_for_update(col_aq, row_ep, variable_in, row_out);
    e.update_pivots(variable_in, row_out, move_out);
    e.iteration_count_ += 1;
    let mut hint_v: HighsInt = 0;
    e.update_factor(col_aq, row_ep, row_out, &mut hint_v);
    o.i("hint", hint_v as i64);
    if update_matrix {
        e.update_matrix(variable_in, variable_out);
    }
    for k in 0..3 {
        dump_hvector(o, "reg", &st.reg[k]);
    }
}

fn step_factor(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => {
            let v = e.compute_factor();
            o.i("rank_deficiency", v as i64);
        }
        1 => {
            let v = e.rebuild_refactor(hint(r));
            o.i("refactor", v as i64);
        }
        2 => {
            let v = e.get_nonsingular_inverse(hint(r));
            o.i("nonsingular", v as i64);
        }
        3 => {
            let v = e.get_backtracking_basis();
            o.i("backtracking", v as i64);
        }
        4 => e.put_backtracking_basis(),
        5 => e.put_iterate(),
        6 => {
            let v = e.get_iterate();
            o.i("status", v as i64);
        }
        7 => {
            let v = e.factor_solve_error();
            o.d("solve_error", v);
        }
        8 => {
            let exact = r.i() != 0;
            let report = r.i() != 0;
            let v = e.compute_basis_condition(&e.lp_, exact, report);
            o.d("condition", v);
        }
        9 => e.handle_rank_deficiency(),
        10 => {
            let message = String::from_utf8(s_of(r)).unwrap();
            let v = e.debug_nla_check_invert(&message, hint(r));
            o.i("debug", v as i64);
        }
        11 => e.set_nla_refactor_info(),
        12 => {
            let basic_index: Vec<HighsInt> = r.vi();
            e.put_backtracking_basis_with(basic_index);
        }
        _ => unreachable!("factor {sub}"),
    }
}

fn step_bad_basis(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => {
            let row_out = hint(r);
            let variable_out = hint(r);
            let variable_in = hint(r);
            let reason = BBC_REASONS[r.i() as usize];
            let taboo = r.i() != 0;
            let v = e.add_bad_basis_change(row_out, variable_out, variable_in, reason, taboo);
            o.i("index", v as i64);
        }
        1 => e.clear_bad_basis_change(BBC_REASONS[r.i() as usize]),
        2 => o.i("taboo", e.taboo_bad_basis_change() as i64),
        3 | 4 => {
            let mut values = r.vd();
            let overwrite = r.d();
            if sub == 3 {
                e.apply_taboo_row_out(&mut values, overwrite);
            } else {
                e.apply_taboo_variable_in(&mut values, overwrite);
            }
            o.vd("applied", &values);
            if sub == 3 {
                e.unapply_taboo_row_out(&mut values);
            } else {
                e.unapply_taboo_variable_in(&mut values);
            }
            o.vd("unapplied", &values);
        }
        5 => {
            let a = algorithm_of(r.i());
            let variable_in = hint(r);
            let row_out = hint(r);
            let v = e.is_bad_basis_change(a, variable_in, row_out, hint(r));
            o.i("bad", v as i64);
        }
        _ => unreachable!("bad basis {sub}"),
    }
}

fn dump_solution(o: &mut Dump, s: &HighsSolution) {
    o.i("solution.value_valid", s.value_valid as i64);
    o.i("solution.dual_valid", s.dual_valid as i64);
    o.vd("solution.col_value", &s.col_value);
    o.vd("solution.col_dual", &s.col_dual);
    o.vd("solution.row_value", &s.row_value);
    o.vd("solution.row_dual", &s.row_dual);
}

fn dump_highs_basis(o: &mut Dump, b: &HighsBasis) {
    o.i("hbasis.valid", b.valid as i64);
    o.i("hbasis.alien", b.alien as i64);
    o.i("hbasis.useful", b.useful as i64);
    o.i("hbasis.was_alien", b.was_alien as i64);
    o.i("hbasis.debug_id", b.debug_id as i64);
    o.i("hbasis.debug_update_count", b.debug_update_count as i64);
    o.str("hbasis.debug_origin_name", &b.debug_origin_name);
    let c: Vec<i64> = b.col_status.iter().map(|s| *s as i64).collect();
    let rs: Vec<i64> = b.row_status.iter().map(|s| *s as i64).collect();
    o.vi("hbasis.col_status", &c);
    o.vi("hbasis.row_status", &rs);
}

fn step_lp(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let e = &mut st.ekk;
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => {
            let lp = e.lp_.clone();
            let m = e.scaled_a_matrix_.clone();
            e.add_cols(&lp, &m);
        }
        1 => {
            let lp = e.lp_.clone();
            let m = e.ar_matrix_.clone();
            e.add_rows(&lp, &m);
        }
        2 => e.delete_cols(),
        3 => e.delete_rows(),
        4 => {
            let n = hint(r);
            let cost = r.vd();
            let lower = r.vd();
            let upper = r.vd();
            e.append_cols_to_vectors(n, &cost, &lower, &upper);
        }
        5 => {
            let n = hint(r);
            let lower = r.vd();
            let upper = r.vd();
            e.append_rows_to_vectors(n, &lower, &upper);
        }
        6 => e.unscale_simplex(&st.saved_lp),
        7 => {
            let s = e.get_solution();
            dump_solution(o, &s);
        }
        8 => {
            let b = e.get_highs_basis(&e.lp_);
            dump_highs_basis(o, &b);
        }
        9 => {
            let v = e.dualize();
            o.i("status", v as i64);
        }
        10 => o.i("logical", e.logical_basis() as i64),
        11 => {
            let count = hint(r);
            let value = r.vd();
            o.d("scale", e.get_value_scale(count, &value));
        }
        12 => {
            let v = e.get_max_abs_row_value(hint(r));
            o.d("max", v);
        }
        13 => {
            o.i("compatible", e.lp_factor_row_compatible() as i64);
            o.i("compatible_with", e.lp_factor_row_compatible_with(hint(r)) as i64);
        }
        14 => o.str("strategy", e.simplex_strategy_to_string(hint(r)).as_bytes()),
        15 => o.str("reason", e.rebuild_reason(hint(r)).as_bytes()),
        16 => o.i("unconstrained", e.is_unconstrained_lp() as i64),
        17 => {
            let v = e.get_scaled_a_matrix_pointer();
            o.i("scaled", v as i64);
        }
        18 => {
            let msg = String::from_utf8(s_of(r)).unwrap();
            e.report_simplex_stats(&highs_rust::io::highs_io::LogStream::Stdout, &msg);
        }
        19 => {
            o.i("permute", e.permute() as i64);
            o.i("unpermute", e.unpermute() as i64);
        }
        20 => {
            let lp = e.lp_.clone();
            e.set_nla_pointers_for_trans(&lp);
        }
        _ => unreachable!("lp {sub}"),
    }
}

fn step_misc(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let sub = r.i();
    o.i("sub", sub);
    match sub {
        0 => {
            let name = String::from_utf8(s_of(r)).unwrap();
            let mut measure = r.d();
            let alpha_col = r.d();
            let alpha_row = r.d();
            let tolerance = r.d();
            let v = st.ekk.reinvert_on_numerical_trouble(&name, &mut measure, alpha_col, alpha_row, tolerance);
            o.i("reinvert", v as i64);
            o.d("measure", measure);
        }
        1 => {
            let computed = r.d();
            st.ekk.assess_dse_weight_error(computed, r.d());
        }
        2 => {
            let local = r.d();
            let mut density = r.d();
            st.ekk.update_operation_result_density(local, &mut density);
            o.d("density", density);
        }
        3 => {
            st.ekk.dual_ray_record_.index = hint(r);
            st.ekk.dual_ray_record_.sign = hint(r);
            let v = st.ekk.proof_of_primal_infeasibility();
            o.i("proof", v as i64);
        }
        4 => {
            st.ekk.solve_bailout_ = r.i() != 0;
            st.ekk.iteration_count_ = hint(r);
            st.ekk.info_.last_callback_iteration_count = hint(r);
            let install = r.i() != 0;
            install_callback(st, install, r.i() != 0);
            st.interrupt.set(r.i());
            st.interrupt_at.set(0);
            let v = st.ekk.bailout();
            let traced = std::mem::take(&mut st.trace.borrow_mut().s);
            o.s.extend_from_slice(&traced);
            o.i("bailout", v as i64);
        }
        5 => {
            st.ekk.model_status_ = MODEL_STATUS[r.i() as usize];
            st.ekk.exit_algorithm_ = algorithm_of(r.i());
            let v = st.ekk.return_from_solve(status_of(r.i()));
            o.i("return", v as i64);
        }
        6 => {
            let v = st.ekk.return_from_ekk_solve(status_of(r.i()));
            o.i("return", v as i64);
        }
        _ => unreachable!("misc {sub}"),
    }
}

/// The simplex interrupt callback of the shim: writes into the trace.
fn install_callback(st: &mut EState, install: bool, active: bool) {
    let mut cb = st.callback.borrow_mut();
    cb.user_callback = if install {
        let t = st.trace.clone();
        let interrupt = st.interrupt.clone();
        let interrupt_at = st.interrupt_at.clone();
        Some(Rc::new(move |ty: i32, msg: &[u8], out: &highs_rust::lp_data::highs_callback::HighsCallbackOutput, inp: &mut highs_rust::lp_data::highs_callback::HighsCallbackInput| {
            let mut d = t.borrow_mut();
            d.i("cb.type", ty as i64);
            d.str("cb.message", msg);
            d.i("cb.simplex_iteration_count", out.simplex_iteration_count as i64);
            let at = interrupt_at.get();
            inp.user_interrupt = interrupt.get() != 0 || (at > 0 && out.simplex_iteration_count as i64 >= at);
        }))
    } else {
        None
    };
    cb.active[K_CALLBACK_SIMPLEX_INTERRUPT as usize] = active;
}

/// 14: `HEkk::solve`, with the simplex interrupt callback as the trace.
fn step_solve(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let force_phase2 = r.i() != 0;
    let install = r.i() != 0;
    let active = r.i() != 0;
    install_callback(st, install, active);
    st.interrupt.set(0);
    st.interrupt_at.set(r.i());
    let status = st.ekk.solve(force_phase2);
    let traced = std::mem::take(&mut st.trace.borrow_mut().s);
    o.s.extend_from_slice(&traced);
    o.i("status", status as i64);
    o.i("model_status", st.ekk.model_status_ as i64);
}

fn read_hset(r: &mut Reader) -> HSet {
    let mut set = HSet::new();
    let size = hint(r);
    let max_entry = hint(r);
    set.setup_default(size, max_entry);
    for e in r.vi::<HighsInt>() {
        set.add(e);
    }
    set
}

/// The options and analysis flags that the debug reporting switches.
fn dump_reporting(o: &mut Dump, e: &HEkk) {
    let opt = e.options_.as_ref().unwrap().borrow();
    o.i("opt.output_flag", opt.output_flag.get() as i64);
    o.i("opt.log_dev_level", opt.log_dev_level.get() as i64);
    o.i("opt.highs_analysis_level", opt.highs_analysis_level as i64);
    o.i("opt.highs_debug_level", opt.highs_debug_level as i64);
    o.i("analysis.analyse_simplex_runtime_data", e.analysis_.analyse_simplex_runtime_data as i64);
    o.i("analysis.analyse_simplex_time", e.analysis_.analyse_simplex_time as i64);
}

fn step_debug(st: &mut EState, r: &mut Reader, o: &mut Dump) {
    let sub = r.i();
    o.i("sub", sub);
    let e = &mut st.ekk;
    match sub {
        0 => e.debug_initialise(),
        1 => e.debug_report_initial_basis(),
        2 => {
            e.time_reporting(hint(r));
            dump_reporting(o, e);
        }
        3 => {
            let s = hint(r);
            e.debug_reporting(s, hint(r));
            dump_reporting(o, e);
        }
        4 => {
            let message = String::from_utf8(s_of(r)).unwrap();
            let a = algorithm_of(r.i());
            let phase = hint(r);
            let v = e.debug_simplex(&message, a, phase, r.i() != 0);
            o.i("status", v as i64);
        }
        5 => {
            let name = String::from_utf8(s_of(r)).unwrap();
            let (measure, col, row, tol) = (r.d(), r.d(), r.d(), r.d());
            e.debug_report_reinvert_on_numerical_trouble(&name, measure, col, row, tol, r.i() != 0);
        }
        6 => {
            let updated = r.d();
            let v = e.debug_updated_dual(updated, r.d());
            o.i("status", v as i64);
        }
        7 => {
            let lp = e.lp_.clone();
            o.i("status", e.debug_retained_data_ok(&lp) as i64);
        }
        8 => {
            let lp = e.lp_.clone();
            o.i("status", e.debug_basis_correct(Some(&lp)) as i64);
        }
        9 => o.i("status", e.debug_basis_consistent() as i64),
        10 => o.i("status", e.debug_nonbasic_flag_consistent() as i64),
        11 => {
            let lp = e.lp_.clone();
            o.i("status", e.debug_nonbasic_move(Some(&lp)) as i64);
        }
        12 => o.i("ok", e.debug_nla_scaling_ok(&e.lp_) as i64),
        13 => {
            let a = algorithm_of(r.i());
            o.i("status", e.debug_ok_for_solve(a, hint(r)) as i64);
        }
        14 => {
            let a = algorithm_of(r.i());
            o.i("ok", e.debug_work_arrays_ok(a, hint(r)) as i64);
        }
        15 => o.i("ok", e.debug_one_nonbasic_move_vs_work_arrays_ok(hint(r)) as i64),
        16 => {
            let num_free_col = hint(r);
            let mut set = read_hset(r);
            o.i("status", e.debug_nonbasic_free_column_set(num_free_col, &mut set) as i64);
        }
        17 | 18 => {
            let v = if sub == 17 {
                let message = String::from_utf8(s_of(r)).unwrap();
                e.dev_debug_dual_steepest_edge_weights(&message)
            } else {
                e.debug_dual_steepest_edge_weights(hint(r))
            };
            o.i("status", v as i64);
            let mut c = e.random_.clone();
            o.i("random", c.integer() as i64);
        }
        19 => o.i("status", e.debug_row_matrix() as i64),
        20 => o.i("status", e.debug_compute_dual(r.i() != 0) as i64),
        21 => {
            let message = String::from_utf8(s_of(r)).unwrap();
            o.i("status", e.debug_simplex_dual_infeasible(&message, r.i() != 0) as i64);
        }
        22 => o.i("ok", e.debug_no_shifts_or_perturbations() as i64),
        23..=25 => {
            let work_count = hint(r);
            let index = r.vi::<HighsInt>();
            let value = r.vd();
            let work_data: Vec<(HighsInt, f64)> = index.into_iter().zip(value).collect();
            let num_var = hint(r);
            let work_dual = r.vd();
            let select_theta = r.d();
            let remain_theta = r.d();
            let force = r.i() != 0;
            let opt = st.options.borrow();
            let v = match sub {
                23 => debug_dual_chuzc_fail_quad0(&opt, work_count, &work_data, num_var, &work_dual, select_theta, remain_theta, force),
                24 => debug_dual_chuzc_fail_quad1(&opt, work_count, &work_data, num_var, &work_dual, select_theta, force),
                _ => debug_dual_chuzc_fail_heap(&opt, work_count, &work_data, num_var, &work_dual, select_theta, force),
            };
            o.i("status", v as i64);
        }
        26 => {
            let opt = st.options.borrow();
            o.i("status", highs_rust::simplex::hsimplex_debug::debug_nonbasic_flag_consistent(&opt, &st.ekk.lp_, &st.ekk.basis_) as i64);
        }
        _ => unreachable!("debug {sub}"),
    }
}

fn step_ekk(st: &mut EState, r: &mut Reader, o: &mut Dump, dump_every: bool) {
    let op = r.i();
    o.i("op", op);
    match op {
        0 => {
            let mut lp = read_lp(r);
            st.saved_lp = lp.clone();
            st.ekk.move_lp(&mut lp, st.callback.clone(), st.options.clone(), st.timer.clone());
        }
        1 => set_option(r, &mut st.options.borrow_mut()),
        2 => {
            let v = st.ekk.set_basis();
            o.i("status", v as i64);
        }
        3 => {
            let mut b = HighsBasis::default();
            b.valid = r.i() != 0;
            b.col_status = r.vi::<HighsInt>().into_iter().map(status).collect();
            b.row_status = r.vi::<HighsInt>().into_iter().map(status).collect();
            let v = st.ekk.set_basis_from(&b);
            o.i("status", v as i64);
        }
        4 => {
            let v = st.ekk.initialise_simplex_lp_basis_and_factor(r.i() != 0);
            o.i("status", v as i64);
        }
        5 => st.ekk.initialise_for_solve(),
        6 => step_simple(st, r, o),
        7 => step_reg(st, r, o),
        8 => step_iteration(st, r, o),
        9 => step_factor(st, r, o),
        10 => step_bad_basis(st, r, o),
        11 => step_lp(st, r, o),
        12 => step_misc(st, r, o),
        13 => step_debug(st, r, o),
        14 => step_solve(st, r, o),
        _ => unreachable!("op {op}"),
    }
    if dump_every {
        dump_ekk(o, &st.ekk);
    }
}

fn finish_ekk(st: &EState, o: &mut Dump) {
    dump_ekk(o, &st.ekk);
    dump_nla(o, &st.ekk.simplex_nla_);
    dump_analysis(o, &st.ekk.analysis_);
}

fn run_ekk(p: &Prog, opt: &HighsOptions) -> Dump {
    let mut st = EState::new(opt);
    let mut r = Reader::new(p);
    let mut o = Dump::default();
    while r.more() {
        step_ekk(&mut st, &mut r, &mut o, true);
    }
    finish_ekk(&st, &mut o);
    o
}

// ---------------------------------------------------------------------
// The HEkk program generator: operations are chosen against the port's own
// state (a shadow run), so that each stays inside the original's domain.
// HEkk asserts its preconditions only in debug builds, and the reference is
// a release build: the generator carries them.

/// A matrix value, as in Phase 6.
fn e_value(g: &mut Gen) -> f64 {
    match g.below(16) {
        0..=5 => {
            let v = g.range_i64(-9, 9);
            if v == 0 {
                1.0
            } else {
                v as f64
            }
        }
        6..=8 => (g.range_i64(-1000, 1000) as f64) / 97.0 + 0.125,
        9 | 10 => 1.0,
        11 => -1.0,
        12 => pick(g, &[1e-3, -2e-4, 3e5, 1e-7]),
        _ => pick(g, &[0.5, -2.0, 3.0, 0.25, 1.5]),
    }
}

fn e_cost(g: &mut Gen) -> f64 {
    pick(g, &[0.0, 0.0, 1.0, -1.0, 2.5, -3.0, 1e-5, 17.0, 300.0, -0.01, 1e6])
}

/// A random LP in the form op 0 reads, with its dimensions.
fn gen_lp(g: &mut Gen, one: &mut Prog) -> (HighsInt, HighsInt) {
    let large = g.coin(12);
    let (nc, nr) = if large {
        (8 + g.below(30) as HighsInt, 6 + g.below(24) as HighsInt)
    } else {
        (g.below(8) as HighsInt, if g.coin(5) { 0 } else { 1 + g.below(7) as HighsInt })
    };
    let density = if large { pick(g, &[0.05, 0.1, 0.25]) } else { pick(g, &[0.3, 0.5, 0.8]) };
    let mut start = vec![0i64];
    let mut index = Vec::new();
    let mut value = Vec::new();
    let mut prev: Option<(Vec<i64>, Vec<f64>)> = None;
    for _ in 0..nc {
        // Sometimes a copy (or multiple) of the previous column: singular
        // bases.
        let col = match &prev {
            Some((pi, pv)) if g.coin(10) => {
                let m = pick(g, &[1.0, -2.0, 0.5]);
                (pi.clone(), pv.iter().map(|v| v * m).collect())
            }
            _ => {
                let mut ci = Vec::new();
                let mut cv = Vec::new();
                for i in 0..nr {
                    if (g.below(1000) as f64) < density * 1000.0 {
                        ci.push(i as i64);
                        cv.push(e_value(g));
                    }
                }
                (ci, cv)
            }
        };
        index.extend_from_slice(&col.0);
        value.extend_from_slice(&col.1);
        start.push(index.len() as i64);
        prev = Some(col);
    }
    let cb: Vec<(f64, f64)> = (0..nc).map(|_| bound_pair(g)).collect();
    let rb: Vec<(f64, f64)> = (0..nr).map(|_| bound_pair(g)).collect();
    let cost: Vec<f64> = (0..nc).map(|_| e_cost(g)).collect();
    one.i(0)
        .i(nc as i64)
        .i(nr as i64)
        .vd(&cost)
        .vd(&cb.iter().map(|x| x.0).collect::<Vec<_>>())
        .vd(&cb.iter().map(|x| x.1).collect::<Vec<_>>())
        .vd(&rb.iter().map(|x| x.0).collect::<Vec<_>>())
        .vd(&rb.iter().map(|x| x.1).collect::<Vec<_>>())
        .vi(&start)
        .vi(&index)
        .vd(&value)
        .i(pick(g, &[1, 1, -1]))
        .d(pick(g, &[0.0, 0.0, 1.5, -3.0]))
        .s(pick(g, &[&b""[..], b"m1", b"afiro"]));
    append_scale(g, one, nc, nr);
    (nc, nr)
}

fn append_scale(g: &mut Gen, one: &mut Prog, nc: HighsInt, nr: HighsInt) {
    let mode = pick(g, &[0, 0, 0, 1, 2]);
    one.i(mode);
    if mode != 0 {
        let col: Vec<f64> = (0..nc).map(|_| pick(g, &[1.0, 0.5, 2.0, 4.0, 0.125])).collect();
        let row: Vec<f64> = (0..nr).map(|_| pick(g, &[1.0, 2.0, 0.25, 8.0])).collect();
        one.i(g.below(6) as i64).d(pick(g, &[1.0, 2.0, 0.5])).vd(&col).vd(&row);
    }
}

/// An instance LP in the form op 0 reads.
fn lp_op(g: &mut Gen, one: &mut Prog, lp: &HighsLp) {
    let m = &lp.a_matrix_;
    one.i(0)
        .i(lp.num_col_ as i64)
        .i(lp.num_row_ as i64)
        .vd(&lp.col_cost_)
        .vd(&lp.col_lower_)
        .vd(&lp.col_upper_)
        .vd(&lp.row_lower_)
        .vd(&lp.row_upper_)
        .vi(&m.start_)
        .vi(&m.index_)
        .vd(&m.value_)
        .i(lp.sense_ as i64)
        .d(lp.offset_)
        .s(&lp.model_name_);
    append_scale(g, one, lp.num_col_, lp.num_row_);
}

/// Generator bookkeeping: what the port's state does not show.
struct EGen {
    st: EState,
    p: Prog,
    /// After clear(): the HEkk has no options until the next load.
    dirty: bool,
    loaded: bool,
    /// The NLA's pointers (lp, basis, options, analysis) are set: after
    /// HSimplexNla::clear() they are null until the next setup/setPointers.
    nla_ptrs: bool,
    /// Dimensions at putIterate.
    iterate_dims: Option<(HighsInt, HighsInt)>,
    ops: Vec<u64>,
    /// The function-local statics of the debug code are set in this
    /// program (the original's are process-wide: a program reads only what
    /// it set).
    simplex_inited: bool,
    compute_dual_len: Option<usize>,
    debug_reporting_saved: bool,
    time_reporting_saved: bool,
    /// Percentage of steps that are debug checks or array entries (the
    /// debug gate), else the usual mix.
    debug_share: u64,
    /// A nonbasic flag or basic index was set: the basis is no longer one
    /// that the solver's operations accept (the original reads past its
    /// arrays), so only the checks, which are written for such bases, and
    /// further entries follow.
    broken_basis: bool,
    /// Operations rejected because the port panicked.
    panics: u64,
    /// Solves tried, and those rejected.
    solves: u64,
    solves_rejected: u64,
    /// Diagnosis (`HIGHS_ORACLE_KEEP_PANIC`): keep the first solve that
    /// panics, and end the program there.
    keep_panic: bool,
    kept: bool,
    /// The accepted operations (their first entries), with
    /// `HIGHS_ORACLE_GEN_NOTES`.
    history: Vec<String>,
    /// Why the last rejected operation was rejected (its notes).
    last_notes: Vec<&'static str>,
}

thread_local! {
    static SILENT_PANIC: Cell<bool> = const { Cell::new(false) };
    static PANIC_FILES: Cell<u64> = const { Cell::new(0) };
}

/// A panic hook that is silent while the generator tries an operation.
fn silent_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !SILENT_PANIC.with(|c| c.get()) {
                previous(info);
            } else if std::env::var("HIGHS_ORACLE_GEN_NOTES").is_ok() {
                let loc = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
                eprintln!("gen panic at {loc}: {}", info.payload().downcast_ref::<String>().cloned().or_else(|| info.payload().downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default());
            }
        }));
    });
}

/// The facts about the shadow HEkk that preconditions use.
struct Facts {
    nc: HighsInt,
    nr: HighsInt,
    ntot: usize,
    lp_ok: bool,
    basis_ok: bool,
    nla_ok: bool,
    inv_ok: bool,
    work_ok: bool,
    ar_ok: bool,
    ar_buildable: bool,
    edge_ok: bool,
    rand_ok: bool,
    /// Scale factors for every column and row (after dualize they are not
    /// flipped: the original reads past them).
    scale_ok: bool,
}

impl EGen {
    fn new(opt: &HighsOptions) -> Self {
        EGen {
            st: EState::new(opt),
            p: Prog::default(),
            dirty: false,
            loaded: false,
            nla_ptrs: false,
            iterate_dims: None,
            ops: vec![0; 15],
            simplex_inited: false,
            compute_dual_len: None,
            debug_reporting_saved: false,
            time_reporting_saved: false,
            debug_share: 0,
            broken_basis: false,
            panics: 0,
            solves: 0,
            solves_rejected: 0,
            keep_panic: std::env::var("HIGHS_ORACLE_KEEP_PANIC").is_ok(),
            kept: false,
            history: Vec::new(),
            last_notes: Vec::new(),
        }
    }

    fn facts(&self) -> Facts {
        let e = &self.st.ekk;
        let nc = e.lp_.num_col_;
        let nr = e.lp_.num_row_;
        let ntot = (nc + nr) as usize;
        let (ncu, nru) = (nc as usize, nr as usize);
        let lp = &e.lp_;
        let m = &lp.a_matrix_;
        let lp_ok = self.loaded
            && !self.dirty
            && lp.col_cost_.len() >= ncu
            && lp.col_lower_.len() >= ncu
            && lp.col_upper_.len() >= ncu
            && lp.row_lower_.len() >= nru
            && lp.row_upper_.len() >= nru
            && m.format_ == MatrixFormat::Colwise
            && m.start_.len() == ncu + 1
            && m.index_.len() == m.start_[ncu] as usize;
        let b = &e.basis_;
        let basis_ok = lp_ok
            && e.status_.has_basis
            && b.basic_index_.len() == nru
            && b.nonbasic_flag_.len() == ntot
            && b.nonbasic_move_.len() == ntot
            && b.basic_index_.iter().all(|&v| (v as usize) < ntot);
        let f = &e.simplex_nla_.factor_;
        let fm_ok = if e.factor_matrix_scaled {
            e.scaled_a_matrix_.start_.len() == ncu + 1 && e.scaled_a_matrix_.num_row_ == nr
        } else {
            true
        };
        let scale_ok = !lp.scale_.has_scaling || (lp.scale_.col.len() >= ncu && lp.scale_.row.len() >= nru);
        let nla_ok = lp_ok && self.nla_ptrs && e.status_.has_nla && f.num_row == nr && f.num_col == nc && fm_ok && scale_ok;
        let inv_ok = nla_ok && basis_ok && e.status_.has_invert;
        let i = &e.info_;
        let work_ok = [&i.work_cost_, &i.work_dual_, &i.work_shift_, &i.work_lower_, &i.work_upper_, &i.work_range_, &i.work_value_, &i.work_lower_shift_, &i.work_upper_shift_]
            .iter()
            .all(|v| v.len() == ntot)
            && [&i.base_lower_, &i.base_upper_, &i.base_value_].iter().all(|v| v.len() == nru);
        let ar = &e.ar_matrix_;
        let ar_ok = lp_ok
            && e.status_.has_ar_matrix
            && ar.num_row_ == nr
            && ar.num_col_ == nc
            && ar.start_.len() == nru + 1
            && ar.p_end_.len() == nru;
        let ar_buildable = lp_ok && b.nonbasic_flag_.len() == ntot;
        let edge_ok = e.dual_edge_weight_.len() == nru
            && e.scattered_dual_edge_weight_.len() == ntot
            && i.backtracking_basis_edge_weight_.len() == ntot;
        let rand_ok = i.num_tot_random_value_.len() == ntot && i.num_tot_permutation_.len() == ntot && i.num_col_permutation_.len() == ncu;
        Facts { nc, nr, ntot, lp_ok, basis_ok, nla_ok, inv_ok, work_ok, ar_ok, ar_buildable, edge_ok, rand_ok, scale_ok }
    }

    /// Runs `one` on the shadow; keeps it if the port noted no undefined
    /// behaviour of the original, else restores the state.
    fn try_op(&mut self, one: Prog) -> bool {
        if std::env::var("HIGHS_ORACLE_GEN_TRACE").is_ok() {
            eprintln!("gen op: ia {:?} da {:?} sa {:?}", one.ia, one.da, String::from_utf8_lossy(&one.sa));
        }
        let consistent_before = basis_consistent(&self.st.ekk);
        let corrupts = one.ia.len() > 3 && one.ia[..3] == [6, 56, 28] && (one.ia[3] == 1 || one.ia[3] == 2);
        let saved = self.st.clone();
        let saved_opt = {
            let o = self.st.options.borrow();
            (o.clone(), o.output_flag.get(), o.log_dev_level.get())
        };
        // The port panics where the original's behaviour is undefined (an
        // index out of range): such an operation is rejected as well.
        silent_panics();
        SILENT_PANIC.with(|c| c.set(true));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ub::capture(|| {
                capture_printf(|| {
                    let mut r = Reader::new(&one);
                    let mut o = Dump::default();
                    while r.more() {
                        step_ekk(&mut self.st, &mut r, &mut o, false);
                    }
                })
            })
        }));
        SILENT_PANIC.with(|c| c.set(false));
        let mut notes = match caught {
            Ok((_, notes)) => notes,
            Err(_) => {
                self.panics += 1;
                if self.keep_panic && one.ia[0] == 14 && !self.kept {
                    // For a diagnosis: the program up to and with the
                    // operation that panicked.
                    self.kept = true;
                    self.p.ia.extend_from_slice(&one.ia);
                    self.p.da.extend_from_slice(&one.da);
                    self.p.sa.extend_from_slice(&one.sa);
                }
                vec!["panic"]
            }
        };
        // Refactor information in use for another basis rebuilds the basic
        // variables of that basis with this basis's flags (H44): the
        // solver's operations then read past the row-wise matrix.
        if consistent_before && !corrupts && !basis_consistent(&self.st.ekk) {
            notes.push("basis made inconsistent");
        }
        if !notes.is_empty() {
            self.last_notes = notes.clone();
            if std::env::var("HIGHS_ORACLE_GEN_NOTES").is_ok() {
                eprintln!("gen op rejected: ia {:?}: {:?}", &one.ia[..one.ia.len().min(3)], notes);
            }
            self.st = saved;
            let mut o = self.st.options.borrow_mut();
            *o = saved_opt.0;
            o.output_flag.set(saved_opt.1);
            o.log_dev_level.set(saved_opt.2);
            return false;
        }
        self.ops[one.ia[0] as usize] += 1;
        if std::env::var("HIGHS_ORACLE_GEN_NOTES").is_ok() {
            self.history.push(format!("{:?}", &one.ia[..one.ia.len().min(8)]));
        }
        self.p.ia.extend_from_slice(&one.ia);
        self.p.da.extend_from_slice(&one.da);
        self.p.sa.extend_from_slice(&one.sa);
        true
    }

    fn simple(&mut self, sub: i64) -> bool {
        let mut one = Prog::default();
        one.i(6).i(sub);
        self.try_op(one)
    }

    /// Loads an LP (random, or `lp`), first invalidating a loaded HEkk as
    /// the Highs class does on a model change.
    fn load(&mut self, g: &mut Gen, lp: Option<&HighsLp>) {
        // Refactor information in use is for the factor's dimensions: the
        // next build reads it whatever the LP (HFactor::setup keeps it).
        if self.st.ekk.simplex_nla_.factor_.refactor_info_.use_ {
            return;
        }
        if self.loaded && !self.dirty {
            match g.below(3) {
                0 => {
                    self.simple(35);
                }
                1 => {
                    let mut one = Prog::default();
                    one.i(6).i(34).i(pick(g, &[4, 6, 8]));
                    self.try_op(one);
                }
                _ => {
                    self.simple(48);
                }
            }
        }
        let mut one = Prog::default();
        match lp {
            Some(lp) => lp_op(g, &mut one, lp),
            None => {
                gen_lp(g, &mut one);
            }
        }
        if self.try_op(one) {
            self.loaded = true;
            self.dirty = false;
            self.nla_ptrs = false;
        }
    }

    /// Sizes registers 0..3 for an iteration: rows, rows, rows, rows.
    fn regs_for_rows(&mut self, nr: HighsInt, ks: &[usize]) {
        for &k in ks {
            if self.st.reg[k].size != nr {
                let mut one = Prog::default();
                one.i(7).i(0).i(k as i64).i(nr as i64);
                self.try_op(one);
            }
        }
    }

    fn init(&mut self, g: &mut Gen) {
        let mut one = Prog::default();
        if g.coin(50) {
            one.i(5);
        } else {
            one.i(4).i(g.coin(20) as i64);
        }
        if self.try_op(one) {
            self.nla_ptrs = true;
        }
    }

    /// A step: one operation (sometimes with set-up operations first).
    fn step(&mut self, g: &mut Gen, base_lp: Option<&HighsLp>) {
        if !self.loaded || self.dirty {
            if g.coin(10) {
                self.option(g);
            } else {
                self.load(g, base_lp);
            }
            return;
        }
        let f = self.facts();
        if self.broken_basis || (self.debug_share > 0 && g.below(100) < self.debug_share) {
            if g.coin(30) {
                self.simple_op_with(g, &f, 56);
            } else {
                self.debug_op(g, &f);
            }
            return;
        }
        match g.below(100) {
            0..=2 => self.load(g, base_lp),
            3..=7 => self.option(g),
            8..=11 => {
                let mut one = Prog::default();
                one.i(2);
                if f.lp_ok {
                    self.try_op(one);
                }
            }
            12..=15 => {
                if f.lp_ok {
                    let mut one = Prog::default();
                    gen_highs_basis(g, &mut one, f.nc, f.nr);
                    self.try_op(one);
                }
            }
            16..=23 => {
                let has_nla = self.st.ekk.status_.has_nla;
                let fac = &self.st.ekk.simplex_nla_.factor_;
                let nla_dims = !has_nla || (fac.num_row == f.nr && fac.num_col == f.nc);
                let inv = !self.st.ekk.status_.has_invert || f.inv_ok;
                if f.lp_ok && f.scale_ok && nla_dims && inv && (!self.st.ekk.status_.has_basis || f.basis_ok) {
                    self.init(g);
                }
            }
            24..=43 => self.simple_op(g, &f),
            44..=55 => self.reg_op(g, &f),
            56..=67 => self.iteration(g, &f),
            68..=76 => self.factor_op(g, &f),
            77..=82 => self.bad_basis_op(g, &f),
            83..=90 => self.lp_op(g, &f),
            91..=95 => self.misc_op(g, &f),
            _ => self.debug_op(g, &f),
        }
    }

    fn option(&mut self, g: &mut Gen) {
        let mut one = Prog::default();
        let key = g.below(25) as i64;
        one.i(1).i(key);
        match key {
            0 => one.i(g.below(5) as i64),
            1 => one.i(g.range_i64(-1, 2)),
            2 => one.i(g.below(4) as i64),
            3 => one.i(pick(g, &[1, 2, 3, 10, 5000])),
            4 | 5 => one.d(pick(g, &[1e-7, 1e-9, 1e-5, 0.5])),
            6 => one.d(pick(g, &[0.1, 0.01, 0.5, 0.9])),
            7 => one.d(pick(g, &[f64::INFINITY, f64::INFINITY, 1e10, -1.0, 0.0])),
            8 => one.i(pick(g, &[2147483647, 0, 3, 10])),
            9 => one.i(pick(g, &[1, 1, 2, 5])),
            10 | 11 => one.d(pick(g, &[1.0, 0.0, 2.5])),
            12 => one.i(g.below(5) as i64),
            13 => one.d(pick(g, &[1e-8, 0.0, -1.0, 1e-3])),
            14 | 21 => one.i(g.coin(50) as i64),
            15 => one.d(pick(g, &[10.0, 1e-3, 1.0])),
            16 => one.d(pick(g, &[1e-4, 1e-8, 1.0])),
            17 => one.i(g.range_i64(-3, 3)),
            18 => one.d(pick(g, &[1e-9, 1e-3, 0.5])),
            19 | 20 => one.i(g.below(9) as i64),
            22 => one.d(pick(g, &[1e-10, 1e-7, 1e-3])),
            23 => one.s(pick(g, &[&b"off"[..], b"on", b"choose"])),
            _ => one.i(g.below(4) as i64),
        };
        self.try_op(one);
    }

    /// Whether the state allows an initialisation for a solve (op 4, 5 or
    /// 14): the factor's dimensions, the invert and the basis agree with
    /// the LP.
    fn init_ok(&self, f: &Facts) -> bool {
        let e = &self.st.ekk;
        let has_nla = e.status_.has_nla;
        let fac = &e.simplex_nla_.factor_;
        let nla_dims = !has_nla || (fac.num_row == f.nr && fac.num_col == f.nc);
        let inv = !e.status_.has_invert || f.inv_ok;
        f.lp_ok && f.scale_ok && nla_dims && inv && (!e.status_.has_basis || f.basis_ok)
    }

    /// `HEkk::solve` (op 14), with the trace callback mostly installed.
    fn solve_op(&mut self, g: &mut Gen) -> bool {
        let f = self.facts();
        if !self.init_ok(&f) || self.broken_basis {
            return false;
        }
        // The solver keeps a row-wise matrix it has (whose partition an
        // iteration without updateMatrix leaves stale) and edge weights it
        // has (sized for the LP they were computed for): it reads past
        // them otherwise.
        let e = &self.st.ekk;
        if e.status_.has_ar_matrix && !(f.ar_ok && ar_partition_consistent(e)) {
            return false;
        }
        // Without a basis the solve sets the logical basis, and keeps the
        // row-wise matrix partitioned for the old one (clearNlaStatus
        // leaves has_ar_matrix).
        if e.status_.has_ar_matrix && !e.status_.has_basis {
            return false;
        }
        if e.status_.has_dual_steepest_edge_weights && !f.edge_ok {
            return false;
        }
        // An iteration limit: a solve that cycles ends in both. And a trace
        // of bounded size: each callback dumps the HEkk.
        if self.st.options.borrow().simplex_iteration_limit > 1000 {
            let mut one = Prog::default();
            one.i(1).i(8).i(1000);
            self.try_op(one);
        }
        let min_frequency = match f.ntot {
            0..=30 => 1,
            31..=80 => 5,
            81..=300 => 20,
            301..=1000 => 100,
            _ => 250,
        };
        if self.st.options.borrow().simplex_callback_frequency < min_frequency {
            let mut one = Prog::default();
            one.i(1).i(9).i(min_frequency as i64);
            self.try_op(one);
        }
        let mut one = Prog::default();
        let interrupt_at = if g.coin(8) { 1 + g.below(30) as i64 } else { 0 };
        one.i(14).i(g.coin(8) as i64).i(g.coin(85) as i64).i(g.coin(90) as i64).i(interrupt_at);
        self.solves += 1;
        let level = self.st.options.borrow().highs_debug_level;
        let panics_before = self.panics;
        let refactor_in_use = self.st.ekk.simplex_nla_.factor_.refactor_info_.use_;
        let has_invert = self.st.ekk.status_.has_invert;
        let primal_work = |e: &HEkk| e.info_.primal_phase1_iteration_count + e.info_.primal_phase2_iteration_count + e.info_.primal_bound_swap;
        let primal_before = primal_work(&self.st.ekk);
        let one_copy = one.clone();
        let accepted = self.try_op(one);
        if self.panics > panics_before {
            if let Ok(dir) = std::env::var("HIGHS_ORACLE_PANIC_DIR") {
                // The program up to and with the solve that panicked.
                let mut p = self.p.clone();
                p.ia.extend_from_slice(&one_copy.ia);
                p.da.extend_from_slice(&one_copy.da);
                p.sa.extend_from_slice(&one_copy.sa);
                let k = PANIC_FILES.with(|c| {
                    let v = c.get();
                    c.set(v + 1);
                    v
                });
                let text = format!("{:?}\n{:?}\n{:?}\n", p.ia, p.da.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), p.sa);
                std::fs::write(format!("{dir}/panic{k}.txt"), text).unwrap();
            }
        }
        if self.panics > panics_before && std::env::var("HIGHS_ORACLE_GEN_NOTES").is_ok() {
            eprintln!("solve panic: refactor info in use {refactor_in_use}, has_invert {has_invert}; after {}", self.history.join(" "));
        }
        if accepted {
            // Accepted solves with the primal strategy, and others in which
            // the dual called the primal simplex and it iterated.
            if self.st.ekk.info_.simplex_strategy == K_SIMPLEX_STRATEGY_PRIMAL {
                PRIMAL_SOLVES.with(|c| c.borrow_mut().0 += 1);
            } else if primal_work(&self.st.ekk) > primal_before {
                PRIMAL_SOLVES.with(|c| c.borrow_mut().1 += 1);
            }
            self.nla_ptrs = true;
            if level >= 1 {
                self.simplex_inited = true;
            }
            true
        } else {
            self.solves_rejected += 1;
            // The rejection class: the first note of the solve.
            let class = self.last_notes.first().copied().unwrap_or("(none)");
            SOLVE_REJECTIONS.with(|c| *c.borrow_mut().entry(class).or_insert(0) += 1);
            false
        }
    }

    /// An option that the dual simplex reads.
    fn solve_option(&mut self, g: &mut Gen) {
        let mut one = Prog::default();
        let key = pick(g, &[0, 0, 1, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 19, 20, 21, 23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 31, 6, 22, 11, 11, 32, 32, 4]);
        one.i(1).i(key);
        match key {
            0 => one.i(pick(g, &[1, 1, 1, 0, 2, 3, 3, 4, 4, 4])),
            11 => one.d(pick(g, &[1.0, 1.0, 0.0, 2.5, 100.0])),
            32 => one.i(g.range_i64(-1, 2)),
            1 => one.i(g.range_i64(-1, 2)),
            2 => one.i(g.below(4) as i64),
            3 => one.i(pick(g, &[1, 2, 3, 10, 50, 5000])),
            4 | 5 => one.d(pick(g, &[1e-7, 1e-7, 1e-9, 1e-5, 1e-3])),
            6 => one.d(pick(g, &[0.1, 0.01, 0.5, 0.9])),
            8 => one.i(pick(g, &[1000, 0, 1, 3, 10, 25])),
            9 => one.i(pick(g, &[1, 1, 1, 2, 5])),
            10 => one.d(pick(g, &[1.0, 0.0, 2.5, 100.0])),
            12 => one.i(g.below(5) as i64),
            13 => one.d(pick(g, &[1e-8, 0.0, 1e-3])),
            14 | 21 | 29 | 30 => one.i(g.coin(50) as i64),
            15 => one.d(pick(g, &[10.0, 1e-3, 1.0])),
            16 => one.d(pick(g, &[1e-4, 1e-8, 1.0])),
            17 => one.i(g.range_i64(-2, 2)),
            19 | 20 => one.i(g.below(9) as i64),
            22 => one.d(pick(g, &[1e-10, 1e-7, 1e-3])),
            23 => one.s(pick(g, &[&b"off"[..], b"on", b"choose"])),
            24 => one.i(pick(g, &[0, 0, 1, 2, 3])),
            25 | 26 => one.i(pick(g, &[0, 0, 1, 2])),
            27 => one.d(pick(g, &[f64::INFINITY, 0.0, -5.0, 10.0, 1e3])),
            // A time limit only where the timer decides without a clock.
            7 => one.d(pick(g, &[f64::INFINITY, f64::INFINITY, -1.0])),
            // The analysis without its timers.
            31 => one.i(pick(g, &[0, 1, 2, 4, 6, 7, 16, 18, 22])),
            _ => one.d(pick(g, &[1e-9, 1e-6, 1e-3, 0.5])),
        };
        self.try_op(one);
    }

    fn simple_op(&mut self, g: &mut Gen, f: &Facts) {
        let sub = g.below(58) as i64;
        self.simple_op_with(g, f, sub);
    }

    fn simple_op_with(&mut self, g: &mut Gen, f: &Facts, sub: i64) {
        let e = &self.st.ekk;
        let mut one = Prog::default();
        one.i(6).i(sub);
        let ok = match sub {
            0 | 1 => f.inv_ok && f.work_ok,
            2..=5 | 9 | 10 => f.basis_ok && f.work_ok,
            6 => {
                one.i(pick(g, &[1, 2]));
                f.basis_ok && f.work_ok
            }
            7 => f.basis_ok && f.work_ok,
            8 => {
                one.i(g.below(3) as i64).i(pick(g, &[1, 2]));
                f.basis_ok && f.work_ok
            }
            11 => f.lp_ok && e.basis_.nonbasic_flag_.len() == f.ntot,
            12 | 19 | 22..=29 | 31..=33 | 37..=47 | 50 | 51 | 53 | 54 | 55 => {
                if sub == 31 {
                    // Only the run-time data analysis: with the solver or
                    // factor time on, reports print clock times.
                    f.lp_ok && self.st.options.borrow().highs_analysis_level & !4 == 0
                } else {
                    true
                }
            }
            13..=16 => f.work_ok && f.lp_ok,
            17 | 18 => {
                let perturb = g.coin(40);
                one.i(g.below(3) as i64).i(pick(g, &[1, 2, 4, -1])).i(perturb as i64);
                let pert_ok = !perturb || (f.rand_ok && f.nc > 0);
                f.work_ok && f.lp_ok && f.basis_ok && pert_ok
            }
            20 => f.ar_buildable && (!e.status_.has_ar_matrix || f.ar_ok),
            21 => {
                one.i(g.coin(50) as i64);
                f.inv_ok && e.dual_edge_weight_.len() == f.nr as usize
            }
            30 => true,
            34 => {
                let a = g.below(13) as i64;
                one.i(a);
                true
            }
            35 | 36 => g.coin(15),
            48 | 49 => true,
            52 => true,
            57 => {
                one.i(g.below(f.ntot.max(1) as u64) as i64);
                f.work_ok && f.basis_ok && f.ntot > 0
            }
            56 => {
                let field = if g.coin(30) { 28 } else { g.below(28) as i64 };
                one.i(field);
                let mut field_ok = true;
                match field {
                    21..=24 => {
                        one.d(pick(g, &[f64::INFINITY, 0.0, 1.0, 1e-4]));
                    }
                    25 => {
                        one.i(pick(g, &[7, 8, 9, 10, 0, 14]));
                    }
                    26 | 27 => {
                        one.i(g.coin(50) as i64);
                    }
                    28 => {
                        // An entry of a basis or work array: values that the
                        // debug checks tell apart.
                        let arr = g.below(13) as i64;
                        let i = &e.info_;
                        let len = match arr {
                            0 => e.basis_.nonbasic_move_.len(),
                            1 => e.basis_.nonbasic_flag_.len(),
                            2 => e.basis_.basic_index_.len(),
                            3 => i.work_value_.len(),
                            4 => i.work_lower_.len(),
                            5 => i.work_upper_.len(),
                            6 => i.work_dual_.len(),
                            7 => i.work_cost_.len(),
                            8 => i.work_range_.len(),
                            9 => i.work_shift_.len(),
                            10 => i.base_value_.len(),
                            11 => i.base_lower_.len(),
                            _ => e.dual_edge_weight_.len(),
                        };
                        let k = g.below(len.max(1) as u64) as usize;
                        let v = match arr {
                            0 => pick(g, &[-1.0, 0.0, 1.0]),
                            1 => pick(g, &[0.0, 1.0, 1.0, -1.0]),
                            2 => g.below(f.ntot.max(1) as u64) as f64,
                            3 if k < len && k < i.work_lower_.len() && k < i.work_upper_.len() => {
                                pick(g, &[i.work_lower_[k], i.work_upper_[k], 0.0, 0.5, i.work_value_[k] + 1e-9])
                            }
                            4 | 5 => pick(g, &[f64::INFINITY, -f64::INFINITY, 0.0, -1.0, 1.0, 2.0]),
                            12 => pick(g, &[1.0, 2.0, 1e-3, 1e6]),
                            _ => pick(g, &[0.0, 1.0, -1.0, 1e-13, 1e-7, 0.5, 1e-3]),
                        };
                        one.i(arr).i(k as i64).d(v);
                        field_ok = k < len && f.lp_ok;
                    }
                    17 => {
                        one.i(g.coin(40) as i64);
                    }
                    // debugReporting(1) on return reads what (-1) saved.
                    18 => {
                        one.i((self.debug_reporting_saved && g.coin(50)) as i64);
                    }
                    19 => {
                        one.i(pick(g, &[0, -999, -999, 3]));
                    }
                    20 => {
                        one.d(pick(g, &[0.0, 1.0, 2.5]));
                    }
                    0 => {
                        one.i(g.below(50) as i64);
                    }
                    1 => {
                        one.i(pick(g, &[0, 1, 2, 3, 15, 40]));
                    }
                    15 | 16 => {
                        one.i(pick(g, &[0, 0, 1, 3, -1]));
                    }
                    2 => {
                        one.i(pick(g, &[1, 3, 100]));
                    }
                    3 | 4 => {
                        one.d(pick(g, &[0.0, 10.0, 1e4]));
                    }
                    8 => {
                        one.i(g.below(10) as i64);
                    }
                    13 => {
                        one.i(g.below(4) as i64);
                    }
                    _ => {
                        one.i(g.coin(50) as i64);
                    }
                }
                // A fresh invert must be a real one: computeFactor then skips.
                field_ok && (field != 10 || f.inv_ok)
            }
            _ => false,
        };
        if !ok {
            return;
        }
        let was_initialised = e.status_.initialised_for_new_lp;
        let action = if sub == 34 { one.ia[2] } else { -1 };
        let breaks_basis = sub == 56 && one.ia[2] == 28 && (one.ia[3] == 1 || one.ia[3] == 2);
        if self.broken_basis && !(sub == 56) {
            return;
        }
        if self.try_op(one) {
            if breaks_basis {
                self.broken_basis = true;
            }
            match sub {
                35 | 36 => self.dirty = true,
                34 if [4, 5, 6, 7, 8].contains(&action) => self.dirty = true,
                32 if !was_initialised => self.nla_ptrs = false,
                _ => {}
            }
        }
    }

    /// Sizes register `k` to `size`, and sometimes fills it.
    fn reg_ready(&mut self, g: &mut Gen, k: usize, size: HighsInt) {
        if self.st.reg[k].size != size {
            let mut one = Prog::default();
            one.i(7).i(0).i(k as i64).i(size as i64);
            self.try_op(one);
        }
        if size > 0 && g.coin(50) {
            let mut idx: Vec<i64> = (0..size as i64).collect();
            for x in (1..idx.len()).rev() {
                let j = g.below(x as u64 + 1) as usize;
                idx.swap(x, j);
            }
            idx.truncate(1 + g.below(size as u64) as usize);
            let vals: Vec<f64> = idx.iter().map(|_| e_value(g)).collect();
            let mut one = Prog::default();
            one.i(7).i(1).i(k as i64).vi(&idx).vd(&vals).i(0);
            self.try_op(one);
        }
    }

    fn reg_op(&mut self, g: &mut Gen, f: &Facts) {
        let sub = g.below(18) as i64;
        let k = g.below(4) as usize;
        let k2 = (k + 1 + g.below(3) as usize) % 4;
        if g.coin(60) {
            // The registers the operation needs, as the solvers size them.
            let (nr, nc) = (f.nr, f.nc);
            match sub {
                7 | 8 => {
                    self.reg_ready(g, k, nr);
                    self.reg_ready(g, k2, nc);
                }
                14 | 17 => {
                    self.reg_ready(g, k, nr);
                    self.reg_ready(g, k2, nr);
                }
                2..=6 | 10..=13 | 15 | 16 => self.reg_ready(g, k, nr),
                _ => {}
            }
        }
        let f = &self.facts();
        let e = &self.st.ekk;
        let nr = f.nr;
        let nc = f.nc;
        let ntot = f.ntot as HighsInt;
        let size_k = self.st.reg[k].size;
        let mut one = Prog::default();
        one.i(7).i(sub);
        let ok = match sub {
            0 => {
                one.i(k as i64).i(pick(g, &[nr, nr, nc, ntot, 0]) as i64);
                true
            }
            1 => {
                let n = size_k.max(0) as usize;
                let mut idx: Vec<i64> = (0..n as i64).collect();
                for x in (1..n).rev() {
                    let j = g.below(x as u64 + 1) as usize;
                    idx.swap(x, j);
                }
                let count = if n == 0 { 0 } else { g.below(n as u64 + 1) as usize };
                idx.truncate(count);
                let small = self.st.options.borrow().small_matrix_value;
                let vals: Vec<f64> = idx.iter().map(|_| if g.coin(8) { pick(g, &[small, -small, 1e-14]) } else { e_value(g) }).collect();
                one.i(k as i64).vi(&idx).vd(&vals).i(g.coin(50) as i64);
                true
            }
            2 | 3 => {
                one.i(k as i64).d(pick(g, &[0.0, 0.05, 0.5, 1.0]));
                f.inv_ok && size_k == nr
            }
            4 => {
                one.i(g.below(ntot.max(1) as u64) as i64).i(k as i64);
                f.inv_ok && size_k == nr && ntot > 0
            }
            5 => {
                one.i(g.below(nr.max(1) as u64) as i64).i(k as i64);
                f.inv_ok && size_k == nr && nr > 0
            }
            6 => {
                one.i(k as i64);
                f.inv_ok && size_k == nr
            }
            7 => {
                let ap = k2;
                let quad = g.coin(30);
                one.i(quad as i64).i(k as i64).i(ap as i64);
                let ep = &self.st.reg[k];
                let density = ep.count as f64 / nr as f64;
                let (use_col, _) = e.choose_price_technique(e.info_.price_strategy, density);
                f.basis_ok && size_k == nr && self.st.reg[ap].size == nc && (use_col || f.ar_ok) && nr > 0
            }
            8 => {
                let row = k2;
                one.i(k as i64).i(row as i64);
                f.lp_ok && size_k == nr && self.st.reg[row].size == nc
            }
            9 => true,
            10 => {
                one.i(g.below(ntot.max(1) as u64) as i64).i(k as i64);
                f.work_ok && f.basis_ok && size_k == nr && ntot > 0
            }
            11 => {
                let tol = self.st.options.borrow().primal_feasibility_tolerance;
                one.i(k as i64).d(pick(g, &[0.0, 1.0, 1e-9, -3.0, tol, -tol]));
                e.bad_basis_change_.iter().all(|c| c.row_out < size_k)
            }
            12 => {
                one.i(k as i64).i(pick(g, &[-1, 1])).i(g.below(nr.max(1) as u64) as i64);
                // Its debug reports print through the NLA's LP and read the
                // nonbasic flags of the proof's columns.
                let reports_ok = !e.debug_iteration_report_ || (f.nla_ok && f.basis_ok);
                f.lp_ok && size_k == nr && (f.ar_ok || (!e.status_.has_ar_matrix && f.basis_ok)) && reports_ok
            }
            13 => {
                one.i(g.below(nr.max(1) as u64) as i64).i(k as i64);
                f.inv_ok && size_k == nr && nr > 0
            }
            14 => {
                let res = k2;
                one.i(g.below(nr.max(1) as u64) as i64).i(k as i64).i(res as i64);
                f.basis_ok && size_k == nr && self.st.reg[res].size == nr && nr > 0
            }
            15 => {
                one.i(g.below(nr.max(1) as u64) as i64).i(k as i64);
                f.inv_ok && size_k == nr && nr > 0
            }
            16 => {
                one.i(k as i64).d(pick(g, &[1.0, 2.5, 0.1]));
                e.dual_edge_weight_.len() >= nr as usize && size_k == nr
            }
            _ => {
                let dse = k2;
                one.i(g.below(nr.max(1) as u64) as i64)
                    .i(g.below(ntot.max(1) as u64) as i64)
                    .i(k as i64)
                    .d(pick(g, &[1.0, 0.5, 4.0]))
                    .d(pick(g, &[-2.0, 0.5, -1.0]))
                    .i(dse as i64);
                f.nla_ok
                    && f.basis_ok
                    && e.dual_edge_weight_.len() >= nr as usize
                    && size_k == nr
                    && self.st.reg[dse].size >= nr
                    && nr > 0
            }
        };
        if ok {
            self.try_op(one);
        }
    }

    fn iteration(&mut self, g: &mut Gen, f: &Facts) {
        let nr = f.nr;
        if !(f.inv_ok && f.work_ok && nr > 0 && self.st.ekk.info_.update_count < 30) {
            return;
        }
        self.regs_for_rows(nr, &[0, 1, 2, 3]);
        let e = &self.st.ekk;
        let nonbasic: Vec<HighsInt> = (0..f.ntot as HighsInt).filter(|&v| e.basis_.nonbasic_flag_[v as usize] != 0).collect();
        if nonbasic.is_empty() {
            return;
        }
        let variable_in = nonbasic[g.below(nonbasic.len() as u64) as usize];
        // The pivotal column, in register 3, to choose a stable pivot.
        let mut one = Prog::default();
        one.i(7).i(4).i(variable_in as i64).i(3);
        if !self.try_op(one) {
            return;
        }
        let col = &self.st.reg[3];
        let max = (0..nr as usize).map(|i| col.array[i].abs()).fold(0.0, f64::max);
        if !(max > 1e-7) {
            return;
        }
        let rows: Vec<usize> = (0..nr as usize).filter(|&i| col.array[i].abs() >= 0.1 * max).collect();
        let row_out = rows[g.below(rows.len() as u64) as usize];
        let f = self.facts();
        let e = &self.st.ekk;
        let edge_len = e.dual_edge_weight_.len() >= nr as usize;
        let edge_mode = match g.below(3) {
            1 if edge_len && f.nla_ok => 1,
            2 if edge_len => 2,
            _ => 0,
        };
        let update_matrix = f.ar_ok && ar_partition_consistent(&self.st.ekk) && g.coin(70);
        let mut one = Prog::default();
        one.i(8).i(variable_in as i64).i(row_out as i64).i(pick(g, &[-1, 1])).i(edge_mode).i(update_matrix as i64);
        self.try_op(one);
    }

    fn factor_op(&mut self, g: &mut Gen, f: &Facts) {
        let e = &self.st.ekk;
        let nr = f.nr;
        let ntot = f.ntot;
        let sub = g.below(13) as i64;
        let mut one = Prog::default();
        one.i(9).i(sub);
        let back = &e.info_.backtracking_basis_;
        let back_ok = !e.info_.valid_backtracking_basis_
            || (back.basic_index_.len() == nr as usize
                && back.nonbasic_flag_.len() == ntot
                && back.basic_index_.iter().all(|&v| (v as usize) < ntot)
                && e.info_.backtracking_basis_edge_weight_.len() == ntot
                && e.scattered_dual_edge_weight_.len() == ntot);
        let ok = match sub {
            0 => f.nla_ok && f.basis_ok,
            1 => {
                let reason = g.below(12) as i64 - 1;
                one.i(reason);
                let o = self.st.options.borrow();
                let solve_error = e.info_.update_count > 0
                    && o.no_unnecessary_rebuild_refactor
                    && [K_REBUILD_REASON_NO, K_REBUILD_REASON_POSSIBLY_OPTIMAL, K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE, K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED, K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED, K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX]
                        .contains(&(reason as HighsInt))
                    && o.rebuild_refactor_solution_error_tolerance > 0.0;
                !solve_error || (f.inv_ok && f.ar_ok && nr > 0)
            }
            2 => {
                one.i(pick(g, &[0, 1, 2]));
                f.nla_ok && f.basis_ok && f.edge_ok && back_ok
            }
            3 => back_ok,
            4 => f.basis_ok && f.edge_ok,
            5 => f.nla_ok && f.basis_ok,
            6 => {
                let it = &e.simplex_nla_.simplex_iterate_;
                !it.valid_ || (f.nla_ok && self.iterate_dims == Some((f.nc, nr)))
            }
            7 => f.inv_ok && f.ar_ok && nr > 0,
            8 => {
                one.i(g.coin(40) as i64).i(g.coin(50) as i64);
                f.inv_ok
            }
            9 => {
                let fa = &e.simplex_nla_.factor_;
                let rd = fa.rank_deficiency.max(0) as usize;
                f.nla_ok
                    && f.basis_ok
                    && fa.row_with_no_pivot.len() >= rd
                    && fa.var_with_no_pivot.len() >= rd
                    && fa.row_with_no_pivot[..rd].iter().all(|&r| r < nr)
                    && fa.var_with_no_pivot[..rd].iter().all(|&v| (v as usize) < ntot)
            }
            10 => {
                let alt = pick(g, &[-1, 0, 1, 2, 3]);
                one.s(pick(g, &[&b"gate"[..], b"HEkk check"])).i(alt);
                // Without an alternative level the option's level checks.
                let use_level = if alt >= 0 { alt as HighsInt } else { self.st.options.borrow().highs_debug_level };
                self.nla_ptrs && (use_level < 2 || f.inv_ok)
            }
            11 => {
                let h = &e.hot_start_;
                f.nla_ok
                    && h.valid
                    && h.refactor_info.pivot_var.len() == nr as usize
                    && h.refactor_info.pivot_row.len() == nr as usize
                    && h.refactor_info.pivot_var.iter().all(|&v| (v as usize) < ntot)
                    && h.refactor_info.pivot_row.iter().all(|&r| r < nr)
            }
            _ => {
                let mut b: Vec<i64> = e.basis_.basic_index_.iter().map(|&v| v as i64).collect();
                if b.len() > 1 && g.coin(50) {
                    b.swap(0, 1);
                }
                one.vi(&b);
                f.basis_ok && f.edge_ok
            }
        };
        if !ok {
            return;
        }
        let dims = (f.nc, nr);
        if self.try_op(one) && sub == 5 {
            self.iterate_dims = Some(dims);
        }
    }

    fn bad_basis_op(&mut self, g: &mut Gen, f: &Facts) {
        let e = &self.st.ekk;
        let nr = f.nr;
        let ntot = f.ntot as HighsInt;
        let sub = g.below(6) as i64;
        let mut one = Prog::default();
        one.i(10).i(sub);
        let ok = match sub {
            0 => {
                let row_out = g.below(nr.max(1) as u64) as i64;
                // Often the change the basis would make: the variable now
                // basic in that row leaving.
                let variable_out = if f.basis_ok && nr > 0 && g.coin(60) {
                    e.basis_.basic_index_[row_out as usize] as i64
                } else {
                    g.below(ntot.max(1) as u64) as i64
                };
                one.i(row_out)
                    .i(variable_out)
                    .i(g.below(ntot.max(1) as u64) as i64)
                    .i(g.below(4) as i64)
                    .i(g.coin(60) as i64);
                nr > 0 && ntot > 0
            }
            1 => {
                one.i(g.below(4) as i64);
                true
            }
            2 => true,
            3 | 4 => {
                let max = e
                    .bad_basis_change_
                    .iter()
                    .filter(|c| c.taboo)
                    .map(|c| if sub == 3 { c.row_out } else { c.variable_in })
                    .max()
                    .unwrap_or(-1);
                let len = (max + 1 + g.below(3) as HighsInt) as usize;
                let v: Vec<f64> = (0..len).map(|_| e_value(g)).collect();
                one.vd(&v).d(pick(g, &[f64::INFINITY, -1.0, 0.0]));
                e.bad_basis_change_.iter().filter(|c| c.taboo).all(|c| c.row_out >= 0 && c.variable_in >= 0)
            }
            _ => {
                // Often a recorded change, so that it is found (and made
                // taboo).
                let recorded: Vec<(HighsInt, HighsInt)> =
                    e.bad_basis_change_.iter().filter(|c| c.row_out < nr && c.variable_in >= 0).map(|c| (c.variable_in, c.row_out)).collect();
                let (variable_in, row_out) = if !recorded.is_empty() && g.coin(50) {
                    let (v, r) = recorded[g.below(recorded.len() as u64) as usize];
                    (v as i64, r as i64)
                } else {
                    (if g.coin(10) { -1 } else { g.below(ntot.max(1) as u64) as i64 }, g.below(nr.max(1) as u64) as i64)
                };
                one.i(g.below(3) as i64).i(variable_in).i(row_out).i(pick(g, &[0, 0, 0, 1, 3]));
                f.basis_ok && nr > 0
            }
        };
        if ok {
            self.try_op(one);
        }
    }

    fn lp_op(&mut self, g: &mut Gen, _f: &Facts) {
        let sub = g.below(21) as i64;
        if sub == 9 && self.st.ekk.status_.has_basis && g.coin(70) {
            // Invalidate the basis first, as a model change does.
            self.simple(50);
        }
        let f = &self.facts();
        let e = &self.st.ekk;
        let mut one = Prog::default();
        one.i(11).i(sub);
        let ok = match sub {
            0..=3 => g.coin(15),
            4 => {
                let n = g.below(3) as usize;
                let c: Vec<f64> = (0..n).map(|_| e_cost(g)).collect();
                let b: Vec<(f64, f64)> = (0..n).map(|_| bound_pair(g)).collect();
                one.i(n as i64).vd(&c).vd(&b.iter().map(|x| x.0).collect::<Vec<_>>()).vd(&b.iter().map(|x| x.1).collect::<Vec<_>>());
                true
            }
            5 => {
                let n = g.below(3) as usize;
                let b: Vec<(f64, f64)> = (0..n).map(|_| bound_pair(g)).collect();
                one.i(n as i64).vd(&b.iter().map(|x| x.0).collect::<Vec<_>>()).vd(&b.iter().map(|x| x.1).collect::<Vec<_>>());
                true
            }
            6 => {
                let s = &self.st.saved_lp;
                !e.simplex_in_scaled_space_
                    || (s.scale_.has_scaling && s.num_col_ == f.nc && s.num_row_ == f.nr && f.work_ok && f.basis_ok)
            }
            7 => f.basis_ok && f.work_ok,
            8 => f.basis_ok && f.work_ok,
            9 => {
                // As HApp.h calls it: without a basis (so without an invert).
                f.lp_ok
                    && !e.status_.has_basis
                    && !e.status_.has_invert
                    && !e.status_.is_dualized
                    && e.upper_bound_col_.is_empty()
                    && e.upper_bound_row_.is_empty()
                    && !e.simplex_nla_.factor_.refactor_info_.use_
                    && g.coin(40)
            }
            10 => f.basis_ok,
            11 => {
                let v: Vec<f64> = (0..g.below(4)).map(|_| e_value(g)).collect();
                one.i(g.below(v.len() as u64 + 1) as i64).vd(&v);
                true
            }
            12 => {
                one.i(g.below(f.nr.max(1) as u64) as i64);
                f.nr > 0 && (f.ar_ok || (!e.status_.has_ar_matrix && f.ar_buildable))
            }
            13 => {
                one.i(g.below(f.nr as u64 + 2) as i64);
                true
            }
            14 => {
                one.i(g.range_i64(-1, 5));
                true
            }
            15 => {
                one.i(g.range_i64(-1, 12));
                true
            }
            16 => true,
            17 => f.lp_ok && f.scale_ok && !e.status_.has_nla,
            18 => {
                one.s(pick(g, &[&b""[..], b"gate"]));
                true
            }
            19 => true,
            _ => true,
        };
        if !ok {
            return;
        }
        if self.try_op(one) && sub <= 3 {
            self.dirty = true;
        }
    }

    fn misc_op(&mut self, g: &mut Gen, f: &Facts) {
        let e = &self.st.ekk;
        let sub = g.below(7) as i64;
        let mut one = Prog::default();
        one.i(12).i(sub);
        let ok = match sub {
            0 => {
                one.s(b"gate")
                    .d(0.0)
                    .d(pick(g, &[1.0, -2.0, 1e-9, 0.0]))
                    .d(pick(g, &[1.0, -2.0000001, 1.5, 0.0]))
                    .d(pick(g, &[1e-7, 1e-3]));
                true
            }
            1 => {
                one.d(pick(g, &[1.0, 2.0, 0.5, 100.0])).d(pick(g, &[1.0, 1.5, 0.25, 1e-3]));
                true
            }
            2 => {
                one.d(pick(g, &[0.0, 0.5, 1.0])).d(pick(g, &[0.0, 0.1, 1.0]));
                true
            }
            3 => {
                one.i(g.below(f.nr.max(1) as u64) as i64).i(pick(g, &[-1, 1]));
                f.inv_ok && f.nr > 0 && (f.ar_ok || (!e.status_.has_ar_matrix && f.ar_buildable))
            }
            4 => {
                let it = g.below(12) as i64;
                one.i(g.coin(10) as i64)
                    .i(it)
                    .i(it - g.below(3) as i64)
                    .i(g.coin(80) as i64)
                    .i(g.coin(80) as i64)
                    .i(g.coin(30) as i64);
                true
            }
            5 => {
                let ms = g.below(20) as i64;
                let rs = pick(g, &[0, 0, 0, -1, 1]);
                one.i(ms).i(g.below(3) as i64).i(rs);
                let full = (8..=15).contains(&ms) || ms == 17;
                // The closing userInvertReport logs through the analysis:
                // its log options are set by HighsSimplexAnalysis::setup.
                let analysis = e.analysis_.log_options.output_flag.is_some();
                let needs = if rs < 0 {
                    true
                } else if ms == 7 {
                    f.basis_ok && f.work_ok && analysis
                } else if full {
                    f.inv_ok && f.work_ok && analysis
                } else {
                    true
                };
                // Unbounded keeps the work arrays as they are; the others
                // recompute them.
                needs
            }
            _ => {
                one.i(pick(g, &[0, 0, -1, 1]));
                true
            }
        };
        if ok {
            self.try_op(one);
        }
    }

    /// A debug check or report (op 13).
    fn debug_op(&mut self, g: &mut Gen, f: &Facts) {
        let e = &self.st.ekk;
        let level = self.st.options.borrow().highs_debug_level;
        let sub = g.below(27) as i64;
        let mut one = Prog::default();
        one.i(13).i(sub);
        let algorithm = |g: &mut Gen, one: &mut Prog| {
            one.i(g.below(3) as i64).i(g.below(3) as i64);
        };
        let flags_ok = e.basis_.nonbasic_flag_.len() >= f.ntot;
        let ok = match sub {
            0 | 12 | 19 | 22 => true,
            1 => f.basis_ok && f.work_ok,
            2 => {
                let s = if self.time_reporting_saved { pick(g, &[-1, 0, 0]) } else { -1 };
                one.i(s);
                true
            }
            3 => {
                let s = if self.debug_reporting_saved { pick(g, &[-1, 0, 1, 1]) } else { pick(g, &[-1, -1, 0]) };
                one.i(s).i(pick(g, &[2, 2, 3, 1]));
                true
            }
            4 => {
                let init = !self.simplex_inited || g.coin(15);
                one.s(pick(g, &[&b"gate"[..], b"", b"HEkk::solve"]));
                algorithm(g, &mut one);
                one.i(init as i64);
                let phase1_primal = one.ia[3] == 1 && one.ia[4] == 1;
                let base = e.info_.primal_simplex_phase1_cost_perturbation_multiplier != 0.0;
                init || level < 1 || (self.simplex_inited && f.basis_ok && f.work_ok && (!phase1_primal || !base || f.rand_ok))
            }
            5 => {
                one.s(pick(g, &[&b"gate"[..], b"HEkkDual::updateFtran"]))
                    .d(pick(g, &[0.0, 1e-8, 1e-7, 2e-7, 1e-6, 0.5]))
                    .d(pick(g, &[1.0, -2.0, 1e-9, 0.0]))
                    .d(pick(g, &[1.0, -2.0000001, 1.5, 0.0]))
                    .d(pick(g, &[1e-7, 1e-3]))
                    .i(g.coin(50) as i64);
                true
            }
            6 => {
                one.d(pick(g, &[1.0, -1.0, 1.0 + 1e-13, 1.0 + 1e-7, 1.0 + 1e-4, 0.0, 1e-7, 2.0, 1e-3]))
                    .d(pick(g, &[1.0, 0.0, -1.0, 1e-7, 1.0000001, 1e-3 + 1e-12]));
                true
            }
            7 => {
                let st = &e.status_;
                !(st.initialised_for_new_lp && level >= 2) || ((!st.has_basis || f.basis_ok) && (!st.has_invert || f.inv_ok))
            }
            8 | 9 => level < 1 || f.basis_ok,
            10 | 26 => f.lp_ok && flags_ok,
            11 => level < 2 || (f.lp_ok && flags_ok && e.basis_.nonbasic_move_.len() >= f.ntot),
            13 => {
                algorithm(g, &mut one);
                level < 2 || (f.basis_ok && f.work_ok)
            }
            14 => {
                algorithm(g, &mut one);
                f.lp_ok && f.work_ok
            }
            15 => {
                one.i(g.below(f.ntot.max(1) as u64) as i64);
                f.basis_ok && f.work_ok && f.ntot > 0
            }
            16 => {
                if level < 1 || !(f.basis_ok && f.work_ok) {
                    one.i(0).i(1).i(0).vi::<i64>(&[]);
                    level < 1
                } else {
                    let i = &e.info_;
                    let free = |v: usize| i.work_lower_[v] <= -f64::INFINITY && i.work_upper_[v] >= f64::INFINITY;
                    let num_free = (0..f.ntot).filter(|&v| free(v)).count() as i64;
                    let mut set: Vec<i64> = (0..f.ntot).filter(|&v| free(v) && e.basis_.nonbasic_flag_[v] == 1).map(|v| v as i64).collect();
                    let num_free_col = if g.coin(10) { num_free + pick(g, &[-1, 1]) } else { num_free };
                    match g.below(10) {
                        0 if !set.is_empty() => {
                            let k = g.below(set.len() as u64) as usize;
                            set.remove(k);
                        }
                        1 if f.ntot > 0 => {
                            let v = g.below(f.ntot as u64) as i64;
                            if !set.contains(&v) {
                                set.push(v);
                            }
                        }
                        // An entry that is not a nonbasic free column, the
                        // count kept.
                        2 if !set.is_empty() && f.ntot > 0 => {
                            let v = g.below(f.ntot as u64) as i64;
                            if !set.contains(&v) {
                                let k = g.below(set.len() as u64) as usize;
                                set[k] = v;
                            }
                        }
                        _ => {}
                    }
                    for x in (1..set.len()).rev() {
                        let j = g.below(x as u64 + 1) as usize;
                        set.swap(x, j);
                    }
                    let max_entry = if g.coin(50) { f.ntot.max(1) as i64 - 1 } else { 0 };
                    one.i(num_free_col).i(set.len().max(1) as i64).i(max_entry).vi(&set);
                    true
                }
            }
            17 | 18 => {
                let use_level = if sub == 17 {
                    one.s(b"gate");
                    level
                } else {
                    let alt = pick(g, &[-1, -1, 0, 1, 2, 3]);
                    one.i(alt);
                    if alt >= 0 {
                        alt as HighsInt
                    } else {
                        level
                    }
                };
                use_level < 2 || (f.inv_ok && f.edge_ok && f.nr > 0)
            }
            20 => {
                let init = self.compute_dual_len.is_none() || g.coin(30);
                one.i(init as i64);
                init || (self.compute_dual_len.unwrap() >= f.ntot && f.basis_ok && f.work_ok)
            }
            21 => {
                one.s(pick(g, &[&b"(old duals)"[..], b"(new duals)"])).i(g.coin(50) as i64);
                f.basis_ok && f.work_ok
            }
            _ => {
                // The CHUZC failure reports: data of their own.
                let work_count = g.below(5) as i64;
                let n = work_count as usize + g.below(2) as usize;
                let index: Vec<i64> = (0..n).map(|_| g.below(9) as i64).collect();
                let value: Vec<f64> = (0..n).map(|_| e_value(g)).collect();
                let num_var = g.below(6) as i64;
                let dual: Vec<f64> = (0..num_var as usize + g.below(2) as usize).map(|_| e_value(g) * 1e-3).collect();
                one.i(work_count)
                    .vi(&index)
                    .vd(&value)
                    .i(num_var)
                    .vd(&dual)
                    .d(pick(g, &[0.0, 1e-3, 2.5]))
                    .d(pick(g, &[1e-7, 0.0, 10.0]))
                    .i(g.coin(30) as i64);
                true
            }
        };
        if !ok {
            return;
        }
        let ia = one.ia.clone();
        let work_dual_len = e.info_.work_dual_.len();
        if self.try_op(one) {
            match sub {
                2 if ia[2] == -1 => self.time_reporting_saved = true,
                3 if ia[2] == -1 => self.debug_reporting_saved = true,
                4 if ia[5] != 0 && level >= 1 => self.simplex_inited = true,
                20 if ia[2] != 0 => self.compute_dual_len = Some(work_dual_len),
                _ => {}
            }
        }
    }
}

/// Whether every basic variable is flagged basic, once.
fn basis_consistent(e: &HEkk) -> bool {
    let b = &e.basis_;
    let mut seen = vec![false; b.nonbasic_flag_.len()];
    b.basic_index_.iter().all(|&v| {
        let v = v as usize;
        v < seen.len() && b.nonbasic_flag_[v] == 0 && !std::mem::replace(&mut seen[v], true)
    })
}

/// Whether the row-wise matrix is partitioned for the current basis:
/// nonbasic columns before `p_end_`, basic after (updateMatrix searches
/// each part for the leaving and entering column).
fn ar_partition_consistent(e: &HEkk) -> bool {
    let ar = &e.ar_matrix_;
    let flag = &e.basis_.nonbasic_flag_;
    let nr = ar.num_row_.max(0) as usize;
    if ar.start_.len() < nr + 1 || ar.p_end_.len() < nr {
        return false;
    }
    (0..nr).all(|r| {
        let (s, p, t) = (ar.start_[r], ar.p_end_[r], ar.start_[r + 1]);
        if s < 0 || s > p || p > t || t as usize > ar.index_.len() {
            return false;
        }
        let (s, p, t) = (s as usize, p as usize, t as usize);
        let flag_of = |c: HighsInt| flag.get(c as usize).copied();
        ar.index_[s..p].iter().all(|&c| matches!(flag_of(c), Some(f) if f != 0)) && ar.index_[p..t].iter().all(|&c| flag_of(c) == Some(0))
    })
}

/// A consistent HighsBasis (op 3): exactly `nr` basic variables.
fn gen_highs_basis(g: &mut Gen, one: &mut Prog, nc: HighsInt, nr: HighsInt) {
    let n = (nc + nr) as usize;
    let mut vars: Vec<usize> = (0..n).collect();
    for k in (1..n).rev() {
        let j = g.below(k as u64 + 1) as usize;
        vars.swap(k, j);
    }
    let mut basic = vec![false; n];
    for &v in &vars[..nr as usize] {
        basic[v] = true;
    }
    let st: Vec<i64> = (0..n).map(|v| if basic[v] { 1 } else { pick(g, &[0, 2, 3, 4]) }).collect();
    one.i(3).i(1).vi(&st[..nc as usize]).vi(&st[nc as usize..]);
}

fn gen_ekk_program(g: &mut Gen, opt: &HighsOptions, base_lp: Option<&HighsLp>, steps: u64) -> (Prog, Vec<u64>) {
    gen_ekk_program_with(g, opt, base_lp, steps, 0)
}

fn gen_ekk_program_with(g: &mut Gen, opt: &HighsOptions, base_lp: Option<&HighsLp>, steps: u64, debug_share: u64) -> (Prog, Vec<u64>) {
    let mut eg = EGen::new(opt);
    eg.debug_share = debug_share;
    if g.coin(if debug_share > 0 { 80 } else { 40 }) {
        let mut one = Prog::default();
        one.i(1).i(24).i(1 + g.below(3) as i64);
        eg.try_op(one);
    }
    if g.coin(65) {
        // As HEkk::solve starts: load, initialise for the solve, edge
        // weights and analysis.
        for _ in 0..g.below(3) {
            eg.option(g);
        }
        eg.load(g, base_lp);
        let mut one = Prog::default();
        one.i(5);
        if eg.try_op(one) {
            eg.nla_ptrs = true;
        }
        if eg.loaded && !eg.dirty {
            eg.simple(55);
            if eg.facts().lp_ok {
                eg.simple(31);
            }
            let f = eg.facts();
            if g.coin(50) && f.ar_buildable && (!eg.st.ekk.status_.has_ar_matrix || f.ar_ok) {
                eg.simple(20);
            }
        }
        if g.coin(40) {
            let mut one = Prog::default();
            one.i(6).i(21).i(1);
            let f = eg.facts();
            if f.inv_ok {
                eg.try_op(one);
            }
        }
    }
    for _ in 0..steps {
        eg.step(g, base_lp);
    }
    (eg.p, eg.ops)
}

thread_local! {
    static EKK_OPS: RefCell<Vec<u64>> = RefCell::new(vec![0; 15]);
}

fn ekk_case(g: &mut Gen, t: &mut Tally, case: u64, base_lp: Option<&HighsLp>, steps: u64, what: &str) {
    let dev: i32 = pick(g, &[0, 0, 1, 2]);
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, dev as HighsInt);
    let (p, ops) = gen_ekk_program(g, &gen_opt, base_lp, steps);
    if p.ia.is_empty() {
        return;
    }
    EKK_OPS.with(|c| c.borrow_mut().iter_mut().zip(ops.iter()).for_each(|(a, b)| *a += b));
    check_opt(run, what, case, 4, &p, dev, |p, opt| run_ekk(p, opt));
    t.cases += 1;
}

/// A program heavy in debug checks: mostly at a debug level, with a log
/// device level that shows their reports.
fn ekk_debug_case(g: &mut Gen, t: &mut Tally, case: u64, base_lp: Option<&HighsLp>, steps: u64, what: &str) {
    let dev: i32 = pick(g, &[0, 1, 2, 3, 3]);
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, dev as HighsInt);
    let (p, ops) = gen_ekk_program_with(g, &gen_opt, base_lp, steps, 35);
    if p.ia.is_empty() {
        return;
    }
    EKK_OPS.with(|c| c.borrow_mut().iter_mut().zip(ops.iter()).for_each(|(a, b)| *a += b));
    check_opt(run, what, case, 4, &p, dev, |p, opt| run_ekk(p, opt));
    t.cases += 1;
}

fn report_ekk_ops() {
    EKK_OPS.with(|c| eprintln!("    operations by kind: {:?}", c.borrow()));
}

#[test]
fn hekk_operations_match() {
    let mut g = Gen::new(0x6865_6b6b);
    let mut t = Tally::default();
    for case in 0..n(1500) {
        let steps = 1 + g.below(60);
        ekk_case(&mut g, &mut t, case, None, steps, "hekk");
    }
    report(&t, "HEkk");
    report_ekk_ops();
}

/// The debug checks and reports of HEkk (HEkkDebug.cpp, HSimplexDebug.cpp):
/// programs in which about a third of the steps are checks or set entries
/// of the basis and work arrays that the checks tell apart.
#[test]
fn hekk_debug_match() {
    let mut g = Gen::new(0x6465_6267);
    let mut t = Tally::default();
    for case in 0..n(1500) {
        let steps = 1 + g.below(60);
        ekk_debug_case(&mut g, &mut t, case, None, steps, "hekk debug");
    }
    report(&t, "HEkk debug");
    report_ekk_ops();
}

/// The HEkk programs on the models of `check/instances`: loaded as they are
/// (column-wise), each with a few programs.
#[test]
fn hekk_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x6869_6e73);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut case = 0;
    for _round in 0..scale() {
        for f in files.iter() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut model = HighsModel::default();
            let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else { continue };
            let _ = reader.read_model_from_file(&quiet, &path, &mut model);
            let mut lp = model.lp_;
            lp.set_matrix_dimensions();
            lp.a_matrix_.ensure_colwise();
            let (nc, nr) = (lp.num_col_, lp.num_row_);
            if nr == 0 || nc + nr > 3000 || lp.a_matrix_.start_.len() != nc as usize + 1 {
                continue;
            }
            let steps = 5 + g.below(30);
            ekk_case(&mut g, &mut t, case, Some(&lp), steps, "hekk instance");
            case += 1;
        }
    }
    report(&t, "HEkk on instances");
    report_ekk_ops();
}

// ---------------------------------------------------------------------
// HEkk::solve (stage 7d): the dual simplex, traced per iteration through
// the simplex interrupt callback.

/// A random LP for the solver: row bounds around the activity of a point
/// within the column bounds (feasible), or with some rows moved off it.
fn gen_solve_lp(g: &mut Gen, one: &mut Prog) -> (HighsInt, HighsInt) {
    let inf = f64::INFINITY;
    let (nc, nr) = match g.below(10) {
        0..=4 => (2 + g.below(10) as HighsInt, 1 + g.below(8) as HighsInt),
        5..=7 => (8 + g.below(25) as HighsInt, 5 + g.below(20) as HighsInt),
        _ => (25 + g.below(50) as HighsInt, 15 + g.below(40) as HighsInt),
    };
    let density = pick(g, &[0.1, 0.2, 0.3, 0.5]);
    let feasible = g.coin(70);
    let mut cl = Vec::new();
    let mut cu = Vec::new();
    let mut x = Vec::new();
    for _ in 0..nc {
        let (l, u) = match g.below(10) {
            0..=3 => (0.0, pick(g, &[1.0, 4.0, 10.0, inf])),
            4 => (-inf, inf),
            5 => (-inf, pick(g, &[0.0, 3.0])),
            6 => {
                let v = pick(g, &[0.0, 1.0, 2.5]);
                (v, v)
            }
            7 => (pick(g, &[-2.0, -1.0]), pick(g, &[1.0, 2.0])),
            _ => (0.0, inf),
        };
        let v = if l > -inf && u < inf {
            l + (u - l) * pick(g, &[0.0, 0.5, 1.0, 0.25])
        } else if l > -inf {
            l + pick(g, &[0.0, 1.0, 2.0])
        } else if u < inf {
            u - pick(g, &[0.0, 1.0])
        } else {
            pick(g, &[-1.0, 0.0, 2.0])
        };
        cl.push(l);
        cu.push(u);
        x.push(v);
    }
    let mut start = vec![0i64];
    let mut index = Vec::new();
    let mut value = Vec::new();
    let mut activity = vec![0.0; nr as usize];
    for j in 0..nc as usize {
        for i in 0..nr as usize {
            if (g.below(1000) as f64) < density * 1000.0 {
                let a = e_value(g);
                index.push(i as i64);
                value.push(a);
                activity[i] += a * x[j];
            }
        }
        start.push(index.len() as i64);
    }
    let mut rl = Vec::new();
    let mut ru = Vec::new();
    for &r in &activity {
        let slack = pick(g, &[0.0, 0.5, 1.0, 3.0]);
        let (mut l, mut u) = match g.below(10) {
            0 | 1 => (r, r),
            2..=4 => (-inf, r + slack),
            5..=7 => (r - slack, inf),
            8 => (r - slack, r + slack),
            _ => (-inf, inf),
        };
        if !feasible && g.coin(30) {
            l = r + 1.0;
            u = r + pick(g, &[1.0, 2.0, inf]);
        }
        rl.push(l);
        ru.push(u);
    }
    let cost: Vec<f64> = (0..nc as usize)
        .map(|j| {
            let c = e_cost(g);
            // Mostly bounded in the direction of the cost.
            if g.coin(70) && ((c < 0.0 && cu[j] == inf) || (c > 0.0 && cl[j] == -inf)) {
                -c
            } else {
                c
            }
        })
        .collect();
    one.i(0)
        .i(nc as i64)
        .i(nr as i64)
        .vd(&cost)
        .vd(&cl)
        .vd(&cu)
        .vd(&rl)
        .vd(&ru)
        .vi(&start)
        .vi(&index)
        .vd(&value)
        .i(pick(g, &[1, 1, -1]))
        .d(pick(g, &[0.0, 0.0, 1.5]))
        .s(pick(g, &[&b""[..], b"s1"]));
    append_scale(g, one, nc, nr);
    (nc, nr)
}

/// A program of solves: options, an LP, perhaps a basis, a solve; then
/// rounds of other operations (and options) each followed by a solve.
fn gen_solve_program(g: &mut Gen, opt: &HighsOptions, base_lp: Option<&HighsLp>, rounds: u64, steps: u64) -> EGen {
    let mut eg = EGen::new(opt);
    // Some solves stay in one solver: no primal simplex cleanup of the
    // dual, and unbounded-or-infeasible is an answer (else the primal
    // simplex distinguishes).
    if g.coin(30) {
        let mut one = Prog::default();
        one.i(1).i(25).i(0);
        eg.try_op(one);
    }
    if g.coin(40) {
        let mut one = Prog::default();
        one.i(1).i(21).i(1);
        eg.try_op(one);
    }
    // The primal simplex as the strategy, with each edge weight strategy.
    if g.coin(35) {
        let mut one = Prog::default();
        one.i(1).i(0).i(4);
        eg.try_op(one);
    }
    if g.coin(50) {
        let mut one = Prog::default();
        one.i(1).i(32).i(g.range_i64(-1, 2));
        eg.try_op(one);
    }
    for _ in 0..g.below(6) {
        eg.solve_option(g);
    }
    let mut one = Prog::default();
    match base_lp {
        Some(lp) => lp_op(g, &mut one, lp),
        None => {
            if g.coin(75) {
                gen_solve_lp(g, &mut one);
            } else {
                gen_lp(g, &mut one);
            }
        }
    }
    if eg.try_op(one) {
        eg.loaded = true;
        eg.dirty = false;
        eg.nla_ptrs = false;
    }
    let f = eg.facts();
    if f.lp_ok && g.coin(25) {
        let mut one = Prog::default();
        if g.coin(50) {
            one.i(2);
        } else {
            gen_highs_basis(g, &mut one, f.nc, f.nr);
        }
        eg.try_op(one);
    }
    if g.coin(25) {
        let f = eg.facts();
        if eg.init_ok(&f) {
            eg.init(g);
        }
    }
    eg.solve_op(g);
    for _ in 0..rounds {
        for _ in 0..g.below(steps + 1) {
            if eg.kept {
                return eg;
            }
            if g.coin(30) {
                eg.solve_option(g);
            } else {
                eg.step(g, base_lp);
            }
        }
        if eg.kept {
            return eg;
        }
        eg.solve_op(g);
    }
    eg
}

thread_local! {
    static SOLVES: RefCell<(u64, u64, u64)> = const { RefCell::new((0, 0, 0)) };
    /// Accepted solves: with the primal strategy; with primal iterations
    /// called by the dual.
    static PRIMAL_SOLVES: RefCell<(u64, u64)> = const { RefCell::new((0, 0)) };
    /// Rejected solves by the first note of the solve.
    static SOLVE_REJECTIONS: RefCell<std::collections::BTreeMap<&'static str, u64>> = const { RefCell::new(std::collections::BTreeMap::new()) };
}

fn solve_case(g: &mut Gen, t: &mut Tally, case: u64, base_lp: Option<&HighsLp>, rounds: u64, steps: u64, what: &str) {
    let dev: i32 = pick(g, &[0, 0, 1, 2, 3]);
    let log = Rc::new(RefCell::new(Vec::new()));
    let gen_opt = rust_options(&log, dev as HighsInt);
    let eg = gen_solve_program(g, &gen_opt, base_lp, rounds, steps);
    SOLVES.with(|c| {
        let mut c = c.borrow_mut();
        c.0 += eg.solves;
        c.1 += eg.solves_rejected;
        c.2 += eg.panics;
    });
    EKK_OPS.with(|c| c.borrow_mut().iter_mut().zip(eg.ops.iter()).for_each(|(a, b)| *a += b));
    let solves = (eg.solves, eg.solves_rejected, eg.panics);
    let kept = eg.kept;
    let p = eg.p;
    if p.ia.is_empty() {
        return;
    }
    if eg.keep_panic {
        if !kept {
            return;
        }
        // The reference on the program whose last solve panics in the port.
        let (dump, log, out) = {
            let _l = SHIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            run(4, &p, dev)
        };
        let tail = |v: &[u8]| String::from_utf8_lossy(&v[v.len().saturating_sub(3000)..]).to_string();
        eprintln!("=== case {case} dev {dev}: reference log tail\n{}\n--- stdout tail\n{}\n--- dump tail\n{}", tail(&log), tail(&out), tail(&dump));
        let _ = run_ekk(&p, &gen_opt);
        return;
    }
    if std::env::var("HIGHS_ORACLE_PROGRESS").is_ok() {
        eprintln!("case {case}: {} ops, solves {} tried {} rejected, {} panics", p.ia.len(), solves.0, solves.1, solves.2);
    }
    if let Ok(only) = std::env::var("HIGHS_ORACLE_ONLY_CASE") {
        if only.parse::<u64>().ok() != Some(case) {
            return;
        }
    }
    check_opt(run, what, case, 4, &p, dev, |p, opt| run_ekk(p, opt));
    t.cases += 1;
}

fn report_solves() {
    SOLVES.with(|c| {
        let c = c.borrow();
        eprintln!("    solves: {} tried, {} rejected; {} operations rejected on a panic", c.0, c.1, c.2);
    });
    PRIMAL_SOLVES.with(|c| {
        let c = c.borrow();
        eprintln!("    accepted with the primal strategy {}; others where the dual called the primal and it iterated {}", c.0, c.1);
    });
    SOLVE_REJECTIONS.with(|c| {
        for (class, n) in c.borrow().iter() {
            eprintln!("      rejected {n}: {class}");
        }
    });
}

/// HEkk::solve on random LPs: the dual simplex (plain, tasks and PAMI),
/// its edge weights, perturbations, bounds and limits.
#[test]
fn hekk_solve_match() {
    let mut g = Gen::new(0x736f_6c76);
    let mut t = Tally::default();
    for case in 0..n(600) {
        let rounds = g.below(4);
        solve_case(&mut g, &mut t, case, None, rounds, 6, "hekk solve");
    }
    report(&t, "HEkk solve");
    report_ekk_ops();
    report_solves();
}

/// HEkk::solve on the models of `check/instances`, loaded as they are.
#[test]
fn hekk_solve_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x736f_696e);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut case = 0;
    for _round in 0..scale() {
        for f in files.iter() {
            let path = f.to_str().unwrap().as_bytes().to_vec();
            let mut model = HighsModel::default();
            let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else { continue };
            let _ = reader.read_model_from_file(&quiet, &path, &mut model);
            let mut lp = model.lp_;
            lp.set_matrix_dimensions();
            lp.a_matrix_.ensure_colwise();
            let (nc, nr) = (lp.num_col_, lp.num_row_);
            if nr == 0 || nc + nr > 3000 || lp.a_matrix_.start_.len() != nc as usize + 1 {
                continue;
            }
            let rounds = g.below(2);
            solve_case(&mut g, &mut t, case, Some(&lp), rounds, 4, "hekk solve instance");
            case += 1;
        }
    }
    report(&t, "HEkk solve on instances");
    report_solves();
}

impl Edge {
    fn option(&mut self, key: i64, v: i64) {
        self.op(|one| {
            one.i(1).i(key).i(v);
        });
    }
    fn option_d(&mut self, key: i64, v: f64) {
        self.op(|one| {
            one.i(1).i(key).d(v);
        });
    }
    /// HEkk::solve with the trace callback, as the generator's solve.
    fn solve(&mut self, force_phase2: bool, interrupt_at: i64) {
        self.op(|one| {
            one.i(14).i(force_phase2 as i64).i(1).i(1).i(interrupt_at);
        });
        self.eg.nla_ptrs = true;
    }
    /// As `solve`, but the solve may be outside the domain: false if it
    /// is (and then it is dropped).
    fn try_solve(&mut self, force_phase2: bool, interrupt_at: i64) -> bool {
        let mut one = Prog::default();
        one.i(14).i(force_phase2 as i64).i(1).i(1).i(interrupt_at);
        let ok = self.eg.try_op(one);
        self.eg.nla_ptrs = true;
        ok
    }
    /// The HighsBasis of the shadow's simplex basis.
    fn highs_basis(&self) -> (Vec<i64>, Vec<i64>) {
        let e = &self.eg.st.ekk;
        let lp = &e.lp_;
        let nc = lp.num_col_ as usize;
        let status = |v: usize| -> i64 {
            let b = &e.basis_;
            if b.nonbasic_flag_[v] == 0 {
                return 1;
            }
            let (l, u) = if v < nc { (lp.col_lower_[v], lp.col_upper_[v]) } else { (lp.row_lower_[v - nc], lp.row_upper_[v - nc]) };
            // (A row's move is that of its logical, minus the activity.)
            let up_is_lower = v < nc;
            match b.nonbasic_move_[v] {
                1 => if up_is_lower { 0 } else { 2 },
                -1 => if up_is_lower { 2 } else { 0 },
                _ if l == u || l > -f64::INFINITY => 0,
                _ if u < f64::INFINITY => 2,
                _ => 3,
            }
        };
        let cols = (0..nc).map(status).collect();
        let rows = (nc..nc + lp.num_row_ as usize).map(status).collect();
        (cols, rows)
    }
}

/// An LP whose logical basis is dual feasible (costs >= 0, columns at
/// their lower bound 0) with one row infeasible by `gap`.
fn near_optimal_lp(gap: f64) -> HighsLp {
    let mut lp = dense_lp(&[vec![1.0, 2.0, 0.5], vec![1.0, -1.0, 1.0], vec![0.0, 3.0, 1.0]]);
    lp.row_lower_ = vec![gap, -f64::INFINITY, -f64::INFINITY];
    lp.row_upper_ = vec![f64::INFINITY, 5.0, 4.0];
    lp
}

/// The solver's paths that random LPs reach too rarely.
#[test]
fn hekk_solve_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut case = 0;
    // Near-optimal starts: no cost perturbation, and the phase from the
    // dual infeasibility count that HEkkDual::solve does not set (H47): a
    // logical basis, with each strategy and edge weight strategy.
    for strategy in [1, 2, 3] {
        for edge in [-1, 0, 1, 2] {
            for dev in [0, 2] {
                let mut e = Edge::new(&opt);
                e.option(25, 0);
                e.option(0, strategy);
                e.option(1, edge);
                e.load(&near_optimal_lp(1e-4));
                e.solve(false, 0);
                e.check(&mut t, case, dev);
                case += 1;
            }
        }
    }
    // Near-optimal with an optimal basis of a neighbouring LP: not logical,
    // so steepest edge gives way to Devex; and a forced phase 2.
    for (edge, force) in [(2, false), (-1, false), (2, true), (1, true)] {
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(1, edge);
        let mut lp = near_optimal_lp(1.0);
        lp.col_cost_ = vec![-1.0, 1.0, 0.5];
        e.load(&lp);
        e.solve(false, 0);
        let (cols, rows) = e.highs_basis();
        // x0 = 5 is basic: an upper bound just below it. (A new model
        // clears the HEkk first, as the Highs class does.)
        lp.col_upper_[0] = 5.0 - 1e-4;
        e.op(|one| {
            one.i(6).i(35);
        });
        e.load(&lp);
        e.op(|one| {
            one.i(3).i(1).vi(&cols).vi(&rows);
        });
        e.solve(force, 0);
        e.check(&mut t, case, 2);
        case += 1;
    }
    // Warm restarts: an iteration limit, then the rest; an interrupt; a
    // time limit that ends the solve at once.
    for strategy in [1, 2, 3] {
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option(0, strategy);
        let mut lp = dense_lp(&[
            vec![2.0, 0.5, 0.0, -2.0, 1.0],
            vec![2.0, -5.0, 1.0, 0.0, -2.0],
            vec![0.5, 2.0, 1.0, 0.0, 1.0],
            vec![3.0, 0.0, 0.0, -5.0, 0.0],
        ]);
        lp.col_cost_ = vec![-1.0, -2.0, 1.0, -3.0, 0.5];
        lp.row_lower_ = vec![1.0, -2.0, 0.5, -f64::INFINITY];
        e.load(&lp);
        e.option(8, 2);
        e.solve(false, 0);
        e.option(8, 1000);
        e.solve(false, 0);
        e.check(&mut t, case, 2);
        case += 1;
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option(0, strategy);
        e.load(&lp);
        e.option(8, 1000);
        e.solve(false, 1);
        e.solve(false, 0);
        e.check(&mut t, case, 1);
        case += 1;
        let mut e = Edge::new(&opt);
        e.option(0, strategy);
        e.load(&lp);
        e.option_d(7, -1.0);
        e.solve(false, 0);
        e.check(&mut t, case, 1);
        case += 1;
    }
    // The objective bound, with the analysis of the solver's summary data
    // and the debug checks.
    for (bound, analysis, debug) in [(-5.0, 2, 0), (0.0, 6, 1), (1e3, 18, 2), (-1e3, 0, 3)] {
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option_d(27, bound);
        e.option(31, analysis);
        e.option(24, debug);
        let mut lp = near_optimal_lp(2.0);
        lp.col_cost_ = vec![1.0, 0.5, 2.0];
        e.load(&lp);
        e.option(8, 1000);
        e.solve(false, 0);
        e.check(&mut t, case, 2);
        case += 1;
    }
    // A small pivot by a large growth tolerance: CHUZC refines row_ep
    // (improveChooseColumnRow), and the tasks strategy copies the refined
    // row_ep for FTRAN-DSE (the spawned task runs at its sync). Sparse
    // enough (more than 100 rows) for the serial CHUZC.
    for (strategy, growth) in [(1, 1e3), (2, 1e3), (2, 0.3), (2, 0.6), (1, 0.6)] {
        let n = 150usize;
        let mut lp = HighsLp::default();
        lp.num_col_ = n as HighsInt;
        lp.num_row_ = n as HighsInt;
        lp.col_cost_ = (0..n).map(|j| 1.0 + (j % 5) as f64 * 0.3).collect();
        lp.col_lower_ = vec![0.0; n];
        lp.col_upper_ = vec![10.0; n];
        lp.row_lower_ = (0..n).map(|i| if i % 3 == 0 { 1.0 + i as f64 * 1e-2 } else { -f64::INFINITY }).collect();
        lp.row_upper_ = (0..n).map(|i| if i % 3 == 0 { f64::INFINITY } else { 20.0 }).collect();
        lp.a_matrix_.start_ = vec![0];
        for j in 0..n {
            let mut entries = vec![(j, 1.0 + (j % 4) as f64 * 0.25), ((j + 7) % n, -0.5 + (j % 3) as f64 * 0.4)];
            entries.sort_by_key(|e| e.0);
            for (i, v) in entries {
                lp.a_matrix_.index_.push(i as HighsInt);
                lp.a_matrix_.value_.push(v);
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.model_name_ = b"growth".to_vec();
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option(0, strategy);
        e.option_d(28, growth);
        e.option(8, 300);
        e.option(9, 50);
        e.load(&lp);
        e.solve(false, 0);
        e.check(&mut t, case, 0);
        case += 1;
    }
    // The same on instance models, whose bases leave BTRAN residuals for
    // the refinement to correct.
    for name in ["bandm.mps", "e226.mps", "25fv47.mps", "perold.mps"] {
        let Some(lp) = instance_lp(name) else { continue };
        for growth in [0.5, 0.05] {
            let mut e = Edge::new(&opt);
            e.option(25, 0);
            e.option(21, 1);
            e.option(0, 2);
            e.option_d(28, growth);
            e.option(8, 400);
            e.option(9, 100);
            e.load(&lp);
            e.solve(false, 0);
            e.check(&mut t, case, 0);
            case += 1;
        }
    }
    // Many slices and many bound flips: the slices' candidates are joined
    // in slice order, and the flips are applied in candidate order (the
    // dual objective sums them in that order). Tasks and PAMI at a
    // concurrency of 8.
    for strategy in [2, 3] {
        let (nc, nr) = (48usize, 24usize);
        let mut lp = HighsLp::default();
        lp.num_col_ = nc as HighsInt;
        lp.num_row_ = nr as HighsInt;
        lp.col_cost_ = (0..nc).map(|j| [-1.3, 0.7, -0.45, 2.1, -0.9][j % 5] + j as f64 * 0.013).collect();
        lp.col_lower_ = (0..nc).map(|j| -((j % 3) as f64) * 0.7).collect();
        lp.col_upper_ = (0..nc).map(|j| 1.1 + (j % 4) as f64 * 0.9).collect();
        lp.row_lower_ = (0..nr).map(|i| if i % 2 == 0 { 0.3 + i as f64 * 0.11 } else { -f64::INFINITY }).collect();
        lp.row_upper_ = (0..nr).map(|i| 4.0 + i as f64 * 0.07).collect();
        lp.a_matrix_.start_ = vec![0];
        for j in 0..nc {
            for i in 0..nr {
                if (i * 7 + j * 3) % 5 < 3 {
                    lp.a_matrix_.index_.push(i as HighsInt);
                    lp.a_matrix_.value_.push(((i * 13 + j * 5) % 11) as f64 * 0.17 - 0.6);
                }
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.model_name_ = b"flips".to_vec();
        // And with narrow boxes, so that each ratio test flips many.
        let mut narrow = lp.clone();
        narrow.col_lower_ = vec![0.0; nc];
        narrow.col_upper_ = (0..nc).map(|j| 0.2 + (j % 3) as f64 * 0.05).collect();
        narrow.row_lower_ = (0..nr).map(|i| if i % 2 == 0 { 2.0 + i as f64 * 0.13 } else { -f64::INFINITY }).collect();
        narrow.row_upper_ = (0..nr).map(|i| if i % 2 == 0 { f64::INFINITY } else { 1.5 + i as f64 * 0.07 }).collect();
        // And with unit entries and equal costs: ties in the pivot choice,
        // which the original breaks by the slices' order.
        let mut ties = narrow.clone();
        ties.col_cost_ = vec![1.0; nc];
        ties.col_upper_ = vec![1.0; nc];
        ties.a_matrix_.value_ = vec![1.0; ties.a_matrix_.value_.len()];
        // And badly scaled, so that PAMI's major update meets numerical
        // trouble and rolls back minor iterations that flipped bounds.
        let mut scaled = narrow.clone();
        for (k, v) in scaled.a_matrix_.value_.iter_mut().enumerate() {
            *v *= [1.0, 1e-5, 3e3, 1e-3, 7.0][k % 5];
        }
        for (lp, edge) in [(&lp, -1), (&lp, 0), (&lp, 1), (&narrow, -1), (&narrow, 0), (&ties, 0), (&ties, 1), (&ties, -1), (&scaled, 2), (&scaled, 1), (&scaled, 0)] {
            let mut e = Edge::new(&opt);
            e.option(25, 0);
            e.option(21, 1);
            e.option(0, strategy);
            e.option(1, edge);
            e.option(19, 8);
            e.option(20, 8);
            e.option(8, 400);
            e.option(9, 5);
            e.load(lp);
            e.solve(false, 0);
            e.check(&mut t, case, 0);
            case += 1;
        }
    }
    // PAMI with steepest edge weights that are far too small: most chosen
    // rows fail the weight check, so majorChooseRow chooses again.
    for tiny in [1e-3, 0.1] {
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option(0, 3);
        e.option(1, 2);
        e.option(8, 400);
        let mut lp = near_optimal_lp(3.0);
        lp.row_lower_ = vec![3.0, -2.0, 1.0];
        lp.row_upper_ = vec![f64::INFINITY, 5.0, 4.0];
        e.load(&lp);
        e.op(|one| {
            one.i(5);
        });
        e.eg.nla_ptrs = true;
        e.op(|one| {
            one.i(6).i(55);
        });
        for k in 0..3 {
            e.op(|one| {
                one.i(6).i(56).i(28).i(12).i(k).d(tiny);
            });
        }
        e.field(9, 1);
        e.solve(false, 0);
        e.check(&mut t, case, 2);
        case += 1;
    }
    // PAMI on a sparse infeasibility list (at most a fifth of the rows
    // infeasible): the major update's FTRANs are corrected sparsely, by
    // the earlier minor iterations' columns where they meet a pivotal row.
    for (n, per_col) in [(200usize, 6usize), (120, 9)] {
        let mut lp = HighsLp::default();
        lp.num_col_ = n as HighsInt;
        lp.num_row_ = n as HighsInt;
        lp.col_cost_ = (0..n).map(|j| 0.5 + (j % 9) as f64 * 0.21).collect();
        lp.col_lower_ = vec![0.0; n];
        lp.col_upper_ = (0..n).map(|j| 2.0 + (j % 4) as f64).collect();
        lp.row_lower_ = (0..n).map(|i| if i % 7 == 0 { 1.0 + (i % 5) as f64 * 0.3 } else { -f64::INFINITY }).collect();
        lp.row_upper_ = (0..n).map(|i| if i % 7 == 0 { f64::INFINITY } else { 6.0 + (i % 3) as f64 }).collect();
        lp.a_matrix_.start_ = vec![0];
        for j in 0..n {
            let mut rows: Vec<usize> = (0..per_col).map(|k| (j * 13 + k * 29 + k * k * 7) % n).collect();
            rows.sort();
            rows.dedup();
            for (k, &i) in rows.iter().enumerate() {
                lp.a_matrix_.index_.push(i as HighsInt);
                lp.a_matrix_.value_.push(0.4 + ((i + j + k) % 7) as f64 * 0.23);
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.model_name_ = b"pami".to_vec();
        for edge in [2, 1, 0] {
            let mut e = Edge::new(&opt);
            e.option(25, 0);
            e.option(21, 1);
            e.option(0, 3);
            e.option(1, edge);
            e.option(19, 8);
            e.option(20, 8);
            e.option(8, 600);
            e.option(9, 50);
            e.load(&lp);
            e.solve(false, 0);
            e.check(&mut t, case, 0);
            case += 1;
        }
    }
    // Hyper-sparse CHUZR: more than 500 primal infeasibilities, at most a
    // fifth of the rows, in a sparse LP: createInfeasList keeps the best by
    // a cutoff (std::nth_element), and with tied merits drops the rest.
    for strategy in [1, 2, 3] {
        for tied in [false, true] {
            let n = 4000usize;
            let mut lp = HighsLp::default();
            lp.num_col_ = n as HighsInt;
            lp.num_row_ = n as HighsInt;
            lp.col_cost_ = (0..n).map(|j| 1.0 + (j % 7) as f64 * 0.1).collect();
            lp.col_lower_ = vec![0.0; n];
            lp.col_upper_ = vec![10.0; n];
            lp.row_lower_ = vec![-f64::INFINITY; n];
            lp.row_upper_ = vec![50.0; n];
            for k in 0..760 {
                lp.row_lower_[5 * k] = if tied { 1.0 } else { 1.0 + k as f64 * 1e-3 };
                lp.row_upper_[5 * k] = f64::INFINITY;
            }
            lp.a_matrix_.start_ = vec![0];
            for j in 0..n {
                lp.a_matrix_.index_.push(j as HighsInt);
                lp.a_matrix_.value_.push(1.0);
                lp.a_matrix_.index_.push(((j + 1) % n) as HighsInt);
                lp.a_matrix_.value_.push(0.5);
                if (j + 1) % n < j {
                    // Rows in increasing order within the column.
                    let m = &mut lp.a_matrix_;
                    let len = m.index_.len();
                    m.index_.swap(len - 2, len - 1);
                    m.value_.swap(len - 2, len - 1);
                }
                lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
            }
            lp.model_name_ = b"hyper".to_vec();
            let mut e = Edge::new(&opt);
            e.option(25, 0);
            e.option(21, 1);
            e.option(0, strategy);
            e.option(8, 1500);
            e.option(9, 500);
            e.load(&lp);
            e.solve(false, 0);
            e.check(&mut t, case, 0);
            case += 1;
        }
    }
    report(&t, "HEkk solve edges");
}

/// An LP from a dense matrix (rows of columns) and its bounds and costs.
fn lp_of(a: &[Vec<f64>], cost: &[f64], cl: &[f64], cu: &[f64], rl: &[f64], ru: &[f64]) -> HighsLp {
    let mut lp = dense_lp(a);
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = cl.to_vec();
    lp.col_upper_ = cu.to_vec();
    lp.row_lower_ = rl.to_vec();
    lp.row_upper_ = ru.to_vec();
    lp
}

/// An LP from column-wise data (as the generator writes it).
#[allow(clippy::too_many_arguments)]
fn lp_colwise(cost: &[f64], cl: &[f64], cu: &[f64], rl: &[f64], ru: &[f64], start: &[HighsInt], index: &[HighsInt], value: &[f64], maximize: bool, name: &[u8]) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = cost.len() as HighsInt;
    lp.num_row_ = rl.len() as HighsInt;
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = cl.to_vec();
    lp.col_upper_ = cu.to_vec();
    lp.row_lower_ = rl.to_vec();
    lp.row_upper_ = ru.to_vec();
    lp.a_matrix_.start_ = start.to_vec();
    lp.a_matrix_.index_ = index.to_vec();
    lp.a_matrix_.value_ = value.to_vec();
    lp.sense_ = if maximize { ObjSense::Maximize } else { ObjSense::Minimize };
    lp.model_name_ = name.to_vec();
    lp
}

/// A sparse LP: `n` columns and rows, column j with entries in rows j and
/// (j + k) mod n for each k in `offsets`.
fn banded_lp(n: usize, offsets: &[usize], name: &[u8]) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = n as HighsInt;
    lp.num_row_ = n as HighsInt;
    lp.col_cost_ = (0..n).map(|j| -1.0 - (j % 7) as f64 * 0.1).collect();
    lp.col_lower_ = vec![0.0; n];
    lp.col_upper_ = (0..n).map(|j| if j % 5 == 0 { f64::INFINITY } else { 3.0 + (j % 3) as f64 }).collect();
    lp.row_lower_ = (0..n).map(|i| if i % 4 == 0 { 0.5 + (i % 3) as f64 * 0.2 } else { -f64::INFINITY }).collect();
    lp.row_upper_ = (0..n).map(|i| 4.0 + (i % 5) as f64).collect();
    lp.a_matrix_.start_ = vec![0];
    for j in 0..n {
        let mut rows: Vec<(usize, f64)> = vec![(j, 1.0)];
        for (k, &o) in offsets.iter().enumerate() {
            rows.push(((j + o) % n, 0.3 + ((j + k) % 4) as f64 * 0.2));
        }
        rows.sort_by_key(|e| e.0);
        rows.dedup_by_key(|e| e.0);
        for (i, v) in rows {
            lp.a_matrix_.index_.push(i as HighsInt);
            lp.a_matrix_.value_.push(v);
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.model_name_ = name.to_vec();
    lp
}

/// The primal simplex (stage 7e): phases, outcomes, edge weights, bound
/// shifts and perturbation, free columns, bound swaps, restarts, and the
/// calls between the two solvers.
#[test]
fn hekk_solve_primal_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut case = 0;
    let mut skipped: Vec<Vec<&'static str>> = Vec::new();
    let inf = f64::INFINITY;
    // Phase 1 from an infeasible logical basis (rows bounded away from 0).
    let phase1 = lp_of(
        &[vec![1.0, 2.0, 1.0], vec![2.0, 1.0, 3.0], vec![1.0, 1.0, 1.0]],
        &[1.0, 2.0, 3.0],
        &[0.0; 3],
        &[10.0; 3],
        &[2.0, 3.0, 1.0],
        &[inf, inf, 10.0],
    );
    // Primal unbounded: x0 = x1 grows without bound.
    let unbounded = lp_of(&[vec![1.0, -1.0], vec![-1.0, 1.0]], &[-1.0, -1.0], &[0.0; 2], &[inf; 2], &[-inf; 2], &[1.0, 2.0]);
    // Infeasible: x0 + x1 >= 5 and x0 + x1 <= 3.
    let infeasible = lp_of(&[vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, -1.0]], &[1.0, 1.0], &[0.0; 2], &[10.0; 2], &[5.0, -inf, -1.0], &[inf, 3.0, 1.0]);
    // Degenerate: many rows through the optimal vertex, ties in the costs.
    let degenerate = {
        let n = 8;
        let mut a = Vec::new();
        let mut rl = Vec::new();
        let mut ru = Vec::new();
        for i in 0..n {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            row[(i + 1) % n] = -1.0;
            a.push(row);
            rl.push(-inf);
            ru.push(0.0);
        }
        a.push(vec![1.0; n]);
        rl.push(-inf);
        ru.push(4.0);
        a.push((0..n).map(|j| if j % 2 == 0 { 1.0 } else { 0.0 }).collect());
        rl.push(-inf);
        ru.push(2.0);
        lp_of(&a, &vec![-1.0; n], &vec![0.0; n], &vec![inf; n], &rl, &ru)
    };
    // Free columns: nonbasic free columns enter first.
    let free = lp_of(
        &[vec![1.0, 1.0, 1.0, 0.0], vec![1.0, -1.0, 0.0, 1.0], vec![0.0, 1.0, 2.0, 1.0]],
        &[1.0, -2.0, 0.5, -1.0],
        &[-inf, -inf, 0.0, -inf],
        &[inf, inf, 5.0, inf],
        &[-3.0, -2.0, -4.0],
        &[3.0, 2.0, 4.0],
    );
    // Narrow boxes: steps longer than the boxes swap bounds.
    let boxed = lp_of(
        &[vec![1.0, 1.0, 1.0, 1.0], vec![1.0, -1.0, 2.0, 0.5], vec![0.5, 1.0, -1.0, 1.0]],
        &[-1.0, -2.0, -1.5, -0.5],
        &[0.0; 4],
        &[0.5, 0.25, 0.75, 0.3],
        &[-inf; 3],
        &[10.0, 10.0, 10.0],
    );
    let sparse = banded_lp(300, &[3, 17, 41], b"banded");
    // Found by search: after the cost perturbation is removed, the dual
    // simplex leaves dual infeasibilities for the primal simplex.
    let dual_cleanup_a = lp_colwise(
        &[2.5, 2.5, 1.0, 1e-5],
        &[0.0, 0.0, 0.0, -1.0],
        &[1.0, inf, inf, 1.0],
        &[1.7177835051546393, 1.0, -inf, -inf, -inf],
        &[2.7177835051546393, 3.0, 5.712628865979381, 3.0, 4.0],
        &[0, 3, 5, 6, 9],
        &[0, 2, 4, 0, 4, 1, 0, 2, 4],
        &[1.0, -6.802835051546392, 5.0, 0.5, 0.5, 1.0, 2.2177835051546393, 5.712628865979381, 1.0],
        false,
        b"",
    );
    let dual_cleanup_b = lp_colwise(
        &[300.0, 1000000.0, 300.0, 1e-5, 1.0],
        &[0.0, 2.5, 0.0, -inf, 0.0],
        &[1.0, 2.5, 1.0, 3.0, 0.0],
        &[1.5, -0.21262886597938113, -inf],
        &[1.5, inf, 0.5],
        &[0, 0, 1, 1, 3, 3],
        &[2, 0, 1],
        &[-1.0, 0.5, 0.9291237113402062],
        false,
        b"s1",
    );
    // Found by search: a chosen entering variable whose computed dual is
    // too small or of the wrong sign (useVariableIn rejects it).
    let use_var = lp_colwise(
        &[0.0, -0.01, 2.5, -1e-5, 0.0, 1000000.0, 0.0, 2.5],
        &[0.0, 0.0, 0.0, -inf, 0.0, 0.0, -inf, 0.0],
        &[inf, 1.0, 1.0, inf, 10.0, inf, 0.0, 4.0],
        &[21.4998, -inf, -inf, -inf, -inf, -2.625, -inf],
        &[inf, 74993.9998, 300002.51836340205, inf, -21.105025773195877, -2.625, inf],
        &[0, 2, 5, 8, 12, 16, 21, 25, 30],
        &[4, 6, 1, 2, 5, 2, 5, 6, 0, 3, 5, 6, 0, 3, 4, 6, 0, 1, 2, 3, 6, 1, 3, 5, 6, 0, 2, 4, 5, 6],
        &[
            -7.0, 4.0, 300000.0, 9.073453608247423, 1.5, 300000.0, 3.0, 1.0, 6.0, 1.0, -1.0, 0.5, 9.0, -3.0, -8.44201030927835, 0.25, -0.0002, -0.0002, 0.25,
            8.0, 2.0, 7.0, 0.25, 6.0, 1.0, 7.0, 6.0, -7.0, -5.019329896907217, -3.0,
        ],
        true,
        b"",
    );
    // A huge infeasibility in a forced phase 2: the shifted bound does not
    // make the value feasible (shiftBound reports it).
    let huge = lp_colwise(&[1.0, 1.0], &[100.0, 0.0], &[100.0, 10.0], &[1e18], &[inf], &[0, 1, 2], &[0, 0], &[1.0, 1.0], false, b"huge");
    let primal = |e: &mut Edge, edge: i64| {
        e.option(0, 4);
        e.option(32, edge);
        e.option(8, 1000);
    };
    // Each LP with each primal edge weight strategy, with and without bound
    // perturbation, and with a forced phase 2.
    for lp in [&phase1, &unbounded, &infeasible, &degenerate, &free, &boxed] {
        for edge in [-1, 0, 1, 2] {
            for (mult, force) in [(1.0, false), (0.0, false), (1.0, true)] {
                let mut e = Edge::new(&opt);
                primal(&mut e, edge);
                e.option_d(11, mult);
                e.load(lp);
                if !e.try_solve(force, 0) {
                    skipped.push(e.eg.last_notes.clone());
                    continue;
                }
                e.check(&mut t, case, 2);
                case += 1;
            }
        }
    }
    // The LPs found by search, and the huge infeasibility.
    for (lp, force) in [(&use_var, false), (&huge, true), (&huge, false)] {
        for edge in [-1, 0, 2] {
            let mut e = Edge::new(&opt);
            primal(&mut e, edge);
            e.load(lp);
            if !e.try_solve(force, 0) {
                skipped.push(e.eg.last_notes.clone());
                continue;
            }
            e.check(&mut t, case, 2);
            case += 1;
        }
    }
    // The large sparse LP: (hyper-sparse CHUZC is switched off in the
    // original) with each edge weight strategy.
    for edge in [-1, 0, 2] {
        let mut e = Edge::new(&opt);
        primal(&mut e, edge);
        e.option(9, 50);
        e.load(&sparse);
        e.solve(false, 0);
        e.check(&mut t, case, 0);
        case += 1;
    }
    // Warm restarts: an iteration limit, then the rest; an interrupt from
    // the callback, then the rest.
    for lp in [&phase1, &degenerate, &boxed] {
        for edge in [-1, 2] {
            let mut e = Edge::new(&opt);
            primal(&mut e, edge);
            e.load(lp);
            e.option(8, 2);
            e.solve(false, 0);
            e.option(8, 1000);
            e.solve(false, 0);
            e.check(&mut t, case, 2);
            case += 1;
            let mut e = Edge::new(&opt);
            primal(&mut e, edge);
            e.load(lp);
            e.solve(false, 1);
            e.solve(false, 0);
            e.check(&mut t, case, 1);
            case += 1;
        }
    }
    // A tight feasibility tolerance and the debug checks and analysis.
    for (tol, debug, analysis) in [(1e-9, 0, 0), (1e-5, 1, 2), (1e-7, 2, 6), (1e-7, 3, 18)] {
        for lp in [&phase1, &free, &boxed] {
            let mut e = Edge::new(&opt);
            primal(&mut e, -1);
            e.option_d(4, tol);
            e.option(24, debug);
            e.option(31, analysis);
            e.load(lp);
            e.solve(false, 0);
            e.check(&mut t, case, 3);
            case += 1;
        }
    }
    // The dual simplex calling the primal: to clean up after removing cost
    // perturbations (default cleanup level), and to tell unbounded from
    // infeasible.
    for lp in [&dual_cleanup_a, &dual_cleanup_b, &unbounded, &degenerate, &free, &boxed, &phase1, &sparse] {
        for strategy in [1, 2] {
            let mut e = Edge::new(&opt);
            e.option(0, strategy);
            e.option(8, 1000);
            e.option(9, if lp.num_row_ > 50 { 50 } else { 1 });
            e.option_d(10, 100.0);
            e.load(lp);
            if !e.try_solve(false, 0) {
                skipped.push(e.eg.last_notes.clone());
                continue;
            }
            e.check(&mut t, case, 2);
            case += 1;
        }
    }
    report(&t, "HEkk primal edges");
    // (Solves outside the domain: a nested solver leaves members it did
    // not set in the analysis, H47.)
    eprintln!("    {} edge solves outside the domain: {:?}", skipped.len(), skipped);
}

// ---------------------------------------------------------------------
// HEkk edge cases: states the random programs reach too rarely.

/// An LP with the dense matrix `a` (rows of columns), costs 1, columns in
/// [0, 10] and rows in [-inf, 5].
fn dense_lp(a: &[Vec<f64>]) -> HighsLp {
    let nr = a.len();
    let nc = a[0].len();
    let mut lp = HighsLp::default();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = nr as HighsInt;
    lp.col_cost_ = (0..nc).map(|j| 1.0 + j as f64).collect();
    lp.col_lower_ = vec![0.0; nc];
    lp.col_upper_ = vec![10.0; nc];
    lp.row_lower_ = vec![-f64::INFINITY; nr];
    lp.row_upper_ = vec![5.0; nr];
    lp.a_matrix_.start_ = vec![0];
    for j in 0..nc {
        for (i, row) in a.iter().enumerate() {
            if row[j] != 0.0 {
                lp.a_matrix_.index_.push(i as HighsInt);
                lp.a_matrix_.value_.push(row[j]);
            }
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.model_name_ = b"edge".to_vec();
    lp
}

/// The program builder of the edge cases: every operation must be inside
/// the domain (it is asserted).
struct Edge {
    eg: EGen,
}

impl Edge {
    fn new(opt: &HighsOptions) -> Self {
        Edge { eg: EGen::new(opt) }
    }
    fn op(&mut self, f: impl FnOnce(&mut Prog)) {
        let mut one = Prog::default();
        f(&mut one);
        let ia = one.ia.clone();
        assert!(self.eg.try_op(one), "edge operation outside the domain: {ia:?}: {:?}", self.eg.last_notes);
    }
    /// Loads `lp` unscaled.
    fn load(&mut self, lp: &HighsLp) {
        let m = &lp.a_matrix_;
        self.op(|one| {
            one.i(0)
                .i(lp.num_col_ as i64)
                .i(lp.num_row_ as i64)
                .vd(&lp.col_cost_)
                .vd(&lp.col_lower_)
                .vd(&lp.col_upper_)
                .vd(&lp.row_lower_)
                .vd(&lp.row_upper_)
                .vi(&m.start_)
                .vi(&m.index_)
                .vd(&m.value_)
                .i(lp.sense_ as i64)
                .d(lp.offset_)
                .s(&lp.model_name_)
                .i(0);
        });
        self.eg.loaded = true;
        self.eg.dirty = false;
        self.eg.nla_ptrs = false;
    }
    /// initialiseForSolve, the edge weight arrays, the analysis and the
    /// row-wise matrix: the state of a solver about to iterate.
    fn ready(&mut self) {
        self.op(|one| {
            one.i(5);
        });
        self.eg.nla_ptrs = true;
        self.op(|one| {
            one.i(6).i(55);
        });
        self.op(|one| {
            one.i(6).i(31);
        });
        self.op(|one| {
            one.i(6).i(20);
        });
    }
    fn field(&mut self, field: i64, v: i64) {
        self.op(|one| {
            one.i(6).i(56).i(field).i(v);
        });
    }
    fn reg(&mut self, k: i64, size: HighsInt, entries: &[(i64, f64)]) {
        self.op(|one| {
            one.i(7).i(0).i(k).i(size as i64);
        });
        let idx: Vec<i64> = entries.iter().map(|x| x.0).collect();
        let val: Vec<f64> = entries.iter().map(|x| x.1).collect();
        self.op(|one| {
            one.i(7).i(1).i(k).vi(&idx).vd(&val).i(0);
        });
    }
    /// One basis change: `variable_in` enters at its largest pivot. Returns
    /// (row_out, variable_out).
    fn iterate(&mut self, variable_in: HighsInt) -> (HighsInt, HighsInt) {
        let nr = self.eg.st.ekk.lp_.num_row_;
        for k in 0..4 {
            if self.eg.st.reg[k].size != nr {
                self.op(|one| {
                    one.i(7).i(0).i(k as i64).i(nr as i64);
                });
            }
        }
        self.op(|one| {
            one.i(7).i(4).i(variable_in as i64).i(3);
        });
        let col = &self.eg.st.reg[3];
        let row_out = (0..nr as usize).max_by(|&a, &b| col.array[a].abs().total_cmp(&col.array[b].abs())).unwrap();
        let variable_out = self.eg.st.ekk.basis_.basic_index_[row_out];
        let matrix = ar_partition_consistent(&self.eg.st.ekk);
        self.op(|one| {
            one.i(8).i(variable_in as i64).i(row_out as i64).i(-1).i(0).i(matrix as i64);
        });
        (row_out as HighsInt, variable_out)
    }
    fn check(self, t: &mut Tally, case: u64, dev: i32) {
        check_opt(run, "hekk edges", case, 4, &self.eg.p, dev, |p, opt| run_ekk(p, opt));
        t.cases += 1;
    }
}

#[test]
fn hekk_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut case = 0;
    // The basis condition estimate: a tie of the largest |z| (the loop stops
    // at equality) and five power iterations.
    let conditions: Vec<Vec<Vec<f64>>> = vec![
        vec![vec![-2.0, 0.0], vec![-1.0, -3.0]],
        vec![vec![-2.0, 1.0], vec![2.0, 1.0]],
        vec![
            vec![2.0, 0.5, 0.0, -2.0, -5.0, 0.0, -5.0, 3.0],
            vec![2.0, -5.0, 1.0, 0.0, -2.0, 0.0, 0.0, 1.0],
            vec![0.5, 2.0, 1.0, 0.0, 1.0, 0.0, 7.0, 3.0],
            vec![3.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0],
            vec![3.0, 0.0, -3.0, -5.0, -3.0, -5.0, -2.0, -2.0],
            vec![-2.0, 3.0, 7.0, 0.0, 1.0, 0.0, 2.0, -3.0],
            vec![3.0, 7.0, 1.0, -3.0, -1.0, 7.0, 2.0, 0.0],
            vec![0.5, -3.0, -3.0, -5.0, -5.0, -3.0, 2.0, -5.0],
        ],
        vec![
            vec![2.0, 1.0, -3.0, -3.0, 0.0, -5.0, 3.0, 3.0],
            vec![7.0, -5.0, -5.0, -1.0, -1.0, 1.0, -5.0, 3.0],
            vec![-2.0, -5.0, 0.0, 7.0, -5.0, 0.0, 0.0, 0.5],
            vec![-3.0, 0.0, -5.0, -3.0, -1.0, 2.0, 2.0, -1.0],
            vec![1.0, -2.0, 0.0, 0.0, -3.0, 1.0, 1.0, 0.0],
            vec![2.0, 0.5, -2.0, 1.0, 1.0, 7.0, 0.5, 2.0],
            vec![2.0, -1.0, 3.0, 0.5, 7.0, -3.0, -2.0, -5.0],
            vec![7.0, 0.0, 0.0, 0.0, 0.0, 7.0, -3.0, -1.0],
        ],
    ];
    for a in &conditions {
        let n = a.len();
        let mut e = Edge::new(&opt);
        e.load(&dense_lp(a));
        let cols = vec![1i64; n];
        let rows = vec![0i64; n];
        e.op(|one| {
            one.i(3).i(1).vi(&cols).vi(&rows);
        });
        e.op(|one| {
            one.i(4).i(0);
        });
        e.eg.nla_ptrs = true;
        e.op(|one| {
            one.i(9).i(8).i(0).i(0);
        });
        e.op(|one| {
            one.i(9).i(8).i(1).i(1);
        });
        e.check(&mut t, case, 0);
        case += 1;
    }
    // An LP with entries of magnitude one: every row's largest is 1.
    let unit = dense_lp(&[
        vec![1.0, -1.0, 0.0, 1.0, 1.0, 0.0],
        vec![0.0, 1.0, 1.0, 0.0, -1.0, 1.0],
        vec![1.0, 0.0, -1.0, 1.0, 0.0, 1.0],
        vec![-1.0, 1.0, 0.0, 0.0, 1.0, -1.0],
    ]);
    for dev in [0, 2] {
        let mut e = Edge::new(&opt);
        e.load(&unit);
        e.ready();
        // The strategy choice with and without primal infeasibilities.
        e.op(|one| {
            one.i(1).i(0).i(0);
        });
        for v in [0, 2] {
            e.field(15, v);
            e.op(|one| {
                one.i(6).i(33);
            });
        }
        // Backtracking with the cost flags apart.
        e.field(5, 0);
        e.field(6, 1);
        e.op(|one| {
            one.i(9).i(4);
        });
        e.field(6, 0);
        e.op(|one| {
            one.i(9).i(3);
        });
        // Numerical trouble after 20 updates at the default threshold.
        e.field(1, 20);
        e.op(|one| {
            one.i(12).i(0).s(b"edge").d(0.0).d(1.0).d(1.5).d(1e-7);
        });
        e.field(1, 0);
        // Bound flips.
        for v in 0..10 {
            e.op(|one| {
                one.i(6).i(57).i(v);
            });
        }
        // A basis change; its reverse is cycling when the last detection was
        // the iteration before.
        let (row_out, variable_out) = e.iterate(0);
        let it = e.eg.st.ekk.iteration_count_ as i64;
        e.field(8, it - 1);
        e.op(|one| {
            one.i(10).i(5).i(2).i(variable_out as i64).i(row_out as i64).i(0);
        });
        // A recorded change, not taboo, found and made taboo.
        e.field(8, -100);
        let r2 = (row_out + 1) % 4;
        let v_out = e.eg.st.ekk.basis_.basic_index_[r2 as usize];
        let v_in = (0..10).find(|&v| e.eg.st.ekk.basis_.nonbasic_flag_[v as usize] != 0).unwrap();
        e.op(|one| {
            one.i(10).i(0).i(r2 as i64).i(v_out as i64).i(v_in as i64).i(1).i(0);
        });
        e.op(|one| {
            one.i(10).i(5).i(2).i(v_in as i64).i(r2 as i64).i(0);
        });
        // A change kept by updateBadBasisChange exactly at the tolerance.
        e.reg(0, 4, &[(r2 as i64, 1.0)]);
        e.op(|one| {
            one.i(7).i(11).i(0).d(1e-7);
        });
        // The iterate restores the invert flag.
        e.op(|one| {
            one.i(9).i(5);
        });
        e.op(|one| {
            one.i(6).i(46);
        });
        e.op(|one| {
            one.i(9).i(6);
        });
        // Proof entries exactly at the small matrix value.
        e.reg(1, 4, &[(0, 1e-9), (1, -1e-9), (2, 2.0), (3, 1e-9)]);
        e.op(|one| {
            one.i(7).i(12).i(1).i(1).i(0);
        });
        e.check(&mut t, case, dev);
        case += 1;
    }
    // A singular basis after two updates: getNonsingularInverse backtracks
    // and halves the update limit. Column 6 duplicates column 0.
    {
        let dup = dense_lp(&[
            vec![1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            vec![0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0],
            vec![1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0],
            vec![-1.0, 1.0, 0.0, 0.0, 1.0, -1.0, -1.0],
        ]);
        let mut e = Edge::new(&opt);
        e.load(&dup);
        e.ready();
        e.op(|one| {
            one.i(9).i(4);
        });
        e.iterate(1);
        e.iterate(2);
        let cols = vec![1i64, 0, 1, 1, 0, 0, 1];
        let rows = vec![0i64; 4];
        e.op(|one| {
            one.i(3).i(1).vi(&cols).vi(&rows);
        });
        e.op(|one| {
            one.i(9).i(2).i(2);
        });
        e.check(&mut t, case, 1);
        case += 1;
    }
    // Row prices: densities either side of 0.5, 0.75 and the hyper-sparse
    // switch, for the row-price strategies.
    let mut wide: Vec<Vec<f64>> = Vec::new();
    for i in 0..10 {
        wide.push((0..24).map(|j| if (i * 7 + j * 3) % 5 == 0 { ((i + j) % 4) as f64 - 1.5 } else { 0.0 }).collect());
    }
    for strategy in [1, 2, 3] {
        let mut e = Edge::new(&opt);
        e.load(&dense_lp(&wide));
        e.op(|one| {
            one.i(1).i(2).i(strategy);
        });
        e.ready();
        e.op(|one| {
            one.i(6).i(27);
        });
        e.reg(1, 24, &[]);
        for count in [2usize, 6, 8, 3, 1, 9] {
            let entries: Vec<(i64, f64)> = (0..count).map(|i| (((i * 7) % 10) as i64, 1.0 + i as f64)).collect();
            e.reg(0, 10, &entries);
            for quad in [0, 1] {
                e.op(|one| {
                    one.i(7).i(7).i(quad).i(0).i(1);
                });
            }
        }
        e.check(&mut t, case, 0);
        case += 1;
    }
    // The solve error on models with more than 80 rows: 50 entries.
    {
        use highs_rust::io::filereader::Filereader;
        use highs_rust::model::highs_model::HighsModel;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
        let quiet = HighsOptions::new();
        quiet.output_flag.set(false);
        for name in ["bandm.mps", "e226.mps", "israel.mps", "etamacro.mps", "25fv47.mps"] {
            let path = dir.join(name);
            if !path.exists() {
                continue;
            }
            let path = path.to_str().unwrap().as_bytes().to_vec();
            let mut model = HighsModel::default();
            let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else { continue };
            let _ = reader.read_model_from_file(&quiet, &path, &mut model);
            let mut lp = model.lp_;
            lp.set_matrix_dimensions();
            lp.a_matrix_.ensure_colwise();
            let mut e = Edge::new(&opt);
            e.load(&lp);
            e.ready();
            // Basis changes first: the logical basis solves exactly.
            let mut entered = 0;
            for v in 0..lp.num_col_ {
                if entered == 12 {
                    break;
                }
                let nonempty = lp.a_matrix_.start_[v as usize + 1] > lp.a_matrix_.start_[v as usize];
                if nonempty && e.eg.st.ekk.basis_.nonbasic_flag_[v as usize] != 0 {
                    e.iterate(v);
                    entered += 1;
                }
            }
            e.op(|one| {
                one.i(9).i(7);
            });
            e.op(|one| {
                one.i(9).i(0);
            });
            e.op(|one| {
                one.i(9).i(7);
            });
            e.check(&mut t, case, 0);
            case += 1;
        }
    }
    // A bad basis change recorded twice with different reasons: two records.
    // And returnFromSolve for a primal infeasible exit, which restores the
    // costs (a changed cost shows it).
    {
        let small = dense_lp(&[vec![1.0, 2.0, 0.0], vec![3.0, 4.0, -1.0]]);
        let mut e = Edge::new(&opt);
        e.load(&small);
        e.ready();
        let variable_out = e.eg.st.ekk.basis_.basic_index_[0] as i64;
        for reason in [0, 1, 0] {
            e.op(|one| {
                one.i(10).i(0).i(0).i(variable_out).i(0).i(reason).i(1);
            });
        }
        e.op(|one| {
            one.i(6).i(56).i(28).i(7).i(0).d(123.0);
        });
        e.op(|one| {
            one.i(12).i(5).i(8).i(1).i(0);
        });
        e.check(&mut t, case, 1);
    }
    report(&t, "HEkk edges");
}

/// A model of `check/instances`, column-wise.
fn instance_lp(name: &str) -> Option<HighsLp> {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let path = dir.join(name);
    if !path.exists() {
        return None;
    }
    let path = path.to_str().unwrap().as_bytes().to_vec();
    let mut model = HighsModel::default();
    let mut reader = Filereader::get_filereader(&quiet.log_options, &path)?;
    let _ = reader.read_model_from_file(&quiet, &path, &mut model);
    let mut lp = model.lp_;
    lp.set_matrix_dimensions();
    lp.a_matrix_.ensure_colwise();
    Some(lp)
}

impl Edge {
    fn debug(&mut self, args: &[i64]) {
        self.op(|one| {
            one.i(13);
            for &a in args {
                one.i(a);
            }
        });
    }
    /// An operation that may be outside the domain: dropped if so.
    fn try_op(&mut self, f: impl FnOnce(&mut Prog)) -> bool {
        let mut one = Prog::default();
        f(&mut one);
        self.eg.try_op(one)
    }
    fn debug_level(&mut self, level: i64) {
        self.op(|one| {
            one.i(1).i(24).i(level);
        });
    }
}

/// The debug checks where the programs seldom go: the time and debug
/// reporting cycles, and the checks on models with more than 25 rows
/// (sparse reports, several edge weights checked) after basis changes.
#[test]
fn hekk_debug_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut case = 0;
    let small = dense_lp(&[vec![1.0, 2.0, 0.0], vec![3.0, 4.0, -1.0]]);
    // timeReporting: save, switch the solver time on, set up the analysis
    // with its clocks, recover (no clock has run: an empty report).
    for dev in [0, 3] {
        let mut e = Edge::new(&opt);
        e.load(&small);
        e.ready();
        e.debug(&[2, -1]);
        e.debug(&[2, 0]);
        e.op(|one| {
            one.i(6).i(31);
        });
        e.debug(&[2, 1]);
        e.op(|one| {
            one.i(12).i(6).i(0);
        });
        e.check(&mut t, case, dev);
        case += 1;
    }
    // debugReporting: save, switch on (detailed and verbose), report on
    // return from the solve, which recovers.
    for (dev, level) in [(1, 2), (3, 3)] {
        let mut e = Edge::new(&opt);
        e.debug_level(1);
        e.load(&small);
        e.ready();
        e.debug(&[3, -1, 2]);
        e.debug(&[3, 0, level]);
        e.op(|one| {
            one.i(6).i(31);
        });
        e.op(|one| {
            one.i(13).i(4).s(b"gate").i(2).i(2).i(1);
        });
        e.op(|one| {
            one.i(13).i(4).s(b"gate").i(2).i(2).i(0);
        });
        e.debug(&[13, 2, 2]);
        e.field(18, 1);
        e.op(|one| {
            one.i(12).i(6).i(0);
        });
        // A detailed report after the recovery: shown only if the log
        // level was not recovered.
        e.op(|one| {
            one.i(13).i(6).d(1.0 + 1e-7).d(1.0);
        });
        e.check(&mut t, case, dev);
        case += 1;
    }
    // debugSimplex past its first checks: each case passes the checks
    // before the one it is for. Entries are set with field 28 (array, index,
    // value): 0 nonbasicMove_, 6 workDual_, 7 workCost_, 10 baseValue_.
    let entry = |e: &mut Edge, arr: i64, k: i64, v: f64| {
        e.op(|one| {
            one.i(6).i(56).i(28).i(arr).i(k).d(v);
        });
    };
    let field_d = |e: &mut Edge, field: i64, v: f64| {
        e.op(|one| {
            one.i(6).i(56).i(field).d(v);
        });
    };
    let simplex = |e: &mut Edge, a: i64, phase: i64| {
        e.op(|one| {
            one.i(13).i(4).s(b"gate").i(a).i(phase).i(1);
        });
        e.op(|one| {
            one.i(13).i(4).s(b"gate").i(a).i(phase).i(0);
        });
    };
    for which in 0..5 {
        let mut e = Edge::new(&opt);
        e.debug_level(1);
        e.load(&small);
        e.ready();
        match which {
            // A basic variable with a nonzero move: the move is printed
            // zero-extended in the 64-bit build (H45).
            0 => {
                entry(&mut e, 0, 3, -1.0);
                simplex(&mut e, 2, 2);
            }
            // Primal phase 1: a basic variable below its bound with the
            // phase 1 cost −1 (no cost perturbation), then the count.
            1 => {
                field_d(&mut e, 20, 0.0);
                entry(&mut e, 10, 0, -10.0);
                entry(&mut e, 7, 3, -1.0);
                e.field(15, 1);
                simplex(&mut e, 1, 1);
            }
            // The same infeasibility recorded as zero.
            2 => {
                entry(&mut e, 10, 0, -10.0);
                e.field(15, 0);
                for f in [21, 22, 23, 24] {
                    field_d(&mut e, f, f64::INFINITY);
                }
                e.field(16, -1);
                simplex(&mut e, 2, 2);
            }
            // A dual infeasibility after a fresh rebuild without cost
            // perturbation: not required dual feasible.
            3 => {
                entry(&mut e, 6, 0, -1.0);
                e.field(15, -1);
                e.field(16, -1);
                for f in [21, 22, 23, 24] {
                    field_d(&mut e, f, f64::INFINITY);
                }
                e.field(27, 1);
                e.field(11, 0);
                simplex(&mut e, 2, 2);
                e.field(11, 1);
                simplex(&mut e, 2, 2);
            }
            // No shifts or perturbations for an infeasible model with
            // shifted bounds.
            _ => {
                e.field(25, 8);
                e.field(26, 1);
                e.debug(&[22]);
                e.field(25, 9);
                e.debug(&[22]);
            }
        }
        e.check(&mut t, case, 1);
        case += 1;
    }
    // The nonbasic free column set with an entry that is not one.
    {
        let mut lp = small.clone();
        lp.col_lower_[0] = -f64::INFINITY;
        lp.col_upper_[0] = f64::INFINITY;
        let mut e = Edge::new(&opt);
        e.debug_level(1);
        e.load(&lp);
        e.ready();
        e.op(|one| {
            one.i(13).i(16).i(1).i(1).i(4).vi(&[0i64]);
        });
        e.op(|one| {
            one.i(13).i(16).i(1).i(1).i(4).vi(&[1i64]);
        });
        e.check(&mut t, case, 1);
        case += 1;
    }
    // The checks on models, at the costly and the expensive debug level.
    for (name, level) in [("afiro.mps", 3), ("adlittle.mps", 2), ("israel.mps", 3), ("bandm.mps", 2), ("e226.mps", 3)] {
        let Some(lp) = instance_lp(name) else { continue };
        let mut e = Edge::new(&opt);
        e.debug_level(level);
        e.load(&lp);
        e.ready();
        e.debug(&[0]);
        e.debug(&[1]);
        e.debug(&[20, 1]);
        let mut entered = 0;
        for v in 0..lp.num_col_ {
            if entered == 8 {
                break;
            }
            let nonempty = lp.a_matrix_.start_[v as usize + 1] > lp.a_matrix_.start_[v as usize];
            if nonempty && e.eg.st.ekk.basis_.nonbasic_flag_[v as usize] != 0 {
                e.iterate(v);
                entered += 1;
            }
        }
        e.op(|one| {
            one.i(6).i(0);
        });
        e.op(|one| {
            one.i(6).i(1);
        });
        e.op(|one| {
            one.i(6).i(2);
        });
        for (a, phase) in [(2, 2), (1, 2), (2, 1), (1, 1), (0, 0)] {
            e.op(|one| {
                one.i(13).i(4).s(b"gate").i(a).i(phase).i(1);
            });
            e.op(|one| {
                one.i(13).i(4).s(b"gate").i(a).i(phase).i(0);
            });
            e.debug(&[13, a, phase]);
            e.debug(&[14, a, phase]);
        }
        for sub in [7, 8, 9, 10, 11, 12, 19, 22, 26] {
            e.debug(&[sub]);
        }
        e.op(|one| {
            one.i(13).i(17).s(b"gate");
        });
        e.debug(&[18, 2]);
        e.debug(&[18, 3]);
        e.debug(&[20, 0]);
        e.op(|one| {
            one.i(13).i(21).s(b"(new duals)").i(1);
        });
        // The nonbasic free columns, as the dual simplex keeps them.
        let (num_free, set) = {
            let ekk = &e.eg.st.ekk;
            let i = &ekk.info_;
            let ntot = (ekk.lp_.num_col_ + ekk.lp_.num_row_) as usize;
            let free = |v: usize| i.work_lower_[v] <= -f64::INFINITY && i.work_upper_[v] >= f64::INFINITY;
            let num_free = (0..ntot).filter(|&v| free(v)).count() as i64;
            let set: Vec<i64> = (0..ntot).filter(|&v| free(v) && ekk.basis_.nonbasic_flag_[v] == 1).map(|v| v as i64).collect();
            (num_free, set)
        };
        e.op(|one| {
            one.i(13).i(16).i(num_free).i(set.len().max(1) as i64).i(0).vi(&set);
        });
        // The proof of primal infeasibility with its reports, for a few
        // rows and both directions (a proof with more than 25 entries but
        // fewer than the rows is outside the domain: H46).
        e.field(17, 1);
        let nr = lp.num_row_ as i64;
        for (row, sign) in [(0, 1), (nr / 2, -1), (nr - 1, 1), (1, -1), (nr / 3, 1)] {
            e.try_op(|one| {
                one.i(12).i(3).i(row).i(sign);
            });
        }
        e.check(&mut t, case, 3);
        case += 1;
    }
    report(&t, "HEkk debug edges");
}

/// Runs the operations of a generator trace (`HIGHS_ORACLE_GEN_TRACE`
/// lines in the file `HIGHS_ORACLE_CPP_REPLAY`) on the reference alone, and
/// reports how it ends: for telling whether the reference repeats without
/// end where the port's guard stops (H48). Run it with a time limit.
#[test]
#[ignore]
fn hekk_cpp_replay() {
    let Ok(path) = std::env::var("HIGHS_ORACLE_CPP_REPLAY") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let parse_f = |t: &str| -> f64 {
        match t.trim() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "NaN" => f64::NAN,
            x => x.parse().unwrap(),
        }
    };
    let mut p = Prog::default();
    for line in text.lines().filter(|l| l.starts_with("gen op: ia [")) {
        let ia_s = &line[line.find("ia [").unwrap() + 4..line.find("] da").unwrap()];
        let da_s = &line[line.find("da [").unwrap() + 4..line.find("] sa").unwrap()];
        let sa_s = &line[line.find("sa \"").unwrap() + 4..line.len() - 1];
        p.ia.extend(ia_s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<i64>().unwrap()));
        p.da.extend(da_s.split(',').filter(|x| !x.trim().is_empty()).map(parse_f));
        p.sa.extend_from_slice(sa_s.as_bytes());
    }
    let (dump, log, out) = run(4, &p, 0);
    let tail = String::from_utf8_lossy(&dump[dump.len().saturating_sub(400)..]).to_string();
    eprintln!("reference ended: dump {} bytes, log {} bytes, stdout {} bytes\n{tail}", dump.len(), log.len(), out.len());
}

/// Runs a program written by `HIGHS_ORACLE_PANIC_DIR` (ia, da as bits, sa)
/// on the port alone: `HIGHS_ORACLE_PANIC_FILE`.
#[test]
#[ignore]
fn hekk_panic_replay() {
    let Ok(path) = std::env::var("HIGHS_ORACLE_PANIC_FILE") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let parse = |l: &str| -> Vec<String> { l.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect() };
    let mut p = Prog::default();
    p.ia = parse(lines.next().unwrap()).iter().map(|x| x.parse().unwrap()).collect();
    p.da = parse(lines.next().unwrap()).iter().map(|x| f64::from_bits(x.parse().unwrap())).collect();
    p.sa = parse(lines.next().unwrap()).iter().map(|x| x.parse().unwrap()).collect();
    if std::env::var("HIGHS_ORACLE_PANIC_CPP").is_ok() {
        let (dump, log, _) = run(4, &p, 2);
        eprintln!("reference: dump {} bytes; log tail\n{}", dump.len(), String::from_utf8_lossy(&log[log.len().saturating_sub(2000)..]));
        if let Ok(to) = std::env::var("HIGHS_ORACLE_PANIC_LOG") {
            std::fs::write(to, &log).unwrap();
        }
        return;
    }
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 2);
    if std::env::var("HIGHS_ORACLE_PANIC_STEPS").is_ok() {
        let mut st = EState::new(&opt);
        let mut rd = Reader::new(&p);
        let mut o = Dump::default();
        while rd.more() {
            let before = o.s.len();
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| step_ekk(&mut st, &mut rd, &mut o, false))).is_ok();
            let head = String::from_utf8_lossy(&o.s[before..(before + 60).min(o.s.len())]).replace('\n', " ");
            let e = &st.ekk;
            let flag_move_ok = e.basis_.nonbasic_flag_.iter().zip(e.basis_.nonbasic_move_.iter()).all(|(&f, &m)| f != 0 || m == 0);
            eprintln!("step [{head}] ok={ok} strategy={} it={} status={:?} basis_ok={} ar_ok={} basic_move_zero={} has_basis={} has_ar={} has_nla={} has_invert={}", st.options.borrow().simplex_strategy, e.iteration_count_, e.model_status_, basis_consistent(e), ar_partition_consistent(e), flag_move_ok, e.status_.has_basis, e.status_.has_ar_matrix, e.status_.has_nla, e.status_.has_invert);
            if !ok { break; }
        }
        return;
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_ekk(&p, &opt)));
    eprintln!("port: {}; log tail\n{}", if r.is_ok() { "ended" } else { "panicked" }, String::from_utf8_lossy(&log.borrow()[log.borrow().len().saturating_sub(3000)..]));
    if let Ok(to) = std::env::var("HIGHS_ORACLE_PANIC_LOG") {
        std::fs::write(to, &*log.borrow()).unwrap();
    }
}

/// Replays the operations of a generator trace (`HIGHS_ORACLE_GEN_TRACE`
/// lines in the file `HIGHS_ORACLE_REPLAY`) on the port alone, with the
/// basis consistency checked after each: for finding a generator's missing
/// precondition.
#[test]
#[ignore]
fn hekk_replay() {
    let Ok(path) = std::env::var("HIGHS_ORACLE_REPLAY") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut st = EState::new(&opt);
    let parse_f = |t: &str| -> f64 {
        match t.trim() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "NaN" => f64::NAN,
            x => x.parse().unwrap(),
        }
    };
    for line in text.lines().filter(|l| l.starts_with("gen op: ia [")) {
        let ia_s = &line[line.find("ia [").unwrap() + 4..line.find("] da").unwrap()];
        let da_s = &line[line.find("da [").unwrap() + 4..line.find("] sa").unwrap()];
        let sa_s = &line[line.find("sa \"").unwrap() + 4..line.len() - 1];
        let mut one = Prog::default();
        one.ia = ia_s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap()).collect();
        one.da = da_s.split(',').filter(|x| !x.trim().is_empty()).map(parse_f).collect();
        one.sa = sa_s.as_bytes().to_vec();
        let e = &st.ekk;
        let b = &e.basis_;
        let consistent = b.basic_index_.iter().all(|&v| (v as usize) < b.nonbasic_flag_.len() && b.nonbasic_flag_[v as usize] == 0);
        eprintln!("before {:?}: basis consistent {consistent}, has_ar {} partition {} has_basis {} has_invert {} basic {:?} flags {:?} rank_def {}", &one.ia[..one.ia.len().min(6)], e.status_.has_ar_matrix,
            e.status_.has_ar_matrix && e.ar_matrix_.num_row_ == e.lp_.num_row_ && ar_partition_consistent(e), e.status_.has_basis, e.status_.has_invert, b.basic_index_, b.nonbasic_flag_, e.simplex_nla_.factor_.rank_deficiency);
        let mut r = Reader::new(&one);
        let mut o = Dump::default();
        capture_printf(|| {
            while r.more() {
                step_ekk(&mut st, &mut r, &mut o, false);
            }
        });
    }
}



/// Primal simplex states that the gate's programs reach too rarely, found
/// for the mutation check of stage 7e.
#[test]
fn hekk_solve_primal_mutant_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let mut case = 0;
    let inf = f64::INFINITY;
    // Found by search: a forced phase 2 on an infeasible LP shifts bounds;
    // after the primal's cleanup the infeasibility is large, so the dual
    // that cleans up is not near-optimal and would perturb costs (with
    // Devex dual weights the nested dual sets all the members it reports).
    let infeasible_cleanup = lp_of(&[vec![0.5, 0.0, 0.0], vec![0.0, 0.0, -1.0]], &[2.0, 1.0, 0.0], &[-2.0, -2.0, 1.0], &[4.0, 4.0, 1.0], &[99.0, -inf], &[99.0, 0.0]);
    for edge in [-1, 0, 2] {
        let mut e = Edge::new(&opt);
        e.option(0, 4);
        e.option(1, 1);
        e.option(32, edge);
        e.option(8, 1000);
        e.load(&infeasible_cleanup);
        e.solve(true, 0);
        e.check(&mut t, case, 2);
        case += 1;
    }
    // A basis whose entering dual is a dual infeasibility when computed
    // from scratch in rebuild (-3.0000000006413785e-7) but not when computed
    // from the FTRANed column (-2.9999999995311555e-7): with a dual
    // feasibility tolerance of 3e-7 between them, useVariableIn rejects it
    // right after rebuild, and the count of dual infeasibilities that
    // rebuild made is decremented. The solve then ends optimal at once.
    let small_dual = lp_of(&[vec![0.3, 0.7, 0.1], vec![0.9, 0.2, 0.6]], &[1.0, 1.0, 0.543859349122807], &[0.0; 3], &[10.0; 3], &[1.0, 1.0], &[1.0, 1.0]);
    for edge in [-1, 0, 2] {
        let mut e = Edge::new(&opt);
        e.option(0, 4);
        e.option(32, edge);
        e.option_d(5, 3e-7);
        e.option_d(11, 0.0);
        e.load(&small_dual);
        e.op(|one| {
            one.i(3).i(1).vi(&[1, 1, 0]).vi(&[0, 0]);
        });
        e.solve(false, 0);
        e.check(&mut t, case, 2);
        case += 1;
    }
    report(&t, "HEkk primal mutant edges");
}
