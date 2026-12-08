// Oracle shim for Phase 7: the simplex solver. Everything here calls into
// the reference library itself; the conventions are those of phase6.cpp.
//
// Stage 7a: HighsSimplexAnalysis (program 1), the HSimplex utilities and
// the simplex structs (program 2), and the SimplexTimer clocks (program 3).
// Stage 7b: HEkk (program 4).
//
// Objects whose classes leave members without initialisers (H42) are
// built in zero-filled memory with placement new, matching the port,
// which starts such members at zero.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsAnalysis.h"
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"
#include "simplex/SimplexConst.h"
#include "util/HFactorConst.h"
#include "util/HVector.h"
#include "util/HighsTimer.h"
#include "util/HighsUtils.h"

#include <functional>

#include "lp_data/HighsCallback.h"
#include "lp_data/HighsDebug.h"
#include "util/HSet.h"
#include "util/HVectorBase.h"
#include "util/HighsHash.h"
#include "util/HighsRandom.h"
#include "util/HighsSparseMatrix.h"

// HFactor, HighsSimplexAnalysis, HSimplexNla and HEkk with their private
// members opened up (see phase6.cpp: their dependencies come first).
#define private public
#include "util/HFactor.h"
#include "simplex/HighsSimplexAnalysis.h"
#include "simplex/HSimplexNla.h"
#include "simplex/HEkk.h"
#undef private

#include "lp_data/HighsLpSolverObject.h"
#include "parallel/HighsParallel.h"

#include "simplex/HSimplex.h"
#include "simplex/HSimplexDebug.h"
#include "simplex/HSimplexReport.h"
#include "simplex/SimplexStruct.h"
#include "simplex/SimplexTimer.h"

#include "oracle_dump.h"
#include "nla_dump.h"
#include "hekk_dump.h"
#include "phase7_common.h"

namespace {


void dump_vd(Dump& o, const std::string& k, const HighsValueDistribution& v) {
  o.str((k + ".distribution_name").c_str(), v.distribution_name_);
  o.str((k + ".value_name").c_str(), v.value_name_);
  o.i((k + ".num_count").c_str(), v.num_count_);
  o.i((k + ".num_zero").c_str(), v.num_zero_);
  o.i((k + ".num_one").c_str(), v.num_one_);
  o.d((k + ".min_value").c_str(), v.min_value_);
  o.d((k + ".max_value").c_str(), v.max_value_);
  o.vd((k + ".limit").c_str(), v.limit_);
  o.vi((k + ".count").c_str(), v.count_);
  o.i((k + ".sum_count").c_str(), v.sum_count_);
}

void dump_sd(Dump& o, const std::string& k, const HighsScatterData& v) {
  o.i((k + ".max_num_point").c_str(), v.max_num_point_);
  o.i((k + ".num_point").c_str(), v.num_point_);
  o.i((k + ".last_point").c_str(), v.last_point_);
  o.vd((k + ".value0").c_str(), v.value0_);
  o.vd((k + ".value1").c_str(), v.value1_);
  o.i((k + ".have_regression_coeff").c_str(), v.have_regression_coeff_);
  o.d((k + ".linear_coeff0").c_str(), v.linear_coeff0_);
  o.d((k + ".linear_coeff1").c_str(), v.linear_coeff1_);
  o.d((k + ".linear_regression_error").c_str(), v.linear_regression_error_);
  o.d((k + ".log_coeff0").c_str(), v.log_coeff0_);
  o.d((k + ".log_coeff1").c_str(), v.log_coeff1_);
  o.d((k + ".log_regression_error").c_str(), v.log_regression_error_);
  o.i((k + ".num_error_comparison").c_str(), v.num_error_comparison_);
  o.i((k + ".num_awful_linear").c_str(), v.num_awful_linear_);
  o.i((k + ".num_awful_log").c_str(), v.num_awful_log_);
  o.i((k + ".num_bad_linear").c_str(), v.num_bad_linear_);
  o.i((k + ".num_bad_log").c_str(), v.num_bad_log_);
  o.i((k + ".num_fair_linear").c_str(), v.num_fair_linear_);
  o.i((k + ".num_fair_log").c_str(), v.num_fair_log_);
  o.i((k + ".num_better_linear").c_str(), v.num_better_linear_);
  o.i((k + ".num_better_log").c_str(), v.num_better_log_);
}

// Every member of HighsSimplexAnalysis except the timer and clocks, the log
// options and the wall-clock times of the trace records.
void dump_analysis(Dump& o, const HighsSimplexAnalysis& a) {
  o.i("numRow", a.numRow);
  o.i("numCol", a.numCol);
  o.i("numTot", a.numTot);
  o.str("model_name_", a.model_name_);
  o.str("lp_name_", a.lp_name_);
  o.i("analyse_lp_data", a.analyse_lp_data);
  o.i("analyse_simplex_summary_data", a.analyse_simplex_summary_data);
  o.i("analyse_simplex_runtime_data", a.analyse_simplex_runtime_data);
  o.i("analyse_simplex_time", a.analyse_simplex_time);
  o.i("analyse_factor_data", a.analyse_factor_data);
  o.i("analyse_factor_time", a.analyse_factor_time);
  o.i("analyse_simplex_data", a.analyse_simplex_data);
  o.i("pointer_serial_factor_clocks", a.pointer_serial_factor_clocks != nullptr);
  o.i("simplex_strategy", a.simplex_strategy);
  o.i("edge_weight_mode", (int)a.edge_weight_mode);
  o.i("solve_phase", a.solve_phase);
  o.i("simplex_iteration_count", a.simplex_iteration_count);
  o.i("devex_iteration_count", a.devex_iteration_count);
  o.i("pivotal_row_index", a.pivotal_row_index);
  o.i("leaving_variable", a.leaving_variable);
  o.i("entering_variable", a.entering_variable);
  o.i("rebuild_reason", a.rebuild_reason);
  o.str("rebuild_reason_string", a.rebuild_reason_string);
  const double ds[] = {a.reduced_rhs_value, a.reduced_cost_value, a.edge_weight, a.edge_weight_error,
                       a.primal_delta, a.primal_step, a.dual_step, a.pivot_value_from_column,
                       a.pivot_value_from_row, a.factor_pivot_threshold, a.numerical_trouble,
                       a.objective_value, a.sum_primal_infeasibility, a.sum_dual_infeasibility,
                       a.max_dual_phase_1_lp_dual_infeasibility, a.sum_dual_phase_1_lp_dual_infeasibility,
                       a.col_aq_density, a.row_ep_density, a.row_ap_density, a.row_DSE_density,
                       a.col_steepest_edge_density, a.col_basic_feasibility_change_density,
                       a.row_basic_feasibility_change_density, a.col_BFRT_density, a.primal_col_density,
                       a.dual_col_density, a.costly_DSE_measure, a.sum_quad_chuzc_size, a.sum_heap_chuzc_size,
                       a.min_correct_dual_primal_flip_dual_infeasibility, a.max_correct_dual_primal_flip,
                       a.max_correct_dual_cost_shift_dual_infeasibility, a.max_correct_dual_cost_shift,
                       a.max_single_cost_shift, a.sum_single_cost_shift,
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
                       a.highs_run_time, a.last_user_log_time, a.delta_user_log_time,
                       a.average_concurrency, a.average_fraction_of_possible_minor_iterations_performed,
                       a.max_kernel_dim, a.sum_kernel_dim, a.running_average_kernel_dim,
                       a.sum_invert_fill_factor, a.sum_kernel_fill_factor, a.sum_major_kernel_fill_factor,
                       a.running_average_invert_fill_factor, a.running_average_kernel_fill_factor,
                       a.running_average_major_kernel_fill_factor};
  for (size_t k = 0; k < sizeof ds / sizeof ds[0]; k++) o.d(("d" + std::to_string(k)).c_str(), ds[k]);
  const long long is[] = {a.num_primal_infeasibility, a.num_dual_infeasibility,
                          a.num_dual_phase_1_lp_dual_infeasibility, a.num_devex_framework,
                          a.num_costly_DSE_iteration, a.multi_iteration_count, a.multi_chosen,
                          a.multi_finished, a.min_concurrency, a.num_concurrency, a.max_concurrency,
                          a.num_col_price, a.num_row_price, a.num_row_price_with_switch,
                          a.num_primal_cycling_detections, a.num_dual_cycling_detections, a.num_quad_chuzc,
                          a.num_heap_chuzc, a.max_quad_chuzc_size, a.max_heap_chuzc_size,
                          a.num_improve_choose_column_row_call, a.num_remove_pivot_from_pack,
                          a.num_correct_dual_primal_flip, a.num_correct_dual_cost_shift,
                          a.net_num_single_cost_shift, a.num_single_cost_shift,
                          a.num_dual_steepest_edge_weight_check, a.num_dual_steepest_edge_weight_reject,
                          a.num_wrong_low_dual_steepest_edge_weight, a.num_wrong_high_dual_steepest_edge_weight,
                          a.num_invert_report_since_last_header, a.num_iteration_report_since_last_header,
                          a.timeless_log, a.sum_multi_chosen, a.sum_multi_finished, a.num_invert, a.num_kernel,
                          a.num_major_kernel, a.AnIterIt0, a.AnIterPrevIt, a.AnIterTraceNumRec,
                          a.AnIterTraceIterDl};
  for (size_t k = 0; k < sizeof is / sizeof is[0]; k++) o.i(("i" + std::to_string(k)).c_str(), is[k]);
  dump_vd(o, "before_ftran_upper_sparse_density", a.before_ftran_upper_sparse_density);
  dump_vd(o, "ftran_upper_sparse_density", a.ftran_upper_sparse_density);
  dump_vd(o, "before_ftran_upper_hyper_density", a.before_ftran_upper_hyper_density);
  dump_vd(o, "ftran_upper_hyper_density", a.ftran_upper_hyper_density);
  dump_vd(o, "cost_perturbation1_distribution", a.cost_perturbation1_distribution);
  dump_vd(o, "cost_perturbation2_distribution", a.cost_perturbation2_distribution);
  dump_vd(o, "cleanup_dual_change_distribution", a.cleanup_dual_change_distribution);
  dump_vd(o, "cleanup_primal_step_distribution", a.cleanup_primal_step_distribution);
  dump_vd(o, "cleanup_dual_step_distribution", a.cleanup_dual_step_distribution);
  dump_vd(o, "cleanup_primal_change_distribution", a.cleanup_primal_change_distribution);
  dump_vd(o, "primal_step_distribution", a.primal_step_distribution);
  dump_vd(o, "dual_step_distribution", a.dual_step_distribution);
  dump_vd(o, "simplex_pivot_distribution", a.simplex_pivot_distribution);
  dump_vd(o, "numerical_trouble_distribution", a.numerical_trouble_distribution);
  dump_vd(o, "factor_pivot_threshold_distribution", a.factor_pivot_threshold_distribution);
  dump_vd(o, "edge_weight_error_distribution", a.edge_weight_error_distribution);
  o.vd("original_start_density_tolerance", a.original_start_density_tolerance);
  o.vd("new_start_density_tolerance", a.new_start_density_tolerance);
  o.vd("historical_density_tolerance", a.historical_density_tolerance);
  o.vd("predicted_density_tolerance", a.predicted_density_tolerance);
  o.i("tran_stage.size", (long long)a.tran_stage.size());
  for (size_t k = 0; k < a.tran_stage.size(); k++) {
    const TranStageAnalysis& t = a.tran_stage[k];
    std::string p = "tran_stage" + std::to_string(k);
    o.str((p + ".name").c_str(), t.name_);
    dump_sd(o, p + ".rhs_density", t.rhs_density_);
    o.i((p + ".num_decision").c_str(), t.num_decision_);
    o.i((p + ".nwos").c_str(), t.num_wrong_original_sparse_decision_);
    o.i((p + ".nwoh").c_str(), t.num_wrong_original_hyper_decision_);
    o.i((p + ".nwns").c_str(), t.num_wrong_new_sparse_decision_);
    o.i((p + ".nwnh").c_str(), t.num_wrong_new_hyper_decision_);
  }
  o.str("analysis_log", a.analysis_log ? a.analysis_log->str() : std::string());
  for (HighsInt k = 0; k < kNumSimplexNlaOperation; k++) {
    const auto& r = a.AnIterOp[k];
    std::string p = "AnIterOp" + std::to_string(k);
    o.d((p + ".HyperCANCEL").c_str(), r.AnIterOpHyperCANCEL);
    o.d((p + ".HyperTRAN").c_str(), r.AnIterOpHyperTRAN);
    o.i((p + ".RsDim").c_str(), r.AnIterOpRsDim);
    o.i((p + ".NumCa").c_str(), r.AnIterOpNumCa);
    o.i((p + ".NumHyperOp").c_str(), r.AnIterOpNumHyperOp);
    o.i((p + ".NumHyperRs").c_str(), r.AnIterOpNumHyperRs);
    o.d((p + ".SumLog10RsDensity").c_str(), r.AnIterOpSumLog10RsDensity);
    o.i((p + ".RsMxNNZ").c_str(), r.AnIterOpRsMxNNZ);
    o.str((p + ".Name").c_str(), r.AnIterOpName);
    dump_vd(o, p + ".density", r.AnIterOp_density);
  }
  for (HighsInt k = 0; k < 1 + kAnIterTraceMaxNumRec + 1; k++) {
    const auto& r = a.AnIterTrace[k];
    std::string p = "AnIterTrace" + std::to_string(k);
    o.d((p + ".Multi").c_str(), r.AnIterTraceMulti);
    for (HighsInt j = 0; j < kNumSimplexNlaOperation; j++)
      o.d((p + ".Density" + std::to_string(j)).c_str(), r.AnIterTraceDensity[j]);
    o.d((p + ".CostlyDse").c_str(), r.AnIterTraceCostlyDse);
    o.i((p + ".Iter").c_str(), r.AnIterTraceIter);
    o.i((p + ".strategy").c_str(), r.AnIterTrace_simplex_strategy);
    o.i((p + ".edge_weight_mode").c_str(), r.AnIterTrace_edge_weight_mode);
  }
  for (HighsInt k = 0; k < kRebuildReasonCount; k++)
    o.i(("AnIterNumInvert" + std::to_string(k)).c_str(), a.AnIterNumInvert[k]);
  for (HighsInt k = 0; k < (HighsInt)EdgeWeightMode::kCount; k++)
    o.i(("AnIterNumEdWtIt" + std::to_string(k)).c_str(), a.AnIterNumEdWtIt[k]);
}

// 1: HighsSimplexAnalysis.
void prog_analysis(In7& in, Dump& o, HighsOptions& options, bool dump_every) {
  HighsTimer timer;
  Zeroed<HighsSimplexAnalysis> an;
  an->timer_ = &timer;
  HFactor factor;
  while (in.more()) {
    const int64_t op = in.i();
    o.i("op", op);
    HighsSimplexAnalysis& a = *an;
    switch (op) {
      case 0: {
        HighsLp lp;
        std::string lp_name = in.s();
        lp.model_name_ = in.s();
        lp.num_col_ = in.h();
        lp.num_row_ = in.h();
        options.highs_analysis_level = in.h();
        options.simplex_dual_edge_weight_strategy = in.h();
        options.timeless_log = in.i() != 0;
        a.setup(lp_name, lp, options, in.h());
        break;
      }
      case 1: {
        a.simplex_strategy = in.h();
        a.edge_weight_mode = EdgeWeightMode(in.i());
        a.solve_phase = in.h();
        a.simplex_iteration_count = in.h();
        a.pivotal_row_index = in.h();
        a.leaving_variable = in.h();
        a.entering_variable = in.h();
        a.rebuild_reason = in.h();
        a.rebuild_reason_string = in.s();
        a.num_primal_infeasibility = in.h();
        a.num_dual_infeasibility = in.h();
        a.multi_chosen = in.h();
        a.multi_finished = in.h();
        a.min_concurrency = in.h();
        a.num_concurrency = in.h();
        a.max_concurrency = in.h();
        a.num_col_price = in.h();
        a.num_row_price = in.h();
        a.num_row_price_with_switch = in.h();
        a.num_costly_DSE_iteration = in.h();
        a.num_devex_framework = in.h();
        a.num_primal_cycling_detections = in.h();
        a.num_dual_cycling_detections = in.h();
        a.num_quad_chuzc = in.h();
        a.num_heap_chuzc = in.h();
        a.max_quad_chuzc_size = in.h();
        a.max_heap_chuzc_size = in.h();
        a.num_improve_choose_column_row_call = in.h();
        a.num_remove_pivot_from_pack = in.h();
        a.num_correct_dual_primal_flip = in.h();
        a.num_correct_dual_cost_shift = in.h();
        a.num_single_cost_shift = in.h();
        a.multi_iteration_count = in.h();
        a.objective_value = in.d();
        a.sum_primal_infeasibility = in.d();
        a.sum_dual_infeasibility = in.d();
        a.col_aq_density = in.d();
        a.row_ep_density = in.d();
        a.row_ap_density = in.d();
        a.row_DSE_density = in.d();
        a.col_steepest_edge_density = in.d();
        a.primal_delta = in.d();
        a.primal_step = in.d();
        a.dual_step = in.d();
        a.numerical_trouble = in.d();
        a.pivot_value_from_column = in.d();
        a.factor_pivot_threshold = in.d();
        a.edge_weight_error = in.d();
        a.costly_DSE_measure = in.d();
        a.sum_quad_chuzc_size = in.d();
        a.sum_heap_chuzc_size = in.d();
        a.max_correct_dual_primal_flip = in.d();
        a.min_correct_dual_primal_flip_dual_infeasibility = in.d();
        a.max_correct_dual_cost_shift = in.d();
        a.max_correct_dual_cost_shift_dual_infeasibility = in.d();
        a.sum_single_cost_shift = in.d();
        a.max_single_cost_shift = in.d();
        break;
      }
      case 2:
        a.iterationReport();
        break;
      case 3:
        a.invertReport();
        break;
      case 4:
        a.userInvertReport(in.i() != 0);
        break;
      case 5: {
        const double c = in.d();
        a.dualSteepestEdgeWeightError(c, in.d());
        break;
      }
      case 6: {
        const HighsInt t = in.h();
        const double s = in.d(), e = in.d(), h = in.d(), p = in.d();
        const bool og = in.i() != 0;
        a.afterTranStage(t, s, e, h, p, og, in.i() != 0);
        break;
      }
      case 7: {
        const HighsInt t = in.h();
        double end = -1;
        o.i("predictEndDensity", a.predictEndDensity(t, in.d(), end));
        o.d("end_density", end);
        break;
      }
      case 8:
        a.iterationRecord();
        break;
      case 9:
        a.iterationRecordMajor();
        break;
      case 10: {
        const HighsInt t = in.h();
        const HighsInt c = in.h();
        a.operationRecordBefore(t, c, in.d());
        break;
      }
      case 11: {
        const HighsInt t = in.h();
        a.operationRecordAfter(t, in.h());
        break;
      }
      case 12:
        a.summaryReport();
        break;
      case 13:
        a.summaryReportFactor();
        break;
      case 14:
        factor.basis_matrix_num_el = in.h();
        factor.invert_num_el = in.h();
        factor.kernel_dim = in.h();
        factor.kernel_num_el = in.h();
        a.updateInvertFormData(factor);
        break;
      case 15:
        a.reportInvertFormData();
        break;
      case 16:
        options.log_dev_level = in.h();
        break;
      case 17:
        a.messaging(options.log_options);
        break;
    }
    if (dump_every || !in.more()) dump_analysis(o, a);
  }
}

void dump_basis(Dump& o, const SimplexBasis& b) {
  o.vi("basis.basicIndex_", b.basicIndex_);
  o.vi("basis.nonbasicFlag_", b.nonbasicFlag_);
  o.vi("basis.nonbasicMove_", b.nonbasicMove_);
  o.i("basis.hash", (long long)b.hash);
  o.i("basis.debug_id", b.debug_id);
  o.i("basis.debug_update_count", b.debug_update_count);
  o.str("basis.debug_origin_name", b.debug_origin_name);
}

void dump_ray(Dump& o, const char* k, const HighsRayRecord& r) {
  std::string p(k);
  o.i((p + ".index").c_str(), r.index);
  o.i((p + ".sign").c_str(), r.sign);
  o.vd((p + ".value").c_str(), r.value);
}

// 2: the HSimplex utilities and the simplex structs.
void prog_hsimplex(In7& in, Dump& o, HighsOptions& options, bool dump_every) {
  HighsLp lp;
  Zeroed<SimplexBasis> basis_z;
  SimplexBasis& basis = *basis_z;
  HighsBasis hbasis;
  Zeroed<HighsSimplexInfo> info_z;
  HighsSimplexInfo& info = *info_z;
  HighsScale scale;
  HighsInfo highs_info;
  Zeroed<HighsRayRecord> r1z, r2z;
  HighsRayRecord& r1 = *r1z;
  HighsRayRecord& r2 = *r2z;
  double cost_scale = 0;
  while (in.more()) {
    const int64_t op = in.i();
    o.i("op", op);
    switch (op) {
      case 0:
        lp.num_col_ = in.h();
        lp.num_row_ = in.h();
        lp.col_lower_ = in.vd();
        lp.col_upper_ = in.vd();
        lp.col_cost_ = in.vd();
        break;
      case 1:
        basis.basicIndex_ = in.vi();
        basis.nonbasicFlag_ = in.v8();
        basis.nonbasicMove_ = in.v8();
        break;
      case 2: {
        hbasis.valid = in.i() != 0;
        std::vector<HighsInt> c = in.vi(), r = in.vi();
        hbasis.col_status.clear();
        hbasis.row_status.clear();
        for (HighsInt s : c) hbasis.col_status.push_back(HighsBasisStatus(s));
        for (HighsInt s : r) hbasis.row_status.push_back(HighsBasisStatus(s));
        break;
      }
      case 3:
        appendNonbasicColsToBasis(lp, hbasis, in.h());
        break;
      case 4:
        appendNonbasicColsToBasis(lp, basis, in.h());
        break;
      case 5:
        appendBasicRowsToBasis(lp, hbasis, in.h());
        break;
      case 6:
        appendBasicRowsToBasis(lp, basis, in.h());
        break;
      case 7:
        info.workLower_ = in.vd();
        info.workUpper_ = in.vd();
        info.workDual_ = in.vd();
        info.baseLower_ = in.vd();
        info.baseUpper_ = in.vd();
        info.baseValue_ = in.vd();
        scale.num_col = in.h();
        scale.num_row = in.h();
        scale.cost = in.d();
        scale.col = in.vd();
        scale.row = in.vd();
        break;
      case 8:
        options.primal_feasibility_tolerance = in.d();
        options.dual_feasibility_tolerance = in.d();
        getUnscaledInfeasibilities(options, scale, basis, info, highs_info);
        break;
      case 9:
        highs_info.num_primal_infeasibilities = in.h();
        highs_info.num_dual_infeasibilities = in.h();
        setSolutionStatus(highs_info);
        break;
      case 10:
        options.allowed_cost_scale_factor = in.h();
        scaleSimplexCost(options, lp, cost_scale);
        break;
      case 11:
        unscaleSimplexCost(lp, in.d());
        break;
      case 12:
        o.i("isBasisRightSize", isBasisRightSize(lp, basis));
        break;
      case 13: {
        const HighsInt nc = in.h();
        basis.setup(nc, in.h());
        break;
      }
      case 14:
        basis.clear();
        break;
      case 15: {
        const int64_t kind = in.i();
        if (kind == 0) {
          r1.index = in.h();
          r1.sign = in.h();
          r1.value = in.vd();
        } else if (kind == 1) {
          r2 = r1.getRayRecord();
        } else if (kind == 2) {
          r2.setRayRecord(r1);
        } else {
          r1.clear();
        }
        break;
      }
      case 16: {
        info.dual_phase1_iteration_count = in.h();
        info.dual_phase2_iteration_count = in.h();
        info.primal_phase1_iteration_count = in.h();
        info.primal_phase2_iteration_count = in.h();
        info.primal_bound_swap = in.h();
        info.run_quiet = in.i() != 0;
        const HighsInt it = in.h();
        reportSimplexPhaseIterations(options.log_options, it, info, in.i() != 0);
        break;
      }
    }
    if (dump_every || !in.more()) {
      o.i("lp.num_col_", lp.num_col_);
      o.vd("lp.col_cost_", lp.col_cost_);
      dump_basis(o, basis);
      o.i("hbasis.valid", hbasis.valid);
      o.vi("hbasis.col_status", hbasis.col_status);
      o.vi("hbasis.row_status", hbasis.row_status);
      o.i("hi.num_primal_infeasibilities", highs_info.num_primal_infeasibilities);
      o.d("hi.max_primal_infeasibility", highs_info.max_primal_infeasibility);
      o.d("hi.sum_primal_infeasibilities", highs_info.sum_primal_infeasibilities);
      o.i("hi.num_dual_infeasibilities", highs_info.num_dual_infeasibilities);
      o.d("hi.max_dual_infeasibility", highs_info.max_dual_infeasibility);
      o.d("hi.sum_dual_infeasibilities", highs_info.sum_dual_infeasibilities);
      o.i("hi.primal_solution_status", highs_info.primal_solution_status);
      o.i("hi.dual_solution_status", highs_info.dual_solution_status);
      o.d("cost_scale", cost_scale);
      dump_ray(o, "r1", r1);
      dump_ray(o, "r2", r2);
      o.i("info.iteration_count0", info.iteration_count0);
      o.i("info.dual_phase1_iteration_count0", info.dual_phase1_iteration_count0);
      o.i("info.dual_phase2_iteration_count0", info.dual_phase2_iteration_count0);
      o.i("info.primal_phase1_iteration_count0", info.primal_phase1_iteration_count0);
      o.i("info.primal_phase2_iteration_count0", info.primal_phase2_iteration_count0);
      o.i("info.primal_bound_swap0", info.primal_bound_swap0);
    }
  }
}

// 3: the SimplexTimer clocks.
void prog_timer(Dump& o) {
  HighsTimer timer;
  HighsTimerClock clock;
  clock.timer_pointer_ = &timer;
  SimplexTimer simplex_timer;
  simplex_timer.initialiseSimplexClocks(clock);
  o.vi("clock_", clock.clock_);
  o.i("num_clock", timer.num_clock);
  for (HighsInt k = 0; k < timer.num_clock; k++)
    o.str(("clock_names" + std::to_string(k)).c_str(), timer.clock_names[k]);
}

// ---------------------------------------------------------------------
// Program 4: HEkk (stage 7b)
//
// An HEkk in zero-filled memory and the Highs-side objects that moveLp
// points it at. Operations drive its methods; after each one the HEkk
// state is dumped (dump_ekk), and at the end its factorization and
// analysis as well. The simplex interrupt callback dumps the HEkk state
// at its call: the per-iteration trace of stage 7d.

struct EState {
  HighsOptions* options;
  HighsTimer timer;
  HighsCallback callback{nullptr};
  HighsLp lp;
  HighsLp saved_lp;
  HighsBasis hbasis;
  HighsSolution solution;
  HighsInfo hinfo;
  Zeroed<HEkk> ekk;
  HVector reg[4];
  Dump* o = nullptr;
  int64_t interrupt = 0;
  // The solve operation's interrupt: at this iteration count (0: never).
  int64_t interrupt_at = 0;
  explicit EState(HighsOptions* opt) : options(opt) {
    // HVector's default constructor leaves its scalars unset.
    for (HVector& v : reg) v.setup(0);
  }
};

void ekk_user_callback(const int type, const std::string& message,
                       const HighsCallbackOutput* out, HighsCallbackInput* in,
                       void* data) {
  EState& st = *static_cast<EState*>(data);
  Dump& o = *st.o;
  dump_ekk(o, *st.ekk);
  o.i("cb.type", type);
  o.str("cb.message", message);
  o.i("cb.simplex_iteration_count", out->simplex_iteration_count);
  in->user_interrupt =
      st.interrupt != 0 ||
      (st.interrupt_at > 0 && out->simplex_iteration_count >= st.interrupt_at);
}


SimplexAlgorithm algorithm_of(int64_t v) {
  return v == 1 ? SimplexAlgorithm::kPrimal
                : v == 2 ? SimplexAlgorithm::kDual : SimplexAlgorithm::kNone;
}

HighsStatus status_of(int64_t v) {
  return v < 0 ? HighsStatus::kError
               : v > 0 ? HighsStatus::kWarning : HighsStatus::kOk;
}

void step_simple(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: e.computePrimal(); break;
    case 1: e.computeDual(); break;
    case 2: e.computeSimplexInfeasible(); break;
    case 3: e.computeSimplexPrimalInfeasible(); break;
    case 4: e.computeSimplexDualInfeasible(); break;
    case 5: e.computeSimplexLpDualInfeasible(); break;
    case 6: e.computeDualObjectiveValue(in.h()); break;
    case 7: e.computePrimalObjectiveValue(); break;
    case 8: {
      SimplexAlgorithm a = algorithm_of(in.i());
      e.computeInfeasibilitiesForReporting(a, in.h());
      break;
    }
    case 9: e.zeroBasicDuals(); break;
    case 10: e.initialiseNonbasicValueAndMove(); break;
    case 11: e.setNonbasicMove(); break;
    case 12: e.allocateWorkAndBaseArrays(); break;
    case 13: e.initialiseLpColBound(); break;
    case 14: e.initialiseLpRowBound(); break;
    case 15: e.initialiseLpColCost(); break;
    case 16: e.initialiseLpRowCost(); break;
    case 17:
    case 18: {
      SimplexAlgorithm a = algorithm_of(in.i());
      HighsInt phase = in.h();
      bool perturb = in.i() != 0;
      if (sub == 17)
        e.initialiseCost(a, phase, perturb);
      else
        e.initialiseBound(a, phase, perturb);
      break;
    }
    case 19: e.initialiseSimplexLpRandomVectors(); break;
    case 20: e.initialisePartitionedRowwiseMatrix(); break;
    case 21: e.computeDualSteepestEdgeWeights(in.i() != 0); break;
    case 22: e.resetSyntheticClock(); break;
    case 23: e.invalidatePrimalInfeasibilityRecord(); break;
    case 24: e.invalidatePrimalMaxSumInfeasibilityRecord(); break;
    case 25: e.invalidateDualInfeasibilityRecord(); break;
    case 26: e.invalidateDualMaxSumInfeasibilityRecord(); break;
    case 27: e.setSimplexOptions(); break;
    case 28: e.updateSimplexOptions(); break;
    case 29: e.initialiseControl(); break;
    case 30: o.i("switchToDevex", e.switchToDevex()); break;
    case 31: e.initialiseAnalysis(); break;
    case 32: e.initialiseEkk(); break;
    case 33: e.chooseSimplexStrategyThreads(*st.options, e.info_); break;
    case 34: e.updateStatus(LpAction(in.i())); break;
    case 35: e.clear(); break;
    case 36: e.clearEkkLp(); break;
    case 37: e.clearEkkData(); break;
    case 38: e.clearEkkDualize(); break;
    case 39: e.clearEkkDualEdgeWeightData(); break;
    case 40: e.clearEkkDataInfo(); break;
    case 41: e.clearEkkControlInfo(); break;
    case 42: e.clearEkkNlaInfo(); break;
    case 43: e.clearEkkAllStatus(); break;
    case 44: e.clearEkkDataStatus(); break;
    case 45: e.clearNlaStatus(); break;
    case 46: e.clearNlaInvertStatus(); break;
    case 47: e.clearRayRecords(); break;
    case 48: e.invalidate(); break;
    case 49: e.invalidateBasisMatrix(); break;
    case 50: e.invalidateBasis(); break;
    case 51: e.invalidateBasisArtifacts(); break;
    case 52: e.setNlaPointersForLpAndScale(e.lp_); break;
    case 53: e.initialiseSimplexStats(); break;
    case 54: e.clearBadBasisChangeTabooFlag(); break;
    case 55: {
      // The edge weight arrays as HEkkDual::initialiseInstance and
      // HEkkDual::solve size them.
      const HighsInt num_row = e.lp_.num_row_;
      const HighsInt num_tot = e.lp_.num_col_ + num_row;
      e.dual_edge_weight_.assign(num_row, 1.0);
      e.scattered_dual_edge_weight_.resize(num_tot);
      e.info_.backtracking_basis_edge_weight_.resize(num_tot);
      break;
    }
    case 56: {
      // Members that the solvers set directly.
      switch (in.i()) {
        case 0: e.iteration_count_ = in.h(); break;
        case 1: e.info_.update_count = in.h(); break;
        case 2: e.info_.update_limit = in.h(); break;
        case 3: e.total_synthetic_tick_ = in.d(); break;
        case 4: e.build_synthetic_tick_ = in.d(); break;
        case 5: e.info_.costs_shifted = in.i() != 0; break;
        case 6: e.info_.costs_perturbed = in.i() != 0; break;
        case 7: e.info_.bounds_perturbed = in.i() != 0; break;
        case 8: e.previous_iteration_cycling_detected = in.h(); break;
        case 9: e.status_.has_dual_steepest_edge_weights = in.i() != 0; break;
        case 10: e.status_.has_fresh_invert = in.i() != 0; break;
        case 11: e.info_.allow_cost_perturbation = in.i() != 0; break;
        case 12: e.info_.allow_bound_perturbation = in.i() != 0; break;
        case 13: e.dual_simplex_cleanup_level_ = in.h(); break;
        case 14: e.info_.store_squared_primal_infeasibility = in.i() != 0; break;
        case 15: e.info_.num_primal_infeasibilities = in.h(); break;
        case 16: e.info_.num_dual_infeasibilities = in.h(); break;
        case 17: e.debug_iteration_report_ = in.i() != 0; break;
        case 18: e.debug_solve_report_ = in.i() != 0; break;
        case 19: e.basis_.debug_id = in.h(); break;
        case 20: e.info_.primal_simplex_phase1_cost_perturbation_multiplier = in.d(); break;
        case 21: e.info_.max_primal_infeasibility = in.d(); break;
        case 22: e.info_.sum_primal_infeasibilities = in.d(); break;
        case 23: e.info_.max_dual_infeasibility = in.d(); break;
        case 24: e.info_.sum_dual_infeasibilities = in.d(); break;
        case 25: e.model_status_ = HighsModelStatus(in.i()); break;
        case 26: e.info_.bounds_shifted = in.i() != 0; break;
        case 27: e.status_.has_fresh_rebuild = in.i() != 0; break;
        default: {
          // An entry of a basis or work array.
          const int64_t arr = in.i();
          const HighsInt k = in.h();
          const double v = in.d();
          switch (arr) {
            case 0: e.basis_.nonbasicMove_[k] = (int8_t)v; break;
            case 1: e.basis_.nonbasicFlag_[k] = (int8_t)v; break;
            case 2: e.basis_.basicIndex_[k] = (HighsInt)v; break;
            case 3: e.info_.workValue_[k] = v; break;
            case 4: e.info_.workLower_[k] = v; break;
            case 5: e.info_.workUpper_[k] = v; break;
            case 6: e.info_.workDual_[k] = v; break;
            case 7: e.info_.workCost_[k] = v; break;
            case 8: e.info_.workRange_[k] = v; break;
            case 9: e.info_.workShift_[k] = v; break;
            case 10: e.info_.baseValue_[k] = v; break;
            case 11: e.info_.baseLower_[k] = v; break;
            default: e.dual_edge_weight_[k] = v; break;
          }
          break;
        }
      }
      break;
    }
    case 57: e.flipBound(in.h()); break;
  }
}

void step_reg(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: {
      const int64_t k = in.i();
      st.reg[k].setup(in.h());
      break;
    }
    case 1: {
      HVector& v = st.reg[in.i()];
      v.clear();
      std::vector<HighsInt> index = in.vi();
      std::vector<double> value = in.vd();
      for (size_t x = 0; x < index.size(); x++) {
        v.index[v.count++] = index[x];
        v.array[index[x]] = value[x];
      }
      v.packFlag = in.i() != 0;
      break;
    }
    case 2: {
      HVector& v = st.reg[in.i()];
      e.ftran(v, in.d());
      break;
    }
    case 3: {
      HVector& v = st.reg[in.i()];
      e.btran(v, in.d());
      break;
    }
    case 4: {
      HighsInt col = in.h();
      e.pivotColumnFtran(col, st.reg[in.i()]);
      break;
    }
    case 5: {
      HighsInt row = in.h();
      e.unitBtran(row, st.reg[in.i()]);
      break;
    }
    case 6: e.fullBtran(st.reg[in.i()]); break;
    case 7: {
      bool quad = in.i() != 0;
      HVector& ep = st.reg[in.i()];
      HVector& ap = st.reg[in.i()];
      e.tableauRowPrice(quad, ep, ap, kDebugReportOff);
      break;
    }
    case 8: {
      HVector& col = st.reg[in.i()];
      HVector& row = st.reg[in.i()];
      e.fullPrice(col, row);
      break;
    }
    case 9: break;
    case 10: {
      HighsInt var = in.h();
      o.d("dual", e.computeDualForTableauColumn(var, st.reg[in.i()]));
      break;
    }
    case 11: {
      HVector& v = st.reg[in.i()];
      e.updateBadBasisChange(v, in.d());
      break;
    }
    case 12: {
      HVector& v = st.reg[in.i()];
      HighsInt move_out = in.h();
      HighsInt row_out = in.h();
      o.i("proof", e.proofOfPrimalInfeasibility(v, move_out, row_out));
      break;
    }
    case 13: {
      HighsInt row_out = in.h();
      e.unitBtranIterativeRefinement(row_out, st.reg[in.i()]);
      break;
    }
    case 14: {
      HighsInt row_out = in.h();
      HVector& ep = st.reg[in.i()];
      HVector& res = st.reg[in.i()];
      double norm = -1;
      e.unitBtranResidual(row_out, ep, res, norm);
      o.d("residual_norm", norm);
      break;
    }
    case 15: {
      HighsInt row = in.h();
      o.d("weight", e.computeDualSteepestEdgeWeight(row, st.reg[in.i()]));
      break;
    }
    case 16: {
      HVector& v = st.reg[in.i()];
      e.updateDualDevexWeights(&v, in.d());
      break;
    }
    case 17: {
      HighsInt row_out = in.h();
      HighsInt variable_in = in.h();
      HVector& col = st.reg[in.i()];
      double w = in.d();
      double kai = in.d();
      HVector& dse = st.reg[in.i()];
      e.updateDualSteepestEdgeWeights(row_out, variable_in, &col, w, kai,
                                      dse.array.data());
      break;
    }
  }
  for (int k = 0; k < 4; k++) dump_hvector(o, "reg", st.reg[k]);
}

void step_iteration(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const HighsInt variable_in = in.h();
  HighsInt row_out = in.h();
  const HighsInt move_out = in.h();
  const int64_t edge_mode = in.i();
  const bool update_matrix = in.i() != 0;
  HVector& col_aq = st.reg[0];
  HVector& row_ep = st.reg[1];
  HVector& col_dse = st.reg[2];
  e.pivotColumnFtran(variable_in, col_aq);
  e.unitBtran(row_out, row_ep);
  const double alpha_col = col_aq.array[row_out];
  o.d("alpha_col", alpha_col);
  if (edge_mode == 1) {
    col_dse.copy(&row_ep);
    e.ftran(col_dse, e.info_.row_DSE_density);
    const double w = e.dual_edge_weight_[row_out] / (alpha_col * alpha_col);
    const double kai = -2 / alpha_col;
    e.updateDualSteepestEdgeWeights(row_out, variable_in, &col_aq, w, kai,
                                    col_dse.array.data());
    e.dual_edge_weight_[row_out] = w;
  } else if (edge_mode == 2) {
    const double w =
        std::max(1.0, e.dual_edge_weight_[row_out] / (alpha_col * alpha_col));
    e.updateDualDevexWeights(&col_aq, w);
    e.dual_edge_weight_[row_out] = w;
  }
  const HighsInt variable_out = e.basis_.basicIndex_[row_out];
  e.transformForUpdate(&col_aq, &row_ep, variable_in, &row_out);
  e.updatePivots(variable_in, row_out, move_out);
  e.iteration_count_++;
  HighsInt hint = 0;
  e.updateFactor(&col_aq, &row_ep, &row_out, &hint);
  o.i("hint", hint);
  if (update_matrix) e.updateMatrix(variable_in, variable_out);
  for (int k = 0; k < 3; k++) dump_hvector(o, "reg", st.reg[k]);
}

void step_factor(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: o.i("rank_deficiency", e.computeFactor()); break;
    case 1: o.i("refactor", e.rebuildRefactor(in.h())); break;
    case 2: o.i("nonsingular", e.getNonsingularInverse(in.h())); break;
    case 3: o.i("backtracking", e.getBacktrackingBasis()); break;
    case 4: e.putBacktrackingBasis(); break;
    case 5: e.putIterate(); break;
    case 6: o.i("status", (int)e.getIterate()); break;
    case 7: o.d("solve_error", e.factorSolveError()); break;
    case 8: {
      bool exact = in.i() != 0;
      bool report = in.i() != 0;
      o.d("condition", e.computeBasisCondition(e.lp_, exact, report));
      break;
    }
    case 9: e.handleRankDeficiency(); break;
    case 10: {
      std::string message = in.s();
      o.i("debug", (int)e.debugNlaCheckInvert(message, in.h()));
      break;
    }
    case 11: e.setNlaRefactorInfo(); break;
    case 12: {
      std::vector<HighsInt> basic_index = in.vi();
      e.putBacktrackingBasis(basic_index);
      break;
    }
  }
}

void step_bad_basis(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: {
      HighsInt row_out = in.h();
      HighsInt variable_out = in.h();
      HighsInt variable_in = in.h();
      BadBasisChangeReason reason = BadBasisChangeReason(in.i());
      bool taboo = in.i() != 0;
      o.i("index", e.addBadBasisChange(row_out, variable_out, variable_in,
                                       reason, taboo));
      break;
    }
    case 1: e.clearBadBasisChange(BadBasisChangeReason(in.i())); break;
    case 2: o.i("taboo", e.tabooBadBasisChange()); break;
    case 3:
    case 4: {
      std::vector<double> values = in.vd();
      double overwrite = in.d();
      if (sub == 3)
        e.applyTabooRowOut(values, overwrite);
      else
        e.applyTabooVariableIn(values, overwrite);
      o.vd("applied", values);
      if (sub == 3)
        e.unapplyTabooRowOut(values);
      else
        e.unapplyTabooVariableIn(values);
      o.vd("unapplied", values);
      break;
    }
    case 5: {
      SimplexAlgorithm a = algorithm_of(in.i());
      HighsInt variable_in = in.h();
      HighsInt row_out = in.h();
      o.i("bad", e.isBadBasisChange(a, variable_in, row_out, in.h()));
      break;
    }
  }
}


void step_lp(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: {
      HighsLp lp = e.lp_;
      e.addCols(lp, e.scaled_a_matrix_);
      break;
    }
    case 1: {
      HighsLp lp = e.lp_;
      e.addRows(lp, e.ar_matrix_);
      break;
    }
    case 2: e.deleteCols(HighsIndexCollection()); break;
    case 3: e.deleteRows(HighsIndexCollection()); break;
    case 4: {
      HighsInt n = in.h();
      std::vector<double> cost = in.vd();
      std::vector<double> lower = in.vd();
      std::vector<double> upper = in.vd();
      e.appendColsToVectors(n, cost, lower, upper);
      break;
    }
    case 5: {
      HighsInt n = in.h();
      std::vector<double> lower = in.vd();
      std::vector<double> upper = in.vd();
      e.appendRowsToVectors(n, lower, upper);
      break;
    }
    case 6: e.unscaleSimplex(st.saved_lp); break;
    case 7: dump_solution(o, e.getSolution()); break;
    case 8: {
      HighsLp lp = e.lp_;
      dump_highs_basis(o, e.getHighsBasis(lp));
      break;
    }
    case 9: o.i("status", (int)e.dualize()); break;
    case 10: o.i("logical", e.logicalBasis()); break;
    case 11: {
      HighsInt count = in.h();
      std::vector<double> value = in.vd();
      o.d("scale", e.getValueScale(count, value));
      break;
    }
    case 12: o.d("max", e.getMaxAbsRowValue(in.h())); break;
    case 13: {
      o.i("compatible", e.lpFactorRowCompatible());
      o.i("compatible_with", e.lpFactorRowCompatible(in.h()));
      break;
    }
    case 14: o.str("strategy", e.simplexStrategyToString(in.h())); break;
    case 15: o.str("reason", e.rebuildReason(in.h())); break;
    case 16: o.i("unconstrained", e.isUnconstrainedLp()); break;
    case 17: o.i("scaled", e.getScaledAMatrixPointer() != &e.lp_.a_matrix_); break;
    case 18: e.reportSimplexStats(stdout, in.s()); break;
    case 19: {
      o.i("permute", (int)e.permute());
      o.i("unpermute", (int)e.unpermute());
      break;
    }
    case 20: e.setNlaPointersForTrans(e.lp_); break;
  }
}

void step_misc(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: {
      std::string name = in.s();
      double measure = in.d();
      double alpha_col = in.d();
      double alpha_row = in.d();
      double tolerance = in.d();
      o.i("reinvert", e.reinvertOnNumericalTrouble(name, measure, alpha_col,
                                                   alpha_row, tolerance));
      o.d("measure", measure);
      break;
    }
    case 1: {
      double computed = in.d();
      e.assessDSEWeightError(computed, in.d());
      break;
    }
    case 2: {
      double local = in.d();
      double density = in.d();
      e.updateOperationResultDensity(local, density);
      o.d("density", density);
      break;
    }
    case 3: {
      e.dual_ray_record_.index = in.h();
      e.dual_ray_record_.sign = in.h();
      o.i("proof", e.proofOfPrimalInfeasibility());
      break;
    }
    case 4: {
      // bailout: its state, the callback and the interrupt decision.
      e.solve_bailout_ = in.i() != 0;
      e.iteration_count_ = in.h();
      e.info_.last_callback_iteration_count = in.h();
      const bool install = in.i() != 0;
      st.callback.user_callback =
          install ? HighsCallbackFunctionType(ekk_user_callback) : nullptr;
      st.callback.user_callback_data = install ? &st : nullptr;
      st.callback.active[kCallbackSimplexInterrupt] = in.i() != 0;
      st.interrupt = in.i();
      st.interrupt_at = 0;
      o.i("bailout", e.bailout());
      break;
    }
    case 5: {
      e.model_status_ = HighsModelStatus(in.i());
      e.exit_algorithm_ = algorithm_of(in.i());
      o.i("return", (int)e.returnFromSolve(status_of(in.i())));
      break;
    }
    case 6: o.i("return", (int)e.returnFromEkkSolve(status_of(in.i()))); break;
  }
}


HSet read_hset(In7& in) {
  HSet set;
  const HighsInt size = in.h();
  const HighsInt max_entry = in.h();
  set.setup(size, max_entry);
  for (HighsInt e : in.vi()) set.add(e);
  return set;
}

void dump_reporting(Dump& o, const HEkk& e) {
  o.i("opt.output_flag", e.options_->output_flag);
  o.i("opt.log_dev_level", e.options_->log_dev_level);
  o.i("opt.highs_analysis_level", e.options_->highs_analysis_level);
  o.i("opt.highs_debug_level", e.options_->highs_debug_level);
  o.i("analysis.analyse_simplex_runtime_data",
      e.analysis_.analyse_simplex_runtime_data);
  o.i("analysis.analyse_simplex_time", e.analysis_.analyse_simplex_time);
}

void step_debug(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t sub = in.i();
  o.i("sub", sub);
  switch (sub) {
    case 0: e.debugInitialise(); break;
    case 1: e.debugReportInitialBasis(); break;
    case 2:
      e.timeReporting(in.h());
      dump_reporting(o, e);
      break;
    case 3: {
      HighsInt s = in.h();
      e.debugReporting(s, in.h());
      dump_reporting(o, e);
      break;
    }
    case 4: {
      std::string message = in.s();
      SimplexAlgorithm a = algorithm_of(in.i());
      HighsInt phase = in.h();
      o.i("status", (int)e.debugSimplex(message, a, phase, in.i() != 0));
      break;
    }
    case 5: {
      std::string name = in.s();
      double measure = in.d();
      double col = in.d();
      double row = in.d();
      double tol = in.d();
      e.debugReportReinvertOnNumericalTrouble(name, measure, col, row, tol,
                                              in.i() != 0);
      break;
    }
    case 6: {
      double updated = in.d();
      o.i("status", (int)e.debugUpdatedDual(updated, in.d()));
      break;
    }
    case 7: o.i("status", (int)e.debugRetainedDataOk(e.lp_)); break;
    case 8: o.i("status", (int)e.debugBasisCorrect(&e.lp_)); break;
    case 9: o.i("status", (int)e.debugBasisConsistent()); break;
    case 10: o.i("status", (int)e.debugNonbasicFlagConsistent()); break;
    case 11: o.i("status", (int)e.debugNonbasicMove(&e.lp_)); break;
    case 12: o.i("ok", e.debugNlaScalingOk(e.lp_)); break;
    case 13: {
      SimplexAlgorithm a = algorithm_of(in.i());
      o.i("status", (int)e.debugOkForSolve(a, in.h()));
      break;
    }
    case 14: {
      SimplexAlgorithm a = algorithm_of(in.i());
      o.i("ok", e.debugWorkArraysOk(a, in.h()));
      break;
    }
    case 15: o.i("ok", e.debugOneNonbasicMoveVsWorkArraysOk(in.h())); break;
    case 16: {
      HighsInt num_free_col = in.h();
      HSet set = read_hset(in);
      o.i("status", (int)e.debugNonbasicFreeColumnSet(num_free_col, set));
      break;
    }
    case 17:
    case 18: {
      HighsDebugStatus r =
          sub == 17 ? e.devDebugDualSteepestEdgeWeights(in.s())
                    : e.debugDualSteepestEdgeWeights(in.h());
      o.i("status", (int)r);
      HighsRandom c = e.random_;
      o.i("random", c.integer());
      break;
    }
    case 19: o.i("status", (int)e.debugRowMatrix()); break;
    case 20: o.i("status", (int)e.debugComputeDual(in.i() != 0)); break;
    case 21: {
      std::string message = in.s();
      o.i("status", (int)e.debugSimplexDualInfeasible(message, in.i() != 0));
      break;
    }
    case 22: o.i("ok", e.debugNoShiftsOrPerturbations()); break;
    case 23:
    case 24:
    case 25: {
      HighsInt work_count = in.h();
      std::vector<HighsInt> index = in.vi();
      std::vector<double> value = in.vd();
      std::vector<std::pair<HighsInt, double>> work_data;
      for (size_t k = 0; k < index.size(); k++)
        work_data.push_back(std::make_pair(index[k], value[k]));
      HighsInt num_var = in.h();
      std::vector<double> work_dual = in.vd();
      double select_theta = in.d();
      double remain_theta = in.d();
      bool force = in.i() != 0;
      HighsDebugStatus r;
      if (sub == 23)
        r = debugDualChuzcFailQuad0(*st.options, work_count, work_data,
                                    num_var, work_dual.data(), select_theta,
                                    remain_theta, force);
      else if (sub == 24)
        r = debugDualChuzcFailQuad1(*st.options, work_count, work_data,
                                    num_var, work_dual.data(), select_theta,
                                    force);
      else
        r = debugDualChuzcFailHeap(*st.options, work_count, work_data, num_var,
                                   work_dual.data(), select_theta, force);
      o.i("status", (int)r);
      break;
    }
    case 26:
      o.i("status",
          (int)debugNonbasicFlagConsistent(*st.options, e.lp_, e.basis_));
      break;
  }
}


// 14: HEkk::solve, with the simplex interrupt callback as the trace.
void step_solve(EState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const bool force_phase2 = in.i() != 0;
  const bool install = in.i() != 0;
  st.callback.user_callback =
      install ? HighsCallbackFunctionType(ekk_user_callback) : nullptr;
  st.callback.user_callback_data = install ? &st : nullptr;
  st.callback.active[kCallbackSimplexInterrupt] = in.i() != 0;
  st.interrupt = 0;
  st.interrupt_at = in.i();
  zero_stack();
  const HighsStatus status = e.solve(force_phase2);
  o.i("status", (int)status);
  o.i("model_status", (int)e.model_status_);
}

void prog_ekk(In7& in, Dump& o, HighsOptions& options, bool dump_every) {
  options.timeless_log = true;
  // chooseSimplexStrategyThreads asks the scheduler for its thread count:
  // one thread, the port's serial semantics (R11).
  highs::parallel::initialize_scheduler(1);
  EState st(&options);
  st.o = &o;
  HEkk& e = *st.ekk;
  while (in.more()) {
    const int64_t op = in.i();
    o.i("op", op);
    switch (op) {
      case 0: {
        st.lp = read_lp(in);
        st.saved_lp = st.lp;
        HighsLpSolverObject so(st.lp, st.hbasis, st.solution, st.hinfo, e,
                               st.callback, options, st.timer);
        e.moveLp(so);
        break;
      }
      case 1: set_option(in, options); break;
      case 2: o.i("status", (int)e.setBasis()); break;
      case 3: {
        HighsBasis b;
        b.valid = in.i() != 0;
        for (HighsInt s : in.vi()) b.col_status.push_back(HighsBasisStatus(s));
        for (HighsInt s : in.vi()) b.row_status.push_back(HighsBasisStatus(s));
        o.i("status", (int)e.setBasis(b));
        break;
      }
      case 4:
        o.i("status", (int)e.initialiseSimplexLpBasisAndFactor(in.i() != 0));
        break;
      case 5: e.initialiseForSolve(); break;
      case 6: step_simple(st, in, o); break;
      case 7: step_reg(st, in, o); break;
      case 8: step_iteration(st, in, o); break;
      case 9: step_factor(st, in, o); break;
      case 10: step_bad_basis(st, in, o); break;
      case 11: step_lp(st, in, o); break;
      case 12: step_misc(st, in, o); break;
      case 13: step_debug(st, in, o); break;
      case 14: step_solve(st, in, o); break;
    }
    if (dump_every) dump_ekk(o, e);
  }
  dump_ekk(o, e);
  dump_nla(o, e.simplex_nla_);
  dump_analysis(o, e.analysis_);
}

}  // namespace

extern "C" {

// Runs Phase 7 program `prog`; see oracle5_run for the conventions.
void oracle7_run(int32_t prog, const int64_t* ia, int64_t ni, const double* da,
                 int64_t nd, const char* sa, int64_t ns, int32_t log_dev_level,
                 char** dump, size_t* dump_len, char** log, size_t* log_len,
                 char** out, size_t* out_len) {
  HighsOptions options;
  options.output_flag = true;
  options.log_to_console = false;
  options.log_dev_level = log_dev_level;
  options.log_options.user_log_callback = log_cb7;
  g_log7.clear();
  In7 in;
  in.ia = ia;
  in.ni = ni;
  in.da = da;
  in.nd = nd;
  in.sa = sa;
  in.ns = ns;
  Dump o;
  std::string stdout_text = capture_stdout7([&]() {
    switch (prog) {
      case 1:
        prog_analysis(in, o, options, true);
        break;
      case 2:
        prog_hsimplex(in, o, options, true);
        break;
      case 3:
        prog_timer(o);
        break;
      case 4:
        prog_ekk(in, o, options, true);
        break;
    }
  });
  *dump = to_malloc7(o.s, dump_len);
  *log = to_malloc7(g_log7, log_len);
  *out = to_malloc7(stdout_text, out_len);
}

}  // extern "C"
