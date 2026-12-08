// Oracle shim for Phase 7, stage 7f: the LP solver object (program 5).
// Everything here calls into the reference library itself; the conventions
// are those of phase7.cpp, whose helpers are shared through
// phase7_common.h.
//
// The state is what a Highs object holds for an LP: the incumbent LP, its
// basis, solution and info, the HEkk instance (in zero-filled memory, as
// in program 4), the callback, options, timer, ranging and profiling, and
// the model status. Each operation builds a HighsLpSolverObject over it,
// as Highs does for each call, and calls solveLpSimplex, the functions
// moved from Phase 5, or the Highs-side plumbing that keeps the state one
// that HiGHS can reach (loading a model, setting a basis, changing costs
// or bounds). After each operation the whole state is dumped.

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
// members opened up, as in phase7.cpp.
#define private public
#include "util/HFactor.h"
#include "simplex/HighsSimplexAnalysis.h"
#include "simplex/HSimplexNla.h"
#include "simplex/HEkk.h"
#undef private

#include "lp_data/HighsLpSolverObject.h"
#include "lp_data/HighsRanging.h"
#include "lp_data/HighsSolution.h"
#include "lp_data/HighsSolutionDebug.h"
#include "lp_data/HighsSolve.h"
#include "parallel/HighsParallel.h"
#include "simplex/HApp.h"

#include "oracle_dump.h"
#include "nla_dump.h"
#include "hekk_dump.h"
#include "phase7_common.h"

namespace {

struct LState {
  HighsOptions* options;
  HighsTimer timer;
  HighsCallback callback{nullptr};
  HighsLp lp;
  HighsBasis basis;
  HighsSolution solution;
  HighsInfo info;
  Zeroed<HEkk> ekk;
  HighsRanging ranging;
  HighsProfiling profiling;
  HighsModelStatus model_status = HighsModelStatus::kNotset;
  Dump* o = nullptr;
  // The solve operation's interrupt: at this iteration count (0: never).
  int64_t interrupt_at = 0;
  explicit LState(HighsOptions* opt) : options(opt) {}
};

// The simplex interrupt callback: the per-iteration trace (as program 4's).
void lp_user_callback(const int type, const std::string& message,
                      const HighsCallbackOutput* out, HighsCallbackInput* in,
                      void* data) {
  LState& st = *static_cast<LState*>(data);
  Dump& o = *st.o;
  dump_ekk(o, *st.ekk);
  o.i("cb.type", type);
  o.str("cb.message", message);
  o.i("cb.simplex_iteration_count", out->simplex_iteration_count);
  in->user_interrupt =
      st.interrupt_at > 0 && out->simplex_iteration_count >= st.interrupt_at;
}

void dump_lp(Dump& o, const HighsLp& lp) {
  o.i("inc.num_col_", lp.num_col_);
  o.i("inc.num_row_", lp.num_row_);
  o.vd("inc.col_cost_", lp.col_cost_);
  o.vd("inc.col_lower_", lp.col_lower_);
  o.vd("inc.col_upper_", lp.col_upper_);
  o.vd("inc.row_lower_", lp.row_lower_);
  o.vd("inc.row_upper_", lp.row_upper_);
  dump_matrix(o, "inc.a_matrix_.", lp.a_matrix_);
  o.i("inc.sense_", (int)lp.sense_);
  o.d("inc.offset_", lp.offset_);
  o.str("inc.model_name_", lp.model_name_);
  o.i("inc.col_names_", (long long)lp.col_names_.size());
  o.i("inc.row_names_", (long long)lp.row_names_.size());
  o.i("inc.scale_.strategy", lp.scale_.strategy);
  o.i("inc.scale_.has_scaling", lp.scale_.has_scaling);
  o.i("inc.scale_.num_col", lp.scale_.num_col);
  o.i("inc.scale_.num_row", lp.scale_.num_row);
  o.d("inc.scale_.cost", lp.scale_.cost);
  o.vd("inc.scale_.col", lp.scale_.col);
  o.vd("inc.scale_.row", lp.scale_.row);
  o.i("inc.is_scaled_", lp.is_scaled_);
  o.i("inc.is_moved_", lp.is_moved_);
}

void dump_info(Dump& o, const HighsInfo& info) {
  o.i("info.valid", info.valid);
  for (auto* r : info.records) {
    std::string k = "info." + r->name;
    if (int(r->type) == -1)
      o.i(k.c_str(), (long long)*static_cast<InfoRecordInt64*>(r)->value);
    else if (int(r->type) == 1)
      o.i(k.c_str(), (long long)*static_cast<InfoRecordInt*>(r)->value);
    else
      o.d(k.c_str(), *static_cast<InfoRecordDouble*>(r)->value);
  }
}

void dump_ranging_record(Dump& o, const char* p, const HighsRangingRecord& r) {
  std::string q(p);
  o.vd((q + ".value_").c_str(), r.value_);
  o.vd((q + ".objective_").c_str(), r.objective_);
  o.vi((q + ".in_var_").c_str(), r.in_var_);
  o.vi((q + ".ou_var_").c_str(), r.ou_var_);
}

void dump_ranging(Dump& o, const HighsRanging& r) {
  o.i("ranging.valid", r.valid);
  dump_ranging_record(o, "ranging.col_cost_up", r.col_cost_up);
  dump_ranging_record(o, "ranging.col_cost_dn", r.col_cost_dn);
  dump_ranging_record(o, "ranging.col_bound_up", r.col_bound_up);
  dump_ranging_record(o, "ranging.col_bound_dn", r.col_bound_dn);
  dump_ranging_record(o, "ranging.row_bound_up", r.row_bound_up);
  dump_ranging_record(o, "ranging.row_bound_dn", r.row_bound_dn);
}

void dump_profiling_record(Dump& o, const char* p,
                           const std::vector<HighsProfilingRecord>& v) {
  std::string q(p);
  o.i((q + ".size").c_str(), (long long)v.size());
  for (const HighsProfilingRecord& r : v) {
    o.vi((q + ".num_call").c_str(), r.num_call);
    o.vd((q + ".run_time").c_str(), r.run_time);
    o.vd((q + ".start_time").c_str(), r.start_time);
  }
}

void dump_profiling(Dump& o, const HighsProfiling& p) {
  o.i("profiling.multi_threaded", p.multi_threaded);
  o.i("profiling.sub_solver_", p.sub_solver_);
  o.i("profiling.mip_", p.mip_);
  o.i("profiling.num_profiling_clock_", p.num_profiling_clock_);
  o.vs("profiling.name", p.name);
  o.vi("profiling.submip", p.submip);
  dump_profiling_record(o, "profiling.record", p.record);
  dump_profiling_record(o, "profiling.submip_record", p.submip_record);
  o.i("profiling.initialized", p.initialized);
}

void dump_state(Dump& o, LState& st) {
  o.i("model_status", (int)st.model_status);
  dump_lp(o, st.lp);
  dump_highs_basis(o, st.basis);
  dump_solution(o, st.solution);
  dump_info(o, st.info);
  dump_ranging(o, st.ranging);
  dump_profiling(o, st.profiling);
  dump_ekk(o, *st.ekk);
}

// Highs::invalidateModelStatusSolutionAndInfo (the parts the state holds).
void invalidate_status_solution_info(LState& st) {
  st.model_status = HighsModelStatus::kNotset;
  st.ranging.invalidate();
  st.info.invalidate();
  st.info.primal_solution_status = kSolutionStatusNone;
  st.info.dual_solution_status = kSolutionStatusNone;
  st.info.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
  st.info.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
  st.info.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
  st.info.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
  st.info.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
  st.info.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
  st.solution.invalidate();
}

// Highs::forceHighsSolutionBasisSize.
void force_solution_basis_size(LState& st) {
  const HighsInt num_col = st.lp.num_col_;
  const HighsInt num_row = st.lp.num_row_;
  if (st.solution.col_value.size() < static_cast<size_t>(num_col) ||
      st.solution.row_value.size() < static_cast<size_t>(num_row)) {
    st.solution.value_valid = false;
    st.info.primal_solution_status = kSolutionStatusNone;
  }
  st.solution.col_value.resize(num_col, 0);
  st.solution.row_value.resize(num_row, 0);
  if (st.solution.col_dual.size() < static_cast<size_t>(num_col) ||
      st.solution.row_dual.size() < static_cast<size_t>(num_row)) {
    st.solution.dual_valid = false;
    st.info.dual_solution_status = kSolutionStatusNone;
  }
  st.solution.col_dual.resize(num_col, 0);
  st.solution.row_dual.resize(num_row, 0);
  if (st.basis.col_status.size() != static_cast<size_t>(num_col) ||
      st.basis.row_status.size() != static_cast<size_t>(num_row)) {
    st.basis.valid = false;
    st.basis.useful = false;
    st.info.basis_validity = kBasisValidityInvalid;
  }
  st.basis.col_status.resize(num_col, HighsBasisStatus::kNonbasic);
  st.basis.row_status.resize(num_row, HighsBasisStatus::kBasic);
}

std::vector<HighsBasisStatus> read_statuses(In7& in) {
  std::vector<HighsBasisStatus> v;
  for (HighsInt s : in.vi()) v.push_back(HighsBasisStatus(s));
  return v;
}

// 13: options that program 4 does not set.
void set_option_f(In7& in, HighsOptions& opt) {
  switch (in.i()) {
    case 0: opt.simplex_scale_strategy = in.h(); break;
    case 1: opt.simplex_unscaled_solution_strategy = in.h(); break;
    case 2: opt.simplex_dualize_strategy = in.h(); break;
    case 3: opt.simplex_permute_strategy = in.h(); break;
    case 4: opt.log_dev_level = in.h(); break;
    case 5: opt.objective_target = in.d(); break;
    case 6: opt.simplex_crash_strategy = in.h(); break;
    default: opt.allowed_matrix_scale_factor = in.h(); break;
  }
}

// 14: options that stage 8a's functions read (HighsSolve.cpp).
void set_option_8a(In7& in, HighsOptions& opt) {
  switch (in.i()) {
    case 0: opt.solver = in.s(); break;
    case 1: opt.solver_select_strategy = in.h(); break;
    case 2: opt.solver_select_require_basis = in.i() != 0; break;
    case 3: opt.run_centring = in.i() != 0; break;
    case 4: opt.run_crossover = in.s(); break;
    case 5: opt.hipo_stop_if_no_memory = in.i() != 0; break;
    case 6: opt.solve_relaxation = in.i() != 0; break;
    case 7: opt.mip_feasibility_tolerance = in.d(); break;
    case 8: opt.mip_lp_solver = in.s(); break;
    case 9: opt.mip_ipm_solver = in.s(); break;
    case 10: opt.user_objective_scale = in.h(); break;
    default: opt.user_bound_scale = in.h(); break;
  }
}

// A Hessian (triangular) as op 18 and op 21 read it.
void read_hessian(In7& in, HighsHessian& h) {
  h.dim_ = in.h();
  h.format_ = HessianFormat::kTriangular;
  h.start_ = in.vi();
  h.index_ = in.vi();
  h.value_ = in.vd();
}

#define SOLVER_OBJECT(so, basis)                                          \
  HighsLpSolverObject so(st.lp, basis, st.solution, st.info, *st.ekk,     \
                         st.callback, *st.options, st.timer);             \
  so.setProfiling(&st.profiling);                                         \
  so.model_status_ = st.model_status

void step_lp_solver(LState& st, In7& in, Dump& o) {
  HEkk& e = *st.ekk;
  const int64_t op = in.i();
  o.i("op", op);
  switch (op) {
    case 0: {
      // Highs::passModel: the model and everything derived from it are
      // cleared, and the solution and basis are sized for the new LP.
      st.lp = read_lp(in);
      if (in.i() != 0) {
        for (HighsInt k = 0; k < st.lp.num_col_; k++)
          st.lp.col_names_.push_back("c" + std::to_string(k));
        for (HighsInt k = 0; k < st.lp.num_row_; k++)
          st.lp.row_names_.push_back("r" + std::to_string(k));
      }
      invalidate_status_solution_info(st);
      st.info.basis_validity = kBasisValidityInvalid;
      st.basis.invalidate();
      e.invalidate();
      e.clear();
      force_solution_basis_size(st);
      break;
    }
    case 1: set_option(in, *st.options); break;
    case 2: {
      // A HiGHS basis as it is, then Highs::newHighsBasis.
      st.basis.valid = in.i() != 0;
      st.basis.alien = in.i() != 0;
      st.basis.useful = in.i() != 0;
      st.basis.col_status = read_statuses(in);
      st.basis.row_status = read_statuses(in);
      e.updateStatus(LpAction::kNewBasis);
      break;
    }
    case 3: {
      // Highs::setBasis with an alien basis.
      HighsBasis basis;
      basis.col_status = read_statuses(in);
      basis.row_status = read_statuses(in);
      if (st.lp.num_row_ == 0) {
        for (HighsInt iCol = 0; iCol < st.lp.num_col_; iCol++)
          st.basis.col_status[iCol] =
              basis.col_status[iCol] == HighsBasisStatus::kBasic
                  ? HighsBasisStatus::kNonbasic
                  : basis.col_status[iCol];
        st.basis.alien = false;
      } else {
        if (!isBasisRightSize(st.lp, basis)) {
          o.i("status", -1);
          break;
        }
        HighsBasis modifiable_basis = basis;
        modifiable_basis.was_alien = true;
        zero_stack();
        SOLVER_OBJECT(so, modifiable_basis);
        const HighsStatus status = formSimplexLpBasisAndFactor(so);
        st.model_status = so.model_status_;
        o.i("status", (int)status);
        if (status != HighsStatus::kOk) break;
        st.basis = std::move(modifiable_basis);
      }
      st.basis.valid = true;
      st.basis.useful = true;
      e.updateStatus(LpAction::kNewBasis);
      break;
    }
    case 4: {
      // solveLpSimplex, with the simplex interrupt callback as the trace.
      const bool install = in.i() != 0;
      st.callback.user_callback =
          install ? HighsCallbackFunctionType(lp_user_callback) : nullptr;
      st.callback.user_callback_data = install ? &st : nullptr;
      st.callback.active[kCallbackSimplexInterrupt] = in.i() != 0;
      st.interrupt_at = in.i();
      zero_stack();
      SOLVER_OBJECT(so, st.basis);
      const HighsStatus status = solveLpSimplex(so);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
    case 5: {
      const bool only_from_known_basis = in.i() != 0;
      zero_stack();
      SOLVER_OBJECT(so, st.basis);
      const HighsStatus status =
          formSimplexLpBasisAndFactor(so, only_from_known_basis);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
    case 6: {
      zero_stack();
      SOLVER_OBJECT(so, st.basis);
      accommodateAlienBasis(so);
      st.model_status = so.model_status_;
      break;
    }
    case 7: {
      SOLVER_OBJECT(so, st.basis);
      const HighsStatus status = getRangingData(st.ranging, so);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
    case 8: {
      const std::string message = in.s();
      SOLVER_OBJECT(so, st.basis);
      const HighsDebugStatus status = debugHighsLpSolution(message, so);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
    case 9: {
      SOLVER_OBJECT(so, st.basis);
      resetModelStatusAndHighsInfo(so);
      st.model_status = so.model_status_;
      break;
    }
    case 10: {
      // Highs::changeColsCost: new costs, then the invalidations.
      const std::vector<HighsInt> col = in.vi();
      const std::vector<double> cost = in.vd();
      for (size_t k = 0; k < col.size(); k++) st.lp.col_cost_[col[k]] = cost[k];
      invalidate_status_solution_info(st);
      e.updateStatus(LpAction::kNewCosts);
      break;
    }
    case 11: {
      // Highs::changeColsBounds or changeRowsBounds with bounds of the same
      // kind (setNonbasicStatusInterface changes nothing then).
      const bool columns = in.i() != 0;
      const std::vector<HighsInt> ix = in.vi();
      const std::vector<double> lower = in.vd();
      const std::vector<double> upper = in.vd();
      for (size_t k = 0; k < ix.size(); k++) {
        if (columns) {
          st.lp.col_lower_[ix[k]] = lower[k];
          st.lp.col_upper_[ix[k]] = upper[k];
        } else {
          st.lp.row_lower_[ix[k]] = lower[k];
          st.lp.row_upper_[ix[k]] = upper[k];
        }
      }
      invalidate_status_solution_info(st);
      e.updateStatus(LpAction::kNewBounds);
      break;
    }
    case 12: {
      // Profiling set up again (Highs::resetProfiling, single-threaded).
      const bool sub_solver = in.i() != 0;
      st.profiling.clear();
      st.profiling.multi_threaded = false;
      st.profiling.initialize(st.timer, sub_solver, false);
      break;
    }
    case 13: set_option_f(in, *st.options); break;
    case 14: set_option_8a(in, *st.options); break;
    case 15: {
      // solveLp, with the simplex interrupt callback as the trace (as op 4).
      const std::string message = in.s();
      const bool install = in.i() != 0;
      st.callback.user_callback =
          install ? HighsCallbackFunctionType(lp_user_callback) : nullptr;
      st.callback.user_callback_data = install ? &st : nullptr;
      st.callback.active[kCallbackSimplexInterrupt] = in.i() != 0;
      st.interrupt_at = in.i();
      zero_stack();
      SOLVER_OBJECT(so, st.basis);
      const HighsStatus status = solveLp(so, message);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      o.str("opt.solver", st.options->solver);
      o.i("opt.hipo_stop_if_no_memory", st.options->hipo_stop_if_no_memory);
      break;
    }
    case 16: {
      SOLVER_OBJECT(so, st.basis);
      const HighsStatus status = solveUnconstrainedLp(so);
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
    case 17: {
      const HighsStatus status =
          solveUnconstrainedLp(*st.options, st.lp, st.model_status, st.info,
                               st.solution, st.basis);
      o.i("status", (int)status);
      break;
    }
    case 18: {
      // assessExcessiveObjectiveBoundScaling on a model of its own, with
      // the user scaling of the options (as Highs::userScale sets it up).
      HighsModel model;
      model.lp_ = read_lp(in);
      for (HighsInt v : in.vi()) model.lp_.integrality_.push_back(HighsVarType(v));
      read_hessian(in, model.hessian_);
      HighsUserScaleData data;
      data.user_objective_scale = st.options->user_objective_scale;
      data.user_bound_scale = st.options->user_bound_scale;
      data.suggested_user_objective_scale = 0;
      data.suggested_user_bound_scale = 0;
      assessExcessiveObjectiveBoundScaling(*st.options, model, data);
      o.i("suggested_user_objective_scale", data.suggested_user_objective_scale);
      o.i("suggested_user_bound_scale", data.suggested_user_bound_scale);
      break;
    }
    case 19: {
      // checkOptimality with the state's info, its infeasibility counts and
      // measures overridden if asked, and the state's model status.
      const std::string solver_type = in.s();
      HighsInfo info = st.info;
      if (in.i() != 0) {
        info.num_primal_infeasibilities = in.h();
        info.max_primal_infeasibility = in.d();
        info.sum_primal_infeasibilities = in.d();
        info.num_dual_infeasibilities = in.h();
        info.max_dual_infeasibility = in.d();
        info.sum_dual_infeasibilities = in.d();
        info.num_semi_infeasibilities = in.h();
        info.max_semi_infeasibility = in.d();
        info.sum_semi_infeasibilities = in.d();
      }
      const HighsStatus status =
          checkOptimality(solver_type, *st.options, info, st.model_status);
      o.i("status", (int)status);
      break;
    }
    case 20: {
      const int64_t which = in.i();
      const std::string& option = which == 0   ? kSolverString
                                  : which == 1 ? kMipLpSolverString
                                               : kMipIpmSolverString;
      o.i("use_hipo", useHipo(*st.options, option, st.lp, in.i() != 0));
      break;
    }
    case 21: {
      // solveQp on the incumbent LP with a Hessian of its own.
      HighsModel model;
      model.lp_ = st.lp;
      read_hessian(in, model.hessian_);
      HighsQpSolverObject so(model, st.basis, st.solution, st.info, st.callback,
                             *st.options, st.timer);
      so.setProfiling(&st.profiling);
      so.model_status_ = st.model_status;
      const HighsStatus status = solveQp(so, "QP");
      st.model_status = so.model_status_;
      o.i("status", (int)status);
      break;
    }
  }
}

#undef SOLVER_OBJECT

void prog_lp_solver(In7& in, Dump& o, HighsOptions& options) {
  options.timeless_log = true;
  // One thread, the port's serial semantics (R11).
  highs::parallel::initialize_scheduler(1);
  LState st(&options);
  st.o = &o;
  // Highs::initializeSingleThreadedProfiling.
  st.profiling.multi_threaded = false;
  st.profiling.initialize(st.timer, options.log_dev_level > 0, false);
  while (in.more()) {
    step_lp_solver(st, in, o);
    dump_state(o, st);
  }
  dump_nla(o, st.ekk->simplex_nla_);
}

}  // namespace

extern "C" {

// Runs Phase 7 program 5 (stage 7f); see oracle7_run for the conventions.
void oracle7f_run(int32_t prog, const int64_t* ia, int64_t ni,
                  const double* da, int64_t nd, const char* sa, int64_t ns,
                  int32_t log_dev_level, char** dump, size_t* dump_len,
                  char** log, size_t* log_len, char** out, size_t* out_len) {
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
    if (prog == 5) prog_lp_solver(in, o, options);
  });
  *dump = to_malloc7(o.s, dump_len);
  *log = to_malloc7(g_log7, log_len);
  *out = to_malloc7(stdout_text, out_len);
}

}  // extern "C"
