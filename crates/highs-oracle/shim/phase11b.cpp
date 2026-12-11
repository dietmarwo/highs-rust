#include "Highs.h"
#include "mip/HighsLpAggregator.h"
#include "mip/HighsCutGeneration.h"
#include "mip/HighsMachineSchedSeparator.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsModkSeparator.h"
#include "mip/HighsPathSeparator.h"
#include "mip/HighsSearch.h"
#include "mip/HighsSeparation.h"
#include "mip/HighsTableauSeparator.h"
#include "mip/HighsTransformedLp.h"
#include "mip/feasibilityjump.hh"
#include "oracle_dump.h"
#include "parallel/HighsParallel.h"

#include <cstdlib>
#include <cstring>

template <typename Table, typename Trigger, typename Implication>
static void addUpperImplication(Table& table,
                                void (Table::*add)(Trigger, HighsInt, Implication),
                                HighsInt binary, HighsInt implied, double bound) {
  Implication implication;
  implication.ub = bound;
  (table.*add)({binary, 1}, implied, implication);
}

extern "C" double oracle11b_improving_limit(bool integer, double incumbent, double offset,
                                           double absolute, double relative) {
  Highs highs;
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.col_cost_ = {2.5, 5.0};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = {4., 4.};
  model.integrality_ = {HighsVarType::kInteger, integer ? HighsVarType::kInteger : HighsVarType::kContinuous};
  model.offset_ = offset;
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 0, 0};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.objectiveFunction.checkIntegrality(data.epsilon);
  return data.computeNewUpperLimit(incumbent, absolute, relative);
}

extern "C" char* oracle11b_feasibility_jump(const char* path, int seed, int mode, std::size_t* size) {
  using namespace external_feasibilityjump;
  Highs highs;
  highs.setOptionValue("output_flag", false);
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    const auto& lp = highs.getLp();
    const double tol = highs.getOptions().mip_feasibility_tolerance;
    FeasibilityJumpSolver fj(highs.getOptions().log_options, seed,
                             highs.getOptions().small_matrix_value, tol);
    std::vector<double> initial(lp.num_col_);
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      const bool integer = lp.integrality_[col] != HighsVarType::kContinuous;
      const double lower = integer ? std::ceil(lp.col_lower_[col] - tol) : lp.col_lower_[col];
      const double upper = integer ? std::floor(lp.col_upper_[col] + tol) : lp.col_upper_[col];
      const double cost = mode == 0 ? 0. : (mode == 1 ? 1. : -1.) * lp.col_cost_[col];
      fj.addVar(integer ? VarType::Integer : VarType::Continuous, lower, upper, cost);
      initial[col] = mode == 2 ? std::max(lower, std::min(upper, 1.))
                               : std::isfinite(lower) ? lower : std::isfinite(upper) ? upper : 0.;
    }
    HighsSparseMatrix matrix;
    matrix.createRowwise(lp.a_matrix_);
    for (HighsInt row = 0; row < lp.num_row_; ++row) {
      auto start = matrix.start_[row];
      auto end = matrix.start_[row + 1];
      std::vector<int> columns(matrix.index_.begin() + start, matrix.index_.begin() + end);
      double* values = matrix.value_.data() + start;
      if (std::isfinite(lp.row_lower_[row]))
        fj.addConstraint(RowType::Gte, lp.row_lower_[row], columns.size(), columns.data(), values, 0);
      if (std::isfinite(lp.row_upper_[row]))
        fj.addConstraint(RowType::Lte, lp.row_upper_[row], columns.size(), columns.data(), values, 0);
    }
    const auto nonzeros = size_t(matrix.numNz());
    fj.solve(initial.data(), [&](FJStatus result) {
      if (result.solution) {
        out.s.clear();
        out.i("effort", result.totalEffort);
        out.vd("point", std::vector<double>(result.solution, result.solution + result.numVars));
        if (mode == 0) return CallbackControlFlow::Terminate;
      }
      return result.totalEffort > (nonzeros << 10) || result.effortSinceLastImprovement > (nonzeros << 8)
                 ? CallbackControlFlow::Terminate : CallbackControlFlow::Continue;
    });
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(std::max<size_t>(1, *size)));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_cut_pool(const char* path, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_pool_age_limit", 7);
  highs.setOptionValue("mip_pool_soft_limit", 4);
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    auto model = highs.getLp();
    HighsCallback callback(&highs);
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.feastol = highs.getOptions().mip_feasibility_tolerance;
    data.epsilon = highs.getOptions().small_matrix_value;
    data.setupDomainPropagation();
    const auto& domain = data.getDomain();
    auto& pool = data.getCutPool();
    const std::deque<HighsCutPool> other_pools;
    auto add = [&](std::vector<HighsInt> columns, std::vector<double> values,
                   double rhs, bool integral, bool conflict) {
      auto cut = pool.addCut(mip, columns.data(), values.data(), columns.size(),
                             rhs, integral, true, false, conflict);
      out.i("added", cut);
      out.vi("sorted_indices", columns);
      out.vd("sorted_values", values);
      if (cut >= 0) {
        out.i("columns_linked", pool.getMatrix().columnsLinked(cut));
        out.i("integral", pool.cutIsIntegral(cut));
      }
    };
    add({2, 0, 1}, {1, 1, 1}, 1, true, false);
    add({1, 2, 0}, {2, 2, 2}, 2, true, false);
    add({0, 1, 2}, {1, 2, 1}, 2, true, false);
    add({9, 8}, {1, 1}, 1, true, false);
    add({0, 5, 6}, {-3, 5, 1}, 1, true, true);
    add({7, 3}, {1, 1}, 1.25, false, false);
    add({8, 2}, {1.5, 2}, 1.5, false, false);
    auto separate = [&](double value, bool release) {
      std::vector<double> point(model.num_col_, value);
      HighsCutSet cuts;
      pool.separate(point, domain, cuts, data.feastol, other_pools, false);
      out.vi("selected", cuts.cutindices);
      out.vi("matrix_start", cuts.ARstart_);
      out.vi("matrix_index", cuts.ARindex_);
      out.vd("matrix_value", cuts.ARvalue_);
      out.vd("upper", cuts.upper_);
      out.i("cuts", pool.getNumCuts());
      out.i("available", pool.getNumAvailableCuts());
      if (release && !cuts.empty()) pool.lpCutRemoved(cuts.cutindices[0], false);
    };
    separate(0.8, true);
    separate(0.9, false);
    separate(0.0, false);
    for (int i = 0; i != 10; ++i) pool.performAging();
    out.i("after_aging", pool.getNumCuts());
    add({6, 3}, {1., 1.}, 1., true, false);
    separate(0.7, false);
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_probing(const char* path, int dual_fixes,
                                    std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    HighsCallback callback(&highs);
    auto model = highs.getLp();
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.feastol = highs.getOptions().mip_feasibility_tolerance;
    data.epsilon = highs.getOptions().small_matrix_value;
    data.setupDomainPropagation();
    data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
    auto& domain = data.getDomain();
    auto& cliques = data.cliquetable;
    auto& implications = data.implications;
    cliques.setMaxEntries(mip.numNonzero());
    domain.propagate();
    cliques.extractCliques(mip);
    domain.propagate();
    cliques.cleanupFixed(domain);
    if (dual_fixes)
      domain.getDualFixProbingPropagation().recomputeLocks();
    for (HighsInt col = 0, count = 0; col < mip.numCol() && count < 10; ++col) {
      if (!domain.isBinary(col) || domain.infeasible()) continue;
      for (int repeat = 0; repeat < 2; ++repeat) {
        HighsInt reductions = 0;
        domain.setDualFixProbingActive(dual_fixes);
        const bool ran = implications.runProbing(col, reductions);
        domain.setDualFixProbingActive(false);
        out.i("column", col);
        out.i("ran", ran);
        out.i("reductions", reductions);
        out.i("n_cliques", cliques.numCliques());
        out.i("n_implications", implications.getNumImplications());
        out.d("down", data.getPseudoCost().getAvgInferencesDown(col));
        out.d("up", data.getPseudoCost().getAvgInferencesUp(col));
        out.vd("lower", domain.col_lower_);
        out.vd("upper", domain.col_upper_);
        for (const auto& substitution : implications.substitutions) {
          out.i("subst", substitution.substcol);
          out.i("stay", substitution.staycol);
          out.d("offset", substitution.offset);
          out.d("scale", substitution.scale);
        }
      }
      ++count;
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_relaxation(const char* path, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    HighsCallback callback(&highs);
    auto model = highs.getLp();
    model.offset_ = 13.;
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    mip.mipdata_->feastol = highs.getOptions().mip_feasibility_tolerance;
    mip.mipdata_->epsilon = highs.getOptions().small_matrix_value;
    mip.mipdata_->setupDomainPropagation();
    auto& domain = mip.mipdata_->getDomain();
    auto& relaxation = mip.mipdata_->getLp();
    relaxation.loadModel();
    auto& lp = relaxation.getLpSolver();
    lp.setOptionValue("threads", 1);
    lp.setOptionValue("solver", "simplex");
    lp.setOptionValue("presolve", "on");
    auto solve = [&](HighsInt limit) {
      lp.setOptionValue("simplex_iteration_limit", limit);
      out.i("call", static_cast<int>(lp.run()));
      out.i("status", static_cast<int>(lp.getModelStatus()));
      out.i("iterations", lp.getInfo().simplex_iteration_count);
      out.i("basis_valid", lp.getBasis().valid);
      out.d("objective", lp.getObjectiveValue());
      const auto& solution = lp.getSolution();
      out.i("point_valid", solution.value_valid);
      out.i("dual_valid", solution.dual_valid);
      if (solution.value_valid) {
        out.vd("column_value", solution.col_value);
        out.vd("row_value", solution.row_value);
      }
      if (solution.dual_valid) {
        out.vd("column_dual", solution.col_dual);
        out.vd("row_dual", solution.row_dual);
      }
      dump_model(out, lp.getModel());
    };
    solve(kHighsIInf);
    lp.setOptionValue("presolve", "off");
    lp.setOptionValue("parallel", "off");
    if (model.num_col_ >= 2 && model.col_upper_[0] > model.col_lower_[0]) {
      domain.changeBound(HighsBoundType::kUpper, 0, model.col_lower_[0],
                         HighsDomain::Reason::unspecified());
      relaxation.flushDomain(domain);
      solve(0);
      solve(kHighsIInf);
    }
    HighsCutSet cuts;
    cuts.cutindices = {3, 5};
    cuts.cutpools = {0, 0};
    cuts.lower_ = {-kHighsInf, -kHighsInf};
    cuts.upper_ = {4.0, model.col_upper_[1] + 1.0};
    cuts.ARstart_ = {0, 2, 3};
    cuts.ARindex_ = {0, 1, 1};
    cuts.ARvalue_ = {1., 1., 1.};
    relaxation.addCuts(cuts);
    solve(kHighsIInf);
    const HighsInt last = lp.getLp().num_row_ - 1;
    lp.deleteRows(last, last);
    solve(kHighsIInf);
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_resolve(const char* path, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    highs::parallel::initialize_scheduler(1);
    HighsTimer timer;
    HighsProfiling profiling;
    profiling.initialize(timer, false);
    HighsCallback callback(&highs);
    auto model = highs.getLp();
    model.offset_ = 13.;
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.setProfiling(&profiling);
    mip.timer_.start();
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.feastol = highs.getOptions().mip_feasibility_tolerance;
    data.epsilon = highs.getOptions().small_matrix_value;
    data.setupDomainPropagation();
    auto& domain = data.getDomain();
    auto& relaxation = data.getLp();
    relaxation.setProfiling(&profiling);
    relaxation.loadModel();
    auto& lp = relaxation.getLpSolver();
    lp.setOptionValue("threads", 1);
    lp.setOptionValue("solver", "simplex");
    lp.setOptionValue("presolve", "on");
    data.uplocks.resize(model.num_col_);
    data.downlocks.resize(model.num_col_);
    for (HighsInt i = 0; i < model.num_col_; ++i) {
      if (!domain.isFixed(i) && mip.isColIntegral(i))
        data.integral_cols.push_back(i);
      for (HighsInt p = model.a_matrix_.start_[i];
           p < model.a_matrix_.start_[i + 1]; ++p) {
        const auto row = model.a_matrix_.index_[p];
        const bool negative = model.a_matrix_.value_[p] < 0;
        if (model.row_lower_[row] != -kHighsInf)
          ++(negative ? data.uplocks : data.downlocks)[i];
        if (model.row_upper_[row] != kHighsInf)
          ++(negative ? data.downlocks : data.uplocks)[i];
      }
    }
    const auto status = relaxation.resolveLp(&domain);
    out.i("status", static_cast<int>(status));
    out.d("objective", relaxation.getObjective());
    out.d("average_iterations", relaxation.getAvgSolveIters());
    for (HighsInt col = 0; col < mip.numCol(); ++col) {
      data.getPseudoCost().addObservation(col, 0.25, 1. + col);
      data.getPseudoCost().addObservation(col, -0.75, 2. + col);
    }
    out.d("best_estimate", relaxation.computeBestEstimate(data.getPseudoCost()));
    out.d("lp_degeneracy", relaxation.computeLPDegneracy(domain));
    for (const auto& fractional : relaxation.getFractionalIntegers()) {
      out.i("fractional_column", fractional.first);
      out.d("fractional_value", fractional.second);
    }
    auto tc = highs::parallel::TaskGroup();
    data.startAnalyticCenterComputation(tc);
    data.finishAnalyticCenterComputation(tc);
    out.i("center_status", static_cast<int>(data.analyticCenterStatus));
    out.vd("center", data.analyticCenter);
    out.vd("domain_lower", domain.col_lower_);
    out.vd("domain_upper", domain.col_upper_);
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_root_proof(int maximize, int infeasible, int presolve, int trivial,
                                    int limit, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", presolve ? "on" : "off");
  highs.setOptionValue("mip_lp_solver", "simplex");
  if (limit == 1 || limit == 5 || limit == 6) highs.setOptionValue("mip_max_nodes", 0);
  if (limit == 2) highs.setOptionValue("mip_max_leaves", 0);
  if (limit == 3) highs.setOptionValue("time_limit", 0.0);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = maximize ? std::vector<double>{3, 5} : std::vector<double>{-3, -5};
  lp.sense_ = maximize ? ObjSense::kMaximize : ObjSense::kMinimize;
  lp.offset_ = 13.;
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1.75};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.setMatrixDimensions();
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  if (trivial) {
    highs.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    lp.row_lower_ = {1.};
    lp.row_upper_ = {kHighsInf};
    if (trivial == 2) lp.col_cost_ = {0., 0.};
    if (trivial >= 3) {
      highs.setOptionValue("mip_detect_symmetry", false);
      highs.setOptionValue("mip_root_presolve_only", true);
      highs.setOptionValue("mip_find_analytic_centre", false);
      highs.setOptionValue("random_seed", HighsInt{17});
      lp.num_row_ = 2;
      const double cost = trivial == 3 ? 1. : 10.;
      lp.col_cost_ = {maximize ? cost : -cost, 0.};
      lp.col_upper_ = {1., 2.};
      lp.row_lower_ = {-kHighsInf, -1.};
      lp.row_upper_ = {0., 1.05};
      lp.integrality_[1] = HighsVarType::kContinuous;
      lp.setMatrixDimensions();
      lp.a_matrix_.start_ = {0, 2, 4};
      lp.a_matrix_.index_ = {0, 1, 0, 1};
      lp.a_matrix_.value_ = {2., 1., -1., 1.};
    }
  }
  if (infeasible) {
    lp.num_row_ = 2;
    lp.row_lower_.push_back(2.);
    lp.row_upper_.push_back(kHighsInf);
    lp.setMatrixDimensions();
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 0, 1};
    lp.a_matrix_.value_ = {1, 1, 1, 1};
  }
  Dump out;
  if (highs.passModel(lp) == HighsStatus::kOk) {
    if (limit >= 4) {
      const bool interrupt = limit != 6;
      highs.setCallback([&out, interrupt](int type, const std::string& message,
                                         const HighsCallbackOutput* data, HighsCallbackInput* input, void*) {
        out.i("callback type", type);
        out.i("check limits", message == "MIP check limits");
        out.i("callback time valid", std::isfinite(data->running_time) && data->running_time >= 0.);
        out.i("callback nodes", data->mip_node_count);
        out.i("callback lp iterations", data->mip_total_lp_iterations);
        out.d("callback objective", data->objective_function_value);
        out.d("callback primal bound", data->mip_primal_bound);
        out.d("callback dual bound", data->mip_dual_bound);
        out.d("callback gap", data->mip_gap);
        input->user_interrupt = interrupt;
      }, nullptr);
      highs.startCallback(kCallbackMipInterrupt);
    }
    const auto status = highs.run();
    out.i("call", static_cast<int>(status));
    out.i("status", static_cast<int>(highs.getModelStatus()));
    const auto& info = highs.getInfo();
    out.i("nodes", info.mip_node_count);
    out.i("pivots", info.simplex_iteration_count);
    out.d("objective", info.objective_function_value);
    out.d("bound", info.mip_dual_bound);
    out.i("gap_nan", std::isnan(info.mip_gap));
    if (!std::isnan(info.mip_gap)) out.d("gap", info.mip_gap);
    out.i("has_point", highs.getSolution().value_valid);
    out.vd("column_value", highs.getSolution().col_value);
    out.vd("row_value", highs.getSolution().row_value);
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_formulation_and_proof(const char* path,
                                                std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  Dump out;
  if (highs.readModel(path) == HighsStatus::kOk) {
    highs::parallel::initialize_scheduler(1);
    HighsTimer timer;
    HighsProfiling profiling;
    profiling.initialize(timer, false);
    HighsCallback callback(&highs);
    auto model = highs.getLp();
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.setProfiling(&profiling);
    mip.timer_.start();
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.feastol = highs.getOptions().mip_feasibility_tolerance;
    data.epsilon = highs.getOptions().small_matrix_value;
    data.setupDomainPropagation();
    data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
    auto& domain = data.getDomain();
    auto& relaxation = data.getLp();
    relaxation.setProfiling(&profiling);
    relaxation.loadModel();
    auto& lp = relaxation.getLpSolver();
    lp.setOptionValue("threads", 1);
    lp.setOptionValue("solver", "simplex");
    lp.setOptionValue("presolve", "off");
    auto proof = [&](bool cutoff) {
      std::vector<HighsInt> columns;
      std::vector<double> values;
      double rhs;
      bool valid = cutoff
          ? relaxation.computeDualProof(domain, -5., columns, values, rhs, false)
          : relaxation.computeDualInfProof(domain, columns, values, rhs);
      out.i("proof", valid);
      if (valid) {
        out.vi("columns", columns);
        out.vd("values", values);
        out.d("rhs", rhs);
      }
    };
    relaxation.run(false);
    proof(true);
    lp.changeColsBounds(0, model.num_col_ - 1, model.col_lower_.data(),
                        model.col_lower_.data());
    relaxation.run(false);
    proof(false);
    auto& cliques = data.cliquetable;
    cliques.setMaxEntries(model.a_matrix_.numNz());
    domain.propagate();
    cliques.extractCliques(mip);
    domain.propagate();
    cliques.cleanupFixed(domain);
    out.i("infeasible", domain.infeasible());
    out.vd("lower", domain.col_lower_);
    out.vd("upper", domain.col_upper_);
    out.i("cliques", cliques.numCliques());
    out.i("entries", cliques.getNumEntries());
    for (HighsInt col = 0; col < model.num_col_; ++col)
      for (HighsInt val : {0, 1})
        out.i("literal_count", cliques.numCliques(col, val));
    for (const auto& substitution : cliques.getSubstitutions()) {
      out.i("substitute", substitution.substcol);
      out.i("replacement", substitution.replace.col);
      out.i("value", substitution.replace.val);
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_search_path(int mode, std::size_t* size) {
  const bool evaluate = mode != 0;
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsLp model;
  model.num_col_ = 3;
  model.num_row_ = 1;
  model.col_cost_ = {1, 2, 0};
  model.col_lower_ = {0, 0, 0};
  model.col_upper_ = {4, 4, 4};
  model.row_lower_ = {evaluate ? 3.0 : 1.0};
  model.row_upper_ = {evaluate ? 10.0 : kHighsInf};
  model.integrality_.assign(3, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 1, 2, 2};
  model.a_matrix_.index_ = {0, 0};
  model.a_matrix_.value_.assign(2, evaluate ? 2.0 : 1.0);
  if (mode == 6) {
    model.num_col_ = 5;
    model.num_row_ = 2;
    model.col_cost_ = {1., 2., 3., 4., 0.125};
    model.col_lower_.assign(5, 0.);
    model.col_upper_.assign(5, 4.);
    model.row_lower_ = {3., 3.};
    model.row_upper_ = {10., 10.};
    model.integrality_.assign(5, HighsVarType::kInteger);
    model.setMatrixDimensions();
    model.a_matrix_.start_ = {0, 1, 2, 3, 4, 4};
    model.a_matrix_.index_ = {0, 0, 1, 1};
    model.a_matrix_.value_.assign(4, 2.);
  }
  HighsCallback callback(&highs);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                     false, 0);
  mip.setProfiling(&profiling);
  mip.improving_solution_file_ = nullptr;
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0, 1, 2};
  data.uplocks = {1, 1, 0};
  data.downlocks = {1, 1, 0};
  if (mode == 6) {
    data.integral_cols = {0, 1, 2, 3, 4};
    data.uplocks = {1, 1, 1, 1, 0};
    data.downlocks = {1, 1, 1, 1, 0};
  }
  data.setupDomainPropagation();
  data.nodequeue.setNumCol(model.num_col_);
  data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
  auto& domain = data.getDomain();
  if (mode >= 4) {
    data.objectiveFunction.setupCliquePartition(domain, data.cliquetable);
    domain.setupObjectivePropagation();
  }
  if (mode == 5 || mode == 6 || mode == 8) data.objectiveFunction.checkIntegrality(data.epsilon);
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  HighsMipWorker worker(mip, &relaxation, &domain, &data.getCutPool(),
                        &data.getConflictPool(), &data.getPseudoCost());
  HighsSearch search(worker, data.getPseudoCost());
  search.setLpRelaxation(&relaxation);
  search.installNode(HighsNodeQueue::OpenNode(
      {{1, model.num_col_ - 1, HighsBoundType::kLower}}, {0}, 0, 0, 4));
  Dump out;
  auto save = [&]() {
    const auto& local = search.getLocalDomain();
    out.i("depth", search.getCurrentDepth());
    out.vd("lower", local.col_lower_);
    out.vd("upper", local.col_upper_);
    std::vector<HighsInt> branches;
    for (const auto& change : local.getReducedDomainChangeStack(branches)) {
      out.i("column", change.column);
      out.i("side", static_cast<int>(change.boundtype));
      out.d("bound", change.boundval);
    }
    out.vi("branchings", branches);
  };
  if (mode == 7) {
    data.optimality_limit = 1.5;
    search.branchDownwards(0, 1, 1.5);
    search.cutoffNode();
    out.i("continues", search.backtrackPlunge());
    out.i("open nodes", worker.processedNodes.size());
    for (auto& entry : worker.processedNodes) {
      auto& node = entry.first;
      out.i("count weight", entry.second);
      out.i("stashed depth", node.depth);
      out.d("stashed lower bound", node.lower_bound);
      data.nodequeue.emplaceNode(std::move(node.domchgstack), std::move(node.branchings),
                                node.lower_bound, node.estimate, node.depth);
    }
    search.installNode(data.nodequeue.popBestBoundNode());
    save();
  } else if (evaluate) {
    search.setHeuristic(true);
    auto visit = [&]() {
      out.i("result", static_cast<int>(search.evaluateNode()));
      out.d("lower_bound", search.getCurrentLowerBound());
      out.d("estimate", search.getCurrentEstimate());
      out.i("pivots", search.getLocalLpIterations());
      out.vd("point", relaxation.getSolution().col_value);
      out.d("inferences", search.getPseudoCost().getAvgInferencesDown(0));
      save();
    };
    if (mode == 6) {
      visit();
      out.i("branch", static_cast<int>(search.branch()));
      out.i("trial pivots", search.getStrongBranchingLpIterations());
      out.i("total pivots", relaxation.getNumLpIterations());
      out.vd("incumbent", data.incumbent);
      out.d("up cost", search.getPseudoCost().getPseudocostUp(0, 1.5));
      out.d("down cost", search.getPseudoCost().getPseudocostDown(0, 1.5));
      out.d("child lower bound", search.getCurrentLowerBound());
      out.vd("point", relaxation.getSolution().col_value);
      save();
    } else if (mode == 5 || mode == 8) {
      search.setMinReliable(0);
      search.getPseudoCost().addObservation(0, 0.5, 2.0);
      search.getPseudoCost().addObservation(0, -0.5, 0.25);
      if (mode == 5) {
        search.solveDepthFirst(16, 16);
      } else {
        do {
          auto result = search.dive(16);
          if (result == HighsSearch::NodeResult::kOpen ||
              result == HighsSearch::NodeResult::kSubOptimal || search.getLocalNodes() >= 16) break;
          ++search.getLocalLeaves();
        } while (search.backtrackPlunge());
        search.stashOpenNodes();
        for (auto& entry : worker.processedNodes) {
          auto& node = entry.first;
          data.nodequeue.emplaceNode(std::move(node.domchgstack), std::move(node.branchings),
                                    node.lower_bound, node.estimate, node.depth);
        }
        out.i("leaves", search.getLocalLeaves());
        out.d("frontier bound", data.nodequeue.getBestLowerBound());
      }
      out.i("nodes", search.getLocalNodes());
      out.i("pivots", search.getLocalLpIterations());
      out.i("frontier remains", search.hasNode());
      out.vd("incumbent", data.incumbent);
      out.d("upper bound", data.upper_bound);
    } else if (mode == 3 || mode == 4) {
      search.setMinReliable(0);
      search.getPseudoCost().addObservation(0, 0.5, 2.0);
      search.getPseudoCost().addObservation(0, -0.5, 0.25);
      out.i("result", static_cast<int>(search.dive(2)));
      out.i("nodes", search.getLocalNodes());
      out.i("pivots", search.getLocalLpIterations());
      out.vd("point", relaxation.getSolution().col_value);
      save();
      if (mode == 4) {
        search.stashOpenNodes();
        out.i("open", worker.processedNodes.size());
        for (auto& entry : worker.processedNodes) {
          auto& node = entry.first;
          out.i("count weight", entry.second);
          out.i("stashed depth", node.depth);
          data.nodequeue.emplaceNode(std::move(node.domchgstack), std::move(node.branchings),
                                    node.lower_bound, node.estimate, node.depth);
        }
        out.d("queue lower bound", data.nodequeue.getBestLowerBound());
        while (!data.nodequeue.empty()) {
          auto node = data.nodequeue.popBestNode();
          out.d("node lower bound", node.lower_bound);
          out.d("node estimate", node.estimate);
          search.installNode(std::move(node));
          save();
          search.cutoffNode();
          search.backtrack(false);
        }
      }
    } else if (mode == 2) {
      visit();
      auto& local = search.getLocalDomain();
      {
        auto playground = relaxation.playground();
        for (const auto& branch : {HighsDomainChange{1., 0, HighsBoundType::kUpper},
                                   HighsDomainChange{2., 0, HighsBoundType::kLower},
                                   HighsDomainChange{5., 0, HighsBoundType::kLower}}) {
          const auto before_changes = local.getDomainChangeStack().size();
          const auto before_pivots = relaxation.getNumLpIterations();
          local.changeBound(branch);
          local.propagate();
          out.i("trial inferences", int64_t(local.getDomainChangeStack().size()) - int64_t(before_changes) - 1);
          if (local.infeasible()) {
            out.i("trial status", static_cast<int>(HighsLpRelaxation::Status::kInfeasible));
            out.d("trial objective", kHighsInf);
            out.vd("trial point", {});
            out.i("trial pivots", 0);
            local.backtrack();
            local.clearChangedCols();
            continue;
          }
          auto status = playground.solveLp(local);
          out.i("trial status", static_cast<int>(status));
          out.d("trial objective", relaxation.getLpSolver().getInfo().objective_function_value);
          out.vd("trial point", relaxation.getSolution().col_value);
          out.i("trial pivots", relaxation.getNumLpIterations() - before_pivots);
          local.backtrack();
          relaxation.flushDomain(local);
        }
      }
      out.i("restored pivots", relaxation.getNumLpIterations());
      out.vd("restored point", relaxation.getSolution().col_value);
      save();
    } else {
      visit();
      search.setMinReliable(0);
      search.getPseudoCost().addObservation(0, 0.5, 2.0);
      search.getPseudoCost().addObservation(0, -0.5, 0.25);
      out.i("branch", static_cast<int>(search.branch()));
      visit();
      search.cutoffNode();
      out.i("sibling", search.backtrack());
      save();
    }
  } else {
    save();
    search.branchDownwards(0, 1, 1.5);
    search.getLocalDomain().changeBound(HighsBoundType::kUpper, 0, 0,
                                       HighsDomain::Reason::unspecified());
    search.getLocalDomain().propagate();
    save();
    search.cutoffNode();
    out.i("sibling", search.backtrack(false));
    save();
    search.cutoffNode();
    out.i("sibling", search.backtrack(false));
    save();
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}
extern "C" char* oracle11b_root_cuts(bool generate, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs.setOptionValue("mip_lp_age_limit", 1);
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.num_row_ = 1;
  model.col_cost_ = {-3., -5.};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = {1., 1.};
  model.row_lower_ = {-kHighsInf};
  model.row_upper_ = {3.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 1, 2};
  model.a_matrix_.index_ = {0, 0};
  model.a_matrix_.value_ = {2., 2.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                     false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0, 1};
  data.rowintegral = {true};
  data.uplocks = {1, 1};
  // Isolate cut replay from root incumbent handling in this operation tape.
  data.downlocks = {1, 1};
  data.setupDomainPropagation();
  data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
  auto& domain = data.getDomain();
  auto& pool = data.getCutPool();
  domain.addCutpool(pool);
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  auto& lp = relaxation.getLpSolver();
  lp.setOptionValue("threads", 1);
  lp.setOptionValue("solver", "simplex");
  lp.setOptionValue("presolve", "on");
  Dump out;
  auto dump = [&]() {
    out.i("status", static_cast<int>(relaxation.getStatus()));
    out.d("objective", relaxation.getObjective());
    out.i("pivots", relaxation.getNumLpIterations());
    out.vd("point", lp.getSolution().col_value);
    out.i("cuts", pool.getNumCuts());
    out.i("available", pool.getNumAvailableCuts());
    out.i("rows", relaxation.numRows());
    for (HighsInt row = 0; row < relaxation.numRows(); ++row) {
      out.d("slack_lower", relaxation.slackLower(row, domain));
      out.d("slack_upper", relaxation.slackUpper(row, domain));
    }
    HighsLpAggregator aggregate(relaxation);
    aggregate.addRow(0, 0.5);
    aggregate.addRow(0, -0.5);
    if (relaxation.numRows() > 1) aggregate.addRow(relaxation.numRows() - 1, 0.25);
    std::vector<HighsInt> columns;
    std::vector<double> values;
    aggregate.getCurrentAggregation(columns, values, true);
    out.vi("aggregation_cols", columns);
    out.vd("aggregation_values", values);
    HighsTransformedLp transformed(relaxation, data.implications, domain);
    for (bool positive : {false, true}) {
      columns = {0, 1, relaxation.numCols() + relaxation.numRows() - 1};
      values = {3., -2., -1.};
      double rhs = 1.25;
      std::vector<double> upper, point;
      bool success = transformed.transform(values, upper, point, columns, rhs, positive);
      out.i("transform", success);
      if (success) {
        out.vi("transformed_columns", columns);
        out.vd("transformed_values", values);
        out.vd("transformed_upper", upper);
        out.vd("transformed_point", point);
        out.d("transformed_rhs", rhs);
        out.i("integers_positive", positive);
        out.i("untransform", transformed.untransform(values, columns, rhs));
        out.vi("restored_columns", columns);
        out.vd("restored_values", values);
        out.d("restored_rhs", rhs);
      }
    }
  };
  const char* step = "initial setup";
  try {
    step = "initial resolve";
    relaxation.resolveLp(&domain);
    dump();
    lp.setOptionValue("presolve", "off");
    lp.setOptionValue("parallel", "off");
    auto add = [&](double first, double second, double rhs, bool finalize) {
      std::vector<HighsInt> columns = {0, 1};
      std::vector<double> values = {first, second};
      step = "pool insertion";
      if (finalize) {
        HighsCutGeneration generation(relaxation, pool);
        if (generate) {
          HighsTransformedLp transform(relaxation, data.implications, domain);
          out.i("finalized", generation.generateCut(transform, columns, values, rhs));
        } else {
          out.i("finalized", generation.finalizeAndAddCut(domain, columns, values, rhs));
        }
      } else {
        pool.addCut(mip, columns.data(), values.data(), 2, rhs, false, false, false, false);
      }
      HighsCutSet cuts;
      step = "selection";
      pool.separate(lp.getSolution().col_value, domain, cuts, data.feastol, data.cutpools);
      out.i("selected", cuts.numCuts());
      step = "install";
      relaxation.addCuts(cuts);
      step = "cut resolve";
      relaxation.resolveLp(&domain);
      step = "cut resolve aging";
      relaxation.performAging(true);
      dump();
    };
    add(1., 2., 2., false);
    add(2., 2., generate ? 3. : 2., true);
    step = "repeated aging";
    for (int i = 0; i != 4; ++i) relaxation.performAging(true);
    dump();
  } catch (const std::exception& e) {
    out.s = std::string("reference failed during ") + step + ": " + e.what() + "\n";
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_typed_integer_cut(int cover_type, std::size_t* size) {
  const bool bounded = cover_type != 0;
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.num_row_ = 1;
  model.col_cost_ = {1., 10.};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = {kHighsInf, 1.};
  model.row_lower_ = {3.};
  model.row_upper_ = {10.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 1, 2};
  model.a_matrix_.index_ = {0, 0};
  model.a_matrix_.value_ = {2., 1.};
  if (bounded) {
    model.num_col_ = 3;
    model.col_cost_ = {-3., -1., 1.};
    model.col_lower_ = {0., 0., 0.};
    model.col_upper_ = {cover_type == 1 ? 1. : 2., 1., 2.};
    model.row_lower_ = {-kHighsInf};
    model.row_upper_ = {5.};
    model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous};
    model.setMatrixDimensions();
    model.a_matrix_.start_ = {0, 1, 2, 3};
    model.a_matrix_.index_ = {0, 0, 0};
    model.a_matrix_.value_ = {4., 3., -1.};
  }
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                     false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0};
  data.continuous_cols = {1};
  data.rowintegral = {false};
  data.uplocks = {1, 1};
  data.downlocks = {1, 1};
  if (bounded) {
    data.integral_cols = {0, 1};
    data.continuous_cols = {2};
    data.uplocks = {1, 1, 0};
    data.downlocks = {0, 0, 1};
  }
  data.setupDomainPropagation();
  data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
  auto& domain = data.getDomain();
  auto& pool = data.getCutPool();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  // Keep the unbounded global coordinates while solving the relaxation.
  relaxation.run(false);
  Dump out;
  HighsTransformedLp transform(relaxation, data.implications, domain);
  HighsCutGeneration generation(relaxation, pool);
  std::vector<HighsInt> columns = {0, 1, 2};
  std::vector<double> values = bounded ? std::vector<double>{4., 3., -1.} : std::vector<double>{-2., -1., 1.};
  double rhs = bounded ? 5. : 0.;
  out.i("accepted", generation.generateCut(transform, columns, values, rhs));
  out.i("count", pool.getNumCuts());
  if (pool.getNumCuts()) {
    out.vi("columns", columns);
    out.vd("coefficients", values);
    out.d("rhs", rhs);
    out.i("integral", pool.cutIsIntegral(0));
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_implication_cut(int cached, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.num_row_ = 1;
  model.col_cost_ = {-1., -1.};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = {1., 2.};
  model.row_lower_ = {-kHighsInf};
  model.row_upper_ = {3.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 1, 2};
  model.a_matrix_.index_ = {0, 0};
  model.a_matrix_.value_ = {2., 1.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0};
  data.continuous_cols = {1};
  data.rowintegral = {false};
  data.uplocks = {1, 1};
  data.downlocks = {1, 1};
  data.setupDomainPropagation();
  auto& domain = data.getDomain();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  relaxation.resolveLp(&domain);
  if (cached)
    addUpperImplication(data.implications, &HighsImplications::addImplication, 0, 1, 1.);
  auto& pool = data.getCutPool();
  for (int round = 0; round < 2; ++round)
    data.implications.separateImpliedBounds(relaxation, relaxation.getSolution().col_value,
                                           pool, data.feastol, domain, cached != 0);
  Dump out;
  out.i("implications", data.implications.getNumImplications());
  out.d("down inferences", data.getPseudoCost().getAvgInferencesDown(0));
  out.d("up inferences", data.getPseudoCost().getAvgInferencesUp(0));
  out.vd("lower", domain.col_lower_);
  out.vd("upper", domain.col_upper_);
  out.i("count", pool.getNumCuts());
  for (HighsInt index = 0; index < pool.getNumCuts(); ++index) {
    HighsInt count;
    const HighsInt* columns;
    const double* values;
    pool.getCut(index, count, columns, values);
    out.vi("columns", std::vector<HighsInt>(columns, columns + count));
    out.vd("coefficients", std::vector<double>(values, values + count));
    out.d("rhs", pool.getRhs()[index]);
    out.i("integral", pool.cutIsIntegral(index));
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_clique_separation(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 5;
  model.col_cost_.assign(5, 0.);
  model.col_lower_.assign(5, 0.);
  model.col_upper_.assign(5, 1.);
  model.integrality_.assign(5, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(6, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.integral_cols = {0, 1, 2, 3, 4};
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.setupDomainPropagation();
  auto& table = data.cliquetable;
  auto& pool = data.getCutPool();
  for (HighsInt first = 0; first < 3; ++first) {
    for (HighsInt second = first + 1; second < 5; ++second) {
      HighsCliqueTable::CliqueVar edge[] = {{first, first != 0}, {second, 1}};
      table.doAddClique(edge, 2);
    }
  }
  Dump out;
  const std::vector<double> points[] = {{0.65, 0.34, 0.34, 0., 0.},
                                        {0.2, 0.6, 0.5, 0., 0.},
                                        {0.2, 0.6, 0.5, 0., 0.}};
  for (const auto& point : points) {
    table.separateCliques(mip, point, pool, data.feastol, table.getRandgen(),
                          table.getNumNeighbourhoodQueries());
    out.i("entries", table.getNumEntries());
    out.i("queries", table.getNumNeighbourhoodQueries());
    out.i("cuts", pool.getNumCuts());
    for (HighsInt index = 0; index < pool.getNumCuts(); ++index) {
      HighsInt count;
      const HighsInt* columns;
      const double* values;
      pool.getCut(index, count, columns, values);
      out.vi("columns", std::vector<HighsInt>(columns, columns + count));
      out.vd("coefficients", std::vector<double>(values, values + count));
      out.d("rhs", pool.getRhs()[index]);
      out.i("integral", pool.cutIsIntegral(index));
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_root_inference_resolve(int tableau, std::size_t* size) {
  Dump out;
  const char* step = "initialization";
  try {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.num_row_ = 2;
  model.col_cost_ = {-1., 0.};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = tableau >= 2 ? std::vector<double>{4., 8.} : std::vector<double>{1., 2.};
  model.row_lower_ = {-kHighsInf, -1.};
  model.row_upper_ = {0., tableau >= 2 ? 8.5 : 2.5};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 2, 4};
  model.a_matrix_.index_ = {0, 1, 0, 1};
  model.a_matrix_.value_ = {2., 1., -1., 1.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0};
  data.continuous_cols = {1};
  data.rowintegral = {false, false};
  data.uplocks = {2, 1};
  data.downlocks = {1, 2};
  data.setupDomainPropagation();
  data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
  auto& domain = data.getDomain();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  step = "initial resolve";
  auto status = relaxation.resolveLp(&domain);
  data.lower_bound = relaxation.getObjective();
  data.total_lp_iterations = relaxation.getNumLpIterations();
  step = "worker setup";
  HighsMipWorker worker(mip, &relaxation, &domain, &data.getCutPool(),
                        &data.getConflictPool(), &data.getPseudoCost());
  out.d("initial objective", relaxation.getObjective());
  out.i("initial pivots", relaxation.getNumLpIterations());
  step = "separation";
  if (tableau == 1) {
    HighsLpAggregator aggregator(relaxation);
    HighsTransformedLp transformed(relaxation, data.implications, domain);
    HighsTableauSeparator separator(mip);
    separator.run(relaxation, aggregator, transformed, data.getCutPool());
    out.i("changes", data.getCutPool().getNumCuts());
  } else if (tableau == 4) {
    HighsLpAggregator aggregator(relaxation);
    HighsTransformedLp transformed(relaxation, data.implications, domain);
    HighsPathSeparator separator(mip);
    separator.run(relaxation, aggregator, transformed, data.getCutPool());
    out.i("changes", data.getCutPool().getNumCuts());
  } else {
    HighsSeparation separation(worker);
    separation.setLpRelaxation(&relaxation);
    if (tableau == 3) {
      HighsInt rounds = 0;
      const auto before = relaxation.getNumLpIterations();
      while (relaxation.scaledOptimal(status) &&
             !relaxation.getFractionalIntegers().empty() && rounds < 4) {
        ++rounds;
        relaxation.setIterationLimit(std::max(10000, int(10 * relaxation.getAvgSolveIters())));
        if (separation.separationRound(domain, status) == 0) break;
      }
      out.i("changes", rounds);
      out.i("separation pivots", relaxation.getNumLpIterations() - before);
    } else {
      out.i("changes", separation.separationRound(domain, status));
    }
  }
  out.i("status", static_cast<int>(status));
  out.d("objective", relaxation.getObjective());
  out.i("pivots", relaxation.getNumLpIterations());
  out.vd("point", relaxation.getSolution().col_value);
  out.vd("lower", domain.col_lower_);
  out.vd("upper", domain.col_upper_);
  auto& pool = data.getCutPool();
  out.i("cuts", pool.getNumCuts());
  for (HighsInt index = 0; index < pool.getNumCuts(); ++index) {
    HighsInt num_columns;
    const HighsInt* columns;
    const double* values;
    pool.getCut(index, num_columns, columns, values);
    out.vi("columns", std::vector<HighsInt>(columns, columns + num_columns));
    out.vd("coefficients", std::vector<double>(values, values + num_columns));
    out.d("rhs", pool.getRhs()[index]);
    out.i("integral", pool.cutIsIntegral(index));
  }
  } catch (const std::exception& e) {
    out.s = std::string("reference failed during ") + step + ": " + e.what();
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_modk_separation(HighsInt n, bool scaled, std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  const double coefficient = scaled ? 0.5 : 1.;
  HighsLp model;
  model.num_col_ = n;
  model.num_row_ = n;
  model.col_cost_.assign(n, 1.);
  model.col_lower_.assign(n, 0.);
  model.col_upper_.assign(n, 1.);
  model.row_lower_.assign(n, coefficient);
  model.row_upper_.assign(n, n * coefficient);
  model.integrality_.assign(n, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0};
  for (HighsInt col = 0; col < n; ++col) {
    for (HighsInt row = 0; row < n; ++row) {
      if (row == col) continue;
      model.a_matrix_.index_.push_back(row);
      model.a_matrix_.value_.push_back(coefficient);
    }
    model.a_matrix_.start_.push_back(model.a_matrix_.index_.size());
  }
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.rowintegral.assign(n, !scaled);
  data.uplocks.assign(n, n - 1);
  data.downlocks.assign(n, n - 1);
  for (HighsInt col = 0; col < n; ++col) data.integral_cols.push_back(col);
  data.setupDomainPropagation();
  data.postSolveStack.initializeIndexMaps(n, n);
  auto& domain = data.getDomain();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  relaxation.resolveLp(&domain);
  HighsLpAggregator aggregator(relaxation);
  HighsTransformedLp transformed(relaxation, data.implications, domain);
  HighsModkSeparator separator(mip);
  auto& pool = data.getCutPool();
  separator.run(relaxation, aggregator, transformed, pool);
  Dump out;
  out.vd("point", relaxation.getSolution().col_value);
  out.i("cuts", pool.getNumCuts());
  for (HighsInt index = 0; index < pool.getNumCuts(); ++index) {
    HighsInt num_columns;
    const HighsInt* columns;
    const double* values;
    pool.getCut(index, num_columns, columns, values);
    out.vi("columns", std::vector<HighsInt>(columns, columns + num_columns));
    out.vd("coefficients", std::vector<double>(values, values + num_columns));
    out.d("rhs", pool.getRhs()[index]);
    out.i("integral", pool.cutIsIntegral(index));
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_machine_separation(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 6;
  model.num_row_ = 6;
  model.col_cost_ = {1., 1., 1., 0., 0., 0.};
  model.col_lower_.assign(6, 0.);
  model.col_upper_ = {10., 10., 10., 1., 1., 1.};
  model.row_lower_ = {2., -9., 3., -9., 3., -8.};
  model.row_upper_.assign(6, kHighsInf);
  model.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous,
                        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 4, 8, 12, 14, 16, 18};
  model.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 4, 5, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  model.a_matrix_.value_ = {1., -1., 1., -1., -1., 1., 1., -1., -1., 1., -1., 1., 10., -10., 10., -10., 10., -10.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.rowintegral.assign(6, false);
  data.uplocks = {2, 2, 2, 1, 1, 1};
  data.downlocks = data.uplocks;
  data.integral_cols = {3, 4, 5};
  data.continuous_cols = {0, 1, 2};
  data.setupDomainPropagation();
  data.postSolveStack.initializeIndexMaps(6, 6);
  auto& domain = data.getDomain();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  relaxation.resolveLp(&domain);
  HighsLpAggregator aggregator(relaxation);
  HighsTransformedLp transformed(relaxation, data.implications, domain);
  HighsMachineSchedSeparator separator(mip);
  auto& pool = data.getCutPool();
  separator.run(relaxation, aggregator, transformed, pool);
  Dump out;
  out.vd("point", relaxation.getSolution().col_value);
  out.i("cuts", pool.getNumCuts());
  for (HighsInt index = 0; index < pool.getNumCuts(); ++index) {
    HighsInt length;
    const HighsInt* columns;
    const double* values;
    pool.getCut(index, length, columns, values);
    out.vi("columns", std::vector<HighsInt>(columns, columns + length));
    out.vd("coefficients", std::vector<double>(values, values + length));
    out.d("rhs", pool.getRhs()[index]);
  }
  separator.run(relaxation, aggregator, transformed, pool);
  out.i("cuts after another call", pool.getNumCuts());
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_root_reduced_costs(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 5;
  model.num_row_ = 1;
  model.col_cost_ = {5., -3., 0., 0.5, 10.};
  model.col_lower_ = {0., -3., 0., 0., 0.};
  model.col_upper_ = {4., 3., 1., kHighsInf, 2.};
  model.row_lower_ = {1.};
  model.row_upper_ = {1.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                       HighsVarType::kInteger, HighsVarType::kInteger,
                       HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 0, 0, 1, 1, 2};
  model.a_matrix_.index_ = {0, 0};
  model.a_matrix_.value_ = {1., 1.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0, 1, 2, 3};
  data.continuous_cols = {4};
  data.rowintegral = {false};
  data.uplocks = {0, 0, 1, 0, 1};
  data.downlocks = {0, 0, 1, 0, 1};
  data.setupDomainPropagation();
  auto& domain = data.getDomain();
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  relaxation.resolveLp(&domain);
  data.lower_bound = relaxation.getObjective();
  data.upper_limit = data.lower_bound + 8.;
  auto& fixing = data.redcostfixing;
  Dump out;
  for (const double gap : {0.001, 2., 8., 20., 100.}) {
    HighsDomain local(domain);
    fixing.propagateRedCost(mip, local, domain, relaxation, data.getConflictPool(),
                            data.getPseudoCost(), data.lower_bound + gap);
    out.vd("local lower", local.col_lower_);
    out.vd("local upper", local.col_upper_);
    out.vi("local changed", local.getChangedCols());
  }
  out.vd("initial dual", relaxation.getSolution().col_dual);
  fixing.addRootRedcost(mip, relaxation.getSolution().col_dual, relaxation.getObjective());
  fixing.addRootRedcost(mip, relaxation.getSolution().col_dual, relaxation.getObjective());
  out.vd("root dual", relaxation.getSolution().col_dual);
  auto bounds = fixing.getLurkingBounds(mip, domain);
  out.i("latent bounds", bounds.size());
  for (const auto& entry : bounds) {
    out.d("threshold", entry.first);
    out.i("column", entry.second.column);
    out.i("lower", entry.second.boundtype == HighsBoundType::kLower);
    out.d("bound", entry.second.boundval);
  }
  fixing.propagateRootRedcost(mip);
  out.vd("lower", domain.col_lower_);
  out.vd("upper", domain.col_upper_);
  out.i("changed", domain.getChangedCols().size());
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_random_rounding(int mixed, HighsInt seed, int mode, std::size_t* size) {
  Dump out;
  try {
    const bool central = mode == 1;
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", 1);
    highs.setOptionValue("mip_lp_solver", "simplex");
    highs.setOptionValue("mip_root_presolve_only", true);
    highs.setOptionValue("random_seed", seed);
    highs::parallel::initialize_scheduler(1);
    HighsTimer timer;
    HighsProfiling profiling;
    profiling.initialize(timer, false);
    HighsCallback callback(&highs);
    HighsLp model;
    model.num_col_ = mixed ? 3 : 2;
    model.num_row_ = 1;
    model.col_cost_ = mixed ? std::vector<double>{-3., -2., 1.} : std::vector<double>{-3., -2.};
    model.col_lower_.assign(model.num_col_, 0.);
    model.col_upper_.assign(model.num_col_, 1.);
    model.row_lower_ = {0.2};
    model.row_upper_ = {central ? 1.25 : 1.5};
    model.integrality_.assign(model.num_col_, HighsVarType::kInteger);
    if (mixed) model.integrality_[2] = HighsVarType::kContinuous;
    model.setMatrixDimensions();
    model.a_matrix_.start_ = mixed ? std::vector<HighsInt>{0, 1, 2, 3} : std::vector<HighsInt>{0, 1, 2};
    model.a_matrix_.index_.assign(model.num_col_, 0);
    model.a_matrix_.value_ = mixed ? std::vector<double>{1., 1., 0.5} : std::vector<double>{1., 1.};
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
    mip.improving_solution_file_ = nullptr;
    mip.setProfiling(&profiling);
    mip.timer_.start();
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.feastol = highs.getOptions().mip_feasibility_tolerance;
    data.epsilon = highs.getOptions().small_matrix_value;
    data.integer_cols = {0, 1};
    data.integral_cols = {0, 1};
    data.numintegercols = 2;
    if (mixed) data.continuous_cols = {2};
    data.rowintegral = {mixed == 0};
    data.uplocks.assign(model.num_col_, 1);
    data.downlocks.assign(model.num_col_, 1);
    data.setupDomainPropagation();
    data.nodequeue.setNumCol(model.num_col_);
    data.postSolveStack.initializeIndexMaps(model.num_row_, model.num_col_);
    data.heuristics.setupIntCols();
    auto& domain = data.getDomain();
    auto& relaxation = data.getLp();
    relaxation.setProfiling(&profiling);
    relaxation.loadModel();
    relaxation.getLpSolver().setOptionValue("presolve", "off");
    relaxation.resolveLp(&domain);
    data.lower_bound = relaxation.getObjective();
    data.firstrootlpiters = relaxation.getNumLpIterations();
    data.firstrootbasis = relaxation.getLpSolver().getBasis();
    data.avgrootlpiters = relaxation.getAvgSolveIters();
    HighsMipWorker worker(mip, &relaxation, &domain, &data.getCutPool(),
                          &data.getConflictPool(), &data.getPseudoCost());
    out.vd("root point", relaxation.getSolution().col_value);
    if (central) {
      highs::parallel::TaskGroup tasks;
      data.firstlpsol = relaxation.getSolution().col_value;
      data.startAnalyticCenterComputation(tasks);
      data.finishAnalyticCenterComputation(tasks);
      out.i("centre status", static_cast<int>(data.analyticCenterStatus));
      out.vd("centre point", data.analyticCenter);
      data.heuristics.centralRounding(worker);
    } else if (mode == 2) {
      data.heuristics.ziRound(worker, relaxation.getSolution().col_value);
    } else if (mode == 3) {
      data.heuristics.feasibilityPump(worker);
      out.i("pump pivots", worker.getHeurLpIterations());
    } else {
      data.heuristics.randomizedRounding(worker, relaxation.getSolution().col_value);
    }
    assert(mode == 3 || worker.getHeurLpIterations() == 0);
    out.vd("candidate", data.incumbent);
    out.d("objective", data.upper_bound);
  } catch (const std::exception& e) {
    out.s = std::string("reference rounding failed: ") + e.what();
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_trivial_heuristics(std::size_t* size) {
  Dump out;
  for (int fixture = 0; fixture < 4; ++fixture) {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", 1);
    highs::parallel::initialize_scheduler(1);
    HighsTimer timer;
    HighsProfiling profiling;
    profiling.initialize(timer, false);
    HighsCallback callback(&highs);
    HighsLp model;
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = fixture == 0 ? std::vector<double>{1., 2.}
        : fixture == 1 ? std::vector<double>{-2., 1.}
                       : std::vector<double>{2., -1.};
    model.col_lower_ = {-2., -1.};
    model.col_upper_ = {3., 4.};
    model.row_lower_ = {-kHighsInf};
    model.row_upper_ = {fixture == 0 ? 99. : -1.};
    model.integrality_ = {HighsVarType::kInteger,
                          fixture == 3 ? HighsVarType::kContinuous
                                       : HighsVarType::kInteger};
    model.setMatrixDimensions();
    model.a_matrix_.start_ = {0, 1, 2};
    model.a_matrix_.index_ = {0, 0};
    model.a_matrix_.value_ = {1., -1.};
    HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                       false, 0);
    mip.improving_solution_file_ = nullptr;
    mip.setProfiling(&profiling);
    mip.timer_.start();
    mip.mipdata_.reset(new HighsMipSolverData(mip));
    auto& data = *mip.mipdata_;
    data.init();
    data.setupDomainPropagation();
    data.integer_cols = fixture == 3 ? std::vector<HighsInt>{0}
                                     : std::vector<HighsInt>{0, 1};
    data.numintegercols = data.integer_cols.size();
    if (fixture == 3) data.continuous_cols = {1};
    try {
      out.i("status", static_cast<int>(data.trivialHeuristics()));
      out.d("bound", data.upper_bound);
      out.vd("incumbent", data.incumbent);
    } catch (const std::exception& e) {
      out.s = std::string("reference failed during trivial heuristics: ") + e.what() + "\n";
      break;
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_variable_bound_selection(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 3;
  model.col_cost_ = {0., 0., 0.};
  model.col_lower_ = {0., 0., 0.};
  model.col_upper_ = {1., 1., 10.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                        HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 0, 0, 0};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                    false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.setupDomainPropagation();
  data.nodequeue.setNumCol(3);
  auto& implications = data.implications;
  implications.addVUB(2, 0, 4., 6.);
  implications.addVUB(2, 1, -4., 10.);
  implications.addVLB(2, 0, 4., 0.);
  implications.addVLB(2, 1, -4., 4.);
  auto& domain = data.getDomain();
  Dump out;
  for (int fixture = 0; fixture < 4; ++fixture) {
    if (fixture == 2) {
      data.nodequeue.emplaceNode({{1., 1, HighsBoundType::kLower}}, {0}, 0., 1., 1);
    }
    if (fixture == 3) {
      domain.changeBound(HighsBoundType::kLower, 0, 1.);
    }
    for (bool upper : {false, true}) {
      HighsSolution point;
      point.col_value = {0.5, 0.5, upper ? 6. : 3.};
      point.col_dual = {1., fixture == 0 ? 1. : -2., 0.};
      double base = upper ? 10. : 0.;
      const auto best = upper ? implications.getBestVub(2, point, base, domain)
                              : implications.getBestVlb(2, point, base, domain);
      out.i("selected", best.first);
      out.d("bound", base);
      if (best.first >= 0) {
        out.d("coefficient", best.second.coef);
        out.d("constant", best.second.constant);
      }
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_variable_bound_transform(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("mip_lp_solver", "simplex");
  highs::parallel::initialize_scheduler(1);
  HighsTimer timer;
  HighsProfiling profiling;
  profiling.initialize(timer, false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.num_row_ = 2;
  model.col_cost_ = {0., 1.};
  model.col_lower_ = {0., 0.};
  model.col_upper_ = {1., 10.};
  model.row_lower_ = {1., 0.};
  model.row_upper_ = {1., kHighsInf};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 2, 3};
  model.a_matrix_.index_ = {0, 1, 1};
  model.a_matrix_.value_ = {2., -4., 1.};
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                     false, 0);
  mip.setProfiling(&profiling);
  mip.timer_.start();
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.integral_cols = {0};
  data.continuous_cols = {1};
  data.rowintegral = {true, false};
  data.setupDomainPropagation();
  data.nodequeue.setNumCol(2);
  data.implications.addVLB(1, 0, 4., 0.);
  auto& relaxation = data.getLp();
  relaxation.setProfiling(&profiling);
  relaxation.loadModel();
  relaxation.getLpSolver().setOptionValue("presolve", "off");
  relaxation.run(false);
  Dump out;
  HighsTransformedLp transform(relaxation, data.implications, data.getDomain());
  for (bool same : {false, true}) {
    for (double coefficient : {-3.0, 3.0}) {
      std::vector<HighsInt> columns = {0, 1};
      std::vector<double> values = {-1., coefficient};
      double rhs = 2.;
      bool positive = true;
      std::vector<double> upper, point;
      out.i("transform", transform.transform(values, upper, point, columns,
                                             rhs, positive, false, same));
      out.vi("columns", columns);
      out.vd("coefficients", values);
      out.vd("upper", upper);
      out.vd("point", point);
      out.d("rhs", rhs);
      out.i("restore", transform.untransform(values, columns, rhs));
      out.vi("restored_columns", columns);
      out.vd("restored_values", values);
      out.d("restored_rhs", rhs);
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}

extern "C" char* oracle11b_conflict_propagation(std::size_t* size) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsLp model;
  model.num_col_ = 3;
  model.col_cost_.assign(3, 0.);
  model.col_lower_.assign(3, 0.);
  model.col_upper_.assign(3, 1.);
  model.integrality_.assign(3, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(4, 0);
  HighsCallback callback(&highs);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = highs.getOptions().mip_feasibility_tolerance;
  data.epsilon = highs.getOptions().small_matrix_value;
  data.setupDomainPropagation();
  auto& domain = data.getDomain();
  auto& pool = data.getConflictPool();
  domain.addCutpool(data.getCutPool());
  domain.addConflictPool(pool);
  const HighsDomainChange triple[] = {{1., 0, HighsBoundType::kLower},
                                     {1., 1, HighsBoundType::kLower},
                                     {1., 2, HighsBoundType::kLower}};
  const HighsDomainChange replacement[] = {{0., 0, HighsBoundType::kUpper},
                                          {1., 2, HighsBoundType::kLower}};
  Dump out;
  auto snapshot = [&]() {
    domain.propagate();
    out.vd("lower", domain.col_lower_);
    out.vd("upper", domain.col_upper_);
    out.i("infeasible", domain.infeasible());
    for (const auto& reason : domain.getDomainChangeReason()) {
      out.i("reason", reason.type);
      out.i("index", reason.index);
    }
  };
  auto branch = [&](HighsInt col) {
    domain.changeBound(HighsBoundType::kLower, col, 1., HighsDomain::Reason::branching());
  };
  pool.addConflictFromOtherPool(triple, 3);
  branch(0);
  snapshot();
  branch(1);
  snapshot();
  domain.backtrack();
  branch(2);
  snapshot();
  domain.backtrack();
  domain.backtrack();
  pool.removeConflict(0);
  pool.addConflictFromOtherPool(replacement, 2);
  branch(2);
  snapshot();
  domain.backtrack();
  pool.removeConflict(0);
  HighsDomain global(domain);
  data.nodequeue.setNumCol(model.num_col_);
  data.integral_cols = {0, 1, 2};
  branch(0);
  branch(1);
  const HighsInt columns[] = {0, 1, 2};
  const double coeffs[] = {4., 2., 2.};
  domain.conflictAnalysis(columns, coeffs, 3, 5., pool, global, data.getPseudoCost());
  out.i("learned conflicts", pool.getNumConflicts());
  for (const auto& range : pool.getConflictRanges()) {
    if (range.first < 0) continue;
    for (HighsInt i = range.first; i < range.second; ++i) {
      const auto& literal = pool.getConflictEntryVector()[i];
      out.i("column", literal.column);
      out.i("lower side", literal.boundtype == HighsBoundType::kLower);
      out.d("bound", literal.boundval);
    }
  }
  *size = out.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, out.s.data(), *size);
  return result;
}
