// Initial-sweep qualification against the unmodified pinned Highs API.
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <functional>
#include <memory>
#include <map>
#include <unordered_map>
#include <vector>

#define private public
#define protected public
#include "Highs.h"
#undef protected
#undef private
#include "oracle_dump.h"
#include "presolve/ICrash.h"

namespace {
void trace(Dump& o, Highs& h) {
  using Stack = presolve::HighsPostsolveStack;
  using Tag = Stack::ReductionType;
  auto& stack = h.presolve_.data_.postSolveStack;
  auto& values = stack.reductionValues;
  std::vector<Stack::Nonzero> scratch;
  for (const auto& entry : stack.reductions) {
    values.setPosition(entry.second);
    std::vector<HighsInt> ids = {static_cast<HighsInt>(entry.first)};
    switch (entry.first) {
      case Tag::kFreeColSubstitution: {
        Stack::FreeColSubstitution r;
        values.pop(scratch);
        values.pop(scratch);
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.col});
        break;
      }
      case Tag::kLinearTransform: {
        Stack::LinearTransform r;
        values.pop(r);
        ids.push_back(r.col);
        break;
      }
      case Tag::kDoubletonEquation: {
        Stack::DoubletonEquation r;
        values.pop(scratch);
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.colSubst, r.col});
        break;
      }
      case Tag::kEqualityRowAddition: {
        Stack::EqualityRowAddition r;
        values.pop(scratch);
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.addedEqRow});
        break;
      }
      case Tag::kEqualityRowAdditions: {
        Stack::EqualityRowAdditions r;
        std::vector<Stack::Nonzero> targets;
        values.pop(targets);
        values.pop(scratch);
        values.pop(r);
        ids.push_back(r.addedEqRow);
        for (const auto& target : targets) ids.push_back(target.index);
        break;
      }
      case Tag::kSingletonRow: {
        Stack::SingletonRow r;
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.col});
        break;
      }
      case Tag::kFixedCol: {
        Stack::FixedCol r;
        values.pop(scratch);
        values.pop(r);
        ids.push_back(r.col);
        break;
      }
      case Tag::kRedundantRow: {
        Stack::RedundantRow r;
        values.pop(r);
        ids.push_back(r.row);
        break;
      }
      case Tag::kImpliedEquation: {
        Stack::ImpliedEquation r;
        values.pop(scratch);
        values.pop(r);
        ids.push_back(r.row);
        break;
      }
      case Tag::kForcingRow: {
        Stack::ForcingRow r;
        values.pop(scratch);
        values.pop(r);
        ids.push_back(r.row);
        break;
      }
      case Tag::kDuplicateRow: {
        Stack::DuplicateRow r;
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.duplicateRow});
        break;
      }
      case Tag::kDuplicateColumn: {
        Stack::DuplicateColumn r;
        values.pop(r);
        ids.insert(ids.end(), {r.col, r.duplicateCol});
        break;
      }
      case Tag::kZeroObjSingletonContinuousCol: {
        Stack::ZeroObjSingletonContinuousCol r;
        values.pop(scratch);
        values.pop(r);
        ids.insert(ids.end(), {r.row, r.col});
        break;
      }
      default:
        break;
    }
    o.vi("reduction", ids);
  }
  values.resetPosition();
}
void setup(Highs& h, int64_t limit, int64_t rules) {
  h.setOptionValue("output_flag", false);
  h.setOptionValue("threads", 1);
  h.setOptionValue("solver", "simplex");
  h.setOptionValue("simplex_strategy", 1);
  h.setOptionValue("presolve", "on");
  h.setOptionValue("presolve_reduction_limit", static_cast<HighsInt>(limit));
  h.setOptionValue("presolve_rule_off", static_cast<HighsInt>(rules));
  h.setOptionValue("presolve_rule_logging", true);
}

void presolved(Dump& o, Highs& h) {
  const auto status = h.getModelPresolveStatus();
  o.i("presolve_status", static_cast<int>(status));
  for (const auto& rule : h.getPresolveLog().rule) {
    o.i("rule_call", rule.call);
    o.i("rule_col_removed", rule.col_removed);
    o.i("rule_row_removed", rule.row_removed);
  }
  if (status != HighsPresolveStatus::kReduced &&
      status != HighsPresolveStatus::kReducedToEmpty &&
      status != HighsPresolveStatus::kNotReduced)
    return;
  const auto& lp = h.getPresolvedLp();
  trace(o, h);
  dump_model(o, h.getPresolvedModel());
  const auto* cols = h.getPresolveOrigColsIndex();
  const auto* rows = h.getPresolveOrigRowsIndex();
  o.vi("cols", lp.num_col_ ? std::vector<HighsInt>(cols, cols + lp.num_col_)
                          : std::vector<HighsInt>());
  o.vi("rows", lp.num_row_ ? std::vector<HighsInt>(rows, rows + lp.num_row_)
                          : std::vector<HighsInt>());
}

void solved(Dump& o, const Highs& h) {
  o.i("status", static_cast<int>(h.getModelStatus()));
  o.i("pivots", h.getInfo().simplex_iteration_count);
  const auto& s = h.getSolution();
  const auto& b = h.getBasis();
  o.i("primal_valid", s.value_valid);
  o.i("dual_valid", s.dual_valid);
  o.i("basis_valid", b.valid);
  if (s.value_valid) {
    o.d("objective", h.getObjectiveValue());
    o.vd("col_value", s.col_value);
    o.vd("row_value", s.row_value);
  }
  if (s.dual_valid) {
    o.vd("col_dual", s.col_dual);
    o.vd("row_dual", s.row_dual);
  }
  if (b.valid) {
    o.vi("col_basis", b.col_status);
    o.vi("row_basis", b.row_status);
  }
}
char* release_dump(const Dump& o, size_t* size) {
  *size = o.s.size();
  auto* result = static_cast<char*>(std::malloc(*size));
  std::memcpy(result, o.s.data(), *size);
  return result;
}
}  // namespace

extern "C" char* oracle9b_mip_snapshot(const char* path, int64_t limit,
                                      bool presolve, size_t* size) {
  Dump out;
  Highs highs;
  setup(highs, limit, 0);
  if (!presolve) highs.setOptionValue("presolve", "off");
  if (highs.readModel(path) != HighsStatus::kError) {
    out.i("presolve", static_cast<int>(highs.presolve()));
    presolved(out, highs);
    if (highs.getModelPresolveStatus() == HighsPresolveStatus::kReducedToEmpty) {
      out.i("postsolve", static_cast<int>(highs.postsolve(HighsSolution{})));
      solved(out, highs);
    }
  }
  return release_dump(out, size);
}

extern "C" char* oracle9b_fourier_motzkin(std::size_t* size) {
  Highs highs;
  const int64_t rules = ((int64_t{1} << kPresolveRuleCount) - 1) ^
                        (int64_t{1} << kPresolveRuleFourierMotzkin);
  setup(highs, 1, rules);
  HighsLp model;
  model.num_col_ = 3;
  model.num_row_ = 2;
  model.col_cost_ = {0., -3., -2.};
  model.col_lower_ = {-kHighsInf, 0., 0.};
  model.col_upper_ = {kHighsInf, 1., 1.};
  model.row_lower_ = {-kHighsInf, 2.25};
  model.row_upper_ = {4.75, kHighsInf};
  model.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                        HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 2, 3, 4};
  model.a_matrix_.index_ = {0, 1, 0, 1};
  model.a_matrix_.value_ = {1., 1., 2.5, -1.};
  highs.passModel(model);
  Dump out;
  out.i("presolve", static_cast<int>(highs.presolve()));
  presolved(out, highs);
  HighsSolution point;
  point.col_value = {1., 0.};
  point.value_valid = true;
  out.i("postsolve", static_cast<int>(highs.postsolve(point)));
  solved(out, highs);
  return release_dump(out, size);
}

extern "C" char* oracle9b_variable_bound_aggregation(bool upper,
                                                   std::size_t* size) {
  Highs highs;
  const int64_t rules = ((int64_t{1} << kPresolveRuleCount) - 1) ^
                        (int64_t{1} << kPresolveRuleEnumeration);
  setup(highs, -1, rules);
  HighsLp model;
  model.num_col_ = 3;
  model.num_row_ = 3;
  model.col_cost_ = {upper ? -1. : 1., -5., -6.};
  model.col_lower_ = {0., 0., 0.};
  model.col_upper_ = {10., 1., 1.};
  model.row_lower_ = {-kHighsInf, upper ? -kHighsInf : 0.,
                      upper ? -kHighsInf : 0.};
  model.row_upper_ = {1., upper ? 10. : kHighsInf, upper ? 10. : kHighsInf};
  model.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                        HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 2, 4, 6};
  model.a_matrix_.index_ = {1, 2, 1, 0, 2, 0};
  model.a_matrix_.value_ = {1., 1., upper ? 3.25 : -3.25, 1.,
                            upper ? 4.125 : -4.125, 1.};
  highs.passModel(model);
  Dump out;
  out.i("presolve", static_cast<int>(highs.presolve()));
  presolved(out, highs);
  HighsSolution point;
  point.col_value = {upper ? 54. : 26., 1., 0.};
  point.value_valid = true;
  out.i("postsolve", static_cast<int>(highs.postsolve(point)));
  solved(out, highs);
  return release_dump(out, size);
}

extern "C" char* oracle9a_lp(const char* path, int64_t limit, int64_t rules,
                            int flags, int rule_test, size_t* size) {
  Dump o;
  Highs h;
  setup(h, limit, rules);
  const bool choose = flags & 1;
  const bool nonbasis = flags & 2;
  const bool off = flags & 4;
  const bool relaxation = flags & 8;
  // With IPM and no crossover, postsolve may still be given a basis:
  // the equation additions only assert that there is none (NDEBUG).
  // The clean-up solve then uses simplex: IPX is not ported.
  const bool basis_postsolve = flags & 16;
  // The port's node reoptimization limits: parallel off as well.
  const bool parallel_off = flags & 32;
  if (choose) h.setOptionValue("presolve", "choose");
  if (off) h.setOptionValue("presolve", "off");
  if (parallel_off) h.setOptionValue("parallel", "off");
  h.setOptionValue("solve_relaxation", relaxation);
  if (nonbasis) {
    h.setOptionValue("solver", "ipm");
    h.setOptionValue("run_crossover", "off");
  }
  h.setOptionValue("presolve_rule_test", static_cast<HighsInt>(rule_test));
  if (h.readModel(path) != HighsStatus::kError) {
    o.i("presolve", static_cast<int>(h.presolve()));
    presolved(o, h);
    if (h.getModelPresolveStatus() == HighsPresolveStatus::kReduced) {
      Highs reduced;
      setup(reduced, limit, rules);
      reduced.setOptionValue("presolve", "off");
      reduced.passModel(h.getPresolvedLp());
      reduced.run();
      if (reduced.getModelStatus() == HighsModelStatus::kOptimal) {
        if (basis_postsolve) h.setOptionValue("solver", "simplex");
        auto call = nonbasis && !basis_postsolve
            ? h.postsolve(reduced.getSolution())
            : h.postsolve(reduced.getSolution(), reduced.getBasis());
        o.i("postsolve", static_cast<int>(call));
        solved(o, h);
      }
    }
    if (!nonbasis) {
      Highs run;
      setup(run, limit, rules);
      if (choose) run.setOptionValue("presolve", "choose");
      if (off) run.setOptionValue("presolve", "off");
      if (parallel_off) run.setOptionValue("parallel", "off");
      run.setOptionValue("solve_relaxation", relaxation);
      run.setOptionValue("presolve_rule_test", static_cast<HighsInt>(rule_test));
      run.passModel(h.getLp());
      o.i("run", static_cast<int>(run.run()));
      const auto& data = run.getRunData();
      o.i("presolved_model_num_col", data.presolved_model_num_col);
      o.i("presolved_model_num_row", data.presolved_model_num_row);
      o.i("presolved_model_num_nz", data.presolved_model_num_nz);
      solved(o, run);
      if (parallel_off && run.getModelStatus() == HighsModelStatus::kOptimal) {
        // Re-solve after a bound edit: the port's node path would keep
        // its factor here.
        const HighsLp& lp = run.getLp();
        const std::vector<double> x = run.getSolution().col_value;
        for (HighsInt j = 0; j < lp.num_col_; j++) {
          const double lower = lp.col_lower_[j];
          if (lower > -kHighsInf && x[j] > lower + 1) {
            o.i("edit_col", static_cast<int>(j));
            run.changeColBounds(j, lower, 0.5 * (x[j] + lower));
            o.i("rerun", static_cast<int>(run.run()));
            solved(o, run);
            break;
          }
        }
      }
    }
  }
  return release_dump(o, size);
}

extern "C" char* oracle9c_icrash(const char* path, int64_t strategy,
                                  int64_t iterations, int64_t minor,
                                  int64_t flags, double weight, size_t* size) {
  Dump o;
  Highs h;
  h.setOptionValue("output_flag", false);
  if (h.readModel(path) != HighsStatus::kError) {
    const auto& opt = h.getOptions();
    const ICrashOptions options{
        (flags & 1) != 0, static_cast<ICrashStrategy>(strategy), weight,
        static_cast<HighsInt>(iterations), static_cast<HighsInt>(minor),
        (flags & 2) != 0, (flags & 4) != 0, opt.log_options};
    ICrashInfo solution{};
    const auto status = callICrash(h.getLp(), options, solution);
    o.i("call", static_cast<int>(status));
    if (status == HighsStatus::kOk) {
      o.i("iterations", solution.num_iterations);
      o.d("lp_objective", solution.final_lp_objective);
      o.d("quadratic_objective", solution.final_quadratic_objective);
      o.d("residual_norm_2", solution.final_residual_norm_2);
      o.d("starting_weight", solution.starting_weight);
      o.d("final_weight", solution.final_weight);
      o.vd("point", solution.x_values);
      for (const auto& d : solution.details) {
        o.i("num", d.num);
        o.d("weight", d.weight);
        o.d("lambda_norm_2", d.lambda_norm_2);
        o.d("lp_objective", d.lp_objective);
        o.d("quadratic_objective", d.quadratic_objective);
        o.d("residual_norm_2", d.residual_norm_2);
      }
    }
  }
  return release_dump(o, size);
}
