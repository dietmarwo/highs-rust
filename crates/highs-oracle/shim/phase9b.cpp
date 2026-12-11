// Test plumbing for HighsHashTree operations used by MIP presolve.
#include <cstdint>
#include <vector>

#include "presolve/HighsPostsolveStack.h"
#include "util/HighsHashTree.h"

namespace {
using Words = std::vector<std::uint64_t>;

struct Operation {
  HighsInt kind;
  HighsInt which;
  HighsInt first;
  HighsInt second;
  HighsInt value;
};

void dump_key(HighsInt key, Words& words) { words.push_back(key); }

void dump_key(const std::pair<HighsInt, HighsInt>& key, Words& words) {
  words.push_back(key.first);
  words.push_back(key.second);
}

template <typename Key, typename MakeKey>
std::size_t run(const Operation* ops, std::size_t len, std::uint64_t* out,
                std::size_t capacity, MakeKey make_key) {
  HighsHashTree<Key, HighsInt> trees[2];
  Words words;
  for (std::size_t i = 0; i < len; ++i) {
    const Operation& op = ops[i];
    auto& tree = trees[op.which];
    auto& other = trees[1 - op.which];
    Key key = make_key(op);
    switch (op.kind) {
      case 0:
        words.push_back(tree.insert(key, op.value));
        break;
      case 1:
        tree.erase(key);
        break;
      case 2: {
        const auto update = tree.insert_or_get(key, op.value);
        words.push_back(update.second);
        if (!update.second) *update.first = op.value;
        break;
      }
      case 3: {
        HighsInt* p = tree.find(key);
        words.push_back(p != nullptr);
        if (p) *p = op.value;
        break;
      }
      case 4:
        tree.clear();
        break;
      case 5:
        tree = other;
        break;
    }
    words.push_back(tree.empty());
    const HighsInt* value = tree.find(key);
    words.push_back(value != nullptr);
    if (value) words.push_back(*value);
    const auto* common = tree.find_common(other);
    words.push_back(common != nullptr);
    if (common) {
      dump_key(common->key(), words);
      words.push_back(common->value());
    }
    std::size_t next = words.size();
    words.push_back(0);
    tree.for_each([&](const Key& k, HighsInt v) {
      ++words[next];
      dump_key(k, words);
      words.push_back(v);
    });
    tree.for_each([&](const Key& k, HighsInt v) {
      dump_key(k, words);
      words.push_back(v);
      return v % 3 == 0;
    });
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}
}  // namespace

extern "C" std::size_t phase9b_hash_tree(const Operation* ops, std::size_t len,
                                         bool pair_keys, std::uint64_t* out,
                                         std::size_t capacity) {
  if (pair_keys)
    return run<std::pair<HighsInt, HighsInt>>(
        ops, len, out, capacity,
        [](const Operation& op) { return std::make_pair(op.first, op.second); });
  return run<HighsInt>(ops, len, out, capacity,
                      [](const Operation& op) { return op.first; });
}

namespace {
struct Substitution {
  HighsInt subst, stay;
  double scale, offset;
};
}  // namespace

extern "C" void phase9b_postsolve_substitutions(
    const Substitution* reductions, std::size_t nreductions, double* values,
    HighsInt ncols) {
  presolve::HighsPostsolveStack stack;
  stack.initializeIndexMaps(0, ncols);
  for (std::size_t i = 0; i < nreductions; ++i) {
    const auto& r = reductions[i];
    stack.doubletonEquation(
        -1, r.subst, r.stay, 1.0, -r.scale, r.offset, -kHighsInf, kHighsInf,
        0.0, false, false, presolve::HighsPostsolveStack::RowType::kEq,
        HighsEmptySlice());
  }
  HighsOptions options;
  HighsSolution solution;
  HighsBasis basis;
  solution.value_valid = true;
  solution.dual_valid = false;
  basis.valid = false;
  solution.col_value.assign(values, values + ncols);
  stack.undo(options, solution, basis);
  std::copy(solution.col_value.begin(), solution.col_value.end(), values);
}

#include "Highs.h"
#include <cstring>

namespace {
void mip_prefix_double(Words& words, double x) {
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  words.push_back(bits);
}
}  // namespace

extern "C" std::size_t phase9b_mip_prefix(int kind, HighsInt limit,
                                           std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  const bool scaling_only = kind == 8 || kind == 9;
  highs.setOptionValue("presolve", scaling_only ? "off" : "on");
  highs.setOptionValue("presolve_reduction_limit", limit);
  HighsLp model;
  model.num_col_ = 3;
  model.num_row_ = 2;
  model.sense_ = kind == 1 ? ObjSense::kMaximize : ObjSense::kMinimize;
  model.offset_ = .25;
  model.col_cost_ = {2, -3, .5};
  model.col_lower_ = {kind == 2 ? .1 : .01, -10., 4.};
  model.col_upper_ = {kind == 2 ? .2 : 5.99, 10., 4.};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                        HighsVarType::kInteger};
  model.row_lower_ = {-kHighsInf, -2.};
  model.row_upper_ = {-4.1, 6.};
  model.setMatrixDimensions();
  model.a_matrix_.start_ = {0, 1, 2, 2};
  model.a_matrix_.index_ = {0, 1};
  model.a_matrix_.value_ = {-2, 2};
  if (kind == 3) {
    model.col_lower_ = {0, 0, 4};
    model.col_upper_ = {1, .25, 4};
    model.row_upper_[0] = -1.5;
    model.a_matrix_.start_ = {0, 1, 3, 3};
    model.a_matrix_.index_ = {0, 0, 1};
    model.a_matrix_.value_ = {-2, 1, 2};
  }
  if (kind == 4) {
    // An untouched integer column with fractional bounds: a reduction
    // limit of one publishes its rounded domain.
    model.num_col_ = 4;
    model.col_cost_.push_back(0);
    model.col_lower_.push_back(.4);
    model.col_upper_.push_back(7.6);
    model.integrality_.push_back(HighsVarType::kInteger);
    model.a_matrix_.start_.push_back(2);
  }
  if (kind >= 5 && kind <= 7) {
    model.num_col_ = 2;
    model.num_row_ = 1;
    model.col_cost_ = {1., 2.};
    model.col_lower_ = {0., 0.};
    model.col_upper_ = {5., 5.};
    model.integrality_.resize(2);
    if (kind != 5) model.integrality_[1] = HighsVarType::kInteger;
    model.row_lower_ = {kind == 7 ? 3. : 8.};
    model.row_upper_ = model.row_lower_;
    model.setMatrixDimensions();
    model.a_matrix_.start_ = {0, 1, 2};
    model.a_matrix_.index_ = {0, 0};
    model.a_matrix_.value_ = {2., kind == 5 ? 3. : 4.};
  }
  if (scaling_only) {
    model.num_col_ = 4;
    model.col_cost_ = {0., 0., 0., 0.};
    model.col_lower_ = {0., 0., 0., 0.};
    model.col_upper_ = {5., 5., 5., 5.};
    model.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                          HighsVarType::kContinuous, HighsVarType::kContinuous};
    model.row_lower_ = {-2., -10.};
    model.row_upper_ = {kHighsInf, 6.};
    model.setMatrixDimensions();
    model.a_matrix_.start_ = {0, 1, 3, 5, 6};
    model.a_matrix_.index_ = {0, 1, 0, 0, 1, 1};
    model.a_matrix_.value_ = {kind == 9 ? 2e-9 : 1., 4., 8., 1., 0.25, 2.};
  }
  if (kind == 10) {
    model.col_cost_ = {1., 1., 1.};
    model.col_lower_ = {0., 0., 0.};
    model.col_upper_ = {20., 20., 20.};
    model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                          HighsVarType::kContinuous};
    model.row_lower_ = {-kHighsInf, -kHighsInf};
    model.row_upper_ = {5.2, 1.};
    model.a_matrix_.start_ = {0, 1, 2, 3};
    model.a_matrix_.index_ = {0, 0, 1};
    model.a_matrix_.value_ = {2., 4., 1.};
  }
  highs.passModel(model);
  Words words;
  words.push_back(static_cast<HighsInt>(highs.presolve()));
  auto status = highs.getModelPresolveStatus();
  words.push_back(static_cast<HighsInt>(status));
  if (status == HighsPresolveStatus::kReduced ||
      status == HighsPresolveStatus::kReducedToEmpty) {
    const auto& lp = highs.getPresolvedLp();
    words.push_back(lp.num_col_);
    words.push_back(lp.num_row_);
    mip_prefix_double(words, lp.offset_);
    for (const auto& v : {lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_,
                         lp.row_upper_, lp.a_matrix_.value_}) {
      words.push_back(v.size());
      for (double x : v) mip_prefix_double(words, x);
    }
    for (const auto& v : {lp.a_matrix_.start_, lp.a_matrix_.index_}) {
      words.push_back(v.size());
      for (HighsInt x : v) words.push_back(x);
    }
    words.push_back(lp.num_col_);
    for (HighsInt j = 0; j < lp.num_col_; ++j)
      words.push_back(highs.getPresolveOrigColsIndex()[j]);
    words.push_back(lp.num_row_);
    for (HighsInt i = 0; i < lp.num_row_; ++i)
      words.push_back(highs.getPresolveOrigRowsIndex()[i]);
    for (auto v : lp.integrality_) words.push_back(static_cast<HighsInt>(v));
    if (scaling_only) {
      HighsSolution scaled;
      scaled.value_valid = true;
      scaled.col_value = {1., 1., 0.125, 0.25};
      words.push_back(static_cast<HighsInt>(highs.postsolve(scaled)));
      const auto& solution = highs.getSolution();
      words.push_back(solution.value_valid);
      for (double x : solution.col_value) mip_prefix_double(words, x);
      for (double x : solution.row_value) mip_prefix_double(words, x);
    } else if (status == HighsPresolveStatus::kReducedToEmpty) {
      HighsSolution empty;
      words.push_back(static_cast<HighsInt>(highs.postsolve(empty)));
      words.push_back(static_cast<HighsInt>(highs.getModelStatus()));
      const auto& solution = highs.getSolution();
      words.push_back(solution.value_valid);
      for (double x : solution.col_value) mip_prefix_double(words, x);
      for (double x : solution.row_value) mip_prefix_double(words, x);
      mip_prefix_double(words, highs.getInfo().objective_function_value);

      Highs cold;
      cold.setOptionValue("output_flag", false);
      cold.setOptionValue("threads", 1);
      cold.setOptionValue("presolve", "on");
      cold.setOptionValue("presolve_reduction_limit", limit);
      cold.passModel(model);
      words.push_back(static_cast<HighsInt>(cold.run()));
      words.push_back(static_cast<HighsInt>(cold.getModelStatus()));
      const auto& info = cold.getInfo();
      const auto& candidate = cold.getSolution();
      words.push_back(candidate.value_valid);
      for (double x : candidate.col_value) mip_prefix_double(words, x);
      for (double x : candidate.row_value) mip_prefix_double(words, x);
      mip_prefix_double(words, info.objective_function_value);
      mip_prefix_double(words, info.mip_dual_bound);
      mip_prefix_double(words, info.mip_gap);
      words.push_back(info.mip_node_count);
      words.push_back(info.simplex_iteration_count);
      // The whole info record, the dual and basis flags.
      words.push_back(static_cast<std::int64_t>(info.valid));
      words.push_back(static_cast<std::int64_t>(info.simplex_iteration_count));
      words.push_back(static_cast<std::int64_t>(info.ipm_iteration_count));
      words.push_back(static_cast<std::int64_t>(info.crossover_iteration_count));
      words.push_back(static_cast<std::int64_t>(info.pdlp_iteration_count));
      words.push_back(static_cast<std::int64_t>(info.qp_iteration_count));
      words.push_back(static_cast<std::int64_t>(info.primal_solution_status));
      words.push_back(static_cast<std::int64_t>(info.dual_solution_status));
      words.push_back(static_cast<std::int64_t>(info.basis_validity));
      words.push_back(static_cast<std::int64_t>(info.centring_status));
      words.push_back(static_cast<std::int64_t>(info.mip_node_count));
      words.push_back(static_cast<std::int64_t>(info.num_primal_infeasibilities));
      words.push_back(static_cast<std::int64_t>(info.num_semi_infeasibilities));
      words.push_back(static_cast<std::int64_t>(info.num_dual_infeasibilities));
      words.push_back(static_cast<std::int64_t>(info.num_relative_primal_infeasibilities));
      words.push_back(static_cast<std::int64_t>(info.num_relative_dual_infeasibilities));
      words.push_back(static_cast<std::int64_t>(info.num_primal_residual_errors));
      words.push_back(static_cast<std::int64_t>(info.num_dual_residual_errors));
      words.push_back(static_cast<std::int64_t>(info.num_relative_primal_residual_errors));
      words.push_back(static_cast<std::int64_t>(info.num_relative_dual_residual_errors));
      words.push_back(static_cast<std::int64_t>(info.num_complementarity_violations));
      mip_prefix_double(words, info.objective_function_value);
      mip_prefix_double(words, info.mip_dual_bound);
      mip_prefix_double(words, info.mip_gap);
      mip_prefix_double(words, info.max_integrality_violation);
      mip_prefix_double(words, info.max_primal_infeasibility);
      mip_prefix_double(words, info.sum_primal_infeasibilities);
      mip_prefix_double(words, info.max_semi_infeasibility);
      mip_prefix_double(words, info.sum_semi_infeasibilities);
      mip_prefix_double(words, info.max_dual_infeasibility);
      mip_prefix_double(words, info.sum_dual_infeasibilities);
      mip_prefix_double(words, info.max_relative_primal_infeasibility);
      mip_prefix_double(words, info.max_relative_dual_infeasibility);
      mip_prefix_double(words, info.max_primal_residual_error);
      mip_prefix_double(words, info.max_dual_residual_error);
      mip_prefix_double(words, info.max_relative_primal_residual_error);
      mip_prefix_double(words, info.max_relative_dual_residual_error);
      mip_prefix_double(words, info.max_complementarity_violation);
      mip_prefix_double(words, info.primal_dual_objective_error);
      // (primal_dual_integral integrates the gap over wall-clock time)
      words.push_back(candidate.dual_valid);
      words.push_back(cold.getBasis().valid);
    }
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase9b_compact_maps(std::uint64_t* out,
                                             std::size_t capacity) {
  using Stack = presolve::HighsPostsolveStack;
  Stack stack;
  stack.initializeIndexMaps(6, 8);
  stack.setRowType(2, Stack::OrigRowType::kCut);
  stack.setRowType(4, Stack::OrigRowType::kAppended);
  Words tape;
  for (int step = 0; step < 2; ++step) {
    if (step == 0)
      stack.compressIndexMaps({0, -1, 1, -1, 2, 3}, {0, 1, -1, 2, -1, 3, 4, 5});
    else
      stack.compressIndexMaps({-1, 0, 1, -1}, {-1, 0, 1, -1, 2, 3});
    const auto& rows = stack.getOrigRowIndex();
    const auto& cols = stack.getOrigColIndex();
    tape.insert(tape.end(), rows.begin(), rows.end());
    tape.insert(tape.end(), cols.begin(), cols.end());
    for (std::size_t i = 0; i < rows.size(); ++i)
      tape.push_back(stack.isCutRow(i) ? 1 : (stack.isAppendedRow(i) ? 2 : 0));
    for (std::size_t j = 0; j < cols.size(); ++j)
      tape.push_back(stack.isColLinearlyTransformable(j));
  }
  if (capacity >= tape.size()) std::copy(tape.begin(), tape.end(), out);
  return tape.size();
}
