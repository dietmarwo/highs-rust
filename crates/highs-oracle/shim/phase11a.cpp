// Test plumbing for the MIP data structures in pinned HiGHS.
#include "mip/HighsDomainChange.h"
#include "mip/HighsDynamicRowMatrix.h"
#include <array>
#include "Highs.h"
#include "mip/HighsGFkSolve.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsNodeQueue.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using Words = std::vector<std::uint64_t>;

std::uint64_t bits(double value) {
  std::uint64_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

struct MatrixOp {
  HighsInt kind;
  HighsInt arg;
  HighsInt len;
  HighsInt columns[4];
  double values[4];
};

void dump(const HighsDynamicRowMatrix& matrix, HighsInt ncols, Words& words) {
  words.push_back(matrix.getNumRows());
  words.push_back(matrix.getNumDelRows());
  words.push_back(matrix.nonzeroCapacity());
  for (HighsInt row = 0; row < matrix.getNumRows(); ++row) {
    words.push_back(matrix.columnsLinked(row));
    words.push_back(matrix.getRowStart(row));
    words.push_back(matrix.getRowEnd(row));
  }
  for (std::size_t i = 0; i < matrix.nonzeroCapacity(); ++i) {
    words.push_back(matrix.getARindex()[i]);
    words.push_back(bits(matrix.getARvalue()[i]));
  }
  for (HighsInt col = 0; col < ncols; ++col) {
    for (bool positive : {true, false}) {
      for (bool first_only : {false, true}) {
        std::size_t next = words.size();
        words.push_back(0);
        auto entry = [&](HighsInt row, double value) {
          ++words[next];
          words.push_back(row);
          words.push_back(bits(value));
          return !first_only;
        };
        if (positive)
          matrix.forEachPositiveColumnEntry(col, entry);
        else
          matrix.forEachNegativeColumnEntry(col, entry);
      }
    }
  }
}
} // namespace

extern "C" std::size_t phase11a_rows(HighsInt ncols, const MatrixOp* ops,
                                     std::size_t len, std::uint64_t* out,
                                     std::size_t capacity) {
  HighsDynamicRowMatrix matrix(ncols);
  Words words;
  for (std::size_t i = 0; i < len; ++i) {
    MatrixOp op = ops[i];
    switch (op.kind) {
      case 0:
        words.push_back(matrix.addRow(op.columns, op.values, op.len, op.arg));
        break;
      case 1:
        matrix.unlinkColumns(op.arg);
        break;
      case 2:
        matrix.removeRow(op.arg);
        break;
    }
    dump(matrix, ncols, words);
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" unsigned phase11a_bound_cmp(HighsInt a_col, HighsInt a_type, double a,
                                       HighsInt b_col, HighsInt b_type, double b) {
  const HighsDomainChange x{a, a_col, static_cast<HighsBoundType>(a_type)};
  const HighsDomainChange y{b, b_col, static_cast<HighsBoundType>(b_type)};
  return unsigned(x < y) | (unsigned(x == y) << 1) | (unsigned(x != y) << 2);
}

namespace {
template <unsigned K, int NumRhs>
std::size_t gfk_run(HighsInt nrow, HighsInt ncol, const std::int64_t* values,
                    const HighsInt* index, const HighsInt* start,
                    const std::int64_t* rhs, std::uint64_t* out,
                    std::size_t capacity) {
  const HighsInt nnz = start[ncol];
  const std::vector<std::int64_t> avalue(values, values + nnz);
  const std::vector<HighsInt> aindex(index, index + nnz);
  const std::vector<HighsInt> astart(start, start + ncol + 1);
  HighsGFkSolve solver;
  solver.fromCSC<K, NumRhs>(avalue, aindex, astart, nrow);
  Words words;
  words.push_back(solver.numNonzeros());
  for (HighsInt row = 0; row < nrow; ++row) {
    for (int i = 0; i < NumRhs; ++i)
      solver.setRhs<K, NumRhs>(row, rhs[row * NumRhs + i], i);
    for (HighsInt col = 0; col < ncol; ++col)
      words.push_back(solver.findNonzero(row, col));
  }
  solver.solve<K, NumRhs>([&](const std::vector<HighsGFkSolve::SolutionEntry>& s, int i) {
    words.push_back(i);
    words.push_back(s.size());
    for (const auto& entry : s) {
      words.push_back(entry.index);
      words.push_back(entry.weight);
    }
  });
  words.push_back(solver.numNonzeros());
  for (std::size_t i = 0; i < solver.getAvalue().size(); ++i) {
    words.push_back(solver.getArow()[i]);
    words.push_back(solver.getAcol()[i]);
    words.push_back(solver.getAvalue()[i]);
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}
} // namespace

extern "C" std::size_t phase11a_gfk(
    unsigned k, unsigned nrhs, HighsInt nrow, HighsInt ncol,
    const std::int64_t* values, const HighsInt* index, const HighsInt* start,
    const std::int64_t* rhs, std::uint64_t* out, std::size_t capacity) {
  switch (k) {
    case 2:
      if (nrhs == 1) return gfk_run<2, 1>(nrow, ncol, values, index, start, rhs, out, capacity);
      return gfk_run<2, 3>(nrow, ncol, values, index, start, rhs, out, capacity);
    case 3:
      return gfk_run<3, 3>(nrow, ncol, values, index, start, rhs, out, capacity);
    case 5:
      return gfk_run<5, 3>(nrow, ncol, values, index, start, rhs, out, capacity);
    case 7:
      return gfk_run<7, 3>(nrow, ncol, values, index, start, rhs, out, capacity);
  }
  return 0;
}

extern "C" std::size_t phase11a_propagate_row(
    HighsInt ncol, const double* lower, const double* upper,
    const std::uint8_t* integrality, HighsInt size, const HighsInt* index,
    const double* value, double row_lower, double row_upper, double feastol,
    double epsilon, std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = ncol;
  model.col_cost_.resize(ncol);
  model.col_lower_.assign(lower, lower + ncol);
  model.col_upper_.assign(upper, upper + ncol);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(ncol + 1, 0);
  for (HighsInt i = 0; i < ncol; ++i)
    model.integrality_.push_back(static_cast<HighsVarType>(integrality[i]));
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  mip.mipdata_->feastol = feastol;
  mip.mipdata_->epsilon = epsilon;
  const HighsDomain domain(mip);
  Words words;
  std::vector<HighsDomainChange> changes(size);
  for (bool hi : {true, false}) {
    HighsInt infinite;
    HighsCDouble activity;
    HighsInt count;
    if (hi) {
      domain.computeMinActivity(0, size, index, value, infinite, activity);
      count = domain.propagateRowUpper(index, value, size, row_upper,
                                       activity, infinite, changes.data());
    } else {
      domain.computeMaxActivity(0, size, index, value, infinite, activity);
      count = domain.propagateRowLower(index, value, size, row_lower,
                                       activity, infinite, changes.data());
    }
    words.push_back(infinite);
    words.push_back(bits(double(activity)));
    words.push_back(count);
    for (HighsInt i = 0; i < count; ++i) {
      words.push_back(changes[i].column);
      words.push_back(static_cast<HighsInt>(changes[i].boundtype));
      words.push_back(bits(changes[i].boundval));
    }
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
struct BoundOp {
  HighsInt kind;
  HighsInt column;
  HighsInt bound_type;
  HighsInt reason;
  HighsInt reason_index;
  double value;
};

void dump_change(const HighsDomainChange& change, Words& words) {
  words.push_back(change.column);
  words.push_back(static_cast<HighsInt>(change.boundtype));
  words.push_back(bits(change.boundval));
}
} // namespace

extern "C" std::size_t phase11a_bound_history(
    HighsInt ncol, const double* lower, const double* upper,
    const std::uint8_t* integrality, double feastol, const BoundOp* ops,
    std::size_t len, std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = ncol;
  model.col_cost_.resize(ncol);
  model.col_lower_.assign(lower, lower + ncol);
  model.col_upper_.assign(upper, upper + ncol);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(ncol + 1, 0);
  for (HighsInt i = 0; i < ncol; ++i)
    model.integrality_.push_back(static_cast<HighsVarType>(integrality[i]));
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  mip.mipdata_->feastol = feastol;
  HighsDomain domain(mip);
  Words words;
  for (std::size_t i = 0; i < len; ++i) {
    const BoundOp& op = ops[i];
    switch (op.kind) {
      case 0:
        domain.changeBound(static_cast<HighsBoundType>(op.bound_type), op.column,
                           op.value, {op.reason, op.reason_index});
        break;
      case 1:
        dump_change(domain.backtrack(), words);
        break;
      case 2:
        domain.backtrackToGlobal();
        break;
      case 3:
        domain.clearChangedCols(domain.getChangedCols().empty()
                                    ? 0
                                    : domain.getChangedCols().size() / 2);
        break;
      case 4:
        domain.removeContinuousChangedCols();
        break;
      case 5:
        domain.markInfeasible({op.reason, op.reason_index});
        break;
    }
    words.push_back(domain.infeasible());
    const auto& changes = domain.getDomainChangeStack();
    const auto& previous = domain.getPreviousBounds();
    const auto& reasons = domain.getDomainChangeReason();
    words.push_back(changes.size());
    for (std::size_t j = 0; j < changes.size(); ++j) {
      dump_change(changes[j], words);
      words.push_back(bits(previous[j].first));
      words.push_back(previous[j].second);
      words.push_back(reasons[j].type);
      words.push_back(reasons[j].index);
    }
    for (const auto* cols : {&domain.getBranchingPositions(),
                            &domain.getChangedCols()}) {
      words.push_back(cols->size());
      words.insert(words.end(), cols->begin(), cols->end());
    }
    for (HighsInt col = 0; col < ncol; ++col) {
      words.push_back(bits(domain.col_lower_[col]));
      words.push_back(bits(domain.col_upper_[col]));
      for (HighsInt query : {HighsInt(-1), domain.getNumDomainChanges() / 2,
                             domain.getNumDomainChanges()}) {
        HighsInt pos;
        words.push_back(bits(domain.getColLowerPos(col, query, pos)));
        words.push_back(pos);
        words.push_back(bits(domain.getColUpperPos(col, query, pos)));
        words.push_back(pos);
      }
    }
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
struct PseudocostOp {
  HighsInt kind;
  HighsInt col;
  HighsInt count;
  HighsInt branch_and_worker;
  double delta;
  double objective;
};

void dump_pseudocost(const HighsPseudocost& cost, HighsInt ncol, Words& words) {
  words.push_back(cost.getMinReliable());
  words.push_back(bits(cost.getAvgPseudocost()));
  for (HighsInt col = 0; col < ncol; ++col) {
    words.push_back(cost.getNumObservations(col));
    words.push_back(cost.isReliable(col));
    for (bool up : {true, false}) {
      words.push_back(up ? cost.getNumObservationsUp(col) : cost.getNumObservationsDown(col));
      words.push_back(up ? cost.isReliableUp(col) : cost.isReliableDown(col));
      words.push_back(bits(up ? cost.getConflictScoreUp(col) : cost.getConflictScoreDown(col)));
      words.push_back(bits(up ? cost.getAvgInferencesUp(col) : cost.getAvgInferencesDown(col)));
    }
    for (double frac : {-3.75, -0.5, 0.0, 0.3125, 19.8}) {
      words.push_back(bits(cost.getPseudocostUp(col, frac)));
      words.push_back(bits(cost.getPseudocostDown(col, frac)));
      words.push_back(bits(cost.getPseudocostUp(col, frac, 0.003)));
      words.push_back(bits(cost.getPseudocostDown(col, frac, 0.003)));
      words.push_back(bits(cost.getScore(col, frac)));
      words.push_back(bits(cost.getScoreUp(col, frac)));
      words.push_back(bits(cost.getScoreDown(col, frac)));
    }
  }
}
} // namespace

extern "C" std::size_t phase11a_pseudocost(
    HighsInt ncol, const PseudocostOp* ops, std::size_t len,
    std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = ncol;
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  HighsPseudocost costs(mip);
  HighsPseudocost worker(mip);
  Words words;
  for (std::size_t j = 0; j < len; ++j) {
    const PseudocostOp& op = ops[j];
    const bool up = op.branch_and_worker & 1;
    HighsPseudocost& selected = op.branch_and_worker & 2 ? worker : costs;
    switch (op.kind) {
      case 0: selected.addObservation(op.col, op.delta, op.objective); break;
      case 1: selected.addInferenceObservation(op.col, op.count, up); break;
      case 2: selected.addCutoffObservation(op.col, up); break;
      case 3:
        if (up) selected.increaseConflictScoreUp(op.col);
        else selected.increaseConflictScoreDown(op.col);
        break;
      case 4:
        for (HighsInt i = 0; i < op.count; ++i) selected.increaseConflictWeight();
        break;
      case 5: selected.setMinReliable(op.count); break;
      case 6: selected.setDegeneracyFactor(1.0 + op.objective); break;
      case 7: costs.flushPseudoCost(worker); break;
      case 8: costs.syncPseudoCost(worker); break;
      case 9: selected.removeChanged(); break;
    }
    dump_pseudocost(costs, ncol, words);
    dump_pseudocost(worker, ncol, words);
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
struct CliqueOp {
  HighsInt kind;
  HighsInt origin;
  HighsInt arg;
  HighsInt len;
  HighsInt cols[4];
  HighsInt values[4];
};

void dump_cliques(HighsCliqueTable& table, HighsInt ncol, Words& words) {
  words.push_back(table.numCliques());
  words.push_back(table.getNumEntries());
  const auto& deleted_rows = table.getDeletedRows();
  words.push_back(deleted_rows.size());
  words.insert(words.end(), deleted_rows.begin(), deleted_rows.end());
  for (HighsInt i = 0; i < 2 * ncol; ++i) {
    const HighsCliqueTable::CliqueVar a(i / 2, i % 2);
    words.push_back(table.numCliques(a));
    for (HighsInt j = 0; j < i; ++j) {
      const auto clique = table.findCommonClique(a, {j / 2, j % 2});
      words.push_back(clique.second);
      for (HighsInt k = 0; k < clique.second; ++k)
        words.push_back(clique.first[k].index());
    }
  }
}

void dump_clique_domain(const HighsDomain& domain, Words& words) {
  words.push_back(domain.infeasible());
  const auto& changes = domain.getDomainChangeStack();
  const auto& reasons = domain.getDomainChangeReason();
  words.push_back(changes.size());
  for (std::size_t j = 0; j < changes.size(); ++j) {
    dump_change(changes[j], words);
    words.push_back(reasons[j].type);
    words.push_back(reasons[j].index);
  }
  for (double lower : domain.col_lower_) words.push_back(bits(lower));
  for (double upper : domain.col_upper_) words.push_back(bits(upper));
}
}  // namespace

extern "C" std::size_t phase11a_cliques(
    HighsInt ncol, const CliqueOp* ops, std::size_t len, std::uint64_t* out,
    std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = ncol;
  model.col_cost_.resize(ncol);
  model.col_lower_.assign(ncol, 0.0);
  model.col_upper_.assign(ncol, 1.0);
  model.integrality_.assign(ncol, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(ncol + 1, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  mip.mipdata_->feastol = 1e-7;
  auto& table = mip.mipdata_->cliquetable;
  HighsDomain domain(mip);
  Words words;
  for (std::size_t j = 0; j < len; ++j) {
    const auto& op = ops[j];
    switch (op.kind) {
      case 0: {
        HighsCliqueTable::CliqueVar v[4];
        for (HighsInt k = 0; k < op.len; ++k) v[k] = {op.cols[k], op.values[k]};
        table.doAddClique(v, op.len, op.arg, op.origin);
        break;
      }
      case 1:
        table.removeClique(op.arg, op.origin);
        break;
      case 2:
        domain.changeBound(op.values[0] ? HighsBoundType::kLower : HighsBoundType::kUpper,
                           op.cols[0], static_cast<double>(op.values[0]));
        break;
      case 3:
        domain.backtrackToGlobal();
        break;
    }
    dump_cliques(table, ncol, words);
    dump_clique_domain(domain, words);
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
struct DomainOp {
  HighsInt kind;
  HighsInt col;
  double bound;
};
}  // namespace

extern "C" std::size_t phase11a_model_rows(
    HighsInt ncol, HighsInt nrow, const HighsInt* start, const HighsInt* index,
    const double* value, const double* col_lower, const double* col_upper,
    const double* row_lower, const double* row_upper, const HighsInt* integer,
    const DomainOp* ops, std::size_t len, std::uint64_t* out,
    std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = ncol;
  model.num_row_ = nrow;
  model.col_cost_.resize(ncol);
  model.col_lower_.assign(col_lower, col_lower + ncol);
  model.col_upper_.assign(col_upper, col_upper + ncol);
  model.row_lower_.assign(row_lower, row_lower + nrow);
  model.row_upper_.assign(row_upper, row_upper + nrow);
  for (HighsInt j = 0; j < ncol; ++j)
    model.integrality_.push_back(integer[j] ? HighsVarType::kInteger
                                            : HighsVarType::kContinuous);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(start, start + ncol + 1);
  model.a_matrix_.index_.assign(index, index + start[ncol]);
  model.a_matrix_.value_.assign(value, value + start[ncol]);
  HighsSparseMatrix rowwise = model.a_matrix_;
  rowwise.ensureRowwise();
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = 1e-7;
  data.epsilon = 1e-9;
  data.ARstart_ = std::move(rowwise.start_);
  data.ARindex_ = std::move(rowwise.index_);
  data.ARvalue_ = std::move(rowwise.value_);
  auto& domain = data.getDomain();
  domain.computeRowActivities();
  Words words;
  for (std::size_t i = 0; i < len; ++i) {
    const auto& op = ops[i];
    bool propagated = false;
    switch (op.kind) {
      case 0:
      case 1:
        domain.changeBound(op.kind == 0 ? HighsBoundType::kLower
                                        : HighsBoundType::kUpper,
                           op.col, op.bound, HighsDomain::Reason::branching());
        break;
      case 2: propagated = domain.propagate(); break;
      case 3: domain.backtrack(); break;
      case 4: domain.backtrackToGlobal(); break;
      case 5: domain.clearChangedCols(); break;
    }
    words.push_back(propagated);
    dump_clique_domain(domain, words);
    words.push_back(domain.getChangedCols().size());
    words.insert(words.end(), domain.getChangedCols().begin(),
                 domain.getChangedCols().end());
    for (HighsInt row = 0; row < nrow; ++row) {
      words.push_back(bits(domain.getMinActivity(row)));
      words.push_back(bits(domain.getMaxActivity(row)));
    }
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
template <typename Store, typename Index, typename Col, typename Bounds>
void add_cached_implication(void (Store::*add)(Index, Col, Bounds), Store& store,
                            Col binary, Col val, Col col, double lb, double ub) {
  Bounds bounds;
  bounds.lb = lb;
  bounds.ub = ub;
  (store.*add)({binary, val}, col, bounds);
}

struct ImplicationOp {
  HighsInt kind;
  HighsInt col;
  HighsInt binary;
  HighsInt origin;
  double a, b;
};
}  // namespace

extern "C" std::size_t phase11a_implications(
    const ImplicationOp* ops, std::size_t len, std::uint64_t* out,
    std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 5;
  model.num_row_ = 3;
  model.col_cost_.resize(5);
  model.col_lower_ = {0, 0, 0, -7, -13};
  model.col_upper_ = {1, 1, 1, 19, 9};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                        HighsVarType::kInteger, HighsVarType::kInteger,
                        HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(6, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  mip.mipdata_->feastol = 1e-7;
  auto& domain = mip.mipdata_->getDomain();
  auto& implications = mip.mipdata_->implications;
  HighsCliqueTable::CliqueVar edge[] = {{0, 1}, {1, 1}};
  mip.mipdata_->cliquetable.doAddClique(edge, 2, false, 0);
  Words words;
  for (std::size_t j = 0; j < len; ++j) {
    const auto& op = ops[j];
    switch (op.kind) {
      case 0:
        add_cached_implication(&HighsImplications::addImplication, implications,
                               op.binary, op.origin, op.col, op.a, op.b);
        break;
      case 1:
        implications.addVUB(op.col, op.binary, op.a, op.b, op.origin);
        break;
      case 2:
        implications.addVLB(op.col, op.binary, op.a, op.b, op.origin);
        break;
      case 3:
        implications.columnTransformed(op.col, op.a, op.b);
        break;
      case 4:
        implications.rowModified(op.origin);
        break;
      case 5:
        implications.reindexRows(3, {2, -1, 0});
        break;
      case 6:
        domain.changeBound(op.origin ? HighsBoundType::kLower : HighsBoundType::kUpper,
                           op.binary, static_cast<double>(op.origin));
        break;
      case 7:
        domain.backtrackToGlobal();
        break;
    }
    words.push_back(implications.getNumImplications());
    for (HighsInt c = 0; c < model.num_col_; ++c) {
      for (const auto* tree : {&implications.getVlbs(c), &implications.getVubs(c)}) {
        const auto start = words.size();
        words.push_back(0);
        tree->for_each([&](HighsInt binary, const HighsImplications::VarBound& b) {
          ++words[start];
          words.push_back(binary);
          words.push_back(b.origin);
          words.push_back(bits(b.coef));
          words.push_back(bits(b.constant));
          words.push_back(bits(b.minValue()));
          words.push_back(bits(b.maxValue()));
        });
      }
    }
    for (HighsInt r = 0; r < model.num_row_; ++r) {
      const auto start = words.size();
      words.push_back(0);
      implications.getRowVarBounds(r).for_each([&](HighsInt c, HighsInt b) {
        ++words[start];
        words.push_back(c);
        words.push_back(b);
      });
    }
    dump_clique_domain(domain, words);
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

namespace {
struct ConflictOp {
  HighsInt kind;
  HighsInt which;
  HighsInt arg;
  HighsInt len;
  HighsInt entries[4];
};
}  // namespace

extern "C" std::size_t phase11a_conflict_pools(
    const ConflictOp* ops, std::size_t len, std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 4;
  model.col_cost_.resize(4);
  model.col_lower_.assign(4, 0.0);
  model.col_upper_.assign(4, 9.0);
  model.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                        HighsVarType::kInteger, HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(5, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  mip.mipdata_->feastol = 1e-7;
  HighsDomain domain(mip);
  for (HighsInt i = 0; i < 4; ++i) {
    const auto type = i % 2 == 0 ? HighsBoundType::kLower : HighsBoundType::kUpper;
    domain.changeBound(type, i, 3.0 + static_cast<double>(i));
  }
  HighsConflictPool first(8, 4), second(9, 5);
  Words words;
  for (std::size_t j = 0; j < len; ++j) {
    const auto& op = ops[j];
    auto& pool = op.which ? second : first;
    auto& other = op.which ? first : second;
    const auto& changes = domain.getDomainChangeStack();
    std::set<HighsDomain::ConflictSet::LocalDomChg> frontier;
    HighsDomainChange entries[4];
    for (HighsInt k = 0; k < op.len; ++k) {
      entries[k] = changes[op.entries[k]];
      frontier.insert({op.entries[k], entries[k]});
    }
    switch (op.kind) {
      case 0:
        pool.addConflictFromOtherPool(entries, op.len);
        break;
      case 1:
        pool.addConflictCut(domain, frontier);
        break;
      case 2:
        pool.addReconvergenceCut(domain, frontier, changes[op.arg]);
        break;
      case 3:
        pool.performAging(op.arg);
        break;
      case 4:
        pool.resetAge(op.arg);
        break;
      case 5:
        pool.setAgeLock(op.arg);
        break;
      case 6:
        pool.removeConflict(op.arg);
        break;
      case 7:
        pool.syncConflictPool(other);
        break;
      case 8:
        pool.setAgeLimit(op.arg);
        break;
    }
    for (const auto* p : {&first, &second}) {
      words.push_back(p->getNumConflicts());
      const auto& ranges = p->getConflictRanges();
      words.push_back(ranges.size());
      for (std::size_t i = 0; i < ranges.size(); ++i) {
        words.push_back(ranges[i].first);
        words.push_back(ranges[i].second);
        words.push_back(p->getModificationCount(i));
      }
      const auto& data = p->getConflictEntryVector();
      words.push_back(data.size());
      for (const auto& entry : data) dump_change(entry, words);
    }
  }
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase11a_rebuild_implications(std::uint64_t* out,
                                                       std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 5;
  model.num_row_ = 3;
  model.col_cost_.resize(5);
  model.col_lower_ = {0, 0, 0, -7, -13};
  model.col_upper_ = {1, 1, 1, 19, 9};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                        HighsVarType::kInteger, HighsVarType::kInteger,
                        HighsVarType::kContinuous};
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(6, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = 1e-7;
  auto& impls = data.implications;
  impls.addVUB(3, 0, -5, 17, 1);
  impls.addVLB(4, 0, 3, -7, 0);
  impls.addVUB(4, 1, -3, 8, 2);
  impls.addVUB(3, 2, -3, 9, 2);
  for (HighsInt binary = 0; binary < 3; ++binary)
    add_cached_implication(&HighsImplications::addImplication, impls,
                            binary, HighsInt{1}, HighsInt{3}, 2, 8);
  add_cached_implication(&HighsImplications::addImplication, impls,
                          HighsInt{0}, HighsInt{0}, HighsInt{1}, -kHighsInf, 0.0);
  add_cached_implication(&HighsImplications::addImplication, impls,
                          HighsInt{0}, HighsInt{1}, HighsInt{4}, -kHighsInf, -2.0);

  const std::vector<HighsInt> colmap{0, -1, 1, 2, 3}, rowmap{-1, 0, 1};
  auto& maps = data.postSolveStack;
  maps.initializeIndexMaps(model.num_row_, model.num_col_);
  maps.compressIndexMaps(rowmap, colmap);
  auto& lp = data.presolvedModel;
  lp = model;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_.resize(4);
  lp.col_lower_ = {0, 0, -7, -13};
  lp.col_upper_ = {1, 3, 19, 9};
  lp.integrality_.erase(lp.integrality_.begin() + 1);
  lp.setMatrixDimensions();
  lp.a_matrix_.start_.resize(5);
  mip.setModel(lp);
  auto& domain = data.getDomain();
  domain = HighsDomain(mip);
  impls.rebuild(lp.num_col_, colmap, rowmap);
  Words words;
  words.push_back(impls.getNumImplications());
  for (HighsInt c = 0; c < lp.num_col_; ++c) {
    for (const auto* tree : {&impls.getVlbs(c), &impls.getVubs(c)}) {
      const auto start = words.size();
      words.push_back(0);
      tree->for_each([&](HighsInt binary, const HighsImplications::VarBound& b) {
        ++words[start];
        words.insert(words.end(), {static_cast<std::uint64_t>(binary),
                                   static_cast<std::uint64_t>(b.origin),
                                   bits(b.coef), bits(b.constant)});
      });
    }
  }
  domain.changeBound(HighsBoundType::kLower, 0, 1.0);
  dump_clique_domain(domain, words);
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase11a_rebuild_cliques(std::uint64_t* out,
                                                  std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 6;
  model.col_cost_.resize(6);
  model.col_lower_.assign(6, 0.0);
  model.col_upper_.assign(6, 1.0);
  model.integrality_.assign(6, HighsVarType::kInteger);
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(7, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{}, false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& data = *mip.mipdata_;
  data.feastol = 1e-7;
  auto& cliques = data.cliquetable;
  HighsCliqueTable::CliqueVar a[] = {{3, 1}, {4, 1}};
  HighsCliqueTable::CliqueVar b[] = {{0, 1}, {1, 1}, {2, 1}, {5, 1}};
  cliques.doAddClique(a, 2, true, kHighsIInf);
  cliques.doAddClique(b, 4, true, 0);
  const std::vector<HighsInt> colmap{0, -1, 1, 2, 3, 4};
  auto& maps = data.postSolveStack;
  maps.initializeIndexMaps(0, model.num_col_);
  maps.compressIndexMaps({}, colmap);
  auto& lp = data.presolvedModel;
  lp = model;
  lp.num_col_ = 5;
  lp.col_cost_.resize(5);
  lp.col_lower_.resize(5);
  lp.col_upper_ = {1, 3, 1, 1, 1};
  lp.integrality_.resize(5);
  lp.setMatrixDimensions();
  lp.a_matrix_.start_.resize(6);
  mip.setModel(lp);
  auto& domain = data.getDomain();
  domain = HighsDomain(mip);
  cliques.rebuild(lp.num_col_, maps, domain, colmap, {});
  Words words;
  dump_cliques(cliques, lp.num_col_, words);
  domain.changeBound(HighsBoundType::kUpper, 0, 0.0);
  cliques.cleanupFixed(domain);
  dump_clique_domain(domain, words);
  domain.changeBound(HighsBoundType::kUpper, 2, 0.0);
  cliques.cleanupFixed(domain);
  dump_clique_domain(domain, words);
  if (capacity >= words.size()) std::copy(words.begin(), words.end(), out);
  return words.size();
}
namespace {
struct QueueOperation {
  int kind;
  HighsInt column;
  HighsInt depth;
  HighsInt marker;
  double a, b;
};
}

extern "C" std::size_t phase11a_node_queue(
    const QueueOperation* ops, std::size_t len, std::uint64_t* out,
    std::size_t capacity) {
  constexpr HighsInt columns = 3;
  HighsNodeQueue queue;
  queue.setNumCol(columns);
  std::vector<std::uint64_t> words;
  for (std::size_t i = 0; i < len; ++i) {
    const auto& op = ops[i];
    switch (op.kind) {
      case 0: {
        std::vector<HighsDomainChange> bounds;
        if (op.column >= 0)
          bounds.push_back({double(op.marker % 5), op.column,
                            HighsBoundType::kLower});
        if (op.depth % 2 == 0)
          bounds.push_back({double(op.marker % 7), (op.column + 1) % columns,
                            HighsBoundType::kUpper});
        words.push_back(bits(queue.emplaceNode(std::move(bounds), {op.marker},
                                              op.a, op.b, op.depth)));
        break;
      }
      case 1:
      case 2:
        if (!queue.empty()) {
          auto node = op.kind == 1 ? queue.popBestNode() : queue.popBestBoundNode();
          words.push_back(node.branchings.front());
          words.push_back(bits(node.lower_bound));
          words.push_back(bits(node.estimate));
          words.push_back(node.depth);
        } else {
          words.push_back(-1);
        }
        break;
      case 3: queue.setOptimalityLimit(op.a); break;
      case 4: words.push_back(bits(queue.performBounding(op.a))); break;
      case 5: {
        HighsCDouble weight = 0.0;
        queue.checkGlobalBounds(op.column, op.a, op.b, 0.25, weight);
        words.push_back(bits(double(weight)));
        break;
      }
      case 6: queue.clear(); break;
    }
    words.push_back(queue.numNodes());
    words.push_back(queue.numActiveNodes());
    words.push_back(bits(queue.getBestLowerBound()));
    words.push_back(queue.getBestBoundDomchgStackSize());
    for (HighsInt col = 0; col < columns; ++col) {
      words.push_back(queue.numNodesUp(col, 2.0));
      words.push_back(queue.numNodesDown(col, 2.0));
      for (const auto* set : {&queue.getUpNodes(col), &queue.getDownNodes(col)}) {
        words.push_back(set->size());
        for (const auto& pair : *set) {
          words.push_back(bits(pair.first));
          words.push_back(pair.second);
        }
      }
    }
  }
  if (words.size() <= capacity) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase11a_objective(int kind, std::uint64_t* out,
                                          std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 8;
  model.col_cost_ = kind == 0 ? std::vector<double>(8) :
      std::vector<double>{3., 1.5, 0., -0.5, 0.25, 0.0, -0.75, 4.};
  if (kind == 1) model.col_cost_[2] = 2.;
  if (kind == 2) model.col_cost_[6] = std::sqrt(2.);
  model.col_lower_ = {0, 0, -1, 0, 0, 0, 1, 0};
  model.col_upper_ = {7, 1, 2, 1, 4, 1, 3, 1};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
    HighsVarType::kContinuous, HighsVarType::kInteger,
    HighsVarType::kImplicitInteger, HighsVarType::kContinuous,
    HighsVarType::kInteger, HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(9, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                      false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& state = *mip.mipdata_;
  auto& objective = state.objectiveFunction;
  state.feastol = 1e-6;
  objective.checkIntegrality(1e-9);
  Words words = {std::uint64_t(objective.getNumBinariesInObjective()),
                 bits(objective.integralScale())};
  for (auto col : objective.getObjectiveNonzeros()) words.push_back(col);
  for (auto value : objective.getObjectiveValuesPacked()) words.push_back(bits(value));
  for (double cutoff : {4.0, -0.75, 1e11, kHighsInf}) {
    state.getLp().setObjectiveLimit(cutoff);
    words.push_back(bits(state.getLp().getLpSolver().getOptions().objective_bound));
  }
  if (words.size() <= capacity) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase11a_queue_domain(std::uint64_t* out,
                                             std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  HighsCallback callback(&highs);
  HighsLp model;
  model.num_col_ = 2;
  model.col_cost_ = {0, 0};
  model.col_lower_ = {0, 0};
  model.col_upper_ = {10, 10};
  model.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  model.setMatrixDimensions();
  model.a_matrix_.start_.assign(3, 0);
  HighsMipSolver mip(callback, highs.getOptions(), model, HighsSolution{},
                      false, 0);
  mip.mipdata_.reset(new HighsMipSolverData(mip));
  auto& state = *mip.mipdata_;
  state.feastol = 1e-6;
  state.epsilon = 1e-9;
  state.setupDomainPropagation();
  auto& domain = state.getDomain();
  HighsNodeQueue queue;
  queue.setNumCol(2);
  queue.emplaceNode({{1., 0, HighsBoundType::kLower},
                     {5., 1, HighsBoundType::kUpper}}, {}, 1., 2., 2);
  queue.emplaceNode({{2., 0, HighsBoundType::kLower},
                     {4., 1, HighsBoundType::kUpper}}, {}, 2., 3., 3);
  Words words;
  for (int step = 0; step < 2; ++step) {
    if (step) domain.changeBound(HighsBoundType::kUpper, 0, 1.);
    words.push_back(bits(queue.pruneInfeasibleNodes(domain, state.feastol)));
    words.push_back(queue.numNodes());
    words.push_back(queue.numActiveNodes());
    words.push_back(bits(queue.getBestLowerBound()));
    dump_clique_domain(domain, words);
  }
  if (words.size() <= capacity) std::copy(words.begin(), words.end(), out);
  return words.size();
}
