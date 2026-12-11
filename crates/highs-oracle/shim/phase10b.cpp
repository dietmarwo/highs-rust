#include "Highs.h"
#include "ipm/IpxWrapper.h"
#include "ipm/ipx/guess_basis.h"
#include "ipm/ipx/ipm.h"
#include "ipm/ipx/kkt_solver_diag.h"
#include "ipm/ipx/iterate.h"
#include "ipm/ipx/starting_basis.h"
#include "lp_data/HighsSolution.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
using Words = std::vector<std::uint64_t>;

void add(Words& words, double x) {
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  words.push_back(bits);
}

template <typename Vector>
void add_vector(Words& words, const Vector& v) {
  words.push_back(v.size());
  for (auto x : v) add(words, x);
}

void add_matrix(Words& words, const ipx::SparseMatrix& a) {
  words.push_back(a.cols() + 1);
  for (ipx::Int j = 0; j <= a.cols(); ++j) words.push_back(a.colptr()[j]);
  words.push_back(a.entries());
  for (ipx::Int p = 0; p < a.entries(); ++p) words.push_back(a.index(p));
  for (ipx::Int p = 0; p < a.entries(); ++p) add(words, a.value(p));
}
}  // namespace

extern "C" std::size_t phase10b_model(
    const char* path, bool adjust, bool scale, int dualize, bool solve,
    std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  if (highs.readModel(path) == HighsStatus::kError) return 0;
  HighsLp lp = highs.getLp();
  if (adjust) {
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 1.25;
    lp.row_lower_[0] = -kHighsInf;
    lp.row_upper_[0] = kHighsInf;
    lp.row_lower_[1] = -2.;
    lp.row_upper_[1] = 3.25;
    lp.col_lower_[0] = -kHighsInf;
    lp.col_upper_[0] = 6.25;
    lp.col_lower_[1] = -kHighsInf;
    lp.col_upper_[1] = kHighsInf;
  }
  ipx::Int nv, nr;
  double offset;
  std::vector<ipx::Int> Ap, Ai;
  std::vector<double> Ax, c, lb, ub, rhs;
  std::vector<char> kind;
  fillInIpxData(lp, nv, nr, offset, c, lb, ub, Ap, Ai, Ax, rhs, kind);
  Words words;
  add(words, offset);
  for (const auto& v : {Ap, Ai}) {
    words.push_back(v.size());
    words.insert(words.end(), v.begin(), v.end());
  }
  for (const auto& v : {Ax, c, lb, ub, rhs}) add_vector(words, v);
  words.push_back(kind.size());
  words.insert(words.end(), kind.begin(), kind.end());
  ipx::Control control;
  auto parameters = control.parameters();
  parameters.scale = scale;
  parameters.dualize = dualize;
  parameters.display = 0;
  control.parameters(parameters);
  ipx::Model model;
  if (model.Load(control, nr, nv, Ap.data(), Ai.data(), Ax.data(), rhs.data(),
                 kind.data(), offset, c.data(), lb.data(), ub.data())) return 0;
  words.insert(words.end(), {std::uint64_t(model.rows()),
                             std::uint64_t(model.cols()),
                             std::uint64_t(model.dualized()),
                             std::uint64_t(model.num_dense_cols())});
  add(words, model.norm_c());
  add(words, model.norm_bounds());
  add_matrix(words, model.AI());
  add_matrix(words, model.AIt());
  for (const auto& v : {model.b(), model.c(), model.lb(), model.ub()})
    add_vector(words, v);
  ipx::Vector x(model.cols() + model.rows()), xl(x.size()), xu(x.size());
  ipx::Vector y(model.rows()), zl(x.size()), zu(x.size());
  for (std::size_t j = 0; j < x.size(); ++j) {
    x[j] = double(j % 13) * .125 - .5;
    xl[j] = std::isfinite(model.lb(j)) ? 1. + double(j % 7) * .25 : INFINITY;
    xu[j] = std::isfinite(model.ub(j)) ? 2. + double(j % 5) * .5 : INFINITY;
    zl[j] = std::isfinite(model.lb(j)) ? .125 + double(j % 11) * .125 : 0.;
    zu[j] = std::isfinite(model.ub(j)) ? .5 + double(j % 3) * .5 : 0.;
  }
  for (std::size_t i = 0; i < y.size(); ++i) y[i] = double(i % 11) * .25 - 1.;
  std::vector<double> ux(nv), uxl(nv), uxu(nv), us(nr), uy(nr), uzl(nv), uzu(nv);
  model.PostsolveInteriorSolution(x, xl, xu, y, zl, zu, ux.data(), uxl.data(),
                                   uxu.data(), us.data(), uy.data(), uzl.data(),
                                   uzu.data());
  for (const auto& v : {ux, uxl, uxu, us, uy, uzl, uzu}) add_vector(words, v);
  HighsSolution solution;
  if (ipxSolutionToHighsSolution(highs.getOptions(), lp, rhs, kind, nv, nr, ux,
                                us, uy, uzl, uzu, solution) != HighsStatus::kOk)
    return 0;
  for (const auto& v : {solution.col_value, solution.row_value,
                         solution.col_dual, solution.row_dual}) add_vector(words, v);
  if (solve) {
    ipx::Vector weights(model.AI().cols());
    for (int kind = 0; kind < 3; ++kind) {
      for (ipx::Int j = 0; j < model.AI().cols(); ++j) {
        if (kind == 1 && j % 3 == 0) weights[j] = INFINITY;
        else if (model.lb(j) == model.ub(j) || (kind == 2 && j % 5 == 0))
          weights[j] = 0.0;
        else if (std::isinf(model.lb(j)) && std::isinf(model.ub(j)))
          weights[j] = INFINITY;
        else weights[j] = 1.0 + double(j % 7);
      }
      bool interrupted = false;
      const auto basis = ipx::GuessBasis(control, model, &weights[0], interrupted);
      words.push_back(basis.size());
      words.insert(words.end(), basis.begin(), basis.end());
    }
    ipx::Iterate point(model);
    point.Initialize(x, xl, xu, y, zl, zu);
    ipx::Iterate basis_point(model);
    basis_point.Initialize(x, xl, xu, y, zl, zu);
    parameters.time_limit = INFINITY;
    control.parameters(parameters);
    ipx::Basis starting_basis(control, model);
    ipx::Info basis_info;
    ipx::StartingBasis(&basis_point, &starting_basis, &basis_info);
    parameters.time_limit = -1.;
    control.parameters(parameters);
    words.push_back(basis_info.errflag);
    if (!basis_info.errflag) {
      words.insert(words.end(), {std::uint64_t(basis_info.basis_repairs),
                                 std::uint64_t(basis_info.dependent_rows),
                                 std::uint64_t(basis_info.dependent_cols),
                                 std::uint64_t(basis_info.rows_inconsistent),
                                 std::uint64_t(basis_info.cols_inconsistent),
                                 std::uint64_t(basis_info.updates_start),
                                 std::uint64_t(starting_basis.factorizations()),
                                 std::uint64_t(starting_basis.updates_total())});
      for (ipx::Int p = 0; p < model.rows(); ++p) words.push_back(starting_basis[p]);
      for (ipx::Int j = 0; j < model.AI().cols(); ++j) words.push_back(starting_basis.StatusOf(j));
      for (const auto& v : {basis_point.x(), basis_point.xl(), basis_point.xu(),
                           basis_point.y(), basis_point.zl(), basis_point.zu()})
        add_vector(words, v);
    }
    add(words, point.mu());
    for (const auto& v : {point.rb(), point.rl(), point.ru(), point.rc()})
      add_vector(words, v);
    for (bool use_barrier : {false, true}) {
      ipx::KKTSolverDiag kkt(control, model);
      ipx::Info info;
      kkt.Factorize(use_barrier ? &point : nullptr, &info);
      for (int limit : {0, 7, -1, -2}) {
        kkt.maxiter(limit == -2 ? -1 : limit);
        parameters.time_limit = limit == -2 ? 0. : -1.;
        control.parameters(parameters);
        ipx::Vector kx(x.size()), ky(y.size());
        kkt.Solve(x, y, 1e-8, kx, ky, &info);
        words.push_back(info.errflag);
        words.push_back(kkt.iter());
        add_vector(words, kx);
        add_vector(words, ky);
      }
      parameters.time_limit = -1.;
      control.parameters(parameters);
    }
    ipx::IPM ipm(control);
    ipx::KKTSolverDiag kkt(control, model);
    ipx::Iterate start(model);
    ipx::Info info;
    ipm.StartingPoint(&kkt, &start, &info);
    words.push_back(info.errflag);
    words.push_back(info.kktiter1);
    if (!info.errflag) {
      for (const auto& v : {start.x(), start.xl(), start.xu(), start.y(),
                             start.zl(), start.zu()}) add_vector(words, v);
      add(words, start.pobjective());
      add(words, start.dobjective());
      add(words, start.presidual());
      add(words, start.dresidual());
      add(words, start.complementarity());
      add(words, start.mu());
      add(words, start.mu_min());
      add(words, start.mu_max());
    }
    for (int cap : {1, 3, 80}) {
      ipx::IPM driver(control);
      ipx::KKTSolverDiag starting_kkt(control, model);
      ipx::Iterate point(model);
      point.feasibility_tol(1e-6);
      point.optimality_tol(1e-8);
      point.start_crossover_tol(-1.0);
      ipx::Info run;
      driver.StartingPoint(&starting_kkt, &point, &run);
      if (run.errflag || run.status_ipm) return 0;
      parameters.run_centring = (cap == 80);
      control.parameters(parameters);
      ipx::KKTSolverDiag step_kkt(control, model);
      step_kkt.maxiter(10 + model.rows() / 20);
      driver.maxiter(cap);
      driver.Driver(&step_kkt, &point, &run);
      words.insert(words.end(), {
          std::uint64_t(run.status_ipm), std::uint64_t(run.errflag),
          std::uint64_t(run.iter), std::uint64_t(run.kktiter1),
          std::uint64_t(run.centring_tried),
          std::uint64_t(run.centring_success),
      });
      for (const auto& v : {point.x(), point.xl(), point.xu(), point.y(),
                             point.zl(), point.zu()}) add_vector(words, v);
    }
  }
  if (words.size() <= capacity) std::copy(words.begin(), words.end(), out);
  return words.size();
}

extern "C" std::size_t phase10b_centring(
    int which, HighsInt limit, int stop, std::uint64_t* out, std::size_t capacity) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("solver", "ipx");
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("run_crossover", "off");
  highs.setOptionValue("run_centring", true);
  highs.setOptionValue("ipm_iteration_limit", limit);
  highs.setOptionValue("centring_ratio_tolerance", which == 0 ? 100. : 3.);
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.offset_ = 1.25;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, -2};
  lp.col_upper_ = {10, 4, 5};
  lp.row_lower_ = {-kHighsInf, 1, -kHighsInf};
  lp.row_upper_ = {which == 0 ? 2. : 0.125, kHighsInf, 4};
  lp.setMatrixDimensions();
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {1, 16, -0.5, 1, 1, -1};
  if (highs.passModel(lp) != HighsStatus::kOk) return 0;
  Words callbacks;
  if (stop == 1 || stop == 2) {
    highs.setCallback([&callbacks, stop](int type, const std::string& message,
                                         const HighsCallbackOutput* data, HighsCallbackInput* input, void*) {
      assert(type == kCallbackIpmInterrupt && message == "IPM interrupt");
      callbacks.push_back(std::uint64_t(data->ipm_iteration_count));
      input->user_interrupt = stop == 1 || data->ipm_iteration_count >= 0;
    }, nullptr);
    highs.startCallback(kCallbackIpmInterrupt);
  } else if (stop == 3) {
    highs.setOptionValue("time_limit", 0.0);
  }
  Words words = {std::uint64_t(highs.run())};
  const auto& info = highs.getInfo();
  const auto& point = highs.getSolution();
  words.insert(words.end(), {
      std::uint64_t(highs.getModelStatus()),
      std::uint64_t(info.ipm_iteration_count),
      std::uint64_t(info.centring_status),
      std::uint64_t(info.crossover_iteration_count),
      std::uint64_t(point.value_valid),
      std::uint64_t(point.dual_valid),
      std::uint64_t(highs.getBasis().valid),
  });
  add(words, info.objective_function_value);
  for (const auto& v : {point.col_value, point.row_value, point.col_dual,
                         point.row_dual}) add_vector(words, v);
  words.push_back(callbacks.size());
  words.insert(words.end(), callbacks.begin(), callbacks.end());
  if (words.size() <= capacity) std::copy(words.begin(), words.end(), out);
  return words.size();
}
