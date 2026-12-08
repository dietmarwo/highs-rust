// Helpers shared by the Phase 7 shims (phase7.cpp, phase7f.cpp): the log
// capture, the operation stream, zero-filled objects, the stack zeroing
// before a solve, and the LP, option, solution and basis plumbing of the
// HEkk programs. The including file has included the HiGHS headers (HEkk.h
// with `private` defined as `public`) and the dump headers first.

#ifndef HIGHS_ORACLE_PHASE7_COMMON_H
#define HIGHS_ORACLE_PHASE7_COMMON_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

std::string g_log7;

void log_cb7(HighsLogType type, const char* msg, void*) {
  g_log7 += std::to_string(int(type));
  g_log7 += '|';
  g_log7 += msg;
  g_log7 += '\x1f';
}

char* to_malloc7(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(malloc(s.size() + 1));
  memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *len = s.size();
  return p;
}

template <typename F>
std::string capture_stdout7(F f) {
  fflush(stdout);
  char* buf = nullptr;
  size_t size = 0;
  FILE* mem = open_memstream(&buf, &size);
  FILE* saved = stdout;
  stdout = mem;
  f();
  fflush(mem);
  stdout = saved;
  fclose(mem);
  std::string out(buf, size);
  free(buf);
  return out;
}

struct In7 {
  const int64_t* ia;
  int64_t ni, pi = 0;
  const double* da;
  int64_t nd, pd = 0;
  const char* sa;
  int64_t ns, ps = 0;
  bool more() const { return pi < ni; }
  int64_t i() { return ia[pi++]; }
  HighsInt h() { return HighsInt(ia[pi++]); }
  double d() { return da[pd++]; }
  std::string s() {
    int64_t n = i();
    std::string r(sa + ps, size_t(n));
    ps += n;
    return r;
  }
  std::vector<HighsInt> vi() {
    int64_t n = i();
    std::vector<HighsInt> v;
    for (int64_t k = 0; k < n; k++) v.push_back(h());
    return v;
  }
  std::vector<int8_t> v8() {
    int64_t n = i();
    std::vector<int8_t> v;
    for (int64_t k = 0; k < n; k++) v.push_back(int8_t(i()));
    return v;
  }
  std::vector<double> vd() {
    int64_t n = i();
    std::vector<double> v;
    for (int64_t k = 0; k < n; k++) v.push_back(d());
    return v;
  }
};

// An object of type T in zero-filled memory.
template <class T>
struct Zeroed {
  T* p;
  Zeroed() {
    void* mem = calloc(1, sizeof(T));
    p = new (mem) T();
  }
  ~Zeroed() {
    p->~T();
    free(p);
  }
  T& operator*() { return *p; }
  T* operator->() { return p; }
};

HighsLp read_lp(In7& in) {
  HighsLp lp;
  lp.num_col_ = in.h();
  lp.num_row_ = in.h();
  lp.col_cost_ = in.vd();
  lp.col_lower_ = in.vd();
  lp.col_upper_ = in.vd();
  lp.row_lower_ = in.vd();
  lp.row_upper_ = in.vd();
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = in.vi();
  lp.a_matrix_.index_ = in.vi();
  lp.a_matrix_.value_ = in.vd();
  lp.sense_ = in.i() < 0 ? ObjSense::kMaximize : ObjSense::kMinimize;
  lp.offset_ = in.d();
  lp.model_name_ = in.s();
  const int64_t scale_mode = in.i();
  if (scale_mode) {
    lp.scale_.strategy = in.h();
    lp.scale_.has_scaling = true;
    lp.scale_.num_col = lp.num_col_;
    lp.scale_.num_row = lp.num_row_;
    lp.scale_.cost = in.d();
    lp.scale_.col = in.vd();
    lp.scale_.row = in.vd();
    lp.is_scaled_ = scale_mode == 2;
  }
  return lp;
}

void set_option(In7& in, HighsOptions& opt) {
  switch (in.i()) {
    case 0: opt.simplex_strategy = in.h(); break;
    case 1: opt.simplex_dual_edge_weight_strategy = in.h(); break;
    case 2: opt.simplex_price_strategy = in.h(); break;
    case 3: opt.simplex_update_limit = in.h(); break;
    case 4: opt.primal_feasibility_tolerance = in.d(); break;
    case 5: opt.dual_feasibility_tolerance = in.d(); break;
    case 6: opt.factor_pivot_threshold = in.d(); break;
    case 7: opt.time_limit = in.d(); break;
    case 8: opt.simplex_iteration_limit = in.h(); break;
    case 9: opt.simplex_callback_frequency = in.h(); break;
    case 10: opt.dual_simplex_cost_perturbation_multiplier = in.d(); break;
    case 11: opt.primal_simplex_bound_perturbation_multiplier = in.d(); break;
    case 12: opt.random_seed = in.h(); break;
    case 13: opt.rebuild_refactor_solution_error_tolerance = in.d(); break;
    case 14: opt.no_unnecessary_rebuild_refactor = in.i() != 0; break;
    case 15: opt.dual_steepest_edge_weight_log_error_threshold = in.d(); break;
    case 16: opt.dual_steepest_edge_weight_error_tolerance = in.d(); break;
    case 17: opt.cost_scale_factor = in.h(); break;
    case 18: opt.small_matrix_value = in.d(); break;
    case 19: opt.simplex_min_concurrency = in.h(); break;
    case 20: opt.simplex_max_concurrency = in.h(); break;
    case 21: opt.allow_unbounded_or_infeasible = in.i() != 0; break;
    case 22: opt.factor_pivot_tolerance = in.d(); break;
    case 23: opt.parallel = in.s(); break;
    case 25: opt.max_dual_simplex_cleanup_level = in.h(); break;
    case 26: opt.max_dual_simplex_phase1_cleanup_level = in.h(); break;
    case 27: opt.objective_bound = in.d(); break;
    case 28: opt.dual_simplex_pivot_growth_tolerance = in.d(); break;
    case 29: opt.less_infeasible_DSE_check = in.i() != 0; break;
    case 30: opt.less_infeasible_DSE_choose_row = in.i() != 0; break;
    case 31: opt.highs_analysis_level = in.h(); break;
    case 32: opt.simplex_primal_edge_weight_strategy = in.h(); break;
    default: opt.highs_debug_level = in.h(); break;
  }
}

void dump_solution(Dump& o, const HighsSolution& s) {
  o.i("solution.value_valid", s.value_valid);
  o.i("solution.dual_valid", s.dual_valid);
  o.vd("solution.col_value", s.col_value);
  o.vd("solution.col_dual", s.col_dual);
  o.vd("solution.row_value", s.row_value);
  o.vd("solution.row_dual", s.row_dual);
}

void dump_highs_basis(Dump& o, const HighsBasis& b) {
  o.i("hbasis.valid", b.valid);
  o.i("hbasis.alien", b.alien);
  o.i("hbasis.useful", b.useful);
  o.i("hbasis.was_alien", b.was_alien);
  o.i("hbasis.debug_id", b.debug_id);
  o.i("hbasis.debug_update_count", b.debug_update_count);
  o.str("hbasis.debug_origin_name", b.debug_origin_name);
  std::vector<HighsInt> c, r;
  for (auto s : b.col_status) c.push_back((HighsInt)s);
  for (auto s : b.row_status) r.push_back((HighsInt)s);
  o.vi("hbasis.col_status", c);
  o.vi("hbasis.row_status", r);
}

// Zeroes the stack below the caller's frame. HEkk::solve builds its
// HEkkDual on its stack, and HEkkDual leaves members without initialisers
// that the solver reads before it sets them (H47): zeroed, they hold what
// the port starts them at. (The frame of HEkk::solve begins where this
// function's does.)
__attribute__((noinline)) void zero_stack() {
  char buf[1 << 19];
  memset(buf, 0, sizeof(buf));
  asm volatile("" : : "r"(buf) : "memory");
}

}  // namespace

#endif  // HIGHS_ORACLE_PHASE7_COMMON_H
