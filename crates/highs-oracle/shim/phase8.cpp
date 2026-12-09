// Oracle shim for Phase 8, stage 8a: the solver selection (computeLpFeatures,
// highsLpFeatureVector, highsLpFeatureNames, selectSolver and the fitted
// model tables), HighsExternalApi::isAvailable, and highs::parallel with one
// thread. Everything here calls into the reference library itself, except
// the model tables of HighsSolverSelectModels.h, which are static in the
// library: this file includes that header and dumps the tables (data only;
// no evaluation of them is written here).
//
// Programs (an operation stream as in the Phase 7 shims):
//   1: computeLpFeatures, the feature vector and names, and selectSolver for
//      given strategies, on LPs read from the stream;
//   2: the model tables;
//   3: HighsExternalApi::isAvailable for each feature and for hipo;
//   4: a task program run with highs::parallel (one thread): see run_task.
//
// Stage 8b (oracle8b_run): program 8, operations on a Highs object through
// its public API only; see the section "Program 8" below.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Highs.h"
#include "HighsExternalApi.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsLp.h"
#include "parallel/HighsParallel.h"
#include "util/HighsSolverSelect.h"
#include "util/HighsSolverSelectModels.h"

#include "oracle_dump.h"

namespace {

struct In8 {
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
  std::vector<HighsInt> vi() {
    int64_t n = i();
    std::vector<HighsInt> v;
    for (int64_t k = 0; k < n; k++) v.push_back(h());
    return v;
  }
  std::vector<double> vd() {
    int64_t n = i();
    std::vector<double> v;
    for (int64_t k = 0; k < n; k++) v.push_back(d());
    return v;
  }
};

char* to_malloc8(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(malloc(s.size() + 1));
  memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *len = s.size();
  return p;
}

// An LP as program 1 reads it: the LP's dimensions, then the matrix with its
// own format and dimensions (which may differ from the LP's: the features
// only count what numNz() and start_ say), then the vectors.
HighsLp read_lp8(In8& in) {
  HighsLp lp;
  lp.num_col_ = in.h();
  lp.num_row_ = in.h();
  const int64_t format = in.i();
  lp.a_matrix_.format_ = format == 1   ? MatrixFormat::kColwise
                         : format == 2 ? MatrixFormat::kRowwise
                                       : MatrixFormat::kRowwisePartitioned;
  lp.a_matrix_.num_col_ = in.h();
  lp.a_matrix_.num_row_ = in.h();
  lp.a_matrix_.start_ = in.vi();
  lp.a_matrix_.index_ = in.vi();
  lp.a_matrix_.value_ = in.vd();
  lp.col_cost_ = in.vd();
  lp.col_lower_ = in.vd();
  lp.col_upper_ = in.vd();
  lp.row_lower_ = in.vd();
  lp.row_upper_ = in.vd();
  return lp;
}

void prog_features(In8& in, Dump& o) {
  while (in.more()) {
    const HighsLp lp = read_lp8(in);
    const std::vector<HighsInt> strategies = in.vi();
    const bool features = in.i() != 0;
    if (features) {
      const HighsLpFeatures f = computeLpFeatures(lp);
      const std::vector<std::pair<std::string, double>> v =
          highsLpFeatureVector(f);
      o.i("features", (long long)v.size());
      for (const auto& nv : v) o.d(nv.first.c_str(), nv.second);
    }
    for (HighsInt s : strategies)
      o.i("select", (long long)selectSolver(lp, SolverSelectStrategy(s)));
  }
  o.vs("names", highsLpFeatureNames());
  HighsLpFeatures zero;
  o.i("default_features", (long long)highsLpFeatureVector(zero).size());
}

template <class T>
std::vector<long long> as_ll(const T* p, size_t n) {
  std::vector<long long> v;
  for (size_t k = 0; k < n; k++) v.push_back((long long)p[k]);
  return v;
}

void dump_model_table(Dump& o, const char* name,
                      const HighsSolverSelectModel& m, size_t num_node) {
  std::string p(name);
  o.i((p + ".num_solver").c_str(), m.num_solver);
  o.vi((p + ".solver").c_str(), as_ll(m.solver, m.num_solver));
  o.vd((p + ".initial").c_str(),
       std::vector<double>(m.initial, m.initial + m.num_solver));
  o.d((p + ".learning_rate").c_str(), m.learning_rate);
  o.i((p + ".num_tree").c_str(), m.num_tree);
  o.vi((p + ".root").c_str(), as_ll(m.root, m.num_solver * m.num_tree));
  o.i((p + ".num_node").c_str(), (long long)num_node);
  o.vi((p + ".left").c_str(), as_ll(m.left, num_node));
  o.vi((p + ".right").c_str(), as_ll(m.right, num_node));
  o.vi((p + ".feature").c_str(), as_ll(m.feature, num_node));
  o.vd((p + ".threshold").c_str(),
       std::vector<double>(m.threshold, m.threshold + num_node));
  o.vd((p + ".value").c_str(),
       std::vector<double>(m.value, m.value + num_node));
  o.d((p + ".min_num_nz").c_str(), m.min_num_nz);
}

void prog_tables(Dump& o) {
  dump_model_table(o, "s1", kS1Model, sizeof(kS1Left) / sizeof(kS1Left[0]));
  dump_model_table(o, "s2", kS2Model, sizeof(kS2Left) / sizeof(kS2Left[0]));
}

void prog_external(Dump& o) {
  using namespace HighsExtras;
  o.i("hipo", HighsExternalApi::isAvailable<HighsExtras::hipo>());
  o.i("amd", HighsExternalApi::isAvailable<amd>());
  o.i("blas", HighsExternalApi::isAvailable<blas>());
  o.i("metis", HighsExternalApi::isAvailable<metis>());
  o.i("rcm", HighsExternalApi::isAvailable<rcm>());
  o.i("qdldl", HighsExternalApi::isAvailable<qdldl>());
  o.i("pdqsort", HighsExternalApi::isAvailable<pdqsort>());
  o.i("zstr", HighsExternalApi::isAvailable<zstr>());
  o.i("zlib", HighsExternalApi::isAvailable<zlib>());
  o.i("cuda", HighsExternalApi::isAvailable<cuda>());
  o.i("hipo_pdqsort", HighsExternalApi::isAvailable<HighsExtras::hipo, pdqsort>());
  o.i("pdqsort_zstr", HighsExternalApi::isAvailable<pdqsort, zstr>());
}

// Program 4: tasks, each a list of operations run in a body that opens a
// TaskGroup (closed by its destructor at the end of the body):
//   0 v: record v          1 j: tg.spawn(task j)     2: tg.sync()
//   3: tg.taskWait()       4: tg.cancel()
//   5 s e g: for_each(s, e, record the chunk, g)
//   6 j: highs::parallel::spawn(task j)              7: highs::parallel::sync()
//   8: record 1000000 + the deque head               9 j: run task j inline
struct TaskProgram {
  std::vector<std::vector<int64_t>> tasks;
  std::vector<int64_t> trace;
};
thread_local TaskProgram* g_tasks = nullptr;

void run_task(int64_t k) {
  highs::parallel::TaskGroup tg;
  const std::vector<int64_t>& ops = g_tasks->tasks[k];
  std::vector<int64_t>& trace = g_tasks->trace;
  size_t p = 0;
  while (p < ops.size()) {
    const int64_t code = ops[p++];
    switch (code) {
      case 0: trace.push_back(ops[p++]); break;
      case 1: {
        const int64_t j = ops[p++];
        tg.spawn([j]() { run_task(j); });
        break;
      }
      case 2: tg.sync(); break;
      case 3: tg.taskWait(); break;
      case 4: tg.cancel(); break;
      case 5: {
        const HighsInt s = HighsInt(ops[p++]);
        const HighsInt e = HighsInt(ops[p++]);
        const HighsInt g = HighsInt(ops[p++]);
        highs::parallel::for_each(
            s, e,
            [&](HighsInt start, HighsInt end) {
              trace.push_back(-1);
              trace.push_back(start);
              trace.push_back(end);
            },
            g);
        break;
      }
      case 6: {
        const int64_t j = ops[p++];
        highs::parallel::spawn([j]() { run_task(j); });
        break;
      }
      case 7: highs::parallel::sync(); break;
      case 8:
        trace.push_back(
            1000000 +
            HighsTaskExecutor::getThisWorkerDeque()->getCurrentHead());
        break;
      default: run_task(ops[p++]); break;
    }
  }
}

void prog_parallel(In8& in, Dump& o) {
  // One thread, the port's serial semantics (R11); as the other shims, the
  // scheduler stays initialised.
  highs::parallel::initialize_scheduler(1);
  TaskProgram prog;
  const int64_t num_task = in.i();
  for (int64_t k = 0; k < num_task; k++) {
    const int64_t n = in.i();
    std::vector<int64_t> ops;
    for (int64_t q = 0; q < n; q++) ops.push_back(in.i());
    prog.tasks.push_back(ops);
  }
  g_tasks = &prog;
  o.i("num_threads", highs::parallel::num_threads());
  o.i("thread_num", highs::parallel::thread_num());
  o.i("head", HighsTaskExecutor::getThisWorkerDeque()->getCurrentHead());
  run_task(0);
  o.i("head", HighsTaskExecutor::getThisWorkerDeque()->getCurrentHead());
  o.vi("trace", prog.trace);
  g_tasks = nullptr;
}

}  // namespace

extern "C" {

// Runs a Phase 8 program; the dump is returned in malloc'd memory.
void oracle8_run(int32_t prog, const int64_t* ia, int64_t ni, const double* da,
                 int64_t nd, char** dump, size_t* dump_len) {
  In8 in;
  in.ia = ia;
  in.ni = ni;
  in.da = da;
  in.nd = nd;
  in.sa = nullptr;
  in.ns = 0;
  Dump o;
  switch (prog) {
    case 1: prog_features(in, o); break;
    case 2: prog_tables(o); break;
    case 3: prog_external(o); break;
    case 4: prog_parallel(in, o); break;
  }
  *dump = to_malloc8(o.s, dump_len);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Program 8 (stage 8b): operations on a Highs object, through its public API
// only (and reads of public members of what its getters return). The object
// lives in zero-filled memory, as the port's members without initialisers
// start at zero (HighsRunData::valid, ICrashInfo, HighsIis::status_, the
// standard-form offset, HEkk's: H31, H42, H47). Files are named relative to
// a per-program directory: a string that starts with '@' is "<dir>/" and
// the rest; other strings are used as they are. Everything the object logs
// goes to standard output (captured from a memory stream), to the log
// callback set by setLogCallback (captured as type|message\x1f) and to the
// log file (compared as a file by the test). After each operation the
// status and out-parameters, then the whole observable state, are dumped.

namespace {

std::string g_log8;
std::string g_dir8;

void log_cb8(HighsLogType type, const char* msg, void*) {
  g_log8 += std::to_string(int(type));
  g_log8 += '|';
  g_log8 += msg;
  g_log8 += '\x1f';
}

struct In8b {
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
  std::string path() {
    std::string r = s();
    if (!r.empty() && r[0] == '@') return g_dir8 + "/" + r.substr(1);
    return r;
  }
  std::vector<HighsInt> vi() {
    int64_t n = i();
    std::vector<HighsInt> v;
    for (int64_t k = 0; k < n; k++) v.push_back(h());
    return v;
  }
  std::vector<double> vd() {
    int64_t n = i();
    std::vector<double> v;
    for (int64_t k = 0; k < n; k++) v.push_back(d());
    return v;
  }
  std::vector<std::string> vs() {
    int64_t n = i();
    std::vector<std::string> v;
    for (int64_t k = 0; k < n; k++) v.push_back(s());
    return v;
  }
};

// An array passed by pointer: a presence flag, then the values. The
// storage has one spare element, so that a present empty array is not a
// null pointer.
template <class T>
struct Arr {
  bool present = false;
  std::vector<T> v;
  const T* ptr() const { return present ? v.data() : nullptr; }
};

Arr<HighsInt> arr_i(In8b& in) {
  Arr<HighsInt> a;
  a.present = in.i() != 0;
  a.v = in.vi();
  a.v.reserve(a.v.size() + 1);
  a.v.push_back(0);
  return a;
}

Arr<double> arr_d(In8b& in) {
  Arr<double> a;
  a.present = in.i() != 0;
  a.v = in.vd();
  a.v.reserve(a.v.size() + 1);
  a.v.push_back(0);
  return a;
}

HighsLp read_lp8b(In8b& in) {
  HighsLp lp;
  lp.num_col_ = in.h();
  lp.num_row_ = in.h();
  lp.col_cost_ = in.vd();
  lp.col_lower_ = in.vd();
  lp.col_upper_ = in.vd();
  lp.row_lower_ = in.vd();
  lp.row_upper_ = in.vd();
  const int64_t format = in.i();
  lp.a_matrix_.format_ = format == 1   ? MatrixFormat::kColwise
                         : format == 2 ? MatrixFormat::kRowwise
                                       : MatrixFormat::kRowwisePartitioned;
  lp.a_matrix_.num_col_ = in.h();
  lp.a_matrix_.num_row_ = in.h();
  lp.a_matrix_.start_ = in.vi();
  lp.a_matrix_.index_ = in.vi();
  lp.a_matrix_.value_ = in.vd();
  lp.sense_ = in.i() < 0 ? ObjSense::kMaximize : ObjSense::kMinimize;
  lp.offset_ = in.d();
  lp.model_name_ = in.s();
  lp.objective_name_ = in.s();
  lp.col_names_ = in.vs();
  lp.row_names_ = in.vs();
  const std::vector<HighsInt> integrality = in.vi();
  for (HighsInt t : integrality) lp.integrality_.push_back(HighsVarType(t));
  return lp;
}

HighsHessian read_hessian8b(In8b& in) {
  HighsHessian hessian;
  hessian.dim_ = in.h();
  hessian.format_ =
      in.i() == 1 ? HessianFormat::kTriangular : HessianFormat::kSquare;
  hessian.start_ = in.vi();
  hessian.index_ = in.vi();
  hessian.value_ = in.vd();
  return hessian;
}

HighsModel read_model8b(In8b& in) {
  HighsModel model;
  model.lp_ = read_lp8b(in);
  model.hessian_ = read_hessian8b(in);
  return model;
}

HighsLinearObjective read_objective8b(In8b& in) {
  HighsLinearObjective lo;
  lo.weight = in.d();
  lo.offset = in.d();
  lo.coefficients = in.vd();
  lo.abs_tolerance = in.d();
  lo.rel_tolerance = in.d();
  lo.priority = in.h();
  return lo;
}

HighsBasis read_basis8b(In8b& in) {
  HighsBasis b;
  b.valid = in.i() != 0;
  b.alien = in.i() != 0;
  b.useful = in.i() != 0;
  b.was_alien = in.i() != 0;
  b.debug_id = in.h();
  b.debug_update_count = in.h();
  b.debug_origin_name = in.s();
  for (HighsInt v : in.vi()) b.col_status.push_back(HighsBasisStatus(v));
  for (HighsInt v : in.vi()) b.row_status.push_back(HighsBasisStatus(v));
  return b;
}

HighsSolution read_solution8b(In8b& in) {
  HighsSolution sol;
  sol.value_valid = in.i() != 0;
  sol.dual_valid = in.i() != 0;
  sol.col_value = in.vd();
  sol.col_dual = in.vd();
  sol.row_value = in.vd();
  sol.row_dual = in.vd();
  return sol;
}

// A Hessian oracle over a dense matrix q (q[row * dim + col]), as in
// phase5.cpp, with the product call made unsupported on request.
struct OracleQ8 {
  HighsInt dim = 0;
  std::vector<double> q;
  bool product_ok = true;
};

HighsInt oracle_call8(const HighsInt call_type, const HighsInt* x_num_entries,
                      const HighsInt* x_index, const double* x_value,
                      HighsInt* hx_num_entries, HighsInt* hx_index,
                      double* hx_value, void* data) {
  const OracleQ8& oq = *static_cast<const OracleQ8*>(data);
  const HighsInt d = oq.dim;
  if (call_type == kHessianOracleCallTypeEntry) {
    HighsInt col = x_index[0], row = hx_index[0];
    hx_value[0] = oq.q[row * d + col];
    return 0;
  }
  if (call_type == kHessianOracleCallTypeColumn) {
    HighsInt col = x_index[0];
    HighsInt n = 0;
    for (HighsInt r = 0; r < d; r++) {
      double v = oq.q[r * d + col];
      if (v != 0) {
        hx_index[n] = r;
        hx_value[n] = v;
        n++;
      }
    }
    *hx_num_entries = n;
    return 0;
  }
  if (!oq.product_ok) return 1;
  if (x_num_entries) {
    if (*x_num_entries == 0) return 0;
    for (HighsInt r = 0; r < d; r++) hx_value[r] = 0;
    for (HighsInt k = 0; k < *x_num_entries; k++) {
      HighsInt c = x_index[k];
      for (HighsInt r = 0; r < d; r++) hx_value[r] += oq.q[r * d + c] * x_value[c];
    }
  } else {
    for (HighsInt r = 0; r < d; r++) {
      double s = 0;
      for (HighsInt c = 0; c < d; c++) s += oq.q[r * d + c] * x_value[c];
      hx_value[r] = s;
    }
  }
  return 0;
}

void dump_basis8(Dump& o, const HighsBasis& b) {
  o.i("basis.valid", b.valid);
  o.i("basis.alien", b.alien);
  o.i("basis.useful", b.useful);
  o.i("basis.was_alien", b.was_alien);
  o.i("basis.debug_id", b.debug_id);
  o.i("basis.debug_update_count", b.debug_update_count);
  o.str("basis.debug_origin_name", b.debug_origin_name);
  std::vector<HighsInt> c, r;
  for (auto s : b.col_status) c.push_back((HighsInt)s);
  for (auto s : b.row_status) r.push_back((HighsInt)s);
  o.vi("basis.col_status", c);
  o.vi("basis.row_status", r);
}

void dump_solution8(Dump& o, const HighsSolution& s) {
  o.i("solution.value_valid", s.value_valid);
  o.i("solution.dual_valid", s.dual_valid);
  o.vd("solution.col_value", s.col_value);
  o.vd("solution.col_dual", s.col_dual);
  o.vd("solution.row_value", s.row_value);
  o.vd("solution.row_dual", s.row_dual);
}

void dump_objective8(Dump& o, const HighsLinearObjective& lo) {
  o.d("lo.weight", lo.weight);
  o.d("lo.offset", lo.offset);
  o.vd("lo.coefficients", lo.coefficients);
  o.d("lo.abs_tolerance", lo.abs_tolerance);
  o.d("lo.rel_tolerance", lo.rel_tolerance);
  o.i("lo.priority", lo.priority);
}

void dump_options8(Dump& o, const HighsOptions& opt) {
  for (OptionRecord* r : opt.records) {
    const std::string k = "opt." + r->name;
    switch (r->type) {
      case HighsOptionType::kBool:
        o.i(k.c_str(), *static_cast<OptionRecordBool*>(r)->value);
        break;
      case HighsOptionType::kInt:
        o.i(k.c_str(), *static_cast<OptionRecordInt*>(r)->value);
        break;
      case HighsOptionType::kDouble:
        o.d(k.c_str(), *static_cast<OptionRecordDouble*>(r)->value);
        break;
      default:
        o.str(k.c_str(), *static_cast<OptionRecordString*>(r)->value);
        break;
    }
  }
  o.i("opt.log_stream", opt.log_options.log_stream != nullptr);
  o.i("opt.user_log_callback", opt.log_options.user_log_callback != nullptr);
}

void dump_state8(Dump& o, Highs& h) {
  o.i("model_status", (int)h.getModelStatus());
  o.i("presolve_status", (int)h.getModelPresolveStatus());
  dump_model(o, h.getModel());
  o.i("num_col", h.getNumCol());
  o.i("num_row", h.getNumRow());
  o.i("num_nz", h.getNumNz());
  o.i("hessian_num_nz", h.getHessianNumNz());
  o.d("objective_value", h.getObjectiveValue());
  dump_model(o, h.getPresolvedModel());
  const HighsLp& iis = h.getIisLp();
  o.i("iis.num_col_", iis.num_col_);
  o.i("iis.num_row_", iis.num_row_);
  o.str("iis.a_matrix_.name_", iis.a_matrix_.name_);
  const HighsInt num_lo = h.getNumLinearObjectives();
  o.i("num_linear_objectives", num_lo);
  for (HighsInt k = 0; k < num_lo; k++) dump_objective8(o, h.getLinearObjective(k));
  dump_basis8(o, h.getBasis());
  dump_solution8(o, h.getSolution());
  const HighsInfo& info = h.getInfo();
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
  const HighsRunData& rd = h.getRunData();
  o.i("run_data.valid", rd.valid);
  for (auto* r : rd.records) {
    std::string k = "run_data." + r->name;
    if (int(r->type) == -1)
      o.i(k.c_str(), (long long)*static_cast<RunDataRecordInt64*>(r)->value);
    else if (int(r->type) == 1)
      o.i(k.c_str(), (long long)*static_cast<RunDataRecordInt*>(r)->value);
    else
      o.d(k.c_str(), *static_cast<RunDataRecordDouble*>(r)->value);
  }
  dump_options8(o, h.getOptions());
  o.i("has_invert", h.hasInvert());
  const HighsSimplexStats& ss = h.getSimplexStats();
  o.i("ss.valid", ss.valid);
  o.i("ss.iteration_count", ss.iteration_count);
  o.i("ss.num_invert", ss.num_invert);
  o.i("ss.last_invert_num_el", ss.last_invert_num_el);
  o.i("ss.last_factored_basis_num_el", ss.last_factored_basis_num_el);
  o.d("ss.col_aq_density", ss.col_aq_density);
  o.d("ss.row_ep_density", ss.row_ep_density);
  o.d("ss.row_ap_density", ss.row_ap_density);
  o.d("ss.row_DSE_density", ss.row_DSE_density);
  const HotStart& hs = h.getHotStart();
  o.i("hot_start.valid", hs.valid);
  o.i("hot_start.refactor_info.use", hs.refactor_info.use);
  o.vi("hot_start.refactor_info.pivot_row", hs.refactor_info.pivot_row);
  o.i("hot_start.nonbasicMove", (long long)hs.nonbasicMove.size());
  o.i("dual_edge_weights", h.getDualEdgeWeights() != nullptr);
  if (h.hasInvert()) {
    const HighsInt* bv = h.getBasicVariablesArray();
    o.vi("basic_variables",
         std::vector<HighsInt>(bv, bv + h.getNumRow()));
  }
  o.vd("primal_phase1_dual", h.getPrimalPhase1Dual());
  o.i("saved_mip_solutions", (long long)h.getSavedMipSolutions().size());
  const ICrashInfo& ic = h.getICrashInfo();
  o.i("icrash.num_iterations", ic.num_iterations);
  o.d("icrash.final_lp_objective", ic.final_lp_objective);
  o.d("icrash.final_quadratic_objective", ic.final_quadratic_objective);
  o.d("icrash.final_residual_norm_2", ic.final_residual_norm_2);
  o.d("icrash.starting_weight", ic.starting_weight);
  o.d("icrash.final_weight", ic.final_weight);
  o.i("icrash.details", (long long)ic.details.size());
  o.vd("icrash.x_values", ic.x_values);
  o.d("icrash.total_time", ic.total_time);
  o.i("presolve_log.rule", (long long)h.getPresolveLog().rule.size());
  o.d("run_time", h.getRunTime());
  o.i("num_options", h.getNumOptions());
  o.d("infinity", h.getInfinity());
  o.i("sizeof_highs_int", h.getSizeofHighsInt());
}

// Stage 8c: the user callback (setCallback). A logging call is recorded
// in the log text (as "cb|log_type|message\x1f", interleaved with the log
// callback's records; its input is null), any other call in the dump of the
// operation: the type, the message, the data_out fields that the callers
// set for an LP (clearHighsCallbackOutput and the iteration count), and
// the input. At the call numbered interrupt_at the callback sets
// user_interrupt; with reset, it clears it at every other call.
struct Cb8 {
  int64_t interrupt_at = -1;
  bool reset = false;
  int64_t calls = 0;
};
Cb8 g_cb8;
Dump g_cbdump8;

void user_cb8(int type, const std::string& message,
              const HighsCallbackOutput* out, HighsCallbackInput* in, void*) {
  if (type == kCallbackLogging) {
    g_log8 += "cb|";
    g_log8 += std::to_string(int(out->log_type));
    g_log8 += '|';
    g_log8 += message;
    g_log8 += '\x1f';
    return;
  }
  Dump& o = g_cbdump8;
  o.i("cb.type", type);
  o.str("cb.message", message);
  o.i("cb.log_type", int(out->log_type));
  o.d("cb.running_time", out->running_time);
  o.i("cb.simplex_iteration_count", out->simplex_iteration_count);
  o.i("cb.ipm_iteration_count", out->ipm_iteration_count);
  o.i("cb.pdlp_iteration_count", out->pdlp_iteration_count);
  o.i("cb.qpasm_iteration_count", out->qpasm_iteration_count);
  o.d("cb.objective_function_value", out->objective_function_value);
  o.i("cb.mip_node_count", (long long)out->mip_node_count);
  o.i("cb.mip_total_lp_iterations", (long long)out->mip_total_lp_iterations);
  o.d("cb.mip_primal_bound", out->mip_primal_bound);
  o.d("cb.mip_dual_bound", out->mip_dual_bound);
  o.d("cb.mip_gap", out->mip_gap);
  o.i("cb.mip_solution", (long long)out->mip_solution.size());
  o.i("cb.cutpool_num_col", out->cutpool_num_col);
  o.i("cb.cutpool_num_cut", out->cutpool_num_cut);
  o.i("cb.cutpool_start", (long long)out->cutpool_start.size());
  o.i("cb.qp_solution", (long long)out->qp_solution.size());
  o.i("cb.external_solution_query_origin",
      (int)out->external_solution_query_origin);
  o.i("cb.in.user_interrupt", in->user_interrupt);
  o.i("cb.in.user_has_solution", in->user_has_solution);
  o.vd("cb.in.user_solution", in->user_solution);
  g_cb8.calls++;
  if (g_cb8.calls == g_cb8.interrupt_at)
    in->user_interrupt = true;
  else if (g_cb8.reset)
    in->user_interrupt = false;
  o.i("cb.out.user_interrupt", in->user_interrupt);
}

void c_cb8(int, const char*, const HighsCallbackDataOut*, HighsCallbackDataIn*,
           void*) {}

bool is_time_name8(const std::string& name) {
  return name == "presolve_time" || name == "solve_time" ||
         name == "postsolve_time";
}

struct HighsBox {
  Highs* p = nullptr;
  void make() {
    void* mem = calloc(1, sizeof(Highs));
    p = new (mem) Highs();
  }
  void destroy() {
    if (!p) return;
    p->~Highs();
    free(p);
    p = nullptr;
  }
};

HighsOptions read_pass_options8(In8b& in, Highs& h) {
  HighsOptions opt;
  if (in.i() != 0) opt = h.getOptions();
  const int64_t k = in.i();
  for (int64_t q = 0; q < k; q++) {
    OptionRecord* r = opt.records[in.i()];
    switch (r->type) {
      case HighsOptionType::kBool:
        *static_cast<OptionRecordBool*>(r)->value = in.i() != 0;
        break;
      case HighsOptionType::kInt:
        *static_cast<OptionRecordInt*>(r)->value = in.h();
        break;
      case HighsOptionType::kDouble:
        *static_cast<OptionRecordDouble*>(r)->value = in.d();
        break;
      default:
        *static_cast<OptionRecordString*>(r)->value = in.s();
        break;
    }
  }
  return opt;
}

// Stage 8d: the model-change API (operations 82 to 123). A caller's output
// array: a presence flag and a capacity; it is filled with a sentinel, has
// one spare element (so that a present array of capacity 0 is not null) and
// is dumped whole after the call.
template <class T>
struct Out8 {
  bool present = false;
  std::vector<T> v;
  size_t cap = 0;
  T* ptr() { return present ? v.data() : nullptr; }
};

template <class T>
Out8<T> out8(In8b& in, T sentinel) {
  Out8<T> a;
  a.present = in.i() != 0;
  a.cap = size_t(in.i());
  a.v.assign(a.cap + 1, sentinel);
  return a;
}

template <class T>
void dump_out8(Dump& o, const char* k, const Out8<T>& a) {
  if (!a.present) return;
  std::vector<T> w(a.v.begin(), a.v.begin() + a.cap);
  o.vi(k, w);
}

void dump_out8d(Dump& o, const char* k, const Out8<double>& a) {
  if (!a.present) return;
  std::vector<double> w(a.v.begin(), a.v.begin() + a.cap);
  o.vd(k, w);
}

Arr<HighsVarType> arr_t8(In8b& in) {
  Arr<HighsInt> a = arr_i(in);
  Arr<HighsVarType> t;
  t.present = a.present;
  for (HighsInt x : a.v) t.v.push_back(HighsVarType(x));
  return t;
}

// getCols/getRows: the selection is read by the caller; then the six
// outputs (getRows ignores the cost); then the call and the dump.
struct GetOut8 {
  Out8<double> cost, lower, upper;
  Out8<HighsInt> start, index;
  Out8<double> value;
};

GetOut8 get_out8(In8b& in) {
  GetOut8 g;
  g.cost = out8<double>(in, -7.5);
  g.lower = out8<double>(in, -7.5);
  g.upper = out8<double>(in, -7.5);
  g.start = out8<HighsInt>(in, -7);
  g.index = out8<HighsInt>(in, -7);
  g.value = out8<double>(in, -7.5);
  return g;
}

void dump_get8(Dump& o, HighsInt num, HighsInt num_nz, const GetOut8& g,
               bool cols) {
  o.i("num", num);
  o.i("num_nz", num_nz);
  if (cols) dump_out8d(o, "out.cost", g.cost);
  dump_out8d(o, "out.lower", g.lower);
  dump_out8d(o, "out.upper", g.upper);
  dump_out8(o, "out.start", g.start);
  dump_out8(o, "out.index", g.index);
  dump_out8d(o, "out.value", g.value);
}

bool step8d(In8b& in, Dump& o, Highs& h, int64_t op, HighsStatus& st) {
  switch (op) {
    case 82: {
      const double cost = in.d(), lower = in.d(), upper = in.d();
      const HighsInt nnz = in.h();
      Arr<HighsInt> index = arr_i(in);
      Arr<double> value = arr_d(in);
      st = h.addCol(cost, lower, upper, nnz, index.ptr(), value.ptr());
      break;
    }
    case 83: {
      const HighsInt n = in.h();
      Arr<double> cost = arr_d(in), lower = arr_d(in), upper = arr_d(in);
      const HighsInt nnz = in.h();
      Arr<HighsInt> start = arr_i(in), index = arr_i(in);
      Arr<double> value = arr_d(in);
      st = h.addCols(n, cost.ptr(), lower.ptr(), upper.ptr(), nnz, start.ptr(),
                     index.ptr(), value.ptr());
      break;
    }
    case 84: {
      const double lower = in.d(), upper = in.d();
      st = h.addVar(lower, upper);
      break;
    }
    case 85: {
      const HighsInt n = in.h();
      Arr<double> lower = arr_d(in), upper = arr_d(in);
      st = h.addVars(n, lower.ptr(), upper.ptr());
      break;
    }
    case 86: {
      const double lower = in.d(), upper = in.d();
      const HighsInt nnz = in.h();
      Arr<HighsInt> index = arr_i(in);
      Arr<double> value = arr_d(in);
      st = h.addRow(lower, upper, nnz, index.ptr(), value.ptr());
      break;
    }
    case 87: {
      const HighsInt n = in.h();
      Arr<double> lower = arr_d(in), upper = arr_d(in);
      const HighsInt nnz = in.h();
      Arr<HighsInt> start = arr_i(in), index = arr_i(in);
      Arr<double> value = arr_d(in);
      st = h.addRows(n, lower.ptr(), upper.ptr(), nnz, start.ptr(), index.ptr(),
                     value.ptr());
      break;
    }
    case 88: st = h.changeObjectiveSense(ObjSense(in.i())); break;
    case 89: st = h.changeObjectiveOffset(in.d()); break;
    case 90: {
      const HighsInt col = in.h();
      st = h.changeColIntegrality(col, HighsVarType(in.i()));
      break;
    }
    case 91: {
      const HighsInt from = in.h(), to = in.h();
      Arr<HighsVarType> t = arr_t8(in);
      st = h.changeColsIntegrality(from, to, t.ptr());
      break;
    }
    case 92: {
      const HighsInt n = in.h();
      Arr<HighsInt> set = arr_i(in);
      Arr<HighsVarType> t = arr_t8(in);
      st = h.changeColsIntegrality(n, set.ptr(), t.ptr());
      break;
    }
    case 93: {
      Arr<HighsInt> mask = arr_i(in);
      Arr<HighsVarType> t = arr_t8(in);
      st = h.changeColsIntegrality(mask.ptr(), t.ptr());
      break;
    }
    case 94: {
      const HighsInt col = in.h();
      st = h.changeColCost(col, in.d());
      break;
    }
    case 95: {
      const HighsInt from = in.h(), to = in.h();
      Arr<double> c = arr_d(in);
      st = h.changeColsCost(from, to, c.ptr());
      break;
    }
    case 96: {
      const HighsInt n = in.h();
      Arr<HighsInt> set = arr_i(in);
      Arr<double> c = arr_d(in);
      st = h.changeColsCost(n, set.ptr(), c.ptr());
      break;
    }
    case 97: {
      Arr<HighsInt> mask = arr_i(in);
      Arr<double> c = arr_d(in);
      st = h.changeColsCost(mask.ptr(), c.ptr());
      break;
    }
    case 98:
    case 102: {
      const HighsInt ix = in.h();
      const double lower = in.d(), upper = in.d();
      st = op == 98 ? h.changeColBounds(ix, lower, upper)
                    : h.changeRowBounds(ix, lower, upper);
      break;
    }
    case 99:
    case 103: {
      const HighsInt from = in.h(), to = in.h();
      Arr<double> lower = arr_d(in), upper = arr_d(in);
      st = op == 99 ? h.changeColsBounds(from, to, lower.ptr(), upper.ptr())
                    : h.changeRowsBounds(from, to, lower.ptr(), upper.ptr());
      break;
    }
    case 100:
    case 104: {
      const HighsInt n = in.h();
      Arr<HighsInt> set = arr_i(in);
      Arr<double> lower = arr_d(in), upper = arr_d(in);
      st = op == 100
               ? h.changeColsBounds(n, set.ptr(), lower.ptr(), upper.ptr())
               : h.changeRowsBounds(n, set.ptr(), lower.ptr(), upper.ptr());
      break;
    }
    case 101:
    case 105: {
      Arr<HighsInt> mask = arr_i(in);
      Arr<double> lower = arr_d(in), upper = arr_d(in);
      st = op == 101
               ? h.changeColsBounds(mask.ptr(), lower.ptr(), upper.ptr())
               : h.changeRowsBounds(mask.ptr(), lower.ptr(), upper.ptr());
      break;
    }
    case 106: {
      const HighsInt row = in.h(), col = in.h();
      st = h.changeCoeff(row, col, in.d());
      break;
    }
    case 107:
    case 110: {
      const HighsInt from = in.h(), to = in.h();
      GetOut8 g = get_out8(in);
      HighsInt num = -5, num_nz = -5;
      if (op == 107)
        st = h.getCols(from, to, num, g.cost.ptr(), g.lower.ptr(),
                       g.upper.ptr(), num_nz, g.start.ptr(), g.index.ptr(),
                       g.value.ptr());
      else
        st = h.getRows(from, to, num, g.lower.ptr(), g.upper.ptr(), num_nz,
                       g.start.ptr(), g.index.ptr(), g.value.ptr());
      dump_get8(o, num, num_nz, g, op == 107);
      break;
    }
    case 108:
    case 111: {
      const HighsInt n = in.h();
      Arr<HighsInt> set = arr_i(in);
      GetOut8 g = get_out8(in);
      HighsInt num = -5, num_nz = -5;
      if (op == 108)
        st = h.getCols(n, set.ptr(), num, g.cost.ptr(), g.lower.ptr(),
                       g.upper.ptr(), num_nz, g.start.ptr(), g.index.ptr(),
                       g.value.ptr());
      else
        st = h.getRows(n, set.ptr(), num, g.lower.ptr(), g.upper.ptr(), num_nz,
                       g.start.ptr(), g.index.ptr(), g.value.ptr());
      dump_get8(o, num, num_nz, g, op == 108);
      break;
    }
    case 109:
    case 112: {
      Arr<HighsInt> mask = arr_i(in);
      GetOut8 g = get_out8(in);
      HighsInt num = -5, num_nz = -5;
      if (op == 109)
        st = h.getCols(mask.ptr(), num, g.cost.ptr(), g.lower.ptr(),
                       g.upper.ptr(), num_nz, g.start.ptr(), g.index.ptr(),
                       g.value.ptr());
      else
        st = h.getRows(mask.ptr(), num, g.lower.ptr(), g.upper.ptr(), num_nz,
                       g.start.ptr(), g.index.ptr(), g.value.ptr());
      dump_get8(o, num, num_nz, g, op == 109);
      break;
    }
    case 113: {
      const HighsInt row = in.h(), col = in.h();
      double v = -7.5;
      st = h.getCoeff(row, col, v);
      o.d("value", v);
      break;
    }
    case 114:
    case 118: {
      const HighsInt from = in.h(), to = in.h();
      st = op == 114 ? h.deleteCols(from, to) : h.deleteRows(from, to);
      break;
    }
    case 115:
    case 119: {
      const HighsInt n = in.h();
      Arr<HighsInt> set = arr_i(in);
      st = op == 115 ? h.deleteCols(n, set.ptr()) : h.deleteRows(n, set.ptr());
      break;
    }
    case 116:
    case 120: {
      Arr<HighsInt> mask = arr_i(in);
      HighsInt* m = mask.present ? mask.v.data() : nullptr;
      st = op == 116 ? h.deleteCols(m) : h.deleteRows(m);
      if (mask.present) {
        std::vector<HighsInt> w(mask.v.begin(), mask.v.end() - 1);
        o.vi("mask", w);
      }
      break;
    }
    case 117: {
      const int64_t kind = in.i();
      if (kind == 0) {
        const HighsInt from = in.h(), to = in.h();
        st = h.deleteVars(from, to);
      } else if (kind == 1) {
        const HighsInt n = in.h();
        Arr<HighsInt> set = arr_i(in);
        st = h.deleteVars(n, set.ptr());
      } else {
        Arr<HighsInt> mask = arr_i(in);
        HighsInt* m = mask.present ? mask.v.data() : nullptr;
        st = h.deleteVars(m);
        if (mask.present) {
          std::vector<HighsInt> w(mask.v.begin(), mask.v.end() - 1);
          o.vi("mask", w);
        }
      }
      break;
    }
    case 121: {
      const HighsInt col = in.h();
      st = h.scaleCol(col, in.d());
      break;
    }
    case 122: {
      const HighsInt row = in.h();
      st = h.scaleRow(row, in.d());
      break;
    }
    case 123: {
      ObjSense sense = ObjSense(7);
      double offset = -7.5;
      HighsStatus s1 = h.getObjectiveSense(sense);
      HighsStatus s2 = h.getObjectiveOffset(offset);
      o.i("sense", int(sense));
      o.i("status_sense", int(s1));
      o.d("offset", offset);
      st = s2;
      break;
    }
    default:
      return false;
  }
  return true;
}

// Stage 8e: the basis and analysis API (operations 124 to 147). Outputs
// are Out8 arrays (presence, capacity, sentinel, dumped whole); a
// HighsInt* output is a presence flag and a sentinel; an HVector buffer is
// set up with a size from the program. After each operation, besides the
// state of dump_state8: every output of the call, and the IIS LP in full.
void dump_hvector8(Dump& o, const HVector& v) {
  o.i("hv.size", v.size);
  o.i("hv.count", v.count);
  std::vector<HighsInt> idx;
  for (HighsInt k = 0; k < v.count && k < (HighsInt)v.index.size(); k++)
    idx.push_back(v.index[k]);
  o.vi("hv.index", idx);
  o.vd("hv.array", v.array);
  o.d("hv.synthetic_tick", v.synthetic_tick);
  o.i("hv.packFlag", v.packFlag);
}

void dump_ranging_record8(Dump& o, const std::string& k,
                          const HighsRangingRecord& r) {
  o.vd((k + ".value_").c_str(), r.value_);
  o.vd((k + ".objective_").c_str(), r.objective_);
  o.vi((k + ".in_var_").c_str(), r.in_var_);
  o.vi((k + ".ou_var_").c_str(), r.ou_var_);
}

void dump_ranging8(Dump& o, const HighsRanging& r) {
  o.i("ranging.valid", r.valid);
  dump_ranging_record8(o, "ranging.col_cost_up", r.col_cost_up);
  dump_ranging_record8(o, "ranging.col_cost_dn", r.col_cost_dn);
  dump_ranging_record8(o, "ranging.col_bound_up", r.col_bound_up);
  dump_ranging_record8(o, "ranging.col_bound_dn", r.col_bound_dn);
  dump_ranging_record8(o, "ranging.row_bound_up", r.row_bound_up);
  dump_ranging_record8(o, "ranging.row_bound_dn", r.row_bound_dn);
}

void dump_iis8(Dump& o, const HighsIis& iis) {
  o.i("iis.valid_", iis.valid_);
  o.i("iis.status_", iis.status_);
  o.i("iis.strategy_", iis.strategy_);
  o.vi("iis.col_index_", iis.col_index_);
  o.vi("iis.row_index_", iis.row_index_);
  o.vi("iis.col_bound_", iis.col_bound_);
  o.vi("iis.row_bound_", iis.row_bound_);
  o.vi("iis.col_status_", iis.col_status_);
  o.vi("iis.row_status_", iis.row_status_);
  const HighsIisInfo& f = iis.info_;
  o.i("iis.info.num_lp_solved", f.num_lp_solved);
  o.i("iis.info.sum_simplex_iteration_counts", f.sum_simplex_iteration_counts);
  o.i("iis.info.min_simplex_iteration_count", f.min_simplex_iteration_count);
  o.i("iis.info.max_simplex_iteration_count", f.max_simplex_iteration_count);
  o.d("iis.info.sum_simplex_times", f.sum_simplex_times);
  o.d("iis.info.min_simplex_time", f.min_simplex_time);
  o.d("iis.info.max_simplex_time", f.max_simplex_time);
  o.d("iis.info.iis_last_disptime", f.iis_last_disptime);
  o.i("iis.info.iis_num_disp_lines", f.iis_num_disp_lines);
  dump_model(o, iis.model_);
}

// A HighsInt* output: a presence flag; starts at -7.
struct OutH8 {
  bool present = false;
  HighsInt v = -7;
  HighsInt* ptr() { return present ? &v : nullptr; }
};

OutH8 outh8(In8b& in) {
  OutH8 a;
  a.present = in.i() != 0;
  return a;
}

void dump_outh8(Dump& o, const char* k, const OutH8& a) {
  if (a.present) o.i(k, a.v);
}

bool step8e(In8b& in, Dump& o, Highs& h, int64_t op, HighsStatus& st) {
  switch (op) {
    case 124: {
      Out8<double> cost = out8<double>(in, -7.5), rhs = out8<double>(in, -7.5);
      Out8<HighsInt> start = out8<HighsInt>(in, -7),
                     index = out8<HighsInt>(in, -7);
      Out8<double> value = out8<double>(in, -7.5);
      HighsInt num_col = -5, num_row = -5, num_nz = -5;
      double offset = -7.5;
      st = h.getStandardFormLp(num_col, num_row, num_nz, offset, cost.ptr(),
                               rhs.ptr(), start.ptr(), index.ptr(),
                               value.ptr());
      o.i("sf.num_col", num_col);
      o.i("sf.num_row", num_row);
      o.i("sf.num_nz", num_nz);
      o.d("sf.offset", offset);
      dump_out8d(o, "sf.cost", cost);
      dump_out8d(o, "sf.rhs", rhs);
      dump_out8(o, "sf.start", start);
      dump_out8(o, "sf.index", index);
      dump_out8d(o, "sf.value", value);
      break;
    }
    case 125: {
      HighsModel fixed;
      st = h.getFixedLp(fixed.lp_);
      dump_model(o, fixed);
      break;
    }
    case 126:
    case 128:
    case 129: {
      Out8<double> v = out8<double>(in, -7.5);
      bool has = true;
      if (op == 126)
        st = h.getDualRay(has, v.ptr());
      else if (op == 128)
        st = h.getDualUnboundednessDirection(has, v.ptr());
      else
        st = h.getPrimalRay(has, v.ptr());
      o.i("has", has);
      dump_out8d(o, "out", v);
      break;
    }
    case 127:
    case 136: {
      const HighsInt row = op == 136 ? in.h() : 0;
      HVector buf;
      buf.setup(in.h());
      bool has = true;
      if (op == 127)
        st = h.getDualRaySparse(has, buf);
      else
        st = h.getBasisInverseRowSparse(row, buf);
      if (op == 127) o.i("has", has);
      dump_hvector8(o, buf);
      break;
    }
    case 130: {
      HighsRanging ranging;
      st = h.getRanging(ranging);
      dump_ranging8(o, ranging);
      break;
    }
    case 131: {
      const double gl = in.d(), gu = in.d(), gr = in.d();
      Arr<double> ll = arr_d(in), lu = arr_d(in), lr = arr_d(in);
      st = h.feasibilityRelaxation(gl, gu, gr, ll.ptr(), lu.ptr(), lr.ptr());
      break;
    }
    case 132: {
      const bool constraint = in.i() != 0;
      const HighsInt method = in.h();
      const double bound = in.d();
      HighsIllConditioning ic;
      st = h.getIllConditioning(ic, constraint, method, bound);
      std::vector<HighsInt> index;
      std::vector<double> multiplier;
      for (const auto& r : ic.record) {
        index.push_back(r.index);
        multiplier.push_back(r.multiplier);
      }
      o.vi("ic.index", index);
      o.vd("ic.multiplier", multiplier);
      break;
    }
    case 133: {
      HighsInt a = -5, b = -5;
      st = h.getObjectiveBoundScaling(a, b);
      o.i("suggested_objective_scale", a);
      o.i("suggested_bound_scale", b);
      break;
    }
    case 134: {
      HighsIis iis;
      iis.status_ = -9;
      st = h.getIis(iis);
      dump_iis8(o, iis);
      break;
    }
    case 135: {
      Out8<HighsInt> v = out8<HighsInt>(in, -7);
      st = h.getBasicVariables(v.ptr());
      dump_out8(o, "out", v);
      break;
    }
    case 137:
    case 138:
    case 142: {
      const HighsInt ix = in.h();
      Out8<double> v = out8<double>(in, -7.5);
      OutH8 nnz = outh8(in);
      Out8<HighsInt> idx = out8<HighsInt>(in, -7);
      if (op == 137)
        st = h.getBasisInverseRow(ix, v.ptr(), nnz.ptr(), idx.ptr());
      else if (op == 138)
        st = h.getBasisInverseCol(ix, v.ptr(), nnz.ptr(), idx.ptr());
      else
        st = h.getReducedColumn(ix, v.ptr(), nnz.ptr(), idx.ptr());
      dump_out8d(o, "out", v);
      dump_outh8(o, "out.num_nz", nnz);
      dump_out8(o, "out.indices", idx);
      break;
    }
    case 139:
    case 140: {
      Arr<double> rhs = arr_d(in);
      Out8<double> v = out8<double>(in, -7.5);
      OutH8 nnz = outh8(in);
      Out8<HighsInt> idx = out8<HighsInt>(in, -7);
      if (op == 139)
        st = h.getBasisSolve(rhs.ptr(), v.ptr(), nnz.ptr(), idx.ptr());
      else
        st = h.getBasisTransposeSolve(rhs.ptr(), v.ptr(), nnz.ptr(), idx.ptr());
      dump_out8d(o, "out", v);
      dump_outh8(o, "out.num_nz", nnz);
      dump_out8(o, "out.indices", idx);
      break;
    }
    case 141: {
      const HighsInt row = in.h();
      Out8<double> v = out8<double>(in, -7.5);
      OutH8 nnz = outh8(in);
      Out8<HighsInt> idx = out8<HighsInt>(in, -7);
      Arr<double> pass = arr_d(in);
      st = h.getReducedRow(row, v.ptr(), nnz.ptr(), idx.ptr(), pass.ptr());
      dump_out8d(o, "out", v);
      dump_outh8(o, "out.num_nz", nnz);
      dump_out8(o, "out.indices", idx);
      break;
    }
    case 143: {
      const bool exact = in.i() != 0, report = in.i() != 0;
      double kappa = -7.5;
      st = h.getKappa(kappa, exact, report);
      o.d("kappa", kappa);
      break;
    }
    case 144: st = h.putIterate(); break;
    case 145: st = h.getIterate(); break;
    case 146: {
      HighsSolution sol = read_solution8b(in);
      st = h.crossover(sol);
      break;
    }
    case 147: st = h.writeIisModel(in.path()); break;
    default:
      return false;
  }
  // The IIS LP in full
  HighsModel iis_model;
  iis_model.lp_ = h.getIisLp();
  dump_model(o, iis_model);
  return true;
}

void step8b(In8b& in, Dump& o, HighsBox& box,
            std::vector<std::unique_ptr<OracleQ8>>& oq) {
  Highs& h = *box.p;
  const int64_t op = in.i();
  o.i("op", op);
  HighsStatus st = HighsStatus::kOk;
  bool has_status = true;
  switch (op) {
    case 0:
      box.destroy();
      box.make();
      has_status = false;
      break;
    case 1: st = h.clear(); break;
    case 2: st = h.clearModel(); break;
    case 3: st = h.clearSolver(); break;
    case 4: st = h.clearSolverDualData(); break;
    case 5: st = h.releaseMemory(); break;
    case 6: {
      std::string name = in.s();
      st = h.setOptionValue(name, in.i() != 0);
      break;
    }
    case 7: {
      std::string name = in.s();
      st = h.setOptionValue(name, in.h());
      break;
    }
    case 8: {
      std::string name = in.s();
      st = h.setOptionValue(name, in.d());
      break;
    }
    case 9:
    case 10: {
      std::string name = in.s();
      std::string value = in.path();
      if (op == 9)
        st = h.setOptionValue(name, value);
      else
        st = h.setOptionValue(name, value.c_str());
      break;
    }
    case 11: st = h.readOptions(in.path()); break;
    case 12: {
      HighsOptions opt = read_pass_options8(in, h);
      st = h.passOptions(opt);
      break;
    }
    case 13: st = h.resetOptions(); break;
    case 14: {
      std::string f = in.path();
      st = h.writeOptions(f, in.i() != 0);
      break;
    }
    case 15: {
      HighsInt index = in.h();
      const bool nonnull = in.i() != 0;
      std::string name;
      st = h.getOptionName(index, nonnull ? &name : nullptr);
      o.str("name", name);
      break;
    }
    case 16: {
      std::string name = in.s();
      const bool nonnull = in.i() != 0;
      HighsOptionType type = HighsOptionType::kBool;
      st = h.getOptionType(name, nonnull ? &type : nullptr);
      o.i("type", (int)type);
      break;
    }
    case 17: {
      std::string name = in.s();
      const int64_t mask = in.i();
      bool c = false, d = false;
      st = h.getBoolOptionValues(name, mask & 1 ? &c : nullptr,
                                 mask & 2 ? &d : nullptr);
      o.i("current", c);
      o.i("default", d);
      break;
    }
    case 18: {
      std::string name = in.s();
      const int64_t mask = in.i();
      HighsInt c = 0, lo = 0, up = 0, d = 0;
      st = h.getIntOptionValues(name, mask & 1 ? &c : nullptr,
                                mask & 2 ? &lo : nullptr,
                                mask & 4 ? &up : nullptr,
                                mask & 8 ? &d : nullptr);
      o.i("current", c);
      o.i("min", lo);
      o.i("max", up);
      o.i("default", d);
      break;
    }
    case 19: {
      std::string name = in.s();
      const int64_t mask = in.i();
      double c = 0, lo = 0, up = 0, d = 0;
      st = h.getDoubleOptionValues(name, mask & 1 ? &c : nullptr,
                                   mask & 2 ? &lo : nullptr,
                                   mask & 4 ? &up : nullptr,
                                   mask & 8 ? &d : nullptr);
      o.d("current", c);
      o.d("min", lo);
      o.d("max", up);
      o.d("default", d);
      break;
    }
    case 20: {
      std::string name = in.s();
      const int64_t mask = in.i();
      std::string c, d;
      st = h.getStringOptionValues(name, mask & 1 ? &c : nullptr,
                                   mask & 2 ? &d : nullptr);
      o.str("current", c);
      o.str("default", d);
      break;
    }
    case 21: {
      const int64_t kind = in.i();
      std::string name = in.s();
      if (kind == 0) {
        bool v = false;
        st = h.getOptionValue(name, v);
        o.i("value", v);
      } else if (kind == 1) {
        HighsInt v = 0;
        st = h.getOptionValue(name, v);
        o.i("value", v);
      } else if (kind == 2) {
        double v = 0;
        st = h.getOptionValue(name, v);
        o.d("value", v);
      } else {
        std::string v;
        st = h.getOptionValue(name, v);
        o.str("value", v);
      }
      break;
    }
    case 22:
    case 24: {
      const int64_t kind = in.i();
      std::string name = in.s();
      if (kind == 0) {
        HighsInt v = 0;
        st = op == 22 ? h.getRunDataValue(name, v) : h.getInfoValue(name, v);
        o.i("value", v);
      } else if (kind == 1) {
#ifndef HIGHSINT64
        int64_t v = 0;
        st = op == 22 ? h.getRunDataValue(name, v) : h.getInfoValue(name, v);
        o.i("value", (long long)v);
#endif
      } else if (kind == 2) {
        double v = 0;
        st = op == 22 ? h.getRunDataValue(name, v) : h.getInfoValue(name, v);
        // (a run data time is a wall-clock time: its own key, masked)
        o.d(op == 22 && is_time_name8(name) ? "time_value" : "value", v);
      } else if (op == 22) {
        HighsRunDataType t = HighsRunDataType::kInt;
        st = h.getRunDataType(name, t);
        o.i("type", (int)t);
      } else {
        HighsInfoType t = HighsInfoType::kInt;
        st = h.getInfoType(name, t);
        o.i("type", (int)t);
      }
      break;
    }
    case 23: st = h.writeRunData(in.path()); break;
    case 25: st = h.writeInfo(in.path()); break;
    case 26: st = h.passModel(read_model8b(in)); break;
    case 27: st = h.passModel(read_lp8b(in)); break;
    case 28:
    case 29: {
      const HighsInt num_col = in.h(), num_row = in.h(), a_num_nz = in.h();
      const HighsInt q_num_nz = op == 28 ? in.h() : 0;
      const HighsInt a_format = in.h();
      const HighsInt q_format = op == 28 ? in.h() : 0;
      const HighsInt sense = in.h();
      const double offset = in.d();
      Arr<double> cost = arr_d(in), cl = arr_d(in), cu = arr_d(in),
                  rl = arr_d(in), ru = arr_d(in);
      Arr<HighsInt> as = arr_i(in), ai = arr_i(in);
      Arr<double> av = arr_d(in);
      Arr<HighsInt> qs, qi, integrality;
      Arr<double> qv;
      if (op == 28) {
        qs = arr_i(in);
        qi = arr_i(in);
        qv = arr_d(in);
      }
      integrality = arr_i(in);
      if (op == 28)
        st = h.passModel(num_col, num_row, a_num_nz, q_num_nz, a_format,
                         q_format, sense, offset, cost.ptr(), cl.ptr(),
                         cu.ptr(), rl.ptr(), ru.ptr(), as.ptr(), ai.ptr(),
                         av.ptr(), qs.ptr(), qi.ptr(), qv.ptr(),
                         integrality.ptr());
      else
        st = h.passModel(num_col, num_row, a_num_nz, a_format, sense, offset,
                         cost.ptr(), cl.ptr(), cu.ptr(), rl.ptr(), ru.ptr(),
                         as.ptr(), ai.ptr(), av.ptr(), integrality.ptr());
      break;
    }
    case 30: st = h.passHessian(read_hessian8b(in)); break;
    case 31: {
      const HighsInt dim = in.h(), num_nz = in.h(), format = in.h();
      Arr<HighsInt> qs = arr_i(in), qi = arr_i(in);
      Arr<double> qv = arr_d(in);
      st = h.passHessian(dim, num_nz, format, qs.ptr(), qi.ptr(), qv.ptr());
      break;
    }
    case 32: {
      const HighsInt dim = in.h();
      const int64_t kind = in.i();
      // Each call passes an oracle of its own (kept until the program ends)
      oq.push_back(std::unique_ptr<OracleQ8>(new OracleQ8()));
      OracleQ8& q = *oq.back();
      q.dim = in.h();
      q.q = in.vd();
      q.product_ok = kind != 2;
      if (kind == 0)
        st = h.passHessian(dim, nullptr, &q);
      else
        st = h.passHessian(dim, oracle_call8, &q);
      break;
    }
    case 33: st = h.checkHessianOracle(in.i() != 0); break;
    case 34: {
      const HighsInt num = in.h();
      const bool present = in.i() != 0;
      const int64_t count = in.i();
      std::vector<HighsLinearObjective> v;
      for (int64_t k = 0; k < count; k++) v.push_back(read_objective8b(in));
      v.reserve(v.size() + 1);
      st = h.passLinearObjectives(num, present ? v.data() : nullptr);
      break;
    }
    case 35: {
      HighsLinearObjective lo = read_objective8b(in);
      st = h.addLinearObjective(lo, in.h());
      break;
    }
    case 36: st = h.clearLinearObjectives(); break;
    case 37:
    case 38: {
      const HighsInt index = in.h();
      std::string name = in.s();
      st = op == 37 ? h.passColName(index, name) : h.passRowName(index, name);
      break;
    }
    case 39: st = h.passModelName(in.s()); break;
    case 40: st = h.readModel(in.path()); break;
    case 41: {
      std::string m = in.path();
      std::string q = in.path();
      st = h.matrixImage(m, q);
      break;
    }
    case 42: st = h.readBasis(in.path()); break;
    case 43: st = h.writeModel(in.path()); break;
    case 44: st = h.writePresolvedModel(in.path()); break;
    case 45: {
      HighsModel model = read_model8b(in);
      st = h.writeLocalModel(model, in.path());
      dump_model(o, model);
      break;
    }
    case 46: st = h.writeBasis(in.path()); break;
    case 47: st = h.setSolution(read_solution8b(in)); break;
    case 48: {
      const HighsInt num = in.h();
      Arr<HighsInt> index = arr_i(in);
      Arr<double> value = arr_d(in);
      st = h.setSolution(num, index.ptr(), value.ptr());
      break;
    }
    case 49: {
      HighsBasis b = read_basis8b(in);
      std::string origin = in.s();
      st = h.setBasis(b, origin);
      break;
    }
    case 50: st = h.setBasis(); break;
    case 51: {
      const int64_t kind = in.i();
      has_status = false;
      switch (kind) {
        case 0: o.i("v", h.getNumCols()); break;
        case 1: o.i("v", h.getNumRows()); break;
        case 2: o.i("v", h.getNumEntries()); break;
        case 3: o.i("v", h.getSimplexIterationCount()); break;
        case 4: o.d("v", h.getHighsInfinity()); break;
        case 5: o.d("run_time", h.getHighsRunTime()); break;
        case 6: o.i("v", (int)h.getModelStatus(true)); break;
        case 7: o.i("v", h.getHighsInfo().valid); break;
        case 8: o.i("v", h.getHighsOptions().output_flag); break;
        case 9: {
          ObjSense sense = ObjSense::kMinimize;
          st = h.getObjectiveSense(sense);
          has_status = true;
          o.i("v", (int)sense);
          break;
        }
        case 10: {
          double offset = 0;
          st = h.getObjectiveOffset(offset);
          has_status = true;
          o.d("v", offset);
          break;
        }
        case 11: o.d("run_time", h.getRunTime()); break;
        case 12: o.d("v", h.getInfinity()); break;
        case 13: o.i("v", h.getSizeofHighsInt()); break;
        default: o.str("v", h.compilationDate()); break;
      }
      break;
    }
    case 52:
    case 53: {
      const HighsInt index = in.h();
      std::string name = "unset";
      st = op == 52 ? h.getColName(index, name) : h.getRowName(index, name);
      o.str("name", name);
      break;
    }
    case 54:
    case 55: {
      std::string name = in.s();
      HighsInt index = -7;
      st = op == 54 ? h.getColByName(name, index) : h.getRowByName(name, index);
      o.i("index", index);
      break;
    }
    case 56: {
      const HighsInt col = in.h();
      HighsVarType t = HighsVarType::kSemiInteger;
      st = h.getColIntegrality(col, t);
      o.i("integrality", (int)t);
      break;
    }
    case 57: {
      std::string f = in.path();
      st = h.writeSolution(f, in.h());
      break;
    }
    case 58: {
      std::string f = in.path();
      st = h.readSolution(f, in.h());
      break;
    }
    case 59: {
      bool valid = false, integral = false, feasible = false;
      st = h.assessPrimalSolution(valid, integral, feasible);
      o.i("valid", valid);
      o.i("integral", integral);
      o.i("feasible", feasible);
      break;
    }
    case 60: {
      const int64_t kind = in.i();
      const HighsInt v = in.h();
      has_status = false;
      std::string r;
      switch (kind) {
        case 0: r = h.highsStatusToString(HighsStatus(v)); break;
        case 1: r = h.presolveStatusToString(HighsPresolveStatus(v)); break;
        case 2: r = h.modelStatusToString(HighsModelStatus(v)); break;
        case 3: r = h.solutionStatusToString(v); break;
        case 4: r = h.basisStatusToString(HighsBasisStatus(v)); break;
        case 5: r = h.basisValidityToString(v); break;
        default: r = h.presolveRuleTypeToString(v); break;
      }
      o.str("string", r);
      break;
    }
    case 61: st = h.openLogFile(in.path()); break;
    case 62: st = h.closeLogFile(); break;
    case 63:
      st = h.setLogCallback(in.i() != 0 ? log_cb8 : nullptr, nullptr);
      break;
    case 64: {
      const int64_t kind = in.i();
      switch (kind) {
        case 0: {
          std::string name = in.s();
          st = h.setHighsOptionValue(name, in.i() != 0);
          break;
        }
        case 1: {
          std::string name = in.s();
          st = h.setHighsOptionValue(name, in.h());
          break;
        }
        case 2: {
          std::string name = in.s();
          st = h.setHighsOptionValue(name, in.d());
          break;
        }
        case 3:
        case 4: {
          std::string name = in.s();
          std::string value = in.path();
          if (kind == 3)
            st = h.setHighsOptionValue(name, value);
          else
            st = h.setHighsOptionValue(name, value.c_str());
          break;
        }
        case 5: st = h.readHighsOptions(in.path()); break;
        case 6: {
          HighsOptions opt = read_pass_options8(in, h);
          st = h.passHighsOptions(opt);
          break;
        }
        case 7: {
          bool v = false;
          st = h.getHighsOptionValue(in.s(), v);
          o.i("value", v);
          break;
        }
        case 8: {
          HighsInt v = 0;
          st = h.getHighsOptionValue(in.s(), v);
          o.i("value", v);
          break;
        }
        case 9: {
          double v = 0;
          st = h.getHighsOptionValue(in.s(), v);
          o.d("value", v);
          break;
        }
        case 10: {
          std::string v;
          st = h.getHighsOptionValue(in.s(), v);
          o.str("value", v);
          break;
        }
        case 11: {
          HighsOptionType t = HighsOptionType::kBool;
          st = h.getHighsOptionType(in.s(), t);
          o.i("type", (int)t);
          break;
        }
        case 12: st = h.resetHighsOptions(); break;
        case 13: {
          HighsInt v = 0;
          st = h.getHighsInfoValue(in.s(), v);
          o.i("value", v);
          break;
        }
        default: {
          double v = 0;
          st = h.getHighsInfoValue(in.s(), v);
          o.d("value", v);
          break;
        }
      }
      break;
    }
    case 65:
      st = in.i() == 0 ? h.setHighsLogfile() : h.setHighsOutput();
      break;
    case 66: {
      const int64_t kind = in.i();
      std::string f = in.path();
      const bool flag = in.i() != 0;
      st = kind == 0 ? h.writeHighsInfo(f) : h.writeHighsOptions(f, flag);
      break;
    }
    case 67: {
      const int64_t kind = in.i();
      HighsInt id = 5;
      if (kind == 0) {
        HotStart hs;
        st = h.setHotStart(hs);
      } else if (kind == 1) {
        st = h.freezeBasis(id);
      } else if (kind == 2) {
        st = h.unfreezeBasis(id);
      } else {
        st = h.frozenBasisAllDataClear();
      }
      o.i("id", id);
      break;
    }
    case 68: {
      has_status = false;
      o.str("version", h.version());
      o.i("major", h.versionMajor());
      o.i("minor", h.versionMinor());
      o.i("patch", h.versionPatch());
      o.str("githash", h.githash());
      o.str("highsVersion", highsVersion());
      o.i("highsVersionMajor", highsVersionMajor());
      o.i("highsVersionMinor", highsVersionMinor());
      o.i("highsVersionPatch", highsVersionPatch());
      o.str("highsGithash", highsGithash());
      o.str("highsCompilationDate", highsCompilationDate());
      o.str("compilationDate", h.compilationDate());
      o.str("notice", h.getThirdPartyNotice());
      break;
    }
    case 69: {
      has_status = false;
      std::string f = in.path();
      std::string content = in.s();
      FILE* file = fopen(f.c_str(), "wb");
      if (file) {
        fwrite(content.data(), 1, content.size(), file);
        fclose(file);
      }
      o.i("written", file != nullptr);
      break;
    }
    case 70: {
      has_status = false;
      if (in.i() == 0)
        o.i("clock", h.defineClock(in.s().c_str()));
      else
        h.zeroAllClocks();
      break;
    }
    case 71: {
      const int64_t kind = in.i();
      switch (kind) {
        case 0: st = h.clearIntegrality(); break;
        case 1:
          st = h.setMatrixFormat(in.i() == 2 ? MatrixFormat::kRowwise
                                             : MatrixFormat::kColwise);
          break;
        case 2: st = h.ensureColwise(); break;
        case 3: st = h.ensureRowwise(); break;
        default: st = h.clearModelNames(); break;
      }
      break;
    }
    // Stage 8c
    case 72: st = h.run(); break;
    case 73: st = h.presolve(); break;
    case 74: {
      const int64_t kind = in.i();
      g_cb8.interrupt_at = in.i();
      g_cb8.reset = in.i() != 0;
      g_cb8.calls = 0;
      if (kind == 0)
        st = h.setCallback(HighsCallbackFunctionType(), nullptr);
      else if (kind == 1)
        st = h.setCallback(user_cb8, nullptr);
      else
        st = h.setCallback(c_cb8, nullptr);
      break;
    }
    case 75: st = h.startCallback(int(in.i())); break;
    case 76: st = h.startCallback(HighsCallbackType(in.i())); break;
    case 77: st = h.stopCallback(int(in.i())); break;
    case 78: st = h.stopCallback(HighsCallbackType(in.i())); break;
    case 79: {
      double v = -7;
      st = h.getDualObjectiveValue(v);
      o.d("value", v);
      break;
    }
    case 80: {
      const int64_t kind = in.i();
      HighsSolution sol = read_solution8b(in);
      if (kind == 0) {
        st = h.postsolve(sol);
      } else {
        HighsBasis b = read_basis8b(in);
        st = h.postsolve(sol, b);
      }
      break;
    }
    case 81: {
      const int64_t kind = in.i();
      has_status = false;
      if (kind == 0)
        Highs::resetThreadScheduler();
      else if (kind == 1)
        o.i("v", Highs::getThreadSchedulerNumThreads());
      else
        Highs::resetGlobalScheduler();
      break;
    }
    default:
      // Stage 8d, stage 8e
      has_status = step8d(in, o, h, op, st) || step8e(in, o, h, op, st);
      break;
  }
  // Records of the user callback's calls (other than logging)
  o.s += g_cbdump8.s;
  g_cbdump8.s.clear();
  if (has_status) o.i("status", (int)st);
  // (op 0 replaced the object that h referred to)
  dump_state8(o, *box.p);
}

}  // namespace

extern "C" {

// Runs a program 8 (stage 8b) in the directory `dir`: the dump, the log
// callback's text and the standard output, in malloc'd memory.
void oracle8b_run(const int64_t* ia, int64_t ni, const double* da, int64_t nd,
                  const char* sa, int64_t ns, const char* dir, char** dump,
                  size_t* dump_len, char** log, size_t* log_len, char** out,
                  size_t* out_len) {
  In8b in;
  in.ia = ia;
  in.ni = ni;
  in.da = da;
  in.nd = nd;
  in.sa = sa;
  in.ns = ns;
  g_dir8 = dir;
  g_log8.clear();
  g_cb8 = Cb8();
  g_cbdump8.s.clear();
  // Each program starts without a scheduler on this thread (the scheduler
  // is thread-local and outlives the Highs objects)
  Highs::resetThreadScheduler(true);
  Dump o;
  std::vector<std::unique_ptr<OracleQ8>> oq;
  fflush(stdout);
  char* buf = nullptr;
  size_t size = 0;
  FILE* mem = open_memstream(&buf, &size);
  FILE* saved = stdout;
  stdout = mem;
  {
    HighsBox box;
    box.make();
    while (in.more()) step8b(in, o, box, oq);
    box.destroy();
  }
  fflush(mem);
  stdout = saved;
  fclose(mem);
  std::string out_text(buf, size);
  free(buf);
  *dump = to_malloc8(o.s, dump_len);
  *log = to_malloc8(g_log8, log_len);
  *out = to_malloc8(out_text, out_len);
}

}  // extern "C"
