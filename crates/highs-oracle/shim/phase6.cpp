// Oracle shim for Phase 6: basis factorization (HFactor) and its simplex
// interface (HSimplexNla). Everything here calls into the reference
// library itself.
//
// As in Phase 5, one entry point runs a "program": a stream of operations
// with their arguments (integers, doubles and byte strings in three
// arrays). The shim interprets it with the reference library; the Rust
// test interprets the same stream with the port. Both produce the same
// canonical dump (oracle_dump.h), log and standard output.
//
// HFactor keeps nearly all of its state private. Every header it depends
// on is included first, then HFactor.h is included with `private` defined
// as `public`: the include guards keep the other headers unaffected, and
// the layout of the class (declaration order, which GCC follows whatever
// the access) and the mangled names are unchanged.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsAnalysis.h"
#include "lp_data/HighsOptions.h"
#include "util/HFactorConst.h"
#include "util/HVector.h"
#include "util/HVectorBase.h"
#include "util/HighsSparseMatrix.h"
#include "util/HighsTimer.h"

#define private public
#include "util/HFactor.h"
#undef private

#include "lp_data/HighsDebug.h"
#include "lp_data/HighsLp.h"
#include "simplex/HighsSimplexAnalysis.h"
#include "simplex/SimplexStruct.h"

#define private public
#include "simplex/HSimplexNla.h"
#undef private

#include "oracle_dump.h"
#include "nla_dump.h"

namespace {

std::string g_log6;

void log_cb6(HighsLogType type, const char* msg, void*) {
  g_log6 += std::to_string(int(type));
  g_log6 += '|';
  g_log6 += msg;
  g_log6 += '\x1f';
}

char* to_malloc6(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(malloc(s.size() + 1));
  memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *len = s.size();
  return p;
}

template <typename F>
std::string capture_stdout6(F f) {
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

struct In6 {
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
  std::vector<double> vd() {
    int64_t n = i();
    std::vector<double> v;
    for (int64_t k = 0; k < n; k++) v.push_back(d());
    return v;
  }
};

struct FState {
  HighsInt num_col = 0;
  HighsInt num_row = 0;
  std::vector<HighsInt> a_start{0};
  std::vector<HighsInt> a_index;
  std::vector<double> a_value;
  HighsSparseMatrix m;
  std::vector<HighsInt> basic_index;
  std::unique_ptr<HFactor> f;
  HVector reg[8];
  InvertibleRepresentation saved;
  bool log_output = true, log_console = true;
  HighsInt log_dev = 0;
  HighsLogOptions lo;
  FState() : f(new HFactor()) {
    // Members without initialisers, set as the port starts them.
    f->num_active_nz_ = 0;
    f->min_time_bound_ = 0;
    f->max_time_bound_ = 0;
    f->inv_num_row = 0;
    f->refactor_info_.build_synthetic_tick = 0;
    f->rhs_.size = 0;
    f->rhs_.count = 0;
    f->rhs_.synthetic_tick = 0;
    f->rhs_.next = nullptr;
    f->rhs_.packFlag = false;
    f->rhs_.packCount = 0;
    for (HVector& v : reg) v.setup(0);
    lo.output_flag = &log_output;
    lo.log_to_console = &log_console;
    lo.log_dev_level = &log_dev;
    lo.log_stream = nullptr;
  }
  // The port passes the current matrix and basic_index to every call
  // that reads them; point the factor at them before such a call.
  void point() {
    f->a_start = a_start.data();
    f->a_index = a_index.data();
    f->a_value = a_value.data();
    f->basic_index = basic_index.data();
  }
  void form_m() {
    m.clear();
    m.format_ = MatrixFormat::kColwise;
    m.num_col_ = num_col;
    m.num_row_ = num_row;
    m.start_ = a_start;
    m.index_ = a_index;
    m.value_ = a_value;
  }
};

// 1: HFactor.
void prog_factor(In6& in, Dump& o, bool dump_every) {
  FState st;
  while (in.more()) {
    const int64_t op = in.i();
    o.i("op", op);
    HFactor& f = *st.f;
    switch (op) {
      case 0: {
        st.num_col = in.h();
        st.num_row = in.h();
        st.a_start = in.vi();
        st.a_index = in.vi();
        st.a_value = in.vd();
        break;
      }
      case 1:
        st.basic_index = in.vi();
        break;
      case 2: {
        const int64_t kind = in.i();
        const double pt = in.d();
        const double ptol = in.d();
        const HighsInt dl = in.h();
        const int64_t use_log = in.i();
        const bool orig = in.i() != 0;
        const HighsInt um = in.h();
        const HighsInt num_basic = in.h();
        st.log_dev = in.h();
        const HighsLogOptions* lo = use_log ? &st.lo : nullptr;
        if (kind == 0) {
          f.setup(st.num_col, st.num_row, st.a_start.data(), st.a_index.data(),
                  st.a_value.data(), st.basic_index.data(), pt, ptol, dl, lo,
                  orig, um);
        } else if (kind == 1) {
          f.setupGeneral(st.num_col, st.num_row, num_basic, st.a_start.data(),
                         st.a_index.data(), st.a_value.data(),
                         st.basic_index.data(), pt, ptol, dl, lo, orig, um);
        } else if (kind == 2) {
          st.form_m();
          f.setup(st.m, st.basic_index, pt, ptol, dl, lo);
        } else {
          st.form_m();
          f.setupGeneral(&st.m, num_basic, st.basic_index.data(), pt, ptol,
                         dl, lo);
        }
        break;
      }
      case 3:
        f.setupMatrix(st.a_start.data(), st.a_index.data(), st.a_value.data());
        break;
      case 4: {
        st.point();
        o.i("build", f.build());
        o.vi("basic_index", st.basic_index);
        break;
      }
      case 5:
        f.refactor_info_.use = in.i() != 0;
        break;
      case 6: {
        const int64_t k = in.i();
        const HighsInt size = in.h();
        const int64_t mode = in.i();
        HVector& v = st.reg[k];
        v.setup(size);
        if (mode == 0) {
          std::vector<double> a = in.vd();
          for (size_t j = 0; j < a.size(); j++) v.array[j] = a[j];
          v.count = -1;
        } else {
          std::vector<HighsInt> ix = in.vi();
          std::vector<double> a = in.vd();
          v.count = 0;
          for (size_t j = 0; j < ix.size(); j++) {
            v.array[ix[j]] = a[j];
            v.index[v.count++] = ix[j];
          }
        }
        v.packFlag = in.i() != 0;
        break;
      }
      case 7: {
        const int64_t k = in.i();
        f.ftranCall(st.reg[k], in.d());
        dump_hvector(o, "reg", st.reg[k]);
        break;
      }
      case 8: {
        const int64_t k = in.i();
        f.btranCall(st.reg[k], in.d());
        dump_hvector(o, "reg", st.reg[k]);
        break;
      }
      case 9: {
        std::vector<double> v = in.vd();
        f.ftranCall(v);
        o.vd("vec", v);
        break;
      }
      case 10: {
        std::vector<double> v = in.vd();
        f.btranCall(v);
        o.vd("vec", v);
        break;
      }
      case 11: {
        const int64_t a = in.i();
        const int64_t b = in.i();
        HighsInt row = in.h();
        HighsInt hint = in.h();
        st.point();
        f.update(&st.reg[a], &st.reg[b], &row, &hint);
        o.i("hint", hint);
        break;
      }
      case 12: {
        const int64_t n = in.i();
        std::vector<HighsInt> rows;
        std::vector<int64_t> aq, ep;
        for (int64_t j = 0; j < n; j++) {
          aq.push_back(in.i());
          ep.push_back(in.i());
          rows.push_back(in.h());
        }
        for (int64_t j = 0; j + 1 < n; j++) {
          st.reg[aq[j]].next = &st.reg[aq[j + 1]];
          st.reg[ep[j]].next = &st.reg[ep[j + 1]];
        }
        HighsInt hint = 0;
        st.point();
        f.update(&st.reg[aq[0]], &st.reg[ep[0]], rows.data(), &hint);
        for (HVector& v : st.reg) v.next = nullptr;
        break;
      }
      case 13: {
        const int64_t pos = in.i();
        st.basic_index[pos] = in.h();
        break;
      }
      case 14:
        o.i("setPivotThreshold", f.setPivotThreshold(in.d()));
        break;
      case 15:
        f.setTimeLimit(in.d());
        break;
      case 16:
        f.addCols(in.h());
        break;
      case 17:
        f.deleteNonbasicCols(in.h());
        break;
      case 18: {
        HighsSparseMatrix ar;
        ar.format_ = MatrixFormat::kRowwise;
        ar.num_row_ = in.h();
        ar.num_col_ = st.num_col;
        ar.start_ = in.vi();
        ar.index_ = in.vi();
        ar.value_ = in.vd();
        st.point();
        f.addRows(&ar);
        break;
      }
      case 19:
        st.saved = f.getInvert();
        dump_invert(o, st.saved);
        break;
      case 20:
        f.setInvert(st.saved);
        break;
      case 21: {
        const HighsInt which = in.h();
        f.reportLu(which, in.i() != 0);
        break;
      }
      case 22:
        f.reportAsm();
        break;
      case 23:
        f.setDebugReport(in.i() != 0);
        break;
      case 24:
        f.invalidAMatrixAction();
        break;
      case 25: {
        f.refactor_info_.use = in.i() != 0;
        f.refactor_info_.pivot_row = in.vi();
        f.refactor_info_.pivot_var = in.vi();
        std::vector<HighsInt> t = in.vi();
        f.refactor_info_.pivot_type.assign(t.begin(), t.end());
        f.refactor_info_.build_synthetic_tick = in.d();
        break;
      }
    }
    if (dump_every || !in.more()) {
      dump_factor(o, f);
      o.vi("st.basic_index", st.basic_index);
    }
  }
}

struct NState {
  HighsLp lp;
  HighsSparseMatrix fmat;
  bool use_lp_matrix = true;
  std::vector<HighsInt> basic_index;
  HighsOptions* options;
  HighsTimer timer;
  HighsSimplexAnalysis analysis;
  std::unique_ptr<HSimplexNla> nla;
  HVector reg[8];
  explicit NState(HighsOptions* opt) : options(opt), nla(new HSimplexNla()) {
    HSimplexNla& n = *nla;
    n.lp_ = nullptr;
    n.scale_ = nullptr;
    n.basic_index_ = nullptr;
    n.options_ = nullptr;
    n.timer_ = nullptr;
    n.analysis_ = nullptr;
    n.report_ = false;
    n.build_synthetic_tick_ = 0;
    n.update_.num_row_ = 0;
    n.update_.update_count_ = 0;
    n.simplex_iterate_.basis_.hash = 0;
    HFactor& f = n.factor_;
    f.num_active_nz_ = 0;
    f.min_time_bound_ = 0;
    f.max_time_bound_ = 0;
    f.inv_num_row = 0;
    f.refactor_info_.build_synthetic_tick = 0;
    f.rhs_.size = 0;
    f.rhs_.count = 0;
    f.rhs_.synthetic_tick = 0;
    f.rhs_.next = nullptr;
    f.rhs_.packFlag = false;
    f.rhs_.packCount = 0;
    for (HVector& v : reg) v.setup(0);
  }
  const HighsSparseMatrix* factor_matrix() const {
    return use_lp_matrix ? &lp.a_matrix_ : &fmat;
  }
  // The port passes the LP, the basic variables, the options, the
  // factor's matrix and the factor clock (from the analysis) to every
  // call: point the instance at them first.
  void point() {
    HSimplexNla& n = *nla;
    n.lp_ = &lp;
    n.basic_index_ = basic_index.data();
    n.options_ = options;
    n.timer_ = &timer;
    n.analysis_ = &analysis;
    n.factor_.basic_index = basic_index.data();
    const HighsSparseMatrix* m = factor_matrix();
    n.factor_.a_start = m->start_.data();
    n.factor_.a_index = m->index_.data();
    n.factor_.a_value = m->value_.data();
  }
};

// 3: HSimplexNla.
void prog_nla(In6& in, Dump& o, HighsOptions& options, bool dump_every) {
  NState st(&options);
  while (in.more()) {
    const int64_t op = in.i();
    o.i("op", op);
    HSimplexNla& n = *st.nla;
    if (op != 0 && op != 1 && op != 2) st.point();
    switch (op) {
      case 0: {
        st.lp = HighsLp();
        st.lp.num_col_ = in.h();
        st.lp.num_row_ = in.h();
        st.lp.a_matrix_.format_ = MatrixFormat::kColwise;
        st.lp.a_matrix_.num_col_ = st.lp.num_col_;
        st.lp.a_matrix_.num_row_ = st.lp.num_row_;
        st.lp.a_matrix_.start_ = in.vi();
        st.lp.a_matrix_.index_ = in.vi();
        st.lp.a_matrix_.value_ = in.vd();
        st.lp.scale_.has_scaling = in.i() != 0;
        st.lp.scale_.num_col = st.lp.num_col_;
        st.lp.scale_.num_row = st.lp.num_row_;
        st.lp.scale_.col = in.vd();
        st.lp.scale_.row = in.vd();
        st.lp.is_scaled_ = in.i() != 0;
        st.lp.col_cost_.assign(st.lp.num_col_, 1.0);
        st.lp.col_lower_.assign(st.lp.num_col_, 0.0);
        st.lp.col_upper_.assign(st.lp.num_col_, 1.0);
        st.lp.row_lower_.assign(st.lp.num_row_, -1.0);
        st.lp.row_upper_.assign(st.lp.num_row_, 1.0);
        st.fmat = st.lp.a_matrix_;
        if (st.lp.scale_.has_scaling) st.fmat.applyScale(st.lp.scale_);
        break;
      }
      case 1:
        st.basic_index = in.vi();
        break;
      case 2:
        st.use_lp_matrix = in.i() != 0;
        break;
      case 3:
        n.setup(&st.lp, st.basic_index.data(), st.options, &st.timer,
                &st.analysis, st.factor_matrix(), in.d());
        break;
      case 4:
        o.i("invert", n.invert());
        o.vi("basic_index", st.basic_index);
        break;
      case 5: {
        const int64_t k = in.i();
        const HighsInt size = in.h();
        const int64_t mode = in.i();
        HVector& v = st.reg[k];
        v.setup(size);
        if (mode == 0) {
          std::vector<double> a = in.vd();
          for (size_t j = 0; j < a.size(); j++) v.array[j] = a[j];
          v.count = -1;
        } else {
          std::vector<HighsInt> ix = in.vi();
          std::vector<double> a = in.vd();
          v.count = 0;
          for (size_t j = 0; j < ix.size(); j++) {
            v.array[ix[j]] = a[j];
            v.index[v.count++] = ix[j];
          }
        }
        v.packFlag = in.i() != 0;
        break;
      }
      case 6:
      case 7:
      case 8:
      case 9: {
        const int64_t k = in.i();
        const double d = in.d();
        if (op == 6) n.ftran(st.reg[k], d);
        if (op == 7) n.btran(st.reg[k], d);
        if (op == 8) n.ftranInScaledSpace(st.reg[k], d);
        if (op == 9) n.btranInScaledSpace(st.reg[k], d);
        dump_hvector(o, "reg", st.reg[k]);
        break;
      }
      case 10: {
        const int64_t a = in.i();
        const int64_t b = in.i();
        HighsInt row = in.h();
        HighsInt hint = in.h();
        n.update(&st.reg[a], &st.reg[b], &row, &hint);
        o.i("hint", hint);
        break;
      }
      case 11: {
        const int64_t a = in.i();
        const int64_t b = in.i();
        const HighsInt var_in = in.h();
        const HighsInt row_out = in.h();
        n.transformForUpdate(&st.reg[a], &st.reg[b], var_in, row_out);
        dump_hvector(o, "aq", st.reg[a]);
        dump_hvector(o, "ep", st.reg[b]);
        break;
      }
      case 12: {
        const HighsInt row = in.h();
        const int64_t k = in.i();
        o.d("rowEp2Norm", n.rowEp2NormInScaledSpace(row, st.reg[k]));
        break;
      }
      case 13: {
        const int64_t kind = in.i();
        const HighsInt a = in.h();
        if (kind == 0) o.d("variableScaleFactor", n.variableScaleFactor(a));
        if (kind == 1) o.d("basicColScaleFactor", n.basicColScaleFactor(a));
        if (kind == 2) {
          const int64_t k = in.i();
          const HighsInt row = in.h();
          o.d("pivotInScaledSpace", n.pivotInScaledSpace(&st.reg[k], a, row));
        }
        break;
      }
      case 14:
        n.setPivotThreshold(in.d());
        break;
      case 15: {
        const int64_t kind = in.i();
        const int64_t k = in.i();
        if (kind == 0) n.applyBasisMatrixRowScale(st.reg[k]);
        if (kind == 1) n.applyBasisMatrixColScale(st.reg[k]);
        if (kind == 2) n.unapplyBasisMatrixRowScale(st.reg[k]);
        dump_hvector(o, "reg", st.reg[k]);
        break;
      }
      case 16: {
        const HighsInt nr = in.h();
        n.update_.setup(nr, in.d());
        break;
      }
      case 17:
        n.update_.clear();
        break;
      case 18:
        n.putInvert();
        break;
      case 19:
        n.getInvert();
        break;
      case 20:
        n.simplex_iterate_.clear();
        break;
      case 21: {
        const int64_t kind = in.i();
        const std::string msg = in.s();
        const bool force = in.i() != 0;
        if (kind == 3) {
          const HighsInt num_index = in.h();
          std::vector<double> values = in.vd();
          std::vector<HighsInt> index = in.vi();
          n.reportVector(msg, num_index, values, index, force);
        } else {
          const HighsInt offset = in.h();
          const int64_t k = in.i();
          if (kind == 0) n.reportArray(msg, offset, &st.reg[k], force);
          if (kind == 1) n.reportArraySparse(msg, offset, &st.reg[k], force);
          if (kind == 2) n.reportPackValue(msg, &st.reg[k], force);
        }
        break;
      }
      case 22:
        n.report_ = in.i() != 0;
        break;
      case 23: {
        const std::string msg = in.s();
        o.i("debugCheckInvert", (int)n.debugCheckInvert(msg, in.h()));
        break;
      }
      case 24:
        o.i("debugCheckData", (int)n.debugCheckData(in.s()));
        break;
      case 25:
        st.options->highs_debug_level = in.h();
        st.options->log_dev_level = in.h();
        st.options->factor_pivot_tolerance = in.d();
        break;
      case 26:
        n.setLpAndScalePointers(&st.lp);
        break;
      case 27:
        st.lp.is_scaled_ = in.i() != 0;
        break;
      case 28:
        n.setPointers(&st.lp, in.i() ? st.factor_matrix() : nullptr);
        break;
      case 29:
        n.clear();
        break;
      case 30:
        n.addCols(&st.lp);
        break;
      case 31: {
        const HighsInt count = in.h();
        const HighsInt dim = in.h();
        HighsInt to_entry = -7;
        o.i("use_indices", n.sparseLoopStyle(count, dim, to_entry));
        o.i("to_entry", to_entry);
        break;
      }
      case 32:
      case 33: {
        const int64_t k = in.i();
        if (op == 32) n.update_.ftran(st.reg[k]);
        if (op == 33) n.update_.btran(st.reg[k]);
        dump_hvector(o, "reg", st.reg[k]);
        break;
      }
      case 34: {
        // Rows appended to the LP (whole new matrix and row scales), their
        // logicals made basic, then addRows with the new rows' matrix.
        const HighsInt k = in.h();
        st.lp.num_row_ += k;
        st.lp.a_matrix_.num_row_ = st.lp.num_row_;
        st.lp.a_matrix_.start_ = in.vi();
        st.lp.a_matrix_.index_ = in.vi();
        st.lp.a_matrix_.value_ = in.vd();
        st.lp.scale_.num_row = st.lp.num_row_;
        st.lp.scale_.row = in.vd();
        st.lp.row_lower_.assign(st.lp.num_row_, -1.0);
        st.lp.row_upper_.assign(st.lp.num_row_, 1.0);
        st.fmat = st.lp.a_matrix_;
        if (st.lp.scale_.has_scaling) st.fmat.applyScale(st.lp.scale_);
        for (HighsInt i = 0; i < k; i++)
          st.basic_index.push_back(st.lp.num_col_ + st.lp.num_row_ - k + i);
        HighsSparseMatrix ar;
        ar.format_ = MatrixFormat::kRowwise;
        ar.num_row_ = k;
        ar.num_col_ = st.lp.num_col_;
        ar.start_ = in.vi();
        ar.index_ = in.vi();
        ar.value_ = in.vd();
        st.point();
        n.addRows(&st.lp, st.basic_index.data(), &ar);
        break;
      }
    }
    if (dump_every || !in.more()) {
      dump_nla(o, n);
      o.vi("st.basic_index", st.basic_index);
    }
  }
}

}  // namespace

extern "C" {

// Runs Phase 6 program `prog`; see oracle5_run for the conventions.
void oracle6_run(int32_t prog, const int64_t* ia, int64_t ni, const double* da,
                 int64_t nd, const char* sa, int64_t ns, int32_t log_dev_level,
                 char** dump, size_t* dump_len, char** log, size_t* log_len,
                 char** out, size_t* out_len) {
  HighsOptions options;
  options.output_flag = true;
  options.log_to_console = false;
  options.log_dev_level = log_dev_level;
  options.log_options.user_log_callback = log_cb6;
  g_log6.clear();
  In6 in;
  in.ia = ia;
  in.ni = ni;
  in.da = da;
  in.nd = nd;
  in.sa = sa;
  in.ns = ns;
  Dump o;
  std::string stdout_text = capture_stdout6([&]() {
    switch (prog) {
      case 1:
        prog_factor(in, o, true);
        break;
      case 2:
        prog_factor(in, o, false);
        break;
      case 3:
        prog_nla(in, o, options, true);
        break;
      case 4:
        prog_nla(in, o, options, false);
        break;
    }
  });
  *dump = to_malloc6(o.s, dump_len);
  *log = to_malloc6(g_log6, log_len);
  *out = to_malloc6(stdout_text, out_len);
}

}  // extern "C"
