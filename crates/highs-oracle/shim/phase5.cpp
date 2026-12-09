// Oracle shim for Phase 5: the LP and model utilities and the rest of the
// data model. Everything here calls into the reference library itself.
//
// One entry point runs a "program": a stream of operations with their
// arguments (integers, doubles and byte strings in three arrays). The shim
// interprets it with the reference library; the Rust test interprets the
// same stream with the port. Both produce the same canonical dump (see
// oracle_dump.h), the log (through the log callback) and the standard
// output of `printf` reports.

#include <sstream>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

#include "io/Filereader.h"
#include "lp_data/HighsCallbackStruct.h"
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsInfoDebug.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsRanging.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsDebug.h"
#include "lp_data/HighsSolutionDebug.h"
#include "lp_data/HighsSolution.h"
#include "util/stringutil.h"
#include "lp_data/HighsOptions.h"
#include "lp_data/HighsRunData.h"
#include "model/HighsHessianUtils.h"
#include "model/HighsModel.h"
#include "util/HVector.h"
#include "util/HighsCDouble.h"
#include "util/HighsMatrixUtils.h"
#include "util/HighsSparseMatrix.h"
#include "util/HighsSparseVectorSum.h"
#include "util/HighsUtils.h"

#include "oracle_dump.h"

// Access to the private pricing helpers of HighsSparseMatrix through
// explicit instantiation (the access check does not apply there).
template <typename Tag, typename Tag::type M>
struct Rob5 {
  friend typename Tag::type get(Tag) { return M; }
};
#define HIGHS_ORACLE_ROB5(NAME, CLASS, TYPE, MEMBER) \
  struct NAME {                                     \
    typedef TYPE CLASS::*type;                      \
    friend type get(NAME);                          \
  };                                                \
  template struct Rob5<NAME, &CLASS::MEMBER>;
typedef void FDense(std::vector<double>&, const HVector&, const HighsInt,
                    const HighsInt) const;
typedef void FDenseQ(std::vector<HighsCDouble>&, const HVector&,
                     const HighsInt, const HighsInt) const;
typedef void FReport(const HighsInt, const double, const HighsInt,
                     const std::vector<double>&) const;
typedef void FReportQ(const HighsInt, const double, const HighsInt,
                      const std::vector<HighsCDouble>&) const;
typedef void FReportS(const HighsInt, const double, const HighsInt,
                      HighsSparseVectorSum&) const;
HIGHS_ORACLE_ROB5(RDense, HighsSparseMatrix, FDense, priceByRowDenseResult)
HIGHS_ORACLE_ROB5(RDenseQ, HighsSparseMatrix, FDenseQ, priceByRowDenseResult)
HIGHS_ORACLE_ROB5(RReport, HighsSparseMatrix, FReport, debugReportRowPrice)
HIGHS_ORACLE_ROB5(RReportQ, HighsSparseMatrix, FReportQ, debugReportRowPrice)
HIGHS_ORACLE_ROB5(RReportS, HighsSparseMatrix, FReportS, debugReportRowPrice)

namespace {

std::string g_log5;

void log_cb5(HighsLogType type, const char* msg, void*) {
  g_log5 += std::to_string(int(type));
  g_log5 += '|';
  g_log5 += msg;
  g_log5 += '\x1f';
}

char* to_malloc5(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(malloc(s.size() + 1));
  memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *len = s.size();
  return p;
}

// Runs f with C's `stdout` stream replaced by a memory stream, so that
// only stdio output (printf, puts) is captured, not other writes to file
// descriptor 1 (the test harness of parallel tests writes there).
template <typename F>
std::string capture_stdout5(F f) {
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

struct In {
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
  HighsCDouble cd() {
    double w[2] = {d(), d()};
    HighsCDouble c;
    memcpy(&c, w, sizeof c);
    return c;
  }
};

void cd_hex(Dump& o, const HighsCDouble& c) {
  double w[2];
  memcpy(w, &c, sizeof w);
  o.hex(w[0]);
  o.s += ':';
  o.hex(w[1]);
}

void dcd(Dump& o, const char* k, const HighsCDouble& c) {
  o.key(k);
  o.s += '=';
  cd_hex(o, c);
  o.s += '\n';
}

void vcd(Dump& o, const char* k, const std::vector<HighsCDouble>& v) {
  o.key(k);
  o.s += '[';
  o.s += std::to_string(v.size());
  o.s += "]=";
  for (const auto& c : v) {
    cd_hex(o, c);
    o.s += ',';
  }
  o.s += '\n';
}

void dump_ic(Dump& o, const HighsIndexCollection& ic) {
  o.i("ic.dimension_", ic.dimension_);
  o.i("ic.is_interval_", ic.is_interval_);
  o.i("ic.from_", ic.from_);
  o.i("ic.to_", ic.to_);
  o.i("ic.is_set_", ic.is_set_);
  o.i("ic.set_num_entries_", ic.set_num_entries_);
  o.vi("ic.set_", ic.set_);
  o.i("ic.is_mask_", ic.is_mask_);
  o.vi("ic.mask_", ic.mask_);
}

// Reads an index collection description and creates it with `create`.
HighsInt read_ic(In& in, HighsIndexCollection& ic) {
  ic = HighsIndexCollection();
  int64_t kind = in.i();
  if (kind == 0) {
    HighsInt from = in.h(), to = in.h(), dim = in.h();
    return create(ic, from, to, dim);
  } else if (kind == 1) {
    std::vector<HighsInt> set = in.vi();
    HighsInt dim = in.h();
    return create(ic, HighsInt(set.size()), set.data(), dim);
  } else {
    HighsInt dim = in.h();
    std::vector<HighsInt> mask = in.vi();
    return create(ic, mask.data(), dim);
  }
}

template <typename R>
void dump_hvector(Dump& o, const std::string& p, const HVectorBase<R>& v);

template <>
void dump_hvector(Dump& o, const std::string& p, const HVectorBase<double>& v) {
  o.i((p + "size").c_str(), v.size);
  o.i((p + "count").c_str(), v.count);
  o.vi((p + "index").c_str(), v.index);
  o.vd((p + "array").c_str(), v.array);
  o.d((p + "synthetic_tick").c_str(), v.synthetic_tick);
  {
    long long sum = 0;
    for (auto c : v.cwork) sum += c;
    o.i((p + "cwork.size").c_str(), (long long)v.cwork.size());
    o.i((p + "cwork.sum").c_str(), sum);
  }
  o.vi((p + "iwork").c_str(), v.iwork);
  o.i((p + "next_set").c_str(), v.next != nullptr);
  o.i((p + "packFlag").c_str(), v.packFlag);
  o.i((p + "packCount").c_str(), v.packCount);
  o.vi((p + "packIndex").c_str(), v.packIndex);
  o.vd((p + "packValue").c_str(), v.packValue);
}

template <>
void dump_hvector(Dump& o, const std::string& p, const HVectorBase<HighsCDouble>& v) {
  o.i((p + "size").c_str(), v.size);
  o.i((p + "count").c_str(), v.count);
  o.vi((p + "index").c_str(), v.index);
  vcd(o, (p + "array").c_str(), v.array);
  o.d((p + "synthetic_tick").c_str(), v.synthetic_tick);
  {
    long long sum = 0;
    for (auto c : v.cwork) sum += c;
    o.i((p + "cwork.size").c_str(), (long long)v.cwork.size());
    o.i((p + "cwork.sum").c_str(), sum);
  }
  o.vi((p + "iwork").c_str(), v.iwork);
  o.i((p + "next_set").c_str(), v.next != nullptr);
  o.i((p + "packFlag").c_str(), v.packFlag);
  o.i((p + "packCount").c_str(), v.packCount);
  o.vi((p + "packIndex").c_str(), v.packIndex);
  vcd(o, (p + "packValue").c_str(), v.packValue);
}

// Test scaffolding (not a HiGHS function): sets entries, indexing those
// that were zero, so that the vector stays consistent.
void fill_hvector(In& in, HVector& v) {
  int64_t n = in.i();
  for (int64_t k = 0; k < n; k++) {
    HighsInt idx = in.h();
    double x = in.d();
    if (v.array[idx] == 0) v.index[v.count++] = idx;
    v.array[idx] = x;
  }
}
void fill_hvector(In& in, HVectorQuad& v) {
  int64_t n = in.i();
  for (int64_t k = 0; k < n; k++) {
    HighsInt idx = in.h();
    HighsCDouble x = in.cd();
    if (double(v.array[idx]) == 0) v.index[v.count++] = idx;
    v.array[idx] = x;
  }
}

// ------------------------------------------------------------ programs --

// 1: index collections and the small helpers of HighsUtils.
void prog_index(In& in, Dump& o) {
  HighsIndexCollection ic;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    switch (op) {
      case 0: {
        HighsInt from = in.h(), to = in.h(), dim = in.h();
        o.i("rc", create(ic, from, to, dim));
        break;
      }
      case 1: {
        std::vector<HighsInt> set = in.vi();
        HighsInt dim = in.h();
        o.i("rc", create(ic, HighsInt(set.size()), set.data(), dim));
        break;
      }
      case 2: {
        HighsInt dim = in.h();
        std::vector<HighsInt> mask = in.vi();
        o.i("rc", create(ic, mask.data(), dim));
        break;
      }
      case 3:
        o.i("ok", ok(ic));
        break;
      case 4: {
        HighsInt from = -7, to = -7;
        limits(ic, from, to);
        o.i("from", from);
        o.i("to", to);
        break;
      }
      case 5:
        o.i("dataSize", dataSize(ic));
        break;
      case 6: {
        HighsInt from_k, to_k;
        limits(ic, from_k, to_k);
        HighsInt out_from = -9, out_to = -9, in_from = -9, in_to = -1, cur = 0;
        for (HighsInt k = from_k; k <= to_k; k++) {
          updateOutInIndex(ic, out_from, out_to, in_from, in_to, cur);
          o.i("out_from", out_from);
          o.i("out_to", out_to);
          o.i("in_from", in_from);
          o.i("in_to", in_to);
          o.i("cur", cur);
          if (in_to >= ic.dimension_ - 1) break;
        }
        break;
      }
      case 7:
        ic = HighsIndexCollection();
        break;
      case 8: {
        std::vector<double> v = in.vd();
        o.d("norm2", getNorm2(v));
        break;
      }
      case 9: {
        double a = in.d(), b = in.d();
        o.d("reldiff", highsRelativeDifference(a, b));
        break;
      }
      case 10:
        o.d("pow2scale", nearestPowerOfTwoScale(in.d()));
        break;
      case 11: {
        double v = in.d(), lb = in.d(), ub = in.d(), eps = in.d();
        o.i("termIsZero", termIsZero(v, lb, ub, eps));
        break;
      }
    }
    dump_ic(o, ic);
  }
}

void dump_vd(Dump& o, const HighsValueDistribution& v) {
  o.str("vd.distribution_name_", v.distribution_name_);
  o.str("vd.value_name_", v.value_name_);
  o.i("vd.num_count_", v.num_count_);
  o.i("vd.num_zero_", v.num_zero_);
  o.i("vd.num_one_", v.num_one_);
  o.d("vd.min_value_", v.min_value_);
  o.d("vd.max_value_", v.max_value_);
  o.vd("vd.limit_", v.limit_);
  o.vi("vd.count_", v.count_);
  o.i("vd.sum_count_", v.sum_count_);
}

void dump_sd(Dump& o, const HighsScatterData& s) {
  o.i("sd.max_num_point_", s.max_num_point_);
  o.i("sd.num_point_", s.num_point_);
  o.i("sd.last_point_", s.last_point_);
  o.vd("sd.value0_", s.value0_);
  o.vd("sd.value1_", s.value1_);
  o.i("sd.have_regression_coeff_", s.have_regression_coeff_);
  o.d("sd.linear_coeff0_", s.linear_coeff0_);
  o.d("sd.linear_coeff1_", s.linear_coeff1_);
  o.d("sd.linear_regression_error_", s.linear_regression_error_);
  o.d("sd.log_coeff0_", s.log_coeff0_);
  o.d("sd.log_coeff1_", s.log_coeff1_);
  o.d("sd.log_regression_error_", s.log_regression_error_);
  o.i("sd.num_error_comparison_", s.num_error_comparison_);
  o.i("sd.num_awful_linear_", s.num_awful_linear_);
  o.i("sd.num_awful_log_", s.num_awful_log_);
  o.i("sd.num_bad_linear_", s.num_bad_linear_);
  o.i("sd.num_bad_log_", s.num_bad_log_);
  o.i("sd.num_fair_linear_", s.num_fair_linear_);
  o.i("sd.num_fair_log_", s.num_fair_log_);
  o.i("sd.num_better_linear_", s.num_better_linear_);
  o.i("sd.num_better_log_", s.num_better_log_);
}

// 2: analysis reports, value distributions and scatter data.
void prog_analysis(In& in, Dump& o, HighsOptions& options) {
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    switch (op) {
      case 0: {
        bool null_log = in.i();
        std::string msg = in.s();
        std::vector<double> vec = in.vd();
        bool list = in.i();
        std::string model = in.s();
        analyseVectorValues(null_log ? nullptr : &options.log_options, msg,
                            HighsInt(vec.size()), vec, list, model);
        break;
      }
      case 1: {
        bool null_log = in.i();
        std::string msg = in.s();
        std::vector<HighsInt> vec = in.vi();
        std::string model = in.s();
        analyseVectorValues(null_log ? nullptr : &options.log_options, msg,
                            HighsInt(vec.size()), vec, model);
        break;
      }
      case 2: {
        std::string msg = in.s();
        HighsInt num_col = in.h(), num_row = in.h();
        std::vector<HighsInt> start = in.vi(), index = in.vi();
        analyseMatrixSparsity(options.log_options, msg.c_str(), num_col,
                              num_row, start, index);
        break;
      }
      case 3: {
        HighsValueDistribution vd = HighsValueDistribution();
        std::string name = in.s(), value_name = in.s();
        double mn = in.d(), mx = in.d(), base = in.d();
        bool rc = initialiseValueDistribution(name, value_name, mn, mx, base,
                                              vd);
        o.i("init", rc);
        int64_t n = in.i();
        HighsInt mu = in.h();
        std::vector<double> values;
        for (int64_t k = 0; k < n; k++) values.push_back(in.d());
        if (rc) {
          for (double v : values)
            o.i("update", updateValueDistribution(v, vd));
          o.i("log", logValueDistribution(options.log_options, vd, mu));
        }
        dump_vd(o, vd);
        break;
      }
      case 4: {
        HighsScatterData sd = HighsScatterData();
        std::string name = in.s();
        bool rc = initialiseScatterData(in.h(), sd);
        o.i("init", rc);
        int64_t n = in.i();
        for (int64_t k = 0; k < n; k++) {
          int64_t sub = in.i();
          o.i("sub", sub);
          double a = 0, b = 0;
          int64_t flag = 0;
          if (sub == 0) {
            a = in.d();
            b = in.d();
          } else if (sub == 2) {
            a = in.d();
            flag = in.i();
          } else if (sub == 3) {
            flag = in.i();
          }
          if (!rc) continue;
          switch (sub) {
            case 0: {
              o.i("update", updateScatterData(a, b, sd));
              break;
            }
            case 1:
              o.i("regress", regressScatterData(sd));
              break;
            case 2: {
              double x = a;
              bool log_regression = flag;
              double y = -1;
              o.i("predict", predictFromScatterData(sd, x, y, log_regression));
              o.d("predicted", y);
              break;
            }
            case 3:
              o.i("error", computeScatterDataRegressionError(sd, flag));
              break;
            case 4:
              o.i("print", printScatterData(name, sd));
              break;
            case 5:
              printScatterDataRegressionComparison(name, sd);
              break;
          }
          dump_sd(o, sd);
        }
        break;
      }
      case 5: {
        HighsInt of = in.h(), of_in = in.h();
        o.d("doublePercentage", doublePercentage(of, of_in));
        o.i("integerPercentage", integerPercentage(of, of_in));
        break;
      }
    }
  }
}

// 3: HVector and HVectorQuad.
void prog_hvector(In& in, Dump& o) {
  HVector v[2] = {HVector(), HVector()};
  HVectorQuad q[2] = {HVectorQuad(), HVectorQuad()};
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    int64_t which = in.i();
    int64_t k = in.i();
    switch (op) {
      case 0: {
        HighsInt size = in.h();
        if (which) q[k].setup(size); else v[k].setup(size);
        break;
      }
      case 1:
        if (which) q[k].clear(); else v[k].clear();
        break;
      case 2:
        if (which) q[k].clearScalars(); else v[k].clearScalars();
        break;
      case 3:
        if (which) q[k].tight(); else v[k].tight();
        break;
      case 4: {
        bool flag = in.i();
        if (which) {
          q[k].packFlag = flag;
          q[k].pack();
        } else {
          v[k].packFlag = flag;
          v[k].pack();
        }
        break;
      }
      case 5:
        if (which) q[k].reIndex(); else v[k].reIndex();
        break;
      case 6: {
        int64_t from_which = in.i(), from_k = in.i();
        if (which) {
          if (from_which) q[k].copy(&q[from_k]); else q[k].copy(&v[from_k]);
        } else {
          if (from_which) v[k].copy(&q[from_k]); else v[k].copy(&v[from_k]);
        }
        break;
      }
      case 7:
        if (which) dcd(o, "norm2", q[k].norm2()); else o.d("norm2", v[k].norm2());
        break;
      case 8: {
        int64_t x_cd = in.i();
        double xd = 0;
        HighsCDouble xc = 0.0;
        if (x_cd) xc = in.cd(); else xd = in.d();
        int64_t from_which = in.i(), from_k = in.i();
        if (which) {
          if (x_cd) {
            if (from_which) q[k].saxpy(xc, &q[from_k]); else q[k].saxpy(xc, &v[from_k]);
          } else {
            if (from_which) q[k].saxpy(xd, &q[from_k]); else q[k].saxpy(xd, &v[from_k]);
          }
        } else {
          if (x_cd) {
            if (from_which) v[k].saxpy(xc, &q[from_k]); else v[k].saxpy(xc, &v[from_k]);
          } else {
            if (from_which) v[k].saxpy(xd, &q[from_k]); else v[k].saxpy(xd, &v[from_k]);
          }
        }
        break;
      }
      case 9: {
        int64_t k2 = in.i();
        o.i("isEqual", which ? q[k].isEqual(q[k2]) : v[k].isEqual(v[k2]));
        break;
      }
      case 10:
        if (which) fill_hvector(in, q[k]); else fill_hvector(in, v[k]);
        break;
      case 11:
        if (which) q[k].count = -1; else v[k].count = -1;
        break;
      case 12: {
        double t = in.d();
        if (which) q[k].synthetic_tick = t; else v[k].synthetic_tick = t;
        break;
      }
    }
    dump_hvector(o, "v0.", v[0]);
    dump_hvector(o, "v1.", v[1]);
    dump_hvector(o, "q0.", q[0]);
    dump_hvector(o, "q1.", q[1]);
  }
}

void read_matrix(In& in, HighsSparseMatrix& m) {
  m.format_ = MatrixFormat(in.i());
  m.num_col_ = in.h();
  m.num_row_ = in.h();
  m.name_ = in.s();
  m.start_ = in.vi();
  m.p_end_ = in.vi();
  m.index_ = in.vi();
  m.value_ = in.vd();
}

std::vector<int8_t> read_partition(In& in) {
  std::vector<HighsInt> p = in.vi();
  std::vector<int8_t> r;
  for (HighsInt x : p) r.push_back(int8_t(x));
  return r;
}

// 4: HighsSparseMatrix.
void prog_matrix(In& in, Dump& o, HighsOptions& options) {
  HighsSparseMatrix m[3];
  HVector col = HVector(), res = HVector();
  HighsIndexCollection ic;
  HighsScale scale = HighsScale();
  const HighsLogOptions& lo = options.log_options;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    int64_t k = in.i();
    HighsSparseMatrix& a = m[k];
    switch (op) {
      case 0:
        read_matrix(in, a);
        break;
      case 1: {
        int64_t k2 = in.i();
        o.i("eq", a == m[k2]);
        o.i("equivalent", a.equivalent(m[k2]));
        break;
      }
      case 2: {
        std::vector<HighsInt> index = in.vi();
        std::vector<double> value = in.vd();
        double multiple = in.d();
        a.addVec(HighsInt(index.size()), index.data(), value.data(), multiple);
        break;
      }
      case 3:
        a.addCols(m[in.i()]);
        break;
      case 4:
        a.addRows(m[in.i()]);
        break;
      case 5:
      case 6: {
        HighsInt ix = in.h();
        HighsInt n = -1;
        std::vector<HighsInt> index(a.num_col_ + a.num_row_ + 1, -5);
        std::vector<double> value(a.num_col_ + a.num_row_ + 1, -5.0);
        if (op == 5) a.getCol(ix, n, index.data(), value.data());
        else a.getRow(ix, n, index.data(), value.data());
        o.i("num_nz", n);
        o.vi("index", index);
        o.vd("value", value);
        break;
      }
      case 7:
        o.i("create", read_ic(in, ic));
        break;
      case 8:
        a.deleteCols(ic);
        break;
      case 9:
        a.deleteRows(ic);
        break;
      case 10:
        o.i("status", int(a.assessStart(lo)));
        break;
      case 11:
        o.i("status", int(a.assessIndexBounds(lo)));
        break;
      case 12: {
        double small = in.d(), large = in.d();
        bool sum_duplicates = in.i();
        int64_t names = in.i();
        std::vector<std::string> col_names, row_names;
        for (int64_t j = 0; j < names; j++) col_names.push_back(in.s());
        int64_t rnames = in.i();
        for (int64_t j = 0; j < rnames; j++) row_names.push_back(in.s());
        o.i("status", int(a.assess(lo, small, large, sum_duplicates,
                                   names ? col_names.data() : nullptr,
                                   rnames ? row_names.data() : nullptr)));
        break;
      }
      case 13: {
        std::string name = in.s();
        options.small_matrix_value = in.d();
        options.large_matrix_value = in.d();
        o.i("status", int(a.assessExtremeValues(name, options)));
        break;
      }
      case 14: {
        double small = in.d(), large = in.d();
        double mn = -1, mx = -1;
        o.i("has", a.hasExtremeValues(small, large, mn, mx));
        o.d("min", mn);
        o.d("max", mx);
        break;
      }
      case 15:
      case 16: {
        HighsInt e = in.h();
        std::vector<double> s(op == 15 ? a.num_col_ : a.num_row_, -3.0);
        if (op == 15) a.considerColScaling(e, s.data());
        else a.considerRowScaling(e, s.data());
        o.vd("scale", s);
        break;
      }
      case 17: {
        HighsInt c = in.h();
        a.scaleCol(c, in.d());
        break;
      }
      case 18: {
        HighsInt r = in.h();
        a.scaleRow(r, in.d());
        break;
      }
      case 19:
        scale.col = in.vd();
        scale.row = in.vd();
        break;
      case 20:
        a.applyScale(scale);
        break;
      case 21:
        a.applyColScale(scale);
        break;
      case 22:
        a.applyRowScale(scale);
        break;
      case 23:
        a.unapplyScale(scale);
        break;
      case 24: {
        int64_t from_k = in.i();
        HighsInt from = in.h(), to = in.h();
        a.createSlice(m[from_k], from, to);
        break;
      }
      case 25: {
        double alpha = in.d();
        std::vector<double> x = in.vd(), y = in.vd();
        bool transpose = in.i();
        a.alphaProductPlusY(alpha, x, y, transpose);
        o.vd("y", y);
        break;
      }
      case 26:
      case 27:
      case 28:
      case 29: {
        std::vector<double> x = in.vd();
        std::vector<double> r = in.vd();
        if (op == 26) a.product(r, x);
        if (op == 27) a.productTranspose(r, x);
        if (op == 28) a.productQuad(r, x);
        if (op == 29) a.productTransposeQuad(r, x);
        o.vd("result", r);
        break;
      }
      case 30: {
        std::vector<double> rv = in.vd();
        std::vector<HighsInt> ri = in.vi();
        HighsInt debug_report = in.h();
        a.productTransposeQuad(rv, ri, col, debug_report);
        o.vd("result_value", rv);
        o.vi("result_index", ri);
        break;
      }
      case 31: {
        int64_t from_k = in.i();
        bool all = in.i();
        std::vector<int8_t> part = read_partition(in);
        a.createRowwisePartitioned(m[from_k], all ? nullptr : part.data());
        break;
      }
      case 32: {
        std::vector<int8_t> part = read_partition(in);
        o.i("partitionOk", a.debugPartitionOk(part.data()));
        break;
      }
      case 33:
      case 34: {
        bool quad = in.i();
        HighsInt debug_report = in.h();
        if (op == 33) a.priceByColumn(quad, res, col, debug_report);
        else a.priceByRow(quad, res, col, debug_report);
        break;
      }
      case 35: {
        bool quad = in.i();
        double expected = in.d();
        HighsInt from_index = in.h();
        double sw = in.d();
        HighsInt debug_report = in.h();
        a.priceByRowWithSwitch(quad, res, col, expected, from_index, sw,
                               debug_report);
        break;
      }
      case 36: {
        HighsInt var_in = in.h(), var_out = in.h();
        a.update(var_in, var_out, m[in.i()]);
        break;
      }
      case 37: {
        std::vector<double> x = in.vd();
        HighsInt use_col = in.h();
        o.d("dot", a.computeDot(x, use_col));
        o.d("dotv", a.computeDot(col, use_col));
        break;
      }
      case 38: {
        HighsInt use_col = in.h();
        a.collectAj(res, use_col, in.d());
        break;
      }
      case 39: {
        std::vector<double> r = in.vd();
        HighsInt from_index = in.h(), debug_report = in.h();
        (a.*get(RDense()))(r, col, from_index, debug_report);
        o.vd("result", r);
        break;
      }
      case 40: {
        int64_t n = in.i();
        std::vector<HighsCDouble> r;
        for (int64_t j = 0; j < n; j++) r.push_back(in.cd());
        HighsInt from_index = in.h(), debug_report = in.h();
        (a.*get(RDenseQ()))(r, col, from_index, debug_report);
        vcd(o, "result", r);
        break;
      }
      case 41: {
        int64_t variant = in.i();
        HighsInt row = in.h();
        double multiplier = in.d();
        HighsInt to_el = in.h();
        if (variant == 0) {
          std::vector<double> r = in.vd();
          (a.*get(RReport()))(row, multiplier, to_el, r);
        } else if (variant == 1) {
          int64_t n = in.i();
          std::vector<HighsCDouble> r;
          for (int64_t j = 0; j < n; j++) r.push_back(in.cd());
          (a.*get(RReportQ()))(row, multiplier, to_el, r);
        } else {
          HighsSparseVectorSum sum(in.h());
          (a.*get(RReportS()))(row, multiplier, to_el, sum);
          vcd(o, "sum.values", sum.values);
          o.vi("sum.nonzeroinds", sum.nonzeroinds);
        }
        break;
      }
      case 42:
        o.i("legal", a.legalDimensions(lo));
        break;
      case 43:
        o.i("status", int(a.trimDimensions(lo)));
        break;
      case 44:
        o.i("numVec", a.numVec());
        o.i("vecDim", a.vecDim());
        break;
      case 45:
      case 46: {
        HVector& v = op == 45 ? col : res;
        v.setup(in.h());
        fill_hvector(in, v);
        if (in.i()) v.count = -1;
        break;
      }
      case 47:
        if (in.i()) a.ensureRowwise(); else a.ensureColwise();
        break;
    }
    dump_matrix(o, "m0.", m[0]);
    dump_matrix(o, "m1.", m[1]);
    dump_matrix(o, "m2.", m[2]);
    dump_hvector(o, "col.", col);
    dump_hvector(o, "res.", res);
  }
}

// 5: HighsMatrixUtils on raw vectors.
void prog_matrix_utils(In& in, Dump& o, HighsOptions& options) {
  const HighsLogOptions& lo = options.log_options;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    std::string class_name = in.s(), matrix_name = in.s();
    HighsInt vec_dim = in.h(), num_vec = in.h();
    bool partitioned = in.i();
    std::vector<HighsInt> start = in.vi(), p_end = in.vi(), index = in.vi();
    std::vector<double> value = in.vd();
    switch (op) {
      case 0: {
        double small = in.d(), large = in.d();
        bool sum_duplicates = in.i();
        HighsStatus s =
            partitioned
                ? assessMatrix(lo, class_name, matrix_name, vec_dim, num_vec,
                               true, start, p_end, index, value, small, large,
                               sum_duplicates)
                : assessMatrix(lo, class_name, matrix_name, vec_dim, num_vec,
                               start, index, value, small, large,
                               sum_duplicates);
        o.i("status", int(s));
        break;
      }
      case 1:
        o.i("legal", legalMatrixDimensions(lo, class_name, matrix_name,
                                           num_vec, partitioned, start, p_end,
                                           index, value));
        break;
      case 2:
        o.i("status", int(trimMatrixDimensions(lo, class_name, matrix_name,
                                               num_vec, partitioned, start,
                                               p_end, index, value)));
        break;
    }
    o.vi("start", start);
    o.vi("p_end", p_end);
    o.vi("index", index);
    o.vd("value", value);
  }
}


void read_matrix_into(In& in, HighsSparseMatrix& m) { read_matrix(in, m); }

// Loads an LP: every field the dump shows.
void read_lp(In& in, HighsLp& lp) {
  lp.num_col_ = in.h();
  lp.num_row_ = in.h();
  lp.col_cost_ = in.vd();
  lp.col_lower_ = in.vd();
  lp.col_upper_ = in.vd();
  lp.row_lower_ = in.vd();
  lp.row_upper_ = in.vd();
  read_matrix(in, lp.a_matrix_);
  lp.sense_ = ObjSense(in.i());
  lp.offset_ = in.d();
  lp.model_name_ = in.s();
  lp.origin_name_ = in.s();
  lp.objective_name_ = in.s();
  int64_t n = in.i();
  lp.col_names_.clear();
  for (int64_t k = 0; k < n; k++) lp.col_names_.push_back(in.s());
  n = in.i();
  lp.row_names_.clear();
  for (int64_t k = 0; k < n; k++) lp.row_names_.push_back(in.s());
  std::vector<HighsInt> integrality = in.vi();
  lp.integrality_.clear();
  for (HighsInt t : integrality) lp.integrality_.push_back(HighsVarType(t));
  lp.scale_.strategy = in.h();
  lp.scale_.has_scaling = in.i();
  lp.scale_.num_col = in.h();
  lp.scale_.num_row = in.h();
  lp.scale_.cost = in.d();
  lp.scale_.col = in.vd();
  lp.scale_.row = in.vd();
  lp.is_scaled_ = in.i();
  lp.has_infinite_cost_ = in.i();
  HighsLpMods& m = lp.mods_;
  m.save_non_semi_variable_index = in.vi();
  m.save_inconsistent_semi_variable_index = in.vi();
  m.save_inconsistent_semi_variable_lower_bound_value = in.vd();
  m.save_inconsistent_semi_variable_upper_bound_value = in.vd();
  std::vector<HighsInt> types = in.vi();
  m.save_inconsistent_semi_variable_type.clear();
  for (HighsInt t : types) m.save_inconsistent_semi_variable_type.push_back(HighsVarType(t));
  m.save_relaxed_semi_variable_lower_bound_index = in.vi();
  m.save_relaxed_semi_variable_lower_bound_value = in.vd();
  m.save_tightened_semi_variable_upper_bound_index = in.vi();
  m.save_tightened_semi_variable_upper_bound_value = in.vd();
}

// Dumps of a solution and a basis.
void dump_solution(Dump& o, const HighsSolution& s) {
  o.i("sol.value_valid", s.value_valid);
  o.i("sol.dual_valid", s.dual_valid);
  o.vd("sol.col_value", s.col_value);
  o.vd("sol.col_dual", s.col_dual);
  o.vd("sol.row_value", s.row_value);
  o.vd("sol.row_dual", s.row_dual);
}

void dump_basis(Dump& o, const HighsBasis& b) {
  o.i("basis.valid", b.valid);
  o.i("basis.alien", b.alien);
  o.i("basis.useful", b.useful);
  o.i("basis.was_alien", b.was_alien);
  o.i("basis.debug_id", b.debug_id);
  o.i("basis.debug_update_count", b.debug_update_count);
  o.str("basis.debug_origin_name", b.debug_origin_name);
  std::vector<HighsInt> c, r;
  for (HighsBasisStatus x : b.col_status) c.push_back(HighsInt(x));
  for (HighsBasisStatus x : b.row_status) r.push_back(HighsInt(x));
  o.vi("basis.col_status", c);
  o.vi("basis.row_status", r);
}

void read_basis_statuses(In& in, std::vector<HighsBasisStatus>& v) {
  std::vector<HighsInt> t = in.vi();
  v.clear();
  for (HighsInt x : t) v.push_back(HighsBasisStatus(x));
}

// 6: HighsLp.
void prog_lp(In& in, Dump& o, HighsOptions& options, bool dump_every) {
  HighsModel md[2];
  HighsIndexCollection ic;
  const HighsLogOptions& lo = options.log_options;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    int64_t k = in.i();
    HighsLp& lp = md[k].lp_;
    HighsLp& other = md[1 - k].lp_;
    switch (op) {
      case 0:
        read_lp(in, lp);
        break;
      case 1:
        o.i("eq", lp == other);
        o.i("equalButForNames", lp.equalButForNames(other));
        o.i("equalButForScalingAndNames", lp.equalButForScalingAndNames(other));
        o.i("equalVectors", lp.equalVectors(other));
        o.i("equalNames", lp.equalNames(other));
        o.i("equalScaling", lp.equalScaling(other));
        break;
      case 2: {
        double inf = in.d();
        o.i("hasInfiniteCost", lp.hasInfiniteCost(inf));
        o.i("hasSemiVariables", lp.hasSemiVariables());
        o.i("hasMods", lp.hasMods());
        o.i("needsMods", lp.needsMods(inf));
        o.i("isMip", lp.isMip());
        break;
      }
      case 3: {
        std::vector<double> x = in.vd();
        o.d("objectiveValue", lp.objectiveValue(x));
        dcd(o, "objectiveCDoubleValue", lp.objectiveCDoubleValue(x));
        break;
      }
      case 4:
        lp.resetScale();
        break;
      case 5:
        lp.exactResize();
        break;
      case 6:
        o.i("okNames", lp.okNames());
        break;
      case 7:
        lp.flipObjectiveAndSense();
        break;
      case 8:
        lp.clearScaling();
        break;
      case 9:
        lp.applyScale();
        break;
      case 10:
        lp.unapplyScale();
        break;
      case 11:
        lp.moveBackLpAndUnapplyScaling(other);
        break;
      case 12:
        o.i("create", read_ic(in, ic));
        lp.deleteCols(ic);
        break;
      case 13:
        o.i("create", read_ic(in, ic));
        lp.deleteRows(ic);
        break;
      case 14:
        o.i("legal", lp.legalDimensions(in.s(), lo));
        break;
      case 15:
        o.i("status", int(lp.trimDimensions(lo)));
        break;
      case 16:
        lp.unapplyMods();
        break;
      case 17:
        lp.setMatrixDimensions();
        break;
      case 18:
        lp.clear();
        break;
      case 19:
        lp.setFormat(MatrixFormat(in.i()));
        break;
      case 20: {
        // Read a model file (output off) into md[k], as Highs::passModel
        // would see it: matrix dimensions set.
        std::string path = in.s();
        HighsOptions quiet;
        quiet.output_flag = false;
        Filereader* reader = Filereader::getFilereader(quiet.log_options, path);
        md[k].clear();
        if (reader) {
          o.i("read", int(reader->readModelFromFile(quiet, path, md[k])));
          delete reader;
        }
        md[k].lp_.setMatrixDimensions();
        break;
      }
      case 22:
      case 23: {
        options.infinite_cost = in.d();
        options.infinite_bound = in.d();
        options.small_matrix_value = in.d();
        options.large_matrix_value = in.d();
        // An empty name vector must not keep a buffer (H34).
        if (lp.col_names_.empty()) std::vector<std::string>().swap(lp.col_names_);
        if (lp.row_names_.empty()) std::vector<std::string>().swap(lp.row_names_);
        o.i("status", int(op == 22 ? assessLp(lp, options) : lp.assess(options)));
        break;
      }
      case 24: {
        bool made = false;
        o.i("status", int(assessSemiVariables(lp, options, made)));
        o.i("made", made);
        break;
      }
      case 25: {
        bool made = false;
        relaxSemiVariables(lp, made);
        o.i("made", made);
        break;
      }
      case 26: {
        std::vector<double> x = in.vd();
        options.primal_feasibility_tolerance = in.d();
        o.i("active", activeModifiedUpperBounds(options, lp, x));
        break;
      }
      case 27:
        options.primal_feasibility_tolerance = in.d();
        o.i("status", int(cleanBounds(options, lp)));
        break;
      case 28:
      case 29: {
        HighsUserScaleData data;
        HighsInt os = in.h(), bs = in.h();
        double ic = in.d(), ib = in.d(), sm = in.d(), lg = in.d();
        data.initialise(os, bs, ic, ib, sm, lg);
        if (op == 28) {
          o.i("status", int(userScaleLp(lp, data, lo)));
        } else {
          userScaleLp(lp, data, in.i());
          std::string m;
          o.i("warning", data.scaleWarning(m));
          o.str("wmsg", m);
          m = "";
          o.i("error", data.scaleError(m));
          o.str("emsg", m);
        }
        o.i("ninfc", data.num_infinite_costs);
        o.i("ninfcb", data.num_infinite_col_bounds);
        o.i("ninfrb", data.num_infinite_row_bounds);
        o.i("nsmall", data.num_small_matrix_values);
        o.i("nlarge", data.num_large_matrix_values);
        break;
      }
      case 30:
      case 31: {
        options.simplex_scale_strategy = in.h();
        options.allowed_matrix_scale_factor = in.h();
        options.highs_analysis_level = in.h();
        if (op == 30)
          o.i("new", considerScaling(options, lp));
        else
          scaleLp(options, lp, in.i());
        break;
      }
      case 32: {
        HighsInt c = in.h();
        o.i("status", int(applyScalingToLpCol(lp, c, in.d())));
        break;
      }
      case 33: {
        HighsInt r = in.h();
        o.i("status", int(applyScalingToLpRow(lp, r, in.d())));
        break;
      }
      case 34: {
        HighsSolution sol;
        sol.col_value = in.vd();
        sol.col_dual = in.vd();
        sol.row_value = in.vd();
        sol.row_dual = in.vd();
        unscaleSolution(sol, lp.scale_);
        o.vd("col_value", sol.col_value);
        o.vd("col_dual", sol.col_dual);
        o.vd("row_value", sol.row_value);
        o.vd("row_dual", sol.row_dual);
        break;
      }
      case 35: {
        HighsInt n = in.h();
        std::vector<double> c = in.vd(), l = in.vd(), u = in.vd();
        appendColsToLpVectors(lp, n, c, l, u);
        break;
      }
      case 36: {
        HighsInt n = in.h();
        std::vector<double> l = in.vd(), u = in.vd();
        appendRowsToLpVectors(lp, n, l, u);
        break;
      }
      case 37: {
        std::vector<double> sc = in.vd();
        o.i("create", read_ic(in, ic));
        deleteScale(sc, ic);
        o.vd("scale", sc);
        break;
      }
      case 38: {
        HighsInt r = in.h(), c = in.h();
        double v = in.d(), small = in.d();
        o.i("status", int(changeLpMatrixCoeff(lo, lp, r, c, v, small)));
        break;
      }
      case 39: {
        o.i("create", read_ic(in, ic));
        std::vector<HighsInt> t = in.vi();
        std::vector<HighsVarType> types;
        for (HighsInt x : t) types.push_back(HighsVarType(x));
        o.i("status", int(changeLpIntegrality(lp, ic, types, options)));
        break;
      }
      case 40: {
        o.i("create", read_ic(in, ic));
        std::vector<double> c = in.vd();
        changeLpCosts(lp, ic, c, in.d());
        break;
      }
      case 41:
      case 42: {
        o.i("create", read_ic(in, ic));
        std::vector<double> l = in.vd(), u = in.vd();
        if (op == 41) changeLpColBounds(lp, ic, l, u);
        else changeLpRowBounds(lp, ic, l, u);
        break;
      }
      case 43: {
        o.i("numInt", getNumInt(lp));
        HighsInt f = in.h(), t = in.h();
        std::vector<double> a(lp.num_col_ + 1, -1.0), b(lp.num_col_ + 1, -1.0), c(lp.num_col_ + 1, -1.0);
        getLpCosts(lp, f, t, a.data());
        getLpColBounds(lp, f, t, b.data(), in.i() ? c.data() : nullptr);
        o.vd("costs", a);
        o.vd("lower", b);
        o.vd("upper", c);
        HighsInt fr = in.h(), tr = in.h();
        std::vector<double> d(lp.num_row_ + 1, -1.0), e(lp.num_row_ + 1, -1.0);
        getLpRowBounds(lp, fr, tr, in.i() ? d.data() : nullptr, e.data());
        o.vd("rlower", d);
        o.vd("rupper", e);
        HighsInt r = in.h(), cc = in.h();
        double val = -1;
        getLpMatrixCoefficient(lp, r, cc, &val);
        o.d("coeff", val);
        break;
      }
      case 44:
        reportLp(lo, lp, HighsLogType(in.i()));
        break;
      case 45:
        analyseLp(lo, lp);
        break;
      case 46:
        o.str("type", highsVarTypeToString(in.h()));
        break;
      case 47: {
        std::string path = in.s();
        HighsInt style = in.h();
        HighsSolution sol;
        HighsBasis basis;
        sol.col_value = in.vd();
        basis.valid = in.i();
        o.i("status", int(readSolutionFile(path, options, lp, basis, sol, style)));
        dump_solution(o, sol);
        dump_basis(o, basis);
        break;
      }
      case 48: {
        std::string path = in.s();
        HighsBasis basis;
        read_basis_statuses(in, basis.col_status);
        read_basis_statuses(in, basis.row_status);
        o.i("status", int(readBasisFile(lo, lp, basis, path)));
        dump_basis(o, basis);
        break;
      }
      case 49: {
        int64_t where = in.i();
        std::string path = in.s();
        HighsBasis basis;
        basis.valid = in.i();
        read_basis_statuses(in, basis.col_status);
        read_basis_statuses(in, basis.row_status);
        FILE* file = where == 0 ? fopen(path.c_str(), "w") : where == 1 ? stdout : nullptr;
        writeBasisFile(file, options, lp, basis);
        if (where == 0) {
          fclose(file);
          std::ifstream f(path, std::ios::binary);
          std::stringstream b;
          b << f.rdbuf();
          o.str("file", b.str());
          std::remove(path.c_str());
        }
        break;
      }
      case 50: {
        HighsSolution sol;
        sol.row_dual = in.vd();
        sol.col_dual = in.vd();
        o.i("status", int(calculateColDualsQuad(lp, sol)));
        o.vd("col_dual", sol.col_dual);
        break;
      }
      case 51: {
        std::vector<double> x = in.vd(), y = in.vd();
        HighsInt report_row = in.h();
        o.i("status", int(calculateRowValuesQuad(lp, x, y, report_row)));
        o.vd("row_value", y);
        break;
      }
      case 52:
        reportPresolveReductions(lo, HighsPresolveStatus(in.i()), lp, other);
        break;
      case 53:
        o.i("LiDSE", isLessInfeasibleDSECandidate(lo, lp));
        break;
      case 54: {
        HighsSolution sol;
        sol.value_valid = in.i();
        sol.col_value = in.vd();
        sol.row_value = in.vd();
        other = withoutSemiVariables(lp, sol, in.d());
        dump_solution(o, sol);
        break;
      }
      case 55:
        removeRowsOfCountOne(lo, lp);
        break;
      case 56:
      case 57: {
        o.i("create", read_ic(in, ic));
        HighsInt dim = ic.dimension_;
        std::vector<double> d[3];
        bool give[3], want[6];
        for (int j = 0; j < 3; j++) {
          give[j] = in.i();
          d[j] = in.vd();
        }
        for (int j = 0; j < 6; j++) want[j] = in.i();
        HighsInt nnz = lp.a_matrix_.numNz();
        std::vector<double> sv[3];
        for (int j = 0; j < 3; j++) sv[j].assign(dim + 1, -1.0);
        std::vector<HighsInt> st(dim + 1, -1), ix(nnz + 1, -1);
        std::vector<double> va(nnz + 1, -1.0);
        HighsInt num_sub = -5, num_nz = -5;
        auto fn = op == 56 ? getSubVectors : getSubVectorsTranspose;
        fn(ic, dim, give[0] ? d[0].data() : nullptr, give[1] ? d[1].data() : nullptr,
           give[2] ? d[2].data() : nullptr, lp.a_matrix_, num_sub,
           want[0] ? sv[0].data() : nullptr, want[1] ? sv[1].data() : nullptr,
           want[2] ? sv[2].data() : nullptr, num_nz, want[3] ? st.data() : nullptr,
           want[4] ? ix.data() : nullptr, want[5] ? va.data() : nullptr);
        o.i("num_sub", num_sub);
        o.i("num_nz", num_nz);
        for (int j = 0; j < 3; j++) o.vd("sv", sv[j]);
        o.vi("start", st);
        o.vi("index", ix);
        o.vd("value", va);
        break;
      }
      case 58: {
        std::string message = in.s();
        options.primal_feasibility_tolerance = in.d();
        options.mip_feasibility_tolerance = in.d();
        options.solve_relaxation = in.i();
        HighsSolution sol;
        sol.value_valid = in.i();
        sol.col_value = in.vd();
        sol.row_value = in.vd();
        bool valid = true, integral = true, feasible = true;
        o.i("status", int(assessLpPrimalSolution(message, options, lp, sol, valid, integral, feasible)));
        o.i("valid", valid);
        o.i("integral", integral);
        o.i("feasible", feasible);
        break;
      }
      case 59: {
        bool as_mip = in.i();
        options.primal_feasibility_tolerance = in.d();
        options.mip_feasibility_tolerance = in.d();
        double primal = in.d(), lower = in.d(), upper = in.d();
        HighsVarType type = HighsVarType(in.i());
        double ci = -1, ii = -1;
        assessColPrimalSolution(as_mip, options, primal, lower, upper, type, ci, ii);
        o.d("col_infeasibility", ci);
        o.d("integer_infeasibility", ii);
        break;
      }
      case 21:
        lp.scale_.strategy = in.h();
        lp.scale_.has_scaling = in.i();
        lp.scale_.num_col = in.h();
        lp.scale_.num_row = in.h();
        lp.scale_.cost = in.d();
        lp.scale_.col = in.vd();
        lp.scale_.row = in.vd();
        break;
    }
    if (dump_every || !in.more()) {
      dump_model(o, md[0]);
      dump_model(o, md[1]);
    }
  }
}

// 7: HighsNameHash (entries dumped in sorted order).
void dump_hash(Dump& o, const HighsNameHash& h) {
  std::vector<std::pair<std::string, int>> e(h.name2index.begin(),
                                             h.name2index.end());
  std::sort(e.begin(), e.end());
  o.i("hash.size", (long long)e.size());
  for (auto& x : e) {
    o.str("name", x.first);
    o.i("index", x.second);
  }
}

void prog_name_hash(In& in, Dump& o) {
  HighsNameHash h;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    std::vector<std::string> names;
    if (op == 0 || op == 1 || op == 5) {
      int64_t n = in.i();
      for (int64_t k = 0; k < n; k++) names.push_back(in.s());
    }
    switch (op) {
      case 0:
        h.form(names);
        break;
      case 1:
        o.i("hasDuplicate", h.hasDuplicate(names));
        break;
      case 2: {
        HighsInt index = in.h();
        h.addName(index, in.s());
        break;
      }
      case 3: {
        HighsInt index = in.h();
        o.i("dup", h.addNameFindsDuplicate(index, in.s()));
        break;
      }
      case 4: {
        HighsInt index = in.h();
        std::string old_name = in.s();
        o.i("dup", h.updateFindsDuplicate(index, old_name, in.s()));
        break;
      }
      case 5:
        o.i("ok", h.ok(names));
        break;
      case 6:
        h.clear();
        break;
    }
    dump_hash(o, h);
  }
}

// A Hessian oracle over a dense matrix q (q[row * dim + col]); each call
// type can be made unsupported.
struct OracleQ {
  HighsInt dim = 0;
  std::vector<double> q;
  bool entry_ok = true, column_ok = true, product_ok = true;
};

HighsInt oracle_call(const HighsInt call_type, const HighsInt* x_num_entries,
                     const HighsInt* x_index, const double* x_value,
                     HighsInt* hx_num_entries, HighsInt* hx_index,
                     double* hx_value, void* data) {
  const OracleQ& oq = *static_cast<const OracleQ*>(data);
  const HighsInt d = oq.dim;
  if (call_type == kHessianOracleCallTypeEntry) {
    if (!oq.entry_ok) return 1;
    HighsInt col = x_index[0], row = hx_index[0];
    hx_value[0] = oq.q[row * d + col];
    return 0;
  }
  if (call_type == kHessianOracleCallTypeColumn) {
    if (!oq.column_ok) return 1;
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

void dump_hessian(Dump& o, const std::string& p, const HighsHessian& h) {
  o.str((p + "name_").c_str(), h.name_);
  o.i((p + "dim_").c_str(), h.dim_);
  o.i((p + "format_").c_str(), (long long)h.format_);
  o.vi((p + "start_").c_str(), h.start_);
  o.vi((p + "index_").c_str(), h.index_);
  o.vd((p + "value_").c_str(), h.value_);
  o.i((p + "oracle.dim_").c_str(), h.oracle_.dim_);
  o.d((p + "oracle.multiplier_").c_str(), h.oracle_.multiplier_);
  o.d((p + "oracle.shift_").c_str(), h.oracle_.shift_);
  o.i((p + "oracle.call_").c_str(), h.oracle_.call_ != nullptr);
}

void read_hessian(In& in, HighsHessian& h) {
  h.dim_ = in.h();
  h.format_ = HessianFormat(in.i());
  h.start_ = in.vi();
  h.index_ = in.vi();
  h.value_ = in.vd();
}

// 8: HighsHessian, HessianOracle and HighsHessianUtils.
void prog_hessian(In& in, Dump& o, HighsOptions& options) {
  HighsHessian h[2];
  OracleQ oq[2];
  HighsIndexCollection ic;
  const HighsLogOptions& lo = options.log_options;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    int64_t k = in.i();
    HighsHessian& a = h[k];
    switch (op) {
      case 0:
        read_hessian(in, a);
        break;
      case 1:
        a.exactResize();
        break;
      case 2:
        o.i("create", read_ic(in, ic));
        a.deleteCols(ic);
        break;
      case 3: {
        HighsInt scale = in.h();
        double small = in.d(), large = in.d();
        o.i("scaleOk", a.scaleOk(scale, small, large));
        break;
      }
      case 4:
        o.i("dim", a.dim());
        o.i("numNz", a.numNz());
        o.i("isOracle", a.isOracle());
        break;
      case 5:
        a.print(in.s());
        break;
      case 6:
        o.i("eq", a == h[1 - k]);
        break;
      case 7: {
        std::vector<double> x = in.vd(), r = in.vd();
        a.product(x, r);
        o.vd("product", r);
        break;
      }
      case 8: {
        double alpha = in.d();
        std::vector<double> x = in.vd(), y = in.vd();
        a.alphaProductPlusY(alpha, x, y);
        o.vd("y", y);
        break;
      }
      case 9: {
        std::vector<double> x = in.vd();
        o.d("objectiveValue", a.objectiveValue(x));
        break;
      }
      case 10: {
        std::vector<double> x = in.vd();
        dcd(o, "objectiveCDoubleValue", a.objectiveCDoubleValue(x));
        break;
      }
      case 11:
        o.i("isDiagonal", a.isDiagonal());
        break;
      case 12: {
        HighsInt i = in.h();
        o.d("diagonal", a.diagonal(i));
        o.d("diag", a.diag(i));
        break;
      }
      case 13:
        h[1 - k] = a.toSquare();
        break;
      case 14:
        o.i("legal", a.legalDimensions(lo));
        break;
      case 15:
        o.i("status", int(a.trimDimensions(lo)));
        break;
      case 16: {
        options.small_matrix_value = in.d();
        options.large_matrix_value = in.d();
        int64_t n = in.i();
        std::vector<std::string> names;
        for (int64_t j = 0; j < n; j++) names.push_back(in.s());
        o.i("status", int(a.assess(options, n ? names.data() : nullptr)));
        break;
      }
      case 17:
        a.negate();
        break;
      case 18:
        completeHessianDiagonal(options, a);
        break;
      case 19:
        o.i("ok", okHessianDiagonal(options, a, ObjSense(in.i())));
        break;
      case 20:
        o.i("status", int(extractTriangularHessian(options, a)));
        break;
      case 21: {
        std::vector<HighsInt> start = in.vi(), index = in.vi();
        std::vector<double> value = in.vd();
        triangularToSquareHessian(a, start, index, value);
        o.vi("start", start);
        o.vi("index", index);
        o.vd("value", value);
        break;
      }
      case 22:
        o.i("status", int(normaliseHessian(options, a)));
        break;
      case 23:
        completeHessian(in.h(), a);
        break;
      case 24: {
        HighsInt dim = in.h(), num_nz = in.h();
        reportHessian(lo, dim, num_nz, a.start_.data(), a.index_.data(),
                      a.value_.data());
        break;
      }
      case 25: {
        HighsUserScaleData data = HighsUserScaleData();
        data.user_objective_scale = in.h();
        data.user_bound_scale = in.h();
        data.infinite_cost = in.d();
        bool apply = in.i();
        userScaleHessian(a, data, apply);
        o.i("num_infinite_hessian_values", data.num_infinite_hessian_values);
        break;
      }
      case 26: {
        OracleQ& q = oq[k];
        q.dim = in.h();
        q.q = in.vd();
        q.entry_ok = in.i();
        q.column_ok = in.i();
        q.product_ok = in.i();
        a.oracle_.dim_ = q.dim;
        a.oracle_.multiplier_ = in.d();
        a.oracle_.shift_ = in.d();
        a.oracle_.call_ = oracle_call;
        a.oracle_.data_ = &q;
        break;
      }
      case 27:
        a.formFromOracle();
        break;
      case 28:
        o.i("status", int(a.checkOracle(lo, in.i())));
        break;
      case 29: {
        HighsInt i = in.h(), j = in.h();
        o.d("entry", a.oracle_.entry(i, j));
        o.d("odiag", a.oracle_.diagonal(i));
        o.i("hasProductCall", a.oracle_.hasProductCall());
        break;
      }
      case 30: {
        HighsInt col = in.h();
        bool scattered = in.i();
        HighsInt d = a.oracle_.dim_;
        HighsInt n = -1;
        std::vector<HighsInt> index(d + 1, -4);
        std::vector<double> value(d + 1, 0.0);
        if (scattered)
          a.oracle_.getScatteredColumn(col, n, index.data(), value.data());
        else
          a.oracle_.getPackedColumn(col, n, index.data(), value.data());
        o.i("n", n);
        o.vi("index", index);
        o.vd("value", value);
        break;
      }
      case 31: {
        std::vector<double> x = in.vd();
        std::vector<HighsInt> index = in.vi();
        std::vector<double> y(a.oracle_.dim_, 0.0);
        if (in.i())
          a.oracle_.product(HighsInt(index.size()), index.data(), x.data(),
                            y.data());
        else
          a.oracle_.product(x.data(), y.data());
        o.vd("y", y);
        break;
      }
      case 32:
        a.clear();
        break;
    }
    dump_hessian(o, "h0.", h[0]);
    dump_hessian(o, "h1.", h[1]);
  }
}


// The info and run-data record tables, one record per line: type, name,
// description (with \\, \t and \n escaped), advanced, default (an integer
// or the 16 hex digits of a double), byte offset of the value.
std::string esc5(const std::string& t) {
  std::string r;
  for (char c : t) {
    if (c == '\\') r += "\\\\";
    else if (c == '\t') r += "\\t";
    else if (c == '\n') r += "\\n";
    else r += c;
  }
  return r;
}

template <class Info, class R64, class RI, class RD>
std::string dump_records(const Info& info, const std::vector<typename std::remove_reference<decltype(*info.records[0])>::type*>& records) {
  std::string s;
  const char* base = reinterpret_cast<const char*>(&info);
  for (auto* r : records) {
    s += std::to_string(int(r->type)) + "\t" + r->name + "\t" + esc5(r->description) + "\t" +
         std::to_string(int(r->advanced)) + "\t";
    const char* v;
    if (int(r->type) == -1) {
      R64* x = static_cast<R64*>(r);
      s += std::to_string((long long)x->default_value);
      v = reinterpret_cast<const char*>(x->value);
    } else if (int(r->type) == 1) {
      RI* x = static_cast<RI*>(r);
      s += std::to_string((long long)x->default_value);
      v = reinterpret_cast<const char*>(x->value);
    } else {
      RD* x = static_cast<RD*>(r);
      uint64_t bits;
      memcpy(&bits, &x->default_value, 8);
      char buf[24];
      snprintf(buf, sizeof buf, "%016llx", (unsigned long long)bits);
      s += buf;
      v = reinterpret_cast<const char*>(x->value);
    }
    s += "\t" + std::to_string((long long)(v - base)) + "\n";
  }
  return s;
}


// 10: HighsInfo, HighsRunData and HighsInfoDebug.
template <class Info, class R64, class RI, class RD>
void dump_info(Dump& o, const char* p, const Info& info) {
  std::string q(p);
  o.i((q + "valid").c_str(), info.valid);
  for (auto* r : info.records) {
    std::string k = q + r->name;
    if (int(r->type) == -1)
      o.i(k.c_str(), (long long)*static_cast<R64*>(r)->value);
    else if (int(r->type) == 1)
      o.i(k.c_str(), (long long)*static_cast<RI*>(r)->value);
    else
      o.d(k.c_str(), *static_cast<RD*>(r)->value);
  }
}

template <class Info, class R64, class RI, class RD>
void set_record(In& in, Info& info) {
  int64_t index = in.i();
  auto* r = info.records[index];
  if (int(r->type) == -1)
    *static_cast<R64*>(r)->value = in.i();
  else if (int(r->type) == 1)
    *static_cast<RI*>(r)->value = HighsInt(in.i());
  else
    *static_cast<RD*>(r)->value = in.d();
}

template <class F>
std::string to_memstream(F f) {
  char* buf = nullptr;
  size_t size = 0;
  FILE* mem = open_memstream(&buf, &size);
  f(mem);
  fclose(mem);
  std::string out(buf, size);
  free(buf);
  return out;
}

void prog_info(In& in, Dump& o, HighsOptions& options) {
  HighsInfo info[2];
  HighsRunData rd[2];
  // HighsRunDataStruct::valid has no initialiser (H31).
  rd[0].valid = false;
  rd[1].valid = false;
  const HighsLogOptions& lo = options.log_options;
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    int64_t k = in.i();
    HighsInfo& a = info[k];
    HighsRunData& b = rd[k];
    switch (op) {
      case 0:
        set_record<HighsInfo, InfoRecordInt64, InfoRecordInt, InfoRecordDouble>(in, a);
        break;
      case 1:
        a.valid = in.i();
        break;
      case 2:
        a.invalidate();
        break;
      case 3:
        a.invalidateKkt();
        break;
      case 4:
        a.invalidatePrimalKkt();
        break;
      case 5:
        a.invalidateDualKkt();
        break;
      case 6:
        o.i("equal", a.equal(info[1 - k]));
        break;
      case 7: {
        HighsInt index = -9;
        o.i("status", int(getInfoIndex(lo, in.s(), a.records, index)));
        o.i("index", index);
        break;
      }
      case 8:
        o.i("status", int(checkInfo(lo, a.records)));
        break;
      case 9: {
        int64_t kind = in.i();
        std::string name = in.s();
        bool valid = in.i();
        InfoStatus st;
        if (kind == 0) {
#ifndef HIGHSINT64
          int64_t v = -7;
          st = getLocalInfoValue(lo, name, valid, a.records, v);
          o.i("value", (long long)v);
#else
          st = InfoStatus::kOk;
#endif
        } else if (kind == 1) {
          HighsInt v = -7;
          st = getLocalInfoValue(lo, name, valid, a.records, v);
          o.i("value", v);
        } else {
          double v = -7;
          st = getLocalInfoValue(lo, name, valid, a.records, v);
          o.d("value", v);
        }
        o.i("status", int(st));
        break;
      }
      case 10: {
        HighsInfoType t = HighsInfoType::kInt;
        o.i("status", int(getLocalInfoType(lo, in.s(), a.records, t)));
        o.i("type", int(t));
        break;
      }
      case 11: {
        bool valid = in.i();
        HighsFileType ft = HighsFileType(in.i());
        HighsStatus st = HighsStatus::kOk;
        std::string text = to_memstream([&](FILE* f) { st = writeInfoToFile(f, valid, a, ft); });
        o.i("status", int(st));
        o.str("file", text);
        break;
      }
      case 12:
        set_record<HighsRunData, RunDataRecordInt64, RunDataRecordInt, RunDataRecordDouble>(in, b);
        break;
      case 13:
        b.valid = in.i();
        break;
      case 14:
        b.invalidate();
        break;
      case 15:
        o.i("equal", b.equal(rd[1 - k]));
        break;
      case 16: {
        HighsInt index = -9;
        o.i("status", int(getRunDataIndex(lo, in.s(), b.records, index)));
        o.i("index", index);
        break;
      }
      case 17: {
        int64_t kind = in.i();
        std::string name = in.s();
        bool valid = in.i();
        RunDataStatus st;
        if (kind == 0) {
#ifndef HIGHSINT64
          int64_t v = -7;
          st = getLocalRunDataValue(lo, name, valid, b.records, v);
          o.i("value", (long long)v);
#else
          st = RunDataStatus::kOk;
#endif
        } else if (kind == 1) {
          HighsInt v = -7;
          st = getLocalRunDataValue(lo, name, valid, b.records, v);
          o.i("value", v);
        } else {
          double v = -7;
          st = getLocalRunDataValue(lo, name, valid, b.records, v);
          o.d("value", v);
        }
        o.i("status", int(st));
        break;
      }
      case 18: {
        HighsRunDataType t = HighsRunDataType::kInt;
        o.i("status", int(getLocalRunDataType(lo, in.s(), b.records, t)));
        o.i("type", int(t));
        break;
      }
      case 19: {
        bool valid = in.i();
        HighsFileType ft = HighsFileType(in.i());
        HighsStatus st = HighsStatus::kOk;
        std::string text = to_memstream([&](FILE* f) { st = writeRunDataToFile(f, valid, b, ft); });
        o.i("status", int(st));
        o.str("file", text);
        break;
      }
      case 20: {
        options.highs_debug_level = in.h();
        HighsModelStatus ms = HighsModelStatus(in.i());
        HighsSolution solution;
        solution.value_valid = in.i();
        solution.dual_valid = in.i();
        HighsBasis basis;
        basis.valid = in.i();
        HighsLp lp;
        o.i("debug", int(debugInfo(options, lp, basis, solution, a, ms)));
        break;
      }
      case 21:
        o.i("debugNoInfo", int(debugNoInfo(a)));
        break;
      case 22:
        info[1 - k] = a;
        rd[1 - k] = b;
        break;
    }
    dump_info<HighsInfo, InfoRecordInt64, InfoRecordInt, InfoRecordDouble>(o, "i0.", info[0]);
    dump_info<HighsInfo, InfoRecordInt64, InfoRecordInt, InfoRecordDouble>(o, "i1.", info[1]);
    dump_info<HighsRunData, RunDataRecordInt64, RunDataRecordInt, RunDataRecordDouble>(o, "r0.", rd[0]);
    dump_info<HighsRunData, RunDataRecordInt64, RunDataRecordInt, RunDataRecordDouble>(o, "r1.", rd[1]);
  }
}

}  // namespace

extern "C" {

// Runs program `prog` on the streams. Output on at `log_dev_level` (the log
// is captured by the callback); `printf` output is captured too. The dump,
// log and output are malloc'd.
// 11: std::istream extraction (libstdc++, "C" locale) and std::stoi.
void prog_stream(In& in, Dump& o) {
  std::string content = in.s();
  std::stringstream ss(content);
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    switch (op) {
      case 0: {
        std::string v = "keep";
        ss >> v;
        o.str("s", v);
        break;
      }
      case 1: {
        double v = -7.25;
        ss >> v;
        o.d("v", v);
        break;
      }
      case 2: {
        HighsInt v = -77;
        ss >> v;
        o.i("h", v);
        break;
      }
      case 3: {
        int v = -78;
        ss >> v;
        o.i("int", v);
        break;
      }
      case 4: {
        long v = -79;
        ss >> v;
        o.i("long", v);
        break;
      }
      case 5:
        ss.ignore(in.i(), '\n');
        break;
      case 6: {
        std::string v = "keep";
        std::getline(ss, v);
        o.str("s", v);
        break;
      }
      case 7: {
        std::string v = in.s();
        try {
          o.i("stoi", std::stoi(v));
        } catch (std::invalid_argument&) {
          o.i("throw", 1);
        } catch (std::out_of_range&) {
          o.i("throw", 2);
        }
        o.i("strspn", int64_t(std::strspn(v.c_str(), kLegalIntegerCharacters)));
        break;
      }
    }
    o.i("good", ss.good());
    o.i("eof", ss.eof());
    o.i("fail", ss.fail());
    o.i("bad", ss.bad());
    o.i("avail", int64_t(ss.rdbuf()->in_avail()));
  }
}

// 12: HighsSolution, HighsSolutionDebug, HighsDebug, HighsModelUtils.
void dump_errors(Dump& o, const HighsPrimalDualErrors& e) {
  o.i("e.num_nonzero_basic_duals", e.num_nonzero_basic_duals);
  o.d("e.max_nonzero_basic_dual", e.max_nonzero_basic_dual);
  o.d("e.sum_nonzero_basic_duals", e.sum_nonzero_basic_duals);
  o.i("e.num_off_bound_nonbasic", e.num_off_bound_nonbasic);
  o.d("e.max_off_bound_nonbasic", e.max_off_bound_nonbasic);
  o.d("e.sum_off_bound_nonbasic", e.sum_off_bound_nonbasic);
  o.i("e.glpsol_num_primal_residual_errors", e.glpsol_num_primal_residual_errors);
  o.i("e.glpsol_num_dual_residual_errors", e.glpsol_num_dual_residual_errors);
  const HighsError* es[4] = {&e.glpsol_max_primal_residual, &e.glpsol_max_primal_infeasibility,
                             &e.glpsol_max_dual_residual, &e.glpsol_max_dual_infeasibility};
  for (const HighsError* x : es) {
    o.d("e.abs", x->absolute_value);
    o.i("e.abs_ix", x->absolute_index);
    o.d("e.rel", x->relative_value);
    o.i("e.rel_ix", x->relative_index);
  }
}

void prog_solution(In& in, Dump& o, HighsOptions& options, bool dump_every) {
  HighsModel model;
  HighsSolution sol;
  HighsBasis basis;
  HighsInfo info;
  HighsPrimalDualErrors errors{};
  HighsModelStatus ms = HighsModelStatus::kNotset;
  const HighsLogOptions& lo = options.log_options;
  auto dump_state = [&]() {
    o.i("ms", int(ms));
    dump_info<HighsInfo, InfoRecordInt64, InfoRecordInt, InfoRecordDouble>(o, "info.", info);
    dump_errors(o, errors);
    dump_solution(o, sol);
    dump_basis(o, basis);
  };
  while (in.more()) {
    int64_t op = in.i();
    o.i("op", op);
    bool model_changed = false;
    switch (op) {
      case 0:
        read_lp(in, model.lp_);
        model.hessian_.clear();
        model_changed = true;
        break;
      case 1: {
        std::string path = in.s();
        HighsOptions quiet;
        quiet.output_flag = false;
        Filereader* reader = Filereader::getFilereader(quiet.log_options, path);
        model.clear();
        if (reader) {
          o.i("read", int(reader->readModelFromFile(quiet, path, model)));
          delete reader;
        }
        model.lp_.setMatrixDimensions();
        model_changed = true;
        break;
      }
      case 2:
        sol.value_valid = in.i();
        sol.dual_valid = in.i();
        sol.col_value = in.vd();
        sol.row_value = in.vd();
        sol.col_dual = in.vd();
        sol.row_dual = in.vd();
        break;
      case 3:
        basis.valid = in.i();
        basis.useful = in.i();
        read_basis_statuses(in, basis.col_status);
        read_basis_statuses(in, basis.row_status);
        break;
      case 4:
        options.primal_feasibility_tolerance = in.d();
        options.dual_feasibility_tolerance = in.d();
        options.mip_feasibility_tolerance = in.d();
        options.primal_residual_tolerance = in.d();
        options.dual_residual_tolerance = in.d();
        options.optimality_tolerance = in.d();
        options.kkt_tolerance = in.d();
        options.solve_relaxation = in.i();
        options.highs_debug_level = in.h();
        options.glpsol_cost_row_location = in.h();
        break;
      case 5:
        info.objective_function_value = in.d();
        info.primal_solution_status = in.h();
        info.dual_solution_status = in.h();
        info.mip_gap = in.d();
        info.mip_dual_bound = in.d();
        info.valid = in.i();
        info.max_integrality_violation = in.d();
        break;
      case 6:
      case 7: {
        bool with_errors = in.i();
        bool get_residuals = in.i();
        if (op == 6)
          getKktFailures(options, model, sol, basis, info, with_errors ? &errors : nullptr, get_residuals);
        else
          getLpKktFailures(options, model.lp_, sol, basis, info, with_errors ? &errors : nullptr, get_residuals);
        break;
      }
      case 8:
        o.vd("effective_costs", getEffectiveCosts(model.lp_, options));
        break;
      case 9: {
        HighsInt num = -3;
        double mx = -3;
        o.i("ok", getComplementarityViolations(model.lp_, sol, in.d(), num, mx));
        o.i("num", num);
        o.d("max", mx);
        break;
      }
      case 10: {
        double v = -3;
        o.i("ok", computeDualObjectiveValue(model, sol, v));
        o.d("dual_objective", v);
        v = -3;
        o.i("ok", computeDualObjectiveValue(nullptr, model.lp_, sol, v));
        o.d("dual_objective", v);
        break;
      }
      case 11:
      case 12: {
        ms = HighsModelStatus(in.i());
        std::string message = in.s();
        if (op == 11)
          lpKktCheck(ms, info, model.lp_, sol, basis, options, message);
        else
          lpNoBasisKktCheck(ms, info, model.lp_, sol, options, message);
        break;
      }
      case 13:
        refineBasis(model.lp_, sol, basis);
        break;
      case 14: {
        const HighsLp& lp = model.lp_;
        o.i("consistent", isBasisConsistent(lp, basis));
        o.i("basis_size", isBasisRightSize(lp, basis));
        o.i("col_primal", isColPrimalSolutionRightSize(lp, sol));
        o.i("row_primal", isRowPrimalSolutionRightSize(lp, sol));
        o.i("primal", isPrimalSolutionRightSize(lp, sol));
        o.i("col_dual", isColDualSolutionRightSize(lp, sol));
        o.i("row_dual", isRowDualSolutionRightSize(lp, sol));
        o.i("dual", isDualSolutionRightSize(lp, sol));
        o.i("solution", isSolutionRightSize(lp, sol));
        break;
      }
      case 15:
        o.i("failures", reportKktFailures(model.lp_, options, info, in.s()));
        break;
      case 16:
      case 17: {
        HighsInt num_entries = in.h();
        bool packed = in.i();
        std::vector<HighsInt> index = in.vi();
        std::vector<double> value = in.vd();
        if (op == 16) {
          bool check = in.i();
          o.i("status", int(assessUserColValues(model.lp_, options, num_entries, packed ? index.data() : nullptr,
                                                value.data(), check)));
        } else {
          std::vector<double> col_value = in.vd();
          assignUserColValues(model.lp_.num_col_, col_value, num_entries, packed ? index.data() : nullptr,
                              value.data());
          o.vd("col_value", col_value);
        }
        break;
      }
      case 18:
        o.d("objective", computeObjectiveValue(model.lp_, sol));
        break;
      case 19: {
        std::string prefix = in.s(), message = in.s();
        sol.print(prefix, message);
        basis.print(prefix, message);
        break;
      }
      case 20: {
        int64_t where = in.i();
        std::string path = in.s();
        HighsModelStatus status = HighsModelStatus(in.i());
        HighsInt style = in.h();
        FILE* file = where == 0 ? fopen(path.c_str(), "w") : where == 1 ? stdout : nullptr;
        writeSolutionFile(file, options, model, basis, sol, info, status, style);
        if (where == 0) {
          fclose(file);
          std::ifstream f(path, std::ios::binary);
          std::stringstream b;
          b << f.rdbuf();
          o.str("file", b.str());
          std::remove(path.c_str());
        }
        break;
      }
      case 21: {
        HighsFileType type = HighsFileType(in.i());
        if (model.lp_.col_names_.empty()) std::vector<std::string>().swap(model.lp_.col_names_);
        if (model.lp_.row_names_.empty()) std::vector<std::string>().swap(model.lp_.row_names_);
        o.i("status", int(normaliseNames(lo, model.lp_, type)));
        o.str("col_prefix", model.lp_.col_name_prefix_);
        o.i("col_suffix", model.lp_.col_name_suffix_);
        o.str("row_prefix", model.lp_.row_name_prefix_);
        o.i("row_suffix", model.lp_.row_name_suffix_);
        model_changed = true;
        break;
      }
      case 22: {
        int64_t kind = in.i();
        switch (kind) {
          case 0: {
            HighsBasisStatus st = HighsBasisStatus(in.i());
            double l = in.d(), u = in.d();
            o.str("s", statusToString(st, l, u));
            o.i("checked", int(checkedVarHighsNonbasicStatus(st, l, u)));
            break;
          }
          case 1:
            o.str("s", typeToString(HighsVarType(in.i())));
            break;
          case 2:
            o.str("s", utilSolutionStatusToString(in.h()));
            break;
          case 3: {
            StatusString t = utilBasisStatusToString(HighsBasisStatus(in.i()));
            o.str("full", t.full_);
            o.str("s2", t.s2_);
            break;
          }
          case 4:
            o.str("s", utilBasisValidityToString(in.h()));
            break;
          case 5: {
            HighsModelStatus m = HighsModelStatus(in.i());
            o.str("s", utilModelStatusToString(m));
            o.i("status", int(highsStatusFromHighsModelStatus(m)));
            break;
          }
          case 6:
            o.str("s", utilPresolveRuleTypeToString(in.h()));
            break;
          case 7:
            o.str("s", utilPostsolveStatusToString(HighsPostsolveStatus(in.i())));
            break;
          case 8:
            o.i("type", int(getFileType(in.s())));
            break;
          case 9: {
            std::vector<std::string> names;
            int64_t n = in.i();
            for (int64_t k = 0; k < n; k++) names.push_back(in.s());
            o.i("illegal", hasIllegalNameForLpFile(names));
            std::string x = n ? names[0] : "";
            o.i("spaces", replaceSpacesByUnderscores(x));
            o.str("replaced", x);
            break;
          }
          case 10: {
            HighsDebugStatus a = HighsDebugStatus(in.i()), b = HighsDebugStatus(in.i());
            o.i("to_status", int(debugDebugToHighsStatus(a)));
            o.i("worse", int(debugWorseStatus(a, b)));
            break;
          }
        }
        break;
      }
      case 23: {
        std::string message = in.s();
        if (in.i())
          o.i("debug", int(debugHighsSolution(message, options, model, sol, basis, HighsModelStatus(in.i()), info)));
        else
          o.i("debug", int(debugHighsSolution(message, options, model, sol, basis)));
        break;
      }
      case 24:
        o.i("consistent", int(debugHighsBasisConsistent(options, model.lp_, basis)));
        o.i("basis_size", int(debugBasisRightSize(options, model.lp_, basis)));
        o.i("primal_size", int(debugPrimalSolutionRightSize(options, model.lp_, sol)));
        o.i("dual_size", int(debugDualSolutionRightSize(options, model.lp_, sol)));
        o.i("analyse", int(debugAnalysePrimalDualErrors(options, errors)));
        break;
      case 25: {
        HighsInfo other = info;
        other.objective_function_value = in.d();
        other.primal_solution_status = in.h();
        other.dual_solution_status = in.h();
        other.num_primal_infeasibilities = in.h();
        other.sum_primal_infeasibilities = in.d();
        other.max_primal_infeasibility = in.d();
        other.num_dual_infeasibilities = in.h();
        other.sum_dual_infeasibilities = in.d();
        other.max_dual_infeasibility = in.d();
        o.i("compare", int(debugCompareHighsInfo(options, info, other)));
        break;
      }
      case 26:
        resetModelStatusAndHighsInfo(ms, info);
        break;
      case 27: {
        o.d("objective", model.objectiveValue(sol.col_value));
        std::vector<double> g;
        model.objectiveGradient(sol.col_value, g);
        o.vd("gradient", g);
        HighsModel copy = model;
        o.i("equal", copy == model);
        copy.flipObjectiveAndSense();
        o.i("equal_flipped", copy == model);
        o.i("equal_but_for_names", copy.equalButForNames(model));
        o.i("compatible", int(model.lpHessianDimensionsCompatible(lo)));
        HighsModel copy2 = model;
        copy2.hessian_.negate();
        o.i("equal_negated_hessian", copy2 == model);
        break;
      }
      case 29: {
        int64_t where = in.i();
        std::string path = in.s();
        double objective = in.d();
        HighsInt style = in.h();
        HighsRanging ranging;
        ranging.valid = in.i();
        HighsRangingRecord* rs[6] = {&ranging.col_cost_up, &ranging.col_cost_dn, &ranging.col_bound_up,
                                     &ranging.col_bound_dn, &ranging.row_bound_up, &ranging.row_bound_dn};
        for (HighsRangingRecord* r : rs) {
          r->value_ = in.vd();
          r->objective_ = in.vd();
          r->in_var_ = in.vi();
          r->ou_var_ = in.vi();
        }
        if (in.i()) ranging.clear();
        o.i("ranging.valid", ranging.valid);
        o.i("ranging.size", ranging.col_cost_up.value_.size() + ranging.row_bound_dn.ou_var_.size());
        FILE* file = where == 0 ? fopen(path.c_str(), "w") : stdout;
        writeRangingFile(file, model.lp_, objective, basis, sol, ranging, style);
        if (where == 0) {
          fclose(file);
          std::ifstream f(path, std::ios::binary);
          std::stringstream b;
          b << f.rdbuf();
          o.str("file", b.str());
          std::remove(path.c_str());
        } else {
          fflush(stdout);
        }
        break;
      }
      case 28:
        options.infinite_cost = in.d();
        options.infinite_bound = in.d();
        if (model.lp_.col_names_.empty()) std::vector<std::string>().swap(model.lp_.col_names_);
        if (model.lp_.row_names_.empty()) std::vector<std::string>().swap(model.lp_.row_names_);
        o.i("status", int(model.assess(options)));
        model_changed = true;
        break;
    }
    if (dump_every || !in.more()) {
      dump_state();
      if (model_changed || !in.more()) dump_model(o, model);
    }
  }
}

void oracle5_run(int32_t prog, const int64_t* ia, int64_t ni, const double* da,
                 int64_t nd, const char* sa, int64_t ns, int32_t log_dev_level,
                 char** dump, size_t* dump_len, char** log, size_t* log_len,
                 char** out, size_t* out_len) {
  HighsOptions options;
  options.output_flag = true;
  options.log_to_console = false;
  options.log_dev_level = log_dev_level;
  options.log_options.user_log_callback = log_cb5;
  g_log5.clear();
  In in;
  in.ia = ia;
  in.ni = ni;
  in.da = da;
  in.nd = nd;
  in.sa = sa;
  in.ns = ns;
  Dump o;
  std::string stdout_text = capture_stdout5([&]() {
    switch (prog) {
      case 1:
        prog_index(in, o);
        break;
      case 2:
        prog_analysis(in, o, options);
        break;
      case 3:
        prog_hvector(in, o);
        break;
      case 4:
        prog_matrix(in, o, options);
        break;
      case 5:
        prog_matrix_utils(in, o, options);
        break;
      case 6:
        prog_lp(in, o, options, true);
        break;
      case 9:
        prog_lp(in, o, options, false);
        break;
      case 10:
        prog_info(in, o, options);
        break;
      case 7:
        prog_name_hash(in, o);
        break;
      case 8:
        prog_hessian(in, o, options);
        break;
      case 11:
        prog_stream(in, o);
        break;
      case 12:
        prog_solution(in, o, options, true);
        break;
      case 13:
        prog_solution(in, o, options, false);
        break;
    }
  });
  *dump = to_malloc5(o.s, dump_len);
  *log = to_malloc5(g_log5, log_len);
  *out = to_malloc5(stdout_text, out_len);
}

}  // extern "C"

extern "C" {
// kind 0: HighsInfo records; 1: HighsRunData records; 2: the layout of the
// callback structs (size and field offsets).
void oracle5_records(int32_t kind, char** out, size_t* out_len) {
  std::string s;
  if (kind == 0) {
    HighsInfo info;
    s = dump_records<HighsInfo, InfoRecordInt64, InfoRecordInt, InfoRecordDouble>(info, info.records);
  } else if (kind == 1) {
    HighsRunData rd;
    s = dump_records<HighsRunData, RunDataRecordInt64, RunDataRecordInt, RunDataRecordDouble>(rd, rd.records);
  } else {
#define OFF(T, F) s += #T "." #F "=" + std::to_string(offsetof(T, F)) + "\n";
    s += "HighsCallbackDataOut.size=" + std::to_string(sizeof(HighsCallbackDataOut)) + "\n";
    OFF(HighsCallbackDataOut, cbdata)
    OFF(HighsCallbackDataOut, log_type)
    OFF(HighsCallbackDataOut, running_time)
    OFF(HighsCallbackDataOut, simplex_iteration_count)
    OFF(HighsCallbackDataOut, ipm_iteration_count)
    OFF(HighsCallbackDataOut, pdlp_iteration_count)
    OFF(HighsCallbackDataOut, qpasm_iteration_count)
    OFF(HighsCallbackDataOut, objective_function_value)
    OFF(HighsCallbackDataOut, mip_node_count)
    OFF(HighsCallbackDataOut, mip_total_lp_iterations)
    OFF(HighsCallbackDataOut, mip_primal_bound)
    OFF(HighsCallbackDataOut, mip_dual_bound)
    OFF(HighsCallbackDataOut, mip_gap)
    OFF(HighsCallbackDataOut, mip_solution)
    OFF(HighsCallbackDataOut, mip_solution_size)
    OFF(HighsCallbackDataOut, cutpool_num_col)
    OFF(HighsCallbackDataOut, cutpool_num_cut)
    OFF(HighsCallbackDataOut, cutpool_num_nz)
    OFF(HighsCallbackDataOut, cutpool_start)
    OFF(HighsCallbackDataOut, cutpool_index)
    OFF(HighsCallbackDataOut, cutpool_value)
    OFF(HighsCallbackDataOut, cutpool_lower)
    OFF(HighsCallbackDataOut, cutpool_upper)
    OFF(HighsCallbackDataOut, qp_solution)
    OFF(HighsCallbackDataOut, qp_solution_size)
    OFF(HighsCallbackDataOut, external_solution_query_origin)
    s += "HighsCallbackDataIn.size=" + std::to_string(sizeof(HighsCallbackDataIn)) + "\n";
    OFF(HighsCallbackDataIn, user_interrupt)
    OFF(HighsCallbackDataIn, user_solution)
    OFF(HighsCallbackDataIn, cbdata)
    OFF(HighsCallbackDataIn, user_has_solution)
    OFF(HighsCallbackDataIn, user_solution_size)
#undef OFF
  }
  *out = to_malloc5(s, out_len);
}
}  // extern "C"
