// Oracle shim for Phase 1: exposes the original HiGHS scalar kernels through
// extern "C" functions. It includes the pinned upstream headers unchanged and
// is compiled with the flags of the reference build (see build.rs), so every
// result here is what HiGHS itself computes.
//
// Only test plumbing lives here; no HiGHS logic is reimplemented.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include "util/HighsCDouble.h"
#include "util/HighsHash.h"
#include "util/HighsInt.h"
#include "util/HighsIntegers.h"
#include "util/HighsRandom.h"

static_assert(sizeof(HighsCDouble) == 2 * sizeof(double),
              "HighsCDouble must be two doubles");

namespace {

HighsCDouble cd_load(const double* p) {
  HighsCDouble x;
  std::memcpy(static_cast<void*>(&x), p, sizeof x);
  return x;
}

void cd_store(const HighsCDouble& x, double* p) {
  std::memcpy(p, static_cast<const void*>(&x), sizeof x);
}

// One HighsCDouble operation. The operands are copies; compound assignments
// act on a temporary initialised from `a`, so `b` never aliases the target
// except in the explicit self-aliasing operations 31..34.
HighsCDouble cd_apply(int op, HighsCDouble a, HighsCDouble b, double d, int e) {
  HighsCDouble r = a;
  switch (op) {
    case 0: return a + d;
    case 1: return a + b;
    case 2: return d + a;
    case 3: return a - d;
    case 4: return a - b;
    case 5: return d - a;
    case 6: return a * d;
    case 7: return a * b;
    case 8: return d * a;
    case 9: return a / d;
    case 10: return a / b;
    case 11: return d / a;
    case 12: return -a;
    case 13: r += d; return r;
    case 14: r += b; return r;
    case 15: r -= d; return r;
    case 16: r -= b; return r;
    case 17: r *= d; return r;
    case 18: r *= b; return r;
    case 19: r /= d; return r;
    case 20: r /= b; return r;
    case 21: r.renormalize(); return r;
    case 22: return abs(a);
    case 23: return sqrt(a);
    case 24: return floor(a);
    case 25: return ceil(a);
    case 26: return round(a);
    case 27: return ldexp(a, e);
    case 28: return min(a, b);
    case 29: return max(a, b);
    case 30: return HighsCDouble(d);
    case 31: r += r; return r;
    case 32: r -= r; return r;
    case 33: r *= r; return r;
    case 34: r /= r; return r;
    default: return HighsCDouble(std::nan(""));
  }
}

uint32_t cd_cmp(HighsCDouble a, HighsCDouble b, double d) {
  uint32_t m = 0;
  int i = 0;
  auto put = [&](bool v) { m |= uint32_t(v) << (i++); };
  put(a > b); put(a > d); put(d > a);
  put(a < b); put(a < d); put(d < a);
  put(a >= b); put(a >= d); put(d >= a);
  put(a <= b); put(a <= d); put(d <= a);
  put(a == b); put(a == d); put(d == a);
  put(a != b); put(a != d); put(d != a);
  return m;
}

// C++11 stand-in for std::index_sequence (the reference is built as C++11).
template <std::size_t... I>
struct Seq {};
template <std::size_t N, std::size_t... I>
struct MakeSeq : MakeSeq<N - 1, N - 1, I...> {};
template <std::size_t... I>
struct MakeSeq<0, I...> {
  typedef Seq<I...> type;
};

template <std::size_t N>
struct Bytes {
  uint8_t b[N];
};

template <std::size_t N>
uint64_t hash_n(const uint8_t* p) {
  Bytes<N> x;
  std::memcpy(&x, p, N);
  return HighsHashHelpers::hash(x);
}

template <std::size_t... I>
uint64_t hash_dispatch(std::size_t n, const uint8_t* p, Seq<I...>) {
  typedef uint64_t (*F)(const uint8_t*);
  static const F table[] = {&hash_n<I + 1>...};
  return table[n - 1](p);
}

template <std::size_t... K>
uint64_t pair_hash_dispatch(int k, uint32_t a, uint32_t b, Seq<K...>) {
  typedef uint64_t (*F)(uint32_t, uint32_t);
  static const F table[] = {&HighsHashHelpers::pair_hash<HighsInt(K)>...};
  return table[k](a, b);
}

}  // namespace

extern "C" {

// ---- configuration ----
int32_t oracle_highsint_bytes() { return int32_t(sizeof(HighsInt)); }

// ---- C/C++ runtime semantics ----
double oracle_frexp(double x, int32_t* e) {
  int ee = 12345;
  double m = std::frexp(x, &ee);
  *e = ee;
  return m;
}
double oracle_ldexp(double x, int32_t n) { return std::ldexp(x, n); }
int64_t oracle_cvt_i64(double x) { return (int64_t)x; }
int32_t oracle_cvt_i32(double x) { return (int32_t)x; }
int16_t oracle_cvt_i16(double x) { return (int16_t)x; }
uint64_t oracle_cvt_u64(double x) { return (uint64_t)x; }
double oracle_fmod(double a, double b) { return std::fmod(a, b); }
double oracle_std_min(double a, double b) { return std::min(a, b); }
double oracle_std_max(double a, double b) { return std::max(a, b); }

// ---- HighsCDouble ----
void oracle_cdouble_op(int32_t op, const double* a, const double* b, double d,
                       int32_t e, double* out) {
  cd_store(cd_apply(op, cd_load(a), cd_load(b), d, e), out);
}

uint32_t oracle_cdouble_cmp(const double* a, const double* b, double d) {
  return cd_cmp(cd_load(a), cd_load(b), d);
}

double oracle_cdouble_to_double(const double* a) { return double(cd_load(a)); }

// Runs a program of 4-int instructions (op, dst, src1, src2) on registers of
// HighsCDouble values. For ops that take a double, src2 indexes `consts`;
// for ldexp it is the exponent. Op 100 is a comparison of regs[src1] with
// regs[src2] and consts[src2 % nconst]; its mask is written to the trace
// instead of a register. After each instruction the destination register
// (two doubles) is appended to `trace`.
void oracle_cdouble_program(const int32_t* code, std::size_t ninstr,
                            const double* consts, std::size_t nconst,
                            double* regs, std::size_t nregs, double* trace) {
  std::vector<HighsCDouble> r(nregs);
  for (std::size_t i = 0; i < nregs; ++i) r[i] = cd_load(regs + 2 * i);
  for (std::size_t i = 0; i < ninstr; ++i) {
    const int32_t* ins = code + 4 * i;
    int op = ins[0];
    std::size_t dst = std::size_t(ins[1]) % nregs;
    std::size_t s1 = std::size_t(ins[2]) % nregs;
    int s2 = ins[3];
    double d = consts[std::size_t(s2 < 0 ? -s2 : s2) % nconst];
    if (op == 100) {
      uint32_t m = cd_cmp(r[s1], r[std::size_t(s2 < 0 ? -s2 : s2) % nregs], d);
      trace[2 * i] = double(m);
      trace[2 * i + 1] = 0.0;
      continue;
    }
    HighsCDouble b = r[std::size_t(s2 < 0 ? -s2 : s2) % nregs];
    r[dst] = cd_apply(op, r[s1], b, d, s2);
    cd_store(r[dst], trace + 2 * i);
  }
  for (std::size_t i = 0; i < nregs; ++i) cd_store(r[i], regs + 2 * i);
}

// ---- HighsHashHelpers ----
int32_t oracle_log2i_u64(uint64_t n) { return HighsHashHelpers::log2i(n); }
int32_t oracle_log2i_u32(uint32_t n) { return HighsHashHelpers::log2i(n); }
int32_t oracle_popcnt(uint64_t x) { return HighsHashHelpers::popcnt(x); }
uint64_t oracle_multiply_modM61(uint64_t a, uint64_t b) {
  return HighsHashHelpers::multiply_modM61(a, b);
}
uint64_t oracle_modexp_M61(uint64_t a, uint64_t e) {
  return HighsHashHelpers::modexp_M61(a, e);
}
uint32_t oracle_multiply_modM31(uint32_t a, uint32_t b) {
  return HighsHashHelpers::multiply_modM31(a, b);
}
uint32_t oracle_modexp_M31(uint32_t a, uint64_t e) {
  return HighsHashHelpers::modexp_M31(a, e);
}
uint64_t oracle_pair_hash(int32_t k, uint32_t a, uint32_t b) {
  return pair_hash_dispatch(k, a, b, MakeSeq<32>::type());
}
void oracle_sparse_combine(uint64_t* h, HighsInt i, uint64_t v) {
  HighsHashHelpers::sparse_combine(*h, i, v);
}
void oracle_sparse_inverse_combine(uint64_t* h, HighsInt i, uint64_t v) {
  HighsHashHelpers::sparse_inverse_combine(*h, i, v);
}
void oracle_sparse_combine_index(uint64_t* h, HighsInt i) {
  HighsHashHelpers::sparse_combine(*h, i);
}
void oracle_sparse_inverse_combine_index(uint64_t* h, HighsInt i) {
  HighsHashHelpers::sparse_inverse_combine(*h, i);
}
void oracle_sparse_combine32(uint32_t* h, HighsInt i, uint64_t v) {
  HighsHashHelpers::sparse_combine32(*h, i, v);
}
void oracle_sparse_inverse_combine32(uint32_t* h, HighsInt i, uint64_t v) {
  HighsHashHelpers::sparse_inverse_combine32(*h, i, v);
}
uint64_t oracle_vector_hash_u8(const uint8_t* p, std::size_t n) {
  return HighsHashHelpers::vector_hash(p, n);
}
uint64_t oracle_vector_hash_highsint(const HighsInt* p, std::size_t n) {
  return HighsHashHelpers::vector_hash(p, n);
}
uint64_t oracle_vector_hash_double(const double* p, std::size_t n) {
  return HighsHashHelpers::vector_hash(p, n);
}
uint64_t oracle_hash_vector_highsint(const HighsInt* p, std::size_t n) {
  std::vector<HighsInt> v(p, p + n);
  return HighsHashHelpers::hash(v);
}
int32_t oracle_equal_vector_double(const double* a, std::size_t na,
                                   const double* b, std::size_t nb) {
  std::vector<double> x(a, a + na), y(b, b + nb);
  return HighsHashHelpers::equal(x, y);
}
int32_t oracle_vector_equal_double(const double* a, std::size_t na,
                                   const double* b, std::size_t nb) {
  std::vector<double> x(a, a + na), y(b, b + nb);
  return HighsVectorEqual()(x, y);
}
// hash(const T&) for a trivially copyable object of n bytes (1 <= n <= 96)
uint64_t oracle_hash_bytes(const uint8_t* p, std::size_t n) {
  return hash_dispatch(n, p, MakeSeq<96>::type());
}
uint64_t oracle_hash_highsint(HighsInt x) { return HighsHashHelpers::hash(x); }
uint64_t oracle_hash_u32(uint32_t x) { return HighsHashHelpers::hash(x); }
uint64_t oracle_hash_u64(uint64_t x) { return HighsHashHelpers::hash(x); }
uint64_t oracle_hash_double(double x) { return HighsHashHelpers::hash(x); }
uint64_t oracle_hash_pair_highsint(HighsInt a, HighsInt b) {
  return HighsHashHelpers::hash(std::make_pair(a, b));
}
uint64_t oracle_hash_pair_u32(uint32_t a, uint32_t b) {
  return HighsHashHelpers::hash(std::make_pair(a, b));
}
uint64_t oracle_hash_tuple_iiu(HighsInt a, HighsInt b, HighsUInt c) {
  return HighsHashHelpers::hash(std::make_tuple(a, b, c));
}
uint64_t oracle_hash_tuple_iii(HighsInt a, HighsInt b, HighsInt c) {
  return HighsHashHelpers::hash(std::make_tuple(a, b, c));
}
// Byte image of std::tuple<HighsInt, HighsInt, HighsUInt> (layout check).
std::size_t oracle_tuple_iiu_bytes(HighsInt a, HighsInt b, HighsUInt c,
                                   uint8_t* out) {
  auto t = std::make_tuple(a, b, c);
  std::memcpy(out, &t, sizeof t);
  return sizeof t;
}
uint32_t oracle_double_hash_code(double x) {
  return HighsHashHelpers::double_hash_code(x);
}

// ---- HighsRandom ----
// Runs `n` calls on one generator. ops: 0 integer(), 1 integer(sup),
// 2 integer(min, sup), 3 fraction(), 4 closedFraction(), 5 real(a, b),
// 6 bit(), 7 initialise(seed). Arguments come in pairs (a0, a1); doubles are
// passed as bit patterns. Each call writes one u64 to `out` (doubles as bits;
// initialise writes 0).
void oracle_random_run(uint64_t seed, const int32_t* ops, const int64_t* args,
                       std::size_t n, uint64_t* out) {
  HighsRandom r(static_cast<HighsUInt>(seed));
  for (std::size_t i = 0; i < n; ++i) {
    int64_t a0 = args[2 * i], a1 = args[2 * i + 1];
    uint64_t res = 0;
    switch (ops[i]) {
      case 0: res = uint64_t(int64_t(r.integer())); break;
      case 1: res = uint64_t(int64_t(r.integer(HighsInt(a0)))); break;
      case 2: res = uint64_t(int64_t(r.integer(HighsInt(a0), HighsInt(a1)))); break;
      case 3: { double v = r.fraction(); std::memcpy(&res, &v, 8); break; }
      case 4: { double v = r.closedFraction(); std::memcpy(&res, &v, 8); break; }
      case 5: {
        double a, b;
        std::memcpy(&a, &a0, 8);
        std::memcpy(&b, &a1, 8);
        double v = r.real(a, b);
        std::memcpy(&res, &v, 8);
        break;
      }
      case 6: res = r.bit() ? 1 : 0; break;
      case 7: r.initialise(static_cast<HighsUInt>(uint64_t(a0))); break;
    }
    out[i] = res;
  }
}

void oracle_random_shuffle(uint64_t seed, HighsInt* data, HighsInt n) {
  HighsRandom r(static_cast<HighsUInt>(seed));
  r.shuffle(data, n);
}

// ---- HighsIntegers ----
int64_t oracle_int_mod_i64(int64_t a, int64_t m) { return HighsIntegers::mod(a, m); }
double oracle_int_mod_f64(double a, double m) { return HighsIntegers::mod(a, m); }
int64_t oracle_nearest_integer(double x) { return HighsIntegers::nearestInteger(x); }
int32_t oracle_is_integral(double x, double eps) { return HighsIntegers::isIntegral(x, eps); }
int64_t oracle_modular_inverse(int64_t a, int64_t m) { return HighsIntegers::modularInverse(a, m); }
int64_t oracle_gcd(int64_t a, int64_t b) { return HighsIntegers::gcd(a, b); }
int64_t oracle_denominator(double x, double eps, int64_t maxdenom) {
  return HighsIntegers::denominator(x, eps, maxdenom);
}
double oracle_integral_scale(const double* vals, HighsInt n, double deltadown,
                             double deltaup) {
  return HighsIntegers::integralScale(vals, n, deltadown, deltaup);
}

}  // extern "C"
