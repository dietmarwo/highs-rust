// Oracle shim for Phase 2: containers, sorting and utilities of highs/util
// and extern/pdqsort. Only test plumbing; every container operation is the
// original code. Operation programs record a digest of the full observable
// state after every step (FNV-1a over a defined byte stream, mirrored in
// Rust by crates/highs-oracle/src/digest.rs).

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "pdqsort/pdqsort.h"
#include "util/HSet.h"
#include "util/HighsDataStack.h"
#include "util/HighsHash.h"
#include "util/HighsMatrixSlice.h"
#include "util/HighsRbTree.h"
#include "util/HighsSort.h"
#include "util/HighsSparseVectorSum.h"
#include "util/HighsSplay.h"
#include "util/HighsTimer.h"
#include "util/stringutil.h"

namespace {

struct Fnv {
  uint64_t h = 1469598103934665603ull;
  void bytes(const void* p, size_t n) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= c[i];
      h *= 1099511628211ull;
    }
  }
  void u64(uint64_t v) { bytes(&v, 8); }
  void i64(int64_t v) { bytes(&v, 8); }
  void f64(double v) { bytes(&v, 8); }
};

void dig(Fnv& f, HighsInt k) { f.i64(int64_t(k)); }
void dig(Fnv& f, const std::pair<HighsInt, HighsInt>& k) {
  f.i64(k.first);
  f.i64(k.second);
}
void dig(Fnv& f, const std::vector<HighsInt>& k) {
  f.u64(k.size());
  for (HighsInt x : k) f.i64(x);
}
void dig(Fnv& f, double v) { f.f64(v); }

template <typename K, typename V>
uint64_t ht_digest(const HighsHashTable<K, V>& t) {
  Fnv f;
  uint64_t cap = t.tableSizeMask + 1;
  f.u64(cap);
  f.u64(uint64_t(t.size()));
  for (uint64_t i = 0; i < cap; ++i) {
    uint8_t m = t.metadata[i];
    f.bytes(&m, 1);
    if (m & 0x80) {
      dig(f, t.entries.get()[i].key());
      dig(f, t.entries.get()[i].value());
    }
  }
  return f.h;
}

template <typename K>
uint64_t ht_digest(const HighsHashTable<K, void>& t) {
  Fnv f;
  uint64_t cap = t.tableSizeMask + 1;
  f.u64(cap);
  f.u64(uint64_t(t.size()));
  for (uint64_t i = 0; i < cap; ++i) {
    uint8_t m = t.metadata[i];
    f.bytes(&m, 1);
    if (m & 0x80) dig(f, t.entries.get()[i].key());
  }
  return f.h;
}

struct KeyPool {
  const HighsInt* flat;
  const int64_t* off;
  HighsInt scalar(int64_t k) const { return flat[off[k]]; }
  std::pair<HighsInt, HighsInt> pair(int64_t k) const {
    return std::make_pair(flat[off[k]], flat[off[k] + 1]);
  }
  std::vector<HighsInt> vec(int64_t k) const {
    return std::vector<HighsInt>(flat + off[k], flat + off[k + 1]);
  }
};

uint64_t vbits(HighsInt v) { return uint64_t(int64_t(v)); }
uint64_t vbits(double v) {
  uint64_t b;
  std::memcpy(&b, &v, 8);
  return b;
}
template <typename V>
V vfrom(int64_t a);
template <>
HighsInt vfrom<HighsInt>(int64_t a) {
  return HighsInt(a);
}
template <>
double vfrom<double>(int64_t a) {
  double d;
  std::memcpy(&d, &a, 8);
  return d;
}

// Map tables: ops 0 insert, 1 t[k] += v, 2 find, 3 erase, 4 clear,
// 5 reset with capacity, 6 copy-construct.
template <typename K, typename V, typename GetKey>
void ht_map_run(GetKey getKey, const int32_t* ops, const int64_t* args,
                size_t n, uint64_t* results, uint64_t* digests) {
  HighsHashTable<K, V> t;
  for (size_t i = 0; i < n; ++i) {
    int64_t a0 = args[2 * i], a1 = args[2 * i + 1];
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
        r = t.insert(getKey(a0), vfrom<V>(a1));
        break;
      case 1: {
        V& ref = t[getKey(a0)];
        ref += vfrom<V>(a1);
        r = vbits(ref);
        break;
      }
      case 2: {
        const V* p = t.find(getKey(a0));
        r = p ? vbits(*p) : ~uint64_t{0};
        break;
      }
      case 3:
        r = t.erase(getKey(a0));
        break;
      case 4:
        t.clear();
        break;
      case 5:
        t = HighsHashTable<K, V>(uint64_t(a0));
        break;
      case 6: {
        HighsHashTable<K, V> c(t);
        t = std::move(c);
        break;
      }
    }
    results[i] = r;
    digests[i] = ht_digest(t);
  }
}

// Set table: 0 insert, 2 find, 3 erase, 4 clear, 5 reset, 6 copy.
void ht_set_run(const KeyPool& kp, const int32_t* ops, const int64_t* args,
                size_t n, uint64_t* results, uint64_t* digests) {
  HighsHashTable<HighsInt> t;
  for (size_t i = 0; i < n; ++i) {
    int64_t a0 = args[2 * i];
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
      case 1:
        r = t.insert(kp.scalar(a0));
        break;
      case 2:
        r = t.find(kp.scalar(a0)) != nullptr;
        break;
      case 3:
        r = t.erase(kp.scalar(a0));
        break;
      case 4:
        t.clear();
        break;
      case 5:
        t = HighsHashTable<HighsInt>(uint64_t(a0));
        break;
      case 6: {
        HighsHashTable<HighsInt> c(t);
        t = std::move(c);
        break;
      }
    }
    results[i] = r;
    digests[i] = ht_digest(t);
  }
}

struct KT {
  int64_t key;
  int64_t tag;
};

struct ByKey {
  bool operator()(const KT& a, const KT& b) const { return a.key < b.key; }
};

template <typename F>
void capture_stdout(F f, char* out, size_t cap, size_t* len) {
  fflush(stdout);
  int saved = dup(1);
  FILE* tmp = tmpfile();
  dup2(fileno(tmp), 1);
  f();
  fflush(stdout);
  dup2(saved, 1);
  close(saved);
  long sz = ftell(tmp);
  if (sz < 0) sz = 0;
  rewind(tmp);
  size_t got = fread(out, 1, std::min(size_t(sz), cap), tmp);
  fclose(tmp);
  *len = got;
}

}  // namespace

extern "C" {

// ---- libm ----
double oracle_log(double x) { return std::log(x); }
double oracle_log2(double x) { return std::log2(x); }
double oracle_log10(double x) { return std::log10(x); }
double oracle_exp(double x) { return std::exp(x); }
double oracle_pow(double x, double y) { return std::pow(x, y); }

// ---- HighsHashTable ----
void oracle_ht_run(int32_t kind, const int32_t* ops, const int64_t* args,
                   size_t n, const HighsInt* flat, const int64_t* off,
                   uint64_t* results, uint64_t* digests) {
  KeyPool kp{flat, off};
  switch (kind) {
    case 0:
      ht_map_run<HighsInt, HighsInt>(
          [&](int64_t k) { return kp.scalar(k); }, ops, args, n, results,
          digests);
      break;
    case 1:
      ht_map_run<std::pair<HighsInt, HighsInt>, double>(
          [&](int64_t k) { return kp.pair(k); }, ops, args, n, results,
          digests);
      break;
    case 2:
      ht_set_run(kp, ops, args, n, results, digests);
      break;
    case 3:
      ht_map_run<std::vector<HighsInt>, HighsInt>(
          [&](int64_t k) { return kp.vec(k); }, ops, args, n, results,
          digests);
      break;
  }
}

// ---- sorting ----
// mode 0 pdqsort(comp), 1 pdqsort_branchless(comp), 4 make_heap+sort_heap,
// 5 push_heap one by one then pop_heap all (result: pop order at the back).
void oracle_sort_kt(int32_t mode, int64_t* keys, int64_t* tags, size_t n) {
  std::vector<KT> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = KT{keys[i], tags[i]};
  switch (mode) {
    case 0:
      pdqsort(v.begin(), v.end(), ByKey());
      break;
    case 1:
      pdqsort_branchless(v.begin(), v.end(), ByKey());
      break;
    case 4:
      std::make_heap(v.begin(), v.end(), ByKey());
      std::sort_heap(v.begin(), v.end(), ByKey());
      break;
    case 5:
      for (size_t i = 1; i <= n; ++i)
        std::push_heap(v.begin(), v.begin() + i, ByKey());
      for (size_t i = n; i > 1; --i)
        std::pop_heap(v.begin(), v.begin() + i, ByKey());
      break;
    case 6:
      std::make_heap(v.begin(), v.end(), ByKey());
      break;
  }
  for (size_t i = 0; i < n; ++i) {
    keys[i] = v[i].key;
    tags[i] = v[i].tag;
  }
}
void oracle_pdqsort_highsint(HighsInt* v, size_t n) { pdqsort(v, v + n); }
void oracle_pdqsort_double_greater(double* v, size_t n) {
  pdqsort(v, v + n, std::greater<double>());
}
void oracle_pdqsort_double_less(double* v, size_t n) { pdqsort(v, v + n); }
size_t oracle_std_partition_kt(int64_t* keys, int64_t* tags, size_t n,
                               int64_t pivot) {
  std::vector<KT> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = KT{keys[i], tags[i]};
  auto it = std::partition(v.begin(), v.end(),
                           [&](const KT& x) { return x.key < pivot; });
  for (size_t i = 0; i < n; ++i) {
    keys[i] = v[i].key;
    tags[i] = v[i].tag;
  }
  return size_t(it - v.begin());
}

// ---- HighsSort ----
void oracle_maxheapsort_int(HighsInt* v, HighsInt n) { maxheapsort(v, n); }
void oracle_maxheapsort_int_ix(HighsInt* v, HighsInt* ix, HighsInt n) {
  maxheapsort(v, ix, n);
}
void oracle_maxheapsort_double_ix(double* v, HighsInt* ix, HighsInt n) {
  maxheapsort(v, ix, n);
}
// Adds values to a decreasing heap of capacity mx_n, then sorts it. The
// arrays have mx_n + 1 entries. Returns the final n.
HighsInt oracle_decreasing_heap(const double* vals, const HighsInt* ixs,
                                HighsInt num, HighsInt mx_n, double* heap_v,
                                HighsInt* heap_ix, int32_t sort) {
  std::vector<double> hv(heap_v, heap_v + mx_n + 1);
  std::vector<HighsInt> hi(heap_ix, heap_ix + mx_n + 1);
  HighsInt n = 0;
  for (HighsInt i = 0; i < num; ++i)
    addToDecreasingHeap(n, mx_n, hv, hi, vals[i], ixs[i]);
  if (sort) sortDecreasingHeap(n, hv, hi);
  std::copy(hv.begin(), hv.end(), heap_v);
  std::copy(hi.begin(), hi.end(), heap_ix);
  return n;
}
void oracle_sort_decreasing_heap_raw(HighsInt n, double* heap_v,
                                     HighsInt* heap_ix, HighsInt len) {
  std::vector<double> hv(heap_v, heap_v + len);
  std::vector<HighsInt> hi(heap_ix, heap_ix + len);
  sortDecreasingHeap(n, hv, hi);
  std::copy(hv.begin(), hv.end(), heap_v);
  std::copy(hi.begin(), hi.end(), heap_ix);
}
int32_t oracle_increasing_set_ok_int(const HighsInt* s, HighsInt n,
                                     HighsInt lo, HighsInt up, int32_t strict) {
  std::vector<HighsInt> v(s, s + n);
  return increasingSetOk(v, lo, up, strict != 0);
}
int32_t oracle_increasing_set_ok_double(const double* s, HighsInt n, double lo,
                                        double up, int32_t strict) {
  std::vector<double> v(s, s + n);
  return increasingSetOk(v, lo, up, strict != 0);
}
void oracle_sort_set_data(HighsInt n, HighsInt* set, const double* d0,
                          const double* d1, double* s0, double* s1) {
  std::vector<HighsInt> v(set, set + n);
  sortSetData(n, v, d0, d1, nullptr, s0, s1, nullptr);
  std::copy(v.begin(), v.end(), set);
}

// ---- HSet: 0 setup(size, max), 1 add, 2 remove, 3 clear ----
void oracle_hset_run(const int32_t* ops, const HighsInt* a, const HighsInt* b,
                     size_t n, uint64_t* results, uint64_t* digests) {
  HSet s;
  for (size_t i = 0; i < n; ++i) {
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
        r = s.setup(a[i], b[i]);
        break;
      case 1:
        r = s.add(a[i]);
        break;
      case 2:
        r = s.remove(a[i]);
        break;
      case 3:
        s.clear();
        break;
    }
    Fnv f;
    f.i64(s.count());
    f.u64(s.entry().size());
    for (HighsInt k = 0; k < s.count(); ++k) f.i64(s.entry()[k]);
    for (HighsInt k = -1; k < 70; ++k) f.u64(s.in(k));
    results[i] = r;
    digests[i] = f.h;
  }
}

// ---- HighsDataStack: 0 push int, 1 push double, 2 push vector<HighsInt>,
// 3 resetPosition, 4 pop int, 5 pop double, 6 pop vector ----
void oracle_datastack_run(const int32_t* ops, const int64_t* args,
                          const HighsInt* vecdata, const int64_t* vecoff,
                          size_t n, uint64_t* results, uint64_t* sizes) {
  HighsDataStack s;
  s.resetPosition();
  for (size_t i = 0; i < n; ++i) {
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
        s.push(HighsInt(args[i]));
        break;
      case 1:
        s.push(vfrom<double>(args[i]));
        break;
      case 2: {
        std::vector<HighsInt> v(vecdata + vecoff[args[i]],
                                vecdata + vecoff[args[i] + 1]);
        s.push(v);
        break;
      }
      case 3:
        s.resetPosition();
        break;
      case 4: {
        HighsInt x;
        s.pop(x);
        r = vbits(x);
        break;
      }
      case 5: {
        double x;
        s.pop(x);
        r = vbits(x);
        break;
      }
      case 6: {
        std::vector<HighsInt> v;
        s.pop(v);
        Fnv f;
        dig(f, v);
        r = f.h;
        break;
      }
    }
    results[i] = r;
    sizes[i] = s.getCurrentDataSize();
  }
}

// ---- HighsSparseVectorSum: 0 setDimension(a), 1 add(a, d), 2 add(a, CD(d,
// d2)), 3 clear, 4 partition(index < a), 5 cleanup(|val| <= d) ----
void oracle_svs_run(const int32_t* ops, const HighsInt* a, const double* d,
                    const double* d2, size_t n, uint64_t* results,
                    uint64_t* digests) {
  HighsSparseVectorSum s;
  for (size_t i = 0; i < n; ++i) {
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
        s.setDimension(a[i]);
        break;
      case 1:
        s.add(a[i], d[i]);
        break;
      case 2: {
        HighsCDouble c = HighsCDouble(d[i]) + d2[i];
        s.add(a[i], c);
        break;
      }
      case 3:
        s.clear();
        break;
      case 4: {
        HighsInt p = a[i];
        r = uint64_t(s.partition([&](HighsInt x) { return x < p; }));
        break;
      }
      case 5: {
        double tol = d[i];
        s.cleanup(
            [&](HighsInt, double val) { return std::fabs(val) <= tol; });
        break;
      }
    }
    Fnv f;
    f.u64(s.values.size());
    for (const HighsCDouble& v : s.values) f.bytes(&v, sizeof v);
    f.u64(s.nonzeroinds.size());
    for (HighsInt x : s.nonzeroinds) f.i64(x);
    results[i] = r;
    digests[i] = f.h;
  }
}

// ---- splay trees: nodes with keys; 0 link(node), 1 unlink(node),
// 2 splay(key) at the root. Digest: root and all child links. ----
void oracle_splay_run(const HighsInt* keys, HighsInt numNodes,
                      const int32_t* ops, const HighsInt* a, size_t n,
                      uint64_t* digests) {
  std::vector<HighsInt> left(numNodes, -1), right(numNodes, -1);
  HighsInt root = -1;
  auto get_left = [&](HighsInt x) -> HighsInt& { return left[x]; };
  auto get_right = [&](HighsInt x) -> HighsInt& { return right[x]; };
  auto get_key = [&](HighsInt x) { return keys[x]; };
  for (size_t i = 0; i < n; ++i) {
    switch (ops[i]) {
      case 0:
        highs_splay_link(a[i], root, get_left, get_right, get_key);
        break;
      case 1:
        highs_splay_unlink(a[i], root, get_left, get_right, get_key);
        break;
      case 2:
        root = highs_splay(a[i], root, get_left, get_right, get_key);
        break;
    }
    Fnv f;
    f.i64(root);
    for (HighsInt k = 0; k < numNodes; ++k) {
      f.i64(left[k]);
      f.i64(right[k]);
    }
    digests[i] = f.h;
  }
}

// ---- matrix slices: write (position, index, value) triples ----
size_t oracle_slice(int32_t kind, const HighsInt* index, const double* value,
                    const HighsInt* aux1, const HighsInt* aux2, HighsInt arg,
                    int64_t* outPos, int64_t* outIdx, double* outVal) {
  size_t k = 0;
  switch (kind) {
    case 0:
      for (const HighsSliceNonzero& nz :
           HighsCompressedSlice(index, value, arg)) {
        outPos[k] = k;
        outIdx[k] = nz.index();
        outVal[k++] = nz.value();
      }
      break;
    case 1:
      for (const HighsSliceNonzero& nz :
           HighsIndexedSlice(index, value, arg)) {
        outPos[k] = k;
        outIdx[k] = nz.index();
        outVal[k++] = nz.value();
      }
      break;
    case 2: {
      HighsTripletListSlice s(index, value, aux1, arg);
      for (auto it = s.begin(); it != s.end(); ++it) {
        outPos[k] = it.position();
        outIdx[k] = it->index();
        outVal[k++] = it->value();
      }
      break;
    }
    case 3: {
      HighsTripletTreeSlicePreOrder s(index, value, aux1, aux2, arg);
      for (auto it = s.begin(); it != s.end(); ++it) {
        outPos[k] = it.position();
        outIdx[k] = it->index();
        outVal[k++] = it->value();
      }
      break;
    }
    case 4: {
      HighsTripletTreeSliceInOrder s(index, value, aux1, aux2, arg);
      for (auto it = s.begin(); it != s.end(); ++it) {
        outPos[k] = it.position();
        outIdx[k] = it->index();
        outVal[k++] = it->value();
      }
      break;
    }
    case 5: {
      HighsTripletPositionSlice s(index, value, aux1, arg);
      for (auto it = s.begin(); it != s.end(); ++it) {
        outIdx[k] = it->index();
        outVal[k] = it->value();
        outPos[k++] = it.position();
      }
      break;
    }
  }
  return k;
}

// ---- stringutil: 0 trim, 1 ltrim, 2 rtrim (custom chars), 3 tolower,
// 4 toupper, 5 first_word(start), 6 first_word_end(start) (as text),
// 7 is_empty, 8 is_end(start), 9 is_substring_case(other), 10 trim default ----
size_t oracle_stringutil(int32_t op, const char* s, size_t n,
                         const char* chars, size_t nc, size_t start,
                         char* out) {
  std::string str(s, n);
  std::string ch(chars, nc);
  std::string r;
  switch (op) {
    case 0:
      r = trim(str, ch);
      break;
    case 1:
      r = ltrim(str, ch);
      break;
    case 2:
      r = rtrim(str, ch);
      break;
    case 3:
      tolower(str);
      r = str;
      break;
    case 4:
      toupper(str);
      r = str;
      break;
    case 5:
      r = first_word(str, start);
      break;
    case 6:
      r = std::to_string(first_word_end(str, start));
      break;
    case 7:
      r = is_empty(str, ch) ? "1" : "0";
      break;
    case 8:
      r = is_end(str, start, ch) ? "1" : "0";
      break;
    case 9: {
      std::string a(s, strnlen(s, n)), b(chars, strnlen(chars, nc));
      r = is_substring_case(a.c_str(), b.c_str()) ? "1" : "0";
      break;
    }
    case 10:
      r = trim(str);
      break;
  }
  std::memcpy(out, r.data(), r.size());
  return r.size();
}

// ---- HighsTimer: deterministic script. ops: 0 clock_def(name a), 1 add(i,
// calls, time), 2 zeroAllClocks, 3 resetHighsTimer, 4 setPrintfFlag(i, c),
// 5 reportOnTolerance(stamp a, clocks list, ideal, tol), 6 writeAllClocks.
// Values: per op an int (num_clock after the op) and the timer's state
// digest; printed text is captured.
void oracle_timer_run(const int32_t* ops, const int64_t* ia, const double* da,
                      const char* const* strs, const HighsInt* lists,
                      const int64_t* listoff, size_t n, uint64_t* digests,
                      char* text, size_t textcap, size_t* textlen) {
  capture_stdout(
      [&]() {
        HighsTimer t;
        for (size_t i = 0; i < n; ++i) {
          switch (ops[i]) {
            case 0:
              t.clock_def(strs[i]);
              break;
            case 1:
              t.add(HighsInt(ia[3 * i]), HighsInt(ia[3 * i + 1]), da[2 * i]);
              break;
            case 2:
              t.zeroAllClocks();
              break;
            case 3:
              t.resetHighsTimer();
              break;
            case 4:
              t.setPrintfFlag(ia[3 * i] != 0, ia[3 * i + 1] != 0);
              break;
            case 5: {
              std::vector<HighsInt> l(lists + listoff[ia[3 * i]],
                                      lists + listoff[ia[3 * i] + 1]);
              bool r = t.reportOnTolerance(strs[i], l, da[2 * i],
                                           da[2 * i + 1]);
              printf("[r=%d]\n", int(r));
              break;
            }
            case 6:
              t.writeAllClocks();
              break;
          }
          Fnv f;
          f.i64(t.num_clock);
          f.u64(t.clock_time.size());
          for (double x : t.clock_time) f.f64(x);
          for (HighsInt x : t.clock_num_call) f.i64(x);
          for (double x : t.clock_start) f.f64(x);
          for (const std::string& s : t.clock_names) {
            f.u64(s.size());
            f.bytes(s.data(), s.size());
          }
          f.u64(t.printf_flag);
          f.i64(t.presolve_clock);
          f.i64(t.solve_clock);
          f.i64(t.postsolve_clock);
          digests[i] = f.h;
        }
      },
      text, textcap, textlen);
}

}  // extern "C"
