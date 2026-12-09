// White-box oracle shim for Phase 2: reads the private state of classes
// whose members are private in the original, so the gate can compare their
// full internal state. Access uses the explicit-instantiation rule of C++
// (access checks do not apply to template arguments of an explicit
// instantiation); the upstream code is compiled unchanged.

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

#include "lp_data/HConst.h"
#include "util/HighsCDouble.h"
#include "util/HighsInt.h"
#include "util/HighsRbTree.h"

#include "util/HighsDisjointSets.h"
#include "util/HighsLinearSumBounds.h"

// Private member access through explicit instantiation.
template <typename Tag, typename Tag::type M>
struct Rob {
  friend typename Tag::type get(Tag) { return M; }
};
#define HIGHS_ORACLE_ROB(NAME, CLASS, TYPE, MEMBER)   \
  struct NAME {                                       \
    typedef TYPE CLASS::*type;                        \
    friend type get(NAME);                            \
  };                                                  \
  template struct Rob<NAME, &CLASS::MEMBER>;
typedef std::vector<HighsCDouble> VCD;
typedef std::vector<HighsInt> VI;
HIGHS_ORACLE_ROB(RSumLower, HighsLinearSumBounds, VCD, sumLower)
HIGHS_ORACLE_ROB(RSumUpper, HighsLinearSumBounds, VCD, sumUpper)
HIGHS_ORACLE_ROB(RSumLowerOrig, HighsLinearSumBounds, VCD, sumLowerOrig)
HIGHS_ORACLE_ROB(RSumUpperOrig, HighsLinearSumBounds, VCD, sumUpperOrig)
HIGHS_ORACLE_ROB(RNumLower, HighsLinearSumBounds, VI, numInfSumLower)
HIGHS_ORACLE_ROB(RNumUpper, HighsLinearSumBounds, VI, numInfSumUpper)
HIGHS_ORACLE_ROB(RNumLowerOrig, HighsLinearSumBounds, VI, numInfSumLowerOrig)
HIGHS_ORACLE_ROB(RNumUpperOrig, HighsLinearSumBounds, VI, numInfSumUpperOrig)
typedef HighsDisjointSets<false> DS0;
typedef HighsDisjointSets<true> DS1;
HIGHS_ORACLE_ROB(RSets0, DS0, VI, sets)
HIGHS_ORACLE_ROB(RSizes0, DS0, VI, sizes)
HIGHS_ORACLE_ROB(RSets1, DS1, VI, sets)
HIGHS_ORACLE_ROB(RSizes1, DS1, VI, sizes)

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

struct TNode {
  double key;
  HighsInt tie;
  highs::RbTreeLinks<HighsInt> links;
};

struct TTreeCached;
struct TTreePlain;
}  // namespace

namespace highs {
template <>
struct RbTreeTraits<TTreeCached> {
  using KeyType = std::pair<double, HighsInt>;
  using LinkType = HighsInt;
};
template <>
struct RbTreeTraits<TTreePlain> {
  using KeyType = std::pair<double, HighsInt>;
  using LinkType = HighsInt;
};
}  // namespace highs

namespace {
struct TTreeCached : public highs::CacheMinRbTree<TTreeCached> {
  std::vector<TNode>& nodes;
  TTreeCached(HighsInt& root, HighsInt& first, std::vector<TNode>& nodes)
      : highs::CacheMinRbTree<TTreeCached>(root, first), nodes(nodes) {}
  highs::RbTreeLinks<HighsInt>& getRbTreeLinks(HighsInt n) {
    return nodes[n].links;
  }
  const highs::RbTreeLinks<HighsInt>& getRbTreeLinks(HighsInt n) const {
    return nodes[n].links;
  }
  std::pair<double, HighsInt> getKey(HighsInt n) const {
    return std::make_pair(nodes[n].key, nodes[n].tie);
  }
};
struct TTreePlain : public highs::RbTree<TTreePlain> {
  std::vector<TNode>& nodes;
  TTreePlain(HighsInt& root, std::vector<TNode>& nodes)
      : highs::RbTree<TTreePlain>(root), nodes(nodes) {}
  highs::RbTreeLinks<HighsInt>& getRbTreeLinks(HighsInt n) {
    return nodes[n].links;
  }
  const highs::RbTreeLinks<HighsInt>& getRbTreeLinks(HighsInt n) const {
    return nodes[n].links;
  }
  std::pair<double, HighsInt> getKey(HighsInt n) const {
    return std::make_pair(nodes[n].key, nodes[n].tie);
  }
};

template <typename Tree>
void rb_ops(Tree& t, std::vector<TNode>& nodes, HighsInt& root,
            HighsInt* first, const int32_t* ops, const HighsInt* a, size_t n,
            uint64_t* results, uint64_t* digests) {
  for (size_t i = 0; i < n; ++i) {
    uint64_t r = 0;
    switch (ops[i]) {
      case 0:
        t.link(a[i]);
        break;
      case 1:
        t.unlink(a[i]);
        break;
      case 2: {
        auto f = t.find(std::make_pair(nodes[a[i]].key, nodes[a[i]].tie));
        r = uint64_t(int64_t(f.first)) * 2 + f.second;
        break;
      }
      case 3: {
        Fnv f;
        for (HighsInt x = t.first(); x != -1; x = t.successor(x)) f.i64(x);
        r = f.h;
        break;
      }
      case 4: {
        Fnv f;
        for (HighsInt x = t.last(); x != -1; x = t.predecessor(x)) f.i64(x);
        r = f.h;
        break;
      }
    }
    Fnv f;
    f.i64(root);
    f.i64(first ? *first : -2);
    for (const TNode& nd : nodes) {
      f.i64(nd.links.child[0]);
      f.i64(nd.links.child[1]);
      f.u64(uint64_t(nd.links.parentAndColor));
    }
    results[i] = r;
    digests[i] = f.h;
  }
}

uint64_t ds_digest(DS0& s) {
  Fnv f;
  f.u64((s.*get(RSets0())).size());
  for (HighsInt x : s.*get(RSets0())) f.i64(x);
  for (HighsInt x : s.*get(RSizes0())) f.i64(x);
  return f.h;
}
uint64_t ds_digest(DS1& s) {
  Fnv f;
  f.u64((s.*get(RSets1())).size());
  for (HighsInt x : s.*get(RSets1())) f.i64(x);
  for (HighsInt x : s.*get(RSizes1())) f.i64(x);
  return f.h;
}

template <typename S>
void ds_step(S& s, int op, HighsInt a, HighsInt b, uint64_t& r,
             uint64_t& digest) {
  r = 0;
  switch (op) {
    case 0:
      s.reset(a);
      break;
    case 1:
      r = s.getSet(a);
      break;
    case 2:
      s.merge(a, b);
      break;
    case 3:
      r = s.getSetSize(s.getSet(a));
      break;
  }
  digest = ds_digest(s);
}

}  // namespace

extern "C" {

// ---- red-black trees over nodes with keys (key, tie) ----
void oracle_rbtree_run(int32_t cached, const double* keys, const HighsInt* ties,
                       HighsInt numNodes, const int32_t* ops, const HighsInt* a,
                       size_t n, uint64_t* results, uint64_t* digests) {
  std::vector<TNode> nodes(numNodes);
  for (HighsInt k = 0; k < numNodes; ++k) {
    nodes[k].key = keys[k];
    nodes[k].tie = ties[k];
    nodes[k].links.child[0] = nodes[k].links.child[1] = -1;
    nodes[k].links.parentAndColor = 0;
  }
  HighsInt root = -1, first = -1;
  if (cached) {
    TTreeCached t(root, first, nodes);
    rb_ops(t, nodes, root, &first, ops, a, n, results, digests);
  } else {
    TTreePlain t(root, nodes);
    rb_ops(t, nodes, root, nullptr, ops, a, n, results, digests);
  }
}

// ---- HighsDisjointSets: 0 reset(a), 1 getSet(a), 2 merge(a, b),
// 3 getSetSize(getSet(a)) ----
void oracle_disjoint_run(int32_t minimal, const int32_t* ops,
                         const HighsInt* a, const HighsInt* b, size_t n,
                         uint64_t* results, uint64_t* digests) {
  HighsDisjointSets<false> s0;
  HighsDisjointSets<true> s1;
  for (size_t i = 0; i < n; ++i) {
    if (minimal)
      ds_step(s1, ops[i], a[i], b[i], results[i], digests[i]);
    else
      ds_step(s0, ops[i], a[i], b[i], results[i], digests[i]);
  }
}

// ---- HighsLinearSumBounds program over bound arrays owned here ----
// iops: 5 per instruction (op, sum, var, boundVar, source), dops: 3 per
// instruction (coef, x, y). ops: 0 add, 1 remove, 2 varUpper[var] = x +
// updatedVarUpper, 3 varLower, 4 implVarUpper[var] = x, source +
// updatedImplVarUpper, 5 implVarLower, 6 sumScaled(sum, x), 7 residual
// queries (4 results), 8 sum queries with offset x (4 results),
// 9 implBndsValidAfterCoefChange(sum, var, coef, x), 10 shrink (keep sums
// with index % 3 != 2).
void oracle_lsb_run(HighsInt numSums, HighsInt numVars, const double* lb,
                    const double* ub, const double* ilb, const double* iub,
                    const HighsInt* ilbs, const HighsInt* iubs,
                    const int32_t* iops, const double* dops, size_t n,
                    uint64_t* results, uint64_t* digests) {
  std::vector<double> varLower(lb, lb + numVars), varUpper(ub, ub + numVars);
  std::vector<double> implLower(ilb, ilb + numVars),
      implUpper(iub, iub + numVars);
  std::vector<HighsInt> implLowerSrc(ilbs, ilbs + numVars),
      implUpperSrc(iubs, iubs + numVars);
  HighsLinearSumBounds s;
  s.setNumSums(numSums);
  s.setBoundArrays(varLower.data(), varUpper.data(), implLower.data(),
                   implUpper.data(), implLowerSrc.data(), implUpperSrc.data());
  HighsInt curSums = numSums;
  for (size_t i = 0; i < n; ++i) {
    const int32_t* io = iops + 5 * i;
    const double* d = dops + 3 * i;
    HighsInt op = io[0], sum = io[1] % curSums, var = io[2], bv = io[3],
             src = io[4];
    double coef = d[0], x = d[1], y = d[2];
    uint64_t* r = results + 4 * i;
    r[0] = r[1] = r[2] = r[3] = 0;
    auto bits = [](double v) {
      uint64_t b;
      std::memcpy(&b, &v, 8);
      return b;
    };
    switch (op) {
      case 0:
        s.add(sum, var, coef);
        break;
      case 1:
        s.remove(sum, var, coef);
        break;
      case 2: {
        double old = varUpper[var];
        varUpper[var] = x;
        s.updatedVarUpper(sum, var, coef, old);
        break;
      }
      case 3: {
        double old = varLower[var];
        varLower[var] = x;
        s.updatedVarLower(sum, var, coef, old);
        break;
      }
      case 4: {
        double old = implUpper[var];
        HighsInt oldSrc = implUpperSrc[var];
        implUpper[var] = x;
        implUpperSrc[var] = src;
        s.updatedImplVarUpper(sum, var, coef, old, oldSrc);
        break;
      }
      case 5: {
        double old = implLower[var];
        HighsInt oldSrc = implLowerSrc[var];
        implLower[var] = x;
        implLowerSrc[var] = src;
        s.updatedImplVarLower(sum, var, coef, old, oldSrc);
        break;
      }
      case 6:
        s.sumScaled(sum, x);
        break;
      case 7:
        r[0] = bits(s.getResidualSumLower(sum, var, coef, bv, x, y));
        r[1] = bits(s.getResidualSumUpper(sum, var, coef, bv, x, y));
        r[2] = bits(s.getResidualSumLowerOrig(sum, var, coef, bv, x, y));
        r[3] = bits(s.getResidualSumUpperOrig(sum, var, coef, bv, x, y));
        break;
      case 8:
        r[0] = bits(s.getSumLower(sum, x));
        r[1] = bits(s.getSumUpper(sum, x));
        r[2] = bits(s.getSumLowerOrig(sum, HighsCDouble(x) + y));
        r[3] = bits(s.getSumUpperOrig(sum, x));
        break;
      case 9:
        r[0] = s.implBndsValidAfterCoefChange(sum, var, coef, x);
        break;
      case 10: {
        std::vector<HighsInt> newIdx(curSums);
        HighsInt k = 0;
        for (HighsInt j = 0; j < curSums; ++j)
          newIdx[j] = (j % 3 == 2 && curSums > 3) ? -1 : k++;
        s.shrink(newIdx, k);
        curSums = k;
        break;
      }
    }
    Fnv f;
    f.i64(curSums);
    for (HighsInt j = 0; j < curSums; ++j) {
      f.bytes(&(s.*get(RSumLower()))[j], 16);
      f.bytes(&(s.*get(RSumUpper()))[j], 16);
      f.bytes(&(s.*get(RSumLowerOrig()))[j], 16);
      f.bytes(&(s.*get(RSumUpperOrig()))[j], 16);
      f.i64((s.*get(RNumLower()))[j]);
      f.i64((s.*get(RNumUpper()))[j]);
      f.i64((s.*get(RNumLowerOrig()))[j]);
      f.i64((s.*get(RNumUpperOrig()))[j]);
    }
    digests[i] = f.h;
  }
}

}  // extern "C"
