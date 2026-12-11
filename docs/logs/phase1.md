# highs-rust: work log for Phase 1

## Ground truth and scalar kernels

7 December 2026, 07:42–08:20 (UTC−3) · Result: **gate passed**

### Summary

- `highs-rust` was created and HiGHS v1.16.1 was cloned and pinned. The C++ reference was built for both integer widths, and the source tree was inventoried into 15 phases (PLAN.md).
- About 1,660 lines of C++ were ported to 1,679 lines of Rust: `HighsCDouble`, the hashing helpers, `HighsRandom`, `HighsIntegers`, and the C runtime semantics they rely on.
- The oracle is the unmodified upstream code, compiled with the reference flags. The port matches it on **615.7 million differential cases** (307.8 million per `HighsInt` width). All NaN results agree as NaN; about 4.2 million of them differ only in payload, which neither compiler defines.
- The mutation check catches all 13 deliberate bugs. The 2 mutants that are known to be behaviour-preserving pass, as expected.
- The first run found a real issue with the definition of "exact": NaN payloads. The decision is recorded below and in PLAN §1.

### 1. Environment

| | |
|---|---|
| Machine | Cloud workspace, x86-64, 2 vCPU, 7 GB RAM |
| OS | Ubuntu 24.04.5 LTS, glibc 2.39 |
| C++ | GCC 13.3.0 (libstdc++ 13), CMake 3.28.3 |
| Rust | rustc and cargo 1.97.0 |

### 2. Project folder and upstream

- Created `/home/claude/highs-rust` and cloned `https://github.com/ERGO-Code/HiGHS` into `upstream/HiGHS`.
- The newest release tag is **v1.16.1**, commit `ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da` from 2 December 2026. It is also the head of the default branch at clone time. It is pinned in `upstream.lock`.
- `build.rs` refuses to build the oracle if the checkout or the generated `HConfig.h` belongs to a different commit. The test `oracle_is_the_pinned_original_with_matching_int_width` checks the same thing at run time.
- The folder is not a git repository yet. Nothing was committed or pushed.

### 3. Reference builds

`tools/build_reference.sh int32|int64` runs CMake Release with `HIGHSINT64=OFF|ON` and `BUILD_TESTING=OFF`, `BUILD_EXAMPLES=OFF`, `ZLIB=OFF`. Both builds succeeded.

- **Compiler flags** (from `flags.make`): `-std=c++11 -O3 -DNDEBUG -flto=auto -fno-fat-lto-objects -fPIC -ffp-contract=off -mpopcnt`. HiGHS 1.16 sets `-ffp-contract=off` itself (`CMakeLists.txt` lines 85–102) because the error terms of `HighsCDouble` need exact IEEE double arithmetic. GCC targets plain x86-64, without FMA, AVX or SSE4.1.
- **Configuration.** The two `HConfig.h` files differ only in `HIGHSINT64`. `HIGHS_HAVE_BUILTIN_CLZ` is set, so `log2i` uses `__builtin_clz`.
- **Smoke test.** `highs check/instances/afiro.mps` returns Optimal after 6 simplex iterations, objective `-4.6475314286e+02`.
- `libhighs.so` (int32) has sha256 `3a37beccd17aab87e05409bd1705974ca14d93e583da280a66da7fd7835dc770`.
- **For Phase 4:** the reference has no zlib, so compressed input is untested. Phase 4 needs `zlib1g-dev` and `ZLIB=ON`.

### 4. Inventory

`tools/include_graph.py`, `tools/layers.py` and `tools/phase_buckets.py` produce the files in `docs/inventory/`.

- **491 source files** under `highs/`. With the compiled-in third-party code, and without CUDA and Catch, the total is 222,162 lines.
- **Dependency levels.** The leaves form eight acyclic levels. Above them is one strongly connected component of 142 units and 119,476 lines, spanning `Highs`, `lp_data`, `simplex`, `mip`, `presolve`, most of `ipm`, `qpsolver`, `pdlp` and `io`. PLAN §5 explains how the phases break it.
- **Order-, platform- and time-sensitive facilities** (grep counts; they feed the hazard register):

| Facility | Uses |
|---|---:|
| `pdqsort` | 97 |
| `std::sort` | 8 |
| heap operations | 4 |
| `priority_queue` | 3 |
| `nth_element` | 1 |
| `partial_sort` | 1 |
| `unordered_map`/`unordered_set` | 21 |
| `std::map`/`std::set` | 85 |
| `std::chrono` | 37 |
| transcendental libm calls | 26 |
| parallel constructs | 66 |

- **Upstream tests** for later phases: `check/` has 63 Catch2 files (34,703 lines) and 111 instances.

### 5. What was ported

| Upstream | Lines | Rust module | Lines |
|---|---:|---|---:|
| `util/HighsInt.h` | 36 | `util/highs_int.rs` | 21 |
| `util/HighsType.h` | 21 | `util/highs_type.rs` | 4 |
| `util/HighsCDouble.h` | 340 | `util/highs_cdouble.rs` | 466 |
| `util/HighsHash.h` lines 1–800 (helpers, hashers) | 800 | `util/highs_hash.rs` | 569 |
| `util/HighsHash.cpp` | 10 | (constants in `highs_hash.rs`) | |
| `util/HighsRandom.h` | 242 | `util/highs_random.rs` | 182 |
| `util/HighsIntegers.h` | 212 | `util/highs_integers.rs` | 243 |
| (C runtime: `frexp`, `ldexp`, casts, `std::min`/`max`) | | `cxx/{math,cast,mod}.rs` | 170 |

`HighsHashTable` and `HighsHashTableEntry` (`HighsHash.h` from line 801) belong to Phase 2.

**Differences from the C++ API.** These are deliberate and do not change behaviour:

- **Renamed overloads**, because Rust has no overloading:
  - `integer()` / `integer_sup(sup)` / `integer_range(min, sup)`
  - `log2i_u64`, `log2i_u32`, `log2i_uint`
  - `mod_i64`, `mod_f64`
  - `sparse_combine_index` (the overload without a value)
  - `hash`, `hash_bytes`, `hash_vec`, `equal_vec`
- **Operators.** `HighsCDouble` has named methods (`add_f64`, `mul_cd`, …) that the Rust operator traits delegate to, so the C++ operator semantics can be read one-to-one.
- **Test accessors** not in the original: `HighsCDouble::{from_raw_parts, raw_parts}` and `HighsRandom::raw_state`.
- **`shuffle`** takes a slice instead of a pointer and `N`.
- **Hashable types.** `HighsHashable` describes the byte image of a key. It is implemented for primitive types, arrays, `CxxPair` (`std::pair`) and `CxxTuple3` (`std::tuple`, libstdc++ layout). Keys with padding are rejected at compile time.

### 6. Oracle and tests

- **Shim.** `crates/highs-oracle/shim/phase1.cpp` (342 lines) has 55 `extern "C"` entry points. It includes the unmodified upstream headers and compiles `util/HighsHash.cpp`.
- **Compilation.** `build.rs` compiles the shim with `g++ -std=c++11 -O3 -DNDEBUG -ffp-contract=off -mpopcnt -fno-fast-math` against `reference/build-<variant>/HConfig.h`.
- **`HighsCDouble` state.** Values are loaded into and out of the C++ object with `memcpy`, so private and unnormalised states can be tested.
- **Generators** (splitmix64) mix three kinds of value:
  - raw bit patterns (NaN payloads, subnormals, infinities)
  - special values (±0, conversion limits, near-integers, halves, 2^53, 2^63, 2^31)
  - finite values from 2^-60 to 2^60
- **Operation programs.** 3,000 random programs (30,000 at scale 10), each of 50 to 350 steps over six registers. The C++ interpreter and the Rust interpreter compare the destination register after every step.

Results at `HIGHS_ORACLE_SCALE=10` take 14 seconds per width. The counts are the same for int32 and int64, and every case agrees:

| Test | Cases per width |
|---|---:|
| `frexp`/`ldexp` against glibc | 20,000,000 |
| float→int casts (`int64_t`, `int32_t`, `int16_t`, `uint64_t`) | 40,000,000 |
| `fmod`, `std::min`, `std::max` | 30,000,000 |
| `HighsCDouble`: 35 operations and 18 comparisons | 31,000,000 |
| `HighsCDouble` operation programs (steps) | 5,521,819 |
| `log2i`, `popcnt`, mod 2⁶¹−1, mod 2³¹−1, `pair_hash<0..31>` | 45,000,000 |
| `sparse_combine` family (sequences, steps) | 4,090,962 |
| `vector_hash` (every byte length 0–1099), `equal`, `HighsVectorEqual` | 1,088,000 |
| `hash(T)` for object sizes 1–96 and typed keys (pairs, tuples) | 18,880,000 |
| `double_hash_code` | 20,000,000 |
| `HighsRandom` calls (3,008 seeds × 20,000 mixed calls) | 60,160,000 |
| `HighsRandom::shuffle` | 50,000 |
| `HighsIntegers`: `mod`, `nearestInteger`, `isIntegral`, `gcd`, `modularInverse` | 28,041,497 |
| `HighsIntegers::denominator` | 3,000,000 |
| `HighsIntegers::integralScale` (73% of rows find a scale) | 1,000,000 |
| **Total** | **307,832,278** |

The full gate (`tools/gate.sh 1`) passes from a clean build in 37 seconds, including compilation and the mutation check.

### 7. Findings

These are the places where a straightforward port would differ from the original. All are now covered by the gate.

1. **NaN payloads (decision).** The first run failed 5 of 17 tests. Every failure was a NaN on both sides with a different payload. For example, `HighsRandom::real(a, b)` with two NaN arguments gives `a`'s payload in C++ and `b`'s in Rust; others were `fmod(NaN, NaN)` and `HighsCDouble` operations on infinities.
   - **Cause:** both compilers may commute `a + b`, and Rust leaves NaN payloads unspecified.
   - **Decision:** NaNs are compared as a class and payload differences are counted (PLAN §1, hazard H17). Signed zeros are still compared bitwise.
2. **libstdc++ tuple layout.** `std::tuple<HighsInt, HighsInt, HighsUInt>(1, 2, 3)` has the bytes `[3,0,0,0, 2,0,0,0, 1,0,0,0]`. Its hash therefore depends on the standard library (H1), and `CxxTuple3` reproduces the order. HiGHS on macOS (libc++) will hash these keys differently.
3. **`HighsRandom` skips output function 8** in both `drawUniform` loops (H15). This is reproduced exactly.
4. **`vector_hash` stale bytes.** A last word shorter than 8 bytes is completed with bytes left over from the previous word (H16). This is reproduced exactly.
5. **`frexp` special cases.** glibc returns `x + x` and exponent 0 for zero, infinity and NaN (H18). This reaches `double_hash_code`.
6. **Float→int conversion** follows `cvttsd2si`, checked against GCC's code:
   - `(int64_t)NaN` is `INT64_MIN`.
   - `(uint64_t)` compares with 2^63 and treats NaN as below it.
   - `(int16_t)` converts through 32 bits.
   - Rust's saturating `as` differs in all three.
7. **Aliasing in `HighsCDouble` (H9 resolved).** C++ `x += x` reads a low word that the first step already changed, which Rust's copy semantics would not. In practice all four self-assignments give the same results, because doubling and cancelling the high word are exact. An aliasing-specific method was written, shown to be unnecessary, and removed.
8. **Equivalent changes.** Two changes are provably unobservable:
   - swapping the operands of `two_sum`: the error term of an exact sum is unique except for NaN payloads (mutant E1)
   - taking the first instead of the last maximum in `integralScale`: only the exponent of the maximum is used (mutant E2)

   The gate correctly accepts both, which marks what "exact" can and cannot see.

### 8. Mutation check (`tools/mutants.py`)

Each mutant is a one-spot change to the port, run against the tests of its area.

| Mutant | Expected | Result |
|---|---|---|
| M1 `HighsRandom` tries output 8 | killed | killed |
| M2 `fraction()` shift 26 → 27 | killed | killed |
| M3 `vector_hash` zero-pads the last word | killed | killed |
| M4 tuple bytes in declaration order | killed | killed |
| M5 `sparse_combine` degree off by one | killed | killed |
| M6 saturating `(int64_t)` cast | killed | killed |
| M7 saturating `(int16_t)` in `double_hash_code` | killed | killed |
| M8 `HighsCDouble /=` without renormalise (upstream #3604) | killed | killed |
| M9 `HighsCDouble * double` adds `lo * v` without `two_sum` | killed | killed |
| M10 `HighsCDouble` floor without the abs(x) < 1 case (upstream #2041) | killed | killed |
| M11 `ldexp` without the subnormal guard | killed | killed |
| M12 `frexp(inf)` exponent 1 | killed | killed |
| M13 `std::min` with NaN as in `f64::min` | killed | killed |
| E1 `two_sum` operands swapped | equivalent | survived |
| E2 `minmax_element` first maximum | equivalent | survived |

### 9. Open items for Phase 2

- **White-box access to containers.** The `HighsHashTable` and `HighsHashTree` gates must compare slot layout and iteration order. Choose between a white-box shim and comparing the public iteration only.
- **pdqsort.** Port `extern/pdqsort` (zlib licence, marked as altered) and audit the 8 `std::sort` sites and the heap call sites for ties.
- **Virtual clock.** Design the clock for `HighsTimer` (H10).
- **zlib.** Build a reference with `ZLIB=ON` before Phase 4.
- **Mapping file.** Generate `docs/MAPPING.md` (upstream file → module → phase → status).
- **Repository.** Make the folder a git repository with HiGHS as a submodule, if wanted.

### How to reproduce

```sh
cd highs-rust
tools/build_reference.sh int32 && tools/build_reference.sh int64   # or configure-only
tools/gate.sh 10
```
