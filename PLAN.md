# highs-rust: plan for an exact, layer-by-layer Rust port of HiGHS

7 December 2026, updated 11 December 2026 (release 0.1.0) · Upstream: HiGHS v1.16.1, commit `ae2dc9ee98` (2 Dec 2026), pinned in `upstream.lock`

## Summary

- **Goal.** A pure-Rust HiGHS that, given the same model and options, takes the same decisions and returns the same numbers as the C++ original: same pivots, same branch-and-bound nodes, same objective bits, same log text apart from times.
- **Method.** Port one layer at a time, bottom up. A layer is accepted only when differential tests against the compiled C++ show identical behaviour. Later layers therefore never have to debug earlier ones.
- **Size.** About 222,000 lines of C++ (HiGHS plus the third-party code it compiles in, without CUDA and test code), in 15 phases. The largest phases are MIP (34k lines), HiPO (27k), IPX (23k), the `Highs` driver (21k) and simplex (20k).
- **Phases 1–8 are done.** The work logs are in [docs/logs/](docs/logs/).
  - Phase 1 built the test oracle, both reference builds and the scalar kernels.
  - Phases 2–6 added the containers, the data model, options and logging, all file I/O, the LP and model utilities, and the basis factorisation.
  - Phase 7 added the simplex solver, and Phase 8 the LP driver (the `Highs` class and the `highs` program).

  Every layer is gated in both integer widths, with a mutation check (§6, §6a, §6b).
- **Phases 9–11 are in progress,** delivered as reviewed checkpoints ([docs/checkpoints/](docs/checkpoints/)). Done so far: LP presolve (9a) and BasicLU (10a). Partly done: MIP presolve (9b), IPX for the analytic centre (10b), and the MIP data structures (11a). A serial MIP backend (11b) sits behind the port-only option `rust_serial_mip`, because it does not yet replay HiGHS's search.
- **What is left, and in which order:** [docs/completion-plan.md](docs/completion-plan.md). **How to use the port, and from LP-IP-craft:** [docs/implementation-context.md](docs/implementation-context.md) and [docs/lp-ip-craft-plan.md](docs/lp-ip-craft-plan.md).

## 1. What "exact" means

The port is exact when it meets all of these on the reference platform (§2), with the same options and `threads = 1`:

1. **Doubles are equal bit for bit**, so `-0.0` and `0.0` count as different. The one exception: any two NaNs count as equal. Neither GCC nor Rust fixes the payload or sign of a NaN that an operation produces, and HiGHS can only see a NaN through comparisons. Payload differences are counted and reported.
2. **Integers, decisions and sequences are equal**: pivot rows and columns, iteration counts, presolve reductions, nodes, cut pools, random streams, hash values and hash-table iteration order.
3. **Text output is equal byte for byte**: logs (with wall-clock times masked) and written files (MPS, LP, solution, basis, options).
4. **The domain is the C++ domain.** Behaviour that the C++ standard leaves undefined (out-of-range float-to-int conversion, `__builtin_clz(0)`, signed overflow) is reproduced where GCC's x86-64 code is deterministic and HiGHS can reach it. Otherwise it is listed as out of domain.

Speed is not a gate until Phase 15. A layer's arithmetic may be optimised only after it passes its gate, and the gate stays in force.

## 2. The reference (the oracle)

| Item | Value |
|---|---|
| Source | `upstream/HiGHS`, git clone at tag v1.16.1 (`ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da`). `build.rs` refuses any other commit. |
| Platform | x86-64 Linux, Ubuntu 24.04, GCC 13.3, libstdc++ 13, glibc 2.39 |
| Flags | HiGHS CMake Release: `-std=c++11 -O3 -DNDEBUG -ffp-contract=off -mpopcnt -flto` |
| Builds | `reference/install-int32` (default) and `reference/install-int64` (`HIGHSINT64=ON`), made by `tools/build_reference.sh`, both with `ZLIB=OFF`; from Phase 4 also `install-int32-zlib` and `install-int64-zlib` (`ZLIB=ON`, the upstream default), selected by the cargo feature `zlib` |

**Why one platform.** HiGHS itself does not behave the same everywhere (hazards H1, H6 and H8 in §8). For example, libc++ lays out `std::tuple` differently from libstdc++, which changes hash values and therefore the order of hash-table iteration. "Exact" is defined against this reference. Other platforms come later, as "matches C++ HiGHS on that platform".

The oracle takes two forms:

- **Shims** (`crates/highs-oracle/shim/*.cpp`): small C++ files compiled with the reference flags against the unmodified upstream headers and sources. They expose `extern "C"` entry points for unit- and trace-level tests and contain only test plumbing, never HiGHS logic.
- **The full library and CLI**, for end-to-end comparisons.

For trace gates (Phase 7 onwards; Phase 6 compares whole states after every operation and needs none), the plan was a patch set of trace hooks in a separate traced reference build. Phase 7 found a way without patching: `HEkk::bailout()` calls the user callback for `kCallbackSimplexInterrupt` once per iteration. The shim registers that callback and dumps the solver state from it, the port does the same, and the reference stays the unmodified library ([docs/logs/phase7.md](docs/logs/phase7.md)). Later phases fall back to the patch set only where the original offers no such hook.

## 3. Translation rules

- **R1 Structure.** One Rust module per C++ file, named after it in snake_case, with functions in the same order. Each module names its upstream file in its module documentation. Exception: the LP presolve of 9a, and the MIP presolve built on it, rebuild the C++ rules in segments and keep the postsolve stack as a Rust list of reductions; their results are gated bitwise (open decision, [docs/completion-plan.md](docs/completion-plan.md) §4).
- **R2 Arithmetic.** The same operations in the same order and grouping: no algebraic rewrites, no `mul_add`, no iterator `sum()` unless the order is provably the same. Two specific substitutions:
  - `std::min`/`std::max` become `cxx::min`/`cxx::max`, because Rust's `f64::min` differs for NaN and ±0.
  - `std::abs`, `floor`, `sqrt` and similar exact functions map to Rust's.
- **R3 Integers.** C++ unsigned arithmetic becomes `wrapping_*`. Signed overflow is out of domain. Tests run with overflow checks on, which catches a forgotten `wrapping_*`.
- **R4 Conversions.** Float to int goes through `cxx::cast`, which reproduces GCC's `cvttsd2si` code, including out-of-range inputs. Int to float uses `as`; both round to nearest.
- **R5 libm.**
  - Exact functions (`sqrt`, `floor`, `ceil`, `trunc`, `fabs`, `copysign`, `fmod`, `frexp`, `ldexp`) are implemented in Rust and checked against glibc.
  - Transcendental functions (`log`, `exp`, `pow`, `log2`, `log10`, …; 26 call sites) are called through FFI to the libm that the reference uses, never through Rust's versions.
- **R6 Order effects.** Containers and algorithms whose order is observable are ported exactly: `HighsHashTable`, `HighsHashTree`, `HighsSort`, pdqsort, `HighsRbTree`, `HighsSplay`. For standard-library algorithms where ties matter, each call site is audited. Call sites with a total order need no special treatment. Where the result depends on libstdc++'s internal algorithm, a clean-room implementation is written from the algorithm's documented behaviour and checked against the oracle. libstdc++ source (GPL-3) is not translated.
- **R7 Byte images.** HiGHS hashes objects with `memcpy`. The Rust `HighsHashable` trait writes exactly the bytes of the C++ object on the reference platform, including libstdc++'s reversed tuple layout. Types with padding are rejected at compile time.
- **R8 Aliasing.** Where C++ passes possibly aliasing references (for example `x += x`), the port's copy semantics are checked against the C++ semantics in the gate.
- **R9 Formatting.** Text that HiGHS formats with `printf` or iostreams is formatted by libc `snprintf` through FFI with the same format string, so the bytes are identical. Rust's `format!` is never used for HiGHS output.
- **R10 Debug code.** The reference is built with `NDEBUG`, so its `assert`s do nothing. An `assert` becomes `debug_assert!` only when it is an invariant of the code. An assert that input can violate (a file, an option, a model) is kept as a comment and not checked, because the original simply carries on there (found in Phase 4: five such asserts in `HMpsFF`). HiGHS's own debug checks (`HighsDebug*`, the `highs_debug_level` option) are ported, because users can switch them on.
- **R11 Threads.** Phases 2–14 use the serial semantics of `highs::parallel` and gate with `threads = 1`. With one thread, `for_each` runs its chunks in ascending order. `spawn` does not run its task inline: the task waits until the matching `sync`, which runs the most recently spawned task first (found in 7d). The work-stealing executor is Phase 15.
- **R12 Time.** Every decision that reads a clock is listed (37 `std::chrono` sites plus `HighsTimer` reads). Trace gates use a deterministic virtual clock in both the traced reference and the port.
- **R13 `unsafe`.** Allowed only for FFI, and later for documented performance work behind a passing gate.

## 4. How a layer is verified

1. **Differential unit tests.** Random and edge-case inputs for every public function of the layer, with outputs compared exactly (§1). Generators cover the special values: NaN payloads, ±0, subnormals, infinities, conversion boundaries.
2. **Operation programs.** Random sequences of operations on a small state (registers, a container, a generator) run by the same interpreter in C++ and in Rust, comparing the observable state after every step. This catches state carried between calls: unnormalised `HighsCDouble` words, hash-table slot layout, generator state.
3. **Trace equality** (Phase 7 on). Records are compared per iteration until the first divergence. A record holds, for example, the pivot row and column, step, objective, primal and dual infeasibility, node id and bound changes. The report names the iteration and the first field that differs.
4. **End-to-end runs** compare status, objective bits, solution vectors, iteration and node counts, logs and written files. The instance sets are:
   - `check/instances` (111 files)
   - Netlib
   - the 59-model MIPLIB 2017 panel already used for LP-IP-craft
   - the QP instances in `check/`
5. **The upstream test suite** (`check/*.cpp`, 63 files, 34.7k lines of Catch2 tests) runs against the port through a C-API-compatible `cdylib` in Phase 15. This is an independent behavioural check.
6. **Teeth.** Every gate has a mutation check (`tools/mutants.py`): one-spot changes to the port that the gate must reject. Some mutants are known to be behaviour-preserving; they are marked equivalent and document the limits of what is observable.
7. **Coverage.** Both `HighsInt` widths are tested, in debug and release builds of the port.

`tools/gate.sh [scale]` runs a phase's full gate.

## 5. Layers and phases

**What the dependency graph shows.** `tools/include_graph.py` and `tools/layers.py` analyse the `#include` graph of 491 files (`docs/inventory/`).

- The leaves are clean: about 30k lines sit in eight acyclic levels (`util`, `parallel`, `basiclu`, parts of `qpsolver` and `pdlp`).
- Above them is a single cycle of 142 units and 119k lines. It contains `Highs`, `lp_data`, `simplex`, `mip`, `presolve`, most of `ipm`, `qpsolver`, `pdlp` and `io`.

The cycle comes from headers that bundle data with algorithms: for example, `HighsLpUtils.h` reaches the `Highs` class. Rust modules in one crate may depend on each other, so the cycle does not block compilation. The phases break it by function rather than by include order: data and options first, then algorithms bottom up, then the drivers that tie them together.

| Phase | Scope (upstream) | C++ lines | Gate |
|---|---|---:|---|
| **1 ✅** | Oracle and reference builds; `HighsInt`, `HighsType`, `HighsCDouble`, `HighsHashHelpers` (first part of `HighsHash.h`), `HighsRandom`, `HighsIntegers`; `cxx` semantics (`frexp`, `ldexp`, casts, `std::min`/`max`) | 1.7k | ≥10⁸ differential cases per width; operation programs; mutation check |
| **2 ✅** | Containers, sorting, utilities: `HighsHashTable` (rest of `HighsHash.h`), `HSet`, `HighsDisjointSets`, `HighsDataStack`, `HighsSplay`, `HighsRbTree`, `HighsSort` + `extern/pdqsort`, `HighsMatrixSlice`, `HighsSparseVectorSum`, `HighsLinearSumBounds`, `HighsTimer` (virtual clock), `stringutil`, memory helpers. Moved: `HighsHashTree` → 9, `HighsUtils` → 3, `HighsUndoStack` → 8, `HighsAvailableMemory` → 14, `HighsDynamicLibrary` → 15 | 8.1k | Operation programs on every container, comparing iteration order and internal layout after each step; sort permutations with many ties |
| **3 ✅** | Data model, options, logging: `HConst`, `HStruct`, `HighsStatus`, `HighsOptions`, `HighsInfo`, `HighsLp`, `HighsModel`, `HighsHessian`, `HighsSparseMatrix`, `HVector`, `HighsMatrixUtils`, `io/HighsIO`; `cxx::printf` | 11.8k | Option tables identical (names, defaults, bounds, help text); option files parse and write byte-identically; matrix operations bitwise; log lines byte-identical |
| **4 ✅** | Readers and writers: `HMpsFF`, `HMPSIO` (free and fixed MPS), the LP reader, writers, `HighsMatrixPic`, compressed input (`zstr`) | 6.4k | Every model in `check/instances`, Netlib and the MIPLIB panel reads into a bit-identical model; written files byte-identical; same errors and warnings on malformed input |
| **5 ✅** | LP and model utilities: `HighsLpUtils` (assess, scale, …), `HighsModelUtils`, `HighsSolution` (KKT errors and the like), debug helpers, `HighsRanging`; the rest of Phase 3's data model. Moved: `getRangingData`, `formSimplexLpBasisAndFactor`, `accommodateAlienBasis`, `debugHighsLpSolution` → 7; `ipxSolutionToHighsSolution`, `ipxBasicSolutionToHighsBasicSolution` → 10 | 10.1k | Every function through shims on all instance models |
| **6 ✅** | Basis factorisation: `HFactor` (build, `ftran`/`btran`, all update types), `HSimplexNla` (scaling, product form, freeze) | 5.7k | Same pivot sequence; L and U arrays bitwise; solves and updates bitwise on random right-hand sides and on bases of the instance models. Bases from simplex traces are covered by Phase 7's trace gate |
| **7 ✅** | Simplex: `HEkk`, dual (`RHS`, `Row`, PAMI), primal, `HSimplex`, analysis and report. Moved in: `HighsCallback` (from 8) | 20.2k | Per-iteration trace equality on all LP instances for every serial strategy; final solution bitwise |
| **8 ✅** | LP driver: `Highs` class, `HighsSolve`, `HighsInterface` (model changes), callbacks, IIS, solver selection, `highs::parallel` with serial semantics, `app/RunHighs` | 21.0k | `highs` CLI on the LP set: logs with times masked, status and solution files identical; scripted model-modification sequences identical |
| 9 ◐ | Presolve and postsolve: `HPresolve` and all its rules, `HighsPostsolveStack`, `ICrash` | 18.0k | Same reduction sequence; reduced model bitwise; postsolve bitwise on LP and MIP instances |
| 10 ◐ | IPX and crossover: `ipx`, `basiclu`, `IpxWrapper` | 23.0k | IPM iteration trace and crossover identical |
| 11 ◐ | MIP: domain, cliques, implications, cuts and separators, heuristics, search, node queue, pseudocosts, conflicts, feasibility jump; `HighsSymmetry` | 34.2k | Node-level trace identical with `threads = 1` on the MIPs in `check/` and the MIPLIB panel; final results identical |
| 12 | QP: `qpsolver` (QUASS) | 5.1k | Iteration trace |
| 13 | PDLP on CPU: cuPDLP-C, HiPDLP | 13.2k | Iteration trace |
| 14 | HiPO and its dependencies: AMD, METIS, RCM, QDLDL, the BLAS routines HiPO calls | 27.3k | Iteration trace. BLAS results must follow the reference BLAS summation order, so the used routines are ported, not linked. |
| 15 | Threads and interfaces: work-stealing executor, C API (ABI-compatible `cdylib`), Python bindings, CLI option parsing (CLI11's behaviour, not its code) | 16.2k | Upstream `check/` suite passes against the Rust `cdylib`; results equal across thread counts wherever the reference's are |

**Order.** Phases 1–8 were sequential. The plan of 7 December then had four parallel tracks (9 → 11, 10, 12, 13). Two dependencies found since change that (9 December, details in [docs/completion-plan.md](docs/completion-plan.md)):

- The MIP root computes an analytic centre with IPX (`HighsMipSolverData::startAnalyticCenterComputation`), so IPX without crossover (10a, 10b) comes before the MIP root.
- The MIP rules of presolve (probing, cliques, enumeration, variable-bound aggregation) need the MIP's domain, clique table and implications, so Phase 9 splits into an LP part (9a) and a MIP part (9b) after the MIP data structures (11a).

The critical path is 9a → 10a, 10b and 11a (in any order) → 9b → 11b → 11c → 11d → 11e. Crossover (10c), ICrash (9c), QP (12) and PDLP (13) are off that path.

Phase 14 is optional (see §9) and Phase 15 closes the project. Line counts come from `tools/phase_buckets.py` (`docs/inventory/phase_lines.txt`). ✅ = gate met; ◐ = partly done, with the state per stage in [docs/completion-plan.md](docs/completion-plan.md) §2.

## 6. Phase 1 (executed 7 December 2026)

**Scope.**

- `HighsInt.h`, `HighsType.h` (integer widths behind the cargo feature `highsint64`)
- `HighsCDouble.h` (all operators, comparisons and friend functions)
- `HighsHash.h` up to `HighsVectorEqual`: constants, `log2i`, `popcnt`, arithmetic mod 2⁶¹−1 and 2³¹−1, `pair_hash`, the `sparse_*combine` family, `vector_hash`, `hash<T>` for every size class, `double_hash_code`
- `HighsHash.cpp`
- `HighsRandom.h`
- `HighsIntegers.h`
- The C runtime semantics these depend on, in the `cxx` module

**Deliverables.**

- The `highs-rust` crate.
- The `highs-oracle` crate: shims, `build.rs` with the commit check, generators, and 17 gate tests.
- `tools/` with the reference build, inventory, mutation check and gate scripts.

**Gate (met).**

- All tests pass for int32 and int64 at 10× scale: about 308 million cases per width.
- All 13 killing mutants are caught, and the 2 equivalent mutants pass.

Details are in [docs/logs/phase1.md](docs/logs/phase1.md).

## 6a. Phases 2–6 (executed 7 December 2026)

Details, findings and sign-off are in [docs/logs/phases2-4.md](docs/logs/phases2-4.md) (Phases 2–4), [docs/logs/phase5.md](docs/logs/phase5.md) (Phase 5) and [docs/logs/phase6.md](docs/logs/phase6.md) (Phase 6).

- **Phase 2 ✅.** Every container and sort, gated in both widths at 10× scale (about 24.6 million steps per width); 16 mutants killed, 1 equivalent.
- **Phase 3 ✅.** Options (167 records, generated from the reference), logging, status and the HighsIO strings are gated, and so are the `HighsSparseMatrix` format layer and the data parts of `HighsLp`, `HighsHessian`, `HighsModel`, `HStruct` and `HighsUtils` that the readers use. The rest moved to Phase 5, where it is ported and gated: `HighsInfo`, `HVector`, the matrix and Hessian utilities, and the algorithmic methods of `HighsLp`, `HighsSparseMatrix`, `HighsHessian` and `HighsModel`.
- **Phase 4 ✅.** Everything is gated against four reference variants (int32, int64, and both with `ZLIB=ON`): both MPS readers (fixed format inside its domain, H21), the MPS writer, the LP reader and writer, the `Filereader` dispatch, `HighsMatrixPic`, and compressed input through zstr (inflation by FFI to the system zlib). Coverage: every instance, fuzzed MPS and LP files, deterministic edge files, and byte-identical writes. All 36 Phase 4 mutants are killed and its 2 equivalent mutants survive; the documented gap from Phase 3 (G1) is closed by the Phase 5 LP gate. The H23 crash report is drafted in `docs/upstream/`.
- **Phase 5 ✅ (7 December 2026).** Details are in [docs/logs/phase5.md](docs/logs/phase5.md).
  - Ported: the data model; `HighsLpUtils`; `HighsSolution`, `HighsSolutionDebug` and `HighsDebug`; `HighsModelUtils`; `HighsRanging`.
  - Moved: the functions that take a solver object go to Phases 7 and 10.
  - Verification: every gate is identical at 10× in both widths, and the LP, stream and solution gates also at 50×. Of 143 mutants (P5-M1 to P5-M147, four ids unused), 139 are killed and 4 are equivalent.
  - Upstream: the gates found three bugs, all drafted for upstream in `docs/upstream/`: a crash (H37) and a hang (H35) in HiGHS's solution-file reader, and a crash or garbage names in `passModel` with a rowwise matrix (H38).
- **Phase 6 ✅ (7 December 2026).** Details are in [docs/logs/phase6.md](docs/logs/phase6.md).
  - Ported: `HFactor` with all its files (build, kernel, solves, the four update methods, refactorisation, extension, reports, debug); `HSimplexNla` with its debug, freeze and product-form files; `SimplexBasis`.
  - Verification: program gates on the factor and on `HSimplexNla` compare every member after every operation, plus final-state gates on the 104 instance models and fixed edge cases. All are identical at 10× in both widths (about 8 GiB of dumps per width), and the two operation-program gates also at 50×. All 122 mutants (P6-M1 to P6-M122) are killed.
  - Found: no new upstream bugs, but several preconditions that HiGHS only asserts (H40, H41, H43), members without initialisers (H42) and text that depends on memory (H39). The gate also found a Phase 5 port bug in `HVector::pack`, which is fixed.
- **Phase 7 ✅ (7 and 8 December 2026).** Details are in [docs/logs/phase7.md](docs/logs/phase7.md). All of `highs/simplex` is ported and identical to the reference in both widths; of 426 mutants, 407 are killed, 13 are equivalent and 6 are not reached. Six stages:
  - 7a ✅: the foundations (constants, structs, timer clocks, `HighsSimplexAnalysis`, `HSimplex`, `HSimplexReport`). Identical at 10× in both widths; 40/40 mutants killed.
  - 7b ✅: `HEkk` (all of `HEkk.cpp` except the solver calls), `HEkkControl`, `HEkkInterface` and `HighsCallback`. Identical in both widths at 10× (the program gate also at 50×); of 115 mutants, 111 are killed and 4 are equivalent. Found two port bugs (debug-report arguments) and the preconditions recorded as H44.
  - 7c ✅: the debug code (`HEkkDebug`, `HSimplexDebug`). Identical in both widths at 10× and the program gates at 50×, now at debug levels 0–3; 59/59 mutants killed, and all 210 killable Phase 7 mutants in the full rerun. Found H45 (`int` arguments for `%ld`, extended per call site) and H46 (`reportVector` over-read), both in debug-only code (draft in `docs/upstream/`), and further H44 preconditions.
  - 7d ✅: the dual simplex (`HEkkDualRHS`, `HEkkDualRow`, `HEkkDual`, PAMI) and `HEkk::solve`, traced per iteration. Identical in both widths at 10× and 50× (57,000 accepted solves at 50×, and the instance models); the primal simplex is a stub that rejects. Found H47 (members without initialisers), H48 (endless loops in PAMI and CHUZC) and H49 (a PAMI rollback that corrupts the basis and heap), drafted in `docs/upstream/`.
  - 7e ✅: the primal simplex (`HEkkPrimal`, written by an Opus agent from a brief, as all code from here on). Identical in both widths at 10× and 50× (60,700 accepted solves at 50×, 20,800 of them with the primal strategy); of 69 mutants, 66 are killed, one is equivalent and two are unreached. No port bug in earlier stages. Found H50 (a costly debug check forced on in release builds) and more of H47 (members without initialisers, now also for nested solvers).
  - 7f ✅: `solveLpSimplex` (`HApp.h`), `HighsLpSolverObject`, `HighsProfiling` and the functions moved from Phase 5 (`getRangingData`, `formSimplexLpBasisAndFactor`, `accommodateAlienBasis`, `debugHighsLpSolution`), gated as program 5 on a solver object. Identical in both widths at 10× and 50× (36,000 accepted solves at 50×, and 8,400 on the 40 instance LPs). Found a 7b port bug (`moveLp` must leave the moved-from LP's scalars) and H51 to H56 in the dualize, unscaling, ranging and alien-basis paths, three of which crash the reference. Of 73 mutants, 67 are killed and 6 are equivalent. The closing rerun of the 7d and 7e mutants found two that the newer generator no longer killed; a new edge test kills them and one that was unreached.

  The solvers are gated per iteration through the simplex-interrupt callback (§2).
- **Oracle from Phase 3 on:** the shims call the reference library `libhighs.so` itself, which exports its C++ symbols, instead of recompiling upstream sources.

## 6b. Phase 8: stage plan (8 December 2026)

Phase 8 is the LP driver: 35 files, 21.0k lines. The `Highs` class also drives presolve, IPX, PDLP, MIP and QP, which are later phases. Until their phase, each such call is a stub that calls `cxx::ub::not_ported` (a rejection inside a gate, a panic outside), as the primal simplex was in 7d. So the Phase 8 gates run LPs with `presolve = off` and a simplex solver; every other path is rejected and counted.

| Stage | Scope (upstream) | C++ lines | Gate |
|---|---|---:|---|
| 8a | Below the class: `HighsSolve.cpp` (`solveLp`, `solveUnconstrainedLp`, the objective and bound scaling assessment), `HighsLpSolverObject`, `HighsSolverSelect` with its models and LP features, `highs::parallel` with serial semantics as one module (R11) | 4.6k | Shims on `solveLp` with a solver object on random LPs and the instance models; the LP features and the selected solver on every instance |
| 8b | The `Highs` class without solving: construction, options, info and run data, `passModel` in all forms, the Hessian and names, `readModel`/`writeModel`, basis and solution files, the clear and invalidate functions, the getters, the status strings, log files, the deprecated methods | about 4.5k | Operation programs on the public API: after every call the status, the log and everything the getters return |
| 8c | `Highs::run` for an LP without presolve: `optimizeModel` and its pre-checks and modifications, `lpSetup` to `lpFinish`, `callSolveLp`, `returnFromOptimizeModel`, `returnFromHighs`, the statistics and timing reports, `setBasis`, `setSolution`, callbacks, user scaling, infinite costs | about 3.5k | The same programs with runs: logs with times masked, model status, info, solution and basis after each run; warm and hot starts; limits and interrupts |
| 8d | Model changes (`HighsInterface.cpp`, first half): add, delete, change, scale and get for columns, rows and coefficients; the basis maintenance after a change | about 2.9k | Scripted modification sequences with runs in between, on random LPs and the instance models |
| 8e | Basis and analysis API: basic variables, basis inverse rows and columns, basis solves, reduced rows and columns, `getKappa`, the dual and primal rays, ranging, the standard form LP, the fixed LP, IIS (`HighsIis`, the elasticity filter, feasibility relaxation), ill-conditioning, multi-objective optimisation | about 4.5k | Programs that call these after runs on feasible, infeasible and unbounded LPs |
| 8f | `app/RunHighs` with an options file and the model file (CLI11's parsing stays in Phase 15), `HighsExternalApi` as a stub | about 1.0k | The `highs` CLI on the LP set with `presolve = off`: logs with times masked, solution and basis files identical. This is the Phase 8 sign-off |

**Stubs that later phases replace:** presolve and postsolve and ICrash (9), IPX and crossover (10), the MIP solver (11), QP (12), PDLP (13), HiPO (14), more than one thread and the C API (15). After Phase 9 the Phase 8 gates run again with presolve on.

**Order.** 8a to 8f are sequential. 8a starts when stage 7f has passed, because `solveLp` calls `solveLpSimplex`.

**Status (9 December 2026): Phase 8 ✅.** All six stages are ported, identical to the reference in both widths, and mutation-checked.
- **Gates:** the whole gate at 1× (131 tests), Phase 8 and the command-line gate at 10×, and the four program gates at 50× (7,500 object programs and 15,000 each of the run, change and analysis programs).
- **Mutants:** 738 for Phase 8: 685 killed, 32 equivalent (each with its argument), 21 unreached (they need a later phase or a state that no call sequence builds). By stage: 8a 89, 8b 154, 8c 150, 8d 128, 8e 171, 8f 46.
- **Found on the way:** eight port bugs (six in Phases 3 to 5, the cloned "moved" LP, the command-line exit code after a note) and the upstream hazards H50 to H72, nine of them with a reproducer through the public interface.
- **The crate `highs-cli`** builds the `highs` program for LPs with `presolve = off` and `threads = 1`.
- Details and the sign-off are in [docs/logs/phase8.md](docs/logs/phase8.md).

## 7. Repository layout

```
highs-rust/
  README.md  PLAN.md  CHANGELOG.md  LICENSE  upstream.lock
  upstream/HiGHS/            pinned upstream clone (the original; git-ignored)
  reference/                 C++ reference builds (generated, git-ignored)
  crates/highs-rust/         the port; src/ mirrors highs/ (util/, io/, lp_data/, simplex/, presolve/, ipm/, mip/, ...)
    src/cxx/                 C/C++ runtime semantics (math, casts, printf, C parsing, heap and partition)
    src/ext/                 ports of extern/ code (pdqsort)
    src/embed.rs             guarded calls for embedding (port-only)
    examples/                solve_lp.rs
  crates/highs-cli/          the highs program (app/RunHighs.cpp)
  crates/highs-oracle/       shims (C++), FFI, generators, differential tests per phase
  tools/                     build_reference.sh, gate.sh, mutants.py, inventory scripts
  docs/                      completion plan, embedding guide, logs/, checkpoints/, performance/, upstream/, inventory/
  .github/workflows/ci.yml   library, CLI and docs; the gate at 1x in both widths (10x nightly)
```

## 8. Hazard register

These are behaviours of the original that a straightforward port would get wrong. Each phase adds the ones it finds.

| # | Hazard | Where | Handling |
|---|---|---|---|
| H1 | libstdc++ stores `std::tuple` elements in reverse order; HiGHS hashes tuples with `memcpy` | `HighsSymmetry` graph triplets, `HighsMachineSchedSeparator` | `CxxTuple3` writes last to first; checked against the oracle (Phase 1) |
| H2 | Padding bytes of hashed structs are indeterminate | any `HighsHashTable` key with padding | Rejected at compile time; each key type is audited |
| H3 | Tie order of `std::sort` (8 sites), heap operations (4), `priority_queue` (3), `nth_element` (1), `partial_sort` (1) | various | Per-site audit; clean-room implementation where ties matter |
| H4 | pdqsort is unstable (97 uses) | everywhere | Exact port of `extern/pdqsort` (zlib licence, marked as altered) in Phase 2 |
| H5 | `unordered_map`/`unordered_set` iteration order (21 uses) | various | Per-site audit; where iteration is observable, reproduce libstdc++'s bucket order |
| H6 | Transcendental libm results differ between libms | 26 sites | FFI to the reference libm (R5) |
| H7 | Out-of-range float-to-int conversion is undefined | `HighsIntegers`, hashing, … | `cxx::cast` reproduces `cvttsd2si` (Phase 1) |
| H8 | FMA contraction | all floating point | The reference uses `-ffp-contract=off`; Rust never contracts; `mul_add` is banned |
| H9 | `HighsCDouble` compound assignment takes a reference, so `x += x` aliases | `HighsCDouble` | Checked in Phase 1: all four self-assignments equal Rust's copy semantics |
| H10 | Decisions that read the clock | 37 `std::chrono` sites, `HighsTimer` | Virtual clock in trace gates. The simplex user log decides whether to print by wall time; gates set `timeless_log`, which replaces the clock with a counter (Phase 7) |
| H11 | Thread scheduling | 66 parallel sites | Serial semantics until Phase 15 |
| H12 | `printf` formatting of doubles in logs and files | `io`, `lp_data` | libc `snprintf` through FFI |
| H13 | `std::minmax_element` returns the first minimum and the last maximum; NaN breaks the guarantee | `HighsIntegers::integralScale` | Standard semantics; inputs with NaN are out of domain (Phase 1) |
| H14 | Reads of uninitialised memory (for example the default `HighsCDouble` constructor) | to be found | Run the reference under Valgrind/MSan where the port needs a defined value |
| H15 | `HighsRandom::drawUniform` skips output function 8 | `HighsRandom` | Reproduced (Phase 1); the mutation check confirms the gate sees it |
| H16 | `vector_hash` reuses its 8-byte buffer, so a short last word carries stale bytes of the previous word | `HighsHashHelpers` | Reproduced (Phase 1) |
| H17 | NaN payload and sign are not fixed by either compiler | all floating point | NaN compared as a class (§1); differences counted. From Phase 5 this includes printed NaNs (`nan`/`-nan` from `%g`, with their padding), which first showed in a solution file |
| H18 | `frexp` of zero, infinity or NaN: glibc returns `x + x` and exponent 0 | `double_hash_code`, `integralScale` | Reproduced (Phase 1) |
| H19 | `HighsHashTable`'s copy constructor and `erase` are undefined for entries that are not trivially copyable (double free with `std::vector` keys) | `HighsModkSeparator.cpp` (vector-key table) | Gate keeps such tables to insert, lookup, clear and reset; check the one real use in Phase 11 (Phase 2) |
| H20 | The `solver=hipo` message without HiPO includes the extras library's load status, which depends on paths | `HighsOptions` | Status compared, that message not (Phase 3) |
| H21 | The fixed-format MPS reader reads from a 128-byte line buffer that is never cleared and starts uninitialised (data lines of padded length 40–48 read stale bytes), scans for `MARKER` from the index given by a character value, and loops forever on a long line starting with NUL | `HMPSIO.cpp` `load_mpsLine` | Port starts from a zeroed buffer; the gate checks only files where no stale byte is read (`fixed_in_domain`): no NUL, DEL or non-ASCII byte, padded data lines ≤ 39 or ≥ 49 characters, `'MARKER` lines with their closing quote. 76 of 93 instances qualify (Phase 4) |
| H22 | `assert`s that input can violate are no-ops in the reference (`NDEBUG`) | `HMpsFF` (5 sites), `writeModelAsMps`, likely elsewhere | R10: kept as comments, not checked (Phase 4) |
| H23 | Four `readMps` messages pass the `std::array` line buffer itself to `%s`, so the reference prints whatever pointer is in the next argument register or **crashes** (seen in gdb: `strlen` in `highsLogUser`); the RHS variant is logged at Info level | `HMPSIO.cpp` `readMps` | Port prints the line; the gate reads such files with output off on both sides (model and status still compared). Report upstream (Phase 4) |
| H24 | `writeMps`'s `noCostZeroColumn` reads `q_value[q_start[c]]` one past the end for a trailing zero-cost, empty column without Hessian entries | `HMPSIO.cpp` `writeMps` | Port reads 0; the gate skips such models (Phase 4) |
| H25 | `FilereaderLp::linelength` has no initialiser; HiGHS value-initialises its writers (`new FilereaderLp()`), a stack-allocated one would start from an indeterminate value | `FilereaderLp` | Port starts from 0 (Phase 4) |
| H26 | With zlib, the fixed-format MPS reader hangs on corrupt compressed input: `zstr::ifstream::open` drops the exception mask, and `load_mpsLine` keeps clearing the bad stream (confirmed: still running after 15 s) | `HMPSIO.cpp` with `zstr` | Port panics there; corrupt compressed input is outside the fixed-format reader's domain (Phase 4) |
| H27 | `HighsScatterData` has no initialisers; `printScatterData` prints the regression coefficients before any regression has set them | `HighsUtils` | Gates value-initialise; the port's fields start at zero (Phase 5) |
| H28 | `%d` receives `HighsInt` arguments (`assessIndexBounds`, integer `analyseVectorValues`): a 64-bit build prints the low 32 bits | `HighsSparseMatrix.cpp`, `HighsUtils.cpp` | Port passes `as i32` where the original passes an uncast `HighsInt` to `%d` (Phase 5) |
| H29 | `legalMatrixDimensions` reads `start[num_vec]` for a negative `num_vec` (`start[-1]`) | `HighsMatrixUtils.cpp` | Out of domain: `num_vec >= 0` (Phase 5) |
| H30 | `HessianOracle::hasProductCall` passes one variable as both `x_value` and `hessian_x_value` | `HighsHessian.cpp` | Port passes two copies; an oracle that writes its result before reading its input would differ (Phase 5) |
| H31 | `HighsRunDataStruct::valid` has no initialiser and `HighsRunData` has a user-provided constructor, so it is indeterminate even when value-initialised | `HighsRunData.h` | Gate sets it; the port starts it false (Phase 5) |
| H32 | `debugNoInfo` compares each value with itself, not with the invalidated info, so its report prints only for NaN | `HighsInfoDebug.cpp` | Port does the same (Phase 5) |
| H33 | `assessLp`'s final `assert(trimDimensions(...) == kOk)` is compiled out, so the release build does not trim the matrix | `HighsLpUtils.cpp` | Port does not trim (Phase 5) |
| H34 | `assessLp` passes `names.data()` as "names or null"; an empty vector that kept its buffer after `clear()` gives a non-null pointer, and names past the end are read | `HighsLpUtils.cpp` | Port treats empty as null; the gate gives fresh empty vectors (Phase 5). Reached through the public API in 8d: after all rows or columns of a named model are deleted, `assessBounds` prints a stale name from the emptied vector's buffer |
| H35 | `readSolutionFile`/`readBasisStream` read unassigned variables, write through file-controlled indices without range checks, negate `INT_MIN`, and loop forever on a failed MIPLIB stream or after an `Objective_bound` line at the end of the file (confirmed hang) | `HighsLpUtils.cpp` | Port uses zero or skips, notes it with `cxx::ub`, and ends the loops; gates leave such inputs out. The hang is drafted for upstream in `docs/upstream/` (Phase 5) |
| H36 | `HighsBasisStatus` is a `uint8_t` enum: any status survives modulo 256; the port's enum holds 0–4 | `HStruct.h`, `readBasisStream` | Port wraps modulo 256 and notes values 5–255 (stored as `Nonbasic`); gates leave them out (Phase 5) |
| H37 | `std::stoi` in the solution-file helpers throws on tokens such as the empty string left by a failed `>>` (a trailing space or CRLF in a sparse line): HiGHS terminates | `HighsLpUtils.cpp` | Port panics with `CxxException`; gates leave such files out. Upstream issue drafted in `docs/upstream/` (Phase 5) |
| H38 | `HighsSparseMatrix::assess` passes the names in colwise order whatever the format: for a rowwise matrix, `assessMatrix` gives rows the names of columns and columns those of rows, and when the dimensions differ it reads past the shorter name vector. `passModel` assesses before `ensureColwise`, so a rowwise model with a duplicate or illegal entry segfaults, aborts or prints garbage names | `HighsSparseMatrix.cpp`, `HighsMatrixUtils.cpp` | Port keeps the swap; a read past the end is a `ub` note. Mutant P5-M147 (the swap "fixed") is killed. Upstream draft: `docs/upstream/H38-assessMatrix-rowwise-names-swapped.md` |
| H39 | `HFactor::reportLu` prints `std::vector` capacities (libstdc++ growth policy and history); `debugCheckData` prints matrix addresses with `%p` | `HFactorUtils.cpp`, `HSimplexNlaDebug.cpp` | Gate masks both; the port prints its own (Phase 6) |
| H40 | `updateMPF` reads `u_start[num_row]`, which no update writes; its value depends on history (`setInvert`) | `HFactor.cpp` | `cxx::ub` note; gates leave it out (Phase 6) |
| H41 | Writes outside an `HVector`'s index array: `index[-1]` for a dense RHS (count −1) on the PF and APF paths, and overflow through explicit zero entries | `solveMatrixT`, `btranPF`, `ProductFormUpdate` | `cxx::ub` notes (Phase 6) |
| H42 | Members without initialisers: `RefactorInfo::build_synthetic_tick`; `HFactor`'s `num_active_nz_`, time bounds, `inv_num_row`, `rhs_` scalars; `HSimplexNla`'s `report_`, `build_synthetic_tick_`; `ProductFormUpdate`'s `num_row_`, `update_count_`; `SimplexBasis::hash` | `HFactor.h`, `HSimplexNla.h`, `SimplexStruct.h` | Port starts them at zero or false; the shim zeroes them (Phase 6) |
| H43 | `HFactor` preconditions are only asserted: a basic variable outside the matrix (also left by a build with excess basic variables), or `build` after `addRows` (work arrays still sized at set-up), writes outside arrays, and so does `rebuild` when a pivot row is not in its column; the `HFactorDebug` reports read past their vectors when `num_basic < num_row`; `HSimplexNla::invert` after `clear()` dereferences a null analysis pointer | `HFactor.cpp`, `HFactorDebug.cpp`, `HSimplexNla.cpp` | `cxx::ub` notes; the port takes the clock as an argument, so it has no null analysis (Phase 6) |
| H44 | `HEkk` preconditions only asserted or left to the caller: the NLA's pointers are null after `HSimplexNla::clear()` (in `initialiseEkk`, `clear`) until a set-up or `setPointers`; the factor's matrix and basis pointers dangle after `moveLp` or `getScaledAMatrixPointer` move the buffers; refactor information survives `HFactor::setup`; `dualize` keeps `has_invert` and does not flip the scale factors; `updateMatrix` needs the row-wise partition of the current basis; the cost perturbation divides by `num_col`; `returnFromSolve`'s user log needs a set-up analysis; `chooseSimplexStrategyThreads` needs the scheduler; refactor information in use for another basis (after `invalidateBasis`, `initialiseForSolve`) restores the old basic variables under the new flags; the debug reporting statics are read only after an earlier save, and `timeReporting(1)` needs the analysis clocks | `HEkk.cpp`, `HSimplexNla.cpp`, `HApp.h` | Gates stay inside the domain (the generator carries the preconditions); the port has no pointers, so only the original misbehaves outside it (Phase 7b; the generator also rejects operations that leave a consistent basis inconsistent, 7c) |
| H45 | An `int` (a promoted `int8_t` or `bool`) passed for `HIGHSINT_FORMAT`: in 64-bit builds `%ld` reads the whole argument slot, whose upper half depends on how GCC loaded the byte at that call site (`movsbl`: −1 prints 4294967295; `movsbq`: −1) | `HEkkDebug.cpp` (`debugSimplex`, `debugOneNonbasicMoveVsWorkArraysOk`, `debugNonbasicFreeColumnSet`, `debugOkForSolve`) | Port passes the value as the reference build's disassembly shows per site (`tools/argext.py`, `int_for_highsint_format`); draft upstream report (Phase 7c) |
| H46 | `HSimplexNla::reportVector` analyses `num_row_` values of a vector of `num_index` (> 25) entries: the proof report of `proofOfPrimalInfeasibility` reads past it | `HSimplexNla.cpp` | `cxx::ub` note; the report runs only under `debug_iteration_report_`, which is off in release builds; draft upstream report (Phase 7c) |
| H47 | `HEkkDual` members without initialisers read before they are set: `dualInfeasCount` picks the phase of a near-optimal, dual feasible start that is not forced to phase 2; the first rebuild report copies the pivot data into the analysis. In the release build the `HEkkDual` of `HEkk::solve` shares its stack slot with a `std::stringstream` | `HEkkDual.h`, `HEkkDual.cpp` | Port starts them at zero; the shim zeroes the stack below its frame before each solve; draft upstream report (Phase 7d). Extended in 7e and 7f: `HEkkPrimal` has nine such members; a solver built inside another solver's `solve` (the cleanup calls), and every solver under `solveLpSimplex`, sits in a frame earlier calls have written, so the port tracks which members are set (`h47` bits, `solve_frame_indeterminate_`) and the generator rejects solves whose compared output would hold unset ones. Extended in 8d: PAMI's `multi_chooseAgain` is read before it is set when the first major iteration of a solve finds factor updates (a hot start); the value decides whether rows are chosen, and the reference hung on it in a gate run; the port tracks the member and notes the read |
| H48 | Loops the original never leaves: PAMI's `majorChooseRow` ignores rows made taboo by a failed infeasibility proof, so the proof fails again forever; `HEkkDualRow::chooseFinal`'s large-step pass at a NaN dual or step | `HEkkDualMulti.cpp`, `HEkkDualRow.cpp` | Port-only guards (passes without a new iteration, PAMI choice passes, a pass at an infinite step) call `cxx::ub::endless`: the generator rejects; draft upstream report (Phase 7d) |
| H49 | PAMI's `majorChooseRow` returns early (no candidate rows) without resetting `multi_nFinish` and the old choices: a stale minor iteration follows, and a rollback then undoes committed basis changes; `HighsSparseMatrix::update` walks past a row (the reference crashes) | `HEkkDualMulti.cpp` | Port panics on the index; the generator rejects; draft upstream report (Phase 7d) |
| H50 | `debugPrimalSteepestEdgeWeights(message)` has a development constant left on: the costly weight check runs at every debug level in release builds, so each primal steepest edge update draws random numbers, runs up to ten extra FTRANs (which change the recorded density) and may print to standard output; its draw loop never ends without a nonbasic variable | `HEkkPrimal.cpp:2891` | Port does the same; `cxx::ub::endless` guard on the loop (never fired); draft upstream report (Phase 7e) |
| H51 | `HEkk::undualize` clears `has_invert` and `has_nla` but keeps `has_fresh_invert` and `has_dual_steepest_edge_weights`: the primal solve skips the factorisation (`computeFactor` returns on a fresh invert) and uses the dual LP's factor and edge weights, past their ends when the dimensions differ (the reference aborts on heap corruption) | `HEkk.cpp` (`undualize`, `computeFactor`) | `cxx::ub` notes when the sizes differ; the generator rejects; draft upstream report (Phase 7f) |
| H52 | With scaling, the direct unscaled-solution strategy and a dualized solve, `solveLpSimplex` moves the dual LP back as the incumbent and unscales it with the primal's scale factors | `HApp.h:357` | `cxx::ub` note; draft upstream report with a CLI reproducer (`simplex_dualize_strategy = 1`, `simplex_unscaled_solution_strategy = 2` on afiro: solve error, and the LP is replaced by its dual) (Phase 7f) |
| H53 | After `formSimplexLpBasisAndFactor` the NLA still points at the `HEkk`'s LP, which is moved back; at debug level ≥ 2 the next `solveLpSimplex` checks the invert through its empty vectors (the reference crashes) | `HApp.h:113`, `HEkkDebug.cpp` (`debugRetainedDataOk`) | `cxx::ub` note; draft upstream report with a public-API reproducer (`setBasis`, `getBasicVariables`, `run` at debug level 2 crashes on afiro) (Phase 7f) |
| H54 | `getRangingData` reads `dxi_inc[-1]` or `dxi_dec[-1]` for a nonbasic free variable when only one ratio test found a row | `HighsRanging.cpp` (regular branch) | `cxx::ub` note; draft upstream report (Phase 7f) |
| H55 | A failed `formSimplexLpBasisAndFactor(only_from_known_basis = true)` leaves `basicIndex_` with the logicals `HFactor::build` put in, `nonbasicFlag_` unchanged and `has_basis` set | `HighsSolution.cpp`, `HEkk.cpp` | Generator precondition: no solve and no basis-and-factor call on an inconsistent basis; draft upstream report (Phase 7f) |
| H56 | `accommodateAlienBasis` with more basic variables than rows can write past `row_status` (the logical of a row that does not exist); with no rows `HFactor::build` reads past `col_link_first` (the reference crashes). `Highs::setBasis` for an LP without rows does not check an alien basis's size | `HighsSolution.cpp:2085`, `Highs.cpp` (`setBasis`) | `cxx::ub` note; the generator calls it only with rows; recheck in Phase 8 |
| H57 | `solveMip` sets `objective_bound` to infinity for the MIP solve and never restores it (the saved value is unused): after a MIP run the user's option is lost | `HighsSolve.cpp:1127` | Port does the same; confirmed through the reference's public API; draft upstream report (Phase 8a) |
| H58 | `solveLp` passes `message + "\n"` to `highsLogUser` as the format string; latent, every caller passes a literal | `HighsSolve.cpp:173` | `cxx::ub` note on any conversion other than `%%` |
| H59 | `highs::parallel` preconditions that are only asserted: `num_threads`/`thread_num` before the scheduler starts (null deque); `cancel` with more than 8,192 tasks on the deque writes past the task array; `for_each` with a grain below 1 recurses without end | `HighsParallel.h`, `HighsSplitDeque.h:306` | `cxx::ub` notes and an `endless` guard in the serial module |
| H60 | `relativeNumberOfAlmostIdentical` sorts values that may be NaN with `std::sort` (not a strict weak order) | `HighsSolverSelect.cpp:37` | `cxx::ub` note; all other orders give the same result |
| H61 | `loadOptionsFromFile` keeps a copy of the log options; a `log_file` line in the options file closes the stream, and a later error in the same file is written through the freed `FILE*` (use after free; valgrind confirms it through `Highs::readOptions`) | `io/LoadOptions.cpp:15` | Port models the closed file (`LogStream::File`, shared by all copies) and notes a write after close; draft upstream report with a public reproducer (Phase 8b) |
| H62 | `setLocalOptionValue` for an integer option reads `scanned_num_char` and `value_int` uninitialised when `sscanf` matches nothing ("", "+", "-"): error or not depends on the stack | `HighsOptions.cpp` (about line 563) | `cxx::ub` note; the generator rejects; draft upstream report (Phase 8b). Supersedes the Phase 3 assumption that the count is zero |
| H63 | `passModel` with the model-data analysis level runs `analyseLp` on the unchecked user LP: short vectors and row-wise matrices are read out of range; with no rows `analyseMatrixSparsity` reads `CatK[-1]` | `Highs.cpp:507`, `HighsUtils.cpp` | Port checks the domain, notes and skips; draft upstream report (Phase 8b) |
| H64 | `Highs::matrixImage` does not make the matrix column-wise: after `setMatrixFormat(kRowwise)` the picture writer reads and writes outside its arrays | `Highs.cpp:1001` | `cxx::ub` note; draft upstream report (Phase 8b) |
| H65 | `run` applies user scaling, then `model_.assess` deletes Hessian values the scaling made small and returns a warning that `run` treats as an error; the scaling is undone but the entries are gone, and the next run's `okHessianDiagonal` reads `value_[start_[i]]` past the values (the QP solver then throws) | `Highs.cpp:1311`, `HighsHessian.cpp:340` | `cxx::ub` note in `HighsHessian::diagonal`; confirmed through the reference's public API; draft upstream report with a reproducer (Phase 8c) |
| H66 | The logging callback receives a `HighsCallbackOutput` with only `log_type` set; the C wrapper copies every member | `HighsIO.cpp:175`, `:241`, `Highs.cpp:3072` | Port passes a zeroed output; the gate records only `log_type` for logging calls |
| H67 | `Highs::run` returns at once when `readSolution`, `readBasis` or `writeModel` (the file options) returns anything but OK: a warning from `writeModel` on a model without names means nothing is solved; each status also overwrites the one before | `Highs.cpp:1288` | Port does the same; confirmed through the reference's public API; draft upstream report with a reproducer (Phase 8c) |
| H68 | The LP writer writes names that begin with a digit (`HighsModelUtils.h:17` allows them), and the LP reader rejects them ("names cannot start with a digit"): a model written with `writeModel(".lp")` cannot be read back | `io/LpReader.cpp:905`, `HighsModelUtils.h:17` | Port does the same on both sides; confirmed with the reference CLI on 25fv47; draft upstream report (Phase 8f) |
| H69 | The basis functions write through null pointers: `basisSolveInterface` writes the count when only the index pointer is given (the header documents the count as optional), and `getReducedRow` writes indices when only the count is given. Both crash the reference | `HighsInterface.cpp:1557`, `Highs.cpp:2877` | `cxx::ub` notes; the generator rejects; confirmed through the public API; draft upstream report with a reproducer (Phase 8e) |
| H70 | `getBasicVariables` with an alien basis: `formSimplexLpBasisAndFactor` returns OK without an invert, and the cleared `basicIndex_` is read past its size (stale values, status OK) | `HighsInterface.cpp:1465` | `cxx::ub` note; draft upstream report (Phase 8e) |
| H71 | `getIterate` after the model changed its dimensions restores a basis and invert of the old size: later reads run past them | `Highs.cpp:3264`, `HEkk::getIterate` | `cxx::ub` note; draft upstream report (Phase 8e) |
| H72 | IIS: the elasticity filter can return IIS rows without row bounds (a compiled-out assert), and `HighsIis::setLp` reads `row_bound_[0]` of an empty vector; for a row-wise matrix `setLp` pushes the starts per column, and `lpDataOk` reads past them | `HighsIis.cpp:463`, `:498`, `HighsInterface.cpp:2735` | `cxx::ub` notes; draft upstream report (Phase 8e) |

## 9. Risks and open decisions

**Risks.**

- **Upstream keeps moving.** HiGHS releases roughly monthly. The port tracks the pinned commit. After a phase passes, an upstream update is applied as a per-file diff onto the mapped Rust modules, and the gate is re-run.
- **Performance.** Literal safe Rust with bounds checks will be slower in `HFactor` and simplex. Once a layer passes, it can be optimised under the gate (iterators with the same order, bounds-check elimination, targeted `unsafe`) without changing arithmetic.
- **Trace instrumentation** touches the reference. It is kept in a separate build and checked to be result-neutral (§2).
- **Licences.**
  - HiGHS: MIT; the port keeps the notice.
  - pdqsort: zlib, which requires marking the port as altered.
  - Third-party code in HiGHS (per `THIRD_PARTY_NOTICES.md`): AMD BSD-3, METIS Apache-2.0, cuPDLP-C MIT, CLI11 BSD-3. Each port keeps its notice.
  - libstdc++: GPL, so clean room only (R6).

**Decisions for Dietmar.**

1. **Crate name.** `highs` is taken on crates.io (bindings by rust-or). The port uses `highs-rust`. Release 0.1.0 is a git tag; publication on crates.io waits (docs/completion-plan.md §8).
2. **Scope.** Is HiPO (Phase 14, 27k lines with METIS/AMD/BLAS) in scope, or should the IPM work stop at IPX? GPU PDLP is out of scope as planned.
3. **Other platforms.** Should equivalence on aarch64 and macOS (libc++) become a goal after Phase 15?
4. ~~**LP-IP-craft.**~~ Decided 7 December 2026: yes. See §10.

## 10. API rules for LP-IP-craft (decided 7 December 2026)

Parts of the port, for example the readers, presolve and the dual simplex, will feed into LP-IP-craft. So:

1. **Public module API.** Every layer exposes a documented public Rust API at the level of the upstream module (`io::filereader_mps::read_model_from_file`, `lp_data::highs_lp::HighsLp`, later `presolve`, `simplex`). Internals stay literal translations; public items do not hide or reorder any arithmetic.
2. **Shared types.** Models, solutions and bases cross into LP-IP-craft as the port's own types (`HighsModel`, `HighsLp`, `HighsSparseMatrix`, `HighsHessian`, later `HighsSolution`, `HighsBasis`), with public fields named as in C++. No conversion layer, so nothing is lost on the way.
3. **Names are bytes.** `std::string` becomes `Vec<u8>`; converting to `String` is the caller's choice.
4. **Original quirks stay visible.** Where the original leaves a structure in a state a caller might not expect, the port does too, and the module documents it. The first case: a model read from MPS has `a_matrix_.num_col_ == a_matrix_.num_row_ == 0` (the reader never sets them; `Highs::passModel` does). LP-IP-craft must call `lp.set_matrix_dimensions()` before using `a_matrix_` on its own, and before writing such a model as an LP file: the LP writer transposes by those dimensions (the original reads out of bounds without them).
5. **No panics on input.** A public entry point that reads a file or a model returns the original's status codes. Paths that are not yet ported panic with a clear "not yet ported" message instead of returning a result that could differ from the original. Today no such path is left in the MPS readers and writer.
6. **QPs before writing.** The free-format reader stores the Hessian in square form; `writeModelAsMps` expects triangular form and writes every stored entry. A QP read with the port must be converted to triangular form (as `Highs` does) before it is written with the port's writer, or its off-diagonal terms are duplicated when the file is read again. The conversion is ported with `HighsHessianUtils` in Phase 5.
