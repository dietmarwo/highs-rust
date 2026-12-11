# highs-rust: work log for Phase 7

Started 7 December 2026 · Upstream HiGHS v1.16.1 (`ae2dc9ee98`) · Previous log: [phase6.md](phase6.md)

Dietmar asked to continue with Phase 7, the simplex solver: about 20,200 lines in `highs/simplex` beyond Phase 6's `HSimplexNla`.

## Scope and stages

Phase 7 is split into stages, as Phase 5 was. Each stage is closed with its own gate, mutation check and log entry, so a session can stop after any stage and the next one can resume from this log.

| Stage | Upstream | C++ lines | Status |
|---|---|---:|---|
| 7a | Foundations: `SimplexConst.h`, `SimplexStruct.h`, `SimplexTimer.h`, `HighsSimplexAnalysis`, `HSimplex.cpp`, `HSimplexReport.cpp` | about 3,400 | ✅ (see below) |
| 7b | `HEkk` core: `HEkk.cpp`/`.h` without the solver calls, `HEkkControl.cpp`, `HEkkInterface.cpp`; also `HighsCallback` (moved here from Phase 8, because `HEkk::bailout` calls it) and `HighsLpSolverObject.h` | about 5,400 | ✅ (see below) |
| 7c | `HEkkDebug.cpp`, `HSimplexDebug.cpp` | about 1,900 | ✅ (see below) |
| 7d | Dual simplex: `HEkkDualRHS`, `HEkkDualRow`, `HEkkDual`, `HEkkDualMulti` (PAMI, serial semantics) | about 6,100 | ✅ (see below) |
| 7e | Primal simplex: `HEkkPrimal` | about 3,200 | ✅ (see below) |
| 7f | `HApp.h` (`solveLpSimplex`) and the functions moved from Phase 5 (`getRangingData`, `formSimplexLpBasisAndFactor`, `accommodateAlienBasis`, `resetModelStatusAndHighsInfo(HighsLpSolverObject&)`, `debugHighsLpSolution`) | about 1,000 |✅ (see below) |

## How the simplex is traced (decided at the start of the phase)

PLAN.md §2 planned trace hooks patched into a second reference build. They are not needed. `HEkk::bailout()` runs after every iteration of both solvers. When a user callback is active for `kCallbackSimplexInterrupt`, it calls that callback once per iteration (with `simplex_callback_frequency = 1`, the default).

- **In the shim:** the callback is the trace hook. The shim can see the `HEkk` instance (through `user_callback_data`) and its private members (`#define private public`, as in Phase 6). So it dumps the whole per-iteration state: iteration count, basis, `info_` (work and base arrays, infeasibilities, objective values) and edge weights.
- **In the port:** the same callback is registered and dumps the same state.

The traces are compared record by record, so the first differing iteration and field is reported. The reference stays the unmodified library.

**Time (H10).** The simplex reads the clock in two places:

- the time limit, which is infinite by default;
- the user log (`HighsSimplexAnalysis::userInvertReport`), which prints a line only when enough wall time has passed since the last one.

The option `timeless_log` replaces the clock with a counter there, so the gates set it, and logs are then byte-identical.

**Threads (R11).** `highs::parallel::num_threads()` is 1 and `thread_num()` is 0 in the port. The dual "tasks" and "multi" (PAMI) strategies are gated with `threads = 1`.

**Ownership in the port (for 7b on).** `HEkk` keeps the original's pointers to the options, timer and callback as shared handles (`Rc<RefCell<…>>`), the way `HighsTimerClock` already holds the timer. This keeps the method signatures as in C++ (R1). The dual and primal solvers hold `&mut HEkk` and read its arrays directly, rather than caching pointers into them.

## Stage 7a: foundations

Ported:

- **`simplex/simplex_const.rs`**: all of `SimplexConst.h`. Plain enums are `HighsInt` constants; `SimplexAlgorithm`, `EdgeWeightMode`, `LpAction` and `BadBasisChangeReason` are Rust enums with the same discriminants.
- **`simplex/simplex_struct.rs`**: `SimplexBasis` (with `setup`), `HighsSimplexStatus`, `HighsSimplexInfo` (field names in snake case: `workCost_` is `work_cost_`), `HighsSimplexBadBasisChangeRecord`, `HighsRayRecord` (its methods live in `HEkk.cpp`).
- **`simplex/simplex_timer.rs`**: the 83 simplex clocks and seven reports, generated from `SimplexTimer.h` by `/home/claude/gen/gen_simplex_timer.py`. The script is not part of the repository; the generated file is checked by the gate.
- **`simplex/highs_simplex_analysis.rs`**: all of `HighsSimplexAnalysis`. It covers:
  - set-up;
  - the iteration, invert and user logs;
  - the DSE weight-error statistics;
  - the transformation-stage regression;
  - the timer wrappers;
  - iteration and operation records;
  - the summary reports;
  - the invert-form statistics.

  Constant-false diagnostics (`rp`, `simple_report`, `report_kernel`, `report_weight_error`) are left out.
- **`simplex/hsimplex.rs`**: `HSimplex.cpp`: appending columns and rows to both kinds of basis, the unscaled infeasibilities, the solution status, cost scaling and `isBasisRightSize`.
- **`simplex/hsimplex_report.rs`**: `reportSimplexPhaseIterations`.
- `HighsLogOptions::output_flag`, `log_to_console` and `log_dev_level` (the dereferenced pointers) are now public, for the analysis code.

**Gate** (`crates/highs-oracle/shim/phase7.cpp`, `tests/phase7.rs`, with the comparison harness moved to `tests/harness/mod.rs`):

- **Program 1 (18 operations)** drives a `HighsSimplexAnalysis`. Each program starts with a set-up, using analysis levels made of the model, summary, runtime and NLA bits, and `timeless_log`. The operations then are:
  - setting the per-iteration state (about 60 fields);
  - the three logs, at log-dev levels 0, 1 and 3;
  - DSE weight errors;
  - transformation stages and predictions;
  - iteration records, including the trace compaction;
  - major-iteration records;
  - operation records;
  - the summary reports;
  - the invert-form data;
  - log-level changes and `messaging`.

  The dump holds every member except the timer, its clocks, the log options and the wall-clock times of the trace records.
- **Program 2 (17 operations)** covers the `HSimplex` functions, `SimplexBasis` set-up and clear, the ray records and `reportSimplexPhaseIterations`. Its LPs carry infinite and equal bounds, and their bound vectors are longer than `num_col_`, so that columns can be appended.
- **Program 3** checks the SimplexTimer clock table: the indices and all 83 names.

**Edge cases (`analysis_edges_match`).**

- 60 iteration reports and then 60 invert reports at log-dev level 3, so the headers repeat.
- 40 iteration records, each at the next trace point, so the trace is compacted twice, followed by the summary report. The trace interval stays below 100: from there on the summary prints wall-clock speeds.
- Eight transformation-stage records on each stage, followed by density predictions from the regression.

**Sign-off.** All four gates are identical at 10× in both widths, with no NaN payload differences:

| Gate | Cases | Dumps | Log | Standard output |
|---|---:|---:|---:|---:|
| HighsSimplexAnalysis programs | 15,000 | 11.5 GiB | 7.5 MiB | 9.5 MiB |
| HighsSimplexAnalysis edges | 3 | 12.7 MiB | 14 KiB | 2 KiB |
| HSimplex programs | 20,000 | 177 MiB | 1.5 MiB | 86 KiB |
| SimplexTimer clock table | 1 | 2 KiB | — | — |

**Found.** The shim first kept its `SimplexBasis` on the stack. In int64 its `hash` (no initialiser, H42) held garbage. All shim objects with such members are now built in zero-filled memory with placement new (`Zeroed<T>`), which matches the port's zero start.

**Mutants.** P7-M1 to P7-M40 (filters `hsimplex_operations` and `analysis_`). The first run killed 33. The seven survivors needed boundary values or long runs that the generators did not draw:

- a column bound tie (|lower| = |upper|) when appending;
- a dual infeasibility exactly at the tolerance;
- a primal value just inside the tolerance;
- the 51st iteration report;
- the trace compaction;
- a density prediction after a regression;
- an updated DSE weight of exactly a quarter of the computed one.

The generators now draw these (tie bounds, tolerances equal to the duals, base values 5·10⁻¹⁰ outside a bound, the ratio 0.25), and the three edge cases above cover the rest. In the full rerun **all 40 are killed**.

## Stage 7b: HEkk core

**Ported** (about 3,800 lines of Rust for 5,400 of C++):

- **`lp_data/highs_callback.rs`**: `HighsCallbackOutput`, `HighsCallbackInput` and `HighsCallback`:
  - clear, the output and input clears, `callbackActive` and `callbackAction`;
  - `user_callback` is a shared closure, which captures what the user data would carry;
  - `setSolution`/`repairSolution` need the `Highs` object and come in Phase 8; the C views come with the C API in Phase 15.
- **`simplex/hekk.rs`**: all of `HEkk.cpp` and the inline methods of `HEkk.h`, in file order:
  - the clear and invalidate family and `updateStatus`;
  - `moveLp`, `setPointers`, `getScaledAMatrixPointer`, the NLA pointer helpers;
  - both `setBasis`, the add and delete stubs, `unscaleSimplex`, `getSolution`, `getHighsBasis`;
  - `initialiseSimplexLpBasisAndFactor`, `handleRankDeficiency`, `initialiseEkk`, `initialiseForSolve`, the option and strategy functions (`chooseSimplexStrategyThreads` with one thread, R11), the random vectors;
  - `getNonsingularInverse` and backtracking, the objective values, `rebuildRefactor`, `computeFactor`;
  - the DSE and Devex weights, the cost and bound initialisation with their perturbations, the nonbasic values and moves;
  - the solves and prices (`pivotColumnFtran`, `unitBtran`, `fullBtran`, `tableauRowPrice`, `fullPrice`), `computePrimal`, `computeDual`, `reinvertOnNumericalTrouble`;
  - the update steps (`transformForUpdate`, `flipBound`, `updateFactor`, `updatePivots`, `isBadBasisChange`, `updateMatrix`) and the infeasibility computations;
  - `bailout`, `returnFromEkkSolve`, `returnFromSolve`, `computeBasisCondition`, the iterate store, `factorSolveError`;
  - the bad basis changes and taboo, `logicalBasis`, `proofOfPrimalInfeasibility` (both), `getValueScale`, `getMaxAbsRowValue`, `unitBtranIterativeRefinement`, `unitBtranResidual`;
  - `HighsSimplexStats::report`;
  - `dualize`, `undualize`, `permute`, `unpermute`.
- **`simplex/hekk_control.rs`** (`HEkkControl.cpp`) and **`simplex/hekk_interface.rs`** (`HEkkInterface.cpp`).

What waits for later stages:

- `HEkk::solve` is a stub that panics: it calls the dual and primal solvers (7d, 7e).
- `undualize` is ported in two parts: `undualize_basis_and_lp` (everything before its call of `solve`) and the solve. Both are gated with the solvers in 7d, because the original cannot be stopped before the solve.
- `debugReporting` and `timeReporting` panic with "not yet ported" when called (7c); they run only under debug switches that stay off.
- The debug calls in the ported methods keep their early return for `highs_debug_level` 0 and panic beyond it (7c). The gate runs at debug level 0; `debugNlaCheckInvert` is Phase 6 code and is gated at all levels.

**Design** (as planned before the port was written):

- `options_`, `timer_` and `callback_` are `Option<Rc<RefCell<…>>>`.
- The NLA takes the LP, the basic variables and the factor's matrix per call; `factor_matrix_scaled` records which matrix the factor was set up with.
- The trace hook is the port-only field `iteration_trace`, called in `bailout` just before `callbackAction`, under the same conditions.

**Gate: program 4** (`shim/phase7.cpp` `prog_ekk`, `tests/phase7.rs` `run_ekk`).

- The shim builds an `HEkk` in zero-filled memory with the `Highs`-side objects that `moveLp` points it at (LP, basis, solution, info, callback, options, timer), and opens `HEkk.h` and `HSimplexNla.h` with `#define private public`, as Phase 6 did for `HFactor`. It starts a one-thread scheduler, because `chooseSimplexStrategyThreads` asks it for its thread count (R11).
- 13 operation kinds with about 130 sub-operations drive the `HEkk`:
  - loading an LP (random, or an instance model, unscaled or with scale factors, scaled or not);
  - 24 options (the debug level stays 0);
  - both `setBasis`, the basis and factor initialisation, `initialiseForSolve`;
  - 58 single methods: computations, initialisations, clears, invalidations, members that the solvers set;
  - four registers (`HVector`) with every solve, price, refinement, residual and weight update on them;
  - an iteration (pivotal column, edge weight update, `transformForUpdate`, `updatePivots`, `updateFactor`, `updateMatrix`) with an entering variable and a stable pivot chosen from the port's state;
  - the factor operations, the bad-basis bookkeeping, the LP operations (`dualize`, `getSolution`, `getHighsBasis`, `unscaleSimplex`, …);
  - `bailout` with the simplex-interrupt callback, `returnFromSolve` for every model status, `returnFromEkkSolve`.
- After every operation the whole `HEkk` state is dumped: all status flags, the LP, the basis, all 102 fields of `HighsSimplexInfo`, edge weights, both row-wise and scaled matrices, the hot start, the bad-basis records, the dualize data, the stats. At the end the factorisation (Phase 6's dump) and the analysis (7a's) follow. The dump is generated for both languages from the member lists by `/home/claude/gen/gen_hekk_dump.py` (`shim/hekk_dump.h`, `tests/harness/hekk_dump.rs`).
- **The trace.** The shim's callback dumps the `HEkk` state where `callbackAction` calls it; the port's `iteration_trace` does the same. This is the per-iteration trace that 7d and 7e use.
- Phase 6's factor dumps moved to `shim/nla_dump.h` and `tests/harness/nla_dump.rs`, shared by both phases.

**The generator carries the preconditions.** `HEkk` asserts its preconditions only in debug builds, and the reference is a release build. Programs are generated against the port's own state (a shadow run with rollback on a `ub` note, as in Phase 6), and each operation is drawn only where the original is defined. These are the preconditions found, all now hazard H44:

- After `HSimplexNla::clear()` (in `initialiseEkk` and `clear`) the NLA's LP, basis, options and analysis pointers are null until a set-up or `setPointers`; `invert` then dereferences null.
- The factor keeps pointers to the matrix and the basic variables. `moveLp` and `getScaledAMatrixPointer` can move those buffers, so an LP change must invalidate the factor first, as the `Highs` class does.
- `setNlaRefactorInfo` stays in force through `HFactor::setup`: the next build reads refactor information sized for the old dimensions.
- `dualize` changes the dimensions but keeps `has_invert`; `HApp.h` calls it only when there is no basis.
- `updateMatrix` searches each row's two partitions, so the row-wise matrix must be partitioned for the current basis.
- The cost perturbation divides by the number of columns (`initialiseCost` on an LP without columns).
- `returnFromSolve` ends with `userInvertReport`, which logs through the analysis's log options: they are null until the analysis is set up.
- After `dualize` the scale factors are not flipped (`ignore_scaling`), so scaling the dual LP reads past them.

**Edge cases (`hekk_edges_match`, 15 programs).**

- `computeBasisCondition` on four bases found by a search of random matrices: two where the largest |z| ties (the loop stops at equality) and two 8×8 bases that need all five power iterations.
- On an LP with unit entries, at log-dev levels 0 and 2:
  - the strategy choice with and without primal infeasibilities;
  - backtracking with the cost flags apart;
  - numerical trouble after 20 updates;
  - bound flips;
  - a basis change and its reverse, detected as cycling;
  - a recorded change that is found and made taboo;
  - a change kept exactly at the primal tolerance;
  - the iterate restoring the invert flag;
  - proof entries exactly at the small matrix value.
- A singular basis set after two updates: `getNonsingularInverse` backtracks and halves the update limit.
- Row prices for the three row-price strategies, at densities either side of 0.5, 0.75 and the hyper-sparse switch, in double and quad precision.
- `factorSolveError` on five models with more than 80 rows after 12 basis changes (its sample is 50 entries only there).

**Sign-off.** All three gates are identical in both widths, with no NaN payload differences:

| Gate | Scale | Cases | Dumps | Log | Standard output |
|---|---|---:|---:|---:|---:|
| HEkk programs | 10× | 15,000 | 5.6 GiB | 0.8 MiB | 0.5 MiB |
| HEkk programs | 50× | 75,000 | 28.3 GiB | 3.7 MiB | 2.7 MiB |
| HEkk on the instance models | 10× | 990 | 3.3 GiB | 142 KiB | 21 KiB |
| HEkk edges | 10× | 15 | 96 MiB | 1 KiB | <1 KiB |

The 10× programs ran about 504,000 operations, 17,562 of them iterations. The whole gate (all tests of Phases 1–7) passes in both widths at 1× after the changes.

**Found.**

- Two port bugs: `fullPrice` and `proofOfPrimalInfeasibility` passed 0 as the debug-report argument of `priceByColumn` and `productTransposeQuad`. The original passes `kDebugReportOff` (−2), so the port printed price reports for column 0. Fixed.
- `HVector`'s default constructor leaves its size and count unset; the shim sets its registers up with size 0, which matches the port's default.
- In `dualize`, `(int)dual_num_col - original_num_row_` is a `HighsInt` passed to `%d` (H28): the port passes the low 32 bits.
- `returnFromSolve` sets the solution statuses in its `kOptimal` case and then sets them again, unconditionally, after the switch: the first assignment is dead.

**Mutants.** P7-M41 to P7-M155, 115 mutants of `hekk.rs` and `hekk_control.rs` (filter `hekk_`). The first run killed 97 of them. Of the 18 survivors:

- 14 needed states the generator drew too rarely. The generator now draws more of them (`flipBound`, which was missing, more settable members, sized registers, bad-basis records that match the basis, the tolerance and the small matrix value as data), and the edge cases above cover the rest.
- 4 are equivalent:
  - P7-M105 (a primal infeasibility counted at `> tol` or `>= tol`): an infeasibility is computed only when the value lies strictly beyond the tolerance, and then it exceeds the tolerance.
  - P7-M115 (the solution statuses of the optimal case swapped): those assignments are dead (above).
  - P7-M135 (`getValueScale` of zero values): `nearestPowerOfTwoScale(0)` is 1 as well.
  - P7-M137 (refinement drops entries at `<=` instead of `<` 10⁻¹⁴): an entry exactly 10⁻¹⁴ after the correction is not reachable from data; this one is unproven.

In the full rerun of all Phase 7 mutants (P7-M1 to P7-M155) with the final generator, one more survived: P7-M58 (the update limit halved to a third after backtracking). The changed generator reached that backtracking less often, so the edge case with the singular basis was added, and it kills P7-M58. **Result: all 151 killable Phase 7 mutants are killed, and the 4 equivalent ones survive.**

## Stage 7c: debug code

**Ported** (about 1,700 lines of Rust for 1,900 of C++):

- **`simplex/hekk_debug.rs`**: all of `HEkkDebug.cpp`:
  - `debugInitialise`, `debugReportInitialBasis`, `timeReporting`, `debugReporting`;
  - `debugSimplex`, `debugReportReinvertOnNumericalTrouble`, `debugUpdatedDual`;
  - the basis checks (`debugRetainedDataOk`, `debugBasisCorrect`, `debugBasisConsistent`, `debugNonbasicFlagConsistent`, `debugNonbasicMove`), `debugNlaScalingOk`, `debugOkForSolve`, `debugWorkArraysOk`, `debugOneNonbasicMoveVsWorkArraysOk`, `debugNonbasicFreeColumnSet`;
  - `devDebugDualSteepestEdgeWeights`, `debugDualSteepestEdgeWeights`, `debugRowMatrix` (its check is commented out upstream), `debugComputeDual`, `debugSimplexDualInfeasible`, `debugNoShiftsOrPerturbations`.
- **`simplex/hsimplex_debug.rs`**: `HSimplexDebug.cpp`, which holds the three CHUZC failure reports with their norms and the free function `debugNonbasicFlagConsistent`.
- **In `hekk.rs`** the three 7b placeholders are replaced: the reinvert report, the debug and time reporting on return from the solve, and the reports of `proofOfPrimalInfeasibility`.

**Design.**

- **Statics.** The function-local `static`s of the original are thread-local in the port: the running maxima of `debugSimplex`, the values saved by `timeReporting` and `debugReporting`, and the previous duals of `debugComputeDual`. The original's are process-wide. The two differ only when several threads run these checks at once, and the original races then. In a gate program, every read of a static follows a write in the same program, so the C++ side (one process, programs in turn) and the Rust side (one thread per test) see the same values.
- **Pointers.**
  - `debugNlaScalingOk` compares the NLA's scale pointer with `&lp.scale_`. The port's NLA has a flag instead, and always scales by the solver's own LP, so the port compares the LP's address with the solver's.
  - `debugNonbasicMove(nullptr)` takes an `Option`.
- **Switches.** `debug_solve_report_`, `time_report_` and `debug_iteration_report_` stay off in the original: `debugInitialise` switches them on for solve calls −12 to −10 and −1, and the call counter starts at 1. They are ported anyway, and the gate sets the members directly.

**H45: `int` arguments for `%ld`.** Several reports pass an `int8_t` (`nonbasicMove_`, `nonbasicFlag_`, promoted to `int`) or a `bool` where the format has `HIGHSINT_FORMAT`. In 64-bit builds that is `%ld`, which reads the whole 64-bit argument slot, and the upper half is whatever the compiler left there:

- **Zero-extended** (−1 prints as 4294967295) where GCC loads the byte with `movsbl`: `debugSimplex`'s "Basic variable … has nonbasicMove", every report of `debugOneNonbasicMoveVsWorkArraysOk`, and the flag in `debugNonbasicFreeColumnSet`.
- **Sign-extended** where GCC loads it with `movsbq`: `debugSimplex`'s move error.

This differs per call site, so it was read off the reference build's disassembly with `tools/argext.py`. For each `highsLogDev`/`printf` call in a function, the tool prints the format string and the byte loads and pushes before the call. The port's helper `int_for_highsint_format` gives the zero-extended value; the other sites pass the value sign-extended. The first port zero-extended everywhere, and the 64-bit gate caught the move error. Bools are never negative, so the extension does not show for them. A draft report is in `docs/upstream/H45-H46-debug-report-arguments.md`.

**H46: `HSimplexNla::reportVector` reads past its vector.** For more than 25 entries it analyses `lp_->num_row_` values of a vector that has `num_index`. `proofOfPrimalInfeasibility` reports its proof this way: one entry per column with a nonzero. So a proof with more than 25 entries but fewer than the rows reads past the end. The port notes this as undefined behaviour and skips the report, and the gates stay outside that case. It happens only under `debug_iteration_report_`, which is never on in a release build. The draft report above covers it too.

**Gate.**

- **Program 4** is extended (`shim/phase7.cpp` `step_debug`, `tests/phase7.rs`):
  - Operation 13 has 27 sub-operations: every check and report above, and the CHUZC reports with data of their own.
  - New settable members:
    - the three switches and the basis debug identifier;
    - the phase 1 cost perturbation multiplier, the infeasibility records, the model status, `bounds_shifted` and `has_fresh_rebuild`;
    - any entry of the basis and work arrays (moves, flags, basic variables, values, bounds, duals, costs, ranges, shifts, base values and bounds, edge weights).
  - Option 24 sets the debug level, 0 to 3.
  - After the reporting switches, the dump adds the options and analysis flags they change. After the edge weight checks, it adds the next random number.
- **Debug levels in the 7b gate.** The 7b program gate now runs at debug levels 0 to 3: 40% of the programs start at level 1 to 3, and the option can change the level later. So the debug paths inside the 7b methods are gated as well: `setBasis`'s basis check, and `debugNlaCheckInvert` in `computeFactor` and `updateFactor`.
- **`hekk_debug_match`**: programs in which a third of the steps are checks or array entries, at log-dev levels 0 to 3. A changed flag or basic variable breaks the basis: the solver's operations would read past the row-wise matrix on it. So after such a change only checks and entries follow, which are written for broken bases.
- **`hekk_debug_edges_match`** (15 programs):
  - the time reporting cycle with the analysis clocks set up (no clock has run, so the report is empty);
  - the debug reporting cycle at the detailed and the verbose level, recovered on return from the solve;
  - five `debugSimplex` cases, each passing the checks before the one it is for: the basic move (H45), the primal phase 1 cost, a primal infeasibility recorded as zero, a dual infeasibility after a fresh rebuild with and without cost perturbation, and `debugNoShiftsOrPerturbations` for an infeasible model with shifted bounds;
  - the free column set with a wrong entry;
  - five instance models at the costly and expensive levels, after eight basis changes: every check, both edge weight checks over several rows, the dual change report, and the proof with its reports (the sparse array report on models with more than 25 rows).
- **Tools** added on the way:
  - `HIGHS_ORACLE_LOG_TO=<file>` appends the port's log and standard output of every case, to count which reports ran (`tools/report_counts.py` counts them);
  - the ignored test `hekk_replay` replays a generator trace (`HIGHS_ORACLE_GEN_TRACE` lines, now with the strings) on the port alone and prints the basis state before each operation, to find a missing precondition;
  - `tools/argext.py` (H45, below).
- **Not gated:**
  - the non-empty report of `timeReporting(1)`, which prints clock times;
  - a failing `HSet::debug`, because a set built with `add` is consistent;
  - the size error of `basicIndex_` in `debugBasisConsistent`: a shorter array makes the loop read past it, and the operations never make a longer one.

**Domain (added to H44).** These preconditions surfaced while signing the stage off:

- `timeReporting(0)` and `(1)` and `debugReporting(1)` read what an earlier `(−1)` saved.
- `timeReporting(1)` needs the analysis clocks.
- A second `timeReporting(0)` adds the time level again: it tests the saved level, not the current one, so the level becomes 16 and no clocks are set up.
- With the solver or factor time on, the analysis reports print clock times, which are not reproducible. So the analysis is set up only at the run-time data level.
- `debugNlaCheckInvert` without an alternative level checks at the option's level, so it needs an invert from level 2.
- The proof's reports print through the NLA's LP pointer. With null pointers the reference crashed (SIGSEGV in `reportArray`), and the 1× debug run found this.
- Refactor information in use for another basis: after `invalidateBasis`, `initialiseForSolve` sets up a logical basis, and the build then restores the old basic variables under the new flags. On that inconsistent basis, `updateMatrix` reads past the row-wise matrix. The generator now rejects any operation that leaves a consistent basis inconsistent, except the deliberate entries. The 50× run of the 7b gate found this.

**Sign-off.** All gates are identical in both widths, with no NaN payload differences:

| Gate | Scale | Cases | Dumps | Log | Standard output |
|---|---|---:|---:|---:|---:|
| HEkk debug programs | 10× | 15,000 | 5.6 GiB | 6.5 MiB | 0.5 MiB |
| HEkk debug programs | 50× | 75,000 | 27.8 GiB | 32.1 MiB | 2.5 MiB |
| HEkk programs (now with debug levels and checks) | 10× | 15,000 | 5.7 GiB | 1.6 MiB | 0.6 MiB |
| HEkk programs | 50× | 75,000 | 28.5 GiB | 7.9 MiB | 2.8 MiB |
| HEkk on the instance models | 10× | 990 | 3.0 GiB | 142 KiB | 22 KiB |
| HEkk edges (with the one added below) | fixed | 16 | 96 MiB | 1 KiB | <1 KiB |
| HEkk debug edges | fixed | 15 | 66 MiB | 18 KiB | 7 KiB |

The 10× debug programs ran about 115,000 checks and 390,000 other operations. The whole gate (all tests of Phases 1–7) passes in both widths at 1× after the changes.

**Mutants.** P7-M156 to P7-M214: 59 mutants of `hekk_debug.rs`, `hsimplex_debug.rs` and the 7c parts of `hekk.rs`. Four of them (P7-M169, P7-M170, P7-M195, P7-M206) run in the 64-bit width only, because they change the H45 extension. The first run killed 53. The 6 survivors needed states that the programs seldom reach:

- `debugSimplex` returns at its first failed check, so its later checks (P7-M170 to P7-M172, P7-M174) need states that pass the earlier ones;
- the free column set needs a wrong entry with the right count (P7-M197);
- `debugNoShiftsOrPerturbations` needs an infeasible model with shifted bounds (P7-M205).

The edge cases above were added for them, and the generator now also replaces set entries. **Result: all 59 are killed.**

In the full rerun of all Phase 7 mutants (P7-M1 to P7-M214) with the final generator, three more survived. The program mix had changed: debug checks took a share of the steps, and some operations are now rejected.

- P7-M117: `returnFromSolve` for a primal infeasible exit re-initialises the costs.
- P7-M128: bad-basis records are matched by their reason too.
- P7-M164: `debugReporting(1)` recovers the log level.

One edge program was added to `hekk_edges_match`: a bad-basis record added again with another reason, and a changed cost before that return. The debug reporting edge now ends with a detailed report that shows only if the level was not recovered. All three are killed. **Result: of the 214 Phase 7 mutants, the 210 killable ones are killed, and the 4 equivalent ones (P7-M105, P7-M115, P7-M135, P7-M137, see 7b) survive.**

**Next: stage 7d**, the dual simplex (below).

## Stage 7d: dual simplex

**Ported** (about 4,600 lines of Rust for 6,100 of C++):

- **`simplex/hekk_dual_rhs.rs`** (`HEkkDualRHS`): CHUZR (`chooseNormal`, `chooseMultiGlobal`, the hyper-graph variants), the primal update, the infeasibility list. `createInfeasList` keeps the best rows by a cutoff found with `std::nth_element`, so `cxx::algo::nth_element` is now a port of libstdc++'s introselect: median-of-three partition, depth limit 2⌊log₂ n⌋ with heap select, final insertion sort. It leaves the other elements in libstdc++'s order, which matters because the work array is a dumped member (the scattered edge weights). It is gated against libstdc++ on random and McIlroy-adversary inputs (`std_nth_element_matches_libstdcxx`).
- **`simplex/hekk_dual_row.rs`** (`HEkkDualRow`): PRICE packing, the ratio test with bound flipping (`chooseFinal` and its group and large-alpha steps), the dual update, free variables and the Devex weight. The heap variant of the group step is ported but unused: the original selects the quadratic one by a constant.
- **`simplex/hekk_dual.rs`** (`HEkkDual`): `solve`, both phases, `rebuild`, `cleanup`, the serial iteration and SIP (`iterateTasks`, `chooseColumnSlice`), CHUZR/CHUZC/FTRAN/update steps, Devex and dual steepest edge, cost shifting and flipping, the exact dual objective bound, the phase 1 assessment and the infeasibility proof.
- **`simplex/hekk_dual_multi.rs`** (PAMI, `HEkkDualMulti.cpp`): major and minor choice, minor updates, the major update with its FTRANs, the rollback and the multiple factor update.
- **In `hekk.rs`:** `HEkk::solve` (replacing the 7b placeholder) and `updateFactor` for a chain of updates. With `aq->next` set, the original's `HFactor::update` runs `updateCFT`; the port passes slices (`HSimplexNla::update_multi`, `HFactor::update_multi`).
- **`simplex/hekk_primal.rs`:** a stub until 7e. The dual calls the primal simplex for a cleanup and for unbounded-or-infeasible; the stub calls `cxx::ub::not_ported`. Inside a gate's capture this is a note that rejects the operation; outside, it is a panic.

**Threads (R11, refined).** With one thread, `highs::parallel::spawn` does not run a task inline: the task waits in the deque until the matching `sync`, which runs the most recently spawned task first. `for_each` runs its chunks in ascending order. So `iterateTasks` runs, in this order:

1. CHUZC;
2. the pivotal column's FTRAN;
3. the BFRT FTRAN;
4. the DSE task, which copies `row_ep` only at this point, after CHUZC may have refined it.

`chooseColumnSlice` runs the slices first and then the spawned packing of `row_ep`. The port runs exactly that order.

**Form.** `HEkkDual` holds `&mut HEkk`. Where the original passes a pointer to one of the solver's own vectors (`row_ep`, `col_DSE`, a PAMI choice's `row_ep`), the port takes a selector and moves the vector out for the call. PAMI's `MFinish` keeps its choice's index instead of three pointers.

**H47: members without initialisers.**

- `HEkkDual::solve` reads `dualInfeasCount` without setting it when the duals are feasible with the unperturbed costs, the solution is near-optimal and phase 2 is not forced. The phase then depends on an indeterminate value.
- The first rebuild report copies the pivot data (`row_out`, `variable_in`, the steps and pivots, `numericalTrouble`) into the analysis before any iteration has set them.

In the release build, the `HEkkDual` of `HEkk::solve` shares its stack slot with the `std::stringstream` of the strategy message (seen in the disassembly). The port starts these members at zero. Before each solve, the shim zeroes 512 KiB of stack below its own frame (`zero_stack`, not inlined), so the reference sees zeros too. The near-optimal edge cases depend on this.

**H48: endless loops.** The original repeats without end in two places the gates reached:

- **PAMI and a failed infeasibility proof.** The proof's failure makes the row taboo and clears the rebuild reason. `majorChooseRow` never applies taboo rows (only the serial `chooseRow` does), so the same row fails again. The reference library ran into this on all four sampled programs, each stopped after 60 s.
- **The large-step pass of `chooseFinal` at a NaN dual or step**, with any strategy.

The port has guards that exist only for the gates:

- the solver's loops count passes without a new highest iteration count (PAMI rolls iterations back), and stop after 10,000;
- `majorChooseRow` stops after 10,000 passes;
- `chooseFinal` stops after a pass at an infinite step that takes nothing.

Each guard calls `cxx::ub::endless`: a note inside a capture, so the generator rejects the operation, and a panic otherwise. The thresholds are far above the passes of any solve that ends, and the sampled programs looped in the reference too.

**H49: PAMI rolls back committed basis changes.** When `majorChooseRow` finds no candidate rows (`initialCount == 0 && workCutoff == 0`), it returns before it resets `multi_nFinish` and the old choices. `minorChooseRow` then picks a stale row. If the following major update meets numerical trouble, `majorRollback` also undoes the minor iterations of the previous, committed major iteration. The basis becomes inconsistent, and `HighsSparseMatrix::update` walks past a row of the row-wise matrix. On the smallest such program the reference crashes (segmentation fault), and the port panics on the index. The port's trace of the smallest case is in the upstream draft.

H47 to H49 are drafted for upstream in `docs/upstream/H47-H49-dual-simplex.md`. Public-API reproducers for H48 and H49 are still to be found: the two samples tried through `Highs::run` (presolve off) solve normally, because Highs computes its own scaling.

**Gate.**

- **Program 4, operation 14: `HEkk::solve`.** The shim zeroes the stack and calls `solve(force_phase2)`, with the simplex interrupt callback installed and active as chosen. The callback is the per-iteration trace: at each call it dumps the whole `HEkk` state, as the port's `iteration_trace` hook does. It can interrupt at a given iteration. After the solve come the status, the model status and the usual `HEkk` dump.
- **New options:** the cleanup levels, the objective bound, the pivot growth tolerance, the two less-infeasible-DSE switches, and the analysis level without its timers. A time limit of −1 stops the solve at once without reading a clock.
- **The generator** catches the port's panics as rejections (with a silent panic hook) and counts them. A solve needs:
  - the preconditions of `initialiseForSolve`;
  - a row-wise matrix partitioned for the current basis;
  - edge weights sized for the LP;
  - a basis when there is a row-wise matrix (after `clearNlaStatus` the solve would set the logical basis under the old partition);
  - no deliberately broken basis.

  It caps the iteration limit at 1,000, and the trace frequency grows with the model so that dumps stay bounded.
- **`hekk_solve_match`:** random programs of solves. Each starts with options (strategy plain, choose, tasks or PAMI, each edge weight strategy, price strategies, limits, tolerances, perturbation, concurrency, objective bound, debug and analysis levels). Then come an LP (three quarters feasible by construction, around a point), perhaps a basis or an initialisation, and a solve. Up to three rounds follow, each of other `HEkk` operations and options and then another solve.
- **`hekk_solve_on_instances_match`:** the same on the models of `check/instances`.
- **`hekk_solve_edges_match`** (90 programs):
  - near-optimal starts with each strategy and edge weight strategy (H47), at log levels 0 and 2;
  - near-optimal with an optimal basis of a neighbouring LP, so that steepest edge gives way to Devex, also with phase 2 forced;
  - warm restarts after an iteration limit, an interrupt from the callback, and a time limit of −1, for each strategy;
  - the objective bound at analysis and debug levels;
  - small pivots under a large growth tolerance on a sparse LP and on four instance models, with the plain and tasks strategies;
  - many slices and many bound flips with tasks and PAMI at a concurrency of 8: plain, narrow boxes, tied unit entries, and a badly scaled matrix;
  - PAMI with steepest edge weights set far too small, so that `majorChooseRow` chooses again;
  - PAMI on a sparse infeasibility list, where the major update's FTRANs are corrected sparsely;
  - hyper-sparse CHUZR on a 4,000-row LP with 760 infeasibilities, distinct and tied, for each strategy. Here `createInfeasList` cuts the list with `nth_element` and, with tied merits, drops the rest.
- **Tools:**
  - `HIGHS_ORACLE_PROGRESS` and `HIGHS_ORACLE_ONLY_CASE` (generate all cases, check one);
  - `HIGHS_ORACLE_PANIC_DIR` writes each program whose solve panicked, and `hekk_panic_replay` runs one on the port, or with `HIGHS_ORACLE_PANIC_CPP` on the reference;
  - `hekk_cpp_replay` runs a generator trace on the reference alone, to tell whether it loops (run it under a time limit).

**What the coverage probes showed.** Temporary probes counted the branches of the four files on the 1× gate. The generator alone missed:

- hyper-sparse CHUZR, and the cut and drop of the list;
- the Devex switch for a near-optimal non-logical basis;
- the near-optimal start;
- the PAMI paths of a dense update.

The edge cases were added for these. Still unreached:

- `chooseNormal` re-creating the list itself (a rebuild always came first);
- PAMI's re-choice after too few candidates;
- the "SIP with fewer than three tasks" warning (the minimum concurrency of the tasks strategy is three).

**Sign-off.** All identical in both widths. The NaN payload differences are compared as a class (H17); there were two at 50×.

| Gate | Scale | Cases | Solves accepted | Dumps |
|---|---|---:|---:|---:|
| HEkk solve programs | 10× | 6,000 | 11,484 of 12,974 | 1.6 GiB |
| HEkk solve programs | 50× | 30,000 | 57,401 of 65,241 | 7.8 GiB |
| HEkk solve on the instance models | 10× | 990 | 1,341 of 1,410 | 1.1 GiB |
| HEkk solve on the instance models | 50× | 4,950 | 6,831 of 7,132 | 5.4 GiB |
| HEkk solve edges | fixed | 90 | all | 114 MiB |

Some of the 7,840 solves rejected at 50× fall into two classes:

- 4,068 call the primal simplex (7e);
- about 1,780 have no columns, where the cost perturbation divides by zero (H44);
- 1,029 have no rows, where the factor build reads `u_last_p[-1]`;
- 818 stop on an H48 guard, one of them in `chooseFinal`;
- 239 leave the basis inconsistent (H44), one of them with a panic.

All Phase 7 tests also pass at 10× in both widths. The whole gate (Phases 1–7) passes at 1× in both widths.

**Mutants.** P7-M215 to P7-M284 are 70 mutants:

- 34 of `hekk_dual.rs`;
- 18 of `hekk_dual_multi.rs`;
- 7 of `hekk_dual_rhs.rs`;
- 8 of `hekk_dual_row.rs`;
- one of `nth_element`;
- two of `HEkk::solve` and the chained update.

The first run killed 60 and left 9 survivors. P7-M260 (PAMI's rollback keeps the iteration count) makes the rollback cycles endless while the iteration count keeps rising, so the stall guard never fires and the solves' memory grows. It took the mutation runner down, so it was run separately under a memory limit, where it hangs: killed. Two of the survivors were killed by edge cases added for them:

- P7-M250 (PAMI accepts wrong steepest edge weights), by the weights set far too small;
- P7-M257 (the sign of PAMI's sparse FTRAN correction), by the sparse infeasibility list.

**Result: 63 killed and 7 that survive.**

- Two are equivalent:
  - **P7-M245** joins the slices in reverse. `chooseFinal`'s groups are sets, ties are broken by the random permutation, and the flip list is sorted, so only the rounding of a group's total change could differ.
  - **P7-M265** gives PAMI unit Devex weights in the BTRAN step. `majorChooseRow` overwrites those weights in its step 6.
- Five are not reached by the gate:
  - **P7-M230** copies the DSE vector before CHUZC in SIP. The refined `row_ep` differs only after a nonzero BTRAN residual, when a later pass of the same CHUZC still finds a pivot. Probes counted 118 refinements with a residual in the tasks edges; the mutant survives them, so none of them was followed by a pivot that used the refined row.
  - **P7-M261**: PAMI's rollback keeps the flips. Rollbacks with flips happened only in solves that the generator rejects (H48 cycles).
  - **P7-M267, P7-M270 and P7-M273** change which rows near the cutoff enter the hyper-sparse CHUZR list. A rebuild always re-created the list before it ran out, and the weights stayed near one.

The tool marks these seven as expected survivors, each with its reason.

**Next: stage 7e**, the primal simplex (`HEkkPrimal`, about 3,200 lines). It replaces the stub. Then the solves that call the primal simplex, about 6% at 50×, are gated as well; the generator then also takes the default cleanup level and `allow_unbounded_or_infeasible = false`.

## Stage 7e: primal simplex

Dietmar asked to continue towards the LP driver and to use Opus for the implementation. From this stage on, Opus agents write the port and the gate code from a written brief; the plan, the review, the sign-off runs and this log stay with the main session.

**Ported** (2,801 lines of Rust for 3,200 of C++):

- **`simplex/hekk_primal.rs`** (`HEkkPrimal`): every method of `HEkkPrimal.cpp`, in the source's order. `solve`, both phases, `cleanup`, `rebuild`, `iterate`, CHUZC and CHUZR (with the phase 1 ratio test and its heap sort), bound swaps, `assessPivot`, `update`, the phase 1 and phase 2 primal updates, the dual update, the primal correction with bound shifts, Devex and primal steepest edge weights, the nonbasic free column set, the primal ray, the reports and the debug checks.
- Nothing was missing below it: everything it calls in `HEkk`, the NLA, `HSet`, `HighsRandom` and the sorts was there from earlier stages.
- **Ported but dead, as in the original:**
  - hyper-sparse CHUZC (`hyperChooseColumn` and its helpers): `rebuild` sets `use_hyper_chuzc = false` in both phases (`HEkkPrimal.cpp:796`);
  - `localReportIter`, which returns at once behind a false constant;
  - the primal correction strategies other than "always".

**Form.** As for the dual: `HEkkPrimal` holds `&mut HEkk`, and its scalars start at zero.

**H47, extended: nested solvers.** `HEkkPrimal` has nine members without initialisers (`row_out`, `variable_in`, `variable_out`, `theta_primal`, `theta_dual`, `alpha_col`, `alpha_row`, `numericalTrouble`, `num_devex_iterations_`). `iterationAnalysisData` copies them into the analysis before they are set:

- always at the first rebuild report;
- `alpha_row` after iterations that were all bound flips;
- `num_devex_iterations_` at every report with Dantzig or steepest edge weights. The dual solver's counter is set only for Devex too.

These values decide nothing, but the gate dumps the analysis. For a solver that `HEkk::solve` builds itself, the shim's zeroed stack makes them zero in the reference too. A solver built inside another solver's `solve` is different: the primal of the dual's cleanup (`HEkkDual.cpp:359`) and the dual of the primal's cleanup (`HEkkPrimal.cpp:298`) sit in a frame that earlier calls have written. Two samples from the reference: `alpha_row = 0x50` and a Devex iteration count of 1,918,831,555.

The port now records which of these members each solver has set (`h47` bits in `hekk.rs`, port only). If `HEkk::solve` returns while the analysis still holds unset members of a nested solver, it writes a `cxx::ub` note and the generator rejects the solve. That is 2.7% of the solves at 50×. The rule is conservative: it rejects even when a later operation would overwrite those fields.

**H50: the steepest edge check is forced on.** `debugPrimalSteepestEdgeWeights(message)` has a development constant left at `true` (`HEkkPrimal.cpp:2891`), so the "costly" check runs at every debug level, also in release builds. With primal steepest edge weights, every update then:

- draws from the solver's random generator;
- runs up to ten extra FTRANs, which also change the recorded column density and so later decisions;
- may print `HEkk::debugPrimalSteepestEdgeWeights ...` to standard output.

The port does the same, because the reference does. Its draw loop would not end without a nonbasic variable; the port has a `cxx::ub::endless` guard there that never fired.

**Other findings.**

- `correctPrimal` passes a `HighsInt` for `%d` (`HEkkPrimal.cpp:2121`), the H45 class. The line was never reached.
- No endless loop was seen in the primal simplex, so it has no stall guard.
- The gate found no port bug in the code of stages 7a to 7d.

**Gate.**

- **The solves that were rejected for calling the primal simplex are now compared.** The rejection class is gone.
- **Generator:**
  - the primal strategy (`simplex_strategy = 4`) is set in about a third of the programs and can be chosen between solves;
  - new option key 32, `simplex_primal_edge_weight_strategy` (choose, Dantzig, Devex, steepest edge);
  - the primal bound perturbation multiplier is varied;
  - the dual cleanup level is the default in 70% of the programs (15% before), and `allow_unbounded_or_infeasible` is false in 60% (10% before).
- **`hekk_solve_primal_edges_match`** (124 programs, 8 of them skipped on H47):
  - six LPs with each primal edge weight strategy, with and without bound perturbation and with phase 2 forced: phase 1 from an infeasible logical basis, primal unbounded (the ray is saved), infeasible, degenerate (bound shifts and the cleanup), free columns, and narrow boxes (bound swaps both ways);
  - an LP, found by search, where `useVariableIn` rejects the entering variable;
  - a row bound of 1e18, for `shiftBound`'s large-infeasibility report;
  - a 300×300 banded LP;
  - warm restarts after an iteration limit and after a callback interrupt;
  - feasibility tolerances at debug levels 0–3 and with analysis levels;
  - dual strategies on eight LPs where the dual calls the primal: for its cleanup at the default level, and after unbounded-or-infeasible.
- **Tools:** `hekk_panic_replay` can now write the whole log (`HIGHS_ORACLE_PANIC_LOG`) and step through a program with the basis checks after each operation (`HIGHS_ORACLE_PANIC_STEPS`).

**Sign-off.** All identical in both widths, with no NaN payload differences.

| Gate | Scale | Cases | Solves accepted | Dumps |
|---|---|---:|---:|---:|
| HEkk solve programs | 10× | 6,000 | 12,260 of 13,164 | 1.6 GiB |
| HEkk solve programs | 50× | 30,000 | 60,731 of 65,322 | 7.9 GiB |
| HEkk solve on the instance models | 10× | 990 | 1,356 of 1,411 | 1.1 GiB |
| HEkk solve on the instance models | 50× | 4,950 | 6,800 of 7,090 | 5.4 GiB |
| HEkk solve edges | fixed | 90 | all | 114 MiB |
| HEkk primal edges | fixed | 116 (+8 skipped) | all | 26 MiB |

At 50×, 20,791 accepted solves of the random programs use the primal strategy, and in 5,884 others the dual called the primal simplex and it iterated.

The 4,591 solves rejected at 50×:

- 1,769 on the H47 rule above;
- 1,124 have no columns and 963 no rows (H44);
- 423 stop on an H48 guard;
- 101 where `HEkkDual::initSlice` reads past the matrix starts;
- 204 leave the basis inconsistent (H44: a refactorisation record of another basis);
- 7 panic in the port.

**The seven panics, checked one by one.** All are an index past a row in `HighsSparseMatrix::update`.

- Two are PAMI (H49).
- Five are the serial dual after a status clear (`invalidate()`, `clearEkkAllStatus()`) or a new logical basis, when the factor still holds a refactorisation record in use. The solve sets the basis, and the factor rebuilds the old basis from the record and overwrites the basic variables. This is the H44 precondition from 7b; in HiGHS itself `moveLp` clears the record first. On three of them the port's log (at development level 2) is a prefix of the reference's log: the reference reads past the row and carries on. On another the reference crashes with a segmentation fault.

All Phase 7 tests pass at 10× in both widths.

**Mutants.** P7-M285 to P7-M353 are 69 mutants: 65 of `hekk_primal.rs`, three of the dual's call into the primal cleanup and one of the primal branch of `HEkk::solve`. None is in the dead code listed above. An Opus agent wrote and ran them in a copy of the tree.

The first run killed 64. Three of those (P7-M307, P7-M315 and P7-M344) make a solve hang and are killed by the runner's time limit. Two survivors were killed by edge cases added for them, in the new test `hekk_solve_primal_mutant_edges_match` (6 programs):

- P7-M289 (the dual of the primal's cleanup runs with cost perturbation), by an infeasible 2×3 LP found by search. Its cleanup leaves a large infeasibility, so the nested dual is not near-optimal. The case uses Devex weights in the dual: then the nested dual sets every member it reports, and the H47 rule does not reject it.
- P7-M305 (a small entering dual still counts as infeasible), by a 2×3 LP whose entering dual is above the tolerance in `rebuild` and below it after the FTRAN, so `useVariableIn` rejects it.

**Result: 66 killed and 3 that survive.**

- **P7-M351** is equivalent: the dual's cleanup calls the primal with `solve(false)`. The dual gets there only after CHUZR found no infeasible row following a fresh rebuild, so there are no primal infeasibilities, and then the flag changes nothing.
- Two are not reached by the gate:
  - **P7-M323** leaves the update-dual timer running. The simplex clocks run only with the solver-time analysis, which the gate never switches on because its reports print wall-clock times.
  - **P7-M329** lets `correctPrimal` shift bounds when perturbation is not allowed. It needs a phase 2 rebuild that finds a basic value outside its bounds after the cleanup. Probes found none in 8,192 cleanups and 120,000 solves at a tolerance of 1e-10.

The mutation runner now starts each test run in its own session and kills the whole group at the time limit. Before, only cargo was killed, and the hung test binary kept a core busy.

**Next: stage 7f**, `solveLpSimplex` (below).

## Stage 7f: solveLpSimplex

An Opus agent wrote the port and the gate from a brief; the review, the 50× runs and the classification of the panics are from the main session.

**Ported** (about 1,400 lines of Rust):

- **`simplex/happ.rs`** (all of `HApp.h`): `solveLpSimplex` and `returnFromSolveLpSimplex`. That is the scaling choice, dualize and permute, the solve in the scaled space, the three unscaled-solution strategies with their re-solve and cleanup, and the transfer of status, info, solution and basis.
- **`lp_data/highs_lp_solver_object.rs`** (`HighsLpSolverObject`): the LP, basis, solution, info and `HEkk` as `&mut`, and the callback, options and timer as the shared handles `HEkk` already keeps.
- **The functions moved from Phase 5:**
  - `formSimplexLpBasisAndFactor`, its return function, `accommodateAlienBasis` and `resetModelStatusAndHighsInfo(solver_object)` in `highs_solution.rs`;
  - `getRangingData` in `highs_ranging.rs` (about 620 lines);
  - `debugHighsLpSolution` in `highs_solution_debug.rs`.
- **`HighsProfiling`** (struct in `hstruct.rs`, methods in the new `lp_data/highs_interface.rs`). `returnFromSolveLpSimplex` reads its sub-solver switch without a null check, so it had to be real, not a placeholder. MIP profiling waits for Phase 11, and the reports for Phase 8.

**Two port-only flags in `HEkk`.**

- **`nla_lp_incumbent_`.** After `setNlaPointersForLpAndScale(incumbent)`, the original's NLA reads the incumbent LP of the solver object. The port's NLA takes the LP with each call, so the flag records which one the original would read. `debugNlaCheckInvert`, `debugRetainedDataOk` and the FTRANs of `getRangingData` follow it.
- **`solve_frame_indeterminate_`** (H47 again). Inside `solveLpSimplex`, `HEkk::solve` runs in a frame that the calls before it have written. The shim can zero the stack before `solveLpSimplex`, but not between those calls. So in real use the members without initialisers hold what earlier calls left:
  - `dualInfeasCount` decides the phase of a dual solve that starts dual feasible with unperturbed costs and is not forced to phase 2. The port writes a note there, and the generator rejects the solve.
  - The pivot data copied into the analysis decides nothing. The 7f gate does not dump the analysis and keeps `highs_analysis_level` at 0 or 1; program 4 still compares the analysis.

**Port bugs found in earlier stages.**

- **`HEkk::move_lp` (7b)** took the incumbent LP with `std::mem::take`, which leaves a default LP. C++'s `std::move` empties the containers but keeps the scalars: the dimensions, `is_scaled_` and `scale_.has_scaling`. `solveLpSimplex` reads them after `moveLp`. The port now has `HighsLp::move_out` with libstdc++'s moved-from state. The 7b gate did not see this, because it never dumped the LP that was moved from.
- **`debug_retained_data_ok` (7c)** checked the invert with the solver's LP where the original uses the NLA's.

**Upstream findings** (H51 to H56 in PLAN.md §8; each is a note in the port, and the generator rejects the case).

- **H51: `HEkk::undualize` keeps the dual LP's factor state.** It clears `has_invert` and `has_nla`, but not `has_fresh_invert` and `has_dual_steepest_edge_weights`. The primal solve that follows then:
  - skips the factorisation, because `computeFactor` returns at once on a fresh invert, and solves with the factor of the dual LP's basis;
  - keeps steepest edge weights sized for the dual LP's rows.

  When the dimensions differ it reads and writes past those arrays. On replay the reference aborted with heap corruption on two programs. Reached with `simplex_dualize_strategy` on or choose (the default is off).
- **H52: the dual LP is moved back as the user's LP.** With scaling, the direct unscaled-solution strategy and dualize, `moveBackLpAndUnapplyScaling` runs before any solve, when the `HEkk`'s LP is already the dual (`HApp.h:357`). The dual becomes the incumbent LP and is unscaled with the primal's scale factors, which are read out of range when the dual has more columns. **This reproduces with the reference CLI:** `simplex_dualize_strategy = 1` and `simplex_unscaled_solution_strategy = 2` on afiro end with "Solve error", and `Highs` then holds an LP of 32 rows instead of 27.
- **H53: `debugRetainedDataOk` reads a moved-from LP.** After `formSimplexLpBasisAndFactor` (as `Highs::getBasicVariables` calls it), the NLA still points at the `HEkk`'s LP, which has been moved back. At debug level 2 or more the next `solveLpSimplex` checks the invert through it. **This reproduces through the public API:** `setBasis` with an optimal basis of afiro, `getBasicVariables`, then `run` at `highs_debug_level = 2` crashes with a segmentation fault (`docs/upstream/h53-repro.cpp`).
- **H54: `getRangingData` reads `dxi_inc[-1]` or `dxi_dec[-1]`** for a nonbasic free variable when only one of the two ratio tests found a row (`HighsRanging.cpp`, the regular branch).
- **H55: a failed `formSimplexLpBasisAndFactor(only_from_known_basis = true)` leaves an inconsistent basis.** `HFactor::build` has already replaced singular columns by logicals in `basicIndex_`, `nonbasicFlag_` is unchanged and `has_basis` stays set. This one is from reading the source; the reference was not crashed for it.
- **H56: `accommodateAlienBasis` with more basic variables than rows** can replace a singular column by the logical of a row that does not exist and write past `row_status`. With no rows, `HFactor::build` reads past `col_link_first` (the reference crashed on replay). `Highs::setBasis` does not get there.

The drafts for upstream are in `docs/upstream/H50-H56-primal-dualize-ranging.md`. H51 works in ordinary runs: the stale state needs a dual LP solve that ends on a fresh factorisation, and nine Netlib models solved normally with dualize on through the CLI.

Also noted: the simplex never sets `kObjectiveTarget`. `HEkkPrimal` computes `objective_target_` and never uses it, so those branches of `solveLpSimplex` cannot run.

**Gate: program 5, the LP solver object.** New files: `shim/phase7f.cpp`, `shim/phase7_common.h` (the helpers moved out of `phase7.cpp` unchanged) and `tests/phase7_mods/lp_solver.rs`. The state is what `Highs` keeps for an LP: the LP, basis, solution, info, `HEkk`, callback, options, timer, ranging, profiling and model status. All of it is dumped after every operation.

- **Operations:**
  - load an LP (random or an instance), with the clears of `Highs::passModel`;
  - options: the program 4 keys and `simplex_scale_strategy` 0–5, `simplex_unscaled_solution_strategy`, `simplex_dualize_strategy`, `simplex_permute_strategy`, `simplex_crash_strategy`, `allowed_matrix_scale_factor`, `objective_target`, `log_dev_level`;
  - a HiGHS basis as given, and an alien basis as `Highs::setBasis` takes it (wrong sizes, singular, incomplete, over-full);
  - `solveLpSimplex` with the per-iteration trace, interrupts and the zeroed stack;
  - `formSimplexLpBasisAndFactor`, `accommodateAlienBasis`, `getRangingData` (with the ranging file), `debugHighsLpSolution` at debug levels 0–3, `resetModelStatusAndHighsInfo`;
  - cost and bound changes with the invalidations `Highs` makes, then a warm solve;
  - profiling switched on and off.
- **`lp_simplex_programs_match`:** random programs with a shadow run on the port, as in program 4.
- **`lp_simplex_on_instances_match`:** the 40 pure LPs of `check/instances` with rows and at most 3,000 variables and rows, rotating through the scaling strategies, dual, primal and choose, dualize, permute and the unscaled-solution strategies. Each run solves, gets ranging, and sometimes checks the solution or changes costs and solves again.
- **`lp_simplex_edges_match`** (75 programs):
  - empty LPs and LPs without rows or columns;
  - feasible, infeasible, unbounded, free-only and fixed-variable LPs with each strategy and scaling strategy, at debug levels 0–3;
  - unbounded-or-infeasible both ways;
  - dualize and permute;
  - a time limit of −1, an iteration limit of 0 and an interrupt, each with a warm re-solve;
  - objective bounds;
  - alien bases;
  - ranging on a degenerate optimum, minimising and maximising;
  - six LPs, found by search, whose scaled optimum is infeasible after unscaling, with each unscaled-solution strategy.

**Sign-off.** All identical in both widths, with no NaN payload differences.

| Gate | Scale | Cases | `solveLpSimplex` accepted | Dumps |
|---|---|---:|---:|---:|
| LP solver object programs | 10× | 3,000 | 7,304 of 7,589 | 0.8 GiB |
| LP solver object programs | 50× | 15,000 | 36,049 of 37,486 | 4.0 GiB |
| LP solver object on instances | 10× | 1,200 | 1,661 of 1,680 | 2.4 GiB |
| LP solver object on instances | 50× | 6,000 | 8,405 of 8,502 | 11.7 GiB |
| LP solver object edges | fixed | 75 | all | 9 MiB |

The 1,437 solves rejected in the random programs at 50×:

- 603 on H51 and 71 on H52;
- 444 with no columns and 71 with no rows (H44);
- 95 on H53 and 71 on H55;
- 51 on an H48 guard and 27 where `initSlice` reads past the matrix starts;
- 4 panics, all PAMI's rollback (H49), now reached through `solveLpSimplex`.

On the instances, all 97 rejections are H51 or H52. In the random programs, one `formSimplexLpBasisAndFactor` call also panicked: `analyseMatrixSparsity` on an LP with an empty dimension, the out-of-domain case known from Phase 5.

All Phase 7 tests pass at 10× in both widths.

**Mutants.** P7-M354 to P7-M426 are 73 mutants, written and run by an Opus agent in a copy of the tree:

- 20 of `happ.rs`;
- 25 of `get_ranging_data`;
- 10 of the basis-and-factor and alien-basis functions;
- 3 of `debug_highs_lp_solution` and 4 of the profiling;
- 11 of `move_lp`, the `nla_lp_incumbent_` flag and the port-only notes.

All 73 were first applied together and compiled, so that a build error cannot pass for a kill. The first run killed 65. Two survivors were killed by edge cases added for them (`lp_simplex_mutant_edges_match`, in `tests/phase7_mods/lp_solver_mutant_edges.rs`):

- P7-M369 (the objective-bound re-solve keyed on primal infeasibilities), by a badly scaled LP with the direct strategy and an objective bound just below the optimum;
- P7-M426 (the H54 note dropped), by a one-row LP whose free nonbasic column finds a row in one direction only. Without the note the port keeps the ranging, and the reference's read at index −1 gives another dump: the note is needed.

**Result: 67 killed and 6 that survive, all equivalent.**

- **P7-M418** runs the ranging FTRAN on the incumbent LP always. Where the flag is false, the NLA has no scale pointer and reads only the row count, which both LPs share.
- **P7-M420 to P7-M423** drop the notes for H53, H51 (twice) and H52. The programs that reach them then panic on the short arrays, and the generator rejects a panic like a note. Two instance solves with a stale factor of the right size ran to the end and matched the reference.
- **P7-M425** drops the H47 note on `dualInfeasCount`. A new edge reaches it in five programs, and in all five the reference's indeterminate value happened to give phase 2, as the port's zero does. A probe that forces phase 1 there changes the dumps, so the note stays.

**The closing rerun of the solver mutants.** P7-M215 to P7-M353 (stages 7d and 7e, 139 mutants) were run again with the final gate. Two outcomes had changed, because the 7e generator draws other programs:

- P7-M237 (the objective bound without the sense) survived: maximisation with a finite objective bound had become rare.
- P7-M260 (PAMI's rollback keeps the iteration count) no longer hung, and survived: the only rollback left was in a solve the generator rejects.

A new test, `hekk_solve_rerun_mutant_edges_match`, has a maximisation LP with objective bounds and three badly scaled LPs, found by search, where PAMI rolls back in an accepted solve. It kills both, and also P7-M261 (the rollback keeps the flips), which 7d had to list as unreached.

P7-M1 to P7-M214 (stages 7a to 7c) were last run at the end of 7c. For this sign-off only their patterns were checked against the current sources; three had become ambiguous (P6-M72, P6-M74 and P7-M153, each matching a second place) and were made longer.

**Phase 7 result.** Of its 426 mutants, 407 are killed and 19 survive: 13 equivalent and 6 not reached by the gate (P7-M230, P7-M267, P7-M270, P7-M273, P7-M323 and P7-M329, each with its reason in `tools/mutants.py`).

## Phase 7: sign-off

- **Scope:** all of `highs/simplex` (20,200 lines of C++) and the functions moved in from Phases 5 and 8.
- **Gate (PLAN.md §5):** per-iteration trace equality for every serial strategy, and the final state bitwise.
  - On random programs: 30,000 `HEkk` programs and 15,000 solver-object programs at 50×, in both widths.
  - On the instance models: `HEkk::solve` on the models of `check/instances`, and `solveLpSimplex` on the 40 pure LPs with at most 3,000 variables and rows, rotating through dual, primal and choose, the scaling strategies, dualize and permute.
- **Hazards found in the phase:** H44 to H56. Four have reproducers against the unmodified library: H52 (CLI), H53 (public API), and H48 and H49 through the test harness.
- **Open:** PAMI and SIP run with the serial semantics of one thread (R11); more threads are Phase 15.

**Next: Phase 8**, the LP driver ([phase8.md](phase8.md)).
