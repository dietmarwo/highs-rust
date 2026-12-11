# highs-rust: work log for Phase 8

Started 8 December 2026 · Upstream HiGHS v1.16.1 (`ae2dc9ee98`) · Previous log: [phase7.md](phase7.md)

Dietmar asked to continue with the LP driver and to use Opus for the implementation. Phase 8 is the `Highs` class and what sits directly around it: 35 files and about 21,000 lines of C++.

**How the work is divided.** From stage 7e on, Opus agents write the port and the gate code, each from a written brief with the scope, the rules, the machine limits and a definition of done. The main session (Fable) writes the plan and the briefs, reviews the reports, reruns the gates at 10× and 50× in both widths, classifies every panic, checks upstream findings against the source and the reference, and writes the logs. Mutation checks run in a copy of the tree, so that a mutated source never meets another agent's build.

## Where the work stands, and how to resume

**Phase 8 is finished** (9 December 2026); the sign-off is the last section of this log.

- **On GitHub (`dietmarwo/highs-rust`):** the port is on `main`, merged from the branch `highs-port` by pull request. The branch `wip-phase8` holds unverified backups made during the work and can be deleted.
- **On the work machine:** `/home/claude/highs-rust` is the working tree; `/home/claude/snap/` has a tarball per finished stage; `/home/claude/out/*.patch` are the patches of the mutation checks (all merged).
- **Next:** Phase 9 (presolve), see PLAN.md.
- **For later phases, what kept the work safe:** an agent that stops at a usage limit or a restart keeps its files and its transcript, and a message to it resumes it; long runs are restartable scripts with a marker file per step; mutation checks run in a copy of the tree, never in the working tree; the verified state goes to the pull request branch after each stage, and the working tree to a backup branch in between.

## Scope and stages

The stage plan is PLAN.md §6b. The `Highs` class also drives presolve, IPX, PDLP, MIP and QP. Until their phases, each such call is a stub that calls `cxx::ub::not_ported`: a rejection inside a gate, a panic outside. The Phase 8 gates therefore run LPs without presolve and with a simplex solver.

| Stage | Upstream | C++ lines | Status |
|---|---|---:|---|
| 8a | `HighsSolve.cpp`, `HighsSolverSelect` and its models, `highs::parallel` (serial), `HighsExternalApi::isAvailable` | about 4,600 | ✅ (see below) |
| 8b | The `Highs` class without solving | about 4,500 | ✅ (see below) |
| 8c | `Highs::run` for an LP without presolve | about 3,500 | ✅ (see below) |
| 8d | Model changes | about 2,900 | ✅ (see below) |
| 8e | Basis and analysis API, IIS, multi-objective | about 4,500 | ✅ (see below) |
| 8f | `app/RunHighs` | about 1,000 | ✅ (see below) |

## Stage 8a: solveLp and solver selection

**Ported** (about 4,200 lines of Rust, 1,800 of them generated):

- **`lp_data/highs_solve.rs`** (all of `HighsSolve.cpp`): `solveLp`, `solveLpWithSelection`, both `solveUnconstrainedLp`, `assessExcessiveObjectiveBoundScaling`, `useHipo`, `checkOptimality`, and `solveQp` and `solveMip` up to their first call into a solver that is not ported.
- **`util/highs_solver_select.rs`:** the LP features (`computeLpFeatures`, 260 lines of counts, norms and ratios) and `selectSolver`.
- **`util/highs_solver_select_models.rs`:** the fitted models that choose between dual simplex, IPX and HiPO. They are gradient-boosted trees stored as constant tables (`HighsSolverSelectModels.h`, 2,000 lines). `tools/gen_solver_select_models.py` generates the Rust file: it copies each number's decimal text and checks every table's length.
- **`parallel/mod.rs`:** `highs::parallel` with one thread (R11). A spawned task waits for its `sync` and the newest runs first; above 8,192 tasks on the deque a spawn runs at once; `for_each` splits at `(start + end) >> 1` and runs the halves in ascending order. The inline emulations in the dual simplex stay as they are: they are gated and mutation-tested, and 8a did not need to change them.
- **`highs_external_api.rs`:** `isAvailable`. In the reference build no extra (HiPO, GPU) is available, and the gate checks that through the shim.
- `HighsMipSolverObject` and `HighsQpSolverObject`.

**Stubs.** Each is one call, with the original's code around it in place:

- `solveLpIpx` (Phase 10), `solveLpCupdlp` and `solveLpHiPdlp` (13), `solveLpHipo` and `solveQpHipo` (14), `solveQpAsm` (12);
- the `HighsMipSolver` constructor in `solveMip` (11);
- a scheduler with more than one thread (15).

Not ported: the conversion of C++ exceptions to a status in `solveCatchCall`, because the port's solvers throw nothing.

**Upstream findings** (H57 to H60 in PLAN.md §8).

- **H57: `solveMip` does not restore `objective_bound`.** It sets the option to infinity "for the duration of the MIP solve" and saves the old value in a local that is never used (`HighsSolve.cpp:1127`). The agent confirmed it through the public API of the reference: set `objective_bound = 10`, run a small MIP, and `getOptionValue` returns infinity.
- **H58: `solveLp` uses its message as a format string** (`HighsSolve.cpp:173`). Every caller passes a literal today, so it is latent.
- **H59: preconditions of `highs::parallel` that are only asserted.** `num_threads` before the scheduler starts dereferences a null deque; `cancel` with more than 8,192 tasks writes past the task array; `for_each` with a grain below one recurses without end.
- **H60: `relativeNumberOfAlmostIdentical` sorts values that can be NaN** (`HighsSolverSelect.cpp:37`), which `std::sort` does not allow.

No port bug was found in earlier phases.

**Gate.**

- **Program 5, extended** (`shim/phase7f.cpp`, `tests/phase7_mods/solve_lp.rs`). New operations:
  - `solveLp(message)`, traced per iteration like `solveLpSimplex`;
  - both `solveUnconstrainedLp`;
  - `assessExcessiveObjectiveBoundScaling` on a model of its own (LP, integrality, Hessian) with the user scales;
  - `checkOptimality`, `useHipo`, and `solveQp` up to its stub;
  - options: `solver` (simplex, choose, ipm, ipx, hipo, pdlp, hipdlp, qpasm and an invalid name), `solver_select_strategy` 0–8, `solver_select_require_basis`, `run_centring`, `run_crossover`, `hipo_stop_if_no_memory`, `solve_relaxation`, the MIP solver options `useHipo` reads, and the user scales.
- **`solve_lp_programs_match`, `solve_lp_on_instances_match`** (all 109 instance models, the MIPs as their LP relaxations) and **`solve_lp_edges_match`** (223 programs: unconstrained LPs of every column kind, every selection strategy with few nonzeros, a useful basis or no rows, large LPs where a fitted model chooses the simplex, the scaling assessment on twelve scale variants, every branch of `checkOptimality`).
- **A new test binary, `tests/phase8.rs`** with `shim/phase8.cpp`:
  - the LP features, the feature vector and names, and the selected solver for every strategy, on the 109 instance models (column-wise and row-wise), 160,000 random LPs at 10× and 70 edge LPs around the nonzero thresholds;
  - the model tables themselves;
  - the trees: `evaluateModel` is static in the reference, so it is reached through `selectSolver` on LPs whose features are placed near the trees' thresholds. Strategy 1 reaches all 1,131 leaves, strategy 2 reaches 854 of 1,115;
  - the serial `parallel` module against the reference with one thread: `for_each` ranges, nested task groups, and a deque that overflows.

**Sign-off.** All identical in both widths, with no NaN payload differences.

| Gate | Scale | Cases | `solveLp` accepted | Dumps |
|---|---|---:|---:|---:|
| solveLp programs | 10× | 6,000 | 12,590 of 14,958 | |
| solveLp programs | 50× | 30,000 | 62,907 of 75,220 | 7.2 GiB |
| solveLp on instances | 10× | 3,270 | 1,149 of 1,667 | |
| solveLp on instances | 50× | 16,350 | 5,847 of 8,400 | 7.2 GiB |
| solveLp edges | fixed | 223 | | 26 MiB |
| Solver selection, random LPs | 10× | 160,000 | | |
| Fitted models through `selectSolver` | 10× | 230,000 | | |
| Solver selection on instances and edges | fixed | 109 + 70 | | |
| `for_each` and task groups | 10× | 2,001 + 15,000 | | |

Of the 62,907 accepted solves in the random programs at 50×:

- 44,146 go to the simplex without selection, and 12,235 are unconstrained;
- 6,447 go through the selection and it chooses the simplex (strategies 1, 2, 4, 7 and 8);
- in 79 the selection chooses IPX, that solve returns an error before its solver call (a failed LP assessment at a debug level), and the fallback to the simplex runs.

The 12,313 rejected ones:

- 11,476 on a stub: IPX 8,427, the two PDLP solvers 3,049;
- 834 on the hazards known from Phase 7 (H48, H51, H52, H53, H55);
- 3 panics in PAMI's rollback (H49).

On the instances, all 2,553 rejections are the IPX stub: strategies 3, 5 and 6 choose an interior point solver for most models.

Ten operations of the 7f plumbing also panic at 50× (`formSimplexLpBasisAndFactor` on an LP without rows, and ranging after a basis was set without the status reset that `Highs::setBasis` makes). They are states `Highs` itself guards against, and they are rejected.

**Mutants.** P8-M1 to P8-M89 are 89 mutants, written and run by an Opus agent in a copy of the tree:

- 36 of `highs_solve.rs`: the selection, the dispatch, `solveUnconstrainedLp`, the scaling assessment, `checkOptimality`, `useHipo`, `solveQp`;
- 31 of `highs_solver_select.rs`: the features, the vector order and names, the trees, the heuristic, the strategy mapping;
- 6 of the model tables, one value each: a root, a feature index, a threshold, a leaf value, a learning rate, the nonzero limit;
- 13 of `parallel/mod.rs`: the split, the grain comparison, the order of `sync`, cancelling, the overflowing deque, the task group;
- 3 of `highs_external_api.rs`.

All were applied together and compiled first. The first run killed 82. Three survivors were killed by edge cases added for them:

- P8-M21 and P8-M24 (a dual exactly at the tolerance in `solveUnconstrainedLp`), by `solve_lp_mutant_edges_match`: one-column LPs whose cost is exactly plus or minus the dual feasibility tolerance, for each kind of column, minimising and maximising;
- P8-M63 (the heuristic ignores the share of dense rows), by `solver_select_mutant_edges_match`: LPs that are dense only through a few long rows, at the 1% boundary.

**Result: 85 killed and 4 that survive.**

- Three are equivalent:
  - **P8-M29** multiplies `min_hessian_value` where the original divides. The value is not read afterwards.
  - **P8-M50** lets `relativeNumberOfAlmostIdentical` leave early for one value too. With one value the loop counts nothing and returns zero as well.
  - **P8-M57** tests `left[node] > 0` for an inner node. No table has a left child of index zero.
- One is not reached: **P8-M12** (the status Unknown no longer counts as undecided after an IPM solve). It needs an interior point solve that returns, which is Phase 10.

**Stage 8a is closed.**

## Stage 8b: the Highs class without solving

**Ported** (about 3,600 lines of Rust):

- **`highs.rs`** (`Highs.h`): the struct with upstream's members in upstream's order, the constructor, the inline methods and the version functions. Options, callback and timer are the shared handles that `HEkk` and the solver object already use, so `run` can pass them on.
- **`lp_data/highs.rs`** (the 8b part of `Highs.cpp`, 2,300 lines), in the file's order:
  - construction and clearing: `clear`, `clearModel`, `clearSolver`, `clearSolverDualData`, `releaseMemory`;
  - options: every `setOptionValue` form, `readOptions`, `passOptions`, `resetOptions`, `writeOptions`, the getters, `optionChangeAction`;
  - info and run data, with `writeInfo` and `writeRunData`;
  - every `passModel` and `passHessian` form, the linear objectives, the names;
  - files: `readModel`, `writeModel`, `writePresolvedModel`, `matrixImage`, `readBasis`, `writeBasis`, `writeSolution`, `readSolution`, `assessPrimalSolution`, the log file;
  - the getters, the seven status strings, `logHeader`, `reportModel`;
  - the state helpers: every `invalidate*`, `newHighsBasis`, `forceHighsSolutionBasisSize`, `returnFromHighs` with all its checks;
  - both `setSolution` and both `setBasis` forms.
- **`lp_data/highs_deprecated.rs`** and the deprecated inline methods.
- **`io/load_options.rs`** (`LoadOptions.cpp`), which `readOptions` needs.
- **Ported ahead:** `getRangingInterface` (8e), because `writeSolution` with ranging calls it; the profiling set-up that `setBasis` uses for an alien basis.
- **Placeholders** for members of later phases, each holding only what 8b's methods read or reset: the presolve component (Phase 9), the ICrash info and the IIS data.

**API form** (PLAN.md §10): methods return `HighsStatus` as upstream does. A pointer that may be null is an `Option`, an array is a slice. C++ overloads get distinct names (`set_option_value_int`, `pass_model_lp`, `set_solution_sparse`, …). Column, row and model names are bytes; option names and file names are `&str`.

**Port bugs found in earlier phases** (all fixed, and Phases 3, 4, 5 and 7 rerun in both widths):

1. **`IStream::open` (Phase 5)** failed on a directory. libstdc++ opens a directory and the first read meets the end of the file, which gives another message in `readBasis`.
2. **The matrix picture writer (Phase 4)** panicked on a matrix that is not column-wise, where the original reads outside its arrays. It now notes and returns an error (H64).
3. **`analyse_matrix_sparsity` (Phase 5)** panicked with no rows, where the original reads `CatK[-1]`. Now a note (H63).
4. **`write_mps` (Phase 4)** read zero for a missing Hessian entry without a note (H24).
5. **`set_local_option_value_string` (Phase 3)** assumed that the scanned character count is zero when `sscanf` matches nothing. In the reference it is uninitialised (H62).
6. **Closing a log file (Phase 3)** only dropped one handle, so copies of the log options went on writing to a file the original has closed. The stream is now shared and `fclose` is modelled; a write after the close is a note (H61).

**Upstream findings** (H61 to H64 in PLAN.md §8; drafts in `docs/upstream/H61-H64-highs-class.md`).

- **H61: `readOptions` writes through a log file it has closed.** An options file that sets `log_file` and then has an error is enough when a log file is already open. Valgrind confirms the use after free on the unmodified library through the public API (`docs/upstream/h61-repro.cpp`); in the gate the reference crashed.
- **H62: an integer option set from "", "+" or "-"** reads two uninitialised variables, so whether the call fails depends on the stack.
- **H63: `passModel` with the model-data analysis level** analyses the LP before it is checked.
- **H64: `matrixImage` on a row-wise matrix** reads and writes outside its arrays.
- H56 is confirmed in `Highs::setBasis` for an LP without rows.

**Gate: program 8, a `Highs` object** (`shim/phase8.cpp`, `tests/phase8_mods/highs_object.rs`). The reference side uses the real `Highs` object through its public API.

- **72 operations**, one for every ported public method, with invalid arguments on purpose: wrong dimensions, unknown names, wrong types, null arrays, bad files, every enum value.
- **After every operation** the dump holds the status and outputs and the whole state through the getters: model status, LP, Hessian, basis, solution, every info record, options, run data.
- **Logs** on three routes, each compared byte for byte: the console (the C `stdout` is swapped for a memory stream), the log callback, and log files.
- **The header.** Upstream prints it once per process, behind a static flag inside the library. Each test first runs one fixed program on both sides that prints the header on all three routes and compares it; after that both flags are set.
- **Files.** Each program has its own directory, the same one for the generator's shadow run and for the comparison, and every file in it is compared after the object is destroyed.
- **Times.** The run clock never starts in 8b, so all times are zero and compared unmasked.
- **Solved states without `run`:** `setSolution` and `setBasis` with generated values, and solution and basis files read back.
- **Tests:** `highs_object_programs_match`; `highs_object_on_instances_match` (all 111 files of `check/instances`: read, report, write in every format, read back, pass through every `passModel` form); `highs_object_options_match` (every option through every setter with valid, boundary and invalid values, then written, read and reset); `highs_object_edges_match`; `highs_object_header_match`.

**Sign-off.** All identical in both widths, with no NaN payload differences. The whole gate (Phases 1 to 8) passes at 1× in both widths.

| Gate | Scale | Cases | Dumps | Files compared |
|---|---|---:|---:|---:|
| Highs object programs | 10× | 1,500 | 0.6 GiB | 3,795 |
| Highs object programs | 50× | 7,500 | | |
| Highs object on instances | 10× | 1,110 | 4.4 GiB | 10,654 |
| Highs object options | fixed | 28 | 92 MiB | 254 |
| Highs object edges | fixed | 11 | 6 MiB | 48 |

Rejected operations at 10×: 48 in the random programs (solution and basis files outside the reader's domain, H35 and H37; `passModel` and `matrixImage` outside theirs, H63 and H64; H56; H62) and 763 on the instances, 752 of them fixed-format MPS files outside the domain of H21 and H23.

**Not reached:** the four error branches of `returnFromHighs` (8b's operations keep the state valid), the ranging part of `writeSolution` (it needs an optimal status, so it waits for `run`), and `solver = hipo`, whose message names the missing libraries and depends on the installation (H20).

**Mutants.** P8-M90 to P8-M243 are 154 mutants, written and run by an Opus agent in a copy of the tree. After a first 132, a coverage check showed public methods without a mutant on their main path, and 22 more were added. They cover every method group: options (18), setting a basis (12), files and model reports (12), names (11), solutions (9), linear objectives (8), info and run data (8), the model and Hessian forms (20), log files and the header (7), and the rest in smaller groups, including the five fixes in earlier phases. All were compiled together first.

The first run killed 127. Fourteen more are killed by the new test `highs_object_mutant_edges_match` (10 programs):

- the Hessian oracle check past its first error; the presolve status strings; solutions longer than the LP; a stale name hash after `clearModelNames`; the model name and the objective offset;
- ranging switched on in `writeSolution`. The old edge reached that path but wrote the same file twice, and files are compared at the end of a program, so the second write hid the first;
- the sparse `setSolution` inside its domain, asserted to be kept. Two mutants add a note there, so the shadow run had rejected the operation and nothing was compared;
- seven operations asserted to be rejected with a named note. Six of the port-only notes were never reached by the random programs (the `passModel` analysis, `passLinearObjectives`, the write to a closed log file, the matrix picture, `analyseMatrixSparsity`, H24). A seventh, the raw `passModel` reading past a short array, was reached about five times and still survived: the reference's reads past the vector happened to give what the port's zeros give.

**Result: 141 killed and 13 that survive.**

- Nine are equivalent, each with its proof in `tools/mutants.py`: P8-M94, P8-M101, P8-M142, P8-M161 (the write note of H56 is redundant: `returnFromHighs` has always sized the basis), P8-M169, P8-M171, P8-M196, P8-M198 and P8-M214.
- Four are not reached: P8-M166, P8-M168 and P8-M175 need an `HEkk` with a basis or an invert, which only a solve gives; P8-M206 needs a valid IIS (8e). The first three are to be tried again in the mutation check of 8c.

**Stage 8b is closed.**

## Stage 8c: Highs::run for an LP

**Ported** (about 3,400 lines of Rust; `lp_data/highs.rs` is now 4,800 lines):

- **From `Highs.cpp`**, in the file's order: `run`, `optimizeHighs`, `optimizeLp`, `optimizeModel` and all its phases (pre-checks, model modifications and their undo, the prepare step, completion of a solution), the LP path from `lpSetup` to `lpReportTimes`, `callSolveLp`, `callSolveMip`, `callSolveQp`, `returnFromOptimizeModel`, `reportSolvedLpQpStats`, `presolve`, `runPresolve`, `postsolve`, `runPostsolve`, `completeSolutionFromDiscreteAssignment`, the callback methods, `getDualObjectiveValue`, and the thread and profiling methods.
- **From `HighsInterface.cpp`:** `basisForSolution`, `zeroIterationCounts`, `callLpKktCheck`, `handleInfCost` and `restoreInfCost`, the user scaling (`userScale`, `userUnscale`, `userScaleModel`, `userScaleSolution`), `processedBoundsFindsInfeasibility`, `tryPdlpCleanup`, the profiling report.
- **`parallel`:** `initialize_scheduler` maps `threads = 0` to the number of cores as upstream does (`available_core_count`, read from `/proc` and `/sys`).

**Stubs** (one call each, with the code around it in place):

- presolve and postsolve: `PresolveComponent::init` and `run`, the postsolve stack's `undo` (Phase 9); the code after `undo` is ported;
- ICrash (9), crossover (10), the MIP solver and its presolve (11);
- `multiobjectiveSolve` and `writeIisModel` (stage 8e);
- a C callback and the extras library (15), and a scheduler of more than one thread (15).

So an LP run compares fully when presolve is off, or when the presolve step returns before its component (an empty LP, a timeout). MIPs and QPs compare up to their solver call, and MIPs as LPs with `solve_relaxation`.

**Two rules for the gate.**

- **Threads.** Each program starts without a scheduler and sets `threads = 1`. Compared are `threads = 1` and, once the scheduler runs, the calls that then keep it or report an error. `threads = 0` or more than one before a scheduler exists is rejected. Checked on the reference: with two workers, adlittle gives the same results for strategies 0, 1 and 4; only the scheduler line, the clocks and the thread count differ.
- **Time.** The port reads a real clock where upstream does. For the comparison:
  - time limits in generated programs are infinity, 0 and 1e-300, which decide without the clock (the last stops the simplex before its first iteration and makes presolve time out);
  - `timeless_log` is on, because the simplex decides by the clock whether to print a user log line;
  - only the number fields of twelve known time lines and records are masked, the same way on both sides, and the test prints how many: the run time, the four `Time` lines, the four lines of `lpReportTimes` with their percentages, the seconds at the end of a simplex log line, the three time records of the run data, and the run time in the dump;
  - **one exception to "never mask a whole line":** `lpReportTimes` prints "Strange: Solve time = …" when the timer overhead of a run exceeds ten per cent. Whether it appears is decided by the clock, so the line is removed on both sides and counted.

**Port gaps closed in earlier phases.** `HighsHessian::diagonal` panicked where upstream reads past the values (now the H65 note); `HighsCallback::clear` could not size the user solution without the back pointer to `Highs`.

**Upstream findings** (H65 to H67 in PLAN.md §8; drafts with reproducers in `docs/upstream/H65-H67-highs-run.md`). The first two were checked by the main session against the unmodified library.

- **H67: a warning from a file option makes `run` return without solving.** With `write_model_file` set and a model without names, `writeModel` warns, and `run` returns that warning with the model status still "Not Set". Each of the three file options also overwrites the status of the one before.
- **H65: a failed run with user scaling deletes Hessian entries for good.** `model_.assess` removes values that the scaling made small and warns; `run` treats that as an error and undoes the scaling, but not the removal. The next run reads past the Hessian values and the QP solver ends in an exception.
- **H66:** the logging callback gets an output struct with only the log type set.

**Gate: program 8, extended** (`tests/phase8_mods/highs_run.rs`). Ten new operations: `run`, `presolve`, `setCallback` with a recording callback that can interrupt at a chosen call, the two forms each of `startCallback` and `stopCallback`, `getDualObjectiveValue`, `postsolve`, and the scheduler calls. After a run the whole state dump of 8b applies, and the 8b operations go on with the solved state: the solution, basis and info writers, ranging, warm and hot starts, new models.

- **`highs_run_programs_match`:** random programs with several runs each.
- **`highs_run_on_instances_match`:** 43 LPs, 46 MIPs (mostly as relaxations) and 18 QPs of `check/instances`.
- **`highs_run_edges_match`** (19 programs): empty models; no rows or columns; infeasible and unbounded LPs; infinite costs in every branch; user scaling; warm and hot starts; alien bases; every callback type and interrupts; iteration and time limits; objective bounds; every presolve setting and solver name; every strategy with scaling, dualize and permute; files through options; runs after clears; MIPs and QPs up to their solvers; the error returns of `run` and `postsolve`.

**Sign-off.** All identical in both widths, with no NaN payload differences. The whole gate (Phases 1 to 8) passes at 1× in both widths.

| Gate | Scale | Cases | Runs accepted | Dumps |
|---|---|---:|---:|---:|
| Highs run programs | 10× | 3,000 | 16,394 of 19,631 | 0.9 GiB |
| Highs run on instances | 10× | 4,180 | 5,087 of 8,360 | 4.1 GiB |
| Highs run edges | fixed | 19 | 165 of 183 | 8 MiB |

Model statuses of the accepted runs in the random programs: Optimal 5,746, Unbounded 4,074, Empty 2,443, Infeasible 1,670, Not Set 850, Unknown 471, Solve error 428, Time limit 297, Iteration limit 261, and smaller counts for the others.

The 3,237 rejected runs of the random programs:

- 2,634 on a stub: the MIP solver 1,105, multi-objective 445, QP 305, presolve 223, the interior point and PDLP solvers 322, threads 117, ICrash 115, the IIS model file 2;
- 552 on the gate's own domain, 530 of them with `timeless_log` off;
- 51 on hazards: H48, H51 and H65.

On the instances the rejections are the MIP, QP and presolve stubs, and ten H48 guards. The H47 note on `dualInfeasCount` did not fire in any program.

About 200,000 time fields are masked in the random programs at 10×, and 3,600 "Strange" lines removed.

**Not reached:** everything after the presolve component, ICrash and the MIP, QP and interior point calls; the re-entry check of `optimizeModel` (it needs a callback that calls `run`); a few error returns that need a failing `assessLp` or `userUnscale` at that point.

**The programs at 50×** pass in both widths after two fixes that are described under stage 8d.

**Mutants.** P8-M244 to P8-M393 are 150 mutants, written and run by an Opus agent in a copy of the tree, over every function the gate can reach: `run` and the phases of `optimizeModel` (34), the LP path with `presolve` and `runPresolve` (34), `returnFromOptimizeModel` and the statistics report (14), the callbacks (13), postsolve and solution completion (11), threads and profiling (8), infinite costs (8), user scaling (13), `processedBoundsFindsInfeasibility` (6) and the rest in smaller groups. All were compiled together first. Nothing was written for code behind the stubs.

The first run killed 121. Eighteen more are killed by the new test `highs_run_mutant_edges_match` (8 programs): a failing and a warning assessment with user scaling; runs asserted to be kept or rejected (QPs, MIPs and their relaxation, the presolve settings and its timeout); callbacks stopped and cleared before a run; `postsolve` after a presolve timeout; hot starts from a shifted solution at two tolerances; an integer column with an infinite cost; inconsistent bounds at the tolerance; and the H65 sequence, asserted to be rejected for H65.

**Result: 139 killed and 11 that survive.**

- Four are equivalent (proofs in `tools/mutants.py`): P8-M293, P8-M320, P8-M348 and P8-M353. The proof for P8-M293 (the status that `lpFinish` sets is read only by a development log comparison) rests partly on a probe over the whole gate.
- Seven are not reached: P8-M294, P8-M342, P8-M344 and P8-M364 need presolve (Phase 9); P8-M315 and P8-M316 need the status unbounded-or-infeasible with the option off, which only the MIP solver or IPX return; P8-M289 shows only at analysis levels outside the gate's domain.
- **The three 8b mutants that needed a solve** (P8-M166, P8-M168 and P8-M175) are killed by the run gate. Their entries now use the filter `highs_`.
- **What the time masks hide** (so nothing was written there): a wrong percentage or time in `lpReportTimes`, and anything about the "Strange" line beyond its presence.

**Stage 8c is closed.**

## Stage 8d: model changes

**Ported** (about 2,300 lines of Rust): the whole model-change API of `Highs.cpp` and the first half of `HighsInterface.cpp`.

- **Adding:** `addCol`, `addCols`, `addVar`, `addVars`, `addRow`, `addRows`.
- **Changing:** the objective sense and offset; integrality, costs, column bounds and row bounds, each for one index and by range, set and mask; one coefficient.
- **Reading:** `getCols`, `getRows` (by range, set and mask) and `getCoeff`. The six output pointers of the C++ API are one `GetOut` struct of optional slices.
- **Deleting:** columns and rows by range, set and mask. The mask forms write the new indices back, as upstream does.
- **Scaling** a column or a row.
- **The interface functions behind them**, with the basis upkeep: `setNonbasicStatusInterface`, `appendNonbasicColsToBasisInterface`, `appendBasicRowsToBasisInterface`, `deleteBasisEntries`.
- Nothing was missing below: the LP utilities of Phase 5 and `HEkk`'s add, delete and `updateStatus` of Phase 7 were complete.

**What each change does to the solver state** (as ported, and compared after every call):

| Change | Basis | Solution, status, info | `HEkk` |
|---|---|---|---|
| Add columns | new ones nonbasic at the bound nearer zero | invalidated | cleared (no invert) |
| Add rows | new logicals basic | invalidated | cleared |
| Delete columns or rows | compacted; invalid only if a basic column or a nonbasic row went | invalidated | cleared |
| Costs | kept | invalidated | kept, with "new costs": the next run hot-starts |
| Bounds | nonbasic statuses re-derived from the new bounds | invalidated; a primal solution that stays feasible is kept when there is no basis | kept, with "new bounds" |
| Integrality | kept | only the model status | untouched |
| One coefficient | marked alien if the column is basic | invalidated | cleared |
| Sense | kept | invalidated | untouched |
| Offset | kept | kept; only the objective value moves | untouched |
| Scale a column or row | a negative scale swaps the bounds and flips Lower and Upper | invalidated | basis matrix invalidated |

**Two findings in earlier phases**, both from the gate.

- **H47 again, in PAMI (Phase 7).** `HEkkDual::multi_chooseAgain` has no initialiser, and `majorChooseRow` reads it first when the first major iteration of a solve finds updates on the factor, which is the normal case for a hot start. The value decides whether PAMI chooses rows at all. In a 10× run the reference hung in `majorChooseRow`; alone, the same program ran through, and valgrind reports the conditional jump on an uninitialised value. The port now tracks whether the member has been set and writes a note where the solver's frame is indeterminate.
  - **This also explains a mismatch the main session's 50× run of 8c had found** before the fix was in: in case 4,633 of the run programs, the reference made one phase 1 iteration where the port made none, and only in sequence, not when the program was replayed alone. The int32 run of the same programs did not finish in 55 minutes. Both are this read.
- **H34, now through the public API (Phase 5).** After all rows or columns of a named model are deleted, the names vector is empty but keeps its buffer, and `assessBounds` prints the stale name for a new row. The port passes an empty slice there and notes the read.

**Gate: program 8, extended** (`tests/phase8_mods/highs_changes.rs`; operations 82 to 123, one per method or overload).

- **Arguments are wrong on purpose** in a share of the calls: reversed and out-of-range intervals; sets that are unsorted, duplicated or out of range; masks that are short or hold other values than 0 and 1; null arrays; infinite and NaN costs, bounds and coefficients; inconsistent bounds; every variable type; matrices with bad starts and duplicate indices; scale factors of zero, NaN and infinity.
- **Changes are mixed with runs:** solve, change, solve again from the modified basis, with the logs and the simplex callback compared as in 8c.
- **`highs_changes_programs_match`**, **`highs_changes_on_instances_match`** (104 models of `check/instances` with at most 20,000 nonzeros) and **`highs_changes_edges_match`** (12 programs: every argument error; the assessment of costs, bounds and matrices; adding to a solved, scaled LP and to a QP; bounds that move every nonbasic status; a basic column zeroed; deleting everything and adding it back; negative scales on a solved LP; changes after limited runs with user scaling and infinite costs).

**Sign-off.** All identical in both widths. The whole gate (Phases 1 to 8, with the command-line gate of 8f merged) passes at 1× in both widths.

| Gate | Scale | Cases | Runs accepted | Of them after a change | Dumps |
|---|---|---:|---:|---:|---:|
| Highs changes programs | 10× | 3,000 | 15,335 of 16,538 | 8,615 | 0.9 GiB |
| Highs changes on instances | 10× | 1,040 | 7,873 of 9,303 | 7,013 | 2.2 GiB |
| Highs changes edges | fixed | 12 | 88 of 89 | 81 | 7 MiB |

The 1,203 rejected runs of the random programs: 985 on a stub (the MIP solver 751), 183 on the gate's own domain, and 35 on hazards (H48 15, H34 10, the new H47 note 9, H49 1). On the instances, all 1,430 are the QP stub. The H47 note on `dualInfeasCount` did not fire.

**Not reached:** error returns that an earlier check in the caller always takes first, and the branch behind the constant `kExtendInvertWhenAddingRows`.

**The 50× runs, and two more fixes.** The main session ran the run programs (8c) and the change programs (8d) at 50× in both widths. Two runs did not pass at first:

- **The change programs, case 6,150: a stale name again (H34).** The reference printed "Row 0 (Row r4) has inconsistent bounds" and the port printed no name. The port tells an emptied names vector that still has storage from one that never had any by the vector's capacity, and that capacity had been lost: `HighsLp::move_out` (the 7f fix for `moveLp`) cloned the LP and emptied the original, where C++ moves the buffers. It is now a true move (`std::mem::take`, the scalars copied back, every container emptied), so a buffer survives the move into the `HEkk` and back, as in the original. It also saves a copy of the LP per solve.
- **The run programs in int32 did not end.** The port's shadow run was in the dual simplex at 470 million iterations on a 10×6 LP with a NaN cost. The reference does the same: with a NaN cost, `run` with a dual strategy does not return and ignores the time limit (checked on afiro and adlittle through the public API, `docs/upstream/h48-nan-cost-repro.cpp`; the primal simplex ends "Optimal"). `changeColCost` and `passModel` accept a NaN cost. The run generator now makes no run on a model with a NaN cost or matrix value, as the 8d generator already did.

With both fixes, Phases 7 and 8 pass at 1× and the four program runs pass at 50× (15,000 programs each), in both widths.

**Mutants** (an Opus agent in a copy of the tree): P8-M397 to P8-M524, 128 mutants. 41 are in the public methods of `highs.rs` (adding, sense and offset, integrality, costs, bounds, coefficients, the get functions, deleting, scaling), 79 in the interface functions (`addColsInterface` 11, `addRowsInterface` 6, the delete functions 16, the change functions 19, the scale functions 5, `setNonbasicStatusInterface` 8, the two append functions 10, the get functions 4), and 8 in the fixes of this stage (the H47 tracking and note, H34, `move_out`).

- **Killed: 115.** 105 at the first run, 10 by the new test `highs_changes_mutant_edges_match` (4 programs): null arrays that must be rejected before they are read; PAMI from a cold start (kept) and from a hot start (rejected for H47); `feasibleWrtBounds` after `setBasis()` with bounds moved by 1e-9; and stale row names after a solve (rejected for H34). The two note-dropping mutants (H47 in PAMI, H34) had survived the gate at 1×, where the notes did not fire.
- **Equivalent: 11.** P8-M440, M446, M454, M479 and M488 by reading the callee; P8-M507, M508, M511, M513, M515 and M516 are the upkeep of the simplex basis in the two append functions, which is dead code: `HEkk::addCols` and `addRows` clear the simplex basis right after (`kExtendInvertWhenAddingRows` is false).
- **Unreached: 2.** P8-M519 needs a PAMI phase 2 entered from phase 1 without a refactorisation; P8-M521 needs a matrix message about an illegal index after the names went stale, and every entry point rejects such a matrix first.

**8d is closed.**

## Stage 8e: basis and analysis API, IIS, multi-objective

**Ported** (about 5,400 lines of Rust; `lp_data/highs.rs` is now 6,600 lines and `highs_interface.rs` 5,100):

- **The basis API:** `getBasicVariables`, `getBasisInverseRow` (dense and sparse), `getBasisInverseCol`, `getBasisSolve`, `getBasisTransposeSolve`, `getReducedRow`, `getReducedColumn`, `getKappa`, and `putIterate` and `getIterate`.
- **Rays and ranging:** `getDualRay`, `getDualRaySparse`, `getDualUnboundednessDirection`, `getPrimalRay`, `getRanging`.
- **Model forms:** `getStandardFormLp` (`formStandardFormLp`) and `getFixedLp`.
- **IIS:** all of `HighsIis` (a new file `lp_data/highs_iis.rs`, 1,400 lines: the trivial tests, the row value bounds, the deletion filter `compute`, `setLp`, the checks and reports), `getIis`, `writeIisModel`, and the elasticity filter with `feasibilityRelaxation`.
- **Ill-conditioning** (`computeIllConditioning` with its two inner LPs) and `getObjectiveBoundScaling`.
- **Multi-objective optimisation** (`multiobjectiveSolve`, blended and lexicographic), which `run` now calls: the two stubs of 8c are gone.
- **`crossover`** up to its call into IPX (Phase 10).

**What the calls need and do** (as ported):

- **Basis solves, inverse rows and columns, reduced rows and columns, kappa:** an invert, or the error of `invertRequirementError`.
- **Rays:** when asked for a vector with no ray and a status other than optimal, they run the model again as an LP with the simplex and without presolve, and put the options back. The dual ray solves with zero costs.
- **Ranging:** an optimal status.
- **IIS:** the trivial tests log through the outer object. The deeper strategies solve again with the outer object if the status is not decisive, then run the elasticity filter and the deletion filter. The deletion filter uses an inner `Highs` with the outer options, no output and no presolve; its reports go through the outer log.
- **Ill-conditioning:** an inner `Highs` with default options. Its presolve setting is "choose", so almost every such call stops at the presolve stub until Phase 9.
- **Multi-objective:** one `optimizeModel` for a blend; one per priority for the lexicographic form, with the objective constraints added and deleted again.

**One fix in earlier stages:** `HEkk::compute_basis_condition` (7b) scaled with the solver's LP where the original uses the NLA's. Its only caller is `getKappa`.

**Upstream findings** (H69 to H72 in PLAN.md §8; drafts in `docs/upstream/H69-H72-basis-and-iis-api.md`).

- **H69: the basis functions write through null pointers.** `getBasisInverseRow` with an index array but no count crashes, although the header documents the count as optional; `getReducedRow` with a count but no index array crashes too. Both checked by the main session on the unmodified library (`docs/upstream/h69-repro.cpp`).
- **H70:** `getBasicVariables` with an alien basis returns stale values with status OK.
- **H71:** `getIterate` after the model changed its dimensions.
- **H72:** two out-of-range reads in `HighsIis::setLp`.
- More uninitialised data (H47, H66): the ray record of an object without a model, and three callback output fields that nothing clears.

**Gate: program 8, extended** (`tests/phase8_mods/highs_analysis.rs`; operations 124 to 147). Every output of a call is dumped in full: the vectors, the sparse counts and indices, the ranging record, the standard form, the fixed LP, the whole IIS with its model, the ill-conditioning records.

- **`highs_analysis_programs_match`:** random programs that call these after optimal, infeasible, unbounded, limited and interrupted runs, without a run, and after model changes.
- **`highs_analysis_on_instances_match`:** the 40 pure LPs of `check/instances`, with sampled basis rows and columns.
- **`highs_analysis_edges_match`** (11 programs): every call without a model; the argument errors; rays for each strategy; the standard form for every column and row kind; ranging on degenerate optima; IIS for each strategy and priority, with time limits and interrupts at each stage; feasibility relaxation with every kind of penalty; ill-conditioning; iterates; multi-objective models with every tolerance combination.
- **Time fields added to the explicit masks:** the run time in the IIS iteration line and the four time records of the IIS information.

**Sign-off by the agent** (the main session's runs follow under "Phase 8: sign-off"): all identical in both widths at 10×.

| Gate | Scale | Cases | Dumps |
|---|---|---:|---:|
| Highs analysis programs | 10× | 3,000 | 1.4 GiB |
| Highs analysis on instances | 10× | 400 | 1.4 GiB |
| Highs analysis edges | fixed | 11 | |

In the random programs at 10×, 45,000 calls of this stage are accepted, 9,349 of them IIS calls (2,681 leave an IIS), and 19,204 runs, 3,029 of them multi-objective. The rejections: the crossover stub 1,448 and the presolve stub inside ill-conditioning 1,114; the MIP and QP stubs 448; about 2,000 calls outside a function's domain (short arrays, the sparse BTRAN without an invert, H69); and about 250 on hazards (H70, H71, H47, H51, H48). No panic is unexplained.

**Not reached:** a few messages of the IIS code that need a failed re-solve or the inner callback; most of the ill-conditioning report (behind the presolve stub).

**The 50× run, and one gate fix.** The main session ran the analysis programs at 50× (15,000 programs). Case 13,104 did not match in either width: the reference printed its timer reports (`FactorLevel0-time` to `FactorLevel2-time`, `SimplexInner-time`) and the port did not. The program had set `highs_analysis_level = 511` through the generic option step of stage 8b and then called `feasibilityRelaxation` and `writeIisModel`. That level is outside the gate's domain (stage 8c: only 0 and 1, because the timer reports print wall-clock times with `printf`, which `output_flag` does not hide), but the generator applied the domain only to `run`, `presolve` and `postsolve`. It now applies it also to the three operations of this stage that solve in the object or with its options: `feasibilityRelaxation` (131), `getIis` (134) and `writeIisModel` (147). `getIllConditioning` solves in a fresh object with default options and stays as it was. The port is unchanged. The harness got one more debugging aid from this: with `HIGHS_ORACLE_LOG_TO=<file>`, the port's output goes to `<file>.rust` next to the reference's, for a diff.

**Mutants** (an Opus agent in a copy of the tree; the final run of all 171 came after the gate fix above): P8-M600 to P8-M770, 171 mutants in `highs_iis.rs`, `highs_interface.rs`, `highs.rs` and `hekk.rs`.

| Group | Mutants |
|---|---:|
| `HighsIis` (trivial, row value bounds, deduce, setLp, statuses, compute, the bound relaxation, the checks and reports) | 41 |
| `getIis`, its return, `writeIisModel` | 14 |
| The elasticity filter and `feasibilityRelaxation` | 28 |
| The basis API (inverse rows and columns, solves, reduced rows and columns, `getKappa`, basic variables, put and get iterate) | 28 |
| Rays | 16 |
| Standard form LP (with its cache) | 14 |
| Fixed LP | 5 |
| Multi-objective | 18 |
| Ill-conditioning, ranging, objective bound scaling, crossover, `HighsOptions::assign`, the H47 callback note | 7 |

- **Killed: 160.** 148 at the first run, 12 only by the new edge test `highs_analysis_mutant_edges_match` (12 programs: a trivial IIS at 1.5 times the tolerance, `getIis` without rows under four strategies, `infinite_bound` changed after `passModel`, a relaxation with a bound violated by 2e10, the fixed LP of semi-continuous columns, `getKappa` on a 7×7 basis that takes all five passes and on a scaled LP, rays right after `passModel`, crossover of a MIP, and a lexicographic run with a negative maximum). Two of the edges assert a rejection with its note text (`getKappa` on a row-wise matrix; H71).
- **Equivalent: 4** (P8-M621, M636, M714, M770; the argument is in the comment above each entry).
- **Unreached: 7.** P8-M620 and M765 need presolve and the MIP solver; M623, M626 and M635 need an interrupted or timed-out inner solve or a callback type that only a later phase raises; M644 and M747 need a state that no call sequence builds.

The edges pass in both widths in the main tree. **8e is closed.**

## Stage 8f: the highs command-line program

**Ported** (a new crate `crates/highs-cli`, about 1,000 lines; the binary is `highs`):

- **`main.rs`** (`app/RunHighs.cpp`): the header, option loading, model reading, the run, the report, the files written, and the exit codes.
- **`highs_runtime_options.rs`** (`HighsRuntimeOptions.h`): `loadOptions`. The options file is read first and the command-line values after it in a fixed order, so the command line wins. Each value is checked by `setLocalOptionValue`.
- **`cli11.rs`:** a small parser for the forms the gate uses. Upstream parses with CLI11, whose full behaviour is Phase 15.
  - Supported: the model file, `--model_file`, `--options_file`, the four file options, `--presolve`, `--solver`, `--parallel`, `--threads`, `--run_crossover`, `--time_limit`, `--random_seed`, `--ranging`, each as `--name value` and `--name=value`; `--version`, `-v` and `--notice`.
  - Ported from CLI11 where the outcome is certain: the check that a file exists (exit 105) and the number conversions (exit 104), with their messages.
  - Everything else ends with "not ported yet: CLI11: …" and exit code 2: help, unknown options, missing values, repeated options, and numbers whose conversion by CLI11 is not certain (it converts through `long double`, which can round twice).
- **Exit codes of the port only:** 3 when a run reaches a stub of a later phase, 4 for a note of undefined behaviour in the original, 101 for anything else. The program never ends in a backtrace.

**Gate: `tests/phase8_cli.rs`.** Both programs run as child processes in fresh directories, and the exit code, standard output, standard error and every file written are compared, with the time masks of 8c (moved into the harness unchanged).

- **`highs_cli_instances_match`:** the 43 pure LPs of `check/instances`, each with several option sets (`presolve = off`, `threads = 1`, strategies 0, 1 and 4, a solution file in each style with ranging, a basis file); then a second run that reads that basis and solution, and a third that reads a written model back.
- **`highs_cli_edges_match`** (154 cases): no arguments; the version; missing and malformed models and options files; every supported option with valid and invalid values; every solution style; written models in each format; infeasible, unbounded and empty LPs; limits; MIPs and QPs (the port stops at the stub, and what it printed until then must be a prefix of the reference's output); the CLI11 forms that are not ported.
- **`highs_cli_default_threads_documented`:** with the default `threads = 0` the reference starts two workers here. For six models and three strategies its output and files equal the port's `--threads 1` run, except for the scheduler line.

**Upstream finding H68.** HiGHS writes LP files that its own reader rejects: names may begin with a digit in the writer, and the reader refuses them. `highs --write_model_file m.lp check/instances/25fv47.mps` and then `highs m.lp` gives "Parser error reading m.lp"; checked by the main session on the unmodified CLI.

**Sign-off.** All identical in both widths; no reference process crashed or hung.

| Gate | Scale | Cases | Process pairs | Files compared |
|---|---|---:|---:|---:|
| CLI on instances | 10× | 830 | 2,994 | 6,903 |
| CLI edges | fixed | 154 | 162 (125 compared in full) | 119 |
| Default threads | fixed | 36 | 36 | 54 |

Of the edge processes, 37 are outside the port's domain: 20 CLI11 forms and 17 stubs.

**Mutants** (the same agent): P8-M525 to P8-M569, 45 mutants: `main.rs` 14, `highs_runtime_options.rs` 17, `cli11.rs` 10, `cxx/ub.rs` 2 and two in `highs.rs` (the solution style of `run`, the third-party notice). The runner `tools/mutants.py` takes a file of the command-line crate as `../highs-cli/src/<file>`.

- **Killed: 41.** 40 at the first run, one by the new test `highs_cli_mutant_edges_match` (`--help` must end with exit code 2 and its reason).
- **Equivalent: 1** (P8-M545). **Unreached: 3** (P8-M536, M539, M540): they need a command line that makes a note of undefined behaviour and then ends normally, and none was found.

**A port bug found by the mutation check, and fixed.** Looking for such a command line, the agent ran the H52 reproducer (`docs/upstream/h52-dualize-direct.opt` on afiro) through the port's `highs`: it ended with exit code 101, "internal error: index out of bounds: the len is 27 but the index is 27", where the documented behaviour is exit code 4 with the note. The port makes the H52 note and then goes on into `unapply_scale`, which reads the primal's 27 row scale factors for the dual LP's 32 rows; the original reads out of range there. The API gate never showed this, because it rejects an operation as soon as a note is made. The fix is in `highs-cli/src/main.rs`: a panic after a note is the note's case (exit code 4, the note on standard error), since from the note on the original's run is not defined. The H52 command line is now an edge of `highs_cli_mutant_edges_match` (the port's output must be a prefix of the reference's, and the exit code 4), and P8-M771 removes the new branch and is killed by it.

**8f is closed.**

## Phase 8: sign-off

9 December 2026. All six stages are ported, gated and mutation-checked.

**Closing runs by the main session, on the final tree, in both widths (int32 and `highsint64`):**

| Run | Result |
|---|---|
| The whole gate (Phases 1 to 8, all 11 test binaries) at 1× | 131 tests pass |
| Phase 8 (`phase8`) at 10× | 27 tests pass (run before the two last edge tests were merged; those are of fixed size and are in the 1× run) |
| The command-line gate (`phase8_cli`) at 10× | 4 tests pass |
| The four program gates at 50×: 7,500 object programs and 15,000 each of the run, change and analysis programs | pass |

The 50× runs were worth their time again. They found four things that 10× had not shown: the uninitialised `multi_chooseAgain` of PAMI on a hot start (H47), the dual simplex that never ends on a NaN cost (H48), the lost vector capacity of a cloned "moved" LP (a port bug, fixed), and the timer reports of the analysis level in the IIS and relaxation solves (a gap in the gate's domain, fixed).

**Mutants of Phase 8:** 738 (P8-M1 to P8-M771, with gaps between the stages' ranges).

| Stage | Mutants | Killed | Equivalent | Unreached |
|---|---:|---:|---:|---:|
| 8a | 89 | 85 | 3 | 1 |
| 8b | 154 | 144 | 9 | 1 |
| 8c | 150 | 139 | 4 | 7 |
| 8d | 128 | 115 | 11 | 2 |
| 8e | 171 | 160 | 4 | 7 |
| 8f | 46 | 42 | 1 | 3 |
| **Phase 8** | **738** | **685** | **32** | **21** |

- Every equivalent mutant has its argument in a comment above its entry in `tools/mutants.py`; every unreached one names the state it needs (mostly a solver of a later phase).
- Each stage's mutants had their final run in the tree of that stage. There was no closing rerun of all 738 on the final tree: it would take about 15 hours on this machine (two cores). Instead, a script checked that every pattern of the 1,509 entries of `tools/mutants.py` still occurs exactly once in the final sources. **Six had gone stale** and were repaired and rerun by the main session:
  - P5-M24 (the pattern was the `clone` that the true move of stage 8d replaced);
  - P8-M125, M135 and M153 (later stages added the same lines elsewhere in `highs.rs`; the patterns are longer now);
  - P8-M253 and M254 (they removed the stubs of `writeIisModel` and `multiobjectiveSolve`, which stage 8e replaced by the real calls; they now remove the calls).
- A full rerun of all mutants on the final tree remains a possible check for a quiet night.

**Port bugs that Phase 8 found in earlier phases or in itself:** six in Phases 3 to 5 (stage 8b), the cloned move (8d), and the command-line exit code after a note (8f). **Upstream findings:** H50 to H72, with reproducers through the public interface for H52, H53, H57, H61, H65, H67, H68 and H69, and for the NaN case of H48. The drafts are in `docs/upstream/`; none is filed.

**Stubs that remain** (each a `cxx::ub::not_ported`, a rejection in the gates and exit code 3 in the program): presolve, postsolve and ICrash (Phase 9), IPX and crossover (10), the MIP solver (11), QP (12), PDLP (13), HiPO (14), more than one thread, the C callback and CLI11's full parsing (15).

**Next:** Phase 9 (presolve). After it the Phase 8 gates run again with `presolve = on`.

