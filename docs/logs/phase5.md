# highs-rust: work log for Phase 5

Started 7 December 2026, 11:32 (UTC−3) · Upstream HiGHS v1.16.1 (`ae2dc9ee98`) · Previous log: [phases2-4.md](phases2-4.md)

Dietmar asked to continue with Phase 5: the LP and model utilities, plus the rest of the Phase 3 data model, which moved here.

## Scope and stages

About 19,000 lines of C++, more than Phases 2–4 together. The IIS code (`HighsIis`, 1,290 lines) stays in Phase 8 with the `Highs` class, as PLAN.md says. Phase 5 is split into stages, each closed with its own gate, mutation check and log entry, so that a session can stop after any stage and the next one resume from this log.

| Stage | Upstream | C++ lines | Status |
|---|---|---:|---|
| 5a | Data-model methods: rest of `HighsUtils` (index collections, value helpers), rest of `HighsSparseMatrix` (add, delete, get, assess, scale, products, partitioned format, pricing with `HVector`/`HVectorBase`), `HighsHessian` and `HighsHessianUtils`, rest of `HighsLp`, `HStruct.cpp`, `HighsMatrixUtils` | about 6,000 | ✅ done (gate, 30/32 mutants killed + 2 equivalent, 10× both widths) |
| 5b | `HighsInfo` (+ `HighsInfoDebug`), `HighsRunData`, `HighsCallbackStruct`, `HighsAnalysis` | about 1,700 | ✅ done (gate, 10/10 mutants killed, 10× both widths) |
| 5c | `HighsLpUtils` (assessment, scaling, LP changes, reports, solution and basis files, KKT helpers) | 3,833 | ✅ done (gate, 55/55 mutants killed, 10× both widths) |
| 5d | rest of `HighsModelUtils`, `HighsSolution` (KKT errors), `HighsSolutionDebug`, `HighsDebug`, rest of `HighsModel` | about 4,500 | ✅ done (gate, 40/42 mutants killed + 2 equivalent, 10× both widths; H38 found); solver-bound parts moved to Phases 7 and 10 |
| 5e | `HighsRanging` | 733 | ✅ done for the records and the ranging file (4/4 mutants killed); `getRangingData` moved to Phase 7 |

**Gate method.** The reference library exports these functions, so each one is called directly in `libhighs.so`. Inputs are the models from every instance (read with the Phase 4 readers, which are already gated), plus random LPs with special values. The whole result is compared: models, matrices, vectors bit for bit, and log text byte for byte.

## Stage 5a: the data-model methods

Ported (crate `highs-rust`, about 3,900 lines of Rust):

- **`util/highs_utils.rs`**: index collections (`create` for intervals, sets and masks, `ok`, `limits`, `updateOutInIndex`, `dataSize`); `getNorm2`, `highsRelativeDifference`, `nearestPowerOfTwoScale`, `termIsZero`; `analyseVectorValues` for doubles and integers, `analyseMatrixSparsity`; value distributions; scatter data and its regression.
- **`util/hvector.rs`** (new): `HVectorBase<Real>` over `f64` and `HighsCDouble`, with `HVector` and `HVectorQuad`. `saxpy` and `copy` work in all real-type combinations, and the arithmetic follows the C++ overloads exactly: `double * cd` is `cd * double`.
- **`util/highs_sparse_matrix.rs`**: the rest of the class. That covers equality (now the original `operator==`, without the name and `p_end_`), `equivalent`, `addVec`/`addCols`/`addRows`, `getCol`/`getRow`, `deleteCols`/`deleteRows`, the assessments, `hasExtremeValues`, scaling, `createSlice`, the six products, the row-wise partitioned format, `debugPartitionOk`, the three pricing routines, `update`, `computeDot`, `collectAj`, the dense price results, the three debug reports, and `legalDimensions`/`trimDimensions`.
- **`util/highs_matrix_utils.rs`** (new): `assessMatrix` (with and without a partition), `legalMatrixDimensions`, `trimMatrixDimensions`.
- **`lp_data/highs_lp.rs`**: equality and its parts, the infinite-cost, semi-variable and mods queries, objective values, `exactResize`, `flipObjectiveAndSense`, scale application and removal, `moveBackLpAndUnapplyScaling`, deletion of columns and rows, `legalDimensions`, `trimDimensions` and `unapplyMods`. `HighsLp::assess` calls `assessLp` and moves to stage 5c.
- **`lp_data/hstruct.rs`**: the `HighsNameHash` methods; the oracle methods (`hasProductCall`, `entry`, `diagonal`, packed and scattered columns, the three products, `scaleAndShift`); and the remaining data structures of `HStruct.h`. Those structures are `HighsSolution`, `HighsBasis`, `HighsObjectiveSolution`, `RefactorInfo`, `HotStart`, the presolve and ill-conditioning logs, `HighsLinearObjective`, `HighsProfilingRecord`, `HighsSimplexStats`, `HighsUserScaleData` and `StatusString`. Their methods live in other files and are ported with those files.
- **`model/highs_hessian.rs`**: the rest of the class, including `formFromOracle` and `checkOracle`.
- **`model/highs_hessian_utils.rs`** (new): the whole file.
- **`cxx/printf.rs`**: `capture_printf`, a test hook that collects this thread's `printf` output.

**API changes for LP-IP-craft.**

- `HighsSparseMatrix`, `HighsLp` and `HighsHessian` now implement the original `operator==`, not the derived field-by-field equality.
- The Hessian oracle callback takes `HessianOracleArgs`, with one `Option` per pointer of the original. The Phase 3 signature could not express the null pointers that tell the call types apart.
- `HighsLp::move_out` gives the moved-from state of `std::move`: containers empty, scalars kept.

**Gate.** The gate is `tests/phase5.rs` with `shim/phase5.cpp`, organised as programs. Each program is a stream of operations, run once in the reference library and once in the port. Each one's dump, log and `printf` output must be identical. There are nine programs:

1. index collections and helpers;
2. analysis reports, value distributions and scatter data;
3. HVector;
4. HighsSparseMatrix (48 operations);
5. HighsMatrixUtils;
6. HighsLp (22 operations);
7. HighsNameHash;
8. HighsHessian, its oracle and HighsHessianUtils (33 operations);
9. HighsLp on all 109 instance models.

Generators build programs one operation at a time against the port's own state, so every operation stays within the original's preconditions, which are often only `assert`s. The matrix, LP and Hessian gates check that every operation kind is generated. The Hessian oracle is a C++ callback over a dense matrix, with a Rust twin; each of its call types can be switched off to reach the fallbacks.

Deterministic edge programs were added where fuzzing had missed something:

- percentages exactly on a half;
- `saxpy` with infinite, NaN and signed-zero multipliers in all four type combinations;
- row pricing that switches to the dense result at once, on unsorted rows.

Each of these was added after a mutant survived the fuzzed tests: P5-M6, P5-M10 and P5-M16.

**Mutants.** Of 32 mutants (P5-M1 to P5-M32), 30 are killed and 2 are equivalent:

- **P5-M12.** `deleteCols` zeroes the starts of deleted columns. Each zeroed entry is either overwritten or cut by the final resize before anything reads it.
- **P5-M31.** `deleteColsFromVectors` stops before copying when the deleted block reaches the last column. The kept block after it is then empty.

A probe (`examples/cd_mul_probe.rs`) showed that P5-M10 is not equivalent: `double * cd` and `HighsCDouble(double) * cd` differ in 2.4% of 20 million pairs, through signed zeros and infinities.

**Sign-off.** Both widths pass at 10× scale, with all nine gates identical in each:

| Gate | Cases |
|---|---:|
| Index collections and helpers | 4,000 |
| Analysis, value distributions, scatter data | 3,000 |
| HVector | 3,008 |
| HighsSparseMatrix | 3,018 |
| HighsMatrixUtils | 5,000 |
| HighsLp | 3,000 |
| HighsNameHash | 5,000 |
| HighsHessian, oracle, utils | 3,000 |
| HighsLp on instances | 1,090 |

That is about 560 MB of dumps, 6 MB of log and 1.5 MB of `printf` output per width. NaN payloads differ in about 100 places per run and are compared as a class. They are sign bits of default NaNs, where the compilers commute the operands of `+` and `*`.

**Fixes made during the stage.**

- `HighsLp::isMip` had a `debug_assert` that the integrality size equals `num_col_`. A failed LP read (`qcqp.lp`) leaves them different, so under R10 it is now a comment.
- The shim first captured standard output by redirecting file descriptor 1. That also caught the progress dots of the test harness running in parallel, so the shim now swaps C's `stdout` for a memory stream.

**New hazards.**

- **H27.** `HighsScatterData` fields have no initialisers. `printScatterData` prints the regression coefficients before any regression has set them.
- **H28.** `%d` is given `HighsInt` arguments in `assessIndexBounds` and in the integer `analyseVectorValues`. A 64-bit build therefore prints the low 32 bits; the port does the same.
- **H29.** `legalMatrixDimensions` reads `start[num_vec]` when `num_vec < 0`, which is `start[-1]`. That is out of domain for the port.
- **H30.** `HessianOracle::hasProductCall` passes one variable as both `x_value` and `hessian_x_value`. The port passes two copies. An oracle that writes its result and then reads its input would see a difference.

## Stage 5b: HighsInfo, HighsRunData, HighsInfoDebug, callbacks, analysis

Ported:

- **`lp_data/highs_records.rs`** (new): the record machinery that `HighsInfo.cpp` and `HighsRunData.cpp` share. The two files are the same code with different names in their messages, which a `Flavor` carries. It covers lookup by name, `checkInfo` (duplicate names and value pointers), typed value lookup, type lookup, and writing and reporting in the minimal, full and Markdown formats.
- **`lp_data/highs_records_table.rs`** (generated): the 41 info and 7 run-data records, with their types, names, descriptions and defaults. It also defines `HighsInfoStruct` and `HighsRunDataStruct` with one field per record, and the generated getter, setter and address functions. `tools/gen_records.py` writes it from the reference's tables, which `examples/dump_records.rs` dumps from the live library in both widths.
- **`lp_data/highs_info.rs`** and **`highs_run_data.rs`**: `invalidate`, `invalidateKkt`, `invalidatePrimalKkt`, `invalidateDualKkt`, `equal`, and the typed wrappers. The `int64_t` lookup exists only in 32-bit builds, as `#ifndef HIGHSINT64` makes it in the original.
- **`lp_data/highs_info_debug.rs`**: `debugInfo` and `debugNoInfo`.
- **`lp_data/highs_callback_struct.rs`**: the C structs `HighsCallbackDataOut` and `HighsCallbackDataIn` as `#[repr(C)]`, and the C callback types.
- **`lp_data/highs_analysis.rs`**: `HighsTimerClock`.

**Gate.**

- **Program 10** works on two infos and two run-data sets. It sets records (with special values), invalidates, compares, looks up by name and type (including unknown names, wrong types and invalid data), checks, writes each file type to a memory stream, and runs both debug functions.
- **`record_tables_and_callback_layout_match`** compares the generated tables with the live reference. It also compares the callback structs' `sizeof` and every `offsetof` with the Rust layout. Both widths are identical.
- **Deterministic edge programs:**
  - a NaN in each double record, followed by `debugNoInfo`;
  - every record looked up with every value type, valid and invalid;
  - equality after changing one record at a time.

**Found by the 10× run.** `HighsInfo::equal` does not compare `primal_dual_integral`. The first port compared every record, and only the 10× run found the difference (case 738). The port now lists the original's comparisons one by one, and the change-one-record program makes this a scale-1 check (P5-M42).

**Mutants.** All 10 are killed (P5-M33 to P5-M42). Two of them needed the deterministic programs: P5-M35, an int64 record read as `HighsInt` in a 32-bit build, and P5-M42.

**Sign-off.** Both widths pass at 10× scale: 5,000 cases each, identical, about 280 MB of dumps per width.

**New hazards.**

- **H31.** `HighsRunDataStruct::valid` has no initialiser, and `HighsRunData` has a user-provided constructor, so even value-initialisation leaves it indeterminate. The gate sets it; in the port it starts false.
- **H32.** `debugNoInfo` compares each value with itself, not with the invalidated info, so its report prints only for NaN doubles ("nan != nan"). The port does the same.

## Stage 5c: HighsLpUtils

Ported:

- **`lp_data/highs_lp_utils.rs`**: all of `HighsLpUtils.cpp`, in five groups.
  - Assessment and cleaning: `assessLp`, `assessCosts`, `assessBounds`, `assessSemiVariables`, `relaxSemiVariables`, `activeModifiedUpperBounds`, `cleanBounds`.
  - User scaling: the `userScale*` functions, `HighsUserScaleData` and its messages.
  - Simplex scaling: `considerScaling`, `scaleLp`, equilibration and max-value scaling, `applyScalingToLpCol/Row`, `unscaleSolution`.
  - Changes, queries and reports:
    - changes: `append*ToLpVectors`, `deleteScale`, `changeLpMatrixCoeff`, `changeLpIntegrality`, `changeLpCosts`, `change*Bounds`;
    - queries: `getNumInt`, `getLp*`;
    - reports: the `reportLp*` family, `reportMatrix`, `analyseLp`.
  - Files and solutions:
    - `readSolutionFile` with its nine helpers;
    - `assessColPrimalSolution`, `assessLpPrimalSolution`;
    - `writeBasisFile`, `getIndexFromName`, `readBasisFile`, `readBasisStream`;
    - `calculateColDualsQuad`, `calculateRowValuesQuad`, `reportPresolveReductions`, `isLessInfeasibleDSECandidate`, `withoutSemiVariables`, `removeRowsOfCountOne`, `getSubVectors`, `getSubVectorsTranspose`.
- **`cxx/istream.rs`** (new): `std::istream` extraction as libstdc++ 13 does it in the "C" locale. It covers:
  - the state bits and the sentry;
  - `>>` for `std::string`, `double`, `long` and `int`;
  - `ignore(n, delim)` and `std::getline`;
  - `std::stoi` (an uncaught C++ exception becomes a panic with the payload `CxxException`).

  Numbers follow `num_get`: the characters that may form a number are collected first, then converted. So `inf` is not a double, `1e` fails as a whole, and an overflow stores the largest value and sets failbit.
- **`cxx/ub.rs`** (new): `ub::note`, called where the original's behaviour is undefined for the input. Examples: an unassigned variable is read, an index is out of range, a loop never ends. The port takes a defined course there (zero, or skip the access) and notes it. `ub::capture` returns the notes, so a gate can tell that an input is outside the comparable domain. In production, `note` costs one thread-local lookup.
- Moved forward from 5d, because 5c needs them: `analyseModelBounds` (HighsModelUtils), `HighsSolution::{invalidate, clear, hasUndefined}`, `HighsBasis::{invalidate, clear}`, `HighsObjectiveSolution::clear`, and `fractionality` (HighsUtils.h).

**Gate.**

- **Program 6 (HighsLp)** grows from 22 to 60 operations: ops 22–46 for the utilities, ops 47–59 for files and solutions. Solution and basis files are generated as HiGHS writes them, in raw, sparse, partial and MIPLIB forms. About half of them are then damaged: a line removed, duplicated or made longer than 80 bytes, a trailing space, a token replaced, CRLF line endings, or the file truncated. Both sides read the same temporary file. The program's options persist across operations, as the shim's do.
- **A Rust-only check** reads the hanging file of H35 and asserts that the port notes the endless loop. The reference cannot be called with it.
- **The generator's shadow run decides the domain.** Each generated operation first runs on the generator's own state, inside `ub::capture` and `catch_unwind`. An operation is left out if:
  - the port noted undefined behaviour;
  - the original would throw (`CxxException`).

  The state is then restored. Any other panic still fails the test. At 10× scale, 20 solution-file reads and 57 basis-file reads of about 6,000 were left out.
- **Program 11 (new)** compares the stream emulation with libstdc++. It runs random operation sequences on random token streams (2,000 cases). Each step dumps the value, the four state bits and the unread byte count.
- **The instance test** now also runs the utilities and the file operations on the 109 instance models. That includes solution files for the real models.
- **Deterministic programs:**
  - 31 solution and basis files, each in the styles that apply;
  - 10 LP-utility edges: bounds that cross by exactly the tolerance, a cost scale other than 1, names appended to a formed hash, a coefficient equal to the small value, integrality that becomes all continuous, binary detection, a stale name hash, and semi-variables at the tolerances.

**Found.**

- **The first `ignore(n, delim)` was wrong.** It consumed the delimiter even after skipping `n` bytes, as older libstdc++ does. libstdc++ 13 stops at `n` without looking further, and program 11 found the difference at case 59.
- **The 10× run found two domain gaps in the generators.** Neither was a port error.
  - `assessSemiVariables` reads the first entries of the mods' index vectors, and earlier deletions can leave those out of range.
  - `removeRowsOfCountOne` does not update `a_matrix_.num_row_`, so a later deletion of rows reads the mask out of range.

  The generators now check the first; the instance test repairs the second with `setMatrixDimensions`.
- **A hang in the reference.** The first 50× fuzzing run stopped in the shim: `readSolutionFile` looped for ever. The line variable of the loop that looks for `# Columns` is declared outside the loop. Once the stream has failed, `std::getline` leaves it unchanged, so a file that ends with an `Objective_bound` or `MIP_rel_gap` line without a newline is skipped again and again. This was confirmed with the `highs` command (killed by `timeout`). The port now keeps one line variable, as the original does, and notes the endless loop (H35). An upstream issue is drafted in `docs/upstream/H35-readSolutionFile-hangs-after-objective-bound.md`.
- **H37, a crash in the reference.** Reading a sparse or partial solution file with CRLF line endings, or with a trailing space after a value, terminates HiGHS with `std::invalid_argument: stoi`. Confirmed with `libhighs.so` and with the `highs` command. An upstream issue is drafted in `docs/upstream/H37-readSolutionFile-stoi-terminates.md`, with both files and a reproducer.

**Mutants.** All 55 new mutants are killed (P5-M43 to P5-M101; ids 51, 79, 81 and 88 were dropped before running as equivalent or redundant). Ten of them survived the random gate and are now killed by the deterministic programs: M55, M64, M65, M67, M69, M73, M82, M85, M95 and M100. They are ties at a tolerance or a threshold, a cost scale other than 1, and orders of operations that random generation rarely produces. The Phase 4 equivalent mutant E4 had a stale pattern since the reader's `getline` was rewritten; it targets the new code now and still survives, as expected.

**Sign-off.** The whole Phase 5 test binary passes at 10× scale in both widths: 14 tests, every case identical. The stage 5c gates contribute:

- 3,000 random LP programs (135 MB of dumps);
- 1,090 instance programs (217 MB of dumps, 19 MB of log);
- 20,000 stream cases;
- 73 solution and basis files;
- 10 utility edges.

Before the sign-off, the LP and stream gates also ran at 50× in both widths: 15,000 LP programs (670 MB of dumps) and 100,000 stream cases per width. Phases 1–4 still pass.

**New hazards.**

- **H33.** `assessLp` ends with `assert(lp.a_matrix_.trimDimensions(...) == kOk)`. Under `NDEBUG` the call is compiled out, so the release build does not trim the matrix. The port does not trim either.
- **H34.** `assessLp` passes `col_names_.data()` and `row_names_.data()` as "names or null". After `clear()`, an empty vector can keep its buffer, so the pointer is not null and names past the end are read. The port treats empty as null. The shim swaps empty name vectors for fresh ones before the call.
- **H35.** `readSolutionFile` and `readBasisStream` are undefined for some inputs:
  - they read variables that may never have been assigned (two `double value` variables, `num_col`, `num_row`, `int_status`);
  - they write through indices that the file controls (a sparse column index, and dual sections that reuse another section's count);
  - they negate `INT_MIN`;
  - the MIPLIB branch loops forever on a failed stream;
  - the search for the `# Columns` header loops forever after an `Objective_bound` or `MIP_rel_gap` line at the end of the file.

  The port uses zero or skips the access, notes it with `cxx::ub`, and ends that loop. The gates leave such inputs out.
- **H36.** `HighsBasisStatus` is a `uint8_t` enumeration, and `HighsBasisStatus(int_status)` keeps any value modulo 256 (257 is basic). The port's enumeration holds only 0 to 4, so it wraps the value the same way and notes values 5 to 255, which it cannot represent (it uses `Nonbasic` for them).
- **H37.** `std::stoi` in three solution-file helpers throws on a token that passes the legal-character check but does not convert. That includes the empty string left by a failed `>>`, which a trailing space or a CRLF line ending produces. Nothing catches the exception, so HiGHS terminates. The port panics with `CxxException`, and the gates leave such files out. Report upstream.

## Stages 5d and 5e: HighsSolution, its debug helpers, HighsModelUtils, HighsRanging

Ported:

- **`lp_data/highs_solution.rs`** (new): the solver-independent part of `HighsSolution.cpp`.
  - KKT measures: `getKktFailures` (model, LP and inner form), `getQpKktFailures`, `getVariableKktFailures`, `getEffectiveCosts`.
  - Error records: `getPrimalDualGlpsolErrors`, `getPrimalDualBasisErrors`, `getComplementarityViolations`, `HighsError` and `HighsPrimalDualErrors`.
  - Checks: `lpKktCheck`, `lpNoBasisKktCheck`, `reportKktFailures`, `computeDualObjectiveValue` (both forms), `computeObjectiveValue`.
  - Basis and solution helpers: `refineBasis`, `resetModelStatusAndHighsInfo`, `isBasisConsistent`, the eight size checks, `assessUserColValues`, `assignUserColValues`, and the `print` methods of `HighsSolution` and `HighsBasis`.
- **`lp_data/highs_solution_debug.rs`** and **`highs_debug.rs`** (new): `debugHighsSolution` (both public forms and the inner one), `debugReportHighsSolution`, the four size and consistency checks, `debugAnalysePrimalDualErrors`, the five info comparisons, `debugDebugToHighsStatus`, `debugWorseStatus`, `debugVectorRightSize`.
- **`lp_data/highs_model_utils.rs`**: the rest of the file.
  - Writers: the solution writers (raw, sparse, partial, pretty, Glpsol raw and pretty with their KKT report, old raw), `writeModelBoundSolution`, `writeModelObjective`, `writeLpObjective`, `writeObjectiveValue`, `writeMipBoundGap`, `writePrimalSolution`.
  - Names: `normaliseNames` (both forms), `replaceSpacesByUnderscores`, `hasIllegalNameForLpFile`, `getFileType`.
  - Status strings and conversions: `statusToString`, `typeToString`, the `util*ToString` functions, `highsStatusFromHighsModelStatus`, `checkedVarHighsNonbasicStatus`.
- **`model/highs_model.rs`**: the rest of `HighsModel.cpp`: equality, `equalButForNames`, `lpHessianDimensionsCompatible`, `assess`, `objectiveValue`, `objectiveGradient`, `flipObjectiveAndSense`.
- **`lp_data/highs_ranging.rs`** (new): `HighsRanging` and its records, `invalidate`, `clear`, `infProduct`, `possInfProduct`, `writeRangingFile`.
- **`util/highs_utils.rs`**: `infeasibility` (HighsUtils.h). **`cxx/printf.rs`**: `stdout_write`, an `fwrite` to standard output that the test capture sees.

**Moved to later phases.** These functions take a solver object, so they are ported with the solver:

- `getRangingData`, `formSimplexLpBasisAndFactor`, `accommodateAlienBasis`, `resetModelStatusAndHighsInfo(HighsLpSolverObject&)` and `debugHighsLpSolution` work on `HEkk` (Phase 7).
- `ipxSolutionToHighsSolution` and `ipxBasicSolutionToHighsBasicSolution` work on IPX's solution (Phase 10).

`print_map` and `repeatedNames` are commented out in the original.

**Gate.**

- **Program 12 (new)** keeps a model, a solution, a basis, an info, the primal-dual error record and a model status. It has 30 operations. They load an LP or an instance model, set the solution, basis, tolerances and info, and call each ported function. The writers write to a file, to standard output (through the log) or to nothing. After each operation the whole state is dumped, including every info record.
- **Generators** build solutions near the bounds, between them and far off, with row values from the column values (sometimes perturbed), and duals that are zero, tiny or signed. They use the shadow run of stage 5c. The QP instance models run through the same program; their Hessian feeds the gradient.
- **Deterministic programs** (16) cover what random solutions rarely reach:
  - a value within the square root of the tolerance of a bound;
  - a free column singleton in an equality row (effective costs);
  - complementarity of a free column;
  - `lpKktCheck` promoting `Unknown` to `Optimal` and `UnboundedOrInfeasible` to `Unbounded` on an exactly optimal solution;
  - `refineBasis` on bounds of equal magnitude;
  - an undefined user value;
  - a MIP with an infinite gap;
  - Glpsol reports with 13-character names, tiny values, integer columns without a basis, and a "Low quality" infeasibility;
  - every presolve rule name;
  - equality of a QP model with its Hessian negated;
  - a value just inside the tolerance of a bound whose distance from the bound rounds above the tolerance (the residual is capped);
  - a dual objective that needs the exact product, (1 + 2⁻³⁰)² − 1;
  - a valid ranging, written, then cleared and written again.

**Found.**

- **A negative user count.** `assignUserColValues` with a negative packed count looped over `0..count as usize` in the first port. The original's `HighsInt` loop makes no entries, and the shadow run caught the difference.
- **Empty arrays in the gate.** A packed call with an empty index vector passed `data()` of an empty vector. That pointer may be null, which the original reads as "not packed" (the H34 family). The gate now gives packed calls a nonempty index.
- **H38: the names in `assessMatrix` (upstream bug).** The first 10× sign-off panicked in `assessMatrix`, called by `HighsModel::assess` (operation 28).
  - Cause: `HighsSparseMatrix::assess` passes the column and row names in colwise order whatever the format. For a rowwise matrix, the duplicate-entry message therefore looks up a column index in the row names. With one row and five columns that is `row_names[4]`, past the end.
  - Public reach: `Highs::passModel` assesses the LP before `ensureColwise`, so the public API gets there too. `docs/upstream/h38-repro.cpp` passes such a model to the reference library. With two columns it segfaults, with five it aborts with `std::length_error`, and with nine or more it prints garbage names. With one column the message names the row after the column.
  - Port: it keeps the swap. A read past the end becomes a `ub` note (with an empty name), so the shadow run rejects the operation.
  - Mutant P5-M147 passes the names in the right order; the solution gate kills it. Upstream draft: `docs/upstream/H38-assessMatrix-rowwise-names-swapped.md`.
- **A Hessian without its diagonal.** The other panic of that run was in `HighsHessian::objectiveCDoubleValue`, called by `writeSolutionFile` on an instance QP straight from the reader.
  - The function assumes that each column starts with its diagonal, which `assessHessian` ensures before any solver call. A model whose last column is empty makes it read `value_[num_nz]`, past the end.
  - This is a precondition, not an upstream bug. The port records it as a `ub` note.
  - The instance programs now also draw operation 28, which assesses the model and so completes the diagonal; the writers then cover those QPs.
- **Printed NaNs (H17 in text).** At 50× an instance program printed the objective of a solution as `nan` in C++ and `-nan` in the port: in the "Optimal basic solution has ... complementarity violations" warning and in a Glpsol file.
  - Cause: the sum meets `inf - inf` (x86's default NaN, which is negative) and a NaN from the input (positive). Which one survives depends on the operand order that the compiler picks for the commutative add.
  - Rule (§1, H17): neither compiler fixes this, so the NaN class rule now covers printed NaNs as well. The fallback comparison maps `nan`, `-nan`, `+nan` and `NAN`, with their padding, to one token. It also drops the length prefix of dumped strings, because `-nan` is one byte longer; the strings themselves are still compared in full.
  - Such cases count as NaN payload differences: 46 in the 50× solution run.

**Details kept, for later phases.**

- `HighsError` and `HighsPrimalDualErrors` have no initialisers in the original. Every path sets them before use; the port starts them at zero.
- `kHighsSolutionLo` is `uint8_t(-1)`, that is 255, and the port uses that value.
- `writeRangingFile` writes with `fprintf`, not through the log, so its standard-output text bypasses the log callback. The port writes through `stdout_write`.

**Mutants.** Of 46 mutants (P5-M102 to P5-M147; P5-M143 to P5-M146 are the ranging ones), 44 are killed and 2 are equivalent:

- **P5-M112.** The Glpsol relative infeasibility for a variable whose lower bound is minus infinity. With the middle undefined, such a variable is free (infeasibility 0) or fixed at minus infinity (relative value NaN). Neither changes the maximum.
- **P5-M138.** The "large residual" level of `debugAnalysePrimalDualErrors`. The Glpsol residuals are reset and never computed in the original (the sums are formed but not used), so they are 0 or invalid.

Sixteen mutants survived the random gate at first. Fourteen of them are killed by the deterministic programs, and the other two are the equivalent ones.

Three more (P5-M102, P5-M116, P5-M146) survived the rerun after the sign-off fixes. They had been killed by chance in the random instance programs, whose draws changed when operation 28 joined them. The last three deterministic programs now kill each of them.

**Sign-off.**

| Gate | Scale | int32 | int64 |
|---|---|---|---|
| The whole Phase 5 binary: 17 tests, about 59,300 programs plus the record tables | 10× | identical | identical |
| Program 12, random: 15,000 programs | 50× | identical | identical |
| Program 12 on the instance models: 5,450 programs | 50× | identical | identical |
| Program 6 (`HighsLp` and `HighsLpUtils`), random and on the instance models: 20,450 programs | 50× | identical | identical |
| Program 11 (`istream`): 100,000 programs | 50× | identical | identical |
| Phases 1–4 (51 tests) and the port's unit tests | 1× | identical | identical |

The first 10× run is the one that found H38 and the Hessian precondition. The second 50× run found the printed NaNs. Both runs were repeated in full after the fixes.

After the last fixes, every Phase 5 mutant was rerun: 143 mutants (P5-M1 to P5-M147, four ids unused), of which 139 are killed and 4 are equivalent (P5-M12, P5-M31, P5-M112, P5-M138).

Finished 7 December 2026.
