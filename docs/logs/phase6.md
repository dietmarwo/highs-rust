# highs-rust: work log for Phase 6

7 December 2026 · Upstream HiGHS v1.16.1 (`ae2dc9ee98`) · Previous log: [phase5.md](phase5.md)

After the Phase 5 sign-off, Dietmar chose to start Phase 6: the basis factorisation, `HFactor` and `HSimplexNla`, gated against the reference library.

## Scope and stages

| Stage | Upstream | C++ lines | Status |
|---|---|---:|---|
| 6a | `HFactor` build, solves and updates (`HFactor.cpp`, `HFactor.h`, `HFactorConst.h`, `FactorTimer.h`, `HFactorDebug`) | 3,890 | ✅ |
| 6b | Refactorisation (`HFactorRefactor.cpp`), extension (`HFactorExtend.cpp`: `addCols`, `deleteNonbasicCols`, `addRows`), reports (`HFactorUtils.cpp`), `getInvert`/`setInvert` | 657 | ✅ |
| 6c | `HSimplexNla` with its debug, freeze and product-form files; `SimplexBasis` | 1,189 | ✅ |

In total, 5,736 lines of C++. The port has 4,708 lines of Rust: `hfactor.rs` 3,113, `hsimplex_nla.rs` 1,009, the rest in constants, timer, debug and basis files. The gate is an 885-line shim and a 2,077-line test.

**Gate method.** As in Phase 5, the shim (`crates/highs-oracle/shim/phase6.cpp`) calls the reference library itself. A program is a stream of integer, double and string operands. The C++ shim and a Rust interpreter in `tests/phase6.rs` run it and dump their state after every operation (programs 1 and 3) or once at the end (programs 2 and 4, used for the instance models). The dumps cover:

- every member of `HFactor`: the kernel arrays, the link lists, L, U, the row-wise copy of U, the update arrays of all four update methods, the refactor information and the invertible representation;
- the `HVector` registers;
- the members of `HSimplexNla`, `ProductFormUpdate` and `SimplexIterate`.

The log (through a callback) and `printf` output are compared byte for byte. Doubles are compared bit for bit, and NaNs as a class (H17).

The generator runs each candidate operation on a copy of the port's state inside `cxx::ub::capture`. An operation for which the port notes behaviour that is undefined in the original is dropped. Any other panic fails the test.

**What the original keeps as pointers.** `HFactor` points at the matrix and the basic variables, and `HSimplexNla` points at the LP, its scaling, the options, the timer and the analysis. The port passes these as arguments where they are read:

- `FactorMatrix { start, index, value }`;
- `basic_index: &mut [HighsInt]`;
- `&HighsLp`, `&HighsOptions`;
- the factor clock.

So the shim re-points the C++ object at the current data before each operation (`point()`). What stays as state is whether the LP's scaling is in use (`scale_ != NULL`). As in the original, it is fixed when the LP is set. `updateMulti` takes slices of `HVector` references in place of the PAMI `next` chains.

## Stage 6a: HFactor build, solves and updates

Ported (crate `highs-rust`):

- **`util/hfactor_const.rs`**: update methods, pivot thresholds and tolerances, hyper-sparse thresholds, space multipliers, report codes.
- **`util/factor_timer.rs`**: the 39 `FACTOR_*` clocks, `FactorTimer` (start, stop, read on an optional clock), clock setup and reports.
- **`util/hfactor_debug.rs`**: the rank-deficiency reports, `debugReportMarkSingC`, `debugLogRankDeficiency`, `debugPivotValueAnalysis`.
- **`util/hfactor.rs`** (about 3,100 lines). It covers:
  - the setup family;
  - `build`, with `buildSimple`, the Markowitz kernel `buildKernel`, the rank-deficiency handling and `buildFinish`;
  - the solve calls `ftranCall`/`btranCall` (on `HVector` and on `std::vector`) and the triangular solves, sparse and hyper-sparse;
  - `update` for FT (with CFT), PF, MPF and APF, and `updateMulti`;
  - the settings: pivot threshold, time limit and debug report.

**Gate.** Program 1 has 26 operations:

- matrix and basic variables;
- the four setup forms and `setupMatrix`;
- `build` and a refactor-use flag;
- register loads, FTRAN and BTRAN on a register or a vector;
- single and multiple updates;
- edits of the basic variables, the pivot threshold and the time limit;
- the extension operations;
- invert copies, reports, the debug flag, `invalidAMatrixAction`, and setting the refactor information.

The generated matrices include duplicate and empty columns, and the bases include singular ones.

## Stage 6b: refactorisation, extension, reports

Ported into `util/hfactor.rs`:

- `rebuild` (refactorisation from `RefactorInfo`, including the Markowitz-only path where `pivot_k == -1`);
- `addCols`, `deleteNonbasicCols`, `addRows` (with its `printf` messages);
- `reportLu`, `reportAsm`, `reportIntVector`/`reportDoubleVector`, `invalidAMatrixAction`;
- `getInvert`/`setInvert`.

**Gate.** Program 1 covers these as well:

- refactorisation from a shuffled list of basic variables;
- columns appended, or the last nonbasic ones removed (with the logicals renumbered);
- rows added, also after updates;
- invert copies taken and restored.

Program 2 runs on the 104 instance models. A basis is a random share (30 to 100 %) of structurals, with logicals for the rest. The update method is FT, PF or MPF. Half of the cases refactor from a permuted basis.

`factor_edges_match` adds five fixed cases that the generator reaches too rarely:

- a build that times out on a 150-row tridiagonal matrix, followed by `reportAsm` and `reportLu` (thresholds 0.5 and 0.1, two cases);
- a refactorisation in which only the Markowitz stage runs (100 rows, column 0 dense, column 1 in rows 1, 50 and 70);
- 24 FT updates on a dense 10 × 24 matrix, starting from the logical basis and replacing logicals first. This makes UR rows outgrow their initial space so that `updateFT` moves them to the end. There are two cases: dense and hyper-sparse solves.

## Stage 6c: HSimplexNla

Ported:

- **`simplex/simplex_const.rs`**: the `kRebuildReason*` constants.
- **`simplex/simplex_struct.rs`**: `SimplexBasis`.
- **`simplex/hsimplex_nla.rs`**:
  - `ProductFormUpdate` (clear, setup, update, FTRAN, BTRAN);
  - `SimplexIterate`;
  - `HSimplexNla`:
    - set-up and pointer setting;
    - `invert`;
    - FTRAN and BTRAN, scaled and in scaled space;
    - `update`, `rowEp2NormInScaledSpace`, `transformForUpdate`;
    - the scale factors, `pivotInScaledSpace`, and applying or removing the basis-matrix scaling;
    - `addCols`, `addRows`, `sparseLoopStyle`;
    - the four reports;
    - `debugCheckData`, `debugCheckInvert` and its residual helpers;
    - `putInvert`/`getInvert`.

**Gate.** Program 3 has 35 operations. An LP is generated with or without scaling and with `is_scaled_` set or not. The factor reads either the LP's matrix or a scaled copy (10 % of programs give the "wrong" one, which `debugCheckData` must report). Then:

- set-up, `invert` and reinversion;
- the four solves;
- full basis changes: FTRAN of the entering column, BTRAN of the unit row, `transformForUpdate`, `update`, then the new basic variable. Sometimes `rowEp2NormInScaledSpace` and `pivotInScaledSpace` are also called. About 10 % of the pivots are any listed row, tiny or zero pivots included;
- the product form: set-up (also when already valid), updates through it, FTRAN and BTRAN, clear;
- the scale factors and scaling of registers;
- the reports with and without `force`, and the `report_` flag;
- `debugCheckInvert` at levels 1–3 and `debugCheckData`, under changing debug and log-dev levels;
- `setLpAndScalePointers`, `setPointers`, `clear`, `addCols`, `addRows` (rows appended to the LP with their logicals made basic) and `sparseLoopStyle`;
- `putInvert`/`getInvert`.

Program 4 runs on the 104 instance models:

- random scale factors (60 % of cases);
- one to three rounds of up to 25 basis changes, or up to 70 when the product form was set up (its limit is 50);
- an occasional forced `debugCheckInvert`;
- reinversion after each round.

## Findings

**Behaviour the gate keeps out of the domain (noted with `cxx::ub`).**

- **Index writes outside the RHS index.** These happen in `solveMatrixT`, `btranPF` and `ProductFormUpdate::btran`/`ftran`. The PF and APF paths write `index[-1]` for a dense right-hand side (count −1), and right-hand sides with explicit zero entries can overflow the index array. A `push_index` helper notes both.
- **`build` with a basic variable outside `[0, num_col + num_row)`.** A build with more basic variables than rows writes fictitious logicals into `basic_index`, and the next build reads them.
- **`updateMPF` reads `u_start[num_row]`**, which is stale. Its value depends on history (it differs after `setInvert`), so it is a note rather than a modelled value (H40).
- **The `HFactorDebug` reports read past their vectors** when `num_basic < num_row`.
- **`rebuild` with the pivot row not in the column** (the singleton stages).
- **`build` after `addRows`.** `addRows` invalidates the matrix, and the original only asserts `a_matrix_valid`. Its work arrays are still sized for the rows at set-up, so it writes past them. In HiGHS the simplex solver sets the factor up again first.
- **`getInvert` with an invert from before `addRows`.** This reads past the stored arrays. The generator does not produce it, as in the factor gate's `setInvert`.

**Members without initialisers** (H14). The shim zeroes them, and the port starts them at zero or false:

- `RefactorInfo::build_synthetic_tick`;
- in `HFactor`: `num_active_nz_`, `min_time_bound_`, `max_time_bound_`, `inv_num_row` and the scalars of `rhs_`;
- in `HSimplexNla`: `report_` and `build_synthetic_tick_`;
- in `ProductFormUpdate`: `num_row_` and `update_count_`;
- `SimplexBasis::hash`.

`refactor_info_.build_synthetic_tick` was garbage in the reference until the shim zeroed it.

**Text that depends on memory.** `reportLu` prints libstdc++ vector capacities (H39), and `debugCheckData` prints matrix addresses with `%p`. The gate masks both. The port prints its own capacities and addresses, in glibc's `%p` form.

**Clock-dependent values.** The build's `min_time_bound_` and `max_time_bound_` come from the wall clock when a time limit is set (H10). With a finite limit they are compared as a class.

**Port bugs found and fixed.**

- `HVector::pack` (Phase 5) looped over `count` without clamping a count of −1. The factor gate found it, and the loop is now `0..count.max(0)`.
- The generator's shadow step first ran only the first operation of a fragment. The C++ side then ran operations the port had never checked, and crashed. It now runs the whole fragment.

**Shim and oracle notes.**

- `HSimplexNla::invert` reads `analysis_->analyse_factor_time`, and `clear()` sets `analysis_` to null. So after `clear()` the original crashes in `invert` unless `setup` or `setPointers` runs again. The port takes the clock as an argument, so the shim re-points `timer_` and `analysis_` with the other pointers before every operation.
- `debugCheckData` makes a scaled copy of the LP with `applyScale`. That needs the costs and bounds, so the generated LPs carry them.

## Mutants

All mutants are in `tools/mutants.py`, test binary `phase6`.

- **P6-M1 to P6-M56** (`HFactor`, `HFactorDebug`, `HVector::pack`; filter `factor`). The first run left four survivors:
  - M42, the density average in a refactor;
  - M43, a refactor that does not restore `basic_index` for unit pivots;
  - M51, the OK test of `reportAsm`;
  - M55, the U lookup offset in `addRows`.

  All four were killed after three changes. The generator now shuffles the basic variables before a refactor and adds rows after updates. The instance models are now refactored. `factor_edges_match` now adds the timeout followed by `reportAsm`, and the Markowitz-only refactor.
- **P6-M57 to P6-M122** (`ProductFormUpdate`, `SimplexIterate`, `SimplexBasis`, `HSimplexNla` and its debug code, plus the `build`-after-`addRows` note in `HFactor`; filter `nla`). The first run killed 62 and left four survivors:
  - M100, `setup` not resetting `report_`. Set-up ran only at the start, so the generator now sets up again in mid-program.
  - M102, `reportVector` analysing at exactly 25 items rather than above 25. The generator now also draws 24, 25 and 26 items.
  - M115, the basis listing of `debugCheckInvert` shown below 30 rows instead of below 20. The instance gate now runs the check with log-dev level 2 on the models with 20 to 29 rows (`afiro` among them).
  - M119, a "Large" residual reported as OK. The status of the last check wins, and random bases never left that check's residual between 10⁻⁸ and 10⁻⁴. `nla_edges_match` now makes the representation unstable with two FT updates from the logical basis: first column (ε, 1) enters at row 0, then (1, 1) at row 1, for ε from 10⁻⁶ to 10⁻¹¹.

  All four are then killed.

**Final rerun.** The full rerun of P6-M1 to P6-M122 killed 121. M36 survived: it shortens the extra space of a UR row that `updateFT` moves when the row is full. It had been killed in the first run, but the generator changes since then moved the random stream away from every full UR row.

A UR row holds at most `num_row − 1` entries, against an initial space of 5. So the move needs more than six rows, and a basis built up from the logicals. The new UR case in `factor_edges_match` provides both, and M36 is then killed.

**Result: all 122 Phase 6 mutants are killed.**

## Sign-off

Both widths pass at 10× scale, all six gates identical in each. There are no NaN payload differences in either width. The edge gates do not scale. The two UR cases were added after the 10× run and pass in both widths.

| Gate | Cases | Dumps | Standard output |
|---|---:|---:|---:|
| HFactor operations | 14,562 | 2.29 GiB | 8.0 MiB |
| HFactor on the instance models | 1,040 | 545 MiB | 37.5 MiB |
| HFactor edges | 5 | 1.3 MiB | 50 KiB |
| HSimplexNla operations | 15,000 | 2.59 GiB | 2.0 MiB |
| HSimplexNla on the instance models | 1,040 | 2.64 GiB | — |
| HSimplexNla edges | 8 | 523 KiB | — |

The log compared is 1.4 MiB per width (from the `HSimplexNla` gates). Each width took about 3.5 minutes on two cores.

The two operation-program gates also pass at 50× in both widths, again with no NaN payload differences:

| Gate | Cases | Dumps |
|---|---:|---:|
| HFactor operations | 72,737 | 11.4 GiB |
| HSimplexNla operations | 75,000 | 13.0 GiB |

**Regression.**

- Phases 1–5 are identical in all four reference variants: int32 and int64, each with and without `ZLIB=ON`.
- The `highs-rust` unit tests pass in both widths.

The `int64-zlib` run first failed the Phase 1 configuration check. That check compared the variant name with `"int64"` exactly, so it now tests for the `int64` prefix. This was a test fault, not a port difference.

**Other changes.** The README's set-up steps built only `HConfig.h` (`configure-only`). The oracle has linked the full reference library since Phase 3, so the steps now build it.

## Hazards added

- **H39.** `HFactor::reportLu` prints `std::vector` capacities, which depend on libstdc++'s growth policy and on history. The gate masks them, and the port prints its own.
- **H40.** `HFactor::updateMPF` reads `u_start[num_row]`, which is stale: no update writes it, and its value depends on earlier `setInvert` calls. The port notes it as undefined behaviour.
- **H41.** Index writes outside the `HVector` index array: `index[-1]` for a dense RHS in the PF and APF paths, and overflow through explicit zero entries (`solveMatrixT`, `btranPF`, `ProductFormUpdate`). Notes with `cxx::ub`.
- **H42.** Members without initialisers in `HFactor`, `RefactorInfo`, `HSimplexNla`, `ProductFormUpdate` and `SimplexBasis` (list above). The port starts them at zero or false.
- **H43.** The `HFactor` build preconditions are only asserted. A basic variable outside the matrix, or a build after `addRows`, writes outside the arrays in the release build. The `HFactorDebug` reports read past their vectors when `num_basic < num_row`. All are `cxx::ub` notes.
