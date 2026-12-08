# Draft issues for ERGO-Code/HiGHS: the dual simplex (`HEkkDual`, PAMI)

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port (stage 7d). Not yet reported. Three findings of different weight; they could be filed as one issue or three.*

All references are to v1.16.1 (`ae2dc9ee98`), `highs/simplex`.

## H47: `HEkkDual` reads members that it never initialised

`HEkkDual.h` gives initialisers to only a few members (`num_devex_iterations`, `new_devex_framework`, `minor_new_devex_framework`, `check_invert_condition`). Two kinds of reads happen before a write:

1. **`dualInfeasCount` in `HEkkDual::solve`.** When the basis is dual feasible with the unperturbed costs and `near_optimal` holds, the costs are not perturbed, so this block is skipped:

   ```cpp
     if (perturb_costs) {
       ekk_instance_.computeDual();
       computeDualInfeasibilitiesWithFixedVariableFlips();
       dualInfeasCount = info.num_dual_infeasibilities;
     }
     if (force_phase2) {
       solve_phase = kSolvePhase2;
     } else {
       solve_phase = dualInfeasCount > 0 ? kSolvePhase1 : kSolvePhase2;
     }
   ```

   Unless phase 2 is forced, the phase then depends on an indeterminate value. A positive garbage value sends a dual feasible, near-optimal problem into dual phase 1. The answer is still right, but the solver does extra work and logs a different path.

2. **The pivot data in the first rebuild report.** `rebuild()` calls `reportRebuild()`, which calls `iterationAnalysisData()`. That copies `row_out`, `variable_out`, `variable_in`, `delta_primal`, `theta_dual`, `theta_primal`, `alpha_col`, `alpha_row` and `numericalTrouble` into `HighsSimplexAnalysis` before any iteration has set them. Only the analysis records see these values.

`HEkk::solve` builds the `HEkkDual` on its stack. In the GCC release build of v1.16.1 (x86-64), it occupies the same slot as the `std::stringstream` of the "Choosing to use …" message, so the members hold whatever an earlier call left there.

**Suggested fix:** give these members initialisers in `HEkkDual.h`. For example `HighsInt dualInfeasCount = 0;`, and `HighsInt row_out = kNoRowChosen;` and so on for the pivot data.

## H48: PAMI repeats forever after a failed infeasibility proof

With `simplex_strategy = 3` (PAMI), the dual simplex can loop forever in phase 2, with the iteration count never changing:

1. CHUZC finds no entering variable, so `rebuild_reason = kRebuildReasonPossiblyDualUnbounded`.
2. `assessPossiblyDualUnbounded()` cannot prove infeasibility. It makes the row taboo (`addBadBasisChange(..., kFailedInfeasibilityProof, true)`) and sets `rebuild_reason = kRebuildReasonNo`, so the inner loop of `solvePhase2` goes on.
3. The serial `chooseRow()` would now skip the row, because it calls `applyTabooRowOut`. PAMI's `majorChooseRow()` (`chooseMultiHyperGraphAuto` → `chooseMultiGlobal`) never looks at taboo rows. So it picks the same row again, and steps 1–3 repeat.

`iterateMulti` also logs "PAMI skipping majorUpdate() due to multi_nFinish = 0" on every pass, so the log grows without bound too.

Run directly on `HEkk` (the port's test harness, programs kept in the highs-rust repository), the reference library looped this way on four of four sampled programs. The smallest has 4 columns and 2 rows, with an empty matrix and a row whose bounds are both 1e30. The port's guard flagged about 800 of the 65,000 solves of the 50× gate (30,000 random programs). Through `Highs::run` with presolve off, the two larger samples solve normally: Highs computes its own scaling. So **a reproducer through the public API is still to be found.**

**Suggested fix:** apply the taboo rows in `majorChooseRow` as `chooseRow` does, or treat a repeated failed proof as a reason to stop.

A related endless loop, with any strategy: the large-step pass of `HEkkDualRow::chooseFinal`

```cpp
  for (;;) {
    for (HighsInt i = workCount; i < fullCount; i++) {
      ...
      if (alpha * selectTheta >= tight) { ... }
    }
    selectTheta *= 10;
    if (totalChange >= totalDelta || workCount == fullCount) break;
  }
```

never ends if a candidate's `tight` (or the step) is NaN. In the tests this came from LPs with bounds of 1e30. It is less likely in practice, but a NaN dual makes the solver hang instead of fail.

## H49: PAMI can undo basis changes that were already committed (crash)

`HEkkDual::majorChooseRow()` (`HEkkDualMulti.cpp`) resets the PAMI bookkeeping only at its end:

```cpp
    dualRHS.chooseMultiHyperGraphAuto(choiceIndex.data(), &initialCount,
                                      multi_num);
    if (initialCount == 0 && dualRHS.workCutoff == 0) {
      // OPTIMAL
      return;
    }
    ...
  multi_nFinish = 0;
```

On the early return, `multi_nFinish` keeps the count of the previous major iteration, and `multi_choice[].row_out` keeps the rows of the old choice set. Then:

1. `minorChooseRow()` picks one of those stale rows, and a minor iteration runs on it. `multi_nFinish` now counts the earlier, already committed minor iterations as well.
2. If `majorUpdate()` then meets numerical trouble, `majorRollback()` undoes all `multi_nFinish` of them. That includes basis changes whose factor update was committed in the previous major iteration.
3. The basis becomes inconsistent: a variable is flagged nonbasic but still listed in `basicIndex_`.
4. On the next basis change, `HighsSparseMatrix::update` searches a row of the row-wise matrix for a variable that is not in the expected part, and runs past the row (`while (index_[iFind] != iVar) iFind++;`), swapping entries out of range.

The released library crashes (segmentation fault) on the smallest such program. It has an LP with 55 columns and 46 rows, a basis set with `setBasis(HighsBasis)`, `simplex_strategy = 3`, and an iteration limit. (Programs that broke the basis in other ways aborted with `double free or corruption (out)` or `corrupted size vs. prev_size`.) The port traced the basis through the rollback:

```
minor pivots  it 42: in 50 out 21 row 22   (major iteration A)
minor pivots  it 43: in 33 out 70 row 15   (major iteration A, committed)
rebuild       it 43                        (no primal infeasibilities: majorChooseRow returns early)
minor pivots  it 44: in 89 out 73 row 18   (stale choice; multi_nFinish = 3)
rollback      it 44 → 41: undoes 89/73, 33/70 and 50/21
              → basis inconsistencies: 2
```

The port stops there (an index out of range), where the reference writes out of range and crashes. A reproducer through the public API is still to be built: the program was run directly on `HEkk`, with the generator's scale factors.

**Suggested fix:** reset `multi_nFinish = 0` (and the choices' `row_out`) before the early return, or at the start of `majorChooseRow` whenever it chooses again.

## Reproducers in the highs-rust repository

These are programs of `HEkk` operations for the port's test harness (`crates/highs-oracle`), not public-API programs:

- `docs/upstream/h48-pami-taboo-small.trace` and `h48-pami-taboo-30x23.trace` are generator traces. Run them on the reference with `HIGHS_ORACLE_CPP_REPLAY=$PWD/<file> timeout 60 cargo test -p highs-oracle --test phase7 hekk_cpp_replay -- --ignored --nocapture`, and the time limit ends them.
- `docs/upstream/h49-pami-rollback.prog` is a program file. Run it on the reference with `HIGHS_ORACLE_PANIC_FILE=$PWD/<file> HIGHS_ORACLE_PANIC_CPP=1 cargo test -p highs-oracle --test phase7 hekk_panic_replay -- --ignored --nocapture`, which segfaults. The paths must be absolute: the test runs in the crate's directory. Without `HIGHS_ORACLE_PANIC_CPP` it runs on the port, which panics on the index.

## How they were found

The highs-rust port runs the same operations on the compiled library and on the port, and compares the complete solver state after every operation and at every iteration (through the simplex interrupt callback), byte for byte, in both `HighsInt` widths. A generator runs every operation on the port first. Where the port meets something the original leaves undefined, or a loop the original never leaves, the operation is not used. These three came up as such rejections:

- **H47:** the gate zeroes the stack before `HEkk::solve` so that both sides agree.
- **H48:** the port has a guard: 10,000 passes without a new iteration.
- **H49:** the port panics on the index where the reference writes out of range.

Each was then checked against the reference with a time limit or by the crash.
