# Draft issues for ERGO-Code/HiGHS: primal simplex, dualize, unscaling, ranging, alien bases

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port (stages 7e and 7f). Not yet reported. Seven findings of different weight; H52 (a wrong result from the CLI with two options) and H53 (a crash through the public API) have short reproducers and are worth filing first; H51 corrupts the heap but has no public reproducer yet.*

All references are to v1.16.1 (`ae2dc9ee98`), `highs/`.

**How they were found.** The tests drive `HEkk` and `solveLpSimplex` directly, on a `HighsLpSolverObject` built as `Highs` builds it, and compare every state with a Rust port. H52 and H53 have reproducers through the public interface (below); the others do not yet. Where the text says "the reference crashed", the unmodified release library crashed on a replay of the test program. The replay programs are not in this folder; `HIGHS_ORACLE_PANIC_DIR` writes them and `lp_simplex_panic_replay` runs them (see docs/logs/phase7.md).

## H50: the primal steepest edge check is always on

`simplex/HEkkPrimal.cpp:2888`:

```cpp
HighsDebugStatus HEkkPrimal::debugPrimalSteepestEdgeWeights(
    const std::string& message) {
  // Possibly force the expensive check for development work
  const bool check_primal_edge_weights = true;
  if (check_primal_edge_weights) {
    ...
    return debugPrimalSteepestEdgeWeights(alt_debug_level);
```

The development constant is `true`, so the "costly" check runs whatever `highs_debug_level` is, also in release builds. With primal steepest edge weights, every update then draws from the solver's random generator, runs up to ten extra FTRANs, and can print `HEkk::debugPrimalSteepestEdgeWeights ...` to standard output. The FTRANs update `info.col_aq_density`, so the check changes later decisions, not only the run time.

The loop that draws a nonbasic variable (`:2930`) does not end when there is none.

**Suggested fix:** set the constant to `false`.

## H51: `HEkk::undualize` keeps the dual LP's factor state

`simplex/HEkk.cpp`, the end of `undualize()`:

```cpp
  status_.has_basis = true;
  status_.has_ar_matrix = false;
  status_.has_nla = false;
  status_.has_invert = false;
  ...
  HighsStatus return_status = solve();
```

`has_fresh_invert` and `has_dual_steepest_edge_weights` are not cleared. Two things follow in the primal solve:

1. `initialiseSimplexLpBasisAndFactor` sets the NLA up again and calls `computeFactor()`, which starts with `if (status_.has_fresh_invert) return 0;`. If the solve of the dual LP ended on a fresh factorisation (no update since the last one), the primal basis is never factorised. The solves then use what the factor of the dual LP's basis left behind.
2. `dual_edge_weight_` still has one entry per row of the dual LP, and the dual simplex reads it with the primal's row count.

When the two LPs have different numbers of rows, both read and write out of range. On replay the reference aborted with heap corruption (SIGABRT) on two test programs.

The flag is still set only when the last factorisation of the dual LP's solve was not followed by an update, for example when that solve needs no iteration. That is why ordinary runs work: the reference CLI solved nine Netlib models (afiro, adlittle, avgas, 25fv47, scrs8, shell, stair, e226, israel) with `simplex_dualize_strategy = 1` and `presolve = off` to the right objective. In the tests, 603 of 37,486 solves reached the state.

**Suggested fix:** in `undualize()`, call `clearNlaInvertStatus()` (or `invalidateBasisArtifacts()`) instead of clearing `has_invert` alone, and clear `has_dual_steepest_edge_weights`.

## H52: with the direct unscaled-solution strategy, a dualized solve replaces the user's LP by its dual

**Reproducer through the CLI** (`h52-dualize-direct.opt` in this folder):

```
simplex_dualize_strategy = 1
simplex_unscaled_solution_strategy = 2
presolve = off
solver = simplex
```

```
highs --options_file h52-dualize-direct.opt check/instances/afiro.mps
```

The run ends with `Model status : Solve error` and

```
ERROR:   Dual simplex detected excessive primal values: consider scaling down the LP bounds
ERROR:   LP dimension validation (returnFromHighs) fails on row_names_.size() = 27 < 32 = num_row
```

afiro has 27 rows and 32 columns: after the run, the LP that `Highs` holds has 32 rows. `adlittle` and `israel` fail the same way; `avgas` solves.

**Cause.** `simplex/HApp.h`: the LP is dualized at line 215. With a scaled LP and `kSimplexUnscaledSolutionStrategyDirect`, line 357 then runs before any solve:

```cpp
      incumbent_lp.moveBackLpAndUnapplyScaling(ekk_lp);
```

`ekk_lp` is the dual LP at that point. It becomes the incumbent LP and is unscaled with the scale factors of the primal, which are read out of range when the dual has more columns than the primal has. The unscaled solve that follows then works on the dual as if it were the user's LP.

**Suggested fix:** call `undualize()` (or do not dualize) before the LP is moved back for the direct strategy.

## H53: `getBasicVariables` and then `run` crash at debug level 2

**Reproducer through the public API** (`h53-repro.cpp` in this folder): take an optimal basis of afiro, and in a new `Highs` with `highs_debug_level = 2` call `setBasis(basis)`, `getBasicVariables` and `run`.

```
g++ -O2 -std=c++11 h53-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h53
./h53 check/instances/afiro.mps
```

`setBasis` and `getBasicVariables` return `kOk`, and `run` dies with SIGSEGV. The same happens on adlittle, and with `presolve` at its default. At `highs_debug_level = 1` the run is normal, and with the logical basis too.

**Cause.** `simplex/HApp.h:113` calls `ekk_instance.debugRetainedDataOk(incumbent_lp)` on entry. `getBasicVariables` has called `formSimplexLpBasisAndFactor`, which moves the LP into the `HEkk`, factorises, and moves it back. The NLA still points at `HEkk::lp_`, whose vectors are now empty. At debug level 2 or more, `debugRetainedDataOk` checks the invert through that pointer.

**Suggested fix:** in `formSimplexLpBasisAndFactorReturn`, after the LP is moved back, point the NLA at it (`ekk_instance_.setNlaPointersForLpAndScale(lp)`), as `solveLpSimplex` does after its own move.

## H54: `getRangingData` reads index −1

`lp_data/HighsRanging.cpp:486`, basic bounds ranging, the "regular" branch:

```cpp
          double delta = w_out > 0 ? dxi_inc[i_out] : dxi_dec[i_out];
```

For an entering variable that is nonbasic and free (`Nmove_[j_in] == 0`), `j_out` can be set while `i_out` is −1, because only one of the two primal ratio tests found a row. The read is then `dxi_inc[-1]` or `dxi_dec[-1]`. Seen in 6 of the test programs' ranging calls.

## H55: a failed `formSimplexLpBasisAndFactor` leaves an inconsistent basis

`lp_data/HighsSolution.cpp`, `formSimplexLpBasisAndFactor(solver_object, only_from_known_basis = true)` on a singular basis returns an error. By then `HFactor::build` has replaced the singular columns by logicals in `basicIndex_`, while `nonbasicFlag_` is unchanged and `has_basis` is still set. A later `solveLpSimplex` starts from that basis. This one comes from reading the source: the tests reject the state, and the reference was not crashed for it.

## H56: `accommodateAlienBasis` with more basic variables than rows

`lp_data/HighsSolution.cpp:2085`. When the alien basis has more basic variables than the LP has rows, a singular column among the first `num_row` can be replaced by the logical of a row that does not exist, and its status is written past `row_status`. With no rows at all, `HFactor::build` reads past `col_link_first`; the reference crashed with SIGSEGV on replay.

`Highs::setBasis` does not call it in that state. But for an LP without rows, `Highs::setBasis` does not check the size of an alien basis before reading it. To be checked again when the port reaches `Highs::setBasis`.

## Smaller notes

- **H47, more cases** (see `H47-H49-dual-simplex.md`). `HEkkPrimal` has nine members without initialisers (`row_out`, `variable_in`, `variable_out`, `theta_primal`, `theta_dual`, `alpha_col`, `alpha_row`, `numericalTrouble`, `num_devex_iterations_`) that `iterationAnalysisData` copies before they are set. And under `solveLpSimplex`, `HEkk::solve` runs in a stack frame that earlier calls have written, so `HEkkDual::dualInfeasCount` really is indeterminate when it picks the phase.
- **Format.** `HEkkPrimal::correctPrimal` passes a `HighsInt` for `%d` (`HEkkPrimal.cpp:2121`); wrong with 64-bit `HighsInt`.
- **Dead code.** Hyper-sparse CHUZC in the primal simplex is switched off by a constant (`HEkkPrimal.cpp:796`), and `HEkkPrimal` computes `objective_target_` without using it, so the `kObjectiveTarget` branches of `solveLpSimplex` cannot run.
