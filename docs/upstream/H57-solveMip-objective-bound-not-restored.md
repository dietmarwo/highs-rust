# Draft issue for ERGO-Code/HiGHS: `solveMip` does not restore `objective_bound`

*Draft for Dietmar to file. Found while porting `HighsSolve.cpp` (highs-rust, stage 8a). Not yet reported.*

Reference: v1.16.1 (`ae2dc9ee98`), `highs/lp_data/HighsSolve.cpp:1127`.

```cpp
  const double objective_bound = options.objective_bound;
  if (options.objective_bound < kHighsInf) {
    highsLogUser(..., "Resetting the objective_bound value of %g to the default of "
                 "%g for the duration of the MIP solve\n",
                 options.objective_bound, kHighsInf);
    options.objective_bound = kHighsInf;
  }
```

The local `objective_bound` is never used again, so the option is not set back after the MIP solve. The log says "for the duration of the MIP solve", but the user's value is lost for every later run of the same `Highs` object.

**To reproduce** (`h57-repro.cpp` in this folder): set `objective_bound = 10`, run a two-variable MIP, and read the option back. Against the unmodified v1.16.1 library it prints

```
objective_bound before run: 10, after run: inf
```

**Suggested fix:** restore `options.objective_bound = objective_bound;` after the solve (on every return path of `solveMip` after this point).

## Smaller notes from the same file and its neighbours

- **`solveLp` uses its message as a format string** (`HighsSolve.cpp:173`): `highsLogUser(..., (message + "\n").c_str())`. Every caller passes a literal without `%` today.
- **`relativeNumberOfAlmostIdentical`** (`util/HighsSolverSelect.cpp:37`) sorts values with `std::sort` that can be NaN for an LP with NaN data, which is not a strict weak order.
- **`highs::parallel`:** `num_threads()` before the scheduler is initialised dereferences a null deque; `cancel` with more than 8,192 tasks on a deque writes past the task array (`HighsSplitDeque.h:306`); `for_each` with a grain size below one recurses without end on a range longer than the grain. All three are asserted only.
