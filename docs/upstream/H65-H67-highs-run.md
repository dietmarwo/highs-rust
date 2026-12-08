# Draft issues for ERGO-Code/HiGHS: `Highs::run`

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port (stage 8c). Not yet reported. H67 and H65 reproduce through the public API with a few lines each.*

All references are to v1.16.1 (`ae2dc9ee98`), `highs/lp_data/Highs.cpp`.

## H67: a warning from a file option makes `run` return without solving

**Reproducer** (`h67-repro.cpp` in this folder): an LP without column or row names, `write_model_file` set, then `run`.

```
run: Warning, model status: Not Set
run without write_model_file: Ok, model status: Optimal
```

**Cause.** `Highs::run`, lines 1288 to 1295:

```cpp
  HighsStatus status = HighsStatus::kOk;
  if (this->options_.read_solution_file != "")
    status = this->readSolution(this->options_.read_solution_file);
  if (this->options_.read_basis_file != "")
    status = this->readBasis(this->options_.read_basis_file);
  if (this->options_.write_model_file != "")
    status = this->writeModel(this->options_.write_model_file);

  if (status != HighsStatus::kOk) return status;
```

`writeModel` returns `kWarning` when it has to invent names, which is the normal case for a model built through the API. The run then stops with that warning: nothing is solved and the model status stays `kNotset`. The model file is written, so the run looks as if it had worked. A second point in the same lines: each status overwrites the one before, so an error from `readSolution` is lost when `readBasis` succeeds.

**Suggested fix:** return only on `kError`, and combine the three statuses (`interpretCallStatus`) instead of overwriting.

## H65: a failed run with user scaling deletes Hessian entries for good

**Reproducer** (`h65-repro.cpp` in this folder): a QP with Hessian diagonal 1e-8, `user_objective_scale = -4`, `run`; then `user_objective_scale = 0` and `run` again.

```
Hessian nonzeros before: 2
WARNING: User-scaled problem has some excessively small Hessian values
WARNING: HighsHessian Hessian matrix contains 2 |value| in [6.3e-10, 6.3e-10] at/below tolerance of 1e-09: ignored
ERROR:   Highs::run: model_.assess returns status Warning
run with user_objective_scale = -4: Error; Hessian nonzeros after: 0
ERROR:   Exception vector::_M_default_append in active set QP solver
run with user_objective_scale = 0: Error, model status: Solve error
```

**Cause.** `run` applies the user scaling to the model and then calls `model_.assess` (line 1311). The assessment removes the Hessian values that the scaling made small and returns a warning, which `run` treats as an error. The scaling is undone, but the removed entries are not put back: the user's model has lost its Hessian values. The Hessian keeps its dimension and starts, so the next run's `okHessianDiagonal` (`model/HighsHessianUtils.cpp:169`, through `HighsHessian::diagonal`) reads `value_[start_[iCol]]` past the values, and the QP solver ends in an exception.

**Suggested fix:** assess a copy, or assess before the user scaling is applied to the incumbent model.

## H66: the logging callback gets an uninitialised output struct

`io/HighsIO.cpp:175` and `:241` build a `HighsCallbackOutput` with only `log_type` set and pass it to the user's callback. The C wrapper (`Highs.cpp:3072`) copies every member into the C struct. A callback that reads another field on a logging call, for example `running_time`, reads indeterminate memory.

## A smaller note

`lpReportTimes` (lines 2492 to 2497) prints "Strange: Solve time = …; Sum times = …" at a development log level whenever the timer overhead of a run exceeds ten per cent, which happens for LPs solved in microseconds.
