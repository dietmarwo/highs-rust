# Draft issue for ERGO-Code/HiGHS: debug reports pass `int` for `%ld`, and `HSimplexNla::reportVector` reads past its vector

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port. Not yet reported. Low priority: both are in debug-only code.*

## Title

Simplex debug reports: `int8_t`/`bool` arguments for `HIGHSINT_FORMAT`, and an over-read in `HSimplexNla::reportVector`

## 1. `int` arguments for `HIGHSINT_FORMAT` (H45)

Several reports in `highs/simplex/HEkkDebug.cpp` (v1.16.1 = `ae2dc9ee98`) pass an `int8_t` or a `bool` where the format has `HIGHSINT_FORMAT`. For example, in `debugSimplex`:

```cpp
      highsLogDev(options.log_options, HighsLogType::kError,
                  "HEkk::debugSimplex - %s: Iteration %" HIGHSINT_FORMAT
                  " Basic variable %" HIGHSINT_FORMAT
                  " has nonbasicMove = %" HIGHSINT_FORMAT "\n",
                  message.c_str(), iteration_count, iVar,
                  basis.nonbasicMove_[iVar]);
```

`nonbasicMove_` is `std::vector<int8_t>`, so the argument is promoted to `int`. With `HIGHSINT64`, `HIGHSINT_FORMAT` is `"ld"`, and passing an `int` for `%ld` is undefined behaviour. In practice `printf` reads the whole 64-bit argument slot, and the upper half is whatever the compiler left there. In the GCC release build of v1.16.1 (x86-64), a move of −1 prints as follows:

- **`4294967295`** where GCC loads the byte with `movsbl`, which zeroes the upper half: the line above, every report in `debugOneNonbasicMoveVsWorkArraysOk` (`nonbasicMove_[var]`), and the flag in `debugNonbasicFreeColumnSet`;
- **`-1`** where it loads with `movsbq`: the move-error report in `debugSimplex`, `[%ld <> %ld]`.

The same pattern passes `bool`s (`status.has_basis` and the others in `debugOkForSolve`). These are not wrong in practice, because a `bool` is never negative.

**Suggested fix:** cast these arguments to `HighsInt`, as `debugSimplex` already does for `nonbasicFlag_` (`HighsInt flag = basis.nonbasicFlag_[iVar];`).

## 2. `HSimplexNla::reportVector` analyses `num_row_` values (H46)

`highs/simplex/HSimplexNla.cpp`:

```cpp
void HSimplexNla::reportVector(const std::string& message,
                               const HighsInt num_index,
                               const vector<double>& vector_value,
                               const vector<HighsInt>& vector_index,
                               const bool force) const {
  if (!report_ && !force) return;
  assert((int)vector_value.size() >= num_index);
  if (num_index <= 0) return;
  const HighsInt num_row = lp_->num_row_;
  if (num_index > kReportItemLimit) {
    analyseVectorValues(nullptr, message, num_row, vector_value, true);
```

`vector_value` has `num_index` entries, not `num_row`. `HEkk::proofOfPrimalInfeasibility` calls it for the proof (`proof_value_`, one entry per column with a nonzero). When the proof has more than 25 entries and fewer than `num_row`, the analysis reads past the vector. The call runs only when `debug_iteration_report_` is set, and that is never the case in a release build.

**Suggested fix:** `analyseVectorValues(nullptr, message, num_index, vector_value, true);`.

## How it was found

The highs-rust port runs the same operations on the compiled library and on the port and compares their output byte for byte, in both `HighsInt` widths. The first port printed every such `int` argument zero-extended; the 64-bit gate then differed at the move-error report of `debugSimplex`. The disassembly of `libhighs.so` (`objdump`, the loads before each `highsLogDev` call) shows which call sites sign-extend.
