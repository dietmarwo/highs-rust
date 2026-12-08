# Draft issues for ERGO-Code/HiGHS: the `Highs` class (options file, option strings, `passModel`, `matrixImage`)

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port (stage 8b). Not yet reported. H61 is a use after free through the public API and is the one worth filing first.*

All references are to v1.16.1 (`ae2dc9ee98`), `highs/`.

## H61: `readOptions` writes through a log file it has closed

**Reproducer** (`h61-repro.cpp` in this folder): with a log file open, read an options file that changes `log_file` and then contains an error.

```cpp
  // h61.opt:  log_file = second.log
  //           no_such_option = 1
  Highs highs;
  highs.setOptionValue("log_file", "first.log");
  highs.readOptions("h61.opt");
```

Under valgrind, the unmodified library reports

```
Invalid read of size 4
   at __vfprintf_internal
   by __fprintf_chk
   by highsLogUser(HighsLogOptions const&, HighsLogType, char const*, ...)
   by getOptionIndex(...)
   by setLocalOptionValue(...)
   by loadOptionsFromFile(...)
   by Highs::readOptions(...)
 Address ... is ... inside a block ... free'd
   by fclose
```

Without valgrind this run happens to finish; in the port's tests the same pattern made the reference crash with SIGSEGV, or abort later with `free(): invalid size`.

**Cause.** `io/LoadOptions.cpp:15`: `loadOptionsFromFile` takes a copy of the log options for its own reports before it reads the file. The line `log_file = second.log` goes through `highsOpenLogFile`, which closes the old stream. The copy still holds the old `FILE*`, and the error for the next bad line is written through it.

**Suggested fix:** report through `options.log_options` (the live object) inside the loop, or refresh the copy after each line that sets `log_file`.

## H62: an integer option set from "", "+" or "-" reads uninitialised values

`lp_data/HighsOptions.cpp`, the `int` branch of `setLocalOptionValue(..., const std::string value)` (about line 563):

```cpp
      HighsInt value_int;
      int scanned_num_char;
      const char* value_char = value.c_str();
      sscanf(value_char, "%" HIGHSINT_FORMAT "%n", &value_int, &scanned_num_char);
      const int value_num_char = strlen(value_char);
      const bool converted_ok = scanned_num_char == value_num_char;
```

When `sscanf` matches nothing (an empty string, or only a sign), `%n` is not reached, and `scanned_num_char` and `value_int` are read uninitialised. Whether the call returns an error then depends on the stack. Seen in the tests: the same call returned `kError` in the reference where a zero-initialised read accepts the empty string as 0.

**Suggested fix:** initialise both, for example `int scanned_num_char = -1;`, and check the return value of `sscanf`.

## H63: `passModel` analyses the LP before it is checked

`lp_data/Highs.cpp:507`: with `highs_analysis_level & kHighsAnalysisLevelModelData`, `passModel` calls `analyseLp` on the user's LP before `assessLp` has validated it. Vectors shorter than the dimensions, or a row-wise matrix, are read out of range. With no rows, `analyseMatrixSparsity` reads `CatK[-1]` (`util/HighsUtils.cpp`, about line 640).

## H64: `matrixImage` on a row-wise matrix

`lp_data/Highs.cpp:1001`: `Highs::matrixImage` does not make the matrix column-wise. After `setMatrixFormat(MatrixFormat::kRowwise)`, the picture writer treats row starts as column starts and reads and writes outside its arrays.

## Smaller notes

- **H56 confirmed:** for an LP without rows, `Highs::setBasis` with an alien basis reads `basis.col_status[iCol]` and writes `basis_.col_status[iCol]` without a size check (`Highs.cpp:3168`).
- **`writeLocalModel`:** its "repeated column or row names" error can be reached only with zero columns or rows and duplicate names, because `normaliseNames` replaces the names first.
