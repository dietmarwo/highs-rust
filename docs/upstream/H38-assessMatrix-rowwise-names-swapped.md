# Draft issue for ERGO-Code/HiGHS: `assessMatrix` swaps the name vectors for a rowwise matrix and reads past them

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port. Not yet reported.*

## Title

`passModel` with a rowwise matrix and names crashes, or prints the wrong names, when the matrix has a duplicate or illegal entry

## Summary

`HighsSparseMatrix::assess` (`highs/util/HighsSparseMatrix.cpp`, v1.16.1 = `ae2dc9ee98`) passes the column names and the row names to `assessMatrix` in the same order whatever the matrix format:

```cpp
  return assessMatrix(log_options, "HighsSparseMatrix", this->name_,
                      this->vecDim(), this->numVec(), ...,
                      col_names, row_names);
```

`assessMatrix` (`highs/util/HighsMatrixUtils.cpp`) indexes `col_names` by the packed vector and `row_names` by the entry's index:

```cpp
  auto possible_col_name = [&](const HighsInt ix) {
    std::string name = "";
    if (col_names) name = " (col " + col_names[ix] + ")";
    return name;
  };
  auto possible_row_name = [&](const HighsInt component) {
    std::string name = "";
    if (row_names) name = " (row " + row_names[component] + ")";
    return name;
  };
```

That is right for a colwise matrix only. For a rowwise matrix the packed vectors are rows and the indices are columns. The messages then give a row the name of a column and a column the name of a row. When the two dimensions differ, they also read past the end of the shorter name vector.

`Highs::passModel(HighsModel)` calls `assessLp` before `lp.ensureColwise()`, so a model passed with a rowwise matrix gets here. The lambdas run only to report a duplicate entry (when duplicates are not summed) or an illegal index.

## Reproduction

`h38-repro.cpp` passes a model with one row named `only_row` and `n` columns named `x0`, `x1`, …. The matrix is rowwise and holds the entry for the last column twice:

```
$ g++ -std=c++17 -I$PREFIX/include/highs h38-repro.cpp -L$PREFIX/lib -lhighs -o h38
$ ./h38 1
ERROR:   HighsSparseMatrix User matrix matrix packed vector 0 (col x0), has duplicate entries for index 0 (row only_row)
$ ./h38 2
Segmentation fault (core dumped)
$ ./h38 5
terminate called after throwing an instance of 'std::length_error'
  what():  basic_string::_M_create
$ ./h38 9
ERROR:   HighsSparseMatrix User matrix matrix packed vector 0 (col x0), has duplicate entries for index 8 (row )
```

With one column the message names the row `x0` and the column `only_row`. With more columns, `row_names[n - 1]` is past the one-element vector. The result is a segfault, an exception from copying a garbage string, or a garbage name. Under AddressSanitizer every `n > 1` fails at that read. The illegal-index messages read `col_names[ix]` with a row index, which overruns in the same way when there are more rows than columns.

## Suggested fix

Pass the names in the order of the packed vectors and their indices:

```cpp
  const bool colwise = this->isColwise();
  return assessMatrix(log_options, "HighsSparseMatrix", this->name_,
                      this->vecDim(), this->numVec(), ...,
                      colwise ? col_names : row_names,
                      colwise ? row_names : col_names);
```

The words "col" and "row" in the lambdas would then also need to follow the format. Alternatively, `passModel` could call `ensureColwise()` before `assessLp`.

## Environment

HiGHS v1.16.1 (`ae2dc9ee98`), Release build (GCC 13.3, glibc 2.39, x86-64 Linux).
