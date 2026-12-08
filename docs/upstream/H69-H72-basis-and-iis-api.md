# Draft issues for ERGO-Code/HiGHS: the basis and IIS API

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port (stage 8e). Not yet reported. H69 is two crashes through the public API with a ten-line reproducer.*

All references are to v1.16.1 (`ae2dc9ee98`), `highs/lp_data/`.

## H69: the basis functions write through null pointers

**Reproducer** (`h69-repro.cpp` in this folder): solve a 2×2 LP, then

```cpp
  std::vector<double> v(2);
  std::vector<HighsInt> idx(2);
  HighsInt nnz = 0;
  h.getBasisInverseRow(0, v.data(), nullptr, idx.data());   // ./h69 1: segmentation fault
  h.getReducedRow(0, v.data(), &nnz, nullptr);              // ./h69 2: segmentation fault
```

Both calls crash the unmodified library.

- **Indices without a count.** `Highs.h` documents the count as optional ("returning the indices of the nonzeros unless row_num_nz is nullptr"). `basisSolveInterface` (`HighsInterface.cpp:1557`) decides by the index pointer and then writes the count through the null count pointer. The same holds for `getBasisInverseCol`, `getBasisSolve`, `getBasisTransposeSolve` and `getReducedColumn`.
- **A count without indices.** `getReducedRow` (`Highs.cpp:2877`) decides by the count pointer and writes the indices through the null index pointer.

**Suggested fix:** write indices only when both pointers are non-null, in both places.

## H70: `getBasicVariables` returns stale values for an alien basis

After a change that makes the basis alien (for example `changeCoeff` on a basic column), `getBasicVariablesInterface` (`HighsInterface.cpp:1465`) calls `formSimplexLpBasisAndFactor`, which takes its alien-basis branch and returns OK without an invert. The function then copies `basicIndex_`, which has been cleared: it reads past the vector's size. Seen with the LP of the reproducer above: `run`, `changeCoeff(0, 0, 3.0)`, `getBasicVariables` returns `-1 0` from the old storage and status OK.

## H71: `getIterate` after the model changed its dimensions

`putIterate` saves the simplex iterate, and nothing clears it when columns or rows are added or deleted. `getIterate` (`Highs.cpp:3264`, `HEkk::getIterate`) then restores a basis and an invert of the old dimensions, and `getHighsBasis` and the next solve read past them.

## H72: two out-of-range reads in the IIS code

- The elasticity filter can return with IIS rows but no row bounds recorded (an `assert(num_iis_row == 0)` at about `HighsInterface.cpp:2735` is compiled out in release builds). `HighsIis::setLp` then reads `row_bound_[0]` of an empty vector (`HighsIis.cpp:463`).
- `HighsIis::setLp` for a row-wise incumbent matrix pushes the IIS matrix starts once per column instead of once per row (`HighsIis.cpp:498`); `lpDataOk` then reads past the starts.

Each was seen once in 3,000 random programs.

## Smaller notes

- **More of H47 and H66 (uninitialised data):** `getDualRaySparse` on an object without a model reads the ray record, which nothing has initialised; and `clearHighsCallbackOutput` never sets `mip_total_lp_iterations`, `cutpool_num_col` and `cutpool_num_cut`, so a callback registered on the inner `Highs` of the IIS deletion filter receives stack garbage in them.
- **More of H60:** `computeIllConditioning` sorts multipliers that can be NaN with `std::sort` (about `HighsInterface.cpp:3247`).
- `elasticityFilter` passes a `size_t` for `%d`.
- `HighsIis::reportIteration` decides by a five-second wall-clock interval whether to print a line.
