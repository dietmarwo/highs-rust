# highs-rust: work log for Phases 2–4

Started 7 December 2026, 08:14 (UTC−3) · Second session from 09:46 · Third session from 10:33 · Last updated 11:09 · Upstream HiGHS v1.16.1 (`ae2dc9ee98`) · Previous log: [phase1.md](phase1.md) (Phase 1)

## Decision recorded first: LP-IP-craft integration

Dietmar decided (7 December 2026) that parts of the port, for example presolve or the dual simplex, should feed into LP-IP-craft. This changes the API rules in PLAN.md (§10):

- Every layer exposes a public, documented Rust API at the level of the upstream module (`lp_data::HighsLp`, `io::filereader`, later `presolve`, `simplex`). The internals stay literal translations.
- Data that crosses into LP-IP-craft (models, solutions, bases) uses the port's own types (`HighsLp`, `HighsSparseMatrix`), so a model read by the exact HiGHS reader can be handed over without conversion loss.
- Names are byte strings (`Vec<u8>`), as `std::string` is in C++. Converting them to `String` is the caller's choice.

## Phase 2: containers, sorting and utilities

Result: **gate passed** for both `HighsInt` widths, plus a mutation check (16 killed, 1 equivalent).

### Scope as executed

| Upstream | Rust module | Status |
|---|---|---|
| `util/HighsHash.h` lines 801–1289 (`HighsHashTable`, entries) | `util/highs_hash.rs` | ported, gated |
| `extern/pdqsort/pdqsort.h` (zlib licence, marked as altered) | `ext/pdqsort.rs` | ported, gated |
| `util/HighsSort.h/.cpp` | `util/highs_sort.rs` | ported, gated |
| `util/HSet.h/.cpp` | `util/hset.rs` | ported, gated |
| `util/HighsDisjointSets.h` | `util/highs_disjoint_sets.rs` | ported, gated |
| `util/HighsDataStack.h` | `util/highs_data_stack.rs` | ported, gated |
| `util/HighsSplay.h` | `util/highs_splay.rs` | ported, gated |
| `util/HighsRbTree.h` | `util/highs_rb_tree.rs` | ported, gated |
| `util/HighsMatrixSlice.h` | `util/highs_matrix_slice.rs` | ported, gated |
| `util/HighsSparseVectorSum.h` | `util/highs_sparse_vector_sum.rs` | ported, gated |
| `util/HighsLinearSumBounds.h/.cpp` | `util/highs_linear_sum_bounds.rs` | ported, gated |
| `util/HighsTimer.h` | `util/highs_timer.rs` | ported, gated (bookkeeping and report text) |
| `util/stringutil.h/.cpp` | `util/stringutil.rs` | ported, gated |
| `util/HighsMemoryAllocation.h`, `util/HighsComponent.h` | `util/highs_memory_allocation.rs`, `util/highs_component.rs` | ported (trivial, no gate) |
| `lp_data/HConst.h` (needed by `HighsSort`) | `lp_data/hconst.rs` | ported (constants) |
| C runtime: `std::partition`, heap algorithms, `snprintf`, libm transcendentals | `cxx/algo.rs`, `cxx/heap.rs`, `cxx/printf.rs`, `cxx/libm.rs` | written, gated |

**Moved out of Phase 2, with reasons:**

- `util/HighsHashTree.h` (1,472 lines) moves to **Phase 9**. Its only users are presolve and the MIP clique table. Porting it now would have delayed the readers, which LP-IP-craft can use first.
- `util/HighsUtils.h/.cpp` moves to **Phase 3**, because it depends on `HighsLogOptions` (`io/HighsIO`).
- `util/HighsUndoStack.h` moves to **Phase 8**. It stores closures that hold references to fields of `Highs`, which needs a Rust design together with its only users (`Highs.cpp`, `HighsInterface.cpp`, `HighsSolve.cpp`).
- `util/HighsAvailableMemory` moves to **Phase 14** (HiPO only) and `util/HighsDynamicLibrary` to **Phase 15** (external API only).

### Oracle and tests

- `shim/phase2.cpp` holds the black-box programs. `shim/phase2_whitebox.cpp` reads private state, using C++'s explicit-instantiation access rule, so the upstream code is compiled unchanged.
- Every container runs as an operation program. After each step, a 64-bit FNV digest of its complete state is compared. For hash tables that state is the slot layout, so iteration order is covered too.
- 14 tests. At scale 1 they compare about 1.6 million steps per width in 2.3 seconds. The results at scale 10 are in the sign-off table at the end of this log.

### Findings

1. **Two kinds of undefined behaviour in `HighsHashTable` (hazard H19).** Both affect only entries that are not trivially copyable:
   - The copy constructor `std::copy`-assigns into uninitialised slots.
   - `erase()` move-assigns into an entry it has just destroyed. With `std::vector` keys this is a double free, which glibc reports and aborts on.

   The one such table in HiGHS is `HighsHashTable<std::vector<HighsGFkSolve::SolutionEntry>>` in `HighsModkSeparator.cpp`. It must be checked in Phase 11 (whether it ever calls `erase` or is copied). The gate keeps vector-key tables to insert, lookup, clear and reset.
2. **`HSet` before `setup()`.** `max_entry_` is uninitialised, so `in()` reads out of bounds. That is out of domain, and the gate starts every program with a valid setup.
3. **Splay trees need unique keys.** `highs_splay_link` asserts that keys are unique, and `highs_splay_unlink` searches only the right subtree on equal keys. With duplicates, both the original and the port misbehave. The gate uses unique keys, as HiGHS does.
4. **`resetHighsTimer` keeps `clock_time`.** It clears every vector except `clock_time`, so clocks defined after a reset start with stale times. This is reproduced (mutant P2-M16 shows that the "fix" is detected).
5. **Equal elements.** pdqsort, the heap fallback, `std::partition` and HiGHS's own heap sorts all put equal keys in an algorithm-specific order. The gate sorts records whose keys tie while their tags differ, and requires the same tag order. All five sorting paths agree with the oracle: pdqsort branching and branchless, `make_heap` + `sort_heap`, `push_heap`/`pop_heap`, and `make_heap` alone. The heap and partition routines were written from the algorithms' behaviour, without translating libstdc++ source (GPL, rule R6).
6. **`HighsLinearSumBounds` holds raw pointers** to presolve's bound arrays. The Rust API passes a `BoundArrays` view on every call instead; the arithmetic is unchanged.

### The mutation check found a weak test

The first mutation run let two mutants survive:

- **P2-M2 (hash table shrink threshold 1/4 → 1/3)** survived because the generated programs called `clear()` about once every 100 operations, so tables rarely shrank from a large capacity. I added "fill every key, then drain in random order" programs and made clears rarer (0.2%). The mutant is now killed.
- **P2-M8 (`maxHeapify` tie choice)** was not a weak test. Ties between equal integers cannot be observed when only values are sorted. It is now recorded as equivalent (E3), and the killing mutant targets the variant that sorts with an index array.

| Mutant | Result |
|---|---|
| P2-M1 hash table maximal probe distance 126 | killed |
| P2-M2 shrink below 1/3 instead of 1/4 | killed (after the test fix) |
| P2-M3 grow at 3/4 instead of 7/8 load | killed |
| P2-M4 pdqsort insertion threshold 23 | killed |
| P2-M5 pdqsort block size 32 | killed |
| P2-M6 heap prefers the left child on ties | killed |
| P2-M7 `std::partition` as forward partition | killed |
| P2-M8 `maxHeapify` with indices, right child on ties | killed |
| P2-M9 `HSet::remove` without swap-with-last | killed |
| P2-M10 disjoint sets tie rule | killed |
| P2-M11 cancelled sparse entry kept as epsilon | killed |
| P2-M12 splay without zig-zig | killed |
| P2-M13 red-black insert fixup | killed |
| P2-M14 implied bound ignores its source row | killed |
| P2-M15 `rtrim` of an all-blank string | killed |
| P2-M16 `resetHighsTimer` clears `clock_time` | killed |
| E3 `maxHeapify` on values only, right child on ties | equivalent (survives) |

## Phase 3: data model, options and logging

Result: **gate passed** for both widths, with a mutation check (7 killed, 2 equivalent). Phase 3 is **partial**: the parts that the readers and LP-IP-craft need first are done; the rest of the data model is listed under "Remaining" at the end of this log.

| Upstream | Rust module | Status |
|---|---|---|
| `lp_data/HighsOptions.h/.cpp` (167 records, set/get/check/pass/reset/write) | `lp_data/highs_options.rs`, `highs_options_table.rs` (generated) | ported, gated |
| `io/HighsIO.h/.cpp` (logging, string helpers) | `io/highs_io.rs` | ported, gated |
| `lp_data/HighsStatus.h/.cpp` | `lp_data/highs_status.rs` | ported, gated |
| `lp_data/HConst.h` (rest) | `lp_data/hconst.rs` | ported |
| `lp_data/HStruct.h`: `HighsScale`, `HighsLpMods`, `HighsNameHash`, `HessianOracle` | `lp_data/hstruct.rs` | data and `clear` ported, gated through the readers |
| `lp_data/HighsLp.h/.cpp`: struct, constructor, `clear`, `clearScale`, format delegates, simple queries | `lp_data/highs_lp.rs` | ported, gated through the readers |
| `util/HighsSparseMatrix.h/.cpp`: struct, `clear`, `exactResize`, format queries, `numNz`, `range`, `setFormat`, `ensureColwise/Rowwise`, `setEmptyColwise`, `createRowwise/Colwise`, `oppositeFormat`, `getRowwise/Colwise` | `util/highs_sparse_matrix.rs` | ported, gated |
| `model/HighsHessian`, `model/HighsModel`: structs, `clear`, simple queries | `model/highs_hessian.rs`, `model/highs_model.rs` | ported, gated through the readers |
| `util/HighsUtils`: `highsSparseTranspose`, `wordIsFiniteDouble` | `util/highs_utils.rs` | ported, gated |
| `lp_data/HighsModelUtils.cpp`: `findModelObjectiveName` | `lp_data/highs_model_utils.rs` | ported, gated through the readers |

### The oracle is now the reference library itself

From Phase 3 on, `shim/phase3.cpp` links against `reference/install-<variant>/lib/libhighs.so`. The library exports its C++ symbols (3,614 functions, including `setLocalOptionValue`, `writeOptionsToFile`, `highsLogUser` and the file readers). The gate therefore calls the compiled HiGHS directly, not a recompilation of its sources. `build.rs` links the library with an rpath, and the tests refuse to build without it.

### Option table, generated from the reference

`tools/gen_options.py` writes `lp_data/highs_options_table.rs` (167 records: 47 bool, 65 int, 34 double, 21 string) from a dump of the reference's records (`cargo run -p highs-oracle --example dump_options`). Generating the table instead of hand-copying it avoids transcription errors in the 167 descriptions and bounds.

- **Width-dependent values.** The dumps of both widths are compared: values that differ are `kHighsIInf` and become `K_HIGHS_I_INF`.
- **Field names** are the record names. One struct field has no record (`pdlp_features_off`, default 0). `mip_debug_solution_file` exists only under `HIGHS_DEBUGSOL`.
- **Shared fields.** `output_flag`, `log_to_console` and `log_dev_level` are `Rc<Cell<_>>`, because `HighsLogOptions` points at them in C++. `HighsOptions::clone` gives the copy fresh cells and re-points its log options, as the C++ copy constructor does.

### Text parsing and formatting through the C library

Option values are parsed with libc `sscanf("%d%n")` and `atof`, and all text is formatted with libc `snprintf` (`cxx::cstdlib`, `cxx::printf`). Rust's `parse` and `format!` accept and print different things: `atof("1.5e")`, `%g`, `%11.4e`, overflow in `sscanf`.

### Gate (all pass, both widths)

| Test | What is compared |
|---|---|
| `option_table_matches` | all 167 records: name, type, advanced flag, description, default, bounds (bits) |
| `option_setting_and_reporting_match` | random option-setting programs (string and typed setters): status, all 167 values after every step, every log message; then `writeOptionsToFile` in minimal, full and Markdown form, with and without "deviations only", byte for byte; `checkOptions`, `passLocalOptions`, `resetLocalOptions` |
| `logging_matches` | `highsLogUser` and `highsLogDev` for every log type and dev level, with output switched on and off: callback text, including the 1,023-byte truncation |
| `io_strings_and_status_match` | `highsDoubleToString`, `highsGapToString`, the bool, plural, time and Markdown helpers, `getFilenameExt`, `highsStatusToString`, `worseStatus` |
| `sparse_matrix_format_layer_identical` (in `tests/phase4.rs`) | 20,000 random matrices per scale unit, both formats, unsorted and repeated minor indices, `-0.0` values, with and without a name: every format operation listed above, whole matrix compared bitwise |

### Findings

1. **Integer option text that `sscanf` cannot read** (for example `"+"`, `"e5"`, or an empty value after trimming) makes the original use uninitialised locals. Whether it is accepted depends on stack contents. This is out of domain; the gate keeps integer texts that start with an optional sign and a digit.
2. **The `hipo` solver message depends on the installation (hazard H20).** Requesting `solver=hipo` without HiPO logs a message that includes the load status of the optional extras library, which depends on paths. The gate compares the status of such calls but not that one message.
3. **`highsTimeToString` prints whole seconds in release builds.** It formats with `std::to_string(static_cast<int>(time))` under `NDEBUG`. The port follows the release build, which is the reference.
4. **`ensureColwise()` on a row-wise matrix drops the matrix name.** It does `*this = oppositeFormat()`, and the temporary has an empty name. So `HighsLp::a_matrix_.name_` (`"HighsLp::a_matrix_"`) is lost after a format change. Reproduced; mutant P3-M6 confirms the gate sees it.
5. **`HighsLp::setFormat` does not synchronise the matrix dimensions** with the LP's. That is consistent with finding 1 of Phase 4.
6. **The `HighsLpMods::isClear()` check ignores the four `save_inf_cost_*` vectors.** I first wrote the obvious version that checks all of them; comparing it against the source caught the difference before the gate ran. The port follows the original.

## Phase 4: readers and writers

Result: **gate passed** (after three sessions on 7 December). The first session ported the free-format MPS reader; the second, "Phase 4, continued", added the fixed-format reader and the MPS writer; the third, "Phase 4, finished", added the LP format, the dispatch, `HighsMatrixPic` and compressed input.

| Upstream | Rust module | Status |
|---|---|---|
| `io/HMpsFF.h/.cpp` (free-format MPS: all sections, including QUADOBJ/QMATRIX, QSECTION/QCMATRIX, CSECTION, SOS/SETS and the rejected sections) | `io/hmps_ff.rs` | ported, gated |
| `io/FilereaderMps.cpp`: `readModelFromFile`, free-format branch | `io/filereader_mps.rs` | ported, gated; the fixed-format branch panics with "not yet ported" so that it can never return a result that differs from the original |
| `io/Filereader.h`: `FilereaderRetcode` | `io/filereader.rs` | ported |

### Gate

`tests/phase4.rs` calls `HMpsFF::loadProblem` and `FilereaderMps::readModelFromFile` in `libhighs.so` (`shim/phase4.cpp`). Each read is compared on three things:

- the return code, plus the parser's `warning_issued_` flag;
- the whole `HighsModel` in a canonical text dump: every field of `HighsLp` (including the matrix, names, scale, mods and name-hash sizes) and of `HighsHessian`, with doubles as bit patterns;
- the complete log text through the user log callback, with `log_dev_level` 0 and 1, so that the `highsLogDev` messages are compared too.

| Test | What is read |
|---|---|
| `mps_instances_identical` | all 93 MPS files in `check/instances` (246,369 lines), both log levels, both entry points; plus a missing file |
| `mps_fuzzed_identical` | 1,500 fuzzed files per scale unit. Each is a small instance with 1 to 4 mutations: delete, duplicate or swap lines; replace, delete, insert or recase tokens; insert section headers and malformed lines; truncate the file; add CR, tabs or trailing blanks; change numbers (including `1d3`, `nan`, `1e400`, `4294967296.5`). About half the files are rejected as malformed (parser error) and about 10% contain warnings, so the error paths and their messages are covered as well as successful reads. |

When the free-format reader hands over to the fixed-format reader (about 8% of the fuzzed files, none of the instances), the test compares everything up to the hand-over (`HMpsFF` return code, model, log) and skips the `FilereaderMps` comparison, because the fixed-format reader is not yet ported.

### Findings

1. **A model read from MPS has a zero-dimension matrix header.** `HMpsFF::loadProblem` fills `a_matrix_.start_`, `index_` and `value_` but never sets `a_matrix_.num_col_` or `num_row_`, which stay 0; `Highs::passModel` sets them later. The port reproduces this. **LP-IP-craft must call `lp.set_matrix_dimensions()` on a model from the reader before using `a_matrix_` on its own.** This is now in PLAN.md §10.
2. **`assert`s that file input can violate.** The reference is built with `NDEBUG`, so its asserts do nothing. My first translation made them `debug_assert!`. The fuzzer then stopped the port on a second COLUMNS section (`assert(num_col == 0)`), where the original simply carries on. Five asserts in `HMpsFF` can be violated by input; for example, an infinite RHS breaks `assert(row_upper < inf)` in RANGES. They are now comments, not checks. The general rule is now part of R10 in PLAN.md §3: an original assert becomes `debug_assert!` only when it is an invariant of the code.
3. **Integer bounds are checked with the x86 conversion.** `LI`/`UI`/`SI` bounds are tested for integrality by `value - static_cast<HighsInt>(value)`. For values outside the `HighsInt` range (for example `1e30`), the conversion gives the "integer indefinite" value, so the original warns "not integer"; a check based on `trunc` would not. Mutant P4-M8 confirms the gate sees this.
4. **The free-format reader treats any word starting with `MAX` or `MIN` as a sense keyword** when it stands alone on a line (`MAXIMIZE`, but also a column named `MINCOL`). This is reproduced. Mutant P4-M3 at first survived this; see below.
5. **`HighsLp` keeps `a_matrix_.name_` through `loadProblem`** (`"HighsLp::a_matrix_"`), while `HighsHessian::clear()` names the Hessian `"Hessian"`. Both are compared by the gate.

### The mutation check found two harness bugs and one weak test

- **Shared log buffer.** The shim collects log text in one global buffer, and Rust runs tests in parallel. The first mutation run therefore "killed" two mutants that are in fact equivalent (E4 and G1), because two test threads wrote into each other's logs. The test now holds a lock around every shim call, as the Phase 3 tests already did. I re-ran all Phase 4 mutants after the fix.
- **A filter that matched no test.** P3-M4 named a test that does not exist, so zero tests ran and the mutant "survived". `tools/mutants.py` now stops when a filter matches no test.
- **Weak test (P4-M3).** Once the race was gone, P4-M3 (`MAX` prefix of four letters) survived. Its earlier "kill" had been an effect of the race. The fuzzer never placed a word that starts with `MAX` or `MIN` and has four or more letters where the prefix rule decides the outcome. It now inserts such lines (`MAXIMIZE` after `OBJSENSE`, a lone `MINCOL`), and the mutant is killed.
- **Weak test (P3-M4).** Once its filter was corrected, P3-M4 (`highsDoubleToString` with at most 14 digits) survived as well, because random values rarely hit the 15-digit case. The generator now also draws full-precision mantissas at every decade near each tolerance, and the mutant is killed.

| Mutant | Result |
|---|---|
| P3-M1 callback message not truncated to `kIoBufferSize`−1 | killed |
| P3-M2 warning/error tag padded to 10 | killed |
| P3-M3 detailed dev log at dev level 2 | killed |
| P3-M4 `highsDoubleToString` caps at 14 digits | killed (after the test fix) |
| P3-M5 int option check accepts lower bound − 1 | killed |
| P3-M6 `ensureColwise` keeps the matrix name | killed |
| P3-M7 `createRowwise` marks the result partitioned | killed |
| P4-M1 fixed-format detection threshold 8 instead of 9 | killed |
| P4-M2 ignored-item reports at powers of three | killed |
| P4-M3 `MAX`/`MIN` keyword prefix of four letters | killed (after the test fix) |
| P4-M4 range on an L row keeps its sign | killed |
| P4-M5 empty-column starts: one too many | killed |
| P4-M6 objective constant not negated | killed |
| P4-M7 exponent letter `d` not accepted | killed |
| P4-M8 integer-bound check by `trunc`, not the x86 conversion | killed |
| P4-M9 objective-name pass counter starts at 1 | killed |
| P4-M10 duplicate row index off by one | killed |
| P4-M11 binary columns not set to [0, 1] at the end | killed |
| E4 `getline` also strips a trailing CR (the line is trimmed afterwards anyway) | equivalent (survives) |
| E5 warning/error tag padded to 8 (both tags are already 9 characters) | equivalent (survives) |
| P3-M8 transpose clears the old starts before resizing (callers pass `[0]`) | equivalent (survives) |
| G1 `HighsLp::clear` keeps the matrix name | survives: **coverage gap**. No Phase 3–4 path calls `clear()` on an LP that has a named matrix. It will be covered in Phase 5, where `Highs` clears models. |

## Phase 4, continued (second session, 09:46 onwards)

Dietmar asked to continue as recommended: the fixed-format reader, gated on a defined domain, then the MPS writer.

| Upstream | Rust module | Status |
|---|---|---|
| `io/HMPSIO.cpp`: `readMps`, `load_mpsLine`, `failureInSection` (fixed-format reader) | `io/hmpsio.rs` | ported, gated on its domain (H21) |
| `io/HMPSIO.cpp`: `writeModelAsMps`, `writeMps` | `io/hmpsio.rs` | ported, gated |
| `io/FilereaderMps.cpp`: the fixed-format branch | `io/filereader_mps.rs` | ported, gated; the "not yet ported" panic is gone |
| `HighsModelUtils`: `hasNamesWithSpaces`, `maxNameLength`; `HighsLp::okNames`; `highs_isInfinity` | `lp_data/highs_model_utils.rs`, `lp_data/highs_lp.rs`, `util/highs_utils.rs` | ported, gated through the reader and writer |

### How the fixed-format reader is ported

- **Stream semantics.** The reader fills a 128-byte buffer with `std::istream::get(line, 128)` and swallows the newline with `getline(c, 1)`. `CStream` reproduces libstdc++'s rules for these two calls, including the state bits and the clearing. As a result, lines longer than 127 bytes are cut into pieces exactly as in the original. A fuzz mutation now produces such lines.
- **Names as doubles.** Names are the 8-byte patterns of doubles, kept in `std::map<double, int>` (`BTreeMap` with `<` on doubles). Lookups with `operator[]` insert zeros, as in the original.
- **The buffer persists** across lines, as the original's local array does.

### The domain, made precise (hazard H21)

The original reads bytes outside the current line in two cases: a data line of padded length 40–48 (the second name/value pair), and a `'MARKER` line whose scan, starting at the *character value* found at column 22, finds no closing quote. Those bytes are left over from earlier lines or are uninitialised stack memory. NUL bytes can also make the original loop forever.

`fixed_in_domain` in `tests/phase4.rs` accepts a file only when none of this can happen:

- no NUL, DEL or non-ASCII byte;
- every data line (after trimming and padding, split as `get` splits it) is at most 39 or at least 49 characters long;
- every `'MARKER` line has its closing quote inside the line.

76 of the 93 instances are in the domain.

### Gate

| Test | What is compared |
|---|---|
| `mps_fixed_instances_identical` | the 76 in-domain instances with `mps_parser_type_free = false`, each `keep_n_rows` (−1, 0, 1), both log levels: 456 reads |
| `mps_fixed_fuzzed_identical` | 1,500 files per scale unit from the in-domain instances. Mutations keep the column layout: bound and row type codes, numbers in fields 4 and 6, section headers, OBJSENSE lines, both `MARKER` layouts, swapped names, truncated, extended and over-long lines, plus the free-format mutations. Each file is read with a fixed-format mode and with the free-format reader. About 5% of the files fall outside the domain and are skipped. |
| `mps_instances_identical`, `mps_fuzzed_identical` | now also compare the free-to-fixed hand-over and one fixed-format mode for every in-domain file |
| `mps_writer_identical` | every instance read and then written by both implementations to the same path, in free and in fixed format (184 writes); 1,000 fuzzed models per scale unit; and an unwritable path. Compared: status, the file byte for byte, and the log. |

### Findings

1. **The reference crashes on some fixed-format files (hazard H23).** Four messages in `readMps` ("COLUMNS/RHS/RANGES/BOUNDS section contains row … not in … section, line: %s") pass the `std::array` line buffer itself through `...` instead of `line.data()`. `%s` therefore reads whatever pointer is in the next argument register. gdb shows the reference segfaulting in `strlen` inside `highsLogUser`, called from `readMps`. The RHS variant goes through `highsLogUser` at Info level, so a fixed-format file whose RHS section names an unknown row can crash HiGHS with default options. When it does not crash, it prints garbage (`""` or `"(null)"` in our runs). The port prints the line, which is evidently the intent. The gate reads such files with output off on both sides: return code and model are still compared, the log is not. In the 1,500-file fixed fuzz, about 560 reads were done this way. **This is worth reporting upstream.**
2. **Quirks of the fixed-format reader**, all reproduced:
   - Bound types are recognised by their second letter, so `LI`, `UI` and `SI` all act as `MI` (lower bound −∞), and `BV` and `SC` are ignored.
   - `OBJSENSE` expects `MAX`/`MIN` in columns 2–4, as the writer writes it (`  MAX`); `    MAX` is a parse error.
   - Whatever section follows COLUMNS is read as RHS. A file without an RHS section therefore loses its BOUNDS: they are read as right-hand sides of unknown rows.
   - A zero coefficient in COLUMNS is reported as "COLUMNS section line contains no row name" and fails the read.
3. **The writer reads one past the end of the Hessian values (hazard H24)** when a QP has a trailing column with zero cost, no matrix entries and no Hessian entries (`q_value[q_start[c]]` in `noCostZeroColumn`). The port reads 0 there, and the gate skips such models.
4. **The free-format reader's Hessian is square; the writer expects a triangular one.** The writer's `assert` is compiled out, so it writes every stored entry, the lower triangle included, under `QUADOBJ`. Reading that file again mirrors each entry, so off-diagonal terms are duplicated. Inside HiGHS this does not arise, because `Highs` stores the Hessian in triangular form. For LP-IP-craft it is a rule (PLAN.md §10): convert a QP to triangular form before writing it with the port's writer.
5. **The writer's `assert(ok_names)` is input-reachable** (a model whose duplicate names the reader dropped). Following R10, the port keeps only the `kError` return that the reference executes.

### Mutation check

All Phase 4 mutants were re-run after the fixed-format reader and writer were added, because those changed what `compare_file` reads.

- **Two more weak tests.** P4-M4 (a range on an L row keeps its sign) and P4-M8 (integer bounds checked with `trunc` instead of the x86 conversion) were killed in the first session but survived the re-run. Their kills had come from particular fuzz files, which no longer occur since the token lists grew and the random sequence changed. The cases they need are rare: a negative range on an L row, an `LI` bound of `1e30`. Both now have a deterministic test, `mps_edge_cases_identical`. It builds an edge file from each of 64 small instances, with ranges of both signs, zero and infinity, and integer bounds such as `1e30`, `4294967296.5` and `-2147483648.5`. Both mutants are killed again.

| Mutant | Result |
|---|---|
| P4-M1 … P4-M11 (free-format reader, re-run) | all killed (P4-M4 and P4-M8 after the edge-case test) |
| P4-M12 short fixed-format line padded with `1`, not `0` | killed |
| P4-M13 `MARKER` scan starts at column 22, not at its character value | killed |
| P4-M14 fixed `UP` bound with a negative value keeps lower bound 0 | killed |
| P4-M15 fixed RANGES treats G rows as L rows | killed |
| P4-M16 long lines split into 126-byte pieces | killed |
| P4-M17 writer prints 16 significant digits | killed |
| P4-M18 writer omits an empty RHS section | killed |
| P4-M19 writer skips `LI 0` for unbounded integers | killed |
| P4-M20 writer's objective offset not negated | killed |
| E6 second pair from padded length 41 (length 40 is outside the domain) | equivalent (survives) |
| E4 `getline` also strips a trailing CR | equivalent (survives) |

## Phase 4, finished (third session, 10:33 onwards)

Dietmar asked to finish Phase 4 as proposed. Result: **Phase 4 gate passed** for all four reference variants (int32, int64, and both with `ZLIB=ON`). The upstream report for H23 is drafted.

| Upstream | Rust module | Status |
|---|---|---|
| `io/LpReader.{h,cpp}` (recursive-descent LP reader, 1,329 lines) | `io/lp_reader.rs` | ported, gated |
| `io/FilereaderLp.{h,cpp}` (reading entry, LP writer) | `io/filereader_lp.rs` | ported, gated |
| `io/Filereader.{h,cpp}` (`getFilereader`, `interpretFilereaderRetcode`, `extractModelName`) | `io/filereader.rs` | ported, gated |
| `util/HighsMatrixPic.{h,cpp}` | `util/highs_matrix_pic.rs` | ported, gated |
| `extern/zstr` (MIT, Matei David): `istreambuf` delivery, format detection, `strict_fstream` open checks | `io/zstr.rs` (cargo feature `zlib`; inflation through the system zlib by FFI, rule R5) | ported, gated against the `ZLIB=ON` references |
| libstdc++ `std::sort` (clean room, rule R6) | `cxx::algo::std_sort` | written, gated (permutations of tied keys, including heap-sort fallback inputs) |

### Second reference build

`tools/build_reference.sh` now also builds `int32-zlib` and `int64-zlib` (`ZLIB=ON`, the upstream default). The oracle picks them with `--features zlib`. The whole Phase 4 gate runs against all four variants.

### How the new layers are ported

- **LP reader.** The original lexes lazily with eight tokens of lookahead. Its lexer can throw (an unexpected control character) at any `peek`. The port makes exactly the same `peek` calls in the same order, so a lexer error is raised at the same moment, before or after the same parser error. C++ exceptions become `Err`. Diagnostics are rendered byte for byte, including the UTF-8-aware caret and the 40-character context.
- **Hessian summation.** The LP reader sorts quadratic entries with `std::sort` and sums the entries with equal keys in that order, so the unstable order changes the sums (hazard H3). `cxx::algo::std_sort` reproduces libstdc++'s introsort. `std_sort_matches_libstdcxx` compares permutations of tied keys, including inputs built with McIlroy's anti-quicksort adversary, which drive the sort into its heap-sort fallback. `lp_hessian_summation_order_identical` checks the effect end to end with terms that cancel catastrophically.
- **zstr.** The port simulates `istreambuf::underflow` batch by batch, with the same buffer sizes (1 MiB for the MPS readers, 64 KiB for the LP reader) and the real zlib. Batch boundaries and error points are therefore those of the original. What happens at an error depends on how the reader opened its stream:
  - The MPS readers use `zstr::ifstream::open`, which leaves the stream without exceptions. `getline` just fails, and the free-format reader stops with a parser error.
  - The LP reader constructs the stream with exceptions on. Its lexer emulates the original's chunked reads (16 KiB doubling to 1 MiB), so the same read throws, and the reader reports "Error reading …".

### Gate

| Test | What is compared |
|---|---|
| `lp_instances_identical` | the 16 LP instances, read directly and through the dispatch, 2 log levels; 8 special paths (missing files, unknown and upper-case extensions, `.gz` without zlib) |
| `lp_fuzzed_identical` | 1,500 fuzzed LP files per scale unit (token, line and case mutations; keywords, operators, control characters, quadratic brackets). About three quarters are parse errors, so the rendered diagnostics are compared extensively. |
| `lp_writer_and_round_trip_identical` | every MPS and LP instance written through the dispatch as LP and as MPS (214 writes, byte for byte, with logs); each written LP file read back by both |
| `lp_hessian_summation_order_identical` | QPs with up to 60 cancelling quadratic terms |
| `std_sort_matches_libstdcxx` | 4,000 inputs per scale unit with many ties, plus 4 adversarial inputs |
| `matrix_pic_identical` | constraint-matrix and Hessian pictures of 109 models (428 PBM files, byte for byte) |
| `extract_model_name_identical` | 20,000 generated paths per scale unit |
| `compressed_inputs_identical` (zlib only) | gzip and zlib streams of all 109 instances (read by every reader and through the dispatch by their `.gz` names); two-member gzip files, truncated and corrupted streams, raw deflate (read as text), files with only magic bytes, a directory, a missing file |

Every earlier Phase 4 test also runs against the `ZLIB=ON` references, which differ for instance in how a missing file or a directory is reported.

### Findings

1. **H23 crashes the official `highs` binary.** A five-line fixed-format file makes `highs --options_file …` (`mps_parser_type_free = false`) segfault: exit 139, backtrace `strlen` ← `highsLogUser` ← `readMps` ← `Highs::readModel`. With default options, a file whose names contain spaces reaches the same code and prints garbage. The draft issue, with both reproducers and the one-word fix (`line.data()`), is in `docs/upstream/`.
2. **H26: with zlib, the fixed-format reader hangs on corrupt compressed input** (confirmed with the `ZLIB=ON` reference: still running after 15 s). `zstr::ifstream::open` move-assigns a fresh `std::istream`, which drops the exception mask. A failed read leaves the stream bad, `load_mpsLine` clears it, and the next read fails again. The port panics there with a message instead of looping. The gate keeps corrupt compressed input away from the fixed-format reader and compares the free-format reader on it, where the behaviour is defined.
3. **H25: `FilereaderLp::linelength` has no initialiser.** HiGHS value-initialises its writers (`new FilereaderLp()`), so it starts at 0. A writer created on the stack would start from an indeterminate value. The port starts from 0.
4. **The LP writer needs the matrix dimensions.** It transposes the matrix by `a_matrix_.num_col_/num_row_`, which the MPS readers leave at 0. On a model straight from an MPS reader, the original reads past the end of `start_` and segfaults; HiGHS itself always sets the dimensions first (`Highs::passModel`). The gate does the same. This extends LP-IP-craft rule 4 in PLAN.md §10.
5. **zstr's pointer values reach the LP reader's error message.** The "Error reading" text for a corrupt compressed LP file includes `next_in`/`next_out` addresses, which differ between runs. The gate masks exactly that parenthesis.
6. **With zlib, opening a directory fails.** `strict_fstream` peeks after opening and reports "peek failed: Is a directory". Without zlib, a directory reads as an empty file. Both behaviours are reproduced.

### Mutation check

Sixteen mutants on the new code; the four zstr mutants are built with `--features zlib` (`tools/mutants.py` now takes features per mutant).

- **The fuzzers missed five mutants, as before for rare cases.** Three LP mutants survived: `=<` read as `=`, nine warnings kept instead of ten, and 31 quoted characters instead of 30. The fuzzer seldom builds a valid constraint around `=<`, a file with more than ten warnings, or a quoted name over 30 bytes. Two more survived for exact boundary sizes. The picture width (P4-M30) matters only at 1,598 columns or 898 rows. The lexer's first read size (P4-M35) matters only when a corrupt compressed LP file has a syntax error between the two read boundaries: the original's reads throw at 112 KiB and the mutant's at 120 KiB, given 64 KiB zstr batches. Deterministic tests now build each case: `lp_edge_cases_identical`, `matrix_pic_boundaries_identical` and `compressed_lp_read_boundaries_identical`. All five are killed. The general lesson, now three times over: rare cases need constructed inputs, not more random ones.

| Mutant | Result |
|---|---|
| P4-M21 LP lexer reads `=<` as `=` | killed (after the edge test) |
| P4-M22 LP reader keeps 9 warnings | killed (after the edge test) |
| P4-M23 LP diagnostics quote 31 characters | killed (after the edge test) |
| P4-M24 LP diagnostics show 41 characters of context | killed |
| P4-M25 Hessian entries in stable order instead of `std::sort` | killed |
| P4-M26 LP writer breaks lines at 559 | killed |
| P4-M27 LP writer forces a plus sign on fixed bounds | killed |
| P4-M28 dispatch ignores the case of extensions | killed |
| P4-M29 `extractModelName` keeps `.gz` | killed |
| P4-M30 matrix picture 1,601 pixels wide | killed (after the boundary test) |
| P4-M31 `std::sort` insertion threshold 15 | killed |
| P4-M32 `std::sort` pivot from the first element | killed |
| P4-M33 zstr does not detect zlib level-9 streams (zlib) | killed |
| P4-M34 zstr stops after the first gzip member (zlib) | killed |
| P4-M35 LP lexer's first read is 8 KiB (zlib) | killed (after the boundary test) |
| P4-M36 MPS readers' zstr buffer 64 KiB (zlib) | killed |

## Sign-off at 10× scale

Command: `HIGHS_ORACLE_SCALE=10 cargo test -p highs-oracle [--features highsint64]`. Every row was identical in **both** `HighsInt` widths (int32 and int64), with no NaN payload differences.

| Phase | Test | Cases per width |
|---|---|---:|
| 2 | `HighsHashTable` operations (state after each) | 969,075 |
| 2 | `HighsDisjointSets` | 1,812,570 |
| 2 | `RbTree` / `CacheMinRbTree` | 1,494,508 |
| 2 | `highs_splay` / link / unlink | 1,342,558 |
| 2 | `HSet` | 1,198,863 |
| 2 | `stringutil` | 975,846 |
| 2 | `HighsSparseVectorSum` | 872,706 |
| 2 | `HighsLinearSumBounds` | 514,095 |
| 2 | `HighsSort` (4 entry points) | 450,000 |
| 2 | `HighsDataStack` | 295,426 |
| 2 | pdqsort, heap algorithms, `std::partition` | 270,000 |
| 2 | matrix slices (6 storage formats) | 120,000 |
| 2 | `HighsTimer` bookkeeping and report text | 73,715 |
| 2 | `log`/`log2`/`log10`/`exp`/`pow` | 15,000,000 |
| 3 | `highsDoubleToString`, `highsGapToString`, string helpers, status | 6,000,000 |
| 3 | `highsLogUser` / `highsLogDev` | 200,000 |
| 3 | option programs (set/get/check/pass/reset/report) | 41,400 |
| 3 | option table records | 167 |
| 3 | `HighsSparseMatrix` format layer | 200,000 |
| 4 | `check/instances` MPS reads: free format, hand-over, one fixed-format mode per in-domain file, 2 log levels, plus a missing file | 527 |
| 4 | fixed-format reader on the 76 in-domain instances × 3 `keep_n_rows` × 2 log levels | 456 |
| 4 | edge files (64): ranges of both signs, out-of-range and fractional integer bounds | 356 |
| 4 | fuzzed free-format files (15,000) | 41,236 |
| 4 | fuzzed fixed-format files (15,000; 731 outside the domain; about 6,650 reads with output off because of H23) | 28,538 |
| 4 | MPS writes (184 instance writes in both formats, 4,645 writes of fuzzed models), byte for byte with logs | 4,829 |
| 4 (third session) | fuzzed LP files (15,000) | 30,000 |
| 4 | LP instances and dispatch paths; LP edge files | 72; 32 |
| 4 | LP and MPS writes through the dispatch, each written LP file read back | 214 + 214 |
| 4 | QPs with cancelling quadratic terms (Hessian summation order) | 500 |
| 4 | `std::sort` permutations (with heap-sort fallback inputs) | 40,004 |
| 4 | matrix pictures (instances; pixel-limit sizes) | 428; 10 |
| 4 | `extractModelName` paths | 200,000 |
| 4 (zlib variants only) | compressed inputs (gzip, zlib, two members, truncated, corrupted, raw deflate, magic bytes, directory, missing); corrupt LP files across read boundaries | 3,288; 14 |

Totals per width: about 24.6 million Phase 2 steps, 6.4 million Phase 3 cases, about 102,000 Phase 4 file reads (105,000 in the zlib variants), 5,043 file writes and 438 pictures, all identical. The final Phase 4 run covered all four reference variants (int32, int64, int32-zlib, int64-zlib). Every other phase was re-run at scale 1 in both widths after the third session, all passing.

Mutation check over Phases 2–4: 59 mutants killed (16 in Phase 2, 7 in Phase 3, 36 in Phase 4), 5 equivalent mutants survive (E3, E4, E5, E6, P3-M8), and 1 documented coverage gap survives (G1).

## Remaining from Phases 3 and 4

These items are planned but not yet ported. They are listed in the order I would take them next session.

**Phase 4.**

Nothing. Phase 4 is complete. The H23 issue draft is ready to file (`docs/upstream/`).

**Phase 3.**

- `HighsInfo`, `HighsRunData`, `HVector`/`HVectorBase`, `HighsMatrixUtils`, `HighsHessianUtils`, `HighsCallbackStruct`, `HighsAnalysis`.
- The rest of `HighsLp` (equality, scaling, names and the name hash, deletion, mods, assessment), the rest of `HighsSparseMatrix` (add and delete, products, pricing, scaling, partitioned format), the rest of `HighsHessian` (products, assessment, `toSquare`), the rest of `HStruct` (`HighsSolution`, `HighsBasis`, the profiling structs) and the rest of `HighsUtils` (index collections, value distributions).

Most of these are needed by Phase 5 (`HighsLpUtils`), so the plan is to port them at the start of Phase 5, each with its own gate.
