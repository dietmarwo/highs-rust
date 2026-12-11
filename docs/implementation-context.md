# highs-rust: implementation context and embedding guide

Version: 0.1.0 (11 December 2026)
Upstream: HiGHS v1.16.1, commit `ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da`
Consumer: [LP-IP-craft](https://github.com/dietmarwo/LP-IP-craft), through its crate `lp-ip-craft-highs`
Companions: [completion-plan.md](completion-plan.md) (what is left in the port), [lp-ip-craft-plan.md](lp-ip-craft-plan.md) (LP-IP-craft's plan for the port) and [README.md](README.md) (the documentation index)

This document is for a person or an agent who has to work in highs-rust or call it from another crate. It covers:

- what exists;
- how it is checked;
- what the public surface looks like;
- where the port stops, and how to call it safely.

## 1. What it is

- **An exact port.** Each layer does what the C++ does:
  - doubles bit for bit (NaN compared as a class);
  - logs and files byte for byte;
  - in both `HighsInt` widths.

  It is a translation, not a redesign: file for file, function for function, in the same arithmetic order.
- **Done: Phases 1 to 8 of 15**, everything up to the LP driver. That is enough to solve an LP with the simplex solver, through the `Highs` class or the `highs` program, and to change the model and re-solve from the modified basis.
- **In progress: Phases 9 to 11.**
  - LP presolve and postsolve (9a) are exact on the gated corpus, so LPs solve with the default presolve options.
  - MIP presolve (9b) runs most passes.
  - BasicLU (10a) is complete; IPX (10b) runs the analytic centre only.
  - The MIP data structures (11a) are partly ported.
  - A serial MIP backend (11b) exists behind an opt-in option (section 6).
- **Not ported:** crossover (10c), ICrash basis recovery (9c), QP (12), PDLP (13), HiPO (14), more than one thread, the C API and the full CLI11 command line (15). Each such call reports "not ported" (section 6).
- **Exactness is claimed on one platform:** x86-64 Linux with glibc, against the reference built with GCC in Release mode.

## 2. Repository layout

| Path | Content |
|---|---|
| `crates/highs-rust` | The library. No dependencies. 210 files, about 109,000 lines. Features: `highsint64` (`HighsInt = i64`), `zlib` (compressed input). MSRV 1.80, edition 2021. Example: `examples/solve_lp.rs`. |
| `crates/highs-cli` | The `highs` program (`app/RunHighs.cpp`) with a small parser in place of CLI11. About 1,000 lines. |
| `crates/highs-oracle` | The gate. 15 test binaries (`phase1` to `phase8`, `phase8_cli`, `phase9a`, `phase9b`, `phase10a`, `phase10b`, `phase11a`, `phase11b`), about 45,000 lines of tests and 14,600 lines of C++ shims that link the reference library. Not needed to use the library. |
| `tools/` | `build_reference.sh` (the C++ reference, per width), `gate.sh`, `mutants.py` (1,568 mutants), generators for the option tables and the solver-selection models, `include_graph.py`, `layers.py`, `phase_buckets.py`. |
| `docs/` | Plans, work logs, checkpoints, performance logs, upstream drafts and the inventory; see [README.md](README.md). |
| `upstream/`, `reference/` | Not in git: the HiGHS checkout and the built reference libraries. `crates/highs-oracle/build.rs` refuses any commit but the pin in `upstream.lock`. |

### Module map of the library

The tree mirrors upstream `highs/`. Each Rust file names the C++ file it ports.

| Module | Files / lines | Upstream content |
|---|---:|---|
| `cxx` | 10 / 1,500 | C and C++ runtime semantics the original relies on: `printf`, `strtod`, `istream`, glibc `frexp`/`ldexp`, casts, `std::min`; and `cxx::ub` (section 6). |
| `ext` | 2 / 600 | `pdqsort`. |
| `util` | 32 / 15,600 | `HFactor`, `HighsSparseMatrix`, `HVector`, hash tables and the hash tree, `HighsCDouble`, random, sort, timer, `HighsSolverSelect` with its fitted models. |
| `io` | 10 / 5,800 | Free and fixed MPS readers, the LP reader, writers, option files, `HighsIO` logging, `zstr`. |
| `model` | 4 / 1,500 | `HighsModel`, `HighsHessian`. |
| `lp_data` | 29 / 29,900 | `HighsLp` and its utilities, options, info, solution and basis files, ranging, `HighsSolve`, the `Highs` class (`highs.rs`, `highs_interface.rs`), IIS, callbacks. |
| `simplex` | 20 / 18,700 | `HEkk`, the dual simplex with SIP and PAMI, the primal simplex, `HSimplexNla`, analysis, `solveLpSimplex` (`happ.rs`). |
| `presolve` | 24 / 10,600 | LP presolve and postsolve (9a), and the MIP presolve passes (9b). |
| `ipm` | 36 / 8,000 | BasicLU and IPX's wrapper around it (10a), and IPX for the analytic centre (10b). |
| `mip` | 38 / 15,600 | The MIP data structures (11a), and the serial MIP backend (11b). |
| `parallel` | 1 / 400 | `highs::parallel` with serial semantics (one thread). |
| `embed` | 1 / 100 | `guarded` and `Outside` (section 6). |
| `highs.rs` (top) | 680 | The `Highs` struct and its getters. |

## 3. How it is verified

- **Differential gate.** For each layer, generated "programs" run on the C++ reference through a shim and on the port, and every output is compared. A program is a sequence of operations with arguments, many of them wrong on purpose.
  - From Phase 7 on, every simplex iteration is compared.
  - From Phase 8 on, the operations are the public methods of a real `Highs` object, and the CLI is compared as a process: exit code, stdout, stderr and every file.
  - Presolve (9a) compares the ordered reductions, the reduced LP, and the postsolved solution and basis. MIP presolve (9b) compares the written presolved model.
- **Scale.** `HIGHS_ORACLE_SCALE` multiplies the number of programs. Sign-off is at 1× for everything, 10× for the phase, and 50× for the program gates. At 1× the gate has 242 tests per width.
- **Mutation check.** `tools/mutants.py` applies one small change to the port at a time and runs the tests that should notice. 1,485 of its 1,568 mutants must be killed. The other 83 are equivalent, each with its argument.
- **The gate's domain.** A comparison is only possible where the original is defined and deterministic. The gate therefore runs with:
  - `threads = 1`;
  - `timeless_log = on`;
  - time limits of infinity, 0 or 1e-300;
  - `highs_analysis_level` 0 or 1.

  Wall-clock fields are masked. Where the original has undefined behaviour, the port notes it and the gate rejects that operation (section 6).
- **CI** builds the library, the CLI and the docs on every push, and runs the gate at 1× in both widths against a reference built from the pin. The nightly run is at 10×.

**To run the gate** (x86-64 Linux, GCC, CMake, Rust 1.80 or later):

```sh
git clone https://github.com/ERGO-Code/HiGHS upstream/HiGHS
git -C upstream/HiGHS checkout v1.16.1
tools/build_reference.sh int32 && tools/build_reference.sh int64
cargo test -p highs-oracle                          # int32
cargo test -p highs-oracle --features highsint64    # the same in int64
HIGHS_ORACLE_SCALE=10 cargo test -p highs-oracle --test phase8
```

Debugging aids of the program harness:

- `HIGHS_ORACLE_LAST_PROG=<file>` saves the program about to run.
- `HIGHS_ORACLE_REPLAY=<file>` with the test `highs_object_replay` runs that program alone.
- `HIGHS_ORACLE_SHOW_OP=1` lists the operations.
- `HIGHS_ORACLE_LOG_TO=<file>` writes the reference's output to `<file>` and the port's to `<file>.rust`.

## 4. The public surface

The API rules were fixed on 7 December ([PLAN.md](../PLAN.md) §10):

- the port's own types cross into a consumer, with public fields named as in C++;
- names are bytes;
- original quirks stay visible;
- no panics on input.

### Conventions

- **Names.** C++ `camelCase` methods are `snake_case`. Member fields keep their trailing underscore (`num_col_`, `a_matrix_`, `col_cost_`). Enum values drop the `k` (`HighsStatus::Ok`, `HighsModelStatus::Optimal`, `ObjSense::Minimize`, `MatrixFormat::Colwise`).
- **Overloads** get a suffix:
  - `set_option_value_bool` / `_int` / `_double` / `_string`;
  - `pass_model`, `pass_model_lp`, `pass_model_raw`;
  - `change_cols_bounds_by_range` / `_by_set` / `_by_mask`.
- **Nullable pointers** are `Option<&[T]>` or `Option<&mut [T]>`. The six output pointers of `getCols`/`getRows` are one `GetOut` struct of optional slices.
- **Output parameters** stay output parameters, because the status code is part of what is compared. For example, `get_info_value_double(&self, name, &mut f64) -> HighsStatus`.
- **Strings** that are model names are `Vec<u8>` or `&[u8]`; option names and file names are `&str`.
- **`HighsInt`** is `i32`, or `i64` with the feature `highsint64`. Infinity is `f64::INFINITY` (`K_HIGHS_INF`).

### The main types

| Type | Path | Notes |
|---|---|---|
| `Highs` | `highs_rust::highs::Highs` | `Highs::new()`. Not `Send`: it holds `Rc<RefCell<HighsOptions>>` and `Rc` callbacks. |
| `HighsLp` | `lp_data::highs_lp` | `num_col_`, `num_row_`, `col_cost_`, `col_lower_`, `col_upper_`, `row_lower_`, `row_upper_`, `a_matrix_`, `sense_`, `offset_`, `integrality_`, names. |
| `HighsSparseMatrix` | `util::highs_sparse_matrix` | `format_` (`Colwise` or `Rowwise`), `num_col_`, `num_row_`, `start_`, `index_`, `value_`. |
| `HighsModel` | `model::highs_model` | `lp_` and `hessian_`. |
| `HighsSolution` | `lp_data::hstruct` | `value_valid`, `dual_valid`, `col_value`, `col_dual`, `row_value`, `row_dual`. |
| `HighsBasis` | `lp_data::hstruct` | `valid`, `alien`, `col_status`, `row_status` (`HighsBasisStatus`). |
| `HighsInfo` | `lp_data::highs_info` | `simplex_iteration_count`, objective values, infeasibility counts and sums. |
| `HighsStatus`, `HighsModelStatus` | `lp_data::highs_status`, `lp_data::hconst` | As upstream. |
| `Outside` | `embed` | How a call left the ported domain (section 6). |

### What `Highs` offers (about 250 public methods)

- **Options, info, run data:** set, get, read and write; `pass_options`, `reset_options`.
- **Models:** `pass_model*`, `pass_hessian*`, names, `read_model` (MPS free and fixed, LP), `write_model`, linear objectives.
- **Solving:**
  - `run` for an LP, and for a MIP within the limits of section 6;
  - `presolve`, `postsolve`, `get_presolved_lp`, `write_presolved_model`;
  - `set_basis`, `set_solution`, `read_basis`, `read_solution`, `write_basis`, `write_solution`;
  - callbacks: `set_callback`, `start_callback` and `stop_callback`; logging and the simplex interrupt are live.
- **Changes:**
  - `add_col(s)`, `add_var(s)`, `add_row(s)`;
  - `change_col_cost`, `change_col_bounds`, `change_row_bounds` and `change_coeff`, plus integrality, sense and offset, each also by range, set and mask;
  - `delete_cols_*`, `delete_rows_*`; `scale_col`, `scale_row`;
  - `get_cols_*`, `get_rows_*`, `get_coeff`.
- **Basis and analysis:**
  - `get_basic_variables`, `get_basis_inverse_row` / `_col`, `get_basis_solve`, `get_basis_transpose_solve`, `get_reduced_row` / `_column`, `get_kappa`;
  - `get_dual_ray`, `get_primal_ray`, `get_dual_unboundedness_direction`, `get_ranging`;
  - `get_standard_form_lp`, `get_fixed_lp`, `get_iis`, `write_iis_model`, `feasibility_relaxation`, `get_objective_bound_scaling`, `put_iterate` / `get_iterate`.
- **Below the class**, the layers are public too:
  - `simplex::hekk::HEkk`;
  - `simplex::happ::solve_lp_simplex` on a `HighsLpSolverObject`;
  - `util::hfactor::HFactor`, `simplex::hsimplex_nla`;
  - the readers and writers in `io`;
  - the LP utilities in `lp_data::highs_lp_utils`.

## 5. A complete, checked example

[`crates/highs-rust/examples/solve_lp.rs`](../crates/highs-rust/examples/solve_lp.rs) builds a two-variable LP, solves it, changes a bound and re-solves from the basis, all inside `embed::guarded`. CI compiles it with the library's tests.

```sh
cargo run --release -p highs-rust --example solve_lp
```

```
x = [3.0, 0.0], objective -3
objective -2.5 after the bound change; simplex iterations: 1
```

Depend on a release tag or a revision, so that a later phase cannot change behaviour under a consumer:

```toml
highs-rust = { git = "https://github.com/dietmarwo/highs-rust", tag = "v0.1.0" }
```

## 6. Where the port stops, and what a caller must do about it

There are three ways a call leaves the ported domain. A caller that embeds the library has to handle all three.

| Case | What the port does | `embed::Outside` |
|---|---|---|
| **Code of a later phase** (IPX for an LP, crossover, QP, PDLP, HiPO, more than one thread, a MIP that needs the search) | `cxx::ub::not_ported(what)` panics with `not yet ported: <what>` | `NotPorted(what)` |
| **Undefined behaviour in the original** (an uninitialised read or an index out of range: the H numbers in PLAN.md §8) | `cxx::ub::note(what)`, then a defined course (zero, or the access is skipped) | `Undefined(notes)`. The result is not comparable with the original and may be wrong; a panic can follow. |
| **The original does not end** (H48: a NaN cost in the dual simplex) | `cxx::ub::endless(what)` panics | `Endless(what)` |

Any other panic is a bug in the port and comes back as `Outside::Panic`.

**The rule for an embedding caller:** run every call that can solve inside `embed::guarded`, and do not use the result of a call that returns `Err`. After an error, discard the `Highs` object. With `AssertUnwindSafe` around a `&mut Highs`, its state is no longer meaningful.

The `highs` program does exactly this. It exits with:

- 2: a command line that `cli11` does not port;
- 3: a later phase;
- 4: undefined in the original, or does not end;
- 101: a bug.

Otherwise, as HiGHS: 0, 1 for a warning, 255 for an error.

**Options a caller must set:**

| Option | Value | Why |
|---|---|---|
| `threads` | `1` | The default 0 means one worker per core; more than one is Phase 15. |
| `solver` | `"simplex"` | Keeps the solver selection from choosing IPX for an LP. |
| `output_flag` | `false`, or a log callback | Logging otherwise goes to standard output. |

Presolve can stay at its default for LPs.

**MIPs.** With the default options, a MIP is solved only when presolve reduces it to empty and output is off. Otherwise it reports `NotPorted("HighsMipSolver (Phase 11)")`.

**Port-only options.** These are not HiGHS options. All are off by default. `reset_options` turns the first two off, and `get_bool_option_values` reports them.

| Option | Effect |
|---|---|
| `rust_serial_mip` | Runs the serial MIP backend: root LP, separation, heuristics and tree search, plus the root and tree closures. It does **not** replay HiGHS's search yet, so its answers can differ from HiGHS. Nested sub-MIPs set it themselves. LP-IP-craft's `HighsRustSerialMipSolver` sets it. With it, developer logging of MIP presolve is also admitted. |
| `rust_node_reoptimization` | An embedding extension for node LPs: it keeps factorizations, edge weights and bases between successive LP re-solves. It applies only to quiet, serial dual-simplex LP re-solves without presolve; these re-solves are not compared with HiGHS. Counters are read with `get_info_value_int("rust_node_…")`. |
| `rust_node_keep_parent_basis` | With `rust_node_reoptimization`: a one-shot hint that the next child shares the current basis with a queued sibling. |

**Outside the exactness claim, but working:**

- real time limits (the clock decides);
- `highs_analysis_level` above 1 (timer reports);
- `timeless_log = off`.

**Input a caller must not pass:** NaN in costs or matrix values. With H48, the dual simplex does not end, in the original too. The port stops with `Endless`.

**Hazards an integrator can meet.** All are upstream behaviour that the port reproduces or notes:

- **H52:** `simplex_dualize_strategy = 1` together with `simplex_unscaled_solution_strategy = 2` replaces the user's LP by its dual. Do not set both.
- **H53:** `get_basic_variables` followed by `run` at `highs_debug_level >= 2` crashes the original. Keep the debug level at 0 or 1.
- **H57:** a MIP run sets `objective_bound` to infinity and does not restore it.
- **H67:** with `write_model_file` set, `run` can return a warning without solving.
- **H70, H71:** two calls read stale data in the original, and the port notes both:
  - `get_basic_variables` after a change that makes the basis alien;
  - `get_iterate` after the dimensions changed.
- **H34:** names can go stale after deletions; messages that print a name may be rejected.

## 7. Speed

All numbers below come from one machine with two shared cores, not pinned. In every row the pivots and objectives are identical to C++, as the gate promises.

**After the first kernel campaign (9 December).** Sixty trials kept two changes; see [performance/kernel-campaign-60-log.md](performance/kernel-campaign-60-log.md). On its three-way panel, the port runs at a median of **1.034×** C++ for the dual simplex and **1.083×** for the primal. Upper FTRAN is the largest remaining cost.

**First measurement (9 December, before any optimisation).** The same program in C++ against the reference library (GCC `-O3`) and in Rust against the port (`cargo build --release`). Settings: `presolve = off`, `solver = simplex`, one thread. The model is read once per repetition; the table shows **solve time only, best of 7**.

| Model | Dual simplex: C++ s | Rust s | Ratio | Primal simplex: C++ s | Rust s | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 80bau3b | 0.1138 | 0.1257 | 1.10 | 0.5865 | 0.6167 | 1.05 |
| greenbea | 0.6649 | 0.7146 | 1.07 | 2.4910 | 3.0271 | 1.22 |
| 25fv47 | 0.1840 | 0.1937 | 1.05 | 0.2674 | 0.3292 | 1.23 |
| perold | 0.0657 | 0.0699 | 1.07 | 0.1180 | 0.1261 | 1.07 |
| shell | 0.0050 | 0.0054 | 1.09 | 0.0072 | 0.0079 | 1.09 |
| scrs8 | 0.0090 | 0.0101 | 1.12 | 0.0134 | 0.0151 | 1.13 |
| stair | 0.0167 | 0.0194 | 1.16 | 0.0189 | 0.0234 | 1.24 |
| standata | 0.0008 | 0.0010 | 1.16 | 0.0030 | 0.0034 | 1.13 |
| etamacro | 0.0073 | 0.0081 | 1.11 | 0.0111 | 0.0121 | 1.09 |
| e226 | 0.0054 | 0.0061 | 1.12 | 0.0073 | 0.0083 | 1.13 |
| bandm | 0.0116 | 0.0122 | 1.05 | 0.0215 | 0.0177 | 0.82 |
| israel | 0.0022 | 0.0024 | 1.10 | 0.0028 | 0.0022 | 0.80 |
| **Median ratio** | | | **1.10** | | | **1.11** |
| **Sum of times** | 1.086 | 1.169 | **1.08** | 3.548 | 4.189 | **1.18** |

These numbers are indicative: twelve small Netlib models on a shared machine. They are not a protocol measurement.

## 8. Using it from LP-IP-craft

LP-IP-craft depends on the port through the optional crate `lp-ip-craft-highs` (`crates/highs`), pinned to a highs-rust revision. Its `VERSION` constant says which. The crate is not a dependency of `lp-ip-craft-native`; that crate's dependency audit forbids it.

| Adapter type | Port route |
|---|---|
| `HighsRustSolver` | LP, presolve off, serial dual simplex. Points and LP optimality are checked in original model units, and a conservative bound comes from the row duals. |
| `HighsRustPresolvingSolver` | LP with the port's presolve for cold solves; a submitted warm start is kept. |
| `HighsRustMipSolver` | MIP without `rust_serial_mip`: only the MIPs the port completes exactly, otherwise `Error::Unsupported`. |
| `HighsRustSerialMipSolver` | MIP with `rust_serial_mip`: the serial backend, with checked starts and incumbents. |
| `simplex_ab::factory` (feature `simplex-ab`) | The node-LP engine for the native comparison harness, with `rust_node_reoptimization`. |

Points that held up in the adapter:

- **`Highs` is not `Send`.** The adapter creates its `Highs` on the thread that uses it.
- **`pass_model` takes row-wise matrices** and makes them column-wise itself, so a CSR model goes in without transposition.
- **Duals.** The adapter's tests compare duals and bounds in the original sense with LP-IP-craft's native solver, instead of assuming a sign convention.
- **Index width.** `usize` to `HighsInt` is a checked conversion. An index that does not fit is rejected as invalid input.
- **A matrix read from an MPS file** has `a_matrix_.num_col_ == num_row_ == 0` until `pass_model` sets them (PLAN.md §10, rule 4).
- **Platforms.** The port links C library functions by name: `snprintf`, `strtod`, six `libm` functions and `clock_gettime`. Linux works. macOS is untested. Windows does not link. So the adapter is built and tested on Linux only, and stays out of LP-IP-craft's Python wheel.

## 9. Working in the port: rules that held up

- **Translate, do not improve.** Keep the arithmetic order, the loop order and the container growth. A "moved" object must really be moved: a clone lost a vector's capacity and showed up as a stale name two stages later.
- **Write the gate with the port**, and make arguments wrong on purpose.
- **Classify every panic.** A panic is a port bug, a later phase, or undefined behaviour in the original; it is never left unexplained.
- **Verify every upstream finding against the unmodified reference** through its public interface before writing it down. Drafts go to `docs/upstream/`; filing is Dietmar's decision.
- **Run 50×** before closing a stage.
- **Run mutation checks in a copy of the tree.** After each stage, check that every mutant pattern still applies exactly once; patterns go stale as the code moves.
- **Keep port-only behaviour behind port-only options.** A result that does not replay the reference must not appear under HiGHS's own options. The serial MIP backend was moved behind `rust_serial_mip` for this reason.
- **Division of work that worked.** Agents port and write gate code from a written brief. The main session plans, reviews, reruns the gates, classifies, verifies and logs. Long runs are restartable scripts, and the verified state is pushed after each stage.
