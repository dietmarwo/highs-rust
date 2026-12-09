# highs-rust: implementation context, and how to use it from LP-IP-craft

Date: 9 December 2026
Repository: https://github.com/dietmarwo/highs-rust, `main` at `83caba0` (pull request #1)
Upstream: HiGHS v1.16.1, commit `ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da`
Consumer: https://github.com/dietmarwo/LP-IP-craft, `main` at `70f22c9` (0.34.0 plus #76)
Companions: [docs/completion-plan.md](completion-plan.md) (what is left in the port) and [docs/lp-ip-craft-plan.md](lp-ip-craft-plan.md) (what LP-IP-craft does with it)

This document is for a person or an agent who has to work in `highs-rust` or call it from LP-IP-craft. It says what exists, how it is built and checked, what the public surface looks like, where the port stops, and how to call it safely. Every code path and number below was read or measured in the tree at `83caba0`.

## 1. What it is

- **An exact port.** Each layer does what the C++ does: doubles bit for bit (NaN compared as a class), logs and files byte for byte, in both `HighsInt` widths. It is a translation, not a redesign: file for file, function for function, same arithmetic order.
- **Done: Phases 1 to 8 of 15**, about 85,000 of 222,000 C++ lines. That is everything needed to **solve an LP with the simplex solver without presolve**, through the `Highs` class or the `highs` program, and to change the model and re-solve from the modified basis.
- **Not done:** presolve (9), IPX and crossover (10), MIP (11), QP (12), PDLP (13), HiPO (14), threads, the C API and CLI11 (15). Each such call is a stub (section 6).
- **Exactness is claimed on one platform:** x86-64 Linux with glibc, against the reference built with GCC in Release mode.

## 2. Repository layout

| Path | Content |
|---|---|
| `crates/highs-rust` | The library. No dependencies. 109 files, 71,700 lines. Features: `highsint64` (`HighsInt = i64`), `zlib` (compressed input). MSRV 1.80, edition 2021. |
| `crates/highs-cli` | The `highs` program (`app/RunHighs.cpp`) with a small parser in place of CLI11. 1,000 lines. |
| `crates/highs-oracle` | The gate: 9 test binaries (`phase1` to `phase8`, `phase8_cli`), about 36,000 lines of tests and 11,000 lines of C++ shims that link the reference library. Not needed to use the library. |
| `tools/` | `build_reference.sh` (builds the C++ reference per width), `gate.sh`, `mutants.py` (1,509 mutants), generators for the option table and the solver-selection models, `include_graph.py`, `phase_buckets.py`. |
| `docs/upstream/` | Drafts of upstream bug reports with reproducers (none filed). |
| `PLAN.md`, `LOG*.md` | The phase plan with the hazard register (H1 to H72), and one work log per phase. |
| `upstream/`, `reference/` | Not in git: the HiGHS checkout and the built reference libraries. `crates/highs-oracle/build.rs` refuses any commit but the pin. |

### Module map of the library

The tree mirrors upstream `highs/`. Each Rust file names the C++ file it ports.

| Module | Files / lines | Upstream content |
|---|---:|---|
| `cxx` | 10 / 1,400 | C and C++ runtime semantics the original relies on: `printf`, `strtod`, `istream`, glibc `frexp`/`ldexp`, casts, `std::min`; and `cxx::ub` (section 6). |
| `ext` | 2 / 600 | `pdqsort`. |
| `util` | 31 / 14,700 | `HFactor` (3,100), `HighsSparseMatrix`, `HVector`, hash tables, `HighsCDouble`, random, sort, timer, `HighsSolverSelect` with its fitted models. |
| `io` | 10 / 5,800 | Free and fixed MPS readers, LP reader, writers, option files, `HighsIO` logging, `zstr`. |
| `model` | 4 / 1,500 | `HighsModel`, `HighsHessian`. |
| `lp_data` | 29 / 29,000 | `HighsLp` and its utilities, options, info, solution and basis files, ranging, `HighsSolve`, the `Highs` class (`highs.rs` 6,600, `highs_interface.rs` 5,100), IIS, callbacks. |
| `simplex` | 19 / 17,400 | `HEkk` (3,800), dual simplex with SIP and PAMI, primal simplex (2,800), `HSimplexNla`, analysis, `solveLpSimplex` (`happ.rs`). |
| `parallel` | 1 / 400 | `highs::parallel` with serial semantics (one thread). |
| `highs.rs` (top) | 680 | The `Highs` struct, its getters, and placeholder types for presolve and ICrash. |

## 3. How it is verified

- **Differential gate.** For each layer, generated "programs" (sequences of operations with arguments, many of them wrong on purpose) run on the C++ reference through a shim and on the port, and every output is compared. From Phase 7 on, every simplex iteration is compared. From Phase 8 on, the operations are the public methods of a real `Highs` object, and the CLI is compared as a process (exit code, stdout, stderr, every file).
- **Scale.** `HIGHS_ORACLE_SCALE` multiplies the number of programs. Sign-off is at 1× for everything, 10× for the phase, 50× for the program gates. The 50× runs found four things in Phase 8 that 10× had not.
- **Mutation check.** `tools/mutants.py` applies one small change to the port at a time and expects the gate to fail. Phase 8: 738 mutants, 685 killed, 32 equivalent (with the argument), 21 unreached (they need a later phase).
- **The gate's domain.** A comparison is only possible where the original is defined and deterministic. The gate therefore runs with `threads = 1`, `presolve = off`, `timeless_log = on`, time limits of infinity, 0 or 1e-300, and `highs_analysis_level` 0 or 1; wall-clock fields are masked. Where the original has undefined behaviour, the port notes it and the gate rejects that operation (section 6).

**To run the gate** (x86-64 Linux, GCC, CMake, Rust 1.80 or later):

```sh
git clone https://github.com/ERGO-Code/HiGHS upstream/HiGHS
git -C upstream/HiGHS checkout v1.16.1
tools/build_reference.sh int32 && tools/build_reference.sh int64
cargo test -p highs-oracle                          # 131 tests, int32
cargo test -p highs-oracle --features highsint64    # the same in int64
HIGHS_ORACLE_SCALE=10 cargo test -p highs-oracle --test phase8
```

Debugging aids of the Phase 8 harness: `HIGHS_ORACLE_LAST_PROG=<file>` saves the program about to run, `HIGHS_ORACLE_REPLAY=<file>` with the test `highs_object_replay` runs it alone, `HIGHS_ORACLE_SHOW_OP=1` lists the operations, `HIGHS_ORACLE_LOG_TO=<file>` writes the reference's output to `<file>` and the port's to `<file>.rust`.

## 4. The public surface

The API rules were fixed on 7 December (PLAN.md §10): the port's own types cross into LP-IP-craft, with public fields named as in C++; names are bytes; original quirks stay visible; no panics on input.

### Conventions

- **Names.** C++ `camelCase` methods are `snake_case`; member fields keep their trailing underscore (`num_col_`, `a_matrix_`, `col_cost_`). Enum values drop the `k` (`HighsStatus::Ok`, `HighsModelStatus::Optimal`, `ObjSense::Minimize`, `MatrixFormat::Colwise`).
- **Overloads** get a suffix: `set_option_value_bool` / `_int` / `_double` / `_string`; `pass_model`, `pass_model_lp`, `pass_model_raw`; `change_cols_bounds_by_range` / `_by_set` / `_by_mask`.
- **Nullable pointers** are `Option<&[T]>` or `Option<&mut [T]>`. The six output pointers of `getCols`/`getRows` are one `GetOut` struct of optional slices.
- **Output parameters** stay output parameters (`get_info_value_double(&self, name, &mut f64) -> HighsStatus`), because the status code is part of what is compared.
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

### What `Highs` offers today (about 200 public methods)

- **Options, info, run data:** set, get, read and write; `pass_options`, `reset_options`.
- **Models:** `pass_model*`, `pass_hessian*`, names, `read_model` (MPS free and fixed, LP), `write_model`, linear objectives.
- **Solving:** `run` for an LP; `set_basis`, `set_solution`, `read_basis`, `read_solution`, `write_basis`, `write_solution`; callbacks (`set_callback`, `start_callback`, `stop_callback`; logging and the simplex interrupt are live).
- **Changes:** `add_col(s)`, `add_var(s)`, `add_row(s)`; `change_col_cost`, `change_col_bounds`, `change_row_bounds`, `change_coeff`, integrality, sense and offset, each also by range, set and mask; `delete_cols_*`, `delete_rows_*`; `scale_col`, `scale_row`; `get_cols_*`, `get_rows_*`, `get_coeff`.
- **Basis and analysis:** `get_basic_variables`, `get_basis_inverse_row` / `_col`, `get_basis_solve`, `get_basis_transpose_solve`, `get_reduced_row` / `_column`, `get_kappa`, `get_dual_ray`, `get_primal_ray`, `get_dual_unboundedness_direction`, `get_ranging`, `get_standard_form_lp`, `get_fixed_lp`, `get_iis`, `write_iis_model`, `feasibility_relaxation`, `get_objective_bound_scaling`, `put_iterate` / `get_iterate`.
- **Below the class**, the layers are public too: `simplex::hekk::HEkk`, `simplex::happ::solve_lp_simplex` on a `HighsLpSolverObject`, `util::hfactor::HFactor`, `simplex::hsimplex_nla`, the readers and writers in `io`, the LP utilities in `lp_data::highs_lp_utils`.

## 5. A complete, checked example

This program was compiled and run against `83caba0` (output below it).

```rust
use highs_rust::cxx::ub;
use highs_rust::highs::Highs;
use highs_rust::lp_data::hconst::{HighsModelStatus, MatrixFormat, ObjSense};
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_status::HighsStatus;

fn main() {
    // min -x - y  s.t.  x + y <= 4,  x + 2y <= 3,  x, y >= 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![f64::INFINITY, f64::INFINITY];
    lp.row_lower_ = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
    lp.row_upper_ = vec![4.0, 3.0];
    lp.sense_ = ObjSense::Minimize;
    lp.a_matrix_.format_ = MatrixFormat::Colwise;
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0];

    let mut h = Highs::new();
    assert_eq!(h.set_option_value_bool("output_flag", false), HighsStatus::Ok);
    assert_eq!(h.set_option_value_string("presolve", "off"), HighsStatus::Ok);
    assert_eq!(h.set_option_value_string("solver", "simplex"), HighsStatus::Ok);
    assert_eq!(h.set_option_value_int("threads", 1), HighsStatus::Ok);
    assert_eq!(h.pass_model_lp(lp), HighsStatus::Ok);

    let (status, notes) = ub::capture(|| h.run());
    assert!(notes.is_empty());
    assert_eq!(status, HighsStatus::Ok);
    assert_eq!(*h.get_model_status(), HighsModelStatus::Optimal);
    println!("x = {:?}, objective {}", h.get_solution().col_value, h.get_objective_value());

    // A re-solve from the current basis after a change
    assert_eq!(h.change_col_bounds(0, 0.0, 2.0), HighsStatus::Ok);
    h.run();
    println!("objective {} after {} iterations", h.get_objective_value(), h.get_info().simplex_iteration_count);
}
```

```
x = [3.0, 0.0], objective -3
objective -2.5 after 1 iterations
```

Depend on it by revision, so that a later phase cannot change behaviour under a consumer:

```toml
highs-rust = { git = "https://github.com/dietmarwo/highs-rust", rev = "83caba05a7f8aae18a4546ddeedbf207bee6eae9" }
```

## 6. Where the port stops, and what a caller must do about it

There are three ways a call leaves the ported domain. A caller that embeds the library has to handle all three.

| Case | What the port does | What the caller sees |
|---|---|---|
| **Code of a later phase** (presolve, IPX, MIP, QP, PDLP, HiPO, more than one thread, ICrash, crossover) | `cxx::ub::not_ported(what)` | A panic with the message `not yet ported: <what>`. |
| **Undefined behaviour in the original** (an uninitialised read, an index out of range: hazards H-numbers in PLAN.md §8) | `cxx::ub::note(what)`, then a defined course (zero, or the access is skipped) | Nothing, unless the call runs inside `ub::capture`, which returns the notes. After a note the result is not comparable with the original and may be wrong; a panic can follow. |
| **The original does not end** (H48: a NaN cost in the dual simplex) | `cxx::ub::endless(what)` | A panic with `the original does not end: <what>`. |

**The rule for an embedding caller:** run every call that can solve inside `ub::capture` and `std::panic::catch_unwind`; treat a non-empty note list or a panic as "outside the ported domain" and do not use the result. The `highs` program does exactly this and exits with 3 (later phase), 4 (note, also when a panic follows) or 101 (anything else, a bug).

**Options a caller must set today:**

| Option | Value | Why |
|---|---|---|
| `presolve` | `"off"` | Presolve is Phase 9. The default `"choose"` reaches the stub. |
| `threads` | `1` | The default 0 starts more than one worker on a multi-core machine, which is Phase 15. |
| `solver` | `"simplex"` | Keeps the solver selection from choosing IPX or PDLP. |
| `output_flag` | `false`, or a log callback | Logging otherwise goes to standard output. |

**Things that work but are outside the exactness claim:** real time limits (the clock decides), `highs_analysis_level` above 1 (timer reports), `timeless_log = off`.

**Input a caller must not pass:** NaN in costs or matrix values (H48: the dual simplex does not end, in the original too). LP-IP-craft's `Model::new` validation should make this impossible; the adapter should still assert it.

**Hazards an integrator can meet** (all are upstream behaviour that the port reproduces or notes):

- **H52:** `simplex_dualize_strategy = 1` together with `simplex_unscaled_solution_strategy = 2` replaces the user's LP by its dual. Do not set both.
- **H53:** `get_basic_variables` followed by `run` at `highs_debug_level >= 2` crashes the original. Keep the debug level at 0 or 1.
- **H67:** with `write_model_file` set, `run` can return a warning without solving.
- **H70, H71:** `get_basic_variables` after a change that makes the basis alien, and `get_iterate` after the dimensions changed, read stale data in the original; the port notes both.
- **H34:** names can go stale after deletions; messages that print a name may be rejected.

## 7. Speed: a first measurement

Measured on 9 December on the work machine (two shared cores, not pinned): the same program in C++ against the reference library (GCC `-O3`) and in Rust against the port (`cargo build --release`, default profile). `presolve = off`, `solver = simplex`, one thread, model read once per repetition, **solve time only, best of 7**. Iteration counts and objectives are identical in every row, as the gate promises.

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

- This is **indicative, not the P1 protocol** of the LP-IP-craft plan: twelve small Netlib models, a shared machine, no pinning, no split into factor, price and ratio test.
- A second build with LTO and one codegen unit gave no clear gain within the noise.
- The port has had no optimisation at all so far: it is the literal translation with bounds checks.

## 8. Using it from LP-IP-craft

### What fits together already

| LP-IP-craft (crate `lp-ip-craft`, `crates/core`) | highs-rust |
|---|---|
| `Model`: `sense`, `objective`, `objective_offset`, `variables: Bounds`, `kinds`, `matrix: CsrMatrix`, `rows: Bounds` | `HighsLp`: `sense_`, `col_cost_`, `offset_`, `col_lower_`/`col_upper_`, `integrality_`, `a_matrix_`, `row_lower_`/`row_upper_` |
| `CsrMatrix` (`pattern.indptr`, `pattern.indices`, `values`, `usize` indices) | `HighsSparseMatrix` with `format_ = Rowwise` (`start_`, `index_`, `value_`, `HighsInt` indices). `pass_model` takes row-wise matrices and makes them column-wise itself (checked on 9 December with an asymmetric matrix), so the adapter needs no transposition. |
| `Options { tolerances: { feasibility, integrality }, threads }` | `primal_feasibility_tolerance`, `dual_feasibility_tolerance` (later `mip_feasibility_tolerance`); `threads` must be 1 |
| `WarmStart { primal }` | `set_solution` takes a primal point (it matters as a MIP start from Phase 11 on). What warm-starts the simplex is a basis: `set_basis`, or simply the basis the object keeps between runs. |
| `CancellationToken` | The simplex interrupt callback (`K_CALLBACK_SIMPLEX_INTERRUPT`, set `user_interrupt`) |
| `SolveResult { status, candidate, evaluation, duals, best_bound, nodes, iterations, backend }` | `get_model_status`, `get_solution`, `get_info`, `get_basis` |
| `check::evaluate`, `check::lp_residuals`, `bound::safe_dual_bound` | Applied by the adapter to what the port returns: the point is checked on the original model, and **for an LP the bound can be verified independently** from the row duals. |
| `trait LpIpSolver` | Implemented by a new adapter type; `NativeSolver` stays as it is. |
| `simplex_ab::Engine` (`solve(Request) -> Answer`, `tableau_row`), behind the feature `simplex-ab` | `change_cols_bounds_*`, `change_cols_cost_*`, `set_basis`, `run`, `get_basis`, `get_solution`, rays, `get_reduced_row` |

### Constraints on the LP-IP-craft side

- **The dependency audit** in CI fails if `highs`, `bindgen`, `cmake`, `blas` or `lapack` appears in `cargo tree -p lp-ip-craft-native`. So the port must not become a dependency of `lp-ip-craft-native`; it belongs in a separate optional crate (the plan calls it `lp-ip-craft-highs`).
- **Toolchain.** LP-IP-craft: MSRV 1.85, edition 2024, `--locked`. The port (1.80, edition 2021) is compatible. A git dependency by revision works with `--locked` once `Cargo.lock` holds it.
- **`simplex_ab::Engine: Send`,** and `Highs` is not `Send`. The adapter has to create the `Highs` object on the thread that uses it (inside the call or in a thread-local), not move one across threads.
- **Platforms.** LP-IP-craft's CI runs on Linux, macOS and Windows. The port links six C library functions from `libm`, `snprintf`, `strtod`/`atof`/`sscanf`/`atoi`/`strtol` and `clock_gettime` by name. Linux works. macOS has all of them but has not been tried. Windows does not link as it is (`clock_gettime`; `snprintf` is not an exported symbol of the UCRT). Until the port has a `portable` feature, the adapter crate can only be built and tested on Linux.
- **Two HiGHS pins.** LP-IP-craft's CI and reference harness use HiGHS 1.16.0 (`highspy==1.16.0`, `f3f113d`); the port is 1.16.1.
- **No C or C++ solver** stays true for `lp-ip-craft-native`. For the adapter crate the honest statement is: pure Rust source that calls the C library for number formatting, number parsing, six `libm` functions and the clock.

### A sketch of the adapter (LP only, today's port)

```rust
pub struct HighsRustSolver;   // creates its Highs inside solve(): Highs is not Send

impl LpIpSolver for HighsRustSolver {
    fn solve(&mut self, model: &Model, options: &Options, start: Option<&WarmStart>,
             cancel: &CancellationToken) -> Result<SolveResult> {
        options.validate()?;
        if model.is_mip() { return Err(Error::Unsupported("highs-rust: MIP is Phase 11".into())); }
        if options.threads != 1 { /* say so in effective_options and use 1 */ }
        let lp = to_highs_lp(model)?;                 // row-wise matrix, usize -> HighsInt checked
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ub::capture(|| {
                let mut h = Highs::new();
                // output_flag = false, presolve = off, solver = simplex, threads = 1, tolerances
                // pass_model_lp(lp), optional set_solution(start), interrupt callback, run()
                // read status, solution, basis, info
            })
        }));
        // panic "not yet ported: ..."  -> Err(Error::Unsupported(...))
        // notes not empty, or another panic -> Err(Error::Backend("outside the ported domain: ..."))
        // otherwise: check::evaluate on the ORIGINAL model, lp_residuals, safe_dual_bound,
        //            map HighsModelStatus -> Status, fill BackendReport ("highs-rust", "1.16.1+83caba0")
    }
}
```

Points to get right, each worth a test in the adapter crate:

1. **Sign conventions of duals.** Do not assume them. Check `row_dual` and `col_dual` against `check::lp_residuals` on a minimise and on a maximise model before trusting the mapping to `Duals { row_duals, reduced_costs }`.
2. **Status mapping.** `Optimal`, `Infeasible`, `Unbounded`, `UnboundedOrInfeasible`, `TimeLimit`, `IterationLimit`, `Interrupt` map directly; `ObjectiveBound` is `ObjectiveLimit`; `SolveError`, `Unknown` and the rest become `NumericalFailure` or `Unknown` with the raw status in `backend.raw_status`.
3. **Index width.** `usize` to `i32`: reject models with more than `i32::MAX` nonzeros, or build the adapter with `highsint64`.
4. **Binary variables** become `HighsVarType::Integer` with bounds [0, 1] when MIP arrives.
5. **The matrix from an MPS file read by the port** has `a_matrix_.num_col_ == num_row_ == 0` until `pass_model` sets them (PLAN.md §10, rule 4). Models built by the adapter should set both.

### What LP-IP-craft can use today, before any further porting

- **An LP engine without presolve**, for comparison on the cold LP panel and as a second opinion in tests.
- **A node-LP engine with warm starts** through the `simplex-ab` seam: the model-change and basis API are gated, including re-solves from a modified basis. This removes the C++ build from that harness.
- **HiGHS-identical readers and writers** for MPS and LP files.
- **Analysis functions**: ranging, IIS, feasibility relaxation, rays, basis inverse rows (tableau rows for cuts).
- **Replacements for `crates/native/src/highs_layers` modules** that the port now covers bit for bit: `random`, `pdq_order`, `compensated`, `highs_hash`, `factor`, `factor_build`, `dual_phase`, `dual_choose`, `pricing`.

## 9. Working in the port: rules that held up

- **Translate, do not improve.** Keep the arithmetic order, the loop order, the container growth. A "moved" object must really be moved: a clone lost a vector's capacity and showed up as a stale name two stages later.
- **Write the gate with the port**, and make arguments wrong on purpose.
- **Classify every panic.** A panic is a port bug, a later phase, or undefined behaviour in the original; it is never left unexplained.
- **Verify every upstream finding against the unmodified reference** through its public interface before writing it down. Drafts go to `docs/upstream/`; filing is Dietmar's decision.
- **Run 50×** before closing a stage.
- **Mutation checks run in a copy of the tree.** After later stages, check that every mutant pattern still applies (six had gone stale by the end of Phase 8).
- **Division of work that worked:** Opus agents port and write gate code from a written brief; the main session plans, reviews, reruns the gates, classifies, verifies and logs. Agents survive usage limits and restarts through their transcripts; long runs are restartable scripts; the verified state is pushed after each stage.
