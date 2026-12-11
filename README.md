![highs-rust: linear and mixed-integer optimization in Rust](docs/images/banner.png)

# highs-rust

[![CI](https://github.com/dietmarwo/highs-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/dietmarwo/highs-rust/actions/workflows/ci.yml)

highs-rust is a pure-Rust port of the [HiGHS](https://github.com/ERGO-Code/HiGHS) optimization suite, pinned to HiGHS v1.16.1 (commit `ae2dc9ee98`). It is a translation, file for file and function for function, not a redesign.

For the same model and options, the port matches the compiled C++ original on its reference platform:

- every pivot;
- every bit of every double;
- every byte of logs and written files.

Each layer is accepted only when differential tests against the C++ library show identical behaviour, in both `HighsInt` widths.

Where the port is not complete, it does not guess. A call that would leave the ported code reports "not ported" instead of returning a result that could differ from HiGHS.

## What works in 0.1.0

| Area | State |
|---|---|
| File I/O: free and fixed MPS, LP files, solution and basis files, compressed input (feature `zlib`) | Exact |
| LP solving: dual simplex (serial, SIP, PAMI) and primal simplex, with Dantzig, Devex and steepest-edge pricing | Exact |
| LP presolve and postsolve, with the default `presolve` options | Exact on the gated corpus |
| `Highs` class: options, info, model changes, re-solves from a modified basis, callbacks | Exact |
| Analysis API: ranging, IIS, feasibility relaxation, rays, basis inverse rows and solves, condition number | Exact |
| The `highs` command-line program, for LPs | Exact; parts of the command line are not ported (`--help`) |
| MIP presolve | Most passes ported; the presolved model matches HiGHS on 65 of 71 frozen MIPLIB inputs |
| MIPs that presolve reduces to empty | Solved, with output off |
| MIP search | Opt-in only (`rust_serial_mip`). It works, but does not yet follow HiGHS's search tree |
| Interior point (IPX) | Only the analytic centre used by the MIP root; BasicLU is complete |
| QP, PDLP, HiPO, crossover, more than one thread, the C API | Not ported |

The plan has 15 phases. Phases 1–8 (everything up to the LP driver) are done, and Phases 9–11 (presolve, interior point, MIP) are in progress. [PLAN.md](PLAN.md) has the phases, and [docs/completion-plan.md](docs/completion-plan.md) has what is left.

## Using the library

The library has no dependencies. Depend on a release tag, so that later phases cannot change behaviour under you:

```toml
[dependencies]
highs-rust = { git = "https://github.com/dietmarwo/highs-rust", tag = "v0.1.0" }
```

Models, solutions and bases are the port's own types, with fields named as in C++ (`num_col_`, `col_cost_`, `a_matrix_`). Methods are the C++ methods in snake case, and status codes are returned as in HiGHS:

```rust
use highs_rust::embed::guarded;
use highs_rust::highs::Highs;
use highs_rust::lp_data::highs_status::HighsStatus;
use std::panic::AssertUnwindSafe;

let mut highs = Highs::new();
highs.set_option_value_bool("output_flag", false);
highs.set_option_value_int("threads", 1);           // more threads: not ported
highs.set_option_value_string("solver", "simplex"); // keeps IPX out of LP solves
assert_eq!(highs.read_model("afiro.mps"), HighsStatus::Ok);

match guarded(AssertUnwindSafe(|| highs.run())) {
    Ok(HighsStatus::Ok) => println!("objective {}", highs.get_objective_value()),
    Ok(status) => println!("HiGHS returned {status:?}"),
    Err(outside) => println!("outside the port: {outside}"),
}
```

[`examples/solve_lp.rs`](crates/highs-rust/examples/solve_lp.rs) builds an LP in memory, solves it, changes a bound and re-solves from the basis:

```sh
cargo run --release -p highs-rust --example solve_lp
```

**Options to set.** `threads = 1`, because the default `0` means one thread per core, and more than one thread is not ported yet. `solver = "simplex"`, because the solver selection can choose the interior point method for an LP. Presolve can stay at its default.

**When a call leaves the ported domain.** `embed::guarded` runs a call and classifies how it left the port, as an `Outside` value. Discard the `Highs` object after an error.

| `Outside` | Meaning |
|---|---|
| `NotPorted` | The call needs a later phase. |
| `Undefined` | The C++ original has undefined behaviour here, such as an uninitialised read. The result would not be comparable. |
| `Endless` | The C++ original does not terminate for this input. |
| `Panic` | Anything else: a bug in the port. |

[docs/implementation-context.md](docs/implementation-context.md) is the guide for embedding: the public types, the hazards a caller can meet, and the port-only options.

## The `highs` program

The crate `highs-cli` builds the `highs` program of `app/RunHighs.cpp`:

```sh
cargo build --release -p highs-cli
printf 'threads = 1\nsolver = simplex\n' > options.txt
target/release/highs --options_file options.txt model.mps
```

Its output and exit codes are those of HiGHS. Where the port stops, it writes one line to standard error and exits with one of these codes:

| Exit code | Meaning |
|---|---|
| 2 | Part of the command line is not ported (CLI11 parsing, for example `--help`). |
| 3 | The run needs a later phase. |
| 4 | The original has undefined behaviour here, or does not terminate. |
| 101 | A bug in the port. |

## How exactness is checked

- **Differential gates.** For each layer, generated programs run on the C++ reference (through small C++ shims) and on the port, and every output is compared. Many programs pass wrong arguments on purpose. The simplex is compared at every iteration, and the `highs` program is compared as a process: exit code, standard output and error, and every file.
- **Both widths.** Every gate runs with `HighsInt` as `i32` and as `i64` (cargo feature `highsint64`).
- **Mutation checks.** `tools/mutants.py` holds 1,568 one-spot changes to the port: 1,485 that the gates must reject, and 83 that are equivalent and documented as such.
- **Upstream findings.** Bugs found in HiGHS on the way are verified against the unmodified library and drafted in [docs/upstream/](docs/upstream/); none has been filed yet.

To run the gate (x86-64 Linux, GCC, CMake, Rust 1.80 or later):

```sh
git clone https://github.com/ERGO-Code/HiGHS upstream/HiGHS
git -C upstream/HiGHS checkout v1.16.1
tools/build_reference.sh int32     # the C++ reference the gates link
tools/build_reference.sh int64
cargo test -p highs-oracle                          # the gate, int32
cargo test -p highs-oracle --features highsint64    # the gate, int64
HIGHS_ORACLE_SCALE=10 cargo test -p highs-oracle --test phase8   # ten times the cases
tools/gate.sh              # both widths and the full mutation check (many hours)
```

`crates/highs-oracle/build.rs` refuses any HiGHS checkout other than the pin in `upstream.lock`. The `zlib` feature also needs `tools/build_reference.sh int32-zlib` and `int64-zlib`. CI runs the gate on every push in both widths, and nightly at ten times the cases.

## Platforms

Exactness is defined against one reference: x86-64 Linux with glibc, HiGHS built with GCC in Release mode. HiGHS itself does not behave identically across platforms (for example, libc++ changes hash order).

Like the original, the port formats numbers with the C library's `snprintf` and takes transcendental functions from `libm`; it calls both through FFI. It builds on Linux. macOS is untested, and Windows does not link yet.

## Repository layout

| Path | Content |
|---|---|
| `crates/highs-rust` | The library. Its modules mirror upstream `highs/` (`util`, `io`, `lp_data`, `simplex`, `presolve`, `ipm`, `mip`, …), and each file names the C++ file it ports. |
| `crates/highs-cli` | The `highs` program. |
| `crates/highs-oracle` | The C++ shims and the differential tests, one test binary per phase. Not needed to use the library. |
| `tools/` | Reference build, gate, mutation check, generators and inventory scripts. |
| `docs/` | Plans, work logs, checkpoints, performance logs and upstream drafts: see [docs/README.md](docs/README.md). |

## Documentation

- [PLAN.md](PLAN.md): what "exact" means, the translation rules, how a layer is verified, the 15 phases and the hazard register.
- [docs/implementation-context.md](docs/implementation-context.md): the embedding guide.
- [docs/completion-plan.md](docs/completion-plan.md): status and the plan for the remaining phases.
- [docs/README.md](docs/README.md): the index of everything else.
- [CHANGELOG.md](CHANGELOG.md): releases.

## Used by

[LP-IP-craft](https://github.com/dietmarwo/LP-IP-craft) uses the port through its optional crate `lp-ip-craft-highs`, as an LP engine and as an experimental MIP backend.

## Licence

MIT, keeping the HiGHS copyright notice; see [LICENSE](LICENSE). The pdqsort port keeps its zlib licence notice.
