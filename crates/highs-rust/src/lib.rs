//! Exact, layer-by-layer Rust port of the HiGHS optimization suite.
//!
//! Upstream: <https://github.com/ERGO-Code/HiGHS>, pinned to v1.16.1
//! (commit ae2dc9ee98). HiGHS is available under the MIT licence; this port
//! keeps that licence and the original copyright notice (see LICENSE).
//!
//! For the same model and options, the port takes the same decisions as the
//! C++ original on its reference platform (x86-64 Linux with glibc): the
//! same pivots, the same bits in every double, the same bytes in logs and
//! files. Phases 1–8 (up to the LP driver) are complete; presolve, interior
//! point and MIP are in progress. A call that needs a part that is not
//! ported yet reports it instead of returning a result that could differ
//! from HiGHS: run such calls through [`embed::guarded`].
//!
//! ```no_run
//! use highs_rust::embed::guarded;
//! use highs_rust::highs::Highs;
//! use highs_rust::lp_data::highs_status::HighsStatus;
//! use std::panic::AssertUnwindSafe;
//!
//! let mut highs = Highs::new();
//! highs.set_option_value_bool("output_flag", false);
//! highs.set_option_value_int("threads", 1); // more threads: not ported
//! highs.set_option_value_string("solver", "simplex");
//! assert_eq!(highs.read_model("afiro.mps"), HighsStatus::Ok);
//! match guarded(AssertUnwindSafe(|| highs.run())) {
//!     Ok(status) => println!("{status:?}, objective {}", highs.get_objective_value()),
//!     Err(outside) => println!("outside the port: {outside}"),
//! }
//! ```
//!
//! The module tree mirrors the upstream `highs/` directory: `util` is
//! `highs/util`, and every module names the upstream file it ports. The
//! `cxx` module holds the C/C++ runtime semantics that the original relies on
//! (glibc `frexp`/`ldexp`, x86-64 float-to-integer conversion, `std::min`).
//!
//! Equivalence with the original is proven by the differential tests in the
//! `highs-oracle` crate. The repository's README, PLAN.md and
//! docs/implementation-context.md describe the method, the status and how
//! to embed the library: <https://github.com/dietmarwo/highs-rust>.

pub mod cxx;
pub mod embed;
pub mod ext;
pub mod highs;
pub mod highs_external_api;
pub mod io;
pub mod ipm;
pub mod lp_data;
pub mod mip;
pub mod model;
pub mod parallel;
pub mod presolve;
pub mod simplex;
#[cfg(feature = "structure-trace")]
#[doc(hidden)]
pub mod study_trace;
pub mod util;
