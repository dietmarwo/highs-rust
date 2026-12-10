//! Exact, layer-by-layer Rust port of the HiGHS optimization suite.
//!
//! Upstream: <https://github.com/ERGO-Code/HiGHS>, pinned to v1.16.1
//! (commit ae2dc9ee98). HiGHS is available under the MIT licence; this port
//! keeps that licence and the original copyright notice (see LICENSE).
//!
//! The module tree mirrors the upstream `highs/` directory: `util` is
//! `highs/util`, and every module names the upstream file it ports. The
//! `cxx` module holds the C/C++ runtime semantics that the original relies on
//! (glibc `frexp`/`ldexp`, x86-64 float-to-integer conversion, `std::min`).
//!
//! Equivalence with the original is proven by the differential tests in the
//! `highs-oracle` crate; see PLAN.md and LOG.md in the repository root.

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
pub mod util;
