//! Port of `highs/simplex`: the simplex solver. Phase 6 brought its
//! interface to the basis factorization (`HSimplexNla`); Phase 7 the rest.

pub mod happ;
pub mod hekk;
pub mod hekk_control;
pub mod hekk_debug;
pub mod hekk_dual_rhs;
pub mod hekk_dual;
pub mod hekk_dual_multi;
pub mod hekk_dual_row;
pub mod hekk_interface;
pub mod hekk_primal;
pub mod highs_simplex_analysis;
pub mod hsimplex;
pub mod hsimplex_debug;
pub mod hsimplex_nla;
pub mod hsimplex_report;
mod node_basis;
pub mod simplex_const;
pub mod simplex_struct;
pub mod simplex_timer;
