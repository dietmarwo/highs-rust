//! Port of `highs/simplex/SimplexConst.h`. Plain C++ enums become
//! `HighsInt` constants (they are compared with and stored as integers in
//! the original); `enum class` types become Rust enums with the same
//! discriminants.

use crate::util::highs_int::HighsInt;

/// `SimplexAlgorithm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum SimplexAlgorithm {
    #[default]
    None = 0,
    Primal,
    Dual,
}

// SimplexStrategy
pub const K_SIMPLEX_STRATEGY_MIN: HighsInt = 0;
pub const K_SIMPLEX_STRATEGY_CHOOSE: HighsInt = K_SIMPLEX_STRATEGY_MIN;
pub const K_SIMPLEX_STRATEGY_DUAL: HighsInt = 1;
pub const K_SIMPLEX_STRATEGY_DUAL_PLAIN: HighsInt = K_SIMPLEX_STRATEGY_DUAL;
pub const K_SIMPLEX_STRATEGY_DUAL_TASKS: HighsInt = 2;
pub const K_SIMPLEX_STRATEGY_DUAL_MULTI: HighsInt = 3;
pub const K_SIMPLEX_STRATEGY_PRIMAL: HighsInt = 4;
pub const K_SIMPLEX_STRATEGY_MAX: HighsInt = K_SIMPLEX_STRATEGY_PRIMAL;
pub const K_SIMPLEX_STRATEGY_NUM: HighsInt = 5;

// SimplexUnscaledSolutionStrategy
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_MIN: HighsInt = 0;
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_NONE: HighsInt = 0;
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_REFINE: HighsInt = 1;
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_DIRECT: HighsInt = 2;
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_MAX: HighsInt = 2;
pub const K_SIMPLEX_UNSCALED_SOLUTION_STRATEGY_NUM: HighsInt = 3;

// SimplexSolvePhase
pub const K_SOLVE_PHASE_MIN: HighsInt = -3;
pub const K_SOLVE_PHASE_ERROR: HighsInt = -3;
pub const K_SOLVE_PHASE_EXIT: HighsInt = -2;
pub const K_SOLVE_PHASE_UNKNOWN: HighsInt = -1;
pub const K_SOLVE_PHASE_OPTIMAL: HighsInt = 0;
pub const K_SOLVE_PHASE1: HighsInt = 1;
pub const K_SOLVE_PHASE2: HighsInt = 2;
pub const K_SOLVE_PHASE_PRIMAL_INFEASIBLE_CLEANUP: HighsInt = 3;
pub const K_SOLVE_PHASE_OPTIMAL_CLEANUP: HighsInt = 4;
pub const K_SOLVE_PHASE_TABOO_BASIS: HighsInt = 5;
pub const K_SOLVE_PHASE_MAX: HighsInt = K_SOLVE_PHASE_TABOO_BASIS;

// SimplexCrashStrategy
pub const K_SIMPLEX_CRASH_STRATEGY_MIN: HighsInt = 0;
pub const K_SIMPLEX_CRASH_STRATEGY_OFF: HighsInt = 0;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSSF_K: HighsInt = 1;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSSF: HighsInt = 1;
pub const K_SIMPLEX_CRASH_STRATEGY_BIXBY: HighsInt = 2;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSSF_PRI: HighsInt = 3;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSF_K: HighsInt = 4;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSF_PRI: HighsInt = 5;
pub const K_SIMPLEX_CRASH_STRATEGY_LTSF: HighsInt = 6;
pub const K_SIMPLEX_CRASH_STRATEGY_BIXBY_NO_NONZERO_COL_COSTS: HighsInt = 7;
pub const K_SIMPLEX_CRASH_STRATEGY_BASIC: HighsInt = 8;
pub const K_SIMPLEX_CRASH_STRATEGY_TEST_SING: HighsInt = 9;
pub const K_SIMPLEX_CRASH_STRATEGY_MAX: HighsInt = 9;

// SimplexEdgeWeightStrategy
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_MIN: HighsInt = -1;
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_CHOOSE: HighsInt = -1;
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DANTZIG: HighsInt = 0;
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_DEVEX: HighsInt = 1;
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_STEEPEST_EDGE: HighsInt = 2;
pub const K_SIMPLEX_EDGE_WEIGHT_STRATEGY_MAX: HighsInt = 2;

// SimplexPriceStrategy
pub const K_SIMPLEX_PRICE_STRATEGY_MIN: HighsInt = 0;
pub const K_SIMPLEX_PRICE_STRATEGY_COL: HighsInt = 0;
pub const K_SIMPLEX_PRICE_STRATEGY_ROW: HighsInt = 1;
pub const K_SIMPLEX_PRICE_STRATEGY_ROW_SWITCH: HighsInt = 2;
pub const K_SIMPLEX_PRICE_STRATEGY_ROW_SWITCH_COL_SWITCH: HighsInt = 3;
pub const K_SIMPLEX_PRICE_STRATEGY_MAX: HighsInt = 3;

// SimplexPivotalRowRefinementStrategy
pub const K_SIMPLEX_INFEASIBILITY_PROOF_REFINEMENT_MIN: HighsInt = 0;
pub const K_SIMPLEX_INFEASIBILITY_PROOF_REFINEMENT_NO: HighsInt = 0;
pub const K_SIMPLEX_INFEASIBILITY_PROOF_REFINEMENT_UNSCALED_LP: HighsInt = 1;
pub const K_SIMPLEX_INFEASIBILITY_PROOF_REFINEMENT_ALSO_SCALED_LP: HighsInt = 2;
pub const K_SIMPLEX_INFEASIBILITY_PROOF_REFINEMENT_MAX: HighsInt = 2;

// SimplexPrimalCorrectionStrategy
pub const K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_NONE: HighsInt = 0;
pub const K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_IN_REBUILD: HighsInt = 1;
pub const K_SIMPLEX_PRIMAL_CORRECTION_STRATEGY_ALWAYS: HighsInt = 2;

// RebuildReason
pub const K_REBUILD_REASON_CLEANUP: HighsInt = -1;
pub const K_REBUILD_REASON_NO: HighsInt = 0;
pub const K_REBUILD_REASON_UPDATE_LIMIT_REACHED: HighsInt = 1;
pub const K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT: HighsInt = 2;
pub const K_REBUILD_REASON_POSSIBLY_OPTIMAL: HighsInt = 3;
pub const K_REBUILD_REASON_POSSIBLY_PHASE1_FEASIBLE: HighsInt = 4;
pub const K_REBUILD_REASON_POSSIBLY_PRIMAL_UNBOUNDED: HighsInt = 5;
pub const K_REBUILD_REASON_POSSIBLY_DUAL_UNBOUNDED: HighsInt = 6;
pub const K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS: HighsInt = 7;
pub const K_REBUILD_REASON_PRIMAL_INFEASIBLE_IN_PRIMAL_SIMPLEX: HighsInt = 8;
pub const K_REBUILD_REASON_CHOOSE_COLUMN_FAIL: HighsInt = 9;
pub const K_REBUILD_REASON_FORCE_REFACTOR: HighsInt = 10;
pub const K_REBUILD_REASON_EXCESSIVE_PRIMAL_VALUE: HighsInt = 11;
pub const K_REBUILD_REASON_COUNT: HighsInt = 12;

// SimplexNlaOperation
pub const K_SIMPLEX_NLA_NULL: HighsInt = -1;
pub const K_SIMPLEX_NLA_BTRAN_FULL: HighsInt = 0;
pub const K_SIMPLEX_NLA_PRICE_FULL: HighsInt = 1;
pub const K_SIMPLEX_NLA_BTRAN_BASIC_FEASIBILITY_CHANGE: HighsInt = 2;
pub const K_SIMPLEX_NLA_PRICE_BASIC_FEASIBILITY_CHANGE: HighsInt = 3;
pub const K_SIMPLEX_NLA_BTRAN_EP: HighsInt = 4;
pub const K_SIMPLEX_NLA_PRICE_AP: HighsInt = 5;
pub const K_SIMPLEX_NLA_FTRAN: HighsInt = 6;
pub const K_SIMPLEX_NLA_FTRAN_BFRT: HighsInt = 7;
pub const K_SIMPLEX_NLA_FTRAN_DSE: HighsInt = 8;
pub const K_SIMPLEX_NLA_BTRAN_PSE: HighsInt = 9;
pub const K_NUM_SIMPLEX_NLA_OPERATION: HighsInt = 10;

/// `EdgeWeightMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum EdgeWeightMode {
    Dantzig = 0,
    Devex,
    #[default]
    SteepestEdge,
    Count,
}

pub const K_DUAL_TASKS_MIN_CONCURRENCY: HighsInt = 3;
pub const K_DUAL_MULTI_MIN_CONCURRENCY: HighsInt = 1;

pub const K_NONBASIC_FLAG_TRUE: i8 = 1;
pub const K_NONBASIC_FLAG_FALSE: i8 = 0;
pub const K_ILLEGAL_FLAG_VALUE: i8 = -99;
pub const K_NONBASIC_MOVE_UP: i8 = 1;
pub const K_NONBASIC_MOVE_DN: i8 = -1;
pub const K_NONBASIC_MOVE_ZE: i8 = 0;
pub const K_ILLEGAL_MOVE_VALUE: i8 = -99;

pub const K_ACCEPT_DSE_WEIGHT_THRESHOLD: f64 = 0.25;
pub const K_MIN_DUAL_STEEPEST_EDGE_WEIGHT: f64 = 1e-4;

pub const K_NO_ROW_SOUGHT: HighsInt = -2;
pub const K_NO_ROW_CHOSEN: HighsInt = -1;

pub const K_NO_RAY_INDEX: HighsInt = -1;
pub const K_NO_RAY_SIGN: HighsInt = 0;

pub const K_DEBUG_MIP_NODE_DUAL_FEASIBLE: bool = false;

/// `LpAction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum LpAction {
    Scale = 0,
    NewCosts,
    NewBounds,
    NewBasis,
    NewCols,
    NewRows,
    DelCols,
    DelNonbasicCols,
    DelRows,
    DelRowsBasisOk,
    ScaledCol,
    ScaledRow,
    Backtracking,
}

/// `BadBasisChangeReason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum BadBasisChangeReason {
    #[default]
    All = 0,
    Singular,
    Cycling,
    FailedInfeasibilityProof,
}

pub const K_ALLOWED_NUM_BAD_DEVEX_WEIGHT: HighsInt = 3;
pub const K_BAD_DEVEX_WEIGHT_FACTOR: f64 = 3.0;
