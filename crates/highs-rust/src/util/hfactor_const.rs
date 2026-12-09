//! Port of `highs/util/HFactorConst.h`: update methods, pivoting limits,
//! hyper-sparsity thresholds and the space multipliers of `HFactor`.

use crate::util::highs_int::HighsInt;

/// `UPDATE_METHOD::kUpdateMethodFt` (Forrest-Tomlin).
pub const K_UPDATE_METHOD_FT: HighsInt = 1;
/// `kUpdateMethodPf` (product form).
pub const K_UPDATE_METHOD_PF: HighsInt = 2;
/// `kUpdateMethodMpf` (middle product form).
pub const K_UPDATE_METHOD_MPF: HighsInt = 3;
/// `kUpdateMethodApf` (alternative product form).
pub const K_UPDATE_METHOD_APF: HighsInt = 4;

pub const K_MIN_PIVOT_THRESHOLD: f64 = 8e-4;
pub const K_DEFAULT_PIVOT_THRESHOLD: f64 = 0.1;
pub const K_PIVOT_THRESHOLD_CHANGE_FACTOR: f64 = 5.0;
pub const K_MAX_PIVOT_THRESHOLD: f64 = 0.5;

pub const K_MIN_PIVOT_TOLERANCE: f64 = 0.0;
pub const K_DEFAULT_PIVOT_TOLERANCE: f64 = 1e-10;
pub const K_MAX_PIVOT_TOLERANCE: f64 = 1.0;

pub const K_HYPER_FTRAN_L: f64 = 0.15;
pub const K_HYPER_FTRAN_U: f64 = 0.10;
pub const K_HYPER_BTRAN_L: f64 = 0.10;
pub const K_HYPER_BTRAN_U: f64 = 0.15;
pub const K_HYPER_CANCEL: f64 = 0.05;
pub const K_HYPER_RESULT: f64 = 0.10;

pub const K_MULTI_BUILD_SYNTHETIC_TICK_MU: f64 = 1.0;
pub const K_NUMERICAL_TROUBLE_TOLERANCE: f64 = 1e-7;
pub const K_MULTI_NUMERICAL_TROUBLE_TOLERANCE: f64 = 1e-7;

pub const K_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT: HighsInt = 50;
pub const K_MULTI_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT: HighsInt = K_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT;

pub const K_MC_EXTRA_ENTRIES_MULTIPLIER: HighsInt = 2;
pub const K_MR_EXTRA_ENTRIES_MULTIPLIER: HighsInt = 2;
pub const K_L_FACTOR_EXTRA_ENTRIES_MULTIPLIER: HighsInt = 3;
pub const K_U_FACTOR_EXTRA_VECTORS: HighsInt = 1000;
pub const K_U_FACTOR_EXTRA_ENTRIES_MULTIPLIER: HighsInt = 3;
pub const K_PFF_PIVOT_ENTRIES: HighsInt = 1000;
pub const K_PF_VECTORS: HighsInt = 2000;
pub const K_PF_ENTRIES_MULTIPLIER: HighsInt = 4;
pub const K_NEW_LR_ROWS_EXTRA_NZ: HighsInt = 100;

/// `ReportLuOption`.
pub const K_REPORT_LU_JUST_L: HighsInt = 1;
pub const K_REPORT_LU_JUST_U: HighsInt = 2;
pub const K_REPORT_LU_BOTH: HighsInt = 3;
