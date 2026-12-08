//! Port of `highs/lp_data/HConst.h`: constants and enums of HiGHS.
//!
//! Unscoped C++ enums (`enum X { ... }`) are integer constants in HiGHS and
//! stay `i32` constants here; `enum class` types become `#[repr]` Rust enums
//! with the same discriminants.

use crate::util::highs_int::HighsInt;

pub const K_HIGHS_COPYRIGHT_STATEMENT: &str = "Copyright (c) 2026 under MIT licence terms";
pub const K_HIGHS_SIZE_T_INF: usize = usize::MAX;
pub const K_HIGHS_I_INF: HighsInt = HighsInt::MAX;
pub const K_HIGHS_I_INF32: HighsInt = i32::MAX as HighsInt;
pub const K_HIGHS_INF: f64 = f64::INFINITY;
pub const K_HIGHS_UNDEFINED: f64 = K_HIGHS_INF;
pub const K_HIGHS_TINY: f64 = 1e-14;
pub const K_HIGHS_MACHEPS: f64 = f64::EPSILON; // std::ldexp(1, -52)
pub const K_HIGHS_INV_MACHEPS: f64 = 1.0 / K_HIGHS_MACHEPS;
pub const K_HIGHS_ZERO: f64 = 1e-50;
pub const K_HIGHS_OFF_STRING: &str = "off";
pub const K_HIGHS_CHOOSE_STRING: &str = "choose";
pub const K_HIGHS_ON_STRING: &str = "on";
pub const K_HIGHS_SPARSE_STRING: &str = "sparse";
pub const K_HIGHS_PARTIAL_STRING: &str = "partial";
pub const K_HIGHS_MAX_STRING_LENGTH: HighsInt = 512;
pub const K_SIMPLEX_CONCURRENCY_LIMIT: HighsInt = 8;
pub const K_RUNNING_AVERAGE_MULTIPLIER: f64 = 0.05;
pub const K_EXCESSIVELY_SMALL_OBJECTIVE_COEFFICIENT: f64 = 1e-4;
pub const K_EXCESSIVELY_LARGE_OBJECTIVE_COEFFICIENT: f64 = 1e6;
pub const K_EXCESSIVELY_SMALL_BOUND_VALUE: f64 = 1e-4;
pub const K_EXCESSIVELY_LARGE_BOUND_VALUE: f64 = 1e6;
pub const K_EXCESSIVELY_LARGE_INTEGER_BOUND_VALUE: f64 = 1e5;
pub const K_NO_THREAD_INSTANCE: HighsInt = -1;
pub const K_ALLOW_DEVELOPER_ASSERT: bool = false;
pub const K_EXTEND_INVERT_WHEN_ADDING_ROWS: bool = false;
pub const K_SIMPLEX_CALLBACK_FREQUENCY_DEFAULT: HighsInt = 100;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsLogType {
    Info = 1,
    Detailed,
    Verbose,
    Warning,
    Error,
}

// SimplexScaleStrategy
pub const K_SIMPLEX_SCALE_STRATEGY_MIN: i32 = 0;
pub const K_SIMPLEX_SCALE_STRATEGY_OFF: i32 = 0;
pub const K_SIMPLEX_SCALE_STRATEGY_CHOOSE: i32 = 1;
pub const K_SIMPLEX_SCALE_STRATEGY_EQUILIBRATION: i32 = 2;
pub const K_SIMPLEX_SCALE_STRATEGY_FORCED_EQUILIBRATION: i32 = 3;
pub const K_SIMPLEX_SCALE_STRATEGY_MAX_VALUE: i32 = 4;
pub const K_SIMPLEX_SCALE_STRATEGY_MAX_VALUE015: i32 = 4;
pub const K_SIMPLEX_SCALE_STRATEGY_MAX_VALUE0157: i32 = 4;
pub const K_SIMPLEX_SCALE_STRATEGY_MAX: i32 = 4;

// HighsDebugLevel
pub const K_HIGHS_DEBUG_LEVEL_NONE: i32 = 0;
pub const K_HIGHS_DEBUG_LEVEL_CHEAP: i32 = 1;
pub const K_HIGHS_DEBUG_LEVEL_COSTLY: i32 = 2;
pub const K_HIGHS_DEBUG_LEVEL_EXPENSIVE: i32 = 3;
pub const K_HIGHS_DEBUG_LEVEL_MIN: i32 = 0;
pub const K_HIGHS_DEBUG_LEVEL_MAX: i32 = 3;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsDebugStatus {
    NotChecked = -1,
    Ok = 0,
    SmallError,
    Warning,
    LargeError,
    Error,
    ExcessiveError,
    LogicalError,
}

// HighsAnalysisLevel
pub const K_HIGHS_ANALYSIS_LEVEL_NONE: i32 = 0;
pub const K_HIGHS_ANALYSIS_LEVEL_MODEL_DATA: i32 = 1;
pub const K_HIGHS_ANALYSIS_LEVEL_SOLVER_SUMMARY_DATA: i32 = 2;
pub const K_HIGHS_ANALYSIS_LEVEL_SOLVER_RUNTIME_DATA: i32 = 4;
pub const K_HIGHS_ANALYSIS_LEVEL_SOLVER_TIME: i32 = 8;
pub const K_HIGHS_ANALYSIS_LEVEL_NLA_DATA: i32 = 16;
pub const K_HIGHS_ANALYSIS_LEVEL_NLA_TIME: i32 = 32;
pub const K_HIGHS_ANALYSIS_LEVEL_MIP_DATA: i32 = 64;
pub const K_HIGHS_ANALYSIS_LEVEL_MIP_TIME: i32 = 128;
pub const K_HIGHS_ANALYSIS_LEVEL_PRESOLVE_TIME: i32 = 256;
pub const K_HIGHS_ANALYSIS_LEVEL_MIN: i32 = 0;
pub const K_HIGHS_ANALYSIS_LEVEL_MAX: i32 = 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum HighsVarType {
    #[default]
    Continuous = 0,
    Integer = 1,
    SemiContinuous = 2,
    SemiInteger = 3,
    ImplicitInteger = 4,
}

impl HighsVarType {
    /// `static_cast<HighsVarType>(u8)`.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Continuous,
            1 => Self::Integer,
            2 => Self::SemiContinuous,
            3 => Self::SemiInteger,
            4 => Self::ImplicitInteger,
            _ => panic!("invalid HighsVarType {v}"),
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsOptionType {
    Bool = 0,
    Int,
    Double,
    String,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsInfoType {
    Int64 = -1,
    Int = 1,
    Double,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsRunDataType {
    Int64 = -1,
    Int = 1,
    Double,
}

// OptionOffChooseOn
pub const K_HIGHS_OPTION_OFF: i32 = -1;
pub const K_HIGHS_OPTION_CHOOSE: i32 = 0;
pub const K_HIGHS_OPTION_ON: i32 = 1;

// IpxDualizeStrategy
pub const K_IPX_DUALIZE_STRATEGY_OFF: i32 = -1;
pub const K_IPX_DUALIZE_STRATEGY_CHOOSE: i32 = 0;
pub const K_IPX_DUALIZE_STRATEGY_ON: i32 = 1;
pub const K_IPX_DUALIZE_STRATEGY_LUKAS: i32 = 2;
pub const K_IPX_DUALIZE_STRATEGY_FILIPPO: i32 = 3;
pub const K_IPX_DUALIZE_STRATEGY_MIN: i32 = -1;
pub const K_IPX_DUALIZE_STRATEGY_MAX: i32 = 3;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ObjSense {
    #[default]
    Minimize = 1,
    Maximize = -1,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum MatrixFormat {
    #[default]
    Colwise = 1,
    Rowwise,
    RowwisePartitioned,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum HessianFormat {
    #[default]
    Triangular = 1,
    Square,
}

// SolutionStatus
pub const K_SOLUTION_STATUS_NONE: i32 = 0;
pub const K_SOLUTION_STATUS_INFEASIBLE: i32 = 1;
pub const K_SOLUTION_STATUS_FEASIBLE: i32 = 2;
pub const K_SOLUTION_STATUS_MIN: i32 = 0;
pub const K_SOLUTION_STATUS_MAX: i32 = 2;

// BasisValidity
pub const K_BASIS_VALIDITY_INVALID: i32 = 0;
pub const K_BASIS_VALIDITY_VALID: i32 = 1;
pub const K_BASIS_VALIDITY_MIN: i32 = 0;
pub const K_BASIS_VALIDITY_MAX: i32 = 1;

// CentringStatus
pub const K_CENTRING_STATUS_NONE: i32 = 0;
pub const K_CENTRING_STATUS_FAILED: i32 = 1;
pub const K_CENTRING_STATUS_SUCCESS: i32 = 2;
pub const K_CENTRING_STATUS_MIN: i32 = 0;
pub const K_CENTRING_STATUS_MAX: i32 = 2;

pub const K_HIGHS_BASIS_FILE_V1: &str = "v1";
pub const K_HIGHS_BASIS_FILE_V2: &str = "v2";

// SolutionStyle
pub const K_SOLUTION_STYLE_OLD_RAW: i32 = -1;
pub const K_SOLUTION_STYLE_RAW: i32 = 0;
pub const K_SOLUTION_STYLE_PRETTY: i32 = 1;
pub const K_SOLUTION_STYLE_GLPSOL_RAW: i32 = 2;
pub const K_SOLUTION_STYLE_GLPSOL_PRETTY: i32 = 3;
pub const K_SOLUTION_STYLE_SPARSE: i32 = 4;
pub const K_SOLUTION_STYLE_PARTIAL: i32 = 5;
pub const K_SOLUTION_STYLE_MIN: i32 = -1;
pub const K_SOLUTION_STYLE_MAX: i32 = 5;

// GlpsolCostRowLocation
pub const K_GLPSOL_COST_ROW_LOCATION_LAST: i32 = -2;
pub const K_GLPSOL_COST_ROW_LOCATION_NONE: i32 = -1;
pub const K_GLPSOL_COST_ROW_LOCATION_NONE_IF_EMPTY: i32 = 0;
pub const K_GLPSOL_COST_ROW_LOCATION_MIN: i32 = -2;

pub const K_HIGHS_FILENAME_DEFAULT: &str = "";
pub const K_HIGHS_MINIMAL_COL_NAME_PREFIX: &str = "c";
pub const K_HIGHS_MINIMALROW_NAME_PREFIX: &str = "r";
pub const K_HIGHS_UNIQUE_COL_NAME_PREFIX: &str = "c_ekk";
pub const K_HIGHS_UNIQUEROW_NAME_PREFIX: &str = "r_ekk";

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsPresolveStatus {
    NotPresolved = -1,
    NotReduced = 0,
    Infeasible,
    UnboundedOrInfeasible,
    Reduced,
    ReducedToEmpty,
    Timeout,
    NullError,
    OptionsError,
    NotSet,
    OutOfMemory,
    Exception,
    MatrixValueError,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsPostsolveStatus {
    NotPresolved = -1,
    NoPrimalSolutionError = 0,
    SolutionRecovered,
    BasisError,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum HighsModelStatus {
    #[default]
    Notset = 0,
    LoadError,
    ModelError,
    PresolveError,
    SolveError,
    PostsolveError,
    ModelEmpty,
    Optimal,
    Infeasible,
    UnboundedOrInfeasible,
    Unbounded,
    ObjectiveBound,
    ObjectiveTarget,
    TimeLimit,
    IterationLimit,
    Unknown,
    SolutionLimit,
    Interrupt,
    MemoryLimit,
    HighsInterrupt,
}

impl HighsModelStatus {
    pub const MIN: HighsModelStatus = HighsModelStatus::Notset;
    pub const MAX: HighsModelStatus = HighsModelStatus::HighsInterrupt;
}

// HighsCallbackType
pub const K_CALLBACK_MIN: i32 = 0;
pub const K_CALLBACK_LOGGING: i32 = 0;
pub const K_CALLBACK_SIMPLEX_INTERRUPT: i32 = 1;
pub const K_CALLBACK_IPM_INTERRUPT: i32 = 2;
pub const K_CALLBACK_MIP_SOLUTION: i32 = 3;
pub const K_CALLBACK_MIP_IMPROVING_SOLUTION: i32 = 4;
pub const K_CALLBACK_MIP_LOGGING: i32 = 5;
pub const K_CALLBACK_MIP_INTERRUPT: i32 = 6;
pub const K_CALLBACK_MIP_GET_CUT_POOL: i32 = 7;
pub const K_CALLBACK_MIP_DEFINE_LAZY_CONSTRAINTS: i32 = 8;
pub const K_CALLBACK_MIP_USER_SOLUTION: i32 = 9;
pub const K_CALLBACK_QP_FIRST_FEASIBLE_POINT: i32 = 10;
pub const K_CALLBACK_QP_INTERRUPT: i32 = 11;
pub const K_CALLBACK_PDLP_INTERRUPT: i32 = 12;
pub const K_CALLBACK_MAX: i32 = 12;
pub const K_NUM_CALLBACK_TYPE: i32 = 13;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum HighsBasisStatus {
    #[default]
    Lower = 0,
    Basic,
    Upper,
    Zero,
    Nonbasic,
}

// PresolveMode
pub const K_PRESOLVE_MODE_MIN: u8 = 0;
pub const K_PRESOLVE_MODE_DEFAULT: u8 = 0;
pub const K_PRESOLVE_MODE_INITIAL_SWEEP: u8 = 1;
pub const K_PRESOLVE_MODE_LIGHT: u8 = 2;
pub const K_PRESOLVE_MODE_FULL: u8 = 3;
pub const K_PRESOLVE_MODE_MAX: u8 = 3;

// PresolveRuleType
pub const K_PRESOLVE_RULE_ILLEGAL: i32 = -1;
pub const K_PRESOLVE_RULE_MIN: i32 = 0;
pub const K_PRESOLVE_RULE_EMPTY_ROW: i32 = 0;
pub const K_PRESOLVE_RULE_SINGLETON_ROW: i32 = 1;
pub const K_PRESOLVE_RULE_REDUNDANT_ROW: i32 = 2;
pub const K_PRESOLVE_RULE_EMPTY_COL: i32 = 3;
pub const K_PRESOLVE_RULE_FIXED_COL: i32 = 4;
pub const K_PRESOLVE_RULE_DOMINATED_COL: i32 = 5;
pub const K_PRESOLVE_RULE_FORCING_ROW: i32 = 6;
pub const K_PRESOLVE_RULE_FORCING_COL: i32 = 7;
pub const K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION: i32 = 8;
pub const K_PRESOLVE_RULE_DOUBLETON_EQUATION: i32 = 9;
pub const K_PRESOLVE_RULE_DEPENDENT_EQUATIONS: i32 = 10;
pub const K_PRESOLVE_RULE_DEPENDENT_FREE_COLS: i32 = 11;
pub const K_PRESOLVE_RULE_AGGREGATOR: i32 = 12;
pub const K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS: i32 = 13;
pub const K_PRESOLVE_RULE_SPARSIFY: i32 = 14;
pub const K_PRESOLVE_RULE_PROBING: i32 = 15;
pub const K_PRESOLVE_RULE_ENUMERATION: i32 = 16;
pub const K_PRESOLVE_RULE_DUAL_FIXING: i32 = 17;
pub const K_PRESOLVE_RULE_ZERO_COST_SINGLETON: i32 = 18;
pub const K_PRESOLVE_RULE_COL_STUFFING: i32 = 19;
pub const K_PRESOLVE_RULE_DUAL_FIX_PROBING: i32 = 20;
pub const K_PRESOLVE_RULE_INITIAL_SWEEP: i32 = 21;
pub const K_PRESOLVE_RULE_FOURIER_MOTZKIN: i32 = 22;
pub const K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL: i32 = 23;
pub const K_PRESOLVE_RULE_MAX: i32 = 23;
pub const K_PRESOLVE_RULE_LAST_ALLOW_OFF: i32 = 23;
pub const K_PRESOLVE_RULE_COUNT: i32 = 24;

// IisStrategy
pub const K_IIS_STRATEGY_MIN: i32 = 0;
pub const K_IIS_STRATEGY_LIGHT: i32 = 0;
pub const K_IIS_STRATEGY_FROM_RAY: i32 = 1;
pub const K_IIS_STRATEGY_FROM_LP: i32 = 2;
pub const K_IIS_STRATEGY_IRREDUCIBLE: i32 = 4;
pub const K_IIS_STRATEGY_COL_PRIORITY: i32 = 8;
pub const K_IIS_STRATEGY_RELAXATION: i32 = 16;
pub const K_IIS_STRATEGY_DEFAULT: i32 = 0;
pub const K_IIS_STRATEGY_MAX: i32 = 1 + 2 + 4 + 8 + 16;

// IisStatus
pub const K_IIS_STATUS_MIN: i32 = -1;
pub const K_IIS_STATUS_NOT_IN_CONFLICT: i32 = -1;
pub const K_IIS_STATUS_MAYBE_IN_CONFLICT: i32 = 0;
pub const K_IIS_STATUS_IN_CONFLICT: i32 = 1;
pub const K_IIS_STATUS_MAX: i32 = 1;

// HessianOracleCallType
pub const K_HESSIAN_ORACLE_CALL_TYPE_MIN: i32 = 0;
pub const K_HESSIAN_ORACLE_CALL_TYPE_ENTRY: i32 = 0;
pub const K_HESSIAN_ORACLE_CALL_TYPE_COLUMN: i32 = 1;
pub const K_HESSIAN_ORACLE_CALL_TYPE_PRODUCT: i32 = 2;
pub const K_HESSIAN_ORACLE_CALL_TYPE_MAX: i32 = 2;

// MipChooseSubMipRecord
pub const K_MIP_RECORD: i32 = -1;
pub const K_CHOOSE_RECORD: i32 = 0;
pub const K_SUB_MIP_RECORD: i32 = 1;

// PresolveSolvePostsolveIndex
pub const K_PRESOLVE_TIME: i32 = 0;
pub const K_SOLVE_TIME: i32 = 1;
pub const K_POSTSOLVE_TIME: i32 = 2;
pub const K_TO_PRESOLVE_SOLVE_POSTSOLVE: i32 = 3;

// SubSolverIndex
pub const K_FROM_SUB_SOLVER: i32 = 3;
pub const K_SUB_SOLVER_MIP: i32 = 3;
pub const K_SUB_SOLVER_DU_SIMPLEX_BASIS: i32 = 4;
pub const K_SUB_SOLVER_DU_SIMPLEX_NO_BASIS: i32 = 5;
pub const K_SUB_SOLVER_PR_SIMPLEX_BASIS: i32 = 6;
pub const K_SUB_SOLVER_PR_SIMPLEX_NO_BASIS: i32 = 7;
pub const K_SUB_SOLVER_HIPO: i32 = 8;
pub const K_SUB_SOLVER_IPX: i32 = 9;
pub const K_SUB_SOLVER_HIPO_AC: i32 = 10;
pub const K_SUB_SOLVER_IPX_AC: i32 = 11;
pub const K_SUB_SOLVER_PDLP: i32 = 12;
pub const K_SUB_SOLVER_QP_ASM: i32 = 13;
pub const K_SUB_SOLVER_SUB_MIP: i32 = 14;
pub const K_LAST_SUB_SOLVER: i32 = 14;
pub const K_TO_SUB_SOLVER: i32 = 15;

pub const K_MINIMUM_KKT_TOLERANCE: f64 = 1e-10;
pub const K_DEFAULT_KKT_TOLERANCE: f64 = 1e-7;
pub const K_MINIMUM_MIP_TOLERANCE: f64 = 1e-10;
pub const K_DEFAULT_MIP_TOLERANCE: f64 = 1e-6;
pub const K_MINIMUM_IPM_TOLERANCE: f64 = 1e-12;
pub const K_DEFAULT_IPM_TOLERANCE: f64 = 1e-1 * K_DEFAULT_KKT_TOLERANCE;
pub const K_HESSIAN_REGULARIZATION_VALUE: f64 = 1e-7;
pub const K_DEFAULT_ALLOWED_MATRIX_POW2_SCALE: HighsInt = 20;
pub const K_MAX_ALLOWED_MATRIX_POW2_SCALE: HighsInt = 30;
pub const K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE: f64 = K_HIGHS_INF;
pub const K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT: HighsInt = -1;
pub const K_HIGHS_ILLEGAL_RESIDUAL_MEASURE: f64 = K_HIGHS_INF;
pub const K_HIGHS_ILLEGAL_RESIDUAL_COUNT: HighsInt = -1;
pub const K_HIGHS_ILLEGAL_ERROR_VALUE: f64 = K_HIGHS_INF;
pub const K_HIGHS_ILLEGAL_ERROR_INDEX: HighsInt = -1;
pub const K_HIGHS_ILLEGAL_COMPLEMENTARITY_VIOLATION: f64 = K_HIGHS_INF;
pub const K_HIGHS_ILLEGAL_COMPLEMENTARITY_COUNT: HighsInt = -1;
pub const K_HIGHS_ILLEGAL_DOUBLE_MEASURE: f64 = -K_HIGHS_INF;
pub const K_HIGHS_ILLEGAL_INT_MEASURE: HighsInt = -1;
pub const K_SQUARE_HESSIAN_ASYMMETRY_TOLERANCE: f64 = 1e-10;
pub const K_MAX_SEMI_VARIABLE_UPPER: f64 = 1e5;
pub const K_EXCESSIVE_PRIMAL_VALUE: f64 = 1e25;
pub const K_MODEL_VALUE_TO_STRING_TOLERANCE: f64 = 1e-15;
pub const K_RANGING_VALUE_TO_STRING_TOLERANCE: f64 = 1e-13;
pub const K_HIGHS_SOLUTION_VALUE_TO_STRING_TOLERANCE: f64 = 1e-13;
pub const K_GLPSOL_SOLUTION_VALUE_TO_STRING_TOLERANCE: f64 = 1e-12;
pub const K_NO_LINK: HighsInt = -1;

pub const K_PIVOT_ILLEGAL: i8 = -1;
pub const K_PIVOT_LOGICAL: i8 = 0;
pub const K_PIVOT_UNIT: i8 = 1;
pub const K_PIVOT_ROW_SINGLETON: i8 = 2;
pub const K_PIVOT_COL_SINGLETON: i8 = 3;
pub const K_PIVOT_MARKOWITZ: i8 = 4;

// ConstraintType
pub const EQ: i32 = 0;
pub const LEQ: i32 = 1;
pub const GEQ: i32 = 2;
pub const BOUND: i32 = 3;
pub const FREE: i32 = 4;

// PdlpFeaturesOff
pub const K_PDLP_ALL_FEATURES_ON: i32 = 0;
pub const K_PDLP_SCALING_OFF: i32 = 1;
pub const K_PDLP_RESTART_OFF: i32 = 2;
pub const K_PDLP_ADAPTIVE_STEP_SIZE_OFF: i32 = 4;
pub const K_PDLP_ALL_FEATURES_OFF: i32 = 7;

// PdlpScalingBit
pub const K_PDLP_SCALING_MIN: i32 = 0;
pub const K_PDLP_SCALING_RUIZ: i32 = 1;
pub const K_PDLP_SCALING_L2: i32 = 2;
pub const K_PDLP_SCALING_PC: i32 = 4;
pub const K_PDLP_SCALING_MAX: i32 = 7;

// PdlpStepSizeStrategy
pub const K_PDLP_STEP_SIZE_STRATEGY_FIXED: i32 = 0;
pub const K_PDLP_STEP_SIZE_STRATEGY_MIN: i32 = 0;
pub const K_PDLP_STEP_SIZE_STRATEGY_ADAPTIVE: i32 = 1;
pub const K_PDLP_STEP_SIZE_STRATEGY_MALITSKY_POCK: i32 = 2;
pub const K_PDLP_STEP_SIZE_STRATEGY_PID: i32 = 3;
pub const K_PDLP_STEP_SIZE_STRATEGY_MAX: i32 = 3;

// PdlpRestartStrategy
pub const K_PDLP_RESTART_STRATEGY_OFF: i32 = 0;
pub const K_PDLP_RESTART_STRATEGY_MIN: i32 = 0;
pub const K_PDLP_RESTART_STRATEGY_FIXED: i32 = 1;
pub const K_PDLP_RESTART_STRATEGY_ADAPTIVE: i32 = 2;
pub const K_PDLP_RESTART_STRATEGY_HALPERN: i32 = 3;
pub const K_PDLP_RESTART_STRATEGY_MAX: i32 = 3;

/// `hipo::ParallelTechnique`.
pub mod hipo {
    pub const K_MIN: i32 = 0;
    pub const K_ANALYSE: i32 = 0;
    pub const K_ORDER_NE: i32 = 1;
    pub const K_ORDER_AS: i32 = 2;
    pub const K_NE_STRUCT: i32 = 3;
    pub const K_NE_VALUES: i32 = 4;
    pub const K_TREE: i32 = 5;
    pub const K_NODE: i32 = 6;
    pub const K_FORWARD_SOLVE: i32 = 7;
    pub const K_DIAGONAL_SOLVE: i32 = 8;
    pub const K_BACKWARD_SOLVE: i32 = 9;
    pub const K_COUNT: i32 = 10;
    pub const K_MAX_SUM: i32 = (1 << K_COUNT) - 1;
}
