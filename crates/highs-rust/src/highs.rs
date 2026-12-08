//! Port of `highs/Highs.h`: the `Highs` class (its members, constructor,
//! destructor and the inline methods of the header), the version functions
//! of `lp_data/Highs.cpp`, and placeholders for the member types of later
//! phases.
//!
//! The methods defined in `lp_data/Highs.cpp`, `lp_data/HighsInterface.cpp`
//! and `lp_data/HighsDeprecated.cpp` are in `lp_data::highs`,
//! `lp_data::highs_interface` and `lp_data::highs_deprecated`.
//!
//! # Form (PLAN.md §10)
//!
//! - Methods take `&self`/`&mut self` and return `HighsStatus` as in the
//!   original; out-parameters stay `&mut` arguments, so that behaviour maps
//!   one to one. Getters return references.
//! - A C++ pointer argument that may be null is an `Option` (`None` is
//!   `nullptr`); an array becomes a slice. Where the original reads more
//!   entries than the slice holds (undefined there), the port takes zero
//!   for the missing entries and notes it with `cxx::ub`.
//! - Option names and values and file names are `&str`; column, row and
//!   model names are bytes (`&[u8]`), as `HighsLp` stores them.
//! - The options, the callback and the timer are the shared handles that
//!   `HEkk` and `HighsLpSolverObject` hold (`Rc<RefCell<_>>`), so that a
//!   solver set up from this object sees the same instances, as the
//!   original's pointers do.
//! - `logHeader` prints the header once per process (a function-local
//!   `static std::atomic<bool>` in the original): `HEADER_LOGGED`.

use crate::lp_data::hconst::*;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_ranging::HighsRanging;
use crate::lp_data::highs_run_data::HighsRunData;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::{
    HighsBasis, HighsLinearObjective, HighsObjectiveSolution, HighsPresolveLog, HighsProfiling, HighsSimplexStats,
    HighsSolution, HotStart,
};
use crate::model::highs_model::HighsModel;
use crate::simplex::hekk::HEkk;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;
use std::cell::{Ref, RefCell};
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

pub use placeholders::{HighsIis, HighsIisInfo, HighsPostsolveStack, ICrashInfo, PresolveComponent, PresolveComponentData, PresolveComponentInfo};

// ---------------------------------------------------------------------------
// Version (lp_data/Highs.cpp; the values are those of the reference build's
// HConfig.h, checked through the oracle)

pub const HIGHS_VERSION_MAJOR: HighsInt = 1;
pub const HIGHS_VERSION_MINOR: HighsInt = 16;
pub const HIGHS_VERSION_PATCH: HighsInt = 1;
pub const HIGHS_GITHASH: &str = "ae2dc9ee98";

/// `highsVersion()`.
pub fn highs_version() -> &'static str {
    "1.16.1"
}

/// `highsVersionMajor()`.
pub fn highs_version_major() -> HighsInt {
    HIGHS_VERSION_MAJOR
}

/// `highsVersionMinor()`.
pub fn highs_version_minor() -> HighsInt {
    HIGHS_VERSION_MINOR
}

/// `highsVersionPatch()`.
pub fn highs_version_patch() -> HighsInt {
    HIGHS_VERSION_PATCH
}

/// `highsGithash()`.
pub fn highs_githash() -> &'static str {
    HIGHS_GITHASH
}

/// `highsCompilationDate()`.
pub fn highs_compilation_date() -> &'static str {
    "deprecated"
}

/// `HighsOptions::num_user_settable_options_`: the number of records before
/// the advanced ones (`initRecords` fixes it after `blend_multi_objectives`,
/// record 120 of `OPTION_RECORDS`).
pub const NUM_USER_SETTABLE_OPTIONS: HighsInt = 121;

/// The `static std::atomic<bool> header_logged` of `Highs::logHeader`: the
/// header is logged once per process.
pub static HEADER_LOGGED: AtomicBool = AtomicBool::new(false);

// ---------------------------------------------------------------------------
// Placeholders for member types of later phases. Each holds exactly the
// state that the methods ported so far read or reset; the phase that ports
// the type replaces it.

pub mod placeholders {
    use crate::lp_data::hconst::{HighsPostsolveStatus, HighsPresolveStatus, K_HIGHS_INF, K_IIS_STRATEGY_MIN};
    use crate::lp_data::highs_lp::HighsLp;
    use crate::lp_data::hstruct::{HighsBasis, HighsPresolveLog, HighsSolution};
    use crate::model::highs_model::HighsModel;
    use crate::util::highs_int::HighsInt;

    /// Placeholder (Phase 9) for `presolve::HighsPostsolveStack`: the two
    /// index vectors that `Highs::getPresolveOrig{Cols,Rows}Index` return.
    /// A default-constructed stack has them empty.
    #[derive(Clone, Debug, Default)]
    pub struct HighsPostsolveStack {
        pub orig_col_index: Vec<HighsInt>,
        pub orig_row_index: Vec<HighsInt>,
    }

    impl HighsPostsolveStack {
        /// `getOrigColIndex()`.
        pub fn get_orig_col_index(&self) -> &[HighsInt] {
            &self.orig_col_index
        }
        /// `getOrigRowIndex()`.
        pub fn get_orig_row_index(&self) -> &[HighsInt] {
            &self.orig_row_index
        }
    }

    /// Placeholder (Phase 9) for `PresolveComponentData`.
    #[derive(Clone, Debug, Default)]
    pub struct PresolveComponentData {
        /// `HighsComponentData::is_valid`.
        pub is_valid: bool,
        pub reduced_lp_: HighsLp,
        pub post_solve_stack: HighsPostsolveStack,
        pub recovered_solution_: HighsSolution,
        pub recovered_basis_: HighsBasis,
        pub presolve_log_: HighsPresolveLog,
    }

    impl PresolveComponentData {
        /// `clear()`.
        pub fn clear(&mut self) {
            self.is_valid = false;
            self.post_solve_stack = HighsPostsolveStack::default();
            self.reduced_lp_.clear();
            self.recovered_solution_.clear();
            self.recovered_basis_.clear();
        }
    }

    /// Placeholder (Phase 9) for `PresolveComponentInfo`.
    #[derive(Clone, Debug, Default)]
    pub struct PresolveComponentInfo {
        pub n_rows_removed: HighsInt,
        pub n_cols_removed: HighsInt,
        pub n_nnz_removed: HighsInt,
        pub presolve_time: f64,
        pub postsolve_time: f64,
    }

    /// Placeholder (Phase 9) for `PresolveComponent`: its data and statuses
    /// (the option and timer pointers are set by `init`, which is Phase 9).
    #[derive(Clone, Debug)]
    pub struct PresolveComponent {
        pub info_: PresolveComponentInfo,
        pub data_: PresolveComponentData,
        pub presolve_status_: HighsPresolveStatus,
        pub postsolve_status_: HighsPostsolveStatus,
    }

    impl Default for PresolveComponent {
        fn default() -> Self {
            PresolveComponent {
                info_: PresolveComponentInfo::default(),
                data_: PresolveComponentData::default(),
                presolve_status_: HighsPresolveStatus::NotPresolved,
                postsolve_status_: HighsPostsolveStatus::NotPresolved,
            }
        }
    }

    impl PresolveComponent {
        /// `clear()`.
        pub fn clear(&mut self) {
            self.data_.clear();
        }

        /// `getReducedProblem()`.
        pub fn get_reduced_problem(&mut self) -> &mut HighsLp {
            &mut self.data_.reduced_lp_
        }

        /// `getPresolveLog()`.
        pub fn get_presolve_log(&self) -> &HighsPresolveLog {
            &self.data_.presolve_log_
        }
    }

    /// Placeholder (Phase 9) for `ICrashIterationDetails`: only counted.
    #[derive(Clone, Debug, Default)]
    pub struct ICrashIterationDetails;

    /// Placeholder (Phase 9) for `ICrashInfo`. The original's scalars have
    /// no initialisers (indeterminate in a `Highs` object); here they are
    /// zero, as in zero-filled memory.
    #[derive(Clone, Debug, Default)]
    pub struct ICrashInfo {
        pub num_iterations: i32,
        pub final_lp_objective: f64,
        pub final_quadratic_objective: f64,
        pub final_residual_norm_2: f64,
        pub starting_weight: f64,
        pub final_weight: f64,
        pub details: Vec<ICrashIterationDetails>,
        pub x_values: Vec<f64>,
        pub total_time: f64,
    }

    /// `HighsIisInfo` (stage 8e ports its `update`).
    #[derive(Clone, Debug)]
    pub struct HighsIisInfo {
        pub num_lp_solved: HighsInt,
        pub sum_simplex_iteration_counts: HighsInt,
        pub min_simplex_iteration_count: HighsInt,
        pub max_simplex_iteration_count: HighsInt,
        pub sum_simplex_times: f64,
        pub min_simplex_time: f64,
        pub max_simplex_time: f64,
        pub iis_last_disptime: f64,
        pub iis_num_disp_lines: HighsInt,
    }

    impl Default for HighsIisInfo {
        fn default() -> Self {
            HighsIisInfo {
                num_lp_solved: 0,
                sum_simplex_iteration_counts: 0,
                min_simplex_iteration_count: 0,
                max_simplex_iteration_count: 0,
                sum_simplex_times: 0.0,
                min_simplex_time: 0.0,
                max_simplex_time: 0.0,
                iis_last_disptime: -K_HIGHS_INF,
                iis_num_disp_lines: 0,
            }
        }
    }

    impl HighsIisInfo {
        /// `clear()`.
        pub fn clear(&mut self) {
            *self = Self::default();
        }
    }

    /// Placeholder (stage 8e) for `HighsIis`: its data members, `clearData`
    /// and `clear`. `status_` has no initialiser in the original; it is zero
    /// here, as in zero-filled memory.
    #[derive(Clone, Debug)]
    pub struct HighsIis {
        pub valid_: bool,
        pub status_: HighsInt,
        pub strategy_: HighsInt,
        pub col_index_: Vec<HighsInt>,
        pub row_index_: Vec<HighsInt>,
        pub col_bound_: Vec<HighsInt>,
        pub row_bound_: Vec<HighsInt>,
        pub col_status_: Vec<HighsInt>,
        pub row_status_: Vec<HighsInt>,
        pub info_: HighsIisInfo,
        pub model_: HighsModel,
    }

    impl Default for HighsIis {
        fn default() -> Self {
            HighsIis {
                valid_: false,
                status_: 0,
                strategy_: K_IIS_STRATEGY_MIN as HighsInt,
                col_index_: Vec::new(),
                row_index_: Vec::new(),
                col_bound_: Vec::new(),
                row_bound_: Vec::new(),
                col_status_: Vec::new(),
                row_status_: Vec::new(),
                info_: HighsIisInfo::default(),
                model_: HighsModel::default(),
            }
        }
    }

    /// `kIisModelStatusUnknown`.
    pub const K_IIS_MODEL_STATUS_UNKNOWN: HighsInt = 0;

    impl HighsIis {
        /// `clearData()`.
        pub fn clear_data(&mut self) {
            self.valid_ = false;
            self.status_ = K_IIS_MODEL_STATUS_UNKNOWN;
            self.strategy_ = K_IIS_STRATEGY_MIN as HighsInt;
            self.col_index_.clear();
            self.row_index_.clear();
            self.col_bound_.clear();
            self.row_bound_.clear();
            self.col_status_.clear();
            self.row_status_.clear();
            self.model_.clear();
        }

        /// `clear()`.
        pub fn clear(&mut self) {
            self.clear_data();
            self.info_.clear();
        }
    }
}

// ---------------------------------------------------------------------------

/// `Highs`: the members in the original's order, with its defaults.
/// Members without an initialiser in the original start at zero.
pub struct Highs {
    pub(crate) solution_: HighsSolution,
    pub(crate) basis_: HighsBasis,
    pub(crate) icrash_info_: ICrashInfo,

    pub(crate) model_: HighsModel,
    pub(crate) multi_linear_objective_: Vec<HighsLinearObjective>,

    pub(crate) presolved_model_: HighsModel,
    pub(crate) timer_: Rc<RefCell<HighsTimer>>,

    pub(crate) callback_: Rc<RefCell<HighsCallback>>,
    pub(crate) options_: Rc<RefCell<HighsOptions>>,
    pub(crate) info_: HighsInfo,
    pub(crate) run_data_: HighsRunData,
    pub(crate) ranging_: HighsRanging,
    pub(crate) iis_: HighsIis,
    pub(crate) saved_objective_and_solution_: Vec<HighsObjectiveSolution>,

    pub(crate) model_presolve_status_: HighsPresolveStatus,
    pub(crate) model_status_: HighsModelStatus,

    pub(crate) standard_form_valid_: bool,
    pub(crate) standard_form_offset_: f64,
    pub(crate) standard_form_cost_: Vec<f64>,
    pub(crate) standard_form_rhs_: Vec<f64>,
    pub(crate) standard_form_matrix_: HighsSparseMatrix,

    pub(crate) ekk_instance_: HEkk,

    pub(crate) presolve_log_: HighsPresolveLog,

    /// `HighsProfiling* profiling_` (`None` is null).
    pub(crate) profiling_: Option<Rc<RefCell<HighsProfiling>>>,

    pub(crate) max_threads_: HighsInt,
    pub(crate) optimize_model_running_: bool,
    pub(crate) model_mods_applied_: bool,
    pub(crate) debug_optimize_call_num_: HighsInt,

    pub(crate) presolve_: PresolveComponent,
}

impl Default for Highs {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Highs {
    /// `virtual ~Highs() { this->closeLogFile(); }`.
    fn drop(&mut self) {
        self.close_log_file();
    }
}

impl Highs {
    /// `Highs() : callback_(this) {}`. The callback's back pointer is used
    /// only by `clearHighsCallbackInput` (the size of the input's
    /// `user_solution`): `setCallback` passes the column count instead
    /// (`HighsCallback::clear_for_num_col`).
    pub fn new() -> Self {
        Highs {
            solution_: HighsSolution::default(),
            basis_: HighsBasis::default(),
            icrash_info_: ICrashInfo::default(),
            model_: HighsModel::default(),
            multi_linear_objective_: Vec::new(),
            presolved_model_: HighsModel::default(),
            timer_: Rc::new(RefCell::new(HighsTimer::new())),
            callback_: Rc::new(RefCell::new(HighsCallback::new())),
            options_: Rc::new(RefCell::new(HighsOptions::new())),
            info_: HighsInfo::new(),
            run_data_: HighsRunData::new(),
            ranging_: HighsRanging::default(),
            iis_: HighsIis::default(),
            saved_objective_and_solution_: Vec::new(),
            model_presolve_status_: HighsPresolveStatus::NotPresolved,
            model_status_: HighsModelStatus::Notset,
            standard_form_valid_: false,
            standard_form_offset_: 0.0,
            standard_form_cost_: Vec::new(),
            standard_form_rhs_: Vec::new(),
            standard_form_matrix_: HighsSparseMatrix::new(),
            ekk_instance_: HEkk::new(),
            presolve_log_: HighsPresolveLog::default(),
            profiling_: None,
            max_threads_: 0,
            optimize_model_running_: false,
            model_mods_applied_: false,
            debug_optimize_call_num_: 0,
            presolve_: PresolveComponent::default(),
        }
    }

    // ----------------------------------------------------- inline methods

    /// `version()`.
    pub fn version(&self) -> String {
        highs_version().to_string()
    }

    /// `versionMajor()`.
    pub fn version_major(&self) -> HighsInt {
        highs_version_major()
    }

    /// `versionMinor()`.
    pub fn version_minor(&self) -> HighsInt {
        highs_version_minor()
    }

    /// `versionPatch()`.
    pub fn version_patch(&self) -> HighsInt {
        highs_version_patch()
    }

    /// `githash()`.
    pub fn githash(&self) -> String {
        highs_githash().to_string()
    }

    /// `getNumLinearObjectives()`.
    pub fn get_num_linear_objectives(&self) -> HighsInt {
        self.multi_linear_objective_.len() as HighsInt
    }

    /// `getLinearObjective(idx)`. The original only asserts the range.
    pub fn get_linear_objective(&self, idx: HighsInt) -> &HighsLinearObjective {
        &self.multi_linear_objective_[idx as usize]
    }

    /// `getOptions()`. The options are shared with a set-up solver, so this
    /// is a borrow of the shared cell.
    pub fn get_options(&self) -> Ref<'_, HighsOptions> {
        self.options_.borrow()
    }

    /// The shared options handle (what a solver object receives).
    pub fn options_handle(&self) -> Rc<RefCell<HighsOptions>> {
        self.options_.clone()
    }

    /// `getOptionValue(option, bool&)`.
    pub fn get_option_value_bool(&self, option: &str, value: &mut bool) -> HighsStatus {
        self.get_bool_option_values(option, Some(value), None)
    }

    /// `getOptionValue(option, HighsInt&)`.
    pub fn get_option_value_int(&self, option: &str, value: &mut HighsInt) -> HighsStatus {
        self.get_int_option_values(option, Some(value), None, None, None)
    }

    /// `getOptionValue(option, double&)`.
    pub fn get_option_value_double(&self, option: &str, value: &mut f64) -> HighsStatus {
        self.get_double_option_values(option, Some(value), None, None, None)
    }

    /// `getOptionValue(option, std::string&)`.
    pub fn get_option_value_string(&self, option: &str, value: &mut String) -> HighsStatus {
        self.get_string_option_values(option, Some(value), None)
    }

    /// `getNumOptions()`: `options_.num_user_settable_options_`.
    pub fn get_num_options(&self) -> HighsInt {
        NUM_USER_SETTABLE_OPTIONS
    }

    /// `getRunData()`.
    pub fn get_run_data(&self) -> &HighsRunData {
        &self.run_data_
    }

    /// `getInfo()`.
    pub fn get_info(&self) -> &HighsInfo {
        &self.info_
    }

    /// `getInfinity()`.
    pub fn get_infinity(&self) -> f64 {
        K_HIGHS_INF
    }

    /// `getSizeofHighsInt()`.
    pub fn get_sizeof_highs_int(&self) -> HighsInt {
        std::mem::size_of::<HighsInt>() as HighsInt
    }

    /// `getRunTime()`: `timer_.read()`.
    pub fn get_run_time(&self) -> f64 {
        self.timer_.borrow().read(0)
    }

    /// `getPresolvedLp()`.
    pub fn get_presolved_lp(&self) -> &HighsLp {
        &self.presolved_model_.lp_
    }

    /// `getPresolvedModel()`.
    pub fn get_presolved_model(&self) -> &HighsModel {
        &self.presolved_model_
    }

    /// `getPresolveLog()`.
    pub fn get_presolve_log(&self) -> &HighsPresolveLog {
        &self.presolve_log_
    }

    /// `getPresolveOrigColsIndex()`.
    pub fn get_presolve_orig_cols_index(&self) -> &[HighsInt] {
        self.presolve_.data_.post_solve_stack.get_orig_col_index()
    }

    /// `getPresolveOrigRowsIndex()`.
    pub fn get_presolve_orig_rows_index(&self) -> &[HighsInt] {
        self.presolve_.data_.post_solve_stack.get_orig_row_index()
    }

    /// `getLp()`.
    pub fn get_lp(&self) -> &HighsLp {
        &self.model_.lp_
    }

    /// `getModel()`.
    pub fn get_model(&self) -> &HighsModel {
        &self.model_
    }

    /// `getSolution()`.
    pub fn get_solution(&self) -> &HighsSolution {
        &self.solution_
    }

    /// `getIisLp()`.
    pub fn get_iis_lp(&self) -> &HighsLp {
        &self.iis_.model_.lp_
    }

    /// `zeroAllClocks()`.
    pub fn zero_all_clocks(&mut self) {
        self.timer_.borrow_mut().zero_all_clocks();
    }

    /// `getSavedMipSolutions()`.
    pub fn get_saved_mip_solutions(&self) -> &[HighsObjectiveSolution] {
        &self.saved_objective_and_solution_
    }

    /// `getICrashInfo()`.
    pub fn get_icrash_info(&self) -> &ICrashInfo {
        &self.icrash_info_
    }

    /// `getBasis()`.
    pub fn get_basis(&self) -> &HighsBasis {
        &self.basis_
    }

    /// `getModelStatus()`.
    pub fn get_model_status(&self) -> &HighsModelStatus {
        &self.model_status_
    }

    /// `getModelPresolveStatus()`.
    pub fn get_model_presolve_status(&self) -> &HighsPresolveStatus {
        &self.model_presolve_status_
    }

    /// `getObjectiveValue()`.
    pub fn get_objective_value(&self) -> f64 {
        self.info_.objective_function_value
    }

    /// `hasInvert()`.
    pub fn has_invert(&self) -> bool {
        self.ekk_instance_.status_.has_invert
    }

    /// `getNumCol()`.
    pub fn get_num_col(&self) -> HighsInt {
        self.model_.lp_.num_col_
    }

    /// `getNumRow()`.
    pub fn get_num_row(&self) -> HighsInt {
        self.model_.lp_.num_row_
    }

    /// `getNumNz()`.
    pub fn get_num_nz(&self) -> HighsInt {
        self.model_.lp_.num_nz()
    }

    /// `getHessianNumNz()`.
    pub fn get_hessian_num_nz(&self) -> HighsInt {
        self.model_.hessian_.num_nz()
    }

    /// `clearIntegrality()`.
    pub fn clear_integrality(&mut self) -> HighsStatus {
        self.model_.lp_.integrality_.clear();
        HighsStatus::Ok
    }

    /// `setMatrixFormat(desired_format)`.
    pub fn set_matrix_format(&mut self, desired_format: MatrixFormat) -> HighsStatus {
        self.model_.lp_.set_format(desired_format);
        HighsStatus::Ok
    }

    /// `addVar(lower = 0, upper = kHighsInf)`.
    pub fn add_var(&mut self, lower: f64, upper: f64) -> HighsStatus {
        self.add_vars(1, Some(&[lower]), Some(&[upper]))
    }

    /// `ensureColwise()`.
    pub fn ensure_colwise(&mut self) -> HighsStatus {
        self.model_.lp_.ensure_colwise();
        HighsStatus::Ok
    }

    /// `ensureRowwise()`.
    pub fn ensure_rowwise(&mut self) -> HighsStatus {
        self.model_.lp_.ensure_rowwise();
        HighsStatus::Ok
    }

    /// `deleteVars(from_var, to_var)`.
    pub fn delete_vars_by_range(&mut self, from_var: HighsInt, to_var: HighsInt) -> HighsStatus {
        self.delete_cols_by_range(from_var, to_var)
    }

    /// `deleteVars(num_set_entries, set)`.
    pub fn delete_vars_by_set(&mut self, num_set_entries: HighsInt, set: Option<&[HighsInt]>) -> HighsStatus {
        self.delete_cols_by_set(num_set_entries, set)
    }

    /// `deleteVars(mask)`.
    pub fn delete_vars_by_mask(&mut self, mask: Option<&mut [HighsInt]>) -> HighsStatus {
        self.delete_cols_by_mask(mask)
    }

    /// `getSimplexStats()`.
    pub fn get_simplex_stats(&self) -> &HighsSimplexStats {
        self.ekk_instance_.get_simplex_stats()
    }

    /// `reportSimplexStats(file)`.
    pub fn report_simplex_stats(&self, file: &crate::io::highs_io::LogStream) {
        self.ekk_instance_.report_simplex_stats(file, "");
    }

    /// `getDualEdgeWeights()`: `None` when the HEkk instance has no dual
    /// steepest edge weights.
    pub fn get_dual_edge_weights(&self) -> Option<&[f64]> {
        if self.ekk_instance_.status_.has_dual_steepest_edge_weights {
            Some(&self.ekk_instance_.dual_edge_weight_)
        } else {
            None
        }
    }

    /// `getBasicVariablesArray()`. The original asserts `has_invert`.
    pub fn get_basic_variables_array(&self) -> &[HighsInt] {
        &self.ekk_instance_.basis_.basic_index_
    }

    /// `getPrimalPhase1Dual()`.
    pub fn get_primal_phase1_dual(&self) -> &[f64] {
        &self.ekk_instance_.primal_phase1_dual_
    }

    /// `defineClock(name)`.
    pub fn define_clock(&mut self, name: &str) -> HighsInt {
        self.timer_.borrow_mut().clock_def(name)
    }

    /// `clearModelNames()`.
    pub fn clear_model_names(&mut self) -> HighsStatus {
        self.model_.lp_.col_names_.clear();
        self.model_.lp_.row_names_.clear();
        HighsStatus::Ok
    }

    /// `compilationDate()`.
    pub fn compilation_date(&self) -> String {
        "deprecated".to_string()
    }

    /// `getNumCols()` (deprecated).
    pub fn get_num_cols(&self) -> HighsInt {
        self.deprecation_message("getNumCols", "getNumCol");
        self.get_num_col()
    }

    /// `getNumRows()` (deprecated).
    pub fn get_num_rows(&self) -> HighsInt {
        self.deprecation_message("getNumRows", "getNumRow");
        self.get_num_row()
    }

    /// `getNumEntries()` (deprecated).
    pub fn get_num_entries(&self) -> HighsInt {
        self.deprecation_message("getNumEntries", "getNumNz");
        self.get_num_nz()
    }

    /// `getSimplexIterationCount()` (deprecated).
    pub fn get_simplex_iteration_count(&self) -> HighsInt {
        self.deprecation_message("getSimplexIterationCount", "None");
        self.info_.simplex_iteration_count
    }

    /// `getHotStart()`.
    pub fn get_hot_start(&self) -> &HotStart {
        &self.ekk_instance_.hot_start_
    }

    /// `setHotStart(hot_start)` (deprecated).
    pub fn set_hot_start(&mut self, _hot_start: &HotStart) -> HighsStatus {
        self.deprecation_message("setHotStart", "None");
        HighsStatus::Error
    }

    /// `freezeBasis(frozen_basis_id)` (deprecated).
    pub fn freeze_basis(&mut self, _frozen_basis_id: &mut HighsInt) -> HighsStatus {
        self.deprecation_message("freezeBasis", "None");
        HighsStatus::Error
    }

    /// `unfreezeBasis(frozen_basis_id)` (deprecated).
    pub fn unfreeze_basis(&mut self, _frozen_basis_id: HighsInt) -> HighsStatus {
        self.deprecation_message("unfreezeBasis", "None");
        HighsStatus::Error
    }

    /// `frozenBasisAllDataClear()` (deprecated).
    pub fn frozen_basis_all_data_clear(&mut self) -> HighsStatus {
        self.deprecation_message("frozenBasisAllDataClear", "None");
        HighsStatus::Error
    }

    /// `exactResizeModel()`.
    pub(crate) fn exact_resize_model(&mut self) {
        self.model_.lp_.exact_resize();
        self.model_.hessian_.exact_resize();
    }

    /// `clearRayRecords()`.
    pub(crate) fn clear_ray_records(&mut self) {
        self.ekk_instance_.clear_ray_records();
    }
}
