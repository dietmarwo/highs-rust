//! Port of `highs/lp_data/Highs.cpp`, in the order of the file.
//!
//! - Stage 8b: the methods of the `Highs` class that do not solve
//!   (construction and clearing, options, info and run data, passing a
//!   model, names, files, getters, status strings, the state helpers).
//! - Stage 8c: `presolve`, `run` and the optimisation family
//!   (`optimizeHighs`, `optimizeModel`, `calledOptimizeModel` and its
//!   phases, `optimizeModelLp` with `lpSetup` to `lpReportTimes`), the
//!   callbacks, `getDualObjectiveValue`, `postsolve`, `runPresolve`,
//!   `runPostsolve`, `completeSolutionFromDiscreteAssignment`,
//!   `callSolveLp`/`Mip`/`Qp`, `callRunPostsolve`,
//!   `returnFromOptimizeModel`, `reportSolvedLpQpStats`, the thread
//!   scheduler and profiling methods. The calls into later phases are
//!   `cxx::ub::not_ported` stubs followed by an error return: the remaining
//!   presolve and postsolve rules (Phase 9), ICrash crossover (10), the MIP
//!   solver (11, through `solveMip`), the QP solvers (12 and 14, through
//!   `solveQp`), a scheduler of more than one thread and the extras library
//!   (15), and `setCallback` with a C callback (the C API, Phase 15).
//! - Exceptions: `optimizeModelTryCatch` documents what its `catch` arms
//!   do; the port's code throws nothing.
//! - `HighsUndoStack` for options is `OptionsUndo`; the original's
//!   destructor reset is an explicit `reset` where its stack goes out of
//!   scope.
//!
//! - Stage 8d: the model-change API (`addCol`/`addCols`/`addVars`,
//!   `addRow`/`addRows`, the objective sense and offset, integrality,
//!   costs, column and row bounds, `changeCoeff`, `getCols`, `getRows`,
//!   `getCoeff`, `deleteCols`, `deleteRows`, `scaleCol`, `scaleRow`). C++
//!   overloads are `_by_range` (from, to), `_by_set` and `_by_mask`. The
//!   getters' output pointers are one `GetOut`. Arrays the original reads
//!   past their end (a count above a slice's length, a mask shorter than
//!   the dimension) are read as zero and noted (`cxx::ub`).
//!
//! - Stage 8e: the basis and analysis API (`getStandardFormLp`,
//!   `getFixedLp`, the rays, `getRanging`, `feasibilityRelaxation`,
//!   `getIllConditioning`, `getObjectiveBoundScaling`, `getIis`,
//!   `getBasicVariables`, the basis inverse rows and columns, the basis
//!   solves, the reduced rows and columns, `getKappa`), `writeIisModel`,
//!   `putIterate`, `getIterate` and `crossover` (its checks; the IPX call is
//!   a Phase 10 stub). Output arrays are `Option<&mut [T]>` (`None` is a
//!   null pointer); where the original writes or reads more entries than a
//!   slice holds, the port notes it (`cxx::ub`).
//!
//! See `crate::highs` for the conventions (null pointers, names, file
//! names, shared handles).

use crate::cxx::printf::Arg;
use crate::cxx::ub;
use crate::highs::{Highs, HEADER_LOGGED};
use crate::io::filereader::{extract_model_name, interpret_filereader_retcode, Filereader, FilereaderRetcode};
use crate::io::highs_io::{
    get_filename_ext, highs_bool_to_string, highs_fprintf_string, highs_log_dev, highs_log_header, highs_log_user,
    HighsFileType, LogStream,
};
use crate::io::load_options::{load_options_from_file, HighsLoadOptionsStatus};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_info::{get_local_info_type, get_local_info_value_double, get_local_info_value_int, write_info_to_file, InfoStatus};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::{
    analyse_lp, assess_lp, assess_lp_primal_solution, calculate_col_duals_quad, calculate_row_values_quad_solution,
    get_index_from_name, highs_var_type_int_to_string, read_basis_file, read_solution_file, remove_rows_of_count_one,
    report_lp, write_basis_file,
};
use crate::lp_data::highs_model_utils::{
    get_file_type, normalise_names, util_basis_status_to_string, util_basis_validity_to_string, util_model_status_to_string,
    util_presolve_rule_type_to_string, util_solution_status_to_string, write_solution_file,
};
use crate::lp_data::highs_options::{
    get_local_option_type, get_local_option_values, highs_open_log_file, pass_local_options, reset_local_options,
    set_local_option_value_bool, set_local_option_value_double, set_local_option_value_int, set_local_option_value_string,
    write_options_to_file, HighsOptions, OptionStatus, OptionValues, NUM_OPTIONS, OPTION_RECORDS,
};
use crate::lp_data::highs_ranging::write_ranging_file;
use crate::lp_data::highs_run_data::{
    get_local_run_data_type, get_local_run_data_value_double, get_local_run_data_value_int, write_run_data_to_file,
    RunDataStatus,
};
use crate::lp_data::highs_solution::{assess_user_col_values, assign_user_col_values, form_simplex_lp_basis_and_factor, is_basis_consistent, is_basis_right_size};
use crate::lp_data::highs_solution_debug::debug_highs_basis_consistent;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::lp_data::hstruct::{HighsBasis, HighsLinearObjective, HighsProfiling, HighsSolution};
use crate::model::highs_hessian::HighsHessian;
use crate::model::highs_hessian_utils::{assess_hessian, complete_hessian, report_hessian};
use crate::model::highs_model::HighsModel;
use crate::simplex::simplex_const::LpAction;
use crate::lp_data::hstruct::HighsHessianFunctionType;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_matrix_pic::{write_hessian_pic_to_file, write_lp_matrix_pic_to_file};
use crate::cxx;
use crate::cxx::cast::f64_to_highs_int;
use crate::io::highs_io::{HighsCallbackLogOutput, UserCallback, K_HIGHS_LOG_DEV_LEVEL_VERBOSE};
use crate::lp_data::highs_callback::{HighsCallbackFunctionType, HighsCallbackInput, HighsCallbackOutput};
use crate::lp_data::highs_callback_struct::HighsCCallbackType;
use crate::lp_data::highs_lp_utils::{
    assess_col_primal_solution, assess_semi_variables, clean_bounds, relax_semi_variables,
    report_presolve_reductions,
};
use crate::lp_data::highs_mip_solver_object::HighsMipSolverObject;
use crate::lp_data::highs_model_utils::{highs_status_from_highs_model_status, util_postsolve_status_to_string};
use crate::lp_data::highs_options::{
    check_options, may_require_basis_postsolve, solver_valid_for_lp, solver_valid_for_mip, solver_valid_for_qp, use_ipm,
    warn_solver_invalid, K_PDLP_STRING, K_SIMPLEX_STRING,
};
use crate::lp_data::highs_qp_solver_object::HighsQpSolverObject;
use crate::lp_data::highs_solution::{
    compute_dual_objective_value_model, compute_objective_value, get_kkt_failures, is_col_dual_solution_right_size,
    is_row_dual_solution_right_size, refine_basis,
};
use crate::lp_data::highs_solution_debug::{
    debug_basis_right_size, debug_dual_solution_right_size, debug_highs_solution, debug_highs_solution_with_status,
    debug_primal_solution_right_size,
};
use crate::lp_data::highs_info_debug::debug_info;
use crate::lp_data::highs_solve::{assess_excessive_objective_bound_scaling, solve_lp, solve_mip_with_context, solve_qp};
use crate::lp_data::hstruct::HighsUserScaleData;

// Stage 8e
use crate::lp_data::highs_iis::HighsIis;
use crate::lp_data::highs_lp_utils::initialise_user_scale_data;
use crate::lp_data::highs_ranging::HighsRanging;
use crate::lp_data::hstruct::HighsIllConditioning;
use crate::simplex::simplex_const::K_NO_RAY_INDEX;
use crate::util::hvector::HVector;
use crate::model::highs_hessian_utils::ok_hessian_diagonal;
use crate::parallel;
use crate::simplex::simplex_const::{K_SIMPLEX_STRATEGY_CHOOSE, K_SIMPLEX_STRATEGY_DUAL, K_SIMPLEX_STRATEGY_PRIMAL};
use crate::util::highs_utils::fractionality;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;

// Stage 8d
pub use crate::lp_data::highs_interface::GetOut;
use crate::lp_data::highs_interface::user_data_is_null;
use crate::util::highs_sort::{sort_set_data, sort_set_data_var_type};
use crate::util::highs_utils::{
    create_interval, create_mask, create_set, HighsIndexCollection, K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_ORDER,
    K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_SIZE,
};

#[cfg(not(feature = "highsint64"))]
use crate::lp_data::highs_info::get_local_info_value_int64;
#[cfg(not(feature = "highsint64"))]
use crate::lp_data::highs_run_data::get_local_run_data_value_int64;

/// `%d` of an `int(...)` cast.
fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `%` HIGHSINT_FORMAT of a `HighsInt`.
fn hi(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i64)
}

fn s(v: &str) -> Arg<'_> {
    Arg::S(v.as_bytes())
}

/// A format with `%{H}` replaced by the `HighsInt` conversion.
fn hf(fmt: &str) -> String {
    fmt.replace("{H}", HIGHSINT_FORMAT)
}

/// `n` entries of an array the original reads through a pointer: copied
/// from `v`; entries past the end of the slice (undefined in the original)
/// are zero, noted with `what`.
pub(crate) fn read_array<T: Copy + Default>(v: Option<&[T]>, n: usize, what: &'static str) -> Vec<T> {
    let v = v.unwrap_or(&[]);
    if v.len() < n {
        ub::note(what);
        let mut out = v.to_vec();
        out.resize(n, T::default());
        return out;
    }
    v[..n].to_vec()
}

/// Writes `src` into the caller's array `out`, as the original writes
/// `src.len()` entries through a pointer: entries past the end of `out`
/// are noted with `what` (stage 8e).
pub(crate) fn put_all<T: Copy>(out: &mut [T], src: &[T], what: &'static str) {
    if out.len() < src.len() {
        ub::note(what);
    }
    let k = out.len().min(src.len());
    out[..k].copy_from_slice(&src[..k]);
}

/// Writes `v` at `i` of the caller's array `out`; past its end, a note.
pub(crate) fn put<T: Copy>(out: &mut [T], i: usize, v: T, what: &'static str) {
    match out.get_mut(i) {
        Some(x) => *x = v,
        None => ub::note(what),
    }
}

/// Whether a BTRAN of the unit vector `e_row` into a caller's `HVector`
/// (`getDualRaySparse`, `getBasisInverseRowSparse`) stays inside the
/// original's arrays: an invert of the LP's dimension, `row` in range and
/// a buffer of at least `num_row` entries.
fn sparse_btran_in_domain(ekk: &crate::simplex::hekk::HEkk, lp: &HighsLp, row: HighsInt, buffer: &HVector) -> bool {
    let num_row = lp.num_row_;
    ekk.status_.has_invert
        && ekk.basis_.basic_index_.len() >= num_row.max(0) as usize
        && 0 <= row
        && row < num_row
        && buffer.size >= num_row
        && buffer.array.len() >= num_row as usize
        && buffer.index.len() >= num_row.max(1) as usize
}

/// `analyseSetCreateError(log_options, method, create_error, ordered,
/// num_set_entries, set, dimension)`: the message for a set that `create`
/// rejected (an ordered set was sorted, so its order error is a duplicate).
fn analyse_set_create_error(
    log_options: &crate::io::highs_io::HighsLogOptions,
    method: &str,
    create_error: HighsInt,
    ordered: bool,
    num_set_entries: HighsInt,
    set: &[HighsInt],
    dimension: HighsInt,
) -> HighsStatus {
    if create_error == K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_SIZE {
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "Set supplied to Highs::%s has illegal size of %d\n",
            &[s(method), int(num_set_entries)],
        );
    } else if create_error == K_INDEX_COLLECTION_CREATE_ILLEGAL_SET_ORDER {
        if ordered {
            // Creating an index_collection data structure for the set
            // includes a test that the indices increase strictly. If this is
            // not the case then, since an increasing set was created
            // locally, it must contain duplicate entries
            highs_log_user(log_options, HighsLogType::Error, "Set supplied to Highs::%s contains duplicate entries\n", &[s(method)]);
        } else {
            highs_log_user(log_options, HighsLogType::Error, "Set supplied to Highs::%s not ordered\n", &[s(method)]);
        }
    } else if create_error < 0 {
        let illegal_set_index = -1 - create_error;
        let illegal_set_entry = set[illegal_set_index as usize];
        highs_log_user(
            log_options,
            HighsLogType::Error,
            "Set supplied to Highs::%s has entry %d of %d out of range [0, %d)\n",
            &[s(method), int(illegal_set_index), int(illegal_set_entry), int(dimension)],
        );
    }
    HighsStatus::Error
}

/// The end of `deleteCols(mask)`/`deleteRows(mask)`: `mask[i] =
/// index_collection.mask_[i]` for the original dimension; entries past the
/// end of the caller's slice (written in the original) are noted.
fn write_mask(mask: Option<&mut [HighsInt]>, new_mask: &[HighsInt], original_dim: HighsInt, what: &'static str) {
    if original_dim <= 0 {
        return;
    }
    let n = original_dim as usize;
    let Some(m) = mask else {
        return;
    };
    if m.len() < n {
        ub::note(what);
    }
    let k = n.min(m.len());
    m[..k].copy_from_slice(&new_mask[..k]);
}

/// Whether `analyseLp` reads only inside `lp`'s arrays: a column-wise
/// matrix and vectors of the LP's dimensions (scale factors if scaled).
fn analyse_lp_in_domain(lp: &HighsLp) -> bool {
    if lp.num_col_ < 0 || lp.num_row_ < 0 {
        return false;
    }
    let (nc, nr) = (lp.num_col_ as usize, lp.num_row_ as usize);
    let m = &lp.a_matrix_;
    let sizes = lp.col_cost_.len() >= nc
        && lp.col_lower_.len() >= nc
        && lp.col_upper_.len() >= nc
        && lp.row_lower_.len() >= nr
        && lp.row_upper_.len() >= nr
        && (!lp.is_scaled_ || (lp.scale_.col.len() >= nc && lp.scale_.row.len() >= nr));
    if !sizes || !m.is_colwise() || m.start_.len() <= nc {
        return false;
    }
    let nnz = m.start_[nc];
    nnz >= 0
        && m.start_[..=nc].windows(2).all(|w| 0 <= w[0] && w[0] <= w[1])
        && (nnz as usize) <= m.index_.len()
        && (nnz as usize) <= m.value_.len()
        && m.index_[..nnz as usize].iter().all(|&i| 0 <= i && (i as usize) < nr)
}

/// `Highs::LpState`: state shared by the phases of `optimizeModelLp`.
#[derive(Clone, Debug)]
pub(crate) struct LpState {
    pub possibly_use_log_dev_level_2: bool,
    pub use_log_dev_level: HighsInt,
    pub use_output_flag: bool,

    pub solver_will_use_basis: bool,
    pub may_require_basis_postsolve: bool,
    pub no_incumbent_lp_solution_or_basis: bool,

    /// Pivot threshold resulting from solving the presolved LP with
    /// simplex: illegal value unless updated.
    pub factor_pivot_threshold: f64,

    /// Number of iterations when PDLP is used to solve the presolved
    /// problem.
    pub presolved_lp_pdlp_iteration_count: HighsInt,

    /// Postsolve recovered a solution and basis, so the simplex solver is
    /// hot-started on the original LP.
    pub postsolve_recovered_basis: bool,

    pub initial_time: f64,
    pub presolve_time: f64,
    pub solve_presolved_lp_time: f64,
    pub postsolve_time: f64,
    pub solve_original_lp_time: f64,
    pub postsolve_iteration_count: HighsInt,
}

impl Default for LpState {
    fn default() -> Self {
        LpState {
            possibly_use_log_dev_level_2: false,
            use_log_dev_level: 0,
            use_output_flag: false,
            solver_will_use_basis: false,
            may_require_basis_postsolve: false,
            no_incumbent_lp_solution_or_basis: false,
            factor_pivot_threshold: -1.0,
            presolved_lp_pdlp_iteration_count: 0,
            postsolve_recovered_basis: false,
            initial_time: -1.0,
            presolve_time: -1.0,
            solve_presolved_lp_time: -1.0,
            postsolve_time: -1.0,
            solve_original_lp_time: -1.0,
            postsolve_iteration_count: -1,
        }
    }
}

/// `util/HighsUndoStack.h` for option values: `set` records the current
/// value of an option and assigns a new one; `reset` undoes the changes,
/// most recent first. The original's destructor resets; the port resets
/// explicitly where the original's stack goes out of scope.
#[derive(Default)]
pub(crate) struct OptionsUndo {
    undo: Vec<Box<dyn FnOnce(&mut HighsOptions)>>,
}

impl OptionsUndo {
    /// `set(field, value)` for an option of the options struct.
    pub(crate) fn set<T: Clone + 'static>(&mut self, o: &mut HighsOptions, field: fn(&mut HighsOptions) -> &mut T, value: T) {
        let old = field(o).clone();
        self.undo.push(Box::new(move |o: &mut HighsOptions| *field(o) = old));
        *field(o) = value;
    }

    /// `set(field, value)` for an option kept in a shared cell
    /// (`log_dev_level`, `output_flag`).
    pub(crate) fn set_cell<T: Copy + 'static>(&mut self, cell: &Rc<std::cell::Cell<T>>, value: T) {
        let old = cell.get();
        let c = cell.clone();
        self.undo.push(Box::new(move |_: &mut HighsOptions| c.set(old)));
        cell.set(value);
    }

    /// `reset()`.
    pub(crate) fn reset(&mut self, o: &mut HighsOptions) {
        while let Some(f) = self.undo.pop() {
            f(o);
        }
    }
}

/// `Highs::OptimizeModelContext`: state shared by the phases of
/// `calledOptimizeModel`.
pub(crate) struct OptimizeModelContext {
    pub min_highs_debug_level: HighsInt,
    pub undo_mods: bool,
    pub status: HighsStatus,
    pub options_undo: OptionsUndo,
    pub lp_state: LpState,
}

impl Default for OptimizeModelContext {
    fn default() -> Self {
        OptimizeModelContext {
            min_highs_debug_level: K_HIGHS_DEBUG_LEVEL_MIN as HighsInt,
            undo_mods: false,
            status: HighsStatus::Ok,
            options_undo: OptionsUndo::default(),
            lp_state: LpState::default(),
        }
    }
}

/// The LP that the original's `HighsLp&`/`HighsLp*` arguments of the LP
/// phases refer to: the incumbent `model_.lp_`, or `presolve_`'s reduced
/// LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LpWhich {
    Incumbent,
    Reduced,
}

/// Which model `writeLocalModel` writes: one of the object's own (whose
/// `returnFromHighs` sees it as `model_`) or another one.
pub enum LocalModel<'m> {
    Incumbent,
    Presolved,
    /// The IIS's model (`iis_.model_`, stage 8e).
    Iis,
    Other(&'m mut HighsModel),
}

/// `openWriteFile`'s stream: `stdout` or a file opened for writing.
pub(crate) struct WriteFile {
    pub stream: LogStream,
}

impl WriteFile {
    fn is_stdout(&self) -> bool {
        self.stream.is_stdout()
    }
}

/// `HighsExternalApi::getThirdPartyNotice<HighsExtras::all, Extra...>()`:
/// the rows of the features compiled into the library and the `extra` rows
/// (key, name, version, licence) of a program's own features (the `highs`
/// binary adds CLI11's, `HighsExtras::appAll`), sorted by key and rendered
/// as `HighsTextTable<4>` does.
pub fn third_party_notice(extra: &[[&str; 4]]) -> String {
    let headers = ["key", "name", "version", "license"];
    let mut rows: Vec<[String; 4]> = Vec::new();
    let row = |k: &str, n: &str, v: &str, l: &str| [k.to_string(), n.to_string(), v.to_string(), l.to_string()];
    for r in extra {
        rows.push(row(r[0], r[1], r[2], r[3]));
    }
    // require<extrasAll, pdqsort, zstr, zlib, cuda> in that order
    rows.push(row("pdqsort", "pdqsort", "git:b1ef26a", "Zlib"));
    #[cfg(feature = "zlib")]
    {
        rows.push(row("zstr", "zstr", "1.0.6", "MIT"));
        rows.push(row("zlib", "ZLIB", crate::io::zstr::ZLIB_VERSION, "Zlib"));
    }
    // table.sortRows<0>(): by key (std::sort; the keys are distinct)
    rows.sort_by(|a, b| a[0].as_bytes().cmp(b[0].as_bytes()));
    let mut widths = [0usize; 4];
    for i in 0..4 {
        widths[i] = headers[i].len();
        for r in &rows {
            widths[i] = widths[i].max(r[i].len());
        }
    }
    let separator = "  ";
    let render_row = |out: &mut String, r: [&str; 4]| {
        for i in 0..4 {
            if i > 0 {
                out.push_str(separator);
            }
            out.push_str(r[i]);
            out.push_str(&" ".repeat(widths[i] - r[i].len()));
        }
    };
    let mut table = String::new();
    render_row(&mut table, headers);
    table.push('\n');
    table.push_str(&"-".repeat(widths[0]));
    for w in widths.iter().skip(1) {
        table.push_str(separator);
        table.push_str(&"-".repeat(*w));
    }
    for r in &rows {
        table.push('\n');
        render_row(&mut table, [&r[0], &r[1], &r[2], &r[3]]);
    }
    format!("Third-party components:\n\n{table}")
}

impl Highs {
    /// `getThirdPartyNotice()`: `HighsExternalApi::getThirdPartyNotice<
    /// HighsExtras::all>()`, the table of the available features sorted by
    /// key. In the reference build the extras family is not available, so
    /// the rows are those of the features compiled into the library.
    pub fn get_third_party_notice(&self) -> String {
        third_party_notice(&[])
    }

    /// `clear()`.
    pub fn clear(&mut self) -> HighsStatus {
        self.reset_options();
        self.clear_model()
    }

    /// `clearModel()`.
    pub fn clear_model(&mut self) -> HighsStatus {
        self.model_.clear();
        self.multi_linear_objective_.clear();
        self.saved_objective_and_solution_.clear();
        self.clear_solver()
    }

    /// `clearSolver()`.
    pub fn clear_solver(&mut self) -> HighsStatus {
        self.assessed_node_matrix_ = None;
        self.clear_derived_model_properties();
        self.invalidate_solver_data();
        self.ekk_instance_.clear();
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `clearSolverDualData()`.
    pub fn clear_solver_dual_data(&mut self) -> HighsStatus {
        self.clear_derived_model_properties();
        self.invalidate_solver_dual_data();
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `releaseMemory()`. The `shrink_to_fit` calls only release capacity,
    /// which has no observable counterpart here.
    pub fn release_memory(&mut self) -> HighsStatus {
        self.clear_model();
        self.saved_objective_and_solution_.shrink_to_fit();
        self.solution_.clear();
        self.solution_.col_value.shrink_to_fit();
        self.solution_.col_dual.shrink_to_fit();
        self.solution_.row_value.shrink_to_fit();
        self.solution_.row_dual.shrink_to_fit();
        self.basis_.clear();
        self.basis_.col_status.shrink_to_fit();
        self.basis_.row_status.shrink_to_fit();
        self.ranging_.clear();
        self.iis_.clear();
        self.standard_form_cost_.shrink_to_fit();
        self.standard_form_rhs_.shrink_to_fit();
        self.timer_.borrow_mut().zero_all_clocks();
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `setOptionValue(option, const bool value)`.
    /// `rust_node_reoptimization` enables the Rust LP embedding extension.
    /// `rust_serial_mip` enables the serial MIP backend, which does not yet
    /// replay the reference's search (port-only, off by default).
    pub fn set_option_value_bool(&mut self, option: &str, value: bool) -> HighsStatus {
        if option == "rust_serial_mip" {
            self.rust_serial_mip_ = value;
            return HighsStatus::Ok;
        }
        if option == "rust_node_reoptimization" {
            self.rust_node_reoptimization_ = value;
            self.assessed_node_matrix_ = None;
            self.ekk_instance_.clear_node_bases();
            return HighsStatus::Ok;
        }
        // A tree can tell the embedding that the next child shares the
        // current basis with a queued sibling. Consume the hint once.
        if option == "rust_node_keep_parent_basis" && self.rust_node_reoptimization_ {
            self.ekk_instance_.keep_parent_basis = value;
            return HighsStatus::Ok;
        }
        let status = {
            let o = &mut *self.options_.borrow_mut();
            set_local_option_value_bool(&o.log_options, option, &mut o.s, value)
        };
        if status == OptionStatus::Ok {
            return self.option_change_action();
        }
        HighsStatus::Error
    }

    /// `setOptionValue(option, const HighsInt value)` (and, in 64-bit
    /// builds, the `int` overload that forwards to it).
    pub fn set_option_value_int(&mut self, option: &str, value: HighsInt) -> HighsStatus {
        let status = {
            let o = &mut *self.options_.borrow_mut();
            set_local_option_value_int(&o.log_options, option, &mut o.s, value)
        };
        if status == OptionStatus::Ok {
            return self.option_change_action();
        }
        HighsStatus::Error
    }

    /// `setOptionValue(option, const double value)`.
    pub fn set_option_value_double(&mut self, option: &str, value: f64) -> HighsStatus {
        let status = {
            let o = &mut *self.options_.borrow_mut();
            set_local_option_value_double(&o.log_options, option, &mut o.s, value)
        };
        if status == OptionStatus::Ok {
            return self.option_change_action();
        }
        HighsStatus::Error
    }

    /// `setOptionValue(option, const std::string& value)` and
    /// `setOptionValue(option, const char* value)`, which are the same
    /// code.
    pub fn set_option_value_string(&mut self, option: &str, value: &str) -> HighsStatus {
        let status = {
            let o = &mut *self.options_.borrow_mut();
            let report_log_options = o.log_options.clone();
            set_local_option_value_string(&report_log_options, option, &mut o.log_options, &mut o.s, value)
        };
        if status == OptionStatus::Ok {
            return self.option_change_action();
        }
        HighsStatus::Error
    }

    /// `readOptions(filename)`.
    pub fn read_options(&mut self, filename: &str) -> HighsStatus {
        if filename.is_empty() {
            let o = self.options_.borrow();
            highs_log_user(&o.log_options, HighsLogType::Warning, "Empty file name so not reading options\n", &[]);
            return HighsStatus::Warning;
        }
        let status = {
            let o = &mut *self.options_.borrow_mut();
            let report_log_options = o.log_options.clone();
            load_options_from_file(&report_log_options, o, filename)
        };
        match status {
            HighsLoadOptionsStatus::Error | HighsLoadOptionsStatus::Empty => return HighsStatus::Error,
            _ => {}
        }
        self.option_change_action()
    }

    /// `passOptions(options)`. The options passed cannot be this object's
    /// own (a shared borrow of them would be alive): pass a copy.
    pub fn pass_options(&mut self, options: &HighsOptions) -> HighsStatus {
        let status = {
            let o = &mut *self.options_.borrow_mut();
            pass_local_options(&o.log_options, &options.s, &mut o.s)
        };
        if status == OptionStatus::Ok {
            return self.option_change_action();
        }
        HighsStatus::Error
    }

    /// `resetOptions()`.
    pub fn reset_options(&mut self) -> HighsStatus {
        self.rust_node_reoptimization_ = false;
        self.rust_serial_mip_ = false;
        self.mip_incumbent_tolerances_ = None;
        self.assessed_node_matrix_ = None;
        self.ekk_instance_.clear_node_bases();
        reset_local_options(&mut self.options_.borrow_mut().s);
        self.option_change_action()
    }

    /// Set the feasibility and integrality tolerances for admitting serial
    /// MIP incumbents in the original model coordinates.
    pub fn set_mip_incumbent_tolerances(&mut self, feasibility: f64, integrality: f64) -> HighsStatus {
        if !feasibility.is_finite() || !integrality.is_finite() || feasibility < 0.0 || integrality < 0.0 {
            return HighsStatus::Error;
        }
        self.mip_incumbent_tolerances_ = Some((feasibility, integrality));
        HighsStatus::Ok
    }

    /// `writeOptions(filename, report_only_deviations)`.
    pub fn write_options(&self, filename: &str, report_only_deviations: bool) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let mut return_status = HighsStatus::Ok;
        let mut file_type = HighsFileType::Full;
        let (call_status, file) = self.open_write_file(filename, "writeOptions", &mut file_type);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let file = file.expect("open file");
        if filename.is_empty() {
            file_type = HighsFileType::Minimal;
        }
        if !filename.is_empty() {
            highs_log_user(&o.log_options, HighsLogType::Info, "Writing the option values to %s\n", &[s(filename)]);
        }
        return_status = interpret_call_status(
            &o.log_options,
            write_options_to_file(&file.stream, &o.log_options, &o.s, report_only_deviations, file_type),
            return_status,
            "writeOptionsToFile",
        );
        drop(file);
        return_status
    }

    /// `getOptionName(index, name)`.
    pub fn get_option_name(&self, index: HighsInt, name: Option<&mut String>) -> HighsStatus {
        let Some(name) = name else { return self.null_argument_error("getOptionName", "name") };
        let num_option = NUM_OPTIONS as HighsInt;
        if index < 0 || index >= num_option {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Index %d passed to getOptionName is not in the valid range [0, %d)\n",
                &[int(index), int(num_option)],
            );
            return HighsStatus::Error;
        }
        *name = OPTION_RECORDS[index as usize].name.to_string();
        HighsStatus::Ok
    }

    /// `getOptionType(option, type)`.
    pub fn get_option_type(&self, option: &str, type_: Option<&mut HighsOptionType>) -> HighsStatus {
        let Some(type_) = type_ else { return self.null_argument_error("getOptionType", "type") };
        match get_local_option_type(&self.options_.borrow().log_options, option) {
            Ok(t) => {
                *type_ = t;
                HighsStatus::Ok
            }
            Err(_) => HighsStatus::Error,
        }
    }

    /// `getBoolOptionValues(option, current_value, default_value)`.
    pub fn get_bool_option_values(&self, option: &str, current_value: Option<&mut bool>, default_value: Option<&mut bool>) -> HighsStatus {
        if option == "rust_serial_mip" {
            if let Some(value) = current_value {
                *value = self.rust_serial_mip_;
            }
            if let Some(value) = default_value {
                *value = false;
            }
            return HighsStatus::Ok;
        }
        if option == "rust_node_reoptimization" {
            if let Some(value) = current_value {
                *value = self.rust_node_reoptimization_;
            }
            if let Some(value) = default_value {
                *value = false;
            }
            return HighsStatus::Ok;
        }
        let o = self.options_.borrow();
        match get_local_option_values(&o.log_options, option, &o.s, HighsOptionType::Bool) {
            Ok(OptionValues::Bool { current, default }) => {
                if let Some(c) = current_value {
                    *c = current;
                }
                if let Some(d) = default_value {
                    *d = default;
                }
                HighsStatus::Ok
            }
            _ => HighsStatus::Error,
        }
    }

    /// `getIntOptionValues(option, current_value, min_value, max_value,
    /// default_value)`.
    pub fn get_int_option_values(
        &self,
        option: &str,
        current_value: Option<&mut HighsInt>,
        min_value: Option<&mut HighsInt>,
        max_value: Option<&mut HighsInt>,
        default_value: Option<&mut HighsInt>,
    ) -> HighsStatus {
        let o = self.options_.borrow();
        match get_local_option_values(&o.log_options, option, &o.s, HighsOptionType::Int) {
            Ok(OptionValues::Int { current, min, max, default }) => {
                if let Some(v) = current_value {
                    *v = current;
                }
                if let Some(v) = min_value {
                    *v = min;
                }
                if let Some(v) = max_value {
                    *v = max;
                }
                if let Some(v) = default_value {
                    *v = default;
                }
                HighsStatus::Ok
            }
            _ => HighsStatus::Error,
        }
    }

    /// `getDoubleOptionValues(option, current_value, min_value, max_value,
    /// default_value)`.
    pub fn get_double_option_values(
        &self,
        option: &str,
        current_value: Option<&mut f64>,
        min_value: Option<&mut f64>,
        max_value: Option<&mut f64>,
        default_value: Option<&mut f64>,
    ) -> HighsStatus {
        let o = self.options_.borrow();
        match get_local_option_values(&o.log_options, option, &o.s, HighsOptionType::Double) {
            Ok(OptionValues::Double { current, min, max, default }) => {
                if let Some(v) = current_value {
                    *v = current;
                }
                if let Some(v) = min_value {
                    *v = min;
                }
                if let Some(v) = max_value {
                    *v = max;
                }
                if let Some(v) = default_value {
                    *v = default;
                }
                HighsStatus::Ok
            }
            _ => HighsStatus::Error,
        }
    }

    /// `getStringOptionValues(option, current_value, default_value)`.
    pub fn get_string_option_values(
        &self,
        option: &str,
        current_value: Option<&mut String>,
        default_value: Option<&mut String>,
    ) -> HighsStatus {
        let o = self.options_.borrow();
        match get_local_option_values(&o.log_options, option, &o.s, HighsOptionType::String) {
            Ok(OptionValues::Str { current, default }) => {
                if let Some(v) = current_value {
                    *v = current;
                }
                if let Some(v) = default_value {
                    *v = default;
                }
                HighsStatus::Ok
            }
            _ => HighsStatus::Error,
        }
    }

    fn run_data_status(status: RunDataStatus) -> HighsStatus {
        if status == RunDataStatus::Ok {
            HighsStatus::Ok
        } else if status == RunDataStatus::Unavailable {
            HighsStatus::Warning
        } else {
            HighsStatus::Error
        }
    }

    /// `getRunDataValue(run_data, HighsInt& value)`.
    pub fn get_run_data_value_int(&self, run_data: &str, value: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let status = get_local_run_data_value_int(
            &self.options_.borrow().log_options,
            run_data.as_bytes(),
            self.run_data_.valid,
            &self.run_data_,
            value,
        );
        Self::run_data_status(status)
    }

    /// `getRunDataValue(run_data, int64_t& value)` (32-bit builds only).
    #[cfg(not(feature = "highsint64"))]
    pub fn get_run_data_value_int64(&self, run_data: &str, value: &mut i64) -> HighsStatus {
        self.log_header();
        let status = get_local_run_data_value_int64(
            &self.options_.borrow().log_options,
            run_data.as_bytes(),
            self.run_data_.valid,
            &self.run_data_,
            value,
        );
        Self::run_data_status(status)
    }

    /// `getRunDataType(run_data, type)`.
    pub fn get_run_data_type(&self, run_data: &str, type_: &mut HighsRunDataType) -> HighsStatus {
        self.log_header();
        if get_local_run_data_type(&self.options_.borrow().log_options, run_data.as_bytes(), type_) == RunDataStatus::Ok {
            return HighsStatus::Ok;
        }
        HighsStatus::Error
    }

    /// `getRunDataValue(run_data, double& value)`.
    pub fn get_run_data_value_double(&self, run_data: &str, value: &mut f64) -> HighsStatus {
        self.log_header();
        let status = get_local_run_data_value_double(
            &self.options_.borrow().log_options,
            run_data.as_bytes(),
            self.run_data_.valid,
            &self.run_data_,
            value,
        );
        Self::run_data_status(status)
    }

    /// `writeRunData(filename)`.
    pub fn write_run_data(&self, filename: &str) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let mut return_status = HighsStatus::Ok;
        let mut file_type = HighsFileType::Full;
        let (call_status, file) = self.open_write_file(filename, "writeRunData", &mut file_type);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let file = file.expect("open file");
        if !filename.is_empty() {
            highs_log_user(&o.log_options, HighsLogType::Info, "Writing the run_data values to %s\n", &[s(filename)]);
        }
        return_status = interpret_call_status(
            &o.log_options,
            write_run_data_to_file(&file.stream, self.run_data_.valid, &self.run_data_, file_type),
            return_status,
            "writeRunDataToFile",
        );
        drop(file);
        return_status
    }

    fn info_status(status: InfoStatus) -> HighsStatus {
        if status == InfoStatus::Ok {
            HighsStatus::Ok
        } else if status == InfoStatus::Unavailable {
            HighsStatus::Warning
        } else {
            HighsStatus::Error
        }
    }

    /// `getInfoValue(info, HighsInt& value)`.
    pub fn get_info_value_int(&self, info: &str, value: &mut HighsInt) -> HighsStatus {
        if self.rust_node_reoptimization_ {
            let stats = &self.ekk_instance_.node_reopt_stats;
            let count = match info {
                "rust_node_primal_reuses" => Some(stats.primal_reuses),
                "rust_node_dual_reuses" => Some(stats.dual_reuses),
                "rust_node_primal_rebuilds" => Some(stats.primal_rebuilds),
                "rust_node_dual_rebuilds" => Some(stats.dual_rebuilds),
                "rust_node_delta_ftrans" => Some(stats.delta_ftrans),
                "rust_node_sibling_restores" => Some(stats.sibling_restores),
                "rust_node_first_rebuilds_saved" => Some(stats.first_rebuilds_saved),
                "rust_node_edge_weight_btrans" => Some(stats.edge_weight_btrans),
                "rust_node_factorizations" => Some(stats.factorizations),
                "rust_node_prepared_snapshots" => Some(stats.prepared_snapshots),
                "rust_node_factor_checks" => Some(stats.factor_checks),
                "rust_node_factor_checks_reused" => Some(stats.factor_checks_reused),
                "rust_node_optimal_checks" => Some(stats.optimal_checks),
                "rust_node_clean_kkt_checks" => Some(stats.clean_kkt_checks),
                _ => None,
            };
            if let Some(count) = count {
                *value = HighsInt::try_from(count).unwrap_or(HighsInt::MAX);
                return HighsStatus::Ok;
            }
        }
        self.log_header();
        let status =
            get_local_info_value_int(&self.options_.borrow().log_options, info.as_bytes(), self.info_.valid, &self.info_, value);
        Self::info_status(status)
    }

    /// `getInfoValue(info, int64_t& value)` (32-bit builds only).
    #[cfg(not(feature = "highsint64"))]
    pub fn get_info_value_int64(&self, info: &str, value: &mut i64) -> HighsStatus {
        self.log_header();
        let status =
            get_local_info_value_int64(&self.options_.borrow().log_options, info.as_bytes(), self.info_.valid, &self.info_, value);
        Self::info_status(status)
    }

    /// `getInfoType(info, type)`.
    pub fn get_info_type(&self, info: &str, type_: &mut HighsInfoType) -> HighsStatus {
        self.log_header();
        if get_local_info_type(&self.options_.borrow().log_options, info.as_bytes(), type_) == InfoStatus::Ok {
            return HighsStatus::Ok;
        }
        HighsStatus::Error
    }

    /// `getInfoValue(info, double& value)`.
    pub fn get_info_value_double(&self, info: &str, value: &mut f64) -> HighsStatus {
        self.log_header();
        let status =
            get_local_info_value_double(&self.options_.borrow().log_options, info.as_bytes(), self.info_.valid, &self.info_, value);
        Self::info_status(status)
    }

    /// `writeInfo(filename)`.
    pub fn write_info(&self, filename: &str) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let mut return_status = HighsStatus::Ok;
        let mut file_type = HighsFileType::Full;
        let (call_status, file) = self.open_write_file(filename, "writeInfo", &mut file_type);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let file = file.expect("open file");
        if !filename.is_empty() {
            highs_log_user(&o.log_options, HighsLogType::Info, "Writing the info values to %s\n", &[s(filename)]);
        }
        return_status = interpret_call_status(
            &o.log_options,
            write_info_to_file(&file.stream, self.info_.valid, &self.info_, file_type),
            return_status,
            "writeInfoToFile",
        );
        drop(file);
        return_status
    }

    /// `passModel(HighsModel model)`: the "master" `passModel`.
    pub fn pass_model(&mut self, mut model: HighsModel) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        {
            let o = opt_rc.borrow();
            if (K_HIGHS_ANALYSIS_LEVEL_MODEL_DATA as HighsInt) & o.highs_analysis_level != 0 {
                // The LP is analysed before it is checked: the original
                // reads its arrays as a column-wise LP of its dimensions.
                if analyse_lp_in_domain(&model.lp_) {
                    analyse_lp(&o.log_options, &model.lp_);
                } else {
                    ub::note("passModel analyses an LP whose arrays do not match a column-wise LP of its dimensions");
                }
            }
        }
        let mut return_status = HighsStatus::Ok;
        // Clear the incumbent model and any associated data
        self.clear_model();
        // Move the model's LP and Hessian to the internal LP and Hessian
        self.model_.lp_ = std::mem::take(&mut model.lp_);
        self.model_.hessian_ = std::mem::take(&mut model.hessian_);

        let o = opt_rc.borrow();
        let log_options = &o.log_options;
        let lp = &mut self.model_.lp_;
        if lp.num_col_ == 0 || lp.num_row_ == 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                "Model has either no columns or no rows, so ignoring user constraint matrix data and initialising empty matrix\n",
                &[],
            );
            let num_col = lp.num_col_;
            lp.a_matrix_.set_empty_colwise(num_col);
        } else if !lp.a_matrix_.format_ok() {
            drop(o);
            return self.clear_model_and_return_error();
        }
        lp.origin_name_ = b"User".to_vec();
        lp.a_matrix_.name_ = b"User matrix".to_vec();
        // Dimensions in a_matrix_ may not be set, so take them from lp.
        lp.set_matrix_dimensions();
        // (is_scaled_ and is_moved_ are asserted false)
        lp.reset_scale();
        if !lp.legal_dimensions(b"passModel", log_options) {
            drop(o);
            return self.clear_model_and_return_error();
        }
        if !self.model_.hessian_.format_ok() {
            drop(o);
            return self.clear_model_and_return_error();
        }
        return_status = interpret_call_status(log_options, assess_lp(&mut self.model_.lp_, &o), return_status, "assessLp");
        if return_status == HighsStatus::Error {
            drop(o);
            return self.clear_model_and_return_error();
        }
        self.model_.lp_.ensure_colwise();
        if self.model_.lp_hessian_dimensions_compatible(log_options) == HighsStatus::Error {
            drop(o);
            return self.clear_model_and_return_error();
        }
        return_status =
            interpret_call_status(log_options, assess_hessian(&mut self.model_.hessian_, &o, None), return_status, "assessHessian");
        if return_status == HighsStatus::Error {
            drop(o);
            return self.clear_model_and_return_error();
        }
        let hessian = &mut self.model_.hessian_;
        if hessian.dim_ != 0 && hessian.num_nz() == 0 {
            highs_log_user(
                log_options,
                HighsLogType::Info,
                &hf("Hessian has dimension %{H} but no nonzeros, so is ignored\n"),
                &[hi(hessian.dim_)],
            );
            hessian.clear();
        }
        if hessian.dim_ != 0 {
            complete_hessian(self.model_.lp_.num_col_, hessian);
        }
        if o.write_matrix_image {
            write_lp_matrix_pic_to_file(&o, b"LpMatrix", &self.model_.lp_);
        }
        if o.write_hessian_image {
            write_hessian_pic_to_file(&o, b"Hessian", &self.model_.hessian_);
        }
        drop(o);
        let call_status = self.clear_solver();
        return_status = interpret_call_status(&opt_rc.borrow().log_options, call_status, return_status, "clearSolver");
        self.return_from_highs(return_status)
    }

    /// The `clearModelAndReturnError` lambda of `passModel`.
    fn clear_model_and_return_error(&mut self) -> HighsStatus {
        self.clear_model();
        HighsStatus::Error
    }

    /// `passModel(HighsLp lp)`.
    pub fn pass_model_lp(&mut self, lp: HighsLp) -> HighsStatus {
        self.log_header();
        let mut model = HighsModel::new();
        model.lp_ = lp;
        self.pass_model(model)
    }

    /// `passModel(num_col, num_row, a_num_nz, q_num_nz, a_format, q_format,
    /// sense, offset, costs, col_lower, col_upper, row_lower, row_upper,
    /// a_start, a_index, a_value, q_start, q_index, q_value, integrality)`.
    #[allow(clippy::too_many_arguments)]
    pub fn pass_model_qp(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        a_num_nz: HighsInt,
        q_num_nz: HighsInt,
        a_format: HighsInt,
        q_format: HighsInt,
        sense: HighsInt,
        offset: f64,
        costs: Option<&[f64]>,
        col_lower: Option<&[f64]>,
        col_upper: Option<&[f64]>,
        row_lower: Option<&[f64]>,
        row_upper: Option<&[f64]>,
        a_start: Option<&[HighsInt]>,
        a_index: Option<&[HighsInt]>,
        a_value: Option<&[f64]>,
        q_start: Option<&[HighsInt]>,
        q_index: Option<&[HighsInt]>,
        q_value: Option<&[f64]>,
        integrality: Option<&[HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        if num_col < 0 {
            return self.negative_argument_error("passModel", "num_col");
        }
        if num_row < 0 {
            return self.negative_argument_error("passModel", "num_row");
        }
        if a_num_nz < 0 {
            return self.negative_argument_error("passModel", "a_num_nz");
        }
        if q_num_nz < 0 {
            return self.negative_argument_error("passModel", "q_num_nz");
        }
        if num_col != 0 && costs.is_none() {
            return self.null_argument_error("passModel", "costs");
        }
        if num_col != 0 && col_lower.is_none() {
            return self.null_argument_error("passModel", "col_lower");
        }
        if num_col != 0 && col_upper.is_none() {
            return self.null_argument_error("passModel", "col_upper");
        }
        if num_row != 0 && row_lower.is_none() {
            return self.null_argument_error("passModel", "row_lower");
        }
        if num_row != 0 && row_upper.is_none() {
            return self.null_argument_error("passModel", "row_upper");
        }
        if a_num_nz != 0 && a_start.is_none() {
            return self.null_argument_error("passModel", "a_start");
        }
        if a_num_nz != 0 && a_index.is_none() {
            return self.null_argument_error("passModel", "a_index");
        }
        if a_num_nz != 0 && a_value.is_none() {
            return self.null_argument_error("passModel", "a_value");
        }
        if q_num_nz != 0 && q_start.is_none() {
            return self.null_argument_error("passModel", "q_start");
        }
        if q_num_nz != 0 && q_index.is_none() {
            return self.null_argument_error("passModel", "q_index");
        }
        if q_num_nz != 0 && q_value.is_none() {
            return self.null_argument_error("passModel", "q_value");
        }
        let mut model = HighsModel::new();
        if !self.a_format_ok(a_num_nz, a_format) {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "Model has illegal constraint matrix format\n", &[]);
            return HighsStatus::Error;
        }
        if !self.q_format_ok(q_num_nz, q_format) {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "Model has illegal Hessian matrix format\n", &[]);
            return HighsStatus::Error;
        }
        let a_rowwise = if a_num_nz > 0 { a_format == MatrixFormat::Rowwise as HighsInt } else { false };
        let lp = &mut model.lp_;
        lp.num_col_ = num_col;
        lp.num_row_ = num_row;
        let nc = num_col as usize;
        let nr = num_row as usize;
        if num_col > 0 {
            lp.col_cost_ = read_array(costs, nc, "passModel reads past the end of costs");
            lp.col_lower_ = read_array(col_lower, nc, "passModel reads past the end of col_lower");
            lp.col_upper_ = read_array(col_upper, nc, "passModel reads past the end of col_upper");
        }
        if num_row > 0 {
            lp.row_lower_ = read_array(row_lower, nr, "passModel reads past the end of row_lower");
            lp.row_upper_ = read_array(row_upper, nr, "passModel reads past the end of row_upper");
        }
        if a_num_nz > 0 {
            // (num_col > 0 and num_row > 0 are asserted)
            if a_rowwise {
                lp.a_matrix_.start_ = read_array(a_start, nr, "passModel reads past the end of a_start");
            } else {
                lp.a_matrix_.start_ = read_array(a_start, nc, "passModel reads past the end of a_start");
            }
            lp.a_matrix_.index_ = read_array(a_index, a_num_nz as usize, "passModel reads past the end of a_index");
            lp.a_matrix_.value_ = read_array(a_value, a_num_nz as usize, "passModel reads past the end of a_value");
        }
        if a_rowwise {
            lp.a_matrix_.start_.resize(nr + 1, 0);
            lp.a_matrix_.start_[nr] = a_num_nz;
            lp.a_matrix_.format_ = MatrixFormat::Rowwise;
        } else {
            lp.a_matrix_.start_.resize(nc + 1, 0);
            lp.a_matrix_.start_[nc] = a_num_nz;
            lp.a_matrix_.format_ = MatrixFormat::Colwise;
        }
        lp.sense_ = if sense == ObjSense::Maximize as HighsInt { ObjSense::Maximize } else { ObjSense::Minimize };
        lp.offset_ = offset;
        if num_col > 0 {
            if let Some(integrality) = integrality {
                let integrality = read_array(Some(integrality), nc, "passModel reads past the end of integrality");
                lp.integrality_.resize(nc, HighsVarType::Continuous);
                for i_col in 0..num_col {
                    let integrality_status = integrality[i_col as usize];
                    let legal_integrality_status = integrality_status == HighsVarType::Continuous as HighsInt
                        || integrality_status == HighsVarType::Integer as HighsInt
                        || integrality_status == HighsVarType::SemiContinuous as HighsInt
                        || integrality_status == HighsVarType::SemiInteger as HighsInt
                        || integrality_status == HighsVarType::ImplicitInteger as HighsInt;
                    if !legal_integrality_status {
                        // (i_col is passed for %d as a HighsInt)
                        highs_log_user(
                            &self.options_.borrow().log_options,
                            HighsLogType::Error,
                            "Model has illegal integer value of %d (type %s) for integrality[%d]\n",
                            &[int(integrality_status), s(highs_var_type_int_to_string(integrality_status)), int(i_col)],
                        );
                        return HighsStatus::Error;
                    }
                    lp.integrality_[i_col as usize] = HighsVarType::from_u8(integrality_status as u8);
                }
            }
        }
        if q_num_nz > 0 {
            // (num_col > 0 and the pointers are asserted)
            let hessian = &mut model.hessian_;
            hessian.dim_ = num_col;
            // q_format is legal here (qFormatOk)
            hessian.format_ = if q_format == HessianFormat::Triangular as HighsInt { HessianFormat::Triangular } else { HessianFormat::Square };
            hessian.start_ = read_array(q_start, nc, "passModel reads past the end of q_start");
            hessian.start_.resize(nc + 1, 0);
            hessian.start_[nc] = q_num_nz;
            hessian.index_ = read_array(q_index, q_num_nz as usize, "passModel reads past the end of q_index");
            hessian.value_ = read_array(q_value, q_num_nz as usize, "passModel reads past the end of q_value");
        }
        self.pass_model(model)
    }

    /// `passModel(num_col, num_row, num_nz, a_format, sense, offset, costs,
    /// col_lower, col_upper, row_lower, row_upper, a_start, a_index,
    /// a_value, integrality)`.
    #[allow(clippy::too_many_arguments)]
    pub fn pass_model_raw(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        num_nz: HighsInt,
        a_format: HighsInt,
        sense: HighsInt,
        offset: f64,
        costs: Option<&[f64]>,
        col_lower: Option<&[f64]>,
        col_upper: Option<&[f64]>,
        row_lower: Option<&[f64]>,
        row_upper: Option<&[f64]>,
        a_start: Option<&[HighsInt]>,
        a_index: Option<&[HighsInt]>,
        a_value: Option<&[f64]>,
        integrality: Option<&[HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        self.pass_model_qp(
            num_col, num_row, num_nz, 0, a_format, 0, sense, offset, costs, col_lower, col_upper, row_lower, row_upper, a_start,
            a_index, a_value, None, None, None, integrality,
        )
    }

    /// `passHessian(HighsHessian hessian_)`.
    pub fn pass_hessian(&mut self, hessian_: HighsHessian) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let mut return_status = HighsStatus::Ok;
        self.model_.hessian_ = hessian_;
        // First check raw consistency of LP and Hessian (column dimensions)
        if self.model_.lp_hessian_dimensions_compatible(&o.log_options) == HighsStatus::Error {
            self.model_.hessian_.clear();
            return HighsStatus::Error;
        }
        return_status =
            interpret_call_status(&o.log_options, assess_hessian(&mut self.model_.hessian_, &o, None), return_status, "assessHessian");
        if return_status == HighsStatus::Error {
            self.model_.hessian_.clear();
            return HighsStatus::Error;
        }
        let hessian = &mut self.model_.hessian_;
        if hessian.dim_ != 0 && hessian.num_nz() == 0 {
            highs_log_user(
                &o.log_options,
                HighsLogType::Info,
                &hf("Hessian has dimension %{H} but no nonzeros, so is ignored\n"),
                &[hi(hessian.dim_)],
            );
            hessian.clear();
        }
        if hessian.dim_ != 0 {
            complete_hessian(self.model_.lp_.num_col_, hessian);
        }
        drop(o);
        let call_status = self.clear_solver();
        return_status = interpret_call_status(&opt_rc.borrow().log_options, call_status, return_status, "clearSolver");
        self.return_from_highs(return_status)
    }

    /// `passHessian(dim, num_nz, format, start, index, value)`.
    ///
    /// The format is stored as given: an illegal value passes `qFormatOk`
    /// only without nonzeros, and such a Hessian is cleared on every path of
    /// `passHessian(HighsHessian)`, whose only reader of the format
    /// (`normaliseHessian`) treats it as square. The port stores an illegal
    /// value as `Square`.
    pub fn pass_hessian_raw(
        &mut self,
        dim: HighsInt,
        num_nz: HighsInt,
        format: HighsInt,
        start: Option<&[HighsInt]>,
        index: Option<&[HighsInt]>,
        value: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        if dim < 0 {
            return self.negative_argument_error("passHessian", "dim");
        }
        if num_nz < 0 {
            return self.negative_argument_error("passHessian", "num_nz");
        }
        if dim != 0 && start.is_none() {
            return self.null_argument_error("passHessian", "start");
        }
        if num_nz != 0 && index.is_none() {
            return self.null_argument_error("passHessian", "index");
        }
        if num_nz != 0 && value.is_none() {
            return self.null_argument_error("passHessian", "value");
        }
        let mut hessian = HighsHessian::new();
        if !self.q_format_ok(num_nz, format) {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "Model has illegal Hessian matrix format\n", &[]);
            return HighsStatus::Error;
        }
        hessian.dim_ = dim;
        hessian.format_ = if format == HessianFormat::Triangular as HighsInt { HessianFormat::Triangular } else { HessianFormat::Square };
        if dim > 0 {
            hessian.start_ = read_array(start, dim as usize, "passHessian reads past the end of start");
            hessian.start_.resize(dim as usize + 1, 0);
            hessian.start_[dim as usize] = num_nz;
        }
        if num_nz > 0 {
            hessian.index_ = read_array(index, num_nz as usize, "passHessian reads past the end of index");
            hessian.value_ = read_array(value, num_nz as usize, "passHessian reads past the end of value");
        }
        self.pass_hessian(hessian)
    }

    /// `passHessian(dim, oracleCall, oracle_data, c_oracleCall)`: the
    /// oracle closure carries its data; the C form is the same closure.
    pub fn pass_hessian_oracle(&mut self, dim: HighsInt, oracle_call: Option<HighsHessianFunctionType>) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        if dim <= 0 {
            highs_log_user(&o.log_options, HighsLogType::Warning, "Ignoring Hessian oracle data since dimension is %d\n", &[int(dim)]);
            return HighsStatus::Warning;
        }
        let num_col = self.model_.lp_.num_col_;
        if dim != num_col {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Hessian oracle dimension is %d, but must be HighsLp::num_col_ = %d\n",
                &[int(dim), int(num_col)],
            );
            return HighsStatus::Error;
        }
        let mut test_hessian = HighsHessian::new();
        test_hessian.oracle_.dim_ = dim;
        test_hessian.oracle_.call_ = oracle_call;
        if !test_hessian.oracle_.is_valid() {
            highs_log_user(&o.log_options, HighsLogType::Error, "Cannot solve QP when Hessian oracle has no product call\n", &[]);
            return HighsStatus::Error;
        }
        drop(o);
        self.model_.hessian_ = test_hessian;
        HighsStatus::Ok
    }

    /// `checkHessianOracle(exit_on_first_error)`.
    pub fn check_hessian_oracle(&self, exit_on_first_error: bool) -> HighsStatus {
        self.log_header();
        self.model_.hessian_.check_oracle(&self.options_.borrow().log_options, exit_on_first_error)
    }

    /// `passLinearObjectives(num_linear_objective, linear_objective)`.
    pub fn pass_linear_objectives(
        &mut self,
        num_linear_objective: HighsInt,
        linear_objective: Option<&[HighsLinearObjective]>,
    ) -> HighsStatus {
        self.log_header();
        if num_linear_objective < 0 {
            return HighsStatus::Ok;
        }
        if num_linear_objective != 0 && linear_objective.is_none() {
            return self.null_argument_error("passLinearObjectives", "linear_objective");
        }
        let objectives = linear_objective.unwrap_or(&[]);
        self.multi_linear_objective_.clear();
        for i_obj in 0..num_linear_objective {
            let default_objective;
            let objective = match objectives.get(i_obj as usize) {
                Some(o) => o,
                None => {
                    ub::note("passLinearObjectives reads past the end of linear_objective");
                    default_objective = HighsLinearObjective::default();
                    &default_objective
                }
            };
            if self.add_linear_objective(objective, i_obj) != HighsStatus::Ok {
                return HighsStatus::Error;
            }
        }
        HighsStatus::Ok
    }

    /// `addLinearObjective(linear_objective, iObj)` (`iObj` is -1 by
    /// default).
    pub fn add_linear_objective(&mut self, linear_objective: &HighsLinearObjective, i_obj: HighsInt) -> HighsStatus {
        self.log_header();
        if self.model_.is_qp() {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Cannot define additional linear objective for QP\n",
                &[],
            );
            return HighsStatus::Error;
        }
        if !self.valid_linear_objective(linear_objective, i_obj) {
            return HighsStatus::Error;
        }
        self.multi_linear_objective_.push(linear_objective.clone());
        HighsStatus::Ok
    }

    /// `clearLinearObjectives()`.
    pub fn clear_linear_objectives(&mut self) -> HighsStatus {
        self.log_header();
        self.multi_linear_objective_.clear();
        HighsStatus::Ok
    }

    /// `passColName(col, name)`.
    pub fn pass_col_name(&mut self, col: HighsInt, name: &[u8]) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let lp = &mut self.model_.lp_;
        let num_col = lp.num_col_;
        if col < 0 || col >= num_col {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Index %d for column name \"%s\" is outside the range [0, num_col = %d)\n",
                &[int(col), Arg::S(name), int(num_col)],
            );
            return HighsStatus::Error;
        }
        if (name.len() as i32) <= 0 {
            highs_log_user(&o.log_options, HighsLogType::Error, "Cannot define empty column names\n", &[]);
            return HighsStatus::Error;
        }
        lp.col_names_.resize(num_col as usize, Vec::new());
        if lp.col_hash_.size() == 0 {
            lp.col_hash_.form(&lp.col_names_);
        }
        let old_name = lp.col_names_[col as usize].clone();
        let is_duplicate = lp.col_hash_.update_finds_duplicate(col, &old_name, name);
        if is_duplicate {
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "Name \"%s\" passed for column %d is a duplicate, but accepted\n",
                &[Arg::S(name), int(col)],
            );
        }
        lp.col_names_[col as usize] = name.to_vec();
        if is_duplicate {
            HighsStatus::Warning
        } else {
            HighsStatus::Ok
        }
    }

    /// `passRowName(row, name)`.
    pub fn pass_row_name(&mut self, row: HighsInt, name: &[u8]) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let lp = &mut self.model_.lp_;
        let num_row = lp.num_row_;
        if row < 0 || row >= num_row {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Index %d for row name \"%s\" is outside the range [0, num_row = %d)\n",
                &[int(row), Arg::S(name), int(num_row)],
            );
            return HighsStatus::Error;
        }
        if (name.len() as i32) <= 0 {
            highs_log_user(&o.log_options, HighsLogType::Error, "Cannot define empty row names\n", &[]);
            return HighsStatus::Error;
        }
        lp.row_names_.resize(num_row as usize, Vec::new());
        if lp.row_hash_.size() == 0 {
            lp.row_hash_.form(&lp.row_names_);
        }
        let old_name = lp.row_names_[row as usize].clone();
        let is_duplicate = lp.row_hash_.update_finds_duplicate(row, &old_name, name);
        if is_duplicate {
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "Name \"%s\" passed for row %d is a duplicate, but accepted\n",
                &[Arg::S(name), int(row)],
            );
        }
        lp.row_names_[row as usize] = name.to_vec();
        if is_duplicate {
            HighsStatus::Warning
        } else {
            HighsStatus::Ok
        }
    }

    /// `passModelName(name)`.
    pub fn pass_model_name(&mut self, name: &[u8]) -> HighsStatus {
        self.log_header();
        self.model_.lp_.model_name_ = name.to_vec();
        HighsStatus::Ok
    }

    /// `readModel(filename)`.
    pub fn read_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let mut return_status = HighsStatus::Ok;
        let fname = filename.as_bytes();
        let mut model = HighsModel::new();
        {
            let o = opt_rc.borrow();
            let Some(mut reader) = Filereader::get_filereader(&o.log_options, fname) else {
                highs_log_user(&o.log_options, HighsLogType::Error, "Model file %s not supported\n", &[s(filename)]);
                return HighsStatus::Error;
            };
            let call_code = reader.read_model_from_file(&o, fname, &mut model);
            drop(reader);
            if call_code != FilereaderRetcode::Ok {
                interpret_filereader_retcode(&o.log_options, fname, call_code);
                let call_status = if call_code == FilereaderRetcode::Warning { HighsStatus::Warning } else { HighsStatus::Error };
                return_status = interpret_call_status(&o.log_options, call_status, return_status, "readModelFromFile");
                if return_status == HighsStatus::Error {
                    return return_status;
                }
            }
            model.lp_.model_name_ = extract_model_name(fname);
            let remove_rows_of_count_1 = false;
            if remove_rows_of_count_1 {
                remove_rows_of_count_one(&o.log_options, &mut model.lp_);
            }
        }
        let call_status = self.pass_model(model);
        return_status = interpret_call_status(&opt_rc.borrow().log_options, call_status, return_status, "passModel");
        self.return_from_highs(return_status)
    }

    /// `matrixImage(matrix_image_filename, hessian_image_filename)`.
    pub fn matrix_image(&self, matrix_image_filename: &str, hessian_image_filename: &str) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let mut status = HighsStatus::Ok;
        if !matrix_image_filename.is_empty() {
            status = write_lp_matrix_pic_to_file(&o, matrix_image_filename.as_bytes(), &self.model_.lp_);
            if status != HighsStatus::Ok {
                return status;
            }
        }
        if !hessian_image_filename.is_empty() {
            status = write_hessian_pic_to_file(&o, hessian_image_filename.as_bytes(), &self.model_.hessian_);
        }
        status
    }

    /// `readBasis(filename)`.
    pub fn read_basis(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let mut return_status = HighsStatus::Ok;
        // Try to read basis file into read_basis
        let mut read_basis = self.basis_.clone();
        return_status = interpret_call_status(
            &o.log_options,
            read_basis_file(&o.log_options, &mut self.model_.lp_, &mut read_basis, filename.as_bytes()),
            return_status,
            "readBasis",
        );
        if return_status != HighsStatus::Ok {
            return return_status;
        }
        // Basis read OK: check whether it's consistent with the LP
        if !is_basis_consistent(&self.model_.lp_, &read_basis) {
            highs_log_user(&o.log_options, HighsLogType::Error, "readBasis: invalid basis\n", &[]);
            return HighsStatus::Error;
        }
        // Update the HiGHS basis and invalidate any simplex basis for the model
        self.basis_ = read_basis;
        self.basis_.valid = true;
        self.basis_.useful = true;
        drop(o);
        self.new_highs_basis();
        HighsStatus::Ok
    }

    /// `writeModel(filename)`.
    pub fn write_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        self.write_local_model_of(LocalModel::Incumbent, filename)
    }

    /// `writePresolvedModel(filename)`.
    pub fn write_presolved_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        self.write_local_model_of(LocalModel::Presolved, filename)
    }

    /// `writeIisModel(filename)`: computes the IIS (if needed) and writes
    /// its model.
    pub fn write_iis_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let return_status = self.get_iis_interface();
        if return_status == HighsStatus::Error {
            return return_status;
        }
        self.write_local_model_of(LocalModel::Iis, filename)
    }

    /// `writeLocalModel(model, filename)` for a model that is not this
    /// object's own.
    pub fn write_local_model(&mut self, model: &mut HighsModel, filename: &str) -> HighsStatus {
        self.write_local_model_of(LocalModel::Other(model), filename)
    }

    fn local_model<'a>(&'a mut self, which: &'a mut LocalModel<'_>) -> &'a mut HighsModel {
        match which {
            LocalModel::Incumbent => &mut self.model_,
            LocalModel::Presolved => &mut self.presolved_model_,
            LocalModel::Iis => &mut self.iis_.model_,
            LocalModel::Other(m) => m,
        }
    }

    /// `writeLocalModel(model, filename)`: `which` names the model.
    pub fn write_local_model_of(&mut self, mut which: LocalModel<'_>, filename: &str) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let log_options = &o.log_options;
        let mut return_status = HighsStatus::Ok;
        {
            let model = self.local_model(&mut which);
            let lp = &mut model.lp_;
            // Dimensions in a_matrix_ may not be set, so take them from lp
            lp.set_matrix_dimensions();
            // Normalise names according to file type
            let file_type = get_file_type(filename);
            let call_status = normalise_names(log_options, lp, file_type);
            return_status = interpret_call_status(log_options, call_status, return_status, "normaliseNames");
            // Ensure that the LP is column-wise
            lp.ensure_colwise();
            if !lp.legal_dimensions(b"writeLocalModel", log_options) {
                return HighsStatus::Error;
            }
            if model.hessian_.dim_ > 0 && !model.hessian_.legal_dimensions(log_options) {
                return HighsStatus::Error;
            }
            let lp = &mut model.lp_;
            let call_status = lp.a_matrix_.assess_start(log_options);
            if call_status == HighsStatus::Error {
                return call_status;
            }
            let call_status = lp.a_matrix_.assess_index_bounds(log_options);
            if call_status == HighsStatus::Error {
                return call_status;
            }
        }
        // Check for repeated column or row names that would corrupt the file
        let col_duplicate = {
            let lp = &mut self.local_model(&mut which).lp_;
            let names = std::mem::take(&mut lp.col_names_);
            let d = lp.col_hash_.has_duplicate(&names);
            lp.col_names_ = names;
            d
        };
        if col_duplicate {
            highs_log_user(log_options, HighsLogType::Error, "Model has repeated column names\n", &[]);
            drop(o);
            return self.return_from_highs(HighsStatus::Error);
        }
        let row_duplicate = {
            let lp = &mut self.local_model(&mut which).lp_;
            let names = std::mem::take(&mut lp.row_names_);
            let d = lp.row_hash_.has_duplicate(&names);
            lp.row_names_ = names;
            d
        };
        if row_duplicate {
            highs_log_user(log_options, HighsLogType::Error, "Model has repeated row names\n", &[]);
            drop(o);
            return self.return_from_highs(HighsStatus::Error);
        }
        if filename.is_empty() {
            // Empty file name: report model on logging stream
            let model = std::mem::take(self.local_model(&mut which));
            self.report_model(&model);
            *self.local_model(&mut which) = model;
        } else {
            let model = self.local_model(&mut which);
            if model.hessian_.is_oracle() {
                highs_log_user(
                    log_options,
                    HighsLogType::Error,
                    "Cannot write QP to an %s file with Hessian represented via an oracle\n",
                    &[s(&get_filename_ext(filename))],
                );
                drop(o);
                return self.return_from_highs(HighsStatus::Error);
            }
            // (The matrix is column-wise and any Hessian triangular: asserted.)
            let Some(mut writer) = Filereader::get_filereader(log_options, filename.as_bytes()) else {
                highs_log_user(log_options, HighsLogType::Error, "Model file %s not supported\n", &[s(filename)]);
                return HighsStatus::Error;
            };
            highs_log_user(log_options, HighsLogType::Info, "Writing the model to %s\n", &[s(filename)]);
            return_status = interpret_call_status(
                log_options,
                writer.write_model_to_file(&o, filename.as_bytes(), model),
                return_status,
                "writeModelToFile",
            );
            drop(writer);
        }
        drop(o);
        self.return_from_highs(return_status)
    }

    /// `writeBasis(filename)`.
    pub fn write_basis(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let mut return_status = HighsStatus::Ok;
        let mut file_type = HighsFileType::Full;
        let (call_status, file) = self.open_write_file(filename, "writeBasis", &mut file_type);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let file = file.expect("open file");
        let call_status = normalise_names(&o.log_options, &mut self.model_.lp_, HighsFileType::Mps);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "normaliseNames");
        if !filename.is_empty() {
            if !self.basis_.valid {
                highs_log_user(
                    &o.log_options,
                    HighsLogType::Warning,
                    "No basis to write: generated null basis file %s\n",
                    &[s(filename)],
                );
                return_status = HighsStatus::Warning;
            } else {
                highs_log_user(&o.log_options, HighsLogType::Info, "Writing the basis to %s\n", &[s(filename)]);
            }
        }
        write_basis_file(Some(&file.stream), &o, &self.model_.lp_, &self.basis_);
        drop(file);
        return_status
    }

    // ------------------------------------------------------------------
    // Stage 8c: presolve, run and the optimisation family

    /// `presolve()`. For a model that is not empty this ends in
    /// `runPresolve`'s call into the presolve component (Phase 9), except
    /// for the returns before it.
    pub fn presolve(&mut self) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        {
            let o = opt_rc.borrow();
            if self.model_.lp_.needs_mods(o.infinite_cost) {
                highs_log_user(
                    &o.log_options,
                    HighsLogType::Error,
                    "Model contains infinite costs or semi-variables, so cannot be presolved independently\n",
                    &[],
                );
                return HighsStatus::Error;
            }
            if self.model_.is_qp() {
                highs_log_user(
                    &o.log_options,
                    HighsLogType::Error,
                    "Model is a QP, for which no presolve techniques are implemented\n",
                    &[],
                );
                return HighsStatus::Error;
            }
        }
        let mut return_status;
        self.report_model_stats();
        self.clear_presolve();
        if self.model_.is_empty() {
            self.model_presolve_status_ = HighsPresolveStatus::NotReduced;
            let o = opt_rc.borrow();
            report_presolve_reductions(
                &o.log_options,
                self.model_presolve_status_,
                &self.model_.lp_,
                self.presolve_.get_reduced_problem(),
            );
        } else {
            let force_presolve = true;
            // make sure scheduler is initialized before calling presolve,
            // since MIP presolve may use parallelism
            return_status = self.initialize_multi_threading();
            if return_status != HighsStatus::Ok {
                return return_status;
            }
            let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
            let already_profiling = self.profiling_.is_some();
            if !already_profiling {
                self.initialize_profiling(Some(profiling));
            }
            // If problem is a MIP and solve_relaxation is true, it's
            // natural to force LP presolve (cf #2234)
            let force_lp_presolve = opt_rc.borrow().solve_relaxation;
            self.model_presolve_status_ = self.run_presolve(force_lp_presolve, force_presolve);
            if !already_profiling {
                self.clear_profiling();
            }
        }

        let mut using_reduced_lp = false;
        match self.model_presolve_status_ {
            HighsPresolveStatus::NotPresolved => {
                // Shouldn't happen (asserted)
                return_status = HighsStatus::Error;
            }
            HighsPresolveStatus::NotReduced
            | HighsPresolveStatus::Infeasible
            | HighsPresolveStatus::Reduced
            | HighsPresolveStatus::ReducedToEmpty
            | HighsPresolveStatus::UnboundedOrInfeasible => {
                // All OK
                if self.model_presolve_status_ == HighsPresolveStatus::Infeasible {
                    // Infeasible model, so indicate that the incumbent model
                    // is known as such
                    self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::Infeasible);
                } else if self.model_presolve_status_ == HighsPresolveStatus::NotReduced {
                    // No reduction, so fill Highs presolved model with the
                    // incumbent model
                    self.presolved_model_ = self.model_.clone();
                } else if self.model_presolve_status_ == HighsPresolveStatus::Reduced
                    || self.model_presolve_status_ == HighsPresolveStatus::ReducedToEmpty
                {
                    // Nontrivial reduction, so fill Highs presolved model
                    // with the presolved model
                    using_reduced_lp = true;
                }
                return_status = HighsStatus::Ok;
            }
            HighsPresolveStatus::Timeout => {
                // Timeout, so assume that it's OK to fill the Highs
                // presolved model with the presolved model, but return
                // warning.
                using_reduced_lp = true;
                return_status = HighsStatus::Warning;
            }
            _ => {
                // (kOutOfMemory, kException or kMatrixValueError: asserted)
                let model_status = if self.model_presolve_status_ == HighsPresolveStatus::OutOfMemory {
                    HighsModelStatus::MemoryLimit
                } else {
                    HighsModelStatus::PresolveError
                };
                self.set_highs_model_status_and_clear_solution_and_basis(model_status);
                return_status = HighsStatus::Error;
            }
        }
        if using_reduced_lp {
            self.presolved_model_.lp_ = self.presolve_.get_reduced_problem().clone();
            self.presolved_model_.lp_.set_matrix_dimensions();
            // The presolved model is always a minimization, so flip its
            // objective and sense to be consistent with the incumbent model
            if self.presolved_model_.lp_.sense_ != self.model_.lp_.sense_ {
                self.presolved_model_.flip_objective_and_sense();
            }
        }

        let status_string = self.presolve_status_to_string(self.model_presolve_status_);
        highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Presolve status: %s\n", &[s(&status_string)]);
        self.return_from_highs(return_status)
    }

    /// `run()`: level 0 of `Highs::run()`. The file operations associated
    /// with running HiGHS, the user objective and bound scaling, then
    /// `optimizeHighs()`.
    pub fn run(&mut self) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let mut status = HighsStatus::Ok;
        let read_solution_file = opt_rc.borrow().read_solution_file.clone();
        if !read_solution_file.is_empty() {
            status = self.read_solution(&read_solution_file, K_SOLUTION_STYLE_RAW as HighsInt);
        }
        let read_basis_file = opt_rc.borrow().read_basis_file.clone();
        if !read_basis_file.is_empty() {
            status = self.read_basis(&read_basis_file);
        }
        let write_model_file = opt_rc.borrow().write_model_file.clone();
        if !write_model_file.is_empty() {
            status = self.write_model(&write_model_file);
        }

        if status != HighsStatus::Ok {
            return status;
        }

        self.report_model_stats();

        // Apply any user objective and bound scaling
        let mut user_scale_data = HighsUserScaleData::default();
        if self.user_scale(&mut user_scale_data) == HighsStatus::Error {
            return HighsStatus::Error;
        }

        // Determine coefficient ranges and possibly warn the user about
        // excessive values, obtaining suggested values for
        // user_objective_scale and user_bound_scale
        self.model_.lp_.a_matrix_.ensure_colwise();
        {
            let options = opt_rc.borrow();
            if options.log_options.output_flag() {
                assess_excessive_objective_bound_scaling(&options, &self.model_, &mut user_scale_data);
            }
        }

        {
            let options = opt_rc.borrow();
            let matrix_limits = self.node_matrix_limits(&options);
            if self.assessed_node_matrix_.is_some() && self.assessed_node_matrix_ != matrix_limits {
                self.ekk_instance_.invalidate_basis_matrix();
            }
            let reuse_assessment = self.ekk_instance_.status_.has_nla
                && self.ekk_instance_.nla_lp_incumbent_
                && matrix_limits.is_some()
                && self.assessed_node_matrix_ == matrix_limits;
            // The LP has already passed admission. The bound and cost
            // mutation APIs assess each changed value before storing it.
            // A matrix edit or different admission limits require a rescan.
            if !reuse_assessment {
                status = self.model_.assess(&options);
            }
            self.assessed_node_matrix_ = matrix_limits.filter(|_| status == HighsStatus::Ok);
            self.ekk_instance_.node_reoptimization = self.assessed_node_matrix_.is_some();
        }
        if status != HighsStatus::Ok {
            let text = self.highs_status_to_string(status);
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Highs::run: model_.assess returns status %s\n",
                &[s(&text)],
            );
            // Undo any user objective and bound scaling, so that the
            // incumbent model isn't left scaled
            self.user_unscale(&mut user_scale_data);
            return HighsStatus::Error;
        }

        // Optimize the model in the Highs instance
        status = self.optimize_highs();

        // Undo any user objective and bound scaling, even if
        // optimizeHighs() has returned an error, so that the incumbent
        // model isn't left scaled
        let unscale_status = self.user_unscale(&mut user_scale_data);
        if status == HighsStatus::Error {
            return status;
        }
        if unscale_status == HighsStatus::Error {
            return HighsStatus::Error;
        }

        // Assume that run data are valid
        self.run_data_.valid = true;

        let write_iis_model_file = opt_rc.borrow().write_iis_model_file.clone();
        if !write_iis_model_file.is_empty() {
            status = self.write_iis_model(&write_iis_model_file);
        }
        let solution_file = opt_rc.borrow().solution_file.clone();
        if !solution_file.is_empty() {
            let style = opt_rc.borrow().write_solution_style;
            status = self.write_solution(&solution_file, style);
        }
        let write_basis_file = opt_rc.borrow().write_basis_file.clone();
        if !write_basis_file.is_empty() {
            status = self.write_basis(&write_basis_file);
        }

        status
    }

    fn node_matrix_limits(&self, options: &HighsOptions) -> Option<[u64; 7]> {
        (self.rust_node_reoptimization_
            && options.solver == K_SIMPLEX_STRING
            && options.presolve == K_HIGHS_OFF_STRING
            && options.threads == 1
            && options.parallel == K_HIGHS_OFF_STRING
            && options.simplex_strategy == K_SIMPLEX_STRATEGY_DUAL
            && options.use_warm_start
            && options.cost_scale_factor == 0
            && options.user_objective_scale == 0
            && options.user_bound_scale == 0
            && !options.icrash
            && !options.log_options.output_flag()
            && !self.model_.lp_.has_infinite_cost_
            && !self.model_.is_mip()
            && !self.model_.is_qp()
            && self.multi_linear_objective_.is_empty())
        .then_some([
            options.small_matrix_value.to_bits(), options.large_matrix_value.to_bits(),
            options.simplex_scale_strategy as u64, options.factor_pivot_threshold.to_bits(),
            options.factor_pivot_tolerance.to_bits(),
            options.infinite_bound.to_bits(),
            options.infinite_cost.to_bits(),
        ])
    }

    /// `optimizeHighs()`: level 1 of `Highs::run()`. Any "mods" are applied
    /// in `calledOptimizeModel()`, since they depend on the objective of
    /// each optimization.
    pub(crate) fn optimize_highs(&mut self) -> HighsStatus {
        self.log_header();
        if !self.multi_linear_objective_.is_empty() {
            self.multiobjective_solve()
        } else {
            self.optimize_model()
        }
    }

    /// `optimizeLp()`: solve what's in `model_.lp_` (no Hessian, no
    /// semi-variables and no linear objectives: asserted).
    #[allow(dead_code)] // called by the MIP solver (Phase 11)
    pub(crate) fn optimize_lp(&mut self) -> HighsStatus {
        self.log_header();
        self.optimize_model_try_catch()
    }

    /// `optimizeModel()`: level 2a of `Highs::run()`.
    pub(crate) fn optimize_model(&mut self) -> HighsStatus {
        self.log_header();
        let status = self.initialize_multi_threading();
        if status != HighsStatus::Ok {
            return status;
        }

        let already_profiling = self.profiling_.is_some();
        if !already_profiling {
            let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
            if self.ekk_instance_.node_reoptimization && self.options_.borrow().log_dev_level.get() == 0 {
                // The run and limit clocks use HighsTimer. This optional
                // record only supplies development-level profiling output.
                self.set_profiling(profiling);
            } else {
                self.initialize_profiling(Some(profiling));
            }
        }
        let status = self.optimize_model_try_catch();
        if !already_profiling {
            self.report_profiling();
            self.clear_profiling();
        }
        status
    }

    /// `optimizeModelTryCatch()`. The original wraps
    /// `calledOptimizeModel()` in a `try` block. A `std::exception` sets
    /// the model status to `kMemoryLimit` (out of memory) or `kSolveError`,
    /// a `HighsTask::Interrupt` logs "HighsTask interrupt in
    /// calledOptimizeModel" and sets `kSolveError`; both then clear
    /// `optimize_model_running_`, stop every running clock, clear the
    /// solver data keeping that model status, return `kError` and undo the
    /// mods. Exceptions thrown by the solvers are caught by
    /// `solveCatchCall()` (HighsSolve) before they get here, and the port's
    /// code throws nothing, so those arms have no counterpart.
    ///
    /// `context.options_undo` is reset when the context is destroyed, after
    /// `returnFromOptimizeModel()`.
    pub(crate) fn optimize_model_try_catch(&mut self) -> HighsStatus {
        self.log_header();
        let mut context = OptimizeModelContext::default();
        let status = self.called_optimize_model(&mut context);
        let opt_rc = self.options_.clone();
        context.options_undo.reset(&mut opt_rc.borrow_mut());
        status
    }

    /// `calledOptimizeModel(context)`: level 2b of `Highs::run()`. Checks
    /// the options, and calls presolve and postsolve if needed.
    pub(crate) fn called_optimize_model(&mut self, context: &mut OptimizeModelContext) -> HighsStatus {
        self.log_header();

        if self.optimize_model_pre_checks(context) {
            return context.status;
        }

        // Apply all "mods" to the incumbent model, so that what follows
        // solves a model with no infinite costs, and semi-variables that
        // have either been relaxed or assessed. The mods are undone by
        // returnFromOptimizeModel() or, if returning before
        // returnFromOptimizeModel() is reached, by optimizeModelUndoMods()
        if self.optimize_model_apply_mods(context) {
            return context.status;
        }

        // This may call optimizeModel(), so optimize_model_running_ cannot
        // yet be set
        if self.optimize_model_complete_solution(context) {
            return context.status;
        }

        // From here on, optimizeModel is considered to be running
        self.optimize_model_running_ = true;

        if !self.optimize_model_prepare(context) {
            if self.model_.is_qp() {
                self.optimize_model_qp(context);
            } else if self.model_.is_mip() {
                self.optimize_model_mip(context);
            } else {
                self.optimize_model_lp(context);
            }
        }

        self.return_from_optimize_model(context)
    }

    /// `optimizeModelPreChecks(context)`.
    pub(crate) fn optimize_model_pre_checks(&mut self, context: &mut OptimizeModelContext) -> bool {
        let opt_rc = self.options_.clone();
        // Prevent optimizeModel() being called from within optimizeModel()
        if self.optimize_model_running_ {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Highs::optimizeModel() called while it is running\n",
                &[],
            );
            context.status = HighsStatus::Error;
            return true;
        }

        context.min_highs_debug_level = K_HIGHS_DEBUG_LEVEL_MIN as HighsInt;
        // kHighsDebugLevelCostly;
        // kHighsDebugLevelMax;
        if opt_rc.borrow().highs_debug_level < context.min_highs_debug_level {
            let value = context.min_highs_debug_level;
            context.options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.highs_debug_level, value);
        }

        // As exposed by #1819, retaining the name hashes generated when
        // adding names using addColName/addRowName can lead to serious
        // performance regression, so clear them now
        self.model_.lp_.clear_all_name_hash();

        if !opt_rc.borrow().use_warm_start {
            self.clear_solver();
        }
        // (With an NLA, lpFactorRowCompatible is asserted.)

        // Ensure that all vectors in the model have exactly the right size
        self.exact_resize_model();

        // (model_.assess(options_) == kOk is asserted.)

        context.status = HighsStatus::Ok;
        false
    }

    /// `optimizeModelApplyMods(context)`.
    pub(crate) fn optimize_model_apply_mods(&mut self, context: &mut OptimizeModelContext) -> bool {
        // Set undo_mods = false so that returnFromOptimizeModel() doesn't
        // undo any mods unless they are applied by this call
        context.undo_mods = false;
        if self.model_mods_applied_ {
            // Nested call to optimizeModel() from
            // completeSolutionFromDiscreteAssignment(), so the mods are
            // already applied, and must be preserved
            context.status = HighsStatus::Ok;
            return false;
        }
        // Discard any mods records copied by passModel(), for example by
        // the MIP solver's LP relaxation, so they aren't undone here
        self.model_.lp_.mods_.clear();
        if self.model_.lp_.has_infinite_cost_ {
            // If the model has infinite costs, then try to remove them
            let inf_cost_status = self.handle_inf_cost();
            if inf_cost_status != HighsStatus::Ok {
                // (kError: asserted)
                return self.return_from_optimize_model_before_running(context, HighsModelStatus::Unknown);
            }
            // recordMods
            self.model_mods_applied_ = true;
            context.undo_mods = true;
        }

        let mut made_semi_variable_mods = false;
        let opt_rc = self.options_.clone();
        if opt_rc.borrow().solve_relaxation {
            // Solving just the relaxation, so relax any semi-variables
            relax_semi_variables(&mut self.model_.lp_, &mut made_semi_variable_mods);
        } else {
            // Not solving the relaxation, so check validity of any
            // integrality, keeping a record of any bound and type
            // modifications for semi-variables
            let call_status = assess_semi_variables(&mut self.model_.lp_, &opt_rc.borrow(), &mut made_semi_variable_mods);
            if call_status == HighsStatus::Error {
                // No semi-variable mods are made when there is an error,
                // but any infinite cost mods must be undone
                return self.return_from_optimize_model_before_running(context, HighsModelStatus::SolveError);
            }
        }
        if made_semi_variable_mods {
            // recordMods
            self.model_mods_applied_ = true;
            context.undo_mods = true;
        }

        context.status = HighsStatus::Ok;
        false
    }

    /// `optimizeModelCompleteSolution(context)`.
    pub(crate) fn optimize_model_complete_solution(&mut self, context: &mut OptimizeModelContext) -> bool {
        if !self.model_.is_mip() || !self.solution_.value_valid {
            return false;
        }
        // Clear the model status, so that an error before the nested call
        // isn't returned with the model status of an earlier solve
        self.model_status_ = HighsModelStatus::Notset;
        if self.complete_solution_from_discrete_assignment() != HighsStatus::Ok {
            // Retain any (error) model status from the nested call to
            // optimizeModel()
            let model_status =
                if self.model_status_ == HighsModelStatus::Notset { HighsModelStatus::SolveError } else { self.model_status_ };
            return self.return_from_optimize_model_before_running(context, model_status);
        }
        false
    }

    /// `returnFromOptimizeModelBeforeRunning(context, model_status)`.
    pub(crate) fn return_from_optimize_model_before_running(
        &mut self,
        context: &mut OptimizeModelContext,
        model_status: HighsModelStatus,
    ) -> bool {
        self.model_status_ = model_status;
        self.invalidate_info();
        self.invalidate_run_data();
        self.invalidate_solution();
        self.invalidate_basis();
        let mut undo_status = HighsStatus::Ok;
        self.optimize_model_undo_mods(context, &mut undo_status);
        context.status = HighsStatus::Error;
        true
    }

    /// `optimizeModelUndoMods(context, return_status)`.
    pub(crate) fn optimize_model_undo_mods(&mut self, context: &mut OptimizeModelContext, return_status: &mut HighsStatus) {
        if !context.undo_mods {
            return;
        }
        // Restore any infinite costs
        self.restore_inf_cost(return_status);
        // Unapply any semi-variable modifications
        self.model_.lp_.unapply_mods();
        self.model_mods_applied_ = false;
        context.undo_mods = false;
    }

    /// `optimizeModelPrepare(context)`.
    pub(crate) fn optimize_model_prepare(&mut self, context: &mut OptimizeModelContext) -> bool {
        let opt_rc = self.options_.clone();
        // Initialise the HiGHS model status
        self.model_status_ = HighsModelStatus::Notset;
        // Clear the run info and data
        self.invalidate_info();
        self.invalidate_run_data();
        // Zero the iteration counts
        self.zero_iteration_counts();
        // Start the HiGHS run clock
        self.timer_.borrow_mut().start(0);
        // Return immediately if the model has no columns
        if self.model_.lp_.num_col_ == 0 {
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::ModelEmpty);
            context.status = HighsStatus::Ok;
            return true;
        }
        // Process the bounds, performing inward rounding of bounds on any
        // integer variables and modifying any bounds with inconsistencies
        // less than the primal feasibility tolerance, but returning
        // infeasibility if the model has any bounds with larger
        // inconsistencies
        if self.processed_bounds_finds_infeasibility() {
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::Infeasible);
            context.status = HighsStatus::Ok;
            return true;
        }
        // Ensure that the HighsLp has the matrix column-wise
        self.model_.lp_.ensure_colwise();
        if opt_rc.borrow().highs_debug_level > context.min_highs_debug_level {
            // Shouldn't have to check validity of the LP since this is done
            // when it is loaded or modified
            let call_status = self.model_.lp_.assess(&opt_rc.borrow());
            // (call_status == kOk is asserted)
            if interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "assessLp") == HighsStatus::Error {
                context.status = HighsStatus::Error;
                return true;
            }
            // Shouldn't have to check that the options settings are legal,
            // since they are checked when modified
            let o = opt_rc.borrow();
            if check_options(&o.log_options, &o.s) != OptionStatus::Ok {
                context.status = HighsStatus::Error;
                return true;
            }
        }

        if !self.model_.lp_.model_name_.is_empty() {
            highs_log_dev(
                &opt_rc.borrow().log_options,
                HighsLogType::Verbose,
                "Solving model: %s\n",
                &[Arg::S(&self.model_.lp_.model_name_)],
            );
        }

        context.status = HighsStatus::Ok;
        false
    }

    /// `optimizeModelQp(context)`: ends in the QP solvers (Phases 12 and
    /// 14).
    pub(crate) fn optimize_model_qp(&mut self, context: &mut OptimizeModelContext) {
        let opt_rc = self.options_.clone();
        // Any semi-variables have been relaxed by optimizeModelApplyMods()
        // if solving the relaxation
        if self.model_.is_mip() && !opt_rc.borrow().solve_relaxation {
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Cannot solve MIQP problems with HiGHS\n", &[]);
            context.status = HighsStatus::Error;
            return;
        }
        // Ensure that its diagonal entries are OK in the context of the
        // objective sense. It's OK to be semi-definite
        if !ok_hessian_diagonal(&opt_rc.borrow(), &self.model_.hessian_, self.model_.lp_.sense_) {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Cannot solve non-convex QP problems with HiGHS\n",
                &[],
            );
            context.status = HighsStatus::Error;
            return;
        }
        if !solver_valid_for_qp(&opt_rc.borrow().solver) {
            warn_solver_invalid(&opt_rc.borrow(), "QP");
        }
        let call_status = self.call_solve_qp("Solve incumbent QP");
        context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "callSolveQp");
    }

    /// `optimizeModelMip(context)`: ends in the MIP solver (Phase 11)
    /// unless the relaxation is solved.
    pub(crate) fn optimize_model_mip(&mut self, context: &mut OptimizeModelContext) {
        let opt_rc = self.options_.clone();
        if opt_rc.borrow().solve_relaxation {
            // Solving just the relaxation, with any semi-variables relaxed
            // by optimizeModelApplyMods()
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Solving LP relaxation since solve_relaxation is true\n",
                &[],
            );
            self.optimize_model_lp(context);
            return;
        }

        if !solver_valid_for_mip(&opt_rc.borrow().solver) {
            warn_solver_invalid(&opt_rc.borrow(), "MIP");
        }
        let call_status = self.call_solve_mip(LpWhich::Incumbent, "Solve incumbent MIP");
        context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "callSolveMip");
    }

    /// `optimizeModelLp(context)`. The original's `HighsLp* lp` (the
    /// incumbent LP, or the presolved LP after a strict reduction) is
    /// `which`.
    pub(crate) fn optimize_model_lp(&mut self, context: &mut OptimizeModelContext) {
        if self.lp_setup(context) {
            return;
        }

        let mut lp_solve_msg = String::new();
        if !self.lp_use_presolve(context, &mut lp_solve_msg) {
            if self.basis_.useful {
                refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
            }
            if self.lp_solve_original(context, LpWhich::Incumbent, &lp_solve_msg, &lp_solve_msg) {
                return;
            }
        } else {
            let mut which = LpWhich::Incumbent;
            if self.lp_presolve(context, &mut which) {
                return;
            }
            let presolve_status = self.model_presolve_status_;
            if self.lp_solve_reduced(context, presolve_status, which) {
                return;
            }
            if self.lp_postsolve(context, presolve_status) {
                return;
            }
            if self.lp_cleanup_original(context) {
                return;
            }
        }
        self.lp_finish(context);
    }

    /// `lpSetup(context)`.
    pub(crate) fn lp_setup(&mut self, context: &mut OptimizeModelContext) -> bool {
        let opt_rc = self.options_.clone();
        let lp_state = &mut context.lp_state;

        lp_state.possibly_use_log_dev_level_2 = false;
        lp_state.use_log_dev_level = opt_rc.borrow().log_dev_level.get();
        lp_state.use_output_flag = opt_rc.borrow().output_flag.get();

        let check_debug_run_call_num: HighsInt = -103757;
        let check_num_col: HighsInt = -317;
        let check_num_row: HighsInt = -714;
        if lp_state.possibly_use_log_dev_level_2
            && self.debug_optimize_call_num_ == check_debug_run_call_num
            && self.model_.lp_.num_col_ == check_num_col
            && self.model_.lp_.num_row_ == check_num_row
        {
            let message = "Entering Highs::optimizeModel(): run/col/row matching check ";
            highs_log_dev(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "%s: run %d: LP(%6d, %6d)\n",
                &[s(message), int(self.debug_optimize_call_num_), int(self.model_.lp_.num_col_), int(self.model_.lp_.num_row_)],
            );
            lp_state.use_log_dev_level = 2;
            lp_state.use_output_flag = true;
        }

        if !solver_valid_for_lp(&opt_rc.borrow().solver) {
            warn_solver_invalid(&opt_rc.borrow(), "LP");
        }

        lp_state.initial_time = self.timer_.borrow().read(0);

        lp_state.may_require_basis_postsolve = may_require_basis_postsolve(&opt_rc.borrow());

        if opt_rc.borrow().icrash {
            let icrash_status = self.lp_icrash();
            if icrash_status != HighsStatus::Ok {
                context.status = icrash_status;
                return true;
            }
        }

        // Even if options_.solver == kHighsChooseString in isolation will,
        // ultimately lead to a choice between simplex and IPM, if a basis
        // is available, simplex should surely be chosen.
        let solver_will_use_basis = {
            let o = opt_rc.borrow();
            o.solver == K_SIMPLEX_STRING || o.solver == K_HIGHS_CHOOSE_STRING
        };
        context.lp_state.solver_will_use_basis = solver_will_use_basis;

        if solver_will_use_basis {
            if !self.basis_.valid && self.solution_.value_valid {
                // There is no valid basis, but there is a valid solution,
                // so use it to construct a basis
                let call_status = self.basis_for_solution();
                context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "basisForSolution");
                if context.status == HighsStatus::Error {
                    return true;
                }
                // (basis_.valid is asserted)
            }
        } else {
            // The basis won't be used, so clear it to ensure that, after
            // any presolve the solver choice won't be over-ruled by
            // choosing simplex due to the existence of a basis - which
            // mustn't be used after a strict reduction due to presolve!
            self.basis_.clear();
        }

        false
    }

    /// `lpICrash()`. The crash point is available before IPX crossover.
    pub(crate) fn lp_icrash(&mut self) -> HighsStatus {
        use crate::presolve::icrash::{call_icrash, ICrashOptions, ICrashStrategy};
        let o = self.options_.borrow();
        let Some(strategy) = ICrashStrategy::parse(&o.icrash_strategy) else {
            highs_log_user(&o.log_options, HighsLogType::Error, "ICrash error: unknown strategy.\n", &[]);
            return HighsStatus::Error;
        };
        let crash_options = ICrashOptions {
            dualize: o.icrash_dualize,
            strategy,
            starting_weight: o.icrash_starting_weight,
            iterations: o.icrash_iterations,
            approximate_minimization_iterations: o.icrash_approx_iter,
            exact: o.icrash_exact,
            breakpoints: o.icrash_breakpoints,
            log_options: &o.log_options,
        };
        let status = call_icrash(&self.model_.lp_, &crash_options, &mut self.icrash_info_);
        if status != HighsStatus::Ok {
            return status;
        }
        self.solution_.col_value.clone_from(&self.icrash_info_.x_values);
        ub::not_ported("ICrashX::callCrossover (Phase 10)");
        HighsStatus::Error
    }

    /// `lpUsePresolve(context, lp, lp_solve_msg)` for the incumbent LP:
    /// whether presolve is to be used; if not, the message about how the
    /// LP is solved.
    pub(crate) fn lp_use_presolve(&self, context: &OptimizeModelContext, lp_solve_msg: &mut String) -> bool {
        let lp = &self.model_.lp_;
        let unconstrained_lp = lp.num_nz() == 0;
        // (lp.num_row_ || unconstrained_lp is asserted)
        let has_basis = self.basis_.useful;
        // (with a basis, its sizes are asserted; basis_.valid implies
        // basis_.useful)

        let without_presolve = self.options_.borrow().presolve == K_HIGHS_OFF_STRING;

        if !((has_basis && context.lp_state.solver_will_use_basis) || without_presolve || unconstrained_lp) {
            return true;
        }
        // Determine a coherent message about how the LP is being solved
        if unconstrained_lp {
            *lp_solve_msg = "Solving unconstrained LP".to_string();
        } else if has_basis {
            if without_presolve {
                *lp_solve_msg = "Solving LP with useful basis".to_string();
            } else {
                *lp_solve_msg = "Solving LP with useful basis so presolve not used".to_string();
            }
        } else {
            *lp_solve_msg = "Solving LP without presolve or useful basis".to_string();
        }
        false
    }

    /// `lpSolveOriginal(context, lp, lp_name, message)`.
    pub(crate) fn lp_solve_original(&mut self, context: &mut OptimizeModelContext, which: LpWhich, lp_name: &str, message: &str) -> bool {
        self.ekk_instance_.lp_name_ = lp_name.as_bytes().to_vec();
        let (call_status, time) = self.lp_timed_solve(context, which, message);
        context.lp_state.solve_original_lp_time = time;
        self.run_data_.solve_time = context.lp_state.solve_original_lp_time;
        context.status = interpret_call_status(&self.options_.borrow().log_options, call_status, context.status, "callSolveLp");
        context.status == HighsStatus::Error
    }

    /// `lpPresolve(context, presolve, lp)` with `presolve_` (the only
    /// component it is called with): `which` becomes the reduced LP after a
    /// strict reduction.
    pub(crate) fn lp_presolve(&mut self, context: &mut OptimizeModelContext, which: &mut LpWhich) -> bool {
        let opt_rc = self.options_.clone();
        // Possibly presolve - according to option_.presolve
        //
        // If solving the relaxation of a MIP, make sure that LP presolve
        // is used - so that rules assuming MIP properties are not applied.
        let presolve_clock = self.timer_.borrow().presolve_clock;
        let from_presolve_time = self.timer_.borrow().read(presolve_clock);
        context.lp_state.presolve_time = -from_presolve_time;
        self.timer_.borrow_mut().start(presolve_clock);
        #[cfg(feature = "structure-trace")]
        use crate::study_trace::{lp_event, Event};
        let force_lp_presolve = true;
        #[cfg(feature = "structure-trace")]
        lp_event(|| Event::Model { name: "presolve_enter", status: None, lp: &self.model_.lp_ });
        let presolve_status = self.run_presolve(force_lp_presolve, false);
        #[cfg(feature = "structure-trace")]
        lp_event(|| Event::Model {
            name: "presolve_exit",
            status: Some(crate::lp_data::highs_solve::presolve_trace_status(presolve_status)),
            lp: if presolve_status == HighsPresolveStatus::NotReduced {
                &self.model_.lp_
            } else {
                &self.presolve_.data_.reduced_lp_
            },
        });
        // The Highs presolve status is that of presolve_
        self.model_presolve_status_ = presolve_status;
        self.timer_.borrow_mut().stop(presolve_clock);
        let to_presolve_time = self.timer_.borrow().read(presolve_clock);
        context.lp_state.presolve_time += to_presolve_time;
        self.presolve_.info_.presolve_time = context.lp_state.presolve_time;
        self.run_data_.presolve_time = context.lp_state.presolve_time;

        // Log the presolve reductions
        {
            let o = opt_rc.borrow();
            let lp = match which {
                LpWhich::Incumbent => &self.model_.lp_,
                LpWhich::Reduced => &self.presolve_.data_.reduced_lp_,
            };
            report_presolve_reductions(&o.log_options, presolve_status, lp, &self.presolve_.data_.reduced_lp_);
        }
        let reduced_lp = &self.presolve_.data_.reduced_lp_;
        self.run_data_.presolved_model_num_col = reduced_lp.num_col_;
        self.run_data_.presolved_model_num_row = reduced_lp.num_row_;
        self.run_data_.presolved_model_num_nz = reduced_lp.a_matrix_.num_nz();

        if self.lp_handle_presolve_status(context, presolve_status) {
            return true;
        }
        if presolve_status == HighsPresolveStatus::Reduced {
            if self.lp_prepare_reduced_lp(context) {
                return true;
            }
            // Subsequent steps use the reduced LP
            *which = LpWhich::Reduced;
        }
        if presolve_status == HighsPresolveStatus::ReducedToEmpty {
            self.lp_set_reduced_to_empty_solution();
        }
        false
    }

    /// `lpHandlePresolveStatus(context, presolve_status)`.
    pub(crate) fn lp_handle_presolve_status(&mut self, context: &mut OptimizeModelContext, presolve_status: HighsPresolveStatus) -> bool {
        let opt_rc = self.options_.clone();
        match presolve_status {
            HighsPresolveStatus::NotPresolved
            | HighsPresolveStatus::NotReduced
            | HighsPresolveStatus::Reduced
            | HighsPresolveStatus::ReducedToEmpty => false,
            HighsPresolveStatus::Infeasible => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::Infeasible);
                let text = self.model_status_to_string(self.model_status_);
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Info,
                    "Problem status detected on presolve: %s\n",
                    &[s(&text)],
                );
                true
            }
            HighsPresolveStatus::UnboundedOrInfeasible => {
                let text = self.model_status_to_string(HighsModelStatus::UnboundedOrInfeasible);
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Info,
                    "Problem status detected on presolve: %s\n",
                    &[s(&text)],
                );
                if opt_rc.borrow().allow_unbounded_or_infeasible {
                    self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::UnboundedOrInfeasible);
                    return true;
                }
                self.lp_resolve_unbounded_or_infeasible(context);
                true
            }
            HighsPresolveStatus::Timeout => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::TimeLimit);
                highs_log_dev(&opt_rc.borrow().log_options, HighsLogType::Warning, "Presolve reached timeout\n", &[]);
                context.status = HighsStatus::Warning;
                true
            }
            HighsPresolveStatus::OutOfMemory => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::MemoryLimit);
                context.status = HighsStatus::Error;
                true
            }
            HighsPresolveStatus::Exception => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::SolveError);
                context.status = HighsStatus::Error;
                true
            }
            HighsPresolveStatus::MatrixValueError => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::PresolveError);
                context.status = HighsStatus::Error;
                true
            }
            _ => {
                // (kNullError: asserted)
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::PresolveError);
                let text = self.presolve_status_to_string(presolve_status);
                highs_log_dev(&opt_rc.borrow().log_options, HighsLogType::Error, "Presolve returned status %s\n", &[s(&text)]);
                context.status = HighsStatus::Error;
                true
            }
        }
    }

    /// `lpResolveUnboundedOrInfeasible(context, lp)` with the incumbent LP
    /// (its only caller passes `model_.lp_`).
    pub(crate) fn lp_resolve_unbounded_or_infeasible(&mut self, context: &mut OptimizeModelContext) {
        let opt_rc = self.options_.clone();
        // Presolve has returned kUnboundedOrInfeasible, but HiGHS can't
        // return this. Use primal simplex solver on the original LP
        let mut options_undo = OptionsUndo::default();
        options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.solver, "simplex".to_string());
        options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.simplex_strategy, K_SIMPLEX_STRATEGY_PRIMAL);
        let (_, time) =
            self.lp_timed_solve(context, LpWhich::Incumbent, "Solving the original LP with primal simplex to determine infeasible or unbounded");
        context.lp_state.solve_original_lp_time = time;
        // Recover the options
        options_undo.reset(&mut opt_rc.borrow_mut());
        // Primal simplex doesn't necessarily resolve the
        // kUnboundedOrInfeasible case, as it may time out or reach the
        // iteration count (#3383), or even fail (the statuses are asserted)
        let resolved = self.model_status_ == HighsModelStatus::Infeasible || self.model_status_ == HighsModelStatus::Unbounded;
        if resolved {
            self.info_.valid = true;
        } else {
            // Unresolved, so return with result from presolve
            let text = self.model_status_to_string(self.model_status_);
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Unable to resolve whether LP is unbounded or infeasible: primal simplex yields model status of %s\n",
                &[s(&text)],
            );

            self.model_status_ = HighsModelStatus::UnboundedOrInfeasible;
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::UnboundedOrInfeasible);
        }
    }

    /// `lpPrepareReducedLp(context, lp)` with the reduced LP of `presolve_`.
    pub(crate) fn lp_prepare_reduced_lp(&mut self, context: &mut OptimizeModelContext) -> bool {
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let lp = &mut self.presolve_.data_.reduced_lp_;
        lp.origin_name_ = b"Reduced LP".to_vec();
        lp.set_matrix_dimensions();
        if K_ALLOW_DEVELOPER_ASSERT {
            // Validate the reduced LP (assessLp == kOk is asserted)
        } else {
            // Just analyse extreme values: none is changed
            lp.a_matrix_.assess_extreme_values(b"of presolved problem ", &o);
        }
        let call_status = clean_bounds(&o, lp);
        // Ignore any warning from clean bounds since the original LP is
        // still solved after presolve
        if interpret_call_status(&o.log_options, call_status, context.status, "cleanBounds") == HighsStatus::Error {
            context.status = HighsStatus::Error;
            return true;
        }
        false
    }

    /// `lpSetReducedToEmptySolution()`: a trivial optimal solution for
    /// postsolve to use.
    pub(crate) fn lp_set_reduced_to_empty_solution(&mut self) {
        self.solution_.clear();
        self.basis_.clear();
        self.basis_.debug_origin_name = b"Presolve to empty".to_vec();
        self.basis_.valid = true;
        self.basis_.alien = false;
        self.basis_.useful = true;
        self.basis_.was_alien = false;
        self.solution_.value_valid = true;
        self.solution_.dual_valid = true;
        // Optimality will not be spotted if there's no basis postsolve
        self.model_status_ = HighsModelStatus::Optimal;
    }

    /// `lpSolveReduced(context, presolve_status, lp)`.
    pub(crate) fn lp_solve_reduced(&mut self, context: &mut OptimizeModelContext, presolve_status: HighsPresolveStatus, which: LpWhich) -> bool {
        let opt_rc = self.options_.clone();
        match presolve_status {
            HighsPresolveStatus::NotPresolved => {
                return self.lp_solve_original(context, which, "Original LP", "Not presolved: solving the LP");
            }
            HighsPresolveStatus::NotReduced => {
                return self.lp_solve_original(context, which, "Unreduced LP", "Problem not reduced by presolve: solving the LP");
            }
            HighsPresolveStatus::Reduced => {
                // Solving the presolved LP with strictly reduced dimensions
                // so ensure that the Ekk instance is cleared
                self.ekk_instance_.clear();
                self.ekk_instance_.lp_name_ = b"Presolved LP".to_vec();
                // Don't try dual cut-off when solving the presolved LP, as
                // the objective values aren't correct
                let mut options_undo = OptionsUndo::default();
                options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.objective_bound, K_HIGHS_INF);
                let (call_status, time) = self.lp_timed_solve(context, which, "Solving the presolved LP");
                context.lp_state.solve_presolved_lp_time = time;
                self.run_data_.solve_time = context.lp_state.solve_presolved_lp_time;
                if self.ekk_instance_.status_.initialised_for_solve {
                    // Record the pivot threshold resulting from solving the
                    // presolved LP with simplex
                    context.lp_state.factor_pivot_threshold = self.ekk_instance_.info_.factor_pivot_threshold;
                }
                // Restore the dual objective cut-off
                options_undo.reset(&mut opt_rc.borrow_mut());
                context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "callSolveLp");
                if context.status == HighsStatus::Error {
                    return true;
                }
                let ms = self.model_status_;
                context.lp_state.no_incumbent_lp_solution_or_basis = ms == HighsModelStatus::Infeasible
                    || ms == HighsModelStatus::Unbounded
                    || ms == HighsModelStatus::UnboundedOrInfeasible
                    || ms == HighsModelStatus::TimeLimit
                    || ms == HighsModelStatus::IterationLimit
                    || ms == HighsModelStatus::Interrupt;
                if context.lp_state.no_incumbent_lp_solution_or_basis {
                    // Postsolve won't be performed, so clear the HEkk data
                    // corresponding to the (strictly reduced) presolved LP
                    // here
                    self.ekk_instance_.clear();
                    self.set_highs_model_status_and_clear_solution_and_basis(ms);
                }
            }
            HighsPresolveStatus::ReducedToEmpty => {
                self.run_data_.solve_time = 0.0;
            }
            _ => {}
        }
        false
    }

    /// `lpTimedSolve(context, lp, description, time)`: the status and the
    /// time (the original's `time` out-parameter).
    pub(crate) fn lp_timed_solve(&mut self, context: &OptimizeModelContext, which: LpWhich, description: &str) -> (HighsStatus, f64) {
        let opt_rc = self.options_.clone();
        let lp_state = &context.lp_state;
        let solve_clock = self.timer_.borrow().solve_clock;
        let mut time = -self.timer_.borrow().read(solve_clock);
        let mut options_undo = OptionsUndo::default();
        if lp_state.possibly_use_log_dev_level_2 {
            options_undo.set_cell(&opt_rc.borrow().log_dev_level, lp_state.use_log_dev_level);
            options_undo.set_cell(&opt_rc.borrow().output_flag, lp_state.use_output_flag);
        }
        #[cfg(feature = "structure-trace")]
        use crate::study_trace::{lp_event, Event};
        self.timer_.borrow_mut().start(solve_clock);
        #[cfg(feature = "structure-trace")]
        lp_event(|| Event::Model {
            name: "lp_enter", status: None,
            lp: match which {
                LpWhich::Incumbent => &self.model_.lp_,
                LpWhich::Reduced => &self.presolve_.data_.reduced_lp_,
            },
        });
        let call_status = self.call_solve_lp(which, description);
        self.timer_.borrow_mut().stop(solve_clock);
        #[cfg(feature = "structure-trace")]
        lp_event(|| {
            let lp = match which {
                LpWhich::Incumbent => &self.model_.lp_,
                LpWhich::Reduced => &self.presolve_.data_.reduced_lp_,
            };
            Event::Progress {
                name: "lp_exit", status: util_model_status_to_string(self.model_status_),
                rows: i64::from(lp.num_row_), columns: i64::from(lp.num_col_),
                pivots: self.info_.simplex_iteration_count.max(0) as u64, nodes: None,
                bound: f64::NAN, objective: self.info_.objective_function_value,
            }
        });
        options_undo.reset(&mut opt_rc.borrow_mut());
        time += self.timer_.borrow().read(solve_clock);
        (call_status, time)
    }

    /// `lpPostsolve(context, presolve, presolve_status, lp)` with
    /// `presolve_` and the incumbent LP (its only arguments).
    pub(crate) fn lp_postsolve(&mut self, context: &mut OptimizeModelContext, presolve_status: HighsPresolveStatus) -> bool {
        let opt_rc = self.options_.clone();
        // (presolve_status is kNotPresolved, kNotReduced, kReduced or
        // kReducedToEmpty: asserted)

        // Postsolve. Does nothing if there were no reductions during
        // presolve.

        // If presolve has been run assuming that there's no basis
        // postsolve - allowing sparsify to be used in presolve -
        // invalidate any basis
        if !context.lp_state.may_require_basis_postsolve {
            self.invalidate_basis();
        }
        let have_optimal_reduced_solution = presolve_status == HighsPresolveStatus::ReducedToEmpty
            || (presolve_status == HighsPresolveStatus::Reduced && self.model_status_ == HighsModelStatus::Optimal);
        let have_unknown_reduced_solution =
            presolve_status == HighsPresolveStatus::Reduced && self.model_status_ == HighsModelStatus::Unknown;
        // Record the PDLP iteration count for the presolved LP to
        // determine whether a PDLP clean-up should be carried out
        context.lp_state.presolved_lp_pdlp_iteration_count = self.info_.pdlp_iteration_count;
        let _presolved_lp_model_status = self.model_status_;
        if have_optimal_reduced_solution || have_unknown_reduced_solution {
            // (the model and presolve statuses are asserted)
            if have_unknown_reduced_solution {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Warning,
                    "Running postsolve on non-optimal solution of reduced LP\n\n",
                    &[],
                );
            }
            // If presolve is nontrivial, extract the optimal solution and
            // (any) basis for the presolved problem in order to generate
            // the solution and basis for postsolve to use to generate a
            // solution and basis that is, hopefully, optimal.
            self.presolve_.data_.recovered_solution_ = self.solution_.clone();
            self.presolve_.data_.recovered_basis_ = self.basis_.clone();

            if presolve_status == HighsPresolveStatus::Reduced {
                self.call_lp_kkt_check(LpWhich::Reduced, "Before postsolve");
            }

            let postsolve_clock = self.timer_.borrow().postsolve_clock;
            context.lp_state.postsolve_time = -self.timer_.borrow().read(postsolve_clock);
            self.timer_.borrow_mut().start(postsolve_clock);
            let postsolve_status = self.run_postsolve();
            self.timer_.borrow_mut().stop(postsolve_clock);
            context.lp_state.postsolve_time += self.timer_.borrow().read(postsolve_clock);
            self.presolve_.info_.postsolve_time = context.lp_state.postsolve_time;
            self.run_data_.postsolve_time = context.lp_state.postsolve_time;

            if postsolve_status == HighsPostsolveStatus::SolutionRecovered {
                // Indicate that nontrivial postsolve has been performed
                if presolve_status == HighsPresolveStatus::Reduced || presolve_status == HighsPresolveStatus::ReducedToEmpty {
                    highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Info, "Performed postsolve\n", &[]);
                }
                // Set solution and its status
                self.solution_.clear();
                self.solution_ = self.presolve_.data_.recovered_solution_.clone();
                self.solution_.value_valid = true;
                if !self.basis_.valid {
                    // Have a primal-dual solution, but no basis, since PDLP
                    // or IPX without crossover were used
                    self.solution_.dual_valid = true;
                    self.invalidate_basis();
                } else {
                    self.solution_.dual_valid = true;
                    // Set basis and its status
                    self.basis_.valid = true;
                    self.basis_.useful = true;
                    self.basis_.col_status = self.presolve_.data_.recovered_basis_.col_status.clone();
                    self.basis_.row_status = self.presolve_.data_.recovered_basis_.row_status.clone();
                    self.basis_.debug_origin_name.extend_from_slice(b": after postsolve");
                    context.lp_state.postsolve_recovered_basis = true;
                }
            } else {
                // Postsolve has failed, so any simplex data for the
                // presolved problem is useless
                self.ekk_instance_.clear();
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Error,
                    "Postsolve return status: %s\n",
                    &[s(util_postsolve_status_to_string(postsolve_status))],
                );
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::PostsolveError);
                context.status = HighsStatus::Error;
                return true;
            }
        } else {
            self.run_data_.postsolve_time = 0.0;
        }
        false
    }

    /// `lpCleanupOriginal(context, incumbent_lp)`.
    pub(crate) fn lp_cleanup_original(&mut self, context: &mut OptimizeModelContext) -> bool {
        let opt_rc = self.options_.clone();
        if context.lp_state.postsolve_recovered_basis {
            //
            // Hot-start the simplex solver for the incumbent LP
            //
            // Basic primal activities are wrong after postsolve, so
            // possibly skip KKT check
            let perform_kkt_check = true;
            if perform_kkt_check {
                // Possibly force debug to perform KKT check on what's
                // returned from postsolve
                let force_debug = false;
                let mut options_undo = OptionsUndo::default();
                if force_debug {
                    options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.highs_debug_level, K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt);
                }
                if debug_highs_solution(b"After returning from postsolve", &opt_rc.borrow(), &self.model_, &self.solution_, &self.basis_)
                    == HighsDebugStatus::LogicalError
                {
                    options_undo.reset(&mut opt_rc.borrow_mut());
                    context.status = HighsStatus::Error;
                    return true;
                }
                options_undo.reset(&mut opt_rc.borrow_mut());
            }
            // Save the options to allow the best simplex strategy to be used
            let mut options_undo = OptionsUndo::default();
            let full_logging = false;
            if full_logging {
                options_undo.set_cell(&opt_rc.borrow().log_dev_level, K_HIGHS_LOG_DEV_LEVEL_VERBOSE as HighsInt);
            }
            {
                let mut o = opt_rc.borrow_mut();
                // Force the use of simplex to clean up
                options_undo.set(&mut o, |o| &mut o.solver, K_SIMPLEX_STRING.to_string());
                options_undo.set(&mut o, |o| &mut o.simplex_strategy, K_SIMPLEX_STRATEGY_CHOOSE);
                // Ensure that the parallel solver isn't used
                options_undo.set(&mut o, |o| &mut o.simplex_min_concurrency, 1);
                options_undo.set(&mut o, |o| &mut o.simplex_max_concurrency, 1);
                // Use any pivot threshold resulting from solving the
                // presolved LP
                if context.lp_state.factor_pivot_threshold > 0.0 {
                    options_undo.set(&mut o, |o| &mut o.factor_pivot_threshold, context.lp_state.factor_pivot_threshold);
                }
            }
            // The basis returned from postsolve is just basic/nonbasic and
            // EKK expects a refined basis, so set it up now
            refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
            // Scrap the EKK data from solving the presolved LP
            self.ekk_instance_.invalidate();
            self.ekk_instance_.lp_name_ = b"Postsolve LP".to_vec();
            // Set up the iteration count and timing records so that adding
            // the corresponding values after callSolveLp gives difference
            context.lp_state.postsolve_iteration_count = -self.info_.simplex_iteration_count;
            let (call_status, time) =
                self.lp_timed_solve(context, LpWhich::Incumbent, "Solving the original LP from the solution after postsolve");
            context.lp_state.solve_original_lp_time = time;
            self.run_data_.postsolve_time += context.lp_state.solve_original_lp_time;
            // Determine the iteration count
            context.lp_state.postsolve_iteration_count += self.info_.simplex_iteration_count;
            //
            context.status = HighsStatus::Ok;
            context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "callSolveLp");
            // Recover the options
            options_undo.reset(&mut opt_rc.borrow_mut());
            if context.status == HighsStatus::Error {
                return true;
            }
            self.run_data_.num_simplex_iterations_after_postsolve = context.lp_state.postsolve_iteration_count;
            if context.lp_state.postsolve_iteration_count > 0 {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Info,
                    "Required %d simplex iterations after postsolve\n",
                    &[int(context.lp_state.postsolve_iteration_count)],
                );
            }
        }
        // Final chance to resolve model_status_ == kUnknown after solver
        // that doesn't yield a basis
        //
        // Possibly clean up using PDLP (a constant false in the original)
        let consider_pdlp_cleanup = false;
        if consider_pdlp_cleanup {
            let mut pdlp_cleanup_iteration_limit: HighsInt = 0;
            if self.try_pdlp_cleanup(&mut pdlp_cleanup_iteration_limit, context.lp_state.presolved_lp_pdlp_iteration_count) {
                let mut options_undo = OptionsUndo::default();
                {
                    let o = opt_rc.borrow();
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Info,
                        "Unknown model status and no basis after initial solve so use PDLP with KKT tolerance = %g and iteration limit = %d to solve the original LP from the incumbent solution after postsolve\n",
                        &[Arg::F(o.kkt_tolerance), int(pdlp_cleanup_iteration_limit)],
                    );
                }
                options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.solver, K_PDLP_STRING.to_string());
                options_undo.set(&mut opt_rc.borrow_mut(), |o| &mut o.pdlp_iteration_limit, pdlp_cleanup_iteration_limit);
                let (call_status, time) = self.lp_timed_solve(
                    context,
                    LpWhich::Incumbent,
                    "Using PDLP to solve the original LP from the solution after postsolve",
                );
                context.lp_state.solve_original_lp_time = time;
                // Recover solver and time limit option values
                options_undo.reset(&mut opt_rc.borrow_mut());
                context.status = HighsStatus::Ok;
                context.status = interpret_call_status(&opt_rc.borrow().log_options, call_status, context.status, "callSolveLp");
                if context.status == HighsStatus::Error {
                    return true;
                }
                // Update the number of PDLP iterations, since the iteration
                // count is reset to zero if PDLP is used to clean up after
                // postsolve
                self.info_.pdlp_iteration_count += context.lp_state.presolved_lp_pdlp_iteration_count;
            }
        }
        false
    }

    /// `lpFinish(context, lp)` with the incumbent LP.
    pub(crate) fn lp_finish(&mut self, context: &mut OptimizeModelContext) {
        // Cycling can yield model_status_ == HighsModelStatus::kNotset

        // Unless the model status was determined using the strictly reduced
        // LP, the HiGHS info is valid
        if !context.lp_state.no_incumbent_lp_solution_or_basis {
            self.call_lp_kkt_check(LpWhich::Incumbent, "");
            self.info_.valid = true;
        }

        self.lp_report_times(&context.lp_state);

        // Assess success according to the model status, regardless of
        // whether anything worse has happened earlier
        context.status = highs_status_from_highs_model_status(self.model_status_);
    }

    /// `lpReportTimes(lp_state)`. Every line but the "Postsolve" one prints
    /// wall-clock times, and whether a line is printed depends on them.
    pub(crate) fn lp_report_times(&self, lp_state: &LpState) {
        let o = self.options_.borrow();
        let log_options = &o.log_options;
        if !log_options.output_flag() {
            return;
        }
        let solve_time = self.timer_.borrow().read(0) - lp_state.initial_time;
        let info = HighsLogType::Info;
        if lp_state.postsolve_iteration_count < 0 {
            highs_log_dev(log_options, info, "Postsolve  : \n", &[]);
        } else {
            highs_log_dev(log_options, info, &hf("Postsolve  : %{H}\n"), &[hi(lp_state.postsolve_iteration_count)]);
        }
        if solve_time > 0.0 {
            highs_log_dev(log_options, info, "Time           : %8.2f\n", &[Arg::F(solve_time)]);
        }
        if lp_state.presolve_time > 0.0 {
            highs_log_dev(log_options, info, "Time Pre       : %8.2f\n", &[Arg::F(lp_state.presolve_time)]);
        }
        if lp_state.solve_presolved_lp_time > 0.0 {
            highs_log_dev(log_options, info, "Time PreLP     : %8.2f\n", &[Arg::F(lp_state.solve_presolved_lp_time)]);
        }
        if lp_state.solve_original_lp_time > 0.0 {
            highs_log_dev(log_options, info, "Time OriginalLP: %8.2f\n", &[Arg::F(lp_state.solve_original_lp_time)]);
        }
        if solve_time > 0.0 {
            highs_log_dev(log_options, info, "For LP %16s", &[Arg::S(&self.model_.lp_.model_name_)]);
            let mut sum_time = 0.0;
            if lp_state.presolve_time > 0.0 {
                sum_time += lp_state.presolve_time;
                let pct = f64_to_highs_int((100.0 * lp_state.presolve_time) / solve_time);
                highs_log_dev(log_options, info, &hf("    : Presolve %8.2f (%3{H}%%)"), &[Arg::F(lp_state.presolve_time), hi(pct)]);
            }
            if lp_state.solve_presolved_lp_time > 0.0 {
                sum_time += lp_state.solve_presolved_lp_time;
                let pct = f64_to_highs_int((100.0 * lp_state.solve_presolved_lp_time) / solve_time);
                highs_log_dev(
                    log_options,
                    info,
                    &hf("    : Solve presolved LP %8.2f (%3{H}%%)"),
                    &[Arg::F(lp_state.solve_presolved_lp_time), hi(pct)],
                );
            }
            if lp_state.postsolve_time > 0.0 {
                sum_time += lp_state.postsolve_time;
                let pct = f64_to_highs_int((100.0 * lp_state.postsolve_time) / solve_time);
                highs_log_dev(log_options, info, &hf("    : Postsolve %8.2f (%3{H}%%)"), &[Arg::F(lp_state.postsolve_time), hi(pct)]);
            }
            if lp_state.solve_original_lp_time > 0.0 {
                sum_time += lp_state.solve_original_lp_time;
                let pct = f64_to_highs_int((100.0 * lp_state.solve_original_lp_time) / solve_time);
                highs_log_dev(
                    log_options,
                    info,
                    &hf("    : Solve original LP %8.2f (%3{H}%%)"),
                    &[Arg::F(lp_state.solve_original_lp_time), hi(pct)],
                );
            }
            highs_log_dev(log_options, info, "\n", &[]);
            let rlv_time_difference = (sum_time - solve_time).abs() / solve_time;
            if rlv_time_difference > 0.1 {
                highs_log_dev(
                    log_options,
                    info,
                    "Strange: Solve time = %g; Sum times = %g: relative difference = %g\n",
                    &[Arg::F(solve_time), Arg::F(sum_time), Arg::F(rlv_time_difference)],
                );
            }
        }
    }

    // ----------------------------------------------------------------
    // Stage 8e: the basis and analysis API (getStandardFormLp to getIis)

    /// `getStandardFormLp(num_col, num_row, num_nz, offset, cost, rhs,
    /// start, index, value)` (each array may be null). An array shorter
    /// than what the original writes is noted (`cxx::ub`); the entries that
    /// fit are written.
    #[allow(clippy::too_many_arguments)]
    pub fn get_standard_form_lp(
        &mut self,
        num_col: &mut HighsInt,
        num_row: &mut HighsInt,
        num_nz: &mut HighsInt,
        offset: &mut f64,
        cost: Option<&mut [f64]>,
        rhs: Option<&mut [f64]>,
        start: Option<&mut [HighsInt]>,
        index: Option<&mut [HighsInt]>,
        value: Option<&mut [f64]>,
    ) -> HighsStatus {
        self.log_header();
        if !self.standard_form_valid_ {
            let status = self.form_standard_form_lp();
            // (kOk: asserted.)
            if status != HighsStatus::Ok {
                return status;
            }
        }
        *num_col = self.standard_form_cost_.len() as HighsInt;
        *num_row = self.standard_form_rhs_.len() as HighsInt;
        let m = &self.standard_form_matrix_;
        *num_nz = m.start_[*num_col as usize];
        *offset = self.standard_form_offset_;
        let what = "getStandardFormLp writes past the end of an output array";
        let nc = *num_col as usize;
        let nz = (*num_nz).max(0) as usize;
        if let Some(c) = cost {
            put_all(c, &self.standard_form_cost_[..nc], what);
        }
        if let Some(s) = start {
            put_all(s, &m.start_[..nc + 1], what);
        }
        // (index and value are written for the entries of the columns, from
        // start_[0] = 0 to start_[num_col])
        if let Some(i) = index {
            put_all(i, &m.index_[..nz], what);
        }
        if let Some(v) = value {
            put_all(v, &m.value_[..nz], what);
        }
        if let Some(r) = rhs {
            put_all(r, &self.standard_form_rhs_, what);
        }
        HighsStatus::Ok
    }

    /// `getFixedLp(lp)`: the incumbent MIP with its integer (and
    /// semi-integer, and some semi-continuous) variables fixed at the
    /// solution's values.
    pub fn get_fixed_lp(&self, lp: &mut HighsLp) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        if !self.model_.lp_.is_mip() {
            highs_log_user(&o.log_options, HighsLogType::Error, "Incumbent model is not a MIP, so cannot form fixed LP\n", &[]);
            return HighsStatus::Error;
        }
        if !self.solution_.value_valid {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Incumbent model does not have a valid solution, so cannot form fixed LP\n",
                &[],
            );
            return HighsStatus::Error;
        }
        *lp = self.model_.lp_.clone();
        let integrality: Vec<HighsVarType> = self.model_.lp_.integrality_.clone();
        lp.integrality_.clear();
        let mut num_non_conts_fractional: HighsInt = 0;
        let mut max_fractional = 0.0;
        for i_col in 0..self.model_.lp_.num_col_ as usize {
            if i_col >= self.solution_.col_value.len() {
                ub::note("getFixedLp reads past the solution's column values");
                break;
            }
            let value = self.solution_.col_value[i_col];
            // Fix integer and semi-integer variables at their value.
            // Semi-continuous variables are fixed at zero if they are closer
            // to zero than their lower bound
            if integrality[i_col] == HighsVarType::Integer
                || integrality[i_col] == HighsVarType::SemiInteger
                || (integrality[i_col] == HighsVarType::SemiContinuous && value < lp.col_lower_[i_col] - value)
            {
                let fractional = fractionality(value).0;
                if fractional > o.mip_feasibility_tolerance {
                    num_non_conts_fractional += 1;
                    max_fractional = cxx::max(fractional, max_fractional);
                }
                lp.col_lower_[i_col] = value;
                lp.col_upper_[i_col] = value;
            }
        }
        if num_non_conts_fractional != 0 {
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "Fixed LP has %d variables fixed at max fractional value of %g\n",
                &[int(num_non_conts_fractional), Arg::F(max_fractional)],
            );
            return HighsStatus::Warning;
        }
        HighsStatus::Ok
    }

    /// `getDualRay(has_dual_ray, dual_ray_value)` (`dual_ray_value` may be
    /// null).
    pub fn get_dual_ray(&mut self, has_dual_ray: &mut bool, dual_ray_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        *has_dual_ray = false;
        self.get_dual_ray_interface(has_dual_ray, dual_ray_value)
    }

    /// `getDualRaySparse(has_dual_ray, row_ep_buffer)`: BTRAN of the ray's
    /// unit vector into the caller's `HVector`. Domain (noted otherwise):
    /// the ray records have been cleared once, an invert, and a buffer of
    /// at least `num_row` entries.
    pub fn get_dual_ray_sparse(&mut self, has_dual_ray: &mut bool, row_ep_buffer: &mut HVector) -> HighsStatus {
        self.log_header();
        if !self.ekk_instance_.ray_records_set_ {
            ub::note("getDualRaySparse reads the uninitialised dual ray record");
        }
        *has_dual_ray = self.ekk_instance_.dual_ray_record_.index != K_NO_RAY_INDEX;
        if *has_dual_ray {
            self.ekk_instance_.set_nla_pointers_for_lp_and_scale_with(&self.model_.lp_);
            let i_row = self.ekk_instance_.dual_ray_record_.index;
            if !sparse_btran_in_domain(&self.ekk_instance_, &self.model_.lp_, i_row, row_ep_buffer) {
                ub::note("getDualRaySparse: BTRAN without an invert or into a buffer that is too short");
                return HighsStatus::Ok;
            }
            row_ep_buffer.clear();
            row_ep_buffer.count = 1;
            row_ep_buffer.pack_flag = true;
            row_ep_buffer.index[0] = i_row;
            row_ep_buffer.array[i_row as usize] = self.ekk_instance_.dual_ray_record_.sign as f64;
            let ekk = &self.ekk_instance_;
            ekk.simplex_nla_.btran(&self.model_.lp_, &ekk.basis_.basic_index_, row_ep_buffer, ekk.info_.row_ep_density, ekk.factor_clock());
        }
        HighsStatus::Ok
    }

    /// `getDualUnboundednessDirection(has, value)`: `A^T y` for the dual
    /// ray `y` (`value` may be null).
    pub fn get_dual_unboundedness_direction(&mut self, has_dual_unboundedness_direction: &mut bool, dual_unboundedness_direction_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        if let Some(out) = dual_unboundedness_direction_value {
            let mut dual_ray_value: Vec<f64> = vec![0.0; self.model_.lp_.num_row_ as usize];
            let status = self.get_dual_ray(has_dual_unboundedness_direction, Some(&mut dual_ray_value));
            if status != HighsStatus::Ok || !*has_dual_unboundedness_direction {
                return HighsStatus::Error;
            }
            let mut dual_unboundedness_direction: Vec<f64> = Vec::new();
            self.model_.lp_.a_matrix_.product_transpose_quad(&mut dual_unboundedness_direction, &dual_ray_value, 0);
            let n = self.model_.lp_.num_col_ as usize;
            put_all(out, &dual_unboundedness_direction[..n], "getDualUnboundednessDirection writes past the end of its output array");
        } else {
            return self.get_dual_ray(has_dual_unboundedness_direction, None);
        }
        HighsStatus::Ok
    }

    /// `getPrimalRay(has_primal_ray, primal_ray_value)` (`primal_ray_value`
    /// may be null).
    pub fn get_primal_ray(&mut self, has_primal_ray: &mut bool, primal_ray_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        *has_primal_ray = false;
        self.get_primal_ray_interface(has_primal_ray, primal_ray_value)
    }

    /// `getRanging(ranging)`.
    pub fn get_ranging(&mut self, ranging: &mut HighsRanging) -> HighsStatus {
        self.log_header();
        let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
        let already_profiling = self.profiling_.is_some();
        if !already_profiling {
            self.initialize_single_threaded_profiling(Some(profiling));
        }
        let return_status = self.get_ranging_interface();
        if !already_profiling {
            self.clear_profiling();
        }
        *ranging = self.ranging_.clone();
        return_status
    }

    /// `feasibilityRelaxation(global_lower_penalty, global_upper_penalty,
    /// global_rhs_penalty, local_lower_penalty, local_upper_penalty,
    /// local_rhs_penalty)` (the local penalties may be null).
    pub fn feasibility_relaxation(
        &mut self,
        global_lower_penalty: f64,
        global_upper_penalty: f64,
        global_rhs_penalty: f64,
        local_lower_penalty: Option<&[f64]>,
        local_upper_penalty: Option<&[f64]>,
        local_rhs_penalty: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        // (an unused std::vector<HighsInt> infeasible_row_subset)
        self.elasticity_filter(global_lower_penalty, global_upper_penalty, global_rhs_penalty, local_lower_penalty, local_upper_penalty, local_rhs_penalty, false)
    }

    /// `getIllConditioning(ill_conditioning, constraint, method,
    /// ill_conditioning_bound)` (`method` is 0 and the bound 1e-4 by
    /// default).
    pub fn get_ill_conditioning(&mut self, ill_conditioning: &mut HighsIllConditioning, constraint: bool, method: HighsInt, ill_conditioning_bound: f64) -> HighsStatus {
        // Cannot be const, as calculations ensure that the incumbent LP is
        // column-wise
        self.log_header();
        if !self.basis_.valid {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "Cannot get ill-conditioning without a valid basis\n", &[]);
            return HighsStatus::Error;
        }
        self.compute_ill_conditioning(ill_conditioning, constraint, method, ill_conditioning_bound)
    }

    /// `getObjectiveBoundScaling(suggested_objective_scale,
    /// suggested_bound_scale)`.
    pub fn get_objective_bound_scaling(&mut self, suggested_objective_scale: &mut HighsInt, suggested_bound_scale: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let mut data = HighsUserScaleData::default();
        initialise_user_scale_data(&o, &mut data);
        self.model_.lp_.a_matrix_.ensure_colwise();
        assess_excessive_objective_bound_scaling(&o, &self.model_, &mut data);
        *suggested_objective_scale = data.suggested_user_objective_scale;
        *suggested_bound_scale = data.suggested_user_bound_scale;
        HighsStatus::Ok
    }

    /// `getIis(iis)`.
    pub fn get_iis(&mut self, iis: &mut HighsIis) -> HighsStatus {
        self.log_header();
        let return_status = self.get_iis_interface();
        *iis = self.iis_.clone();
        return_status
    }

    /// `getDualObjectiveValue(dual_objective_function_value)`.
    pub fn get_dual_objective_value(&self, dual_objective_function_value: &mut f64) -> HighsStatus {
        self.log_header();
        let have_dual_objective_value = compute_dual_objective_value_model(&self.model_, &self.solution_, dual_objective_function_value);
        if have_dual_objective_value {
            HighsStatus::Ok
        } else {
            HighsStatus::Error
        }
    }

    // ----------------------------------------------------------------
    // Stage 8e: the basis and analysis API (getBasicVariables to getKappa)

    /// `getBasicVariables(basic_variables)` (`num_row` entries; null is an
    /// error).
    pub fn get_basic_variables(&mut self, basic_variables: Option<&mut [HighsInt]>) -> HighsStatus {
        self.log_header();
        let Some(basic_variables) = basic_variables else {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "getBasicVariables: basic_variables is NULL\n", &[]);
            return HighsStatus::Error;
        };
        if self.ekk_instance_.node_reoptimization && self.ekk_instance_.status_.has_invert {
            // Merely reading an existing factor needs no profiling record.
            return self.get_basic_variables_interface(basic_variables);
        }
        let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
        let already_profiling = self.profiling_.is_some();
        if !already_profiling {
            self.initialize_single_threaded_profiling(Some(profiling));
        }
        let status = self.get_basic_variables_interface(basic_variables);
        if !already_profiling {
            self.clear_profiling();
        }
        status
    }

    /// `getBasisInverseRowSparse(row, row_ep_buffer)`: BTRAN of `e_row`
    /// into the caller's `HVector`, without checks in the original. Domain
    /// (noted otherwise): an invert, `row` in range, and a buffer of at
    /// least `num_row` entries.
    pub fn get_basis_inverse_row_sparse(&mut self, row: HighsInt, row_ep_buffer: &mut HVector) -> HighsStatus {
        self.log_header();
        self.ekk_instance_.set_nla_pointers_for_lp_and_scale_with(&self.model_.lp_);
        if !sparse_btran_in_domain(&self.ekk_instance_, &self.model_.lp_, row, row_ep_buffer) {
            ub::note("getBasisInverseRowSparse: BTRAN without an invert, of a row out of range or into a buffer that is too short");
            return HighsStatus::Ok;
        }
        row_ep_buffer.clear();
        row_ep_buffer.count = 1;
        row_ep_buffer.index[0] = row;
        row_ep_buffer.array[row as usize] = 1.0;
        row_ep_buffer.pack_flag = true;
        let ekk = &self.ekk_instance_;
        ekk.simplex_nla_.btran(&self.model_.lp_, &ekk.basis_.basic_index_, row_ep_buffer, ekk.info_.row_ep_density, ekk.factor_clock());
        HighsStatus::Ok
    }

    /// `getBasisInverseRow(row, row_vector, row_num_nz, row_indices)`:
    /// row `row` of `B^{-1}` (`row_num_nz` and `row_indices` may be null).
    pub fn get_basis_inverse_row(
        &mut self,
        row: HighsInt,
        row_vector: Option<&mut [f64]>,
        row_num_nz: Option<&mut HighsInt>,
        row_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        let Some(row_vector) = row_vector else {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "getBasisInverseRow: row_vector is NULL\n", &[]);
            return HighsStatus::Error;
        };
        // row_indices can be NULL - it's the trigger that determines
        // whether they are identified or not
        let num_row = self.model_.lp_.num_row_;
        if row < 0 || row >= num_row {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Row index %{H} out of range [0, %{H}] in getBasisInverseRow\n"),
                &[hi(row), hi(num_row - 1)],
            );
            return HighsStatus::Error;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisInverseRow");
        }
        // Compute a row i of the inverse of the basis matrix by solving
        // B^Tx=e_i
        let mut rhs: Vec<f64> = vec![0.0; num_row as usize];
        rhs[row as usize] = 1.0;
        self.basis_solve_interface(&rhs, row_vector, row_num_nz, row_indices, true);
        HighsStatus::Ok
    }

    /// `getBasisInverseCol(col, col_vector, col_num_nz, col_indices)`:
    /// column `col` of `B^{-1}`.
    pub fn get_basis_inverse_col(
        &mut self,
        col: HighsInt,
        col_vector: Option<&mut [f64]>,
        col_num_nz: Option<&mut HighsInt>,
        col_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        let Some(col_vector) = col_vector else {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "getBasisInverseCol: col_vector is NULL\n", &[]);
            return HighsStatus::Error;
        };
        // col_indices can be NULL - it's the trigger that determines
        // whether they are identified or not
        let num_row = self.model_.lp_.num_row_;
        if col < 0 || col >= num_row {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Column index %{H} out of range [0, %{H}] in getBasisInverseCol\n"),
                &[hi(col), hi(num_row - 1)],
            );
            return HighsStatus::Error;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisInverseCol");
        }
        // Compute a col i of the inverse of the basis matrix by solving
        // Bx=e_i
        let mut rhs: Vec<f64> = vec![0.0; num_row as usize];
        rhs[col as usize] = 1.0;
        self.basis_solve_interface(&rhs, col_vector, col_num_nz, col_indices, false);
        HighsStatus::Ok
    }

    /// `getBasisSolve(Xrhs, solution_vector, solution_num_nz,
    /// solution_indices)`: `B x = Xrhs` (`num_row` entries of `Xrhs` are
    /// read; a shorter slice is noted).
    pub fn get_basis_solve(
        &mut self,
        xrhs: Option<&[f64]>,
        solution_vector: Option<&mut [f64]>,
        solution_num_nz: Option<&mut HighsInt>,
        solution_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.get_basis_solve_either("getBasisSolve", false, xrhs, solution_vector, solution_num_nz, solution_indices)
    }

    /// `getBasisTransposeSolve(Xrhs, solution_vector, solution_num_nz,
    /// solution_indices)`: `B^T x = Xrhs`.
    pub fn get_basis_transpose_solve(
        &mut self,
        xrhs: Option<&[f64]>,
        solution_vector: Option<&mut [f64]>,
        solution_num_nz: Option<&mut HighsInt>,
        solution_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.get_basis_solve_either("getBasisTransposeSolve", true, xrhs, solution_vector, solution_num_nz, solution_indices)
    }

    /// The common code of `getBasisSolve` and `getBasisTransposeSolve`
    /// (two copies in the original that differ only in the name and the
    /// direction).
    fn get_basis_solve_either(
        &mut self,
        method: &str,
        transpose: bool,
        xrhs: Option<&[f64]>,
        solution_vector: Option<&mut [f64]>,
        solution_num_nz: Option<&mut HighsInt>,
        solution_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        let Some(xrhs) = xrhs else {
            return self.null_argument_error(method, "Xrhs");
        };
        let Some(solution_vector) = solution_vector else {
            return self.null_argument_error(method, "solution_vector");
        };
        // solution_indices can be NULL - it's the trigger that determines
        // whether they are identified or not
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error(method);
        }
        let num_row = self.model_.lp_.num_row_;
        let rhs: Vec<f64> = read_array(Some(xrhs), num_row.max(0) as usize, "getBasisSolve/getBasisTransposeSolve read past the end of Xrhs");
        self.basis_solve_interface(&rhs, solution_vector, solution_num_nz, solution_indices, transpose);
        HighsStatus::Ok
    }

    /// `getReducedRow(row, row_vector, row_num_nz, row_indices,
    /// pass_basis_inverse_row_vector)`: row `row` of `B^{-1} A`. The
    /// incumbent matrix is made column-wise first.
    pub fn get_reduced_row(
        &mut self,
        row: HighsInt,
        row_vector: Option<&mut [f64]>,
        mut row_num_nz: Option<&mut HighsInt>,
        mut row_indices: Option<&mut [HighsInt]>,
        pass_basis_inverse_row_vector: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        // Ensure that the LP is column-wise
        self.model_.lp_.ensure_colwise();
        let Some(row_vector) = row_vector else {
            return self.null_argument_error("getReducedRow", "row_vector");
        };
        // row_indices can be NULL - it's the trigger that determines
        // whether they are identified or not pass_basis_inverse_row_vector
        // NULL - it's the trigger to determine whether it's computed or not
        let lp_num_row = self.model_.lp_.num_row_;
        if row < 0 || row >= lp_num_row {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Row index %{H} out of range [0, %{H}] in getReducedRow\n"),
                &[hi(row), hi(lp_num_row - 1)],
            );
            return HighsStatus::Error;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getReducedRow");
        }
        let num_row = lp_num_row;
        let basis_inverse_row: Vec<f64>;
        let basis_inverse_row_vector: &[f64] = match pass_basis_inverse_row_vector {
            Some(v) => v,
            None => {
                let mut rhs: Vec<f64> = vec![0.0; num_row as usize];
                rhs[row as usize] = 1.0;
                let mut b: Vec<f64> = vec![0.0; num_row as usize];
                // Form B^{-T}e_{row}
                self.basis_solve_interface(&rhs, &mut b, None, None, true);
                basis_inverse_row = b;
                &basis_inverse_row
            }
        };
        let lp = &self.model_.lp_;
        let return_indices = row_num_nz.is_some();
        if let Some(n) = row_num_nz.as_deref_mut() {
            *n = 0;
        }
        let what = "getReducedRow writes past the end of an output array";
        for col in 0..lp.num_col_ as usize {
            let mut value = 0.0;
            for el in lp.a_matrix_.start_[col]..lp.a_matrix_.start_[col + 1] {
                let r = lp.a_matrix_.index_[el as usize] as usize;
                let b = match basis_inverse_row_vector.get(r) {
                    Some(&b) => b,
                    None => {
                        ub::note("getReducedRow reads past the end of pass_basis_inverse_row_vector");
                        0.0
                    }
                };
                value += lp.a_matrix_.value_[el as usize] * b;
            }
            put(row_vector, col, 0.0, what);
            if value.abs() > K_HIGHS_TINY {
                if return_indices {
                    let n = row_num_nz.as_deref_mut().unwrap();
                    match row_indices.as_deref_mut() {
                        Some(ri) => put(ri, *n as usize, col as HighsInt, what),
                        None => ub::note("getReducedRow writes through a null row_indices"),
                    }
                    *n += 1;
                }
                put(row_vector, col, value, what);
            }
        }
        HighsStatus::Ok
    }

    /// `getReducedColumn(col, col_vector, col_num_nz, col_indices)`:
    /// `B^{-1} a_col`. The incumbent matrix is made column-wise first.
    pub fn get_reduced_column(
        &mut self,
        col: HighsInt,
        col_vector: Option<&mut [f64]>,
        col_num_nz: Option<&mut HighsInt>,
        col_indices: Option<&mut [HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        // Ensure that the LP is column-wise
        self.model_.lp_.ensure_colwise();
        let Some(col_vector) = col_vector else {
            return self.null_argument_error("getReducedColumn", "col_vector");
        };
        // col_indices can be NULL - it's the trigger that determines
        // whether they are identified or not
        let num_col = self.model_.lp_.num_col_;
        if col < 0 || col >= num_col {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Column index %{H} out of range [0, %{H}] in getReducedColumn\n"),
                &[hi(col), hi(num_col - 1)],
            );
            return HighsStatus::Error;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getReducedColumn");
        }
        let lp = &self.model_.lp_;
        let num_row = lp.num_row_;
        let mut rhs: Vec<f64> = vec![0.0; num_row as usize];
        let c = col as usize;
        for el in lp.a_matrix_.start_[c]..lp.a_matrix_.start_[c + 1] {
            rhs[lp.a_matrix_.index_[el as usize] as usize] = lp.a_matrix_.value_[el as usize];
        }
        self.basis_solve_interface(&rhs, col_vector, col_num_nz, col_indices, false);
        HighsStatus::Ok
    }

    /// `getKappa(kappa, exact, report)` (both false by default).
    pub fn get_kappa(&self, kappa: &mut f64, exact: bool, report: bool) -> HighsStatus {
        self.log_header();
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getKappa");
        }
        // (computeBasisCondition reads the matrix by the basic columns as
        // if it were column-wise)
        let lp = &self.model_.lp_;
        let m = &lp.a_matrix_;
        let in_range = self.ekk_instance_.basis_.basic_index_.iter().take(lp.num_row_.max(0) as usize).all(|&v| {
            v >= lp.num_col_ || ((v as usize) + 1 < m.start_.len() && m.start_[v as usize + 1] as usize <= m.value_.len() && m.start_[v as usize] >= 0)
        });
        if !in_range {
            ub::note("getKappa reads the matrix outside its arrays (row-wise matrix)");
            return HighsStatus::Ok;
        }
        *kappa = self.ekk_instance_.compute_basis_condition(&self.model_.lp_, exact, report);
        HighsStatus::Ok
    }

    /// `setSolution(solution)`.
    pub fn set_solution(&mut self, solution: &HighsSolution) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let mut return_status;
        let (num_col, num_row) = (self.model_.lp_.num_col_, self.model_.lp_.num_row_);
        // Determine whether a new solution will be defined. If so, the old
        // solution and any basis are cleared
        let new_primal_solution = num_col > 0 && solution.col_value.len() >= num_col as usize;
        let new_dual_solution = num_row > 0 && solution.row_dual.len() >= num_row as usize;
        let new_solution = new_primal_solution || new_dual_solution;
        if new_solution {
            self.invalidate_solver_data();
        } else {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "setSolution: User solution is rejected due to mismatch between size of col_value and row_dual vectors (%d, %d) and number of columns and rows in the model (%d, %d)\n",
                &[
                    Arg::I(solution.col_value.len() as i32 as i64),
                    Arg::I(solution.row_dual.len() as i32 as i64),
                    int(num_col),
                    int(num_row),
                ],
            );
            return HighsStatus::Error;
        }
        let o = opt_rc.borrow();
        let mut modifiable_solution = solution.clone();
        return_status = HighsStatus::Ok;
        if new_primal_solution {
            return_status = assess_user_col_values(&self.model_.lp_, &o, num_col, None, &solution.col_value, true);
            if num_row > 0 {
                modifiable_solution.row_value.resize(num_row as usize, 0.0);
                self.model_.lp_.a_matrix_.ensure_colwise();
                return_status = interpret_call_status(
                    &o.log_options,
                    calculate_row_values_quad_solution(&self.model_.lp_, &mut modifiable_solution, -1),
                    return_status,
                    "calculateRowValuesQuad",
                );
                if return_status == HighsStatus::Error {
                    return return_status;
                }
            }
            self.solution_.col_value = modifiable_solution.col_value.clone();
            self.solution_.row_value = modifiable_solution.row_value.clone();
            self.solution_.value_valid = true;
        }
        if new_dual_solution {
            if num_col > 0 {
                modifiable_solution.col_dual.resize(num_col as usize, 0.0);
                self.model_.lp_.a_matrix_.ensure_colwise();
                return_status = interpret_call_status(
                    &o.log_options,
                    calculate_col_duals_quad(&self.model_.lp_, &mut modifiable_solution),
                    return_status,
                    "calculateColDuals",
                );
                if return_status == HighsStatus::Error {
                    return return_status;
                }
            }
            self.solution_.col_dual = modifiable_solution.col_dual.clone();
            self.solution_.row_dual = modifiable_solution.row_dual.clone();
            self.solution_.dual_valid = true;
        }
        drop(o);
        self.return_from_highs(return_status)
    }

    /// `getColOrRowName(lp, is_col, index, name)` for the incumbent LP.
    pub fn get_col_or_row_name(&self, lp: &HighsLp, is_col: bool, index: HighsInt, name: &mut Vec<u8>) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let num_index = if is_col { lp.num_col_ } else { lp.num_row_ };
        let (what, short) = if is_col { ("column", "col") } else { ("row", "row") };
        if index < 0 || index >= num_index {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Index %d for %s name is outside the range [0, num_%s = %d)\n",
                &[int(index), s(what), s(short), int(num_index)],
            );
            return HighsStatus::Error;
        }
        let num_index_name = if is_col { lp.col_names_.len() } else { lp.row_names_.len() } as HighsInt;
        if index >= num_index_name {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "Index %d for %s name is outside the range [0, num_%s_name = %d)\n",
                &[int(index), s(what), s(short), int(num_index_name)],
            );
            return HighsStatus::Error;
        }
        *name = if is_col { lp.col_names_[index as usize].clone() } else { lp.row_names_[index as usize].clone() };
        HighsStatus::Ok
    }

    /// `setSolution(num_entries, index, value)`.
    pub fn set_solution_sparse(&mut self, num_entries: HighsInt, index: Option<&[HighsInt]>, value: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col == 0 {
            return HighsStatus::Ok;
        }
        if num_entries < 0 {
            return self.negative_argument_error("setSolution", "num_entries");
        }
        if index.is_some() {
            if num_entries > 0 && value.is_none() {
                return self.null_argument_error("setSolution", "value");
            }
        } else if value.is_none() {
            return self.null_argument_error("setSolution", "value");
        }
        // The entries the original reads: num_entries of index and value,
        // or num_col of value.
        let num_read = if index.is_some() { num_entries } else { num_col } as usize;
        let index = index.map(|v| read_array(Some(v), num_entries as usize, "setSolution reads past the end of index"));
        let value = read_array(value, num_read, "setSolution reads past the end of value");
        let perform_feasibility_check = false;
        let return_status = {
            let o = self.options_.borrow();
            assess_user_col_values(&self.model_.lp_, &o, num_entries, index.as_deref(), &value, perform_feasibility_check)
        };
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let mut new_solution = HighsSolution::default();
        assign_user_col_values(num_col, &mut new_solution.col_value, num_entries, index.as_deref(), &value);
        let call_status = self.set_solution(&new_solution);
        interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "setSolution")
    }

    /// `setCallback(user_callback, user_callback_data)`: the closure carries
    /// what the user data would. `callback_.clear()` sizes the input's
    /// `user_solution` by the incumbent's columns (the `Highs*` back
    /// pointer of the original). The logging copy in the log options is
    /// called with a `HighsCallbackOutput` in which only `log_type` is set
    /// (the original's other members are indeterminate there; here zero)
    /// and with no input (`nullptr` in the original; here a default one
    /// that is thrown away).
    pub fn set_callback(&mut self, user_callback: Option<HighsCallbackFunctionType>) -> HighsStatus {
        let num_col = self.get_num_col();
        {
            let mut cb = self.callback_.borrow_mut();
            cb.clear_for_num_col(num_col);
            cb.user_callback = user_callback.clone();
        }
        let mut o = self.options_.borrow_mut();
        o.log_options.user_callback = user_callback.map(|f| -> UserCallback {
            Rc::new(move |callback_type: i32, message: &[u8], log_out: &HighsCallbackLogOutput| {
                let data_out = HighsCallbackOutput { log_type: log_out.log_type as HighsInt, ..HighsCallbackOutput::default() };
                let mut data_in = HighsCallbackInput::default();
                f(callback_type, message, &data_out, &mut data_in);
            })
        });
        o.log_options.user_callback_active = false;
        HighsStatus::Ok
    }

    /// `setCallback(c_callback, user_callback_data)`: the C form converts
    /// the data to and from the C structs on each call. It needs the C API
    /// (Phase 15).
    pub fn set_callback_c(&mut self, _c_callback: HighsCCallbackType) -> HighsStatus {
        ub::not_ported("Highs::setCallback with a C callback (C API, Phase 15)");
        HighsStatus::Error
    }

    /// `startCallback(callback_type)`: the `int` and `HighsCallbackType`
    /// overloads are the same code (the port's callback types are `i32`).
    pub fn start_callback(&mut self, callback_type: i32) -> HighsStatus {
        let callback_type_ok = (K_CALLBACK_MIN..=K_CALLBACK_MAX).contains(&callback_type);
        if !callback_type_ok {
            return HighsStatus::Error;
        }
        if self.callback_.borrow().user_callback.is_none() {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Cannot start callback when user_callback not defined\n",
                &[],
            );
            return HighsStatus::Error;
        }
        self.callback_.borrow_mut().active[callback_type as usize] = true;
        // Possibly modify the logging callback activity
        if callback_type == K_CALLBACK_LOGGING {
            self.options_.borrow_mut().log_options.user_callback_active = true;
        }
        HighsStatus::Ok
    }

    /// `stopCallback(callback_type)`: both overloads (see
    /// `start_callback`).
    pub fn stop_callback(&mut self, callback_type: i32) -> HighsStatus {
        self.log_header();
        let callback_type_ok = (K_CALLBACK_MIN..=K_CALLBACK_MAX).contains(&callback_type);
        if !callback_type_ok {
            return HighsStatus::Error;
        }
        if self.callback_.borrow().user_callback.is_none() {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Warning,
                "Cannot stop callback when user_callback not defined\n",
                &[],
            );
            return HighsStatus::Warning;
        }
        self.callback_.borrow_mut().active[callback_type as usize] = false;
        // Possibly modify the logging callback activity
        if callback_type == K_CALLBACK_LOGGING {
            self.options_.borrow_mut().log_options.user_callback_active = false;
        }
        HighsStatus::Ok
    }

    /// `setBasis(basis, origin)` (`origin` is empty by default).
    pub fn set_basis(&mut self, basis: &HighsBasis, origin: &[u8]) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let num_col = self.model_.lp_.num_col_;
        let num_row = self.model_.lp_.num_row_;
        if basis.alien {
            if num_row == 0 {
                // All columns with basic status must be set nonbasic (H56:
                // neither status vector is checked against num_col)
                for i_col in 0..num_col.max(0) as usize {
                    let status = match basis.col_status.get(i_col) {
                        Some(&st) => st,
                        None => {
                            ub::note("H56: setBasis reads past the alien basis's column statuses (no rows)");
                            HighsBasisStatus::Lower
                        }
                    };
                    let new_status = if status == HighsBasisStatus::Basic { HighsBasisStatus::Nonbasic } else { status };
                    match self.basis_.col_status.get_mut(i_col) {
                        Some(st) => *st = new_status,
                        None => ub::note("H56: setBasis writes past the basis's column statuses (no rows)"),
                    }
                }
                self.basis_.alien = false;
            } else {
                if !is_basis_right_size(&self.model_.lp_, basis) {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "setBasis: User basis is rejected due to mismatch between size of column and row status vectors (%d, %d) and number of columns and rows in the model (%d, %d)\n",
                        &[
                            Arg::I(self.basis_.col_status.len() as i32 as i64),
                            Arg::I(self.basis_.row_status.len() as i32 as i64),
                            int(num_col),
                            int(num_row),
                        ],
                    );
                    return HighsStatus::Error;
                }
                let mut modifiable_basis = basis.clone();
                modifiable_basis.was_alien = true;
                // May not have profiling set up, so set it up here,
                // single-threaded
                let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
                let already_profiling = self.profiling_.is_some();
                if !already_profiling {
                    self.initialize_single_threaded_profiling(Some(profiling));
                }
                let return_status = {
                    let mut solver_object = HighsLpSolverObject::new(
                        &mut self.model_.lp_,
                        &mut modifiable_basis,
                        &mut self.solution_,
                        &mut self.info_,
                        &mut self.ekk_instance_,
                        self.callback_.clone(),
                        self.options_.clone(),
                        self.timer_.clone(),
                    );
                    if let Some(p) = self.profiling_.clone() {
                        solver_object.set_profiling(p);
                    }
                    form_simplex_lp_basis_and_factor(&mut solver_object, false)
                };
                if !already_profiling {
                    self.clear_profiling();
                }
                if return_status != HighsStatus::Ok {
                    return HighsStatus::Error;
                }
                self.basis_ = modifiable_basis;
            }
        } else {
            if !is_basis_consistent(&self.model_.lp_, basis) {
                highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "setBasis: invalid basis\n", &[]);
                return HighsStatus::Error;
            }
            self.basis_ = basis.clone();
        }
        self.basis_.valid = true;
        self.basis_.useful = true;
        if !origin.is_empty() {
            self.basis_.debug_origin_name = origin.to_vec();
        }
        // (A nonempty origin name and a basis that is not alien: asserted.)
        if self.basis_.was_alien {
            highs_log_dev(
                &opt_rc.borrow().log_options,
                HighsLogType::Info,
                "Highs::setBasis Was alien = %-5s; Id = %9d; UpdateCount = %4d; Origin (%s)\n",
                &[
                    s(highs_bool_to_string(self.basis_.was_alien, 2)),
                    int(self.basis_.debug_id),
                    int(self.basis_.debug_update_count),
                    Arg::S(&self.basis_.debug_origin_name),
                ],
            );
        }
        let options = opt_rc.borrow();
        let limits = self.node_matrix_limits(&options);
        if !basis.alien && limits.is_some() && self.assessed_node_matrix_ == limits {
            self.ekk_instance_.set_node_basis(&self.model_.lp_, basis, options.simplex_dual_edge_weight_strategy);
        } else {
            self.ekk_instance_.clear_node_bases();
            self.new_highs_basis();
        }
        HighsStatus::Ok
    }

    /// `setBasis()`.
    pub fn set_basis_none(&mut self) -> HighsStatus {
        self.log_header();
        self.invalidate_basis();
        self.new_highs_basis();
        HighsStatus::Ok
    }

    /// `putIterate()`: saves the simplex iterate (invert, basis, edge
    /// weights) in the NLA.
    pub fn put_iterate(&mut self) -> HighsStatus {
        // Check that there is a simplex iterate to put
        if !self.ekk_instance_.status_.has_invert {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "putIterate: no simplex iterate to put\n", &[]);
            return HighsStatus::Error;
        }
        self.ekk_instance_.put_iterate();
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `getIterate()`: restores the saved simplex iterate and its HiGHS
    /// basis.
    pub fn get_iterate(&mut self) -> HighsStatus {
        // Check that there is a simplex iterate to get
        if !self.ekk_instance_.status_.initialised_for_new_lp {
            highs_log_user(&self.options_.borrow().log_options, HighsLogType::Error, "getIterate: no simplex iterate to get\n", &[]);
            return HighsStatus::Error;
        }
        // (Port only: the saved iterate is not cleared when the model
        // changes; restored into an LP of other dimensions, its basis and
        // invert are read past their arrays by getHighsBasis and the solves)
        {
            let nla = &self.ekk_instance_.simplex_nla_;
            let it = &nla.simplex_iterate_;
            let (nc, nr) = (self.model_.lp_.num_col_, self.model_.lp_.num_row_);
            if it.valid_
                && (it.basis_.basic_index_.len() != nr.max(0) as usize
                    || it.basis_.nonbasic_flag_.len() != (nc + nr).max(0) as usize
                    || nla.factor_.num_row != nr)
            {
                ub::note("getIterate restores a simplex iterate of an LP of other dimensions");
            }
        }
        let call_status = self.ekk_instance_.get_iterate();
        if call_status != HighsStatus::Ok {
            return call_status;
        }
        // Get the corresponding HiGHS basis
        self.basis_ = self.ekk_instance_.get_highs_basis(&self.model_.lp_);
        // Clear everything else
        self.invalidate_model_status_solution_and_info();
        self.return_from_highs(HighsStatus::Ok)
    }

    // ------------------------------------------------------------------
    // Stage 8d: model changes

    /// `addCol(cost, lower_bound, upper_bound, num_new_nz, indices,
    /// values)`.
    pub fn add_col(
        &mut self,
        cost: f64,
        lower_bound: f64,
        upper_bound: f64,
        num_new_nz: HighsInt,
        indices: Option<&[HighsInt]>,
        values: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        let starts: [HighsInt; 1] = [0];
        self.add_cols(1, Some(&[cost]), Some(&[lower_bound]), Some(&[upper_bound]), num_new_nz, Some(&starts), indices, values)
    }

    /// `addCols(num_new_col, costs, lower_bounds, upper_bounds, num_new_nz,
    /// starts, indices, values)`: the matrix of the new columns is
    /// column-wise.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cols(
        &mut self,
        num_new_col: HighsInt,
        costs: Option<&[f64]>,
        lower_bounds: Option<&[f64]>,
        upper_bounds: Option<&[f64]>,
        num_new_nz: HighsInt,
        starts: Option<&[HighsInt]>,
        indices: Option<&[HighsInt]>,
        values: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        if num_new_col < 0 {
            return self.negative_argument_error("addCols", "num_new_col");
        }
        if num_new_nz < 0 {
            return self.negative_argument_error("addCols", "num_new_nz");
        }
        if num_new_col == 0 {
            return HighsStatus::Ok;
        }
        if costs.is_none() {
            return self.null_argument_error("addCols", "costs");
        }
        if lower_bounds.is_none() {
            return self.null_argument_error("addCols", "lower_bounds");
        }
        if upper_bounds.is_none() {
            return self.null_argument_error("addCols", "upper_bounds");
        }
        if num_new_nz != 0 {
            if starts.is_none() {
                return self.null_argument_error("addCols", "starts");
            }
            if indices.is_none() {
                return self.null_argument_error("addCols", "indices");
            }
            if values.is_none() {
                return self.null_argument_error("addCols", "values");
            }
        }
        let mut return_status = HighsStatus::Ok;
        self.clear_derived_model_properties();
        let call_status = self.add_cols_interface(num_new_col, costs, lower_bounds, upper_bounds, num_new_nz, starts, indices, values);
        return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "addCols");
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `addVars(num_new_var, lower, upper)`: columns of zero cost without
    /// nonzeros.
    pub fn add_vars(&mut self, num_new_var: HighsInt, lower: Option<&[f64]>, upper: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        let return_status = HighsStatus::Ok;
        // Avoid touching entry [0] of a vector of size 0
        if num_new_var <= 0 {
            return self.return_from_highs(return_status);
        }
        let cost: Vec<f64> = vec![0.0; num_new_var as usize];
        self.add_cols(num_new_var, Some(&cost), lower, upper, 0, None, None, None)
    }

    /// `addRow(lower_bound, upper_bound, num_new_nz, indices, values)`.
    pub fn add_row(
        &mut self,
        lower_bound: f64,
        upper_bound: f64,
        num_new_nz: HighsInt,
        indices: Option<&[HighsInt]>,
        values: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        let starts: [HighsInt; 1] = [0];
        self.add_rows(1, Some(&[lower_bound]), Some(&[upper_bound]), num_new_nz, Some(&starts), indices, values)
    }

    /// `addRows(num_new_row, lower_bounds, upper_bounds, num_new_nz, starts,
    /// indices, values)`: the matrix of the new rows is row-wise.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rows(
        &mut self,
        num_new_row: HighsInt,
        lower_bounds: Option<&[f64]>,
        upper_bounds: Option<&[f64]>,
        num_new_nz: HighsInt,
        starts: Option<&[HighsInt]>,
        indices: Option<&[HighsInt]>,
        values: Option<&[f64]>,
    ) -> HighsStatus {
        self.log_header();
        if num_new_row < 0 {
            return self.negative_argument_error("addRows", "num_new_row");
        }
        if num_new_nz < 0 {
            return self.negative_argument_error("addRows", "num_new_nz");
        }
        if num_new_row == 0 {
            return HighsStatus::Ok;
        }
        if lower_bounds.is_none() {
            return self.null_argument_error("addRows", "lower_bounds");
        }
        if upper_bounds.is_none() {
            return self.null_argument_error("addRows", "upper_bounds");
        }
        if num_new_nz != 0 {
            if starts.is_none() {
                return self.null_argument_error("addRows", "starts");
            }
            if indices.is_none() {
                return self.null_argument_error("addRows", "indices");
            }
            if values.is_none() {
                return self.null_argument_error("addRows", "values");
            }
        }
        let mut return_status = HighsStatus::Ok;
        self.clear_derived_model_properties();
        let call_status = self.add_rows_interface(num_new_row, lower_bounds, upper_bounds, num_new_nz, starts, indices, values);
        return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "addRows");
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeObjectiveSense(sense)`. The check for a sense other than
    /// minimize or maximize cannot fail with the port's `ObjSense` (it can
    /// in the original, through an integer cast).
    pub fn change_objective_sense(&mut self, sense: ObjSense) -> HighsStatus {
        self.log_header();
        if !(sense == ObjSense::Minimize || sense == ObjSense::Maximize) {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "changeObjectiveSense: sense is not minimize or maximize\n",
                &[],
            );
            return HighsStatus::Error;
        }
        if (sense == ObjSense::Minimize) != (self.model_.lp_.sense_ == ObjSense::Minimize) {
            self.model_.lp_.sense_ = sense;
            // Nontrivial change
            self.clear_derived_model_properties();
            self.invalidate_model_status_solution_and_info();
        }
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `changeObjectiveOffset(offset)`.
    pub fn change_objective_offset(&mut self, offset: f64) -> HighsStatus {
        self.log_header();
        // Update the objective value
        self.info_.objective_function_value += offset - self.model_.lp_.offset_;
        self.model_.lp_.offset_ = offset;
        self.presolved_model_.lp_.offset_ += offset;
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `changeColIntegrality(col, integrality)`.
    pub fn change_col_integrality(&mut self, col: HighsInt, integrality: HighsVarType) -> HighsStatus {
        self.log_header();
        self.change_cols_integrality_by_set(1, Some(&[col]), Some(&[integrality]))
    }

    /// `changeColsIntegrality(from_col, to_col, integrality)`.
    pub fn change_cols_integrality_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, integrality: Option<&[HighsVarType]>) -> HighsStatus {
        self.log_header();
        if from_col <= to_col && integrality.is_none() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::changeColsIntegrality is out of range [0, %d)\n",
                &[int(from_col), int(to_col), int(self.model_.lp_.num_col_)],
            );
            return HighsStatus::Error;
        }
        let call_status = self.change_integrality_interface(&mut index_collection, integrality);
        let mut return_status = HighsStatus::Ok;
        return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "changeIntegrality");
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColsIntegrality(num_set_entries, set, integrality)`: the set
    /// is sorted (with its data) before it is checked, so a repeated entry
    /// is reported as a duplicate.
    pub fn change_cols_integrality_by_set(
        &mut self,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        integrality: Option<&[HighsVarType]>,
    ) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeColsIntegrality", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("changeColsIntegrality", "set");
        }
        if integrality.is_none() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        let n = num_set_entries as usize;
        // Ensure that the set and data are in ascending order
        let user_integrality = read_array(integrality, n, "changeColsIntegrality reads past the end of the integrality");
        let mut local_integrality = user_integrality.clone();
        let mut local_set = read_array(set, n, "changeColsIntegrality reads past the end of the set");
        sort_set_data_var_type(num_set_entries, &mut local_set, Some(&user_integrality), Some(&mut local_integrality));
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_set(&mut index_collection, &local_set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(
                &self.options_.borrow().log_options,
                "changeColsIntegrality",
                create_error,
                true,
                num_set_entries,
                &local_set,
                num_col,
            );
        }
        let return_status = self.change_integrality_interface(&mut index_collection, Some(&local_integrality));
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColsIntegrality(mask, integrality)`: `mask` and
    /// `integrality` are read for every column.
    pub fn change_cols_integrality_by_mask(&mut self, mask: Option<&[HighsInt]>, integrality: Option<&[HighsVarType]>) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col != 0 && mask.is_none() {
            return self.null_argument_error("changeColsIntegrality", "mask");
        }
        if num_col != 0 && integrality.is_none() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask, num_col.max(0) as usize, "changeColsIntegrality reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, num_col);
        let return_status = self.change_integrality_interface(&mut index_collection, integrality);
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColCost(col, cost)`.
    pub fn change_col_cost(&mut self, col: HighsInt, cost: f64) -> HighsStatus {
        self.change_cols_cost_by_set(1, Some(&[col]), Some(&[cost]))
    }

    /// `changeColsCost(from_col, to_col, cost)`.
    pub fn change_cols_cost_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, cost: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        if from_col <= to_col && cost.is_none() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::changeColsCost is out of range [0, %d)\n",
                &[int(from_col), int(to_col), int(self.model_.lp_.num_col_)],
            );
            return HighsStatus::Error;
        }
        let return_status = self.change_costs_interface(&mut index_collection, cost);
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColsCost(num_set_entries, set, cost)`.
    pub fn change_cols_cost_by_set(&mut self, num_set_entries: HighsInt, set: Option<&[HighsInt]>, cost: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeColsCost", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("changeColsCost", "set");
        }
        if cost.is_none() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        // Check for NULL data in "set" version of changeColsCost since
        // values are sorted with set
        if user_data_is_null(&self.options_.borrow().log_options, cost.is_none(), "column costs") {
            return HighsStatus::Error;
        }
        self.clear_derived_model_properties();
        let n = num_set_entries as usize;
        // Ensure that the set and data are in ascending order
        let user_cost = read_array(cost, n, "changeColsCost reads past the end of the costs");
        let mut local_cost = user_cost.clone();
        let mut local_set = read_array(set, n, "changeColsCost reads past the end of the set");
        sort_set_data(num_set_entries, &mut local_set, Some(&user_cost), None, None, Some(&mut local_cost), None, None);
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_set(&mut index_collection, &local_set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(
                &self.options_.borrow().log_options,
                "changeColsCost",
                create_error,
                true,
                num_set_entries,
                &local_set,
                num_col,
            );
        }
        let return_status = self.change_costs_interface(&mut index_collection, Some(&local_cost));
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColsCost(mask, cost)`: `mask` and `cost` are read for every
    /// column.
    pub fn change_cols_cost_by_mask(&mut self, mask: Option<&[HighsInt]>, cost: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col != 0 && mask.is_none() {
            return self.null_argument_error("changeColsCost", "mask");
        }
        if num_col != 0 && cost.is_none() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask, num_col.max(0) as usize, "changeColsCost reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, num_col);
        let return_status = self.change_costs_interface(&mut index_collection, cost);
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeColBounds(col, lower, upper)`.
    pub fn change_col_bounds(&mut self, col: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        self.log_header();
        self.change_cols_bounds_by_set(1, Some(&[col]), Some(&[lower]), Some(&[upper]))
    }

    /// `changeColsBounds(from_col, to_col, lower, upper)`.
    pub fn change_cols_bounds_by_range(
        &mut self,
        from_col: HighsInt,
        to_col: HighsInt,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_by_range(true, from_col, to_col, lower, upper)
    }

    /// `changeColsBounds(num_set_entries, set, lower, upper)`.
    pub fn change_cols_bounds_by_set(
        &mut self,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_by_set(true, num_set_entries, set, lower, upper)
    }

    /// `changeColsBounds(mask, lower, upper)`.
    pub fn change_cols_bounds_by_mask(&mut self, mask: Option<&[HighsInt]>, lower: Option<&[f64]>, upper: Option<&[f64]>) -> HighsStatus {
        self.change_bounds_by_mask(true, mask, lower, upper)
    }

    /// `changeRowBounds(row, lower, upper)`.
    pub fn change_row_bounds(&mut self, row: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        self.log_header();
        self.change_rows_bounds_by_set(1, Some(&[row]), Some(&[lower]), Some(&[upper]))
    }

    /// `changeRowsBounds(from_row, to_row, lower, upper)`.
    pub fn change_rows_bounds_by_range(
        &mut self,
        from_row: HighsInt,
        to_row: HighsInt,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_by_range(false, from_row, to_row, lower, upper)
    }

    /// `changeRowsBounds(num_set_entries, set, lower, upper)`.
    pub fn change_rows_bounds_by_set(
        &mut self,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        self.change_bounds_by_set(false, num_set_entries, set, lower, upper)
    }

    /// `changeRowsBounds(mask, lower, upper)`.
    pub fn change_rows_bounds_by_mask(&mut self, mask: Option<&[HighsInt]>, lower: Option<&[f64]>, upper: Option<&[f64]>) -> HighsStatus {
        self.change_bounds_by_mask(false, mask, lower, upper)
    }

    /// The common body of `changeColsBounds` and `changeRowsBounds` for an
    /// interval (the same statements with the column or row names).
    fn change_bounds_by_range(&mut self, columns: bool, from: HighsInt, to: HighsInt, lower: Option<&[f64]>, upper: Option<&[f64]>) -> HighsStatus {
        let method = if columns { "changeColsBounds" } else { "changeRowsBounds" };
        self.log_header();
        if from <= to && lower.is_none() {
            return self.null_argument_error(method, "lower");
        }
        if from <= to && upper.is_none() {
            return self.null_argument_error(method, "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let dim = if columns { self.model_.lp_.num_col_ } else { self.model_.lp_.num_row_ };
        let create_error = create_interval(&mut index_collection, from, to, dim);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::%s is out of range [0, %d)\n",
                &[int(from), int(to), s(method), int(dim)],
            );
            return HighsStatus::Error;
        }
        let return_status = if columns {
            self.change_col_bounds_interface(&mut index_collection, lower, upper)
        } else {
            self.change_row_bounds_interface(&mut index_collection, lower, upper)
        };
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// The common body of `changeColsBounds` and `changeRowsBounds` for a
    /// set.
    fn change_bounds_by_set(
        &mut self,
        columns: bool,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
    ) -> HighsStatus {
        let method = if columns { "changeColsBounds" } else { "changeRowsBounds" };
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error(method, "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error(method, "set");
        }
        if lower.is_none() {
            return self.null_argument_error(method, "lower");
        }
        if upper.is_none() {
            return self.null_argument_error(method, "upper");
        }
        self.clear_derived_model_properties();
        let n = num_set_entries as usize;
        // Ensure that the set and data are in ascending order
        let what = if columns { "changeColsBounds reads past the end of its arrays" } else { "changeRowsBounds reads past the end of its arrays" };
        let user_lower = read_array(lower, n, what);
        let user_upper = read_array(upper, n, what);
        let mut local_lower = user_lower.clone();
        let mut local_upper = user_upper.clone();
        let mut local_set = read_array(set, n, what);
        sort_set_data(num_set_entries, &mut local_set, Some(&user_lower), Some(&user_upper), None, Some(&mut local_lower), Some(&mut local_upper), None);
        let mut index_collection = HighsIndexCollection::default();
        let dim = if columns { self.model_.lp_.num_col_ } else { self.model_.lp_.num_row_ };
        let create_error = create_set(&mut index_collection, &local_set, dim);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.borrow().log_options, method, create_error, true, num_set_entries, &local_set, dim);
        }
        let return_status = if columns {
            self.change_col_bounds_interface(&mut index_collection, Some(&local_lower), Some(&local_upper))
        } else {
            self.change_row_bounds_interface(&mut index_collection, Some(&local_lower), Some(&local_upper))
        };
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// The common body of `changeColsBounds` and `changeRowsBounds` for a
    /// mask: `mask`, `lower` and `upper` are read for every column (row).
    fn change_bounds_by_mask(&mut self, columns: bool, mask: Option<&[HighsInt]>, lower: Option<&[f64]>, upper: Option<&[f64]>) -> HighsStatus {
        let method = if columns { "changeColsBounds" } else { "changeRowsBounds" };
        self.log_header();
        let dim = if columns { self.model_.lp_.num_col_ } else { self.model_.lp_.num_row_ };
        if dim != 0 && mask.is_none() {
            return self.null_argument_error(method, "mask");
        }
        if dim != 0 && lower.is_none() {
            return self.null_argument_error(method, "lower");
        }
        if dim != 0 && upper.is_none() {
            return self.null_argument_error(method, "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let what = if columns { "changeColsBounds reads past the end of the mask" } else { "changeRowsBounds reads past the end of the mask" };
        let local_mask = read_array(mask, dim.max(0) as usize, what);
        let _create_error = create_mask(&mut index_collection, &local_mask, dim);
        let return_status = if columns {
            self.change_col_bounds_interface(&mut index_collection, lower, upper)
        } else {
            self.change_row_bounds_interface(&mut index_collection, lower, upper)
        };
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `changeCoeff(row, col, value)`.
    pub fn change_coeff(&mut self, row: HighsInt, col: HighsInt, value: f64) -> HighsStatus {
        self.log_header();
        let (num_row, num_col) = (self.model_.lp_.num_row_, self.model_.lp_.num_col_);
        let opt_rc = self.options_.clone();
        if row < 0 || row >= num_row {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                &hf("Row %{H} supplied to Highs::changeCoeff is not in the range [0, %{H}]\n"),
                &[hi(row), hi(num_row)],
            );
            return HighsStatus::Error;
        }
        if col < 0 || col >= num_col {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                &hf("Col %{H} supplied to Highs::changeCoeff is not in the range [0, %{H}]\n"),
                &[hi(col), hi(num_col)],
            );
            return HighsStatus::Error;
        }
        let abs_value = value.abs();
        let large_matrix_value = opt_rc.borrow().large_matrix_value;
        if abs_value >= large_matrix_value {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "|Value| of %g supplied to Highs::changeCoeff is greater than %g\n",
                &[Arg::F(abs_value), Arg::F(large_matrix_value)],
            );
            return HighsStatus::Error;
        }
        let call_status = self.change_coeff_interface(row, col, value);
        self.return_from_highs(call_status)
    }

    /// `getObjectiveSense(sense)`.
    pub fn get_objective_sense(&self, sense: &mut ObjSense) -> HighsStatus {
        *sense = self.model_.lp_.sense_;
        HighsStatus::Ok
    }

    /// `getObjectiveOffset(offset)`.
    pub fn get_objective_offset(&self, offset: &mut f64) -> HighsStatus {
        *offset = self.model_.lp_.offset_;
        HighsStatus::Ok
    }

    /// `getCols(from_col, to_col, num_col, costs, lower, upper, num_nz,
    /// start, index, value)`: an empty interval gives no columns. Output
    /// arrays are filled as the original fills its pointers; one that is
    /// too short (written past its end in the original) is noted.
    pub fn get_cols_by_range(
        &self,
        from_col: HighsInt,
        to_col: HighsInt,
        num_col: &mut HighsInt,
        num_nz: &mut HighsInt,
        out: GetOut<'_>,
    ) -> HighsStatus {
        self.log_header();
        if from_col > to_col {
            // Empty interval
            *num_col = 0;
            *num_nz = 0;
            return HighsStatus::Ok;
        }
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::getCols is out of range [0, %d)\n",
                &[int(from_col), int(to_col), int(self.model_.lp_.num_col_)],
            );
            return HighsStatus::Error;
        }
        self.get_cols_interface(&index_collection, num_col, out, num_nz);
        HighsStatus::Ok
    }

    /// `getCols(num_set_entries, set, num_col, ...)`: the set must be
    /// strictly increasing.
    pub fn get_cols_by_set(
        &self,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        num_col: &mut HighsInt,
        num_nz: &mut HighsInt,
        out: GetOut<'_>,
    ) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("getCols", "num_set_entries");
        }
        if num_set_entries == 0 {
            // Empty interval
            *num_col = 0;
            *num_nz = 0;
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("getCols", "set");
        }
        let local_set = read_array(set, num_set_entries as usize, "getCols reads past the end of the set");
        let mut index_collection = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_col_;
        let create_error = create_set(&mut index_collection, &local_set, dim);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.borrow().log_options, "getCols", create_error, false, num_set_entries, &local_set, dim);
        }
        self.get_cols_interface(&index_collection, num_col, out, num_nz);
        HighsStatus::Ok
    }

    /// `getCols(mask, num_col, ...)`: `mask` is read for every column.
    pub fn get_cols_by_mask(&self, mask: Option<&[HighsInt]>, num_col: &mut HighsInt, num_nz: &mut HighsInt, out: GetOut<'_>) -> HighsStatus {
        self.log_header();
        let dim = self.model_.lp_.num_col_;
        if dim != 0 && mask.is_none() {
            return self.null_argument_error("getCols", "mask");
        }
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask, dim.max(0) as usize, "getCols reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, dim);
        self.get_cols_interface(&index_collection, num_col, out, num_nz);
        HighsStatus::Ok
    }

    /// `getColName(col, name)`.
    pub fn get_col_name(&self, col: HighsInt, name: &mut Vec<u8>) -> HighsStatus {
        self.log_header();
        self.get_col_or_row_name(&self.model_.lp_, true, col, name)
    }

    /// `getColByName(name, col)`.
    pub fn get_col_by_name(&mut self, name: &[u8], col: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let lp = &mut self.model_.lp_;
        if lp.col_names_.is_empty() {
            return HighsStatus::Error;
        }
        if lp.col_hash_.size() == 0 {
            lp.col_hash_.form(&lp.col_names_);
        }
        let from_method = b"Highs::getColByName";
        let is_column = true;
        get_index_from_name(&o.log_options, from_method, is_column, name, &mut lp.col_hash_, col, &lp.col_names_)
    }

    /// `getColIntegrality(col, integrality)`.
    pub fn get_col_integrality(&self, col: HighsInt, integrality: &mut HighsVarType) -> HighsStatus {
        self.log_header();
        let lp = &self.model_.lp_;
        if col < 0 || col >= lp.num_col_ {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Index %d for column integrality is outside the range [0, num_col = %d)\n",
                &[int(col), int(lp.num_col_)],
            );
            return HighsStatus::Error;
        }
        *integrality = if (col as usize) < lp.integrality_.len() { lp.integrality_[col as usize] } else { HighsVarType::Continuous };
        HighsStatus::Ok
    }

    /// `getRows(from_row, to_row, num_row, lower, upper, num_nz, start,
    /// index, value)` (`out.cost` is not used): as `getCols`.
    pub fn get_rows_by_range(
        &self,
        from_row: HighsInt,
        to_row: HighsInt,
        num_row: &mut HighsInt,
        num_nz: &mut HighsInt,
        out: GetOut<'_>,
    ) -> HighsStatus {
        self.log_header();
        if from_row > to_row {
            // Empty interval
            *num_row = 0;
            *num_nz = 0;
            return HighsStatus::Ok;
        }
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_row, to_row, self.model_.lp_.num_row_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::getRows is out of range [0, %d)\n",
                &[int(from_row), int(to_row), int(self.model_.lp_.num_row_)],
            );
            return HighsStatus::Error;
        }
        self.get_rows_interface(&index_collection, num_row, out, num_nz);
        HighsStatus::Ok
    }

    /// `getRows(num_set_entries, set, num_row, ...)`.
    pub fn get_rows_by_set(
        &self,
        num_set_entries: HighsInt,
        set: Option<&[HighsInt]>,
        num_row: &mut HighsInt,
        num_nz: &mut HighsInt,
        out: GetOut<'_>,
    ) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("getRows", "num_set_entries");
        }
        if num_set_entries == 0 {
            *num_row = 0;
            *num_nz = 0;
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("getRows", "set");
        }
        let local_set = read_array(set, num_set_entries as usize, "getRows reads past the end of the set");
        let mut index_collection = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_row_;
        let create_error = create_set(&mut index_collection, &local_set, dim);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.borrow().log_options, "getRows", create_error, false, num_set_entries, &local_set, dim);
        }
        self.get_rows_interface(&index_collection, num_row, out, num_nz);
        HighsStatus::Ok
    }

    /// `getRows(mask, num_row, ...)`: `mask` is read for every row.
    pub fn get_rows_by_mask(&self, mask: Option<&[HighsInt]>, num_row: &mut HighsInt, num_nz: &mut HighsInt, out: GetOut<'_>) -> HighsStatus {
        self.log_header();
        let dim = self.model_.lp_.num_row_;
        if dim != 0 && mask.is_none() {
            return self.null_argument_error("getRows", "mask");
        }
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask, dim.max(0) as usize, "getRows reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, dim);
        self.get_rows_interface(&index_collection, num_row, out, num_nz);
        HighsStatus::Ok
    }

    /// `getRowName(row, name)`.
    pub fn get_row_name(&self, row: HighsInt, name: &mut Vec<u8>) -> HighsStatus {
        self.log_header();
        self.get_col_or_row_name(&self.model_.lp_, false, row, name)
    }

    /// `getRowByName(name, row)`.
    pub fn get_row_by_name(&mut self, name: &[u8], row: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        let lp = &mut self.model_.lp_;
        if lp.row_names_.is_empty() {
            return HighsStatus::Error;
        }
        if lp.row_hash_.size() == 0 {
            lp.row_hash_.form(&lp.row_names_);
        }
        let from_method = b"Highs::getRowByName";
        let is_column = false;
        get_index_from_name(&o.log_options, from_method, is_column, name, &mut lp.row_hash_, row, &lp.row_names_)
    }

    /// `getCoeff(row, col, value)`.
    pub fn get_coeff(&self, row: HighsInt, col: HighsInt, value: &mut f64) -> HighsStatus {
        self.log_header();
        let (num_row, num_col) = (self.model_.lp_.num_row_, self.model_.lp_.num_col_);
        if row < 0 || row >= num_row {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Row %{H} supplied to Highs::getCoeff is not in the range [0, %{H}]\n"),
                &[hi(row), hi(num_row)],
            );
            return HighsStatus::Error;
        }
        if col < 0 || col >= num_col {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                &hf("Col %{H} supplied to Highs::getCoeff is not in the range [0, %{H}]\n"),
                &[hi(col), hi(num_col)],
            );
            return HighsStatus::Error;
        }
        self.get_coeff_interface(row, col, value);
        HighsStatus::Ok
    }

    /// `deleteCols(from_col, to_col)`: a reversed interval deletes nothing.
    pub fn delete_cols_by_range(&mut self, from_col: HighsInt, to_col: HighsInt) -> HighsStatus {
        self.log_header();
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::deleteCols is out of range [0, %d)\n",
                &[int(from_col), int(to_col), int(self.model_.lp_.num_col_)],
            );
            return HighsStatus::Error;
        }
        self.delete_cols_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `deleteCols(num_set_entries, set)`: the set must be strictly
    /// increasing.
    pub fn delete_cols_by_set(&mut self, num_set_entries: HighsInt, set: Option<&[HighsInt]>) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("deleteCols", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("deleteCols", "set");
        }
        self.clear_derived_model_properties();
        let local_set = read_array(set, num_set_entries as usize, "deleteCols reads past the end of the set");
        let mut index_collection = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_col_;
        let create_error = create_set(&mut index_collection, &local_set, dim);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.borrow().log_options, "deleteCols", create_error, false, num_set_entries, &local_set, dim);
        }
        self.delete_cols_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `deleteCols(mask)`: `mask` is read for every column and, when columns
    /// are deleted, overwritten with the new index of each kept column (-1
    /// for a deleted one).
    pub fn delete_cols_by_mask(&mut self, mask: Option<&mut [HighsInt]>) -> HighsStatus {
        self.log_header();
        let original_num_col = self.model_.lp_.num_col_;
        if original_num_col != 0 && mask.is_none() {
            return self.null_argument_error("deleteCols", "mask");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask.as_deref(), original_num_col.max(0) as usize, "deleteCols reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, original_num_col);
        self.delete_cols_interface(&mut index_collection);
        write_mask(mask, &index_collection.mask_, original_num_col, "deleteCols writes past the end of the mask");
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `deleteRows(from_row, to_row)`.
    pub fn delete_rows_by_range(&mut self, from_row: HighsInt, to_row: HighsInt) -> HighsStatus {
        self.log_header();
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_interval(&mut index_collection, from_row, to_row, self.model_.lp_.num_row_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Error,
                "Interval [%d, %d] supplied to Highs::deleteRows is out of range [0, %d)\n",
                &[int(from_row), int(to_row), int(self.model_.lp_.num_row_)],
            );
            return HighsStatus::Error;
        }
        self.delete_rows_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `deleteRows(num_set_entries, set)`.
    pub fn delete_rows_by_set(&mut self, num_set_entries: HighsInt, set: Option<&[HighsInt]>) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("deleteRows", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::Ok;
        }
        if set.is_none() {
            return self.null_argument_error("deleteRows", "set");
        }
        self.clear_derived_model_properties();
        let local_set = read_array(set, num_set_entries as usize, "deleteRows reads past the end of the set");
        let mut index_collection = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_row_;
        let create_error = create_set(&mut index_collection, &local_set, dim);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.borrow().log_options, "deleteRows", create_error, false, num_set_entries, &local_set, dim);
        }
        self.delete_rows_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `deleteRows(mask)`: as `deleteCols(mask)`.
    pub fn delete_rows_by_mask(&mut self, mask: Option<&mut [HighsInt]>) -> HighsStatus {
        self.log_header();
        let original_num_row = self.model_.lp_.num_row_;
        if original_num_row != 0 && mask.is_none() {
            return self.null_argument_error("deleteRows", "mask");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let local_mask = read_array(mask.as_deref(), original_num_row.max(0) as usize, "deleteRows reads past the end of the mask");
        let _create_error = create_mask(&mut index_collection, &local_mask, original_num_row);
        self.delete_rows_interface(&mut index_collection);
        write_mask(mask, &index_collection.mask_, original_num_row, "deleteRows writes past the end of the mask");
        self.return_from_highs(HighsStatus::Ok)
    }

    /// `scaleCol(col, scale_value)`.
    pub fn scale_col(&mut self, col: HighsInt, scale_value: f64) -> HighsStatus {
        self.log_header();
        let mut return_status = HighsStatus::Ok;
        self.clear_derived_model_properties();
        let call_status = self.scale_col_interface(col, scale_value);
        return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "scaleCol");
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `scaleRow(row, scale_value)`.
    pub fn scale_row(&mut self, row: HighsInt, scale_value: f64) -> HighsStatus {
        self.log_header();
        let mut return_status = HighsStatus::Ok;
        self.clear_derived_model_properties();
        let call_status = self.scale_row_interface(row, scale_value);
        return_status = interpret_call_status(&self.options_.borrow().log_options, call_status, return_status, "scaleRow");
        if return_status == HighsStatus::Error {
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `postsolve(solution)`.
    pub fn postsolve(&mut self, solution: &HighsSolution) -> HighsStatus {
        self.log_header();
        let basis = HighsBasis::default();
        self.postsolve_with_basis(solution, &basis)
    }

    /// `postsolve(solution, basis)`.
    pub fn postsolve_with_basis(&mut self, solution: &HighsSolution, basis: &HighsBasis) -> HighsStatus {
        self.log_header();
        let s_ = self.model_presolve_status_;
        let can_run_postsolve = s_ == HighsPresolveStatus::NotPresolved
            || s_ == HighsPresolveStatus::NotReduced
            || s_ == HighsPresolveStatus::Reduced
            || s_ == HighsPresolveStatus::ReducedToEmpty
            || s_ == HighsPresolveStatus::Timeout;
        if !can_run_postsolve {
            let text = self.presolve_status_to_string(s_);
            highs_log_user(
                &self.options_.borrow().log_options,
                HighsLogType::Warning,
                "Cannot run postsolve with presolve status: %s\n",
                &[s(&text)],
            );
            return HighsStatus::Warning;
        }
        let profiling = Rc::new(RefCell::new(HighsProfiling::default()));
        let already_profiling = self.profiling_.is_some();
        if !already_profiling {
            self.initialize_single_threaded_profiling(Some(profiling));
        }
        let return_status = self.call_run_postsolve(solution, basis);
        if !already_profiling {
            self.clear_profiling();
        }
        self.return_from_highs(return_status)
    }

    /// `writeSolution(filename, style)` (`style` is `kSolutionStyleRaw` by
    /// default).
    pub fn write_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        self.log_header();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let mut return_status = HighsStatus::Ok;
        let mut file_type = HighsFileType::Full;
        let (call_status, file) = self.open_write_file(filename, "writeSolution", &mut file_type);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::Error {
            return return_status;
        }
        let file = file.expect("open file");
        let call_status = normalise_names(&o.log_options, &mut self.model_.lp_, HighsFileType::Mps);
        return_status = interpret_call_status(&o.log_options, call_status, return_status, "normaliseNames");
        if !filename.is_empty() {
            highs_log_user(&o.log_options, HighsLogType::Info, "Writing the solution to %s\n", &[s(filename)]);
        }
        write_solution_file(
            Some(&file.stream),
            &o,
            &self.model_,
            &self.basis_,
            &self.solution_,
            &self.info_,
            self.model_status_,
            style,
        );
        if style == K_SOLUTION_STYLE_SPARSE as HighsInt {
            return Self::return_from_write_solution(file, return_status);
        }
        if style == K_SOLUTION_STYLE_RAW as HighsInt {
            highs_fprintf_string(Some(&file.stream), &o.log_options, b"\n# Basis\n");
            write_basis_file(Some(&file.stream), &o, &self.model_.lp_, &self.basis_);
        }
        if o.ranging == K_HIGHS_ON_STRING {
            if self.model_.is_mip() || self.model_.is_qp() {
                highs_log_user(&o.log_options, HighsLogType::Error, "Cannot determine ranging information for MIP or QP\n", &[]);
                return_status = HighsStatus::Error;
                return Self::return_from_write_solution(file, return_status);
            }
            drop(o);
            let call_status = self.get_ranging_interface();
            let o = opt_rc.borrow();
            return_status = interpret_call_status(&o.log_options, call_status, return_status, "getRangingInterface");
            if return_status == HighsStatus::Error {
                return Self::return_from_write_solution(file, return_status);
            }
            highs_fprintf_string(Some(&file.stream), &o.log_options, b"\n# Ranging\n");
            write_ranging_file(
                &file.stream,
                &self.model_.lp_,
                self.info_.objective_function_value,
                &self.basis_,
                &self.solution_,
                &self.ranging_,
                style,
            );
        }
        Self::return_from_write_solution(file, return_status)
    }

    /// `readSolution(filename, style)` (`style` is `kSolutionStyleRaw` by
    /// default).
    pub fn read_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        self.log_header();
        let o = self.options_.borrow();
        read_solution_file(filename.as_bytes(), &o, &mut self.model_.lp_, &mut self.basis_, &mut self.solution_, style)
    }

    /// `assessPrimalSolution(valid, integral, feasible)`.
    pub fn assess_primal_solution(&mut self, valid: &mut bool, integral: &mut bool, feasible: &mut bool) -> HighsStatus {
        self.log_header();
        let status = {
            let o = self.options_.borrow();
            assess_lp_primal_solution(b"", &o, &self.model_.lp_, &self.solution_, valid, integral, feasible)
        };
        self.solution_.value_valid = *valid;
        if *valid {
            self.info_.primal_solution_status =
                if *feasible { K_SOLUTION_STATUS_FEASIBLE as HighsInt } else { K_SOLUTION_STATUS_INFEASIBLE as HighsInt };
        } else {
            self.info_.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        }
        status
    }

    /// `highsStatusToString(status)` (the `Highs` method: "Ok", unlike the
    /// free function's "OK").
    pub fn highs_status_to_string(&self, status: HighsStatus) -> String {
        match status {
            HighsStatus::Ok => "Ok",
            HighsStatus::Warning => "Warning",
            HighsStatus::Error => "Error",
        }
        .to_string()
    }

    /// `presolveStatusToString(presolve_status)`. The statuses without a
    /// case take the default branch (asserted off in the original).
    pub fn presolve_status_to_string(&self, presolve_status: HighsPresolveStatus) -> String {
        match presolve_status {
            HighsPresolveStatus::NotPresolved => "Not presolved",
            HighsPresolveStatus::NotReduced => "Not reduced",
            HighsPresolveStatus::Infeasible => "Infeasible",
            HighsPresolveStatus::UnboundedOrInfeasible => "Unbounded or infeasible",
            HighsPresolveStatus::Reduced => "Reduced",
            HighsPresolveStatus::ReducedToEmpty => "Reduced to empty",
            HighsPresolveStatus::Timeout => "Timeout",
            HighsPresolveStatus::OutOfMemory => "Memory allocation error",
            HighsPresolveStatus::Exception => "Exception error",
            HighsPresolveStatus::MatrixValueError => "Matrix value error",
            _ => "Unrecognised presolve status",
        }
        .to_string()
    }

    /// `modelStatusToString(model_status)`.
    pub fn model_status_to_string(&self, model_status: HighsModelStatus) -> String {
        util_model_status_to_string(model_status).to_string()
    }

    /// `solutionStatusToString(solution_status)`.
    pub fn solution_status_to_string(&self, solution_status: HighsInt) -> String {
        util_solution_status_to_string(solution_status).to_string()
    }

    /// `basisStatusToString(basis_status)`.
    pub fn basis_status_to_string(&self, basis_status: HighsBasisStatus) -> String {
        String::from_utf8_lossy(&util_basis_status_to_string(basis_status).full_).into_owned()
    }

    /// `basisValidityToString(basis_validity)`.
    pub fn basis_validity_to_string(&self, basis_validity: HighsInt) -> String {
        util_basis_validity_to_string(basis_validity).to_string()
    }

    /// `presolveRuleTypeToString(presolve_rule)`.
    pub fn presolve_rule_type_to_string(&self, presolve_rule: HighsInt) -> String {
        util_presolve_rule_type_to_string(presolve_rule).to_string()
    }

    /// `deprecationMessage(method_name, alt_method_name)`.
    pub(crate) fn deprecation_message(&self, method_name: &str, alt_method_name: &str) {
        let o = self.options_.borrow();
        if alt_method_name == "None" {
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "Method %s is deprecated: no alternative method\n",
                &[s(method_name)],
            );
        } else {
            highs_log_user(
                &o.log_options,
                HighsLogType::Warning,
                "Method %s is deprecated: alternative method is %s\n",
                &[s(method_name), s(alt_method_name)],
            );
        }
    }

    /// `runPresolve(presolve, lp, force_lp_presolve, force_presolve)` with
    /// `presolve_` and the incumbent LP (the only arguments it is called
    /// with in the LP driver). The Phase 9 LP dispatcher rejects cases that
    /// require unavailable passes. MIP presolve supports the initial scans
    /// for fixed, empty, singleton and redundant structures.
    pub(crate) fn run_presolve(&mut self, force_lp_presolve: bool, force_presolve: bool) -> HighsPresolveStatus {
        let opt_rc = self.options_.clone();
        // (lp is not the presolve's reduced LP: asserted)
        self.presolve_.clear();
        // Exit if presolve is set to off (unless presolve is forced)
        if opt_rc.borrow().presolve == K_HIGHS_OFF_STRING && !force_presolve {
            return HighsPresolveStatus::NotPresolved;
        }

        if self.model_.lp_.is_empty() {
            // Empty models shouldn't reach here (asserted), but this status
            // would cause no harm if one did
            return HighsPresolveStatus::NotReduced;
        }

        // Ensure that the LP is column-wise
        self.model_.lp_.ensure_colwise();

        if self.model_.lp_.is_empty() {
            return HighsPresolveStatus::NullError;
        }

        // Ensure that the timer is running
        if !self.timer_.borrow().running(0) {
            self.timer_.borrow_mut().start(0);
        }
        let start_presolve = self.timer_.borrow().read(0);

        // Set time limit.
        {
            let o = opt_rc.borrow();
            if o.time_limit > 0.0 && o.time_limit < K_HIGHS_INF {
                let left = o.time_limit - start_presolve;
                if left <= 0.0 {
                    highs_log_dev(&o.log_options, HighsLogType::Error, "Time limit reached while reading in matrix\n", &[]);
                    return HighsPresolveStatus::Timeout;
                }
                highs_log_dev(
                    &o.log_options,
                    HighsLogType::Verbose,
                    "Time limit set: reading matrix took %.2g, presolve time left: %.2g\n",
                    &[Arg::F(start_presolve), Arg::F(left)],
                );
            }
        }

        // Presolve.
        let presolve_return_status;
        if self.model_.lp_.is_mip() && !force_lp_presolve {
            // The MIP passes do not print the reference's developer summaries
            // (probing, enumeration, coefficient strengthening).
            let dev_log = {
                let o = opt_rc.borrow();
                o.log_options.output_flag() && o.log_options.log_dev_level() > 0
            };
            if dev_log && !self.rust_serial_mip_ {
                ub::not_ported("HighsMipSolver::runMipPresolve developer log (Phase 11)");
                self.presolve_.presolve_status_ = HighsPresolveStatus::NullError;
                return HighsPresolveStatus::NullError;
            }
            let timer = &self.timer_;
            let mip_start = timer.borrow().read(0);
            presolve_return_status = crate::presolve::h_presolve::presolve_mip(
                &mut self.presolve_.data_,
                &self.model_.lp_,
                &opt_rc.borrow(),
                || timer.borrow().read(0) - mip_start,
                None,
                self.mip_subproblem_,
            );
            self.presolve_.presolve_status_ = presolve_return_status;
            if presolve_return_status == HighsPresolveStatus::NullError {
                ub::not_ported("HighsMipSolver::runMipPresolve remaining passes (Phase 11)");
            } else if opt_rc.borrow().presolve != K_HIGHS_OFF_STRING {
                report_presolve_reductions(
                    &opt_rc.borrow().log_options,
                    presolve_return_status,
                    &self.model_.lp_,
                    &self.presolve_.data_.reduced_lp_,
                );
            }
        } else {
            // LP presolve also accepts an explicit relaxation of a MIP.
            // Only the reduced model loses the incumbent's integer domains.
            let relaxed_mip = self.model_.lp_.is_mip();
            self.presolve_.data_.reduced_lp_ = self.model_.lp_.clone();
            self.presolve_.data_.reduced_lp_.integrality_.clear();
            {
                let o = opt_rc.borrow();
                if o.time_limit > 0.0 && o.time_limit < K_HIGHS_INF {
                    let current = self.timer_.borrow().read(0);
                    let time_init = current - start_presolve;
                    let left = o.time_limit - time_init;
                    if left <= 0.0 {
                        highs_log_dev(
                            &o.log_options,
                            HighsLogType::Error,
                            "Time limit reached while copying matrix into presolve.\n",
                            &[],
                        );
                        return HighsPresolveStatus::Timeout;
                    }
                    highs_log_dev(
                        &o.log_options,
                        HighsLogType::Verbose,
                        "Time limit set: copying matrix took %.2g, presolve time left: %.2g\n",
                        &[Arg::F(time_init), Arg::F(left)],
                    );
                }
            }
            let timer = &self.timer_;
            presolve_return_status = crate::presolve::h_presolve::presolve_lp(
                &mut self.presolve_.data_,
                &opt_rc.borrow(),
                || timer.borrow().read(0),
            );
            if relaxed_mip {
                let lp = &mut self.presolve_.data_.reduced_lp_;
                lp.integrality_.resize(lp.num_col_ as usize, HighsVarType::Continuous);
            }
            self.presolve_.presolve_status_ = presolve_return_status;
            // Report reductions here to avoid duplicate reporting in
            // Highs::presolve
            report_presolve_reductions(
                &opt_rc.borrow().log_options,
                presolve_return_status,
                &self.model_.lp_,
                &self.presolve_.data_.reduced_lp_,
            );
        }

        let text = self.presolve_status_to_string(presolve_return_status);
        highs_log_dev(&opt_rc.borrow().log_options, HighsLogType::Verbose, "presolve_.run() returns status: %s\n", &[s(&text)]);

        // Update reduction counts.
        // The Highs presolve log is that of presolve_
        self.presolve_log_ = self.presolve_.get_presolve_log().clone();
        match self.presolve_.presolve_status_ {
            HighsPresolveStatus::Reduced => {
                let lp = &self.model_.lp_;
                let reduced_lp = &mut self.presolve_.data_.reduced_lp_;
                self.presolve_.info_.n_cols_removed = lp.num_col_ - reduced_lp.num_col_;
                self.presolve_.info_.n_rows_removed = lp.num_row_ - reduced_lp.num_row_;
                self.presolve_.info_.n_nnz_removed = lp.num_nz() - reduced_lp.num_nz();
                // Clear any scaling information inherited by the reduced LP
                reduced_lp.clear_scale();
            }
            HighsPresolveStatus::ReducedToEmpty => {
                let lp = &self.model_.lp_;
                self.presolve_.info_.n_cols_removed = lp.num_col_;
                self.presolve_.info_.n_rows_removed = lp.num_row_;
                self.presolve_.info_.n_nnz_removed = lp.num_nz();
            }
            _ => {}
        }
        // Presolve creates integrality vector for an LP, so clear it
        if !self.model_.lp_.is_mip() {
            self.presolve_.data_.reduced_lp_.integrality_.clear();
        }

        presolve_return_status
    }

    /// `runPostsolve()`: `runPostsolve(presolve_, model_.lp_)`. Ported up
    /// to the postsolve stack's `undo` (Phase 9); what follows it is in
    /// `run_postsolve_after_undo`.
    pub(crate) fn run_postsolve(&mut self) -> HighsPostsolveStatus {
        let have_primal_solution = self.presolve_.data_.recovered_solution_.value_valid;
        // Need at least a primal solution
        if !have_primal_solution {
            return HighsPostsolveStatus::NoPrimalSolutionError;
        }
        let data = &mut self.presolve_.data_;
        let stack = &data.post_solve_stack;
        let Some(reductions) = &stack.initial_sweep else {
            ub::not_ported("HighsPostsolveStack::undo (Phase 9)");
            return HighsPostsolveStatus::NoPrimalSolutionError;
        };
        let have_dual_solution = data.recovered_solution_.dual_valid;
        let have_basis = data.recovered_basis_.valid;
        if (have_dual_solution || have_basis) && reductions.iter().any(|r| {
            matches!(r, crate::presolve::initial_sweep::Reduction::FourierMotzkin(_))
        }) {
            ub::not_ported("HighsPostsolveStack::undoFourierMotzkinBlock dual and basis recovery");
            return HighsPostsolveStatus::NoPrimalSolutionError;
        }
        // R10: `EqualityRowAddition(s)::undo` only `assert(!basis.valid)`.
        // Presolve adds equations only when no basis postsolve is
        // expected, but a caller may still pass a basis; the reference
        // (NDEBUG) then carries on, and so does the port.
        crate::presolve::initial_sweep::undo(
            &self.model_.lp_,
            &self.options_.borrow(),
            &stack.orig_col_index,
            &stack.orig_row_index,
            reductions,
            &mut data.recovered_solution_,
            &mut data.recovered_basis_,
        );
        self.run_postsolve_after_undo(have_dual_solution, have_basis)
    }

    /// The rest of `runPostsolve(presolve, lp)` after the postsolve stack's
    /// `undo`: called from Phase 9 on.
    #[allow(dead_code)]
    pub(crate) fn run_postsolve_after_undo(&mut self, have_dual_solution: bool, have_basis: bool) -> HighsPostsolveStatus {
        let opt_rc = self.options_.clone();
        let lp = &self.model_.lp_;
        if have_basis && !is_basis_consistent(lp, &self.presolve_.data_.recovered_basis_) {
            // Recovered basis was assumed to be consistent, but #3323
            // exposes that in exceptional circumstances it may not be, so
            // check here and return solver error if it is inconsistent
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Highs::runPostsolve: Error in basis after postsolve\n",
                &[],
            );
            return HighsPostsolveStatus::BasisError;
        }
        // Compute the row activities (the matrix is column-wise: asserted)
        calculate_row_values_quad_solution(lp, &mut self.presolve_.data_.recovered_solution_, -1);

        if have_dual_solution && lp.sense_ == ObjSense::Maximize {
            // Negate the dual values since lp is a maximization
            let sol = &mut self.presolve_.data_.recovered_solution_;
            for i_col in 0..lp.num_col_ as usize {
                sol.col_dual[i_col] *= -1.0;
            }
            for i_row in 0..lp.num_row_ as usize {
                sol.row_dual[i_row] *= -1.0;
            }
        }

        // Ensure that the postsolve status is used to set
        // presolve.postsolve_status_, as well as being returned
        let postsolve_status = HighsPostsolveStatus::SolutionRecovered;
        self.presolve_.postsolve_status_ = postsolve_status;
        postsolve_status
    }

    /// `clearDerivedModelProperties()`.
    pub(crate) fn clear_derived_model_properties(&mut self) {
        self.clear_presolve();
        self.clear_standard_form_lp();
        self.clear_ray_records();
    }

    /// `clearPresolve()`.
    pub(crate) fn clear_presolve(&mut self) {
        self.model_presolve_status_ = HighsPresolveStatus::NotPresolved;
        self.presolved_model_.clear();
        self.presolve_.clear();
    }

    /// `clearStandardFormLp()`.
    pub(crate) fn clear_standard_form_lp(&mut self) {
        self.standard_form_valid_ = false;
        self.standard_form_offset_ = 0.0;
        self.standard_form_cost_.clear();
        self.standard_form_rhs_.clear();
        self.standard_form_matrix_.clear();
    }

    /// `invalidateSolverData()`.
    pub(crate) fn invalidate_solver_data(&mut self) {
        self.invalidate_solver_dual_data();
        self.invalidate_solution();
        self.invalidate_basis();
        self.invalidate_ekk();
        self.clear_iis();
    }

    /// `invalidateSolverDualData()`.
    pub(crate) fn invalidate_solver_dual_data(&mut self) {
        self.invalidate_model_status();
        self.invalidate_ranging();
        self.invalidate_info();
        self.invalidate_run_data();
    }

    /// `invalidateModelStatusSolutionAndInfo()`.
    #[allow(dead_code)] // called from stage 8c on
    pub(crate) fn invalidate_model_status_solution_and_info(&mut self) {
        self.invalidate_model_status_and_info();
        self.invalidate_solution();
    }

    /// `invalidateModelStatusAndInfo()`.
    #[allow(dead_code)] // called from stage 8c on
    pub(crate) fn invalidate_model_status_and_info(&mut self) {
        self.invalidate_model_status();
        self.invalidate_ranging();
        self.invalidate_info();
        self.invalidate_run_data();
        self.clear_iis();
    }

    /// `invalidateModelStatus()`.
    pub(crate) fn invalidate_model_status(&mut self) {
        self.model_status_ = HighsModelStatus::Notset;
    }

    /// `invalidateSolution()`.
    pub(crate) fn invalidate_solution(&mut self) {
        let i = &mut self.info_;
        i.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        i.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        i.num_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        i.max_primal_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        i.sum_primal_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        i.num_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_COUNT;
        i.max_dual_infeasibility = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        i.sum_dual_infeasibilities = K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE;
        self.solution_.invalidate();
    }

    /// `invalidateBasis()`.
    pub(crate) fn invalidate_basis(&mut self) {
        self.info_.basis_validity = K_BASIS_VALIDITY_INVALID as HighsInt;
        self.basis_.invalidate();
    }

    /// `invalidateInfo()`.
    pub(crate) fn invalidate_info(&mut self) {
        self.info_.invalidate();
    }

    /// `invalidateRunData()`.
    pub(crate) fn invalidate_run_data(&mut self) {
        self.run_data_.invalidate();
    }

    /// `invalidateRanging()`.
    pub(crate) fn invalidate_ranging(&mut self) {
        self.ranging_.invalidate();
    }

    /// `invalidateEkk()`.
    pub(crate) fn invalidate_ekk(&mut self) {
        self.ekk_instance_.invalidate();
    }

    /// `clearIis()`.
    pub(crate) fn clear_iis(&mut self) {
        self.iis_.clear();
    }

    /// `completeSolutionFromDiscreteAssignment()`: whether the current
    /// solution of a MIP is feasible and, if not, an attempt to complete it
    /// by fixing the discrete variables with integer values and solving the
    /// rest (the model is a MIP with a valid solution: asserted).
    pub(crate) fn complete_solution_from_discrete_assignment(&mut self) -> HighsStatus {
        let opt_rc = self.options_.clone();
        // Determine whether the solution contains undefined values, in
        // order to decide whether to check its feasibility
        let contains_undefined_values = self.solution_.has_undefined();
        if !contains_undefined_values {
            let (mut valid, mut integral, mut feasible) = (false, false, false);
            // Determine whether this solution is integer feasible
            let return_status = assess_lp_primal_solution(
                b"",
                &opt_rc.borrow(),
                &self.model_.lp_,
                &self.solution_,
                &mut valid,
                &mut integral,
                &mut feasible,
            );
            // (not kError, and valid: asserted)
            if return_status == HighsStatus::Error {
                return HighsStatus::Error;
            }
            // If the current solution is integer feasible, then it can be
            // used by MIP solver to get a primal bound
            if feasible {
                return HighsStatus::Ok;
            }
        }
        // Save the column bounds and integrality in preparation for fixing
        // the discrete variables when user-supplied values are integer
        let save_col_lower = self.model_.lp_.col_lower_.clone();
        let save_col_upper = self.model_.lp_.col_upper_.clone();
        let save_integrality = self.model_.lp_.integrality_.clone();
        // (integrality is present: asserted)
        // Count the number of fixed and unfixed discrete variables
        let mut num_fixed_discrete_variable: HighsInt = 0;
        let mut num_unfixed_discrete_variable: HighsInt = 0;
        let assess_as_mip = true;
        {
            let o = opt_rc.borrow();
            let lp = &mut self.model_.lp_;
            for i_col in 0..lp.num_col_ as usize {
                let primal = self.solution_.col_value[i_col];
                // Default value is lower bound, unless primal is integer for
                // a discrete variable
                self.solution_.col_value[i_col] = lp.col_lower_[i_col];
                if lp.integrality_[i_col] == HighsVarType::Continuous {
                    continue;
                }
                // Fix discrete variable if its value is defined and integer
                if primal == K_HIGHS_UNDEFINED {
                    num_unfixed_discrete_variable += 1;
                } else {
                    let lower = lp.col_lower_[i_col];
                    let upper = lp.col_upper_[i_col];
                    let type_ = lp.integrality_[i_col];
                    let mut bound_infeasibility = 0.0;
                    let mut integer_infeasibility = 0.0;
                    assess_col_primal_solution(
                        assess_as_mip,
                        &o,
                        primal,
                        lower,
                        upper,
                        type_,
                        &mut bound_infeasibility,
                        &mut integer_infeasibility,
                    );
                    if integer_infeasibility > o.mip_feasibility_tolerance || bound_infeasibility > o.mip_feasibility_tolerance {
                        num_unfixed_discrete_variable += 1;
                    } else {
                        // Variable is integer and bound feasible, so fix it
                        // at this value and remove its integrality
                        num_fixed_discrete_variable += 1;
                        lp.col_lower_[i_col] = primal;
                        lp.col_upper_[i_col] = primal;
                        lp.integrality_[i_col] = HighsVarType::Continuous;
                    }
                }
            }
        }
        // (no undefined values left: asserted)
        let num_discrete_variable = num_unfixed_discrete_variable + num_fixed_discrete_variable;
        let num_continuous_variable = self.model_.lp_.num_col_ - num_discrete_variable;
        let mut call_run = true;
        let few_fixed_discrete_variables = 10 * num_fixed_discrete_variable < num_discrete_variable;
        {
            let o = opt_rc.borrow();
            if num_unfixed_discrete_variable == 0 {
                // Solution is integer valued
                if num_continuous_variable == 0 {
                    // There are no continuous variables, so no feasible
                    // solution can be deduced
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Info,
                        "No continuous variables, so user-supplied values of discrete variables cannot yield feasible solution\n",
                        &[],
                    );
                    call_run = false;
                } else {
                    // Solve an LP, so clear all integrality
                    self.model_.lp_.integrality_.clear();
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Info,
                        "Attempting to find feasible solution by solving LP for user-supplied values of discrete variables\n",
                        &[],
                    );
                }
            } else {
                // There are unfixed discrete variables
                if few_fixed_discrete_variables {
                    // Too few discrete variables are fixed so warn, but
                    // still attempt to complete a feasible solution
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Warning,
                        "User-supplied values fix only %d / %d discrete variables, so attempt to complete a feasible solution may be expensive\n",
                        &[int(num_fixed_discrete_variable), int(num_discrete_variable)],
                    );
                } else {
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Info,
                        "Attempting to find feasible solution by solving MIP for user-supplied values of %d / %d discrete variables\n",
                        &[int(num_fixed_discrete_variable), int(num_discrete_variable)],
                    );
                }
            }
        }
        let mut return_status = HighsStatus::Ok;
        // Clear the current solution since either the user solution has
        // been used to fix (a subset of) discrete variables - so a valid
        // solution will be obtained from optimizeModel() if the local model
        // is feasible - or it's not worth using the user solution
        self.solution_.clear();
        if call_run {
            // Solve the model, using mip_max_start_nodes for mip_max_nodes...
            let mut options_undo = OptionsUndo::default();
            {
                let mut o = opt_rc.borrow_mut();
                let value = o.mip_max_start_nodes;
                options_undo.set(&mut o, |o| &mut o.mip_max_nodes, value);
            }
            // Solve the model
            self.basis_.clear();
            // (with profiling, not a sub-MIP: asserted)
            return_status = self.optimize_model();
            // Reset any profiling data
            if self.profiling_.is_some() {
                self.reset_profiling();
            }
            // ... remembering to recover the original value of mip_max_nodes
            options_undo.reset(&mut opt_rc.borrow_mut());
        }
        // Recover the column bounds and integrality
        self.model_.lp_.col_lower_ = save_col_lower;
        self.model_.lp_.col_upper_ = save_col_upper;
        self.model_.lp_.integrality_ = save_integrality;
        // Handle the error return
        if return_status == HighsStatus::Error {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Highs::optimizeModel() error trying to find feasible solution\n",
                &[],
            );
            return HighsStatus::Error;
        }
        HighsStatus::Ok
    }

    /// `callSolveLp(lp, message)`: runs `solveLp` for the given LP (the
    /// incumbent or the presolved one, `which`).
    pub(crate) fn call_solve_lp(&mut self, which: LpWhich, message: &str) -> HighsStatus {
        // (the model is column-wise: asserted)
        let profiling = self.profiling_.clone();
        let lp = match which {
            LpWhich::Incumbent => &mut self.model_.lp_,
            LpWhich::Reduced => &mut self.presolve_.data_.reduced_lp_,
        };
        let mut solver_object = HighsLpSolverObject::new(
            lp,
            &mut self.basis_,
            &mut self.solution_,
            &mut self.info_,
            &mut self.ekk_instance_,
            self.callback_.clone(),
            self.options_.clone(),
            self.timer_.clone(),
        );
        if let Some(p) = profiling {
            solver_object.set_profiling(p);
        }

        // Solve the LP
        let return_status = solve_lp(&mut solver_object, message);
        // Extract the model status
        let model_status = solver_object.model_status_;
        self.model_status_ = model_status;

        return_status
    }

    /// `callSolveMip(lp, message)`: ends in the MIP solver (Phase 11).
    pub(crate) fn call_solve_mip(&mut self, which: LpWhich, message: &str) -> HighsStatus {
        // Need to call invalidateSolverData() - why? - so save any valid
        // previous solution
        let mut previous_solution = HighsSolution::default();
        if self.solution_.value_valid {
            previous_solution.value_valid = true;
            previous_solution.col_value = std::mem::take(&mut self.solution_.col_value);
            previous_solution.row_value = std::mem::take(&mut self.solution_.row_value);
        }
        self.invalidate_solver_data();
        // Recover any valid previous solution
        if previous_solution.value_valid {
            self.solution_.value_valid = true;
            self.solution_.col_value = std::mem::take(&mut previous_solution.col_value);
            self.solution_.row_value = std::mem::take(&mut previous_solution.row_value);
        }

        // (the model is column-wise: asserted)
        let profiling = self.profiling_.clone();
        let lp = match which {
            LpWhich::Incumbent => &mut self.model_.lp_,
            LpWhich::Reduced => &mut self.presolve_.data_.reduced_lp_,
        };
        let mut solver_object = HighsMipSolverObject::new(
            lp,
            &mut self.solution_,
            &mut self.saved_objective_and_solution_,
            &mut self.info_,
            self.callback_.clone(),
            self.options_.clone(),
            self.timer_.clone(),
        );
        if let Some(p) = profiling {
            solver_object.set_profiling(p);
        }

        // Solve the MIP
        let return_status = solve_mip_with_context(
            &mut solver_object, message, self.rust_serial_mip_, self.mip_subproblem_, self.mip_incumbent_tolerances_,
        );
        // Extract the model status
        let model_status = solver_object.model_status_;
        self.model_status_ = model_status;

        return_status
    }

    /// `callSolveQp(model, message)` for the incumbent model: ends in the
    /// QP solvers (Phases 12 and 14).
    pub(crate) fn call_solve_qp(&mut self, message: &str) -> HighsStatus {
        // (the model is column-wise: asserted)
        let profiling = self.profiling_.clone();
        let mut solver_object = HighsQpSolverObject::new(
            &mut self.model_,
            &mut self.basis_,
            &mut self.solution_,
            &mut self.info_,
            self.callback_.clone(),
            self.options_.clone(),
            self.timer_.clone(),
        );
        if let Some(p) = profiling {
            solver_object.set_profiling(p);
        }

        // Solve the QP
        let return_status = solve_qp(&mut solver_object, message);
        // Extract the model status
        let model_status = solver_object.model_status_;
        self.model_status_ = model_status;
        return_status
    }

    /// `callRunPostsolve(solution, basis)`: only called from
    /// `Highs::postsolve`. Ends in `runPostsolve` (Phase 9) unless a check
    /// before it fails.
    pub(crate) fn call_run_postsolve(&mut self, solution: &HighsSolution, basis: &HighsBasis) -> HighsStatus {
        let opt_rc = self.options_.clone();
        let mut return_status = HighsStatus::Ok;
        let (presolved_num_col, presolved_num_row) = {
            let presolved_lp = &self.presolve_.data_.reduced_lp_;
            (presolved_lp.num_col_, presolved_lp.num_row_)
        };

        // Must at least have a primal column solution of the right size
        if solution.col_value.len() as HighsInt != presolved_num_col {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Primal solution provided to postsolve is of size %d rather than %d\n",
                &[Arg::I(solution.col_value.len() as i32 as i64), int(presolved_num_col)],
            );
            return HighsStatus::Error;
        }
        // Check any basis that is supplied
        let basis_supplied = !basis.col_status.is_empty() || !basis.row_status.is_empty() || basis.valid;
        if basis_supplied && !is_basis_consistent(&self.presolve_.data_.reduced_lp_, basis) {
            highs_log_user(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Basis provided to postsolve is incorrect size or inconsistent\n",
                &[],
            );
            return HighsStatus::Error;
        }
        // Copy in the solution provided
        self.presolve_.data_.recovered_solution_ = solution.clone();
        // Ignore any row values
        self.presolve_.data_.recovered_solution_.row_value = vec![0.0; presolved_num_row.max(0) as usize];
        self.presolve_.data_.recovered_solution_.value_valid = true;

        if self.model_.is_mip() && !basis.valid {
            // Postsolving a MIP without a valid basis
            //
            // Ignore any dual values
            self.presolve_.data_.recovered_solution_.dual_valid = false;
            self.presolve_.data_.recovered_solution_.col_dual.clear();
            self.presolve_.data_.recovered_solution_.row_dual.clear();
            // Ignore any basis
            self.presolve_.data_.recovered_basis_.valid = false;

            let postsolve_status = self.run_postsolve();

            if postsolve_status == HighsPostsolveStatus::SolutionRecovered {
                self.solution_ = self.presolve_.data_.recovered_solution_.clone();
                self.model_status_ = HighsModelStatus::Unknown;
                self.invalidate_info();
                let o = opt_rc.borrow();
                let lp = &self.model_.lp_;
                self.info_.objective_function_value = compute_objective_value(lp, &self.solution_);
                let is_qp = self.model_.is_qp();
                // (not a QP: asserted)
                let get_residuals = true;
                get_kkt_failures(&o, is_qp, lp, &lp.col_cost_, &self.solution_, &mut self.info_, get_residuals);
                self.info_.max_integrality_violation = 0.0;
                for i_col in 0..lp.num_col_ as usize {
                    if lp.integrality_[i_col] == HighsVarType::Integer {
                        self.info_.max_integrality_violation =
                            cxx::max(fractionality(self.solution_.col_value[i_col]).0, self.info_.max_integrality_violation);
                    }
                }
                highs_log_user(
                    &o.log_options,
                    HighsLogType::Warning,
                    "Postsolve performed for MIP, but model status cannot be known\n",
                    &[],
                );
            } else {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Error,
                    "Postsolve return status: %s\n",
                    &[s(util_postsolve_status_to_string(postsolve_status))],
                );
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::PostsolveError);
            }
        } else {
            // Postsolving an LP, or a MIP after solving the relaxation
            // (identified by passing a valid basis).
            //
            // If there are dual values, make sure that both vectors are the
            // right size
            let rs = &self.presolve_.data_.recovered_solution_;
            let dual_supplied = !rs.col_dual.is_empty() || !rs.row_dual.is_empty() || rs.dual_valid;
            if dual_supplied {
                if !is_row_dual_solution_right_size(&self.presolve_.data_.reduced_lp_, &self.presolve_.data_.recovered_solution_) {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "Row dual solution provided to postsolve is of size %d rather than %d\n",
                        &[Arg::I(solution.row_dual.len() as i32 as i64), int(presolved_num_row)],
                    );
                    return HighsStatus::Error;
                }
                if !is_col_dual_solution_right_size(&self.presolve_.data_.reduced_lp_, &self.presolve_.data_.recovered_solution_) {
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Error,
                        "Column dual solution provided to postsolve is of size %d rather than %d\n",
                        &[Arg::I(solution.col_dual.len() as i32 as i64), int(presolved_num_col)],
                    );
                    return HighsStatus::Error;
                }
                self.presolve_.data_.recovered_solution_.dual_valid = true;
            } else {
                self.presolve_.data_.recovered_solution_.dual_valid = false;
            }
            // Copy in the basis provided. It's already been checked for
            // consistency, so the basis is valid iff it was supplied
            self.presolve_.data_.recovered_basis_ = basis.clone();
            self.presolve_.data_.recovered_basis_.valid = basis_supplied;

            let postsolve_status = self.run_postsolve();

            if postsolve_status == HighsPostsolveStatus::SolutionRecovered {
                highs_log_dev(&opt_rc.borrow().log_options, HighsLogType::Verbose, "Postsolve finished\n", &[]);
                // Set solution and its status
                self.solution_.clear();
                self.solution_ = self.presolve_.data_.recovered_solution_.clone();
                // (value_valid: asserted)
                if !self.solution_.dual_valid {
                    self.solution_.col_dual = vec![0.0; self.model_.lp_.num_col_ as usize];
                    self.solution_.row_dual = vec![0.0; self.model_.lp_.num_row_ as usize];
                }
                self.basis_ = self.presolve_.data_.recovered_basis_.clone();
                // Validity of the solution and basis should be inherited
                self.basis_.debug_origin_name.extend_from_slice(b": after postsolve");
                if self.basis_.valid {
                    // Save the options to allow the best simplex strategy
                    // to be used
                    let mut options_undo = OptionsUndo::default();
                    {
                        let mut o = opt_rc.borrow_mut();
                        options_undo.set(&mut o, |o| &mut o.simplex_strategy, K_SIMPLEX_STRATEGY_CHOOSE);
                        // Ensure that the parallel solver isn't used
                        options_undo.set(&mut o, |o| &mut o.simplex_min_concurrency, 1);
                        options_undo.set(&mut o, |o| &mut o.simplex_max_concurrency, 1);
                    }
                    // The basis returned from postsolve is just
                    // basic/nonbasic and EKK expects a refined basis, so
                    // set it up now
                    refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
                    // Scrap the EKK data from solving the presolved LP
                    self.ekk_instance_.invalidate();
                    self.ekk_instance_.lp_name_ = b"Postsolve LP".to_vec();
                    let solve_clock = self.timer_.borrow().solve_clock;
                    self.timer_.borrow_mut().start(solve_clock);
                    let call_status =
                        self.call_solve_lp(LpWhich::Incumbent, "Solving the original LP from the solution after postsolve");
                    // Determine the timing record
                    self.timer_.borrow_mut().stop(solve_clock);
                    return_status = interpret_call_status(&opt_rc.borrow().log_options, call_status, return_status, "callSolveLp");
                    // Recover the options
                    options_undo.reset(&mut opt_rc.borrow_mut());
                    {
                        let o = opt_rc.borrow();
                        let is_qp = self.model_.is_qp();
                        // (not a QP: asserted)
                        let get_residuals = true;
                        let lp = &self.model_.lp_;
                        get_kkt_failures(&o, is_qp, lp, &lp.col_cost_, &self.solution_, &mut self.info_, get_residuals);
                    }
                    if return_status == HighsStatus::Error {
                        return self.return_from_postsolve_error();
                    }
                } else {
                    self.basis_.clear();
                    // callLpKktCheck will set LPs with model status kUnknown
                    // to kOptimal if relative primal and dual
                    // infeasibilities, and the relative primal-dual
                    // objective error, are acceptable
                    self.model_status_ =
                        if self.model_.lp_.is_mip() { HighsModelStatus::Notset } else { HighsModelStatus::Unknown };
                    self.call_lp_kkt_check(LpWhich::Incumbent, "");
                    self.info_.valid = true;
                    let text = self.model_status_to_string(self.model_status_);
                    highs_log_user(
                        &opt_rc.borrow().log_options,
                        HighsLogType::Info,
                        "\nPure postsolve yields primal %s basis: model status is %s\n",
                        &[
                            s(if self.solution_.dual_valid { "and dual solution, but no" } else { "but no dual solution or" }),
                            s(&text),
                        ],
                    );
                }
            } else {
                highs_log_user(
                    &opt_rc.borrow().log_options,
                    HighsLogType::Error,
                    "Postsolve return status: %s\n",
                    &[s(util_postsolve_status_to_string(postsolve_status))],
                );
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::PostsolveError);
                return self.return_from_postsolve_error();
            }
        }
        let call_status = highs_status_from_highs_model_status(self.model_status_);
        return_status =
            interpret_call_status(&opt_rc.borrow().log_options, call_status, return_status, "highsStatusFromHighsModelStatus");
        return_status
    }

    /// The `returnFromPostsolveError` lambda of `callRunPostsolve`: clear
    /// what is invalid when postsolve fails.
    fn return_from_postsolve_error(&mut self) -> HighsStatus {
        self.invalidate_info();
        self.invalidate_run_data();
        self.invalidate_solution();
        self.invalidate_basis();
        HighsStatus::Error
    }

    /// `logHeader()`: once per process, and only with output on.
    pub fn log_header(&self) {
        let o = self.options_.borrow();
        if !o.output_flag.get() {
            return;
        }
        // Mark the header as written before writing it
        if HEADER_LOGGED.swap(true, Ordering::SeqCst) {
            return;
        }
        highs_log_header(&o.log_options, o.log_githash);
    }

    /// `reportModel(model)`.
    pub(crate) fn report_model(&self, model: &HighsModel) {
        let o = self.options_.borrow();
        report_lp(&o.log_options, &model.lp_, HighsLogType::Verbose);
        if model.hessian_.dim_ != 0 {
            // (A triangular Hessian: asserted.)
            let dim = model.hessian_.dim_;
            let h = &model.hessian_;
            report_hessian(&o.log_options, dim, h.start_[dim as usize], &h.start_, &h.index_, &h.value_);
        } else if model.hessian_.is_oracle() {
            highs_log_user(&o.log_options, HighsLogType::Info, "Hessian is represented via an oracle\n", &[]);
        }
    }

    /// `newHighsBasis()`: clears any simplex basis.
    pub(crate) fn new_highs_basis(&mut self) {
        self.ekk_instance_.update_status(LpAction::NewBasis);
    }

    /// `forceHighsSolutionBasisSize()`.
    pub(crate) fn force_highs_solution_basis_size(&mut self) {
        let num_col = self.model_.lp_.num_col_ as usize;
        let num_row = self.model_.lp_.num_row_ as usize;
        let sol = &mut self.solution_;
        if sol.col_value.len() < num_col || sol.row_value.len() < num_row {
            sol.value_valid = false;
            self.info_.primal_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        }
        sol.col_value.resize(num_col, 0.0);
        sol.row_value.resize(num_row, 0.0);
        if sol.col_dual.len() < num_col || sol.row_dual.len() < num_row {
            sol.dual_valid = false;
            self.info_.dual_solution_status = K_SOLUTION_STATUS_NONE as HighsInt;
        }
        sol.col_dual.resize(num_col, 0.0);
        sol.row_dual.resize(num_row, 0.0);
        let b = &mut self.basis_;
        if b.col_status.len() != num_col || b.row_status.len() != num_row {
            b.valid = false;
            b.useful = false;
            self.info_.basis_validity = K_BASIS_VALIDITY_INVALID as HighsInt;
        }
        b.col_status.resize(num_col, HighsBasisStatus::Nonbasic);
        b.row_status.resize(num_row, HighsBasisStatus::Basic);
    }

    /// `setHighsModelStatusAndClearSolutionAndBasis(model_status)`.
    #[allow(dead_code)] // called from stage 8c on
    pub(crate) fn set_highs_model_status_and_clear_solution_and_basis(&mut self, model_status: HighsModelStatus) {
        self.model_status_ = model_status;
        self.invalidate_solution();
        self.invalidate_basis();
        self.info_.valid = true;
    }

    /// `openWriteFile(filename, method_name, file, file_type)`: the status
    /// and the stream (standard output for an empty name, else the file
    /// opened for writing, `fopen(filename, "w")`); `file_type` by the
    /// extension.
    pub(crate) fn open_write_file(&self, filename: &str, method_name: &str, file_type: &mut HighsFileType) -> (HighsStatus, Option<WriteFile>) {
        *file_type = HighsFileType::Full;
        if filename.is_empty() {
            return (HighsStatus::Ok, Some(WriteFile { stream: LogStream::Stdout }));
        }
        let f = match std::fs::File::create(filename) {
            Ok(f) => f,
            Err(_) => {
                highs_log_user(
                    &self.options_.borrow().log_options,
                    HighsLogType::Error,
                    "Cannot open writable file \"%s\" in %s\n",
                    &[s(filename), s(method_name)],
                );
                return (HighsStatus::Error, None);
            }
        };
        // strrchr(filename, '.') not at the start of the name
        if let Some(dot) = filename.rfind('.') {
            if dot != 0 {
                match &filename[dot + 1..] {
                    "mps" => *file_type = HighsFileType::Mps,
                    "lp" => *file_type = HighsFileType::Lp,
                    "md" => *file_type = HighsFileType::Md,
                    _ => {}
                }
            }
        }
        let w: Rc<RefCell<dyn std::io::Write>> = Rc::new(RefCell::new(std::io::BufWriter::new(f)));
        (HighsStatus::Ok, Some(WriteFile { stream: LogStream::Writer(w) }))
    }

    /// `returnFromWriteSolution(file, return_status)`: closes the file.
    fn return_from_write_solution(file: WriteFile, return_status: HighsStatus) -> HighsStatus {
        if !file.is_stdout() {
            drop(file);
        }
        return_status
    }

    /// `returnFromOptimizeModel(context)`.
    pub(crate) fn return_from_optimize_model(&mut self, context: &mut OptimizeModelContext) -> HighsStatus {
        let opt_rc = self.options_.clone();
        let run_return_status = context.status;
        let mut return_status = highs_status_from_highs_model_status(self.model_status_);
        if return_status != run_return_status {
            let text = self.model_status_to_string(self.model_status_);
            highs_log_dev(
                &opt_rc.borrow().log_options,
                HighsLogType::Error,
                "Highs::returnFromOptimizeModel: run_return_status = %d != %d = return_status = highsStatusFromHighsModelStatus(model_status_ = %s)\n",
                &[Arg::I(run_return_status as i32 as i64), Arg::I(return_status as i32 as i64), s(&text)],
            );
        }
        // (return_status == run_return_status is asserted)
        use HighsModelStatus as M;
        match self.model_status_ {
            // First consider the error returns
            M::Notset | M::LoadError | M::ModelError | M::PresolveError | M::SolveError | M::PostsolveError | M::MemoryLimit => {
                // Don't clear the model status!
                self.invalidate_info();
                self.invalidate_run_data();
                self.invalidate_solution();
                self.invalidate_basis();
            }
            // Then consider the OK returns
            M::ModelEmpty => {
                self.invalidate_info();
                self.invalidate_run_data();
                self.invalidate_solution();
                self.invalidate_basis();
            }
            M::Optimal => {}
            M::Infeasible | M::Unbounded | M::ObjectiveBound | M::ObjectiveTarget => {}
            M::UnboundedOrInfeasible => {
                let o = opt_rc.borrow();
                if o.allow_unbounded_or_infeasible
                    || (use_ipm(&o.solver) && o.run_crossover == K_HIGHS_ON_STRING)
                    || o.solver == K_PDLP_STRING
                    || self.model_.is_mip()
                {
                } else {
                    // This model status is not permitted unless IPM is run
                    // without crossover, if PDLP is used, or if the problem
                    // is a MIP (#3383)
                    highs_log_user(
                        &o.log_options,
                        HighsLogType::Error,
                        "returnFromHighs: HighsModelStatus::kUnboundedOrInfeasible is not permitted\n",
                        &[],
                    );
                    return_status = HighsStatus::Error;
                }
            }
            // Finally consider the warning returns
            M::TimeLimit | M::IterationLimit | M::SolutionLimit | M::Interrupt | M::HighsInterrupt | M::Unknown => {}
        }
        // Now to check what's available with each model status (the
        // statements of the original are asserts)
        let have_primal_solution = self.solution_.value_valid;
        let have_dual_solution = self.solution_.dual_valid;
        let have_basis = self.basis_.valid;
        {
            let o = opt_rc.borrow();
            if have_primal_solution && debug_primal_solution_right_size(&o, &self.model_.lp_, &self.solution_) == HighsDebugStatus::LogicalError {
                return_status = HighsStatus::Error;
            }
            if have_dual_solution && debug_dual_solution_right_size(&o, &self.model_.lp_, &self.solution_) == HighsDebugStatus::LogicalError {
                return_status = HighsStatus::Error;
            }
            if have_basis && debug_basis_right_size(&o, &self.model_.lp_, &self.basis_) == HighsDebugStatus::LogicalError {
                return_status = HighsStatus::Error;
            }
            if have_primal_solution {
                // Debug the Highs solution - needs primal values at least
                if debug_highs_solution_with_status(
                    b"Return from optimizeModel()",
                    &o,
                    &self.model_,
                    &self.solution_,
                    &self.basis_,
                    self.model_status_,
                    &self.info_,
                ) == HighsDebugStatus::LogicalError
                {
                    return_status = HighsStatus::Error;
                }
            }
            if debug_info(&o, &self.model_.lp_, &self.basis_, &self.solution_, &self.info_, self.model_status_)
                == HighsDebugStatus::LogicalError
            {
                return_status = HighsStatus::Error;
            }
        }

        // optimizeModel() is no longer running
        self.optimize_model_running_ = false;

        // Undo any mods applied by optimizeModelApplyMods()
        self.optimize_model_undo_mods(context, &mut return_status);

        // Unless solved as a MIP, report on the solution
        let solved_as_mip = self.model_.is_mip() && !opt_rc.borrow().solve_relaxation;
        if !solved_as_mip {
            self.report_solved_lp_qp_stats();
        }
        self.return_from_highs(return_status)
    }

    /// `returnFromHighs(return_status)`: checks before returning.
    pub(crate) fn return_from_highs(&mut self, highs_return_status: HighsStatus) -> HighsStatus {
        let mut return_status = highs_return_status;
        self.force_highs_solution_basis_size();
        let opt_rc = self.options_.clone();
        let o = opt_rc.borrow();
        let consistent = debug_highs_basis_consistent(&o, &self.model_.lp_, &self.basis_) != HighsDebugStatus::LogicalError;
        if !consistent {
            highs_log_user(
                &o.log_options,
                HighsLogType::Error,
                "returnFromHighs: Supposed to be a HiGHS basis, but not consistent\n",
                &[],
            );
            return_status = HighsStatus::Error;
        }
        drop(o);
        // Check that any retained Ekk data - basis and NLA - are OK
        let retained_ekk_data_ok = self.ekk_instance_.debug_retained_data_ok(&self.model_.lp_) != HighsDebugStatus::LogicalError;
        let o = opt_rc.borrow();
        if !retained_ekk_data_ok {
            highs_log_user(&o.log_options, HighsLogType::Error, "returnFromHighs: Retained Ekk data not OK\n", &[]);
            return_status = HighsStatus::Error;
        }
        // Stop the HiGHS run clock if it is running
        {
            let mut t = self.timer_.borrow_mut();
            if t.running(0) {
                t.stop(0);
            }
        }
        let dimensions_ok = self.model_.lp_.legal_dimensions(b"returnFromHighs", &o.log_options);
        if !dimensions_ok {
            highs_log_dev(&o.log_options, HighsLogType::Error, "LP Dimension error in returnFromHighs()\n", &[]);
            return_status = HighsStatus::Error;
        }
        if self.ekk_instance_.status_.has_nla {
            let lp_factor_row_compatible = self.ekk_instance_.lp_factor_row_compatible_with(self.model_.lp_.num_row_);
            if !lp_factor_row_compatible {
                highs_log_dev(
                    &o.log_options,
                    HighsLogType::Warning,
                    "Highs::returnFromHighs(): LP and HFactor have inconsistent numbers of rows\n",
                    &[],
                );
                drop(o);
                // Clear Ekk entirely
                self.ekk_instance_.clear();
            }
        }
        return_status
    }

    /// `reportSolvedLpQpStats()`. The run time line holds a wall-clock time.
    pub(crate) fn report_solved_lp_qp_stats(&self) {
        let o = self.options_.borrow();
        if !o.output_flag.get() {
            return;
        }
        let log_options = &o.log_options;
        let info = HighsLogType::Info;
        if !self.model_.lp_.model_name_.is_empty() {
            highs_log_user(log_options, info, "Model name          : %s\n", &[Arg::S(&self.model_.lp_.model_name_)]);
        }
        let text = self.model_status_to_string(self.model_status_);
        highs_log_user(log_options, info, "Model status        : %s\n", &[s(&text)]);
        let i = &self.info_;
        if i.valid {
            if i.simplex_iteration_count != 0 {
                highs_log_user(log_options, info, &hf("Simplex   iterations: %{H}\n"), &[hi(i.simplex_iteration_count)]);
            }
            if i.ipm_iteration_count != 0 {
                highs_log_user(log_options, info, &hf("IPM       iterations: %{H}\n"), &[hi(i.ipm_iteration_count)]);
            }
            if i.crossover_iteration_count != 0 {
                highs_log_user(log_options, info, &hf("Crossover iterations: %{H}\n"), &[hi(i.crossover_iteration_count)]);
            }
            if i.pdlp_iteration_count != 0 {
                highs_log_user(log_options, info, &hf("PDLP      iterations: %{H}\n"), &[hi(i.pdlp_iteration_count)]);
            }
            if i.qp_iteration_count != 0 {
                highs_log_user(log_options, info, &hf("QP ASM    iterations: %{H}\n"), &[hi(i.qp_iteration_count)]);
            }
            highs_log_user(log_options, info, "Objective value     : %17.10e\n", &[Arg::F(i.objective_function_value)]);
        }
        if self.solution_.dual_valid && i.primal_dual_objective_error < K_HIGHS_INF {
            highs_log_user(log_options, info, "P-D objective error : %17.10e\n", &[Arg::F(i.primal_dual_objective_error)]);
        }
        if !o.timeless_log {
            let run_time = self.timer_.borrow().read(0);
            highs_log_user(log_options, info, "HiGHS run time      : %13.2f\n", &[Arg::F(run_time)]);
        }
    }

    /// `crossover(user_solution)`: IPX crossover from a solution. The
    /// checks and the set-up are ported; `callCrossover` is IPX (Phase 10).
    pub fn crossover(&mut self, user_solution: &HighsSolution) -> HighsStatus {
        let return_status;
        let opt_rc = self.options_.clone();
        if self.model_.lp_.is_mip() {
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Cannot apply crossover to solve MIP\n", &[]);
            return_status = HighsStatus::Error;
        } else if self.model_.is_qp() {
            highs_log_user(&opt_rc.borrow().log_options, HighsLogType::Error, "Cannot apply crossover to solve QP\n", &[]);
            return_status = HighsStatus::Error;
        } else {
            self.clear_solver();
            self.solution_ = user_solution.clone();
            // Use IPX crossover to try to form a basic solution
            // (callCrossover(options_, model_.lp_, basis_, solution_,
            // model_status_, info_, callback_), then the objective and the
            // KKT failures)
            ub::not_ported("crossover (Phase 10)");
            return HighsStatus::Error;
        }
        self.return_from_highs(return_status)
    }

    /// `openLogFile(log_file)` (`log_file` is empty by default).
    pub fn open_log_file(&mut self, log_file: &str) -> HighsStatus {
        let o = &mut *self.options_.borrow_mut();
        highs_open_log_file(&mut o.log_options, &mut o.s, log_file);
        HighsStatus::Ok
    }

    /// `closeLogFile()`.
    pub fn close_log_file(&mut self) -> HighsStatus {
        // A shared borrow may be alive while the object is dropped during a
        // panic; then the stream is left to the other owners.
        if let Ok(mut o) = self.options_.try_borrow_mut() {
            if let Some(stream) = o.log_options.log_stream.take() {
                // (Not stdout: asserted.) fflush and fclose
                match &stream {
                    LogStream::File(f) => f.borrow_mut().close(),
                    LogStream::Writer(w) => {
                        let _ = w.borrow_mut().flush();
                    }
                    LogStream::Stdout => {}
                }
            }
        }
        HighsStatus::Ok
    }

    /// `initializeMultiThreading()`. With the serial semantics of
    /// `highs::parallel` (R11), a scheduler of one worker; `threads = 0`
    /// counts the physical cores, and a count above one is Phase 15 (see
    /// `parallel::initialize_scheduler`).
    pub(crate) fn initialize_multi_threading(&mut self) -> HighsStatus {
        let opt_rc = self.options_.clone();
        let threads = opt_rc.borrow().threads;
        parallel::initialize_scheduler(threads as i32);
        self.max_threads_ = parallel::num_threads() as HighsInt;
        let o = opt_rc.borrow();
        let log_options = &o.log_options;
        // available_core_count() is slow: only call it when it is logged
        if o.output_flag.get() && o.log_dev_level.get() != 0 {
            let available_cores = parallel::available_core_count();
            highs_log_dev(
                log_options,
                HighsLogType::Info,
                "Scheduler initialized: %d threads (physical cores: %d)\n",
                &[int(self.max_threads_), Arg::I(available_cores as i32 as i64)],
            );
            if self.max_threads_ as i32 > available_cores as i32 {
                highs_log_dev(
                    log_options,
                    HighsLogType::Warning,
                    "Thread count (%d) exceeds physical cores (%d); consider reducing threads or calling Highs::resetThreadScheduler()\n",
                    &[int(self.max_threads_), Arg::I(available_cores as i32 as i64)],
                );
            }
        }
        if o.threads != 0 && self.max_threads_ != o.threads {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Option 'threads' is set to %d but the scheduler has already been initialized to use %d threads. The previous scheduler instance can be destroyed by calling Highs::resetThreadScheduler().\n",
                &[int(o.threads), int(self.max_threads_)],
            );
            return HighsStatus::Error;
        }
        if self.max_threads_ <= 0 {
            highs_log_dev(log_options, HighsLogType::Error, "max_threads() returns %d\n", &[int(self.max_threads_)]);
            return HighsStatus::Error;
        }
        highs_log_dev(log_options, HighsLogType::Detailed, "Running with %d thread(s)\n", &[int(self.max_threads_)]);

        HighsStatus::Ok
    }

    /// `resetThreadScheduler(blocking)` (static): shuts down this thread's
    /// scheduler.
    pub fn reset_thread_scheduler(_blocking: bool) {
        parallel::shutdown_scheduler();
    }

    /// `getThreadSchedulerNumThreads()` (static).
    pub fn get_thread_scheduler_num_threads() -> HighsInt {
        if !parallel::is_running() {
            return 0;
        }
        parallel::num_threads() as HighsInt
    }

    /// `resetGlobalScheduler(blocking)` (static, deprecated in favour of
    /// `resetThreadScheduler()`).
    pub fn reset_global_scheduler(blocking: bool) {
        Self::reset_thread_scheduler(blocking);
    }

    /// `initializeExtras(directory, search_if_empty)` (static): loading
    /// the extras library is Phase 15.
    pub fn initialize_extras(_directory: &str, _search_if_empty: bool) -> HighsStatus {
        ub::not_ported("HighsExtras::initialize (Phase 15)");
        HighsStatus::Error
    }

    /// `initializeSingleThreadedProfiling(profiling)`.
    pub(crate) fn initialize_single_threaded_profiling(&mut self, profiling: Option<Rc<RefCell<HighsProfiling>>>) {
        let Some(profiling) = profiling else { return };
        profiling.borrow_mut().multi_threaded = false;
        self.initialize_profiling(Some(profiling));
    }

    /// `initializeProfiling(profiling)`.
    pub(crate) fn initialize_profiling(&mut self, profiling: Option<Rc<RefCell<HighsProfiling>>>) {
        let Some(profiling) = profiling else { return };
        if self.profiling_.is_some() {
            return;
        }
        let (sub_solver, mip) = {
            let o = self.options_.borrow();
            let sub_solver = o.log_dev_level.get() > 0;
            let mip = sub_solver && (K_HIGHS_ANALYSIS_LEVEL_MIP_TIME as HighsInt & o.highs_analysis_level) != 0;
            (sub_solver, mip)
        };
        {
            let mut p = profiling.borrow_mut();
            p.initialize(self.timer_.clone(), sub_solver, mip);
            p.model_name_ = self.model_.lp_.model_name_.clone();
        }
        self.set_profiling(profiling);
    }

    /// `resetProfiling()`.
    pub(crate) fn reset_profiling(&mut self) {
        let Some(profiling) = self.profiling_.clone() else { return };
        self.clear_profiling();
        self.initialize_profiling(Some(profiling));
    }

    /// `clearProfiling()`.
    pub(crate) fn clear_profiling(&mut self) {
        let Some(p) = self.profiling_.take() else { return };
        p.borrow_mut().clear();
    }

    /// `setProfiling(profiling)`.
    pub(crate) fn set_profiling(&mut self, profiling: Rc<RefCell<HighsProfiling>>) {
        self.profiling_ = Some(profiling);
    }

    /// `negativeArgumentError(method, argument)`.
    pub fn negative_argument_error(&self, method: &str, argument: &str) -> HighsStatus {
        highs_log_user(
            &self.options_.borrow().log_options,
            HighsLogType::Error,
            "Highs::%s: Parameter \"%s\" cannot be negative\n",
            &[s(method), s(argument)],
        );
        HighsStatus::Error
    }

    /// `nullArgumentError(method, argument)`.
    pub fn null_argument_error(&self, method: &str, argument: &str) -> HighsStatus {
        highs_log_user(
            &self.options_.borrow().log_options,
            HighsLogType::Error,
            "Highs::%s: Parameter \"%s\" cannot be NULL\n",
            &[s(method), s(argument)],
        );
        HighsStatus::Error
    }
}

