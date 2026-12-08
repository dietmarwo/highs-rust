//! Port of `highs/lp_data/HighsIis.h` and `highs/lp_data/HighsIis.cpp`
//! (stage 8e): the irreducible infeasible subset of an LP.
//!
//! - `HighsIisInfo` with `clear` and `update`; `HighsIis` with every
//!   method of the file, in its order.
//! - `compute` and `lpOk` create `Highs` objects of their own and solve
//!   with them, as the original does (`Highs highs;` on the stack): the
//!   port's `Highs::new()`. The original's inner objects are not
//!   zero-filled, so their members without initialisers are indeterminate;
//!   the IIS code never reads `HighsIis::status_` of an inner object, and
//!   the solver members follow the rules of Phase 7 (H47).
//! - `HighsIis::status_` has no initialiser in the original: the port's
//!   starts at zero (`kIisModelStatusUnknown`), as in the gate's
//!   zero-filled `Highs`. Every read of it in `Highs::getIisInterface`
//!   follows a `clear` or an assignment.
//! - The time strings of `reportIteration` and `reportFinal` are wall-clock
//!   times; `reportIteration` decides by the run times (5 s) whether to
//!   print a line that is not forced.

use crate::cxx;
use crate::cxx::printf::{printf, Arg};
use crate::cxx::ub;
use crate::highs::Highs;
use crate::io::highs_io::{highs_format_to_string, highs_log_user};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_interface::GetOut;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::hstruct::HighsBasis;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;

/// `kIisDevReport`.
pub const K_IIS_DEV_REPORT: bool = false;

// IisBoundStatus
pub const K_IIS_BOUND_STATUS_DROPPED: HighsInt = -1;
pub const K_IIS_BOUND_STATUS_NULL: HighsInt = 0;
pub const K_IIS_BOUND_STATUS_FREE: HighsInt = 1;
pub const K_IIS_BOUND_STATUS_LOWER: HighsInt = 2;
pub const K_IIS_BOUND_STATUS_UPPER: HighsInt = 3;
pub const K_IIS_BOUND_STATUS_BOXED: HighsInt = 4;

// IisModelStatus
pub const K_IIS_MODEL_STATUS_FEASIBLE: HighsInt = -1;
pub const K_IIS_MODEL_STATUS_UNKNOWN: HighsInt = 0;
pub const K_IIS_MODEL_STATUS_TIME_LIMIT: HighsInt = 1;
pub const K_IIS_MODEL_STATUS_REDUCIBLE: HighsInt = 2;
pub const K_IIS_MODEL_STATUS_IRREDUCIBLE: HighsInt = 3;

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

fn int(v: HighsInt) -> Arg<'static> {
    Arg::I(v as i32 as i64)
}

/// `HighsIisInfo`.
#[derive(Clone, Debug, PartialEq)]
pub struct HighsIisInfo {
    pub num_lp_solved: HighsInt,
    pub sum_simplex_iteration_counts: HighsInt,
    pub min_simplex_iteration_count: HighsInt,
    pub max_simplex_iteration_count: HighsInt,
    pub sum_simplex_times: f64,
    pub min_simplex_time: f64,
    pub max_simplex_time: f64,
    /// IIS logging state (persists across calls).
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
        self.num_lp_solved = 0;
        self.sum_simplex_iteration_counts = 0;
        self.min_simplex_iteration_count = 0;
        self.max_simplex_iteration_count = 0;
        self.sum_simplex_times = 0.0;
        self.min_simplex_time = 0.0;
        self.max_simplex_time = 0.0;
        // Reset IIS logging state
        self.iis_last_disptime = -K_HIGHS_INF;
        self.iis_num_disp_lines = 0;
    }

    /// `update(simplex_time, simplex_iterations)`.
    pub fn update(&mut self, simplex_time: f64, simplex_iterations: HighsInt) {
        if self.num_lp_solved == 0 {
            self.min_simplex_iteration_count = K_HIGHS_I_INF;
            self.min_simplex_time = K_HIGHS_INF;
        }
        self.num_lp_solved += 1;
        self.sum_simplex_times += simplex_time;
        self.min_simplex_time = cxx::min(simplex_time, self.min_simplex_time);
        self.max_simplex_time = cxx::max(simplex_time, self.max_simplex_time);
        self.sum_simplex_iteration_counts = self.sum_simplex_iteration_counts.wrapping_add(simplex_iterations);
        self.min_simplex_iteration_count = cxx::min(simplex_iterations, self.min_simplex_iteration_count);
        self.max_simplex_iteration_count = cxx::max(simplex_iterations, self.max_simplex_iteration_count);
    }
}

/// `HighsIis`. `status_` has no initialiser in the original (see the
/// module comment).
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

/// The `solveLp` lambda of `compute`: solves with `highs`, recording the
/// time and iterations in `info`.
fn compute_solve_lp(highs: &mut Highs, info: &mut HighsIisInfo) -> HighsStatus {
    let mut simplex_time = -highs.get_run_time();
    let mut simplex_iterations = -highs.get_info().simplex_iteration_count;
    let run_status = highs.optimize_model();
    simplex_time += highs.get_run_time();
    simplex_iterations = simplex_iterations.wrapping_add(highs.get_info().simplex_iteration_count);
    info.update(simplex_time, simplex_iterations);
    if run_status != HighsStatus::Ok {
        return run_status;
    }
    // (use_sensitivity_filter is a constant false: the rest of the lambda
    // is dead code)
    run_status
}

impl HighsIis {
    /// `HighsIis()`.
    pub fn new() -> Self {
        Self::default()
    }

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

    /// `clearLogInfo()`.
    pub fn clear_log_info(&mut self) {
        self.info_.iis_last_disptime = -K_HIGHS_INF;
        self.info_.iis_num_disp_lines = 0;
    }

    /// `invalid(lp)`.
    pub fn invalid(&mut self, lp: &HighsLp) {
        self.clear();
        self.col_status_ = vec![K_IIS_STATUS_MAYBE_IN_CONFLICT as HighsInt; u(lp.num_col_)];
        self.row_status_ = vec![K_IIS_STATUS_MAYBE_IN_CONFLICT as HighsInt; u(lp.num_row_)];
    }

    /// `iisBoundStatusToString(bound_status)`.
    pub fn iis_bound_status_to_string(&self, bound_status: HighsInt) -> &'static str {
        if bound_status == K_IIS_BOUND_STATUS_DROPPED {
            return "Dropped";
        }
        if bound_status == K_IIS_BOUND_STATUS_NULL {
            return "   Null";
        }
        if bound_status == K_IIS_BOUND_STATUS_FREE {
            return "   Free";
        }
        if bound_status == K_IIS_BOUND_STATUS_LOWER {
            return "  Lower";
        }
        if bound_status == K_IIS_BOUND_STATUS_UPPER {
            return "  Upper";
        }
        if bound_status == K_IIS_BOUND_STATUS_BOXED {
            return "  Boxed";
        }
        "*****"
    }

    /// `iisModelStatusToString(model_status)`.
    pub fn iis_model_status_to_string(&self, model_status: HighsInt) -> &'static str {
        if model_status == K_IIS_MODEL_STATUS_FEASIBLE {
            return "Feasible";
        }
        if model_status == K_IIS_MODEL_STATUS_UNKNOWN {
            return "Unknown";
        }
        if model_status == K_IIS_MODEL_STATUS_TIME_LIMIT {
            return "Time limit reached";
        }
        if model_status == K_IIS_MODEL_STATUS_REDUCIBLE {
            return "Reducible";
        }
        if model_status == K_IIS_MODEL_STATUS_IRREDUCIBLE {
            return "Irreducible";
        }
        "*****"
    }

    /// `report(message, lp)` (only called under `kIisDevReport`). The
    /// original reads the LP's bounds of the first IIS columns and rows,
    /// not of the IIS's own indices.
    pub fn report(&self, message: &str, lp: &HighsLp) {
        let num_iis_col = self.col_index_.len() as HighsInt;
        let num_iis_row = self.row_index_.len() as HighsInt;
        if num_iis_col > 10 || num_iis_row > 10 {
            return;
        }
        if lp.col_lower_.len() < u(num_iis_col) || lp.col_upper_.len() < u(num_iis_col) || lp.row_lower_.len() < u(num_iis_row) || lp.row_upper_.len() < u(num_iis_row) {
            ub::note("HighsIis::report reads past the LP's bounds");
            return;
        }
        printf("\nIIS %s\n===\n", &[Arg::S(message.as_bytes())]);
        printf("Column: ", &[]);
        for i_col in 0..num_iis_col {
            printf("%9d ", &[int(i_col)]);
        }
        printf("\nStatus: ", &[]);
        for i_col in 0..num_iis_col {
            printf("%9s ", &[Arg::S(self.iis_bound_status_to_string(self.col_bound_[u(i_col)]).as_bytes())]);
        }
        printf("\nLower:  ", &[]);
        for i_col in 0..num_iis_col {
            printf("%9.2g ", &[Arg::F(lp.col_lower_[u(i_col)])]);
        }
        printf("\nUpper:  ", &[]);
        for i_col in 0..num_iis_col {
            printf("%9.2g ", &[Arg::F(lp.col_upper_[u(i_col)])]);
        }
        printf("\n", &[]);
        printf("Row:    Status     Lower     Upper\n", &[]);
        for i_row in 0..num_iis_row {
            printf(
                "%2d   %9s %9.2g %9.2g\n",
                &[
                    int(i_row),
                    Arg::S(self.iis_bound_status_to_string(self.row_bound_[u(i_row)]).as_bytes()),
                    Arg::F(lp.row_lower_[u(i_row)]),
                    Arg::F(lp.row_upper_[u(i_row)]),
                ],
            );
        }
        printf("\n", &[]);
    }

    /// `reportIteration(options, iter, num_rows_remaining, force)`. The
    /// widths of the original's `%*` conversions are constants (11, 21 and
    /// 24), written into the formats.
    pub fn report_iteration(&mut self, options: &HighsOptions, iter: HighsInt, num_rows_remaining: HighsInt, force: bool) {
        let output_flag = options.log_options.output_flag();
        if !output_flag {
            return;
        }
        let min_interval = 5.0;
        let runtime = self.info_.sum_simplex_times;
        if !force && self.info_.iis_last_disptime > -0.5 * K_HIGHS_INF && runtime - self.info_.iis_last_disptime < min_interval {
            return;
        }
        // Update last time only when we actually print a line
        self.info_.iis_last_disptime = runtime;
        // gap = 17; w_iter = strlen("Iteration") + 2 = 11; w_rows =
        // strlen("Rows") + gap = 21; w_time = strlen("Runtime") + gap = 24

        // Print header every 20 lines (and on first line)
        if self.info_.iis_num_disp_lines % 20 == 0 {
            highs_log_user(
                &options.log_options,
                HighsLogType::Info,
                "%11s%21s%24s\n",
                &[Arg::S(b"Iteration"), Arg::S(b"Rows"), Arg::S(b"Runtime")],
            );
        }
        self.info_.iis_num_disp_lines += 1;
        let time_string = highs_format_to_string("%.2fs", &[Arg::F(runtime)]);
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            "%11d%21d%24s\n",
            &[int(iter), int(num_rows_remaining), Arg::S(&time_string)],
        );
    }

    /// `reportFinal(options)` (the label width 19 written into the
    /// formats).
    pub fn report_final(&self, options: &HighsOptions) {
        let output_flag = options.log_options.output_flag();
        if !output_flag {
            return;
        }
        let log_options = &options.log_options;
        highs_log_user(log_options, HighsLogType::Info, "\n", &[]);
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "%-19s : %s\n",
            &[Arg::S(b"IIS status"), Arg::S(self.iis_model_status_to_string(self.status_).as_bytes())],
        );
        highs_log_user(log_options, HighsLogType::Info, "%-19s : %d\n", &[Arg::S(b"Rows"), Arg::I(self.row_index_.len() as i32 as i64)]);
        highs_log_user(log_options, HighsLogType::Info, "%-19s : %d\n", &[Arg::S(b"Columns"), Arg::I(self.col_index_.len() as i32 as i64)]);
        highs_log_user(log_options, HighsLogType::Info, "%-19s : %.2fs\n", &[Arg::S(b"HiGHS run time"), Arg::F(self.info_.sum_simplex_times)]);
    }

    /// `addCol(col, status)` (`status` is `kIisBoundStatusNull` by
    /// default).
    pub fn add_col(&mut self, col: HighsInt, status: HighsInt) {
        self.col_index_.push(col);
        self.col_bound_.push(status);
    }

    /// `addRow(row, status)`.
    pub fn add_row(&mut self, row: HighsInt, status: HighsInt) {
        self.row_index_.push(row);
        self.row_bound_.push(status);
    }

    /// `removeCol(col)` (`col < num_col` is asserted).
    pub fn remove_col(&mut self, col: HighsInt) {
        let num_col = self.col_index_.len() as HighsInt;
        self.col_index_[u(col)] = self.col_index_[u(num_col - 1)];
        self.col_index_.truncate(u(num_col - 1));
    }

    /// `removeRow(row)`.
    pub fn remove_row(&mut self, row: HighsInt) {
        let num_row = self.row_index_.len() as HighsInt;
        self.row_index_[u(row)] = self.row_index_[u(num_row - 1)];
        self.row_index_.truncate(u(num_row - 1));
    }

    /// `trivial(lp, options)`: inconsistent bounds, or an empty row that
    /// cannot have zero activity.
    pub fn trivial(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        self.clear();
        let col_priority = (K_IIS_STRATEGY_COL_PRIORITY as HighsInt & options.iis_strategy) != 0;
        for k in 0..2 {
            if (col_priority && k == 0) || (!col_priority && k == 1) {
                // Loop over columns first
                for i_col in 0..lp.num_col_ {
                    if lp.col_lower_[u(i_col)] - lp.col_upper_[u(i_col)] > 2.0 * options.primal_feasibility_tolerance {
                        self.add_col(i_col, K_IIS_BOUND_STATUS_BOXED);
                        break;
                    }
                }
                if !self.col_index_.is_empty() {
                    break;
                }
            } else {
                // Loop over rows first
                for i_row in 0..lp.num_row_ {
                    if lp.row_lower_[u(i_row)] - lp.row_upper_[u(i_row)] > 2.0 * options.primal_feasibility_tolerance {
                        self.add_row(i_row, K_IIS_BOUND_STATUS_BOXED);
                        break;
                    }
                }
                if !self.row_index_.is_empty() {
                    break;
                }
            }
        }
        let num_iis_col = self.col_index_.len() as HighsInt;
        let num_iis_row = self.row_index_.len() as HighsInt;
        // If one is found then we've found an IIS
        if num_iis_col + num_iis_row > 0 {
            // (Should have found exactly 1: asserted.)
            self.valid_ = true;
            self.status_ = K_IIS_MODEL_STATUS_IRREDUCIBLE;
            self.strategy_ = options.iis_strategy;
            return true;
        }
        // Now look for empty rows that cannot have zero activity
        let mut count: Vec<HighsInt> = Vec::new();
        // Get the row counts
        let m = &lp.a_matrix_;
        if m.is_colwise() {
            count = vec![0; u(lp.num_row_)];
            for i_col in 0..lp.num_col_ {
                for i_el in m.start_[u(i_col)]..m.start_[u(i_col) + 1] {
                    count[u(m.index_[u(i_el)])] += 1;
                }
            }
        } else {
            for i_row in 0..lp.num_row_ {
                count.push(m.start_[u(i_row) + 1] - m.start_[u(i_row)]);
            }
        }
        // (row_index_ is empty: asserted.)
        for i_row in 0..lp.num_row_ {
            if count[u(i_row)] > 0 {
                continue;
            }
            if lp.row_lower_[u(i_row)] > options.primal_feasibility_tolerance {
                self.add_row(i_row, K_IIS_BOUND_STATUS_LOWER);
            } else if lp.row_upper_[u(i_row)] < -options.primal_feasibility_tolerance {
                self.add_row(i_row, K_IIS_BOUND_STATUS_UPPER);
            }
            if !self.row_index_.is_empty() {
                // If one is found then we've found an IIS
                self.valid_ = true;
                self.status_ = K_IIS_MODEL_STATUS_IRREDUCIBLE;
                self.strategy_ = options.iis_strategy;
                return true;
            }
        }
        false
    }

    /// `rowValueBounds(lp, options)`: a row whose activity bounds (from
    /// the column bounds) exclude its bounds.
    pub fn row_value_bounds(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        // Look for infeasible rows based on row value bounds
        self.clear();
        let mut lower_value: Vec<f64> = Vec::new();
        let mut upper_value: Vec<f64> = Vec::new();
        let m = &lp.a_matrix_;
        if m.is_colwise() {
            lower_value = vec![0.0; u(lp.num_row_)];
            upper_value = vec![0.0; u(lp.num_row_)];
            for i_col in 0..lp.num_col_ {
                let lower = lp.col_lower_[u(i_col)];
                let upper = lp.col_upper_[u(i_col)];
                for i_el in m.start_[u(i_col)]..m.start_[u(i_col) + 1] {
                    let i_row = u(m.index_[u(i_el)]);
                    let value = m.value_[u(i_el)];
                    if value > 0.0 {
                        lower_value[i_row] += value * lower;
                        upper_value[i_row] += value * upper;
                    } else {
                        lower_value[i_row] += value * upper;
                        upper_value[i_row] += value * lower;
                    }
                }
            }
        } else {
            for i_row in 0..lp.num_row_ {
                let mut lower_row_value = 0.0;
                let mut upper_row_value = 0.0;
                for i_el in m.start_[u(i_row)]..m.start_[u(i_row) + 1] {
                    let i_col = u(m.index_[u(i_el)]);
                    let lower = lp.col_lower_[i_col];
                    let upper = lp.col_upper_[i_col];
                    let value = m.value_[u(i_el)];
                    if value > 0.0 {
                        lower_row_value += value * lower;
                        upper_row_value += value * upper;
                    } else {
                        lower_row_value += value * upper;
                        upper_row_value += value * lower;
                    }
                }
                lower_value.push(lower_row_value);
                upper_value.push(upper_row_value);
            }
        }
        // (above_upper is only read by asserts after the loop)
        let mut below_lower = false;
        for i_row in 0..lp.num_row_ {
            let r = u(i_row);
            below_lower = upper_value[r] < lp.row_lower_[r] - options.primal_feasibility_tolerance;
            let above_upper = lower_value[r] > lp.row_upper_[r] + options.primal_feasibility_tolerance;
            if below_lower || above_upper {
                self.row_index_.push(i_row);
                if below_lower {
                    self.row_bound_.push(K_IIS_BOUND_STATUS_LOWER);
                } else {
                    self.row_bound_.push(K_IIS_BOUND_STATUS_UPPER);
                }
                break;
            }
        }
        if self.row_index_.is_empty() {
            // Nothing found, but IIS data still valid
            self.clear();
            self.valid_ = true;
            self.status_ = K_IIS_MODEL_STATUS_UNKNOWN;
            self.strategy_ = options.iis_strategy;
            return false;
        }
        // Found an infeasible row
        let i_row = self.row_index_[0];
        let r = u(i_row);
        let row_name_string: Vec<u8> = if !lp.row_names_.is_empty() {
            let mut v = b"(".to_vec();
            v.extend_from_slice(&lp.row_names_[r]);
            v.push(b')');
            v
        } else {
            Vec::new()
        };
        if below_lower {
            highs_log_user(
                &options.log_options,
                HighsLogType::Info,
                "LP row %d %shas maximum row value of %g, below lower bound of %g\n",
                &[int(i_row), Arg::S(&row_name_string), Arg::F(upper_value[r]), Arg::F(lp.row_lower_[r])],
            );
        } else {
            highs_log_user(
                &options.log_options,
                HighsLogType::Info,
                "LP row %d %shas minimum row value of %g, above upper bound of %g\n",
                &[int(i_row), Arg::S(&row_name_string), Arg::F(lower_value[r]), Arg::F(lp.row_upper_[r])],
            );
        }
        let set_col_bound = |iis: &mut HighsIis, value: f64| {
            if below_lower {
                if value > 0.0 {
                    iis.col_bound_.push(K_IIS_BOUND_STATUS_UPPER);
                } else {
                    iis.col_bound_.push(K_IIS_BOUND_STATUS_LOWER);
                }
            } else if value > 0.0 {
                iis.col_bound_.push(K_IIS_BOUND_STATUS_LOWER);
            } else {
                iis.col_bound_.push(K_IIS_BOUND_STATUS_UPPER);
            }
        };
        if m.is_colwise() {
            for i_col in 0..lp.num_col_ {
                for i_el in m.start_[u(i_col)]..m.start_[u(i_col) + 1] {
                    let value = m.value_[u(i_el)];
                    if m.index_[u(i_el)] == i_row && value != 0.0 {
                        self.col_index_.push(i_col);
                        set_col_bound(self, value);
                    }
                }
            }
        } else {
            for i_el in m.start_[r]..m.start_[r + 1] {
                let i_col = m.index_[u(i_el)];
                let value = m.value_[u(i_el)];
                if value != 0.0 {
                    self.col_index_.push(i_col);
                    set_col_bound(self, value);
                }
            }
        }
        // (At least one column in the IIS, and consistent sizes: asserted.)
        self.valid_ = true;
        self.status_ = K_IIS_MODEL_STATUS_IRREDUCIBLE;
        self.strategy_ = options.iis_strategy;
        true
    }

    /// `deduce(lp, options, callback, basis)`: forms the LP of the rows in
    /// `row_index_` and the columns with nonzeros in them, and computes its
    /// IIS (`basis` is not used).
    pub fn deduce(&mut self, lp: &HighsLp, options: &HighsOptions, callback: &HighsCallback, _basis: &HighsBasis) -> HighsStatus {
        // (The number of infeasible rows must be positive: asserted.)
        // Identify the LP corresponding to the set of infeasible rows
        let from_row: Vec<HighsInt> = self.row_index_.clone();
        let mut from_col: Vec<HighsInt> = Vec::new();
        let mut to_row: Vec<HighsInt> = vec![-1; u(lp.num_row_)];
        // Only uses this->row_index_ to initialise from_row, so can clear
        self.clear_data();
        // (The matrix is column-wise: asserted.)
        let m = &lp.a_matrix_;
        for (i_x, &r) in from_row.iter().enumerate() {
            to_row[u(r)] = i_x as HighsInt;
        }
        // Identify the columns (from_col) with nonzeros in the infeasible
        // rows
        for i_col in 0..lp.num_col_ {
            let mut use_col = false;
            for i_el in m.start_[u(i_col)]..m.start_[u(i_col) + 1] {
                use_col = use_col || to_row[u(m.index_[u(i_el)])] >= 0;
            }
            if use_col {
                from_col.push(i_col);
            }
        }
        let to_num_col = from_col.len() as HighsInt;
        let to_num_row = from_row.len() as HighsInt;
        let mut to_lp = HighsLp::new();
        to_lp.num_col_ = to_num_col;
        to_lp.num_row_ = to_num_row;
        to_lp.a_matrix_.num_col_ = to_lp.num_col_;
        to_lp.a_matrix_.num_row_ = to_lp.num_row_;
        let has_col_names = !lp.col_names_.is_empty();
        for i_col in 0..u(to_num_col) {
            let c = u(from_col[i_col]);
            to_lp.col_cost_.push(0.0);
            to_lp.col_lower_.push(lp.col_lower_[c]);
            to_lp.col_upper_.push(lp.col_upper_[c]);
            if has_col_names {
                to_lp.col_names_.push(lp.col_names_[c].clone());
            }
            for i_el in m.start_[c]..m.start_[c + 1] {
                let i_row = u(m.index_[u(i_el)]);
                if to_row[i_row] >= 0 {
                    to_lp.a_matrix_.index_.push(to_row[i_row]);
                    to_lp.a_matrix_.value_.push(m.value_[u(i_el)]);
                }
            }
            let len = to_lp.a_matrix_.index_.len() as HighsInt;
            to_lp.a_matrix_.start_.push(len);
        }
        let has_row_names = !lp.row_names_.is_empty();
        for i_row in 0..u(to_num_row) {
            let r = u(from_row[i_row]);
            to_lp.row_lower_.push(lp.row_lower_[r]);
            to_lp.row_upper_.push(lp.row_upper_[r]);
            if has_row_names {
                to_lp.row_names_.push(lp.row_names_[r].clone());
            }
        }
        let return_status = self.compute(&to_lp, options, callback, None);
        // Indirect the values into the original LP
        for colindex in self.col_index_.iter_mut() {
            *colindex = from_col[u(*colindex)];
        }
        for rowindex in self.row_index_.iter_mut() {
            *rowindex = from_row[u(*rowindex)];
        }
        if K_IIS_DEV_REPORT {
            self.report("On exit", lp);
        }
        return_status
    }

    /// `setLp(lp)`: the IIS LP, with the incumbent's matrix format.
    pub fn set_lp(&mut self, lp: &HighsLp) {
        let iis_num_col = self.col_index_.len();
        let iis_num_row = self.row_index_.len();
        let colwise = lp.a_matrix_.is_colwise();
        // Scatter the IIS rows (cols) into a full-length vector to identify
        // IIS rows (cols) with LP rows (cols) according to whether the
        // incumbent matrix is col-wise or row-wise
        let mut iis_row: Vec<HighsInt> = Vec::new();
        let mut iis_col: Vec<HighsInt> = Vec::new();
        if colwise {
            iis_row = vec![-1; u(lp.num_row_)];
            for iis_r in 0..iis_num_row {
                iis_row[u(self.row_index_[iis_r])] = iis_r as HighsInt;
            }
        } else {
            iis_col = vec![-1; u(lp.num_col_)];
            for iis_c in 0..iis_num_col {
                iis_col[u(self.col_index_[iis_c])] = iis_c as HighsInt;
            }
        }
        // (Port only: an IS whose bounds were not formed with its indices,
        // as the elasticity filter leaves one when it ends "feasible" after
        // enforcing rows, is read past its bound vectors)
        if self.row_bound_.len() < iis_num_row || self.col_bound_.len() < iis_num_col {
            ub::note("setLp reads past the IIS bound statuses (an IS without bounds from the elasticity filter)");
            return;
        }
        let iis_lp = &mut self.model_.lp_;
        iis_lp.clear();
        let m = &lp.a_matrix_;
        let has_row_name = !lp.row_names_.is_empty();
        for iis_r in 0..iis_num_row {
            let i_row = u(self.row_index_[iis_r]);
            if has_row_name {
                iis_lp.row_names_.push(lp.row_names_[i_row].clone());
            }
            let row_bound = self.row_bound_[iis_r];
            // (row_bound is Lower, Upper or Boxed: asserted.)
            let bound = if row_bound == K_IIS_BOUND_STATUS_LOWER || row_bound == K_IIS_BOUND_STATUS_BOXED { lp.row_lower_[i_row] } else { -K_HIGHS_INF };
            iis_lp.row_lower_.push(bound);
            let bound = if row_bound == K_IIS_BOUND_STATUS_UPPER || row_bound == K_IIS_BOUND_STATUS_BOXED { lp.row_upper_[i_row] } else { K_HIGHS_INF };
            iis_lp.row_upper_.push(bound);
            if !colwise {
                for i_el in m.start_[i_row]..m.start_[i_row + 1] {
                    let i_col = u(m.index_[u(i_el)]);
                    let iis_c = iis_col[i_col];
                    if iis_c >= 0 {
                        iis_lp.a_matrix_.index_.push(iis_c);
                        iis_lp.a_matrix_.value_.push(m.value_[u(i_el)]);
                    }
                }
            }
        }
        let has_col_name = !lp.col_names_.is_empty();
        for iis_c in 0..iis_num_col {
            let i_col = u(self.col_index_[iis_c]);
            // Costs in the IIS LP are zero since they play no role in IIS,
            // and when dropping bounds, optimality is the only valid model
            // status
            iis_lp.col_cost_.push(0.0);
            if has_col_name {
                iis_lp.col_names_.push(lp.col_names_[i_col].clone());
            }
            let col_bound = self.col_bound_[iis_c];
            // (col_bound is Lower, Upper, Boxed or Free: asserted.)
            let bound = if col_bound == K_IIS_BOUND_STATUS_LOWER || col_bound == K_IIS_BOUND_STATUS_BOXED { lp.col_lower_[i_col] } else { -K_HIGHS_INF };
            iis_lp.col_lower_.push(bound);
            let bound = if col_bound == K_IIS_BOUND_STATUS_UPPER || col_bound == K_IIS_BOUND_STATUS_BOXED { lp.col_upper_[i_col] } else { K_HIGHS_INF };
            iis_lp.col_upper_.push(bound);
            if colwise {
                for i_el in m.start_[i_col]..m.start_[i_col + 1] {
                    let i_row = u(m.index_[u(i_el)]);
                    let iis_r = iis_row[i_row];
                    if iis_r >= 0 {
                        iis_lp.a_matrix_.index_.push(iis_r);
                        iis_lp.a_matrix_.value_.push(m.value_[u(i_el)]);
                    }
                }
            }
            let len = iis_lp.a_matrix_.index_.len() as HighsInt;
            iis_lp.a_matrix_.start_.push(len);
        }
        iis_lp.num_col_ = iis_lp.col_cost_.len() as HighsInt;
        iis_lp.num_row_ = iis_lp.row_lower_.len() as HighsInt;
        // The IIS LP matrix will have the same format as the incumbent LP
        iis_lp.a_matrix_.format_ = lp.a_matrix_.format_;
        iis_lp.a_matrix_.num_col_ = iis_lp.num_col_;
        iis_lp.a_matrix_.num_row_ = iis_lp.num_row_;
        let mut name = lp.model_name_.clone();
        name.extend_from_slice(b"_IIS");
        iis_lp.model_name_ = name;
    }

    /// `nonIsStatus()`.
    pub fn non_is_status(&self) -> HighsInt {
        let is_feasible = self.status_ == K_IIS_MODEL_STATUS_FEASIBLE;
        let has_is = !self.col_index_.is_empty() || !self.row_index_.is_empty();
        // (No IS for a feasible model, and an IS only with a status of at
        // least kIisModelStatusTimeLimit: asserted.)
        if is_feasible || has_is {
            K_IIS_STATUS_NOT_IN_CONFLICT as HighsInt
        } else {
            K_IIS_STATUS_MAYBE_IN_CONFLICT as HighsInt
        }
    }

    /// `setStatus(lp)`.
    pub fn set_status(&mut self, lp: &HighsLp) {
        if !self.valid_ {
            return;
        }
        let non_is_status = self.non_is_status();
        let in_is_status = if self.status_ == K_IIS_MODEL_STATUS_IRREDUCIBLE {
            K_IIS_STATUS_IN_CONFLICT as HighsInt
        } else {
            K_IIS_STATUS_MAYBE_IN_CONFLICT as HighsInt
        };
        self.col_status_ = vec![non_is_status; u(lp.num_col_)];
        self.row_status_ = vec![non_is_status; u(lp.num_row_)];
        for &c in &self.col_index_ {
            self.col_status_[u(c)] = in_is_status;
        }
        for &r in &self.row_index_ {
            self.row_status_[u(r)] = in_is_status;
        }
    }

    /// `determineBoundStatus(lower, upper, is_row)`.
    pub fn determine_bound_status(&self, lower: f64, upper: f64, is_row: bool) -> HighsInt {
        let iss_bound_status;
        if lower <= -K_HIGHS_INF {
            if upper >= K_HIGHS_INF {
                if is_row {
                    // Free rows can be dropped
                    iss_bound_status = K_IIS_BOUND_STATUS_DROPPED;
                } else {
                    // Free columns can only be dropped if they are empty
                    iss_bound_status = K_IIS_BOUND_STATUS_FREE;
                }
            } else {
                iss_bound_status = K_IIS_BOUND_STATUS_UPPER;
            }
        } else if upper >= K_HIGHS_INF {
            iss_bound_status = K_IIS_BOUND_STATUS_LOWER;
        } else {
            // FX or BX
            iss_bound_status = K_IIS_BOUND_STATUS_BOXED;
        }
        // (Not kIisBoundStatusNull: asserted.)
        iss_bound_status
    }

    /// `compute(lp, options, callback, basis)`: the deletion filter. A
    /// `Highs` object of its own solves `lp` with zero costs, presolve off
    /// and output off; each bound is dropped in turn and kept if the LP
    /// becomes feasible without it.
    pub fn compute(&mut self, lp: &HighsLp, options: &HighsOptions, callback: &HighsCallback, basis: Option<&HighsBasis>) -> HighsStatus {
        let log_options = &options.log_options;
        let col_priority = (K_IIS_STRATEGY_COL_PRIORITY as HighsInt & options.iis_strategy) != 0;
        let row_priority = !col_priority;
        // Initially all columns and rows are candidates for the IIS
        let mut num_rows: HighsInt = 0;
        for i_col in 0..lp.num_col_ {
            let col_status = self.determine_bound_status(lp.col_lower_[u(i_col)], lp.col_upper_[u(i_col)], false);
            self.add_col(i_col, col_status);
        }
        for i_row in 0..lp.num_row_ {
            let row_status = self.determine_bound_status(lp.row_lower_[u(i_row)], lp.row_upper_[u(i_row)], true);
            self.add_row(i_row, row_status);
            if row_status != K_IIS_BOUND_STATUS_DROPPED {
                num_rows += 1;
            }
        }

        let mut highs = Highs::new();
        // (On the stack in the original: the members of the callback's
        // output that nothing sets are indeterminate)
        highs.callback_.borrow_mut().data_out_indeterminate = true;
        highs.pass_options(options);
        highs.set_option_value_bool("output_flag", K_IIS_DEV_REPORT);
        highs.set_option_value_string("presolve", K_HIGHS_OFF_STRING);
        highs.set_option_value_double("time_limit", cxx::max(options.iis_time_limit - self.info_.sum_simplex_times, 0.0));
        // Handle the callback propagation after setting output_flag false,
        // otherwise deprecation message for setLogCallback is echoed
        if log_options.user_log_callback.is_some()
            || callback.active[K_CALLBACK_LOGGING as usize]
            || callback.active[K_CALLBACK_SIMPLEX_INTERRUPT as usize]
        {
            // (Setting the log callback itself is commented out in the
            // original.)
            highs.set_callback(callback.user_callback.clone());
            if callback.active[K_CALLBACK_LOGGING as usize] {
                highs.start_callback(K_CALLBACK_LOGGING);
            }
            if callback.active[K_CALLBACK_SIMPLEX_INTERRUPT as usize] {
                highs.start_callback(K_CALLBACK_SIMPLEX_INTERRUPT);
            }
        }
        let _run_status = highs.pass_model_lp(lp.clone());
        // (kOk: asserted.)
        if let Some(b) = basis {
            highs.set_basis(b, b"");
        }
        // Zero the objective
        let cost: Vec<f64> = vec![0.0; u(lp.num_col_)];
        let _run_status = highs.change_cols_cost_by_range(0, lp.num_col_ - 1, Some(&cost));
        // (kOk: asserted.)
        // Solve the LP
        if let Some(b) = basis {
            highs.set_basis(b, b"");
        }
        let run_status = compute_solve_lp(&mut highs, &mut self.info_);
        // If we fail to establish infeasibility, return the initial subset
        if run_status != HighsStatus::Ok {
            self.valid_ = true;
            self.strategy_ = options.iis_strategy;
            if *highs.get_model_status() == HighsModelStatus::TimeLimit {
                self.status_ = K_IIS_MODEL_STATUS_TIME_LIMIT;
            } else {
                self.status_ = K_IIS_MODEL_STATUS_REDUCIBLE;
            }
            return HighsStatus::Warning;
        }

        // (The model status is infeasible: asserted.)
        let mut iis_status = K_IIS_MODEL_STATUS_IRREDUCIBLE;
        let mut search_return_status = HighsStatus::Ok;

        // Initial logging
        self.clear_log_info();
        let mut iter: HighsInt = 0;
        highs_log_user(log_options, HighsLogType::Info, "\nRunning deletion filter to identify an IIS\n", &[]);
        self.report_iteration(options, iter, num_rows, true);

        // Pass twice: rows before columns, or columns before rows, according
        // to row_priority
        for k in 0..2 {
            let row_deletion = (row_priority && k == 0) || (!row_priority && k == 1);
            // Perform deletion pass
            let num_index = if row_deletion { lp.num_row_ } else { lp.num_col_ };
            for i_x in 0..num_index {
                // Get logging info
                iter += 1;
                let force = row_deletion && (i_x == (num_index - 1));
                // Get status
                let ix_status = if row_deletion { self.row_bound_[u(i_x)] } else { self.col_bound_[u(i_x)] };
                // Skip if status is already free or dropped
                if ix_status == K_IIS_BOUND_STATUS_DROPPED || ix_status == K_IIS_BOUND_STATUS_FREE {
                    // Possibly report
                    self.report_iteration(options, iter, num_rows, force);
                    continue;
                }

                let mut lower = if row_deletion { lp.row_lower_[u(i_x)] } else { lp.col_lower_[u(i_x)] };
                let mut upper = if row_deletion { lp.row_upper_[u(i_x)] } else { lp.col_upper_[u(i_x)] };
                // Record whether the upper bound has been dropped due to the
                // lower bound being kept
                if lower > -K_HIGHS_INF && iis_status != K_IIS_MODEL_STATUS_TIME_LIMIT {
                    // Drop the lower bound temporarily
                    let _ = if row_deletion { highs.change_row_bounds(i_x, -K_HIGHS_INF, upper) } else { highs.change_col_bounds(i_x, -K_HIGHS_INF, upper) };
                    // (kOk: asserted.)
                    // Solve the LP
                    let _ = compute_solve_lp(&mut highs, &mut self.info_);
                    self.process_bound_relaxation(&mut highs, row_deletion, true, i_x, &mut lower, &mut upper, &mut iis_status, &mut search_return_status);
                }
                if upper < K_HIGHS_INF && iis_status != K_IIS_MODEL_STATUS_TIME_LIMIT {
                    // Drop the upper bound temporarily
                    let _ = if row_deletion { highs.change_row_bounds(i_x, lower, K_HIGHS_INF) } else { highs.change_col_bounds(i_x, lower, K_HIGHS_INF) };
                    // (kOk: asserted.)
                    // Solve the LP
                    let _ = compute_solve_lp(&mut highs, &mut self.info_);
                    self.process_bound_relaxation(&mut highs, row_deletion, false, i_x, &mut lower, &mut upper, &mut iis_status, &mut search_return_status);
                }
                // debug_bound_change: check bounds have been changed correctly
                // (the results are only asserted)
                {
                    let mut check_lower = [0.0f64];
                    let mut check_upper = [0.0f64];
                    let mut check_cost = [0.0f64];
                    let mut check_num_ix: HighsInt = 0;
                    let mut check_num_nz: HighsInt = 0;
                    if row_deletion {
                        let out = GetOut { cost: None, lower: Some(&mut check_lower), upper: Some(&mut check_upper), start: None, index: None, value: None };
                        let _ = highs.get_rows_by_range(i_x, i_x, &mut check_num_ix, &mut check_num_nz, out);
                    } else {
                        let out = GetOut {
                            cost: Some(&mut check_cost),
                            lower: Some(&mut check_lower),
                            upper: Some(&mut check_upper),
                            start: None,
                            index: None,
                            value: None,
                        };
                        let _ = highs.get_cols_by_range(i_x, i_x, &mut check_num_ix, &mut check_num_nz, out);
                    }
                }
                let iss_bound_status = self.determine_bound_status(lower, upper, row_deletion);
                if row_deletion {
                    self.row_bound_[u(i_x)] = iss_bound_status;
                    if iss_bound_status == K_IIS_BOUND_STATUS_DROPPED {
                        num_rows -= 1;
                    }
                } else {
                    self.col_bound_[u(i_x)] = iss_bound_status;
                }
                // Possibly report on iteration
                self.report_iteration(options, iter, num_rows, force);
                // (kIisDevReport: the bound status is logged)
            }
            if k == 1 {
                continue;
            }
            // End of first pass: look to simplify second pass
            if row_deletion {
                // Mark empty columns as dropped
                let m = &lp.a_matrix_;
                for i_col in 0..lp.num_col_ {
                    let mut empty_col = true;
                    for i_el in m.start_[u(i_col)]..m.start_[u(i_col) + 1] {
                        if self.row_bound_[u(m.index_[u(i_el)])] != K_IIS_BOUND_STATUS_DROPPED {
                            empty_col = false;
                            break;
                        }
                    }
                    if empty_col {
                        self.col_bound_[u(i_col)] = K_IIS_BOUND_STATUS_DROPPED;
                        let _ = highs.change_col_bounds(i_col, -K_HIGHS_INF, K_HIGHS_INF);
                        // (kOk: asserted.)
                    }
                }
            }
        }
        let mut iss_num_col = 0usize;
        for i_col in 0..u(lp.num_col_) {
            if self.col_bound_[i_col] != K_IIS_BOUND_STATUS_DROPPED {
                self.col_index_[iss_num_col] = self.col_index_[i_col];
                self.col_bound_[iss_num_col] = self.col_bound_[i_col];
                iss_num_col += 1;
            }
        }
        let mut iss_num_row = 0usize;
        for i_row in 0..u(lp.num_row_) {
            if self.row_bound_[i_row] != K_IIS_BOUND_STATUS_DROPPED {
                self.row_index_[iss_num_row] = self.row_index_[i_row];
                self.row_bound_[iss_num_row] = self.row_bound_[i_row];
                iss_num_row += 1;
            }
        }
        // Return final result
        self.valid_ = true;
        self.status_ = iis_status;
        self.strategy_ = options.iis_strategy;
        self.col_index_.truncate(iss_num_col);
        self.col_bound_.truncate(iss_num_col);
        self.row_index_.truncate(iss_num_row);
        self.row_bound_.truncate(iss_num_row);
        search_return_status
    }

    /// `processBoundRelaxation(highs, row_deletion, drop_lower, iX, lower,
    /// upper, iis_status, search_return_status)`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_bound_relaxation(
        &self,
        highs: &mut Highs,
        row_deletion: bool,
        drop_lower: bool,
        i_x: HighsInt,
        lower: &mut f64,
        upper: &mut f64,
        iis_status: &mut HighsInt,
        search_return_status: &mut HighsStatus,
    ) {
        let change = |highs: &mut Highs, lower: f64, upper: f64| {
            let _ = if row_deletion { highs.change_row_bounds(i_x, lower, upper) } else { highs.change_col_bounds(i_x, lower, upper) };
            // (kOk: asserted.)
        };
        // Get model status
        let model_status = *highs.get_model_status();
        if model_status == HighsModelStatus::Optimal {
            // Now feasible, so restore the bound
            change(highs, *lower, *upper);
            // If the lower bound must be kept, then any finite upper bound
            // must be dropped
            let apply_reciprocal_rule = drop_lower && (*upper < K_HIGHS_INF);
            if apply_reciprocal_rule {
                // Drop the upper bound permanently
                *upper = K_HIGHS_INF;
                change(highs, *lower, *upper);
            }
            // (drop_lower implies an infinite upper bound: asserted.)
            // Since upper = kHighsInf, allow the loop to run so that bound
            // status is set as if upper were set to kHighsInf by relaxing it
            // and finding that the LP was still infeasible
        } else if model_status == HighsModelStatus::Infeasible {
            // Bound can be dropped permanently
            if drop_lower {
                *lower = -K_HIGHS_INF;
            } else {
                *upper = K_HIGHS_INF;
            }
        } else if model_status == HighsModelStatus::TimeLimit {
            // Time limit reached, so restore the bound and set iis status to
            // kIisModelStatusTimeLimit
            change(highs, *lower, *upper);
            *iis_status = K_IIS_MODEL_STATUS_TIME_LIMIT;
            *search_return_status = HighsStatus::Warning;
        } else {
            // Unknown failure, so restore the bound and set iis status to
            // kIisModelStatusReducible
            change(highs, *lower, *upper);
            *iis_status = K_IIS_MODEL_STATUS_REDUCIBLE;
            *search_return_status = HighsStatus::Warning;
        }
    }

    /// `indexStatusOk(lp)`.
    pub fn index_status_ok(&self, lp: &HighsLp) -> bool {
        let num_col = lp.num_col_;
        let num_row = lp.num_row_;
        let col_status_size_ok = self.col_status_.len() == u(num_col);
        let row_status_size_ok = self.row_status_.len() == u(num_row);
        if !col_status_size_ok {
            return false;
        }
        if !row_status_size_ok {
            return false;
        }
        // Determine whether this is an IIS or just an IS
        let mut true_iis = false;
        for i_col in 0..u(num_col) {
            if self.col_status_[i_col] == K_IIS_STATUS_IN_CONFLICT as HighsInt {
                true_iis = true;
                break;
            }
        }
        if !true_iis {
            for i_row in 0..u(num_row) {
                if self.row_status_[i_row] == K_IIS_STATUS_IN_CONFLICT as HighsInt {
                    true_iis = true;
                    break;
                }
            }
        }
        // Now check that cols and rows in the IIS are kIisStatusInConflict
        // or kIisStatusMaybeInConflict, according to true_iis, and that all
        // other cols and rows are kIisStatusNotConflict
        let mut col_status = self.col_status_.clone();
        let mut row_status = self.row_status_.clone();
        let illegal_status: HighsInt = -99;
        let in_status = if true_iis { K_IIS_STATUS_IN_CONFLICT } else { K_IIS_STATUS_MAYBE_IN_CONFLICT } as HighsInt;
        for &c in &self.col_index_ {
            if self.col_status_[u(c)] != in_status {
                return false;
            }
            col_status[u(c)] = illegal_status;
        }
        for &r in &self.row_index_ {
            if self.row_status_[u(r)] != in_status {
                return false;
            }
            row_status[u(r)] = illegal_status;
        }
        let non_is_status = self.non_is_status();
        for i_col in 0..u(num_col) {
            if col_status[i_col] > illegal_status && col_status[i_col] != non_is_status {
                return false;
            }
        }
        for i_row in 0..u(num_row) {
            if row_status[i_row] > illegal_status && row_status[i_row] != non_is_status {
                return false;
            }
        }
        true
    }

    /// `lpDataOk(lp, options)`: the IIS LP is the LP restricted to the IIS
    /// columns, rows and bounds.
    pub fn lp_data_ok(&self, lp: &HighsLp, _options: &HighsOptions) -> bool {
        let iis_lp = &self.model_.lp_;
        let iis_num_col = self.col_index_.len();
        let iis_num_row = self.row_index_.len();
        if iis_lp.num_col_ != iis_num_col as HighsInt {
            return false;
        }
        if iis_lp.num_row_ != iis_num_row as HighsInt {
            return false;
        }

        let colwise = lp.a_matrix_.is_colwise();

        let illegal_index: HighsInt = -1;
        let illegal_value = K_HIGHS_INF;
        // iis_row/col give the row/col in the IIS for each row/col in the
        // LP, or an illegal index if the LP row/col isn't in the IIS
        let mut iis_row: Vec<HighsInt> = vec![illegal_index; u(lp.num_row_)];
        let mut iis_col: Vec<HighsInt> = vec![illegal_index; u(lp.num_col_)];
        for iis_r in 0..iis_num_row {
            let i_row = u(self.row_index_[iis_r]);
            iis_row[i_row] = iis_r as HighsInt;
            let row_bound = self.row_bound_[iis_r];
            let bound = if row_bound == K_IIS_BOUND_STATUS_LOWER || row_bound == K_IIS_BOUND_STATUS_BOXED { lp.row_lower_[i_row] } else { -K_HIGHS_INF };
            if iis_lp.row_lower_[iis_r] != bound {
                return false;
            }
            let bound = if row_bound == K_IIS_BOUND_STATUS_UPPER || row_bound == K_IIS_BOUND_STATUS_BOXED { lp.row_upper_[i_row] } else { K_HIGHS_INF };
            if iis_lp.row_upper_[iis_r] != bound {
                return false;
            }
        }

        // Work through the LP columns checking the zero costs and bounds
        for iis_c in 0..iis_num_col {
            let i_col = u(self.col_index_[iis_c]);
            iis_col[i_col] = iis_c as HighsInt;
            if iis_lp.col_cost_[iis_c] != 0.0 {
                return false;
            }
            let col_bound = self.col_bound_[iis_c];
            let bound = if col_bound == K_IIS_BOUND_STATUS_LOWER || col_bound == K_IIS_BOUND_STATUS_BOXED { lp.col_lower_[i_col] } else { -K_HIGHS_INF };
            if iis_lp.col_lower_[iis_c] != bound {
                return false;
            }
            let bound = if col_bound == K_IIS_BOUND_STATUS_UPPER || col_bound == K_IIS_BOUND_STATUS_BOXED { lp.col_upper_[i_col] } else { K_HIGHS_INF };
            if iis_lp.col_upper_[iis_c] != bound {
                return false;
            }
        }
        let m = &lp.a_matrix_;
        let im = &iis_lp.a_matrix_;
        let mut index: Vec<HighsInt>;
        let mut value: Vec<f64>;
        // Work through the LP matrix, checking the matrix index/value
        if colwise {
            for iis_c in 0..iis_num_col {
                let i_col = u(self.col_index_[iis_c]);
                // Use index/value to scatter the IIS matrix column
                index = vec![illegal_index; iis_num_row];
                value = vec![illegal_value; iis_num_row];
                for i_el in im.start_[iis_c]..im.start_[iis_c + 1] {
                    let iis_r = u(im.index_[u(i_el)]);
                    let i_row = self.row_index_[iis_r];
                    index[iis_r] = i_row;
                    value[iis_r] = im.value_[u(i_el)];
                }
                for i_el in m.start_[i_col]..m.start_[i_col + 1] {
                    let i_row = m.index_[u(i_el)];
                    let iis_r = iis_row[u(i_row)];
                    if iis_r >= 0 {
                        if index[u(iis_r)] != i_row {
                            return false;
                        }
                        if value[u(iis_r)] != m.value_[u(i_el)] {
                            return false;
                        }
                        index[u(iis_r)] = illegal_index;
                        value[u(iis_r)] = illegal_value;
                    }
                }
            }
        } else {
            for iis_r in 0..iis_num_row {
                let i_row = u(self.row_index_[iis_r]);
                // Use index/value to scatter the IIS matrix row
                index = vec![illegal_index; iis_num_col];
                value = vec![illegal_value; iis_num_col];
                // (setLp pushes the starts of a row-wise IIS matrix once per
                // column, not per row: past them, or at an index the
                // starts misplace, the original reads outside its arrays)
                if iis_r + 1 >= im.start_.len() {
                    ub::note("lpDataOk reads past the starts of the row-wise IIS matrix that setLp forms per column");
                    return false;
                }
                for i_el in im.start_[iis_r]..im.start_[iis_r + 1] {
                    let iis_c = u(im.index_[u(i_el)]);
                    if iis_c >= self.col_index_.len() {
                        ub::note("lpDataOk reads past col_index_ for the row-wise IIS matrix that setLp forms per column");
                        return false;
                    }
                    let i_col = self.col_index_[iis_c];
                    index[iis_c] = i_col;
                    value[iis_c] = im.value_[u(i_el)];
                }
                for i_el in m.start_[i_row]..m.start_[i_row + 1] {
                    let i_col = m.index_[u(i_el)];
                    let iis_c = iis_col[u(i_col)];
                    if iis_c >= 0 {
                        if index[u(iis_c)] != i_col {
                            return false;
                        }
                        if value[u(iis_c)] != m.value_[u(i_el)] {
                            return false;
                        }
                        index[u(iis_c)] = illegal_index;
                        value[u(iis_c)] = illegal_value;
                    }
                }
            }
        }
        // Work through the IIS LP matrix, making sure that the index/value
        // are correct
        if colwise {
            for iis_c in 0..iis_num_col {
                let i_col = u(self.col_index_[iis_c]);
                // Use index/value to scatter the LP matrix column
                index = vec![illegal_index; u(lp.num_row_)];
                value = vec![illegal_value; u(lp.num_row_)];
                for i_el in m.start_[i_col]..m.start_[i_col + 1] {
                    let i_row = u(m.index_[u(i_el)]);
                    let iis_r = iis_row[i_row];
                    index[i_row] = iis_r;
                    value[i_row] = m.value_[u(i_el)];
                }
                for i_el in im.start_[iis_c]..im.start_[iis_c + 1] {
                    let iis_r = im.index_[u(i_el)];
                    let i_row = u(self.row_index_[u(iis_r)]);
                    if index[i_row] != iis_r {
                        return false;
                    }
                    if value[i_row] != im.value_[u(i_el)] {
                        return false;
                    }
                }
            }
        } else {
            for iis_r in 0..iis_num_row {
                let i_row = u(self.row_index_[iis_r]);
                // Use index/value to scatter the LP matrix row
                index = vec![illegal_index; u(lp.num_col_)];
                value = vec![illegal_value; u(lp.num_col_)];
                for i_el in m.start_[i_row]..m.start_[i_row + 1] {
                    let i_col = u(m.index_[u(i_el)]);
                    let iis_c = iis_col[i_col];
                    index[i_col] = iis_c;
                    value[i_col] = m.value_[u(i_el)];
                }
                for i_el in im.start_[iis_r]..im.start_[iis_r + 1] {
                    let iis_c = im.index_[u(i_el)];
                    let i_col = u(self.col_index_[u(iis_c)]);
                    if index[i_col] != iis_c {
                        return false;
                    }
                    if value[i_col] != im.value_[u(i_el)] {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// `lpOk(options)`: the IIS LP is infeasible and, for a claimed IIS,
    /// becomes optimal when any one of its bounds is relaxed. Solved with a
    /// `Highs` object of its own (the caller's options, output off).
    pub fn lp_ok(&self, options: &HighsOptions) -> bool {
        // Check that the IIS LP is OK (infeasible and optimal if any bound
        // is relaxed)
        if !self.valid_ {
            return true;
        }
        let num_iis_col = self.col_index_.len();
        let num_iis_row = self.row_index_.len();
        // If an LP has a row with inconsistent bounds, or an empty row with
        // a positive lower bound or negative upper bound, then it is
        // infeasible, but the IIS contains no columns
        if num_iis_col == 0 {
            return true;
        }
        let log_options = &options.log_options;
        let iis_lp = &self.model_.lp_;
        // (Dimensions: asserted.)
        let mut h = Highs::new();
        h.pass_options(options);
        h.set_option_value_bool("output_flag", false);
        h.pass_model_lp(iis_lp.clone());
        h.write_model("");
        let status = h.optimize_model();
        if status != HighsStatus::Ok || *h.get_model_status() != HighsModelStatus::Infeasible {
            highs_log_user(log_options, HighsLogType::Warning, "HighsIis: Failed to prove infeasibility for IIS LP\n", &[]);
            return false;
        }
        if self.status_ != K_IIS_MODEL_STATUS_IRREDUCIBLE {
            return true;
        }
        let optimal = |h: &mut Highs| -> bool {
            if options.log_dev_level.get() > 0 {
                h.write_model("");
            }
            h.optimize_model();
            *h.get_model_status() == HighsModelStatus::Optimal
        };
        for iis_c in 0..num_iis_col {
            let i_col = self.col_index_[iis_c];
            let c = iis_c as HighsInt;
            if self.col_bound_[iis_c] == K_IIS_BOUND_STATUS_LOWER {
                h.change_col_bounds(c, -K_HIGHS_INF, iis_lp.col_upper_[iis_c]);
                if !optimal(&mut h) {
                    let status_string = h.model_status_to_string(*h.get_model_status());
                    highs_log_user(
                        log_options,
                        HighsLogType::Warning,
                        "HighsIis: IIS column %d (LP column %d): relaxing lower bound of %g yield IIS LP with status %s\n",
                        &[int(c), int(i_col), Arg::F(iis_lp.col_lower_[iis_c]), Arg::S(status_string.as_bytes())],
                    );
                    return false;
                }
                h.change_col_bounds(c, iis_lp.col_lower_[iis_c], iis_lp.col_upper_[iis_c]);
            }
            if self.col_bound_[iis_c] == K_IIS_BOUND_STATUS_UPPER {
                h.change_col_bounds(c, iis_lp.col_lower_[iis_c], K_HIGHS_INF);
                if !optimal(&mut h) {
                    let status_string = h.model_status_to_string(*h.get_model_status());
                    highs_log_user(
                        log_options,
                        HighsLogType::Warning,
                        "HighsIis: IIS column %d (LP column %d): relaxing upper bound of %g yield IIS LP with status %s\n",
                        &[int(c), int(i_col), Arg::F(iis_lp.col_upper_[iis_c]), Arg::S(status_string.as_bytes())],
                    );
                    return false;
                }
                h.change_col_bounds(c, iis_lp.col_lower_[iis_c], iis_lp.col_upper_[iis_c]);
            }
        }
        for iis_r in 0..num_iis_row {
            let i_row = self.row_index_[iis_r];
            let r = iis_r as HighsInt;
            if self.row_bound_[iis_r] == K_IIS_BOUND_STATUS_LOWER {
                h.change_row_bounds(r, -K_HIGHS_INF, iis_lp.row_upper_[iis_r]);
                if !optimal(&mut h) {
                    let status_string = h.model_status_to_string(*h.get_model_status());
                    highs_log_user(
                        log_options,
                        HighsLogType::Error,
                        "HighsIis: IIS row %d (LP row %d): relaxing lower bound of %g yield IIS LP with status %s\n",
                        &[int(r), int(i_row), Arg::F(iis_lp.row_lower_[iis_r]), Arg::S(status_string.as_bytes())],
                    );
                    return false;
                }
                h.change_row_bounds(r, iis_lp.row_lower_[iis_r], iis_lp.row_upper_[iis_r]);
            }
            if self.row_bound_[iis_r] == K_IIS_BOUND_STATUS_UPPER {
                h.change_row_bounds(r, iis_lp.row_lower_[iis_r], K_HIGHS_INF);
                if !optimal(&mut h) {
                    let status_string = h.model_status_to_string(*h.get_model_status());
                    highs_log_user(
                        log_options,
                        HighsLogType::Error,
                        "HighsIis: IIS row %d (LP row %d): relaxing upper bound of %g yield IIS LP with status %s\n",
                        &[int(r), int(i_row), Arg::F(iis_lp.row_upper_[iis_r]), Arg::S(status_string.as_bytes())],
                    );
                    return false;
                }
                h.change_row_bounds(r, iis_lp.row_lower_[iis_r], iis_lp.row_upper_[iis_r]);
            }
        }
        true
    }
}
