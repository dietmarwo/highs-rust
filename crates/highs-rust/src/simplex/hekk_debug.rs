//! Port of `simplex/HEkkDebug.cpp`: the debug checks and reports of `HEkk`.
//!
//! Function-local `static`s of the original (the running maxima of
//! `debugSimplex`, the saved settings of `debugReporting` and
//! `timeReporting`, the previous duals of `debugComputeDual`) are
//! thread-local here. The original's are process-wide; they differ only when
//! several threads run these checks at once, where the original races (H45).

use crate::cxx::cast::f64_to_highs_int;
use crate::cxx::printf::{printf, Arg};
use crate::io::highs_io::{highs_log_dev, HighsLogOptions, LogStream, K_HIGHS_LOG_DEV_LEVEL_DETAILED, K_HIGHS_LOG_DEV_LEVEL_VERBOSE};
use crate::lp_data::hconst::*;
use crate::lp_data::highs_debug::{debug_debug_to_highs_status, debug_worse_status};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::hekk::{u, HEkk};
use crate::simplex::hsimplex_report::report_simplex_phase_iterations;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::SimplexTimer;
use crate::util::hset::HSet;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::highs_utils::{analyse_vector_values, highs_is_infinity};
use crate::util::hvector::HVector;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

const OK_FEASIBILITY_DIFFERENCE: f64 = 1e-3;
const LARGE_BASIC_DUAL: f64 = 1e-12;
const LARGE_RESIDUAL_ERROR: f64 = 1e-12;
const UPDATED_DUAL_SMALL_RELATIVE_ERROR: f64 = 1e-12;
const UPDATED_DUAL_SMALL_ABSOLUTE_ERROR: f64 = 1e-6;

fn excessive_basic_dual() -> f64 {
    LARGE_BASIC_DUAL.sqrt()
}
fn excessive_residual_error() -> f64 {
    LARGE_RESIDUAL_ERROR.sqrt()
}
fn updated_dual_large_relative_error() -> f64 {
    UPDATED_DUAL_SMALL_RELATIVE_ERROR.sqrt()
}
fn updated_dual_large_absolute_error() -> f64 {
    UPDATED_DUAL_SMALL_ABSOLUTE_ERROR.sqrt()
}

/// An `int` (a promoted `int8_t` or `bool`) passed where the format has
/// `HIGHSINT_FORMAT`. In 64-bit builds `%ld` reads the whole register (or
/// the pushed register). Where GCC loads the byte with `movsbl`, the upper
/// half is zero and a negative value prints as its 32-bit two's complement;
/// where it loads with `movsbq`, it prints as itself. Which one is a
/// property of each call site of the reference build (H45): the sites that
/// use this helper were read off its disassembly
/// (`tools/argext.py`); the others pass the value sign-extended.
pub(crate) fn int_for_highsint_format(v: i32) -> Arg<'static> {
    if std::mem::size_of::<HighsInt>() == 8 {
        Arg::I(v as u32 as i64)
    } else {
        Arg::I(v as i64)
    }
}

thread_local! {
    /// `debugSimplex`'s statics: max_max_basic_dual, max_max_primal_residual,
    /// max_max_dual_residual.
    static DEBUG_SIMPLEX_MAX: Cell<(f64, f64, f64)> = const { Cell::new((0.0, 0.0, 0.0)) };
    /// `timeReporting`'s static highs_analysis_level.
    static TIME_REPORTING_LEVEL: Cell<HighsInt> = const { Cell::new(0) };
    /// `debugReporting`'s statics: output_flag, log_dev_level,
    /// highs_analysis_level, highs_debug_level, analyse_simplex_runtime_data.
    static DEBUG_REPORTING_SAVED: Cell<(bool, HighsInt, HighsInt, HighsInt, bool)> = const { Cell::new((false, 0, 0, 0, false)) };
    /// `debugComputeDual`'s static previous_dual.
    static DEBUG_COMPUTE_DUAL_PREVIOUS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

impl HEkk {
    fn debug_level(&self) -> HighsInt {
        self.opt().highs_debug_level
    }

    /// `debugInitialise()`.
    pub fn debug_initialise(&mut self) {
        self.debug_solve_call_num_ += 1;
        self.debug_initial_build_synthetic_tick_ = f64_to_highs_int(self.build_synthetic_tick_);
        let debug_from_solve_call_num: HighsInt = -12;
        let debug_num_solve: HighsInt = 3;
        let debug_to_solve_call_num = debug_from_solve_call_num + debug_num_solve - 1;
        let debug_build_synthetic_tick: HighsInt = 445560;
        if self.debug_solve_call_num_ < debug_from_solve_call_num {
            self.debug_solve_report_ = false;
        } else if self.debug_solve_call_num_ == debug_from_solve_call_num {
            self.debug_solve_report_ = self.build_synthetic_tick_ == debug_build_synthetic_tick as f64;
        } else if self.debug_solve_call_num_ > debug_to_solve_call_num {
            self.debug_solve_report_ = false;
        }
        let time_from_solve_call_num: HighsInt = -1;
        let time_to_solve_call_num = time_from_solve_call_num;
        self.time_report_ = self.debug_solve_call_num_ >= time_from_solve_call_num && self.debug_solve_call_num_ <= time_to_solve_call_num;
        let debug_basis_id: HighsInt = -999;
        self.debug_basis_report_ = self.basis_.debug_id == debug_basis_id;
        if self.debug_solve_report_ {
            printf("HEkk::solve call %d\n", &[Arg::I(self.debug_solve_call_num_ as i32 as i64)]);
            self.debug_reporting(-1, K_HIGHS_LOG_DEV_LEVEL_DETAILED);
            self.debug_reporting(0, K_HIGHS_LOG_DEV_LEVEL_VERBOSE);
        }
        if self.time_report_ {
            self.time_reporting(-1);
            self.time_reporting(0);
        }
        if self.debug_basis_report_ {
            printf("HEkk::solve basis %d\n", &[Arg::I(debug_basis_id as i32 as i64)]);
        }
    }

    /// `debugReportInitialBasis()`.
    pub fn debug_report_initial_basis(&self) {
        let (mut num_col_basic, mut num_col_lower, mut num_col_upper, mut num_col_fixed, mut num_col_free) = (0i32, 0i32, 0i32, 0i32, 0i32);
        let (mut num_row_basic, mut num_row_lower, mut num_row_upper, mut num_row_fixed, mut num_row_free) = (0i32, 0i32, 0i32, 0i32, 0i32);
        let lower = &self.info_.work_lower_;
        let upper = &self.info_.work_upper_;
        let value = &self.info_.work_value_;
        let detail = self.lp_.num_col_ + self.lp_.num_row_ < 25;
        let opt = self.opt();
        let lo = &opt.log_options;
        for i_col in 0..u(self.lp_.num_col_) {
            let i_var = i_col;
            if self.basis_.nonbasic_flag_[i_var] == 0 {
                num_col_basic += 1;
                continue;
            }
            if self.basis_.nonbasic_move_[i_var] > 0 {
                num_col_lower += 1;
            } else if self.basis_.nonbasic_move_[i_var] < 0 {
                num_col_upper += 1;
            } else if lower[i_col] == upper[i_col] {
                num_col_fixed += 1;
            } else {
                num_col_free += 1;
            }
            if detail {
                highs_log_dev(
                    lo,
                    HighsLogType::Info,
                    "Col %3d [%11.4g, %11.4g, %11.4g] %3d %3d %3d %3d\n",
                    &[
                        Arg::I(i_col as i64),
                        Arg::F(lower[i_col]),
                        Arg::F(value[i_var]),
                        Arg::F(upper[i_col]),
                        Arg::I(num_col_lower as i64),
                        Arg::I(num_col_upper as i64),
                        Arg::I(num_col_fixed as i64),
                        Arg::I(num_col_free as i64),
                    ],
                );
            }
        }
        for i_row in 0..u(self.lp_.num_row_) {
            let i_var = u(self.lp_.num_col_) + i_row;
            if self.basis_.nonbasic_flag_[i_var] == 0 {
                num_row_basic += 1;
                continue;
            }
            if self.basis_.nonbasic_move_[i_var] > 0 {
                num_row_lower += 1;
            } else if self.basis_.nonbasic_move_[i_var] < 0 {
                num_row_upper += 1;
            } else if lower[i_var] == upper[i_var] {
                num_row_fixed += 1;
            } else {
                num_row_free += 1;
            }
            if detail {
                highs_log_dev(
                    lo,
                    HighsLogType::Info,
                    "Row %3d [%11.4g, %11.4g, %11.4g] %3d %3d %3d %3d\n",
                    &[
                        Arg::I(i_row as i64),
                        Arg::F(lower[i_var]),
                        Arg::F(value[i_var]),
                        Arg::F(upper[i_var]),
                        Arg::I(num_row_lower as i64),
                        Arg::I(num_row_upper as i64),
                        Arg::I(num_row_fixed as i64),
                        Arg::I(num_row_free as i64),
                    ],
                );
            }
        }
        let num_col_nonbasic = num_col_lower + num_col_upper + num_col_fixed + num_col_free;
        let num_row_nonbasic = num_row_lower + num_row_upper + num_row_fixed + num_row_free;
        let i = |v: i32| Arg::I(v as i64);
        highs_log_dev(
            lo,
            HighsLogType::Info,
            "For %d columns and %d rows\n   NonBasic |  Lower  Upper  Fixed   Free |    Basic\nCol %7d |%7d%7d%7d%7d |  %7d\nRow %7d |%7d%7d%7d%7d |  %7d\n----------------------------------------------------\n    %7d |%7d%7d%7d%7d |  %7d\n",
            &[
                i(self.lp_.num_col_ as i32),
                i(self.lp_.num_row_ as i32),
                i(num_col_nonbasic),
                i(num_col_lower),
                i(num_col_upper),
                i(num_col_fixed),
                i(num_col_free),
                i(num_col_basic),
                i(num_row_nonbasic),
                i(num_row_lower),
                i(num_row_upper),
                i(num_row_fixed),
                i(num_row_free),
                i(num_row_basic),
                i(num_col_nonbasic.wrapping_add(num_row_nonbasic)),
                i(num_col_lower.wrapping_add(num_row_lower)),
                i(num_col_upper.wrapping_add(num_row_upper)),
                i(num_col_fixed.wrapping_add(num_row_fixed)),
                i(num_col_free.wrapping_add(num_row_free)),
                i(num_col_basic.wrapping_add(num_row_basic)),
            ],
        );
    }

    /// `timeReporting(save_mod_recover)`. Domain for 1 (recover): the
    /// analysis has its simplex clocks (`thread_simplex_clocks[0]`).
    pub fn time_reporting(&mut self, save_mod_recover: HighsInt) {
        let options = self.options_.clone().expect("options_");
        if save_mod_recover == -1 {
            TIME_REPORTING_LEVEL.with(|c| c.set(options.borrow().highs_analysis_level));
        } else if save_mod_recover == 0 {
            let highs_analysis_level = TIME_REPORTING_LEVEL.with(|c| c.get());
            if K_HIGHS_ANALYSIS_LEVEL_SOLVER_TIME as HighsInt & highs_analysis_level == 0 {
                options.borrow_mut().highs_analysis_level += K_HIGHS_ANALYSIS_LEVEL_SOLVER_TIME as HighsInt;
            }
        } else {
            let highs_analysis_level = TIME_REPORTING_LEVEL.with(|c| c.get());
            options.borrow_mut().highs_analysis_level = highs_analysis_level;
            let simplex_timer = SimplexTimer;
            let non_null_report = simplex_timer.report_simplex_inner_clock(&self.analysis_.thread_simplex_clocks[0], 20.0);
            self.analysis_.analyse_simplex_time = K_HIGHS_ANALYSIS_LEVEL_SOLVER_TIME as HighsInt & options.borrow().highs_analysis_level != 0;
            if non_null_report {
                let log_options = HighsLogOptions {
                    log_stream: Some(LogStream::Stdout),
                    output_flag: Some(Rc::new(Cell::new(true))),
                    log_to_console: Some(Rc::new(Cell::new(false))),
                    log_dev_level: Some(Rc::new(Cell::new(K_HIGHS_LOG_DEV_LEVEL_VERBOSE))),
                    ..Default::default()
                };
                let iteration_count = self.iteration_count_;
                report_simplex_phase_iterations(&log_options, iteration_count, &mut self.info_, false);
            }
        }
    }

    /// `debugReporting(save_mod_recover, log_dev_level_)` (the default
    /// level is `kHighsLogDevLevelDetailed`).
    pub fn debug_reporting(&mut self, save_mod_recover: HighsInt, log_dev_level_: HighsInt) {
        let options = self.options_.clone().expect("options_");
        if save_mod_recover == -1 {
            let o = options.borrow();
            DEBUG_REPORTING_SAVED.with(|c| {
                c.set((o.output_flag.get(), o.log_dev_level.get(), o.highs_analysis_level, o.highs_debug_level, self.analysis_.analyse_simplex_runtime_data))
            });
        } else if save_mod_recover == 0 {
            let mut o = options.borrow_mut();
            o.output_flag.set(true);
            o.log_dev_level.set(log_dev_level_);
            o.highs_analysis_level = K_HIGHS_ANALYSIS_LEVEL_SOLVER_RUNTIME_DATA as HighsInt;
            o.highs_debug_level = K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt;
            if log_dev_level_ == K_HIGHS_LOG_DEV_LEVEL_VERBOSE {
                self.analysis_.analyse_simplex_runtime_data = true;
            }
        } else {
            let (output_flag, log_dev_level, highs_analysis_level, highs_debug_level, analyse_simplex_runtime_data) =
                DEBUG_REPORTING_SAVED.with(|c| c.get());
            let mut o = options.borrow_mut();
            o.output_flag.set(output_flag);
            o.log_dev_level.set(log_dev_level);
            o.highs_analysis_level = highs_analysis_level;
            o.highs_debug_level = highs_debug_level;
            self.analysis_.analyse_simplex_runtime_data = analyse_simplex_runtime_data;
        }
    }

    /// `debugSimplex(message, algorithm, phase, initialise)`.
    pub fn debug_simplex(&self, message: &str, algorithm: SimplexAlgorithm, phase: HighsInt, initialise: bool) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        if initialise {
            DEBUG_SIMPLEX_MAX.with(|c| c.set((0.0, 0.0, 0.0)));
            return HighsDebugStatus::Ok;
        }
        let (mut max_max_basic_dual, mut max_max_primal_residual, mut max_max_dual_residual) = DEBUG_SIMPLEX_MAX.with(|c| c.get());
        let result = self.debug_simplex_checks(
            message,
            algorithm,
            phase,
            &mut max_max_basic_dual,
            &mut max_max_primal_residual,
            &mut max_max_dual_residual,
        );
        DEBUG_SIMPLEX_MAX.with(|c| c.set((max_max_basic_dual, max_max_primal_residual, max_max_dual_residual)));
        result
    }

    fn debug_simplex_checks(
        &self,
        message: &str,
        algorithm: SimplexAlgorithm,
        phase: HighsInt,
        max_max_basic_dual: &mut f64,
        max_max_primal_residual: &mut f64,
        max_max_dual_residual: &mut f64,
    ) -> HighsDebugStatus {
        use crate::cxx::max;
        let hf = HIGHSINT_FORMAT;
        let mut return_status = HighsDebugStatus::Ok;
        let lp = &self.lp_;
        let info = &self.info_;
        let basis = &self.basis_;
        let options = self.opt();
        let lo = &options.log_options;
        let num_col = lp.num_col_;
        let num_row = lp.num_row_;
        let num_tot = num_col + num_row;
        let iteration_count = self.iteration_count_;
        let msg = message.as_bytes();
        let mut value_adjective;
        let mut report_level;
        for i_var in 0..num_tot {
            let flag = basis.nonbasic_flag_[u(i_var)] as HighsInt;
            let flag_error = flag != K_NONBASIC_FLAG_TRUE as HighsInt && flag != K_NONBASIC_FLAG_FALSE as HighsInt;
            if flag_error {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Variable %{hf} has nonbasic flag = %{hf}\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::I(i_var as i64), Arg::I(flag as i64)],
                );
                return HighsDebugStatus::LogicalError;
            }
        }
        let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
        let dual_feasibility_tolerance = options.dual_feasibility_tolerance;
        let mut num_dual_infeasibility: HighsInt = 0;
        let mut max_dual_infeasibility = 0.0;
        let mut sum_dual_infeasibility = 0.0;
        let mut num_primal_infeasibility: HighsInt = 0;
        let mut max_primal_infeasibility = 0.0;
        let mut sum_primal_infeasibility = 0.0;
        for i_var in 0..num_tot {
            let v = u(i_var);
            if basis.nonbasic_flag_[v] == K_NONBASIC_FLAG_FALSE {
                continue;
            }
            let dual = info.work_dual_[v];
            let lower = info.work_lower_[v];
            let upper = info.work_upper_[v];
            let value = info.work_value_[v];
            let mut primal_error = 0.0;
            let mut dual_infeasibility = 0.0;
            let mv;
            if lower == upper {
                primal_error = (lower - value).abs();
                mv = K_NONBASIC_MOVE_ZE as HighsInt;
            } else if value == lower {
                mv = K_NONBASIC_MOVE_UP as HighsInt;
                dual_infeasibility = max(-dual, 0.0);
            } else if value == upper {
                mv = K_NONBASIC_MOVE_DN as HighsInt;
                dual_infeasibility = max(dual, 0.0);
            } else {
                primal_error = value.abs();
                mv = K_NONBASIC_MOVE_ZE as HighsInt;
                dual_infeasibility = dual.abs();
            }
            if dual_infeasibility > 0.0 {
                if dual_infeasibility > dual_feasibility_tolerance {
                    num_dual_infeasibility += 1;
                }
                max_dual_infeasibility = max(dual_infeasibility, max_dual_infeasibility);
                sum_dual_infeasibility += dual_infeasibility;
            }
            if primal_error != 0.0 {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Nonbasic variable %{hf} has primal error = %g for [%g, %g, %g]\n"),
                    &[
                        Arg::S(msg),
                        Arg::I(iteration_count as i64),
                        Arg::I(i_var as i64),
                        Arg::F(primal_error),
                        Arg::F(lower),
                        Arg::F(value),
                        Arg::F(upper),
                    ],
                );
                return HighsDebugStatus::LogicalError;
            }
            let move_error = mv != basis.nonbasic_move_[v] as HighsInt;
            if move_error {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Nonbasic variable %{hf} has move error [%{hf} <> %{hf}] for [%g, %g, %g]\n"),
                    &[
                        Arg::S(msg),
                        Arg::I(iteration_count as i64),
                        Arg::I(i_var as i64),
                        Arg::I(mv as i64),
                        // Sign-extended at this call site (movsbq).
                        Arg::I(basis.nonbasic_move_[v] as i64),
                        Arg::F(lower),
                        Arg::F(value),
                        Arg::F(upper),
                    ],
                );
                return HighsDebugStatus::LogicalError;
            }
        }
        let mut max_basic_dual = 0.0;
        let base = info.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        for i_row in 0..num_row {
            let r = u(i_row);
            let i_var = basis.basic_index_[r];
            let v = u(i_var);
            if basis.nonbasic_flag_[v] == K_NONBASIC_FLAG_TRUE {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Basic variable %{hf} has nonbasicFlag = %{hf}\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::I(i_var as i64), int_for_highsint_format(basis.nonbasic_flag_[v] as i32)],
                );
                return HighsDebugStatus::LogicalError;
            }
            if basis.nonbasic_move_[v] != 0 {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Basic variable %{hf} has nonbasicMove = %{hf}\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::I(i_var as i64), int_for_highsint_format(basis.nonbasic_move_[v] as i32)],
                );
                return HighsDebugStatus::LogicalError;
            }
            let work_lower = info.work_lower_[v];
            let work_upper = info.work_upper_[v];
            let cost = info.work_cost_[v];
            let dual = info.work_dual_[v];
            let lower = info.base_lower_[r];
            let upper = info.base_upper_[r];
            let value = info.base_value_[r];
            if work_lower != lower || work_upper != upper {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Basic variable %{hf} (in row %{hf}) has baseBound [%g, %g] and workBound [%g, %g]\n"),
                    &[
                        Arg::S(msg),
                        Arg::I(iteration_count as i64),
                        Arg::I(i_var as i64),
                        Arg::I(i_row as i64),
                        Arg::F(lower),
                        Arg::F(upper),
                        Arg::F(work_lower),
                        Arg::F(work_upper),
                    ],
                );
                return HighsDebugStatus::LogicalError;
            }
            max_basic_dual = max(dual.abs(), max_basic_dual);
            let mut bound_violated: HighsInt = 0;
            if value < lower - primal_feasibility_tolerance {
                bound_violated = -1;
            } else if value > upper + primal_feasibility_tolerance {
                bound_violated = 1;
            }
            if algorithm == SimplexAlgorithm::Primal && phase == 1 {
                let mut primal_phase1_cost = bound_violated as f64;
                if base != 0.0 {
                    primal_phase1_cost *= 1.0 + base * info.num_tot_random_value_[r];
                }
                if (cost - primal_phase1_cost).abs() != 0.0 {
                    highs_log_dev(
                        lo,
                        HighsLogType::Error,
                        &format!("HEkk::debugSimplex - %s: Iteration %{hf} Basic variable %{hf} (in row %{hf}) has primal phase 1 cost %g for [%g, %g, %g]\n"),
                        &[
                            Arg::S(msg),
                            Arg::I(iteration_count as i64),
                            Arg::I(i_var as i64),
                            Arg::I(i_row as i64),
                            Arg::F(cost),
                            Arg::F(lower),
                            Arg::F(value),
                            Arg::F(upper),
                        ],
                    );
                    return HighsDebugStatus::LogicalError;
                }
            }
            if bound_violated == 0 {
                continue;
            }
            let primal_infeasibility = if bound_violated < 0 { lower - value } else { value - upper };
            if primal_infeasibility > primal_feasibility_tolerance {
                num_primal_infeasibility += 1;
            }
            max_primal_infeasibility = max(primal_infeasibility, max_primal_infeasibility);
            sum_primal_infeasibility += primal_infeasibility;
        }
        if max_basic_dual > excessive_basic_dual() {
            value_adjective = "Excessive";
            report_level = HighsLogType::Info;
            return_status = debug_worse_status(HighsDebugStatus::Error, return_status);
        } else if max_basic_dual > LARGE_BASIC_DUAL {
            value_adjective = "Large";
            report_level = HighsLogType::Detailed;
            return_status = debug_worse_status(HighsDebugStatus::Warning, return_status);
        } else {
            value_adjective = "OK";
            report_level = HighsLogType::Verbose;
            return_status = debug_worse_status(HighsDebugStatus::Ok, return_status);
        }
        if max_basic_dual > 2.0 * *max_max_basic_dual {
            highs_log_dev(
                lo,
                report_level,
                &format!("HEkk::debugSimplex - %s: Iteration %{hf} %-9s max   basic dual = %9.4g\n"),
                &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::S(value_adjective.as_bytes()), Arg::F(max_basic_dual)],
            );
            *max_max_basic_dual = max_basic_dual;
        }
        let info_num_primal_infeasibility = info.num_primal_infeasibilities;
        if info_num_primal_infeasibility >= 0 && num_primal_infeasibility != info_num_primal_infeasibility {
            highs_log_dev(
                lo,
                HighsLogType::Error,
                &format!("HEkk::debugSimplex - %s: Iteration %{hf} Should have %{hf} not %{hf} primal infeasibilities\n"),
                &[
                    Arg::S(msg),
                    Arg::I(iteration_count as i64),
                    Arg::I(num_primal_infeasibility as i64),
                    Arg::I(info_num_primal_infeasibility as i64),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        let measures = [
            (info.max_primal_infeasibility, max_primal_infeasibility, "max primal infeasibility"),
            (info.sum_primal_infeasibilities, sum_primal_infeasibility, "sum primal infeasibilities"),
        ];
        for (info_value, value, what) in measures {
            if info_value != K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE && (value - info_value).abs() > OK_FEASIBILITY_DIFFERENCE {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Should have %g not %g {what}\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::F(value), Arg::F(info_value)],
                );
                return HighsDebugStatus::LogicalError;
            }
        }
        let info_num_dual_infeasibility = info.num_dual_infeasibilities;
        if info_num_dual_infeasibility >= 0 && num_dual_infeasibility != info_num_dual_infeasibility {
            highs_log_dev(
                lo,
                HighsLogType::Error,
                &format!("HEkk::debugSimplex - %s: Iteration %{hf} Should have %{hf} not %{hf} dual infeasibilities\n"),
                &[
                    Arg::S(msg),
                    Arg::I(iteration_count as i64),
                    Arg::I(num_dual_infeasibility as i64),
                    Arg::I(info_num_dual_infeasibility as i64),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        let measures = [
            (info.max_dual_infeasibility, max_dual_infeasibility, "max dual infeasibility"),
            (info.sum_dual_infeasibilities, sum_dual_infeasibility, "sum dual infeasibilities"),
        ];
        for (info_value, value, what) in measures {
            if info_value != K_HIGHS_ILLEGAL_INFEASIBILITY_MEASURE && (value - info_value).abs() > OK_FEASIBILITY_DIFFERENCE {
                highs_log_dev(
                    lo,
                    HighsLogType::Error,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} Should have %g not %g {what}\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::F(value), Arg::F(info_value)],
                );
                return HighsDebugStatus::LogicalError;
            }
        }
        let require_primal_feasible_in_primal_simplex = algorithm == SimplexAlgorithm::Primal && (phase == 0 || phase == 2);
        let require_primal_feasible_in_dual_simplex = algorithm == SimplexAlgorithm::Dual && phase == 0;
        let require_primal_feasible = require_primal_feasible_in_primal_simplex || require_primal_feasible_in_dual_simplex;
        if require_primal_feasible && num_primal_infeasibility > 0 {
            highs_log_dev(
                lo,
                HighsLogType::Error,
                &format!("HEkk::debugSimplex - %s: Iteration %{hf} Should be primal feasible, but num / max / sum primal infeasibility is %{hf} / %g / %g\n"),
                &[
                    Arg::S(msg),
                    Arg::I(iteration_count as i64),
                    Arg::I(num_primal_infeasibility as i64),
                    Arg::F(max_primal_infeasibility),
                    Arg::F(sum_primal_infeasibility),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        let require_dual_feasible_in_dual_simplex =
            algorithm == SimplexAlgorithm::Dual && self.status_.has_fresh_rebuild && self.info_.allow_cost_perturbation;
        if (require_dual_feasible_in_dual_simplex || phase == 0) && num_dual_infeasibility > 0 {
            highs_log_dev(
                lo,
                HighsLogType::Error,
                &format!(
                    "HEkk::debugSimplex - %s: Iteration %{hf} Should be dual feasible, but num / max / sum dual infeasibility is %{hf} / %g / %g; Phase = %{hf}; status = %s\n"
                ),
                &[
                    Arg::S(msg),
                    Arg::I(iteration_count as i64),
                    Arg::I(num_dual_infeasibility as i64),
                    Arg::F(max_dual_infeasibility),
                    Arg::F(sum_dual_infeasibility),
                    Arg::I(phase as i64),
                    Arg::S(util_model_status_to_string(self.model_status_).as_bytes()),
                ],
            );
            return HighsDebugStatus::LogicalError;
        }
        if options.highs_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return return_status;
        }
        let nt = u(num_tot);
        let mut primal_value = vec![0.0; nt];
        let mut dual_value = vec![0.0; nt];
        for v in 0..nt {
            primal_value[v] = info.work_value_[v];
            dual_value[v] = info.work_dual_[v];
        }
        for i_row in 0..u(num_row) {
            let v = u(basis.basic_index_[i_row]);
            primal_value[v] = info.base_value_[i_row];
            dual_value[v] = -info.work_cost_[v];
        }
        let mut max_dual_residual = 0.0;
        let mut primal_activity = vec![0.0; u(num_row)];
        for i_col in 0..u(num_col) {
            let mut dual = info.work_cost_[i_col];
            let value = primal_value[i_col];
            for i_el in lp.a_matrix_.start_[i_col]..lp.a_matrix_.start_[i_col + 1] {
                let i_row = u(lp.a_matrix_.index_[u(i_el)]);
                let i_var = u(num_col) + i_row;
                let a_value = lp.a_matrix_.value_[u(i_el)];
                primal_activity[i_row] += value * a_value;
                dual += dual_value[i_var] * a_value;
            }
            let dual_residual = (dual - info.work_dual_[i_col]).abs();
            max_dual_residual = max(dual_residual, max_dual_residual);
        }
        let mut max_primal_residual = 0.0;
        for i_row in 0..u(num_row) {
            let i_var = u(num_col) + i_row;
            let primal_residual = (primal_activity[i_row] + primal_value[i_var]).abs();
            max_primal_residual = max(primal_residual, max_primal_residual);
        }
        for (residual, max_max, label) in [
            (max_primal_residual, &mut *max_max_primal_residual, "max primal residual"),
            (max_dual_residual, &mut *max_max_dual_residual, "max   dual residual"),
        ] {
            if residual > excessive_residual_error() {
                value_adjective = "Excessive";
                report_level = HighsLogType::Info;
                return_status = debug_worse_status(HighsDebugStatus::Error, return_status);
            } else if residual > LARGE_RESIDUAL_ERROR {
                value_adjective = "Large";
                report_level = HighsLogType::Detailed;
                return_status = debug_worse_status(HighsDebugStatus::Warning, return_status);
            } else {
                value_adjective = "OK";
                report_level = HighsLogType::Verbose;
                return_status = debug_worse_status(HighsDebugStatus::Ok, return_status);
            }
            if residual > 2.0 * *max_max {
                highs_log_dev(
                    lo,
                    report_level,
                    &format!("HEkk::debugSimplex - %s: Iteration %{hf} %-9s {label} = %9.4g\n"),
                    &[Arg::S(msg), Arg::I(iteration_count as i64), Arg::S(value_adjective.as_bytes()), Arg::F(residual)],
                );
                *max_max = residual;
            }
        }
        return_status
    }

    /// `debugReportReinvertOnNumericalTrouble(method_name,
    /// numerical_trouble_measure, alpha_from_col, alpha_from_row,
    /// numerical_trouble_tolerance, reinvert)`.
    pub fn debug_report_reinvert_on_numerical_trouble(
        &self,
        method_name: &str,
        numerical_trouble_measure: f64,
        alpha_from_col: f64,
        alpha_from_row: f64,
        numerical_trouble_tolerance: f64,
        reinvert: bool,
    ) {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return;
        }
        let abs_alpha_from_col = alpha_from_col.abs();
        let abs_alpha_from_row = alpha_from_row.abs();
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        let iteration_count = self.iteration_count_;
        let update_count = self.info_.update_count;
        let numerical_trouble = numerical_trouble_measure > numerical_trouble_tolerance;
        let near_numerical_trouble = 10.0 * numerical_trouble_measure > numerical_trouble_tolerance;
        let wrong_sign = alpha_from_col * alpha_from_row <= 0.0;
        if !near_numerical_trouble && !wrong_sign {
            return;
        }
        let adjective = if numerical_trouble {
            "       exceeds"
        } else if near_numerical_trouble {
            "almost exceeds"
        } else {
            "clearly satisfies"
        };
        let hf = HIGHSINT_FORMAT;
        let opt = self.opt();
        let lo = &opt.log_options;
        highs_log_dev(
            lo,
            HighsLogType::Warning,
            &format!("%s (%s) [Iter %{hf}; Update %{hf}] Col: %11.4g; Row: %11.4g; Diff = %11.4g: Measure %11.4g %s %11.4g\n"),
            &[
                Arg::S(method_name.as_bytes()),
                Arg::S(&self.lp_.model_name_),
                Arg::I(iteration_count as i64),
                Arg::I(update_count as i64),
                Arg::F(abs_alpha_from_col),
                Arg::F(abs_alpha_from_row),
                Arg::F(abs_alpha_diff),
                Arg::F(numerical_trouble_measure),
                Arg::S(adjective.as_bytes()),
                Arg::F(numerical_trouble_tolerance),
            ],
        );
        if wrong_sign {
            highs_log_dev(
                lo,
                HighsLogType::Warning,
                "   Incompatible signs for Col: %11.4g and Row: %11.4g\n",
                &[Arg::F(alpha_from_col), Arg::F(alpha_from_row)],
            );
        }
        if (numerical_trouble || wrong_sign) && !reinvert {
            highs_log_dev(lo, HighsLogType::Warning, "   Numerical trouble or wrong sign and not reinverting\n", &[]);
        }
    }

    /// `debugUpdatedDual(updated_dual, computed_dual)`.
    pub fn debug_updated_dual(&self, updated_dual: f64, computed_dual: f64) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        let updated_dual_absolute_error = (updated_dual - computed_dual).abs();
        let updated_dual_relative_error = updated_dual_absolute_error / crate::cxx::max(computed_dual.abs(), 1.0);
        let sign_error = updated_dual * computed_dual <= 0.0;
        let at_least_small_error = sign_error
            || updated_dual_absolute_error > UPDATED_DUAL_SMALL_ABSOLUTE_ERROR
            || updated_dual_relative_error > UPDATED_DUAL_SMALL_RELATIVE_ERROR;
        if !at_least_small_error {
            return return_status;
        }
        let error_adjective;
        let mut report_level;
        if updated_dual_relative_error > updated_dual_large_relative_error()
            || updated_dual_absolute_error > updated_dual_large_absolute_error()
        {
            error_adjective = "Large";
            report_level = HighsLogType::Info;
            return_status = HighsDebugStatus::LargeError;
        } else if updated_dual_relative_error > UPDATED_DUAL_SMALL_RELATIVE_ERROR
            || updated_dual_absolute_error > UPDATED_DUAL_SMALL_ABSOLUTE_ERROR
        {
            error_adjective = "Small";
            report_level = HighsLogType::Detailed;
            return_status = HighsDebugStatus::SmallError;
        } else {
            error_adjective = "OK";
            report_level = HighsLogType::Verbose;
            return_status = HighsDebugStatus::Ok;
        }
        if sign_error {
            report_level = HighsLogType::Info;
            return_status = HighsDebugStatus::LargeError;
        }
        let opt = self.opt();
        let lo = &opt.log_options;
        highs_log_dev(
            lo,
            report_level,
            "UpdatedDual:  %-9s absolute (%9.4g) or relative (%9.4g) error in updated dual value",
            &[Arg::S(error_adjective.as_bytes()), Arg::F(updated_dual_absolute_error), Arg::F(updated_dual_relative_error)],
        );
        if sign_error {
            highs_log_dev(lo, report_level, ": Also sign error with (%9.4g, %9.4g)\n", &[Arg::F(updated_dual), Arg::F(computed_dual)]);
        } else {
            highs_log_dev(lo, report_level, "\n", &[]);
        }
        return_status
    }

    /// `debugRetainedDataOk(lp)`.
    pub fn debug_retained_data_ok(&self, lp: &HighsLp) -> HighsDebugStatus {
        if !self.status_.initialised_for_new_lp || self.debug_level() < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        if self.status_.has_basis {
            let call_status = self.debug_basis_correct(Some(lp));
            if debug_debug_to_highs_status(call_status) == HighsStatus::Error {
                self.log_dev(HighsLogType::Error, "Supposed to be a Simplex basis, but incorrect\n", &[]);
                return_status = HighsDebugStatus::LogicalError;
            }
        }
        if self.status_.has_invert {
            // The NLA's LP pointer: the incumbent after solveLpSimplex.
            let nla_lp = if self.nla_lp_incumbent_ { lp } else { &self.lp_ };
            // (Port only. After formSimplexLpBasisAndFactor the pointer is
            // the HEkk's own LP, which has been moved back: the check reads
            // the empty matrix of the moved-from LP for any basic column
            // (H53; the reference crashes).)
            if nla_lp.a_matrix_.start_.len() < nla_lp.num_col_ as usize + 1
                && self.basis_.basic_index_.iter().take(nla_lp.num_row_.max(0) as usize).any(|&v| v < nla_lp.num_col_)
            {
                crate::cxx::ub::note("H53: debugRetainedDataOk checks the invert with the moved-from LP of the HEkk instance");
            }
            let call_status = self.debug_nla_check_invert_on(nla_lp, "HEkk::debugRetainedDataOk", -1);
            if debug_debug_to_highs_status(call_status) == HighsStatus::Error {
                self.log_dev(HighsLogType::Error, "Supposed to be a simplex basis inverse, but too inaccurate\n", &[]);
                return_status = HighsDebugStatus::LogicalError;
            }
        }
        return_status
    }

    /// `debugBasisCorrect(lp)` (`lp` may be null).
    pub fn debug_basis_correct(&self, lp: Option<&HighsLp>) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        if self.debug_basis_consistent() == HighsDebugStatus::LogicalError {
            self.log_dev(HighsLogType::Error, "Supposed to be a Simplex basis, but not consistent\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return return_status;
        }
        if self.debug_nonbasic_move(lp) == HighsDebugStatus::LogicalError {
            self.log_dev(HighsLogType::Error, "Supposed to be a Simplex basis, but nonbasicMove is incorrect\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        return_status
    }

    /// `debugBasisConsistent()`. Domain: the basic variables index
    /// `nonbasicFlag_`.
    pub fn debug_basis_consistent(&self) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        let hf = HIGHSINT_FORMAT;
        if self.debug_nonbasic_flag_consistent() == HighsDebugStatus::LogicalError {
            self.log_dev(HighsLogType::Error, "nonbasicFlag inconsistent\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        let right_size = self.basis_.basic_index_.len() as HighsInt == self.lp_.num_row_;
        if !right_size {
            self.log_dev(HighsLogType::Error, "basicIndex size error\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        let mut local_nonbasic_flag = self.basis_.nonbasic_flag_.clone();
        for i_row in 0..self.lp_.num_row_ {
            let i_col = self.basis_.basic_index_[u(i_row)];
            let flag = local_nonbasic_flag[u(i_col)];
            local_nonbasic_flag[u(i_col)] = -1;
            if flag != 0 {
                if flag == K_NONBASIC_FLAG_TRUE {
                    self.log_dev(
                        HighsLogType::Error,
                        &format!("Entry basicIndex_[%{hf}] = %{hf} is not basic\n"),
                        &[Arg::I(i_row as i64), Arg::I(i_col as i64)],
                    );
                } else {
                    self.log_dev(
                        HighsLogType::Error,
                        &format!("Entry basicIndex_[%{hf}] = %{hf} is already basic\n"),
                        &[Arg::I(i_row as i64), Arg::I(i_col as i64)],
                    );
                }
                return_status = HighsDebugStatus::LogicalError;
            }
        }
        return_status
    }

    /// `debugNonbasicFlagConsistent()` (the member).
    pub fn debug_nonbasic_flag_consistent(&self) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        if self.basis_.nonbasic_flag_.len() as HighsInt != num_tot {
            self.log_dev(HighsLogType::Error, "nonbasicFlag size error\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        let mut num_basic_variables: HighsInt = 0;
        for var in 0..num_tot {
            if self.basis_.nonbasic_flag_[u(var)] == K_NONBASIC_FLAG_FALSE {
                num_basic_variables += 1;
            }
        }
        if num_basic_variables != self.lp_.num_row_ {
            let hf = HIGHSINT_FORMAT;
            self.log_dev(
                HighsLogType::Error,
                &format!("nonbasicFlag has %{hf}, not %{hf} basic variables\n"),
                &[Arg::I(num_basic_variables as i64), Arg::I(self.lp_.num_row_ as i64)],
            );
            return_status = HighsDebugStatus::LogicalError;
        }
        return_status
    }

    /// `debugNonbasicMove(pass_lp)` (`pass_lp` may be null: then the
    /// solver's LP, where the original asserts).
    pub fn debug_nonbasic_move(&self, pass_lp: Option<&HighsLp>) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let mut return_status = HighsDebugStatus::Ok;
        let basis = &self.basis_;
        let (mut num_free, mut num_lower, mut num_upper, mut num_boxed, mut num_fixed): (HighsInt, HighsInt, HighsInt, HighsInt, HighsInt) =
            (0, 0, 0, 0, 0);
        let lp = pass_lp.unwrap_or(&self.lp_);
        let num_col = lp.num_col_;
        let num_row = lp.num_row_;
        let num_tot = num_col + num_row;
        if basis.nonbasic_move_.len() as HighsInt != num_tot {
            self.log_dev(HighsLogType::Error, "nonbasicMove size error\n", &[]);
            return_status = HighsDebugStatus::LogicalError;
        }
        for i_var in 0..num_tot {
            let v = u(i_var);
            if basis.nonbasic_flag_[v] == 0 {
                continue;
            }
            let (lower, upper) = if i_var < num_col {
                (lp.col_lower_[v], lp.col_upper_[v])
            } else {
                let i_row = u(i_var - num_col);
                (-lp.row_upper_[i_row], -lp.row_lower_[i_row])
            };
            let mv = basis.nonbasic_move_[v];
            if highs_is_infinity(upper) {
                if highs_is_infinity(-lower) {
                    if mv != 0 {
                        num_free += 1;
                    }
                } else if mv != K_NONBASIC_MOVE_UP {
                    num_lower += 1;
                }
            } else if highs_is_infinity(-lower) {
                if mv != K_NONBASIC_MOVE_DN {
                    num_upper += 1;
                }
            } else if lower != upper {
                if mv == 0 {
                    num_boxed += 1;
                }
            } else if mv != 0 {
                num_fixed += 1;
            }
        }
        let num_errors = num_free + num_lower + num_upper + num_boxed + num_fixed;
        if num_errors != 0 {
            let hf = HIGHSINT_FORMAT;
            self.log_dev(
                HighsLogType::Error,
                &format!("There are %{hf} nonbasicMove errors: %{hf} free; %{hf} lower; %{hf} upper; %{hf} boxed; %{hf} fixed\n"),
                &[
                    Arg::I(num_errors as i64),
                    Arg::I(num_free as i64),
                    Arg::I(num_lower as i64),
                    Arg::I(num_upper as i64),
                    Arg::I(num_boxed as i64),
                    Arg::I(num_fixed as i64),
                ],
            );
            return_status = HighsDebugStatus::LogicalError;
        }
        return_status
    }

    /// `debugNlaScalingOk(lp)`. The original compares the NLA's scale
    /// pointer with `&lp.scale_`; the port's NLA always scales by the
    /// solver's own LP, so a different `lp` with scaling is not its scale.
    pub fn debug_nla_scaling_ok(&self, lp: &HighsLp) -> bool {
        if lp.scale_.has_scaling {
            self.simplex_nla_.scale_set && std::ptr::eq(lp, &self.lp_)
        } else {
            !self.simplex_nla_.scale_set
        }
    }

    /// `debugOkForSolve(algorithm, phase)`.
    pub fn debug_ok_for_solve(&self, algorithm: SimplexAlgorithm, phase: HighsInt) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let return_status = HighsDebugStatus::Ok;
        let status = &self.status_;
        let ok = status.has_basis && status.has_ar_matrix && status.has_nla && status.has_invert;
        if !ok {
            let hf = HIGHSINT_FORMAT;
            let report = |what: &str, flag: bool| {
                self.log_dev(
                    HighsLogType::Error,
                    &format!("Not OK to solve since {what} = %{hf}\n"),
                    &[int_for_highsint_format(flag as i32)],
                );
            };
            if !status.has_basis {
                report("status.has_basis", status.has_basis);
            }
            if !status.has_ar_matrix {
                report("status.has_ar_matrix", status.has_ar_matrix);
            }
            if !status.has_nla {
                report("status.has_nla", status.has_nla);
            }
            if !status.has_dual_steepest_edge_weights {
                report("status.has_dual_steepest_edge_weights", status.has_dual_steepest_edge_weights);
            }
            if !status.has_invert {
                report("status.has_invert", status.has_invert);
            }
        }
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return return_status;
        }
        if self.debug_basis_consistent() == HighsDebugStatus::LogicalError {
            return HighsDebugStatus::LogicalError;
        }
        if !self.debug_work_arrays_ok(algorithm, phase) {
            return HighsDebugStatus::LogicalError;
        }
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        for var in 0..num_tot {
            if self.basis_.nonbasic_flag_[u(var)] != 0 && !self.debug_one_nonbasic_move_vs_work_arrays_ok(var) {
                return HighsDebugStatus::LogicalError;
            }
        }
        return_status
    }

    /// `debugWorkArraysOk(algorithm, phase)`.
    pub fn debug_work_arrays_ok(&self, algorithm: SimplexAlgorithm, phase: HighsInt) -> bool {
        let lp = &self.lp_;
        let info = &self.info_;
        let hf = HIGHSINT_FORMAT;
        let dual_phase1 = algorithm == SimplexAlgorithm::Dual && phase == 1;
        let primal_phase1 = algorithm == SimplexAlgorithm::Primal && phase == 1;
        if !(dual_phase1 || info.bounds_perturbed) {
            for col in 0..u(lp.num_col_) {
                let var = col;
                if !highs_is_infinity(-info.work_lower_[var]) {
                    let lp_lower = info.work_lower_[var];
                    if lp_lower != lp.col_lower_[col] {
                        self.log_dev(
                            HighsLogType::Error,
                            &format!("For col %{hf}, info.workLower_ should be %g but is %g\n"),
                            &[Arg::I(col as i64), Arg::F(lp.col_lower_[col]), Arg::F(lp_lower)],
                        );
                        return false;
                    }
                }
                if !highs_is_infinity(info.work_upper_[var]) {
                    let lp_upper = info.work_upper_[var];
                    if lp_upper != lp.col_upper_[col] {
                        self.log_dev(
                            HighsLogType::Error,
                            &format!("For col %{hf}, info.workUpper_ should be %g but is %g\n"),
                            &[Arg::I(col as i64), Arg::F(lp.col_upper_[col]), Arg::F(lp_upper)],
                        );
                        return false;
                    }
                }
            }
            for row in 0..u(lp.num_row_) {
                let var = u(lp.num_col_) + row;
                if !highs_is_infinity(-info.work_lower_[var]) {
                    let lp_lower = info.work_lower_[var];
                    if lp_lower != -lp.row_upper_[row] {
                        self.log_dev(
                            HighsLogType::Error,
                            &format!("For row %{hf}, info.workLower_ should be %g but is %g\n"),
                            &[Arg::I(row as i64), Arg::F(-lp.row_upper_[row]), Arg::F(lp_lower)],
                        );
                        return false;
                    }
                }
                if !highs_is_infinity(info.work_upper_[var]) {
                    let lp_upper = info.work_upper_[var];
                    if lp_upper != -lp.row_lower_[row] {
                        self.log_dev(
                            HighsLogType::Error,
                            &format!("For row %{hf}, info.workUpper_ should be %g but is %g\n"),
                            &[Arg::I(row as i64), Arg::F(-lp.row_lower_[row]), Arg::F(lp_upper)],
                        );
                        return false;
                    }
                }
            }
            for var in 0..u(lp.num_col_ + lp.num_row_) {
                if info.work_range_[var] != info.work_upper_[var] - info.work_lower_[var] {
                    self.log_dev(
                        HighsLogType::Error,
                        &format!("For variable %{hf}, info.workRange_ should be %g = %g - %g but is %g\n"),
                        &[
                            Arg::I(var as i64),
                            Arg::F(info.work_upper_[var] - info.work_lower_[var]),
                            Arg::F(info.work_upper_[var]),
                            Arg::F(info.work_lower_[var]),
                            Arg::F(info.work_range_[var]),
                        ],
                    );
                    return false;
                }
            }
        }
        let costs_changed = self.info_.costs_perturbed || self.info_.costs_shifted;
        if !(primal_phase1 || self.model_status_ == HighsModelStatus::Infeasible || costs_changed) {
            for col in 0..u(lp.num_col_) {
                let work_cost = info.work_cost_[col];
                let ok_cost = (lp.sense_ as HighsInt) as f64 * lp.col_cost_[col];
                if work_cost != ok_cost {
                    self.log_dev(
                        HighsLogType::Error,
                        &format!("For col %{hf}, info.workCost_ should be %g but is %g\n"),
                        &[Arg::I(col as i64), Arg::F(ok_cost), Arg::F(info.work_cost_[col])],
                    );
                    return false;
                }
            }
            for row in 0..u(lp.num_row_) {
                let var = u(lp.num_col_) + row;
                if info.work_cost_[var] != 0.0 {
                    self.log_dev(
                        HighsLogType::Error,
                        &format!("For row %{hf}, info.workCost_ should be zero but is %g\n"),
                        &[Arg::I(row as i64), Arg::F(info.work_cost_[var])],
                    );
                    return false;
                }
            }
        }
        true
    }

    /// `debugOneNonbasicMoveVsWorkArraysOk(var)`.
    pub fn debug_one_nonbasic_move_vs_work_arrays_ok(&self, var: HighsInt) -> bool {
        let info = &self.info_;
        let basis = &self.basis_;
        let v = u(var);
        if basis.nonbasic_flag_[v] == 0 {
            return true;
        }
        let hf = HIGHSINT_FORMAT;
        let num_col = Arg::I(self.lp_.num_col_ as i64);
        let mv = int_for_highsint_format(basis.nonbasic_move_[v] as i32);
        let (lower, value, upper) = (info.work_lower_[v], info.work_value_[v], info.work_upper_[v]);
        let report = |format: &str, args: &[Arg]| self.log_dev(HighsLogType::Error, format, args);
        if !highs_is_infinity(-lower) {
            if !highs_is_infinity(upper) {
                if lower == upper {
                    if basis.nonbasic_move_[v] != K_NONBASIC_MOVE_ZE {
                        report(
                            &format!("Fixed variable %{hf} (lp.num_col_ = %{hf}) [%11g, %11g, %11g] so nonbasic move should be zero but is %{hf}\n"),
                            &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value), Arg::F(upper), mv],
                        );
                        return false;
                    }
                    if value != lower {
                        report(
                            &format!("Fixed variable %{hf} (lp.num_col_ = %{hf}) so info.work value should be %g but is %g\n"),
                            &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value)],
                        );
                        return false;
                    }
                } else {
                    let m = basis.nonbasic_move_[v];
                    if m != K_NONBASIC_MOVE_UP && m != K_NONBASIC_MOVE_DN {
                        report(
                            &format!(
                                "Boxed variable %{hf} (lp.num_col_ = %{hf}) [%11g, %11g, %11g] range %g so nonbasic move should be up/down but is  %{hf}\n"
                            ),
                            &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value), Arg::F(upper), Arg::F(upper - lower), mv],
                        );
                        return false;
                    }
                    if m == K_NONBASIC_MOVE_UP {
                        if value != lower {
                            report(
                                &format!("Boxed variable %{hf} (lp.num_col_ = %{hf}) with kNonbasicMoveUp so work value should be %g but is %g\n"),
                                &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value)],
                            );
                            return false;
                        }
                    } else if value != upper {
                        report(
                            &format!("Boxed variable %{hf} (lp.num_col_ = %{hf}) with kNonbasicMoveDn so work value should be %g but is %g\n"),
                            &[Arg::I(var as i64), num_col, Arg::F(upper), Arg::F(value)],
                        );
                        return false;
                    }
                }
            } else {
                if basis.nonbasic_move_[v] != K_NONBASIC_MOVE_UP {
                    report(
                        &format!(
                            "Finite lower bound and infinite upper bound variable %{hf} (lp.num_col_ = %{hf}) [%11g, %11g, %11g] so nonbasic move should be up=%2{hf} but is  %{hf}\n"
                        ),
                        &[
                            Arg::I(var as i64),
                            num_col,
                            Arg::F(lower),
                            Arg::F(value),
                            Arg::F(upper),
                            int_for_highsint_format(K_NONBASIC_MOVE_UP as i32),
                            mv,
                        ],
                    );
                    return false;
                }
                if value != lower {
                    report(
                        &format!("Finite lower bound and infinite upper bound variable %{hf} (lp.num_col_ = %{hf}) so work value should be %g but is %g\n"),
                        &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value)],
                    );
                    return false;
                }
            }
        } else if !highs_is_infinity(upper) {
            if basis.nonbasic_move_[v] != K_NONBASIC_MOVE_DN {
                report(
                    &format!(
                        "Finite upper bound and infinite lower bound variable %{hf} (lp.num_col_ = %{hf}) [%11g, %11g, %11g] so nonbasic move should be down but is  %{hf}\n"
                    ),
                    &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value), Arg::F(upper), mv],
                );
                return false;
            }
            if value != upper {
                report(
                    &format!("Finite upper bound and infinite lower bound variable %{hf} (lp.num_col_ = %{hf}) so work value should be %g but is %g\n"),
                    &[Arg::I(var as i64), num_col, Arg::F(upper), Arg::F(value)],
                );
                return false;
            }
        } else {
            if basis.nonbasic_move_[v] != K_NONBASIC_MOVE_ZE {
                report(
                    &format!("Free variable %{hf} (lp.num_col_ = %{hf}) [%11g, %11g, %11g] so nonbasic move should be zero but is  %{hf}\n"),
                    &[Arg::I(var as i64), num_col, Arg::F(lower), Arg::F(value), Arg::F(upper), mv],
                );
                return false;
            }
            if value != 0.0 {
                report(
                    &format!("Free variable %{hf} (lp.num_col_ = %{hf}) so work value should be zero but is %g\n"),
                    &[Arg::I(var as i64), num_col, Arg::F(value)],
                );
                return false;
            }
        }
        true
    }

    /// `debugNonbasicFreeColumnSet(num_free_col, nonbasic_free_col_set)`.
    /// (`HSet::debug` writes to its log, so the set is mutable here.)
    pub fn debug_nonbasic_free_column_set(&self, num_free_col: HighsInt, nonbasic_free_col_set: &mut HSet) -> HighsDebugStatus {
        if self.debug_level() < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let info = &self.info_;
        let basis = &self.basis_;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        let hf = HIGHSINT_FORMAT;
        let mut check_num_free_col: HighsInt = 0;
        for v in 0..u(num_tot) {
            if info.work_lower_[v] <= -K_HIGHS_INF && info.work_upper_[v] >= K_HIGHS_INF {
                check_num_free_col += 1;
            }
        }
        if check_num_free_col != num_free_col {
            self.log_dev(
                HighsLogType::Info,
                &format!("NonbasicFreeColumnData: Number of free columns should be %{hf}, not %{hf}\n"),
                &[Arg::I(check_num_free_col as i64), Arg::I(num_free_col as i64)],
            );
            return HighsDebugStatus::LogicalError;
        }
        if num_free_col == 0 {
            return HighsDebugStatus::Ok;
        }
        if !nonbasic_free_col_set.debug() {
            self.log_dev(HighsLogType::Info, "NonbasicFreeColumnData: HSet error\n", &[]);
            return HighsDebugStatus::LogicalError;
        }
        let num_nonbasic_free_col = nonbasic_free_col_set.count();
        let nonbasic_free = |v: usize| basis.nonbasic_flag_[v] == K_NONBASIC_FLAG_TRUE && info.work_lower_[v] <= -K_HIGHS_INF && info.work_upper_[v] >= K_HIGHS_INF;
        let mut check_num_nonbasic_free_col: HighsInt = 0;
        for v in 0..u(num_tot) {
            if nonbasic_free(v) {
                check_num_nonbasic_free_col += 1;
            }
        }
        if check_num_nonbasic_free_col != num_nonbasic_free_col {
            self.log_dev(
                HighsLogType::Info,
                &format!("NonbasicFreeColumnData: Set should have %{hf} entries, not %{hf}\n"),
                &[Arg::I(check_num_nonbasic_free_col as i64), Arg::I(num_nonbasic_free_col as i64)],
            );
            return HighsDebugStatus::LogicalError;
        }
        let entry = nonbasic_free_col_set.entry();
        for ix in 0..u(num_nonbasic_free_col) {
            let i_var = entry[ix];
            let v = u(i_var);
            if !nonbasic_free(v) {
                self.log_dev(
                    HighsLogType::Info,
                    &format!("NonbasicFreeColumnData: Variable %{hf} in nonbasic free set has nonbasicFlag = %{hf} and bounds [%g, %g]\n"),
                    &[
                        Arg::I(i_var as i64),
                        int_for_highsint_format(basis.nonbasic_flag_[v] as i32),
                        Arg::F(info.work_lower_[v]),
                        Arg::F(info.work_upper_[v]),
                    ],
                );
                return HighsDebugStatus::LogicalError;
            }
        }
        HighsDebugStatus::Ok
    }

    /// `devDebugDualSteepestEdgeWeights(message)`: the forced check is
    /// switched off by a constant.
    pub fn dev_debug_dual_steepest_edge_weights(&mut self, _message: &str) -> HighsDebugStatus {
        self.debug_dual_steepest_edge_weights(-1)
    }

    /// `debugDualSteepestEdgeWeights(alt_debug_level)` (default −1).
    pub fn debug_dual_steepest_edge_weights(&mut self, alt_debug_level: HighsInt) -> HighsDebugStatus {
        use crate::cxx::{max, min};
        let use_debug_level = if alt_debug_level >= 0 { alt_debug_level } else { self.debug_level() };
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_COSTLY as HighsInt {
            return HighsDebugStatus::NotChecked;
        }
        let num_row = self.lp_.num_row_;
        let mut dual_steepest_edge_weight_norm = 0.0;
        let mut dual_steepest_edge_weight_error = 0.0;
        let num_check_weight;
        if use_debug_level < K_HIGHS_DEBUG_LEVEL_EXPENSIVE as HighsInt {
            for i_row in 0..u(num_row) {
                dual_steepest_edge_weight_norm += self.dual_edge_weight_[i_row].abs();
            }
            num_check_weight = max(1 as HighsInt, min(10 as HighsInt, num_row / 10));
            let mut row_ep = HVector::default();
            row_ep.setup(num_row);
            for _ in 0..num_check_weight {
                let i_row = self.random_.integer_sup(num_row);
                let true_weight = self.compute_dual_steepest_edge_weight(i_row, &mut row_ep);
                dual_steepest_edge_weight_error += (self.dual_edge_weight_[u(i_row)] - true_weight).abs();
            }
        } else {
            num_check_weight = num_row;
            let updated_dual_edge_weight = self.dual_edge_weight_.clone();
            self.compute_dual_steepest_edge_weights(false);
            for i_row in 0..u(num_row) {
                dual_steepest_edge_weight_norm += self.dual_edge_weight_[i_row].abs();
                let error = (updated_dual_edge_weight[i_row] - self.dual_edge_weight_[i_row]).abs();
                dual_steepest_edge_weight_error += error;
            }
            self.dual_edge_weight_ = updated_dual_edge_weight;
        }
        let relative_dual_steepest_edge_weight_error = dual_steepest_edge_weight_error / dual_steepest_edge_weight_norm;
        let large_relative_dual_steepest_edge_weight_error = 1e-3;
        if relative_dual_steepest_edge_weight_error > 10.0 * self.debug_max_relative_dual_steepest_edge_weight_error {
            // `debug_initial_build_synthetic_tick_` is a HighsInt passed to
            // %8d (H28).
            self.log_dev(
                HighsLogType::Info,
                "Call %2d; Tick %8d: ",
                &[Arg::I(self.debug_solve_call_num_ as i32 as i64), Arg::I(self.debug_initial_build_synthetic_tick_ as i32 as i64)],
            );
            self.log_dev(
                HighsLogType::Info,
                "HEkk::debugDualSteepestEdgeWeights   Iteration %5d: Checked %2d weights: error = %10.4g; norm = %10.4g; relative error = %10.4g\n",
                &[
                    Arg::I(self.iteration_count_ as i32 as i64),
                    Arg::I(num_check_weight as i32 as i64),
                    Arg::F(dual_steepest_edge_weight_error),
                    Arg::F(dual_steepest_edge_weight_norm),
                    Arg::F(relative_dual_steepest_edge_weight_error),
                ],
            );
            self.debug_max_relative_dual_steepest_edge_weight_error = relative_dual_steepest_edge_weight_error;
            if relative_dual_steepest_edge_weight_error > large_relative_dual_steepest_edge_weight_error {
                return HighsDebugStatus::LargeError;
            }
        }
        HighsDebugStatus::Ok
    }

    /// `debugRowMatrix()`: its check is commented out in the original.
    pub fn debug_row_matrix(&self) -> HighsDebugStatus {
        HighsDebugStatus::Ok
    }

    /// `debugComputeDual(initialise)` (default false). Domain: an earlier
    /// call with `initialise` for at least as many variables.
    pub fn debug_compute_dual(&self, initialise: bool) -> HighsDebugStatus {
        use crate::cxx::max;
        let info = &self.info_;
        if initialise {
            DEBUG_COMPUTE_DUAL_PREVIOUS.with(|p| *p.borrow_mut() = info.work_dual_.clone());
            return HighsDebugStatus::Ok;
        }
        let options = self.opt();
        let lp = &self.lp_;
        let basis = &self.basis_;
        let mut norm_basic_costs = 0.0;
        for i_row in 0..u(lp.num_row_) {
            let v = u(basis.basic_index_[i_row]);
            let value = info.work_cost_[v] + info.work_shift_[v];
            norm_basic_costs = max(value.abs(), norm_basic_costs);
        }
        let mut new_dual = info.work_dual_.clone();
        let num_tot = u(lp.num_col_ + lp.num_row_);
        let mut delta_dual = vec![0.0; num_tot];
        let mut num_dual_sign_change: HighsInt = 0;
        let mut num_delta_dual_values: HighsInt = 0;
        let mut norm_nonbasic_costs = 0.0;
        for v in 0..num_tot {
            if basis.nonbasic_flag_[v] == 0 {
                continue;
            }
            let value = info.work_cost_[v] + info.work_shift_[v];
            norm_nonbasic_costs = max(value.abs(), norm_nonbasic_costs);
        }
        let zero_delta_dual = max(0.5 * (norm_basic_costs + norm_nonbasic_costs) * 1e-16, 1e-16);
        DEBUG_COMPUTE_DUAL_PREVIOUS.with(|p| {
            let mut previous_dual = p.borrow_mut();
            for v in 0..num_tot {
                if basis.nonbasic_flag_[v] == 0 {
                    previous_dual[v] = 0.0;
                    new_dual[v] = 0.0;
                    continue;
                }
                let delta = new_dual[v] - previous_dual[v];
                if delta.abs() < zero_delta_dual {
                    continue;
                }
                delta_dual[v] = delta;
                let sign_change = previous_dual[v].abs() > options.dual_feasibility_tolerance
                    && new_dual[v].abs() > options.dual_feasibility_tolerance
                    && previous_dual[v] * new_dual[v] < 0.0;
                if sign_change {
                    num_dual_sign_change += 1;
                }
                num_delta_dual_values += 1;
            }
        });
        if num_delta_dual_values != 0 {
            printf(
                "\nHEkk::debugComputeDual Iteration %d: Number of dual sign changes = %d\n",
                &[Arg::I(self.iteration_count_ as i32 as i64), Arg::I(num_dual_sign_change as i32 as i64)],
            );
            printf(
                "   |cB| = %g; |cN| = %g; zero delta dual = %g\n",
                &[Arg::F(norm_basic_costs), Arg::F(norm_nonbasic_costs), Arg::F(zero_delta_dual)],
            );
            analyse_vector_values(Some(&options.log_options), b"Delta duals", num_tot as HighsInt, &delta_dual, false, b"Unknown");
        }
        HighsDebugStatus::Ok
    }

    /// `debugSimplexDualInfeasible(message, force_report)` (default false).
    pub fn debug_simplex_dual_infeasible(&mut self, message: &str, force_report: bool) -> HighsDebugStatus {
        self.compute_simplex_dual_infeasible();
        let info = &self.info_;
        if info.num_dual_infeasibilities != 0 || force_report {
            printf(
                "Iteration %6d: %s num / max / sum dual infeasibilities is %d / %g / %g\n",
                &[
                    Arg::I(self.iteration_count_ as i32 as i64),
                    Arg::S(message.as_bytes()),
                    Arg::I(info.num_dual_infeasibilities as i32 as i64),
                    Arg::F(info.max_dual_infeasibility),
                    Arg::F(info.sum_dual_infeasibilities),
                ],
            );
        }
        HighsDebugStatus::Ok
    }

    /// `debugNoShiftsOrPerturbations()`.
    pub fn debug_no_shifts_or_perturbations(&self) -> bool {
        let i = &self.info_;
        match self.model_status_ {
            HighsModelStatus::Optimal => !(i.costs_shifted || i.costs_perturbed || i.bounds_shifted || i.bounds_perturbed),
            HighsModelStatus::Infeasible => !(i.bounds_shifted || i.bounds_perturbed),
            HighsModelStatus::UnboundedOrInfeasible => !(i.costs_shifted || i.costs_perturbed),
            _ => true,
        }
    }
}
