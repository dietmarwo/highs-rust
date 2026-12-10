//! LP driver segments from HiGHS v1.16.1 HPresolve.cpp and
//! HPresolveAnalysis.cpp (MIT).

use super::doubleton::disjoint_doubletons;
use super::initial_rows::{empty_col_status, initial_mip_rows, initial_rows};
use super::initial_sweep::{empty_col, retain, rule_enabled, sweep, Reduction};
use crate::cxx::printf::Arg;
use crate::cxx::ub;
use crate::highs::PresolveComponentData;
use crate::io::highs_io::{highs_log_dev, highs_log_user, highs_time_second_to_string};
use crate::lp_data::hconst::{
    HighsBasisStatus as Basis, HighsLogType, HighsPresolveStatus as Status, K_HIGHS_CHOOSE_STRING,
    K_HIGHS_OFF_STRING, K_PRESOLVE_MODE_DEFAULT, K_PRESOLVE_MODE_INITIAL_SWEEP,
    K_PRESOLVE_MODE_LIGHT, K_PRESOLVE_RULE_COUNT, K_PRESOLVE_RULE_DOMINATED_COL,
    K_PRESOLVE_RULE_DUAL_FIXING, K_PRESOLVE_RULE_EMPTY_COL, K_PRESOLVE_RULE_EMPTY_ROW,
    K_PRESOLVE_RULE_INITIAL_SWEEP, K_PRESOLVE_RULE_SPARSIFY, K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL,
    K_PRESOLVE_RULE_ZERO_COST_SINGLETON,
};
use crate::lp_data::hconst::{
    HighsVarType, ObjSense, K_PRESOLVE_RULE_DOUBLETON_EQUATION, K_PRESOLVE_RULE_FIXED_COL,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_model_utils::util_presolve_rule_type_to_string;
use crate::lp_data::highs_options::{may_require_basis_postsolve, use_ipm, use_pdlp, HighsOptions};
use crate::lp_data::hstruct::HighsPresolveRuleLog;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select::solver_selection_may_choose_ipm;

/// MIP input, initial scans and publication at the supported HPresolve
/// boundaries. MIP passes beyond this prefix still report unsupported.
pub(crate) fn presolve_mip(
    data: &mut PresolveComponentData,
    model: &HighsLp,
    options: &HighsOptions,
    read_clock: impl Fn() -> f64,
) -> Status {
    let lp = &mut data.reduced_lp_;
    *lp = model.clone();
    let log_options = &options.log_options;
    let reduction_limit = options.presolve_reduction_limit;
    let limit = usize::try_from(reduction_limit).unwrap_or(usize::MAX);
    let enabled = options.presolve != K_HIGHS_OFF_STRING;
    // HPresolve::setInput (a first presolve: silentLog() is false)
    report_rule_selection(options, true);
    if enabled && limit != usize::MAX {
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            "HPresolve::setInput reductionLimit = %d\n",
            &[Arg::I(reduction_limit as i32 as i64)],
        );
    }
    // HPresolve::presolve
    if lp.sense_ == ObjSense::Maximize {
        lp.col_cost_.iter_mut().for_each(|cost| *cost = -*cost);
        lp.offset_ = -lp.offset_;
        lp.sense_ = ObjSense::Minimize;
    }
    let presolve_start = read_clock();
    if enabled {
        highs_log_user(log_options, HighsLogType::Info, "Presolving model\n", &[]);
        report_size(lp, options, presolve_start);
    }
    let initial_size = lp.num_col_ + lp.num_row_;

    let mut columns = (0..lp.num_col_).collect();
    let mut rows = (0..lp.num_row_).collect();
    let mut reductions = Vec::new();
    let mut log = vec![HighsPresolveRuleLog::default(); K_PRESOLVE_RULE_COUNT as usize];
    let stop = |n: usize| (n & 1023 == 0 && read_clock() >= options.time_limit) || n >= limit;
    let status = 'presolve: {
        // checkOriginalModelBounds
        let feastol = options.mip_feasibility_tolerance;
        for (col, &kind) in lp.integrality_.iter().enumerate() {
            if kind != HighsVarType::Continuous {
                lp.col_lower_[col] = (lp.col_lower_[col] - feastol).ceil();
                lp.col_upper_[col] = (lp.col_upper_[col] + feastol).floor();
            }
            if lp.col_lower_[col] > lp.col_upper_[col] {
                break 'presolve Status::Infeasible;
            }
        }
        if lp.row_lower_.iter().zip(&lp.row_upper_).any(|(l, u)| l > u) {
            break 'presolve Status::Infeasible;
        }
        if !enabled {
            highs_log_user(log_options, HighsLogType::Info, "\nPresolve is switched off\n", &[]);
            // presolveReturn() still runs scaleMIP on the whole model.
            if mip_scaling_needed(lp) {
                ub::not_ported("HPresolve::scaleMIP (Phase 9b)");
                return Status::NullError;
            }
            break 'presolve Status::NotReduced;
        }
        if options.presolve_rule_test != 0 {
            return Status::NullError;
        }
        let status = initial_mip_rows(lp, options, &mut columns, &mut rows, &mut reductions, &mut log, stop);
        // A model reduced to empty reaches the main loop, whose first
        // size report fires; a reached limit returns before it.
        if status == Status::ReducedToEmpty
            && options.log_options.output_flag()
            && ((lp.num_col_ + lp.num_row_) as f64) < 0.85 * initial_size as f64
            && !stop(reductions.len())
        {
            report_size(lp, options, read_clock());
        }
        status
    };
    if status == Status::NullError {
        return status;
    }
    // HPresolve::run: reportReductions
    if enabled && limit != usize::MAX {
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "Presolve performed %lld of %lld permitted reductions\n",
            &[Arg::I(reductions.len() as i64), Arg::I(reduction_limit as i64)],
        );
    }
    if matches!(status, Status::NotReduced | Status::Reduced | Status::ReducedToEmpty) {
        data.post_solve_stack.orig_col_index = columns;
        data.post_solve_stack.orig_row_index = rows;
        data.post_solve_stack.initial_sweep = Some(reductions);
    }
    // runPresolve does not copy the MIP presolve's rule log (the
    // assignment is commented out), so the published log stays empty.
    let _ = log;
    status
}

/// Whether `HPresolve::scaleMIP` would transform a column, which records a
/// reduction. It first scales each row with a continuous column by a power
/// of two that brings its largest continuous coefficient near one (rows
/// scaling alone records nothing), then checks each continuous column the
/// same way.
fn mip_scaling_needed(lp: &HighsLp) -> bool {
    let scale = |max_abs: f64| (-max_abs.log2()).round().exp2();
    let a = &lp.a_matrix_;
    let continuous = |col: usize| lp.integrality_.get(col).map_or(true, |&k| k == HighsVarType::Continuous);
    let columns = || (0..lp.num_col_ as usize).filter(|&col| continuous(col));
    let mut row_scale = vec![0.0_f64; lp.num_row_ as usize];
    for col in columns() {
        for k in a.start_[col] as usize..a.start_[col + 1] as usize {
            let row = a.index_[k] as usize;
            row_scale[row] = row_scale[row].max(a.value_[k].abs());
        }
    }
    // (the sign of a row scale does not change a column's largest |a|)
    let row_scale: Vec<f64> =
        row_scale.iter().map(|&max_abs| if max_abs == 0.0 { 1.0 } else { scale(max_abs) }).collect();
    columns().any(|col| {
        let max_abs = (a.start_[col] as usize..a.start_[col + 1] as usize)
            .map(|k| (a.value_[k] * row_scale[a.index_[k] as usize]).abs())
            .fold(0.0_f64, f64::max);
        max_abs != 0.0 && scale(max_abs) != 1.0
    })
}

pub(crate) fn presolve_lp(
    data: &mut PresolveComponentData,
    options: &HighsOptions,
    read_clock: impl Fn() -> f64,
) -> Status {
    let lp = &mut data.reduced_lp_;
    let stack = &mut data.post_solve_stack;
    let (num_cols, num_rows) = (lp.num_col_, lp.num_row_);
    let mut log = vec![HighsPresolveRuleLog::default(); K_PRESOLVE_RULE_COUNT as usize];
    let mut reductions = Vec::new();
    let mut columns = Vec::new();
    let mut rows = Vec::new();
    let reduction_limit = options.presolve_reduction_limit;
    let limit = usize::try_from(reduction_limit).unwrap_or(usize::MAX);
    let enabled = options.presolve != K_HIGHS_OFF_STRING;

    let log_options = &options.log_options;
    report_rule_selection(options, false);
    if enabled && limit != usize::MAX {
        highs_log_dev(
            log_options,
            HighsLogType::Info,
            "HPresolve::setInput reductionLimit = %d\n",
            &[Arg::I(reduction_limit as i32 as i64)],
        );
    }
    let presolve_start = read_clock();
    if enabled {
        highs_log_user(log_options, HighsLogType::Info, "Presolving model\n", &[]);
        report_size(lp, options, presolve_start);
    }
    if lp.sense_ == ObjSense::Maximize {
        lp.col_cost_.iter_mut().for_each(|cost| *cost = -*cost);
        lp.offset_ = -lp.offset_;
        lp.sense_ = ObjSense::Minimize;
    }
    let inconsistent_bounds = lp
        .col_lower_
        .iter()
        .zip(&lp.col_upper_)
        .chain(lp.row_lower_.iter().zip(&lp.row_upper_))
        .any(|(l, u)| l > u);
    let status = if inconsistent_bounds {
        Status::Infeasible
    } else if !enabled {
        columns.extend(0..num_cols);
        rows.extend(0..num_rows);
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "\nPresolve is switched off\n",
            &[],
        );
        Status::NotReduced
    } else {
        let rule_test = options.presolve_rule_test != 0;
        let run_sweep = !rule_test && rule_enabled(options, K_PRESOLVE_RULE_INITIAL_SWEEP);
        let status = if run_sweep {
            sweep(lp, options, &mut columns, &mut rows, &mut reductions)
        } else {
            columns.extend(0..num_cols);
            rows.extend(0..num_rows);
            Status::NotReduced
        };
        if run_sweep && options.presolve_rule_logging {
            let rule = &mut log[K_PRESOLVE_RULE_INITIAL_SWEEP as usize];
            rule.call = 1;
            for r in &reductions {
                match r {
                    Reduction::FixedCol { .. } => rule.col_removed += 1,
                    _ => rule.row_removed += 1,
                }
            }
        }
        match status {
            Status::Reduced | Status::ReducedToEmpty | Status::NotReduced
                if run_sweep && stopped(options, &read_clock, limit, reductions.len()) =>
            {
                status
            }
            Status::Reduced | Status::ReducedToEmpty | Status::NotReduced => {
                let mut main_loop_started = false;
                let (status, sweep_input) = if lp.num_row_ == 0 {
                    (status, None)
                } else {
                    let Some(result) = (!rule_test)
                        .then(|| {
                            initial_doubletons(
                                lp,
                                options,
                                &mut columns,
                                &mut rows,
                                &mut reductions,
                                &mut log,
                                limit,
                                &read_clock,
                            )
                        })
                        .flatten()
                        .or_else(|| {
                            let mut last_time = presolve_start;
                            let mut last_size = num_rows + num_cols;
                            initial_rows(
                                lp,
                                options,
                                &mut columns,
                                &mut rows,
                                &mut reductions,
                                &mut log,
                                |n| stopped(options, &read_clock, limit, n),
                                |rows, cols, nonzeros, final_report| {
                                    main_loop_started = true;
                                    if !options.log_options.output_flag() {
                                        return;
                                    }
                                    let now = read_clock();
                                    let size = rows + cols;
                                    if final_report
                                        || (size as f64) < 0.85 * last_size as f64
                                        || now > last_time + 10.0
                                    {
                                        report_dimensions(options, rows, cols, nonzeros, now);
                                        last_time = now;
                                        last_size = size;
                                    }
                                },
                            )
                        })
                    else {
                        ub::not_ported("HPresolve main LP passes (Phase 9)");
                        return Status::NullError;
                    };
                    result
                };
                let status = if !rule_test
                    && lp.num_row_ == 0
                    && lp.num_col_ > 0
                    && (!run_sweep && num_rows == 0
                        || !stopped(options, &read_clock, limit, reductions.len()))
                {
                    let status = remove_remaining_empty_columns(
                        lp,
                        options,
                        limit,
                        &mut columns,
                        &mut reductions,
                        &mut log,
                        &read_clock,
                    );
                    if let Some(input) = sweep_input {
                        if status == Status::ReducedToEmpty {
                            // C++ skips CSC export when the final column is
                            // deleted and keeps the initial sweep's buffers.
                            lp.a_matrix_.start_ = input.a_matrix_.start_;
                            lp.a_matrix_.index_ = input.a_matrix_.index_;
                            lp.a_matrix_.value_ = input.a_matrix_.value_;
                        } else if matches!(status, Status::Infeasible | Status::UnboundedOrInfeasible) {
                            // The subsequent failure returns before C++
                            // publishes any main-pass changes to the LP.
                            *lp = input;
                        }
                    }
                    status
                } else {
                    status
                };
                if !rule_test
                    && status == Status::ReducedToEmpty
                    && lp.num_row_ == 0
                    && !main_loop_started
                    && !stopped(options, &read_clock, limit, reductions.len())
                {
                    report_size(lp, options, read_clock());
                }
                status
            }
            _ => status,
        }
    };
    if options.presolve_rule_logging {
        report_rule_log(&log, options, num_rows, num_cols);
    }
    if enabled && limit != usize::MAX {
        highs_log_user(
            log_options,
            HighsLogType::Info,
            "Presolve performed %lld of %lld permitted reductions\n",
            &[
                Arg::I(reductions.len() as i64),
                Arg::I(reduction_limit as i64),
            ],
        );
    }
    let status = if matches!(status, Status::NotReduced | Status::Reduced | Status::ReducedToEmpty)
        && lp.num_col_ == 0
        && lp.num_row_ > 0
        && reductions.len() < limit
    {
        // A columnless LP may retain rows only when the reduction limit
        // was reached. The pinned release reports an unfinished presolve.
        Status::NotPresolved
    } else {
        status
    };
    data.presolve_log_.rule = log;
    if matches!(
        status,
        Status::Reduced | Status::ReducedToEmpty | Status::NotReduced
    ) {
        stack.orig_col_index = columns;
        stack.orig_row_index = rows;
        stack.initial_sweep = Some(reductions);
    }
    status
}

// The doubleton path keeps the original slot order for substitutions and
// exports. A terminal row scan may need the input buffers for the same
// zero-column behavior as the initial-row scanner.
fn initial_doubletons(
    lp: &mut HighsLp,
    options: &HighsOptions,
    columns: &mut Vec<HighsInt>,
    rows: &mut Vec<HighsInt>,
    reductions: &mut Vec<Reduction>,
    log: &mut [HighsPresolveRuleLog],
    limit: usize,
    read_clock: &impl Fn() -> f64,
) -> Option<(Status, Option<HighsLp>)> {
    let input = (lp.num_row_ == 1 || lp.a_matrix_.start_.windows(2).all(|p| p[1] - p[0] <= 1))
        .then(|| lp.clone());
    let new = disjoint_doubletons(lp, options, columns, rows, |n| {
        stopped(options, read_clock, limit, reductions.len() + n)
    })?;
    if options.presolve_rule_logging {
        let count = new.len() as HighsInt;
        log[K_PRESOLVE_RULE_DOUBLETON_EQUATION as usize] = HighsPresolveRuleLog {
            call: count,
            col_removed: count,
            row_removed: count,
        };
    }
    reductions.extend(new);
    Some((Status::Reduced, input))
}

/// The first main column pass when all rows have been removed. The main
/// pass records a specific bound status for an empty column, while the
/// initial sweep records a generic nonbasic column.
fn remove_remaining_empty_columns(
    lp: &mut crate::lp_data::highs_lp::HighsLp,
    options: &HighsOptions,
    limit: usize,
    columns: &mut Vec<HighsInt>,
    reductions: &mut Vec<Reduction>,
    log: &mut [HighsPresolveRuleLog],
    read_clock: &impl Fn() -> f64,
) -> Status {
    let mut removed = 0;
    for (col, &original) in columns.iter().enumerate() {
        let (lo, hi, cost) = (lp.col_lower_[col], lp.col_upper_[col], lp.col_cost_[col]);
        let bound_diff = hi - lo;
        let (cost, value, status) = if bound_diff <= 0.0 {
            if bound_diff < -options.primal_feasibility_tolerance {
                return Status::Infeasible;
            }
            if !lo.is_finite() {
                return Status::UnboundedOrInfeasible;
            }
            let item = &mut log[K_PRESOLVE_RULE_FIXED_COL as usize];
            item.call += HighsInt::from(options.presolve_rule_logging);
            item.col_removed += HighsInt::from(options.presolve_rule_logging);
            (cost, lo, Basis::Nonbasic)
        } else {
            let log = &mut log[K_PRESOLVE_RULE_EMPTY_COL as usize];
            log.call += HighsInt::from(options.presolve_rule_logging);
            let Some((cost, value)) = empty_col(cost, lo, hi, options.dual_feasibility_tolerance)
            else {
                return Status::UnboundedOrInfeasible;
            };
            let status = empty_col_status(cost, lo, hi);
            log.col_removed += HighsInt::from(options.presolve_rule_logging);
            (cost, value, status)
        };
        lp.offset_ += cost * value;
        reductions.push(Reduction::FixedCol {
            col: original as usize,
            value,
            cost,
            entries: Vec::new(),
            status,
        });
        removed += 1;
        if stopped(options, read_clock, limit, reductions.len()) {
            break;
        }
    }
    let keep: Vec<_> = (removed as HighsInt..lp.num_col_).collect();
    for array in [&mut lp.col_cost_, &mut lp.col_lower_, &mut lp.col_upper_] {
        retain(array, &keep);
    }
    if !lp.col_names_.is_empty() {
        retain(&mut lp.col_names_, &keep);
    }
    if lp.fme_obj_col_ >= 0 {
        lp.fme_obj_col_ = if lp.fme_obj_col_ < removed as HighsInt {
            -1
        } else {
            lp.fme_obj_col_ - removed as HighsInt
        };
    }
    columns.drain(..removed);
    lp.num_col_ = columns.len() as HighsInt;
    lp.a_matrix_.num_col_ = lp.num_col_;
    if columns.is_empty() {
        // C++ drops its presolve storage when the last column disappears.
        // toCSC is then skipped, leaving the sweep's (zero) start array.
        Status::ReducedToEmpty
    } else {
        lp.a_matrix_.start_.truncate(columns.len() + 1);
        Status::Reduced
    }
}

fn stopped(options: &HighsOptions, read_clock: &impl Fn() -> f64, limit: usize, n: usize) -> bool {
    (n & 1023 == 0 && options.time_limit.is_finite() && read_clock() >= options.time_limit)
        || n >= limit
}

fn report_size(lp: &HighsLp, options: &HighsOptions, elapsed: f64) {
    report_dimensions(options, lp.num_row_, lp.num_col_, lp.num_nz(), elapsed)
}

fn report_dimensions(
    options: &HighsOptions,
    rows: HighsInt,
    cols: HighsInt,
    nnz: HighsInt,
    elapsed: f64,
) {
    let time = if options.timeless_log {
        String::new()
    } else {
        highs_time_second_to_string(elapsed)
    };
    highs_log_user(
        &options.log_options,
        HighsLogType::Info,
        "%d rows, %d cols, %d nonzeros %s\n",
        &[
            Arg::I(rows as i64),
            Arg::I(cols as i64),
            Arg::I(nnz as i64),
            Arg::S(time.as_bytes()),
        ],
    );
}

fn report_rule_selection(options: &HighsOptions, mip: bool) {
    let log = &options.log_options;
    let dev = log.log_dev_level() != 0;
    let initial_sweep_only = K_PRESOLVE_RULE_EMPTY_ROW..=K_PRESOLVE_RULE_FIXED_COL;
    let qualifier = " * Only in initial sweep\n";
    let log_rule = |rule| {
        let name = util_presolve_rule_type_to_string(HighsInt::from(rule));
        highs_log_user(
            log,
            HighsLogType::Info,
            " %1s Rule %2d (set bit %2d = %7d): %s\n",
            &[
                Arg::S(if initial_sweep_only.contains(&rule) {
                    b"*"
                } else {
                    b" "
                }),
                Arg::I(i64::from(rule)),
                Arg::I(i64::from(rule)),
                Arg::I(1_i64 << rule),
                Arg::S(name.as_bytes()),
            ],
        );
    };
    let rules = K_PRESOLVE_RULE_EMPTY_ROW..K_PRESOLVE_RULE_COUNT;
    if dev {
        highs_log_user(
            log,
            HighsLogType::Info,
            "Permitted suppression of presolve rules via presolve_rule_off option:\n",
            &[],
        );
        rules.clone().for_each(log_rule);
        highs_log_user(log, HighsLogType::Info, qualifier, &[]);
    }
    if options.presolve_rule_off != 0 {
        highs_log_user(
            log,
            HighsLogType::Info,
            "Presolve rules switched off:\n",
            &[],
        );
        let mut initial_sweep = false;
        for rule in rules.filter(|&rule| !rule_enabled(options, rule)) {
            log_rule(rule);
            initial_sweep |= initial_sweep_only.contains(&rule);
        }
        if initial_sweep {
            highs_log_user(log, HighsLogType::Info, qualifier, &[]);
        }
    }
    // For a MIP, chooseRules switches off no rule for postsolve.
    if !dev || mip || options.presolve_mode == HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP) {
        return;
    }
    let light = presolve_light(options);
    let dual = presolve_needs_dual(options);
    let basis = may_require_basis_postsolve(options);
    for (condition, kind, rule) in [
        (
            dual,
            b"dual".as_slice(),
            K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL,
        ),
        (dual && !light, b"dual", K_PRESOLVE_RULE_DUAL_FIXING),
        (dual && !light, b"dual", K_PRESOLVE_RULE_ZERO_COST_SINGLETON),
        (basis && !light, b"basis", K_PRESOLVE_RULE_SPARSIFY),
        (
            (dual || basis) && !light,
            b"dual or basis",
            K_PRESOLVE_RULE_DOMINATED_COL,
        ),
    ] {
        if condition && rule_enabled(options, rule) {
            let name = util_presolve_rule_type_to_string(HighsInt::from(rule));
            highs_log_user(
                log,
                HighsLogType::Warning,
                "May require %s postsolve, so switched off \"%s\" rule\n",
                &[Arg::S(kind), Arg::S(name.as_bytes())],
            );
        }
    }
}

pub(super) fn presolve_light(options: &HighsOptions) -> bool {
    options.presolve_mode == HighsInt::from(K_PRESOLVE_MODE_LIGHT)
        || (options.presolve_mode == HighsInt::from(K_PRESOLVE_MODE_DEFAULT)
            && use_pdlp(&options.solver))
}

pub(super) fn presolve_needs_dual(options: &HighsOptions) -> bool {
    let may_use_ipm = use_ipm(&options.solver)
        || (options.solver == K_HIGHS_CHOOSE_STRING
            && solver_selection_may_choose_ipm(options.solver_select_strategy));
    use_pdlp(&options.solver)
        || (may_use_ipm
            && matches!(
                options.run_crossover.as_str(),
                K_HIGHS_CHOOSE_STRING | K_HIGHS_OFF_STRING
            ))
}

fn report_rule_log(
    records: &[HighsPresolveRuleLog],
    options: &HighsOptions,
    num_rows: HighsInt,
    num_cols: HighsInt,
) {
    let rows_removed = records.iter().map(|r| r.row_removed).sum::<HighsInt>();
    let cols_removed = records.iter().map(|r| r.col_removed).sum::<HighsInt>();
    if rows_removed + cols_removed == 0 {
        return;
    }
    let divider = "-------------------------------------------------------\n";
    let log = &options.log_options;
    highs_log_user(log, HighsLogType::Info, divider, &[]);
    highs_log_user(
        log,
        HighsLogType::Info,
        "%-25s      Rows      Cols     Calls\n",
        &[Arg::S(b"Presolve rule removed")],
    );
    highs_log_user(log, HighsLogType::Info, divider, &[]);
    let sweep_rule = K_PRESOLVE_RULE_INITIAL_SWEEP as usize;
    for rule in
        std::iter::once(sweep_rule).chain((0..records.len()).filter(|&rule| rule != sweep_rule))
    {
        let item = &records[rule];
        if item.call != 0 || item.row_removed != 0 || item.col_removed != 0 {
            let name = util_presolve_rule_type_to_string(rule as HighsInt);
            highs_log_user(
                log,
                HighsLogType::Info,
                "%-25s %9d %9d %9d\n",
                &[
                    Arg::S(name.as_bytes()),
                    Arg::I(item.row_removed as i64),
                    Arg::I(item.col_removed as i64),
                    Arg::I(item.call as i64),
                ],
            );
        }
    }
    highs_log_user(log, HighsLogType::Info, divider, &[]);
    highs_log_user(
        log,
        HighsLogType::Info,
        "%-25s %9d %9d\n",
        &[
            Arg::S(b"Total reductions"),
            Arg::I(rows_removed as i64),
            Arg::I(cols_removed as i64),
        ],
    );
    highs_log_user(log, HighsLogType::Info, divider, &[]);
    for (name, rows, cols) in [
        ("Original  model", num_rows, num_cols),
        (
            "Presolved model",
            num_rows - rows_removed,
            num_cols - cols_removed,
        ),
    ] {
        highs_log_user(
            log,
            HighsLogType::Info,
            "%-25s %9d %9d\n",
            &[
                Arg::S(name.as_bytes()),
                Arg::I(rows as i64),
                Arg::I(cols as i64),
            ],
        );
    }
    highs_log_user(log, HighsLogType::Info, divider, &[]);
}
