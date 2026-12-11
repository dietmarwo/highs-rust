//! LP initial sweep and the three corresponding undo records from HiGHS
//! v1.16.1 (MIT), HPresolveInitialSweep, HPresolveUtils and HighsPostsolveStack.

use crate::cxx::printf::Arg;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::hconst::{
    HighsBasisStatus as Basis, HighsLogType, HighsPresolveStatus as Status,
    K_PRESOLVE_RULE_EMPTY_COL, K_PRESOLVE_RULE_EMPTY_ROW, K_PRESOLVE_RULE_FIXED_COL,
    K_PRESOLVE_RULE_REDUNDANT_ROW, K_PRESOLVE_RULE_SINGLETON_ROW,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Debug)]
pub(crate) enum Reduction {
    LinearTransform {
        col: usize,
        scale: f64,
        constant: f64,
    },
    FixedCol {
        col: usize,
        value: f64,
        cost: f64,
        entries: Vec<(usize, f64)>,
        status: Basis,
    },
    RedundantRow {
        row: usize,
    },
    Doubleton(super::doubleton::Doubleton),
    ZeroCostSingleton(super::substitution::ZeroCostSingleton),
    FreeColumn(super::substitution::FreeColumn),
    FourierMotzkin(Vec<super::initial_rows::fourier_motzkin::Elimination>),
    ImpliedEquation {
        row: usize,
        at_lower: bool,
        entries: Vec<(usize, f64)>,
    },
    DuplicateRow {
        row: usize,
        duplicate: usize,
        scale: f64,
        lower: bool,
        upper: bool,
    },
    DuplicateColumn {
        col: usize,
        duplicate: usize,
        bounds: [f64; 2],
        duplicate_bounds: [f64; 2],
        scale: f64,
        integer: [bool; 2],
    },
    EqualityRowAddition {
        row: usize,
        equation: usize,
        scale: f64,
    },
    EqualityRowAdditions {
        equation: usize,
        targets: Vec<(usize, f64)>,
    },
    ForcingRow(super::initial_rows::ForcingRow),
    SingletonRow {
        row: usize,
        col: usize,
        coef: f64,
        lower: bool,
        upper: bool,
    },
}

pub(crate) fn rule_enabled(options: &HighsOptions, rule: i32) -> bool {
    options.presolve_rule_off & (HighsInt::from(1) << rule) == 0
}

/// Apply the forward primal column transformations in reduction order.
pub(crate) fn project_primal(point: &[f64], columns: &[HighsInt], reductions: &[Reduction]) -> Vec<f64> {
    let mut point = point.to_vec();
    for reduction in reductions {
        match *reduction {
            Reduction::LinearTransform { col, scale, constant } => point[col] = (point[col] - constant) / scale,
            Reduction::DuplicateColumn { col, duplicate, scale, .. } => point[col] += scale * point[duplicate],
            _ => {}
        }
    }
    columns.iter().map(|&col| point[col as usize]).collect()
}

impl Reduction {
    // ReductionType ordinals and original indices for the reference oracle.
    pub(crate) fn trace(&self) -> Vec<HighsInt> {
        let index = |i: usize| i as HighsInt;
        match *self {
            Self::LinearTransform { col, .. } => vec![0, index(col)],
            Self::FreeColumn(ref r) => vec![1, index(r.row), index(r.col)],
            Self::Doubleton(ref r) => vec![2, index(r.row), index(r.subst), index(r.stay)],
            Self::EqualityRowAddition { row, equation, .. } => vec![3, index(row), index(equation)],
            Self::EqualityRowAdditions {
                equation,
                ref targets,
            } => {
                let mut trace = vec![4, index(equation)];
                trace.extend(targets.iter().map(|&(row, _)| index(row)));
                trace
            }
            Self::SingletonRow { row, col, .. } => vec![5, index(row), index(col)],
            Self::FixedCol { col, .. } => vec![6, index(col)],
            Self::RedundantRow { row } => vec![7, index(row)],
            Self::ImpliedEquation { row, .. } => vec![8, index(row)],
            Self::ForcingRow(ref r) => vec![9, index(r.row)],
            Self::DuplicateRow { row, duplicate, .. } => vec![12, index(row), index(duplicate)],
            Self::DuplicateColumn { col, duplicate, .. } => vec![13, index(col), index(duplicate)],
            Self::ZeroCostSingleton(ref r) => vec![14, index(r.row), index(r.col)],
            Self::FourierMotzkin(_) => vec![15],
        }
    }
}

/// The ordered column and row passes of HPresolveInitialSweep.
pub(crate) fn sweep(
    lp: &mut HighsLp,
    options: &HighsOptions,
    columns: &mut Vec<HighsInt>,
    rows: &mut Vec<HighsInt>,
    reductions: &mut Vec<Reduction>,
) -> Status {
    if lp
        .col_lower_
        .iter()
        .zip(&lp.col_upper_)
        .chain(lp.row_lower_.iter().zip(&lp.row_upper_))
        .any(|(l, u)| l > u)
    {
        return Status::Infeasible;
    }
    let empty_columns = rule_enabled(options, K_PRESOLVE_RULE_EMPTY_COL);
    let fixed_columns = rule_enabled(options, K_PRESOLVE_RULE_FIXED_COL);
    let empty_rows = rule_enabled(options, K_PRESOLVE_RULE_EMPTY_ROW);
    let singleton_rows = rule_enabled(options, K_PRESOLVE_RULE_SINGLETON_ROW);
    let redundant_rows = rule_enabled(options, K_PRESOLVE_RULE_REDUNDANT_ROW);
    let mut col_removals = [0i64; 2];
    let mut row_removals = [0i64; 3];
    let tolerance = options.primal_feasibility_tolerance;
    let m = lp.num_row_ as usize;
    let n = lp.num_col_ as usize;
    let matrix = &mut lp.a_matrix_;
    let mut row_count = vec![0; m];
    let mut singleton = vec![(0, 0.0); m];
    let mut implied_lower = vec![HighsCDouble::default(); m];
    let mut implied_upper = vec![HighsCDouble::default(); m];

    for col in 0..n {
        let start = matrix.start_[col] as usize;
        let end = matrix.start_[col + 1] as usize;
        let (lo, hi, cost) = (lp.col_lower_[col], lp.col_upper_[col], lp.col_cost_[col]);
        let fixed = lo == hi;
        if fixed && !lo.is_finite() {
            return Status::UnboundedOrInfeasible;
        }
        let mut entries = Vec::new();
        let (cost, value) = if empty_columns && start == end {
            col_removals[0] += 1;
            match empty_col(cost, lo, hi, options.dual_feasibility_tolerance) {
                Some(fix) => fix,
                None => return Status::UnboundedOrInfeasible,
            }
        } else if fixed_columns && fixed {
            col_removals[1] += 1;
            for p in start..end {
                let row = matrix.index_[p] as usize;
                let coef = matrix.value_[p];
                entries.push((row, coef));
                if lp.row_lower_[row] != -INF {
                    lp.row_lower_[row] -= coef * lo;
                }
                if lp.row_upper_[row] != INF {
                    lp.row_upper_[row] -= coef * lo;
                }
            }
            (cost, lo)
        } else {
            columns.push(col as HighsInt);
            for p in start..end {
                let row = matrix.index_[p] as usize;
                let coef = matrix.value_[p];
                row_count[row] += 1;
                singleton[row] = (col, coef);
                if !redundant_rows {
                    continue;
                }
                let (lower, upper) = if coef > 0.0 { (lo, hi) } else { (hi, lo) };
                if !lower.is_finite() {
                    implied_lower[row] = HighsCDouble::from(-INF);
                } else if f64::from(implied_lower[row]) > -INF {
                    implied_lower[row] += HighsCDouble::from(coef) * lower;
                }
                if !upper.is_finite() {
                    implied_upper[row] = HighsCDouble::from(INF);
                } else if f64::from(implied_upper[row]) < INF {
                    implied_upper[row] += HighsCDouble::from(coef) * upper;
                }
            }
            continue;
        };
        lp.offset_ += cost * value;
        reductions.push(Reduction::FixedCol {
            col,
            value,
            cost,
            entries,
            status: Basis::Nonbasic,
        });
    }

    let mut row_index = vec![-1; m];
    let mut removed_redundant = false;
    for row in 0..m {
        let lower = lp.row_lower_[row];
        let upper = lp.row_upper_[row];
        let reduction = match row_count[row] {
            0 if empty_rows => {
                row_removals[0] += 1;
                if upper < -tolerance || lower > tolerance {
                    return infeasible_after_column_sweep(lp, columns);
                }
                Reduction::RedundantRow { row }
            }
            1 if singleton_rows => {
                row_removals[1] += 1;
                let (col, coef) = singleton[row];
                match singleton_bounds(
                    coef,
                    lower,
                    upper,
                    lp.col_lower_[col],
                    lp.col_upper_[col],
                    tolerance,
                ) {
                    Ok(Some((lo, hi, lower, upper))) => {
                        lp.col_lower_[col] = lo;
                        lp.col_upper_[col] = hi;
                        Reduction::SingletonRow {
                            row,
                            col,
                            coef,
                            lower,
                            upper,
                        }
                    }
                    Ok(None) => Reduction::RedundantRow { row },
                    Err(()) => return infeasible_after_column_sweep(lp, columns),
                }
            }
            _ if redundant_rows
                && f64::from(implied_lower[row]) >= lower - tolerance
                && f64::from(implied_upper[row]) <= upper + tolerance =>
            {
                removed_redundant = true;
                row_removals[2] += 1;
                Reduction::RedundantRow { row }
            }
            _ => {
                row_index[row] = rows.len() as HighsInt;
                rows.push(row as HighsInt);
                continue;
            }
        };
        reductions.push(reduction);
    }

    compact_sweep(lp, columns, rows, &row_index, removed_redundant);
    let col_total: i64 = col_removals.iter().sum();
    let row_total: i64 = row_removals.iter().sum();
    if col_total > 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            "Initial sweep removes %d + %d = %d / %d empty + fixed columns\n",
            &[
                Arg::I(col_removals[0]),
                Arg::I(col_removals[1]),
                Arg::I(col_total),
                Arg::I(n as i64),
            ],
        );
    }
    if row_total > 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::Info,
            "Initial sweep identifies %d + %d + %d = %d / %d empty + singleton + redundant rows\n",
            &[
                Arg::I(row_removals[0]),
                Arg::I(row_removals[1]),
                Arg::I(row_removals[2]),
                Arg::I(row_total),
                Arg::I(m as i64),
            ],
        );
    }
    if columns.is_empty() {
        Status::ReducedToEmpty
    } else if reductions.is_empty() {
        Status::NotReduced
    } else {
        Status::Reduced
    }
}

fn infeasible_after_column_sweep(lp: &mut HighsLp, columns: &[HighsInt]) -> Status {
    // The reference has published the compacted columns when it discovers
    // an infeasible row. Keep those dimensions and the preceding CSC.
    let rows: Vec<_> = (0..lp.num_row_).collect();
    compact_sweep(lp, columns, &rows, &rows, false);
    Status::Infeasible
}

fn compact_sweep(
    lp: &mut HighsLp,
    columns: &[HighsInt],
    rows: &[HighsInt],
    row_index: &[HighsInt],
    removed_redundant: bool,
) {
    // Compact the CSC arrays in original column order. When redundant
    // multi-entry rows are removed the reference passes through CSR, which
    // also sorts the retained row indices inside each column.
    let matrix = &mut lp.a_matrix_;
    let mut nnz = 0;
    for (j, &col) in columns.iter().enumerate() {
        let col = col as usize;
        let start = matrix.start_[col] as usize;
        let end = matrix.start_[col + 1] as usize;
        matrix.start_[j] = nnz as HighsInt;
        for p in start..end {
            let row = row_index[matrix.index_[p] as usize];
            if row >= 0 {
                matrix.index_[nnz] = row;
                matrix.value_[nnz] = matrix.value_[p];
                nnz += 1;
            }
        }
    }
    matrix.start_[columns.len()] = nnz as HighsInt;
    matrix.start_.truncate(columns.len() + 1);
    matrix.index_.truncate(nnz);
    matrix.value_.truncate(nnz);
    matrix.num_col_ = columns.len() as HighsInt;
    matrix.num_row_ = rows.len() as HighsInt;
    if removed_redundant {
        matrix.ensure_rowwise();
        matrix.ensure_colwise();
    }
    lp.num_col_ = matrix.num_col_;
    lp.num_row_ = matrix.num_row_;
    for values in [&mut lp.col_cost_, &mut lp.col_lower_, &mut lp.col_upper_] {
        retain(values, columns);
    }
    for values in [&mut lp.row_lower_, &mut lp.row_upper_] {
        retain(values, rows);
    }
    if !lp.col_names_.is_empty() {
        retain(&mut lp.col_names_, columns);
    }
    if !lp.row_names_.is_empty() {
        retain(&mut lp.row_names_, rows);
    }
    if lp.fme_obj_col_ >= 0 {
        lp.fme_obj_col_ = columns
            .binary_search(&lp.fme_obj_col_)
            .map_or(-1, |col| col as HighsInt);
    }
}

pub(super) fn retain<T: Default>(values: &mut Vec<T>, indices: &[HighsInt]) {
    for (to, &from) in indices.iter().enumerate() {
        let from = from as usize;
        if to != from {
            values[to] = std::mem::take(&mut values[from]);
        }
    }
    values.truncate(indices.len());
}

pub(super) fn empty_col(mut cost: f64, lo: f64, hi: f64, tolerance: f64) -> Option<(f64, f64)> {
    if (cost > 0.0 && lo == -INF) || (cost < 0.0 && hi == INF) {
        if cost.abs() > tolerance {
            return None;
        }
        cost = 0.0;
    }
    let value = if cost > 0.0 {
        lo
    } else if cost < 0.0 || hi.abs() < lo.abs() {
        hi
    } else if lo != -INF {
        lo
    } else {
        0.0
    };
    Some((cost, value))
}

pub(super) fn singleton_bounds(
    coef: f64,
    row_lower: f64,
    row_upper: f64,
    lo: f64,
    hi: f64,
    tolerance: f64,
) -> Result<Option<(f64, f64, bool, bool)>, ()> {
    singleton_bounds_with_integrality(coef, row_lower, row_upper, lo, hi, tolerance, false)
}

pub(super) fn singleton_bounds_with_integrality(
    coef: f64,
    row_lower: f64,
    row_upper: f64,
    lo: f64,
    hi: f64,
    tolerance: f64,
    integral: bool,
) -> Result<Option<(f64, f64, bool, bool)>, ()> {
    let (a, b) = if coef > 0.0 { (lo, hi) } else { (hi, lo) };
    if b * coef <= row_upper + tolerance && a * coef >= row_lower - tolerance {
        return Ok(None);
    }
    let (row_lo, row_hi) = if coef > 0.0 {
        (row_lower, row_upper)
    } else {
        (row_upper, row_lower)
    };
    let new_lo = row_lo / coef;
    let new_hi = row_hi / coef;
    let bound_tol = (tolerance / coef.abs().max(1.0)).max(f64::EPSILON);
    let mut lower = new_lo > lo + bound_tol;
    let mut upper = new_hi < hi - bound_tol;
    let mut lb = if lower {
        if integral { (new_lo - bound_tol).ceil() } else { new_lo }
    } else {
        lo
    };
    let mut ub = if upper {
        if integral { (new_hi + bound_tol).floor() } else { new_hi }
    } else {
        hi
    };
    if ub < lb - tolerance {
        return Err(());
    }
    // HiGHS 1.16.1 preserves positive-width near-fixed intervals (#3768).
    if ub <= lb + tolerance && ub < lb {
        if lower && upper {
            ub = 0.5 * (ub + lb);
            lb = ub;
            lower = lb > lo;
            upper = ub < hi;
        } else if lower {
            lb = ub;
            lower = lb > lo;
        } else {
            ub = lb;
            upper = ub < hi;
        }
    }
    Ok(Some((lb, ub, lower, upper)))
}

fn expand<T: Copy>(values: &mut Vec<T>, map: &[HighsInt], size: usize, fill: T) {
    values.resize(size, fill);
    for (i, &original) in map.iter().enumerate().rev() {
        let original = original as usize;
        values[original] = values[i];
        if i != original {
            values[i] = fill;
        }
    }
}

pub(crate) fn undo(
    lp: &HighsLp,
    options: &HighsOptions,
    columns: &[HighsInt],
    rows: &[HighsInt],
    reductions: &[Reduction],
    solution: &mut HighsSolution,
    basis: &mut HighsBasis,
) {
    let n = lp.num_col_ as usize;
    let m = lp.num_row_ as usize;
    expand(&mut solution.col_value, columns, n, 0.0);
    if solution.dual_valid {
        expand(&mut solution.col_dual, columns, n, 0.0);
        expand(&mut solution.row_dual, rows, m, 0.0);
    }
    if basis.valid {
        expand(&mut basis.col_status, columns, n, Basis::Nonbasic);
        expand(&mut basis.row_status, rows, m, Basis::Nonbasic);
    }
    for reduction in reductions.iter().rev() {
        match *reduction {
            Reduction::LinearTransform { col, scale, constant } => {
                solution.col_value[col] *= scale;
                solution.col_value[col] += constant;
                if solution.dual_valid {
                    solution.col_dual[col] /= scale;
                }
            }
            Reduction::FixedCol {
                col,
                value,
                cost,
                ref entries,
                status,
            } => {
                solution.col_value[col] = value;
                if solution.dual_valid {
                    let mut reduced_cost = HighsCDouble::from(cost);
                    for &(row, coef) in entries {
                        // The C++ expression forms the product in double.
                        reduced_cost -= coef * solution.row_dual[row];
                    }
                    let dual = f64::from(reduced_cost);
                    solution.col_dual[col] = dual;
                    if basis.valid {
                        basis.col_status[col] = if status != Basis::Nonbasic {
                            status
                        } else if dual >= 0.0 {
                            Basis::Lower
                        } else {
                            Basis::Upper
                        };
                    }
                }
            }
            Reduction::Doubleton(ref reduction) => reduction.undo(options, solution, basis),
            Reduction::ZeroCostSingleton(ref reduction) => reduction.undo(options, solution, basis),
            Reduction::FreeColumn(ref reduction) => reduction.undo(solution, basis),
            Reduction::FourierMotzkin(ref steps) => {
                for step in steps.iter().rev() {
                    step.lift(&mut solution.col_value, options.primal_feasibility_tolerance);
                }
            }
            Reduction::ImpliedEquation {
                row,
                at_lower,
                ref entries,
            } if solution.dual_valid => {
                let old = solution.row_dual[row];
                if (at_lower && old < 0.0) || (!at_lower && old > 0.0) {
                    solution.row_dual[row] = 0.0;
                    for &(col, value) in entries {
                        solution.col_dual[col] += value * old;
                    }
                }
            }
            Reduction::EqualityRowAddition {
                row,
                equation,
                scale,
            } if solution.dual_valid && solution.row_dual[row] != 0.0 => {
                solution.row_dual[equation] = f64::from(
                    HighsCDouble::from(scale) * solution.row_dual[row]
                        + solution.row_dual[equation],
                );
            }
            Reduction::EqualityRowAdditions {
                equation,
                ref targets,
            } if solution.dual_valid => {
                let mut dual = HighsCDouble::from(solution.row_dual[equation]);
                for &(row, scale) in targets {
                    dual += HighsCDouble::from(scale) * solution.row_dual[row];
                }
                solution.row_dual[equation] = f64::from(dual);
            }
            Reduction::DuplicateRow {
                row,
                duplicate,
                scale,
                lower,
                upper,
            } if solution.dual_valid => {
                let dual = solution.row_dual[row];
                let tol = options.dual_feasibility_tolerance;
                let status = if dual > tol {
                    Basis::Lower
                } else if dual < -tol {
                    Basis::Upper
                } else if basis.valid {
                    basis.row_status[row]
                } else {
                    Basis::Basic
                };
                let transfer =
                    (status == Basis::Lower && lower) || (status == Basis::Upper && upper);
                solution.row_dual[duplicate] = 0.0;
                if basis.valid {
                    if lower || upper {
                        basis.row_status[row] = status;
                    }
                    basis.row_status[duplicate] = Basis::Basic;
                }
                if transfer {
                    solution.row_dual[duplicate] = dual * scale;
                    solution.row_dual[row] = 0.0;
                    if basis.valid {
                        basis.row_status[row] = Basis::Basic;
                        basis.row_status[duplicate] = if (status == Basis::Upper) == (scale > 0.0) {
                            Basis::Upper
                        } else {
                            Basis::Lower
                        };
                    }
                }
            }
            Reduction::DuplicateColumn {
                col,
                duplicate,
                bounds,
                duplicate_bounds,
                scale,
                integer,
            } => {
                if solution.dual_valid {
                    solution.col_dual[duplicate] = solution.col_dual[col] * scale;
                }
                let merged = solution.col_value[col];
                let status = if basis.valid {
                    basis.col_status[col]
                } else {
                    Basis::Basic
                };
                let new_status = match status {
                    Basis::Lower | Basis::Upper => {
                        let upper = status == Basis::Upper;
                        let duplicate_upper = upper ^ (scale < 0.0);
                        solution.col_value[col] = bounds[usize::from(upper)];
                        solution.col_value[duplicate] =
                            duplicate_bounds[usize::from(duplicate_upper)];
                        if duplicate_upper {
                            Basis::Upper
                        } else {
                            Basis::Lower
                        }
                    }
                    Basis::Zero => {
                        solution.col_value[col] = 0.0;
                        solution.col_value[duplicate] = 0.0;
                        Basis::Zero
                    }
                    _ => {
                        let (value, at) = if bounds[0] != -INF {
                            (bounds[0], Basis::Lower)
                        } else if bounds[1] <= 0.0 {
                            (bounds[1], Basis::Upper)
                        } else {
                            (0.0, Basis::Zero)
                        };
                        let other = f64::from((HighsCDouble::from(merged) - value) / scale);
                        let clipped = other.clamp(duplicate_bounds[0], duplicate_bounds[1]);
                        let mip_tolerance = options.mip_feasibility_tolerance;
                        let clipped = if integer[1]
                            && clipped == other
                            && (other - other.round()).abs() > mip_tolerance
                        {
                            other.floor()
                        } else {
                            clipped
                        };
                        solution.col_value[duplicate] = clipped;
                        if other != clipped {
                            let mut value = merged - scale * clipped;
                            if integer[0] && !integer[1] {
                                value = if (other > duplicate_bounds[1]) == (scale > 0.0) {
                                    (value - mip_tolerance).ceil()
                                } else {
                                    (value + mip_tolerance).floor()
                                };
                                solution.col_value[duplicate] =
                                    f64::from((HighsCDouble::from(merged) - value) / scale);
                            }
                            solution.col_value[col] = value;
                            if clipped == duplicate_bounds[1] {
                                Basis::Upper
                            } else {
                                Basis::Lower
                            }
                        } else {
                            solution.col_value[col] = value;
                            if basis.valid {
                                basis.col_status[col] = at;
                            }
                            Basis::Basic
                        }
                    }
                };
                if basis.valid {
                    basis.col_status[duplicate] = new_status;
                }
            }
            Reduction::ForcingRow(ref reduction) => reduction.undo(solution, basis),
            Reduction::RedundantRow { row } if solution.dual_valid => {
                solution.row_dual[row] = 0.0;
                if basis.valid {
                    basis.row_status[row] = Basis::Basic;
                }
            }
            Reduction::SingletonRow {
                row,
                col,
                coef,
                lower,
                upper,
            } if solution.dual_valid => {
                let dual = solution.col_dual[col];
                let tol = options.dual_feasibility_tolerance;
                let status = if dual > tol {
                    Basis::Lower
                } else if dual < -tol {
                    Basis::Upper
                } else if basis.valid {
                    basis.col_status[col]
                } else {
                    Basis::Basic
                };
                if basis.valid {
                    basis.col_status[col] = status;
                }
                if (lower && status == Basis::Lower) || (upper && status == Basis::Upper) {
                    solution.row_dual[row] = dual / coef;
                    solution.col_dual[col] = 0.0;
                    if basis.valid {
                        basis.col_status[col] = Basis::Basic;
                        basis.row_status[row] = if (status == Basis::Lower) == (coef > 0.0) {
                            Basis::Lower
                        } else {
                            Basis::Upper
                        };
                    }
                } else {
                    solution.row_dual[row] = 0.0;
                    if basis.valid {
                        basis.row_status[row] = Basis::Basic;
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_row_undo_transfers_dual_to_the_tighter_side() {
        let lp = HighsLp {
            num_row_: 2,
            ..HighsLp::default()
        };
        let mut solution = HighsSolution {
            dual_valid: true,
            row_dual: vec![-3.0],
            ..HighsSolution::default()
        };
        let mut basis = HighsBasis {
            valid: true,
            row_status: vec![Basis::Upper],
            ..HighsBasis::default()
        };
        undo(
            &lp,
            &HighsOptions::default(),
            &[],
            &[0],
            &[Reduction::DuplicateRow {
                row: 0,
                duplicate: 1,
                scale: -2.0,
                lower: false,
                upper: true,
            }],
            &mut solution,
            &mut basis,
        );
        assert_eq!(solution.row_dual, [0.0, 6.0]);
        assert_eq!(basis.row_status, [Basis::Basic, Basis::Lower]);
    }
}
