//! Doubleton equality reduction and basis recovery from HiGHS
//! v1.16.1 HPresolve.cpp and HighsPostsolveStack.cpp (MIT).

use super::initial_sweep::{retain, rule_enabled, Reduction};
use crate::lp_data::hconst::{
    HighsBasisStatus as Basis, HighsVarType, K_PRESOLVE_RULE_DOUBLETON_EQUATION,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Debug)]
pub(crate) struct Doubleton {
    pub row: usize,
    pub subst: usize,
    pub stay: usize,
    pub subst_coef: f64,
    pub stay_coef: f64,
    pub rhs: f64,
    pub row_side: Option<Basis>,
    pub subst_cost: f64,
    pub lower_tightened: bool,
    pub upper_tightened: bool,
    pub subst_entries: Vec<(usize, f64)>,
}

impl Doubleton {
    pub(super) const ROWLESS: usize = usize::MAX;

    pub(super) fn undo(
        &self,
        options: &HighsOptions,
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
    ) {
        let Self {
            row,
            subst,
            stay,
            subst_coef,
            stay_coef,
            rhs,
            row_side,
            subst_cost,
            lower_tightened,
            upper_tightened,
            ref subst_entries,
        } = *self;
        solution.col_value[subst] = super::highs_postsolve_stack::undo_doubleton_primal(
            rhs, stay_coef, subst_coef, solution.col_value[stay],
        );
        if row == Self::ROWLESS || !solution.dual_valid {
            return;
        }

        let tolerance = options.dual_feasibility_tolerance;
        let stay_dual = solution.col_dual[stay];
        let status = if stay_dual > tolerance {
            Basis::Lower
        } else if stay_dual < -tolerance {
            Basis::Upper
        } else if basis.valid {
            basis.col_status[stay]
        } else {
            Basis::Basic
        };
        if basis.valid {
            basis.col_status[stay] = status;
        }
        let mut row_dual = HighsCDouble::default();
        solution.row_dual[row] = 0.0;
        for &(row, coefficient) in subst_entries {
            row_dual -= coefficient * solution.row_dual[row];
        }
        row_dual /= subst_coef;
        solution.col_dual[subst] = subst_cost;
        solution.col_dual[stay] += subst_cost * stay_coef / subst_coef;

        if (upper_tightened && status == Basis::Upper)
            || (lower_tightened && status == Basis::Lower)
        {
            let delta = solution.col_dual[stay] / stay_coef;
            solution.row_dual[row] = f64::from(row_dual + delta);
            solution.col_dual[stay] = 0.0;
            solution.col_dual[subst] =
                f64::from(HighsCDouble::from(solution.col_dual[subst]) - delta * subst_coef);
            if basis.valid {
                let same_sign = stay_coef.is_sign_negative() == subst_coef.is_sign_negative();
                basis.col_status[subst] = if (status == Basis::Upper) == same_sign {
                    Basis::Lower
                } else {
                    Basis::Upper
                };
                basis.col_status[stay] = Basis::Basic;
            }
        } else {
            let delta = solution.col_dual[subst] / subst_coef;
            solution.row_dual[row] = f64::from(row_dual + delta);
            solution.col_dual[subst] = 0.0;
            solution.col_dual[stay] =
                f64::from(HighsCDouble::from(solution.col_dual[stay]) - delta * stay_coef);
            if basis.valid {
                basis.col_status[subst] = Basis::Basic;
            }
        }
        if basis.valid {
            basis.row_status[row] = row_side.unwrap_or(if solution.row_dual[row] < 0.0 {
                Basis::Upper
            } else {
                Basis::Lower
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubleton_undo_recovers_duals_at_a_projected_lower_bound() {
        // For 2x - y = 10 and -3x + 2y, eliminating y gives x >= 5
        // and a reduced cost of 1. Check the duals before simplex cleanup.
        let reduction = Doubleton {
            row: 0,
            subst: 1,
            stay: 0,
            subst_coef: -1.0,
            stay_coef: 2.0,
            rhs: 10.0,
            row_side: None,
            subst_cost: 2.0,
            lower_tightened: true,
            upper_tightened: false,
            subst_entries: Vec::new(),
        };
        let mut solution = HighsSolution {
            value_valid: true,
            dual_valid: true,
            col_value: vec![5.0, 0.0],
            col_dual: vec![1.0, 0.0],
            row_dual: vec![0.0],
            ..HighsSolution::default()
        };
        let mut basis = HighsBasis {
            valid: true,
            col_status: vec![Basis::Lower, Basis::Nonbasic],
            row_status: vec![Basis::Nonbasic],
            ..HighsBasis::default()
        };
        reduction.undo(&HighsOptions::default(), &mut solution, &mut basis);
        assert_eq!(solution.col_value, [5.0, 0.0]);
        assert_eq!(solution.col_dual, [0.0, 0.5]);
        assert_eq!(solution.row_dual, [-1.5]);
        assert_eq!(basis.col_status, [Basis::Basic, Basis::Lower]);
        assert_eq!(basis.row_status, [Basis::Upper]);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Term {
    pub col: usize,
    pub value: f64,
    pub size: usize,
    pub lower: f64,
    pub upper: f64,
}

fn activity_bounds(row: &[Term]) -> [f64; 2] {
    let mut sums = [HighsCDouble::default(); 2];
    let mut infinite = [false; 2];
    for entry in row {
        let [lo, hi] = [entry.lower, entry.upper];
        let bounds = if entry.value > 0.0 {
            [lo, hi]
        } else {
            [hi, lo]
        };
        for s in 0..2 {
            if bounds[s].is_infinite() {
                infinite[s] = true;
            } else {
                sums[s] += HighsCDouble::from(bounds[s]) * entry.value;
            }
        }
    }
    [
        if infinite[0] {
            -INF
        } else {
            f64::from(sums[0] + 0.0)
        },
        if infinite[1] {
            INF
        } else {
            f64::from(sums[1] + 0.0)
        },
    ]
}

pub(super) struct Projection {
    pub subst: Term,
    pub stay: Term,
    pub offset: f64,
    pub scale: f64,
    pub rhs: f64,
    pub new_lower: f64,
    pub new_upper: f64,
    pub lower_tightened: bool,
    pub upper_tightened: bool,
}

/// The two terms in HPresolve's row-tree order. Degree and magnitude select the
/// substituted column, and the splay root breaks ties in column degree one.
pub(super) fn project(root: Term, child: Term, rhs: f64, tolerance: f64) -> Option<Projection> {
    let (subst, stay) = if prefer_continuous_root(root, child) {
        (root, child)
    } else {
        (child, root)
    };
    project_selected(subst, stay, rhs, tolerance, false)
        .filter(|plan| plan.new_lower <= plan.new_upper)
}

fn prefer_continuous_root(root: Term, child: Term) -> bool {
    let (a, b) = (root.value.abs(), child.value.abs());
    if root.size == 1 {
        true
    } else if child.size == 1 {
        false
    } else if root.size != child.size && a.max(b) <= 2.0 * a.min(b) {
        root.size < child.size
    } else {
        a > b
    }
}

pub(super) enum MipProjection {
    Substitute(Projection),
    Keep,
    Infeasible,
    Unsupported,
}

pub(super) fn project_mip(
    root: Term,
    child: Term,
    mut rhs: f64,
    integrality: &[HighsVarType],
    options: &HighsOptions,
) -> MipProjection {
    let small = options.small_matrix_value;
    let tolerance = options.mip_feasibility_tolerance;
    let integer = |term: Term| integrality[term.col] == HighsVarType::Integer;
    let root_first = match (integer(root), integer(child)) {
        (true, true) => {
            let (a, b) = (root.value.abs(), child.value.abs());
            if a < b - small {
                true
            } else if b < a - small {
                false
            } else {
                root.size < child.size
            }
        }
        (false, true) => true,
        (true, false) => false,
        (false, false) => prefer_continuous_root(root, child),
    };
    let (subst, mut stay) = if root_first {
        (root, child)
    } else {
        (child, root)
    };
    if integer(subst) && integer(stay) {
        let coefficient = (stay.value / subst.value).round() * subst.value;
        if (coefficient - stay.value).abs() > small {
            return MipProjection::Keep;
        }
        stay.value = coefficient;
        let rounded_rhs = (rhs / subst.value).round() * subst.value;
        if (rhs - rounded_rhs).abs() > tolerance {
            return MipProjection::Infeasible;
        }
        rhs = rounded_rhs;
    }
    let integral_stay = integrality[stay.col] != HighsVarType::Continuous;
    match project_selected(subst, stay, rhs, tolerance, integral_stay) {
        Some(plan) if plan.new_upper - plan.new_lower < -tolerance => MipProjection::Infeasible,
        Some(plan) => MipProjection::Substitute(plan),
        None => MipProjection::Unsupported,
    }
}

fn project_selected(
    subst: Term,
    stay: Term,
    rhs: f64,
    tolerance: f64,
    integral_stay: bool,
) -> Option<Projection> {
    let scale = -stay.value / subst.value;
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let offset = rhs / subst.value;
    let (lo, hi) = (subst.lower, subst.upper);
    let (lo, hi) = if subst.value.is_sign_negative() != stay.value.is_sign_negative() {
        (lo, hi)
    } else {
        (hi, lo)
    };
    let bound = |b, inf| {
        if f64::is_infinite(b) {
            inf
        } else {
            f64::from((HighsCDouble::from(rhs) - subst.value * b) / stay.value)
        }
    };
    let lo = bound(lo, -INF);
    let hi = bound(hi, INF);
    let lower_tightened = lo > stay.lower + tolerance;
    let upper_tightened = hi < stay.upper - tolerance;
    let new_lower = if !lower_tightened {
        stay.lower
    } else if integral_stay {
        (lo - tolerance).ceil()
    } else {
        lo
    };
    let new_upper = if !upper_tightened {
        stay.upper
    } else if integral_stay {
        (hi + tolerance).floor()
    } else {
        hi
    };
    if !offset.is_finite() {
        return None;
    }

    Some(Projection {
        subst,
        stay,
        offset,
        scale,
        rhs,
        new_lower,
        new_upper,
        lower_tightened,
        upper_tightened,
    })
}

/// The row pass for a collection of disjoint continuous doubleton
/// equalities. Each column has at most one entry, so the activity and splay
/// state of each later row is independent of every preceding reduction.
/// Use one pass over the matrix even when every equality is eliminated.
pub(super) fn disjoint_doubletons(
    lp: &mut HighsLp,
    options: &HighsOptions,
    columns: &mut Vec<HighsInt>,
    rows: &mut Vec<HighsInt>,
    stop_after: impl Fn(usize) -> bool,
) -> Option<Vec<Reduction>> {
    if options.presolve_mode == 1
        || !rule_enabled(options, K_PRESOLVE_RULE_DOUBLETON_EQUATION)
        || columns.len() < rows.len().saturating_mul(2)
    {
        return None;
    }
    let starts = &lp.a_matrix_.start_;
    if starts.windows(2).any(|p| p[1] - p[0] > 1) {
        return None;
    }
    let mut row_entries = vec![Vec::new(); rows.len()];
    for col in 0..columns.len() {
        let start = starts[col] as usize;
        if starts[col] != starts[col + 1] {
            let row = lp.a_matrix_.index_[start] as usize;
            row_entries[row].push(Term {
                col,
                value: lp.a_matrix_.value_[start],
                size: 1,
                lower: lp.col_lower_[col],
                upper: lp.col_upper_[col],
            });
        }
    }
    let mut plans = Vec::new();
    for (row, entries) in row_entries.iter().enumerate() {
        let rhs = lp.row_upper_[row];
        if !rhs.is_finite() || rhs != lp.row_lower_[row] {
            return None;
        }
        let [child, root] = entries.as_slice() else {
            return None;
        };
        let tol = options.primal_feasibility_tolerance;
        let [lo, hi] = activity_bounds(entries);
        if lo > rhs + tol || hi < rhs - tol || (lo >= rhs - tol && hi <= rhs + tol) {
            return None;
        }
        // CSC inserts the second column last, making it the row splay root.
        let plan = project(*root, *child, rhs, tol)?;
        plans.push(plan);
        if stop_after(plans.len()) {
            break;
        }
    }
    let num_removed = plans.len();
    let mut reductions = Vec::with_capacity(num_removed);
    let mut deleted_cols = vec![false; columns.len()];
    for (r, plan) in plans.into_iter().enumerate() {
        let (j, k) = (plan.subst.col, plan.stay.col);
        let subst_cost = lp.col_cost_[j];
        if subst_cost != 0.0 {
            lp.offset_ += subst_cost * plan.offset;
            lp.col_cost_[k] += plan.scale * subst_cost;
            if lp.col_cost_[k].abs() <= options.small_matrix_value {
                lp.col_cost_[k] = 0.0;
            }
        }
        lp.col_lower_[k] = plan.new_lower;
        lp.col_upper_[k] = plan.new_upper;
        deleted_cols[j] = true;
        reductions.push(Reduction::Doubleton(Doubleton {
            row: rows[r] as usize,
            subst: columns[j] as usize,
            stay: columns[k] as usize,
            subst_coef: plan.subst.value,
            stay_coef: plan.stay.value,
            rhs: lp.row_upper_[r],
            row_side: None,
            subst_cost,
            lower_tightened: plan.lower_tightened,
            upper_tightened: plan.upper_tightened,
            subst_entries: vec![(rows[r] as usize, plan.subst.value)],
        }));
    }

    let keep_columns: Vec<_> = (0..lp.num_col_)
        .filter(|&c| !deleted_cols[c as usize])
        .collect();
    let matrix = &mut lp.a_matrix_;
    let mut nnz = 0;
    for (dst, &col) in keep_columns.iter().enumerate() {
        let col = col as usize;
        let start = matrix.start_[col] as usize;
        let end = matrix.start_[col + 1] as usize;
        matrix.start_[dst] = nnz as HighsInt;
        if start != end {
            let row = matrix.index_[start] as usize;
            if row >= num_removed {
                matrix.index_[nnz] = (row - num_removed) as HighsInt;
                matrix.value_[nnz] = matrix.value_[start];
                nnz += 1;
            }
        }
    }
    matrix.start_[keep_columns.len()] = nnz as HighsInt;
    matrix.start_.truncate(keep_columns.len() + 1);
    matrix.index_.truncate(nnz);
    matrix.value_.truncate(nnz);
    matrix.num_col_ = keep_columns.len() as HighsInt;
    matrix.num_row_ = lp.num_row_ - num_removed as HighsInt;
    lp.num_col_ = matrix.num_col_;
    lp.num_row_ = matrix.num_row_;
    for a in [&mut lp.col_cost_, &mut lp.col_lower_, &mut lp.col_upper_] {
        retain(a, &keep_columns);
    }
    if !lp.col_names_.is_empty() {
        retain(&mut lp.col_names_, &keep_columns);
    }
    if lp.fme_obj_col_ >= 0 {
        lp.fme_obj_col_ = keep_columns
            .binary_search(&lp.fme_obj_col_)
            .map_or(-1, |c| c as HighsInt);
    }
    retain(columns, &keep_columns);
    rows.drain(..num_removed);
    lp.row_lower_.drain(..num_removed);
    lp.row_upper_.drain(..num_removed);
    if !lp.row_names_.is_empty() {
        lp.row_names_.drain(..num_removed);
    }
    Some(reductions)
}
