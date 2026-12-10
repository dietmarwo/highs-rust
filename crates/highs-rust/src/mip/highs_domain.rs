//! Bound history and row propagation from `highs/mip/HighsDomain.{h,cpp}`.
//! Paired bound and row updates preserve the domain state across rollback.

use crate::cxx::max;
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_INF, K_HIGHS_TINY};
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

use super::highs_domain_change::{HighsBoundType, HighsDomainChange};

fn u(i: HighsInt) -> usize {
    i as usize
}

/// A reason and its reference-space input index, as stored by HighsDomain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reason {
    pub kind: HighsInt,
    pub index: HighsInt,
}

impl Reason {
    pub const BRANCHING: HighsInt = -1;
    pub const UNKNOWN: HighsInt = -2;
    pub const MODEL_ROW_UPPER: HighsInt = -3;
    pub const MODEL_ROW_LOWER: HighsInt = -4;
    pub const CLIQUE_TABLE: HighsInt = -5;
    pub const CONFLICTING_BOUNDS: HighsInt = -6;
    pub const OBJECTIVE: HighsInt = -7;

    pub const fn branching() -> Self {
        Self {
            kind: Self::BRANCHING,
            index: 0,
        }
    }

    pub const fn unspecified() -> Self {
        Self {
            kind: Self::UNKNOWN,
            index: 0,
        }
    }

    pub const fn conflicting_bounds(pos: HighsInt) -> Self {
        Self {
            kind: Self::CONFLICTING_BOUNDS,
            index: pos,
        }
    }
}

/// Active bounds, model row activities, and rollback from `HighsDomain`.
pub struct BoundHistory<'a> {
    lower: Vec<f64>,
    upper: Vec<f64>,
    lower_pos: Vec<HighsInt>,
    upper_pos: Vec<HighsInt>,
    integrality: &'a [HighsVarType],
    feasibility_tolerance: f64,
    changes: Vec<HighsDomainChange>,
    reasons: Vec<Reason>,
    previous: Vec<(f64, HighsInt)>,
    branch_positions: Vec<HighsInt>,
    changed_cols: Vec<HighsInt>,
    changed_flags: Vec<bool>,
    infeasible_pos: Option<HighsInt>,
    infeasible_reason: Reason,
    model_rows: Option<ModelRows<'a>>,
}

impl<'a> BoundHistory<'a> {
    pub fn new(
        lower: Vec<f64>,
        upper: Vec<f64>,
        integrality: &'a [HighsVarType],
        feasibility_tolerance: f64,
    ) -> Self {
        let ncol = lower.len();
        assert_eq!(upper.len(), ncol);
        assert_eq!(integrality.len(), ncol);
        Self {
            lower,
            upper,
            lower_pos: vec![-1; ncol],
            upper_pos: vec![-1; ncol],
            integrality,
            feasibility_tolerance,
            changes: Vec::new(),
            reasons: Vec::new(),
            previous: Vec::new(),
            branch_positions: Vec::new(),
            changed_cols: Vec::with_capacity(ncol),
            changed_flags: vec![false; ncol],
            infeasible_pos: None,
            infeasible_reason: Reason::unspecified(),
            model_rows: None,
        }
    }

    pub fn with_model_rows(mut self, model: &'a HighsLp, epsilon: f64) -> Self {
        assert!(model.a_matrix_.is_colwise());
        assert_eq!(u(model.num_col_), self.lower.len());
        let mut matrix = HighsSparseMatrix::default();
        matrix.create_rowwise(&model.a_matrix_);
        let row_domain = RowDomain {
            lower: &self.lower,
            upper: &self.upper,
            integrality: self.integrality,
            feasibility_tolerance: self.feasibility_tolerance,
            epsilon,
        };
        let mut rows = ModelRows {
            model,
            matrix,
            epsilon,
            activity_min: Vec::with_capacity(u(model.num_row_)),
            activity_max: Vec::with_capacity(u(model.num_row_)),
            threshold: vec![0.0; u(model.num_row_)],
            propagate: Vec::with_capacity(u(model.num_row_)),
            flagged: vec![false; u(model.num_row_)],
        };
        for row in 0..u(model.num_row_) {
            let span = rows.row_range(row);
            let indices = &rows.matrix.index_[span.clone()];
            let values = &rows.matrix.value_[span];
            rows.activity_min
                .push(row_domain.compute_min_activity(indices, values));
            rows.activity_max
                .push(row_domain.compute_max_activity(indices, values));
            rows.recompute_capacity_threshold(row, &row_domain);
            if (rows.activity_min[row].num_infinite <= 1 && model.row_upper_[row] != K_HIGHS_INF)
                || (rows.activity_max[row].num_infinite <= 1
                    && model.row_lower_[row] != -K_HIGHS_INF)
            {
                rows.mark_propagate(row, self.feasibility_tolerance);
            }
        }
        self.model_rows = Some(rows);
        self
    }

    pub fn row_activities(&self, row: HighsInt) -> Option<(RowActivity, RowActivity)> {
        let rows = self.model_rows.as_ref()?;
        Some((rows.activity_min[u(row)], rows.activity_max[u(row)]))
    }

    pub fn infeasibility_reason(&self) -> Option<Reason> {
        self.infeasible_pos.map(|_| self.infeasible_reason)
    }

    pub fn bounds(&self) -> (&[f64], &[f64]) {
        (&self.lower, &self.upper)
    }

    pub fn changes(&self) -> &[HighsDomainChange] {
        &self.changes
    }

    pub fn reasons(&self) -> &[Reason] {
        &self.reasons
    }

    pub fn previous_bounds(&self) -> &[(f64, HighsInt)] {
        &self.previous
    }

    pub fn branching_positions(&self) -> &[HighsInt] {
        &self.branch_positions
    }

    pub fn changed_cols(&self) -> &[HighsInt] {
        &self.changed_cols
    }

    pub fn clear_changed_cols(&mut self, start: usize) {
        for &col in &self.changed_cols[start..] {
            self.changed_flags[u(col)] = false;
        }
        self.changed_cols.truncate(start);
    }

    pub fn remove_continuous_changed_cols(&mut self) {
        for &col in &self.changed_cols {
            self.changed_flags[u(col)] = self.integrality[u(col)] != HighsVarType::Continuous;
        }
        self.changed_cols.retain(|&col| self.changed_flags[u(col)]);
    }

    pub fn infeasible(&self) -> bool {
        self.infeasible_pos.is_some()
    }

    pub fn mark_infeasible(&mut self, reason: Reason) {
        self.infeasible_pos = Some(self.changes.len() as HighsInt);
        self.infeasible_reason = reason;
    }

    fn do_change_bound(&mut self, boundchg: HighsDomainChange) -> f64 {
        let col = u(boundchg.column);
        let bound = match boundchg.boundtype {
            HighsBoundType::Lower => &mut self.lower[col],
            HighsBoundType::Upper => &mut self.upper[col],
        };
        let old_bound = std::mem::replace(bound, boundchg.boundval);
        if old_bound != boundchg.boundval {
            if self.infeasible_pos.is_none() {
                if let Some(rows) = &mut self.model_rows {
                    let domain = RowDomain {
                        lower: &self.lower,
                        upper: &self.upper,
                        integrality: self.integrality,
                        feasibility_tolerance: self.feasibility_tolerance,
                        epsilon: rows.epsilon,
                    };
                    if let Some(reason) = rows.update_bound(boundchg, old_bound, &domain) {
                        self.mark_infeasible(reason);
                    }
                }
            }
            if !self.changed_flags[col] {
                self.changed_flags[col] = true;
                self.changed_cols.push(boundchg.column);
            }
        }
        old_bound
    }

    pub fn change_bound(&mut self, mut boundchg: HighsDomainChange, reason: Reason) {
        let col = u(boundchg.column);
        let integral = self.integrality[col] != HighsVarType::Continuous;
        let feastol = self.feasibility_tolerance;
        let len = self.changes.len() as HighsInt;
        let prev_pos;
        match boundchg.boundtype {
            HighsBoundType::Lower => {
                if integral {
                    boundchg.boundval = (boundchg.boundval - feastol).ceil();
                }
                if boundchg.boundval <= self.lower[col] {
                    if reason.kind != Reason::BRANCHING {
                        return;
                    }
                    boundchg.boundval = self.lower[col];
                }
                if boundchg.boundval > self.upper[col] {
                    if boundchg.boundval - self.upper[col] > feastol {
                        if !self.infeasible() {
                            self.mark_infeasible(Reason::conflicting_bounds(len));
                        }
                    } else {
                        boundchg.boundval = self.upper[col];
                        if boundchg.boundval == self.lower[col] {
                            return;
                        }
                    }
                }
                prev_pos = std::mem::replace(&mut self.lower_pos[col], len);
            }
            HighsBoundType::Upper => {
                if integral {
                    boundchg.boundval = (boundchg.boundval + feastol).floor();
                }
                if boundchg.boundval >= self.upper[col] {
                    if reason.kind != Reason::BRANCHING {
                        return;
                    }
                    boundchg.boundval = self.upper[col];
                }
                if boundchg.boundval < self.lower[col] {
                    if self.lower[col] - boundchg.boundval > feastol {
                        if !self.infeasible() {
                            self.mark_infeasible(Reason::conflicting_bounds(len));
                        }
                    } else {
                        boundchg.boundval = self.lower[col];
                        if boundchg.boundval == self.upper[col] {
                            return;
                        }
                    }
                }
                prev_pos = std::mem::replace(&mut self.upper_pos[col], len);
            }
        }

        if reason.kind == Reason::BRANCHING {
            self.branch_positions.push(len);
        }
        let old_bound = self.do_change_bound(boundchg);
        self.previous.push((old_bound, prev_pos));
        self.changes.push(boundchg);
        self.reasons.push(reason);
    }

    pub fn change_bound_with_cliques(
        &mut self,
        boundchg: HighsDomainChange,
        reason: Reason,
        cliques: &super::highs_clique_table::HighsCliqueTable,
    ) {
        self.change_bound_with_implications(boundchg, reason, cliques, None);
    }

    pub fn variable_type(&self, col: HighsInt) -> HighsVarType {
        self.integrality[u(col)]
    }

    pub fn is_binary(&self, col: HighsInt) -> bool {
        self.variable_type(col) != HighsVarType::Continuous
            && self.lower[u(col)] == 0.0
            && self.upper[u(col)] == 1.0
    }

    pub fn fixed_value(&self, col: HighsInt) -> Option<f64> {
        let lower = self.lower[u(col)];
        (lower == self.upper[u(col)]).then_some(lower)
    }

    pub fn fix_col_with_model_rows(
        &mut self,
        col: HighsInt,
        value: f64,
        cliques: &super::highs_clique_table::HighsCliqueTable,
        implications: Option<&super::highs_implications::HighsImplications>,
    ) {
        if self.lower[u(col)] < value {
            self.change_bound_with_implications(
                HighsDomainChange {
                    column: col,
                    boundtype: HighsBoundType::Lower,
                    boundval: value,
                },
                Reason::unspecified(),
                cliques,
                implications,
            );
            if !self.infeasible() {
                self.propagate_model_rows(cliques, implications);
            }
        }
        if !self.infeasible() && self.upper[u(col)] > value {
            self.change_bound_with_implications(
                HighsDomainChange {
                    column: col,
                    boundtype: HighsBoundType::Upper,
                    boundval: value,
                },
                Reason::unspecified(),
                cliques,
                implications,
            );
        }
    }

    pub fn feasibility_tolerance(&self) -> f64 {
        self.feasibility_tolerance
    }

    pub fn change_bound_with_implications(
        &mut self,
        boundchg: HighsDomainChange,
        reason: Reason,
        cliques: &super::highs_clique_table::HighsCliqueTable,
        implications: Option<&super::highs_implications::HighsImplications>,
    ) {
        let col = u(boundchg.column);
        let binary = self.is_binary(boundchg.column);
        self.change_bound(boundchg, reason);
        if binary && !self.infeasible() && self.lower[col] == self.upper[col] {
            let fixed = super::highs_clique_table::CliqueVar {
                col: boundchg.column,
                val: self.lower[col] > 0.5,
            };
            cliques.add_implications(self, fixed, implications);
            if !self.infeasible() {
                if let Some(implications) = implications {
                    implications.apply_implications(self, fixed, cliques);
                }
            }
        }
    }

    fn clear_infeasibility_at(&mut self, pos: HighsInt) {
        if self.infeasible_pos == Some(pos) {
            self.infeasible_pos = None;
            self.infeasible_reason = Reason::unspecified();
        }
    }

    fn restore_bound(&mut self, k: usize, to_global: bool) {
        let (old_bound, previous_pos) = self.previous[k];
        let boundchg = self.changes[k];
        match boundchg.boundtype {
            HighsBoundType::Lower => self.lower_pos[u(boundchg.column)] = previous_pos,
            HighsBoundType::Upper => self.upper_pos[u(boundchg.column)] = previous_pos,
        }
        if !to_global || old_bound != boundchg.boundval {
            self.do_change_bound(HighsDomainChange {
                boundval: old_bound,
                ..boundchg
            });
        }
        self.clear_infeasibility_at(k as HighsInt);
    }

    pub fn backtrack_to_global(&mut self) {
        self.clear_infeasibility_at(self.changes.len() as HighsInt);
        for k in (0..self.changes.len()).rev() {
            self.restore_bound(k, true);
        }
        self.infeasible_pos = None;
        self.infeasible_reason = Reason::unspecified();
        self.changes.clear();
        self.previous.clear();
        self.reasons.clear();
        self.branch_positions.clear();
    }

    pub fn backtrack(&mut self) -> Option<HighsDomainChange> {
        self.clear_infeasibility_at(self.changes.len() as HighsInt);
        let branch = self.branch_positions.pop();
        let k = branch.map_or(0, u);
        for pos in (k..self.changes.len()).rev() {
            self.restore_bound(pos, false);
        }
        self.infeasible_pos = None;
        self.infeasible_reason = Reason::unspecified();
        let decision = branch.map(|_| self.changes[k]);
        self.changes.truncate(k);
        self.previous.truncate(k);
        self.reasons.truncate(k);
        decision
    }

    /// One model-row round from HighsDomain::propagate. A solver runs it
    /// after the propagation scheduler admits a round. Generate the complete
    /// batch before applying its proposals, using upper then lower per row.
    pub fn propagate_model_rows_batch(
        &mut self,
        cliques: &super::highs_clique_table::HighsCliqueTable,
        implications: Option<&super::highs_implications::HighsImplications>,
    ) -> bool {
        let infeasible = self.infeasible();
        let Some(rows) = &mut self.model_rows else {
            return false;
        };
        let domain = RowDomain {
            lower: &self.lower,
            upper: &self.upper,
            integrality: self.integrality,
            feasibility_tolerance: self.feasibility_tolerance,
            epsilon: rows.epsilon,
        };
        if rows.propagate.is_empty() {
            return false;
        }
        let mut queue = std::mem::take(&mut rows.propagate);
        for &row in &queue {
            rows.flagged[row] = false;
        }
        if infeasible {
            queue.clear();
            rows.propagate = queue;
            return true;
        }

        let mut proposals = Vec::new();
        let mut scratch = Vec::new();
        for &row in &queue {
            let r = rows.row_range(row);
            let indices = &rows.matrix.index_[r.clone()];
            let values = &rows.matrix.value_[r];
            let tol = domain.feasibility_tolerance;
            let upper = !rows.is_upper_redundant(row, tol);
            let lower = !rows.is_lower_redundant(row, tol);
            if upper {
                rows.activity_min[row].finite.renormalize();
                domain.propagate_row_upper(
                    indices,
                    values,
                    rows.model.row_upper_[row],
                    rows.activity_min[row],
                    &mut scratch,
                );
                let reason = Reason {
                    kind: Reason::MODEL_ROW_UPPER,
                    index: row as HighsInt,
                };
                proposals.extend(scratch.iter().map(|&change| (change, reason)));
            }
            if lower {
                rows.activity_max[row].finite.renormalize();
                domain.propagate_row_lower(
                    indices,
                    values,
                    rows.model.row_lower_[row],
                    rows.activity_max[row],
                    &mut scratch,
                );
                let reason = Reason {
                    kind: Reason::MODEL_ROW_LOWER,
                    index: row as HighsInt,
                };
                proposals.extend(scratch.iter().map(|&change| (change, reason)));
            }
            if upper || lower {
                rows.recompute_capacity_threshold(row, &domain);
            }
        }
        queue.clear();
        rows.propagate = queue;
        for (change, reason) in proposals {
            self.change_bound_with_implications(change, reason, cliques, implications);
            if self.infeasible() {
                break;
            }
        }
        true
    }

    pub fn propagate_model_rows(
        &mut self,
        cliques: &super::highs_clique_table::HighsCliqueTable,
        implications: Option<&super::highs_implications::HighsImplications>,
    ) -> bool {
        let mut propagated = false;
        while self.propagate_model_rows_batch(cliques, implications) {
            propagated = true;
        }
        propagated
    }

    pub fn flip(&self, change: HighsDomainChange) -> HighsDomainChange {
        let integral = self.variable_type(change.column) != HighsVarType::Continuous;
        let (boundtype, boundval) = match change.boundtype {
            HighsBoundType::Lower => {
                let bound = change.boundval - self.feasibility_tolerance;
                (
                    HighsBoundType::Upper,
                    if integral { bound.floor() } else { bound },
                )
            }
            HighsBoundType::Upper => {
                let bound = change.boundval + self.feasibility_tolerance;
                (
                    HighsBoundType::Lower,
                    if integral { bound.ceil() } else { bound },
                )
            }
        };
        HighsDomainChange {
            boundtype,
            boundval,
            ..change
        }
    }

    pub fn walk_bound_chain(&self, mut pos: HighsInt, target: f64, dir: HighsInt) -> HighsInt {
        let dir = dir as f64;
        while pos != -1 && dir * self.previous[u(pos)].0 >= dir * target {
            pos = self.previous[u(pos)].1;
        }
        pos
    }

    pub fn bound_at(
        &self,
        boundtype: HighsBoundType,
        col: HighsInt,
        stackpos: HighsInt,
    ) -> (f64, HighsInt) {
        let (mut value, mut pos) = match boundtype {
            HighsBoundType::Lower => (self.lower[u(col)], self.lower_pos[u(col)]),
            HighsBoundType::Upper => (self.upper[u(col)], self.upper_pos[u(col)]),
        };
        while pos > stackpos || (pos != -1 && self.previous[u(pos)].0 == value) {
            (value, pos) = self.previous[u(pos)];
        }
        (value, pos)
    }
}

fn activity_contribution_min(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if ub == K_HIGHS_INF {
            return HighsCDouble::new(-K_HIGHS_INF);
        }
        coef * HighsCDouble::new(ub)
    } else {
        if lb == -K_HIGHS_INF {
            return HighsCDouble::new(-K_HIGHS_INF);
        }
        coef * HighsCDouble::new(lb)
    }
}

fn activity_contribution_max(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if lb == -K_HIGHS_INF {
            return HighsCDouble::new(K_HIGHS_INF);
        }
        coef * HighsCDouble::new(lb)
    } else {
        if ub == K_HIGHS_INF {
            return HighsCDouble::new(K_HIGHS_INF);
        }
        coef * HighsCDouble::new(ub)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RowActivity {
    pub finite: HighsCDouble,
    pub num_infinite: HighsInt,
}

/// The bounds for a single propagation pass, in current model coordinates.
/// Historical activities use the bounds immediately before infeasibility.
#[derive(Clone, Copy)]
pub struct RowDomain<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub integrality: &'a [HighsVarType],
    pub feasibility_tolerance: f64,
    pub epsilon: f64,
}

impl RowDomain<'_> {
    pub fn compute_min_activity(&self, indices: &[HighsInt], values: &[f64]) -> RowActivity {
        debug_assert_eq!(indices.len(), values.len());
        let mut finite = HighsCDouble::new(0.0);
        let mut num_infinite = 0;
        for (&col, &val) in indices.iter().zip(values) {
            let contrib = activity_contribution_min(val, self.lower[u(col)], self.upper[u(col)]);
            if contrib == -K_HIGHS_INF {
                num_infinite += 1;
            } else {
                finite += contrib;
            }
        }
        finite.renormalize();
        RowActivity {
            finite,
            num_infinite,
        }
    }

    pub fn compute_max_activity(&self, indices: &[HighsInt], values: &[f64]) -> RowActivity {
        debug_assert_eq!(indices.len(), values.len());
        let mut finite = HighsCDouble::new(0.0);
        let mut num_infinite = 0;
        for (&col, &val) in indices.iter().zip(values) {
            let contrib = activity_contribution_max(val, self.lower[u(col)], self.upper[u(col)]);
            if contrib == K_HIGHS_INF {
                num_infinite += 1;
            } else {
                finite += contrib;
            }
        }
        finite.renormalize();
        RowActivity {
            finite,
            num_infinite,
        }
    }

    pub fn adjusted_ub(&self, col: HighsInt, bound_val: HighsCDouble) -> (f64, bool) {
        let col = u(col);
        let feastol = self.feasibility_tolerance;
        let bound;
        let accept;
        if self.integrality[col] != HighsVarType::Continuous {
            bound = (bound_val + feastol).floor().to_f64();
            accept =
                bound < self.upper[col] && self.upper[col] - bound > 1000.0 * feastol * bound.abs();
        } else {
            bound = if (bound_val - self.lower[col]).abs() <= self.epsilon {
                self.lower[col]
            } else {
                bound_val.to_f64()
            };
            if self.upper[col] == K_HIGHS_INF {
                accept = true;
            } else if bound + 1000.0 * feastol < self.upper[col] {
                let mut relative_improve = self.upper[col] - bound;
                if self.lower[col] != -K_HIGHS_INF {
                    relative_improve /= self.upper[col] - self.lower[col];
                } else {
                    relative_improve /= max(self.upper[col].abs(), bound.abs());
                }
                accept = relative_improve >= 0.3;
            } else {
                accept = false;
            }
        }
        (bound, accept)
    }

    pub fn adjusted_lb(&self, col: HighsInt, bound_val: HighsCDouble) -> (f64, bool) {
        let col = u(col);
        let feastol = self.feasibility_tolerance;
        let bound;
        let accept;
        if self.integrality[col] != HighsVarType::Continuous {
            bound = (bound_val - feastol).ceil().to_f64();
            accept =
                bound > self.lower[col] && bound - self.lower[col] > 1000.0 * feastol * bound.abs();
        } else {
            bound = if (self.upper[col] - bound_val).abs() <= self.epsilon {
                self.upper[col]
            } else {
                bound_val.to_f64()
            };
            if self.lower[col] == -K_HIGHS_INF {
                accept = true;
            } else if bound - 1000.0 * feastol > self.lower[col] {
                let mut relative_improve = bound - self.lower[col];
                if self.upper[col] != K_HIGHS_INF {
                    relative_improve /= self.upper[col] - self.lower[col];
                } else {
                    relative_improve /= max(self.lower[col].abs(), bound.abs());
                }
                accept = relative_improve >= 0.3;
            } else {
                accept = false;
            }
        }
        (bound, accept)
    }

    pub fn propagate_row_upper(
        &self,
        indices: &[HighsInt],
        values: &[f64],
        row_upper: f64,
        min_activity: RowActivity,
        changes: &mut Vec<HighsDomainChange>,
    ) {
        changes.clear();
        debug_assert!(min_activity.finite.to_f64().is_finite());
        if min_activity.num_infinite > 1 {
            return;
        }
        debug_assert_eq!(indices.len(), values.len());
        for (&col, &coef) in indices.iter().zip(values) {
            let contribution =
                activity_contribution_min(coef, self.lower[u(col)], self.upper[u(col)]);
            let residual = if min_activity.num_infinite == 1 {
                if contribution != -K_HIGHS_INF {
                    continue;
                }
                min_activity.finite
            } else {
                min_activity.finite - contribution
            };
            let bound_val = (row_upper - residual) / coef;
            if bound_val.abs() * K_HIGHS_TINY > self.feasibility_tolerance {
                continue;
            }
            let (boundtype, (boundval, accept)) = if coef > 0.0 {
                (HighsBoundType::Upper, self.adjusted_ub(col, bound_val))
            } else {
                (HighsBoundType::Lower, self.adjusted_lb(col, bound_val))
            };
            if accept {
                changes.push(HighsDomainChange {
                    boundval,
                    column: col,
                    boundtype,
                });
            }
        }
    }

    pub fn propagate_row_lower(
        &self,
        indices: &[HighsInt],
        values: &[f64],
        row_lower: f64,
        max_activity: RowActivity,
        changes: &mut Vec<HighsDomainChange>,
    ) {
        changes.clear();
        debug_assert!(max_activity.finite.to_f64().is_finite());
        if max_activity.num_infinite > 1 {
            return;
        }
        debug_assert_eq!(indices.len(), values.len());
        for (&col, &coef) in indices.iter().zip(values) {
            let contribution =
                activity_contribution_max(coef, self.lower[u(col)], self.upper[u(col)]);
            let residual = if max_activity.num_infinite == 1 {
                if contribution != K_HIGHS_INF {
                    continue;
                }
                max_activity.finite
            } else {
                max_activity.finite - contribution
            };
            let bound_val = (row_lower - residual) / coef;
            if bound_val.abs() * K_HIGHS_TINY > self.feasibility_tolerance {
                continue;
            }
            let (boundtype, (boundval, accept)) = if coef < 0.0 {
                (HighsBoundType::Upper, self.adjusted_ub(col, bound_val))
            } else {
                (HighsBoundType::Lower, self.adjusted_lb(col, bound_val))
            };
            if accept {
                changes.push(HighsDomainChange {
                    boundval,
                    column: col,
                    boundtype,
                });
            }
        }
    }
}

fn compute_delta(
    coef: f64,
    old: f64,
    new: f64,
    inf: f64,
    num_infinite: &mut HighsInt,
) -> HighsCDouble {
    if old == inf {
        *num_infinite -= 1;
        HighsCDouble::new(new) * coef
    } else if new == inf {
        *num_infinite += 1;
        HighsCDouble::new(-old) * coef
    } else {
        (HighsCDouble::new(new) - HighsCDouble::new(old)) * coef
    }
}

fn bound_range(upper: f64, lower: f64, tol: f64, kind: HighsVarType) -> f64 {
    if lower <= -K_HIGHS_INF || upper >= K_HIGHS_INF {
        return K_HIGHS_INF;
    }
    let range = upper - lower;
    range
        - if kind == HighsVarType::Continuous {
            max(0.3 * range, 1000.0 * tol)
        } else {
            tol
        }
}

struct ModelRows<'a> {
    model: &'a HighsLp,
    matrix: HighsSparseMatrix,
    epsilon: f64,
    activity_min: Vec<RowActivity>,
    activity_max: Vec<RowActivity>,
    threshold: Vec<f64>,
    propagate: Vec<usize>,
    flagged: Vec<bool>,
}

impl ModelRows<'_> {
    fn row_range(&self, row: usize) -> std::ops::Range<usize> {
        u(self.matrix.start_[row])..u(self.matrix.start_[row + 1])
    }

    fn is_lower_redundant(&self, row: usize, tol: f64) -> bool {
        let lower = self.model.row_lower_[row];
        let min = self.activity_min[row];
        lower == -K_HIGHS_INF || (min.num_infinite == 0 && lower - min.finite <= tol)
    }

    fn is_upper_redundant(&self, row: usize, tol: f64) -> bool {
        let upper = self.model.row_upper_[row];
        let max = self.activity_max[row];
        upper == K_HIGHS_INF || (max.num_infinite == 0 && max.finite - upper <= tol)
    }

    fn mark_propagate(&mut self, row: usize, tol: f64) {
        if self.flagged[row] {
            return;
        }
        let max = self.activity_max[row];
        let min = self.activity_min[row];
        let threshold = self.threshold[row];
        let lower = !self.is_lower_redundant(row, tol)
            && (max.num_infinite == 1 || max.finite - self.model.row_lower_[row] <= threshold);
        let upper = !self.is_upper_redundant(row, tol)
            && (min.num_infinite == 1 || self.model.row_upper_[row] - min.finite <= threshold);
        if lower || upper {
            self.propagate.push(row);
            self.flagged[row] = true;
        }
    }

    fn recompute_capacity_threshold(&mut self, row: usize, domain: &RowDomain<'_>) {
        self.threshold[row] = -domain.feasibility_tolerance;
        for pos in self.row_range(row) {
            let col = u(self.matrix.index_[pos]);
            self.update_threshold(row, col, self.matrix.value_[pos], domain);
        }
    }

    fn update_threshold(&mut self, row: usize, col: usize, coef: f64, domain: &RowDomain<'_>) {
        let (lo, hi) = (domain.lower[col], domain.upper[col]);
        if lo != hi {
            let tol = domain.feasibility_tolerance;
            let threshold = coef.abs() * bound_range(hi, lo, tol, domain.integrality[col]);
            self.threshold[row] = max(max(self.threshold[row], threshold), tol);
        }
    }

    /// The columnwise activities are updated in order. If a row already
    /// proves infeasibility, undo that prefix before recording its reason.
    fn update_bound(
        &mut self,
        change: HighsDomainChange,
        old: f64,
        domain: &RowDomain<'_>,
    ) -> Option<Reason> {
        let col = u(change.column);
        let new = change.boundval;
        let lower_change = change.boundtype == HighsBoundType::Lower;
        let inf = if lower_change {
            -K_HIGHS_INF
        } else {
            K_HIGHS_INF
        };
        let matrix = &self.model.a_matrix_;
        let start = u(matrix.start_[col]);
        let tol = domain.feasibility_tolerance;
        for pos in start..u(matrix.start_[col + 1]) {
            let row = u(matrix.index_[pos]);
            let coef = matrix.value_[pos];
            let is_min = (coef > 0.0) == lower_change;
            let activity = if is_min {
                &mut self.activity_min[row]
            } else {
                &mut self.activity_max[row]
            };
            let delta = compute_delta(coef, old, new, inf, &mut activity.num_infinite);
            activity.finite += delta;
            if (is_min && delta <= 0.0) || (!is_min && delta >= 0.0) {
                self.update_threshold(row, col, coef, domain);
                continue;
            }

            let side = if is_min {
                self.model.row_upper_[row]
            } else {
                self.model.row_lower_[row]
            };
            let infinite = if is_min { K_HIGHS_INF } else { -K_HIGHS_INF };
            let infeasible = side != infinite
                && activity.num_infinite == 0
                && if is_min {
                    activity.finite - side > tol
                } else {
                    side - activity.finite > tol
                };
            if infeasible {
                for j in start..=pos {
                    let row = u(matrix.index_[j]);
                    let coef = matrix.value_[j];
                    let activity = if (coef > 0.0) == lower_change {
                        &mut self.activity_min[row]
                    } else {
                        &mut self.activity_max[row]
                    };
                    activity.finite +=
                        compute_delta(coef, new, old, inf, &mut activity.num_infinite);
                }
                let kind = if is_min {
                    Reason::MODEL_ROW_UPPER
                } else {
                    Reason::MODEL_ROW_LOWER
                };
                return Some(Reason {
                    kind,
                    index: row as HighsInt,
                });
            }
            if side != infinite && activity.num_infinite <= 1 {
                self.mark_propagate(row, tol);
            }
        }
        None
    }
}
