//! Initial HPresolve passes and the changed-row prefix for continuous LPs.
//! HiGHS v1.16.1, HPresolve.cpp and HighsPostsolveStack.cpp (MIT).

use super::doubleton::{project, project_mip, Doubleton, MipProjection, Term};
use super::h_presolve::{presolve_light, presolve_needs_dual};
use super::initial_sweep::{
    empty_col, retain, rule_enabled, singleton_bounds_with_integrality, Reduction,
};
use super::matrix::PresolveMatrix;
use super::substitution::{FreeColumn, ZeroCostSingleton};
use crate::lp_data::hconst::{
    HighsBasisStatus as Basis, HighsPresolveStatus as Status, K_HIGHS_TINY,
    K_PRESOLVE_MODE_INITIAL_SWEEP, K_PRESOLVE_RULE_COL_STUFFING, K_PRESOLVE_RULE_DOMINATED_COL,
    K_PRESOLVE_RULE_DOUBLETON_EQUATION, K_PRESOLVE_RULE_DUAL_FIXING, K_PRESOLVE_RULE_EMPTY_COL,
    K_PRESOLVE_RULE_EMPTY_ROW, K_PRESOLVE_RULE_FIXED_COL, K_PRESOLVE_RULE_FORCING_ROW,
    K_PRESOLVE_RULE_REDUNDANT_ROW, K_PRESOLVE_RULE_SINGLETON_ROW,
};
use crate::lp_data::hconst::{
    HighsVarType, K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION, K_PRESOLVE_RULE_ZERO_COST_SINGLETON,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::{may_require_basis_postsolve, HighsOptions};
use crate::lp_data::hstruct::{HighsBasis, HighsPresolveRuleLog, HighsSolution};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_linear_sum_bounds::{BoundArrays, HighsLinearSumBounds};
use crate::util::highs_matrix_slice::SliceNonzero;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use std::borrow::Cow;
use std::collections::{BTreeSet, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};

mod aggregator;
mod columns;
pub(super) mod fourier_motzkin;
mod late;
mod mip_columns;
mod mip_dominance;
mod mip_probing;
mod mip_rows;
mod mip_strengthen;
mod sparsify;
mod variable_bounds;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Debug)]
pub(crate) struct ForcingRow {
    pub(super) row: usize,
    upper: bool,
    entries: Vec<(usize, f64)>,
}

impl ForcingRow {
    pub(super) fn undo(&self, solution: &mut HighsSolution, basis: &mut HighsBasis) {
        if !solution.dual_valid {
            return;
        }
        let direction = if self.upper { 1.0 } else { -1.0 };
        let mut delta = 0.0;
        let mut basic = None;
        for &(col, value) in &self.entries {
            let dual = solution.col_dual[col] - value * delta;
            if direction * dual * value < 0.0 {
                delta = solution.col_dual[col] / value;
                basic = Some(col);
            }
        }
        if let Some(col) = basic {
            solution.row_dual[self.row] += delta;
            for &(col, value) in &self.entries {
                solution.col_dual[col] =
                    f64::from(solution.col_dual[col] - HighsCDouble::from(delta) * value);
            }
            solution.col_dual[col] = 0.0;
            if basis.valid {
                basis.row_status[self.row] = if self.upper {
                    Basis::Upper
                } else {
                    Basis::Lower
                };
                basis.col_status[col] = Basis::Basic;
            }
        }
    }
}

/// Run the supported initial and changed-row passes to a stop boundary or
/// terminal result. Implied bounds change row activities without tightening
/// the exported column bounds.
pub(super) fn initial_rows(
    lp: &mut HighsLp,
    options: &HighsOptions,
    columns: &mut Vec<HighsInt>,
    rows: &mut Vec<HighsInt>,
    reductions: &mut Vec<Reduction>,
    log: &mut [HighsPresolveRuleLog],
    stop: impl Fn(usize) -> bool,
    report: impl FnMut(HighsInt, HighsInt, HighsInt, bool),
) -> Option<(Status, Option<HighsLp>)> {
    if columns.is_empty() {
        return None;
    }
    let mut scan = RowScan::new(lp, columns, rows, options, log);
    let stopped = |n| stop(reductions.len() + n);
    let result = scan.run(&stopped, report);
    match result {
        Visit::Continue | Visit::Stopped => {
            Some(scan.finish().apply(lp, columns, rows, reductions, log))
        }
        Visit::Infeasible | Visit::Unbounded => {
            let status = if result == Visit::Infeasible {
                Status::Infeasible
            } else {
                Status::UnboundedOrInfeasible
            };
            if let Some(compacted) = scan.finish_after_failure(log, reductions) {
                *lp = compacted;
            }
            Some((status, None))
        }
        Visit::Unsupported => None,
    }
}

/// Supported prefix of HPresolve::initialRowAndColPresolve for a MIP.
/// Stop at the first missing MIP-specific pass, keeping that model outside
/// the admitted path until the pass is available.
pub(super) fn initial_mip_rows(
    lp: &mut HighsLp,
    options: &HighsOptions,
    columns: &mut Vec<HighsInt>,
    rows: &mut Vec<HighsInt>,
    reductions: &mut Vec<Reduction>,
    log: &mut [HighsPresolveRuleLog],
    stop: impl Fn(usize) -> bool,
    time_limit_reached: impl Fn() -> bool,
    report: impl FnMut(HighsInt, HighsInt, HighsInt, bool),
    inference: Option<&mut Option<crate::mip::highs_mip_solver_data::PresolvedInference>>,
    subproblem: bool,
) -> Status {
    let mut scan = RowScan::new(lp, columns, rows, options, log);
    scan.subproblem = subproblem;
    scan.probing_time_limit_reached = Some(&time_limit_reached);
    match scan.run_mip_prefix(&stop, report) {
        Visit::Unsupported => Status::NullError,
        Visit::Infeasible => Status::Infeasible,
        Visit::Unbounded => Status::UnboundedOrInfeasible,
        result @ (Visit::Continue | Visit::Stopped) => {
            let graph = inference.is_some().then(|| scan.probing_state.take()).flatten();
            let valid = graph.as_ref().map(|graph| graph.clique_columns(scan.columns, &scan.reductions));
            let mut status = scan.finish().apply(lp, columns, rows, reductions, log).0;
            if result == Visit::Continue && lp.num_col_ != 0 {
                super::mip_scaling::scale_mip(lp, columns, reductions, options.small_matrix_value);
                if !reductions.is_empty() {
                    status = Status::Reduced;
                }
            }
            if let (Some(graph), Some(valid), Some(inference)) = (graph, valid, inference) {
                *inference = Some(graph.into_presolved_inference(lp, columns, rows, &valid, options.mip_feasibility_tolerance));
            }
            status
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visit {
    Continue,
    Stopped,
    Infeasible,
    Unbounded,
    Unsupported,
}

struct RowScan<'a> {
    input: &'a HighsLp,
    columns: &'a [HighsInt],
    rows: Cow<'a, [HighsInt]>,
    options: &'a HighsOptions,
    mip: bool,
    subproblem: bool,
    matrix: PresolveMatrix,
    row_sizes: Vec<usize>,
    var_bound_row_version: Vec<usize>,
    pending_variable_bounds: Vec<variable_bounds::PendingVariableBound>,
    col_sizes: Vec<usize>,
    deleted_rows: Vec<bool>,
    deleted_cols: Vec<bool>,
    singleton_rows: VecDeque<usize>,
    changed_rows: Vec<usize>,
    row_in_queue: Vec<bool>,
    singleton_cols: Vec<usize>,
    changed_cols: Vec<usize>,
    col_in_queue: Vec<bool>,
    opportunities: Vec<(usize, usize)>,
    single_equation_checked: Vec<bool>,
    dual: ImpliedColumns,
    row_dual_lower: Vec<f64>,
    row_dual_upper: Vec<f64>,
    equations: BTreeSet<(usize, usize)>,
    equation_sizes: Vec<Option<usize>>,
    bounds: HighsLinearSumBounds,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    col_cost: Vec<f64>,
    integrality: Vec<HighsVarType>,
    implied: ImpliedColumns,
    offset: f64,
    reductions: Vec<Reduction>,
    log: Vec<HighsPresolveRuleLog>,
    removed_rows: HighsInt,
    removed_cols: HighsInt,
    row_index: Vec<HighsInt>,
    col_index: Vec<HighsInt>,
    row_extent: HighsInt,
    col_extent: HighsInt,
    compacted_matrix: Option<HighsSparseMatrix>,
    probing_state: Option<mip_probing::ProbingState>,
    probing_work: mip_probing::ProbingWork,
    probing_time_limit_reached: Option<&'a dyn Fn() -> bool>,
}

impl<'a> RowScan<'a> {
    fn new(
        input: &'a HighsLp,
        columns: &'a [HighsInt],
        rows: &'a [HighsInt],
        options: &'a HighsOptions,
        log: &[HighsPresolveRuleLog],
    ) -> Self {
        let matrix = &input.a_matrix_;
        let mut scan = Self {
            input,
            columns,
            rows: Cow::Borrowed(rows),
            options,
            mip: input.is_mip(),
            subproblem: false,
            matrix: PresolveMatrix::new(input),
            row_sizes: vec![0; rows.len()],
            var_bound_row_version: vec![0; rows.len()],
            pending_variable_bounds: Vec::new(),
            col_sizes: vec![0; columns.len()],
            deleted_rows: vec![false; rows.len()],
            deleted_cols: vec![false; columns.len()],
            singleton_rows: VecDeque::new(),
            changed_rows: Vec::new(),
            row_in_queue: vec![true; rows.len()],
            singleton_cols: Vec::new(),
            changed_cols: Vec::new(),
            col_in_queue: vec![true; columns.len()],
            opportunities: Vec::new(),
            single_equation_checked: vec![false; rows.len()],
            dual: ImpliedColumns::new(rows.len(), columns.len()),
            row_dual_lower: input
                .row_upper_
                .iter()
                .map(|&upper| if upper == INF { 0.0 } else { -INF })
                .collect(),
            row_dual_upper: input
                .row_lower_
                .iter()
                .map(|&lower| if lower == -INF { 0.0 } else { INF })
                .collect(),
            equations: BTreeSet::new(),
            equation_sizes: vec![None; rows.len()],
            bounds: HighsLinearSumBounds::default(),
            row_lower: input.row_lower_.clone(),
            row_upper: input.row_upper_.clone(),
            col_lower: input.col_lower_.clone(),
            col_upper: input.col_upper_.clone(),
            col_cost: input.col_cost_.clone(),
            integrality: input.integrality_.clone(),
            implied: ImpliedColumns::new(columns.len(), rows.len()),
            offset: input.offset_,
            reductions: Vec::new(),
            log: log.to_vec(),
            removed_rows: 0,
            removed_cols: 0,
            row_index: (0..input.num_row_).collect(),
            col_index: (0..input.num_col_).collect(),
            row_extent: input.num_row_,
            col_extent: input.num_col_,
            compacted_matrix: None,
            probing_state: None,
            probing_work: mip_probing::ProbingWork::new(columns.len()),
            probing_time_limit_reached: None,
        };
        scan.bounds.set_num_sums(input.num_row_);
        for col in 0..columns.len() {
            let range = matrix.start_[col] as usize..matrix.start_[col + 1] as usize;
            scan.col_sizes[col] = range.len();
            for slot in range {
                let row = matrix.index_[slot];
                scan.row_sizes[row as usize] += 1;
                scan.update_sum(col, slot, SumUpdate::Add);
            }
        }
        for row in 0..rows.len() {
            if scan.dual_side(row).is_some() {
                for entry in scan.matrix.row_preorder(row) {
                    let col = entry.index as usize;
                    if scan.is_implied_free(col) {
                        scan.opportunities.push((row, col));
                    }
                }
            }
            if scan.row_lower[row] == scan.row_upper[row] {
                let size = scan.row_sizes[row];
                scan.equations.insert((size, row));
                scan.equation_sizes[row] = Some(size);
            }
        }
        scan
    }

    fn primal_tolerance(&self) -> f64 {
        if self.mip {
            self.options.mip_feasibility_tolerance
        } else {
            self.options.primal_feasibility_tolerance
        }
    }

    fn run_mip_prefix(
        &mut self,
        stop: &impl Fn(usize) -> bool,
        mut report: impl FnMut(HighsInt, HighsInt, HighsInt, bool),
    ) -> Visit {
        for row in 0..self.rows.len() {
            if !self.deleted_rows[row] {
                let result = self.visit(row, stop, true);
                if result != Visit::Continue {
                    return result;
                }
                self.row_in_queue[row] = self.deleted_rows[row];
            }
        }
        let rules = ColumnRules::for_mip(self.options);
        for col in 0..self.columns.len() {
            if !self.deleted_cols[col] {
                let result = self.visit_column(col, &rules, stop);
                if result != Visit::Continue {
                    return result;
                }
                self.col_in_queue[col] = self.deleted_cols[col];
            }
        }
        let result = self.check(stop);
        if result != Visit::Continue {
            return result;
        }
        let (rows, cols) = self.live_size();
        report(rows, cols, self.col_sizes.iter().sum::<usize>() as HighsInt, false);
        // The main loop reports as for an LP, and so does the end of
        // HPresolve::presolve when the model is not empty.
        let result = self.main_loop(&rules, stop, &mut report);
        if result == Visit::Continue {
            let (rows, cols) = self.live_size();
            if rows != 0 || cols != 0 {
                report(rows, cols, self.col_sizes.iter().sum::<usize>() as HighsInt, true);
            }
        }
        result
    }

    fn run(
        &mut self,
        stop: &impl Fn(usize) -> bool,
        mut report: impl FnMut(HighsInt, HighsInt, HighsInt, bool),
    ) -> Visit {
        if self.options.presolve_rule_test != 0 {
            return self.rule_test(stop);
        }
        for row in 0..self.rows.len() {
            if self.deleted_rows[row] {
                continue;
            }
            let result = self.visit(row, stop, true);
            if result != Visit::Continue {
                return result;
            }
            self.row_in_queue[row] = self.deleted_rows[row];
        }
        // The driver can already finish the initial empty-column pass.
        if self.removed_rows as usize == self.rows.len() {
            return Visit::Continue;
        }
        let rules = ColumnRules::new(self.options);
        for col in 0..self.columns.len() {
            if self.deleted_cols[col] {
                continue;
            }
            let result = self.visit_column(col, &rules, stop);
            if result != Visit::Continue {
                return result;
            }
            self.col_in_queue[col] = self.deleted_cols[col];
        }
        if self.check(stop) == Visit::Stopped {
            return Visit::Stopped;
        }

        let result = self.main_loop(&rules, stop, &mut report);
        if result == Visit::Continue {
            let (rows, cols) = self.live_size();
            if rows != 0 || cols != 0 {
                report(
                    rows,
                    cols,
                    self.col_sizes.iter().sum::<usize>() as HighsInt,
                    true,
                );
            }
        }
        result
    }

    fn fast_loop(&mut self, rules: &ColumnRules, stop: &impl Fn(usize) -> bool) -> Visit {
        loop {
            let (rows_before, cols_before) = (
                self.rows.len() as HighsInt - self.removed_rows,
                self.input.num_col_ - self.removed_cols,
            );
            let (old_rows, old_cols) = (self.removed_rows, self.removed_cols);
            let result = self.drain_singletons(stop, true);
            if result != Visit::Continue {
                return result;
            }
            for row in std::mem::take(&mut self.changed_rows) {
                if self.deleted_rows[row] {
                    continue;
                }
                let result = self.visit(row, stop, true);
                if result != Visit::Continue {
                    return result;
                }
                self.row_in_queue[row] = self.deleted_rows[row];
            }
            let result = self.visit_small_equations(stop);
            if result != Visit::Continue {
                return result;
            }
            let mut cursor = 0;
            while let Some(&col) = self.singleton_cols.get(cursor) {
                cursor += 1;
                if self.deleted_cols[col] {
                    continue;
                }
                let result = self.visit_column(col, rules, stop);
                if result != Visit::Continue {
                    return result;
                }
            }
            self.singleton_cols
                .retain(|&col| !self.deleted_cols[col] && self.col_sizes[col] <= 1);
            for col in std::mem::take(&mut self.changed_cols) {
                if self.deleted_cols[col] {
                    continue;
                }
                let result = self.visit_column(col, rules, stop);
                if result != Visit::Continue {
                    return result;
                }
                self.col_in_queue[col] = self.deleted_cols[col];
            }
            let rows = f64::from(100) * (self.removed_rows - old_rows) as f64 / rows_before as f64;
            let cols = f64::from(100) * (self.removed_cols - old_cols) as f64 / cols_before as f64;
            if !(crate::cxx::max(rows, cols) > 0.01) {
                return Visit::Continue;
            }
        }
    }

    fn visit_small_equations(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        self.visit_small_equations_logged(stop, true)
    }

    fn visit_small_equations_logged(&mut self, stop: &impl Fn(usize) -> bool, log: bool) -> Visit {
        let mut next = self.equations.first().copied();
        while let Some(key @ (size, row)) = next {
            if size > 2 {
                break;
            }
            let result = self.visit(row, stop, log);
            if result != Visit::Continue {
                return result;
            }
            next = if self.deleted_rows[row] {
                self.equations.first().copied()
            } else {
                self.equations
                    .range((Excluded(key), Unbounded))
                    .next()
                    .copied()
            };
        }
        Visit::Continue
    }

    fn rekey_equation(&mut self, row: usize) {
        if let Some(old_size) = self.equation_sizes[row] {
            let size = self.row_sizes[row];
            if size != old_size && self.row_lower[row] == self.row_upper[row] {
                self.equations.remove(&(old_size, row));
                self.equations.insert((size, row));
                self.equation_sizes[row] = Some(size);
            }
        }
    }

    fn visit(&mut self, row: usize, stop: &impl Fn(usize) -> bool, log: bool) -> Visit {
        let tol = self.primal_tolerance();
        let (lo, hi) = (self.row_lower[row], self.row_upper[row]);
        let mut lower = self.bounds.get_sum_lower(row as HighsInt, 0.0);
        let mut upper = self.bounds.get_sum_upper(row as HighsInt, 0.0);
        if lower > hi + tol || upper < lo - tol {
            return Visit::Infeasible;
        }
        let dual_tol = self.options.dual_feasibility_tolerance;
        if (lo == -INF && self.dual.lower[row] > dual_tol)
            || (hi == INF && self.dual.upper[row] < -dual_tol)
        {
            return Visit::Unbounded;
        }
        if self.mip && self.row_sizes[row] > 1 && (lower < lo - tol || upper > hi + tol) {
            let result = self.fix_mip_unit_range_columns(row);
            if result != Visit::Continue {
                return result;
            }
            lower = self.bounds.get_sum_lower(row as HighsInt, 0.0);
            upper = self.bounds.get_sum_upper(row as HighsInt, 0.0);
        }
        let before = (self.removed_rows, self.removed_cols);
        let rule;
        let result;
        if self.row_sizes[row] == 1 {
            rule = K_PRESOLVE_RULE_SINGLETON_ROW;
            result = self.singleton(row, stop);
        } else if lower >= lo - tol && upper <= hi + tol {
            rule = if self.row_sizes[row] == 0 {
                K_PRESOLVE_RULE_EMPTY_ROW
            } else {
                K_PRESOLVE_RULE_REDUNDANT_ROW
            };
            self.remove_row(row);
            self.reductions.push(Reduction::RedundantRow {
                row: self.rows[row] as usize,
            });
            result = self.check(stop);
        } else if self.mip {
            return self.visit_mip_row(row, stop, log);
        } else {
            if lo != hi {
                if self.dual.lower[row] > dual_tol {
                    self.make_implied_equation(row, true);
                } else if self.dual.upper[row] < -dual_tol {
                    self.make_implied_equation(row, false);
                }
            }
            let sweep_only =
                self.options.presolve_mode == HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP);
            if !sweep_only
                && self.row_sizes[row] == 2
                && self.row_lower[row] == self.row_upper[row]
                && rule_enabled(self.options, K_PRESOLVE_RULE_DOUBLETON_EQUATION)
            {
                let side = (lo != hi).then_some(if hi == INF {
                    Basis::Lower
                } else {
                    Basis::Upper
                });
                return self.doubleton(row, side, stop, log);
            }
            let forcing = if !sweep_only && rule_enabled(self.options, K_PRESOLVE_RULE_FORCING_ROW)
            {
                self.forcing_side(row)
            } else {
                None
            };
            if let Some(upper_side) = forcing {
                rule = K_PRESOLVE_RULE_FORCING_ROW;
                result = self.force(row, upper_side, stop);
            } else {
                let result = self.propagate_row(row);
                if result != Visit::Continue {
                    return result;
                }
                return self.check(stop);
            }
        }
        if log && self.options.presolve_rule_logging {
            let entry = &mut self.log[rule as usize];
            entry.call += 1;
            entry.row_removed += self.removed_rows - before.0;
            entry.col_removed += self.removed_cols - before.1;
        }
        result
    }

    fn fix_mip_unit_range_columns(&mut self, row: usize) -> Visit {
        let terms: Vec<_> = self.matrix.row_preorder(row).map(|a| (a.index as usize, a.value)).collect();
        let tol = self.primal_tolerance();
        for (col, coef) in terms {
            if self.integrality[col] == HighsVarType::Continuous {
                continue;
            }
            if self.col_upper[col] != self.col_lower[col] + 1.0 {
                continue;
            }
            for direction in [1.0, -1.0] {
                let offset = coef.abs() * (HighsCDouble::new(self.col_upper[col]) - HighsCDouble::new(self.col_lower[col]));
                let (activity, bound) = if direction > 0.0 {
                    (self.bounds.get_sum_upper_orig(row as HighsInt, -offset), self.row_lower[row])
                } else {
                    (self.bounds.get_sum_lower_orig(row as HighsInt, offset), self.row_upper[row])
                };
                if direction * activity >= direction * bound - tol {
                    continue;
                }
                let update = if direction * coef > 0.0 {
                    let new = (self.col_lower[col] + 1.0 - tol).ceil();
                    if new == self.col_lower[col] {
                        continue;
                    }
                    SumUpdate::Lower(std::mem::replace(&mut self.col_lower[col], new))
                } else {
                    let new = (self.col_upper[col] - 1.0 + tol).floor();
                    if new == self.col_upper[col] {
                        continue;
                    }
                    SumUpdate::Upper(std::mem::replace(&mut self.col_upper[col], new))
                };
                if self.col_upper[col] - self.col_lower[col] < -tol {
                    return Visit::Infeasible;
                }
                self.update_changed_bound(col, update);
            }
        }
        Visit::Continue
    }

    fn check(&self, stop: &impl Fn(usize) -> bool) -> Visit {
        if stop(self.reductions.len()) {
            Visit::Stopped
        } else {
            Visit::Continue
        }
    }

    fn doubleton(
        &mut self,
        row: usize,
        row_side: Option<Basis>,
        stop: &impl Fn(usize) -> bool,
        log: bool,
    ) -> Visit {
        let rhs = self.row_upper[row];
        let to_term = |entry: SliceNonzero| {
            let col = entry.index as usize;
            Term {
                col,
                value: entry.value,
                size: self.col_sizes[col],
                lower: self.col_lower[col],
                upper: self.col_upper[col],
            }
        };
        let mut entries = self.matrix.row_preorder(row).map(to_term);
        let root = entries.next().expect("doubleton splay root");
        let child = entries.next().expect("doubleton splay child");
        let plan = if self.mip {
            match project_mip(root, child, rhs, &self.integrality, self.options) {
                MipProjection::Substitute(plan) => plan,
                MipProjection::Infeasible => return Visit::Infeasible,
                MipProjection::Keep => return Visit::Continue,
                MipProjection::Unsupported => return Visit::Unsupported,
            }
        } else {
            let Some(plan) = project(root, child, rhs, self.primal_tolerance()) else {
                return Visit::Unsupported;
            };
            plan
        };
        let (subst, stay) = (plan.subst.col, plan.stay.col);
        if self.mip {
            let result = self.clique_substitute_col(subst, stay, plan.offset, plan.scale);
            if result != Visit::Continue {
                return result;
            }
        }
        if plan.lower_tightened && self.col_lower[stay] != plan.new_lower {
            let old = std::mem::replace(&mut self.col_lower[stay], plan.new_lower);
            self.update_changed_bound(stay, SumUpdate::Lower(old));
        }
        if plan.upper_tightened && self.col_upper[stay] != plan.new_upper {
            let old = std::mem::replace(&mut self.col_upper[stay], plan.new_upper);
            self.update_changed_bound(stay, SumUpdate::Upper(old));
        }
        let subst_cost = self.col_cost[subst];
        let subst_entries = self
            .matrix
            .column(subst)
            .map(|slot| {
                let (row, _, value) = self.matrix.entry(slot);
                (self.rows[row] as usize, value)
            })
            .collect();
        self.reductions.push(Reduction::Doubleton(Doubleton {
            row: self.rows[row] as usize,
            subst: self.columns[subst] as usize,
            stay: self.columns[stay] as usize,
            subst_coef: plan.subst.value,
            stay_coef: plan.stay.value,
            rhs: plan.rhs,
            row_side,
            subst_cost,
            lower_tightened: plan.lower_tightened,
            upper_tightened: plan.upper_tightened,
            subst_entries,
        }));
        self.deleted_cols[subst] = true;
        self.removed_cols += 1;
        self.remove_row(row);
        while let Some(slot) = self.matrix.column_head(subst) {
            let (other, _, coef) = self.matrix.entry(slot);
            let value = coef * plan.scale;
            if value == 0.0 || !value.is_finite() {
                return Visit::Unsupported;
            }
            self.unlink(slot);
            self.shift_row(other, -HighsCDouble::from(coef) * plan.offset);
            if !self.add_coefficient(other, stay, value) {
                return Visit::Unsupported;
            }
            self.rekey_equation(other);
        }
        if subst_cost != 0.0 {
            self.offset += subst_cost * plan.offset;
            self.col_cost[stay] += plan.scale * subst_cost;
            if !self.offset.is_finite() || !self.col_cost[stay].is_finite() {
                return Visit::Unsupported;
            }
            if self.col_cost[stay].abs() <= self.options.small_matrix_value {
                self.col_cost[stay] = 0.0;
            }
            self.col_cost[subst] = 0.0;
        }
        // The reference accounts for the substitution before draining the
        // singleton worklist. Those subsequent reductions log their own rule.
        if log && self.options.presolve_rule_logging {
            let item = &mut self.log[K_PRESOLVE_RULE_DOUBLETON_EQUATION as usize];
            item.call += 1;
            item.col_removed += 1;
            item.row_removed += 1;
        }
        let result = self.drain_singletons(stop, log);
        if result == Visit::Continue {
            self.check(stop)
        } else {
            result
        }
    }

    fn propagate_row(&mut self, row: usize) -> Visit {
        let entries: Vec<_> = self.matrix.row_preorder(row).collect();
        for entry in entries {
            let result = self.propagate_column_bound(row, entry.index as usize, entry.value);
            if result != Visit::Continue {
                return result;
            }
        }
        Visit::Continue
    }

    fn propagate_column_bound(&mut self, row: usize, col: usize, coef: f64) -> Visit {
        let sum = row as HighsInt;
        // checkUpdateColImpliedBounds: isImpliedEquationAtLower/Upper also
        // require the row side to be finite.
        let upper = if self.row_lower[row] != -INF
            && self.dual.lower[row] > self.options.dual_feasibility_tolerance
        {
            self.row_lower[row]
        } else {
            self.row_upper[row]
        };
        let lower = if self.row_upper[row] != INF
            && self.dual.upper[row] < -self.options.dual_feasibility_tolerance
        {
            self.row_upper[row]
        } else {
            self.row_lower[row]
        };
        let use_upper = upper != INF && self.bounds.get_num_inf_sum_lower_orig(sum) <= 1;
        let use_lower = lower != -INF && self.bounds.get_num_inf_sum_upper_orig(sum) <= 1;
        if use_upper {
            let residual = self.bounds.get_residual_sum_lower_orig(
                &self.implied.view(&self.col_lower, &self.col_upper),
                sum,
                col as HighsInt,
                coef,
                -1,
                0.0,
                0.0,
            );
            let result = self.imply_bound(row, col, coef, upper, residual, true);
            if result != Visit::Continue {
                return result;
            }
        }
        if use_lower {
            let residual = self.bounds.get_residual_sum_upper_orig(
                &self.implied.view(&self.col_lower, &self.col_upper),
                sum,
                col as HighsInt,
                coef,
                -1,
                0.0,
                0.0,
            );
            return self.imply_bound(row, col, coef, lower, residual, false);
        }
        Visit::Continue
    }

    fn imply_bound(
        &mut self,
        row: usize,
        col: usize,
        coef: f64,
        side: f64,
        residual: f64,
        rhs: bool,
    ) -> Visit {
        if !residual.is_finite() {
            return Visit::Continue;
        }
        let value = f64::from((HighsCDouble::from(side) - residual) / coef);
        let tol = self.primal_tolerance();
        if value.abs() * K_HIGHS_TINY > tol {
            return Visit::Continue;
        }
        let upper = rhs == (coef > 0.0);
        let threshold = 1000.0 * tol;
        if (upper && value < self.implied.upper[col] - threshold)
            || (!upper && value > self.implied.lower[col] + threshold)
        {
            self.change_implied(col, value, row as HighsInt, upper);
        }
        if self.mip && self.integrality[col] != HighsVarType::Continuous {
            let change = if upper && value < self.col_upper[col] - tol {
                let rounded = (value + tol).floor();
                if rounded != self.col_upper[col] {
                    let old = std::mem::replace(&mut self.col_upper[col], rounded);
                    Some(SumUpdate::Upper(old))
                } else {
                    None
                }
            } else if !upper && value > self.col_lower[col] + tol {
                let rounded = (value - tol).ceil();
                if rounded != self.col_lower[col] {
                    let old = std::mem::replace(&mut self.col_lower[col], rounded);
                    Some(SumUpdate::Lower(old))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(change) = change {
                if self.col_upper[col] - self.col_lower[col] < -tol {
                    return Visit::Infeasible;
                }
                self.update_changed_bound(col, change);
            }
        }
        Visit::Continue
    }

    fn change_implied(&mut self, col: usize, value: f64, row: HighsInt, upper: bool) {
        let was_free = self.is_implied_free(col);
        let (old, source) = self.implied.set(col, value, row, upper);
        let tol = self.options.primal_feasibility_tolerance;
        let now_free = !was_free && self.is_implied_free(col);
        let (effective, update) = if upper {
            let hi = self.col_upper[col];
            if old >= hi - tol && value < hi - tol {
                self.mark_changed_col(col);
            }
            (old.min(value) < hi, SumUpdate::ImpliedUpper(old, source))
        } else {
            let lo = self.col_lower[col];
            if old <= lo + tol && value > lo + tol {
                self.mark_changed_col(col);
            }
            (old.max(value) > lo, SumUpdate::ImpliedLower(old, source))
        };
        if effective || now_free {
            self.update_changed_bound(col, update);
            if now_free {
                for slot in self.matrix.column(col) {
                    let row = self.matrix.entry(slot).0;
                    if self.dual_side(row).is_some() {
                        self.opportunities.push((row, col));
                    }
                }
            }
        }
        self.reset_lost_dual_side(col, upper);
    }

    fn reset_implied_from_col(&mut self, row: usize, col: usize) {
        if self.deleted_cols[col] {
            self.implied.by_row[row].remove(&col);
            return;
        }
        if self.implied.lower_source[col] == row as HighsInt {
            self.change_implied(col, -INF, -1, false);
        }
        if self.implied.upper_source[col] == row as HighsInt {
            self.change_implied(col, INF, -1, true);
        }
    }

    fn reset_implied_from_row(&mut self, row: usize) {
        let columns = std::mem::take(&mut self.implied.by_row[row]);
        for col in columns {
            self.reset_implied_from_col(row, col);
        }
    }

    fn singleton(&mut self, row: usize, stop: &impl Fn(usize) -> bool) -> Visit {
        let slot = self.matrix.row_head(row);
        let (_, col, value) = self.matrix.entry(slot);
        let original_row = self.rows[row] as usize;
        self.mark_row_deleted(row);
        self.unlink(slot);
        let integral = self.mip && self.integrality[col] != HighsVarType::Continuous;
        let (lb, ub, lower, upper) = match singleton_bounds_with_integrality(
            value,
            self.row_lower[row],
            self.row_upper[row],
            self.col_lower[col],
            self.col_upper[col],
            self.primal_tolerance(),
            integral,
        ) {
            Ok(Some(bounds)) => bounds,
            Ok(None) => {
                self.reductions
                    .push(Reduction::RedundantRow { row: original_row });
                return self.check(stop);
            }
            Err(()) => return Visit::Infeasible,
        };
        self.reductions.push(Reduction::SingletonRow {
            row: original_row,
            col: self.columns[col] as usize,
            coef: value,
            lower,
            upper,
        });
        if lower {
            let old = std::mem::replace(&mut self.col_lower[col], lb);
            self.update_changed_bound(col, SumUpdate::Lower(old));
        }
        let cost = self.col_cost[col];
        if ub == lb {
            if !lb.is_finite() {
                return Visit::Unsupported;
            }
            let result = self.fix_col(col, lb, cost, Basis::Nonbasic);
            if result != Visit::Continue {
                return result;
            }
        } else {
            if upper {
                let old = std::mem::replace(&mut self.col_upper[col], ub);
                self.update_changed_bound(col, SumUpdate::Upper(old));
            }
            if self.col_sizes[col] == 0 {
                let Some((cost, value)) =
                    empty_col(cost, lb, ub, self.options.dual_feasibility_tolerance)
                else {
                    return Visit::Unbounded;
                };
                let status = empty_col_status(cost, lb, ub);
                let result = self.fix_col(col, value, cost, status);
                if result != Visit::Continue {
                    return result;
                }
            }
        }
        self.check(stop)
    }

    fn forcing_side(&self, row: usize) -> Option<bool> {
        let mut min = INF;
        let mut max: f64 = 0.0;
        for entry in self.matrix.row_sorted(row) {
            let magnitude = entry.value.abs();
            min = min.min(magnitude);
            max = max.max(magnitude);
        }
        let dynamism = HighsCDouble::from(max) / HighsCDouble::from(min);
        let tol = f64::from(self.primal_tolerance() / dynamism).max(f64::EPSILON);
        let close = |side: f64, bound: f64| {
            side.is_finite() && bound.is_finite() && (HighsCDouble::from(side) - bound).abs() <= tol
        };
        let can_fix = |upper_side: bool| {
            self.matrix.row_sorted(row).all(|entry| {
                let col = entry.index as usize;
                let pos = entry.value > 0.0;
                if upper_side == pos {
                    self.col_lower[col] >= self.implied.lower[col]
                } else {
                    self.col_upper[col] <= self.implied.upper[col]
                }
            })
        };
        if close(
            self.row_lower[row],
            self.bounds.get_sum_upper_orig(row as HighsInt, 0.0),
        ) && can_fix(false)
        {
            Some(false)
        } else if close(
            self.row_upper[row],
            self.bounds.get_sum_lower_orig(row as HighsInt, 0.0),
        ) && can_fix(true)
        {
            Some(true)
        } else {
            None
        }
    }

    fn force(&mut self, row: usize, upper: bool, stop: &impl Fn(usize) -> bool) -> Visit {
        let entries: Vec<_> = self
            .matrix
            .row_sorted(row)
            .map(|entry| (entry.index as usize, entry.value))
            .collect();
        let original = self.rows[row] as usize;
        self.reductions.push(Reduction::ForcingRow(ForcingRow {
            row: original,
            upper,
            entries: entries
                .iter()
                .map(|&(col, value)| (self.columns[col] as usize, value))
                .collect(),
        }));
        self.mark_row_deleted(row);
        for (col, coef) in entries {
            let (value, status) = if upper == (coef > 0.0) {
                (self.col_lower[col], Basis::Lower)
            } else {
                (self.col_upper[col], Basis::Upper)
            };
            let result = self.fix_col(col, value, self.col_cost[col], status);
            if result != Visit::Continue {
                return result;
            }
        }
        self.reductions
            .push(Reduction::RedundantRow { row: original });
        // A forcing row drains newly created singletons before its own limit
        // check. Nested reductions belong to the enclosing rule's log entry.
        let result = self.drain_singletons(stop, false);
        if result != Visit::Continue {
            return result;
        }
        self.check(stop)
    }

    fn drain_singletons(&mut self, stop: &impl Fn(usize) -> bool, log: bool) -> Visit {
        while let Some(next) = self.singleton_rows.pop_front() {
            if self.deleted_rows[next] || self.row_sizes[next] > 1 {
                continue;
            }
            let result = self.visit(next, stop, log);
            if result != Visit::Continue {
                return result;
            }
        }
        Visit::Continue
    }

    fn mark_row_deleted(&mut self, row: usize) {
        self.deleted_rows[row] = true;
        self.row_in_queue[row] = true;
        self.removed_rows += 1;
        if let Some(size) = self.equation_sizes[row].take() {
            self.equations.remove(&(size, row));
        }
    }

    fn mark_changed_col(&mut self, col: usize) {
        if !self.deleted_cols[col] && !self.col_in_queue[col] {
            self.col_in_queue[col] = true;
            self.changed_cols.push(col);
        }
        for slot in self.matrix.column(col) {
            self.single_equation_checked[self.matrix.entry(slot).0] = false;
        }
    }

    fn mark_changed_row(&mut self, row: usize) {
        self.single_equation_checked[row] = false;
        if !self.deleted_rows[row] && !self.row_in_queue[row] {
            self.row_in_queue[row] = true;
            self.changed_rows.push(row);
        }
    }

    fn remove_row(&mut self, row: usize) {
        self.mark_row_deleted(row);
        let slots: Vec<_> = self
            .matrix
            .row_sorted(row)
            .map(|entry| entry.position as usize)
            .collect();
        for slot in slots {
            self.unlink(slot);
        }
    }

    fn fix_col(&mut self, col: usize, value: f64, cost: f64, status: Basis) -> Visit {
        let result = self.clique_fix_col(col, value);
        if result != Visit::Continue {
            return result;
        }
        self.deleted_cols[col] = true;
        self.removed_cols += 1;
        let mut entries = Vec::with_capacity(self.col_sizes[col]);
        while let Some(slot) = self.matrix.column_head(col) {
            let (row, _, coef) = self.matrix.entry(slot);
            entries.push((self.rows[row] as usize, coef));
            let delta = -HighsCDouble::from(coef) * value;
            self.shift_row(row, delta);
            self.unlink(slot);
            self.rekey_equation(row);
        }
        self.offset += cost * value;
        self.reductions.push(Reduction::FixedCol {
            col: self.columns[col] as usize,
            value,
            cost,
            entries,
            status,
        });
        Visit::Continue
    }

    fn shift_row(&mut self, row: usize, delta: HighsCDouble) {
        if self.row_lower[row] != -INF {
            self.change_row_side(row, f64::from(self.row_lower[row] + delta), false);
        }
        if self.row_upper[row] != INF {
            self.change_row_side(row, f64::from(self.row_upper[row] + delta), true);
        }
    }

    fn change_row_side(&mut self, row: usize, value: f64, upper: bool) {
        self.set_row_side(row, value, upper, true);
    }

    fn set_row_side(&mut self, row: usize, value: f64, upper: bool, update_dual: bool) {
        let side = if upper {
            &mut self.row_upper[row]
        } else {
            &mut self.row_lower[row]
        };
        let old = *side;
        if old == value {
            return;
        }
        *side = value;
        self.invalidate_var_bound_origin(row);
        if update_dual && old.is_finite() != value.is_finite() {
            let dual_value = if !value.is_finite() {
                0.0
            } else if upper {
                -INF
            } else {
                INF
            };
            self.change_original_dual(row, dual_value, !upper);
            if value.is_finite() {
                let cols: Vec<_> = self
                    .matrix
                    .row_preorder(row)
                    .map(|entry| entry.index as usize)
                    .collect();
                for col in cols {
                    self.reset_dual_from_col(col);
                }
            }
        }
        if (upper && value > old) || (!upper && value < old) {
            self.reset_implied_from_row(row);
        }
        self.mark_changed_row(row);
    }

    fn unlink(&mut self, slot: usize) {
        let (row, col, value) = self.matrix.entry(slot);
        self.matrix.unlink(slot);
        self.col_sizes[col] -= 1;
        if !self.deleted_cols[col] {
            if self.col_sizes[col] == 1 {
                self.singleton_cols.push(col);
            } else {
                self.mark_changed_col(col);
            }
        }
        self.row_sizes[row] -= 1;
        if !self.deleted_rows[row] && self.row_sizes[row] == 1 {
            self.singleton_rows.push_back(row);
        } else {
            self.mark_changed_row(row);
        }
        self.coefficient_changed(row, col, value, 0.0);
    }

    fn add_coefficient(&mut self, row: usize, col: usize, value: f64) -> bool {
        let slot = self.matrix.find(row, col);
        self.mark_changed_row(row);
        self.mark_changed_col(col);
        if let Some(slot) = slot {
            let (_, _, old) = self.matrix.entry(slot);
            let sum = old + value;
            if !sum.is_finite() {
                return false;
            }
            if sum.abs() <= self.options.small_matrix_value {
                self.unlink(slot);
            } else {
                self.matrix.set_value(slot, sum);
                self.coefficient_changed(row, col, old, sum);
            }
        } else {
            self.matrix.insert(row, col, value);
            self.row_sizes[row] += 1;
            self.col_sizes[col] += 1;
            self.coefficient_changed(row, col, 0.0, value);
        }
        true
    }

    fn coefficient_changed(&mut self, row: usize, col: usize, old: f64, new: f64) {
        self.invalidate_var_bound_origin(row);
        let valid = !self.deleted_rows[row]
            && self.bounds.impl_bnds_valid_after_coef_change(
                &self.implied.view(&self.col_lower, &self.col_upper),
                row as HighsInt,
                col as HighsInt,
                old,
                new,
            );
        self.dual_coefficient_changed(row, col, old, new);
        if valid {
            self.reset_implied_from_col(row, col);
        } else {
            self.reset_implied_from_row(row);
        }
    }

    fn update_changed_bound(&mut self, col: usize, update: SumUpdate) {
        let mut next = self.matrix.column_head(col);
        while let Some(slot) = next {
            self.update_sum(col, slot, update);
            self.mark_changed_row(self.matrix.entry(slot).0);
            next = self.matrix.column_next(slot);
        }
        if let SumUpdate::Lower(_) | SumUpdate::Upper(_) = update {
            self.reset_lost_dual_side(col, matches!(update, SumUpdate::Upper(_)));
        }
    }

    fn update_sum(&mut self, col: usize, slot: usize, update: SumUpdate) {
        let bounds = self.implied.view(&self.col_lower, &self.col_upper);
        let (row, _, value) = self.matrix.entry(slot);
        let row = row as HighsInt;
        let col = col as HighsInt;
        match update {
            SumUpdate::Add => self.bounds.add(&bounds, row, col, value),
            SumUpdate::Lower(old) => self.bounds.updated_var_lower(&bounds, row, col, value, old),
            SumUpdate::Upper(old) => self.bounds.updated_var_upper(&bounds, row, col, value, old),
            SumUpdate::ImpliedLower(old, source) => self
                .bounds
                .updated_impl_var_lower(&bounds, row, col, value, old, source),
            SumUpdate::ImpliedUpper(old, source) => self
                .bounds
                .updated_impl_var_upper(&bounds, row, col, value, old, source),
        }
    }

    fn finish_after_failure(
        self,
        log: &mut [HighsPresolveRuleLog],
        reductions: &mut Vec<Reduction>,
    ) -> Option<HighsLp> {
        // On failure the published matrix is the one from the last
        // compaction. Subsequent deletions did not reach the LP object.
        if self.compacted_matrix.is_some() {
            let retained = |indices: &[HighsInt]| {
                indices.iter().enumerate()
                    .filter_map(|(slot, &mapped)| (mapped >= 0).then_some(slot as HighsInt))
                    .collect()
            };
            let cols = retained(&self.col_index);
            let rows = retained(&self.row_index);
            let result = self.pack(cols, rows, true);
            log.copy_from_slice(&result.log);
            reductions.extend(result.reductions);
            Some(result.lp)
        } else {
            log.copy_from_slice(&self.log);
            reductions.extend(self.reductions);
            None
        }
    }

    fn finish(self) -> InitialRowsResult {
        let keep_cols = kept_indices(&self.deleted_cols);
        let keep_rows = kept_indices(&self.deleted_rows);
        self.pack(keep_cols, keep_rows, false)
    }

    fn pack(
        self,
        keep_cols: Vec<HighsInt>,
        keep_rows: Vec<HighsInt>,
        restore_compacted: bool,
    ) -> InitialRowsResult {
        let mut lp = self.input.clone();
        if restore_compacted || keep_cols.is_empty() {
            if let Some(matrix) = self.compacted_matrix {
                lp.a_matrix_ = matrix;
            }
        } else {
            // Retained entries stay in original CSC slot order.
            let mut row_map = vec![-1; self.deleted_rows.len()];
            for (new, &old) in keep_rows.iter().enumerate() {
                row_map[old as usize] = new as HighsInt;
            }
            self.matrix
                .write_csc(&mut lp.a_matrix_, &keep_cols, &row_map, &self.col_sizes);
        }
        lp.col_lower_ = self.col_lower;
        lp.col_upper_ = self.col_upper;
        lp.col_cost_ = self.col_cost;
        lp.row_lower_ = self.row_lower;
        lp.row_upper_ = self.row_upper;
        lp.offset_ = self.offset;
        for values in [&mut lp.col_lower_, &mut lp.col_upper_, &mut lp.col_cost_] {
            retain(values, &keep_cols);
        }
        for values in [&mut lp.row_lower_, &mut lp.row_upper_] {
            retain(values, &keep_rows);
        }
        if self.mip {
            lp.integrality_ = self.integrality;
            retain(&mut lp.integrality_, &keep_cols);
        }
        if !lp.col_names_.is_empty() {
            retain(&mut lp.col_names_, &keep_cols);
        }
        if !lp.row_names_.is_empty() || self.rows.len() > self.input.num_row_ as usize {
            lp.row_names_.resize(self.rows.len(), Vec::new());
            retain(&mut lp.row_names_, &keep_rows);
        }
        if lp.fme_obj_col_ >= 0 {
            lp.fme_obj_col_ = keep_cols
                .binary_search(&lp.fme_obj_col_)
                .map_or(-1, |col| col as HighsInt);
        }
        lp.num_col_ = keep_cols.len() as HighsInt;
        lp.num_row_ = keep_rows.len() as HighsInt;
        lp.set_matrix_dimensions();
        InitialRowsResult {
            lp,
            columns: keep_cols
                .iter()
                .map(|&col| self.columns[col as usize])
                .collect(),
            rows: keep_rows
                .iter()
                .map(|&row| self.rows[row as usize])
                .collect(),
            reductions: self.reductions,
            log: self.log,
        }
    }
}

#[derive(Clone, Copy)]
enum SumUpdate {
    Add,
    Lower(f64),
    Upper(f64),
    ImpliedLower(f64, HighsInt),
    ImpliedUpper(f64, HighsInt),
}

struct ColumnRules {
    dominated: bool,
    dual_fixing: bool,
    stuffing: bool,
    zero_cost: bool,
    free: bool,
}

impl ColumnRules {
    fn for_mip(options: &HighsOptions) -> Self {
        let mut rules = Self::new(options);
        let enabled = options.presolve_mode != HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP)
            && !presolve_light(options);
        rules.dominated = enabled && rule_enabled(options, K_PRESOLVE_RULE_DOMINATED_COL);
        rules.dual_fixing = enabled && rule_enabled(options, K_PRESOLVE_RULE_DUAL_FIXING);
        rules.zero_cost = enabled && rule_enabled(options, K_PRESOLVE_RULE_ZERO_COST_SINGLETON);
        rules
    }

    fn new(options: &HighsOptions) -> Self {
        let enabled = options.presolve_mode != HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP)
            && !presolve_light(options);
        let dual = presolve_needs_dual(options);
        Self {
            dominated: enabled
                && !dual
                && !may_require_basis_postsolve(options)
                && rule_enabled(options, K_PRESOLVE_RULE_DOMINATED_COL),
            dual_fixing: enabled && !dual && rule_enabled(options, K_PRESOLVE_RULE_DUAL_FIXING),
            stuffing: enabled && rule_enabled(options, K_PRESOLVE_RULE_COL_STUFFING),
            zero_cost: enabled
                && !dual
                && rule_enabled(options, K_PRESOLVE_RULE_ZERO_COST_SINGLETON),
            free: options.presolve_mode != HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP)
                && rule_enabled(options, K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION),
        }
    }
}

struct ImpliedColumns {
    lower: Vec<f64>,
    upper: Vec<f64>,
    lower_source: Vec<HighsInt>,
    upper_source: Vec<HighsInt>,
    by_row: Vec<BTreeSet<usize>>,
}

impl ImpliedColumns {
    fn new(columns: usize, rows: usize) -> Self {
        Self {
            lower: vec![-INF; columns],
            upper: vec![INF; columns],
            lower_source: vec![-1; columns],
            upper_source: vec![-1; columns],
            by_row: vec![BTreeSet::new(); rows],
        }
    }

    fn view<'a>(&'a self, lower: &'a [f64], upper: &'a [f64]) -> BoundArrays<'a> {
        BoundArrays {
            var_lower: lower,
            var_upper: upper,
            impl_var_lower: &self.lower,
            impl_var_upper: &self.upper,
            impl_var_lower_source: &self.lower_source,
            impl_var_upper_source: &self.upper_source,
        }
    }

    fn set(&mut self, col: usize, bound: f64, row: HighsInt, upper: bool) -> (f64, HighsInt) {
        let (value, source, other) = if upper {
            (
                &mut self.upper[col],
                &mut self.upper_source[col],
                self.lower_source[col],
            )
        } else {
            (
                &mut self.lower[col],
                &mut self.lower_source[col],
                self.upper_source[col],
            )
        };
        let previous = (*value, *source);
        if *source != row {
            if *source != -1 && *source != other {
                self.by_row[*source as usize].remove(&col);
            }
            if row != -1 {
                self.by_row[row as usize].insert(col);
            }
            *source = row;
        }
        *value = bound;
        previous
    }
}

fn kept_indices(deleted: &[bool]) -> Vec<HighsInt> {
    deleted
        .iter()
        .enumerate()
        .filter_map(|(i, &deleted)| (!deleted).then_some(i as HighsInt))
        .collect()
}

pub(super) fn empty_col_status(cost: f64, lo: f64, hi: f64) -> Basis {
    if cost > 0.0 {
        Basis::Lower
    } else if cost < 0.0 || hi.abs() < lo.abs() {
        Basis::Upper
    } else if lo != -INF {
        Basis::Lower
    } else {
        Basis::Zero
    }
}

struct InitialRowsResult {
    lp: HighsLp,
    columns: Vec<HighsInt>,
    rows: Vec<HighsInt>,
    reductions: Vec<Reduction>,
    log: Vec<HighsPresolveRuleLog>,
}

impl InitialRowsResult {
    fn apply(
        self,
        lp: &mut HighsLp,
        columns: &mut Vec<HighsInt>,
        rows: &mut Vec<HighsInt>,
        reductions: &mut Vec<Reduction>,
        log: &mut [HighsPresolveRuleLog],
    ) -> (Status, Option<HighsLp>) {
        let before = std::mem::replace(lp, self.lp);
        *columns = self.columns;
        *rows = self.rows;
        reductions.extend(self.reductions);
        log.copy_from_slice(&self.log);
        let status = if lp.num_col_ == 0 {
            Status::ReducedToEmpty
        } else if reductions.is_empty() {
            Status::NotReduced
        } else {
            Status::Reduced
        };
        (
            status,
            (lp.num_row_ == 0 && lp.num_col_ > 0).then_some(before),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equation_visit_restarts_with_an_earlier_rekeyed_row() {
        let mut lp = HighsLp::new();
        lp.num_col_ = 4;
        lp.num_row_ = 3;
        lp.col_lower_ = vec![0.0; 4];
        lp.col_upper_ = vec![10.0; 4];
        lp.col_cost_ = vec![0.0; 4];
        lp.row_lower_ = vec![7.0, 5.0, 6.0];
        lp.row_upper_ = lp.row_lower_.clone();
        lp.a_matrix_.start_ = vec![0, 2, 4, 6, 7];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 2, 2];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0];
        lp.set_matrix_dimensions();
        let options = HighsOptions::default();
        let mut scan = RowScan::new(&lp, &[0, 1, 2, 3], &[0, 1, 2], &options, &[]);
        assert_eq!(scan.equations.first(), Some(&(2, 1)));
        assert!(scan.visit_small_equations(&|n| n == 2) == Visit::Stopped);
        assert!(matches!(
            scan.reductions.as_slice(),
            [
                Reduction::Doubleton(Doubleton { row: 1, .. }),
                Reduction::Doubleton(Doubleton { row: 0, .. })
            ]
        ));
    }

    #[test]
    fn removing_an_implication_source_refreshes_other_row_activities() {
        let mut lp = HighsLp::new();
        lp.num_col_ = 4;
        lp.num_row_ = 3;
        lp.col_lower_ = vec![0.0; 4];
        lp.col_upper_ = vec![10.0; 4];
        lp.col_cost_ = vec![0.0; 4];
        lp.row_lower_ = vec![-INF; 3];
        lp.row_upper_ = vec![4.0, 3.0, 9.0];
        lp.a_matrix_.start_ = vec![0, 3, 4, 5, 6];
        lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
        lp.a_matrix_.value_ = vec![1.0; 6];
        lp.set_matrix_dimensions();
        let options = HighsOptions::default();
        let mut scan = RowScan::new(&lp, &[0, 1, 2, 3], &[0, 1, 2], &options, &[]);
        scan.propagate_row(0);
        assert_eq!(scan.bounds.get_sum_upper(0, 0.0), 20.0);
        assert_eq!(scan.bounds.get_sum_upper(2, 0.0), 14.0);
        scan.propagate_row(1);
        assert_eq!(scan.implied.upper_source[0], 1);
        assert_eq!(scan.bounds.get_sum_upper(2, 0.0), 13.0);
        scan.remove_row(1);
        assert_eq!(scan.implied.upper_source[0], -1);
        assert_eq!(scan.implied.upper_source[1], 0);
        assert_eq!(scan.bounds.get_sum_upper(2, 0.0), 20.0);
        assert_eq!(scan.col_upper, [10.0; 4]);
    }

    #[test]
    fn forcing_row_undo_selects_the_tightest_dual_ratio() {
        let row = ForcingRow {
            row: 0,
            upper: true,
            entries: vec![(0, 1.0), (1, 2.0), (2, -1.0)],
        };
        let mut solution = HighsSolution {
            dual_valid: true,
            col_dual: vec![-3.0, -6.0, 4.0],
            row_dual: vec![0.0],
            ..HighsSolution::default()
        };
        let mut basis = HighsBasis {
            valid: true,
            col_status: vec![Basis::Lower, Basis::Lower, Basis::Upper],
            row_status: vec![Basis::Basic],
            ..HighsBasis::default()
        };
        row.undo(&mut solution, &mut basis);
        assert_eq!(solution.row_dual, [-4.0]);
        assert_eq!(solution.col_dual, [1.0, 2.0, 0.0]);
        assert_eq!(basis.col_status, [Basis::Lower, Basis::Lower, Basis::Basic]);
        assert_eq!(basis.row_status, [Basis::Upper]);
    }
}
