//! Probe-local redundant row locks from HighsDomain.cpp (MIT).

use super::*;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_implications::HighsImplications;

#[derive(Clone, Copy)]
struct RowSide {
    row: usize,
    upper: bool,
}

impl RowSide {
    fn index(self) -> usize {
        2 * self.row + usize::from(self.upper)
    }
}

#[derive(Clone)]
pub(super) struct DualFixProbing {
    redundant: Vec<RowSide>,
    redundant_flags: Vec<bool>,
    processed: usize,
    global: usize,
    cached_global: usize,
    locks: Vec<[HighsInt; 2]>,
    released: Vec<[HighsInt; 2]>,
    released_cols: Vec<usize>,
    candidate: Vec<usize>,
    candidate_flags: Vec<bool>,
    global_candidates: Vec<usize>,
    zero_cost_direction: Vec<Option<bool>>,
    zero_cost_candidates: Vec<(usize, bool)>,
    zero_cost_start: usize,
    enabled: bool,
}

impl DualFixProbing {
    fn new(model: &HighsLp) -> Self {
        let matrix = &model.a_matrix_;
        let mut locks = vec![[0, 0]; u(model.num_col_)];
        for (col, count) in locks.iter_mut().enumerate() {
            for entry in u(matrix.start_[col])..u(matrix.start_[col + 1]) {
                let row = u(matrix.index_[entry]);
                let positive = matrix.value_[entry] > 0.0;
                count[usize::from(positive)] +=
                    HighsInt::from(model.row_upper_[row] != K_HIGHS_INF);
                count[usize::from(!positive)] +=
                    HighsInt::from(model.row_lower_[row] != -K_HIGHS_INF);
            }
        }
        let n = locks.len();
        Self {
            redundant: Vec::new(),
            redundant_flags: vec![false; 2 * u(model.num_row_)],
            processed: 0,
            global: 0,
            cached_global: 0,
            locks,
            released: vec![[0, 0]; n],
            released_cols: Vec::new(),
            candidate: Vec::new(),
            candidate_flags: vec![false; n],
            global_candidates: Vec::new(),
            zero_cost_direction: vec![None; n],
            zero_cost_candidates: Vec::new(),
            zero_cost_start: usize::MAX,
            enabled: false,
        }
    }

    fn record(&mut self, side: RowSide) {
        let already_recorded = std::mem::replace(&mut self.redundant_flags[side.index()], true);
        if !already_recorded {
            self.redundant.push(side);
            self.global += usize::from(!self.enabled);
        }
    }

    fn schedule(&mut self, col: usize) -> bool {
        if std::mem::replace(&mut self.candidate_flags[col], true) {
            return false;
        }
        self.candidate.push(col);
        true
    }

    fn begin(&mut self, matrix: &HighsSparseMatrix, cost: &[f64], lower: &[f64], upper: &[f64]) {
        assert_eq!(self.redundant.len(), self.global);
        self.enabled = true;
        self.processed = self.global;
        self.zero_cost_start = usize::MAX;
        self.zero_cost_candidates.clear();
        for col in self.released_cols.drain(..) {
            self.released[col] = [0, 0];
        }
        for side in &self.redundant[self.cached_global..self.global] {
            for pos in u(matrix.start_[side.row])..u(matrix.start_[side.row + 1]) {
                let col = u(matrix.index_[pos]);
                let coefficient = matrix.value_[pos];
                if coefficient == 0.0 {
                    continue;
                }
                let is_upper = (coefficient > 0.0) == side.upper;
                let lock = &mut self.locks[col][usize::from(is_upper)];
                *lock -= 1;
                if *lock == 0 && Self::cost_allows(cost[col], is_upper) {
                    self.global_candidates.push(col);
                }
            }
        }
        self.cached_global = self.global;
        let mut remaining = 0;
        for i in 0..self.global_candidates.len() {
            let col = self.global_candidates[i];
            if lower[col] != upper[col] && self.schedule(col) {
                self.global_candidates[remaining] = col;
                remaining += 1;
            }
        }
        self.global_candidates.truncate(remaining);
    }

    fn end(&mut self) {
        self.enabled = false;
        for side in self.redundant.drain(self.global..) {
            self.redundant_flags[side.index()] = false;
        }
        for col in self.candidate.drain(..) {
            self.candidate_flags[col] = false;
        }
        self.zero_cost_candidates.clear();
    }

    fn active(&self) -> bool {
        self.enabled && (!self.candidate.is_empty() || self.redundant.len() > self.processed)
    }

    fn cost_allows(cost: f64, upper: bool) -> bool {
        if upper {
            cost <= 0.0
        } else {
            cost >= 0.0
        }
    }

    fn collect(
        &mut self,
        matrix: &HighsSparseMatrix,
        cost: &[f64],
        lower: &[f64],
        upper: &[f64],
    ) -> Vec<(usize, bool)> {
        for index in self.processed..self.redundant.len() {
            let side = self.redundant[index];
            for pos in u(matrix.start_[side.row])..u(matrix.start_[side.row + 1]) {
                let col = u(matrix.index_[pos]);
                let coefficient = matrix.value_[pos];
                if lower[col] == upper[col] || coefficient == 0.0 {
                    continue;
                }
                let is_upper = (coefficient > 0.0) == side.upper;
                if Self::cost_allows(cost[col], is_upper) {
                    if self.released[col] == [0, 0] {
                        self.released_cols.push(col);
                    }
                    let index = usize::from(is_upper);
                    self.released[col][index] += 1;
                    if self.released[col][index] == self.locks[col][index] {
                        self.schedule(col);
                    }
                }
            }
        }
        self.processed = self.redundant.len();
        let mut fix = Vec::new();
        for col in self.candidate.drain(..) {
            self.candidate_flags[col] = false;
            if lower[col] == upper[col] {
                continue;
            }
            let can_lower = cost[col] >= 0.0
                && lower[col].is_finite()
                && self.released[col][0] == self.locks[col][0];
            let can_upper = cost[col] <= 0.0
                && upper[col].is_finite()
                && self.released[col][1] == self.locks[col][1];
            if !can_lower && !can_upper {
                continue;
            }
            if cost[col] == 0.0 {
                let to_upper = self.zero_cost_direction[col].unwrap_or(!can_lower);
                if if to_upper { can_upper } else { can_lower } {
                    self.zero_cost_candidates.push((col, to_upper));
                }
            } else {
                fix.push((col, !can_lower));
            }
        }
        fix
    }
}

impl ModelRows<'_> {
    pub(super) fn track_redundant_side(&mut self, row: usize, upper: bool, tol: f64) {
        let redundant = if upper {
            self.model.row_upper_[row].is_finite() && self.is_upper_redundant(row, tol)
        } else {
            self.model.row_lower_[row].is_finite() && self.is_lower_redundant(row, tol)
        };
        if redundant {
            if let Some(state) = &mut self.dual_fix {
                state.record(RowSide { row, upper });
            }
        }
    }
}

impl BoundHistory<'_> {
    pub fn prepare_dual_fix_probing(&mut self) {
        let rows = self.model_rows.as_mut().expect("model rows for probing");
        rows.dual_fix = Some(DualFixProbing::new(rows.model));
        for row in 0..rows.activity_min.len() {
            rows.track_redundant_side(row, true, self.feasibility_tolerance);
            rows.track_redundant_side(row, false, self.feasibility_tolerance);
        }
    }

    pub(crate) fn begin_dual_fix_probe(&mut self) {
        let rows = self.model_rows.as_mut().expect("model rows for probing");
        let state = rows
            .dual_fix
            .as_mut()
            .expect("dual fixing locks for probing");
        state.begin(
            &rows.matrix,
            &rows.model.col_cost_,
            &self.lower,
            &self.upper,
        );
    }

    pub(crate) fn end_dual_fix_probe(&mut self) -> usize {
        let rows = self.model_rows.as_mut().expect("model rows for probing");
        let state = rows
            .dual_fix
            .as_mut()
            .expect("dual fixing locks for probing");
        state.end();
        state.zero_cost_start
    }

    fn apply_dual_fix(
        &mut self,
        col: usize,
        to_upper: bool,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
    ) {
        if self.lower[col] != self.upper[col] {
            let (boundtype, boundval) = if to_upper {
                (HighsBoundType::Lower, self.upper[col])
            } else {
                (HighsBoundType::Upper, self.lower[col])
            };
            self.change_bound_with_implications(
                HighsDomainChange {
                    column: col as HighsInt,
                    boundtype,
                    boundval,
                },
                Reason::unspecified(),
                cliques,
                implications,
            );
        }
    }

    pub(super) fn propagate_dual_fixes(
        &mut self,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
    ) -> bool {
        if self.infeasible() {
            return false;
        }
        let Some(rows) = self.model_rows.as_mut() else {
            return false;
        };
        let Some(state) = rows.dual_fix.as_mut() else {
            return false;
        };
        let active = state.active();
        if active {
            let fixes = state.collect(
                &rows.matrix,
                &rows.model.col_cost_,
                &self.lower,
                &self.upper,
            );
            for (col, upper) in fixes {
                self.apply_dual_fix(col, upper, cliques, implications);
                if self.infeasible() {
                    return true;
                }
            }
        }
        let rows = self.model_rows.as_mut().unwrap();
        let state = rows.dual_fix.as_mut().unwrap();
        if !state.active()
            && rows.propagate.is_empty()
            && state.enabled
            && !state.zero_cost_candidates.is_empty()
        {
            if state.zero_cost_start == usize::MAX {
                state.zero_cost_start = self.changes.len();
            }
            let zero_cost_fixes = std::mem::take(&mut state.zero_cost_candidates);
            for (col, upper) in zero_cost_fixes {
                if self.lower[col] != self.upper[col] {
                    self.apply_dual_fix(col, upper, cliques, implications);
                    if self.infeasible() {
                        break;
                    }
                    self.model_rows
                        .as_mut()
                        .unwrap()
                        .dual_fix
                        .as_mut()
                        .unwrap()
                        .zero_cost_direction[col] = Some(upper);
                }
            }
            return true;
        }
        active
    }
}
