//! Initial MIP column rules from HPresolve.cpp and HPresolveDualFixing.cpp (MIT).

use super::*;
use crate::lp_data::hconst::{K_PRESOLVE_RULE_FORCING_COL, K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL};

impl RowScan<'_> {
    pub(super) fn visit_mip_column(
        &mut self,
        col: usize,
        rules: &ColumnRules,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let singleton = self.col_sizes[col] == 1;
        if singleton {
            let (row, _, _) = self.matrix.entry(self.matrix.column_head(col).unwrap());
            if self.row_sizes[row] == 1 {
                let result = self.visit(row, stop, true);
                if result == Visit::Continue && !self.deleted_cols[col] {
                    return self.visit_empty_column(col, stop);
                }
                return result;
            }
        }
        if rules.dominated {
            let result = self.mip_column_dominance(col, singleton, stop);
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        }
        if !singleton {
            self.propagate_mip_zero_dual(col);
        }
        let result = self.convert_mip_implied_integer(col);
        if result != Visit::Continue {
            return result;
        }
        let kind = self.integrality[col];
        let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
        if !singleton
            && kind != HighsVarType::Continuous
            && lo != 0.0
            && hi - lo == 1.0
            && lo.abs().min(hi.abs()) < 1000.5
        {
            let (scale, constant) = if hi.abs() > lo.abs() { (1.0, lo) } else { (-1.0, hi) };
            let result = self.transform_mip_col(col, scale, constant);
            if result != Visit::Continue {
                return result;
            }
        }
        if rules.dual_fixing {
            let result = self.mip_column_dual_fixing(col, stop);
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        }
        if singleton {
            if rules.stuffing {
                let result = self.stuff_singleton(col);
                if result != Visit::Continue || self.deleted_cols[col] {
                    return result;
                }
            }
            let (row, _, coef) = self.matrix.entry(self.matrix.column_head(col).unwrap());
            let result = self.propagate_column_bound(row, col, coef);
            if result != Visit::Continue {
                return result;
            }
            if kind != HighsVarType::Integer {
                self.propagate_dual(col);
            }
            if rules.free && self.dual_side(row).is_some() && self.is_implied_free(col) {
                if kind == HighsVarType::Integer {
                    match self.mip_implied_integral(col) {
                        Ok(true) => {}
                        Ok(false) => return Visit::Continue,
                        Err(result) => return result,
                    }
                }
                let result = self.substitute_free(row, col, false);
                if self.options.presolve_rule_logging && result == Visit::Continue {
                    let log = &mut self.log[K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION as usize];
                    log.call += 1;
                    log.row_removed += 1;
                    log.col_removed += 1;
                }
                return if result == Visit::Continue { self.check(stop) } else { result };
            }
            if rules.zero_cost
                && kind != HighsVarType::Integer
                && self.col_cost[col] == 0.0
                && self.ranged(row)
            {
                let result = self.zero_cost_singleton(row, col, coef);
                if self.options.presolve_rule_logging && result == Visit::Continue {
                    let log = &mut self.log[K_PRESOLVE_RULE_ZERO_COST_SINGLETON as usize];
                    log.call += 1;
                    log.col_removed += 1;
                }
                return if result == Visit::Continue {
                    self.check(stop)
                } else {
                    result
                };
            }
        } else if kind != HighsVarType::Integer {
            self.propagate_dual(col);
        }
        Visit::Continue
    }

    fn mip_column_dominance(
        &mut self,
        col: usize,
        singleton: bool,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let mut activity = [HighsCDouble::default(); 2];
        let mut infinite = [false; 2];
        for slot in self.matrix.column(col) {
            let (row, _, a) = self.matrix.entry(slot);
            let (lower, upper) = self.independent_dual_bounds(row, col);
            let ordered = if a > 0.0 {
                [upper, lower]
            } else {
                [lower, upper]
            };
            for (i, bound) in ordered.into_iter().enumerate() {
                if bound.is_finite() {
                    activity[i] += HighsCDouble::from(a) * bound;
                } else {
                    infinite[i] = true;
                }
            }
        }
        let tol = self.options.dual_feasibility_tolerance;
        let lower = if infinite[0] {
            -INF
        } else {
            -f64::from(activity[0] - self.col_cost[col])
        };
        let upper = if infinite[1] {
            INF
        } else {
            -f64::from(activity[1] - self.col_cost[col])
        };
        let fix_upper = if lower > tol {
            false
        } else if upper < -tol {
            true
        } else if rule_enabled(self.options, K_PRESOLVE_RULE_WEAKLY_DOMINATED_COL) {
            if lower >= -tol && self.col_lower[col].is_finite() {
                false
            } else if lower >= -tol && rule_enabled(self.options, K_PRESOLVE_RULE_FORCING_COL) {
                return Visit::Unsupported;
            } else if upper <= tol && self.col_upper[col].is_finite() {
                true
            } else if upper <= tol && rule_enabled(self.options, K_PRESOLVE_RULE_FORCING_COL) {
                return Visit::Unsupported;
            } else {
                return Visit::Continue;
            }
        } else {
            return Visit::Continue;
        };
        let result = self.fix_dual_endpoint(col, fix_upper);
        if result != Visit::Continue {
            return result;
        }
        if !singleton {
            let result = self.drain_singletons(stop, true);
            if result != Visit::Continue {
                return result;
            }
        }
        self.check(stop)
    }

    fn propagate_mip_zero_dual(&mut self, col: usize) {
        let tol = self.primal_tolerance();
        let entries: Vec<_> = self
            .matrix
            .column(col)
            .map(|p| self.matrix.entry(p))
            .collect();
        for (upper, source, direction) in [
            (false, self.implied.lower_source[col], 1.0),
            (true, self.implied.upper_source[col], -1.0),
        ] {
            if source < 0
                || !self.implied_with_margin(col, upper, -tol)
                || direction * self.col_cost[col] < 0.0
                || self.ranged(source as usize)
            {
                continue;
            }
            let count = entries
                .iter()
                .filter(|&&(row, _, a)| {
                    if upper == (a > 0.0) {
                        self.row_dual_lower[row] == -INF
                    } else {
                        self.row_dual_upper[row] == INF
                    }
                })
                .count();
            if count != 1 {
                continue;
            }
            let row = source as usize;
            let Some(slot) = self.matrix.find(row, col) else {
                continue;
            };
            let a = self.matrix.entry(slot).2;
            if self.integrality[col] == HighsVarType::Integer
                && !self.matrix.row_preorder(row).all(|entry| {
                    self.integrality[entry.index as usize] == HighsVarType::Integer
                        && fractionality(entry.value * (1.0 / a)) <= self.options.small_matrix_value
                })
            {
                continue;
            }
            self.change_dual(row, 0.0, col as HighsInt, direction * a <= 0.0);
        }
    }

    pub(super) fn convert_mip_implied_integer(&mut self, col: usize) -> Visit {
        if !self.mip_may_convert_to_implied_integer(col) {
            return Visit::Continue;
        }
        self.round_implied_integer_bounds(col)
    }

    pub(super) fn round_implied_integer_bounds(&mut self, col: usize) -> Visit {
        self.integrality[col] = HighsVarType::ImplicitInteger;
        let tol = self.primal_tolerance();
        let lower = if self.implied.lower[col] > self.col_lower[col] + tol {
            self.implied.lower[col]
        } else {
            self.col_lower[col]
        };
        let upper = if self.implied.upper[col] < self.col_upper[col] - tol {
            self.implied.upper[col]
        } else {
            self.col_upper[col]
        };
        self.change_mip_col_bounds(col, lower, upper)
    }

    fn mip_may_convert_to_implied_integer(&self, col: usize) -> bool {
        if self.integrality[col] != HighsVarType::Continuous {
            return false;
        }
        let small = self.options.small_matrix_value;
        let tol = self.primal_tolerance();
        let mut dual = [self.col_lower[col], self.col_upper[col]]
            .into_iter()
            .all(|side| !side.is_finite() || fractionality(side) <= small);
        for slot in self.matrix.column(col) {
            let (row, _, a) = self.matrix.entry(slot);
            if self.row_sizes[row] < 2
                || !self.matrix.row_preorder(row).all(|entry| {
                    let other = entry.index as usize;
                    other == col || self.integrality[other] != HighsVarType::Continuous
                })
            {
                dual = false;
                continue;
            }
            let scale = 1.0 / a;
            let integral = self
                .matrix
                .row_preorder(row)
                .all(|entry| fractionality(entry.value * scale) <= small);
            let (lo, hi) = (self.row_lower[row], self.row_upper[row]);
            let equation = self.mip_integrality_equation(row);
            if let Some(side) = equation {
                if integral && fractionality(side * scale) <= tol {
                    return true;
                }
                dual = false;
            } else if !integral
                || [lo, hi]
                    .into_iter()
                    .any(|side| side.is_finite() && fractionality(side * scale) > tol)
            {
                dual = false;
            }
        }
        dual
    }

    fn mip_integrality_equation(&self, row: usize) -> Option<f64> {
        let (lo, hi) = (self.row_lower[row], self.row_upper[row]);
        let dual_tol = self.options.dual_feasibility_tolerance;
        let lower = if hi != INF && self.dual.upper[row] < -dual_tol { hi } else { lo };
        let upper = if lo != -INF && self.dual.lower[row] > dual_tol { lo } else { hi };
        (lower == upper).then_some(lower)
    }

    pub(super) fn mip_implied_integral(&mut self, col: usize) -> Result<bool, Visit> {
        let tol = self.primal_tolerance();
        let small = self.options.small_matrix_value;
        let mut dual = true;
        let entries: Vec<_> = self.matrix.column(col).map(|pos| self.matrix.entry(pos)).collect();
        for &(row, _, a) in &entries {
            if self.row_sizes[row] < 2 || !self.matrix.row_preorder(row).all(|entry| {
                self.integrality[entry.index as usize] == HighsVarType::Integer
            }) {
                dual = false;
                continue;
            }
            if let Some(side) = self.mip_integrality_equation(row) {
                dual = false;
                let scale = 1.0 / a;
                if self.matrix.row_preorder(row).all(|entry| fractionality(entry.value * scale) <= small) {
                    if fractionality(side * scale) > tol {
                        return Err(Visit::Infeasible);
                    }
                    return Ok(true);
                }
            }
        }
        if !dual {
            return Ok(false);
        }
        for (row, _, a) in entries {
            let scale = 1.0 / a;
            if !self.matrix.row_preorder(row).all(|entry| fractionality(entry.value * scale) <= small) {
                return Ok(false);
            }
            let upper = self.row_upper[row];
            if upper != INF {
                let rounded = a.abs() * (upper * scale.abs() + tol).floor();
                if (upper - rounded).abs() > small {
                    self.change_row_side(row, rounded, true);
                }
            }
            let lower = self.row_lower[row];
            if lower != -INF {
                let rounded = a.abs() * (lower * scale.abs() - tol).ceil();
                if (lower - rounded).abs() > small {
                    self.change_row_side(row, rounded, false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn change_mip_col_bounds(&mut self, col: usize, lower: f64, upper: f64) -> Visit {
        let bounds = if lower > self.col_upper[col] {
            [(true, upper), (false, lower)]
        } else {
            [(false, lower), (true, upper)]
        };
        for (upper, value) in bounds {
            let result = self.change_mip_col_bound(col, value, upper);
            if result != Visit::Continue {
                return result;
            }
        }
        Visit::Continue
    }

    pub(super) fn change_mip_col_bound(&mut self, col: usize, value: f64, upper: bool) -> Visit {
        let tol = self.primal_tolerance();
        let value = if self.integrality[col] == HighsVarType::Continuous {
            value
        } else if upper {
            (value + tol).floor()
        } else {
            (value - tol).ceil()
        };
        let bound = if upper { &mut self.col_upper[col] } else { &mut self.col_lower[col] };
        if *bound == value {
            return Visit::Continue;
        }
        let old = std::mem::replace(bound, value);
        let difference = self.col_upper[col] - self.col_lower[col];
        if difference < -tol {
            return Visit::Infeasible;
        }
        if difference <= 0.0 && !self.col_lower[col].is_finite() {
            return Visit::Unbounded;
        }
        let update = if upper { SumUpdate::Upper(old) } else { SumUpdate::Lower(old) };
        self.update_relaxed_bound(col, update, upper);
        if difference == 0.0 {
            return self.clique_fix_col(col, self.col_lower[col]);
        }
        Visit::Continue
    }

    pub(super) fn transform_mip_col(&mut self, col: usize, scale: f64, constant: f64) -> Visit {
        self.clique_eliminate_col(col);
        self.reductions.push(Reduction::LinearTransform {
            col: self.columns[col] as usize, scale, constant,
        });
        let entries: Vec<_> = self.matrix.column(col).collect();
        if constant != 0.0 {
            let lower = self.col_lower[col];
            let upper = self.col_upper[col];
            self.col_lower[col] -= constant;
            self.col_upper[col] -= constant;
            for &slot in &entries {
                self.update_sum(col, slot, SumUpdate::Lower(lower));
                self.update_sum(col, slot, SumUpdate::Upper(upper));
            }
            let lower = self.implied.lower[col];
            let upper = self.implied.upper[col];
            self.implied.lower[col] -= constant;
            self.implied.upper[col] -= constant;
            for &slot in &entries {
                self.update_sum(col, slot, SumUpdate::ImpliedLower(lower, self.implied.lower_source[col]));
                self.update_sum(col, slot, SumUpdate::ImpliedUpper(upper, self.implied.upper_source[col]));
            }
        }
        self.col_lower[col] /= scale;
        self.col_upper[col] /= scale;
        self.implied.lower[col] /= scale;
        self.implied.upper[col] /= scale;
        if scale < 0.0 {
            std::mem::swap(&mut self.col_lower[col], &mut self.col_upper[col]);
            std::mem::swap(&mut self.implied.lower[col], &mut self.implied.upper[col]);
            std::mem::swap(&mut self.implied.lower_source[col], &mut self.implied.upper_source[col]);
        }
        self.offset += self.col_cost[col] * constant;
        self.col_cost[col] *= scale;
        for slot in entries {
            let (row, _, value) = self.matrix.entry(slot);
            self.matrix.set_value(slot, value * scale);
            let shift = value * constant;
            if self.row_lower[row] != -INF {
                self.row_lower[row] -= shift;
            }
            if self.row_upper[row] != INF {
                self.row_upper[row] -= shift;
            }
        }
        let result = self.change_mip_col_bounds(col, self.col_lower[col], self.col_upper[col]);
        self.mark_changed_col(col);
        result
    }

    fn mip_column_dual_fixing(&mut self, col: usize, stop: &impl Fn(usize) -> bool) -> Visit {
        let cost = self.col_cost[col];
        let mut locks = [usize::from(cost < 0.0), usize::from(cost > 0.0)];
        let mut rows = [None; 2];
        for slot in self.matrix.column(col) {
            let (row, _, a) = self.matrix.entry(slot);
            let sides = [
                self.row_lower[row].is_finite(),
                self.row_upper[row].is_finite(),
            ];
            for i in 0..2 {
                if sides[if a > 0.0 { i } else { 1 - i }] {
                    locks[i] += 1;
                    rows[i] = Some(row);
                }
            }
            if locks[0] > 1 && locks[1] > 1 {
                break;
            }
        }
        let tol = self.options.dual_feasibility_tolerance;
        let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
        if locks[0] == 0 || locks[1] == 0 {
            return if locks[0] == 0 {
                if cost > tol || lo.is_finite() {
                    self.fix_dual_endpoint(col, false)
                } else {
                    Visit::Continue
                }
            } else if cost < -tol || hi.is_finite() {
                self.fix_dual_endpoint(col, true)
            } else {
                Visit::Continue
            };
        }
        let single = [
            rows[0].filter(|_| locks[0] == 1),
            rows[1].filter(|_| locks[1] == 1),
        ];
        let equation = single.into_iter().flatten().find(|&row| self.row_lower[row] == self.row_upper[row]);
        if let Some(row) = equation.filter(|&row| !self.single_equation_checked[row]) {
            let result = self.fix_single_equation(row);
            self.single_equation_checked[row] = true;
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        } else if lo.is_finite() && hi.is_finite() {
            for (row, direction) in single.into_iter().zip([1.0, -1.0]) {
                if let Some(row) = row {
                    let result = self.mip_substitute_binary(row, col, direction, stop);
                    if result != Visit::Continue || self.deleted_cols[col] {
                        return result;
                    }
                }
            }
        }
        let tol = self.primal_tolerance();
        let integer = self.integrality[col] != HighsVarType::Continuous;
        for (upper, bound, other, direction) in [(true, hi, lo, 1.0), (false, lo, hi, -1.0)] {
            if direction * cost < 0.0 {
                continue;
            }
            let value = self.worst_case_bound(col, !upper);
            let signed = direction * value;
            if signed != -INF
                && (signed >= direction * bound - tol || signed.abs() > tol / K_HIGHS_TINY)
            {
                continue;
            }
            let signed = signed.max(direction * other);
            if signed < direction * bound - tol {
                if signed == direction * other {
                    return self.fix_dual_endpoint(col, !upper);
                }
                if integer {
                    let value = direction * signed;
                    let update = if upper {
                        SumUpdate::Upper(std::mem::replace(&mut self.col_upper[col], value))
                    } else {
                        SumUpdate::Lower(std::mem::replace(&mut self.col_lower[col], value))
                    };
                    self.update_changed_bound(col, update);
                }
            }
            break;
        }
        Visit::Continue
    }

    fn mip_substitute_binary(
        &mut self,
        row: usize,
        col: usize,
        direction: f64,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        if self.row_sizes[row] > 1000 {
            return Visit::Continue;
        }
        let tol = self.primal_tolerance();
        let (lhs, rhs) = (self.row_lower[row], self.row_upper[row]);
        let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
        if self.ranged(row) {
            let slot = self.matrix.find(row, col).expect("locked column");
            let width = self.matrix.entry(slot).2.abs() * (HighsCDouble::from(hi) - lo);
            if width > HighsCDouble::from(rhs) - lhs + 2.0 * tol {
                return Visit::Continue;
            }
        }
        let (endpoint, offset) = if direction > 0.0 { (hi, lo) } else { (lo, hi) };
        let terms: Vec<_> = self.matrix.row_preorder(row).collect();
        let sum = row as HighsInt;
        for entry in terms {
            let other = entry.index as usize;
            if other == col
                || self.integrality[other] != HighsVarType::Integer
                || self.col_lower[other] != 0.0
                || self.col_upper[other] != 1.0
            {
                continue;
            }
            let bounds = self.implied.view(&self.col_lower, &self.col_upper);
            let a = entry.value;
            let c = entry.index;
            if (rhs.is_finite()
                && self
                    .bounds
                    .get_residual_sum_upper_orig(&bounds, sum, c, a, -1, 0.0, 0.0)
                    > rhs + tol)
                || (lhs.is_finite()
                    && self
                        .bounds
                        .get_residual_sum_lower_orig(&bounds, sum, c, a, -1, 0.0, 0.0)
                        < lhs - tol)
            {
                continue;
            }
            let implied = self.mip_conditional_column_bound(col, other, direction < 0.0);
            if direction * implied >= direction * endpoint - tol {
                let result = self.replace_mip_column(col, other, offset, endpoint - offset);
                return if result == Visit::Continue {
                    self.check(stop)
                } else {
                    result
                };
            }
        }
        Visit::Continue
    }

    fn mip_conditional_column_bound(&mut self, col: usize, binary: usize, upper: bool) -> f64 {
        // The reference scans the shorter column and looks up the other
        // term in its row tree. Ties scan the conditioning binary.
        let scan_col = if self.col_sizes[col] < self.col_sizes[binary] {
            col
        } else {
            binary
        };
        let value_when_fixed = 1.0;
        let mut implied = if upper { INF } else { -INF };
        let entries: Vec<_> = self
            .matrix
            .column(scan_col)
            .map(|p| self.matrix.entry(p))
            .collect();
        for (row, _, a) in entries {
            let bound_side = |coefficient: f64| {
                if upper == (coefficient > 0.0) {
                    self.row_upper[row]
                } else {
                    self.row_lower[row]
                }
            };
            if scan_col == col && !bound_side(a).is_finite() {
                continue;
            }
            let target = if scan_col == col { binary } else { col };
            let Some(other) = self.matrix.find(row, target) else {
                continue;
            };
            let b = self.matrix.entry(other).2;
            let (coef, cond) = if scan_col == col { (a, b) } else { (b, a) };
            let side = if upper == (coef > 0.0) {
                self.row_upper[row]
            } else {
                self.row_lower[row]
            };
            if !side.is_finite() {
                continue;
            }
            let bounds = self.implied.view(&self.col_lower, &self.col_upper);
            let res = if upper == (coef > 0.0) {
                self.bounds.get_residual_sum_lower_orig(
                    &bounds,
                    row as HighsInt,
                    col as HighsInt,
                    coef,
                    binary as HighsInt,
                    cond,
                    value_when_fixed,
                )
            } else {
                self.bounds.get_residual_sum_upper_orig(
                    &bounds,
                    row as HighsInt,
                    col as HighsInt,
                    coef,
                    binary as HighsInt,
                    cond,
                    value_when_fixed,
                )
            };
            if !res.is_finite() {
                continue;
            }
            let mut value = f64::from((HighsCDouble::from(side) - res) / coef);
            if self.integrality[col] != HighsVarType::Continuous {
                let tol = self.primal_tolerance();
                value = if upper {
                    (value + tol).floor()
                } else {
                    (value - tol).ceil()
                };
            }
            implied = if upper {
                implied.min(value)
            } else {
                implied.max(value)
            };
        }
        implied
    }

    pub(super) fn replace_mip_column(&mut self, col: usize, stay: usize, offset: f64, scale: f64) -> Visit {
        let result = self.clique_substitute_col(col, stay, offset, scale);
        if result != Visit::Continue {
            return result;
        }
        self.reductions.push(Reduction::Doubleton(Doubleton {
            row: Doubleton::ROWLESS,
            subst: self.columns[col] as usize,
            stay: self.columns[stay] as usize,
            subst_coef: 1.0,
            stay_coef: -scale,
            rhs: offset,
            row_side: None,
            subst_cost: 0.0,
            lower_tightened: false,
            upper_tightened: false,
            subst_entries: Vec::new(),
        }));
        self.deleted_cols[col] = true;
        self.col_in_queue[col] = true;
        self.removed_cols += 1;
        while let Some(slot) = self.matrix.column_head(col) {
            let (row, _, coef) = self.matrix.entry(slot);
            self.unlink(slot);
            self.shift_row(row, -HighsCDouble::from(coef) * offset);
            if !self.add_coefficient(row, stay, scale * coef) {
                return Visit::Unsupported;
            }
            self.rekey_equation(row);
        }
        let cost = std::mem::take(&mut self.col_cost[col]);
        if cost != 0.0 {
            self.offset += cost * offset;
            self.col_cost[stay] += scale * cost;
            if self.col_cost[stay].abs() <= self.options.small_matrix_value {
                self.col_cost[stay] = 0.0;
            }
        }
        Visit::Continue
    }
}

fn fractionality(value: f64) -> f64 {
    (value - value.round()).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dominance_needs_a_dual_bound_independent_of_the_column() {
        let mut model = HighsLp::new();
        model.num_col_ = 2;
        model.num_row_ = 1;
        model.col_cost_ = vec![1001.0, -1002.0];
        model.col_lower_ = vec![0.0, 0.0];
        model.col_upper_ = vec![INF, 1.0];
        model.row_lower_ = vec![-INF];
        model.row_upper_ = vec![0.0];
        model.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Integer];
        model.set_matrix_dimensions();
        model.a_matrix_.start_ = vec![0, 1, 2];
        model.a_matrix_.index_ = vec![0, 0];
        model.a_matrix_.value_ = vec![-1.0, 1.0];

        let options = HighsOptions::default();
        let mut scan = RowScan::new(&model, &[0, 1], &[0], &options, &[]);
        scan.change_dual(0, -1001.0, 0, false);
        assert!(scan.mip_column_dominance(0, true, &|_| false) == Visit::Continue);
        assert!(!scan.deleted_cols[0]);
    }
}
