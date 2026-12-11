//! Continuous column rules from HPresolve.cpp and HPresolveDualFixing.cpp (MIT).

use super::*;

struct StuffCandidates {
    columns: Vec<(usize, f64)>,
    sums: [HighsCDouble; 2],
    finite: [bool; 2],
    integers: usize,
    min_weight: f64,
    max_weight: f64,
}

impl RowScan<'_> {
    pub(super) fn propagate_dual(&mut self, col: usize) {
        let lower = self.strictly_implied(col, false);
        let upper = self.strictly_implied(col, true);
        if !lower && !upper {
            return;
        }
        let entries: Vec<_> = self
            .matrix
            .column(col)
            .map(|slot| {
                let (row, _, value) = self.matrix.entry(slot);
                let lo_inf = self.row_dual_lower[row] == -INF;
                let hi_inf = self.row_dual_upper[row] == INF;
                if value > 0.0 {
                    (row, value, lo_inf, hi_inf)
                } else {
                    (row, value, hi_inf, lo_inf)
                }
            })
            .collect();
        let nlo = entries.iter().filter(|entry| entry.2).count();
        let nhi = entries.iter().filter(|entry| entry.3).count();
        let tol = self.options.dual_feasibility_tolerance;
        // Original dual row sides are zero or infinite, so a finite
        // residual activity excluding the current row is exactly zero.
        for (row, value, lo_inf, hi_inf) in entries {
            if upper && nlo == usize::from(lo_inf) {
                self.imply_dual(row, col, value, value > 0.0, tol);
            }
            if lower && nhi == usize::from(hi_inf) {
                self.imply_dual(row, col, value, value < 0.0, tol);
            }
        }
    }

    fn imply_dual(&mut self, row: usize, col: usize, value: f64, upper: bool, tol: f64) {
        let bound = f64::from(HighsCDouble::from(self.col_cost[col]) / value);
        if bound.abs() * K_HIGHS_TINY > tol {
            return;
        }
        if (upper && bound < self.dual.upper[row] - 1000.0 * tol)
            || (!upper && bound > self.dual.lower[row] + 1000.0 * tol)
        {
            self.change_dual(row, bound, col as HighsInt, upper);
        }
    }

    pub(super) fn change_dual(&mut self, row: usize, value: f64, col: HighsInt, upper: bool) {
        let was_free = self.dual_side(row).is_some();
        let (old, _) = self.dual.set(row, value, col, upper);
        let tol = self.options.dual_feasibility_tolerance;
        let (was_strict, strict) = if upper {
            (old < -tol, value < -tol)
        } else {
            (old > tol, value > tol)
        };
        if !was_strict && strict {
            self.mark_changed_row(row);
        }
        let now_free = !was_free && self.dual_side(row).is_some();
        let effective = if upper {
            old.min(value) < self.row_dual_upper[row]
        } else {
            old.max(value) > self.row_dual_lower[row]
        };
        if now_free || effective {
            let cols: Vec<_> = self
                .matrix
                .row_preorder(row)
                .map(|entry| entry.index as usize)
                .collect();
            for col in cols {
                self.mark_changed_col(col);
                if now_free && self.is_implied_free(col) {
                    self.opportunities.push((row, col));
                }
            }
        }
        if was_strict && !strict && self.row_lower[row] != self.row_upper[row] {
            self.reset_implied_from_row(row);
        }
    }

    pub(super) fn strictly_implied(&self, col: usize, upper: bool) -> bool {
        let tol = self.primal_tolerance();
        let margin = if self.col_sizes[col] == 1 { -tol } else { tol };
        self.implied_with_margin(col, upper, margin)
    }

    pub(super) fn implied_with_margin(&self, col: usize, upper: bool, margin: f64) -> bool {
        if upper {
            self.col_upper[col] == INF || self.implied.upper[col] < self.col_upper[col] - margin
        } else {
            self.col_lower[col] == -INF || self.implied.lower[col] > self.col_lower[col] + margin
        }
    }

    pub(super) fn reset_dual_from_col(&mut self, col: usize) {
        let rows = std::mem::take(&mut self.dual.by_row[col]);
        for row in rows {
            self.reset_dual_from_row(col, row);
        }
    }

    fn reset_dual_from_row(&mut self, col: usize, row: usize) {
        if self.deleted_rows[row] {
            self.dual.by_row[col].remove(&row);
            return;
        }
        if self.dual.lower_source[row] == col as HighsInt {
            self.change_dual(row, -INF, -1, false);
        }
        if self.dual.upper_source[row] == col as HighsInt {
            self.change_dual(row, INF, -1, true);
        }
    }

    pub(super) fn clear_implied_dual(&mut self, row: usize) {
        if self.dual.lower_source[row] != -1 {
            self.change_dual(row, -INF, -1, false);
        }
        if self.dual.upper_source[row] != -1 {
            self.change_dual(row, INF, -1, true);
        }
    }

    pub(super) fn reset_lost_dual_side(&mut self, col: usize, upper: bool) {
        if self.dual.by_row[col].is_empty() || self.strictly_implied(col, upper) {
            return;
        }
        let rows: Vec<_> = self
            .matrix
            .column(col)
            .map(|slot| self.matrix.entry(slot))
            .collect();
        for (row, _, coef) in rows {
            if upper == (coef > 0.0) {
                if self.dual.upper_source[row] == col as HighsInt {
                    self.change_dual(row, INF, -1, true);
                }
            } else if self.dual.lower_source[row] == col as HighsInt {
                self.change_dual(row, -INF, -1, false);
            }
        }
    }

    pub(super) fn independent_dual_bounds(&self, row: usize, col: usize) -> (f64, f64) {
        // A column cannot use a bound derived from its own dual constraint.
        let orig_lower = self.row_dual_lower[row];
        let orig_upper = self.row_dual_upper[row];
        let lower = if self.dual.lower_source[row] == col as HighsInt {
            orig_lower
        } else {
            orig_lower.max(self.dual.lower[row])
        };
        let upper = if self.dual.upper_source[row] == col as HighsInt {
            orig_upper
        } else {
            orig_upper.min(self.dual.upper[row])
        };
        (lower, upper)
    }

    pub(super) fn dual_coefficient_changed(&mut self, row: usize, col: usize, old: f64, new: f64) {
        if self.dual.by_row[col].is_empty() {
            return;
        }
        let (lower, upper) = self.independent_dual_bounds(row, col);
        let contributions = |a| {
            if a == 0.0 {
                [0.0, 0.0]
            } else if a > 0.0 {
                [a * lower, a * upper]
            } else {
                [a * upper, a * lower]
            }
        };
        let [lo, hi] = contributions(old);
        let [new_lo, new_hi] = contributions(new);
        // The reference compares infinite-contribution counts separately
        // from the finite part of each activity.
        let finite = |a: f64| if a.is_finite() { a } else { 0.0 };
        let valid = !self.deleted_cols[col]
            && (new_lo.is_infinite() <= lo.is_infinite())
            && finite(new_lo) >= finite(lo)
            && (new_hi.is_infinite() <= hi.is_infinite())
            && finite(new_hi) <= finite(hi);
        if valid {
            self.reset_dual_from_row(col, row)
        } else {
            self.reset_dual_from_col(col)
        }
    }

    fn visit_live_column(
        &mut self,
        col: usize,
        rules: &ColumnRules,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let singleton = self.col_sizes[col] == 1;
        if singleton {
            let slot = self.matrix.column_head(col).expect("singleton coefficient");
            let (row, _, _) = self.matrix.entry(slot);
            if self.row_sizes[row] == 1 {
                let result = self.visit(row, stop, true);
                if result == Visit::Continue && !self.deleted_cols[col] {
                    debug_assert_eq!(self.col_sizes[col], 0);
                    return self.visit_empty_column(col, stop);
                }
                return result;
            }
        }
        if rules.dominated {
            return Visit::Unsupported;
        }
        if rules.dual_fixing {
            let before = self.removed_cols;
            let result = self.dual_fixing(col);
            if self.options.presolve_rule_logging {
                let rule = &mut self.log[K_PRESOLVE_RULE_DUAL_FIXING as usize];
                rule.call += 1;
                rule.col_removed += self.removed_cols - before;
            }
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        }
        if rules.stuffing {
            let before = self.removed_cols;
            let result = self.stuff_singleton(col);
            if self.options.presolve_rule_logging {
                let rule = &mut self.log[K_PRESOLVE_RULE_COL_STUFFING as usize];
                rule.call += 1;
                rule.col_removed += self.removed_cols - before;
            }
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        }
        if singleton {
            let (row, _, coef) = self.matrix.entry(self.matrix.column_head(col).unwrap());
            let result = self.propagate_column_bound(row, col, coef);
            if result != Visit::Continue {
                return result;
            }
            self.propagate_dual(col);
            if rules.free && self.dual_side(row).is_some() && self.is_implied_free(col) {
                let result = self.substitute_free(row, col, false);
                self.record_column_rule(K_PRESOLVE_RULE_FREE_COL_SUBSTITUTION, 1);
                return if result == Visit::Continue {
                    self.check(stop)
                } else {
                    result
                };
            }
            if rules.zero_cost && self.col_cost[col] == 0.0 && self.ranged(row) {
                let result = self.zero_cost_singleton(row, col, coef);
                self.record_column_rule(K_PRESOLVE_RULE_ZERO_COST_SINGLETON, 0);
                return if result == Visit::Continue {
                    self.check(stop)
                } else {
                    result
                };
            }
        } else {
            self.propagate_dual(col);
        }
        Visit::Continue
    }

    fn record_column_rule(&mut self, rule: i32, rows: HighsInt) {
        if self.options.presolve_rule_logging {
            let stats = &mut self.log[rule as usize];
            stats.call += 1;
            stats.row_removed += rows;
            stats.col_removed += 1;
        }
    }

    pub(super) fn ranged(&self, row: usize) -> bool {
        self.row_lower[row] != -INF && self.row_upper[row] != INF
    }

    pub(super) fn zero_cost_singleton(&mut self, row: usize, col: usize, coef: f64) -> Visit {
        let bounds = [self.col_lower[col], self.col_upper[col]];
        let original = [self.row_lower[row], self.row_upper[row]];
        let [a, b] = bounds.map(|bound| coef * bound);
        let projected = [original[0] - a.max(b), original[1] - a.min(b)];
        if projected.iter().any(|side| side.is_nan()) {
            return Visit::Unsupported;
        }
        let entries = self
            .matrix
            .row_sorted(row)
            .map(|entry| (self.columns[entry.index as usize] as usize, entry.value))
            .collect();
        self.reductions
            .push(Reduction::ZeroCostSingleton(ZeroCostSingleton {
                row: self.rows[row] as usize,
                col: self.columns[col] as usize,
                original,
                projected,
                bounds,
                coef,
                entries,
            }));
        self.change_row_side(row, projected[0], false);
        self.change_row_side(row, projected[1], true);
        if projected[0] != projected[1] {
            if let Some(size) = self.equation_sizes[row].take() {
                self.equations.remove(&(size, row));
            }
        }
        self.deleted_cols[col] = true;
        self.removed_cols += 1;
        self.unlink(self.matrix.column_head(col).expect("singleton coefficient"));
        Visit::Continue
    }

    pub(super) fn dual_side(&self, row: usize) -> Option<(f64, Option<Basis>)> {
        let tol = self.options.dual_feasibility_tolerance;
        let (lo, hi) = (self.row_lower[row], self.row_upper[row]);
        if lo == hi {
            Some((hi, None))
        } else if hi != INF && self.dual.upper[row] <= tol {
            Some((hi, Some(Basis::Upper)))
        } else if lo != -INF && self.dual.lower[row] >= -tol {
            Some((lo, Some(Basis::Lower)))
        } else {
            None
        }
    }

    pub(super) fn is_implied_free(&self, col: usize) -> bool {
        let tol = self.primal_tolerance();
        self.implied.lower[col] >= self.col_lower[col] - tol
            && self.implied.upper[col] <= self.col_upper[col] + tol
    }

    pub(super) fn change_original_dual(&mut self, row: usize, value: f64, upper: bool) {
        if upper {
            self.row_dual_upper[row] = value;
        } else {
            self.row_dual_lower[row] = value;
        }
        let cols: Vec<_> = self
            .matrix
            .row_preorder(row)
            .map(|nz| nz.index as usize)
            .collect();
        for col in cols {
            self.mark_changed_col(col);
        }
    }

    pub(super) fn make_implied_equation(&mut self, row: usize, at_lower: bool) {
        let (rhs, source) = if at_lower {
            (self.row_lower[row], self.dual.lower_source[row])
        } else {
            (self.row_upper[row], self.dual.upper_source[row])
        };
        self.change_row_side(row, rhs, at_lower);
        self.reductions.push(Reduction::ImpliedEquation {
            row: self.rows[row] as usize,
            at_lower,
            entries: self
                .matrix
                .row_preorder(row)
                .map(|nz| (self.columns[nz.index as usize] as usize, nz.value))
                .collect(),
        });
        if self.mip {
            return;
        }
        let col = source as usize;
        if self.col_sizes[col] != 1 {
            return;
        }
        let tol = self.options.primal_feasibility_tolerance;
        let upper = self.col_cost[col] < 0.0;
        let update = if !upper && self.col_lower[col] > self.implied.lower[col] - tol {
            SumUpdate::Lower(std::mem::replace(&mut self.col_lower[col], -INF))
        } else if upper && self.col_upper[col] < self.implied.upper[col] + tol {
            SumUpdate::Upper(std::mem::replace(&mut self.col_upper[col], INF))
        } else {
            return;
        };
        self.update_relaxed_bound(col, update, upper);
    }

    pub(super) fn update_relaxed_bound(&mut self, col: usize, update: SumUpdate, upper: bool) {
        self.update_changed_bound(col, update);
        let relaxed = match update {
            SumUpdate::Upper(old) => self.col_upper[col] > old,
            SumUpdate::Lower(old) => self.col_lower[col] < old,
            _ => false,
        };
        if !relaxed {
            return;
        }
        let links: Vec<_> = self
            .matrix
            .column(col)
            .map(|p| self.matrix.entry(p))
            .collect();
        for (row, _, value) in links {
            let lower_row_side = upper == (value > 0.0);
            if self.implied.by_row[row].is_empty() {
                continue;
            }
            let entries: Vec<_> = self.matrix.row_preorder(row).collect();
            for entry in entries {
                let c = entry.index as usize;
                if c == col || self.deleted_cols[c] {
                    continue;
                }
                let a = entry.value;
                if lower_row_side == (a > 0.0) {
                    if self.implied.lower_source[c] == row as HighsInt {
                        self.change_implied(c, -INF, -1, false);
                    }
                } else if self.implied.upper_source[c] == row as HighsInt {
                    self.change_implied(c, INF, -1, true);
                }
            }
        }
    }

    pub(super) fn substitute_free(&mut self, row: usize, col: usize, relax_dual: bool) -> Visit {
        let Some((rhs, side)) = self.dual_side(row) else {
            return Visit::Unsupported;
        };
        if relax_dual {
            match side {
                Some(Basis::Upper) => self.change_original_dual(row, INF, true),
                Some(Basis::Lower) => self.change_original_dual(row, -INF, false),
                _ => {}
            }
        }
        let pairs: Vec<_> = self
            .matrix
            .row_sorted(row)
            .map(|entry| (entry.position as usize, entry.index as usize, entry.value))
            .collect();
        let Some(pivot) = self.matrix.find(row, col) else {
            return Visit::Unsupported;
        };
        let coef = self.matrix.entry(pivot).2;
        let cost = self.col_cost[col];
        let col_entries = self
            .matrix
            .column(col)
            .map(|slot| {
                let (r, _, value) = self.matrix.entry(slot);
                (self.rows[r] as usize, value)
            })
            .collect();
        self.reductions.push(Reduction::FreeColumn(FreeColumn {
            row: self.rows[row] as usize,
            col: self.columns[col] as usize,
            rhs,
            cost,
            coef,
            side,
            row_entries: pairs
                .iter()
                .map(|&(_, c, value)| (self.columns[c] as usize, value))
                .collect(),
            col_entries,
        }));
        let multiplier = -1.0 / coef;
        self.mark_row_deleted(row);
        self.deleted_cols[col] = true;
        self.removed_cols += 1;
        let mut next = self.matrix.column_head(col);
        while let Some(slot) = next {
            next = self.matrix.column_next(slot);
            let (other, _, val) = self.matrix.entry(slot);
            if other == row {
                continue;
            }
            self.unlink(slot);
            let scale = val * multiplier;
            self.shift_row(other, HighsCDouble::from(scale) * rhs);
            for &(_, c, value) in &pairs {
                if c != col {
                    let add = scale * value;
                    if add == 0.0 || !add.is_finite() || !self.add_coefficient(other, c, add) {
                        return Visit::Unsupported;
                    }
                }
            }
            self.rekey_equation(other);
        }
        if cost != 0.0 {
            let scale = HighsCDouble::from(cost) * multiplier;
            self.offset = f64::from(self.offset - scale * rhs);
            for &(_, c, value) in &pairs {
                let new_cost = f64::from(self.col_cost[c] + scale * value);
                if !new_cost.is_finite() || !self.offset.is_finite() {
                    return Visit::Unsupported;
                }
                self.col_cost[c] = if new_cost.abs() <= self.options.small_matrix_value {
                    0.0
                } else {
                    new_cost
                };
            }
            self.col_cost[col] = 0.0;
        }
        for (slot, _, _) in pairs {
            self.unlink(slot);
        }
        Visit::Continue
    }

    fn dual_fixing(&mut self, col: usize) -> Visit {
        let cost = self.col_cost[col];
        let mut down = usize::from(cost < 0.0);
        let mut up = usize::from(cost > 0.0);
        let mut down_row = None;
        let mut up_row = None;
        for slot in self.matrix.column(col) {
            let (row, _, a) = self.matrix.entry(slot);
            if (a > 0.0 && self.row_lower[row] != -INF) || (a < 0.0 && self.row_upper[row] != INF) {
                down += 1;
                down_row = Some(row);
            }
            if (a < 0.0 && self.row_lower[row] != -INF) || (a > 0.0 && self.row_upper[row] != INF) {
                up += 1;
                up_row = Some(row);
            }
            if down > 1 && up > 1 {
                break;
            }
        }
        let tol = self.options.dual_feasibility_tolerance;
        if down == 0 || up == 0 {
            if down == 0 {
                if cost > tol || self.col_lower[col].is_finite() {
                    return self.fix_dual_endpoint(col, false);
                }
            } else if cost < -tol || self.col_upper[col].is_finite() {
                return self.fix_dual_endpoint(col, true);
            }
            return Visit::Continue;
        }
        let eq = down_row
            .filter(|&row| down == 1 && self.row_lower[row] == self.row_upper[row])
            .or_else(|| {
                up_row.filter(|&row| up == 1 && self.row_lower[row] == self.row_upper[row])
            });
        if let Some(row) = eq.filter(|&row| !self.single_equation_checked[row]) {
            let result = self.fix_single_equation(row);
            self.single_equation_checked[row] = true;
            if result != Visit::Continue || self.deleted_cols[col] {
                return result;
            }
        }
        let tol = self.options.primal_feasibility_tolerance;
        let lo = self.col_lower[col];
        let hi = self.col_upper[col];
        let new_hi = if cost >= 0.0 {
            self.worst_case_bound(col, false)
        } else {
            INF
        };
        if new_hi == -INF || (new_hi < hi - tol && new_hi.abs() <= tol / K_HIGHS_TINY) {
            if new_hi.max(lo) < hi - tol && new_hi <= lo {
                return self.fix_dual_endpoint(col, false);
            }
        } else if cost <= 0.0 {
            let new_lo = self.worst_case_bound(col, true);
            if (new_lo == INF || (new_lo > lo + tol && new_lo.abs() <= tol / K_HIGHS_TINY))
                && new_lo.min(hi) > lo + tol
                && new_lo >= hi
            {
                return self.fix_dual_endpoint(col, true);
            }
        }
        Visit::Continue
    }

    pub(super) fn fix_dual_endpoint(&mut self, col: usize, upper: bool) -> Visit {
        let (value, status) = if upper {
            (self.col_upper[col], Basis::Upper)
        } else {
            (self.col_lower[col], Basis::Lower)
        };
        if !value.is_finite() {
            return Visit::Unbounded;
        }
        self.fix_col(col, value, self.col_cost[col], status)
    }

    pub(super) fn stuff_singleton(&mut self, col: usize) -> Visit {
        if self.deleted_cols[col]
            || self.col_sizes[col] != 1
            || self.col_lower[col] == self.col_upper[col]
        {
            return Visit::Continue;
        }
        let (row, _, _) = self.matrix.entry(self.matrix.column_head(col).unwrap());
        if !(2..=1000).contains(&self.row_sizes[row]) || self.ranged(row) {
            return Visit::Continue;
        }
        self.stuff_row(row)
    }

    fn stuff_row(&mut self, row: usize) -> Visit {
        let before = self.removed_cols;
        for (rhs, direction) in [(self.row_upper[row], 1.0), (self.row_lower[row], -1.0)] {
            if !rhs.is_finite() {
                continue;
            }
            let result = self.stuff_side(row, rhs * direction, direction);
            if result != Visit::Continue {
                return result;
            }
        }
        if self.removed_cols > before {
            crate::io::highs_io::highs_log_dev(
                &self.options.log_options,
                crate::lp_data::hconst::HighsLogType::Detailed,
                "Singleton column stuffing fixed %d columns\n",
                &[crate::cxx::printf::Arg::I(
                    (self.removed_cols - before) as i64,
                )],
            );
        }
        Visit::Continue
    }

    fn stuff_candidates(&self, row: usize, direction: f64, allow_integer: bool) -> StuffCandidates {
        let mut result = StuffCandidates {
            columns: Vec::with_capacity(self.row_sizes[row]),
            sums: [HighsCDouble::default(); 2],
            finite: [true; 2],
            integers: 0,
            min_weight: INF,
            max_weight: -INF,
        };
        for entry in self.matrix.row_preorder(row) {
            let col = entry.index as usize;
            let a = entry.value * direction;
            let (mut lo, mut hi) = (self.col_lower[col], self.col_upper[col]);
            if self.col_sizes[col] == 1 && lo != hi {
                let integer = self.mip && self.integrality[col] == HighsVarType::Integer;
                let cost = self.col_cost[col];
                let wants_stuffing = if a > 0.0 { cost < 0.0 } else { cost > 0.0 };
                let candidate = wants_stuffing && (allow_integer || !integer);
                if candidate || !wants_stuffing {
                    if a > 0.0 {
                        hi = lo;
                    } else {
                        lo = hi;
                    }
                }
                if candidate {
                    result.columns.push((col, a));
                    result.integers += usize::from(integer);
                    result.min_weight = result.min_weight.min(a.abs());
                    result.max_weight = result.max_weight.max(a.abs());
                }
            }
            if a < 0.0 {
                std::mem::swap(&mut lo, &mut hi);
            }
            for (i, bound) in [lo, hi].into_iter().enumerate() {
                result.finite[i] &= bound.is_finite();
                if result.finite[i] {
                    result.sums[i] += HighsCDouble::from(a) * bound;
                }
            }
            if !result.finite[0] && !result.finite[1] {
                break;
            }
        }
        result
    }

    fn stuff_side(&mut self, row: usize, rhs: f64, direction: f64) -> Visit {
        let mut candidates = self.stuff_candidates(row, direction, true);
        if candidates.finite[0] || candidates.finite[1] {
            if candidates.integers > 0 && candidates.integers == candidates.columns.len()
                && candidates.min_weight != candidates.max_weight
            {
                return Visit::Continue;
            }
        }
        if candidates.integers > 0 && (candidates.integers != candidates.columns.len()
            || (!candidates.finite[0] && !candidates.finite[1]))
        {
            candidates = self.stuff_candidates(row, direction, false);
        }
        let StuffCandidates { columns: mut candidates, mut sums, finite, .. } = candidates;
        if !finite[0] && !finite[1] {
            return Visit::Continue;
        }
        crate::ext::pdqsort::pdqsort(&mut candidates, |&(c, a), &(d, b)| {
            self.col_cost[c] / a < self.col_cost[d] / b
        });
        let tol = self.primal_tolerance();
        for (col, a) in candidates {
            let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
            if !lo.is_finite() || !hi.is_finite() {
                break;
            }
            let delta = a.abs() * (HighsCDouble::from(hi) - HighsCDouble::from(lo));
            let result = if finite[1] && delta - (rhs - sums[1]) <= tol {
                self.clique_eliminate_col(col);
                self.fix_dual_endpoint(col, a > 0.0)
            } else if finite[0] && delta - (sums[0] - rhs) <= tol {
                self.clique_eliminate_col(col);
                self.fix_dual_endpoint(col, a < 0.0)
            } else {
                Visit::Continue
            };
            if result != Visit::Continue {
                return result;
            }
            for i in 0..2 {
                if finite[i] {
                    sums[i] += delta
                }
            }
        }
        Visit::Continue
    }

    pub(super) fn worst_case_bound(&self, col: usize, upper: bool) -> f64 {
        let mut tight: f64 = if upper { INF } else { -INF };
        let bounds = self.implied.view(&self.col_lower, &self.col_upper);
        for slot in self.matrix.column(col) {
            let (row, _, a) = self.matrix.entry(slot);
            let rhs = upper == (a > 0.0);
            let side = if rhs {
                self.row_upper[row]
            } else {
                self.row_lower[row]
            };
            if !side.is_finite() {
                continue;
            }
            let activity = if rhs {
                self.bounds.get_residual_sum_upper(
                    &bounds,
                    row as HighsInt,
                    col as HighsInt,
                    a,
                    -1,
                    0.0,
                    0.0,
                )
            } else {
                self.bounds.get_residual_sum_lower(
                    &bounds,
                    row as HighsInt,
                    col as HighsInt,
                    a,
                    -1,
                    0.0,
                    0.0,
                )
            };
            let mut value = if activity.is_finite() {
                f64::from((HighsCDouble::from(side) - activity) / a)
            } else if upper {
                -INF
            } else {
                INF
            };
            if self.mip && self.integrality[col] != HighsVarType::Continuous {
                let tol = self.primal_tolerance() / a.abs().max(1.0);
                value = if upper { (value + tol).floor() } else { (value - tol).ceil() };
            }
            tight = if upper {
                tight.min(value)
            } else {
                tight.max(value)
            };
        }
        tight
    }

    pub(super) fn fix_single_equation(&mut self, row: usize) -> Visit {
        let admissible = |col: usize, direction: f64| {
            direction * self.col_cost[col] >= 0.0
                && self.matrix.column(col).all(|slot| {
                    let (other, _, val) = self.matrix.entry(slot);
                    if other == row {
                        return true;
                    }
                    let sum = other as HighsInt;
                    let tol = self.primal_tolerance();
                    if self.bounds.get_sum_lower(sum, 0.0) >= self.row_lower[other] - tol
                        && self.bounds.get_sum_upper(sum, 0.0) <= self.row_upper[other] + tol
                    {
                        return true;
                    }
                    let sense = if self.row_lower[other] == -INF && self.row_upper[other] != INF {
                        1.0
                    } else {
                        -1.0
                    };
                    !self.ranged(other) && direction * sense * val >= 0.0
                })
        };
        let entries: Vec<_> = self
            .matrix
            .row_preorder(row)
            .map(|entry| {
                let (col, val) = (entry.index as usize, entry.value);
                let direction = 1.0_f64.copysign(val);
                let mark = if admissible(col, direction) {
                    1
                } else if admissible(col, -direction) {
                    -1
                } else {
                    0
                };
                (col, val, mark)
            })
            .collect();
        let mut activity = [HighsCDouble::default(); 4];
        let mut finite = [true; 4];
        let mut present = [false; 2];
        for &(col, val, mark) in &entries {
            present[0] |= mark < 0;
            present[1] |= mark > 0;
            let continuous = self.integrality.get(col).map_or(true, |&kind| kind == HighsVarType::Continuous);
            for (direction, slot) in [
                (1.0, usize::from(mark > 0 && continuous)),
                (-1.0, 2 + usize::from(mark < 0 && continuous)),
            ] {
                let sign = if slot % 2 == 0 { direction } else { -direction };
                let bound = if sign * val > 0.0 {
                    self.col_upper[col]
                } else {
                    self.col_lower[col]
                };
                finite[slot] &= bound.is_finite();
                if finite[slot] {
                    activity[slot] += HighsCDouble::from(val) * bound
                }
            }
        }
        let tol = self.primal_tolerance();
        let rhs = self.row_lower[row];
        let direction =
            if present[0] && finite[0] && finite[1] && activity[0] + activity[1] <= rhs + tol {
                1
            } else if present[1] && finite[2] && finite[3] && activity[2] + activity[3] >= rhs - tol
            {
                -1
            } else {
                return Visit::Continue;
            };
        for (col, val, mark) in entries {
            if direction * mark < 0 {
                let result = self.fix_dual_endpoint(col, f64::from(direction) * val > 0.0);
                if result != Visit::Continue {
                    return result;
                }
            }
        }
        Visit::Continue
    }

    pub(super) fn visit_column(
        &mut self,
        col: usize,
        rules: &ColumnRules,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
        let cost = self.col_cost[col];
        let diff = hi - lo;
        if diff <= 0.0 {
            if diff < -self.primal_tolerance() {
                return Visit::Infeasible;
            }
            if !lo.is_finite() {
                return Visit::Unbounded;
            }
            let result = self.fix_col(col, lo, cost, Basis::Nonbasic);
            if result != Visit::Continue {
                return result;
            }
            if self.options.presolve_rule_logging {
                let rule = &mut self.log[K_PRESOLVE_RULE_FIXED_COL as usize];
                rule.call += 1;
                rule.col_removed += 1;
            }
        } else if self.col_sizes[col] == 0 {
            return self.visit_empty_column(col, stop);
        } else if self.mip {
            return self.visit_mip_column(col, rules, stop);
        } else {
            return self.visit_live_column(col, rules, stop);
        }
        self.check(stop)
    }

    pub(super) fn visit_empty_column(&mut self, col: usize, stop: &impl Fn(usize) -> bool) -> Visit {
        let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
        let rule = &mut self.log[K_PRESOLVE_RULE_EMPTY_COL as usize];
        rule.call += HighsInt::from(self.options.presolve_rule_logging);
        let Some((cost, value)) = empty_col(
            self.col_cost[col],
            lo,
            hi,
            self.options.dual_feasibility_tolerance,
        ) else {
            return Visit::Unbounded;
        };
        rule.col_removed += HighsInt::from(self.options.presolve_rule_logging);
        let result = self.fix_col(col, value, cost, empty_col_status(cost, lo, hi));
        if result == Visit::Continue { self.check(stop) } else { result }
    }
}
