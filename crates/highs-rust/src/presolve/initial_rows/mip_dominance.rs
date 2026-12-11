//! Pairwise column dominance from HPresolveDominatedCols.cpp (MIT).

use super::*;
use crate::mip::highs_clique_table::CliqueVar;
use crate::util::highs_hash::HighsHashHelpers;
use crate::cxx::printf::Arg;
use crate::lp_data::hconst::HighsLogType;

#[derive(Default)]
struct RequiredRows {
    first: Option<(usize, f64)>,
    second: Option<(usize, f64)>,
    positive: bool,
}

impl RequiredRows {
    fn key(&self) -> (HighsInt, HighsInt) {
        let index = |entry: Option<(usize, f64)>| entry.map_or(-1, |(row, _)| row as HighsInt);
        (index(self.first), index(self.second))
    }
}

#[derive(Default)]
struct Work {
    units: u64,
    fixes: u64,
    tightenings: u64,
    sources: Option<(usize, HighsInt)>,
    slots: Vec<usize>,
}

impl RowScan<'_> {
    pub(super) fn mip_dominated_columns(
        &mut self,
        after_probing: bool,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let clique_columns = if after_probing {
            self.probing_state.as_ref().map(|state| state.clique_columns(self.columns, &self.reductions))
        } else {
            None
        };
        let mut signature = vec![[0u64; 2]; self.columns.len()];
        for (row, col, coefficient) in self.matrix.entries() {
            let bit = 1u64 << (HighsHashHelpers::hash(&self.row_index[row]) >> 58);
            let mut sides = [self.row_lower[row] != -INF, self.row_upper[row] != INF];
            if coefficient < 0.0 {
                sides.swap(0, 1);
            }
            for (bucket, present) in signature[col].iter_mut().zip(sides) {
                if present {
                    *bucket |= bit;
                }
            }
        }
        let mut ordered = Vec::new();
        for col in 0..self.columns.len() {
            if self.deleted_cols[col] {
                continue;
            }
            for direction in [-1, 1] {
                let rows = self.required_dominance_rows(col, direction);
                if rows.positive {
                    ordered.push((rows.key(), col, direction));
                }
            }
        }
        ordered.sort_unstable();
        let mut work = Work::default();
        let work_base = (self.col_sizes.iter().sum::<usize>() as u64 * 10).max(10_000_000);
        let limit = |work: &Work| work_base + 10_000 * (work.fixes + work.tightenings);
        let mut start = 0;
        'groups: while start < ordered.len() {
            let key = ordered[start].0;
            let end = start + ordered[start..].partition_point(|entry| entry.0 == key);
            for &(_, col, direction) in &ordered[start..end] {
                if work.units > limit(&work) {
                    break 'groups;
                }
                if self.deleted_cols[col] {
                    continue;
                }
                let required = self.required_dominance_rows(col, direction);
                if !required.positive {
                    continue;
                }
                let (row, coef) = required.first.unwrap();
                let filter = if end - start > 1 && required.key() == key { key.1 } else { -1 };
                if work.sources != Some((row, filter)) {
                    work.slots.clear();
                    let entries: Vec<_> = self.matrix.row_sorted(row).collect();
                    work.units += entries.len() as u64;
                    for entry in entries {
                        if filter >= 0 {
                            work.units += 1;
                            if self.matrix.find(filter as usize, entry.index as usize).is_none() {
                                continue;
                            }
                        }
                        work.slots.push(entry.position as usize);
                    }
                    work.sources = Some((row, filter));
                }
                let clique_literal = clique_columns.as_ref().and_then(|columns| {
                    let table = self.probing_state.as_ref()?.cliques();
                    let literal = CliqueVar { col: columns[col], val: direction > 0 };
                    (literal.col >= 0
                        && self.integrality[col] == HighsVarType::Integer
                        && self.col_lower[col] == 0.0 && self.col_upper[col] == 1.0
                        && table.num_literal_cliques(literal) != 0).then_some(literal)
                });
                let sig = oriented_signs(signature[col], direction);
                for position in 0..work.slots.len() {
                    work.units += 1;
                    let slot = work.slots[position];
                    let (other_row, other, value) = self.matrix.entry(slot);
                    if other_row != row || value == 0.0 || other == col || self.deleted_cols[other] {
                        continue;
                    }
                    for multiplier in [1, -1] {
                        let other_direction = direction * multiplier;
                        let other_sig = oriented_signs(signature[other], other_direction);
                        if (!sig[0] & other_sig[0]) != 0 || (sig[1] & !other_sig[1]) != 0 {
                            continue;
                        }
                        let (current_row, _, value) = self.matrix.entry(slot);
                        if value == 0.0 || current_row != row {
                            break;
                        }
                        let scale = f64::from(direction);
                        let other_scale = f64::from(other_direction);
                        if !self.dominates_entry(row, scale * coef, other_scale * value) {
                            continue;
                        }
                        if let Some((second, coefficient)) = required.second {
                            if !self.deleted_rows[second] {
                                work.units += 1;
                                let Some(pos) = self.matrix.find(second, other) else { continue };
                                if !self.dominates_entry(second, scale * coefficient, other_scale * self.matrix.entry(pos).2) {
                                    continue;
                                }
                            }
                        }
                        let implied = self.implied_with_margin(col, direction > 0, -self.primal_tolerance());
                        let kind = self.integrality[col];
                        let other_kind = self.integrality[other];
                        let same_type = (kind != HighsVarType::Continuous && other_kind != HighsVarType::Continuous)
                            || (kind != HighsVarType::Integer && other_kind != HighsVarType::Integer);
                        let dominating_bound = if direction > 0 { self.col_upper[col] } else { self.col_lower[col] };
                        let dominated_bound = if other_direction > 0 { self.col_lower[other] } else { self.col_upper[other] };
                        let try_fix = dominated_bound.is_finite() && (implied || clique_literal.is_some());
                        let try_tighten = same_type && (dominating_bound.is_finite() || dominated_bound.is_finite());
                        if !(try_fix || try_tighten)
                            || !self.dominates_column(col, other, scale, other_scale, &mut work)
                        {
                            continue;
                        }
                        if try_fix && (implied || clique_literal.is_some_and(|literal| {
                            let table = self.probing_state.as_ref().unwrap().cliques();
                            let columns = clique_columns.as_ref().unwrap();
                            columns[other] >= 0 && table.have_common_clique(literal, CliqueVar { col: columns[other], val: other_direction > 0 })
                        })) {
                            let result = self.fix_mip_dominance(other, other_direction < 0, &mut work, stop);
                            if result != Visit::Continue {
                                return result;
                            }
                        } else if try_tighten {
                            if dominated_bound.is_finite() {
                                let result = self.tighten_from_dominance(
                                    col, other, dominating_bound, dominated_bound,
                                    direction > 0, multiplier, &mut work, stop,
                                );
                                if result != Visit::Continue {
                                    return result;
                                }
                            }
                            if !self.deleted_cols[col] && dominating_bound.is_finite() {
                                let result = self.tighten_from_dominance(
                                    other, col, dominated_bound, dominating_bound,
                                    other_direction < 0, multiplier, &mut work, stop,
                                );
                                if result != Visit::Continue {
                                    return result;
                                }
                            }
                        }
                        if self.deleted_cols[col] || self.deleted_rows[row] || self.deleted_cols[other] {
                            break;
                        }
                    }
                    if self.deleted_cols[col] || self.deleted_rows[row] {
                        break;
                    }
                }
            }
            start = end;
        }
        let reached = work.units > limit(&work);
        crate::io::highs_io::highs_log_dev(
            &self.options.log_options,
            HighsLogType::Info,
            "Dominated columns: fixed %d columns, strengthened %d bounds, used %lld of %lld work units%s\n",
            &[
                Arg::I(work.fixes as i64),
                Arg::I(work.tightenings as i64),
                Arg::I(work.units as i64),
                Arg::I(limit(&work) as i64),
                Arg::S(if reached { b" (limit reached)" } else { b"" }),
            ],
        );
        Visit::Continue
    }

    fn required_dominance_rows(&self, col: usize, direction: i32) -> RequiredRows {
        let mut result = RequiredRows::default();
        let length = |row| (self.row_sizes[row], row);
        for slot in self.matrix.column(col) {
            let (row, _, value) = self.matrix.entry(slot);
            let scale = if self.row_upper[row] == INF { -direction } else { direction };
            if f64::from(scale) * value > 0.0 {
                result.positive = true;
            } else if !self.ranged(row) {
                continue;
            }
            if result.first.is_none_or(|(first, _)| length(row) < length(first)) {
                result.second = result.first.replace((row, value));
            } else if result.second.is_none_or(|(second, _)| length(row) < length(second)) {
                result.second = Some((row, value));
            }
        }
        result
    }

    fn dominates_entry(&self, row: usize, a: f64, b: f64) -> bool {
        let tol = self.options.small_matrix_value;
        if self.ranged(row) {
            (a - b).abs() <= tol
        } else if self.row_upper[row] == INF {
            -a <= -b + tol
        } else {
            a <= b + tol
        }
    }

    fn dominates_column(&mut self, col: usize, other: usize, a: f64, b: f64, work: &mut Work) -> bool {
        if (self.integrality[col] == HighsVarType::Integer && self.integrality[other] == HighsVarType::Continuous)
            || a * self.col_cost[col] > b * self.col_cost[other] + self.options.small_matrix_value
        {
            return false;
        }
        let rows: Vec<_> = self.matrix.column(col).map(|p| self.matrix.entry(p)).collect();
        for (row, _, value) in rows {
            work.units += 1;
            let other_value = self.matrix.find(row, other).map_or(0.0, |p| self.matrix.entry(p).2);
            if !self.dominates_entry(row, a * value, b * other_value) {
                return false;
            }
        }
        let rows: Vec<_> = self.matrix.column(other).map(|p| self.matrix.entry(p)).collect();
        for (row, _, value) in rows {
            work.units += 1;
            if self.matrix.find(row, col).is_none() && !self.dominates_entry(row, 0.0, b * value) {
                return false;
            }
        }
        true
    }

    fn fix_mip_dominance(&mut self, col: usize, upper: bool, work: &mut Work, stop: &impl Fn(usize) -> bool) -> Visit {
        work.fixes += 1;
        work.sources = None;
        let result = self.fix_dual_endpoint(col, upper);
        if result != Visit::Continue {
            return result;
        }
        let result = self.drain_singletons(stop, false);
        if result != Visit::Continue {
            return result;
        }
        self.visit_small_equations_logged(stop, false)
    }

    fn tighten_from_dominance(
        &mut self, col: usize, other: usize, bound: f64, fixed: f64,
        at_upper: bool, pattern: i32, work: &mut Work, stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        if self.col_lower[col] == self.col_upper[col] {
            return Visit::Continue;
        }
        let conditional = |scan: &mut Self, upper, worst| {
            scan.conditional_dominance_bound(col, other, fixed, pattern, upper, worst)
        };
        let (lower, upper) = if at_upper {
            let upper = conditional(self, true, false);
            let mut lower = bound.min(conditional(self, false, false));
            if self.col_cost[col] <= 0.0 {
                lower = lower.max(bound.min(conditional(self, true, true)));
            }
            (lower, upper)
        } else {
            let lower = conditional(self, false, false);
            let mut upper = bound.max(conditional(self, true, false));
            if self.col_cost[col] >= 0.0 {
                upper = upper.min(bound.max(conditional(self, false, true)));
            }
            (lower, upper)
        };
        let tolerance = self.primal_tolerance();
        for (new_value, is_upper) in [(lower, false), (upper, true)] {
            let tighter = if is_upper {
                new_value > -INF && new_value < self.col_upper[col] - tolerance
            } else {
                new_value < INF && new_value > self.col_lower[col] + tolerance
            };
            if !tighter {
                continue;
            }
            let opposite = if is_upper { self.col_lower[col] } else { self.col_upper[col] };
            if new_value == opposite {
                return self.fix_mip_dominance(col, !is_upper, work, stop);
            }
            if self.integrality[col] != HighsVarType::Continuous {
                work.tightenings += 1;
                let result = self.change_mip_col_bound(col, new_value, is_upper);
                if result != Visit::Continue {
                    return result;
                }
            }
        }
        Visit::Continue
    }

    fn conditional_dominance_bound(
        &mut self, col: usize, other: usize, fixed: f64, pattern: i32, upper: bool, worst: bool,
    ) -> f64 {
        let shorter = if self.col_sizes[col] < self.col_sizes[other] { col } else { other };
        let links: Vec<_> = self.matrix.column(shorter).map(|p| self.matrix.entry(p)).collect();
        let mut result = if upper { INF } else { -INF };
        for (row, _, value) in links {
            let side = |scan: &Self, a: f64| {
                if (a > 0.0) == upper { scan.row_upper[row] } else { scan.row_lower[row] }
            };
            if shorter == col && !side(self, value).is_finite() {
                continue;
            }
            let search = if shorter == col { other } else { col };
            let Some(p) = self.matrix.find(row, search) else { continue };
            let second = self.matrix.entry(p).2;
            let (a, b) = if shorter == col { (value, second) } else { (second, value) };
            let side = side(self, a);
            if !side.is_finite() || a.is_sign_negative() != (f64::from(pattern) * b).is_sign_negative() {
                continue;
            }
            let arrays = self.implied.view(&self.col_lower, &self.col_upper);
            let bounds = &self.bounds;
            let (row, col, other) = (row as HighsInt, col as HighsInt, other as HighsInt);
            let use_lower = ((a > 0.0) == upper) != worst;
            let residual = match (use_lower, worst) {
                (true, false) => bounds.get_residual_sum_lower_orig(&arrays, row, col, a, other, b, fixed),
                (true, true) => bounds.get_residual_sum_lower(&arrays, row, col, a, other, b, fixed),
                (false, false) => bounds.get_residual_sum_upper_orig(&arrays, row, col, a, other, b, fixed),
                (false, true) => bounds.get_residual_sum_upper(&arrays, row, col, a, other, b, fixed),
            };
            let mut value = f64::from((HighsCDouble::from(side) - residual) / a);
            if self.integrality[col as usize] != HighsVarType::Continuous && value.is_finite() {
                let tol = self.primal_tolerance() / if worst { a.abs().max(1.0) } else { 1.0 };
                value = if upper { (value + tol).floor() } else { (value - tol).ceil() };
            }
            result = if upper { result.min(value) } else { result.max(value) };
        }
        result
    }
}

fn oriented_signs(mut signatures: [u64; 2], direction: i32) -> [u64; 2] {
    if direction < 0 {
        signatures.swap(0, 1);
    }
    signatures
}
