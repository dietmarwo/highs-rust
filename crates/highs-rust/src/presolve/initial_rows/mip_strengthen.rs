//! Cover-based inequality strengthening from HPresolveStrengthenIneq.cpp (MIT).

use super::*;
use crate::util::highs_cdouble::{max, min};

struct WeightedTerm {
    weight: HighsCDouble,
    capacity: HighsCDouble,
    entry: Option<(usize, f64)>,
}

impl RowScan<'_> {
    pub(super) fn strengthen_mip_inequalities(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let tolerance = self.primal_tolerance();
        let small = self.options.small_matrix_value;
        for row in 0..self.rows.len() {
            let length_limit = 1000.max(self.live_size().1 as usize / 20);
            if self.deleted_rows[row] || self.row_sizes[row] <= 1
                || self.row_sizes[row] > length_limit || self.ranged(row)
            {
                continue;
            }
            let upper = self.row_lower[row] == -INF;
            let direction = if upper { 1.0 } else { -1.0 };
            let original_side = if upper { self.row_upper[row] } else { self.row_lower[row] };
            let mut violation = HighsCDouble::from(-direction * original_side);
            let mut continuous = HighsCDouble::default();
            let mut negligible = HighsCDouble::default();
            let mut terms = Vec::new();
            let mut finite = true;
            for entry in self.matrix.row_preorder(row) {
                let col = entry.index as usize;
                let (lo, hi) = (self.col_lower[col], self.col_upper[col]);
                finite = lo.is_finite() && hi.is_finite();
                if !finite {
                    break;
                }
                let signed = direction * entry.value;
                let complement = if signed > 0.0 { 1.0 } else { -1.0 };
                let bound = if signed > 0.0 { hi } else { lo };
                let weight = HighsCDouble::from(signed.abs());
                let capacity = HighsCDouble::from(hi) - HighsCDouble::from(lo);
                violation += HighsCDouble::from(bound) * signed;
                let contribution = weight * capacity;
                if self.integrality[col] == HighsVarType::Continuous {
                    continuous += contribution;
                } else if contribution <= tolerance {
                    negligible += contribution;
                } else {
                    terms.push(WeightedTerm { weight, capacity, entry: Some((col, complement)) });
                }
            }
            if (row % 100 == 0 || 10 * self.row_sizes[row] > length_limit)
                && self.check(stop) == Visit::Stopped
            {
                return Visit::Stopped;
            }
            if !finite {
                continue;
            }
            if violation <= tolerance {
                let result = self.visit(row, stop, true);
                if result != Visit::Continue {
                    return result;
                }
                continue;
            }
            let threshold = (100.0 * tolerance).max(tolerance * f64::from(violation));
            let mut remaining: Vec<_> = (0..terms.len()).collect();
            let mut cover = Vec::new();
            let mut coefficients = Vec::new();
            loop {
                let mut lambda = violation - continuous - negligible;
                if lambda <= threshold || remaining.is_empty() {
                    break;
                }
                remaining.sort_unstable_by(|&a, &b| {
                    terms[b].weight.partial_cmp(&terms[a].weight).unwrap().then_with(|| b.cmp(&a))
                });
                cover.clear();
                for &index in remaining.iter().rev() {
                    let t = &terms[index];
                    let delta = t.weight * t.capacity;
                    if t.capacity <= 1000.0 && t.weight > threshold && lambda - delta <= threshold {
                        cover.push(index);
                    } else {
                        lambda -= delta;
                    }
                }
                let Some(&first) = cover.first() else {
                    break;
                };
                if lambda <= threshold {
                    break;
                }
                let mut base = terms[first].weight;
                for &index in &cover[1..] {
                    let weight = terms[index].weight;
                    if if base <= 1e-3 || weight <= 1e-3 { weight > base } else { weight < base } {
                        base = weight;
                    }
                }
                let rhs = max((lambda / base - tolerance).ceil(), HighsCDouble::from(1.0));
                let mut slack = -rhs;
                let mut step = HighsCDouble::from(INF);
                coefficients.clear();
                for &index in &cover {
                    let t = &terms[index];
                    let coef = f64::from((min(t.weight, lambda) / base - small).ceil());
                    coefficients.push(coef);
                    slack += t.capacity * coef;
                    step = min(step, t.weight / coef);
                }
                step = min(step, violation / rhs);
                violation -= step * rhs;
                for (&index, &coef) in cover.iter().zip(&coefficients) {
                    let t = &mut terms[index];
                    t.weight -= step * coef;
                    if t.weight * t.capacity <= tolerance {
                        if t.weight > 0.0 {
                            negligible += t.weight * t.capacity;
                        }
                        t.weight = HighsCDouble::default();
                    }
                }
                remaining.retain(|&index| terms[index].weight > 0.0);
                if step * slack <= tolerance {
                    negligible += step * slack;
                } else {
                    remaining.push(terms.len());
                    terms.push(WeightedTerm { weight: step, capacity: slack, entry: None });
                }
            }
            let cutoff = f64::from(violation + tolerance);
            let mut side = HighsCDouble::from(original_side);
            for index in remaining {
                let t = &terms[index];
                let Some((col, complement)) = t.entry else { continue };
                if t.weight.abs() <= cutoff {
                    continue;
                }
                let delta = direction * (t.weight - violation);
                let bound = if complement < 0.0 { self.col_lower[col] } else { self.col_upper[col] };
                side -= complement * delta * bound;
                if !self.add_coefficient(row, col, f64::from(-complement * delta)) {
                    return Visit::Unsupported;
                }
            }
            self.change_row_side(row, f64::from(side), upper);
        }
        Visit::Continue
    }
}
