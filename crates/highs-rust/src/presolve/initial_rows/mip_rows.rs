//! MIP branches of HPresolve::rowPresolve from HiGHS v1.16.1 (MIT).

use super::*;
use crate::util::highs_integers::HighsIntegers;

impl RowScan<'_> {
    pub(super) fn visit_mip_row(
        &mut self,
        row: usize,
        stop: &impl Fn(usize) -> bool,
        log: bool,
    ) -> Visit {
        let lower = self.row_lower[row];
        let upper = self.row_upper[row];
        let implied_side = if lower != upper
            && self.dual.lower[row] > self.options.dual_feasibility_tolerance
        {
            self.make_implied_equation(row, true);
            Some(if upper == INF {
                Basis::Lower
            } else {
                Basis::Upper
            })
        } else if lower != upper && self.dual.upper[row] < -self.options.dual_feasibility_tolerance
        {
            self.make_implied_equation(row, false);
            Some(Basis::Upper)
        } else {
            None
        };
        let equality = self.row_lower[row] == self.row_upper[row];
        if equality
            && self.row_sizes[row] == 2
            && rule_enabled(self.options, K_PRESOLVE_RULE_DOUBLETON_EQUATION)
        {
            return self.doubleton(row, implied_side, stop, log);
        }
        let integral = self
            .matrix
            .row_sorted(row)
            .filter(|entry| {
                self.integrality[entry.index as usize] != HighsVarType::Continuous
            })
            .count();
        if integral != 0 && equality {
            let result = self.reduce_mip_equation(row, integral, stop);
            if result != Visit::Continue || self.deleted_rows[row] {
                return result;
            }
        } else if integral != 0 {
            if integral == self.row_sizes[row] {
                let result = self.scale_integral_inequality(row);
                if result != Visit::Continue {
                    return result;
                }
                let tolerance = self.primal_tolerance();
                if self.bounds.get_sum_lower(row as HighsInt, 0.0)
                    >= self.row_lower[row] - tolerance
                    && self.bounds.get_sum_upper(row as HighsInt, 0.0)
                        <= self.row_upper[row] + tolerance
                {
                    let rule = if self.row_sizes[row] == 0 {
                        K_PRESOLVE_RULE_EMPTY_ROW
                    } else {
                        K_PRESOLVE_RULE_REDUNDANT_ROW
                    };
                    self.remove_row(row);
                    self.reductions.push(Reduction::RedundantRow {
                        row: self.rows[row] as usize,
                    });
                    if log && self.options.presolve_rule_logging {
                        self.log[rule as usize].call += 1;
                        self.log[rule as usize].row_removed += 1;
                    }
                    return self.check(stop);
                }
            }
            if !self.strengthen_inequality(row) {
                return Visit::Unsupported;
            }
        }
        if rule_enabled(self.options, K_PRESOLVE_RULE_FORCING_ROW) {
            if let Some(side) = self.forcing_side(row) {
                let before = self.removed_cols;
                let result = self.force(row, side, stop);
                if log && self.options.presolve_rule_logging {
                    let entry = &mut self.log[K_PRESOLVE_RULE_FORCING_ROW as usize];
                    entry.call += 1;
                    entry.row_removed += 1;
                    entry.col_removed += self.removed_cols - before;
                }
                return result;
            }
        }
        let result = self.propagate_row(row);
        if result == Visit::Continue {
            self.extract_row_variable_bounds(row);
            self.check(stop)
        } else {
            result
        }
    }

    fn reduce_mip_equation(&mut self, row: usize, integral: usize, stop: &impl Fn(usize) -> bool) -> Visit {
        let rhs = self.row_upper[row];
        let epsilon = self.options.small_matrix_value;
        let tolerance = self.primal_tolerance();
        let lower = self.bounds.get_sum_lower(row as HighsInt, 0.0);
        let upper = self.bounds.get_sum_upper(row as HighsInt, 0.0);
        let terms: Vec<_> = self.matrix.row_sorted(row).collect();
        if lower.is_finite() && upper.is_finite() && (lower + upper - 2.0 * rhs).abs() <= epsilon {
            let coefficient = (upper - rhs).abs();
            if let Some(binary) = terms.iter().find(|term| {
                let col = term.index as usize;
                (term.value.abs() - coefficient).abs() <= epsilon
                    && self.integrality[col] == HighsVarType::Integer
                    && (self.col_upper[col] - self.col_lower[col] - 1.0).abs() <= tolerance
            }) {
                let col = binary.index as usize;
                let arrays = self.implied.view(&self.col_lower, &self.col_upper);
                let bounds: Vec<_> = terms.iter().map(|term| {
                    let lower = self.bounds.get_impl_var_lower(&arrays, row as _, term.index);
                    let upper = self.bounds.get_impl_var_upper(&arrays, row as _, term.index);
                    (lower, upper)
                }).collect();
                for (term, (lower, upper)) in terms.iter().zip(bounds) {
                    if term.index == binary.index {
                        continue;
                    }
                    let other = term.index as usize;
                    let result = if self.col_lower[other] == self.col_upper[other] {
                        self.fix_col(other, self.col_lower[other], self.col_cost[other], Basis::Lower)
                    } else {
                        let same_sign = binary.value.is_sign_negative() == term.value.is_sign_negative();
                        let (offset, scale) = if same_sign { (upper, lower - upper) } else { (lower, upper - lower) };
                        // The row's remaining substitutions use the earlier activity snapshot.
                        self.clique_eliminate_col(other);
                        self.replace_mip_column(other, col, offset - self.col_lower[col] * scale, scale)
                    };
                    if result != Visit::Continue {
                        return result;
                    }
                }
                self.remove_row(row);
                let result = self.check(stop);
                return if result == Visit::Continue { self.drain_singletons(stop, true) } else { result };
            }
        }
        if integral + 1 < terms.len() {
            return Visit::Continue;
        }
        let mut continuous = None;
        let mut coefficients = Vec::with_capacity(terms.len());
        for term in &terms {
            if self.integrality[term.index as usize] == HighsVarType::Continuous {
                continuous = Some(*term);
            } else {
                coefficients.push(term.value);
            }
        }
        if continuous.is_some() {
            coefficients.push(rhs);
        }
        let mut scale = HighsIntegers::integral_scale(&coefficients, epsilon, epsilon);
        if scale == 0.0 || scale > 1e3 {
            return Visit::Continue;
        }
        if let Some(term) = continuous {
            let factor = 1.0 / (term.value * scale).abs();
            if factor == 1.0 {
                return Visit::Continue;
            }
            let col = term.index as usize;
            let result = self.transform_mip_col(col, factor, 0.0);
            if result != Visit::Continue {
                return result;
            }
            let result = self.round_implied_integer_bounds(col);
            if result != Visit::Continue {
                return result;
            }
        } else {
            let rhs = rhs * scale;
            if (rhs - rhs.round()).abs() > tolerance {
                return Visit::Infeasible;
            }
            let mut special = None;
            let mut gcd = 0_i64;
            for term in &terms {
                let coefficient = (scale * term.value).round().abs() as i64;
                let next = if gcd == 0 { coefficient } else { HighsIntegers::gcd(coefficient, gcd) };
                if next == 1 {
                    if special.is_some() {
                        special = None;
                        break;
                    }
                    special = Some(term);
                } else {
                    gcd = next;
                }
            }
            if let Some(term) = special {
                let col = term.index as usize;
                let factor = gcd as f64;
                let rounded = rhs.round();
                let quotient = rounded / factor;
                let result = if (quotient - quotient.round()).abs() <= epsilon {
                    self.transform_mip_col(col, factor, 0.0)
                } else {
                    let coefficient = HighsIntegers::mod_i64((scale * term.value).round() as i64, gcd);
                    let inverse = HighsIntegers::modular_inverse(coefficient, gcd);
                    let offset = HighsIntegers::mod_f64(inverse as f64 * rounded, factor);
                    let lo = ((self.col_lower[col] - offset) / factor - tolerance).ceil();
                    let hi = ((self.col_upper[col] - offset) / factor + tolerance).floor();
                    if lo == hi {
                        let value = lo * factor + offset;
                        let result = self.change_mip_col_bounds(col, value, value);
                        if result != Visit::Continue { return result; }
                        self.fix_col(col, value, self.col_cost[col], Basis::Lower)
                    } else {
                        self.transform_mip_col(col, factor, offset)
                    }
                };
                if result != Visit::Continue {
                    return result;
                }
                scale /= factor;
            }
        }
        if scale != 1.0 {
            self.scale_clique_row(row, scale);
        }
        Visit::Continue
    }

    fn scale_integral_inequality(&mut self, row: usize) -> Visit {
        let terms: Vec<_> = self.matrix.row_sorted(row).collect();
        let mut coefficients: Vec<_> = terms.iter().map(|term| term.value).collect();
        let lower = self.row_lower[row];
        let upper = self.row_upper[row];
        let small = self.options.small_matrix_value;
        let tolerance = self.primal_tolerance();
        let scale = HighsIntegers::integral_scale(
            &coefficients,
            if lower == -INF { tolerance } else { small },
            if upper == INF { tolerance } else { small },
        );
        if scale == 0.0 {
            if lower.is_finite() && upper.is_finite() {
                return Visit::Continue;
            }
            return self.chvatal_gomory_row(row, &terms);
        }
        let mut lhs = HighsCDouble::from(lower);
        let mut rhs = HighsCDouble::from(upper);
        if lower.is_finite() {
            lhs *= scale;
        }
        if upper.is_finite() {
            rhs *= scale;
        }
        let mut min_lower_tightening = 0.0_f64;
        let mut min_upper_tightening = 0.0_f64;
        let mut maximum = 0.0_f64;
        for (term, coefficient) in terms.iter().zip(&mut coefficients) {
            let scaled = HighsCDouble::from(*coefficient) * scale;
            let integral = (scaled + 0.5).floor();
            let delta = integral - scaled;
            *coefficient = f64::from(integral);
            maximum = maximum.max(coefficient.abs());
            let ub = self.col_upper[term.index as usize];
            if delta < -small {
                if lower.is_finite() {
                    if ub == INF {
                        return Visit::Continue;
                    }
                    lhs += ub * delta;
                }
                min_upper_tightening = min_upper_tightening.max(-f64::from(delta));
            } else if delta > small {
                if upper.is_finite() {
                    if ub == INF {
                        return Visit::Continue;
                    }
                    rhs += ub * delta;
                }
                min_lower_tightening = min_lower_tightening.max(f64::from(delta));
            }
        }
        let mut rounded_lower = HighsCDouble::from(-INF);
        let mut rounded_upper = HighsCDouble::from(INF);
        let (mut lower_fraction, mut upper_fraction) =
            (HighsCDouble::default(), HighsCDouble::default());
        let (mut lower_tightened, mut upper_tightened) = (false, false);
        if lower.is_finite() {
            rounded_lower = -(-lhs + tolerance).floor();
            lower_fraction = -(lhs - rounded_lower);
            lower_tightened = lower_fraction >= min_lower_tightening - small;
        }
        if upper.is_finite() {
            rounded_upper = (rhs + tolerance).floor();
            upper_fraction = rhs - rounded_upper;
            upper_tightened = upper_fraction >= min_upper_tightening - small;
        }
        if lower.is_finite() && upper.is_finite() && rounded_upper < rounded_lower - 0.5 {
            return Visit::Infeasible;
        }
        let ranged = lower_tightened && upper_tightened;
        if !(ranged || (lower_tightened && upper == INF) || (upper_tightened && lower == -INF)) {
            return Visit::Continue;
        }
        let large_scale = maximum > 1000.0 && scale > 100.0;
        if large_scale && ranged {
            rounded_lower /= scale;
            rounded_upper /= scale;
            if rounded_upper < upper - tolerance {
                self.change_row_side(row, f64::from(rounded_upper), true);
            }
            if rounded_lower > lower + tolerance {
                self.change_row_side(row, f64::from(rounded_lower), false);
            }
            return Visit::Continue;
        }
        if large_scale
            && !((upper_tightened && upper_fraction < min_upper_tightening - tolerance)
                || (lower_tightened && lower_fraction < min_lower_tightening - tolerance))
        {
            return Visit::Continue;
        }
        let scalar = if large_scale { scale } else { 1.0 };
        if lower.is_finite() {
            self.change_row_side(row, f64::from(rounded_lower / scalar), false);
        }
        if upper.is_finite() {
            self.change_row_side(row, f64::from(rounded_upper / scalar), true);
        }
        for (term, coefficient) in terms.iter().zip(coefficients) {
            let delta = f64::from(HighsCDouble::from(coefficient) / scalar - term.value);
            if (!large_scale || delta.abs() > small)
                && !self.add_coefficient(row, term.index as usize, delta)
            {
                return Visit::Unsupported;
            }
        }
        Visit::Continue
    }

    fn chvatal_gomory_row(&mut self, row: usize, terms: &[SliceNonzero]) -> Visit {
        let upper = self.row_upper[row] != INF;
        let direction = if upper { -1.0 } else { 1.0 };
        let original_side = if upper {
            -self.row_upper[row]
        } else {
            self.row_lower[row]
        };
        let mut rhs = HighsCDouble::from(original_side);
        let mut largest = 0.0_f64;
        let mut smallest = INF;
        let mut origins = Vec::with_capacity(terms.len());
        for term in terms {
            let col = term.index as usize;
            let coefficient = direction * term.value;
            let origin = if coefficient < 0.0 {
                self.col_upper[col]
            } else {
                self.col_lower[col]
            };
            if !origin.is_finite() {
                return Visit::Continue;
            }
            rhs -= coefficient * HighsCDouble::from(origin);
            largest = largest.max(coefficient.abs());
            smallest = smallest.min(coefficient.abs());
            origins.push(origin);
        }
        let mut scalars = vec![1.0];
        if largest / smallest <= 1e5 {
            for value in 1..=5 {
                let t = f64::from(value);
                scalars.extend([
                    t / largest,
                    t / smallest,
                    (2.0 * t - 1.0) / (2.0 * smallest),
                ]);
            }
            scalars.sort_unstable_by(f64::total_cmp);
            scalars.dedup();
        }
        let tolerance = self.primal_tolerance();
        let small = self.options.small_matrix_value;
        let mut rounded_coefficients = vec![0.0; terms.len()];
        for scalar in scalars {
            let mut rounded_rhs = (rhs * HighsCDouble::from(scalar) - tolerance).ceil();
            if rounded_rhs <= tolerance {
                continue;
            }
            let ratio = rhs / rounded_rhs;
            let mut improves = false;
            let mut dominates = true;
            for (term, rounded) in terms.iter().zip(&mut rounded_coefficients) {
                let magnitude = term.value.abs();
                *rounded = (magnitude * scalar - K_HIGHS_TINY).ceil();
                let threshold = f64::from(*rounded * ratio);
                if magnitude < threshold - small {
                    dominates = false;
                    break;
                }
                improves |= magnitude > threshold + small;
            }
            if !dominates || !improves {
                continue;
            }
            for ((term, rounded), &origin) in
                terms.iter().zip(&mut rounded_coefficients).zip(&origins)
            {
                if direction * term.value < 0.0 {
                    *rounded = -*rounded;
                }
                rounded_rhs += *rounded * HighsCDouble::from(origin);
                *rounded *= direction;
            }
            self.change_row_side(row, f64::from(rounded_rhs * direction), upper);
            for (term, &rounded) in terms.iter().zip(&rounded_coefficients) {
                let delta = f64::from(HighsCDouble::from(rounded) - term.value);
                if delta.abs() > small && !self.add_coefficient(row, term.index as usize, delta) {
                    return Visit::Unsupported;
                }
            }
            break;
        }
        Visit::Continue
    }

    fn strengthen_inequality(&mut self, row: usize) -> bool {
        let (upper, side, direction, max_coef) = if self.row_lower[row] == -INF {
            let side = self.row_upper[row];
            let activity = self.bounds.get_sum_upper(row as HighsInt, 0.0);
            (true, side, 1.0, HighsCDouble::from(activity) - side)
        } else if self.row_upper[row] == INF {
            let side = self.row_lower[row];
            let activity = self.bounds.get_sum_lower(row as HighsInt, 0.0);
            (false, side, -1.0, side - HighsCDouble::from(activity))
        } else {
            return true;
        };
        if !max_coef.to_f64().is_finite() {
            return true;
        }
        let terms: Vec<_> = self.matrix.row_sorted(row).collect();
        let mut rhs = HighsCDouble::from(side);
        let tolerance = self.primal_tolerance();
        for term in terms {
            let col = term.index as usize;
            if self.integrality[col] == HighsVarType::Continuous {
                continue;
            }
            let value = direction * term.value;
            let bounds = self.implied.view(&self.col_lower, &self.col_upper);
            let (delta, bound) = if value > max_coef + tolerance {
                (
                    direction * (max_coef - value),
                    self.bounds
                        .get_impl_var_upper(&bounds, row as HighsInt, term.index),
                )
            } else if value < -max_coef - tolerance {
                (
                    -direction * (max_coef + value),
                    self.bounds
                        .get_impl_var_lower(&bounds, row as HighsInt, term.index),
                )
            } else {
                continue;
            };
            if !bound.is_finite() || !self.add_coefficient(row, col, f64::from(delta)) {
                return false;
            }
            rhs += delta * bound;
        }
        self.change_row_side(row, f64::from(rhs), upper);
        true
    }
}
