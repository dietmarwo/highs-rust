//! Formulation clique and variable-bound extraction from HighsCliqueTable.cpp (MIT).

use super::{BoundHistory, CliqueVar, HighsCliqueTable, HighsImplications};
use crate::cxx::algo::partition;
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_I_INF};
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_implications::VarBound;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

impl HighsCliqueTable {
    pub(crate) fn extract_cut_cliques(
        &mut self, domain: &mut BoundHistory<'_>, implications: &mut HighsImplications,
        columns: &[HighsInt], coefficients: &[f64], rhs: f64, epsilon: f64,
        presolved_entries: HighsInt, model_nonzeros: HighsInt,
    ) {
        if self.is_full() || columns.len() > 100 {
            return;
        }
        let tolerance = domain.feasibility_tolerance();
        let mut minimum = HighsCDouble::default();
        let mut binaries = 0;
        let (lower, upper) = domain.bounds();
        for (&column, &coefficient) in columns.iter().zip(coefficients) {
            let index = column as usize;
            let bound = if coefficient > 0.0 { lower[index] } else { upper[index] };
            if !bound.is_finite() {
                return;
            }
            minimum += coefficient * HighsCDouble::from(bound);
            binaries += usize::from(domain.is_binary(column));
        }
        if rhs - minimum < 0.0 {
            minimum = rhs.into();
        }
        let slack = rhs - minimum;
        for (&column, &coefficient) in columns.iter().zip(coefficients) {
            if domain.variable_type(column) == HighsVarType::Continuous {
                continue;
            }
            let index = column as usize;
            let (lower, upper) = domain.bounds();
            let distance = slack / coefficient;
            let bound_tolerance = tolerance.max(epsilon / coefficient.abs());
            let (boundtype, boundval) = if coefficient > 0.0 {
                (HighsBoundType::Upper, f64::from(distance + lower[index] + bound_tolerance).floor())
            } else {
                (HighsBoundType::Lower, f64::from(distance + upper[index] - bound_tolerance).ceil())
            };
            domain.change_bound_with_implications(
                HighsDomainChange { column, boundtype, boundval }, Reason::unspecified(), self, Some(implications),
            );
            if domain.infeasible() {
                return;
            }
        }
        if binaries <= 1 {
            return;
        }

        let mut perm: Vec<_> = (0..columns.len()).collect();
        let binaries = partition(&mut perm, |&i| domain.is_binary(columns[i]));
        let (lower, upper) = domain.bounds();
        for &i in &perm[..binaries] {
            let binary = columns[i];
            let remaining = slack - coefficients[i].abs();
            for &j in &perm[binaries..] {
                let column = columns[j];
                let index = column as usize;
                let coefficient = coefficients[j];
                let integral = domain.variable_type(column) != HighsVarType::Continuous;
                if lower[index] == upper[index] {
                    continue;
                }
                if coefficient > 0.0 {
                    let upper_bound = upper[index];
                    let mut implied = f64::from((remaining + coefficient * HighsCDouble::from(lower[index])) / coefficient);
                    if integral {
                        implied = (implied + tolerance).floor();
                    }
                    if implied < upper_bound - tolerance {
                        let (coef, constant) = if coefficients[i] < 0.0 { (upper_bound - implied, implied) }
                            else if upper_bound.is_finite() { (implied - upper_bound, upper_bound) }
                            else { continue; };
                        implications.add_vub(column, binary, VarBound { coef, constant, origin: -1 }, upper_bound, integral, tolerance);
                    }
                } else {
                    let lower_bound = lower[index];
                    let mut implied = f64::from((remaining + coefficient * HighsCDouble::from(upper[index])) / coefficient);
                    if integral {
                        implied = (implied - tolerance).ceil();
                    }
                    if implied > lower_bound + tolerance {
                        let (coef, constant) = if coefficients[i] < 0.0 { (lower_bound - implied, implied) }
                            else if lower_bound.is_finite() { (implied - lower_bound, lower_bound) }
                            else { continue; };
                        implications.add_vlb(column, binary, VarBound { coef, constant, origin: -1 }, lower_bound, integral, tolerance);
                    }
                }
            }
        }
        if binaries <= 1 {
            return;
        }
        let perm = &mut perm[..binaries];
        perm.sort_unstable_by(|&a, &b| coefficients[b].abs().total_cmp(&coefficients[a].abs()).then_with(|| b.cmp(&a)));
        if coefficients[perm[0]].abs() + coefficients[perm[1]].abs() <= f64::from(slack + tolerance) {
            return;
        }
        let max_entries = presolved_entries.saturating_add(100_000).saturating_add(model_nonzeros.saturating_mul(4))
            .min(self.num_entries.saturating_add(10 * binaries as HighsInt));
        let mut clique = Vec::with_capacity(binaries);
        for k in (1..binaries).rev() {
            if self.num_entries >= max_entries {
                break;
            }
            let threshold = f64::from(slack - coefficients[perm[k]].abs() + tolerance);
            let end = perm[..k].partition_point(|&i| coefficients[i].abs() > threshold);
            if end == 0 {
                continue;
            }
            clique.clear();
            clique.extend(perm[..end].iter().chain(&perm[k..k + 1]).map(|&i| CliqueVar {
                col: columns[i], val: coefficients[i] > 0.0,
            }));
            self.add_clique(domain, &mut clique, false, K_HIGHS_I_INF, Some(implications));
            if domain.infeasible() || end == k {
                return;
            }
        }
    }

    pub fn extract_model_cliques(
        &mut self,
        model: &HighsLp,
        domain: &mut BoundHistory<'_>,
        implications: &mut HighsImplications,
        transform_rows: bool,
        epsilon: f64,
    ) {
        let tolerance = domain.feasibility_tolerance();
        let mut matrix = HighsSparseMatrix::default();
        matrix.create_rowwise(&model.a_matrix_);
        let mut clique = Vec::new();
        let mut terms = Vec::new();
        let mut entries = HighsHashTable::<HighsInt, f64>::default();
        for row in 0..model.num_row_ as usize {
            let start = matrix.start_[row] as usize;
            let end = matrix.start_[row + 1] as usize;
            let lower = model.row_lower_[row];
            let upper = model.row_upper_[row];
            if upper.is_finite() {
                let mut fixed = HighsCDouble::default();
                let mut num_complements = 0;
                let mut setrow = true;
                clique.clear();
                for pos in start..end {
                    let col = matrix.index_[pos];
                    let value = matrix.value_[pos];
                    if !domain.is_binary(col) {
                        if let Some(bound) = domain.fixed_value(col) {
                            fixed += value * HighsCDouble::from(bound);
                            continue;
                        }
                        setrow = false;
                        break;
                    }
                    if value.abs() != 1.0 {
                        setrow = false;
                        break;
                    }
                    num_complements += i32::from(value < 0.0);
                    clique.push(CliqueVar { col, val: value > 0.0 });
                }
                let rhs = f64::from((upper - fixed + tolerance).floor());
                if setrow && rhs == 1.0 - f64::from(num_complements) {
                    let lhs = if lower.is_finite() {
                        f64::from((lower - fixed - tolerance).ceil())
                    } else {
                        lower
                    };
                    if clique.len() >= 2 {
                        self.add_clique(domain, &mut clique, lhs == rhs, row as HighsInt, Some(implications));
                        if domain.infeasible() {
                            return;
                        }
                    }
                    continue;
                }
            }
            if !transform_rows || self.num_entries >= self.max_entries {
                continue;
            }
            let mut offset = 0.0;
            for pos in start..end {
                let (mut col, mut value) = (matrix.index_[pos], matrix.value_[pos]);
                self.resolve_coefficient(&mut col, &mut value, &mut offset);
                *entries.get_or_insert(&col) += value;
            }
            for (bound, direction) in [(upper, 1.0), (lower, -1.0)] {
                if !bound.is_finite() {
                    continue;
                }
                terms.clear();
                let mut rhs = direction * (bound - offset);
                let (lo, hi) = domain.bounds();
                let mut free = false;
                for entry in entries.iter() {
                    let col = *entry.key();
                    let coefficient = direction * entry.value();
                    if coefficient.abs() < epsilon {
                        continue;
                    }
                    let positive = coefficient > 0.0;
                    let bound = if positive { lo[col as usize] } else { hi[col as usize] };
                    if !bound.is_finite() {
                        free = true;
                        break;
                    }
                    terms.push((CliqueVar { col, val: positive }, coefficient.abs()));
                    rhs -= coefficient * bound;
                }
                if !free {
                    self.extract_transformed_cliques(domain, implications, &terms, rhs, tolerance);
                    if domain.infeasible() {
                        return;
                    }
                }
            }
            entries.clear();
        }
    }

    fn extract_transformed_cliques(
        &mut self,
        domain: &mut BoundHistory<'_>,
        implications: &mut HighsImplications,
        terms: &[(CliqueVar, f64)],
        rhs: f64,
        tolerance: f64,
    ) {
        let mut perm: Vec<_> = (0..terms.len()).collect();
        let binaries = partition(&mut perm, |&pos| domain.is_binary(terms[pos].0.col));
        let (lo, hi) = domain.bounds();
        if binaries < terms.len() {
            for &index in &perm[..binaries] {
                if implications.too_many_var_bounds() {
                    break;
                }
                let (binary, a) = terms[index];
                let implied_upper = HighsCDouble::from(rhs) - a;
                for &index in &perm[binaries..] {
                    let (term, a) = terms[index];
                    let col = term.col as usize;
                    if lo[col] == hi[col] {
                        continue;
                    }
                    let range = HighsCDouble::from(hi[col]) - lo[col];
                    let mut conditional = implied_upper / a;
                    let integral = domain.variable_type(term.col) != HighsVarType::Continuous;
                    if integral {
                        conditional = HighsCDouble::from((f64::from(conditional) + tolerance).floor());
                    }
                    if conditional >= range - tolerance {
                        continue;
                    }
                    let (coefficient, constant) = if binary.val {
                        (conditional - range, range)
                    } else {
                        (range - conditional, conditional)
                    };
                    let mut bound = VarBound { coef: f64::from(coefficient), constant: 0.0, origin: -1 };
                    if term.val {
                        bound.constant = f64::from(constant + lo[col]);
                        implications.add_vub(term.col, binary.col, bound, hi[col], integral, tolerance);
                    } else {
                        bound.coef = -bound.coef;
                        bound.constant = -f64::from(constant - hi[col]);
                        implications.add_vlb(term.col, binary.col, bound, lo[col], integral, tolerance);
                    }
                }
            }
        }
        if binaries <= 1 {
            return;
        }
        let perm = &mut perm[..binaries];
        perm.sort_unstable_by(|&a, &b| terms[b].1.total_cmp(&terms[a].1).then_with(|| b.cmp(&a)));
        let coeff = |pos: usize| terms[perm[pos]].1;
        if coeff(0) + coeff(1) <= rhs + tolerance {
            return;
        }
        let mut clique = Vec::with_capacity(binaries);
        if (coeff(0) - coeff(binaries - 1)).abs() <= tolerance
            && rhs < 2.0 * coeff(binaries - 1) - tolerance
        {
            clique.extend(perm.iter().map(|&pos| terms[pos].0));
            self.add_clique(domain, &mut clique, false, K_HIGHS_I_INF, Some(implications));
            return;
        }
        for k in (1..binaries).rev() {
            let threshold = rhs - coeff(k) + tolerance;
            let end = perm[..k].partition_point(|&pos| terms[pos].1 > threshold);
            if end == 0 {
                continue;
            }
            clique.clear();
            clique.extend(perm[..end].iter().chain(&perm[k..k + 1]).map(|&pos| terms[pos].0));
            self.add_clique(domain, &mut clique, false, K_HIGHS_I_INF, Some(implications));
            if domain.infeasible() || end == k {
                return;
            }
        }
    }
}
