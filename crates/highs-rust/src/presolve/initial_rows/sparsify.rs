//! Continuous LP equality additions from HPresolveSparsify.cpp (MIT).

use super::*;
use crate::lp_data::hconst::K_PRESOLVE_RULE_SPARSIFY;
use std::collections::BTreeMap;

impl RowScan<'_> {
    pub(super) fn sparsify(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let before = self.live_size();
        let result = self.sparsify_equations(stop);
        let after = self.live_size();
        if self.options.presolve_rule_logging {
            let entry = &mut self.log[K_PRESOLVE_RULE_SPARSIFY as usize];
            entry.call += 1;
            entry.row_removed += before.0 - after.0;
            entry.col_removed += before.1 - after.1;
        }
        result
    }

    fn sparsify_equations(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let result = self.sparsify_singletons(stop);
        if result != Visit::Continue {
            return result;
        }
        let equations: Vec<_> = self.equations.iter().map(|&(_, row)| row).collect();
        for equation in equations {
            if self.deleted_rows[equation] {
                continue;
            }
            let entries: Vec<_> = self.matrix.row_sorted(equation).collect();
            let columns = entries.iter().map(|nz| nz.index as usize);
            let len = |col: &usize| self.col_sizes[*col];
            let Some(first) = columns.clone().min_by_key(len) else {
                continue;
            };
            let Some(second) = columns.filter(|&col| col != first).min_by_key(len) else {
                continue;
            };
            let mut targets = Vec::new();
            let equation_has_integer = self.sparsify_has_integer(equation);
            // The reference checks the second sparsest column too. Its
            // coefficient lookups splay the target row even on rejected rows.
            for (pivot, other) in [(first, None), (second, Some(first))] {
                if other.is_some() && self.mip && self.integrality[first] == HighsVarType::Integer
                    && self.col_upper[first] - self.col_lower[first] >= 1.5
                {
                    continue;
                }
                let candidates: Vec<_> = self
                    .matrix
                    .column(pivot)
                    .map(|p| self.matrix.entry(p))
                    .collect();
                for (row, _, value) in candidates {
                    let needs_no_fill = self.mip && !equation_has_integer && self.sparsify_has_integer(row);
                    if row == equation || (other.is_some() && needs_no_fill)
                        || other.is_some_and(|col| self.matrix.find(row, col).is_some())
                    {
                        continue;
                    }
                    let misses = usize::from(other.is_none() && !needs_no_fill);
                    if let Some(scale) =
                        self.cancellation_scale(row, pivot, value, &entries, misses)
                    {
                        targets.push((row, scale));
                    }
                }
            }
            if targets.is_empty() {
                continue;
            }
            self.reductions.push(Reduction::EqualityRowAdditions {
                equation: self.rows[equation] as usize,
                targets: targets
                    .iter()
                    .map(|&(row, scale)| (self.rows[row] as usize, scale))
                    .collect(),
            });
            let rhs = self.row_lower[equation];
            for (row, scale) in targets {
                self.shift_row(row, HighsCDouble::from(scale) * rhs);
                for nz in &entries {
                    if !self.add_coefficient(row, nz.index as usize, scale * nz.value) {
                        return Visit::Unsupported;
                    }
                }
                self.rekey_equation(row);
            }
            if self.check(stop) == Visit::Stopped {
                return Visit::Stopped;
            }
            let result = self.sparsify_singletons(stop);
            if result != Visit::Continue {
                return result;
            }
        }
        Visit::Continue
    }

    fn sparsify_has_integer(&self, row: usize) -> bool {
        self.mip && self.matrix.row_preorder(row).any(|entry| {
            self.integrality[entry.index as usize] == HighsVarType::Integer
        })
    }

    fn sparsify_singletons(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let result = self.drain_singletons(stop, false);
        if result != Visit::Continue {
            return result;
        }
        self.visit_small_equations_logged(stop, false)
    }

    fn cancellation_scale(
        &mut self,
        row: usize,
        pivot: usize,
        pivot_value: f64,
        equation: &[SliceNonzero],
        max_misses: usize,
    ) -> Option<f64> {
        let min_nonzero = self.primal_tolerance().sqrt();
        let small = self.options.small_matrix_value;
        let mut scales = BTreeMap::<u64, (f64, isize)>::new();
        let mut misses = 0;
        for nz in equation {
            let col = nz.index as usize;
            let value = if col == pivot {
                pivot_value
            } else if let Some(slot) = self.matrix.find(row, col) {
                self.matrix.entry(slot).2
            } else {
                if self.mip && self.integrality[col] == HighsVarType::Integer
                    && self.col_upper[col] - self.col_lower[col] > 1.5
                {
                    return None;
                }
                misses += 1;
                if misses > max_misses {
                    return None;
                }
                continue;
            };
            let scale = -value / nz.value;
            if scale.abs() > 1e3 || scale == 0.0 {
                continue;
            }
            let tolerance = min_nonzero / nz.value.abs();
            if let Some((_, (existing, count))) = scales
                .range_mut(scale_key(scale - tolerance)..)
                .next()
                .filter(|(_, (existing, _))| (*existing - scale).abs() <= tolerance)
            {
                if *count > 0 {
                    *count = if (*existing * nz.value + value).abs() <= small {
                        *count + 1
                    } else {
                        -1
                    };
                }
            } else {
                scales.insert(scale_key(scale), (scale, 1));
            }
        }
        let mut best: Option<(f64, isize)> = None;
        for (scale, count) in scales.into_values() {
            if count > misses as isize
                && best.map_or(true, |(a, n)| {
                    count > n || (count == n && scale.abs() < a.abs())
                })
            {
                best = Some((scale, count));
            }
        }
        best.map(|(scale, _)| scale)
    }
}

// Order floating-point scales like the reference's map without quantizing
// close values into buckets. Both signed zeroes denote the same key.
fn scale_key(value: f64) -> u64 {
    let bits = if value == 0.0 { 0 } else { value.to_bits() };
    if value < 0.0 {
        !bits
    } else {
        bits ^ (1 << 63)
    }
}
