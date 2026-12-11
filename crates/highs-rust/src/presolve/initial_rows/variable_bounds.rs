//! Implied variable-bound aggregation from HPresolveVarBndAggregation.cpp (MIT).

use super::*;
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::mip::highs_implications::{HighsImplications, VarBound};
use crate::util::highs_hash_tree::HighsHashTree;

#[derive(Clone, Copy)]
struct StandardBound {
    strength: f64,
    origin: HighsInt,
    trigger: bool,
}

pub(super) struct PendingVariableBound {
    col: usize,
    bin: usize,
    upper: bool,
    base: f64,
    version: usize,
    integral: bool,
    bound: VarBound,
    reduction: usize,
}

impl RowScan<'_> {
    pub(super) fn extract_row_variable_bounds(&mut self, row: usize) {
        let bounds = self.implied.view(&self.col_lower, &self.col_upper);
        let inf_lower = self.bounds.get_num_inf_sum_lower(row as HighsInt);
        let inf_upper = self.bounds.get_num_inf_sum_upper(row as HighsInt);
        let mut lhs = self.row_lower[row] != -INF && inf_upper <= 1;
        let mut rhs = self.row_upper[row] != INF && inf_lower <= 1;
        if self.row_sizes[row] <= 1 || !(lhs || rhs) {
            return;
        }
        let mut binaries = self.matrix.row_preorder(row)
            .filter(|term| self.variable_is_binary(term.index as usize));
        let Some(binary) = binaries.next() else { return };
        if binaries.next().is_some() {
            return;
        }
        let bin = binary.index as usize;
        let version = self.var_bound_row_version[row];
        let origin = if self.row_sizes[row] == 2 && !self.ranged(row) { row as HighsInt } else { -1 };
        for term in self.matrix.row_preorder(row) {
            let col = term.index as usize;
            if term.index == binary.index || self.col_lower[col] == self.col_upper[col] {
                continue;
            }
            let mut lower = -INF;
            let mut upper = INF;
            let coef = term.value;
            if lhs {
                let residual = self.bounds.get_residual_sum_upper(&bounds, row as _, term.index, coef, binary.index, binary.value, 0.0);
                if residual != INF {
                    lower = f64::from((HighsCDouble::from(self.row_lower[row]) - residual) / coef.abs());
                    lhs = inf_upper == 0;
                }
            }
            if rhs {
                let residual = self.bounds.get_residual_sum_lower(&bounds, row as _, term.index, coef, binary.index, binary.value, 0.0);
                if residual != -INF {
                    upper = f64::from((HighsCDouble::from(self.row_upper[row]) - residual) / coef.abs());
                    rhs = inf_lower == 0;
                }
            }
            if coef < 0.0 {
                (lower, upper) = (-upper, -lower);
            }
            let coefficient = -binary.value / coef;
            for (upper, constant, base) in [(false, lower, self.col_lower[col]), (true, upper, self.col_upper[col])] {
                if constant.is_finite() {
                    self.pending_variable_bounds.push(PendingVariableBound {
                        col, bin, upper, base, version, integral: self.integrality[col] != HighsVarType::Continuous,
                        bound: VarBound { coef: coefficient, constant, origin },
                        reduction: self.reductions.len(),
                    });
                }
            }
            if !(lhs || rhs) {
                break;
            }
        }
    }

    pub(super) fn import_row_variable_bounds(&mut self, implications: &mut HighsImplications) {
        let tolerance = self.primal_tolerance();
        let mut transform = vec![0; self.col_sizes.len()];
        let pending = std::mem::take(&mut self.pending_variable_bounds);
        let Some(first) = pending.first() else { return };
        for (i, reduction) in self.reductions.iter().enumerate().skip(first.reduction) {
            match reduction {
                Reduction::LinearTransform { col, .. } => transform[*col] = i + 1,
                Reduction::DuplicateColumn { col, duplicate, .. } => {
                    transform[*col] = i + 1;
                    transform[*duplicate] = i + 1;
                }
                _ => {}
            }
        }
        for mut entry in pending {
            if self.deleted_cols[entry.col] || self.deleted_cols[entry.bin] || !self.variable_is_binary(entry.bin)
                || transform[entry.col].max(transform[entry.bin]) > entry.reduction {
                continue;
            }
            let col = self.col_index[entry.col];
            let bin = self.col_index[entry.bin];
            if entry.bound.origin >= 0 {
                let row = entry.bound.origin as usize;
                entry.bound.origin = if self.var_bound_row_version[row] == entry.version { self.row_index[row] } else { -1 };
            }
            if entry.upper {
                implications.add_vub(col, bin, entry.bound, entry.base, entry.integral, tolerance);
            } else {
                implications.add_vlb(col, bin, entry.bound, entry.base, entry.integral, tolerance);
            }
        }
    }

    fn variable_is_binary(&self, col: usize) -> bool {
        self.integrality[col] == HighsVarType::Integer
            && self.col_lower[col] == 0.0
            && self.col_upper[col] == 1.0
    }

    pub(super) fn aggregate_variable_bounds(
        &mut self,
        columns: &[HighsInt],
        rows: &[HighsInt],
        cliques: &HighsCliqueTable,
        implications: &mut HighsImplications,
    ) -> Visit {
        let tolerance = self.primal_tolerance();
        let epsilon = self.options.small_matrix_value;
        let mut consumed = vec![false; rows.len()];
        for (index, &col) in columns.iter().enumerate() {
            let col = col as usize;
            if self.deleted_cols[col] || self.variable_is_binary(col) {
                continue;
            }
            let (mut low, mut high) = (self.col_lower[col], self.col_upper[col]);
            let live = |binary: HighsInt| !self.deleted_cols[columns[binary as usize] as usize];
            let vlbs = implications.vlbs(index as HighsInt);
            let vubs = implications.vubs(index as HighsInt);
            vlbs.for_each(|&binary, &bound| {
                if live(binary) {
                    low = low.max(bound.min_value());
                }
                false
            });
            vubs.for_each(|&binary, &bound| {
                if live(binary) {
                    high = high.min(bound.max_value());
                }
                false
            });
            if self.integrality[col] != HighsVarType::Continuous {
                low = (low - tolerance).ceil();
                high = (high + tolerance).floor();
            }
            if low >= high {
                continue;
            }
            let range = if low.is_finite() && high.is_finite() {
                f64::from(HighsCDouble::from(high) - low)
            } else {
                INF
            };
            let mut sides = Vec::new();
            for (upper, base, source) in [(false, low, vlbs), (true, high, vubs)] {
                if !base.is_finite() {
                    continue;
                }
                let mut standard = HighsHashTree::<HighsInt, StandardBound>::default();
                let mut origins = 0;
                source.for_each(|&bin, &bound| {
                    if !live(bin) {
                        return false;
                    }
                    let Some(strength) = standardize_var_bound(bound, base, upper, tolerance, epsilon) else {
                        return false;
                    };
                    if strength > range + tolerance {
                        return false;
                    }
                    let mut origin = bound.origin;
                    if origin >= 0 {
                        let row = rows[origin as usize] as usize;
                        if self.deleted_rows[row] || self.row_sizes[row] != 2 || self.ranged(row) {
                            origin = -1;
                        } else {
                            // Rows that have changed since extraction cannot
                            // be replaced using the old variable bound.
                            let bin = columns[bin as usize] as usize;
                            let mut a = 0.0;
                            let mut b = 0.0;
                            for entry in self.matrix.row_preorder(row) {
                                if entry.index as usize == col {
                                    a = entry.value;
                                }
                                if entry.index as usize == bin {
                                    b = entry.value;
                                }
                            }
                            let side = if (a > 0.0) == upper {
                                self.row_upper[row]
                            } else {
                                self.row_lower[row]
                            };
                            if a == 0.0
                                || b == 0.0
                                || -b / a != bound.coef
                                || side / a != bound.constant
                            {
                                origin = -1;
                            }
                        }
                    }
                    origins += usize::from(origin >= 0);
                    standard.insert(
                        bin,
                        StandardBound {
                            strength: strength.into(),
                            origin,
                            trigger: (bound.coef > 0.0) != upper,
                        },
                    );
                    false
                });
                if origins > 0 {
                    let mut vars = Vec::new();
                    standard.for_each(|&col, value| {
                        vars.push(CliqueVar {
                            col,
                            val: value.trigger,
                        });
                        false
                    });
                    let cover = cliques.clique_cover(&mut vars);
                    sides.push((upper, base, standard, cover));
                }
            }
            for (upper, base, standard, cover) in sides {
                for clique in cover.into_iter().filter(|clique| clique.len() >= 2) {
                    let mut replacement = None;
                    for var in &clique {
                        let origin = standard.find(&var.col).unwrap().origin;
                        if origin < 0 || consumed[origin as usize] {
                            continue;
                        }
                        consumed[origin as usize] = true;
                        let row = rows[origin as usize] as usize;
                        implications.row_modified(origin);
                        if replacement.is_some() {
                            self.remove_row(row);
                        } else {
                            replacement = Some(row);
                        }
                    }
                    let Some(row) = replacement else { continue };
                    let slots: Vec<_> = self
                        .matrix
                        .row_sorted(row)
                        .map(|entry| entry.position as usize)
                        .collect();
                    for slot in slots {
                        self.unlink(slot);
                    }
                    self.add_coefficient(row, col, 1.0);
                    let direction = if upper { -1.0 } else { 1.0 };
                    let mut bound = HighsCDouble::from(base);
                    for var in clique {
                        let strength = standard.find(&var.col).unwrap().strength;
                        let coefficient = direction * strength;
                        let binary = columns[var.col as usize] as usize;
                        self.add_coefficient(
                            row,
                            binary,
                            if var.val { -coefficient } else { coefficient },
                        );
                        if !var.val {
                            bound += coefficient;
                        }
                    }
                    if upper {
                        self.change_row_side(row, -INF, false);
                        self.change_row_side(row, bound.into(), true);
                    } else {
                        self.change_row_side(row, bound.into(), false);
                        self.change_row_side(row, INF, true);
                    }
                }
            }
        }
        Visit::Continue
    }
}

fn standardize_var_bound(
    mut bound: VarBound, base: f64, upper: bool, tolerance: f64, epsilon: f64,
) -> Option<HighsCDouble> {
    if upper {
        let minimum = bound.min_value();
        if minimum >= base - tolerance {
            return None;
        }
        if bound.max_value() > base + epsilon {
            let coefficient = f64::from(base - HighsCDouble::from(minimum));
            if bound.coef > 0.0 {
                bound.coef = coefficient;
            } else {
                bound.constant = base;
                bound.coef = -coefficient;
            }
        }
        Some(HighsCDouble::from(base) - bound.constant - bound.coef.min(0.0))
    } else {
        let maximum = bound.max_value();
        if maximum <= base + tolerance {
            return None;
        }
        if bound.min_value() < base - epsilon {
            let coefficient = f64::from(base - HighsCDouble::from(maximum));
            if bound.coef < 0.0 {
                bound.coef = coefficient;
            } else {
                bound.constant = base;
                bound.coef = -coefficient;
            }
        }
        Some(HighsCDouble::from(bound.constant) - base + bound.coef.max(0.0))
    }
}
