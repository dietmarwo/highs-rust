//! Presolve preparation and first enumeration round from HPresolveProbingUtil.cpp (MIT).

use super::*;
use crate::cxx::printf::Arg;
use crate::ext::pdqsort::pdqsort;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::hconst::{HighsLogType, K_PRESOLVE_RULE_DUAL_FIX_PROBING, K_PRESOLVE_RULE_PROBING};
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::mip::highs_domain::BoundHistory;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_mip_solver_data::PresolvedInference;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::presolve::highs_postsolve_stack::PostsolveIndexMaps;
use crate::presolve::mip_enumeration::enumerate_binary_rows;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_random::HighsRandom;

pub(super) struct ProbingState {
    columns: Vec<HighsInt>,
    rows: Vec<HighsInt>,
    cliques: HighsCliqueTable,
    implications: HighsImplications,
    reduction_end: usize,
}

pub(super) struct ProbingWork {
    completed: usize,
    budget: usize,
    early_abort: bool,
    column_probes: Vec<HighsInt>,
}

impl ProbingWork {
    pub(super) fn new(columns: usize) -> Self {
        Self { completed: 0, budget: 1000, early_abort: false, column_probes: vec![0; columns] }
    }

    pub(super) fn can_repeat(&self, size_reduction: f64) -> bool {
        self.budget > self.completed && (size_reduction > 1.0 || self.early_abort)
    }
}

impl ProbingState {
    pub(super) fn num_cliques(&self) -> HighsInt {
        self.cliques.num_cliques()
    }

    pub(super) fn clique_columns(&self, columns: &[HighsInt], reductions: &[Reduction]) -> Vec<HighsInt> {
        let mut map = vec![-1; columns.len()];
        let mut stable = vec![true; columns.len()];
        for reduction in &reductions[self.reduction_end..] {
            match reduction {
                Reduction::LinearTransform { col, .. } => stable[*col] = false,
                Reduction::DuplicateColumn { col, duplicate, .. } => {
                    stable[*col] = false;
                    stable[*duplicate] = false;
                }
                _ => {}
            }
        }
        for (index, &col) in self.columns.iter().enumerate() {
            if stable[columns[col as usize] as usize] {
                map[col as usize] = index as HighsInt;
            }
        }
        map
    }

    pub(super) fn cliques(&self) -> &HighsCliqueTable {
        &self.cliques
    }

    pub(super) fn into_presolved_inference(
        mut self, model: &HighsLp, columns: &[HighsInt], rows: &[HighsInt],
        valid_columns: &[HighsInt], tolerance: f64,
    ) -> PresolvedInference {
        let new_columns = remap(&self.columns, columns);
        let new_rows = remap(&self.rows, rows);
        let mut maps = PostsolveIndexMaps::new(self.rows.len() as HighsInt, self.columns.len() as HighsInt);
        for (old, &col) in self.columns.iter().enumerate() {
            if valid_columns[col as usize] == -1 {
                maps.mark_parallel_columns(old as HighsInt, old as HighsInt);
            }
        }
        maps.compress(&new_rows, &new_columns);
        let domain = BoundHistory::new(model.col_lower_.clone(), model.col_upper_.clone(), &model.integrality_, tolerance);
        self.cliques.rebuild(&new_columns, &maps, &domain);
        self.cliques.set_max_entries_from_nonzeros(model.num_nz());
        self.implications.rebuild(&new_columns, &new_rows, &maps, &domain);
        PresolvedInference { cliques: self.cliques, implications: self.implications }
    }
}

fn remap(old: &[HighsInt], new: &[HighsInt]) -> Vec<HighsInt> {
    let mut slot = 0;
    old.iter().map(|&index| {
        if new.get(slot) == Some(&index) {
            slot += 1;
            (slot - 1) as HighsInt
        } else {
            -1
        }
    }).collect()
}

impl RowScan<'_> {
    pub(super) fn invalidate_var_bound_origin(&mut self, row: usize) {
        if self.mip {
            self.var_bound_row_version[row] += 1;
            if let Some(state) = self.probing_state.as_mut() {
                if let Ok(active) = state.rows.binary_search(&(row as HighsInt)) {
                    state.implications.row_modified(active as HighsInt);
                }
            }
        }
    }

    pub(super) fn clique_fix_col(&mut self, col: usize, value: f64) -> Visit {
        if !self.mip || self.integrality[col] == HighsVarType::Continuous || (value != 0.0 && value != 1.0) {
            return Visit::Continue;
        }
        let Some(state) = self.probing_state.as_mut() else { return Visit::Continue };
        let Ok(active) = state.columns.binary_search(&(col as HighsInt)) else { return Visit::Continue };
        let Some(implied) = state.cliques.fix_in_presolve(CliqueVar { col: active as HighsInt, val: value == 1.0 }) else {
            return Visit::Infeasible;
        };
        let fixes: Vec<_> = implied.into_iter().map(|lit| (state.columns[lit.col as usize] as usize, f64::from(u8::from(lit.val)))).collect();
        self.apply_clique_fixings(fixes)
    }

    pub(super) fn clique_substitute_col(&mut self, col: usize, stay: usize, offset: f64, scale: f64) -> Visit {
        let binary = |col| self.integrality[col] != HighsVarType::Continuous
            && self.col_lower[col] == 0.0 && self.col_upper[col] == 1.0;
        let replacement = match (offset, scale) {
            (0.0, 1.0) if binary(col) && binary(stay) => Some(true),
            (1.0, -1.0) if binary(col) && binary(stay) => Some(false),
            _ => None,
        };
        let Some(state) = self.probing_state.as_mut() else { return Visit::Continue };
        let Ok(column) = state.columns.binary_search(&(col as HighsInt)) else { return Visit::Continue };
        if let Some(val) = replacement {
            if let Ok(stay) = state.columns.binary_search(&(stay as HighsInt)) {
                let Some(implied) = state.cliques.substitute_in_presolve(column as HighsInt, CliqueVar { col: stay as HighsInt, val }) else {
                    return Visit::Infeasible;
                };
                let fixes: Vec<_> = implied.into_iter().map(|lit| (state.columns[lit.col as usize] as usize, f64::from(u8::from(lit.val)))).collect();
                return self.apply_clique_fixings(fixes);
            }
        }
        state.cliques.eliminate_in_presolve(column as HighsInt);
        Visit::Continue
    }

    fn apply_clique_fixings(&mut self, fixes: Vec<(usize, f64)>) -> Visit {
        for (col, value) in fixes {
            if self.deleted_cols[col] {
                continue;
            }
            let tolerance = self.primal_tolerance();
            if value < self.col_lower[col] - tolerance || value > self.col_upper[col] + tolerance {
                return Visit::Infeasible;
            }
            let result = self.change_mip_col_bounds(col, value, value);
            if result != Visit::Continue {
                return result;
            }
        }
        Visit::Continue
    }

    pub(super) fn clique_eliminate_col(&mut self, col: usize) {
        if let Some(state) = self.probing_state.as_mut() {
            if let Ok(active) = state.columns.binary_search(&(col as HighsInt)) {
                state.cliques.eliminate_in_presolve(active as HighsInt);
            }
        }
    }

    pub(super) fn mip_probing_pass(&mut self, stop: &impl Fn(usize) -> bool, probe: bool) -> Visit {
        let prior = self.probing_state.take();
        let first = prior.is_none();
        if first {
            let result = self.normalise_clique_rows();
            if result != Visit::Continue {
                return result;
            }
        }
        self.shrink_working_matrix();
        let columns = kept_indices(&self.deleted_cols);
        let rows = kept_indices(&self.deleted_rows);
        let tolerance = self.primal_tolerance();
        let huge = tolerance / K_HIGHS_TINY;
        for &col in &columns {
            let col = col as usize;
            for (bound, upper) in [(self.implied.lower[col], false), (self.implied.upper[col], true)] {
                let tighter = if upper { bound < self.col_upper[col] } else { bound > self.col_lower[col] };
                if bound.abs() <= huge && tighter {
                    let result = self.change_mip_col_bound(col, bound, upper);
                    if result != Visit::Continue {
                        return result;
                    }
                }
            }
        }
        let mut model = HighsLp::new();
        model.num_col_ = columns.len() as HighsInt;
        model.num_row_ = rows.len() as HighsInt;
        model.col_cost_ = columns.iter().map(|&col| self.col_cost[col as usize]).collect();
        model.col_lower_ = columns.iter().map(|&col| self.col_lower[col as usize]).collect();
        model.col_upper_ = columns.iter().map(|&col| self.col_upper[col as usize]).collect();
        model.integrality_ = columns.iter().map(|&col| self.integrality[col as usize]).collect();
        model.row_lower_ = rows.iter().map(|&row| self.row_lower[row as usize]).collect();
        model.row_upper_ = rows.iter().map(|&row| self.row_upper[row as usize]).collect();
        self.matrix.write_csc(&mut model.a_matrix_, &columns, &self.row_index, &self.col_sizes);
        model.set_matrix_dimensions();

        let epsilon = self.options.small_matrix_value;
        let mut domain = BoundHistory::new(
            model.col_lower_.clone(), model.col_upper_.clone(), &model.integrality_, tolerance,
        )
        .with_model_rows(&model, epsilon);
        let (mut cliques, mut implications) = if let Some(prior) = prior {
            let stable = prior.clique_columns(self.columns, &self.reductions);
            let mut cliques = prior.cliques;
            let mut implications = prior.implications;
            let old_cols = remap(&prior.columns, &columns);
            let old_rows = remap(&prior.rows, &rows);
            let mut maps = PostsolveIndexMaps::new(prior.rows.len() as HighsInt, prior.columns.len() as HighsInt);
            for (index, &col) in prior.columns.iter().enumerate() {
                if stable[col as usize] == -1 {
                    maps.mark_parallel_columns(index as HighsInt, index as HighsInt);
                }
            }
            maps.compress(&old_rows, &old_cols);
            cliques.rebuild(&old_cols, &maps, &domain);
            implications.rebuild(&old_cols, &old_rows, &maps, &domain);
            (cliques, implications)
        } else {
            (HighsCliqueTable::new(columns.len()), HighsImplications::new(columns.len(), rows.len()))
        };
        self.import_row_variable_bounds(&mut implications);
        cliques.set_in_presolve_probing(true);
        cliques.set_max_entries_from_nonzeros(model.num_nz());
        domain.propagate_model_rows(&cliques, Some(&implications));
        if first && !domain.infeasible() {
            cliques.extract_model_cliques(&model, &mut domain, &mut implications, true, epsilon);
            domain.propagate_model_rows(&cliques, Some(&implications));
        }
        cliques.cleanup_fixed(&mut domain, Some(&implications));
        if domain.infeasible() {
            return Visit::Infeasible;
        }
        if probe {
            let result = self.probe_binaries(&model, &columns, &mut domain, &mut cliques, &mut implications, stop);
            if result != Visit::Continue {
                return result;
            }
        } else {
            let mut matrix = HighsSparseMatrix::default();
            matrix.create_rowwise(&model.a_matrix_);
            let probes: Vec<_> = columns.iter().map(|&col| self.probing_work.column_probes[col as usize]).collect();
            if !enumerate_binary_rows(
                &matrix, &mut domain, &mut cliques, &implications, &probes,
                self.options.random_seed as _, || stop(self.reductions.len()),
            ) {
                return Visit::Stopped;
            }
        }
        cliques.cleanup_fixed(&mut domain, Some(&implications));
        if domain.infeasible() {
            return Visit::Infeasible;
        }
        if !first {
            cliques.extract_model_cliques(&model, &mut domain, &mut implications, false, epsilon);
        }
        let extensions = cliques.merge_cliques(&mut domain, &implications, model.num_nz());
        cliques.fix_substituted_columns(&mut domain, &implications);
        if domain.infeasible() {
            return Visit::Infeasible;
        }
        for &row in cliques.deleted_rows() {
            let row = rows[row as usize] as usize;
            if !self.deleted_rows[row] {
                self.remove_row(row);
            }
        }
        for (row, literal) in extensions {
            let row = rows[row as usize] as usize;
            if self.deleted_rows[row] {
                continue;
            }
            let col = columns[literal.col as usize] as usize;
            if !literal.val {
                self.shift_row(row, HighsCDouble::from(-1.0));
            }
            if !self.add_coefficient(row, col, if literal.val { 1.0 } else { -1.0 }) {
                return Visit::Unsupported;
            }
        }
        for substitution in implications.substitutions() {
            if domain.fixed_value(substitution.substcol).is_some() {
                continue;
            }
            let col = columns[substitution.substcol as usize] as usize;
            let stay = columns[substitution.staycol as usize] as usize;
            let result = self.replace_mip_column(col, stay, substitution.offset, substitution.scale);
            if result != Visit::Continue {
                return result;
            }
        }
        for substitution in cliques.substitutions() {
            if domain.fixed_value(substitution.substcol).is_some() {
                continue;
            }
            let col = columns[substitution.substcol as usize] as usize;
            let stay = columns[substitution.replace.col as usize] as usize;
            let (offset, scale) = if substitution.replace.val { (0.0, 1.0) } else { (1.0, -1.0) };
            let result = self.replace_mip_column(col, stay, offset, scale);
            if result != Visit::Continue {
                return result;
            }
        }
        let (lower, upper) = domain.bounds();
        for (index, &col) in columns.iter().enumerate() {
            let col = col as usize;
            if self.deleted_cols[col] {
                continue;
            }
            if lower[index] > self.col_lower[col] {
                let result = self.change_mip_col_bound(col, lower[index], false);
                if result != Visit::Continue {
                    return result;
                }
            }
            if upper[index] < self.col_upper[col] {
                let result = self.change_mip_col_bound(col, upper[index], true);
                if result != Visit::Continue {
                    return result;
                }
            }
            if let Some(value) = domain.fixed_value(index as HighsInt) {
                let result = self.fix_col(col, value, self.col_cost[col], if value == self.col_lower[col] { Basis::Lower } else { Basis::Upper });
                if result != Visit::Continue {
                    return result;
                }
            }
        }
        if implications.num_var_bounds() != 0 {
            let result = self.aggregate_variable_bounds(&columns, &rows, &cliques, &mut implications);
            if result != Visit::Continue {
                return result;
            }
        }
        let result = self.check(stop);
        if result != Visit::Continue {
            return result;
        }
        cliques.set_in_presolve_probing(false);
        self.probing_state = Some(ProbingState { columns, rows, cliques, implications, reduction_end: self.reductions.len() });
        Visit::Continue
    }

    fn probe_binaries(
        &mut self, model: &HighsLp, columns: &[HighsInt], domain: &mut BoundHistory<'_>, cliques: &mut HighsCliqueTable,
        implications: &mut HighsImplications, stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        self.probing_work.early_abort = false;
        if self.options.mip_lifting_for_probing != -1 {
            return Visit::Unsupported;
        }
        if cliques.is_full() {
            return Visit::Continue;
        }
        let mut random = HighsRandom::new(self.options.random_seed as _);
        let mut order: Vec<_> = (0..model.num_col_).filter(|&col| domain.is_binary(col)).map(|col| {
            let up = cliques.num_literal_implications(CliqueVar { col, val: true });
            let down = cliques.num_literal_implications(CliqueVar { col, val: false });
            let times = self.probing_work.column_probes[columns[col as usize] as usize];
            (-(up as i64 * down as i64).min(5000) / (1 + times as i64), -(up + down).min(100), random.integer(), col)
        }).collect();
        if order.is_empty() {
            return Visit::Continue;
        }
        pdqsort(&mut order, |a, b| a < b);
        let dual_fixes = !self.subproblem && rule_enabled(self.options, K_PRESOLVE_RULE_DUAL_FIX_PROBING);
        if dual_fixes {
            domain.prepare_dual_fix_probing();
        }
        let nnz = model.num_nz();
        let start_cliques = cliques.num_cliques();
        let start_implications = implications.num_implications();
        let max_new = (1_000_000 as HighsInt).max(nnz.saturating_mul(2));
        let mut pseudocost = HighsPseudocost::new(model.num_col_ as usize, self.options.mip_pscost_minreliable);
        let started_at = self.probing_work.completed;
        let mut fixed = 0;
        let mut changed = 0;
        let main_budget = if self.subproblem { 0 } else { 100_000 };
        let mut queried_limit = cliques.neighbourhood_queries() + main_budget.max(10 * nnz as i64);
        let mut failed = 0;
        let fixed_from_changes = |fixed: &mut usize, changed: &mut usize, domain: &BoundHistory<'_>| {
            while let Some(&col) = domain.changed_cols().get(*changed) {
                *fixed += usize::from(domain.fixed_value(col).is_some());
                *changed += 1;
            }
        };
        fixed_from_changes(&mut fixed, &mut changed, domain);
        let start_fixed = fixed;
        let mut removed = implications.substitutions().len() + cliques.substitutions().len();
        for (_, _, _, col) in order {
            if cliques.substitution(col).is_some() || !domain.is_binary(col) {
                continue;
            }
            if self.probing_time_limit_reached.is_some_and(|expired| expired()) {
                let rule = K_PRESOLVE_RULE_PROBING;
                highs_log_user(
                    &self.options.log_options, HighsLogType::Info,
                    "Time limit reached in probing: consider not using probing by setting option presolve_rule_off to 2^%-d = %d\n",
                    &[Arg::I(i64::from(rule)), Arg::I(i64::from(1 << rule))],
                );
                return Visit::Stopped;
            }
            if stop(self.reductions.len()) {
                return Visit::Stopped;
            }
            let delta = (model.num_col_ + model.num_row_) as usize / 20;
            let tightened = self.probing_work.completed - started_at >= 2500;
            if removed > (if tightened { delta.min(1000) } else { delta.max(1000) }) {
                self.probing_work.early_abort = true;
                break;
            }
            if cliques.is_full() || cliques.num_cliques() - start_cliques > max_new
                || implications.num_implications() - start_implications > max_new
                || cliques.neighbourhood_queries() > queried_limit
                || self.probing_work.completed > self.probing_work.budget
            {
                break;
            }
            let before = cliques.num_cliques();
            let Some(reductions) = implications.probe(col, domain, cliques, &mut pseudocost, nnz, dual_fixes) else { continue };
            self.probing_work.budget += reductions as usize;
            let new_cliques = i64::from((cliques.num_cliques() - before).max(0));
            fixed_from_changes(&mut fixed, &mut changed, domain);
            let new_removed = fixed - start_fixed + implications.substitutions().len() + cliques.substitutions().len();
            if new_removed > removed {
                self.probing_work.budget += removed;
                if !self.subproblem {
                    queried_limit += 100 * (new_removed + start_fixed) as i64 + 1000 * new_cliques;
                }
                removed = new_removed;
                failed = 0;
            } else if self.subproblem || new_cliques == 0 {
                queried_limit -= (if tightened { 250 } else { 100 }) * failed;
                failed += 1;
            } else {
                queried_limit += 1000 * new_cliques;
                failed = 0;
            }
            self.probing_work.completed += 1;
            self.probing_work.column_probes[columns[col as usize] as usize] += 1;
            if domain.infeasible() {
                return Visit::Infeasible;
            }
        }
        Visit::Continue
    }

    fn normalise_clique_rows(&mut self) -> Visit {
        let tolerance = self.primal_tolerance();
        let epsilon = self.options.small_matrix_value;
        for row in 0..self.rows.len() {
            if self.deleted_rows[row] || self.row_sizes[row] <= 1 {
                continue;
            }
            let lower = self.bounds.get_sum_lower(row as HighsInt, 0.0);
            let upper = self.bounds.get_sum_upper(row as HighsInt, 0.0);
            if lower >= self.row_lower[row] - tolerance && upper <= self.row_upper[row] + tolerance {
                continue;
            }
            let entries: Vec<_> = self.matrix.row_sorted(row).collect();
            if !entries.iter().all(|entry| {
                let col = entry.index as usize;
                self.integrality[col] == HighsVarType::Integer && self.col_lower[col] == 0.0 && self.col_upper[col] == 1.0
            }) {
                continue;
            }
            let complemented = entries.iter().filter(|entry| entry.value < 0.0).count();
            if self.row_upper[row] == 1.0 - complemented as f64
                && entries.iter().all(|entry| entry.value.abs() == 1.0)
            {
                continue;
            }
            let coeffs: Vec<_> = entries.iter().map(|entry| entry.value).collect();
            let largest = coeffs.iter().map(|value| value.abs()).fold(0.0, f64::max);
            let smallest = coeffs.iter().map(|value| value.abs()).fold(INF, f64::min);
            if HighsCDouble::from(largest) / HighsCDouble::from(smallest) > 1e5 {
                continue;
            }
            let scalar = HighsIntegers::integral_scale(&coeffs, epsilon, epsilon);
            if scalar == 0.0 || scalar > 1e3 {
                continue;
            }
            let mut lhs = if lower < self.row_lower[row] - tolerance { self.row_lower[row] } else { -INF };
            let mut rhs = if upper > self.row_upper[row] + tolerance { self.row_upper[row] } else { INF };
            let direction = if rhs < INF { 1.0 } else { -1.0 };
            let scalar = direction * scalar;
            let mut offset = HighsCDouble::default();
            let strengths: Vec<_> = entries.iter().map(|entry| {
                let value = scalar * entry.value;
                if value < 0.0 {
                    offset += HighsCDouble::from(value) * self.col_upper[entry.index as usize];
                } else {
                    offset += HighsCDouble::from(value) * self.col_lower[entry.index as usize];
                }
                (value.abs(), value < 0.0)
            }).collect();
            lhs *= scalar;
            rhs *= scalar;
            if direction < 0.0 {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            if lhs != -INF {
                lhs = f64::from((lhs - offset - tolerance).ceil());
            }
            if rhs != INF {
                rhs = f64::from((rhs - offset + tolerance).floor());
            }
            let equation = lhs == rhs;
            if lhs != -INF && rhs != INF && !equation {
                continue;
            }
            let mut order: Vec<_> = (0..entries.len()).collect();
            pdqsort(&mut order, |&a, &b| strengths[a].0 > strengths[b].0);
            let start = order.partition_point(|&i| strengths[i].0 > rhs + tolerance);
            for &i in &order[..start] {
                let result = self.fix_dual_endpoint(entries[i].index as usize, strengths[i].1);
                if result != Visit::Continue {
                    return result;
                }
            }
            let n = order.len();
            if n - start < 2 || strengths[order[n - 2]].0 + strengths[order[n - 1]].0 <= rhs + tolerance {
                continue;
            }
            if equation && (strengths[order[start]].0 != strengths[order[n - 1]].0 || strengths[order[start]].0 != rhs) {
                continue;
            }
            self.scale_clique_row(row, scalar);
            let mut complemented = 0;
            for &i in &order[start..] {
                let (col, negative) = (entries[i].index as usize, strengths[i].1);
                let current = self.matrix.entry(entries[i].position as usize).2;
                let coefficient = if negative { -1.0 } else { 1.0 };
                if coefficient != current && !self.add_coefficient(row, col, coefficient - current) {
                    return Visit::Unsupported;
                }
                complemented += i32::from(negative);
            }
            self.change_row_side(row, 1.0 - f64::from(complemented), true);
            if equation {
                self.change_row_side(row, 1.0 - f64::from(complemented), false);
            }
            self.rekey_equation(row);
        }
        Visit::Continue
    }

    pub(super) fn scale_clique_row(&mut self, row: usize, scalar: f64) {
        self.invalidate_var_bound_origin(row);
        self.row_lower[row] *= scalar;
        self.row_upper[row] *= scalar;
        self.row_dual_lower[row] /= scalar.signum();
        self.row_dual_upper[row] /= scalar.signum();
        self.dual.lower[row] /= scalar;
        self.dual.upper[row] /= scalar;
        if scalar < 0.0 {
            std::mem::swap(&mut self.row_lower[row], &mut self.row_upper[row]);
            std::mem::swap(&mut self.row_dual_lower[row], &mut self.row_dual_upper[row]);
            std::mem::swap(&mut self.dual.lower[row], &mut self.dual.upper[row]);
            std::mem::swap(&mut self.dual.lower_source[row], &mut self.dual.upper_source[row]);
        }
        let entries: Vec<_> = self.matrix.row_sorted(row).collect();
        for entry in &entries {
            self.matrix.set_value(entry.position as usize, entry.value * scalar);
        }
        self.bounds.sum_scaled(row as HighsInt, scalar);
        for entry in entries {
            if (entry.value * scalar).abs() <= self.options.small_matrix_value {
                self.unlink(entry.position as usize);
            }
        }
        let tolerance = self.primal_tolerance();
        if self.row_upper[row] != INF {
            self.change_row_side(row, (self.row_upper[row] + tolerance).floor(), true);
        }
        if self.row_lower[row] != -INF {
            self.change_row_side(row, (self.row_lower[row] - tolerance).ceil(), false);
        }
    }
}
