//! Main LP driver, parallel rows and dependent equations from HPresolve (MIT).

use super::*;
use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_dev, highs_log_user};
use crate::lp_data::hconst::{
    HighsLogType, K_PRESOLVE_RULE_AGGREGATOR, K_PRESOLVE_RULE_DEPENDENT_EQUATIONS,
    K_PRESOLVE_RULE_ENUMERATION, K_PRESOLVE_RULE_FOURIER_MOTZKIN,
    K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS, K_PRESOLVE_RULE_PROBING, K_PRESOLVE_RULE_SPARSIFY,
};
use crate::util::hfactor::{FactorMatrix, HFactor, K_BUILD_KERNEL_RETURN_TIMEOUT};
use crate::util::hfactor_const::{K_DEFAULT_PIVOT_THRESHOLD, K_DEFAULT_PIVOT_TOLERANCE};
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_utils::fractionality;
use std::collections::BTreeMap;
use std::time::Instant;

impl RowScan<'_> {
    pub(super) fn rule_test(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let log = &self.options.log_options;
        match self.options.presolve_rule_test as i32 {
            K_PRESOLVE_RULE_COL_STUFFING => {
                if self.rows.len() != 1 {
                    return Visit::Unsupported;
                }
                highs_log_user(
                    log,
                    HighsLogType::Info,
                    "HPresolve::presolveRuleTestColStuffing\n",
                    &[],
                );
                for col in 0..self.columns.len() {
                    let before = self.removed_cols;
                    let result = self.stuff_singleton(col);
                    if self.options.presolve_rule_logging {
                        let fixed = self.removed_cols - before;
                        let stat = &mut self.log[K_PRESOLVE_RULE_FIXED_COL as usize];
                        stat.call += fixed;
                        stat.col_removed += fixed;
                    }
                    if result != Visit::Continue {
                        return result;
                    }
                }
                highs_log_user(
                    log,
                    HighsLogType::Info,
                    "HPresolve::presolveRuleTestColStuffing: Stuffing removed %d rows and %d columns\n",
                    &[Arg::I(self.removed_rows as i64), Arg::I(self.removed_cols as i64)],
                );
                self.visit(0, stop, true)
            }
            K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS => {
                highs_log_user(
                    log,
                    HighsLogType::Info,
                    "HPresolve::presolveRuleTestParallelRowsAndCols\n",
                    &[],
                );
                self.parallel_rows_and_cols(&ColumnRules::new(self.options), stop)
            }
            K_PRESOLVE_RULE_AGGREGATOR => {
                highs_log_user(
                    log,
                    HighsLogType::Info,
                    "HPresolve::presolveRuleTestAggregator\n",
                    &[],
                );
                for col in 0..self.columns.len() {
                    self.propagate_dual(col);
                }
                self.aggregate(stop)
            }
            rule @ (K_PRESOLVE_RULE_PROBING | K_PRESOLVE_RULE_ENUMERATION) => {
                let name: &[u8] = if rule == K_PRESOLVE_RULE_PROBING {
                    b"Probing"
                } else {
                    b"Enumeration"
                };
                highs_log_user(
                    log,
                    HighsLogType::Info,
                    "HPresolve::presolveRuleTest%s\n",
                    &[Arg::S(name)],
                );
                Visit::Stopped
            }
            K_PRESOLVE_RULE_FOURIER_MOTZKIN => Visit::Unsupported,
            _ => Visit::Continue,
        }
    }

    pub(super) fn main_loop(
        &mut self,
        rules: &ColumnRules,
        stop: &impl Fn(usize) -> bool,
        report: &mut impl FnMut(HighsInt, HighsInt, HighsInt, bool),
    ) -> Visit {
        let full = self.options.presolve_mode != HighsInt::from(K_PRESOLVE_MODE_INITIAL_SWEEP)
            && !presolve_light(self.options);
        let enabled = |rule| full && rule_enabled(self.options, rule);
        let aggregate = enabled(K_PRESOLVE_RULE_AGGREGATOR);
        let parallel = enabled(K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS);
        let mut sparsify =
            enabled(K_PRESOLVE_RULE_SPARSIFY) && (self.mip || !may_require_basis_postsolve(self.options));
        let mut dependent = !self.mip && enabled(K_PRESOLVE_RULE_DEPENDENT_EQUATIONS);
        let mut fourier_motzkin = self.mip && enabled(K_PRESOLVE_RULE_FOURIER_MOTZKIN);
        let mut dominance = self.mip;
        let mut probe_again = self.mip && enabled(K_PRESOLVE_RULE_PROBING);
        let mut parallel_calls = 0;
        loop {
            let (rows, cols) = self.live_size();
            report(
                rows,
                cols,
                self.col_sizes.iter().sum::<usize>() as HighsInt,
                false,
            );
            let result = self.fast_loop(rules, stop);
            if result != Visit::Continue || self.reduced_to_empty() {
                return result;
            }
            let before = self.live_size();
            if fourier_motzkin {
                let result = if self.options.presolve_fm_obj_reformulation {
                    if self.has_fourier_motzkin_reduction() { Visit::Unsupported } else { Visit::Continue }
                } else {
                    self.eliminate_zero_cost_fourier_motzkin(stop)
                };
                if result != Visit::Continue || self.reduced_to_empty() {
                    return result;
                }
                fourier_motzkin = false;
            }
            if aggregate {
                let result = self.aggregate(stop);
                if result != Visit::Continue {
                    return result;
                }
            }
            if self.size_reduction(before) > 0.05 {
                continue;
            }
            if sparsify {
                let before: usize = self.col_sizes.iter().sum();
                let result = self.sparsify(stop);
                if result != Visit::Continue {
                    return result;
                }
                let after: usize = self.col_sizes.iter().sum();
                if after < before {
                    let percent = 100.0 * (1.0 - after as f64 / before as f64);
                    highs_log_dev(
                        &self.options.log_options,
                        HighsLogType::Info,
                        "Sparsify removed %.1f%% of nonzeros\n",
                        &[Arg::F(percent)],
                    );
                    let result = self.fast_loop(rules, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                }
                sparsify = false;
            }
            if parallel && parallel_calls < 5 {
                self.shrink_if_needed();
                let before = self.live_size();
                let result = self.parallel_rows_and_cols(rules, stop);
                if result != Visit::Continue {
                    return result;
                }
                parallel_calls += 1;
                if self.size_reduction(before) > 0.05 {
                    continue;
                }
            }
            let result = self.fast_loop(rules, stop);
            if result != Visit::Continue {
                return result;
            }
            if self.mip {
                let result = self.strengthen_mip_inequalities(stop);
                if result != Visit::Continue {
                    return result;
                }
            }
            let result = self.fast_loop(rules, stop);
            if result != Visit::Continue {
                return result;
            }
            if dominance {
                dominance = false;
                let before = self.live_size();
                let result = self.mip_dominated_columns(false, stop);
                if result != Visit::Continue {
                    return result;
                }
                // Fast presolve resets the reference's size accounting and
                // stops with at most 0.01 percent in its last pass.
                if self.size_reduction(before) > 0.0 {
                    let result = self.fast_loop(rules, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                }
            }
            if self.mip && !self.reduced_to_empty() {
                if enabled(K_PRESOLVE_RULE_ENUMERATION) {
                    let before = self.live_size();
                    let result = self.mip_probing_pass(stop, false);
                    if result != Visit::Continue {
                        return result;
                    }
                    if self.size_reduction(before) > 0.05 {
                        continue;
                    }
                }
                if probe_again {
                    let before = self.live_size();
                    for col in 0..self.columns.len() {
                        if !self.deleted_cols[col] && self.integrality[col] == HighsVarType::Continuous {
                            let result = self.convert_mip_implied_integer(col);
                            if result != Visit::Continue {
                                return result;
                            }
                        }
                    }
                    let result = self.mip_probing_pass(stop, true);
                    if result != Visit::Continue {
                        return result;
                    }
                    let size_reduction = self.size_reduction(before);
                    probe_again = self.probing_work.can_repeat(size_reduction);
                    sparsify = enabled(K_PRESOLVE_RULE_SPARSIFY);
                    if size_reduction > 0.05 || probe_again {
                        continue;
                    }
                    let result = self.fast_loop(rules, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                }
            }
            if dependent {
                self.shrink_if_needed();
                let before = self.live_size();
                self.remove_dependent_equations();
                dependent = false;
                if self.size_reduction(before) > 0.05 {
                    continue;
                }
            }
            if self.mip && self.probing_state.as_ref().is_some_and(|state| state.num_cliques() > 0) {
                let before = self.live_size();
                let result = self.mip_dominated_columns(true, stop);
                if result != Visit::Continue {
                    return result;
                }
                if self.size_reduction(before) > 0.0 {
                    let result = self.fast_loop(rules, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                }
            }
            return Visit::Continue;
        }
    }

    fn has_fourier_motzkin_reduction(&self) -> bool {
        let accept = |value: f64| value == 0.0 || (0.001..=1000.0).contains(&value.abs());
        for col in 0..self.columns.len() {
            let cost = self.col_cost[col];
            if self.deleted_cols[col] || self.col_sizes[col] == 0
                || col as HighsInt == self.input.fme_obj_col_
                || self.integrality[col] != HighsVarType::Continuous || !accept(cost)
                || (cost != 0.0 && !self.options.presolve_fm_obj_reformulation)
            {
                continue;
            }
            let rows: Vec<_> = self.matrix.column(col).map(|pos| self.matrix.entry(pos)).collect();
            if rows.iter().any(|&(row, _, value)| {
                self.row_lower[row] == self.row_upper[row] || !accept(value)
            }) {
                continue;
            }
            if cost != 0.0 {
                return true;
            }
            let mut sides = [
                i64::from(self.col_upper[col] != INF),
                i64::from(self.col_lower[col] != -INF),
            ];
            let mut nonzeros = sides;
            let mut overlap = BTreeMap::<usize, [i64; 2]>::new();
            for (row, _, value) in rows {
                let positive = (value > 0.0) == (self.row_upper[row] != INF);
                for (idx, is_upper) in [true, false].into_iter().enumerate() {
                    if self.ranged(row) || is_upper == positive {
                        sides[idx] += 1;
                        nonzeros[idx] += self.row_sizes[row] as i64;
                        for val in self.matrix.row_preorder(row) {
                            if val.index as usize != col {
                                overlap.entry(val.index as usize).or_default()[idx] += 1;
                            }
                        }
                    }
                }
            }
            let [positive, negative] = sides;
            if positive == 0 || negative == 0 {
                continue;
            }
            let old = nonzeros[0] + nonzeros[1];
            let new = positive * (nonzeros[1] - negative)
                + negative * (nonzeros[0] - positive)
                - overlap.values().map(|counts| counts[0] * counts[1]).sum::<i64>();
            if old > new || (old == new && positive + negative > positive * negative) {
                return true;
            }
        }
        false
    }

    fn reduced_to_empty(&self) -> bool {
        self.live_size() == (0, 0)
    }

    pub(super) fn live_size(&self) -> (HighsInt, HighsInt) {
        (
            self.rows.len() as HighsInt - self.removed_rows,
            self.input.num_col_ - self.removed_cols,
        )
    }

    fn size_reduction(&self, before: (HighsInt, HighsInt)) -> f64 {
        let after = self.live_size();
        crate::cxx::max(
            100.0 * (before.0 - after.0) as f64 / before.0 as f64,
            100.0 * (before.1 - after.1) as f64 / before.1 as f64,
        )
    }

    fn shrink_if_needed(&mut self) {
        let (rows, cols) = self.live_size();
        if self.row_extent - rows < self.row_extent / 2
            && self.col_extent - cols < self.col_extent / 2
        {
            return;
        }
        self.shrink_working_matrix();
    }

    pub(super) fn shrink_working_matrix(&mut self) {
        let (rows, cols) = self.live_size();
        self.row_extent = rows;
        self.col_extent = cols;
        for (index, deleted) in [
            (&mut self.row_index, &self.deleted_rows),
            (&mut self.col_index, &self.deleted_cols),
        ] {
            let mut next = 0;
            for (slot, &deleted) in index.iter_mut().zip(deleted) {
                *slot = if deleted { -1 } else { next };
                next += HighsInt::from(!deleted);
            }
        }
        // Keep stable row and column IDs for the queues and reduction records.
        // Recreate the reference's slot order and reaccumulate the activities.
        let mut csc = HighsSparseMatrix {
            name_: self.input.a_matrix_.name_.clone(),
            ..HighsSparseMatrix::default()
        };
        let all_cols: Vec<_> = (0..self.input.num_col_).collect();
        let all_rows: Vec<_> = (0..self.rows.len() as HighsInt).collect();
        self.matrix
            .write_csc(&mut csc, &all_cols, &all_rows, &self.col_sizes);
        self.matrix = PresolveMatrix::from_csc(&csc, self.rows.len(), self.columns.len());
        self.bounds = HighsLinearSumBounds::default();
        self.bounds.set_num_sums(self.rows.len() as HighsInt);
        for col in 0..self.columns.len() {
            for slot in csc.start_[col] as usize..csc.start_[col + 1] as usize {
                self.update_sum(col, slot, SumUpdate::Add);
            }
        }
        // A terminal empty LP skips export. Preserve the most recent CSC
        // layout, including its index maps after compaction.
        let mut write = 1;
        for (col, &deleted) in self.deleted_cols.iter().enumerate() {
            if !deleted {
                csc.start_[write] = csc.start_[col + 1];
                write += 1;
            }
        }
        csc.start_.truncate(write);
        for row in &mut csc.index_ {
            *row = self.row_index[*row as usize];
        }
        self.compacted_matrix = Some(csc);
        self.equations.clear();
        for row in 0..self.rows.len() {
            if !self.deleted_rows[row] && self.row_lower[row] == self.row_upper[row] {
                self.equations.insert((self.row_sizes[row], row));
                self.equation_sizes[row] = Some(self.row_sizes[row]);
            } else {
                self.equation_sizes[row] = None;
            }
        }
    }

    fn remove_dependent_equations(&mut self) {
        if self.equations.is_empty() {
            return;
        }
        let mut matrix = HighsSparseMatrix {
            num_col_: self.equations.len() as HighsInt,
            num_row_: self.col_extent + 1,
            start_: vec![0],
            ..HighsSparseMatrix::default()
        };
        let equations: Vec<_> = self.equations.iter().map(|&(_, row)| row).collect();
        let mut used = vec![false; self.col_extent as usize];
        for &row in &equations {
            for nz in self.matrix.row_preorder(row) {
                let col = self.col_index[nz.index as usize];
                used[col as usize] = true;
                matrix.index_.push(col);
                matrix.value_.push(nz.value);
            }
            if self.row_lower[row] != 0.0 {
                matrix.index_.push(self.col_extent);
                matrix.value_.push(self.row_lower[row]);
            }
            matrix.start_.push(matrix.value_.len() as HighsInt);
        }
        let plural = |n| if n == 1 { "" } else { "s" };
        let (m, n, nz) = (
            equations.len(),
            used.into_iter().filter(|&b| b).count(),
            matrix.value_.len(),
        );
        let message =
            |text: &str| highs_log_user(&self.options.log_options, HighsLogType::Info, text, &[]);
        message(&format!(
            "Considering dependency of {m} equation{} in {n} variable{} with {nz} nonzero{}\n",
            plural(m),
            plural(n),
            plural(nz)
        ));
        let mut basis: Vec<_> = (0..matrix.num_col_).collect();
        let mut factor = HFactor::new();
        factor.setup_from_matrix(
            &matrix,
            &basis,
            K_DEFAULT_PIVOT_THRESHOLD,
            K_DEFAULT_PIVOT_TOLERANCE,
            0,
            None,
        );
        let time_limit = (0.01 * self.options.time_limit).clamp(1.0, 100.0);
        factor.set_time_limit(time_limit);
        highs_log_dev(
            &self.options.log_options,
            HighsLogType::Info,
            "   Dependent equations search running with time limit of %.2fs\n",
            &[Arg::F(time_limit)],
        );
        let started = Instant::now();
        let deficiency = factor.build(FactorMatrix::of(&matrix), &mut basis, None);
        let elapsed = started.elapsed().as_secs_f64();
        let mut removed = 0;
        let mut removed_nz = 0;
        let mut fictitious = 0;
        if deficiency != K_BUILD_KERNEL_RETURN_TIMEOUT {
            for &col in &factor.var_with_no_pivot[..deficiency as usize] {
                if let Ok(col) = usize::try_from(col) {
                    let row = equations[col];
                    removed += 1;
                    removed_nz += self.row_sizes[row];
                    self.reductions.push(Reduction::RedundantRow {
                        row: self.rows[row] as usize,
                    });
                    self.remove_row(row);
                } else {
                    fictitious += 1;
                }
            }
            if self.options.log_dev_level.get() > 0 {
                let variables = self.col_extent;
                let mut detail = format!(
                    "Dependent equations search with {n} / {variables} variable{} and {nz} nonzero{} removed {removed} equation{} and {removed_nz} nonzero{} in {elapsed:.2}s with bounds in ({:.2}, {:.2})s",
                    plural(variables as usize), plural(nz), plural(removed), plural(removed_nz),
                    factor.min_time_bound_, factor.max_time_bound_,
                );
                if fictitious > 0 {
                    detail.push_str(&format!(
                        ", avoiding {fictitious} fictitious row{}",
                        plural(fictitious)
                    ));
                }
                detail.push('\n');
                highs_log_dev(
                    &self.options.log_options,
                    HighsLogType::Info,
                    "%s",
                    &[Arg::S(detail.as_bytes())],
                );
            } else {
                message(&format!("Dependent equations search removed {removed} equation{} and {removed_nz} nonzero{}\n", plural(removed), plural(removed_nz)));
            }
        } else {
            highs_log_user(
                &self.options.log_options,
                HighsLogType::Info,
                "   Dependent equations search terminated after %.3gs due to expected time exceeding limit\n",
                &[Arg::F(elapsed)],
            );
        }
        if self.options.presolve_rule_logging {
            let entry = &mut self.log[K_PRESOLVE_RULE_DEPENDENT_EQUATIONS as usize];
            entry.call += 1;
            entry.row_removed += removed as HighsInt;
        }
    }

    fn parallel_rows_and_cols(
        &mut self,
        rules: &ColumnRules,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let before = self.live_size();
        let result = self.parallel_pass(rules, stop);
        let after = self.live_size();
        if self.options.presolve_rule_logging {
            let entry = &mut self.log[K_PRESOLVE_RULE_PARALLEL_ROWS_AND_COLS as usize];
            entry.call += 1;
            entry.row_removed += before.0 - after.0;
            entry.col_removed += before.1 - after.1;
        }
        result
    }

    fn parallel_pass(&mut self, rules: &ColumnRules, stop: &impl Fn(usize) -> bool) -> Visit {
        let mut row_max = vec![(0.0, 0); self.rows.len()];
        let mut col_max = vec![(0.0, 0); self.columns.len()];
        let mut singletons = vec![0; self.rows.len()];
        let tolerance = self.options.small_matrix_value;
        let update_max = |max: &mut (f64, usize), index, value: f64| {
            let previous = max.0.abs();
            if value.abs() >= previous - tolerance
                && (value.abs() > previous + tolerance || index < max.1)
            {
                *max = (value, index);
            }
        };
        for (row, col, a) in self.matrix.entries() {
            if self.col_sizes[col] == 1 {
                col_max[col].0 = a;
                singletons[row] += 1;
            } else {
                update_max(&mut row_max[row], col, a);
                update_max(&mut col_max[col], row, a);
            }
        }
        let mut row_hash: Vec<_> = self
            .row_sizes
            .iter()
            .zip(&singletons)
            .map(|(&size, &single)| (size - single) as u64)
            .collect();
        let mut col_hash: Vec<_> = self.col_sizes.iter().map(|&size| size as u64).collect();
        let hash = |a| u64::from(HighsHashHelpers::double_hash_code(a));
        for (row, col, a) in self.matrix.entries() {
            if self.col_sizes[col] == 1 {
                col_hash[col] = self.row_index[row] as u64;
            } else {
                HighsHashHelpers::sparse_combine(
                    &mut row_hash[row],
                    self.col_index[col],
                    hash(a / row_max[row].0),
                );
                HighsHashHelpers::sparse_combine(
                    &mut col_hash[col],
                    self.row_index[row],
                    hash(a / col_max[col].0),
                );
            }
        }
        let mut buckets = BTreeMap::<u64, Vec<usize>>::new();
        for col in 0..self.columns.len() {
            if self.deleted_cols[col] {
                continue;
            }
            if self.col_sizes[col] == 0 {
                let result = self.visit_column(col, rules, stop);
                if result != Visit::Continue {
                    return result;
                }
                continue;
            }
            let bucket = buckets.entry(col_hash[col]).or_default();
            let mut deleted = None;
            for (position, &other) in bucket.iter().enumerate() {
                if self.col_sizes[col] != self.col_sizes[other] {
                    continue;
                }
                let both_integer = self.mip && self.integrality[col] == HighsVarType::Integer
                    && self.integrality[other] == HighsVarType::Integer;
                let swap = self.mip && self.integrality[col] == HighsVarType::Integer
                    && (!both_integer || col_max[col].0.abs() < col_max[other].0.abs());
                let (stay, duplicate) = if swap { (col, other) } else { (other, col) };
                let mut scale = col_max[duplicate].0 / col_max[stay].0;
                if both_integer {
                    if fractionality(scale).0 > tolerance {
                        continue;
                    }
                    scale = scale.round();
                }
                let Some(fix) = self.parallel_col_reduction(stay, duplicate, scale) else {
                    continue;
                };
                if fix.is_none() && self.mip && !self.legal_mip_merge(stay, duplicate, scale) {
                    continue;
                }
                let entries: Vec<_> = self
                    .matrix
                    .column(stay)
                    .map(|p| self.matrix.entry(p))
                    .collect();
                if entries.iter().all(|&(row, _, a)| {
                    self.matrix.find(row, duplicate).is_some_and(|p| {
                        (self.matrix.entry(p).2 - HighsCDouble::from(scale) * a).abs() <= tolerance
                    })
                }) {
                    let remove = if let Some((remove, upper)) = fix {
                        let (value, status) = if upper {
                            (self.col_upper[remove], Basis::Upper)
                        } else {
                            (self.col_lower[remove], Basis::Lower)
                        };
                        let result = self.fix_col(remove, value, self.col_cost[remove], status);
                        if result != Visit::Continue {
                            return result;
                        }
                        remove
                    } else {
                        let result = self.merge_column(stay, duplicate, scale);
                        if result != Visit::Continue {
                            return result;
                        }
                        duplicate
                    };
                    deleted = Some((position, remove));
                    break;
                }
            }
            if let Some((position, remove)) = deleted {
                if remove != col {
                    bucket.remove(position);
                }
                if self.check(stop) == Visit::Stopped {
                    return Visit::Stopped;
                }
                let result = self.drain_singletons(stop, false);
                if result != Visit::Continue {
                    return result;
                }
            } else {
                bucket.push(col);
            }
        }
        buckets.clear();
        let basis = !self.mip && may_require_basis_postsolve(self.options);
        for row in 0..self.rows.len() {
            if self.deleted_rows[row] {
                continue;
            }
            let singleton_count = self.row_singletons(row);
            let size = self.row_sizes[row];
            if size <= 1
                || size == singleton_count
                || (size == 2 && self.row_lower[row] == self.row_upper[row])
            {
                let result = self.visit(row, stop, false);
                if result != Visit::Continue {
                    return result;
                }
                continue;
            }
            // Both participating rows require zero extra singleton columns
            // for the basis-compatible duplicate-row reduction.
            if singleton_count != 0 && basis {
                continue;
            }
            let bucket = buckets.entry(row_hash[row]).or_default();
            let mut position = 0;
            let mut changed = None;
            let mut entries: Vec<_> = self.matrix.row_sorted(row).collect();
            while let Some(&other) = bucket.get(position) {
                if self.deleted_rows[other] {
                    position += 1;
                    continue;
                }
                let single = self.row_singletons(row);
                let other_single = self.row_singletons(other);
                let equation = self.row_lower[row] == self.row_upper[row];
                let other_eq = self.row_lower[other] == self.row_upper[other];
                let common = self.row_sizes[row] - single == self.row_sizes[other] - other_single;
                let compatible = if single > 1 || other_single > 1 {
                    (single == 0 && equation) || (other_single == 0 && other_eq)
                } else {
                    single == other_single || equation || other_eq
                };
                if (basis && other_single != 0) || !common || !compatible {
                    position += 1;
                    continue;
                }
                let scale = row_max[other].0 / row_max[row].0;
                let parallel = entries
                    .iter()
                    .filter(|nz| self.col_sizes[nz.index as usize] != 1)
                    .all(|nz| {
                        self.matrix.find(other, nz.index as usize).is_some_and(|p| {
                            (self.matrix.entry(p).2 - HighsCDouble::from(scale) * nz.value).abs()
                                <= tolerance
                        })
                    });
                if !parallel {
                    position += 1;
                    continue;
                }
                if single == 0 && other_single == 0 {
                    let result = self.merge_row(other, row, scale, &entries, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                    changed = Some(row);
                    break;
                }
                if equation {
                    let result = self.add_parallel_equation(row, other, -scale, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                    changed = Some(other);
                    bucket.remove(position);
                    if self.deleted_rows[row] || self.row_sizes[row] == self.row_singletons(row) {
                        break;
                    }
                    entries = self.matrix.row_sorted(row).collect();
                } else if other_eq {
                    let scale = -row_max[row].0 / row_max[other].0;
                    let result = self.add_parallel_equation(other, row, scale, stop);
                    if result != Visit::Continue {
                        return result;
                    }
                    changed = Some(row);
                    break;
                } else {
                    position += 1;
                }
            }
            if changed != Some(row)
                && !self.deleted_rows[row]
                && self.row_sizes[row] != self.row_singletons(row)
            {
                bucket.push(row);
            }
            if changed.is_some() && self.check(stop) == Visit::Stopped {
                return Visit::Stopped;
            }
        }
        Visit::Continue
    }

    fn row_singletons(&self, row: usize) -> usize {
        self.matrix
            .row_preorder(row)
            .filter(|nz| self.col_sizes[nz.index as usize] == 1)
            .count()
    }

    fn add_parallel_equation(
        &mut self,
        equation: usize,
        row: usize,
        scale: f64,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        self.reductions.push(Reduction::EqualityRowAddition {
            row: self.rows[row] as usize,
            equation: self.rows[equation] as usize,
            scale,
        });
        let entries: Vec<_> = self.matrix.row_sorted(equation).collect();
        for nz in entries {
            let col = nz.index as usize;
            if let Some(slot) = self.matrix.find(row, col) {
                self.unlink(slot);
            } else if !self.add_coefficient(row, col, scale * nz.value) {
                return Visit::Unsupported;
            }
        }
        self.shift_row(row, HighsCDouble::from(scale) * self.row_upper[equation]);
        self.rekey_equation(row);
        self.visit(row, stop, false)
    }

    fn parallel_col_reduction(
        &self,
        stay: usize,
        duplicate: usize,
        scale: f64,
    ) -> Option<Option<(usize, bool)>> {
        let diff =
            f64::from(self.col_cost[stay] * HighsCDouble::from(scale) - self.col_cost[duplicate]);
        let tol = self.options.dual_feasibility_tolerance;
        let sign = scale > 0.0;
        let implied = |col, upper| {
            if !self.mip {
                return self.implied_with_margin(col, upper, self.primal_tolerance());
            }
            let integer = self.integrality[stay] == HighsVarType::Integer;
            let duplicate_int = self.integrality[duplicate] == HighsVarType::Integer;
            if (col == stay && integer && !duplicate_int)
                || (col == duplicate && integer && duplicate_int && scale != 1.0)
            {
                return false;
            }
            let tol = self.primal_tolerance();
            if upper {
                self.implied.upper[col] <= self.col_upper[col] + tol
            } else {
                self.implied.lower[col] >= self.col_lower[col] - tol
            }
        };
        let prefer_stay = || {
            if implied(stay, sign) && self.col_lower[duplicate] != -INF {
                Some((duplicate, false))
            } else if implied(duplicate, false)
                && (if sign {
                    self.col_upper[stay] != INF
                } else {
                    self.col_lower[stay] != -INF
                })
            {
                Some((stay, sign))
            } else {
                None
            }
        };
        let prefer_duplicate = || {
            if implied(stay, !sign) && self.col_upper[duplicate] != INF {
                Some((duplicate, true))
            } else if implied(duplicate, true)
                && (if sign {
                    self.col_lower[stay] != -INF
                } else {
                    self.col_upper[stay] != INF
                })
            {
                Some((stay, !sign))
            } else {
                None
            }
        };
        if diff < -tol {
            prefer_stay().map(Some)
        } else if diff > tol {
            prefer_duplicate().map(Some)
        } else {
            let fix = if implied(stay, sign) && self.col_lower[duplicate] != -INF {
                Some((duplicate, false))
            } else {
                prefer_duplicate().or_else(prefer_stay)
            };
            Some(fix)
        }
    }

    fn legal_mip_merge(&self, stay: usize, remove: usize, scale: f64) -> bool {
        let x_int = self.integrality[stay] == HighsVarType::Integer;
        let y_int = self.integrality[remove] == HighsVarType::Integer;
        let tol = self.primal_tolerance();
        let range = |col, int| {
            let (lo, hi): (f64, f64) = (self.col_lower[col], self.col_upper[col]);
            if int { (hi + tol).floor() - (lo - tol).ceil() } else { hi - lo }
        };
        let scale = scale.abs();
        scale > 0.0 && match (x_int, y_int) {
            (true, true) => scale <= range(stay, true) + 1.0 + tol,
            (true, false) => scale >= 1.0 / range(remove, false),
            (false, true) => scale <= range(stay, false),
            (false, false) => true,
        }
    }

    fn merge_column(&mut self, stay: usize, remove: usize, scale: f64) -> Visit {
        let x = [self.col_lower[stay], self.col_upper[stay]];
        let y = [self.col_lower[remove], self.col_upper[remove]];
        let reverse = usize::from(scale < 0.0);
        let lo = x[0] + scale * y[reverse];
        let hi = x[1] + scale * y[1 - reverse];
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Visit::Unsupported;
        }
        self.reductions.push(Reduction::DuplicateColumn {
            col: self.columns[stay] as usize,
            duplicate: self.columns[remove] as usize,
            bounds: x,
            duplicate_bounds: y,
            scale,
            integer: if self.mip {
                [stay, remove].map(|col| self.integrality[col] == HighsVarType::Integer)
            } else {
                [false; 2]
            },
        });
        let redetect_implied_integer = self.mip && self.integrality[stay] == HighsVarType::Integer
            && self.integrality[remove] == HighsVarType::ImplicitInteger;
        if self.mip && self.integrality[stay] == HighsVarType::Integer
            && self.integrality[remove] != HighsVarType::Integer
        {
            self.integrality[stay] = HighsVarType::Continuous;
        }
        self.mark_changed_col(stay);
        if self.mip {
            let result = self.change_mip_col_bounds(stay, lo, hi);
            if result != Visit::Continue {
                return result;
            }
        } else {
            self.col_lower[stay] = lo;
            self.update_relaxed_bound(stay, SumUpdate::Lower(x[0]), false);
            self.col_upper[stay] = hi;
            self.update_relaxed_bound(stay, SumUpdate::Upper(x[1]), true);
        }
        self.deleted_cols[remove] = true;
        self.removed_cols += 1;
        while let Some(slot) = self.matrix.column_head(remove) {
            let row = self.matrix.entry(slot).0;
            self.unlink(slot);
            self.rekey_equation(row);
        }
        self.col_cost[remove] = 0.0;
        if self.implied.lower_source[stay] != -1 {
            self.change_implied(stay, -INF, -1, false);
        }
        if self.implied.upper_source[stay] != -1 {
            self.change_implied(stay, INF, -1, true);
        }
        if redetect_implied_integer {
            return self.convert_mip_implied_integer(stay);
        }
        Visit::Continue
    }

    fn merge_row(
        &mut self,
        stay: usize,
        remove: usize,
        scale: f64,
        entries: &[SliceNonzero],
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        self.clear_implied_dual(remove);
        self.clear_implied_dual(stay);
        let (mut lo, mut hi) = if scale > 0.0 {
            (
                self.row_lower[remove] * scale,
                self.row_upper[remove] * scale,
            )
        } else {
            (
                self.row_upper[remove] * scale,
                self.row_lower[remove] * scale,
            )
        };
        let tol = self.primal_tolerance();
        if hi < self.row_lower[stay] - tol {
            return Visit::Infeasible;
        }
        hi = hi.max(self.row_lower[stay]);
        let upper = hi < self.row_upper[stay];
        if upper {
            let scaled = self.row_dual_lower[stay] * scale;
            let other = if scale > 0.0 {
                &mut self.row_dual_lower[remove]
            } else {
                &mut self.row_dual_upper[remove]
            };
            let old = *other / scale;
            *other = scaled;
            self.row_dual_lower[stay] = old;
            self.set_row_side(stay, hi, true, false);
        }
        if lo > self.row_upper[stay] + tol {
            return Visit::Infeasible;
        }
        lo = lo.min(self.row_upper[stay]);
        let lower = lo > self.row_lower[stay];
        if lower {
            let scaled = self.row_dual_upper[stay] * scale;
            let other = if scale > 0.0 {
                &mut self.row_dual_upper[remove]
            } else {
                &mut self.row_dual_lower[remove]
            };
            let old = *other / scale;
            *other = scaled;
            self.row_dual_upper[stay] = old;
            self.set_row_side(stay, lo, false, false);
        }
        self.reductions.push(Reduction::DuplicateRow {
            row: self.rows[stay] as usize,
            duplicate: self.rows[remove] as usize,
            scale,
            lower,
            upper,
        });
        self.mark_row_deleted(remove);
        for entry in entries {
            self.unlink(entry.position as usize);
        }
        self.check(stop)
    }
}
