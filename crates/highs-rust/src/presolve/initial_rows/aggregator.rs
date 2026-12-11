//! Continuous aggregation from HPresolveAggregator.cpp (MIT).

use super::{RowScan, Visit};
use crate::lp_data::hconst::K_PRESOLVE_RULE_AGGREGATOR;
use crate::lp_data::hconst::HighsVarType;
use crate::util::highs_hash::{CxxPair, HighsHashHelpers};

impl RowScan<'_> {
    pub(super) fn aggregate(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let before = (self.removed_rows, self.removed_cols);
        let result = self.aggregate_rows(stop);
        if self.options.presolve_rule_logging {
            let rule = &mut self.log[K_PRESOLVE_RULE_AGGREGATOR as usize];
            rule.call += 1;
            rule.row_removed += self.removed_rows - before.0;
            rule.col_removed += self.removed_cols - before.1;
        }
        result
    }

    fn aggregate_rows(&mut self, stop: &impl Fn(usize) -> bool) -> Visit {
        let mut candidates = std::mem::take(&mut self.opportunities);
        candidates.retain(|&(row, col)| self.aggregation_candidate(row, col));
        candidates.sort_unstable_by_key(|&(row, col)| {
            let (r, c) = (self.row_sizes[row], self.col_sizes[col]);
            let min = r.min(c);
            (
                min != 2,
                (r as u64) * (c as u64),
                min,
                HighsHashHelpers::hash(&CxxPair::new(
                    self.row_index[row] as u32,
                    self.col_index[col] as u32,
                )),
                row,
                col,
            )
        });
        // Keep the sorted candidates ahead of opportunities appended by
        // activity updates during a substitution.
        self.opportunities = candidates;
        let mut failures = 0;
        let mut cursor = 0;
        while let Some(&(row, col)) = self.opportunities.get(cursor) {
            cursor += 1;
            if !self.aggregation_candidate(row, col) {
                self.opportunities[cursor - 1].0 = usize::MAX;
                continue;
            }
            let Some(pivot) = self.matrix.find(row, col) else {
                self.opportunities[cursor - 1].0 = usize::MAX;
                continue;
            };
            if self.mip && self.integrality[col] == HighsVarType::Integer {
                match self.mip_implied_integral(col) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(result) => return result,
                }
            }
            if self.row_sizes[row] != 2 && self.col_sizes[col] != 2 {
                let p = self.matrix.entry(pivot).2.abs();
                let threshold = self.options.presolve_pivot_threshold;
                let row_max = self
                    .matrix
                    .row_preorder(row)
                    .map(|nz| nz.value.abs())
                    .fold(0.0, f64::max);
                let col_max = self
                    .matrix
                    .column(col)
                    .map(|slot| self.matrix.entry(slot).2.abs())
                    .fold(0.0, f64::max);
                if p < row_max * threshold && p < col_max * threshold {
                    self.opportunities[cursor - 1].0 = usize::MAX;
                    continue;
                }
                let row_cols: Vec<_> = self
                    .matrix
                    .row_sorted(row)
                    .map(|nz| nz.index as usize)
                    .collect();
                let other_rows: Vec<_> = self
                    .matrix
                    .column(col)
                    .map(|slot| self.matrix.entry(slot).0)
                    .filter(|&r| r != row)
                    .collect();
                let mut fill = 1 - (self.row_sizes[row] + self.col_sizes[col]) as i64;
                let limit = self.options.presolve_substitution_maxfillin as i64;
                for other in other_rows {
                    for &c in &row_cols {
                        fill += i64::from(self.matrix.find(other, c).is_none());
                    }
                    if fill > limit {
                        break;
                    }
                }
                if fill > limit {
                    failures += 1;
                    if failures == 3 {
                        break;
                    }
                    continue;
                }
                failures = 0;
            }
            let result = self.substitute_free(row, col, true);
            if result != Visit::Continue {
                return result;
            }
            self.opportunities[cursor - 1].0 = usize::MAX;
            let result = self.drain_singletons(stop, false);
            if result != Visit::Continue {
                return result;
            }
            if self.check(stop) == Visit::Stopped {
                return Visit::Stopped;
            }
        }
        self.opportunities.retain(|&(row, _)| row != usize::MAX);
        Visit::Continue
    }

    fn aggregation_candidate(&self, row: usize, col: usize) -> bool {
        !self.deleted_rows[row]
            && !self.deleted_cols[col]
            && self.is_implied_free(col)
            && self.dual_side(row).is_some()
    }
}
