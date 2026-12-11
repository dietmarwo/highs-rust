//! Propagate globally valid cut rows against bounds on the active node.

use super::*;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_implications::HighsImplications;

impl BoundHistory<'_> {
    pub(in crate::mip) fn propagate_cut_rows(
        &mut self, cuts: &HighsCutPool, rows: &[HighsInt],
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
    ) {
        let mut proposals = Vec::new();
        for &index in rows {
            let (columns, values, rhs) = cuts.row(index);
            let reason = Reason { kind: Reason::CUT_ROW_UPPER, index };
            let activity = self.compute_min_activity(columns, values);
            if !activity.finite.to_f64().is_finite() {
                continue;
            }
            if activity.num_infinite == 0 && activity.finite > rhs + self.feasibility_tolerance {
                self.mark_infeasible(reason);
                return;
            }
            let epsilon = self.model_rows.as_ref().map_or(K_HIGHS_TINY, |rows| rows.epsilon);
            let domain = RowDomain {
                lower: &self.lower,
                upper: &self.upper,
                integrality: self.integrality,
                feasibility_tolerance: self.feasibility_tolerance,
                epsilon,
            };
            domain.propagate_row_upper(columns, values, rhs, activity, &mut proposals);
            for &change in &proposals {
                self.change_bound_with_implications(change, reason, cliques, implications);
                if self.infeasible() {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_propagation_rolls_back_at_sibling_boundary() {
        let kinds = [HighsVarType::Integer; 2];
        let initial = BoundHistory::new(vec![0.0; 2], vec![1.0; 2], &kinds, 1e-7);
        let mut domain = BoundHistory::from_global_domain(&initial);
        let mut cuts = HighsCutPool::new(2, 5, 10);
        cuts.add_cut(1, 2, &mut [0, 1], &mut [1.0, 1.0], 1.0, true, true, false).unwrap();
        let cliques = HighsCliqueTable::new(2);
        let mut seen = 0;
        let mut rows = Vec::new();
        for first in [1.0, 0.0] {
            domain.change_bound(
                HighsDomainChange {
                    column: 0,
                    boundtype: if first == 1.0 { HighsBoundType::Lower } else { HighsBoundType::Upper },
                    boundval: first,
                },
                Reason::branching(),
            );
            cuts.rows_to_propagate(&mut seen, domain.changed_cols().iter().copied(), &mut rows);
            domain.propagate_cut_rows(&cuts, &rows, &cliques, None);
            assert!(!domain.infeasible());
            assert_eq!(domain.fixed_value(1), (first == 1.0).then_some(0.0));
            domain.backtrack();
        }
    }
}
