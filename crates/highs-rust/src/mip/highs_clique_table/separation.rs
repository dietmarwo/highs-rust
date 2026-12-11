//! Serial violated-clique separation from HiGHS `HighsCliqueTable.cpp` (MIT).

use super::{CliqueVar, HighsCliqueTable};
use crate::ext::pdqsort::pdqsort;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::BoundHistory;
use crate::util::highs_int::HighsInt;

fn weight(var: CliqueVar, point: &[f64]) -> f64 {
    let value = point[var.col as usize];
    if var.val {
        value
    } else {
        1.0 - value
    }
}

struct CliqueSearch<'a> {
    table: &'a HighsCliqueTable,
    point: &'a [f64],
    candidates: Vec<CliqueVar>,
    current: Vec<CliqueVar>,
    current_weight: f64,
    minimum_weight: f64,
    cliques: Vec<Vec<CliqueVar>>,
    neighbours: Vec<usize>,
    calls: usize,
    max_cliques: usize,
    queries: i64,
    max_queries: i64,
    tolerance: f64,
}

impl CliqueSearch<'_> {
    fn stop(&self) -> bool {
        self.calls == 10_000
            || self.cliques.len() == self.max_cliques
            || self.queries > self.max_queries
    }

    fn recurse(&mut self, mut candidate_count: usize, excluded: &[CliqueVar]) {
        let mut upper_weight = self.current_weight;
        for &candidate in &self.candidates[..candidate_count] {
            upper_weight += weight(candidate, self.point);
        }
        if upper_weight < self.minimum_weight - self.tolerance {
            return;
        }
        if candidate_count == 0 && excluded.is_empty() {
            if self.minimum_weight < upper_weight - self.tolerance {
                self.max_cliques -= self.cliques.len();
                self.cliques.clear();
                self.minimum_weight = upper_weight;
            }
            self.cliques.push(self.current.clone());
            return;
        }
        self.calls += 1;
        if self.stop() {
            return;
        }

        let mut pivot = CliqueVar { col: 0, val: false };
        let mut pivot_weight = -1.0;
        for &candidate in excluded.iter().chain(&self.candidates[..candidate_count]) {
            let candidate_weight = weight(candidate, self.point);
            if candidate_weight > pivot_weight {
                pivot = candidate;
                pivot_weight = candidate_weight;
                if pivot_weight >= 1.0 - self.tolerance {
                    break;
                }
            }
        }
        self.table.query_neighbours(
            pivot,
            &self.candidates[..candidate_count],
            &mut self.neighbours,
            &mut self.queries,
        );
        let mut branches = Vec::with_capacity(candidate_count);
        let mut index = 0;
        for next in self.neighbours.iter().copied().chain([candidate_count]) {
            branches.extend_from_slice(&self.candidates[index..next]);
            index = next + 1;
        }
        pdqsort(&mut branches, |&left, &right| {
            (weight(left, self.point), left.index()) > (weight(right, self.point), right.index())
        });
        let mut local_excluded = excluded.to_vec();
        for branch in branches {
            let next_count = self.table.partition_neighbours(
                branch,
                &mut self.candidates[..candidate_count],
                &mut self.neighbours,
                &mut self.queries,
            );
            let next_excluded = self.table.partition_neighbours(
                branch,
                &mut local_excluded,
                &mut self.neighbours,
                &mut self.queries,
            );
            self.current.push(branch);
            let branch_weight = weight(branch, self.point);
            self.current_weight += branch_weight;
            self.recurse(next_count, &local_excluded[..next_excluded]);
            if self.stop() {
                return;
            }
            self.current.pop();
            self.current_weight -= branch_weight;
            upper_weight -= branch_weight;
            if upper_weight < self.minimum_weight {
                return;
            }
            let position = next_count
                + self.candidates[next_count..candidate_count]
                    .iter()
                    .position(|&candidate| candidate == branch)
                    .expect("branch is outside its neighbourhood");
            candidate_count -= 1;
            self.candidates.swap(position, candidate_count);
            local_excluded.push(branch);
        }
    }
}

impl HighsCliqueTable {
    fn query_neighbours(
        &self,
        var: CliqueVar,
        set: &[CliqueVar],
        neighbours: &mut Vec<usize>,
        queries: &mut i64,
    ) {
        neighbours.clear();
        if self.num_literal_cliques(var) == 0 {
            return;
        }
        for (pos, &candidate) in set.iter().enumerate() {
            if candidate.col != var.col && self.find_common_clique_id(queries, var, candidate) != -1
            {
                neighbours.push(pos);
            }
        }
    }

    fn partition_neighbours(
        &self,
        var: CliqueVar,
        set: &mut [CliqueVar],
        neighbours: &mut Vec<usize>,
        queries: &mut i64,
    ) -> usize {
        self.query_neighbours(var, set, neighbours, queries);
        for (pos, &neighbour) in neighbours.iter().enumerate() {
            set.swap(pos, neighbour);
        }
        neighbours.len()
    }

    pub fn separate_cliques(
        &mut self,
        model: &HighsLp,
        integral_columns: &[HighsInt],
        point: &[f64],
        domain: &BoundHistory<'_>,
        pool: &mut HighsCutPool,
        total_lp_iterations: u64,
    ) -> usize {
        let model_nonzeros = model.num_nz();
        let work = i64::try_from(total_lp_iterations).unwrap_or(i64::MAX);
        let max_queries = 1_000_000i64
            .saturating_add((model_nonzeros as i64).saturating_mul(100))
            .saturating_add(work.saturating_mul(1000));
        let prior_queries = self.neighbourhood_queries();
        if prior_queries > max_queries {
            return 0;
        }
        let tolerance = domain.feasibility_tolerance();
        let mut positive = Vec::new();
        let mut zero = Vec::new();
        for &col in integral_columns {
            if self.substitution(col).is_some() || self.col_deleted[col as usize] {
                continue;
            }
            for val in [false, true] {
                let var = CliqueVar { col, val };
                if self.num_literal_cliques(var) != 0 {
                    if weight(var, point) > tolerance {
                        positive.push(var);
                    } else {
                        zero.push(var);
                    }
                }
            }
        }
        let count = positive.len();
        let mut search = CliqueSearch {
            table: self,
            point,
            candidates: positive,
            current: Vec::new(),
            current_weight: 0.0,
            minimum_weight: 1.05,
            cliques: Vec::new(),
            neighbours: Vec::new(),
            calls: 0,
            max_cliques: 100,
            queries: 0,
            max_queries: max_queries - prior_queries,
            tolerance,
        };
        search.recurse(count, &[]);
        let CliqueSearch {
            mut cliques,
            mut neighbours,
            mut queries,
            ..
        } = search;
        let mut added = 0;
        for clique in &mut cliques {
            let mut end = zero.len();
            for &var in clique.iter() {
                end =
                    self.partition_neighbours(var, &mut zero[..end], &mut neighbours, &mut queries);
                if end == 0 {
                    break;
                }
            }
            if end != 0 {
                self.random.shuffle(&mut zero[..end]);
                let mut start = 0;
                while start < end {
                    let var = zero[start];
                    start += 1;
                    end = start
                        + self.partition_neighbours(
                            var,
                            &mut zero[start..end],
                            &mut neighbours,
                            &mut queries,
                        );
                }
                clique.extend_from_slice(&zero[..end]);
            }
            let mut columns = Vec::with_capacity(clique.len());
            let mut values = Vec::with_capacity(clique.len());
            let mut rhs: f64 = 1.0;
            for &var in clique.iter() {
                columns.push(var.col);
                values.push(if var.val { 1.0 } else { -1.0 });
                rhs -= f64::from(u8::from(!var.val));
            }
            added += usize::from(
                pool.add_cut(
                    model.num_row_,
                    model_nonzeros,
                    &mut columns,
                    &mut values,
                    (rhs + 0.5).floor(),
                    true,
                    false,
                    false,
                )
                .is_some(),
            );
        }
        self.restore_neighbourhood_queries(prior_queries.saturating_add(queries));
        if self.cliques.len() > 2 {
            for mut clique in cliques {
                clique.retain(|var| !self.col_deleted[var.col as usize]);
                if clique.len() <= 2 {
                    continue;
                }
                let previous_cliques = self.num_cliques();
                if self.subsumption(&clique, false).0 {
                    continue;
                }
                if !self.infeas_vertex_stack.is_empty() {
                    clique.retain(|var| domain.fixed_value(var.col).is_none());
                }
                if !clique.is_empty() && self.num_cliques() != previous_cliques {
                    self.do_add_clique(&clique, false, -1);
                }
            }
        }
        added
    }
}
