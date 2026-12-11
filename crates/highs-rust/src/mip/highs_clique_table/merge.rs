//! Serial clique extension and subsumption from HighsCliqueTable.cpp (MIT).

use super::{BoundHistory, CliqueVar, HighsCliqueTable, HighsImplications, HighsInt, K_HIGHS_I_INF};
use crate::ext::pdqsort::{pdqsort_branchless, pdqsort_less};

impl HighsCliqueTable {
    pub(crate) fn clique_cover(&self, vars: &mut [CliqueVar]) -> Vec<Vec<CliqueVar>> {
        let mut positions = vec![usize::MAX; self.num_cliques_var.len()];
        for (index, var) in vars.iter().enumerate() {
            positions[var.index()] = index;
        }
        let mut cover = Vec::new();
        let mut neighbours = Vec::new();
        let mut pos = 0;
        while pos < vars.len() {
            let mut end = vars.len();
            let mut start = pos;
            while start < end {
                pdqsort_branchless(&mut vars[start..end], |&a, &b| self.num_literal_cliques(a) > self.num_literal_cliques(b));
                for (index, var) in vars[start..end].iter().enumerate() {
                    positions[var.index()] = start + index;
                }
                let var = vars[start];
                start += 1;
                self.cover_neighbours(var, vars, &positions, start, end, &mut neighbours);
                for (index, &neighbour) in neighbours.iter().enumerate() {
                    vars.swap(start + index, neighbour);
                    positions[vars[start + index].index()] = start + index;
                    positions[vars[neighbour].index()] = neighbour;
                }
                end = start + neighbours.len();
            }
            let mut clique = vars[pos..end].to_vec();
            for &other in &vars[..pos] {
                if clique.iter().all(|&member| self.have_common_clique(other, member)) {
                    clique.push(other);
                }
            }
            cover.push(clique);
            pos = end;
        }
        let mut occurrences = vec![0; self.num_cliques_var.len()];
        for clique in &cover {
            for var in clique {
                occurrences[var.index()] += 1;
            }
        }
        cover.retain(|clique| {
            if clique.iter().all(|var| occurrences[var.index()] >= 2) {
                for var in clique {
                    occurrences[var.index()] -= 1;
                }
                false
            } else {
                true
            }
        });
        cover
    }

    fn cover_neighbours(
        &self, var: CliqueVar, vars: &[CliqueVar], positions: &[usize], start: usize, end: usize,
        neighbours: &mut Vec<usize>,
    ) {
        neighbours.clear();
        let mut entries = 0;
        let many = self.inverted_hash_list[var.index()].for_each(|&id, _| {
            entries += self.cliques[id as usize].len() as usize;
            entries > end - start
        }) || self.inverted_hash_list_size_two[var.index()].for_each(|_, _| {
            entries += 2;
            entries > end - start
        });
        if many {
            neighbours.extend((start..end).filter(|&index| self.have_common_clique(var, vars[index])));
        } else {
            self.neighbourhood_queries.set(self.neighbourhood_queries() + entries as i64);
            let mut collect = |&id: &HighsInt| {
                neighbours.extend(self.clique(id).iter().filter_map(|&member| {
                    let index = positions[member.index()];
                    (member.col != var.col && index >= start && index < end).then_some(index)
                }));
                false
            };
            self.inverted_hash_list[var.index()].for_each(|id, _| collect(id));
            self.inverted_hash_list_size_two[var.index()].for_each(|id, _| collect(id));
            pdqsort_less(neighbours);
            neighbours.dedup();
        }
    }

    pub fn merge_cliques(
        &mut self,
        domain: &mut BoundHistory<'_>,
        implications: &HighsImplications,
        nonzeros: HighsInt,
    ) -> Vec<(HighsInt, CliqueVar)> {
        let mut row_extensions = Vec::new();
        let mut seen = vec![false; self.inverted_hash_list.len()];
        let mut non_model = false;
        let slots = self.cliques.len();
        let max_entries = self.num_entries.saturating_add(nonzeros);
        for id in 0..slots {
            let clique = self.cliques[id];
            if clique.start < 0 || (!clique.equality && clique.origin == K_HIGHS_I_INF) {
                continue;
            }
            if clique.origin == -1 {
                non_model = true;
                continue;
            }
            let members = self.clique(id as HighsInt).to_vec();
            let mut extension = self.clique_extension(&members, domain, false, &mut seen);
            if clique.equality {
                for v in extension {
                    self.vertex_infeasible(domain, v, Some(implications));
                }
            } else {
                self.cliques[id].origin = K_HIGHS_I_INF;
                self.remove_clique(id as HighsInt, true);
                let count = extension.len();
                extension.extend(members.into_iter().filter(|v| !self.col_deleted[v.col as usize]));
                let (redundant, dominates) = self.subsumption(&extension, true);
                if redundant && dominates {
                    self.deleted_rows.push(clique.origin);
                } else {
                    row_extensions.extend(extension[..count].iter().map(|&v| (clique.origin, v)));
                    if !redundant {
                        extension.retain(|v| domain.fixed_value(v.col) != Some(f64::from(u8::from(!v.val))));
                        if extension.len() > 1 {
                            self.do_add_clique(&extension, false, clique.origin);
                        }
                    }
                }
            }
            self.process_infeasible_vertices(domain, Some(implications));
            if domain.infeasible() || self.num_entries >= max_entries {
                break;
            }
        }
        if non_model && !domain.infeasible() {
            for id in 0..slots {
                let clique = self.cliques[id];
                if clique.start < 0 || clique.origin != -1 {
                    continue;
                }
                let mut members = self.clique(id as HighsInt).to_vec();
                self.remove_clique(id as HighsInt, true);
                if members.iter().all(|v| domain.fixed_value(v.col).is_some()) {
                    continue;
                }
                members.extend(self.clique_extension(&members, domain, true, &mut seen));
                members.retain(|v| !self.col_deleted[v.col as usize]);
                if members.len() > 2 {
                    let (redundant, _) = self.subsumption(&members, false);
                    if redundant {
                        members.clear();
                    }
                    if !self.infeas_vertex_stack.is_empty() {
                        members.retain(|v| domain.fixed_value(v.col).is_none());
                    }
                }
                members.retain(|v| domain.fixed_value(v.col) != Some(f64::from(u8::from(!v.val))));
                self.process_infeasible_vertices(domain, Some(implications));
                if domain.infeasible() {
                    break;
                }
                if members.len() > 1 {
                    self.do_add_clique(&members, false, K_HIGHS_I_INF);
                }
            }
        }
        row_extensions
    }

    fn clique_extension(
        &mut self, members: &[CliqueVar], domain: &BoundHistory<'_>, skip_fixed_seed: bool,
        seen: &mut [bool],
    ) -> Vec<CliqueVar> {
        let Some(seed) = members.iter().copied()
            .filter(|v| !skip_fixed_seed || domain.fixed_value(v.col).is_none())
            .min_by_key(|&v| self.num_literal_cliques(v))
            else { return Vec::new() };
        for v in members {
            seen[v.index()] = true;
        }
        let mut extensions = Vec::new();
        let mut collect = |&id: &HighsInt| {
            for &v in self.clique(id) {
                if !seen[v.index()] && domain.fixed_value(v.col).is_none() {
                    seen[v.index()] = true;
                    extensions.push(v);
                }
            }
            false
        };
        self.inverted_hash_list[seed.index()].for_each(|id, _| collect(id));
        self.inverted_hash_list_size_two[seed.index()].for_each(|id, _| collect(id));
        for v in members.iter().chain(&extensions) {
            seen[v.index()] = false;
        }
        for &v in members {
            if v != seed {
                extensions.retain(|&other| self.have_common_clique(v, other));
            }
        }
        self.random.shuffle(&mut extensions);
        let mut chosen = 0;
        while chosen < extensions.len() {
            let v = extensions[chosen];
            chosen += 1;
            let mut next = chosen;
            for pos in chosen..extensions.len() {
                if self.have_common_clique(v, extensions[pos]) {
                    extensions[next] = extensions[pos];
                    next += 1;
                }
            }
            extensions.truncate(next);
        }
        extensions
    }

    pub(super) fn subsumption(&mut self, clique: &[CliqueVar], delete_rows: bool) -> (bool, bool) {
        let mut hits = std::mem::take(&mut self.clique_hits);
        if hits.len() < self.cliques.len() {
            hits.resize(self.cliques.len(), 0);
        }
        let mut order = std::mem::take(&mut self.clique_hit_order);
        for v in clique {
            let mut count = |&id: &HighsInt| {
                let n = &mut hits[id as usize];
                if *n == 0 {
                    order.push(id);
                }
                *n += 1;
                false
            };
            self.inverted_hash_list[v.index()].for_each(|id, _| count(id));
            self.inverted_hash_list_size_two[v.index()].for_each(|id, _| count(id));
        }
        let mut redundant = false;
        let mut associated_row = false;
        for id in order.drain(..) {
            let stored = self.cliques[id as usize];
            let hits = std::mem::take(&mut hits[id as usize]);
            if hits == clique.len() as HighsInt {
                redundant = true;
                associated_row |= stored.origin != K_HIGHS_I_INF && stored.origin != -1;
            } else if hits == stored.len() - stored.num_zero_fixed {
                if stored.equality {
                    for &v in clique {
                        let contains = if stored.len() == 2 {
                            self.inverted_hash_list_size_two[v.index()].contains(&id)
                        } else {
                            self.inverted_hash_list[v.index()].contains(&id)
                        };
                        if !contains {
                            self.infeas_vertex_stack.push(v);
                        }
                    }
                } else {
                    self.remove_clique(id, delete_rows);
                }
            }
        }
        self.clique_hits = hits;
        self.clique_hit_order = order;
        (redundant, associated_row)
    }
}
