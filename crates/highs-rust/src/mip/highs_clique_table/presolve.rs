//! Clique updates during MIP presolve from HPresolveCliqueTable.cpp (MIT).

use super::*;

impl HighsCliqueTable {
    fn append_incident_cliques(&self, literal: CliqueVar, incident: &mut Vec<HighsInt>) {
        self.inverted_hash_list[literal.index()].for_each(|&id, _| {
            incident.push(id);
            false
        });
        self.inverted_hash_list_size_two[literal.index()].for_each(|&id, _| {
            incident.push(id);
            false
        });
    }

    fn clear_literal(&mut self, literal: CliqueVar) {
        self.inverted_hash_list[literal.index()].clear();
        self.inverted_hash_list_size_two[literal.index()].clear();
    }

    fn compact_presolve_clique(&mut self, id: HighsInt) {
        let clique = self.cliques[id as usize];
        if self.in_presolve_probing
            || (clique.len() - clique.num_zero_fixed != 2
                && clique.num_zero_fixed < (clique.len() >> 1).max(10))
        {
            return;
        }
        let retained: Vec<_> = self
            .clique(id)
            .iter()
            .copied()
            .filter(|v| !self.col_deleted[v.col as usize])
            .collect();
        self.remove_clique(id, false);
        self.do_add_clique(&retained, clique.equality, clique.origin);
    }

    /// Keep the presolve conflict graph synchronized with a fixed binary.
    /// The caller applies newly implied endpoints in queue order.
    pub(crate) fn fix_in_presolve(&mut self, fixed: CliqueVar) -> Option<Vec<CliqueVar>> {
        let mut implied = Vec::new();
        if self.num_cliques() == 0 {
            return Some(implied);
        }
        let mut pending = vec![fixed];
        let mut incident = Vec::new();
        let mut next = 0;
        while next < pending.len() {
            let literal = pending[next];
            next += 1;
            let col = literal.col as usize;
            if self.col_deleted[col] {
                if self.presolve_fixed_value[col].is_some_and(|value| value != literal.val) {
                    return None;
                }
                continue;
            }
            self.col_deleted[col] = true;
            self.presolve_fixed_value[col] = Some(literal.val);
            if literal != fixed {
                implied.push(literal);
            }

            incident.clear();
            self.append_incident_cliques(literal, &mut incident);
            for &id in &incident {
                if self.cliques[id as usize].start == -1 {
                    continue;
                }
                for &other in self.clique(id) {
                    let col = other.col as usize;
                    if other.col == literal.col {
                        continue;
                    }
                    if self.presolve_fixed_value[col] == Some(other.val) {
                        return None;
                    }
                    if !self.col_deleted[col] {
                        pending.push(other.complement());
                    }
                }
                self.remove_clique(id, true);
            }

            let inactive = literal.complement();
            incident.clear();
            self.append_incident_cliques(inactive, &mut incident);
            self.clear_literal(inactive);
            for &id in &incident {
                let clique = &mut self.cliques[id as usize];
                if clique.start == -1 {
                    continue;
                }
                clique.num_zero_fixed += 1;
                let active = clique.len() - clique.num_zero_fixed;
                if active <= 1 {
                    if clique.equality {
                        let &last = self
                            .clique(id)
                            .iter()
                            .find(|v| !self.col_deleted[v.col as usize])?;
                        pending.push(last);
                    }
                    self.remove_clique(id, true);
                } else {
                    self.compact_presolve_clique(id);
                }
            }
        }
        Some(implied)
    }

    /// Remove an endpoint whose meaning changed, weakening incident equations.
    pub(crate) fn eliminate_in_presolve(&mut self, col: HighsInt) {
        let index = col as usize;
        self.presolve_fixed_value[index] = None;
        if std::mem::replace(&mut self.col_deleted[index], true) {
            return;
        }
        let mut incident = Vec::new();
        for val in [false, true] {
            let literal = CliqueVar { col, val };
            self.append_incident_cliques(literal, &mut incident);
            self.clear_literal(literal);
        }
        incident.sort_unstable();
        for id in incident {
            let clique = &mut self.cliques[id as usize];
            if clique.start == -1 {
                continue;
            }
            clique.num_zero_fixed += 1;
            clique.origin = -1;
            clique.equality = false;
            if clique.len() - clique.num_zero_fixed <= 1 {
                self.remove_clique(id, false);
            } else {
                self.compact_presolve_clique(id);
            }
        }
    }

    pub(crate) fn substitute_in_presolve(
        &mut self, column: HighsInt, replacement: CliqueVar,
    ) -> Option<Vec<CliqueVar>> {
        let mut implied = Vec::new();
        if column == replacement.col {
            return replacement.val.then_some(implied);
        }
        if self.col_deleted[column as usize] {
            return Some(implied);
        }
        if self.col_deleted[replacement.col as usize] {
            if let Some(value) = self.presolve_fixed_value[replacement.col as usize] {
                let literal = CliqueVar { col: column, val: value == replacement.val };
                implied.push(literal);
                implied.extend(self.fix_in_presolve(literal)?);
            } else {
                self.eliminate_in_presolve(column);
            }
            return Some(implied);
        }

        let old = CliqueVar { col: column, val: true };
        let mut incident = Vec::new();
        self.append_incident_cliques(old.complement(), &mut incident);
        self.append_incident_cliques(old, &mut incident);
        incident.sort_unstable();
        let mut fix = Vec::new();
        for id in incident {
            let clique = self.cliques[id as usize];
            if clique.start == -1 {
                continue;
            }
            let members = self.clique(id);
            let Some(stay) = members.iter().find(|v| v.col == replacement.col) else {
                continue;
            };
            let subst = members.iter().find(|v| v.col == column).expect("incident clique");
            let replacement_literal = if subst.val { replacement } else { replacement.complement() };
            let other = members.iter().copied().filter(|v| {
                v.col != column && v.col != replacement.col && !self.col_deleted[v.col as usize]
            });
            if replacement_literal == *stay {
                fix.push(replacement_literal.complement());
                let other: Vec<_> = other.collect();
                self.remove_clique(id, false);
                if other.len() >= 2 {
                    self.do_add_clique(&other, clique.equality, -1);
                } else if clique.equality {
                    fix.push(*other.first()?);
                }
            } else {
                fix.extend(other.map(CliqueVar::complement));
                self.remove_clique(id, false);
            }
        }
        self.replace_literal(old, replacement);
        self.replace_literal(old.complement(), replacement.complement());
        self.presolve_fixed_value[column as usize] = None;
        self.col_deleted[column as usize] = true;
        for literal in fix {
            if self.col_deleted[literal.col as usize] {
                if self.presolve_fixed_value[literal.col as usize].is_some_and(|value| value != literal.val) {
                    return None;
                }
                continue;
            }
            implied.push(literal);
            implied.extend(self.fix_in_presolve(literal)?);
        }
        Some(implied)
    }
}
