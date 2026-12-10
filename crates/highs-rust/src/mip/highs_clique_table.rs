//! Clique storage, lookup and bound implications from
//! `highs/mip/HighsCliqueTable.{h,cpp}` (MIT).

use std::collections::BTreeSet;

use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::presolve::highs_postsolve_stack::PostsolveIndexMaps;
use crate::util::highs_hash::{CxxPair, HighsHashTable};
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::{HighsInt, HighsUInt};

use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_implications::HighsImplications;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CliqueVar {
    pub col: HighsInt,
    pub val: bool,
}

impl CliqueVar {
    pub fn index(self) -> usize {
        2 * self.col as usize + usize::from(self.val)
    }

    pub fn complement(self) -> Self {
        Self {
            val: !self.val,
            ..self
        }
    }

    /// Byte representation of the two bitfields in the reference key.
    fn packed(self) -> HighsUInt {
        let polarity_bit = (self.val as HighsUInt) << (HighsUInt::BITS - 1);
        self.col as HighsUInt | polarity_bit
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Clique {
    pub start: HighsInt,
    pub end: HighsInt,
    pub origin: HighsInt,
    pub num_zero_fixed: HighsInt,
    pub equality: bool,
}

impl Clique {
    fn len(self) -> HighsInt {
        self.end - self.start
    }
}

#[derive(Clone, Copy)]
pub struct Substitution {
    pub substcol: HighsInt,
    pub replace: CliqueVar,
}

#[derive(Clone, Copy)]
struct SizeTwoLinks {
    prev: HighsInt,
    next: HighsInt,
}

impl SizeTwoLinks {
    const DETACHED: Self = Self { prev: -1, next: -1 };
}

pub struct HighsCliqueTable {
    cliqueentries: Vec<CliqueVar>,
    inverted_hash_list: Vec<HighsHashTree<HighsInt, HighsInt>>,
    inverted_hash_list_size_two: Vec<HighsHashTree<HighsInt>>,
    size_two_cliques: HighsHashTable<CxxPair<HighsUInt, HighsUInt>, HighsInt>,
    size_two_links: Vec<SizeTwoLinks>,
    free_spaces: BTreeSet<(HighsInt, HighsInt)>,
    free_slots: Vec<HighsInt>,
    cliques: Vec<Clique>,
    num_cliques_var: Vec<HighsInt>,
    infeas_vertex_stack: Vec<CliqueVar>,
    col_substituted: Vec<HighsInt>,
    substitutions: Vec<Substitution>,
    deleted_rows: Vec<HighsInt>,
    col_deleted: Vec<bool>,
    num_entries: HighsInt,
    nfixings: HighsInt,
    in_presolve_probing: bool,
}

fn sorted_edge(v1: CliqueVar, v2: CliqueVar) -> CxxPair<HighsUInt, HighsUInt> {
    if v1.col > v2.col {
        CxxPair::new(v2.packed(), v1.packed())
    } else {
        CxxPair::new(v1.packed(), v2.packed())
    }
}

impl HighsCliqueTable {
    fn add_size_two_clique(&mut self, id: HighsInt) {
        let clique = self.cliques[id as usize];
        if clique.len() != 2 {
            return;
        }
        let start = clique.start as usize;
        let edge = sorted_edge(self.cliqueentries[start], self.cliqueentries[start + 1]);
        let Some(&prev) = self.size_two_cliques.find(&edge) else {
            self.size_two_cliques.insert(edge, id);
            self.size_two_links[id as usize] = SizeTwoLinks::DETACHED;
            return;
        };
        let next = self.size_two_links[prev as usize].next;
        self.size_two_links[id as usize] = SizeTwoLinks { prev, next };
        self.size_two_links[prev as usize].next = id;
        if next != -1 {
            self.size_two_links[next as usize].prev = id;
        }
    }

    fn remove_size_two_clique(&mut self, id: HighsInt) {
        let clique = self.cliques[id as usize];
        if clique.len() != 2 {
            return;
        }
        let links = self.size_two_links[id as usize];
        if links.prev != -1 {
            self.size_two_links[links.prev as usize].next = links.next;
        } else {
            let start = clique.start as usize;
            let edge = sorted_edge(self.cliqueentries[start], self.cliqueentries[start + 1]);
            if links.next != -1 {
                *self
                    .size_two_cliques
                    .find_mut(&edge)
                    .expect("stored size-two clique") = links.next;
            } else {
                self.size_two_cliques.erase(&edge);
            }
        }
        if links.next != -1 {
            self.size_two_links[links.next as usize].prev = links.prev;
        }
        self.size_two_links[id as usize] = SizeTwoLinks::DETACHED;
    }

    fn unlink(&mut self, pos: HighsInt, id: HighsInt) {
        let literal = self.cliqueentries[pos as usize].index();
        self.num_cliques_var[literal] -= 1;
        if self.cliques[id as usize].len() == 2 {
            self.inverted_hash_list_size_two[literal].erase(&id);
        } else {
            self.inverted_hash_list[literal].erase(&id);
        }
    }

    fn link(&mut self, pos: HighsInt, id: HighsInt) {
        let v = self.cliqueentries[pos as usize];
        debug_assert!(!self.col_deleted[v.col as usize]);
        self.num_cliques_var[v.index()] += 1;
        if self.cliques[id as usize].len() == 2 {
            self.inverted_hash_list_size_two[v.index()].insert(id, ());
        } else {
            self.inverted_hash_list[v.index()].insert(id, pos);
        }
    }

    pub fn find_common_clique_id(
        &self,
        num_queries: &mut i64,
        v1: CliqueVar,
        v2: CliqueVar,
    ) -> HighsInt {
        *num_queries += 1;
        if !self.inverted_hash_list_size_two[v1.index()].is_empty()
            && !self.inverted_hash_list_size_two[v2.index()].is_empty()
        {
            if let Some(&id) = self.size_two_cliques.find(&sorted_edge(v1, v2)) {
                return id;
            }
        }
        self.inverted_hash_list[v1.index()]
            .find_common(&self.inverted_hash_list[v2.index()])
            .map_or(-1, |(&id, _)| id)
    }

    pub fn resolve_substitution(&self, mut v: CliqueVar) -> CliqueVar {
        while let Some(subst) = self.substitution(v.col) {
            v = if v.val {
                subst.replace
            } else {
                subst.replace.complement()
            };
        }
        v
    }

    pub fn resolve_coefficient(&self, col: &mut HighsInt, value: &mut f64, offset: &mut f64) {
        while let Some(subst) = self.substitution(*col) {
            if !subst.replace.val {
                *offset += *value;
                *value = -*value;
            }
            *col = subst.replace.col;
        }
    }

    pub fn new(ncols: usize) -> Self {
        Self {
            cliqueentries: Vec::new(),
            inverted_hash_list: vec![HighsHashTree::default(); 2 * ncols],
            inverted_hash_list_size_two: vec![HighsHashTree::default(); 2 * ncols],
            size_two_cliques: HighsHashTable::default(),
            size_two_links: Vec::new(),
            free_spaces: BTreeSet::new(),
            free_slots: Vec::new(),
            cliques: Vec::new(),
            num_cliques_var: vec![0; ncols * 2],
            infeas_vertex_stack: Vec::new(),
            col_substituted: vec![0; ncols],
            substitutions: Vec::new(),
            deleted_rows: Vec::new(),
            col_deleted: vec![false; ncols],
            num_entries: 0,
            nfixings: 0,
            in_presolve_probing: false,
        }
    }

    /// Rebuild in clique ID and literal order after presolve compaction.
    pub fn rebuild(
        &mut self,
        new_col: &[HighsInt],
        maps: &PostsolveIndexMaps,
        domain: &BoundHistory<'_>,
    ) {
        assert_eq!(new_col.len(), self.col_deleted.len());
        let mut next = Self::new(maps.columns().len());
        next.in_presolve_probing = self.in_presolve_probing;
        let mut retained = Vec::new();
        for &clique in &self.cliques {
            if clique.start == -1 {
                continue;
            }
            retained.clear();
            for &literal in &self.cliqueentries[clique.start as usize..clique.end as usize] {
                let old = literal.col as usize;
                let col = new_col[old];
                if !self.col_deleted[old]
                    && col != -1
                    && domain.is_binary(col)
                    && maps.is_col_linearly_transformable(col)
                {
                    retained.push(CliqueVar { col, ..literal });
                }
            }
            if retained.len() > 1 {
                let origin = if clique.origin == K_HIGHS_I_INF {
                    K_HIGHS_I_INF
                } else {
                    -1
                };
                let equality = clique.equality
                    && retained.len() as HighsInt == clique.len() - clique.num_zero_fixed;
                next.do_add_clique(&retained, equality, origin);
            }
        }
        *self = next;
    }

    /// Install an already-admitted clique. Duplicate and complementary
    /// literals cause vertices to be collected for subsequent fixing.
    pub fn do_add_clique(&mut self, vars: &[CliqueVar], equality: bool, origin: HighsInt) {
        let id = self.free_slots.pop().unwrap_or_else(|| {
            self.size_two_links.push(SizeTwoLinks::DETACHED);
            self.cliques.len() as HighsInt
        });
        let len = vars.len() as HighsInt;
        let (start, max_end) =
            if let Some(&(capacity, start)) = self.free_spaces.range((len, -1)..).next() {
                self.free_spaces.remove(&(capacity, start));
                (start, start + capacity)
            } else {
                let start = self.cliqueentries.len() as HighsInt;
                self.cliqueentries
                    .resize((start + len) as usize, CliqueVar::default());
                (start, start + len)
            };
        let clique = Clique {
            start,
            end: start + len,
            origin,
            num_zero_fixed: 0,
            equality,
        };
        if id as usize == self.cliques.len() {
            self.cliques.push(clique);
        } else {
            self.cliques[id as usize] = clique;
        }

        let mut fix_to_zero = false;
        let mut k = start;
        for &input in vars {
            let v = self.resolve_substitution(input);
            if fix_to_zero {
                self.infeas_vertex_stack.push(v);
                continue;
            }

            let complement = v.complement().index();
            let has_complement = if len == 2 {
                self.inverted_hash_list_size_two[complement].contains(&id)
            } else {
                self.inverted_hash_list[complement].contains(&id)
            };
            if has_complement {
                fix_to_zero = true;
                for pos in start..k {
                    let old = self.cliqueentries[pos as usize];
                    if old.col != v.col {
                        self.infeas_vertex_stack.push(old);
                    }
                    self.unlink(pos, id);
                }
                k = start;
                continue;
            }

            let inserted = if len == 2 {
                self.inverted_hash_list_size_two[v.index()].insert(id, ())
            } else {
                self.inverted_hash_list[v.index()].insert(id, k)
            };
            if !inserted {
                self.infeas_vertex_stack.push(v);
                continue;
            }
            self.cliqueentries[k as usize] = v;
            self.num_cliques_var[v.index()] += 1;
            k += 1;
        }

        if max_end > k {
            if self.cliqueentries.len() == max_end as usize {
                self.cliqueentries.truncate(k as usize);
            } else {
                self.free_spaces.insert((max_end - k, k));
            }
            if self.cliques[id as usize].end > k {
                match k - start {
                    0 | 1 => {
                        if k != start {
                            self.unlink(start, id);
                        }
                        self.cliques[id as usize].start = -1;
                        self.cliques[id as usize].end = -1;
                        self.free_slots.push(id);
                        return;
                    }
                    2 => {
                        self.unlink(start, id);
                        self.unlink(start + 1, id);
                        self.cliques[id as usize].end = k;
                        self.link(start, id);
                        self.link(start + 1, id);
                    }
                    _ => self.cliques[id as usize].end = k,
                }
            }
        }
        self.num_entries += self.cliques[id as usize].len();
        self.add_size_two_clique(id);
    }

    pub fn remove_clique(&mut self, id: HighsInt, record_deleted_row: bool) {
        let clique = self.cliques[id as usize];
        debug_assert!(clique.start >= 0);
        if record_deleted_row && clique.origin != K_HIGHS_I_INF && clique.origin != -1 {
            self.deleted_rows.push(clique.origin);
        }
        self.remove_size_two_clique(id);
        for pos in clique.start..clique.end {
            self.unlink(pos, id);
        }
        self.free_slots.push(id);
        self.free_spaces.insert((clique.len(), clique.start));
        self.cliques[id as usize].start = -1;
        self.cliques[id as usize].end = -1;
        self.num_entries -= clique.len();
    }

    pub fn substitution(&self, col: HighsInt) -> Option<Substitution> {
        let pos = self.col_substituted[col as usize];
        (pos != 0).then(|| self.substitutions[(pos - 1) as usize])
    }

    pub fn num_entries(&self) -> HighsInt {
        self.num_entries
    }

    pub fn num_cliques(&self) -> HighsInt {
        (self.cliques.len() - self.free_slots.len()) as HighsInt
    }

    pub fn num_literal_cliques(&self, var: CliqueVar) -> HighsInt {
        self.num_cliques_var[var.index()]
    }

    pub fn clique(&self, id: HighsInt) -> &[CliqueVar] {
        let c = self.cliques[id as usize];
        &self.cliqueentries[c.start as usize..c.end as usize]
    }

    pub fn deleted_rows(&self) -> &[HighsInt] {
        &self.deleted_rows
    }

    pub fn set_in_presolve_probing(&mut self, in_presolve_probing: bool) {
        self.in_presolve_probing = in_presolve_probing;
    }

    pub fn vertex_infeasible(
        &mut self,
        domain: &mut BoundHistory<'_>,
        infeasible: CliqueVar,
        implications: Option<&HighsImplications>,
    ) {
        let was_fixed = domain.fixed_value(infeasible.col).is_some();
        let kept = infeasible.complement();
        domain.fix_col_with_model_rows(kept.col, u8::from(kept.val) as f64, self, implications);
        if domain.infeasible() {
            return;
        }
        self.nfixings += HighsInt::from(!was_fixed);
        self.infeas_vertex_stack.push(infeasible);
        self.process_infeasible_vertices(domain, implications);
    }

    fn fix_complement(
        &mut self,
        domain: &mut BoundHistory<'_>,
        literal: CliqueVar,
        implications: Option<&HighsImplications>,
    ) {
        let was_fixed = domain.fixed_value(literal.col).is_some();
        domain.fix_col_with_model_rows(
            literal.col,
            u8::from(!literal.val) as f64,
            self,
            implications,
        );
        if !domain.infeasible() && !was_fixed {
            self.nfixings += 1;
            self.infeas_vertex_stack.push(literal);
        }
    }

    fn fix_last_and_remove(
        &mut self,
        domain: &mut BoundHistory<'_>,
        id: HighsInt,
        implications: Option<&HighsImplications>,
    ) {
        let clique = self.cliques[id as usize];
        if clique.equality && clique.len() - clique.num_zero_fixed == 1 {
            let last = self
                .clique(id)
                .iter()
                .copied()
                .find(|v| !self.col_deleted[v.col as usize]);
            if let Some(last) = last {
                match domain.fixed_value(last.col) {
                    None => self.fix_complement(domain, last.complement(), implications),
                    Some(value) if value != u8::from(last.val) as f64 => {
                        domain.mark_infeasible(Reason::unspecified());
                    }
                    Some(_) => (),
                }
            }
        }
        self.remove_clique(id, true);
    }

    fn process_infeasible_vertices(
        &mut self,
        domain: &mut BoundHistory<'_>,
        implications: Option<&HighsImplications>,
    ) {
        let mut compacted = Vec::new();
        while !domain.infeasible() {
            let Some(infeasible) = self.infeas_vertex_stack.pop() else {
                break;
            };
            let v = self.resolve_substitution(infeasible.complement());
            let was_fixed = domain.fixed_value(v.col).is_some();
            domain.fix_col_with_model_rows(v.col, u8::from(v.val) as f64, self, implications);
            if domain.infeasible() {
                return;
            }
            self.nfixings += HighsInt::from(!was_fixed);
            if std::mem::replace(&mut self.col_deleted[v.col as usize], true) {
                continue;
            }
            let large = std::mem::take(&mut self.inverted_hash_list[v.index()]);
            let pairs = std::mem::take(&mut self.inverted_hash_list_size_two[v.index()]);
            let mut satisfy = |&id: &HighsInt| {
                let clique = self.cliques[id as usize];
                for pos in clique.start as usize..clique.end as usize {
                    let literal = self.cliqueentries[pos];
                    if literal.col != v.col && !self.col_deleted[literal.col as usize] {
                        self.fix_complement(domain, literal, implications);
                        if domain.infeasible() {
                            return true;
                        }
                    }
                }
                self.remove_clique(id, true);
                false
            };
            if large.for_each(|id, _| satisfy(id)) || pairs.for_each(|id, _| satisfy(id)) {
                return;
            }

            let opposite = v.complement().index();
            let large = std::mem::take(&mut self.inverted_hash_list[opposite]);
            let pairs = std::mem::take(&mut self.inverted_hash_list_size_two[opposite]);
            pairs.for_each(|&id, _| {
                self.cliques[id as usize].num_zero_fixed += 1;
                self.fix_last_and_remove(domain, id, implications);
                false
            });
            large.for_each(|&id, _| {
                self.cliques[id as usize].num_zero_fixed += 1;
                let clique = self.cliques[id as usize];
                if clique.len() - clique.num_zero_fixed <= 1 {
                    self.fix_last_and_remove(domain, id, implications);
                } else if !self.in_presolve_probing
                    && clique.num_zero_fixed >= 10.max(clique.len() >> 1)
                {
                    compacted.clear();
                    compacted.extend_from_slice(self.clique(id));
                    self.remove_clique(id, false);
                    compacted.retain(|v| {
                        !self.col_deleted[v.col as usize]
                            && domain.fixed_value(v.col) != Some(u8::from(!v.val) as f64)
                    });
                    if compacted.len() > 1 {
                        self.do_add_clique(&compacted, clique.equality, clique.origin);
                    } else if clique.equality {
                        if let Some(v) = compacted.first().copied() {
                            if domain.fixed_value(v.col).is_none() {
                                self.fix_complement(domain, v.complement(), implications);
                            }
                        } else {
                            domain.mark_infeasible(Reason::unspecified());
                        }
                    }
                }
                false
            });
        }
        self.propagate_and_cleanup(domain, implications);
    }

    fn propagate_and_cleanup(
        &mut self,
        domain: &mut BoundHistory<'_>,
        implications: Option<&HighsImplications>,
    ) {
        loop {
            let start = domain.changes().len();
            domain.propagate_model_rows(self, implications);
            let end = domain.changes().len();
            if domain.infeasible() || start == end {
                break;
            }
            for pos in start..end {
                let col = domain.changes()[pos].column;
                if let Some(value @ (0.0 | 1.0)) = domain.fixed_value(col) {
                    let v = CliqueVar {
                        col,
                        val: value == 0.0,
                    };
                    if self.num_literal_cliques(v) != 0 {
                        self.vertex_infeasible(domain, v, implications);
                        if domain.infeasible() {
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn cleanup_fixed(
        &mut self,
        domain: &mut BoundHistory<'_>,
        implications: Option<&HighsImplications>,
    ) {
        let old_fixings = self.nfixings;
        for col in 0..self.col_deleted.len() {
            if self.col_deleted[col] {
                continue;
            }
            if let Some(value @ (0.0 | 1.0)) = domain.fixed_value(col as HighsInt) {
                self.vertex_infeasible(
                    domain,
                    CliqueVar {
                        col: col as HighsInt,
                        val: value == 0.0,
                    },
                    implications,
                );
                if domain.infeasible() {
                    return;
                }
            }
        }
        if self.nfixings != old_fixings {
            self.propagate_and_cleanup(domain, implications);
        }
    }

    pub fn add_implications(
        &self,
        domain: &mut BoundHistory<'_>,
        fixed: CliqueVar,
        implications: Option<&HighsImplications>,
    ) {
        let mut v = fixed;
        let reason = Reason {
            kind: Reason::CLIQUE_TABLE,
            index: fixed.index() as HighsInt,
        };
        while let Some(subst) = self.substitution(v.col) {
            v = if v.val {
                subst.replace
            } else {
                subst.replace.complement()
            };
            self.fix_literal(domain, v, reason, implications);
            if domain.infeasible() {
                return;
            }
        }

        let mut fix_members = |&id: &HighsInt| {
            for &member in self.clique(id) {
                if member.col == v.col || self.col_deleted[member.col as usize] {
                    continue;
                }
                self.fix_literal(domain, member.complement(), reason, implications);
                if domain.infeasible() {
                    return true;
                }
            }
            false
        };

        if self.inverted_hash_list[v.index()].for_each(|id, _| fix_members(id)) {
            return;
        }
        self.inverted_hash_list_size_two[v.index()].for_each(|id, _| fix_members(id));
    }

    fn fix_literal(
        &self,
        domain: &mut BoundHistory<'_>,
        var: CliqueVar,
        reason: Reason,
        implications: Option<&HighsImplications>,
    ) {
        let (lower, upper) = domain.bounds();
        let col = var.col as usize;
        let (boundtype, boundval, current) = if var.val {
            (HighsBoundType::Lower, 1.0, lower[col])
        } else {
            (HighsBoundType::Upper, 0.0, upper[col])
        };
        if current != boundval {
            domain.change_bound_with_implications(
                HighsDomainChange {
                    column: var.col,
                    boundtype,
                    boundval,
                },
                reason,
                self,
                implications,
            );
        }
    }
}
