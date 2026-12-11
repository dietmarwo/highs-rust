//! Serial watched conflict literals from `HighsDomain.cpp` (MIT).

use super::*;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_conflict_pool::{ConflictEvent, HighsConflictPool};
use crate::mip::highs_implications::HighsImplications;

const SCHEDULED: u8 = 4;
const DELETED: u8 = 8;

#[derive(Clone, Default)]
pub(super) struct ConflictPropagation {
    by_side: Vec<Vec<usize>>,
    literals: Vec<Option<HighsDomainChange>>,
    flags: Vec<u8>,
    pending: Vec<usize>,
}

fn side(literal: HighsDomainChange) -> usize {
    2 * u(literal.column) + usize::from(literal.boundtype == HighsBoundType::Upper)
}

fn active_at(literal: HighsDomainChange, bound: f64) -> bool {
    match literal.boundtype {
        HighsBoundType::Lower => literal.boundval <= bound,
        HighsBoundType::Upper => literal.boundval >= bound,
    }
}

impl ConflictPropagation {
    fn watch(&mut self, slot: usize, literal: HighsDomainChange) {
        if self.literals[slot] == Some(literal) {
            return;
        }
        self.unlink(slot);
        self.literals[slot] = Some(literal);
        self.by_side[side(literal)].push(slot);
    }

    fn unlink(&mut self, slot: usize) {
        if let Some(literal) = self.literals[slot].take() {
            let watchers = &mut self.by_side[side(literal)];
            let position = watchers.iter().position(|&entry| entry == slot).expect("linked conflict watch");
            watchers.remove(position);
        }
    }

    fn schedule(&mut self, id: usize) {
        if self.flags[id] < 2 {
            self.pending.push(id);
            self.flags[id] |= SCHEDULED;
        }
    }

    pub(super) fn update(&mut self, change: HighsDomainChange, old: f64) {
        for &slot in self.by_side.get(side(change)).into_iter().flatten().rev() {
            let literal = self.literals[slot].expect("linked conflict watch");
            let was_inactive = u8::from(!active_at(literal, old));
            let inactive = u8::from(!active_at(literal, change.boundval));
            if inactive == was_inactive {
                continue;
            }
            let id = slot / 2;
            self.flags[id] = (self.flags[id] + inactive) - was_inactive;
            if self.flags[id] < 2 {
                self.pending.push(id);
                self.flags[id] |= SCHEDULED;
            }
        }
    }
}

impl BoundHistory<'_> {
    fn conflict_literal_active(&self, literal: HighsDomainChange) -> bool {
        let col = u(literal.column);
        let bound = match literal.boundtype {
            HighsBoundType::Lower => self.lower[col],
            HighsBoundType::Upper => self.upper[col],
        };
        active_at(literal, bound)
    }

    fn conflict_literal_position(&self, literal: HighsDomainChange) -> HighsInt {
        let col = u(literal.column);
        match literal.boundtype {
            HighsBoundType::Lower => self.lower_pos[col],
            HighsBoundType::Upper => self.upper_pos[col],
        }
    }

    pub fn notify_serial_conflict(&mut self, pool: &HighsConflictPool, event: ConflictEvent) {
        let conflict = match event {
            ConflictEvent::Added(id) => id,
            ConflictEvent::Deleting(id) => {
                let id = u(id);
                self.conflicts.flags[id] |= DELETED;
                self.conflicts.unlink(2 * id);
                self.conflicts.unlink(2 * id + 1);
                return;
            }
        };
        let id = u(conflict);
        if self.conflicts.by_side.is_empty() {
            self.conflicts.by_side.resize_with(2 * self.lower.len(), Vec::new);
        }
        if self.conflicts.flags.len() <= id {
            self.conflicts.flags.resize(id + 1, 0);
            self.conflicts.literals.resize(2 * id + 2, None);
        }
        let (start, end) = pool.ranges()[id];
        let entries = &pool.entries()[u(start)..u(end)];
        let mut inactive = [None; 2];
        let mut count = 0;
        for &literal in entries {
            if !self.conflict_literal_active(literal) {
                inactive[count] = Some(literal);
                count += 1;
                if count == 2 {
                    break;
                }
            }
        }
        let mut active = [None; 2];
        if count < 2 {
            for &literal in entries {
                if !self.conflict_literal_active(literal) {
                    continue;
                }
                let position = self.conflict_literal_position(literal);
                if count == 1 && position < 0 {
                    continue;
                }
                if active[0].is_none_or(|(previous, _)| position > previous) {
                    active[1] = active[0];
                    active[0] = Some((position, literal));
                } else if active[1].is_none_or(|(previous, _)| position > previous) {
                    active[1] = Some((position, literal));
                }
            }
        }
        for (index, literal) in inactive.into_iter().flatten()
            .chain(active.into_iter().flatten().map(|(_, change)| change)).take(2).enumerate()
        {
            self.conflicts.watch(2 * id + index, literal);
        }
        self.conflicts.flags[id] = (self.conflicts.flags[id] & SCHEDULED) | count as u8;
        self.conflicts.schedule(id);
    }

    pub fn propagate_serial_conflicts(
        &mut self, pool: &mut HighsConflictPool, reason_kind: HighsInt,
        cliques: &HighsCliqueTable, implications: Option<&HighsImplications>,
    ) -> bool {
        let start_changes = self.changes.len();
        while !self.conflicts.pending.is_empty() {
            let pending = std::mem::take(&mut self.conflicts.pending);
            for id in pending {
                self.conflicts.flags[id] &= !SCHEDULED;
                if self.conflicts.flags[id] >= 2 || self.infeasible() {
                    continue;
                }
                let (start, end) = pool.ranges()[id];
                let mut inactive = pool.entries()[u(start)..u(end)].iter().copied()
                    .filter(|&literal| !self.conflict_literal_active(literal));
                let first = inactive.next();
                let second = inactive.next();
                let reason = Reason { kind: reason_kind, index: id as HighsInt };
                match (first, second) {
                    (Some(first), Some(second)) => {
                        self.conflicts.flags[id] = 2;
                        self.conflicts.watch(2 * id, first);
                        self.conflicts.watch(2 * id + 1, second);
                    }
                    (Some(first), None) => {
                        self.conflicts.flags[id] = 1;
                        let implication = self.flip(first);
                        if !self.conflict_literal_active(implication) {
                            self.change_bound_with_implications(implication, reason, cliques, implications);
                            pool.reset_age(id as HighsInt);
                        }
                    }
                    (None, None) => {
                        self.conflicts.flags[id] = 0;
                        self.mark_infeasible(reason);
                        pool.reset_age(id as HighsInt);
                    }
                    _ => unreachable!(),
                }
            }
        }
        self.changes.len() != start_changes || self.infeasible()
    }
}
