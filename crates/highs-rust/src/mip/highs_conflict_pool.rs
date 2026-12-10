//! Serial conflict storage and aging from `highs/mip/HighsConflictPool.{h,cpp}` (MIT).

use std::collections::BTreeSet;

use crate::lp_data::hconst::HighsVarType;
use crate::util::highs_int::HighsInt;

use super::highs_domain::BoundHistory;
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConflictEvent {
    Added(HighsInt),
    Deleting(HighsInt),
}

pub struct HighsConflictPool {
    age_limit: HighsInt,
    soft_limit: HighsInt,
    age_locked: bool,
    age_distribution: Vec<HighsInt>,
    ages: Vec<i16>,
    modification: Vec<u32>,
    reset_while_locked: Vec<bool>,
    entries: Vec<HighsDomainChange>,
    ranges: Vec<(HighsInt, HighsInt)>,
    free_spaces: BTreeSet<(HighsInt, HighsInt)>,
    deleted: Vec<HighsInt>,
}

impl HighsConflictPool {
    pub fn new(age_limit: HighsInt, soft_limit: HighsInt) -> Self {
        Self {
            age_limit,
            soft_limit,
            age_locked: false,
            age_distribution: vec![0; age_limit as usize + 1],
            ages: Vec::new(),
            modification: Vec::new(),
            reset_while_locked: Vec::new(),
            entries: Vec::new(),
            ranges: Vec::new(),
            free_spaces: BTreeSet::new(),
            deleted: Vec::new(),
        }
    }

    fn allocate_conflict(&mut self, len: HighsInt) -> (HighsInt, HighsInt) {
        let start = if let Some(&(capacity, start)) = self.free_spaces.range((len, -1)..).next() {
            self.free_spaces.remove(&(capacity, start));
            if capacity > len {
                self.free_spaces.insert((capacity - len, start + len));
            }
            start
        } else {
            let start = self.entries.len() as HighsInt;
            self.entries.resize(
                (start + len) as usize,
                HighsDomainChange {
                    column: 0,
                    boundval: 0.0,
                    boundtype: HighsBoundType::Lower,
                },
            );
            start
        };
        let end = start + len;
        let id = if let Some(id) = self.deleted.pop() {
            self.ranges[id as usize] = (start, end);
            id
        } else {
            let id = self.ranges.len() as HighsInt;
            self.ranges.push((start, end));
            self.ages.push(0);
            self.modification.push(0);
            self.reset_while_locked.push(false);
            id
        };
        self.reset_while_locked[id as usize] = false;
        self.modification[id as usize] = self.modification[id as usize].wrapping_add(1);
        self.ages[id as usize] = 0;
        self.age_distribution[0] += 1;
        (id, start)
    }

    /// The frontier is ordered by bound-stack position as in ConflictSet.
    pub fn add_conflict_cut(
        &mut self,
        domain: &BoundHistory<'_>,
        frontier: &[(HighsInt, HighsDomainChange)],
        notify: impl FnMut(&Self, ConflictEvent),
    ) {
        self.add_frontier(domain, frontier, None, notify);
    }

    pub fn add_reconvergence_cut(
        &mut self,
        domain: &BoundHistory<'_>,
        frontier: &[(HighsInt, HighsDomainChange)],
        change: HighsDomainChange,
        notify: impl FnMut(&Self, ConflictEvent),
    ) {
        self.add_frontier(domain, frontier, Some(domain.flip(change)), notify);
    }

    fn add_frontier(
        &mut self,
        domain: &BoundHistory<'_>,
        frontier: &[(HighsInt, HighsDomainChange)],
        leading: Option<HighsDomainChange>,
        mut notify: impl FnMut(&Self, ConflictEvent),
    ) {
        let len = frontier.len() as HighsInt + HighsInt::from(leading.is_some());
        let (id, start) = self.allocate_conflict(len);
        let mut i = start as usize;
        if let Some(change) = leading {
            self.entries[i] = change;
            i += 1;
        }
        let feastol = domain.feasibility_tolerance();
        for &(pos, mut change) in frontier {
            debug_assert!(pos >= 0 && (pos as usize) < domain.changes().len());
            if domain.variable_type(change.column) == HighsVarType::Continuous {
                match change.boundtype {
                    HighsBoundType::Lower => change.boundval += feastol,
                    HighsBoundType::Upper => change.boundval -= feastol,
                }
            }
            self.entries[i] = change;
            i += 1;
        }
        notify(self, ConflictEvent::Added(id));
    }

    pub fn remove_conflict(&mut self, id: HighsInt, mut notify: impl FnMut(&Self, ConflictEvent)) {
        notify(self, ConflictEvent::Deleting(id));
        let j = id as usize;
        if self.ages[j] >= 0 {
            self.age_distribution[self.ages[j] as usize] -= 1;
            self.ages[j] = -1;
        }
        let (start, end) = self.ranges[j];
        self.deleted.push(id);
        self.free_spaces.insert((end - start, start));
        self.ranges[j] = (-1, -1);
        self.modification[j] = self.modification[j].wrapping_add(1);
    }

    pub fn perform_aging(
        &mut self,
        thread_safe: bool,
        mut notify: impl FnMut(&Self, ConflictEvent),
    ) {
        if self.age_locked {
            return;
        }
        let mut age_limit = self.age_limit;
        let mut active = self.num_conflicts();
        while age_limit > 5 && active > self.soft_limit {
            active -= self.age_distribution[age_limit as usize];
            age_limit -= 1;
        }

        for i in 0..self.ranges.len() {
            if self.ages[i] < 0 {
                continue;
            }
            if thread_safe && self.reset_while_locked[i] {
                self.reset_age(i as HighsInt);
            }
            self.age_distribution[self.ages[i] as usize] -= 1;
            self.ages[i] += 1;
            self.reset_while_locked[i] = false;
            if HighsInt::from(self.ages[i]) > age_limit {
                self.ages[i] = -1;
                self.remove_conflict(i as HighsInt, &mut notify);
            } else {
                self.age_distribution[self.ages[i] as usize] += 1;
            }
        }
    }

    pub fn add_conflict_from_other_pool(
        &mut self,
        changes: &[HighsDomainChange],
        mut notify: impl FnMut(&Self, ConflictEvent),
    ) {
        let (id, start) = self.allocate_conflict(changes.len() as HighsInt);
        let start = start as usize;
        self.entries[start..start + changes.len()].copy_from_slice(changes);
        notify(self, ConflictEvent::Added(id));
    }

    pub fn sync_conflict_pool(
        &mut self,
        target: &mut Self,
        mut notify: impl FnMut(&Self, ConflictEvent),
        mut notify_target: impl FnMut(&Self, ConflictEvent),
    ) {
        for i in 0..self.ranges.len() {
            if self.ages[i] >= 0 {
                let (lo, hi) = self.ranges[i];
                target.add_conflict_from_other_pool(
                    &self.entries[lo as usize..hi as usize],
                    &mut notify_target,
                );
                self.remove_conflict(i as HighsInt, &mut notify);
            }
        }
        self.deleted.clear();
        self.free_spaces.clear();
        self.ranges.clear();
        self.entries.clear();
        self.modification.clear();
        self.ages.clear();
        self.reset_while_locked.clear();
    }

    pub fn reset_age(&mut self, id: HighsInt) {
        let i = id as usize;
        if self.ages[i] > 0 {
            if self.age_locked {
                self.reset_while_locked[i] = true;
                return;
            }
            self.age_distribution[self.ages[i] as usize] -= 1;
            self.age_distribution[0] += 1;
            self.ages[i] = 0;
        }
    }

    pub fn set_age_limit(&mut self, age_limit: HighsInt) {
        debug_assert!(self
            .ages
            .iter()
            .all(|&age| HighsInt::from(age) <= age_limit));
        self.age_limit = age_limit;
        self.age_distribution.resize(age_limit as usize + 1, 0);
    }

    pub fn modification_count(&self, id: HighsInt) -> u32 {
        self.modification[id as usize]
    }

    pub fn entries(&self) -> &[HighsDomainChange] {
        &self.entries
    }

    pub fn ranges(&self) -> &[(HighsInt, HighsInt)] {
        &self.ranges
    }

    pub fn num_conflicts(&self) -> HighsInt {
        (self.ranges.len() - self.deleted.len()) as HighsInt
    }

    pub fn set_age_lock(&mut self, locked: bool) {
        self.age_locked = locked;
    }
}
