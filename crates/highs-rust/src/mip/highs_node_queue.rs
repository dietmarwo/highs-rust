//! Serial queue from HiGHS v1.16.1 HighsNodeQueue.{cpp,h} (MIT).

use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::cxx::math::ldexp;
use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, BinaryHeap};
use std::ops::Bound::{Excluded, Unbounded};

const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy, PartialEq)]
struct Bound(f64);

impl Eq for Bound {}

impl PartialOrd for Bound {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bound {
    fn cmp(&self, other: &Self) -> Ordering {
        // C++ orders the two zeros as the same bound, before comparing
        // the next component of the key. NaN bounds are outside the queue.
        self.0.partial_cmp(&other.0).expect("ordered node bound")
    }
}

type BoundKey = (Bound, HighsInt, Bound, i64);
type EstimateKey = (Bound, HighsInt, i64);
type ColumnKey = (Bound, i64);

#[derive(Debug)]
pub struct OpenNode {
    pub changes: Vec<HighsDomainChange>,
    pub branchings: Vec<HighsInt>,
    pub lower_bound: f64,
    pub estimate: f64,
    pub depth: HighsInt,
}

impl OpenNode {
    fn bound_key(&self, slot: i64) -> BoundKey {
        (
            Bound(self.lower_bound),
            self.changes.len() as HighsInt,
            Bound(self.estimate),
            slot,
        )
    }

    fn estimate_key(&self, slot: i64) -> EstimateKey {
        (
            Bound(0.5 * self.lower_bound + 0.5 * self.estimate),
            -(self.changes.len() as HighsInt),
            slot,
        )
    }

    fn tree_weight(&self) -> f64 {
        ldexp(
            1.0,
            (1_i64 - self.depth as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        )
    }
}

/// Selection uses the same keys as the three C++ trees. Each key ends with
/// the slot ID, so the balanced tree's shape does not affect visit order.
pub struct HighsNodeQueue {
    nodes: Vec<Option<OpenNode>>,
    free: BinaryHeap<Reverse<i64>>,
    by_bound: BTreeSet<BoundKey>,
    by_estimate: BTreeSet<EstimateKey>,
    suboptimal: BTreeSet<ColumnKey>,
    lower: Vec<BTreeSet<ColumnKey>>,
    upper: Vec<BTreeSet<ColumnKey>>,
    pub optimality_limit: f64,
}

impl HighsNodeQueue {
    pub fn new(columns: usize) -> Self {
        Self {
            nodes: Vec::new(),
            free: BinaryHeap::new(),
            by_bound: BTreeSet::new(),
            by_estimate: BTreeSet::new(),
            suboptimal: BTreeSet::new(),
            lower: vec![BTreeSet::new(); columns],
            upper: vec![BTreeSet::new(); columns],
            optimality_limit: INF,
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.lower.len());
    }

    pub fn len(&self) -> usize {
        self.by_bound.len() + self.suboptimal.len()
    }

    pub fn active_len(&self) -> usize {
        self.by_bound.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_bound.is_empty()
    }

    fn node(&self, slot: i64) -> &OpenNode {
        self.nodes[slot as usize].as_ref().expect("queued node")
    }

    pub fn insert(&mut self, mut node: OpenNode) -> (i64, f64) {
        let weight = if node.lower_bound > self.optimality_limit {
            node.estimate = INF;
            node.tree_weight()
        } else {
            assert!(!node.estimate_key(0).0 .0.is_nan());
            assert_ne!(node.estimate, INF);
            0.0
        };
        let slot = if let Some(Reverse(slot)) = self.free.pop() {
            slot
        } else {
            let slot = self.nodes.len() as i64;
            self.nodes.push(None);
            slot
        };
        if node.estimate == INF {
            self.suboptimal.insert((Bound(node.lower_bound), slot));
        } else {
            self.by_estimate.insert(node.estimate_key(slot));
            self.by_bound.insert(node.bound_key(slot));
        }
        for change in &node.changes {
            let values = match change.boundtype {
                HighsBoundType::Lower => &mut self.lower,
                HighsBoundType::Upper => &mut self.upper,
            };
            values[change.column as usize].insert((Bound(change.boundval), slot));
        }
        self.nodes[slot as usize] = Some(node);
        (slot, weight)
    }

    fn remove(&mut self, slot: i64) -> OpenNode {
        let node = self.nodes[slot as usize].take().expect("queued node");
        if node.estimate == INF {
            self.suboptimal.remove(&(Bound(node.lower_bound), slot));
        } else {
            self.by_estimate.remove(&node.estimate_key(slot));
            self.by_bound.remove(&node.bound_key(slot));
        }
        for change in &node.changes {
            let values = match change.boundtype {
                HighsBoundType::Lower => &mut self.lower,
                HighsBoundType::Upper => &mut self.upper,
            };
            values[change.column as usize].remove(&(Bound(change.boundval), slot));
        }
        self.free.push(Reverse(slot));
        node
    }

    pub fn pop_best(&mut self) -> Option<(i64, OpenNode)> {
        let &(_, _, slot) = self.by_estimate.first()?;
        Some((slot, self.remove(slot)))
    }

    pub fn pop_best_bound(&mut self) -> Option<(i64, OpenNode)> {
        let &(_, _, _, slot) = self.by_bound.first()?;
        Some((slot, self.remove(slot)))
    }

    pub fn prune_node(&mut self, slot: i64) -> f64 {
        let node = self.remove(slot);
        if node.estimate == INF {
            0.0
        } else {
            node.tree_weight()
        }
    }

    pub(super) fn prune_bound(&mut self, bound: HighsDomainChange, tolerance: f64) -> f64 {
        let column = bound.column as usize;
        let slots: Vec<_> = match bound.boundtype {
            HighsBoundType::Lower => self.upper[column]
                .range(..(Bound(bound.boundval - tolerance), i64::MIN))
                .map(|&(_, slot)| slot).collect(),
            HighsBoundType::Upper => self.lower[column]
                .range((Excluded((Bound(bound.boundval + tolerance), i64::MAX)), Unbounded))
                .map(|&(_, slot)| slot).collect(),
        };
        let mut pruned = HighsCDouble::default();
        for slot in slots {
            pruned += self.prune_node(slot);
        }
        f64::from(pruned)
    }

    pub fn perform_bounding(&mut self, upper_limit: f64) -> f64 {
        // HiGHS skips even the suboptimal tree if the active tree was empty.
        if self.by_bound.is_empty() {
            return 0.0;
        }
        let mut weight = HighsCDouble::default();
        while let Some(&(bound, _, _, slot)) = self.by_bound.last() {
            if bound.0 < upper_limit {
                break;
            }
            weight += self.prune_node(slot);
        }
        if self.optimality_limit < upper_limit {
            while let Some(&(bound, _, _, slot)) = self.by_bound.last() {
                if bound.0 < self.optimality_limit {
                    break;
                }
                let node = self.nodes[slot as usize].as_mut().expect("queued node");
                self.by_estimate.remove(&node.estimate_key(slot));
                self.by_bound.remove(&node.bound_key(slot));
                weight += node.tree_weight();
                node.estimate = INF;
                self.suboptimal.insert((bound, slot));
            }
        }
        while let Some(&(bound, slot)) = self.suboptimal.last() {
            if bound.0 < upper_limit {
                break;
            }
            self.remove(slot);
        }
        f64::from(weight)
    }

    pub fn lower_changes(&self, column: usize) -> impl Iterator<Item = (f64, i64)> + '_ {
        self.lower[column]
            .iter()
            .map(|&(bound, slot)| (bound.0, slot))
    }

    pub fn upper_changes(&self, column: usize) -> impl Iterator<Item = (f64, i64)> + '_ {
        self.upper[column]
            .iter()
            .map(|&(bound, slot)| (bound.0, slot))
    }

    pub(crate) fn num_bound_changes(&self, column: usize, upper: bool) -> usize {
        if upper { self.upper[column].len() } else { self.lower[column].len() }
    }

    pub fn count_up(&self, column: usize, value: f64) -> usize {
        self.lower[column]
            .range((Excluded((Bound(value), K_HIGHS_I_INF as i64)), Unbounded))
            .count()
    }

    pub fn count_down(&self, column: usize, value: f64) -> usize {
        self.upper[column].range(..(Bound(value), -1)).count()
    }

    pub fn best_lower_bound(&self) -> f64 {
        let active = self.by_bound.first().map_or(INF, |key| key.0 .0);
        self.suboptimal
            .first()
            .map_or(active, |key| crate::cxx::min(key.0 .0, active))
    }

    pub fn best_bound_change_count(&self) -> HighsInt {
        let active = self.by_bound.first().map_or(K_HIGHS_I_INF, |key| key.1);
        self.suboptimal.first().map_or(active, |key| {
            active.min(self.node(key.1).changes.len() as HighsInt)
        })
    }

    pub fn check_global_bounds(
        &mut self,
        column: usize,
        lower: f64,
        upper: f64,
        tolerance: f64,
        weight: &mut HighsCDouble,
    ) {
        let mut prune = BTreeSet::new();
        prune.extend(
            self.lower[column]
                .range((Bound(upper + tolerance), -1)..)
                .map(|key| key.1),
        );
        prune.extend(
            self.upper[column]
                .range(..=(Bound(lower - tolerance), K_HIGHS_I_INF as i64))
                .map(|key| key.1),
        );
        for slot in prune {
            let node = self.remove(slot);
            if node.estimate != INF {
                *weight += node.tree_weight();
            }
        }
    }

    /// Bounds common to every remaining node become global. The caller
    /// supplies the active domain propagation scheduler.
    pub fn prune_infeasible_nodes(
        &mut self,
        domain: &mut BoundHistory<'_>,
        tolerance: f64,
        mut propagate: impl FnMut(&mut BoundHistory<'_>),
    ) -> f64 {
        let mut weight = HighsCDouble::default();
        while !domain.infeasible() {
            let before = domain.changes().len();
            for col in 0..self.lower.len() {
                let (lower, upper) = domain.bounds();
                self.check_global_bounds(col, lower[col], upper[col], tolerance, &mut weight);
            }
            let open = self.len();
            if open == 0 {
                break;
            }
            for col in 0..self.lower.len() {
                if self.lower[col].len() == open {
                    let boundval = self.lower[col].first().expect("nonempty bounds").0 .0;
                    if boundval > domain.bounds().0[col] {
                        domain.change_bound(
                            HighsDomainChange {
                                column: col as HighsInt,
                                boundtype: HighsBoundType::Lower,
                                boundval,
                            },
                            Reason::unspecified(),
                        );
                        if domain.infeasible() {
                            break;
                        }
                    }
                }
                if self.upper[col].len() == open {
                    let boundval = self.upper[col].last().expect("nonempty bounds").0 .0;
                    if boundval < domain.bounds().1[col] {
                        domain.change_bound(
                            HighsDomainChange {
                                column: col as HighsInt,
                                boundtype: HighsBoundType::Upper,
                                boundval,
                            },
                            Reason::unspecified(),
                        );
                        if domain.infeasible() {
                            break;
                        }
                    }
                }
            }
            propagate(domain);
            if before == domain.changes().len() {
                break;
            }
        }
        f64::from(weight)
    }
}
