//! Port of the pseudocost state and scoring in `highs/mip/HighsPseudocost.{h,cpp}`.
//! HiGHS is distributed under the MIT license.

use crate::cxx::max;
use crate::util::highs_int::HighsInt;

const MIN_THRESHOLD: f64 = 1e-6;

#[derive(Clone, Copy, Default)]
struct Side {
    cost: f64,
    nsamples: HighsInt,
    inferences: f64,
    ninferences: HighsInt,
    ncutoffs: HighsInt,
    conflict: f64,
}

#[derive(Clone, Copy, Default)]
struct SideDelta {
    cost_sum: f64,
    nsamples: HighsInt,
    inferences_sum: f64,
    ninferences: HighsInt,
    ncutoffs: HighsInt,
    conflict_sum: f64,
}

struct PseudocostDelta {
    col: usize,
    up: SideDelta,
    down: SideDelta,
}

pub struct HighsPseudocost {
    up: Vec<Side>,
    down: Vec<Side>,
    changed_pos: Vec<HighsInt>,
    deltas: Vec<PseudocostDelta>,
    conflict_weight: f64,
    conflict_avg_score: f64,
    cost_total: f64,
    inferences_total: f64,
    delta_cost_sum: f64,
    delta_inferences_sum: f64,
    nsamples_total: i64,
    ninferences_total: i64,
    ncutoffs_total: i64,
    delta_nsamples_total: i64,
    delta_ninferences_total: i64,
    min_reliable: HighsInt,
    degeneracy_factor: f64,
}

pub struct HighsPseudocostInitialization {
    up: Vec<Side>,
    down: Vec<Side>,
    conflict_avg_score: f64,
    cost_total: f64,
    inferences_total: f64,
    nsamples_total: i64,
    ninferences_total: i64,
}

fn add_delta_average<T>(avg: &mut f64, count: &mut T, delta_sum: f64, delta_count: T)
where
    T: Into<i64> + Copy + std::ops::AddAssign,
{
    let delta = delta_count.into();
    if delta > 0 {
        let n = (*count).into();
        *avg = (*avg * n as f64 + delta_sum) / (n + delta) as f64;
        *count += delta_count;
    }
}

impl HighsPseudocost {
    pub fn new(ncol: usize, min_reliable: HighsInt) -> Self {
        Self {
            up: vec![Side::default(); ncol],
            down: vec![Side::default(); ncol],
            changed_pos: vec![-1; ncol],
            deltas: Vec::with_capacity(ncol.min(256)),
            conflict_weight: 1.0,
            conflict_avg_score: 0.0,
            cost_total: 0.0,
            inferences_total: 0.0,
            delta_cost_sum: 0.0,
            delta_inferences_sum: 0.0,
            nsamples_total: 0,
            ninferences_total: 0,
            ncutoffs_total: 0,
            delta_nsamples_total: 0,
            delta_ninferences_total: 0,
            min_reliable,
            degeneracy_factor: 1.0,
        }
    }

    pub fn from_initialization(
        init: &HighsPseudocostInitialization,
        original_cols: &[HighsInt],
        min_reliable: HighsInt,
    ) -> Self {
        let mut result = Self::new(original_cols.len(), min_reliable);
        result.conflict_avg_score = init.conflict_avg_score * original_cols.len() as f64;
        result.cost_total = init.cost_total;
        result.inferences_total = init.inferences_total;
        result.nsamples_total = init.nsamples_total;
        result.ninferences_total = init.ninferences_total;
        for (i, &orig) in original_cols.iter().enumerate() {
            result.up[i] = init.up[orig as usize];
            result.down[i] = init.down[orig as usize];
        }
        result
    }

    fn mark_changed(&mut self, col: usize) -> usize {
        if self.changed_pos[col] == -1 {
            self.changed_pos[col] = self.deltas.len() as HighsInt;
            self.deltas.push(PseudocostDelta {
                col,
                up: SideDelta::default(),
                down: SideDelta::default(),
            });
        }
        self.changed_pos[col] as usize
    }

    pub fn increase_conflict_weight(&mut self) {
        self.conflict_weight *= 1.02;
        if self.conflict_weight > 1000.0 {
            let scale = 1.0 / self.conflict_weight;
            self.conflict_weight = 1.0;
            self.conflict_avg_score *= scale;
            for (up, down) in self.up.iter_mut().zip(&mut self.down) {
                up.conflict *= scale;
                down.conflict *= scale;
            }
            for delta in &mut self.deltas {
                delta.up.conflict_sum *= scale;
                delta.down.conflict_sum *= scale;
            }
        }
    }

    pub fn set_degeneracy_factor(&mut self, factor: f64) {
        debug_assert!(factor >= 1.0);
        self.degeneracy_factor = factor;
    }

    pub fn increase_conflict_score(&mut self, col: usize, upbranch: bool) {
        let pos = self.mark_changed(col);
        let (side, delta) = if upbranch {
            (&mut self.up[col], &mut self.deltas[pos].up)
        } else {
            (&mut self.down[col], &mut self.deltas[pos].down)
        };
        side.conflict += self.conflict_weight;
        self.conflict_avg_score += self.conflict_weight;
        delta.conflict_sum += self.conflict_weight;
    }

    pub fn set_min_reliable(&mut self, value: HighsInt) {
        self.min_reliable = value;
    }

    pub fn min_reliable(&self) -> HighsInt {
        self.min_reliable
    }

    pub fn num_observations(&self, col: usize, upbranch: bool) -> HighsInt {
        self.side(col, upbranch).nsamples
    }

    pub fn add_cutoff_observation(&mut self, col: usize, upbranch: bool) {
        let pos = self.mark_changed(col);
        self.ncutoffs_total += 1;
        if upbranch {
            self.up[col].ncutoffs += 1;
            self.deltas[pos].up.ncutoffs += 1;
        } else {
            self.down[col].ncutoffs += 1;
            self.deltas[pos].down.ncutoffs += 1;
        }
    }

    pub fn add_observation(&mut self, col: usize, delta: f64, objdelta: f64) {
        debug_assert!(delta != 0.0 && objdelta >= 0.0);
        let pos = self.mark_changed(col);
        let (side, ps_delta, gain) = if delta > 0.0 {
            (
                &mut self.up[col],
                &mut self.deltas[pos].up,
                objdelta / delta,
            )
        } else {
            (
                &mut self.down[col],
                &mut self.deltas[pos].down,
                -objdelta / delta,
            )
        };
        let d = gain - side.cost;
        side.nsamples += 1;
        side.cost += d / side.nsamples as f64;
        ps_delta.nsamples += 1;
        ps_delta.cost_sum += gain;

        let d = gain - self.cost_total;
        self.nsamples_total += 1;
        self.cost_total += d / self.nsamples_total as f64;
        self.delta_nsamples_total += 1;
        self.delta_cost_sum += gain;
    }

    pub fn add_inference_observation(&mut self, col: usize, ninferences: HighsInt, upbranch: bool) {
        let pos = self.mark_changed(col);
        let d = ninferences as f64 - self.inferences_total;
        self.ninferences_total += 1;
        self.inferences_total += d / self.ninferences_total as f64;
        self.delta_ninferences_total += 1;
        self.delta_inferences_sum += ninferences as f64;
        let (side, delta) = if upbranch {
            (&mut self.up[col], &mut self.deltas[pos].up)
        } else {
            (&mut self.down[col], &mut self.deltas[pos].down)
        };
        let d = ninferences as f64 - side.inferences;
        side.ninferences += 1;
        side.inferences += d / side.ninferences as f64;
        delta.ninferences += 1;
        delta.inferences_sum += ninferences as f64;
    }

    pub fn is_reliable(&self, col: usize, upbranch: bool) -> bool {
        self.num_observations(col, upbranch) >= self.min_reliable
    }

    pub fn avg_pseudocost(&self) -> f64 {
        self.cost_total
    }

    pub fn pseudocost_with_offset(
        &self,
        col: usize,
        frac: f64,
        offset: f64,
        upbranch: bool,
    ) -> f64 {
        let (side, dist) = self.side_and_distance(col, frac, upbranch);
        let cost = if side.nsamples == 0 || side.nsamples < self.min_reliable {
            let weight = if side.nsamples == 0 {
                0.0
            } else {
                0.9 + 0.1 * side.nsamples as f64 / self.min_reliable as f64
            };
            let mut cost = weight * side.cost;
            cost += (1.0 - weight) * self.avg_pseudocost();
            cost
        } else {
            side.cost
        };
        dist * (offset + cost)
    }

    pub fn pseudocost(&self, col: usize, frac: f64, upbranch: bool) -> f64 {
        let (side, dist) = self.side_and_distance(col, frac, upbranch);
        if side.nsamples == 0 {
            return dist * self.cost_total;
        }
        dist * side.cost
    }

    pub fn conflict_score(&self, col: usize, upbranch: bool) -> f64 {
        self.side(col, upbranch).conflict / self.conflict_weight
    }

    pub fn score_with_costs(&self, col: usize, upcost: f64, downcost: f64) -> f64 {
        let up = &self.up[col];
        let down = &self.down[col];
        let cost_score = max(upcost, MIN_THRESHOLD) * max(downcost, MIN_THRESHOLD)
            / max(MIN_THRESHOLD, self.cost_total * self.cost_total);
        let inference_score = max(up.inferences, MIN_THRESHOLD)
            * max(down.inferences, MIN_THRESHOLD)
            / max(MIN_THRESHOLD, self.inferences_total * self.inferences_total);
        let cutoff_up = cutoff_ratio(up.ncutoffs as f64, up.nsamples as f64);
        let cutoff_down = cutoff_ratio(down.ncutoffs as f64, down.nsamples as f64);
        let avg_cutoffs = cutoff_ratio(self.ncutoffs_total as f64, self.nsamples_total as f64);
        let cutoff_score = max(cutoff_up, MIN_THRESHOLD) * max(cutoff_down, MIN_THRESHOLD)
            / max(MIN_THRESHOLD, avg_cutoffs * avg_cutoffs);
        let conflict_up = up.conflict / self.conflict_weight;
        let conflict_down = down.conflict / self.conflict_weight;
        let conflict_avg = self.conflict_avg_score / (self.conflict_weight * self.up.len() as f64);
        let conflict_score = max(conflict_up, MIN_THRESHOLD) * max(conflict_down, MIN_THRESHOLD)
            / max(MIN_THRESHOLD, conflict_avg * conflict_avg);
        map_score(cost_score) / self.degeneracy_factor
            + self.degeneracy_factor
                * (1e-2 * map_score(conflict_score)
                    + 1e-4 * (map_score(cutoff_score) + map_score(inference_score)))
    }

    pub fn score(&self, col: usize, frac: f64) -> f64 {
        self.score_with_costs(
            col,
            self.pseudocost(col, frac, true),
            self.pseudocost(col, frac, false),
        )
    }

    pub fn direction_score(&self, col: usize, frac: f64, upbranch: bool) -> f64 {
        let side = self.side(col, upbranch);
        let cost_score = self.pseudocost(col, frac, upbranch) / max(MIN_THRESHOLD, self.cost_total);
        let inference_score = side.inferences / max(MIN_THRESHOLD, self.inferences_total);
        let cutoff = cutoff_ratio(side.ncutoffs as f64, side.nsamples as f64);
        let avg_cutoffs = cutoff_ratio(self.ncutoffs_total as f64, self.nsamples_total as f64);
        let cutoff_score = cutoff / max(MIN_THRESHOLD, avg_cutoffs);
        let conflict = side.conflict / self.conflict_weight;
        let conflict_avg = self.conflict_avg_score / (self.conflict_weight * self.up.len() as f64);
        let conflict_score = conflict / max(MIN_THRESHOLD, conflict_avg);
        map_score(cost_score)
            + (1e-2 * map_score(conflict_score)
                + 1e-4 * (map_score(cutoff_score) + map_score(inference_score)))
    }

    pub fn avg_inferences(&self, col: usize, upbranch: bool) -> f64 {
        self.side(col, upbranch).inferences
    }

    pub fn flush_pseudocost(&mut self, worker: &mut Self) {
        assert_eq!(self.up.len(), worker.up.len());
        for delta in &worker.deltas {
            let up = &mut self.up[delta.col];
            let down = &mut self.down[delta.col];
            add_delta_average(
                &mut up.cost,
                &mut up.nsamples,
                delta.up.cost_sum,
                delta.up.nsamples,
            );
            add_delta_average(
                &mut down.cost,
                &mut down.nsamples,
                delta.down.cost_sum,
                delta.down.nsamples,
            );
            add_delta_average(
                &mut up.inferences,
                &mut up.ninferences,
                delta.up.inferences_sum,
                delta.up.ninferences,
            );
            add_delta_average(
                &mut down.inferences,
                &mut down.ninferences,
                delta.down.inferences_sum,
                delta.down.ninferences,
            );
            let scale = self.conflict_weight / worker.conflict_weight;
            let conflict_up = scale * delta.up.conflict_sum;
            let conflict_down = scale * delta.down.conflict_sum;
            up.conflict += conflict_up;
            down.conflict += conflict_down;
            self.conflict_avg_score += conflict_up + conflict_down;
            up.ncutoffs += delta.up.ncutoffs;
            down.ncutoffs += delta.down.ncutoffs;
            self.ncutoffs_total += (delta.up.ncutoffs + delta.down.ncutoffs) as i64;
        }
        add_delta_average(
            &mut self.cost_total,
            &mut self.nsamples_total,
            worker.delta_cost_sum,
            worker.delta_nsamples_total,
        );
        add_delta_average(
            &mut self.inferences_total,
            &mut self.ninferences_total,
            worker.delta_inferences_sum,
            worker.delta_ninferences_total,
        );
        worker.remove_changed();
    }

    pub fn sync_pseudocost(&self, worker: &mut Self) {
        worker.up.copy_from_slice(&self.up);
        worker.down.copy_from_slice(&self.down);
        worker.conflict_weight = self.conflict_weight;
        worker.conflict_avg_score = self.conflict_avg_score;
        worker.cost_total = self.cost_total;
        worker.inferences_total = self.inferences_total;
        worker.nsamples_total = self.nsamples_total;
        worker.ninferences_total = self.ninferences_total;
        worker.ncutoffs_total = self.ncutoffs_total;
        worker.remove_changed();
    }

    pub fn remove_changed(&mut self) {
        for delta in self.deltas.drain(..) {
            self.changed_pos[delta.col] = -1;
        }
        self.delta_cost_sum = 0.0;
        self.delta_inferences_sum = 0.0;
        self.delta_nsamples_total = 0;
        self.delta_ninferences_total = 0;
    }

    fn side(&self, col: usize, upbranch: bool) -> &Side {
        if upbranch {
            &self.up[col]
        } else {
            &self.down[col]
        }
    }

    fn side_and_distance(&self, col: usize, frac: f64, upbranch: bool) -> (&Side, f64) {
        let dist = if upbranch {
            frac.ceil() - frac
        } else {
            frac - frac.floor()
        };
        (self.side(col, upbranch), dist)
    }
}

impl HighsPseudocostInitialization {
    pub fn new(pscost: &HighsPseudocost, max_count: HighsInt) -> Self {
        let mut init = Self::empty(pscost, pscost.up.len());
        init.up.clone_from(&pscost.up);
        init.down.clone_from(&pscost.down);
        for (up, down) in init.up.iter_mut().zip(&mut init.down) {
            for side in [up, down] {
                side.nsamples = side.nsamples.min(max_count);
                side.ninferences = side.ninferences.min(1);
                side.ncutoffs = 0;
                side.conflict /= pscost.conflict_weight;
            }
        }
        init
    }

    pub fn with_original_columns(
        pscost: &HighsPseudocost,
        max_count: HighsInt,
        n_original: usize,
        original_cols: &[HighsInt],
    ) -> Self {
        let mut init = Self::empty(pscost, n_original);
        for (col, &orig) in original_cols.iter().enumerate() {
            for (target, side) in [
                (&mut init.up[orig as usize], pscost.up[col]),
                (&mut init.down[orig as usize], pscost.down[col]),
            ] {
                *target = Side {
                    nsamples: max_count.min(side.nsamples),
                    ninferences: 1,
                    ncutoffs: 0,
                    conflict: side.conflict / pscost.conflict_weight,
                    ..side
                };
            }
        }
        init
    }

    fn empty(pscost: &HighsPseudocost, ncol: usize) -> Self {
        Self {
            up: vec![Side::default(); ncol],
            down: vec![Side::default(); ncol],
            conflict_avg_score: pscost.conflict_avg_score
                / (pscost.up.len() as f64 * pscost.conflict_weight),
            cost_total: pscost.cost_total,
            inferences_total: pscost.inferences_total,
            nsamples_total: pscost.nsamples_total.min(1),
            ninferences_total: pscost.ninferences_total.min(1),
        }
    }
}

fn cutoff_ratio(cutoffs: f64, samples: f64) -> f64 {
    cutoffs / max(1.0, cutoffs + samples)
}

fn map_score(score: f64) -> f64 {
    1.0 - 1.0 / (1.0 + score)
}
