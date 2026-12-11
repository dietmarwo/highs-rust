//! Costless Fourier–Motzkin elimination from HPresolveFourierMotzkin.cpp (MIT).

use super::*;
use crate::ext::pdqsort::pdqsort;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
struct ParentRow {
    lower: f64,
    upper: f64,
    coefficient: f64,
    entries: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub(crate) struct Elimination {
    col: usize,
    lower: f64,
    upper: f64,
    rows: Vec<ParentRow>,
}

impl Elimination {
    pub(in crate::presolve) fn lift(&self, point: &mut [f64], tolerance: f64) {
        let (mut lower, mut upper) = (self.lower, self.upper);
        for row in &self.rows {
            let mut sum = HighsCDouble::default();
            for &(col, value) in &row.entries {
                sum += HighsCDouble::from(value) * point[col];
            }
            let (lo, hi) = if row.coefficient > 0.0 {
                (row.lower, row.upper)
            } else {
                (row.upper, row.lower)
            };
            if hi.is_finite() {
                upper = upper.min(f64::from((hi - sum) / row.coefficient));
            }
            if lo.is_finite() {
                lower = lower.max(f64::from((lo - sum) / row.coefficient));
            }
        }
        point[self.col] = if lower <= tolerance && upper >= -tolerance {
            0.0
        } else if lower > 0.0 {
            lower
        } else {
            upper
        };
    }
}

struct Candidate {
    sides: [Vec<Option<usize>>; 2],
    affected: Vec<usize>,
    reduction: (i64, i64),
}

#[derive(Clone, Copy)]
struct HeapEntry {
    col: usize,
    reduction: (i64, i64),
}

struct Heap {
    entries: Vec<HeapEntry>,
    positions: Vec<Option<usize>>,
}

impl Heap {
    fn swap(&mut self, i: usize, j: usize) {
        self.entries.swap(i, j);
        self.positions[self.entries[i].col] = Some(i);
        self.positions[self.entries[j].col] = Some(j);
    }

    fn push(&mut self, entry: HeapEntry) -> usize {
        let index = self.entries.len();
        self.positions[entry.col] = Some(index);
        self.entries.push(entry);
        index
    }

    fn sift_up(&mut self, mut i: usize) {
        while i > 0 && i < self.entries.len() {
            let parent = (i - 1) / 2;
            if self.entries[i].reduction <= self.entries[parent].reduction {
                break;
            }
            self.swap(i, parent);
            i = parent;
        }
    }

    fn sift_down(&mut self, mut i: usize) {
        loop {
            let left = 2 * i + 1;
            if left >= self.entries.len() {
                break;
            }
            let right = left + 1;
            let mut best = i;
            for child in [left, right] {
                if child < self.entries.len()
                    && self.entries[child].reduction > self.entries[best].reduction
                {
                    best = child;
                }
            }
            if best == i {
                break;
            }
            self.swap(i, best);
            i = best;
        }
    }

    fn remove(&mut self, col: usize) {
        if let Some(i) = self.positions[col] {
            self.swap(i, self.entries.len() - 1);
            self.entries.pop();
            self.positions[col] = None;
            self.sift_up(i);
            self.sift_down(i);
        }
    }

    fn update(&mut self, col: usize, candidate: Option<Candidate>) {
        if let Some(candidate) = candidate {
            let entry = HeapEntry {
                col,
                reduction: candidate.reduction,
            };
            let i = if let Some(index) = self.positions[col] {
                self.entries[index] = entry;
                index
            } else {
                self.push(entry)
            };
            self.sift_up(i);
            self.sift_down(i);
        } else {
            self.remove(col);
        }
    }
}

impl RowScan<'_> {
    fn fme_is_candidate(&self, col: usize) -> bool {
        !self.deleted_cols[col]
            && self.col_sizes[col] != 0
            && col as HighsInt != self.input.fme_obj_col_
            && self.integrality[col] == HighsVarType::Continuous
            && self.col_cost[col] == 0.0
            && self.matrix.column(col).all(|slot| {
                let (row, _, value) = self.matrix.entry(slot);
                self.row_lower[row] != self.row_upper[row] && (1e-3..=1e3).contains(&value.abs())
            })
    }

    fn fme_candidate(&self, col: usize) -> Option<Candidate> {
        if !self.fme_is_candidate(col) {
            return None;
        }
        let mut sides = [Vec::new(), Vec::new()];
        let mut nonzeros = [0_i64, 0];
        for slot in self.matrix.column(col) {
            let (row, _, value) = self.matrix.entry(slot);
            let side = usize::from((value > 0.0) != (self.row_upper[row] != INF));
            sides[side].push(Some(row));
            nonzeros[side] += self.row_sizes[row] as i64;
            if self.ranged(row) {
                sides[1 - side].push(Some(row));
                nonzeros[1 - side] += self.row_sizes[row] as i64;
            }
        }
        for (side, bound) in [self.col_upper[col], self.col_lower[col]]
            .into_iter()
            .enumerate()
        {
            if bound.is_finite() {
                sides[side].push(None);
                nonzeros[side] += 1;
            }
        }
        let counts = sides.each_ref().map(|side| side.len() as i64);
        if counts.contains(&0) {
            return None;
        }
        let mut affected = Vec::new();
        let mut appearances = BTreeMap::<usize, [i64; 2]>::new();
        for (side, rows) in sides.iter().enumerate() {
            for &row in rows.iter().flatten() {
                for term in self.matrix.row_preorder(row) {
                    let other = term.index as usize;
                    if other != col {
                        let count = appearances.entry(other).or_insert_with(|| {
                            affected.push(other);
                            [0; 2]
                        });
                        count[side] += 1;
                    }
                }
            }
        }
        let [plus, minus] = counts;
        let overlap = appearances
            .values()
            .map(|counts| counts[0] * counts[1])
            .sum::<i64>();
        let combined = plus * (nonzeros[1] - minus) + minus * (nonzeros[0] - plus) - overlap;
        let reduction = (
            nonzeros[0] + nonzeros[1] - combined,
            plus + minus - plus * minus,
        );
        (reduction > (0, 0)).then_some(Candidate {
            sides,
            affected,
            reduction,
        })
    }

    fn fme_side(&mut self, row: Option<usize>, col: usize, plus: bool) -> (f64, f64, f64) {
        if let Some(row) = row {
            let slot = self.matrix.find(row, col).expect("eliminated coefficient");
            let coefficient = self.matrix.entry(slot).2;
            let upper = (coefficient > 0.0) == plus;
            if upper {
                (coefficient.abs(), 1.0, self.row_upper[row])
            } else {
                (coefficient.abs(), -1.0, -self.row_lower[row])
            }
        } else {
            (
                1.0,
                1.0,
                if plus {
                    self.col_upper[col]
                } else {
                    -self.col_lower[col]
                },
            )
        }
    }

    fn fme_append_row(&mut self, upper: f64, entries: Vec<(usize, HighsCDouble)>) {
        let row = self.rows.len();
        let original = self.rows.last().copied().unwrap_or(-1) + 1;
        self.rows.to_mut().push(original);
        self.matrix.append_row();
        self.row_index.push(self.row_extent);
        self.row_extent += 1;
        self.row_sizes.push(0);
        self.var_bound_row_version.push(0);
        self.row_lower.push(-INF);
        self.row_upper.push(upper);
        self.row_dual_lower.push(-INF);
        self.row_dual_upper.push(0.0);
        self.dual.lower.push(-INF);
        self.dual.upper.push(INF);
        self.dual.lower_source.push(-1);
        self.dual.upper_source.push(-1);
        self.implied.by_row.push(BTreeSet::new());
        self.deleted_rows.push(false);
        self.row_in_queue.push(false);
        self.single_equation_checked.push(false);
        self.equation_sizes.push(None);
        self.bounds.set_num_sums(self.rows.len() as HighsInt);
        for (col, coefficient) in entries {
            let inserted = self.add_coefficient(row, col, coefficient.into());
            debug_assert!(inserted);
        }
        if self.row_sizes[row] == 1 {
            self.singleton_rows.push_back(row);
        }
    }

    pub(super) fn eliminate_zero_cost_fourier_motzkin(
        &mut self,
        stop: &impl Fn(usize) -> bool,
    ) -> Visit {
        let mut candidates: Vec<_> = (0..self.columns.len())
            .filter(|&col| self.fme_is_candidate(col))
            .collect();
        pdqsort(&mut candidates, |&a, &b| {
            self.col_sizes[a] < self.col_sizes[b]
        });
        let mut heap = Heap {
            entries: Vec::new(),
            positions: vec![None; self.columns.len()],
        };
        let mut failures = 0;
        for col in candidates {
            if let Some(candidate) = self.fme_candidate(col) {
                heap.push(HeapEntry {
                    col,
                    reduction: candidate.reduction,
                });
                failures = 0;
                if heap.entries.len() >= 10_000 {
                    break;
                }
            } else {
                failures += 1;
                if failures > 100 {
                    break;
                }
            }
        }
        for index in (0..heap.entries.len() / 2).rev() {
            heap.sift_down(index);
        }
        let mut steps = Vec::new();
        let mut originals = BTreeMap::<usize, BTreeSet<i64>>::new();
        let mut positions = vec![None; self.columns.len()];
        let tolerance = self.primal_tolerance();
        while let Some(&HeapEntry { col, .. }) = heap.entries.first() {
            heap.remove(col);
            let Some(candidate) = self.fme_candidate(col) else {
                continue;
            };
            let [plus, minus] = candidate.sides;
            let mut created = Vec::new();
            for &p in &plus {
                let (pa, pd, pb) = self.fme_side(p, col, true);
                for &m in &minus {
                    let (ma, md, mb) = self.fme_side(m, col, false);
                    let scale = pa * ma / (pa + ma);
                    let (ps, ms) = (scale / pa, scale / ma);
                    let upper =
                        f64::from(HighsCDouble::from(ps) * pb + HighsCDouble::from(ms) * mb);
                    let mut entries: Vec<(usize, HighsCDouble)> = Vec::new();
                    for (row, factor) in [(p, ps * pd), (m, ms * md)] {
                        if let Some(row) = row {
                            for term in self.matrix.row_preorder(row) {
                                let other = term.index as usize;
                                if other == col {
                                    continue;
                                }
                                let value = factor * term.value;
                                if let Some(position) = positions[other] {
                                    let entry: &mut (usize, HighsCDouble) = &mut entries[position];
                                    entry.1 += value;
                                } else {
                                    positions[other] = Some(entries.len());
                                    entries.push((other, value.into()));
                                }
                            }
                        }
                    }
                    for &(other, _) in &entries {
                        positions[other] = None;
                    }
                    let epsilon = self.options.small_matrix_value;
                    entries.retain(|&(_, value)| value > epsilon || value < -epsilon);
                    let min = self.fme_activity(&entries, false);
                    if min > upper + tolerance {
                        return Visit::Infeasible;
                    }
                    if self.fme_activity(&entries, true) <= upper + tolerance {
                        continue;
                    }
                    let mut ancestors = BTreeSet::new();
                    for (row, bound) in [(p, -(2 * col as i64 + 1)), (m, -(2 * col as i64 + 2))] {
                        if let Some(row) = row {
                            if let Some(previous) = originals.get(&row) {
                                ancestors.extend(previous);
                            } else {
                                ancestors.insert(row as i64);
                            }
                        } else {
                            ancestors.insert(bound);
                        }
                    }
                    if ancestors.len() <= steps.len() + 2 {
                        created.push((upper, entries, ancestors));
                    }
                }
            }
            let rows = plus
                .iter()
                .chain(&minus)
                .flatten()
                .map(|&row| {
                    let mut coefficient = 0.0;
                    let entries = self
                        .matrix
                        .row_preorder(row)
                        .filter_map(|term| {
                            let other = term.index as usize;
                            if other == col {
                                coefficient = term.value;
                                None
                            } else {
                                Some((self.columns[other] as usize, term.value))
                            }
                        })
                        .collect();
                    ParentRow {
                        lower: self.row_lower[row],
                        upper: self.row_upper[row],
                        coefficient,
                        entries,
                    }
                })
                .collect();
            steps.push(Elimination {
                col: self.columns[col] as usize,
                lower: self.col_lower[col],
                upper: self.col_upper[col],
                rows,
            });
            for (upper, entries, ancestors) in created {
                originals.insert(self.rows.len(), ancestors);
                self.fme_append_row(upper, entries);
            }
            self.deleted_cols[col] = true;
            self.col_in_queue[col] = true;
            self.removed_cols += 1;
            self.clique_eliminate_col(col);
            for row in plus.into_iter().chain(minus).flatten() {
                originals.remove(&row);
                if !self.deleted_rows[row] {
                    self.remove_row(row);
                }
            }
            for other in candidate.affected {
                heap.update(other, self.fme_candidate(other));
            }
            if self.check(stop) != Visit::Continue {
                break;
            }
        }
        if !steps.is_empty() {
            self.reductions.push(Reduction::FourierMotzkin(steps));
        }
        self.check(stop)
    }

    fn fme_activity(&self, entries: &[(usize, HighsCDouble)], upper: bool) -> f64 {
        let mut activity = HighsCDouble::default();
        for &(col, coefficient) in entries {
            let bound = if (coefficient > 0.0) == upper {
                self.col_upper[col]
            } else {
                self.col_lower[col]
            };
            if !bound.is_finite() {
                return if upper { INF } else { -INF };
            }
            activity += coefficient * bound;
        }
        activity.into()
    }
}
