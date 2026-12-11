//! Serial cut storage and selection from `highs/mip/HighsCutPool.cpp` (MIT).

use super::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use super::highs_lp_relaxation::LpCuts;
use crate::ext::pdqsort::pdqsort;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers as Hash;
use crate::util::highs_int::HighsInt;
use std::collections::{BTreeSet, HashMap};

#[derive(Default)]
pub struct CutSet {
    indices: Vec<HighsInt>,
    pools: Vec<HighsInt>,
    starts: Vec<HighsInt>,
    columns: Vec<HighsInt>,
    values: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl CutSet {
    pub fn as_lp_cuts(&self) -> LpCuts<'_> {
        LpCuts {
            pool: &self.pools,
            index: &self.indices,
            lower: &self.lower,
            upper: &self.upper,
            starts: &self.starts,
            columns: &self.columns,
            values: &self.values,
        }
    }
}

#[derive(Clone, Copy)]
struct CutRow {
    rhs: f64,
    normalization: f64,
    hash: u64,
    /// -1 for a row in the relaxation or an unused row slot.
    age: i32,
    integral: bool,
}

pub struct HighsCutPool {
    matrix: HighsDynamicRowMatrix,
    rows: Vec<CutRow>,
    by_hash: HashMap<u64, Vec<HighsInt>>,
    propagation: BTreeSet<(i32, HighsInt)>,
    propagation_nz: usize,
    age_distribution: Vec<usize>,
    insertions: u64,
    age_limit: i32,
    soft_limit: usize,
    active: usize,
    min_density: f64,
    best_score: f64,
    min_score_factor: f64,
}

impl HighsCutPool {
    pub fn new(columns: HighsInt, age_limit: HighsInt, soft_limit: HighsInt) -> Self {
        let age_limit = i32::try_from(age_limit).expect("valid cut age option");
        Self {
            matrix: HighsDynamicRowMatrix::new(columns),
            rows: Vec::new(),
            by_hash: HashMap::new(),
            propagation: BTreeSet::new(),
            propagation_nz: 0,
            age_distribution: vec![0; age_limit.max(1) as usize + 1],
            insertions: 0,
            age_limit,
            soft_limit: soft_limit as usize,
            active: 0,
            min_density: 0.1 * columns as f64,
            best_score: 0.0,
            min_score_factor: 0.9,
        }
    }

    pub fn matrix(&self) -> &HighsDynamicRowMatrix {
        &self.matrix
    }

    pub fn len(&self) -> HighsInt {
        self.matrix.get_num_rows() - self.matrix.get_num_del_rows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn available(&self) -> usize {
        self.len() as usize - self.active
    }

    pub fn row_is_integral(&self, cut: HighsInt) -> bool {
        self.rows[cut as usize].integral
    }

    pub fn row(&self, cut: HighsInt) -> (&[HighsInt], &[f64], f64) {
        let range = self.matrix.get_row_start(cut) as usize..self.matrix.get_row_end(cut) as usize;
        (
            &self.matrix.get_ar_index()[range.clone()],
            &self.matrix.get_ar_value()[range],
            self.rows[cut as usize].rhs,
        )
    }

    pub(super) fn rows_to_propagate(
        &self, seen_insertions: &mut u64, changed_columns: impl IntoIterator<Item = HighsInt>,
        rows: &mut Vec<HighsInt>,
    ) {
        rows.clear();
        if *seen_insertions != self.insertions {
            *seen_insertions = self.insertions;
            rows.extend(self.propagation.iter().map(|&(_, row)| row));
        } else if !self.propagation.is_empty() {
            for col in changed_columns {
                let mut mark = |row, _| {
                    rows.push(row);
                    true
                };
                self.matrix.for_each_positive_column_entry(col, &mut mark);
                self.matrix.for_each_negative_column_entry(col, mark);
            }
        }
        rows.sort_unstable();
        rows.dedup();
    }

    pub fn add_cut(
        &mut self,
        model_rows: HighsInt,
        model_nonzeros: HighsInt,
        columns: &mut [HighsInt],
        values: &mut [f64],
        rhs: f64,
        integral: bool,
        mut propagate: bool,
        conflict: bool,
    ) -> Option<HighsInt> {
        assert_eq!(columns.len(), values.len());
        let norm = values.iter().map(|value| value * value).sum::<f64>();
        let maximum = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
        assert!(maximum > 0.0 && maximum.is_finite() && rhs.is_finite());
        let mut terms: Vec<_> = columns
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect();
        pdqsort(&mut terms, |a, b| a.0 < b.0);
        for ((column, value), (index, coefficient)) in
            columns.iter_mut().zip(values.iter_mut()).zip(terms)
        {
            *column = index;
            *value = coefficient;
        }
        let inverse = 1.0 / maximum;
        let codes: Vec<_> = values
            .iter()
            .map(|&value| Hash::double_hash_code(inverse * value))
            .collect();
        let hash = Hash::vector_hash(columns) ^ (Hash::vector_hash(&codes) >> 32);
        let normalization = 1.0 / norm.sqrt();
        if self.by_hash.get(&hash).is_some_and(|indices| {
            indices.iter().any(|&cut| {
                if self.matrix.get_row_end(cut) - self.matrix.get_row_start(cut)
                    != columns.len() as HighsInt
                {
                    return false;
                }
                let (old_columns, old_values, _) = self.row(cut);
                columns == old_columns
                    && values
                        .iter()
                        .zip(old_values)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        * self.rows[cut as usize].normalization
                        * normalization
                        >= 1.0 - 1e-6
            })
        }) {
            return None;
        }

        if propagate {
            let new_nz = self.propagation_nz + columns.len();
            let density = (2.0 * (model_nonzeros as f64 / model_rows as f64)).max(self.min_density);
            propagate = if conflict {
                new_nz as f64 / (self.propagation.len() + 1) as f64 <= density
            } else {
                (columns.len() as f64) < density
            };
            if propagate {
                self.propagation_nz = new_nz;
            }
        }
        while self.propagation_nz > 2 * model_nonzeros as usize {
            let Some((_, cut)) = self.propagation.pop_last() else {
                break;
            };
            self.propagation_nz -= self.row(cut).0.len();
            self.matrix.unlink_columns(cut);
        }
        let cut = self.matrix.add_row(columns, values, propagate);
        self.insertions += 1;
        self.by_hash.entry(hash).or_default().push(cut);
        let age = (self.age_limit - 5).max(0);
        let row = CutRow {
            rhs,
            normalization,
            hash,
            age,
            integral,
        };
        if cut as usize == self.rows.len() {
            self.rows.push(row);
        } else {
            self.rows[cut as usize] = row;
        }
        self.age_distribution[age as usize] += 1;
        if propagate {
            self.propagation.insert((age, cut));
        }
        Some(cut)
    }

    fn change_age(&mut self, cut: HighsInt, age: i32) {
        let old = std::mem::replace(&mut self.rows[cut as usize].age, age);
        if old >= 0 {
            self.age_distribution[old as usize] -= 1;
        }
        if age >= 0 {
            self.age_distribution[age as usize] += 1;
        }
        if self.matrix.columns_linked(cut) {
            self.propagation.remove(&(old, cut));
            self.propagation.insert((age, cut));
        }
    }

    fn remove(&mut self, cut: HighsInt, remove_hash: bool) {
        let row = &mut self.rows[cut as usize];
        self.age_distribution[row.age as usize] -= 1;
        if self.matrix.columns_linked(cut) {
            self.propagation.remove(&(row.age, cut));
            self.propagation_nz -=
                (self.matrix.get_row_end(cut) - self.matrix.get_row_start(cut)) as usize;
        }
        self.matrix.remove_row(cut);
        if remove_hash {
            let indices = self
                .by_hash
                .get_mut(&row.hash)
                .expect("cut indexed by hash");
            if let Some(position) = indices.iter().rposition(|&id| id == cut) {
                indices.swap_remove(position);
            }
            if indices.is_empty() {
                self.by_hash.remove(&row.hash);
            }
        }
        row.age = -1;
        row.rhs = f64::INFINITY;
    }

    fn effective_age_limit(&self, minimum: i32) -> i32 {
        let mut age = self.age_limit;
        let mut count = self.available();
        while age > minimum && count > self.soft_limit {
            count -= self.age_distribution[age as usize];
            age -= 1;
        }
        age
    }

    pub fn age(&mut self) {
        let limit = self.effective_age_limit(5);
        for cut in 0..self.matrix.get_num_rows() {
            let age = self.rows[cut as usize].age;
            if age >= limit && age >= 0 {
                self.remove(cut, false);
            } else if age >= 0 {
                self.change_age(cut, age + 1);
            }
        }
    }

    pub fn remove_from_lp(&mut self, cut: HighsInt) {
        assert!(self.rows[cut as usize].rhs.is_finite() && self.rows[cut as usize].age == -1);
        self.active -= 1;
        self.change_age(cut, 1);
    }

    pub(crate) fn cancel_selection(&mut self, cuts: &[HighsInt]) {
        for &cut in cuts {
            self.active -= 1;
            self.change_age(cut, 0);
        }
    }

    fn parallelism(&self, first: HighsInt, second: HighsInt) -> f64 {
        let (first_cols, first_values, _) = self.row(first);
        let (second_cols, second_values, _) = self.row(second);
        let (mut i, mut j) = (0, 0);
        let mut dot = 0.0;
        while i < first_cols.len() && j < second_cols.len() {
            use std::cmp::Ordering::*;
            match first_cols[i].cmp(&second_cols[j]) {
                Less => i += 1,
                Greater => j += 1,
                Equal => {
                    dot += first_values[i] * second_values[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        dot * self.rows[first as usize].normalization * self.rows[second as usize].normalization
    }

    pub fn separate(
        &mut self,
        point: &[f64],
        lower: &[f64],
        upper: &[f64],
        tolerance: f64,
    ) -> CutSet {
        let mut efficacious = Vec::new();
        let age_limit = self.effective_age_limit(1);
        for cut in 0..self.matrix.get_num_rows() {
            let age = self.rows[cut as usize].age;
            if age < 0 {
                continue;
            }
            let (cols, values, rhs) = self.row(cut);
            let violation = cols
                .iter()
                .zip(values)
                .fold(-rhs, |acc, (&column, &value)| {
                    acc + value * point[column as usize]
                });
            if violation <= tolerance {
                if age + 1 >= age_limit {
                    self.remove(cut, true);
                } else {
                    self.change_age(cut, age + 1);
                }
                continue;
            }
            let mut norm = HighsCDouble::default();
            let mut active = 0;
            for (&column, &value) in cols.iter().zip(values) {
                let col = column as usize;
                if (value > 0.0 && point[col] > lower[col] + tolerance)
                    || (value < 0.0 && point[col] < upper[col] - tolerance)
                {
                    norm += value * value;
                    active += 1;
                }
            }
            let score = violation / (active as f64 * f64::from(norm).sqrt());
            self.change_age(cut, 0);
            efficacious.push((score, cut));
        }
        let mut set = CutSet::default();
        if efficacious.is_empty() {
            return set;
        }
        let len = efficacious.len();
        let tie = |cut| (Hash::hash(&(((cut as u64) << 32) + len as u64)), cut);
        pdqsort(&mut efficacious, |&(a_score, a), &(b_score, b)| {
            if a_score == b_score {
                tie(a) > tie(b)
            } else {
                a_score > b_score
            }
        });
        self.best_score = self.best_score.max(efficacious[0].0);
        let min_score = self.min_score_factor * self.best_score;
        let mut selected = efficacious.partition_point(|&(score, _)| min_score <= score);
        if selected <= len / 20 {
            selected = (len / 2).max(1);
            self.min_score_factor = efficacious[selected - 1].0 / self.best_score;
        } else if selected > len - 1 {
            self.min_score_factor = efficacious[len - 1].0 / self.best_score;
        }
        for &(_, cut) in &efficacious[..selected] {
            if set
                .indices
                .iter()
                .any(|&other| self.parallelism(other, cut) > 0.1)
            {
                continue;
            }
            let (columns, values, rhs) = self.row(cut);
            set.indices.push(cut);
            set.pools.push(0);
            set.starts.push(set.columns.len() as HighsInt);
            set.columns.extend_from_slice(columns);
            set.values.extend_from_slice(values);
            set.lower.push(f64::NEG_INFINITY);
            set.upper.push(rhs);
            self.change_age(cut, -1);
            self.active += 1;
        }
        set.starts.push(set.columns.len() as HighsInt);
        set
    }
}
