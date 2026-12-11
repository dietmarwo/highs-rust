//! IPX crash basis guess from `guess_basis.cc` and `sparse_utils.cc` (MIT).

use super::model::Model;
use super::sparse_matrix::SparseMatrix;
use crate::ext::pdqsort::pdqsort;

const DEPENDENCY_TOLERANCE: f64 = 1e-3;

/// Returns the ordered crash basis, or `None` when the shared clock expired.
pub fn guess_basis(
    model: &Model,
    weights: &[f64],
    mut interrupted: impl FnMut() -> bool,
) -> Option<Vec<usize>> {
    let m = model.num_rows;
    let ai = &model.ai;
    let mut basis = Vec::with_capacity(m);
    let mut pivots = vec![None; m];
    let mut active = vec![true; ai.column_count()];

    // Incomplete left-looking LU stores only entries on the input support.
    let mut lower: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
    let mut pattern = Vec::with_capacity(m);
    let mut stack = Vec::with_capacity(m);
    let mut marked = vec![usize::MAX; m];
    let mut lhs = vec![0.0; m];
    for (col, &weight) in weights.iter().enumerate() {
        if weight != f64::INFINITY {
            continue;
        }
        let (rows, values) = ai.column(col);
        pattern.clear();
        for &row in rows {
            let row = row as usize;
            if marked[row] == col {
                continue;
            }
            marked[row] = col;
            stack.push((row, 0));
            while let Some((node, next)) = stack.last_mut() {
                let edge = pivots[*node].and_then(|pivot: usize| lower[pivot].get(*next));
                if let Some(&(child, _)) = edge {
                    *next += 1;
                    if marked[child] != col {
                        marked[child] = col;
                        stack.push((child, 0));
                    }
                } else {
                    pattern.push(*node);
                    stack.pop();
                }
            }
        }
        for &row in &pattern {
            lhs[row] = 0.0;
        }
        for (&row, &value) in rows.iter().zip(values) {
            lhs[row as usize] = value;
        }
        let mut best = None;
        let mut maximum = 0.0;
        for &row in pattern.iter().rev() {
            let value = lhs[row];
            if value == 0.0 {
                continue;
            }
            if let Some(p) = pivots[row] {
                for &(i, coefficient) in &lower[p] {
                    lhs[i] -= coefficient * value;
                }
            } else if value.abs() > maximum {
                best = Some(row);
                maximum = value.abs();
            }
        }
        if let Some(row) = best.filter(|_| maximum > DEPENDENCY_TOLERANCE) {
            pivots[row] = Some(basis.len());
            basis.push(col);
            lower.push(
                rows.iter()
                    .map(|&i| i as usize)
                    .filter(|&i| pivots[i].is_none() && lhs[i] != 0.0)
                    .map(|i| (i, lhs[i] / lhs[row]))
                    .collect(),
            );
        }
        active[col] = false;
        if interrupted() {
            return None;
        }
    }

    for (row, pivot) in pivots.iter_mut().enumerate() {
        if pivot.is_some() {
            continue;
        }
        let (cols, values) = model.ait.column(row);
        let mut rowmax = 0.0_f64;
        let mut max_singleton = 0.0;
        let mut best = None;
        for (&j, &value) in cols.iter().zip(values) {
            let j = j as usize;
            if !active[j] {
                continue;
            }
            let weight = value.abs() * weights[j];
            rowmax = rowmax.max(weight);
            if weight > max_singleton && ai.column(j).0.len() == 1 {
                max_singleton = weight;
                best = Some(j);
            }
        }
        if let Some(j) = best.filter(|_| max_singleton >= 0.5 * rowmax) {
            *pivot = Some(basis.len());
            basis.push(j);
            active[j] = false;
        }
        if interrupted() {
            return None;
        }
    }

    let mut permutation: Vec<_> = (0..weights.len()).collect();
    pdqsort(&mut permutation, |&i, &j| (weights[i], i) > (weights[j], j));
    let mut matching = Matching::new(ai, &pivots);
    let mut failed = 0;
    for col in permutation {
        if !active[col] {
            continue;
        }
        if weights[col] == 0.0 {
            break;
        }
        if matching.augment(col) {
            basis.push(col);
        } else {
            failed += 1;
        }
        if failed >= 10 * (m - basis.len()) {
            break;
        }
        if interrupted() {
            return None;
        }
    }
    basis.extend(
        matching
            .partner
            .iter()
            .enumerate()
            .filter_map(|(row, &col)| (col == Matching::FREE).then_some(model.num_cols + row)),
    );
    debug_assert_eq!(basis.len(), m);
    Some(basis)
}

struct Matching<'a> {
    matrix: &'a SparseMatrix,
    partner: Vec<usize>,
    cheap: Vec<usize>,
    marked: Vec<usize>,
    path: Vec<(usize, usize, usize)>,
}

impl<'a> Matching<'a> {
    const FREE: usize = usize::MAX;
    const EXCLUDED: usize = usize::MAX - 1;

    fn new(matrix: &'a SparseMatrix, pivots: &[Option<usize>]) -> Self {
        let cols = matrix.column_count();
        Self {
            matrix,
            partner: pivots
                .iter()
                .map(|p| {
                    if p.is_some() {
                        Self::EXCLUDED
                    } else {
                        Self::FREE
                    }
                })
                .collect(),
            cheap: vec![0; cols],
            marked: vec![Self::FREE; cols],
            path: Vec::with_capacity(pivots.len() + 1),
        }
    }

    fn free_row(&mut self, col: usize) -> Option<usize> {
        let rows = self.matrix.column(col).0;
        let pos = &mut self.cheap[col];
        while let Some(&row) = rows.get(*pos) {
            *pos += 1;
            if self.partner[row as usize] == Self::FREE {
                return Some(row as usize);
            }
        }
        None
    }

    fn augment(&mut self, start: usize) -> bool {
        self.path.clear();
        self.marked[start] = start;
        self.path.push((start, 0, Self::FREE));
        let mut free = self.free_row(start);
        while free.is_none() {
            let Some((col, next, row)) = self.path.last_mut() else {
                return false;
            };
            let rows = self.matrix.column(*col).0;
            let edge = rows.iter().enumerate().skip(*next).find(|&(_, &r)| {
                let p = self.partner[r as usize];
                p < Self::EXCLUDED && self.marked[p] != start
            });
            if let Some((position, &r)) = edge {
                let r = r as usize;
                let partner = self.partner[r];
                *next = position + 1;
                *row = r;
                self.marked[partner] = start;
                self.path.push((partner, 0, Self::FREE));
                free = self.free_row(partner);
            } else {
                self.path.pop();
            }
        }
        self.partner[free.unwrap()] = self.path.pop().unwrap().0;
        for &(col, _, row) in self.path.iter().rev() {
            self.partner[row] = col;
        }
        true
    }
}
