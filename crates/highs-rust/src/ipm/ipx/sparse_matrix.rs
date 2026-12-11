//! CSC operations used by IPX in `highs/ipm/ipx/sparse_matrix.cc`.

use crate::ipm::basiclu::basiclu_get_factors::TriangularCsc;
use crate::ipm::basiclu::lu_singletons::SingletonMatrix;
use crate::ipm::basiclu::LuInt;

pub struct SparseMatrix {
    rows: usize,
    csc: TriangularCsc,
}

impl SparseMatrix {
    /// `LoadFromArrays` on validated IPX input. Zeros are discarded, and
    /// row indices in each column are sorted before numerical accumulation.
    pub fn from_columns(rows: usize, matrix: &SingletonMatrix<'_>) -> Self {
        let count = matrix.begin.len();
        let capacity = matrix
            .begin
            .iter()
            .zip(matrix.end)
            .map(|(&b, &e)| (e - b) as usize)
            .sum();
        let mut start = Vec::with_capacity(count + 1);
        let mut index = Vec::with_capacity(capacity);
        let mut value = Vec::with_capacity(capacity);
        let mut entries = Vec::new();
        for (&begin, &end) in matrix.begin.iter().zip(matrix.end) {
            start.push(index.len() as LuInt);
            let span = begin as usize..end as usize;
            entries.extend(
                matrix.index[span.clone()]
                    .iter()
                    .copied()
                    .zip(matrix.value[span].iter().copied())
                    .filter(|&(_, x)| x != 0.0),
            );
            // Validated columns contain each row at most once.
            entries.sort_unstable_by_key(|&(i, _)| i);
            index.extend(entries.iter().map(|&(i, _)| i));
            value.extend(entries.iter().map(|&(_, x)| x));
            entries.clear();
        }
        start.push(index.len() as LuInt);
        Self {
            rows,
            csc: TriangularCsc {
                start,
                index,
                value,
            },
        }
    }

    pub fn from_csc(rows: usize, csc: TriangularCsc) -> Self {
        Self { rows, csc }
    }

    pub fn csc(&self) -> &TriangularCsc {
        &self.csc
    }

    pub(super) fn into_csc(self) -> TriangularCsc {
        self.csc
    }

    pub fn column_count(&self) -> usize {
        self.csc.start.len() - 1
    }

    pub fn column(&self, col: usize) -> (&[LuInt], &[f64]) {
        let range = self.csc.start[col] as usize..self.csc.start[col + 1] as usize;
        (&self.csc.index[range.clone()], &self.csc.value[range])
    }

    pub fn transpose(&self) -> Self {
        let mut next = vec![0; self.rows];
        for &row in &self.csc.index {
            next[row as usize] += 1;
        }
        let mut start = Vec::with_capacity(self.rows + 1);
        let mut used = 0;
        for count in &mut next {
            start.push(used as LuInt);
            let end = used + *count;
            *count = used;
            used = end;
        }
        start.push(used as LuInt);
        let mut index = vec![0; used];
        let mut value = vec![0.0; used];
        for j in 0..self.column_count() {
            let (rows, coeff) = self.column(j);
            for (&row, &x) in rows.iter().zip(coeff) {
                let slot = &mut next[row as usize];
                index[*slot] = j as LuInt;
                value[*slot] = x;
                *slot += 1;
            }
        }
        Self::from_csc(
            self.column_count(),
            TriangularCsc {
                start,
                index,
                value,
            },
        )
    }

    pub fn dot_column(&self, j: usize, rhs: &[f64]) -> f64 {
        let (rows, value) = self.column(j);
        let mut dot = 0.0;
        for (&i, &x) in rows.iter().zip(value) {
            dot += rhs[i as usize] * x;
        }
        dot
    }

    pub fn scatter_column(&self, j: usize, alpha: f64, lhs: &mut [f64]) {
        let (rows, value) = self.column(j);
        for (&i, &x) in rows.iter().zip(value) {
            lhs[i as usize] += alpha * x;
        }
    }

    pub fn multiply_add(&self, rhs: &[f64], alpha: f64, lhs: &mut [f64], transpose: bool) {
        if transpose {
            assert_eq!(rhs.len(), self.rows);
            assert_eq!(lhs.len(), self.column_count());
            for (j, out) in lhs.iter_mut().enumerate() {
                *out += alpha * self.dot_column(j, rhs);
            }
        } else {
            assert_eq!(rhs.len(), self.column_count());
            assert_eq!(lhs.len(), self.rows);
            for (j, &x) in rhs.iter().enumerate() {
                self.scatter_column(j, alpha * x, lhs);
            }
        }
    }

    /// Add A D² Aᵀ rhs using the reference column order.
    pub fn add_normal_product(&self, d: Option<&[f64]>, rhs: &[f64], lhs: &mut [f64]) {
        assert_eq!(rhs.len(), self.rows);
        assert_eq!(lhs.len(), self.rows);
        for j in 0..self.column_count() {
            let mut work = self.dot_column(j, rhs);
            if let Some(scale) = d {
                work *= scale[j] * scale[j];
            }
            self.scatter_column(j, work, lhs);
        }
    }

    pub fn triangular_solve(
        &self,
        x: &mut [f64],
        transpose: bool,
        upper: bool,
        unit: bool,
    ) -> LuInt {
        assert_eq!(x.len(), self.column_count());
        let increase = transpose == upper;
        let n = x.len();
        let mut nz = 0;
        for k in 0..n {
            let j = if increase { k } else { n - k - 1 };
            let (index, value) = self.column(j);
            let skip = usize::from(!unit);
            let off_diagonal = if upper {
                0..index.len() - skip
            } else {
                skip..index.len()
            };
            let diagonal = if upper { off_diagonal.end } else { 0 };
            let rows = &index[off_diagonal.clone()];
            let coeff = &value[off_diagonal];
            if transpose {
                let mut dot = 0.0;
                for (&i, &a) in rows.iter().zip(coeff) {
                    dot += x[i as usize] * a;
                }
                x[j] -= dot;
            }
            if !unit {
                debug_assert_eq!(index[diagonal] as usize, j);
                x[j] /= value[diagonal];
            }
            let v = x[j];
            if v == 0.0 {
                continue;
            }
            nz += 1;
            if !transpose {
                for (&i, &a) in rows.iter().zip(coeff) {
                    x[i as usize] -= a * v;
                }
            }
        }
        nz
    }
}

pub(super) fn remove_diagonal(csc: &mut TriangularCsc) -> usize {
    let mut read = 0;
    let mut put = 0;
    for col in 0..csc.start.len() - 1 {
        csc.start[col] = put as LuInt;
        let end = csc.start[col + 1] as usize;
        for row in read..end {
            if csc.index[row] != col as LuInt {
                csc.index[put] = csc.index[row];
                csc.value[put] = csc.value[row];
                put += 1;
            }
        }
        read = end;
    }
    let end = csc.start.last_mut().expect("CSC sentinel");
    *end = put as LuInt;
    csc.index.truncate(put);
    csc.value.truncate(put);
    read - put
}
