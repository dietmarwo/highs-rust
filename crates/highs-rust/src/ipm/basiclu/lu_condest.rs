//! Port of `highs/ipm/basiclu/lu_condest.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::{u, LuInt};

/// Columnwise triangular matrix with a negative sentinel after each column.
pub struct TriangularMatrix<'a> {
    pub begin: &'a [LuInt],
    pub index: &'a [LuInt],
    pub value: &'a [f64],
    pub pivot: Option<&'a [f64]>,
    pub perm: Option<&'a [LuInt]>,
    pub upper: bool,
}

pub fn lu_condest(matrix: &TriangularMatrix<'_>, work: &mut [f64]) -> (f64, f64, f64) {
    let mut norm = 0.0f64;
    for (j, &begin) in matrix.begin.iter().enumerate() {
        let mut colsum = matrix.pivot.map_or(1.0, |p| p[j].abs());
        let mut pos = u(begin);
        while matrix.index[pos] >= 0 {
            colsum += matrix.value[pos].abs();
            pos += 1;
        }
        norm = norm.max(colsum);
    }
    let norminv = lu_normest(matrix, work);
    (norm * norminv, norm, norminv)
}

pub fn lu_normest(matrix: &TriangularMatrix<'_>, work: &mut [f64]) -> f64 {
    let m = matrix.begin.len();
    let mut x1norm = 0.0;
    let mut xinfnorm = 0.0f64;
    for k in 0..m {
        let k = if matrix.upper { k } else { m - 1 - k };
        let j = matrix.perm.map_or(k, |p| u(p[k]));
        let mut temp = 0.0;
        let mut pos = u(matrix.begin[j]);
        while matrix.index[pos] >= 0 {
            temp -= work[u(matrix.index[pos])] * matrix.value[pos];
            pos += 1;
        }
        temp += if temp >= 0.0 { 1.0 } else { -1.0 };
        if let Some(pivot) = matrix.pivot {
            temp /= pivot[j];
        }
        work[j] = temp;
        x1norm += temp.abs();
        xinfnorm = xinfnorm.max(temp.abs());
    }

    let mut y1norm = 0.0;
    for k in 0..m {
        let k = if matrix.upper { m - 1 - k } else { k };
        let j = matrix.perm.map_or(k, |p| u(p[k]));
        if let Some(pivot) = matrix.pivot {
            work[j] /= pivot[j];
        }
        let temp = work[j];
        let mut pos = u(matrix.begin[j]);
        while matrix.index[pos] >= 0 {
            work[u(matrix.index[pos])] -= temp * matrix.value[pos];
            pos += 1;
        }
        y1norm += temp.abs();
    }
    (y1norm / x1norm).max(xinfnorm)
}
