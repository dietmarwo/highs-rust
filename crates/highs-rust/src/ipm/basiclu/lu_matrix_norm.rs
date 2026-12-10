//! Port of `highs/ipm/basiclu/lu_matrix_norm.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_dfs::SparsePattern;
use super::{u, LuInt};

/// Norms of the factored matrix, including the unit columns for rank loss.
pub fn lu_matrix_norm(
    rank: LuInt,
    pivotrow: &[LuInt],
    pivotcol: &[LuInt],
    matrix: SparsePattern<'_>,
    value: &[f64],
    rowsum: &mut [f64],
) -> (f64, f64) {
    let end = matrix.end.expect("BasicLU matrix has explicit column ends");
    rowsum.fill(0.0);
    let mut onenorm = 0.0f64;
    for &jpivot in &pivotcol[..u(rank)] {
        let j = u(jpivot);
        let mut colsum = 0.0;
        for pos in u(matrix.begin[j])..u(end[j]) {
            colsum += value[pos].abs();
            rowsum[u(matrix.index[pos])] += value[pos].abs();
        }
        onenorm = onenorm.max(colsum);
    }
    for &ipivot in &pivotrow[u(rank)..] {
        rowsum[u(ipivot)] += 1.0;
        onenorm = onenorm.max(1.0);
    }
    let mut infnorm = 0.0f64;
    for &sum in &*rowsum {
        infnorm = infnorm.max(sum);
    }
    (onenorm, infnorm)
}
