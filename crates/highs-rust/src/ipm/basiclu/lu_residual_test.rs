//! Fresh factor stability test from `highs/ipm/basiclu/lu_residual_test.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_dfs::SparsePattern;
use super::lu_matrix_norm::lu_matrix_norm;
use super::lu_singletons::SingletonMatrix;
use super::lu_solve_dense::DenseFactors;
use super::{u, LuInt};

fn lu_onenorm(x: &[f64]) -> f64 {
    let mut norm = 0.0;
    for value in x {
        norm += value.abs();
    }
    norm
}

/// Check the forward and transpose residuals before any column updates.
/// Returns the relative residual and the original matrix norms.
pub fn lu_residual_test(
    matrix: &SingletonMatrix<'_>,
    factors: &DenseFactors<'_>,
    rank: LuInt,
    pivotrow: &[LuInt],
    pivotcol: &[LuInt],
    rhs: &mut [f64],
    lhs: &mut [f64],
) -> (f64, f64, f64) {
    let m = factors.p.len();
    let rank = u(rank);
    let rhs = &mut rhs[..m];
    let lhs = &mut lhs[..m];

    for k in 0..m {
        let mut d = 0.0;
        let mut pos = u(factors.lt_begin_p[k]);
        while factors.l_index[pos] >= 0 {
            d += lhs[u(factors.l_index[pos])] * factors.l_value[pos];
            pos += 1;
        }
        let ipivot = u(factors.p[k]);
        rhs[ipivot] = if d <= 0.0 { 1.0 } else { -1.0 };
        lhs[ipivot] = rhs[ipivot] - d;
    }
    for &ipivot in pivotrow[..m].iter().rev() {
        let i = u(ipivot);
        lhs[i] /= factors.row_pivot[i];
        let d = lhs[i];
        let mut pos = u(factors.u_begin[i]);
        while factors.u_index[pos] >= 0 {
            lhs[u(factors.u_index[pos])] -= d * factors.u_value[pos];
            pos += 1;
        }
    }

    for (&ipivot, &jpivot) in pivotrow[..rank].iter().zip(&pivotcol[..rank]) {
        let j = u(jpivot);
        let d = lhs[u(ipivot)];
        for pos in u(matrix.begin[j])..u(matrix.end[j]) {
            rhs[u(matrix.index[pos])] -= d * matrix.value[pos];
        }
    }
    for &ipivot in &pivotrow[rank..m] {
        rhs[u(ipivot)] -= lhs[u(ipivot)];
    }
    let norm_ftran = lu_onenorm(lhs);
    let norm_ftran_res = lu_onenorm(rhs);

    for &ipivot in &pivotrow[..m] {
        let i = u(ipivot);
        let mut d = 0.0;
        let mut pos = u(factors.u_begin[i]);
        while factors.u_index[pos] >= 0 {
            d += lhs[u(factors.u_index[pos])] * factors.u_value[pos];
            pos += 1;
        }
        rhs[i] = if d <= 0.0 { 1.0 } else { -1.0 };
        lhs[i] = (rhs[i] - d) / factors.row_pivot[i];
    }
    for k in (0..m).rev() {
        let mut d = 0.0;
        let mut pos = u(factors.l_begin_p[k]);
        while factors.l_index[pos] >= 0 {
            d += lhs[u(factors.l_index[pos])] * factors.l_value[pos];
            pos += 1;
        }
        lhs[u(factors.p[k])] -= d;
    }
    for (&ipivot, &jpivot) in pivotrow[..rank].iter().zip(&pivotcol[..rank]) {
        let j = u(jpivot);
        let mut d = 0.0;
        for pos in u(matrix.begin[j])..u(matrix.end[j]) {
            d += lhs[u(matrix.index[pos])] * matrix.value[pos];
        }
        rhs[u(ipivot)] -= d;
    }
    for &ipivot in &pivotrow[rank..m] {
        rhs[u(ipivot)] -= lhs[u(ipivot)];
    }
    let norm_btran = lu_onenorm(lhs);
    let norm_btran_res = lu_onenorm(rhs);

    let pattern = SparsePattern {
        begin: matrix.begin,
        end: Some(matrix.end),
        index: matrix.index,
    };
    let (onenorm, infnorm) = lu_matrix_norm(
        rank as LuInt,
        &pivotrow[..m],
        &pivotcol[..m],
        pattern,
        matrix.value,
        lhs,
    );
    let residual = (norm_ftran_res / (m as f64 + onenorm * norm_ftran))
        .max(norm_btran_res / (m as f64 + infnorm * norm_btran));
    rhs.fill(0.0);
    (residual, onenorm, infnorm)
}
