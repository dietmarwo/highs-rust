//! Port of `highs/ipm/basiclu/lu_solve_dense.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_garbage_perm::{lu_garbage_perm, PivotHistory};
use super::{u, LuInt};

/// Read-only view of the BasicLU factors needed for the dense solve.
pub struct DenseFactors<'a> {
    pub p: &'a [LuInt],
    pub eta_row: &'a [LuInt],
    pub l_begin_p: &'a [LuInt],
    pub lt_begin_p: &'a [LuInt],
    pub u_begin: &'a [LuInt],
    pub r_begin: &'a [LuInt],
    pub w_begin: &'a [LuInt],
    pub w_end: &'a [LuInt],
    pub col_pivot: &'a [f64],
    pub row_pivot: &'a [f64],
    pub l_index: &'a [LuInt],
    pub l_value: &'a [f64],
    pub u_index: &'a [LuInt],
    pub u_value: &'a [f64],
    pub w_index: &'a [LuInt],
    pub w_value: &'a [f64],
}

pub fn lu_solve_dense(
    factors: &DenseFactors<'_>,
    pivots: &mut PivotHistory<'_>,
    work1: &mut [f64],
    rhs: &[f64],
    lhs: &mut [f64],
    trans: u8,
) {
    let m = factors.p.len() as LuInt;
    let nforrest = factors.eta_row.len();
    lu_garbage_perm(m, pivots);
    debug_assert_eq!(pivots.len, m);
    work1[..u(m)].copy_from_slice(&rhs[..u(m)]);

    if matches!(trans, b't' | b'T') {
        // Solve U' in pivot order, then the update etas and L' backwards.
        for k in 0..u(m) {
            let jpivot = u(pivots.col[k]);
            let ipivot = u(pivots.row[k]);
            let x = work1[jpivot] / factors.col_pivot[jpivot];
            for pos in u(factors.w_begin[jpivot])..u(factors.w_end[jpivot]) {
                work1[u(factors.w_index[pos])] -= x * factors.w_value[pos];
            }
            lhs[ipivot] = x;
        }
        for t in (0..nforrest).rev() {
            let ipivot = u(factors.eta_row[t]);
            let x = lhs[ipivot];
            for pos in u(factors.r_begin[t])..u(factors.r_begin[t + 1]) {
                lhs[u(factors.l_index[pos])] -= x * factors.l_value[pos];
            }
        }
        for k in (0..u(m)).rev() {
            let mut x = 0.0;
            let mut pos = u(factors.l_begin_p[k]);
            while factors.l_index[pos] >= 0 {
                x += lhs[u(factors.l_index[pos])] * factors.l_value[pos];
                pos += 1;
            }
            lhs[u(factors.p[k])] -= x;
        }
    } else {
        // Solve L and the update etas first, then U backwards.
        for k in 0..u(m) {
            let mut x = 0.0;
            let mut pos = u(factors.lt_begin_p[k]);
            while factors.l_index[pos] >= 0 {
                x += work1[u(factors.l_index[pos])] * factors.l_value[pos];
                pos += 1;
            }
            work1[u(factors.p[k])] -= x;
        }
        let mut pos = u(factors.r_begin[0]);
        for t in 0..nforrest {
            let ipivot = u(factors.eta_row[t]);
            let mut x = 0.0;
            while pos < u(factors.r_begin[t + 1]) {
                x += work1[u(factors.l_index[pos])] * factors.l_value[pos];
                pos += 1;
            }
            work1[ipivot] -= x;
        }
        for k in (0..u(m)).rev() {
            let jpivot = u(pivots.col[k]);
            let ipivot = u(pivots.row[k]);
            let x = work1[ipivot] / factors.row_pivot[ipivot];
            let mut pos = u(factors.u_begin[ipivot]);
            while factors.u_index[pos] >= 0 {
                work1[u(factors.u_index[pos])] -= x * factors.u_value[pos];
                pos += 1;
            }
            lhs[jpivot] = x;
        }
    }
}
