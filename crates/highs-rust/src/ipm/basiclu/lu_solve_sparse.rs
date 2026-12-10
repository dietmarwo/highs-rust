//! Port of `highs/ipm/basiclu/lu_solve_sparse.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_dfs::SparsePattern;
use super::lu_solve_dense::DenseFactors;
use super::lu_solve_symbolic::lu_solve_symbolic;
use super::lu_solve_triangular::lu_solve_triangular;
use super::{u, LuInt};

pub struct SparseFactors<'a> {
    pub dense: DenseFactors<'a>,
    pub l_begin: &'a [LuInt],
    pub lt_begin: &'a [LuInt],
    pub pmap: &'a [LuInt],
    pub qmap: &'a [LuInt],
    pub pivotcol: &'a [LuInt],
    pub pivotrow: &'a [LuInt],
    pub sparse_threshold: f64,
    pub droptol: f64,
}

pub struct SparseSolveWorkspace<'a> {
    pub indices: &'a mut [LuInt],
    pub stack: &'a mut [LuInt],
    pub work: &'a mut [f64],
    pub marked: &'a mut [LuInt],
    pub marker: &'a mut LuInt,
    pub l_flops: &'a mut f64,
    pub u_flops: &'a mut f64,
    pub r_flops: &'a mut f64,
    pub update_cost_numer: &'a mut f64,
}

/// The value arrays use scattered coordinates. The caller starts with a
/// zeroed result and a zeroed floating-point workspace.
pub fn lu_solve_sparse(
    factors: &SparseFactors<'_>,
    ws: &mut SparseSolveWorkspace<'_>,
    irhs: &[LuInt],
    xrhs: &[f64],
    ilhs: &mut [LuInt],
    xlhs: &mut [f64],
    trans: u8,
) -> LuInt {
    let f = &factors.dense;
    let m = f.p.len() as LuInt;
    let nz_sparse = (factors.sparse_threshold * m as f64) as LuInt;
    let droptol = factors.droptol;
    let (symbolic, pattern) = ws.indices.split_at_mut(u(m));
    let work = &mut *ws.work;
    let pstack = &mut *ws.stack;
    let marked = &mut *ws.marked;
    let mut l_flops = 0;
    let mut u_flops = 0;
    let mut r_flops = 0;
    let nforrest = f.eta_row.len();
    let mut nz;
    if matches!(trans, b't' | b'T') {
        let w = SparsePattern {
            begin: f.w_begin,
            end: Some(f.w_end),
            index: f.w_index,
        };
        *ws.marker += 1;
        let top = lu_solve_symbolic(m, w, irhs, symbolic, pstack, marked, *ws.marker);
        for (&i, &x) in irhs.iter().zip(xrhs) {
            work[u(i)] = x;
        }
        nz = lu_solve_triangular(
            m - top,
            Some(&symbolic[u(top)..]),
            w,
            f.w_value,
            Some(f.col_pivot),
            droptol,
            work,
            pattern,
            &mut u_flops,
        );

        *ws.marker += 1;
        let marker = *ws.marker;
        for entry in &mut pattern[..u(nz)] {
            let j = u(*entry);
            let i = factors.pmap[j];
            *entry = i;
            xlhs[u(i)] = work[j];
            work[j] = 0.0;
            marked[u(i)] = marker;
        }
        for t in (0..nforrest).rev() {
            let x = xlhs[u(f.eta_row[t])];
            if x != 0.0 {
                for pos in u(f.r_begin[t])..u(f.r_begin[t + 1]) {
                    let i = f.l_index[pos];
                    if marked[u(i)] != marker {
                        marked[u(i)] = marker;
                        pattern[u(nz)] = i;
                        nz += 1;
                    }
                    xlhs[u(i)] -= x * f.l_value[pos];
                    r_flops += 1;
                }
            }
        }

        if nz <= nz_sparse {
            let lt = SparsePattern {
                begin: factors.lt_begin,
                end: None,
                index: f.l_index,
            };
            *ws.marker += 1;
            let top = lu_solve_symbolic(
                m,
                lt,
                &pattern[..u(nz)],
                symbolic,
                pstack,
                marked,
                *ws.marker,
            );
            nz = lu_solve_triangular(
                m - top,
                Some(&symbolic[u(top)..]),
                lt,
                f.l_value,
                None,
                droptol,
                xlhs,
                ilhs,
                &mut l_flops,
            );
        } else {
            nz = 0;
            for k in (0..u(m)).rev() {
                let ipivot = f.p[k];
                let x = xlhs[u(ipivot)];
                if x != 0.0 {
                    let mut pos = u(f.lt_begin_p[k]);
                    while f.l_index[pos] >= 0 {
                        xlhs[u(f.l_index[pos])] -= x * f.l_value[pos];
                        l_flops += 1;
                        pos += 1;
                    }
                    if x.abs() > droptol {
                        ilhs[u(nz)] = ipivot;
                        nz += 1;
                    } else {
                        xlhs[u(ipivot)] = 0.0;
                    }
                }
            }
        }
    } else {
        let l = SparsePattern {
            begin: factors.l_begin,
            end: None,
            index: f.l_index,
        };
        *ws.marker += 1;
        let marker = *ws.marker;
        let top = lu_solve_symbolic(m, l, irhs, symbolic, pstack, marked, marker);
        for (&i, &x) in irhs.iter().zip(xrhs) {
            work[u(i)] = x;
        }
        nz = lu_solve_triangular(
            m - top,
            Some(&symbolic[u(top)..]),
            l,
            f.l_value,
            None,
            droptol,
            work,
            pattern,
            &mut l_flops,
        );

        if nz < m - top {
            let mut n = 0;
            for &i in &symbolic[u(top)..u(m)] {
                if n < u(nz) && i == pattern[n] {
                    n += 1;
                } else {
                    marked[u(i)] -= 1;
                }
            }
        }

        let mut pos = u(f.r_begin[0]);
        for t in 0..nforrest {
            let ipivot = f.eta_row[t];
            let mut x = 0.0;
            while pos < u(f.r_begin[t + 1]) {
                x += work[u(f.l_index[pos])] * f.l_value[pos];
                pos += 1;
            }
            work[u(ipivot)] -= x;
            if x != 0.0 && marked[u(ipivot)] != marker {
                marked[u(ipivot)] = marker;
                pattern[u(nz)] = ipivot;
                nz += 1;
            }
        }
        r_flops += f.r_begin[nforrest] - f.r_begin[0];

        if nz <= nz_sparse {
            let upper = SparsePattern {
                begin: f.u_begin,
                end: None,
                index: f.u_index,
            };
            *ws.marker += 1;
            let top = lu_solve_symbolic(
                m,
                upper,
                &pattern[..u(nz)],
                symbolic,
                pstack,
                marked,
                *ws.marker,
            );
            nz = lu_solve_triangular(
                m - top,
                Some(&symbolic[u(top)..]),
                upper,
                f.u_value,
                Some(f.row_pivot),
                droptol,
                work,
                ilhs,
                &mut u_flops,
            );
            for entry in &mut ilhs[..u(nz)] {
                let i = u(*entry);
                let j = factors.qmap[i];
                *entry = j;
                xlhs[u(j)] = work[i];
                work[i] = 0.0;
            }
        } else {
            nz = 0;
            for k in (0..factors.pivotrow.len()).rev() {
                let ipivot = u(factors.pivotrow[k]);
                if work[ipivot] != 0.0 {
                    let jpivot = factors.pivotcol[k];
                    let x = work[ipivot] / f.row_pivot[ipivot];
                    work[ipivot] = 0.0;
                    let mut pos = u(f.u_begin[ipivot]);
                    while f.u_index[pos] >= 0 {
                        work[u(f.u_index[pos])] -= x * f.u_value[pos];
                        u_flops += 1;
                        pos += 1;
                    }
                    if x.abs() > droptol {
                        ilhs[u(nz)] = jpivot;
                        xlhs[u(jpivot)] = x;
                        nz += 1;
                    }
                }
            }
        }
    }
    *ws.l_flops += l_flops as f64;
    *ws.u_flops += u_flops as f64;
    *ws.r_flops += r_flops as f64;
    *ws.update_cost_numer += r_flops as f64;
    nz
}
