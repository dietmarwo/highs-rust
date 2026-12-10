//! Port of `lu_solve_for_update.c` and the public preparation boundary
//! in `basiclu_solve_for_update.c` (MIT).

use crate::cxx::cast::f64_to_highs_int;

use super::basiclu_object::{BasicLu, BasicLuError};
use super::lu_dfs::SparsePattern;
use super::lu_solve_symbolic::lu_solve_symbolic;
use super::lu_solve_triangular::lu_solve_triangular;
use super::{u, LuInt};

enum PrepareStatus {
    Ok,
    GrowL(LuInt),
    GrowU(LuInt),
}

impl BasicLu {
    pub fn prepare_update_entering(
        &mut self,
        pattern: &[LuInt],
        rhs: &[f64],
        want_solution: bool,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        self.solve_for_update(pattern, rhs, false, want_solution)
    }

    pub fn prepare_update_leaving(
        &mut self,
        col: LuInt,
        want_solution: bool,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        self.solve_for_update(&[col], &[], true, want_solution)
    }

    fn solve_for_update(
        &mut self,
        pattern: &[LuInt],
        rhs: &[f64],
        transpose: bool,
        want_solution: bool,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        self.clear_lhs();
        if self.nupdate < 0 {
            return Err(BasicLuError::InvalidCall);
        }
        let m = u(self.dim);
        if u(self.nforrest) == m {
            return Err(BasicLuError::MaximumUpdates);
        }
        if pattern.iter().any(|&i| i < 0 || u(i) >= m)
            || (!transpose && (pattern.len() > m || rhs.len() != pattern.len()))
            || (transpose && pattern.len() != 1)
        {
            return Err(BasicLuError::InvalidArgument);
        }
        loop {
            match lu_solve_for_update(self, pattern, rhs, transpose, want_solution) {
                PrepareStatus::Ok => break,
                PrepareStatus::GrowL(l) => {
                    self.basis.factors.l.grow(l, self.options.realloc_factor)?
                }
                PrepareStatus::GrowU(u) => {
                    self.basis.factors.u.grow(u, self.options.realloc_factor)?
                }
            }
        }
        Ok((&self.memory.ilhs[..u(self.memory.nzlhs)], &self.memory.lhs))
    }
}

fn lu_solve_for_update(
    lu: &mut BasicLu,
    irhs: &[LuInt],
    xrhs: &[f64],
    transposed: bool,
    want_solution: bool,
) -> PrepareStatus {
    let m = lu.dim;
    let nforrest = u(lu.nforrest);
    let pivotlen = u(lu.pivot_len);
    let nz_sparse = f64_to_highs_int(lu.options.sparse_threshold * m as f64);
    let droptol = lu.options.droptol;
    let basis = &mut lu.basis;
    let f = &mut basis.factors;
    let file = &basis.file;
    let mem = &mut lu.memory;
    let (symbolic, pattern) = mem.iwork1.split_at_mut(u(m));
    let work = &mut mem.work0;
    let marked = &mut mem.marked;
    let stack = &mut mem.stack;
    let lhs = &mut mem.lhs;
    let ilhs = &mut mem.ilhs;
    let mut l_flops = 0;
    let mut u_flops = 0;
    let mut r_flops = 0;

    if transposed {
        let jpivot = u(irhs[0]);
        let ipivot = u(f.pmap[jpivot]);
        let jbegin = u(file.begin[jpivot]);
        let jend = u(file.end[jpivot]);
        let w = SparsePattern {
            begin: &file.begin,
            end: Some(&file.end),
            index: &file.data.index,
        };
        mem.marker += 1;
        let top = lu_solve_symbolic(
            m,
            w,
            &file.data.index[jbegin..jend],
            symbolic,
            stack,
            marked,
            mem.marker,
        );
        let nz_symb = m - top;
        let room = f.l.index.len() as LuInt - basis.r_begin[nforrest];
        if room < nz_symb {
            return PrepareStatus::GrowL(nz_symb - room);
        }

        for pos in jbegin..jend {
            work[u(file.data.index[pos])] = file.data.value[pos];
        }
        lu_solve_triangular(
            nz_symb,
            Some(&symbolic[u(top)..]),
            w,
            &file.data.value,
            Some(&f.col_pivot),
            0.0,
            work,
            pattern,
            &mut u_flops,
        );

        // Retain the symbolic row pattern, including cancelled entries. The
        // triangularity tests in the update use this pattern.
        let mut put = u(basis.r_begin[nforrest]);
        for &j in &symbolic[u(top)..u(m)] {
            let j = u(j);
            f.l.index[put] = f.pmap[j];
            f.l.value[put] = work[j];
            put += 1;
            work[j] = 0.0;
        }
        basis.r_begin[nforrest + 1] = put as LuInt;
        basis.eta_row[nforrest] = ipivot as LuInt;
        lu.btran_for_update = jpivot as LuInt;

        if want_solution {
            mem.marker += 1;
            let marker = mem.marker;
            pattern[0] = ipivot as LuInt;
            marked[ipivot] = marker;
            let pivot = f.col_pivot[jpivot];
            lhs[ipivot] = 1.0 / pivot;
            let xdrop = droptol * pivot.abs();
            let mut nz = 1;
            for pos in u(basis.r_begin[nforrest])..u(basis.r_begin[nforrest + 1]) {
                if f.l.value[pos].abs() > xdrop {
                    let i = f.l.index[pos];
                    pattern[u(nz)] = i;
                    nz += 1;
                    marked[u(i)] = marker;
                    lhs[u(i)] = -f.l.value[pos] / pivot;
                }
            }

            for t in (0..nforrest).rev() {
                let x = lhs[u(basis.eta_row[t])];
                if x != 0.0 {
                    for pos in u(basis.r_begin[t])..u(basis.r_begin[t + 1]) {
                        let i = f.l.index[pos];
                        if marked[u(i)] != marker {
                            marked[u(i)] = marker;
                            pattern[u(nz)] = i;
                            nz += 1;
                        }
                        lhs[u(i)] -= x * f.l.value[pos];
                        r_flops += 1;
                    }
                }
            }

            if nz <= nz_sparse {
                let lt = SparsePattern {
                    begin: &basis.lt_begin,
                    end: None,
                    index: &f.l.index,
                };
                mem.marker += 1;
                let top = lu_solve_symbolic(
                    m,
                    lt,
                    &pattern[..u(nz)],
                    symbolic,
                    stack,
                    marked,
                    mem.marker,
                );
                nz = lu_solve_triangular(
                    m - top,
                    Some(&symbolic[u(top)..]),
                    lt,
                    &f.l.value,
                    None,
                    droptol,
                    lhs,
                    ilhs,
                    &mut l_flops,
                );
            } else {
                nz = 0;
                for k in (0..u(m)).rev() {
                    let ipivot = basis.p[k];
                    let x = lhs[u(ipivot)];
                    if x != 0.0 {
                        let mut pos = u(basis.lt_begin_p[k]);
                        while f.l.index[pos] >= 0 {
                            lhs[u(f.l.index[pos])] -= x * f.l.value[pos];
                            l_flops += 1;
                            pos += 1;
                        }
                        if x.abs() > droptol {
                            ilhs[u(nz)] = ipivot;
                            nz += 1;
                        } else {
                            lhs[u(ipivot)] = 0.0;
                        }
                    }
                }
            }
            mem.nzlhs = nz;
        }
    } else {
        let l = SparsePattern {
            begin: &basis.l_begin,
            end: None,
            index: &f.l.index,
        };
        mem.marker += 1;
        let marker = mem.marker;
        let top = lu_solve_symbolic(m, l, irhs, symbolic, stack, marked, marker);
        for (&i, &x) in irhs.iter().zip(xrhs) {
            work[u(i)] = x;
        }
        let mut nz = lu_solve_triangular(
            m - top,
            Some(&symbolic[u(top)..]),
            l,
            &f.l.value,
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
        let mut pos = u(basis.r_begin[0]);
        for t in 0..nforrest {
            let ipivot = basis.eta_row[t];
            let mut x = 0.0;
            while pos < u(basis.r_begin[t + 1]) {
                x += work[u(f.l.index[pos])] * f.l.value[pos];
                pos += 1;
            }
            work[u(ipivot)] -= x;
            if x != 0.0 && marked[u(ipivot)] != marker {
                marked[u(ipivot)] = marker;
                pattern[u(nz)] = ipivot;
                nz += 1;
            }
        }
        r_flops += basis.r_begin[nforrest] - basis.r_begin[0];

        let room = f.u.index.len() as LuInt - f.u_begin[u(m)];
        let need = nz + 1;
        if room < need {
            for &i in &pattern[..u(nz)] {
                work[u(i)] = 0.0;
            }
            return PrepareStatus::GrowU(need - room);
        }

        let mut put = u(f.u_begin[u(m)]);
        for &i in &pattern[..u(nz)] {
            f.u.index[put] = i;
            f.u.value[put] = work[u(i)];
            put += 1;
            if !want_solution {
                work[u(i)] = 0.0;
            }
        }
        f.u.index[put] = -1;
        lu.ftran_for_update = 0;

        if want_solution {
            if nz <= nz_sparse {
                let upper = SparsePattern {
                    begin: &f.u_begin,
                    end: None,
                    index: &f.u.index,
                };
                mem.marker += 1;
                let top = lu_solve_symbolic(
                    m,
                    upper,
                    &pattern[..u(nz)],
                    symbolic,
                    stack,
                    marked,
                    mem.marker,
                );
                nz = lu_solve_triangular(
                    m - top,
                    Some(&symbolic[u(top)..]),
                    upper,
                    &f.u.value,
                    Some(&basis.row_pivot),
                    droptol,
                    work,
                    ilhs,
                    &mut u_flops,
                );
                for i in &mut ilhs[..u(nz)] {
                    let j = f.qmap[u(*i)];
                    lhs[u(j)] = work[u(*i)];
                    work[u(*i)] = 0.0;
                    *i = j;
                }
            } else {
                nz = 0;
                for k in (0..pivotlen).rev() {
                    let ipivot = u(basis.pivots_row[k]);
                    let jpivot = basis.pivots_col[k];
                    if work[ipivot] != 0.0 {
                        let x = work[ipivot] / basis.row_pivot[ipivot];
                        work[ipivot] = 0.0;
                        let mut pos = u(f.u_begin[ipivot]);
                        while f.u.index[pos] >= 0 {
                            work[u(f.u.index[pos])] -= x * f.u.value[pos];
                            u_flops += 1;
                            pos += 1;
                        }
                        if x.abs() > droptol {
                            ilhs[u(nz)] = jpivot;
                            nz += 1;
                            lhs[u(jpivot)] = x;
                        }
                    }
                }
            }
            mem.nzlhs = nz;
        }
    }
    lu.l_flops += l_flops as f64;
    lu.u_flops += u_flops as f64;
    lu.r_flops += r_flops as f64;
    lu.update_cost_numer += r_flops as f64;
    PrepareStatus::Ok
}
