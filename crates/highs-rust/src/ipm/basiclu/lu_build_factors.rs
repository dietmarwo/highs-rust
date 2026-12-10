//! Port of `highs/ipm/basiclu/lu_build_factors.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use crate::cxx::cast::f64_to_highs_int;

use super::lu_file::lu_file_empty;
use super::lu_list::lu_list_move;
use super::lu_setup_bump::BumpFile;
use super::lu_singletons::SingletonFactors;
use super::{u, LuInt};

pub struct FactorIndices<'a> {
    pub pivotrow: &'a mut [LuInt],
    pub pivotcol: &'a mut [LuInt],
    pub p: &'a mut [LuInt],
    pub l_begin: &'a mut [LuInt],
    pub lt_begin: &'a mut [LuInt],
    pub lt_begin_p: &'a mut [LuInt],
    pub r_begin: &'a mut [LuInt],
    pub row_pivot: &'a mut [f64],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FactorInfo {
    pub l_nz: LuInt,
    pub u_nz: LuInt,
    pub r_nz: LuInt,
    pub pivot_len: LuInt,
    pub min_pivot: f64,
    pub max_pivot: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BuildFactors {
    Ok(FactorInfo),
    Reallocate { l: LuInt, u: LuInt, w: LuInt },
    Timeout(FactorInfo),
}

pub fn lu_build_factors(
    rank: LuInt,
    f: &mut SingletonFactors<'_>,
    indices: &mut FactorIndices<'_>,
    file: &mut BumpFile<'_>,
    work: &mut [LuInt],
    pad: LuInt,
    stretch: f64,
    timed_out: impl FnOnce() -> bool,
) -> BuildFactors {
    let m = f.pinv.len();
    let rank = u(rank);
    let pivotrow = &mut indices.pivotrow[..m];
    let pivotcol = &mut indices.pivotcol[..m];
    let l_nz = f.l_begin_p[rank] - rank as LuInt;
    let mut u_nz = f.u_begin[rank];
    let l_need = 2 * (l_nz + m as LuInt);
    let u_need = u_nz + m as LuInt + 1;
    let w_need = f64_to_highs_int(u_nz as f64 + stretch * u_nz as f64 + (m as LuInt * pad) as f64);
    let w_mem = file.index.len() as LuInt;

    let add_l = (l_need - f.l_index.len() as LuInt).max(0);
    let add_u = (u_need - f.u_index.len() as LuInt).max(0);
    let add_w = (w_need - w_mem).max(0);
    if add_l > 0 || add_u > 0 || add_w > 0 {
        return BuildFactors::Reallocate {
            l: add_l,
            u: add_u,
            w: add_w,
        };
    }

    // Append unpivoted rows and columns to the two permutations.
    let mut lrank = rank as LuInt;
    for (i, p) in f.pinv.iter_mut().enumerate() {
        if *p < 0 {
            *p = lrank;
            lrank += 1;
        }
        pivotrow[u(*p)] = i as LuInt;
    }
    debug_assert_eq!(u(lrank), m);
    lrank = rank as LuInt;
    for (j, q) in f.qinv.iter_mut().enumerate() {
        if *q < 0 {
            *q = lrank;
            lrank += 1;
        }
        pivotcol[u(*q)] = j as LuInt;
    }
    debug_assert_eq!(u(lrank), m);
    for &j in &pivotcol[rank..] {
        f.col_pivot[u(j)] = 1.0;
    }

    // Complete L columnwise, then store its rowwise copy after it.
    let mut put = f.l_begin_p[rank];
    for k in rank..m {
        f.l_index[u(put)] = -1;
        put += 1;
        f.l_begin_p[k + 1] = put;
    }
    debug_assert_eq!(put, l_nz + m as LuInt);
    for (i, &p) in f.pinv.iter().enumerate() {
        indices.l_begin[i] = f.l_begin_p[u(p)];
    }

    work[..m].fill(0);
    for &i in &f.l_index[..u(put)] {
        if i >= 0 {
            work[u(i)] += 1;
        }
    }
    for (k, &row) in pivotrow.iter().enumerate() {
        let i = u(row);
        indices.lt_begin_p[k] = put;
        indices.lt_begin[i] = put;
        put += work[i];
        f.l_index[u(put)] = -1;
        put += 1;
        work[i] = indices.lt_begin_p[k];
    }
    debug_assert_eq!(put, l_need);
    for (k, &row) in pivotrow.iter().enumerate() {
        let mut get = u(f.l_begin_p[k]);
        while f.l_index[get] >= 0 {
            let i = u(f.l_index[get]);
            let dest = u(work[i]);
            work[i] += 1;
            f.l_index[dest] = row;
            f.l_value[dest] = f.l_value[get];
            get += 1;
        }
    }
    indices.r_begin[0] = l_need;

    // Pack the U file in pivot sequence, skipping deficient columns.
    lu_file_empty(
        m as LuInt, file.begin, file.end, file.flink, file.blink, w_mem,
    );
    work[..m].fill(0);
    put = 0;
    if rank == m {
        for (k, &jpivot) in pivotcol.iter().enumerate() {
            let j = u(jpivot);
            file.begin[j] = put;
            let mut nz = 0;
            for pos in u(f.u_begin[k])..u(f.u_begin[k + 1]) {
                let col = f.u_index[pos];
                file.index[u(put)] = col;
                file.value[u(put)] = f.u_value[pos];
                put += 1;
                work[u(col)] += 1;
                nz += 1;
            }
            file.end[j] = put;
            put = f64_to_highs_int(put as f64 + (stretch * nz as f64 + pad as f64));
            lu_list_move(jpivot, 0, file.flink, file.blink, m as LuInt, None);
        }
    } else {
        u_nz = 0;
        for (k, &jpivot) in pivotcol[..rank].iter().enumerate() {
            let j = u(jpivot);
            file.begin[j] = put;
            let mut nz = 0;
            for pos in u(f.u_begin[k])..u(f.u_begin[k + 1]) {
                let col = f.u_index[pos];
                if u(f.qinv[u(col)]) < rank {
                    file.index[u(put)] = col;
                    file.value[u(put)] = f.u_value[pos];
                    put += 1;
                    work[u(col)] += 1;
                    nz += 1;
                }
            }
            file.end[j] = put;
            put = f64_to_highs_int(put as f64 + (stretch * nz as f64 + pad as f64));
            lu_list_move(jpivot, 0, file.flink, file.blink, m as LuInt, None);
            u_nz += nz;
        }
        for &jpivot in &pivotcol[rank..] {
            file.begin[u(jpivot)] = put;
            file.end[u(jpivot)] = put;
            put += pad;
            lu_list_move(jpivot, 0, file.flink, file.blink, m as LuInt, None);
        }
    }
    debug_assert!(put <= file.end[m]);
    file.begin[m] = put;

    // U columnwise, sharing the initial sentinel among empty columns.
    f.u_index[0] = -1;
    put = 1;
    for (&ipivot, &jpivot) in pivotrow.iter().zip(pivotcol.iter()) {
        let i = u(ipivot);
        let j = u(jpivot);
        let nz = work[j];
        if nz == 0 {
            f.u_begin[i] = 0;
        } else {
            f.u_begin[i] = put;
            put += nz;
            f.u_index[u(put)] = -1;
            put += 1;
        }
        work[j] = f.u_begin[i];
    }
    f.u_begin[m] = put;
    for (&ipivot, &jpivot) in pivotrow.iter().zip(pivotcol.iter()) {
        let col = u(jpivot);
        for pos in u(file.begin[col])..u(file.end[col]) {
            let j = u(file.index[pos]);
            put = work[j];
            work[j] += 1;
            f.u_index[u(put)] = ipivot;
            f.u_value[u(put)] = file.value[pos];
        }
    }

    // Reference pmap and qmap alias the now dead inverse permutations.
    for (&i, &j) in pivotrow.iter().zip(pivotcol.iter()) {
        f.pinv[u(j)] = i;
        f.qinv[u(i)] = j;
    }
    let mut min_pivot = f64::INFINITY;
    let mut max_pivot = 0.0f64;
    for (i, &j) in f.qinv.iter().enumerate() {
        indices.row_pivot[i] = f.col_pivot[u(j)];
        let pivot = indices.row_pivot[i].abs();
        max_pivot = pivot.max(max_pivot);
        min_pivot = pivot.min(min_pivot);
    }
    indices.p[..m].copy_from_slice(pivotrow);

    let info = FactorInfo {
        l_nz,
        u_nz,
        r_nz: 0,
        pivot_len: m as LuInt,
        min_pivot,
        max_pivot,
    };
    if timed_out() {
        BuildFactors::Timeout(info)
    } else {
        BuildFactors::Ok(info)
    }
}
