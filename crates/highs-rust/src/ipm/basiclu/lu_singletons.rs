//! Port of `highs/ipm/basiclu/lu_singletons.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::{u, LuInt};

pub struct SingletonMatrix<'a> {
    pub begin: &'a [LuInt],
    pub end: &'a [LuInt],
    pub index: &'a [LuInt],
    pub value: &'a [f64],
}

pub struct SingletonFactors<'a> {
    pub pinv: &'a mut [LuInt],
    pub qinv: &'a mut [LuInt],
    pub l_begin_p: &'a mut [LuInt],
    pub l_index: &'a mut [LuInt],
    pub l_value: &'a mut [f64],
    pub u_begin: &'a mut [LuInt],
    pub u_index: &'a mut [LuInt],
    pub u_value: &'a mut [f64],
    pub col_pivot: &'a mut [f64],
}

pub struct SingletonWorkspace<'a> {
    pub begin: &'a mut [LuInt],
    pub index: &'a mut [LuInt],
    pub value: &'a mut [f64],
    pub iset: &'a mut [LuInt],
    pub queue: &'a mut [LuInt],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SingletonResult {
    Ok { rank: LuInt, matrix_nz: LuInt },
    Reallocate { l: LuInt, u: LuInt, w: LuInt },
    InvalidArgument,
    Timeout,
}

pub fn lu_singletons(
    matrix: &SingletonMatrix<'_>,
    factors: &mut SingletonFactors<'_>,
    ws: &mut SingletonWorkspace<'_>,
    nzbias: LuInt,
    abstol: f64,
    timed_out: impl FnOnce() -> bool,
) -> SingletonResult {
    let m = matrix.begin.len();
    let mut matrix_nz = 0;
    for (&begin, &end) in matrix.begin.iter().zip(matrix.end) {
        if end < begin {
            return SingletonResult::InvalidArgument;
        }
        matrix_nz += end - begin;
    }
    let add_l = (matrix_nz - factors.l_index.len() as LuInt).max(0);
    let add_u = (matrix_nz - factors.u_index.len() as LuInt).max(0);
    let add_w = (matrix_nz - ws.index.len() as LuInt).max(0);
    if add_l > 0 || add_u > 0 || add_w > 0 {
        return SingletonResult::Reallocate {
            l: add_l,
            u: add_u,
            w: add_w,
        };
    }

    ws.iset[..m].fill(0);
    for j in 0..m {
        for &i in &matrix.index[u(matrix.begin[j])..u(matrix.end[j])] {
            if i < 0 || u(i) >= m {
                return SingletonResult::InvalidArgument;
            }
            ws.iset[u(i)] += 1;
        }
    }

    let mut put = 0;
    for i in 0..m {
        ws.begin[i] = put;
        put += ws.iset[i];
        ws.iset[i] = ws.begin[i];
    }
    ws.begin[m] = put;
    debug_assert_eq!(put, matrix_nz);
    let mut valid = true;
    for j in 0..m {
        for pos in u(matrix.begin[j])..u(matrix.end[j]) {
            let i = u(matrix.index[pos]);
            let put = u(ws.iset[i]);
            ws.iset[i] += 1;
            ws.index[put] = j as LuInt;
            ws.value[put] = matrix.value[pos];
            if put > u(ws.begin[i]) && ws.index[put - 1] == j as LuInt {
                valid = false;
            }
        }
    }
    if !valid {
        return SingletonResult::InvalidArgument;
    }

    factors.pinv[..m].fill(-1);
    factors.qinv[..m].fill(-1);
    factors.l_begin_p[0] = 0;
    factors.u_begin[0] = 0;
    let rank = if nzbias >= 0 {
        let rank = singleton_cols(matrix, factors, ws, 0, abstol);
        singleton_rows(matrix, factors, ws, rank, abstol)
    } else {
        let rank = singleton_rows(matrix, factors, ws, 0, abstol);
        singleton_cols(matrix, factors, ws, rank, abstol)
    };
    for pos in factors.pinv[..m].iter_mut().chain(&mut factors.qinv[..m]) {
        if *pos < 0 {
            *pos = -1;
        }
    }

    if timed_out() {
        return SingletonResult::Timeout;
    }
    SingletonResult::Ok {
        rank: rank as LuInt,
        matrix_nz,
    }
}

fn singleton_cols(
    matrix: &SingletonMatrix<'_>,
    f: &mut SingletonFactors<'_>,
    ws: &mut SingletonWorkspace<'_>,
    mut rank: usize,
    abstol: f64,
) -> usize {
    let start_rank = rank;
    let mut tail = 0;
    for j in 0..matrix.begin.len() {
        if f.qinv[j] < 0 {
            let nz = matrix.end[j] - matrix.begin[j];
            let mut rows = 0;
            for &i in &matrix.index[u(matrix.begin[j])..u(matrix.end[j])] {
                rows ^= i;
            }
            ws.iset[j] = rows;
            f.qinv[j] = -nz - 1;
            if nz == 1 {
                ws.queue[tail] = j as LuInt;
                tail += 1;
            }
        }
    }

    let mut put = u(f.u_begin[rank]);
    let mut front = 0;
    while front < tail {
        let j = u(ws.queue[front]);
        front += 1;
        debug_assert!(f.qinv[j] == -2 || f.qinv[j] == -1);
        if f.qinv[j] == -1 {
            continue;
        }
        let i = u(ws.iset[j]);
        let end = u(ws.begin[i + 1]);
        let mut pos = u(ws.begin[i]);
        while ws.index[pos] != j as LuInt {
            pos += 1;
            debug_assert!(pos < end);
        }
        let piv = ws.value[pos];
        if piv == 0.0 || piv.abs() < abstol {
            continue;
        }

        f.qinv[j] = rank as LuInt;
        f.pinv[i] = rank as LuInt;
        for pos in u(ws.begin[i])..end {
            let j2 = u(ws.index[pos]);
            if f.qinv[j2] < 0 {
                f.u_index[put] = j2 as LuInt;
                f.u_value[put] = ws.value[pos];
                put += 1;
                ws.iset[j2] ^= i as LuInt;
                f.qinv[j2] += 1;
                if f.qinv[j2] == -2 {
                    ws.queue[tail] = j2 as LuInt;
                    tail += 1;
                }
            }
        }
        f.u_begin[rank + 1] = put as LuInt;
        f.col_pivot[j] = piv;
        rank += 1;
    }

    let mut pos = u(f.l_begin_p[start_rank]);
    for rk in start_rank..rank {
        f.l_index[pos] = -1;
        pos += 1;
        f.l_begin_p[rk + 1] = pos as LuInt;
    }
    rank
}

fn singleton_rows(
    matrix: &SingletonMatrix<'_>,
    f: &mut SingletonFactors<'_>,
    ws: &mut SingletonWorkspace<'_>,
    mut rank: usize,
    abstol: f64,
) -> usize {
    let start_rank = rank;
    let mut tail = 0;
    for i in 0..matrix.begin.len() {
        if f.pinv[i] < 0 {
            let nz = ws.begin[i + 1] - ws.begin[i];
            let mut cols = 0;
            for &j in &ws.index[u(ws.begin[i])..u(ws.begin[i + 1])] {
                cols ^= j;
            }
            ws.iset[i] = cols;
            f.pinv[i] = -nz - 1;
            if nz == 1 {
                ws.queue[tail] = i as LuInt;
                tail += 1;
            }
        }
    }

    let mut put = u(f.l_begin_p[rank]);
    let mut front = 0;
    while front < tail {
        let i = u(ws.queue[front]);
        front += 1;
        debug_assert!(f.pinv[i] == -2 || f.pinv[i] == -1);
        if f.pinv[i] == -1 {
            continue;
        }
        let j = u(ws.iset[i]);
        let end = u(matrix.end[j]);
        let mut pos = u(matrix.begin[j]);
        while matrix.index[pos] != i as LuInt {
            pos += 1;
            debug_assert!(pos < end);
        }
        let piv = matrix.value[pos];
        if piv == 0.0 || piv.abs() < abstol {
            continue;
        }

        f.qinv[j] = rank as LuInt;
        f.pinv[i] = rank as LuInt;
        for pos in u(matrix.begin[j])..end {
            let i2 = u(matrix.index[pos]);
            if f.pinv[i2] < 0 {
                f.l_index[put] = i2 as LuInt;
                f.l_value[put] = matrix.value[pos] / piv;
                put += 1;
                ws.iset[i2] ^= j as LuInt;
                f.pinv[i2] += 1;
                if f.pinv[i2] == -2 {
                    ws.queue[tail] = i2 as LuInt;
                    tail += 1;
                }
            }
        }
        f.l_index[put] = -1;
        put += 1;
        f.l_begin_p[rank + 1] = put as LuInt;
        f.col_pivot[j] = piv;
        rank += 1;
    }

    let pos = f.u_begin[start_rank];
    for rk in start_rank..rank {
        f.u_begin[rk + 1] = pos;
    }
    rank
}
