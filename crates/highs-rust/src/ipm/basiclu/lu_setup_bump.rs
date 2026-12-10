//! Port of `highs/ipm/basiclu/lu_setup_bump.c`.
//! Copyright (C) 2016-2019 ERGO-Code. MIT licensed.

use crate::cxx::cast::f64_to_highs_int;

use super::lu_file::lu_file_empty;
use super::lu_list::{lu_list_add, lu_list_init, lu_list_move};
use super::lu_singletons::SingletonMatrix;
use super::{u, LuInt};

pub struct BumpFile<'a> {
    pub begin: &'a mut [LuInt],
    pub end: &'a mut [LuInt],
    pub flink: &'a mut [LuInt],
    pub blink: &'a mut [LuInt],
    pub index: &'a mut [LuInt],
    pub value: &'a mut [f64],
}

pub struct CountLists<'a> {
    pub flink: &'a mut [LuInt],
    pub blink: &'a mut [LuInt],
}

pub struct BumpPivots<'a> {
    pub rank: LuInt,
    pub matrix_nz: LuInt,
    pub pinv: &'a [LuInt],
    pub qinv: &'a [LuInt],
    pub l_begin_p: &'a [LuInt],
    pub u_begin: &'a [LuInt],
    pub col_pivot: &'a mut [f64],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BumpInfo {
    pub nz: LuInt,
    pub size: LuInt,
    pub min_colnz: LuInt,
    pub min_rownz: LuInt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BumpSetup {
    Ok(BumpInfo),
    Reallocate { w: LuInt },
    Timeout(BumpInfo),
}

pub struct BumpOptions {
    pub abstol: f64,
    pub pad: LuInt,
    pub stretch: f64,
}

pub fn lu_setup_bump(
    matrix: &SingletonMatrix<'_>,
    pivots: &mut BumpPivots<'_>,
    file: &mut BumpFile<'_>,
    col: &mut CountLists<'_>,
    row: &mut CountLists<'_>,
    work: &mut [LuInt],
    options: &BumpOptions,
    timed_out: impl FnOnce() -> bool,
) -> BumpSetup {
    let m = matrix.begin.len() as LuInt;
    let rank = pivots.rank;
    let l_nz = pivots.l_begin_p[u(rank)] - rank;
    let u_nz = pivots.u_begin[u(rank)];
    let mut bump_nz = pivots.matrix_nz - l_nz - u_nz - rank;
    let pad = options.pad;
    let stretch = options.stretch;
    let w_mem = file.index.len() as LuInt;
    let need =
        2 * f64_to_highs_int(bump_nz as f64 + stretch * bump_nz as f64 + ((m - rank) * pad) as f64);
    if need > w_mem {
        return BumpSetup::Reallocate { w: need - w_mem };
    }

    lu_file_empty(2 * m, file.begin, file.end, file.flink, file.blink, w_mem);

    // Pack the active columns and count the row lengths.
    let mut min_colnz = 0;
    lu_list_init(col.flink, col.blink, m, m + 2, Some(&mut min_colnz));
    let mut put = 0;
    for j in 0..u(m) {
        if pivots.qinv[j] >= 0 {
            continue;
        }
        let start = u(matrix.begin[j]);
        let end = u(matrix.end[j]);
        let mut cnz = 0;
        let mut cmx = 0.0f64;
        for pos in start..end {
            let i = u(matrix.index[pos]);
            if pivots.pinv[i] < 0 {
                cmx = cmx.max(matrix.value[pos].abs());
                cnz += 1;
            }
        }
        if cmx == 0.0 || cmx < options.abstol {
            pivots.col_pivot[j] = 0.0;
            lu_list_add(j as LuInt, 0, col.flink, col.blink, m, Some(&mut min_colnz));
            bump_nz -= cnz;
        } else {
            pivots.col_pivot[j] = cmx;
            lu_list_add(
                j as LuInt,
                cnz,
                col.flink,
                col.blink,
                m,
                Some(&mut min_colnz),
            );
            file.begin[j] = put;
            for pos in start..end {
                let i = u(matrix.index[pos]);
                if pivots.pinv[i] < 0 {
                    file.index[u(put)] = matrix.index[pos];
                    file.value[u(put)] = matrix.value[pos];
                    put += 1;
                    work[i] += 1;
                }
            }
            file.end[j] = put;
            put = f64_to_highs_int(put as f64 + (stretch * cnz as f64 + pad as f64));
            lu_list_move(j as LuInt, 0, file.flink, file.blink, 2 * m, None);
        }
    }

    // Pack the active rows without duplicating their values.
    let mut min_rownz = 0;
    lu_list_init(row.flink, row.blink, m, m + 2, Some(&mut min_rownz));
    for i in 0..u(m) {
        if pivots.pinv[i] >= 0 {
            continue;
        }
        let rnz = std::mem::take(&mut work[i]);
        lu_list_add(
            i as LuInt,
            rnz,
            row.flink,
            row.blink,
            m,
            Some(&mut min_rownz),
        );
        file.begin[u(m) + i] = put;
        file.end[u(m) + i] = put;
        put += rnz;
        lu_list_move(m + i as LuInt, 0, file.flink, file.blink, 2 * m, None);
        put = f64_to_highs_int(put as f64 + (stretch * rnz as f64 + pad as f64));
    }
    for j in 0..u(m) {
        for pos in u(file.begin[j])..u(file.end[j]) {
            let row = u(m + file.index[pos]);
            file.index[u(file.end[row])] = j as LuInt;
            file.end[row] += 1;
        }
    }
    file.begin[u(2 * m)] = put;
    debug_assert!(put <= file.end[u(2 * m)]);

    let info = BumpInfo {
        nz: bump_nz,
        size: m - rank,
        min_colnz,
        min_rownz,
    };
    if timed_out() {
        BumpSetup::Timeout(info)
    } else {
        BumpSetup::Ok(info)
    }
}
