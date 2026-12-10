//! Port of `highs/ipm/basiclu/lu_solve_symbolic.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_dfs::{lu_dfs, SparsePattern};
use super::{u, LuInt};

pub fn lu_solve_symbolic(
    m: LuInt,
    matrix: SparsePattern<'_>,
    irhs: &[LuInt],
    ilhs: &mut [LuInt],
    pstack: &mut [LuInt],
    marked: &mut [LuInt],
    marker: LuInt,
) -> LuInt {
    let mut top = m;
    for &i in irhs {
        if marked[u(i)] != marker {
            top = lu_dfs(i, matrix, top, ilhs, pstack, marked, marker);
        }
    }
    top
}
