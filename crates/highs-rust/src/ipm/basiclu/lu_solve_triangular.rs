//! Port of `highs/ipm/basiclu/lu_solve_triangular.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::lu_dfs::SparsePattern;
use super::{u, LuInt};

/// Substitution in the supplied symbolic order. With `symbolic = None`,
/// read the first `nz_symb` entries of `pattern` before compacting in place.
#[allow(clippy::too_many_arguments)]
pub fn lu_solve_triangular(
    nz_symb: LuInt,
    symbolic: Option<&[LuInt]>,
    matrix: SparsePattern<'_>,
    value: &[f64],
    pivot: Option<&[f64]>,
    droptol: f64,
    lhs: &mut [f64],
    pattern: &mut [LuInt],
    flops: &mut LuInt,
) -> LuInt {
    let mut nz = 0;
    let mut flop_count = 0;
    for n in 0..u(nz_symb) {
        let ipivot = symbolic.map_or_else(|| pattern[n], |s| s[n]);
        if lhs[u(ipivot)] == 0.0 {
            continue;
        }
        if let Some(pivot) = pivot {
            lhs[u(ipivot)] /= pivot[u(ipivot)];
            flop_count += 1;
        }
        let x = lhs[u(ipivot)];
        let start = u(matrix.begin[u(ipivot)]);
        if let Some(end) = matrix.end {
            for pos in start..u(end[u(ipivot)]) {
                lhs[u(matrix.index[pos])] -= x * value[pos];
                flop_count += 1;
            }
        } else {
            let mut pos = start;
            while matrix.index[pos] >= 0 {
                lhs[u(matrix.index[pos])] -= x * value[pos];
                flop_count += 1;
                pos += 1;
            }
        }
        if x.abs() > droptol {
            pattern[u(nz)] = ipivot;
            nz += 1;
        } else {
            lhs[u(ipivot)] = 0.0;
        }
    }
    *flops += flop_count;
    nz
}
