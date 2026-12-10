//! Port of `highs/ipm/basiclu/lu_markowitz.c`.
//! Copyright (C) 2016-2019 ERGO-Code. MIT licensed.

use super::lu_list::lu_list_move;
use super::{u, LuInt};

pub struct Markowitz<'a> {
    pub m: LuInt,
    pub begin: &'a [LuInt],
    pub end: &'a [LuInt],
    pub index: &'a [LuInt],
    pub value: &'a [f64],
    pub colcount_flink: &'a [LuInt],
    pub rowcount_flink: &'a mut [LuInt],
    pub rowcount_blink: &'a mut [LuInt],
    pub colmax: &'a [f64],
    pub abstol: f64,
    pub reltol: f64,
    pub maxsearch: LuInt,
    pub search_rows: bool,
    pub min_colnz: LuInt,
    pub min_rownz: LuInt,
    pub nsearch_pivot: LuInt,
}

/// Choose the reference pivot and update the row search lists.
pub fn lu_markowitz(probe: &mut Markowitz<'_>) -> (LuInt, LuInt) {
    let m = probe.m;
    let start = if probe.search_rows {
        probe.min_colnz.min(probe.min_rownz)
    } else {
        probe.min_colnz
    };
    debug_assert!(start >= 1);
    let mut pivot_row = -1;
    let mut pivot_col = -1;
    #[allow(clippy::unnecessary_cast)] // LuInt depends on integer width.
    let mut cost = (m as i64) * (m as i64);
    let mut nsearch = 0;
    let mut min_colnz = -1;
    let mut min_rownz = -1;
    if probe.colcount_flink[u(m)] != m {
        return (-1, probe.colcount_flink[u(m)]);
    }
    'search: for nz in start..=m {
        #[allow(clippy::unnecessary_cast)]
        let nz1 = nz as i64;
        let mut j = probe.colcount_flink[u(m + nz)];
        while j < m {
            if min_colnz == -1 {
                min_colnz = nz;
            }
            let cmx = probe.colmax[u(j)];
            if cmx != 0.0 && cmx >= probe.abstol {
                let tol = probe.abstol.max(probe.reltol * cmx);
                for pos in u(probe.begin[u(j)])..u(probe.end[u(j)]) {
                    let x = probe.value[pos].abs();
                    if x == 0.0 || x < tol {
                        continue;
                    }
                    let i = probe.index[pos];
                    #[allow(clippy::unnecessary_cast)]
                    let nz2 = (probe.end[u(m + i)] - probe.begin[u(m + i)]) as i64;
                    let markowitz = (nz1 - 1) * (nz2 - 1);
                    if markowitz < cost {
                        cost = markowitz;
                        pivot_row = i;
                        pivot_col = j;
                        if probe.search_rows && cost <= (nz1 - 1) * (nz1 - 1) {
                            break 'search;
                        }
                    }
                }
                nsearch += 1;
                if nsearch >= probe.maxsearch {
                    break 'search;
                }
            }
            j = probe.colcount_flink[u(j)];
        }
        if !probe.search_rows {
            continue;
        }

        let mut i = probe.rowcount_flink[u(m + nz)];
        while i < m {
            if min_rownz == -1 {
                min_rownz = nz;
            }
            let next = probe.rowcount_flink[u(i)];
            let mut cheap = false;
            let mut found = false;
            for pos in u(probe.begin[u(m + i)])..u(probe.end[u(m + i)]) {
                let j = probe.index[pos];
                #[allow(clippy::unnecessary_cast)]
                let nz2 = (probe.end[u(j)] - probe.begin[u(j)]) as i64;
                let markowitz = (nz1 - 1) * (nz2 - 1);
                if markowitz >= cost {
                    continue;
                }
                cheap = true;
                let cmx = probe.colmax[u(j)];
                if cmx == 0.0 || cmx < probe.abstol {
                    continue;
                }
                let mut where_ = u(probe.begin[u(j)]);
                while probe.index[where_] != i {
                    where_ += 1;
                    debug_assert!(where_ < u(probe.end[u(j)]));
                }
                let x = probe.value[where_].abs();
                if x >= probe.abstol && x >= probe.reltol * cmx {
                    found = true;
                    cost = markowitz;
                    pivot_row = i;
                    pivot_col = j;
                    if cost <= nz1 * (nz1 - 1) {
                        break 'search;
                    }
                }
            }
            if cheap && !found {
                lu_list_move(
                    i,
                    m + 1,
                    probe.rowcount_flink,
                    probe.rowcount_blink,
                    m,
                    None,
                );
            } else {
                nsearch += 1;
                if nsearch >= probe.maxsearch {
                    break 'search;
                }
            }
            i = next;
        }
    }

    probe.nsearch_pivot += nsearch;
    if min_colnz >= 0 {
        probe.min_colnz = min_colnz;
    }
    if min_rownz >= 0 {
        probe.min_rownz = min_rownz;
    }
    (pivot_row, pivot_col)
}
