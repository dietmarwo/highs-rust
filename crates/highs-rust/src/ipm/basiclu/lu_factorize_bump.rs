//! Port of `highs/ipm/basiclu/lu_factorize_bump.c` (MIT).
//! Copyright (C) 2016-2019 ERGO-Code.

use super::lu_list::lu_list_remove;
use super::lu_markowitz::{lu_markowitz, Markowitz};
use super::lu_pivot::{lu_pivot, Elimination, PivotStatus};
use super::{u, LuInt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BumpState {
    pub rank: LuInt,
    pub rankdef: LuInt,
    pub pivot_row: LuInt,
    pub pivot_col: LuInt,
}

impl BumpState {
    pub fn new(rank: LuInt) -> Self {
        Self {
            rank,
            rankdef: 0,
            pivot_row: -1,
            pivot_col: -1,
        }
    }
}

pub struct SearchOptions {
    pub reltol: f64,
    pub maxsearch: LuInt,
    pub search_rows: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BumpStatus {
    Ok,
    Reallocate { l: LuInt, u: LuInt, w: LuInt },
    Timeout,
}

pub fn lu_factorize_bump(
    elimination: &mut Elimination<'_, '_>,
    state: &mut BumpState,
    search: &SearchOptions,
    mut timed_out: impl FnMut() -> bool,
) -> BumpStatus {
    let m = elimination.factors.pinv.len() as LuInt;
    while state.rank + state.rankdef < m {
        // A reallocation resumes the selected pivot before the next search.
        if state.pivot_col < 0 {
            let file = &*elimination.file;
            let mut probe = Markowitz {
                m,
                begin: file.begin,
                end: file.end,
                index: file.index,
                value: file.value,
                colcount_flink: elimination.col.flink,
                rowcount_flink: elimination.row.flink,
                rowcount_blink: elimination.row.blink,
                colmax: elimination.factors.col_pivot,
                abstol: elimination.options.abstol,
                reltol: search.reltol,
                maxsearch: search.maxsearch,
                search_rows: search.search_rows,
                min_colnz: elimination.stats.min_colnz,
                min_rownz: elimination.stats.min_rownz,
                nsearch_pivot: elimination.stats.nsearch_pivot,
            };
            (state.pivot_row, state.pivot_col) = lu_markowitz(&mut probe);
            elimination.stats.min_colnz = probe.min_colnz;
            elimination.stats.min_rownz = probe.min_rownz;
            elimination.stats.nsearch_pivot = probe.nsearch_pivot;
        }
        debug_assert!(state.pivot_col >= 0);
        if state.pivot_row < 0 {
            lu_list_remove(
                elimination.col.flink,
                elimination.col.blink,
                state.pivot_col,
            );
            state.pivot_col = -1;
            state.rankdef += 1;
        } else {
            debug_assert_eq!(elimination.factors.pinv[u(state.pivot_row)], -1);
            debug_assert_eq!(elimination.factors.qinv[u(state.pivot_col)], -1);
            if let PivotStatus::Reallocate { l, u, w } =
                lu_pivot(elimination, state.rank, state.pivot_row, state.pivot_col)
            {
                return BumpStatus::Reallocate { l, u, w };
            }
            elimination.factors.pinv[u(state.pivot_row)] = state.rank;
            elimination.factors.qinv[u(state.pivot_col)] = state.rank;
            state.pivot_col = -1;
            state.pivot_row = -1;
            state.rank += 1;
        }
        if (state.rank + state.rankdef) % 20 == 0 && timed_out() {
            return BumpStatus::Timeout;
        }
    }
    BumpStatus::Ok
}
