//! Port of `highs/ipm/basiclu/lu_garbage_perm.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::{u, LuInt};

/// The two pivot arrays can contain superseded entries after an update.
/// The last entry for a column gives its current row and pivot position.
pub struct PivotHistory<'a> {
    pub col: &'a mut [LuInt],
    pub row: &'a mut [LuInt],
    pub marked: &'a mut [LuInt],
    pub len: LuInt,
    pub marker: LuInt,
}

pub fn lu_garbage_perm(m: LuInt, history: &mut PivotHistory<'_>) {
    let pivotlen = history.len;
    if pivotlen > m {
        history.marker += 1;
        let marker = history.marker;
        let mut put = pivotlen;
        for get in (0..pivotlen).rev() {
            let j = history.col[u(get)];
            if history.marked[u(j)] != marker {
                history.marked[u(j)] = marker;
                put -= 1;
                history.col[u(put)] = j;
                history.row[u(put)] = history.row[u(get)];
            }
        }
        debug_assert_eq!(put + m, pivotlen);
        history.col.copy_within(u(put)..u(put + m), 0);
        history.row.copy_within(u(put)..u(put + m), 0);
        history.len = m;
    }
}
