//! Port of `highs/ipm/basiclu/lu_pivot.c` (MIT).
//! Copyright (C) 2016-2019 ERGO-Code.

use crate::cxx::cast::f64_to_highs_int;

use super::lu_file::{lu_file_compress, lu_file_reappend};
use super::lu_list::{lu_list_move, lu_list_remove};
use super::lu_setup_bump::{BumpFile, CountLists};
use super::lu_singletons::SingletonFactors;
use super::{u, LuInt};

const MAXROW_SMALL: LuInt = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PivotStats {
    pub min_colnz: LuInt,
    pub min_rownz: LuInt,
    pub nsearch_pivot: LuInt,
    pub nexpand: LuInt,
    pub ngarbage: LuInt,
    pub factor_flops: LuInt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PivotStatus {
    Ok,
    Reallocate { l: LuInt, u: LuInt, w: LuInt },
}

pub struct PivotOptions {
    pub abstol: f64,
    pub droptol: f64,
    pub pad: LuInt,
    pub stretch: f64,
}

pub struct PivotWorkspace<'a> {
    pub marked: &'a mut [LuInt],
    pub work: &'a mut [f64],
    pub cancelled: &'a mut [u64],
}

pub struct Elimination<'a, 'b> {
    pub factors: &'a mut SingletonFactors<'b>,
    pub file: &'a mut BumpFile<'b>,
    pub col: &'a mut CountLists<'b>,
    pub row: &'a mut CountLists<'b>,
    pub workspace: &'a mut PivotWorkspace<'b>,
    pub options: &'a PivotOptions,
    pub stats: &'a mut PivotStats,
}

pub fn lu_pivot(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    let m = state.factors.pinv.len();
    let row = m + u(pivot_row);
    let col = u(pivot_col);
    let nz_col = state.file.end[col] - state.file.begin[col];
    let nz_row = state.file.end[row] - state.file.begin[row];
    debug_assert!(nz_col >= 1 && nz_row >= 1);

    let l = nz_col - (state.factors.l_index.len() as LuInt - state.factors.l_begin_p[u(rank)]);
    let u_needed =
        nz_row - 1 - (state.factors.u_index.len() as LuInt - state.factors.u_begin[u(rank)]);
    if l > 0 || u_needed > 0 {
        return PivotStatus::Reallocate {
            l: l.max(0),
            u: u_needed.max(0),
            w: 0,
        };
    }

    let status = if nz_row == 1 {
        lu_pivot_singleton_row(state, rank, pivot_row, pivot_col)
    } else if nz_col == 1 {
        lu_pivot_singleton_col(state, rank, pivot_row, pivot_col)
    } else if nz_col == 2 {
        lu_pivot_doubleton_col(state, rank, pivot_row, pivot_col)
    } else if nz_col - 1 <= MAXROW_SMALL {
        lu_pivot_small(state, rank, pivot_row, pivot_col)
    } else {
        lu_pivot_any(state, rank, pivot_row, pivot_col)
    };

    if status == PivotStatus::Ok {
        for pos in u(state.factors.u_begin[u(rank)])..u(state.factors.u_begin[u(rank + 1)]) {
            let j = state.factors.u_index[pos];
            debug_assert_ne!(j, pivot_col);
            let colmax = state.factors.col_pivot[u(j)];
            if colmax == 0.0 || colmax < state.options.abstol {
                lu_remove_col(state, j);
            }
        }
    }

    state.stats.factor_flops += (nz_col - 1) * (nz_row - 1);
    status
}

fn lu_pivot_any(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    lu_pivot_fill::<false>(state, rank, pivot_row, pivot_col)
}

fn lu_pivot_small(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    lu_pivot_fill::<true>(state, rank, pivot_row, pivot_col)
}

/// The two reference kernels pack and update identically. The small pivot
/// removes cancelled entries and records their pattern in a column bit mask.
fn lu_pivot_fill<const SMALL: bool>(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    let m = state.factors.pinv.len() as LuInt;
    let rank = u(rank);
    let col = u(pivot_col);
    let row = u(m + pivot_row);
    let pad = state.options.pad;
    let stretch = state.options.stretch;
    let droptol = state.options.droptol;
    let file = &mut *state.file;
    let mut cbeg = u(file.begin[col]);
    let mut cend = u(file.end[col]);
    let mut rbeg = u(file.begin[row]);
    let mut rend = u(file.end[row]);
    let cnz1 = (cend - cbeg - 1) as LuInt;
    let rnz1 = (rend - rbeg - 1) as LuInt;

    // The pivot entries move before a possible return for reallocation.
    let mut grow = 0;
    let mut where_ = None;
    for pos in cbeg..cend {
        let i = file.index[pos];
        if i == pivot_row {
            where_ = Some(pos);
        } else {
            let nz = file.end[u(m + i)] - file.begin[u(m + i)] + rnz1;
            grow = f64_to_highs_int(grow as f64 + (nz as f64 + stretch * nz as f64 + pad as f64));
        }
    }
    let where_ = where_.expect("pivot row in column file");
    file.index.swap(cbeg, where_);
    file.value.swap(cbeg, where_);
    let pivot = file.value[cbeg];
    debug_assert_ne!(pivot, 0.0);

    let mut where_ = None;
    for pos in rbeg..rend {
        let j = file.index[pos];
        if j == pivot_col {
            where_ = Some(pos);
        } else {
            let nz = file.end[u(j)] - file.begin[u(j)] + cnz1;
            grow = f64_to_highs_int(grow as f64 + (nz as f64 + stretch * nz as f64 + pad as f64));
        }
    }
    file.index
        .swap(rbeg, where_.expect("pivot column in row file"));
    let room = ensure_room(state.stats, file, 2 * m, grow, stretch, pad);
    if room < grow {
        return PivotStatus::Reallocate {
            l: 0,
            u: 0,
            w: grow - room,
        };
    }
    cbeg = u(file.begin[col]);
    cend = u(file.end[col]);
    rbeg = u(file.begin[row]);
    rend = u(file.end[row]);

    let factors = &mut *state.factors;
    let marked = &mut *state.workspace.marked;
    let work = &mut *state.workspace.work;
    let cancelled = &mut *state.workspace.cancelled;
    let mut uput = u(factors.u_begin[rank]);
    for pos in cbeg + 1..cend {
        marked[u(file.index[pos])] = (pos - cbeg) as LuInt;
    }
    for (col_number, rpos) in (rbeg + 1..rend).enumerate() {
        let j = u(file.index[rpos]);
        let pos1 = u(file.begin[j]);
        let mut put = pos1;
        let mut cmx = 0.0;
        let mut where_ = None;
        for pos in pos1..u(file.end[j]) {
            let i = file.index[pos];
            let position = marked[u(i)];
            if position > 0 {
                work[u(position)] = file.value[pos];
            } else {
                if i == pivot_row {
                    where_ = Some(put);
                } else if file.value[pos].abs() > cmx {
                    cmx = file.value[pos].abs();
                }
                file.index[put] = i;
                file.value[put] = file.value[pos];
                put += 1;
            }
        }
        let where_ = where_.expect("entry of pivot row");
        file.end[j] = put as LuInt;
        file.index.swap(pos1, where_);
        file.value.swap(pos1, where_);
        let xrj = file.value[pos1];

        put = expand_line(state.stats, file, 2 * m, j, cnz1, stretch, pad);
        let a = xrj / pivot;
        for pos in 1..=u(cnz1) {
            work[pos] -= a * file.value[cbeg + pos];
        }
        let mut mask = 0;
        for pos in 1..=u(cnz1) {
            let x = work[pos].abs();
            if !SMALL || x > droptol {
                file.index[put] = file.index[cbeg + pos];
                file.value[put] = work[pos];
                put += 1;
                if x > cmx {
                    cmx = x;
                }
            } else {
                mask |= 1_u64 << (pos - 1);
            }
            work[pos] = 0.0;
        }
        file.end[j] = put as LuInt;
        if SMALL {
            cancelled[col_number] = mask;
        }
        if xrj.abs() > droptol {
            factors.u_index[uput] = j as LuInt;
            factors.u_value[uput] = xrj;
            uput += 1;
        }
        file.begin[j] += 1;
        move_count(
            j as LuInt,
            j,
            m,
            file,
            state.col,
            &mut state.stats.min_colnz,
        );
        factors.col_pivot[j] = cmx;
    }
    for pos in cbeg + 1..cend {
        marked[u(file.index[pos])] = 0;
    }
    for rpos in rbeg..rend {
        marked[u(file.index[rpos])] = 1;
    }

    for pos in cbeg + 1..cend {
        let i = file.index[pos];
        let line = u(m + i);
        let mut put = u(file.begin[line]);
        for rpos in put..u(file.end[line]) {
            let j = file.index[rpos];
            if marked[u(j)] == 0 {
                file.index[put] = j;
                put += 1;
            }
        }
        file.end[line] = put as LuInt;
        put = expand_line(state.stats, file, 2 * m, line, rnz1, stretch, pad);
        for (col_number, rpos) in (rbeg + 1..rend).enumerate() {
            if !SMALL || cancelled[col_number] & (1_u64 << (pos - cbeg - 1)) == 0 {
                file.index[put] = file.index[rpos];
                put += 1;
            }
        }
        file.end[line] = put as LuInt;
        move_count(i, line, m, file, state.row, &mut state.stats.min_rownz);
    }
    for rpos in rbeg..rend {
        marked[u(file.index[rpos])] = 0;
    }

    store_l_column(factors, rank, file, cbeg + 1..cend, pivot, droptol, None);
    factors.u_begin[rank + 1] = uput as LuInt;
    finish_pivot(state, pivot_row, pivot_col, pivot);
    PivotStatus::Ok
}

fn lu_pivot_singleton_row(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    let col = u(pivot_col);
    let m = state.factors.pinv.len() as LuInt;
    let rank = u(rank);
    let file = &mut *state.file;
    let range = u(file.begin[col])..u(file.end[col]);
    let where_ = find_entry(file, col, pivot_row);
    let pivot = file.value[where_];
    let factors = &mut *state.factors;
    store_l_column(
        factors,
        rank,
        file,
        range.clone(),
        pivot,
        state.options.droptol,
        Some(where_),
    );
    factors.u_begin[rank + 1] = factors.u_begin[rank];
    for pos in range {
        let i = file.index[pos];
        if i != pivot_row {
            let line = u(m + i);
            let pos = find_entry(file, line, pivot_col);
            remove_entry(file, line, pos, false);
            move_count(i, line, m, file, state.row, &mut state.stats.min_rownz);
        }
    }
    finish_pivot(state, pivot_row, pivot_col, pivot);
    PivotStatus::Ok
}

fn lu_pivot_singleton_col(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    let m = state.factors.pinv.len() as LuInt;
    let rank = u(rank);
    let file = &mut *state.file;
    let factors = &mut *state.factors;
    let pivot = file.value[u(file.begin[u(pivot_col)])];
    let row = u(m + pivot_row);
    let mut put = u(factors.u_begin[rank]);
    for rpos in u(file.begin[row])..u(file.end[row]) {
        let j = file.index[rpos];
        if j == pivot_col {
            continue;
        }
        let mut where_ = None;
        let mut cmx = 0.0;
        let mut xrj = 0.0;
        for pos in u(file.begin[u(j)])..u(file.end[u(j)]) {
            if file.index[pos] == pivot_row {
                where_ = Some(pos);
                xrj = file.value[pos];
            } else if file.value[pos].abs() > cmx {
                cmx = file.value[pos].abs();
            }
        }
        if xrj.abs() > state.options.droptol {
            factors.u_index[put] = j;
            factors.u_value[put] = xrj;
            put += 1;
        }
        remove_entry(file, u(j), where_.expect("entry of pivot row"), true);
        move_count(j, u(j), m, file, state.col, &mut state.stats.min_colnz);
        factors.col_pivot[u(j)] = cmx;
    }
    factors.u_begin[rank + 1] = put as LuInt;
    put = u(factors.l_begin_p[rank]);
    factors.l_index[put] = -1;
    factors.l_begin_p[rank + 1] = put as LuInt + 1;
    finish_pivot(state, pivot_row, pivot_col, pivot);
    PivotStatus::Ok
}

fn lu_pivot_doubleton_col(
    state: &mut Elimination<'_, '_>,
    rank: LuInt,
    pivot_row: LuInt,
    pivot_col: LuInt,
) -> PivotStatus {
    let m = state.factors.pinv.len() as LuInt;
    let rank = u(rank);
    let file = &mut *state.file;
    let col = u(pivot_col);
    let row = u(m + pivot_row);
    let pad = state.options.pad;
    let stretch = state.options.stretch;
    let droptol = state.options.droptol;

    let cbeg = u(file.begin[col]);
    if file.index[cbeg] != pivot_row {
        file.index.swap(cbeg, cbeg + 1);
        file.value.swap(cbeg, cbeg + 1);
    }
    debug_assert_eq!(file.index[cbeg], pivot_row);
    let pivot = file.value[cbeg];
    let other_row = file.index[cbeg + 1];
    let other_value = file.value[cbeg + 1];
    let other_line = u(m + other_row);
    let where_ = find_entry(file, row, pivot_col);
    file.index.swap(u(file.begin[row]), where_);

    let rnz1 = file.end[row] - file.begin[row] - 1;
    let upper_nz = file.end[other_line] - file.begin[other_line] + rnz1;
    let grow = f64_to_highs_int(upper_nz as f64 + stretch * upper_nz as f64 + pad as f64);
    let room = ensure_room(state.stats, file, 2 * m, grow, stretch, pad);
    if room < grow {
        return PivotStatus::Reallocate {
            l: 0,
            u: 0,
            w: grow - room,
        };
    }

    let rbeg = u(file.begin[row]);
    let factors = &mut *state.factors;
    let marked = &mut *state.workspace.marked;
    let mut uput = u(factors.u_begin[rank]);
    let mut put = rbeg + 1;
    let mut ncancelled = 0;
    for rpos in rbeg + 1..u(file.end[row]) {
        let j = u(file.index[rpos]);
        let mut cmx = 0.0;
        let mut where_pivot = None;
        let mut where_other = None;
        for pos in u(file.begin[j])..u(file.end[j]) {
            let i = file.index[pos];
            if i == pivot_row {
                where_pivot = Some(pos);
            } else if i == other_row {
                where_other = Some(pos);
            } else if file.value[pos].abs() > cmx {
                cmx = file.value[pos].abs();
            }
        }
        let where_pivot = where_pivot.expect("entry of pivot row");
        let xrj = file.value[where_pivot];
        if xrj.abs() > droptol {
            factors.u_index[uput] = j as LuInt;
            factors.u_value[uput] = xrj;
            uput += 1;
        }
        if let Some(mut where_other) = where_other {
            remove_entry(file, j, where_pivot, true);
            if where_other == u(file.end[j]) {
                where_other = where_pivot;
            }
            file.value[where_other] -= xrj * (other_value / pivot);
            let x = file.value[where_other].abs();
            if x <= droptol {
                remove_entry(file, j, where_other, true);
                marked[j] = 1;
                ncancelled += 1;
            } else if x > cmx {
                cmx = x;
            }
            move_count(
                j as LuInt,
                j,
                m,
                file,
                state.col,
                &mut state.stats.min_colnz,
            );
        } else {
            let x = -xrj * (other_value / pivot);
            let xabs = x.abs();
            if xabs > droptol {
                file.index[where_pivot] = other_row;
                file.value[where_pivot] = x;
                file.index[put] = j as LuInt;
                put += 1;
                if xabs > cmx {
                    cmx = xabs;
                }
            } else {
                remove_entry(file, j, where_pivot, true);
                move_count(
                    j as LuInt,
                    j,
                    m,
                    file,
                    state.col,
                    &mut state.stats.min_colnz,
                );
            }
        }
        factors.col_pivot[j] = cmx;
    }
    let rend = put;
    factors.u_begin[rank + 1] = uput as LuInt;

    if ncancelled != 0 {
        marked[col] = 1;
        put = u(file.begin[other_line]);
        let end = u(file.end[other_line]);
        for pos in put..end {
            let j = file.index[pos];
            if marked[u(j)] != 0 {
                marked[u(j)] = 0;
            } else {
                file.index[put] = j;
                put += 1;
            }
        }
        debug_assert_eq!(end - put, ncancelled + 1);
        file.end[other_line] = put as LuInt;
    } else {
        let pos = find_entry(file, other_line, pivot_col);
        remove_entry(file, other_line, pos, false);
    }

    let nfill = (rend - (rbeg + 1)) as LuInt;
    put = expand_line(state.stats, file, 2 * m, other_line, nfill, stretch, pad);
    for pos in rbeg + 1..rend {
        file.index[put] = file.index[pos];
        put += 1;
    }
    file.end[other_line] = put as LuInt;
    move_count(
        other_row,
        other_line,
        m,
        file,
        state.row,
        &mut state.stats.min_rownz,
    );

    put = u(factors.l_begin_p[rank]);
    let x = other_value / pivot;
    if x.abs() > droptol {
        factors.l_index[put] = other_row;
        factors.l_value[put] = x;
        put += 1;
    }
    factors.l_index[put] = -1;
    factors.l_begin_p[rank + 1] = put as LuInt + 1;
    finish_pivot(state, pivot_row, pivot_col, pivot);
    PivotStatus::Ok
}

fn lu_remove_col(state: &mut Elimination<'_, '_>, j: LuInt) {
    let file = &mut *state.file;
    let m = state.factors.pinv.len() as LuInt;
    for pos in u(file.begin[u(j)])..u(file.end[u(j)]) {
        let i = file.index[pos];
        let line = u(m + i);
        let pos = find_entry(file, line, j);
        remove_entry(file, line, pos, false);
        move_count(i, line, m, file, state.row, &mut state.stats.min_rownz);
    }
    state.factors.col_pivot[u(j)] = 0.0;
    file.end[u(j)] = file.begin[u(j)];
    move_count(j, u(j), m, file, state.col, &mut state.stats.min_colnz);
}

fn ensure_room(
    stats: &mut PivotStats,
    file: &mut BumpFile<'_>,
    nlines: LuInt,
    need: LuInt,
    stretch: f64,
    pad: LuInt,
) -> LuInt {
    let sentinel = u(nlines);
    let room = file.end[sentinel] - file.begin[sentinel];
    if need <= room {
        return room;
    }
    lu_file_compress(
        nlines, file.begin, file.end, file.flink, file.index, file.value, stretch, pad,
    );
    stats.ngarbage += 1;
    file.end[sentinel] - file.begin[sentinel]
}

fn expand_line(
    stats: &mut PivotStats,
    file: &mut BumpFile<'_>,
    nlines: LuInt,
    line: usize,
    fill: LuInt,
    stretch: f64,
    pad: LuInt,
) -> usize {
    let end = file.end[line];
    let room = file.begin[u(file.flink[line])] - end;
    if fill <= room {
        return u(end);
    }
    let nz = end - file.begin[line];
    let space = f64_to_highs_int(fill as f64 + stretch * (nz + fill) as f64 + pad as f64);
    lu_file_reappend(
        line as LuInt,
        nlines,
        file.begin,
        file.end,
        file.flink,
        file.blink,
        file.index,
        file.value,
        space,
    );
    stats.nexpand += 1;
    u(file.end[line])
}

fn move_count(
    element: LuInt,
    line: usize,
    m: LuInt,
    file: &BumpFile<'_>,
    lists: &mut CountLists<'_>,
    min_nz: &mut LuInt,
) {
    let nz = file.end[line] - file.begin[line];
    lu_list_move(element, nz, lists.flink, lists.blink, m, Some(min_nz));
}

fn find_entry(file: &BumpFile<'_>, line: usize, entry: LuInt) -> usize {
    let start = u(file.begin[line]);
    let end = u(file.end[line]);
    start
        + file.index[start..end]
            .iter()
            .position(|&i| i == entry)
            .expect("structural entry")
}

fn remove_entry(file: &mut BumpFile<'_>, line: usize, position: usize, numerical: bool) {
    file.end[line] -= 1;
    let end = u(file.end[line]);
    file.index[position] = file.index[end];
    if numerical {
        file.value[position] = file.value[end];
    }
}

fn store_l_column(
    factors: &mut SingletonFactors<'_>,
    rank: usize,
    file: &BumpFile<'_>,
    range: std::ops::Range<usize>,
    pivot: f64,
    droptol: f64,
    skip: Option<usize>,
) {
    let mut put = u(factors.l_begin_p[rank]);
    for pos in range {
        let x = file.value[pos] / pivot;
        if skip != Some(pos) && x.abs() > droptol {
            factors.l_index[put] = file.index[pos];
            factors.l_value[put] = x;
            put += 1;
        }
    }
    factors.l_index[put] = -1;
    factors.l_begin_p[rank + 1] = put as LuInt + 1;
}

fn finish_pivot(state: &mut Elimination<'_, '_>, pivot_row: LuInt, pivot_col: LuInt, pivot: f64) {
    let m = state.factors.pinv.len();
    let row = m + u(pivot_row);
    let col = u(pivot_col);
    state.factors.col_pivot[col] = pivot;
    state.file.end[col] = state.file.begin[col];
    state.file.end[row] = state.file.begin[row];
    lu_list_remove(state.col.flink, state.col.blink, pivot_col);
    lu_list_remove(state.row.flink, state.row.blink, pivot_row);
}
