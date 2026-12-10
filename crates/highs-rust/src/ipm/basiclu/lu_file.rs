//! Port of `highs/ipm/basiclu/lu_file.{h,c}`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.
//!
//! Line ranges are contiguous. The linked list gives their physical order,
//! and permits spare space between adjacent lines. The final range stores
//! used space and total capacity.

use crate::cxx::cast::f64_to_highs_int;

use super::{lu_list::lu_list_move, u, LuInt};

pub fn lu_file_empty(
    nlines: LuInt,
    begin: &mut [LuInt],
    end: &mut [LuInt],
    next: &mut [LuInt],
    prev: &mut [LuInt],
    fmem: LuInt,
) {
    begin[u(nlines)] = 0;
    end[u(nlines)] = fmem;
    begin[..u(nlines)].fill(0);
    end[..u(nlines)].fill(0);
    for i in 0..nlines {
        next[u(i)] = i + 1;
        prev[u(i + 1)] = i;
    }
    next[u(nlines)] = 0;
    prev[0] = nlines;
}

#[allow(clippy::too_many_arguments)]
pub fn lu_file_reappend(
    line: LuInt,
    nlines: LuInt,
    begin: &mut [LuInt],
    end: &mut [LuInt],
    next: &mut [LuInt],
    prev: &mut [LuInt],
    index: &mut [LuInt],
    value: &mut [f64],
    extra_space: LuInt,
) {
    let fmem = end[u(nlines)];
    let mut used = begin[u(nlines)];
    let ibeg = begin[u(line)];
    let iend = end[u(line)];
    begin[u(line)] = used;
    debug_assert!(iend - ibeg <= fmem - used);
    for pos in ibeg..iend {
        index[u(used)] = index[u(pos)];
        value[u(used)] = value[u(pos)];
        used += 1;
    }
    end[u(line)] = used;
    debug_assert!(fmem - used >= extra_space);
    begin[u(nlines)] = used + extra_space;
    lu_list_move(line, 0, next, prev, nlines, None);
}

#[allow(clippy::too_many_arguments)]
pub fn lu_file_compress(
    nlines: LuInt,
    begin: &mut [LuInt],
    end: &mut [LuInt],
    next: &[LuInt],
    index: &mut [LuInt],
    value: &mut [f64],
    stretch: f64,
    pad: LuInt,
) -> LuInt {
    let mut used = 0;
    let mut extra_space = 0;
    let mut nz = 0;
    let mut i = next[u(nlines)];
    while i < nlines {
        let ibeg = begin[u(i)];
        let iend = end[u(i)];
        debug_assert!(ibeg >= used);
        used = (used + extra_space).min(ibeg);
        begin[u(i)] = used;
        for pos in ibeg..iend {
            index[u(used)] = index[u(pos)];
            value[u(used)] = value[u(pos)];
            used += 1;
        }
        end[u(i)] = used;
        extra_space = f64_to_highs_int(stretch * (iend - ibeg) as f64 + pad as f64);
        nz += iend - ibeg;
        i = next[u(i)];
    }
    debug_assert!(used <= begin[u(nlines)]);
    begin[u(nlines)] = (used + extra_space).min(begin[u(nlines)]);
    nz
}

pub fn lu_file_diff(
    nrow: LuInt,
    begin_row: &[LuInt],
    end_row: &[LuInt],
    begin_col: &[LuInt],
    end_col: &[LuInt],
    index: &[LuInt],
    value: Option<&[f64]>,
) -> LuInt {
    let mut ndiff = 0;
    for i in 0..nrow {
        for pos in begin_row[u(i)]..end_row[u(i)] {
            let j = index[u(pos)];
            let mut slot = begin_col[u(j)];
            while slot < end_col[u(j)] && index[u(slot)] != i {
                slot += 1;
            }
            if slot == end_col[u(j)] || value.is_some_and(|x| x[u(pos)] != x[u(slot)]) {
                ndiff += 1;
            }
        }
    }
    ndiff
}
