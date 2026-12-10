//! Port of `highs/ipm/basiclu/lu_list.h`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.
//!
//! The first `nelem` entries are elements and the trailing entries are list
//! heads. A detached element points to itself in both directions.

use super::{u, LuInt};

pub fn lu_list_init(
    flink: &mut [LuInt],
    blink: &mut [LuInt],
    nelem: LuInt,
    nlist: LuInt,
    min_list: Option<&mut LuInt>,
) {
    for i in 0..nelem + nlist {
        flink[u(i)] = i;
        blink[u(i)] = i;
    }
    if let Some(min_list) = min_list {
        *min_list = 1.max(nlist);
    }
}

pub fn lu_list_add(
    elem: LuInt,
    list: LuInt,
    flink: &mut [LuInt],
    blink: &mut [LuInt],
    nelem: LuInt,
    min_list: Option<&mut LuInt>,
) {
    debug_assert_eq!(flink[u(elem)], elem);
    debug_assert_eq!(blink[u(elem)], elem);
    let head = nelem + list;
    let tail = blink[u(head)];
    blink[u(head)] = elem;
    blink[u(elem)] = tail;
    flink[u(tail)] = elem;
    flink[u(elem)] = head;
    if let Some(min_list) = min_list {
        if list > 0 && list < *min_list {
            *min_list = list;
        }
    }
}

pub fn lu_list_remove(flink: &mut [LuInt], blink: &mut [LuInt], elem: LuInt) {
    flink[u(blink[u(elem)])] = flink[u(elem)];
    blink[u(flink[u(elem)])] = blink[u(elem)];
    flink[u(elem)] = elem;
    blink[u(elem)] = elem;
}

pub fn lu_list_move(
    elem: LuInt,
    list: LuInt,
    flink: &mut [LuInt],
    blink: &mut [LuInt],
    nelem: LuInt,
    min_list: Option<&mut LuInt>,
) {
    lu_list_remove(flink, blink, elem);
    lu_list_add(elem, list, flink, blink, nelem, min_list);
}

pub fn lu_list_swap(flink: &mut [LuInt], blink: &mut [LuInt], e1: LuInt, e2: LuInt) {
    let e1next = flink[u(e1)];
    let e2next = flink[u(e2)];
    let e1prev = blink[u(e1)];
    let e2prev = blink[u(e2)];
    debug_assert_ne!(e1next, e1);
    debug_assert_ne!(e2next, e2);

    if e1next == e2 {
        flink[u(e2)] = e1;
        blink[u(e1)] = e2;
        flink[u(e1prev)] = e2;
        blink[u(e2)] = e1prev;
        flink[u(e1)] = e2next;
        blink[u(e2next)] = e1;
    } else if e2next == e1 {
        flink[u(e1)] = e2;
        blink[u(e2)] = e1;
        flink[u(e2)] = e1next;
        blink[u(e1next)] = e2;
        flink[u(e2prev)] = e1;
        blink[u(e1)] = e2prev;
    } else {
        flink[u(e2)] = e1next;
        blink[u(e1next)] = e2;
        flink[u(e2prev)] = e1;
        blink[u(e1)] = e2prev;
        flink[u(e1prev)] = e2;
        blink[u(e2)] = e1prev;
        flink[u(e1)] = e2next;
        blink[u(e2next)] = e1;
    }
}
