//! Port of `highs/util/HighsMemoryAllocation.h`: resizing that reports
//! allocation failure instead of aborting (`std::bad_alloc` in C++).

use crate::util::highs_int::HighsInt;

fn report(what: &str) {
    println!("HighsMemoryAllocation::{what} fails with std::bad_alloc");
}

/// `okResize(vector, dimension, value)`.
pub fn ok_resize<T: Clone>(v: &mut Vec<T>, dimension: HighsInt, value: T) -> bool {
    let d = dimension as usize;
    if d > v.len() && v.try_reserve(d - v.len()).is_err() {
        report("okResize");
        return false;
    }
    v.resize(d, value);
    true
}

/// `okReserve(vector, dimension)`.
pub fn ok_reserve<T>(v: &mut Vec<T>, dimension: HighsInt) -> bool {
    let d = dimension as usize;
    if d > v.len() && v.try_reserve(d - v.len()).is_err() {
        report("okReserve");
        return false;
    }
    true
}

/// `okAssign(vector, dimension, value)`.
pub fn ok_assign<T: Clone>(v: &mut Vec<T>, dimension: HighsInt, value: T) -> bool {
    v.clear();
    ok_resize(v, dimension, value)
}
