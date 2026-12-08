//! Binary heap algorithms with the element order of the reference standard
//! library (`std::make_heap`, `std::push_heap`, `std::pop_heap`,
//! `std::sort_heap` in libstdc++).
//!
//! The C++ standard fixes only the heap property, not where equal elements
//! end up. HiGHS's results can depend on that (pdqsort falls back to these
//! routines, and `std::priority_queue` uses them), so the port needs the same
//! placement. This module is written from the behaviour of the algorithm used
//! by the reference: a hole moves from the root to a leaf along the larger
//! child (preferring the right child unless the left one is larger), then the
//! saved element moves up. It is checked against the compiled reference; no
//! libstdc++ source was translated.
//!
//! `comp(a, b)` is "a is less than b"; the heaps are max-heaps.

/// Moves the hole at `hole` down to a leaf, then places `value` by moving it
/// up no further than `top`.
fn adjust_heap<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut hole: usize, len: usize, value: T, comp: &mut F) {
    let top = hole;
    let mut child = hole;
    while len >= 1 && child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if comp(&v[child], &v[child - 1]) {
            child -= 1;
        }
        v[hole] = v[child].clone();
        hole = child;
    }
    if len >= 2 && (len & 1) == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        v[hole] = v[child - 1].clone();
        hole = child - 1;
    }
    push_hole(v, hole, top, value, comp);
}

/// Moves `value` up from `hole` while its parent compares less, stopping at
/// `top`.
fn push_hole<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut hole: usize, top: usize, value: T, comp: &mut F) {
    while hole > top {
        let parent = (hole - 1) / 2;
        if !comp(&v[parent], &value) {
            break;
        }
        v[hole] = v[parent].clone();
        hole = parent;
    }
    v[hole] = value;
}

/// `std::make_heap(first, last, comp)`.
pub fn make_heap<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    let len = v.len();
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[parent].clone();
        adjust_heap(v, parent, len, value, comp);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// `std::push_heap(first, last, comp)`: the last element joins the heap.
pub fn push_heap<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    let len = v.len();
    if len < 2 {
        return;
    }
    let value = v[len - 1].clone();
    push_hole(v, len - 1, 0, value, comp);
}

/// `std::pop_heap(first, last, comp)`: the largest element moves to the end.
pub fn pop_heap<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    let len = v.len();
    if len > 1 {
        let last = len - 1;
        let value = v[last].clone();
        v[last] = v[0].clone();
        adjust_heap(v, 0, last, value, comp);
    }
}

/// The heap `v[..heap_len]` gives its largest element to `v[result]`
/// (`result >= heap_len`), whose element joins the heap in its place: the
/// step of `std::nth_element`'s heap selection.
pub fn pop_heap_to<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], heap_len: usize, result: usize, comp: &mut F) {
    let value = v[result].clone();
    v[result] = v[0].clone();
    adjust_heap(v, 0, heap_len, value, comp);
}

/// `std::sort_heap(first, last, comp)`.
pub fn sort_heap<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    let mut len = v.len();
    while len > 1 {
        pop_heap(&mut v[..len], comp);
        len -= 1;
    }
}
