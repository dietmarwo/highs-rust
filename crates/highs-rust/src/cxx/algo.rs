//! Standard algorithms whose element order HiGHS can observe, with the
//! behaviour of the reference standard library (libstdc++). Each is written
//! from the algorithm's behaviour and checked against the compiled
//! reference; no libstdc++ source was translated (rule R6).

/// `std::partition(first, last, pred)` for bidirectional and random-access
/// iterators: elements satisfying `pred` move to the front by swapping the
/// first misplaced element from the left with the last misplaced element from
/// the right. Returns the partition point.
pub fn partition<T, P: FnMut(&T) -> bool>(v: &mut [T], mut pred: P) -> usize {
    let mut first = 0usize;
    let mut last = v.len();
    loop {
        loop {
            if first == last {
                return first;
            }
            if pred(&v[first]) {
                first += 1;
            } else {
                break;
            }
        }
        last -= 1;
        loop {
            if first == last {
                return first;
            }
            if !pred(&v[last]) {
                last -= 1;
            } else {
                break;
            }
        }
        v.swap(first, last);
        first += 1;
    }
}

/// `std::sort(first, last, comp)` as libstdc++ (GCC 13) behaves, written
/// from the algorithm's documented structure, not from its source (rule
/// R6): introsort with an insertion-sort threshold of 16 elements, a depth
/// limit of 2·⌊log₂ n⌋, the median of the second, middle and last elements
/// moved to the front as pivot, an unguarded Hoare partition, heap sort when
/// the depth limit is reached, and a final insertion sort (guarded on the
/// first 16 elements, unguarded after). Equal elements end up in the same
/// order as with the original, which matters wherever ties are later
/// distinguished (hazard H3).
pub fn std_sort<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut comp: F) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let depth_limit = 2 * (usize::BITS - 1 - n.leading_zeros()) as usize;
    introsort_loop(v, depth_limit, &mut comp);
    final_insertion_sort(v, &mut comp);
}

const SORT_THRESHOLD: usize = 16;

fn introsort_loop<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut depth_limit: usize, comp: &mut F) {
    let mut last = v.len();
    while last > SORT_THRESHOLD {
        if depth_limit == 0 {
            // `partial_sort(first, last, last)`: heap select over the whole
            // range (no elements beyond it), then sort the heap.
            crate::cxx::heap::make_heap(&mut v[..last], comp);
            crate::cxx::heap::sort_heap(&mut v[..last], comp);
            return;
        }
        depth_limit -= 1;
        let cut = partition_pivot(&mut v[..last], comp);
        introsort_loop(&mut v[cut..last], depth_limit, comp);
        last = cut;
    }
}

/// Median of `v[a]`, `v[b]`, `v[c]` swapped into `v[result]`.
fn move_median_to_first<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, comp: &mut F) {
    if comp(&v[a], &v[b]) {
        if comp(&v[b], &v[c]) {
            v.swap(result, b);
        } else if comp(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if comp(&v[a], &v[c]) {
        v.swap(result, a);
    } else if comp(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

fn partition_pivot<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) -> usize {
    let n = v.len();
    let mid = n / 2;
    move_median_to_first(v, 0, 1, mid, n - 1, comp);
    // Unguarded partition of [1, n) around the pivot at 0.
    let (mut first, mut last) = (1usize, n);
    loop {
        while comp(&v[first], &v[0]) {
            first += 1;
        }
        last -= 1;
        while comp(&v[0], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

/// Moves `v[i]` left past every element that compares greater (unguarded:
/// a smaller element is known to exist to the left).
fn unguarded_linear_insert<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut i: usize, comp: &mut F) {
    let val = v[i].clone();
    let mut next = i - 1;
    while comp(&val, &v[next]) {
        v[i] = v[next].clone();
        i = next;
        next -= 1;
    }
    v[i] = val;
}

fn insertion_sort<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    if v.is_empty() {
        return;
    }
    for i in 1..v.len() {
        if comp(&v[i], &v[0]) {
            let val = v[i].clone();
            for k in (0..i).rev() {
                v[k + 1] = v[k].clone();
            }
            v[0] = val;
        } else {
            unguarded_linear_insert(v, i, comp);
        }
    }
}

fn final_insertion_sort<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], comp: &mut F) {
    if v.len() > SORT_THRESHOLD {
        insertion_sort(&mut v[..SORT_THRESHOLD], comp);
        for i in SORT_THRESHOLD..v.len() {
            unguarded_linear_insert(v, i, comp);
        }
    } else {
        insertion_sort(v, comp);
    }
}

/// `std::nth_element(first, nth, last, comp)` as libstdc++ (GCC 13)
/// behaves, written from the algorithm's documented structure (rule R6):
/// introselect with a depth limit of 2·⌊log₂ n⌋; while more than three
/// elements remain, the range is partitioned as in [`std_sort`] (median of
/// the second, middle and last elements moved to the front, unguarded
/// partition) and narrowed to the part holding `nth`; when the depth limit
/// is reached, a heap selection of the `nth - first + 1` smallest elements
/// puts the largest of them at `nth`; a final insertion sort orders what is
/// left. The value at `nth` is the same with any algorithm; the order of
/// the other elements is libstdc++'s.
pub fn nth_element<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], nth: usize, mut comp: F) {
    let n = v.len();
    if n == 0 || nth >= n {
        return;
    }
    let mut depth_limit = 2 * (usize::BITS - 1 - n.leading_zeros()) as usize;
    let (mut first, mut last) = (0usize, n);
    while last - first > 3 {
        if depth_limit == 0 {
            heap_select(&mut v[first..last], nth - first + 1, &mut comp);
            v.swap(first, nth);
            return;
        }
        depth_limit -= 1;
        let cut = first + partition_pivot(&mut v[first..last], &mut comp);
        if cut <= nth {
            first = cut;
        } else {
            last = cut;
        }
    }
    insertion_sort(&mut v[first..last], &mut comp);
}

/// The `middle` smallest elements of `v` into a max-heap at its front.
fn heap_select<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], middle: usize, comp: &mut F) {
    crate::cxx::heap::make_heap(&mut v[..middle], comp);
    for i in middle..v.len() {
        if comp(&v[i], &v[0]) {
            crate::cxx::heap::pop_heap_to(v, middle, i, comp);
        }
    }
}
