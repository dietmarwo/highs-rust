//! Port of `highs/util/HighsSort.h` and `HighsSort.cpp`: the heap sorts and
//! set helpers of HiGHS. The heaps are 1-based (`heap_v[1..=n]`); index 0 is
//! unused except as the "already a heap" flag of `addToDecreasingHeap`.
//!
//! `maxHeapify` loops forever on NaN, as the original does; NaN values are
//! outside the domain of these functions.

use crate::lp_data::hconst::{HighsVarType, K_HIGHS_I_INF, K_HIGHS_INF, K_HIGHS_TINY};
use crate::util::highs_int::HighsInt;

/// `addToDecreasingHeap(n, mx_n, heap_v, heap_ix, v, ix)`: keeps the `mx_n`
/// largest values in a min-heap.
pub fn add_to_decreasing_heap(
    n: &mut HighsInt,
    mx_n: HighsInt,
    heap_v: &mut [f64],
    heap_ix: &mut [HighsInt],
    v: f64,
    ix: HighsInt,
) {
    let mut cd_p: HighsInt;
    let mut pa_p: HighsInt;
    if *n < mx_n {
        // The heap is not full so put the new value at the bottom of the
        // heap and let it rise up to the correct level.
        *n += 1;
        cd_p = *n;
        pa_p = cd_p / 2;
        loop {
            if pa_p > 0 && v < heap_v[pa_p as usize] {
                heap_v[cd_p as usize] = heap_v[pa_p as usize];
                heap_ix[cd_p as usize] = heap_ix[pa_p as usize];
                cd_p = pa_p;
                pa_p /= 2;
                continue;
            }
            break;
        }
        heap_v[cd_p as usize] = v;
        heap_ix[cd_p as usize] = ix;
    } else if v > heap_v[1] {
        // The heap is full so replace the least value with the new value
        // and let it sink down to the correct level.
        pa_p = 1;
        cd_p = pa_p + pa_p;
        loop {
            if cd_p <= *n {
                if cd_p < *n && heap_v[cd_p as usize] > heap_v[(cd_p + 1) as usize] {
                    cd_p += 1;
                }
                if v > heap_v[cd_p as usize] {
                    heap_v[pa_p as usize] = heap_v[cd_p as usize];
                    heap_ix[pa_p as usize] = heap_ix[cd_p as usize];
                    pa_p = cd_p;
                    cd_p += cd_p;
                    continue;
                }
            }
            break;
        }
        heap_v[pa_p as usize] = v;
        heap_ix[pa_p as usize] = ix;
    }
    // Set heap_ix[0]=1 to indicate that the values form a heap.
    heap_ix[0] = 1;
}

/// `sortDecreasingHeap(n, heap_v, heap_ix)`: sorts into decreasing order.
pub fn sort_decreasing_heap(n: HighsInt, heap_v: &mut [f64], heap_ix: &mut [HighsInt]) {
    let mut fo_p: HighsInt;
    let mut srt_p: HighsInt;
    let mut cd_p: HighsInt;
    let mut pa_p: HighsInt;
    let mut ix: HighsInt;
    let mut v: f64;
    if n <= 1 {
        return;
    }
    if heap_ix[0] != 1 {
        // The data are assumed to be completely unordered: form a heap.
        fo_p = n / 2 + 1;
        srt_p = n;
    } else {
        // The data are assumed to form a heap.
        fo_p = 1;
        srt_p = n;
    }
    loop {
        if fo_p > 1 {
            fo_p -= 1;
            v = heap_v[fo_p as usize];
            ix = heap_ix[fo_p as usize];
        } else {
            v = heap_v[srt_p as usize];
            ix = heap_ix[srt_p as usize];
            heap_v[srt_p as usize] = heap_v[1];
            heap_ix[srt_p as usize] = heap_ix[1];
            srt_p -= 1;
            if srt_p == 1 {
                heap_v[1] = v;
                heap_ix[1] = ix;
                return;
            }
        }
        pa_p = fo_p;
        cd_p = fo_p + fo_p;
        loop {
            if cd_p <= srt_p {
                if cd_p < srt_p && heap_v[cd_p as usize] > heap_v[(cd_p + 1) as usize] {
                    cd_p += 1;
                }
                if v > heap_v[cd_p as usize] {
                    heap_v[pa_p as usize] = heap_v[cd_p as usize];
                    heap_ix[pa_p as usize] = heap_ix[cd_p as usize];
                    pa_p = cd_p;
                    cd_p += cd_p;
                    continue;
                }
            }
            break;
        }
        heap_v[pa_p as usize] = v;
        heap_ix[pa_p as usize] = ix;
    }
}

/// A value type sortable by the max-heap routines.
pub trait HeapValue: Copy + PartialOrd {}
impl HeapValue for HighsInt {}
impl HeapValue for f64 {}

/// `maxHeapify(heap_v, i, n)`.
pub fn max_heapify<T: HeapValue>(heap_v: &mut [T], i: HighsInt, n: HighsInt) {
    let temp_v = heap_v[i as usize];
    let mut j = 2 * i;
    while j <= n {
        if j < n && heap_v[(j + 1) as usize] > heap_v[j as usize] {
            j += 1;
        }
        if temp_v > heap_v[j as usize] {
            break;
        } else if temp_v <= heap_v[j as usize] {
            heap_v[(j / 2) as usize] = heap_v[j as usize];
            j *= 2;
        }
    }
    heap_v[(j / 2) as usize] = temp_v;
}

/// `maxHeapify(heap_v, heap_i, i, n)`.
pub fn max_heapify_ix<T: HeapValue>(heap_v: &mut [T], heap_i: &mut [HighsInt], i: HighsInt, n: HighsInt) {
    let temp_v = heap_v[i as usize];
    let temp_i = heap_i[i as usize];
    let mut j = 2 * i;
    while j <= n {
        if j < n && heap_v[(j + 1) as usize] > heap_v[j as usize] {
            j += 1;
        }
        if temp_v > heap_v[j as usize] {
            break;
        } else if temp_v <= heap_v[j as usize] {
            heap_v[(j / 2) as usize] = heap_v[j as usize];
            heap_i[(j / 2) as usize] = heap_i[j as usize];
            j *= 2;
        }
    }
    heap_v[(j / 2) as usize] = temp_v;
    heap_i[(j / 2) as usize] = temp_i;
}

/// `buildMaxheap(heap_v, n)`.
pub fn build_maxheap<T: HeapValue>(heap_v: &mut [T], n: HighsInt) {
    let mut i = n / 2;
    while i >= 1 {
        max_heapify(heap_v, i, n);
        i -= 1;
    }
}

/// `buildMaxheap(heap_v, heap_i, n)`.
pub fn build_maxheap_ix<T: HeapValue>(heap_v: &mut [T], heap_i: &mut [HighsInt], n: HighsInt) {
    let mut i = n / 2;
    while i >= 1 {
        max_heapify_ix(heap_v, heap_i, i, n);
        i -= 1;
    }
}

/// `maxHeapsort(heap_v, n)`: sorts a max-heap into increasing order.
pub fn max_heapsort_sorted<T: HeapValue>(heap_v: &mut [T], n: HighsInt) {
    let mut i = n;
    while i >= 2 {
        heap_v.swap(i as usize, 1);
        max_heapify(heap_v, 1, i - 1);
        i -= 1;
    }
}

/// `maxHeapsort(heap_v, heap_i, n)`.
pub fn max_heapsort_sorted_ix<T: HeapValue>(heap_v: &mut [T], heap_i: &mut [HighsInt], n: HighsInt) {
    let mut i = n;
    while i >= 2 {
        heap_v.swap(i as usize, 1);
        heap_i.swap(i as usize, 1);
        max_heapify_ix(heap_v, heap_i, 1, i - 1);
        i -= 1;
    }
}

/// `maxheapsort(heap_v, n)`: increasing order of `heap_v[1..=n]`.
pub fn maxheapsort<T: HeapValue>(heap_v: &mut [T], n: HighsInt) {
    build_maxheap(heap_v, n);
    max_heapsort_sorted(heap_v, n);
}

/// `maxheapsort(heap_v, heap_i, n)`.
pub fn maxheapsort_ix<T: HeapValue>(heap_v: &mut [T], heap_i: &mut [HighsInt], n: HighsInt) {
    build_maxheap_ix(heap_v, heap_i, n);
    max_heapsort_sorted_ix(heap_v, heap_i, n);
}

/// `increasingSetOk(const vector<HighsInt>&, lower, upper, strict)`.
pub fn increasing_set_ok_int(set: &[HighsInt], set_entry_lower: HighsInt, set_entry_upper: HighsInt, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: HighsInt = if check_bounds {
        if strict {
            set_entry_lower.wrapping_sub(1)
        } else {
            set_entry_lower
        }
    } else {
        -K_HIGHS_I_INF
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}

/// `increasingSetOk(const vector<double>&, lower, upper, strict)`.
pub fn increasing_set_ok_f64(set: &[f64], set_entry_lower: f64, set_entry_upper: f64, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: f64 = if check_bounds {
        if strict {
            if set_entry_lower < 0.0 {
                (1.0 + K_HIGHS_TINY) * set_entry_lower
            } else if set_entry_lower > 0.0 {
                (1.0 - K_HIGHS_TINY) * set_entry_lower
            } else {
                -K_HIGHS_TINY
            }
        } else {
            set_entry_lower
        }
    } else {
        -K_HIGHS_INF
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}

/// `sortSetData(num_entries, set, data0, data1, data2, sorted0, sorted1,
/// sorted2)`; a `None` data array is skipped, as a NULL pointer is.
#[allow(clippy::too_many_arguments)]
pub fn sort_set_data(
    num_entries: HighsInt,
    set: &mut [HighsInt],
    data0: Option<&[f64]>,
    data1: Option<&[f64]>,
    data2: Option<&[f64]>,
    sorted_data0: Option<&mut [f64]>,
    sorted_data1: Option<&mut [f64]>,
    sorted_data2: Option<&mut [f64]>,
) {
    if num_entries <= 0 {
        return;
    }
    let n = num_entries as usize;
    let mut sort_set = vec![0 as HighsInt; 1 + n];
    let mut perm = vec![0 as HighsInt; 1 + n];
    for ix in 0..n {
        sort_set[1 + ix] = set[ix];
        perm[1 + ix] = ix as HighsInt;
    }
    maxheapsort_ix(&mut sort_set, &mut perm, num_entries);
    let (mut s0, mut s1, mut s2) = (sorted_data0, sorted_data1, sorted_data2);
    for ix in 0..n {
        set[ix] = sort_set[1 + ix];
        let p = perm[1 + ix] as usize;
        if let (Some(d), Some(s)) = (data0, s0.as_deref_mut()) {
            s[ix] = d[p];
        }
        if let (Some(d), Some(s)) = (data1, s1.as_deref_mut()) {
            s[ix] = d[p];
        }
        if let (Some(d), Some(s)) = (data2, s2.as_deref_mut()) {
            s[ix] = d[p];
        }
    }
}

/// `sortSetData(num_entries, set, const HighsVarType* data0, sorted0)`.
pub fn sort_set_data_var_type(
    num_entries: HighsInt,
    set: &mut [HighsInt],
    data0: Option<&[HighsVarType]>,
    sorted_data0: Option<&mut [HighsVarType]>,
) {
    if num_entries <= 0 {
        return;
    }
    let n = num_entries as usize;
    let mut sort_set = vec![0 as HighsInt; 1 + n];
    let mut perm = vec![0 as HighsInt; 1 + n];
    for ix in 0..n {
        sort_set[1 + ix] = set[ix];
        perm[1 + ix] = ix as HighsInt;
    }
    maxheapsort_ix(&mut sort_set, &mut perm, num_entries);
    let mut s0 = sorted_data0;
    for ix in 0..n {
        set[ix] = sort_set[1 + ix];
        if let (Some(d), Some(s)) = (data0, s0.as_deref_mut()) {
            s[ix] = d[perm[1 + ix] as usize];
        }
    }
}
