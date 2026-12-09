//! Port of `extern/pdqsort/pdqsort.h`, pattern-defeating quicksort.
//!
//! This is an altered version of the original: a Rust translation made for
//! highs-rust. Original notice:
//!
//! > pdqsort.h - Pattern-defeating quicksort.
//! > Copyright (c) 2021 Orson Peters
//! >
//! > This software is provided 'as-is', without any express or implied
//! > warranty. In no event will the authors be held liable for any damages
//! > arising from the use of this software.
//! >
//! > Permission is granted to anyone to use this software for any purpose,
//! > including commercial applications, and to alter it and redistribute it
//! > freely, subject to the following restrictions:
//! >
//! > 1. The origin of this software must not be misrepresented; you must not
//! >    claim that you wrote the original software. If you use this software
//! >    in a product, an acknowledgment in the product documentation would be
//! >    appreciated but is not required.
//! > 2. Altered source versions must be plainly marked as such, and must not
//! >    be misrepresented as being the original software.
//! > 3. This notice may not be removed or altered from any source
//! >    distribution.
//!
//! pdqsort is not stable: the order of elements that compare equal depends on
//! the exact sequence of comparisons and swaps (hazard H4), so the
//! translation keeps every step. Iterators become indices into the whole
//! slice, because the unguarded routines read the element before a range.
//!
//! The original picks the branchless partition when the comparator is
//! `std::less`/`std::greater` and the element type is arithmetic. Rust cannot
//! inspect the comparator, so callers choose: [`pdqsort`] for custom
//! comparators, [`pdqsort_less`]/[`pdqsort_greater`] for the defaults on
//! arithmetic types, [`pdqsort_branchless`] for the explicit variant.

use crate::cxx::heap;

const INSERTION_SORT_THRESHOLD: usize = 24;
const NINTHER_THRESHOLD: usize = 128;
const PARTIAL_INSERTION_SORT_LIMIT: usize = 8;
const BLOCK_SIZE: usize = 64;

/// `pdqsort_detail::log2`: floor(log2(n)) for n >= 1.
fn log2(mut n: usize) -> i32 {
    let mut log = 0;
    loop {
        n >>= 1;
        if n == 0 {
            break;
        }
        log += 1;
    }
    log
}

fn insertion_sort<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut F) {
    if begin == end {
        return;
    }
    let mut cur = begin + 1;
    while cur != end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                if sift == begin {
                    break;
                }
                sift_1 -= 1;
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
        }
        cur += 1;
    }
}

fn unguarded_insertion_sort<T: Clone, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    comp: &mut F,
) {
    if begin == end {
        return;
    }
    let mut cur = begin + 1;
    while cur != end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                sift_1 = sift_1.wrapping_sub(1);
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
        }
        cur += 1;
    }
}

fn partial_insertion_sort<T: Clone, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    comp: &mut F,
) -> bool {
    if begin == end {
        return true;
    }
    let mut limit: usize = 0;
    let mut cur = begin + 1;
    while cur != end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                if sift == begin {
                    break;
                }
                sift_1 -= 1;
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
            limit += cur - sift;
        }
        if limit > PARTIAL_INSERTION_SORT_LIMIT {
            return false;
        }
        cur += 1;
    }
    true
}

#[inline(always)]
fn sort2<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], a: usize, b: usize, comp: &mut F) {
    if comp(&v[b], &v[a]) {
        v.swap(a, b);
    }
}

#[inline(always)]
fn sort3<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], a: usize, b: usize, c: usize, comp: &mut F) {
    sort2(v, a, b, comp);
    sort2(v, b, c, comp);
    sort2(v, a, b, comp);
}

/// `swap_offsets`: `last` is an index one past the right block base.
#[allow(clippy::too_many_arguments)]
fn swap_offsets<T: Clone>(
    v: &mut [T],
    first: usize,
    last: usize,
    offsets_l: &[u8],
    offsets_r: &[u8],
    num: usize,
    use_swaps: bool,
) {
    if use_swaps {
        // This case is needed for the descending distribution, where we need
        // to have proper swapping for pdqsort to remain O(n).
        for i in 0..num {
            v.swap(first + offsets_l[i] as usize, last - offsets_r[i] as usize);
        }
    } else if num > 0 {
        let mut l = first + offsets_l[0] as usize;
        let mut r = last - offsets_r[0] as usize;
        let tmp = v[l].clone();
        v[l] = v[r].clone();
        for i in 1..num {
            l = first + offsets_l[i] as usize;
            v[r] = v[l].clone();
            r = last - offsets_r[i] as usize;
            v[l] = v[r].clone();
        }
        v[r] = tmp;
    }
}

/// `partition_right_branchless`: returns (pivot position, already partitioned).
fn partition_right_branchless<T: Clone, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    comp: &mut F,
) -> (usize, bool) {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    // Find the first element greater than or equal to the pivot (the median
    // of 3 guarantees this exists).
    loop {
        first += 1;
        if !comp(&v[first], &pivot) {
            break;
        }
    }

    // Find the first element strictly smaller than the pivot. We have to
    // guard this search if there was no element before *first.
    if first - 1 == begin {
        while first < last {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    } else {
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    // If the first pair of elements that should be swapped to partition are
    // the same element, the passed in sequence already was correctly
    // partitioned.
    let already_partitioned = first >= last;
    if !already_partitioned {
        v.swap(first, last);
        first += 1;

        let mut offsets_l = [0u8; BLOCK_SIZE];
        let mut offsets_r = [0u8; BLOCK_SIZE];
        let mut offsets_l_base = first;
        let mut offsets_r_base = last;
        let (mut num_l, mut num_r, mut start_l, mut start_r) = (0usize, 0usize, 0usize, 0usize);

        while first < last {
            // Fill up offset blocks with elements that are on the wrong side.
            // First we determine how much elements are considered for each
            // offset block.
            let num_unknown = last - first;
            let left_split = if num_l == 0 {
                if num_r == 0 {
                    num_unknown / 2
                } else {
                    num_unknown
                }
            } else {
                0
            };
            let right_split = if num_r == 0 { num_unknown - left_split } else { 0 };

            // Fill the offset blocks.
            if left_split >= BLOCK_SIZE {
                let mut i = 0usize;
                while i < BLOCK_SIZE {
                    offsets_l[num_l] = i as u8;
                    i += 1;
                    num_l += !comp(&v[first], &pivot) as usize;
                    first += 1;
                }
            } else {
                let mut i = 0usize;
                while i < left_split {
                    offsets_l[num_l] = i as u8;
                    i += 1;
                    num_l += !comp(&v[first], &pivot) as usize;
                    first += 1;
                }
            }

            if right_split >= BLOCK_SIZE {
                let mut i = 0usize;
                while i < BLOCK_SIZE {
                    i += 1;
                    offsets_r[num_r] = i as u8;
                    last -= 1;
                    num_r += comp(&v[last], &pivot) as usize;
                }
            } else {
                let mut i = 0usize;
                while i < right_split {
                    i += 1;
                    offsets_r[num_r] = i as u8;
                    last -= 1;
                    num_r += comp(&v[last], &pivot) as usize;
                }
            }

            // Swap elements and update block sizes and first/last boundaries.
            let num = crate::cxx::min(num_l, num_r);
            swap_offsets(
                v,
                offsets_l_base,
                offsets_r_base,
                &offsets_l[start_l..],
                &offsets_r[start_r..],
                num,
                num_l == num_r,
            );
            num_l -= num;
            num_r -= num;
            start_l += num;
            start_r += num;

            if num_l == 0 {
                start_l = 0;
                offsets_l_base = first;
            }
            if num_r == 0 {
                start_r = 0;
                offsets_r_base = last;
            }
        }

        // We have now fully identified [first, last)'s proper position. Swap
        // the last elements.
        if num_l != 0 {
            let ol = &offsets_l[start_l..];
            while num_l > 0 {
                num_l -= 1;
                last -= 1;
                v.swap(offsets_l_base + ol[num_l] as usize, last);
            }
            first = last;
        }
        if num_r != 0 {
            let or = &offsets_r[start_r..];
            while num_r > 0 {
                num_r -= 1;
                v.swap(offsets_r_base - or[num_r] as usize, first);
                first += 1;
            }
            last = first;
        }
        let _ = last;
    }

    // Put the pivot in the right place.
    let pivot_pos = first - 1;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    (pivot_pos, already_partitioned)
}

/// `partition_right`.
fn partition_right<T: Clone, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    comp: &mut F,
) -> (usize, bool) {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    loop {
        first += 1;
        if !comp(&v[first], &pivot) {
            break;
        }
    }
    if first - 1 == begin {
        while first < last {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    } else {
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    let already_partitioned = first >= last;

    // Keep swapping pairs of elements that are on the wrong side of the
    // pivot. Previously swapped pairs guard the searches.
    while first < last {
        v.swap(first, last);
        loop {
            first += 1;
            if !comp(&v[first], &pivot) {
                break;
            }
        }
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    let pivot_pos = first - 1;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    (pivot_pos, already_partitioned)
}

/// `partition_left`: elements equal to the pivot go left.
fn partition_left<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut F) -> usize {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    loop {
        last -= 1;
        if !comp(&pivot, &v[last]) {
            break;
        }
    }
    if last + 1 == end {
        while first < last {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    } else {
        loop {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    }

    while first < last {
        v.swap(first, last);
        loop {
            last -= 1;
            if !comp(&pivot, &v[last]) {
                break;
            }
        }
        loop {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    }

    let pivot_pos = last;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    pivot_pos
}

fn pdqsort_loop<T: Clone, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    mut begin: usize,
    end: usize,
    comp: &mut F,
    mut bad_allowed: i32,
    mut leftmost: bool,
    branchless: bool,
) {
    // Use a while loop for tail recursion elimination.
    loop {
        let size = end - begin;

        // Insertion sort is faster for small arrays.
        if size < INSERTION_SORT_THRESHOLD {
            if leftmost {
                insertion_sort(v, begin, end, comp);
            } else {
                unguarded_insertion_sort(v, begin, end, comp);
            }
            return;
        }

        // Choose pivot as median of 3 or pseudomedian of 9.
        let s2 = size / 2;
        if size > NINTHER_THRESHOLD {
            sort3(v, begin, begin + s2, end - 1, comp);
            sort3(v, begin + 1, begin + (s2 - 1), end - 2, comp);
            sort3(v, begin + 2, begin + (s2 + 1), end - 3, comp);
            sort3(v, begin + (s2 - 1), begin + s2, begin + (s2 + 1), comp);
            v.swap(begin, begin + s2);
        } else {
            sort3(v, begin + s2, begin, end - 1, comp);
        }

        // If *(begin - 1) is the end of the right partition of a previous
        // partition operation there is no element in [begin, end) that is
        // smaller than *(begin - 1). Then if our pivot compares equal to
        // *(begin - 1) we change strategy, putting equal elements in the left
        // partition, greater elements in the right partition. We do not have
        // to recurse on the left partition, since it's sorted (all equal).
        if !leftmost && !comp(&v[begin - 1], &v[begin]) {
            begin = partition_left(v, begin, end, comp) + 1;
            continue;
        }

        // Partition and get results.
        let (pivot_pos, already_partitioned) = if branchless {
            partition_right_branchless(v, begin, end, comp)
        } else {
            partition_right(v, begin, end, comp)
        };

        // Check for a highly unbalanced partition.
        let l_size = pivot_pos - begin;
        let r_size = end - (pivot_pos + 1);
        let highly_unbalanced = l_size < size / 8 || r_size < size / 8;

        // If we got a highly unbalanced partition we shuffle elements to
        // break many patterns.
        if highly_unbalanced {
            // If we had too many bad partitions, switch to heapsort to
            // guarantee O(n log n).
            bad_allowed -= 1;
            if bad_allowed == 0 {
                heap::make_heap(&mut v[begin..end], comp);
                heap::sort_heap(&mut v[begin..end], comp);
                return;
            }

            if l_size >= INSERTION_SORT_THRESHOLD {
                v.swap(begin, begin + l_size / 4);
                v.swap(pivot_pos - 1, pivot_pos - l_size / 4);

                if l_size > NINTHER_THRESHOLD {
                    v.swap(begin + 1, begin + (l_size / 4 + 1));
                    v.swap(begin + 2, begin + (l_size / 4 + 2));
                    v.swap(pivot_pos - 2, pivot_pos - (l_size / 4 + 1));
                    v.swap(pivot_pos - 3, pivot_pos - (l_size / 4 + 2));
                }
            }

            if r_size >= INSERTION_SORT_THRESHOLD {
                v.swap(pivot_pos + 1, pivot_pos + (1 + r_size / 4));
                v.swap(end - 1, end - r_size / 4);

                if r_size > NINTHER_THRESHOLD {
                    v.swap(pivot_pos + 2, pivot_pos + (2 + r_size / 4));
                    v.swap(pivot_pos + 3, pivot_pos + (3 + r_size / 4));
                    v.swap(end - 2, end - (1 + r_size / 4));
                    v.swap(end - 3, end - (2 + r_size / 4));
                }
            }
        } else {
            // If we were decently balanced and we tried to sort an already
            // partitioned sequence try to use insertion sort.
            if already_partitioned
                && partial_insertion_sort(v, begin, pivot_pos, comp)
                && partial_insertion_sort(v, pivot_pos + 1, end, comp)
            {
                return;
            }
        }

        // Sort the left partition first using recursion and do tail
        // recursion elimination for the right-hand partition.
        pdqsort_loop(v, begin, pivot_pos, comp, bad_allowed, leftmost, branchless);
        begin = pivot_pos + 1;
        leftmost = false;
    }
}

/// `pdqsort(begin, end, comp)` with a custom comparator (branching variant).
pub fn pdqsort<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut comp: F) {
    if v.is_empty() {
        return;
    }
    let n = v.len();
    pdqsort_loop(v, 0, n, &mut comp, log2(n), true, false);
}

/// `pdqsort_branchless(begin, end, comp)`.
pub fn pdqsort_branchless<T: Clone, F: FnMut(&T, &T) -> bool>(v: &mut [T], mut comp: F) {
    if v.is_empty() {
        return;
    }
    let n = v.len();
    pdqsort_loop(v, 0, n, &mut comp, log2(n), true, true);
}

/// `pdqsort(begin, end)` / `pdqsort(begin, end, std::less<T>())` on an
/// arithmetic type: the original selects the branchless partition.
pub fn pdqsort_less<T: Clone + PartialOrd>(v: &mut [T]) {
    pdqsort_branchless(v, |a: &T, b: &T| a < b)
}

/// `pdqsort(begin, end, std::greater<T>())` on an arithmetic type.
pub fn pdqsort_greater<T: Clone + PartialOrd>(v: &mut [T]) {
    pdqsort_branchless(v, |a: &T, b: &T| a > b)
}
