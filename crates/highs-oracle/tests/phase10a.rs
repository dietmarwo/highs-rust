//! Differential checks of the list and sparse file used by BasicLU.

use highs_oracle::ffi::oracle_highsint_bytes;
use highs_rust::ipm::basiclu::lu_file::*;
use highs_rust::ipm::basiclu::lu_list::*;
use highs_rust::ipm::basiclu::lu_solve_dense::DenseFactors;
use highs_rust::ipm::basiclu::LuInt;
use highs_rust::util::highs_random::HighsRandom;

extern "C" {
    fn phase10a_list_op(
        op: i32,
        elem: LuInt,
        other: LuInt,
        nelem: LuInt,
        flink: *mut LuInt,
        blink: *mut LuInt,
        min_list: *mut LuInt,
    );
    #[link_name = "lu_file_empty"]
    fn cpp_file_empty(
        nlines: LuInt,
        begin: *mut LuInt,
        end: *mut LuInt,
        next: *mut LuInt,
        prev: *mut LuInt,
        fmem: LuInt,
    );
    #[link_name = "lu_file_reappend"]
    fn cpp_file_reappend(
        line: LuInt,
        nlines: LuInt,
        begin: *mut LuInt,
        end: *mut LuInt,
        next: *mut LuInt,
        prev: *mut LuInt,
        index: *mut LuInt,
        value: *mut f64,
        extra: LuInt,
    );
    #[link_name = "lu_file_compress"]
    fn cpp_file_compress(
        nlines: LuInt,
        begin: *mut LuInt,
        end: *mut LuInt,
        next: *const LuInt,
        index: *mut LuInt,
        value: *mut f64,
        stretch: f64,
        pad: LuInt,
    ) -> LuInt;
    #[link_name = "lu_file_diff"]
    fn cpp_file_diff(
        nrow: LuInt,
        begin_row: *const LuInt,
        end_row: *const LuInt,
        begin_col: *const LuInt,
        end_col: *const LuInt,
        index: *const LuInt,
        value: *const f64,
    ) -> LuInt;
}

fn scale() -> usize {
    std::env::var("HIGHS_ORACLE_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

#[test]
fn basiclu_list_programs_match_reference() {
    // The oracle is linked to the variant selected by the Cargo feature.
    assert_eq!(
        unsafe { oracle_highsint_bytes() } as usize,
        std::mem::size_of::<LuInt>()
    );
    let (nelem, nlist) = (18, 5);
    let len = (nelem + nlist) as usize;
    let mut random = HighsRandom::new(101);
    for program in 0..24 * scale() {
        let mut f = vec![0; len];
        let mut b = f.clone();
        let mut cpp_f = f.clone();
        let mut cpp_b = f.clone();
        let mut min_list = 0;
        let mut cpp_min = 0;
        let cpp_min_ptr = if program % 2 == 0 {
            &mut cpp_min
        } else {
            std::ptr::null_mut()
        };
        let mut used = [false; 18];
        for step in 0..120 {
            let elem = random.integer_sup(nelem);
            let other = random.integer_sup(nelem);
            let list = random.integer_sup(nlist);
            let m = if program % 2 == 0 {
                Some(&mut min_list)
            } else {
                None
            };
            let (mut arg1, mut arg2) = (elem, list);
            let op = if step == 0 {
                0
            } else {
                random.integer_sup(4) + 1
            };
            let op = match op {
                0 => {
                    arg2 = nlist;
                    lu_list_init(&mut f, &mut b, nelem, nlist, m);
                    0
                }
                1 if !used[elem as usize] => {
                    lu_list_add(elem, list, &mut f, &mut b, nelem, m);
                    used[elem as usize] = true;
                    1
                }
                2 => {
                    lu_list_remove(&mut f, &mut b, elem);
                    used[elem as usize] = false;
                    2
                }
                4 if used[elem as usize] && used[other as usize] => {
                    lu_list_swap(&mut f, &mut b, elem, other);
                    arg2 = other;
                    4
                }
                _ => {
                    lu_list_move(elem, list, &mut f, &mut b, nelem, m);
                    used[elem as usize] = true;
                    3
                }
            };
            if op == 0 {
                arg1 = 0;
            }
            // Every pointer addresses the same-sized live arrays as the Rust call.
            unsafe {
                phase10a_list_op(
                    op,
                    arg1,
                    arg2,
                    nelem,
                    cpp_f.as_mut_ptr(),
                    cpp_b.as_mut_ptr(),
                    cpp_min_ptr,
                )
            };
            assert_eq!(f, cpp_f, "forward links {program}/{step}");
            assert_eq!(b, cpp_b, "backward links {program}/{step}");
            assert_eq!(min_list, cpp_min, "min_list {program}/{step}");
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct File {
    begin: Vec<LuInt>,
    end: Vec<LuInt>,
    next: Vec<LuInt>,
    prev: Vec<LuInt>,
    index: Vec<LuInt>,
    value: Vec<f64>,
}

impl File {
    fn zeroed(nlines: LuInt, fmem: LuInt) -> Self {
        let n = nlines as usize + 1;
        Self {
            begin: vec![0; n],
            end: vec![0; n],
            next: vec![0; n],
            prev: vec![0; n],
            index: vec![0; fmem as usize],
            value: vec![0.; fmem as usize],
        }
    }

    fn write_line(&mut self, line: LuInt, nz: usize, nlines: LuInt) {
        let row = line as usize;
        let start = self.begin[row] as usize;
        self.end[row] = self.begin[row] + nz as LuInt;
        for i in 0..nz {
            self.index[start + i] = (line + i as LuInt) % nlines;
            self.value[start + i] = if i % 2 == 0 {
                -(line as f64)
            } else {
                i as f64 + 0.125
            };
        }
    }
}

#[test]
fn basiclu_file_programs_match_reference() {
    let (nlines, fmem) = (9, 512);
    let mut random = HighsRandom::new(207);
    for program in 0..16 * scale() {
        let mut r = File::zeroed(nlines, fmem);
        let mut c = r.clone();
        lu_file_empty(
            nlines,
            &mut r.begin,
            &mut r.end,
            &mut r.next,
            &mut r.prev,
            fmem,
        );
        // Both stores include the sentinel at `nlines`.
        unsafe {
            cpp_file_empty(
                nlines,
                c.begin.as_mut_ptr(),
                c.end.as_mut_ptr(),
                c.next.as_mut_ptr(),
                c.prev.as_mut_ptr(),
                fmem,
            )
        };
        assert_eq!(r, c);
        for step in 0..60 {
            let next_line = random.integer_sup(nlines);
            let extra = random.integer_sup(nlines);
            let left = fmem - r.begin[nlines as usize];
            if step % 4 == 3 || left < 2 * nlines {
                let stretch = random.integer_sup(6) as f64 * 0.125;
                let pad = random.integer_sup(4);
                let nr = lu_file_compress(
                    nlines,
                    &mut r.begin,
                    &mut r.end,
                    &r.next,
                    &mut r.index,
                    &mut r.value,
                    stretch,
                    pad,
                );
                // The initialized stores have the same valid sparse layout.
                let nc = unsafe {
                    cpp_file_compress(
                        nlines,
                        c.begin.as_mut_ptr(),
                        c.end.as_mut_ptr(),
                        c.next.as_ptr(),
                        c.index.as_mut_ptr(),
                        c.value.as_mut_ptr(),
                        stretch,
                        pad,
                    )
                };
                assert_eq!(nr, nc, "nonzeros {program}/{step}");
            } else {
                lu_file_reappend(
                    next_line,
                    nlines,
                    &mut r.begin,
                    &mut r.end,
                    &mut r.next,
                    &mut r.prev,
                    &mut r.index,
                    &mut r.value,
                    extra,
                );
                // The chosen line plus extra space fits in both stores.
                unsafe {
                    cpp_file_reappend(
                        next_line,
                        nlines,
                        c.begin.as_mut_ptr(),
                        c.end.as_mut_ptr(),
                        c.next.as_mut_ptr(),
                        c.prev.as_mut_ptr(),
                        c.index.as_mut_ptr(),
                        c.value.as_mut_ptr(),
                        extra,
                    )
                };
                r.write_line(next_line, extra as usize, nlines);
                c.write_line(next_line, extra as usize, nlines);
            }
            assert_eq!(r, c, "storage {program}/{step}");
            assert!(r
                .value
                .iter()
                .zip(&c.value)
                .all(|(&x, &y)| x.to_bits() == y.to_bits()));
        }
    }
}

#[test]
fn basiclu_file_diff_matches_with_and_without_values() {
    let begin_row = [0, 2, 3];
    let end_row = [2, 3, 5];
    let begin_col = [5, 6, 8];
    let end_col = [6, 8, 10];
    let index = [0, 1, 2, 1, 2, 0, 0, 2, 1, 0];
    let values = [1., -0., 2., 3., 4., 1., 0., 3., 12., 5.];
    for data in [None, Some(values.as_slice())] {
        let rust = lu_file_diff(3, &begin_row, &end_row, &begin_col, &end_col, &index, data);
        // The column and row ranges reference the same shared storage.
        let cpp = unsafe {
            cpp_file_diff(
                3,
                begin_row.as_ptr(),
                end_row.as_ptr(),
                begin_col.as_ptr(),
                end_col.as_ptr(),
                index.as_ptr(),
                data.map_or(std::ptr::null(), |v| v.as_ptr()),
            )
        };
        assert_eq!(rust, cpp);
    }
}

#[repr(C)]
struct CppDenseFactors {
    p: *const LuInt,
    eta_row: *const LuInt,
    l_begin_p: *const LuInt,
    lt_begin_p: *const LuInt,
    u_begin: *const LuInt,
    r_begin: *const LuInt,
    w_begin: *const LuInt,
    w_end: *const LuInt,
    col_pivot: *const f64,
    row_pivot: *const f64,
    l_index: *const LuInt,
    l_value: *const f64,
    u_index: *const LuInt,
    u_value: *const f64,
    w_index: *const LuInt,
    w_value: *const f64,
}

extern "C" {
    fn phase10a_dense_solve(
        f: *const CppDenseFactors,
        m: LuInt,
        nforrest: LuInt,
        pivotcol: *mut LuInt,
        pivotrow: *mut LuInt,
        marked: *mut LuInt,
        pivotlen: *mut LuInt,
        marker: *mut LuInt,
        work: *mut f64,
        rhs: *const f64,
        lhs: *mut f64,
        trans: std::ffi::c_char,
    );
}

fn test_factors(nforrest: usize) -> DenseFactors<'static> {
    DenseFactors {
        p: &[0, 1, 2, 3],
        eta_row: &[2, 0][..nforrest],
        l_begin_p: &[0, 3, 5, 6],
        lt_begin_p: &[7, 8, 10, 12],
        r_begin: &[14, 16, 17],
        l_index: &[1, 3, -1, 2, -1, -1, -1, -1, 0, -1, 1, -1, 0, -1, 0, 3, 2],
        l_value: &[
            0.5, 0.125, 0., -0.25, 0., 0., 0., 0., 0.5, 0., -0.25, 0., 0.125, 0., 0.75, -0.125, 0.2,
        ],
        u_begin: &[0, 3, 1, 5],
        u_index: &[-1, 0, -1, 2, -1, 0, 1, -1],
        u_value: &[0., 0.3, 0., -3., 0., -0.75, 4., 0.],
        w_begin: &[0, 2, 3, 4],
        w_end: &[2, 3, 4, 4],
        w_index: &[1, 3, 2, 3],
        w_value: &[0.3, -0.75, -3., 4.],
        col_pivot: &[2.5, 5.0, -4.0, 3.25],
        row_pivot: &[2.5, -4.0, 5.0, 3.25],
    }
}

fn cpp_factors(factors: &DenseFactors<'_>) -> CppDenseFactors {
    CppDenseFactors {
        p: factors.p.as_ptr(),
        eta_row: factors.eta_row.as_ptr(),
        l_begin_p: factors.l_begin_p.as_ptr(),
        lt_begin_p: factors.lt_begin_p.as_ptr(),
        u_begin: factors.u_begin.as_ptr(),
        r_begin: factors.r_begin.as_ptr(),
        w_begin: factors.w_begin.as_ptr(),
        w_end: factors.w_end.as_ptr(),
        col_pivot: factors.col_pivot.as_ptr(),
        row_pivot: factors.row_pivot.as_ptr(),
        l_index: factors.l_index.as_ptr(),
        l_value: factors.l_value.as_ptr(),
        u_index: factors.u_index.as_ptr(),
        u_value: factors.u_value.as_ptr(),
        w_index: factors.w_index.as_ptr(),
        w_value: factors.w_value.as_ptr(),
    }
}

#[test]
fn basiclu_dense_solves_match_with_pivot_history_and_updates() {
    use highs_rust::ipm::basiclu::lu_garbage_perm::PivotHistory;
    use highs_rust::ipm::basiclu::lu_solve_dense::lu_solve_dense;

    let mut random = HighsRandom::new(0x7816);
    for trial in 0..16 * scale() {
        let nforrest = trial % 3;
        let factors = test_factors(nforrest);
        let cpp = cpp_factors(&factors);
        for trans in [b'N', b'T', b't'] {
            let rhs: [f64; 4] = std::array::from_fn(|i| {
                if (trial + i) % 4 == 0 {
                    -0.0
                } else {
                    (1.0 - 2.0 * random.fraction()) * 1.25
                }
            });
            let (mut cols, mut rows, len) = if trial % 2 == 0 {
                (
                    [0, 1, 2, 3, -1, -1, -1, -1],
                    [0, 2, 1, 3, -1, -1, -1, -1],
                    4,
                )
            } else {
                ([1, 0, 2, 3, 0, 1, 2, 3], [1, 2, 0, 3, 0, 2, 1, 3], 8)
            };
            let mut marked = [1, 4, 3, 0];
            let (mut cpp_cols, mut cpp_rows, mut cpp_marked) = (cols, rows, marked);
            let (mut cpp_len, mut cpp_marker) = (len, 7);
            let mut pivots = PivotHistory {
                col: &mut cols,
                row: &mut rows,
                marked: &mut marked,
                len,
                marker: 7,
            };
            let (mut lhs, mut work) = ([0.; 4], [0.; 4]);
            let (mut cpp_lhs, mut cpp_work) = (lhs, work);
            lu_solve_dense(&factors, &mut pivots, &mut work, &rhs, &mut lhs, trans);
            // Fixed factor spans and both RHS workspaces are valid for m = 4.
            unsafe {
                phase10a_dense_solve(
                    &cpp,
                    4,
                    nforrest as LuInt,
                    cpp_cols.as_mut_ptr(),
                    cpp_rows.as_mut_ptr(),
                    cpp_marked.as_mut_ptr(),
                    &mut cpp_len,
                    &mut cpp_marker,
                    cpp_work.as_mut_ptr(),
                    rhs.as_ptr(),
                    cpp_lhs.as_mut_ptr(),
                    trans as std::ffi::c_char,
                );
            }
            assert_eq!(
                lhs.map(f64::to_bits),
                cpp_lhs.map(f64::to_bits),
                "trial {trial}, trans {trans}"
            );
            assert_eq!(work.map(f64::to_bits), cpp_work.map(f64::to_bits));
            assert_eq!(pivots.len, cpp_len);
            assert_eq!(pivots.marker, cpp_marker);
            assert_eq!(cols, cpp_cols);
            assert_eq!(rows, cpp_rows);
            assert_eq!(marked, cpp_marked);
        }
    }
}

extern "C" {
    #[link_name = "lu_solve_symbolic"]
    fn cpp_symbolic(
        m: LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        nrhs: LuInt,
        irhs: *const LuInt,
        ilhs: *mut LuInt,
        pstack: *mut LuInt,
        marked: *mut LuInt,
        marker: LuInt,
    ) -> LuInt;
    #[link_name = "lu_solve_triangular"]
    fn cpp_triangular(
        nz_symb: LuInt,
        symbolic: *const LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        pivot: *const f64,
        droptol: f64,
        lhs: *mut f64,
        pattern: *mut LuInt,
        flops: *mut LuInt,
    ) -> LuInt;
}

#[test]
fn basiclu_sparse_reach_and_substitution_match_reference() {
    use highs_rust::ipm::basiclu::lu_dfs::SparsePattern;
    use highs_rust::ipm::basiclu::lu_solve_symbolic::lu_solve_symbolic;
    use highs_rust::ipm::basiclu::lu_solve_triangular::lu_solve_triangular;

    let m = 12;
    let mut random = HighsRandom::new(0x71a1);
    for trial in 0..24 * scale() {
        let sentinel = trial & 1 == 0;
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for col in 0..m {
            begin.push(index.len() as LuInt);
            for i in col + 1..m {
                if random.integer_sup(4) == 0 {
                    index.push(i);
                    value.push(0.625 * (random.integer_sup(17) as f64 - 9.0));
                }
            }
            end.push(index.len() as LuInt);
            if sentinel {
                index.push(-1);
                value.push(0.);
            }
        }
        let matrix = SparsePattern {
            begin: &begin,
            end: (!sentinel).then_some(end.as_slice()),
            index: &index,
        };
        let cpp_end = if sentinel {
            std::ptr::null()
        } else {
            end.as_ptr()
        };
        let irhs = [0, random.integer_sup(m), random.integer_sup(m)];
        let mut pattern = vec![-1; m as usize];
        let mut stack = pattern.clone();
        let mut marked = vec![0; m as usize];
        let mut cpp_pattern = pattern.clone();
        let mut cpp_stack = stack.clone();
        let mut cpp_marked = marked.clone();
        let marker = 53;
        let top = lu_solve_symbolic(
            m,
            matrix,
            &irhs,
            &mut pattern,
            &mut stack,
            &mut marked,
            marker,
        );
        // Both stores include space for all m positions and nodes.
        let cpp_top = unsafe {
            cpp_symbolic(
                m,
                begin.as_ptr(),
                cpp_end,
                index.as_ptr(),
                irhs.len() as LuInt,
                irhs.as_ptr(),
                cpp_pattern.as_mut_ptr(),
                cpp_stack.as_mut_ptr(),
                cpp_marked.as_mut_ptr(),
                marker,
            )
        };
        assert_eq!(top, cpp_top, "reach count {trial}");
        assert_eq!(pattern, cpp_pattern, "reach order {trial}");
        assert_eq!(stack, cpp_stack);
        assert_eq!(marked, cpp_marked);

        let pivots: Vec<_> = (0..m).map(|i| 1.25 + 0.125 * i as f64).collect();
        for has_pivots in [false, true] {
            for alias in [false, true] {
                let mut lhs = vec![-0.; m as usize];
                for i in irhs {
                    lhs[i as usize] = random.integer_sup(31) as f64 - 15.0;
                }
                let mut cpp_lhs = lhs.clone();
                let nz_symb = m - top;
                let symb = &pattern[top as usize..];
                let mut output = if alias {
                    symb.to_vec()
                } else {
                    vec![-1; symb.len()]
                };
                let mut cpp_output = output.clone();
                let cpp_symbolic = if alias {
                    cpp_output.as_ptr()
                } else {
                    symb.as_ptr()
                };
                let pivots = has_pivots.then_some(pivots.as_slice());
                let (mut flops, mut cpp_flops) = (18, 18);
                let droptol = [-1., 0., 0.25, 1.25][trial % 4];
                let nz = lu_solve_triangular(
                    nz_symb,
                    (!alias).then_some(symb),
                    matrix,
                    &value,
                    pivots,
                    droptol,
                    &mut lhs,
                    &mut output,
                    &mut flops,
                );
                // The C++ routine supports the in-place symbolic/output layout.
                let cpp_nz = unsafe {
                    cpp_triangular(
                        nz_symb,
                        cpp_symbolic,
                        begin.as_ptr(),
                        cpp_end,
                        index.as_ptr(),
                        value.as_ptr(),
                        pivots.map_or(std::ptr::null(), |p| p.as_ptr()),
                        droptol,
                        cpp_lhs.as_mut_ptr(),
                        cpp_output.as_mut_ptr(),
                        &mut cpp_flops,
                    )
                };
                assert_eq!(nz, cpp_nz, "numerical reach {trial}");
                assert_eq!(output, cpp_output);
                assert_eq!(flops, cpp_flops);
                assert!(
                    lhs.iter()
                        .zip(&cpp_lhs)
                        .all(|(&x, &y)| x.to_bits() == y.to_bits()),
                    "substitution {trial}"
                );
            }
        }
    }
}

extern "C" {
    fn phase10a_sparse_solve(
        f: *const CppDenseFactors,
        m: LuInt,
        nforrest: LuInt,
        l_begin: *const LuInt,
        lt_begin: *const LuInt,
        pmap: *const LuInt,
        qmap: *const LuInt,
        pivotcol: *const LuInt,
        pivotrow: *const LuInt,
        sparse_thres: f64,
        droptol: f64,
        iwork: *mut LuInt,
        marked: *mut LuInt,
        marker: *mut LuInt,
        work0: *mut f64,
        counts: *mut f64,
        nrhs: LuInt,
        irhs: *const LuInt,
        xrhs: *const f64,
        ilhs: *mut LuInt,
        xlhs: *mut f64,
        trans: std::ffi::c_char,
    ) -> LuInt;
}

#[test]
fn basiclu_sparse_solves_match_in_both_substitution_paths() {
    use highs_rust::ipm::basiclu::lu_solve_sparse::{
        lu_solve_sparse, SparseFactors, SparseSolveWorkspace,
    };

    let mut random = HighsRandom::new(0x501e);
    for trial in 0..24 * scale() {
        let nforrest = trial % 3;
        let dense = test_factors(nforrest);
        let cpp = cpp_factors(&dense);
        let factors = SparseFactors {
            dense,
            l_begin: &[0, 3, 5, 6],
            lt_begin: &[7, 8, 10, 12],
            pmap: &[0, 2, 1, 3],
            qmap: &[0, 2, 1, 3],
            pivotcol: &[0, 1, 2, 3],
            pivotrow: &[0, 2, 1, 3],
            sparse_threshold: [0.0, 0.5, 1.0][trial / 3 % 3],
            droptol: [0.0, 0.1875, 0.125][trial / 9 % 3],
        };
        let mut irhs = Vec::new();
        let mut xrhs = Vec::new();
        for i in 0..4 {
            if random.integer_sup(2) != 0 {
                irhs.push(i);
                xrhs.push((random.integer_sup(21) as f64 - 10.0) * 0.125);
            }
        }
        for trans in [b'N', b'T'] {
            let (mut indices, mut stack, mut work) = ([-1; 8], [-1; 4], [0.0; 4]);
            let (mut marked, mut marker) = ([2, 1, 2, 0], 5);
            let (mut cpp_indices, mut cpp_work) = (indices, work);
            let (mut cpp_marked, mut cpp_marker) = (marked, marker);
            let mut counts = [0.0, 1.0, 2.0, 3.0];
            let mut cpp_counts = counts;
            let [l_flops, u_flops, r_flops, update_cost_numer] = &mut counts;
            let mut ws = SparseSolveWorkspace {
                indices: &mut indices,
                stack: &mut stack,
                work: &mut work,
                marked: &mut marked,
                marker: &mut marker,
                l_flops,
                u_flops,
                r_flops,
                update_cost_numer,
            };
            let (mut ilhs, mut xlhs) = ([-1; 4], [0.0f64; 4]);
            let (mut cpp_ilhs, mut cpp_xlhs) = (ilhs, xlhs);
            let nz = lu_solve_sparse(&factors, &mut ws, &irhs, &xrhs, &mut ilhs, &mut xlhs, trans);
            // The buffers use the reference's dimension and factor layout.
            let cpp_nz = unsafe {
                phase10a_sparse_solve(
                    &cpp,
                    4,
                    nforrest as LuInt,
                    factors.l_begin.as_ptr(),
                    factors.lt_begin.as_ptr(),
                    factors.pmap.as_ptr(),
                    factors.qmap.as_ptr(),
                    factors.pivotcol.as_ptr(),
                    factors.pivotrow.as_ptr(),
                    factors.sparse_threshold,
                    factors.droptol,
                    cpp_indices.as_mut_ptr(),
                    cpp_marked.as_mut_ptr(),
                    &mut cpp_marker,
                    cpp_work.as_mut_ptr(),
                    cpp_counts.as_mut_ptr(),
                    irhs.len() as LuInt,
                    irhs.as_ptr(),
                    xrhs.as_ptr(),
                    cpp_ilhs.as_mut_ptr(),
                    cpp_xlhs.as_mut_ptr(),
                    trans as std::ffi::c_char,
                )
            };
            assert_eq!(nz, cpp_nz, "trial {trial} trans {trans}");
            assert_eq!(ilhs, cpp_ilhs, "trial {trial} trans {trans}");
            assert_eq!(
                xlhs.map(f64::to_bits),
                cpp_xlhs.map(f64::to_bits),
                "trial {trial} trans {trans}"
            );
            assert_eq!(work.map(f64::to_bits), cpp_work.map(f64::to_bits));
            assert_eq!(indices, cpp_indices);
            assert_eq!(marked, cpp_marked);
            assert_eq!(marker, cpp_marker);
            assert_eq!(counts, cpp_counts);
        }
    }
}

extern "C" {
    fn phase10a_norm(
        m: LuInt,
        rank: LuInt,
        p: *const LuInt,
        q: *const LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        rowsum: *mut f64,
        norms: *mut f64,
    );

    #[link_name = "lu_condest"]
    fn cpp_condest(
        m: LuInt,
        begin: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        pivot: *const f64,
        perm: *const LuInt,
        upper: std::ffi::c_int,
        work: *mut f64,
        norm: *mut f64,
        norminv: *mut f64,
    ) -> f64;

    fn phase10a_markowitz(
        m: LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        colmax: *const f64,
        col_flink: *const LuInt,
        row_flink: *mut LuInt,
        row_blink: *mut LuInt,
        abstol: f64,
        reltol: f64,
        maxsearch: LuInt,
        search_rows: LuInt,
        result: *mut LuInt,
    );
}

#[test]
fn basiclu_condition_estimates_match_after_permutation() {
    use highs_rust::ipm::basiclu::lu_condest::{lu_condest, TriangularMatrix};

    let mut random = HighsRandom::new(0xb614);
    for trial in 0..24 * scale() {
        let m = random.integer_sup(13);
        let mut perm: Vec<_> = (0..m).collect();
        if trial % 2 == 0 {
            random.shuffle(&mut perm);
        }
        let upper = trial % 4 < 2;
        let mut columns = vec![Vec::new(); m as usize];
        for k in 0..m as usize {
            for i in 0..m as usize {
                if (if upper { i < k } else { i > k }) && random.integer_sup(3) != 0 {
                    columns[perm[k] as usize].push((perm[i], (random.fraction() - 0.5) * 2.0));
                }
            }
        }
        let mut begin = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for column in columns {
            begin.push(index.len() as LuInt);
            for (i, x) in column {
                index.push(i);
                value.push(x);
            }
            index.push(-1);
            value.push(0.);
        }
        let pivot: Vec<_> = (0..m)
            .map(|k| (0.25 + 2.0 * random.fraction()) * if k % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let matrix = TriangularMatrix {
            begin: &begin,
            index: &index,
            value: &value,
            pivot: (trial % 8 < 4).then_some(pivot.as_slice()),
            perm: (trial % 2 == 0).then_some(perm.as_slice()),
            upper,
        };
        let mut work = vec![42.0; m as usize];
        let mut cpp_work = work.clone();
        let (cond, norm, norminv) = lu_condest(&matrix, &mut work);
        let (mut cpp_norm, mut cpp_norminv) = (0.0, 0.0);
        // Each stored column has a terminator. The permutation makes it triangular.
        let cpp_cond = unsafe {
            cpp_condest(
                m,
                begin.as_ptr(),
                index.as_ptr(),
                value.as_ptr(),
                matrix.pivot.map_or(std::ptr::null(), |p| p.as_ptr()),
                matrix.perm.map_or(std::ptr::null(), |p| p.as_ptr()),
                i32::from(upper),
                cpp_work.as_mut_ptr(),
                &mut cpp_norm,
                &mut cpp_norminv,
            )
        };
        assert_eq!(
            [cond, norm, norminv].map(f64::to_bits),
            [cpp_cond, cpp_norm, cpp_norminv].map(f64::to_bits),
            "trial {trial}",
        );
        assert!(work
            .iter()
            .zip(&cpp_work)
            .all(|(&x, &y)| x.to_bits() == y.to_bits()));
    }
}

#[test]
fn basiclu_factor_norms_include_replaced_unit_columns() {
    use highs_rust::ipm::basiclu::lu_dfs::SparsePattern;
    use highs_rust::ipm::basiclu::lu_matrix_norm::lu_matrix_norm;

    let mut random = HighsRandom::new(0x526e);
    for trial in 0..16 * scale() {
        let m = random.integer_sup(9);
        let rank = random.integer_sup(m + 1);
        let mut p: Vec<_> = (0..m).collect();
        let mut q = p.clone();
        random.shuffle(&mut p);
        random.shuffle(&mut q);
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for _ in 0..m {
            begin.push(index.len() as LuInt);
            for i in 0..m {
                if random.integer_sup(3) == 0 {
                    index.push(i);
                    value.push(1024.0 * (random.fraction() - 0.5));
                }
            }
            end.push(index.len() as LuInt);
        }
        let matrix = SparsePattern {
            begin: &begin,
            end: Some(&end),
            index: &index,
        };
        let mut rowsum = vec![-7.0; m as usize];
        let mut cpp_rowsum = rowsum.clone();
        let (one, inf) = lu_matrix_norm(rank, &p, &q, matrix, &value, &mut rowsum);
        let mut expected = [0.0; 2];
        // Both pivot permutations and all column ranges are valid for m.
        unsafe {
            phase10a_norm(
                m,
                rank,
                p.as_ptr(),
                q.as_ptr(),
                begin.as_ptr(),
                end.as_ptr(),
                index.as_ptr(),
                value.as_ptr(),
                cpp_rowsum.as_mut_ptr(),
                expected.as_mut_ptr(),
            )
        };
        assert_eq!(
            [one, inf].map(f64::to_bits),
            expected.map(f64::to_bits),
            "trial {trial}"
        );
        assert!(rowsum
            .iter()
            .zip(&cpp_rowsum)
            .all(|(&x, &y)| x.to_bits() == y.to_bits()));
    }
}

#[test]
fn basiclu_markowitz_preserves_pivot_and_search_list_order() {
    use highs_rust::ipm::basiclu::lu_markowitz::{lu_markowitz, Markowitz};

    let mut random = HighsRandom::new(0xc05e);
    for trial in 0..48 * scale() {
        let m = 2 + random.integer_sup(11);
        let mut column_counts = vec![0; m as usize];
        let mut row_counts = vec![0; m as usize];
        let mut columns = vec![Vec::new(); m as usize];
        let mut rows = vec![Vec::new(); m as usize];
        let mut colmax = vec![0.0f64; m as usize];
        for j in 0..m as usize {
            for i in 0..m as usize {
                if random.integer_sup(4) == 0 || (i == j && trial % 4 != 0) {
                    let x = (random.integer_sup(63) as f64 - 31.0) * (1.0 / 16.0);
                    let x = if i == j && trial % 8 == 3 {
                        x * 1.0e-9
                    } else {
                        x
                    };
                    columns[j].push((i as LuInt, x));
                    rows[i].push((j as LuInt, x));
                    column_counts[j] += 1;
                    row_counts[i] += 1;
                    colmax[j] = colmax[j].max(x.abs());
                }
            }
        }
        let (mut begin, mut end, mut index, mut value) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for entries in columns.iter().chain(&rows) {
            begin.push(index.len() as LuInt);
            for &(i, x) in entries {
                index.push(i);
                value.push(x);
            }
            end.push(index.len() as LuInt);
        }
        let (mut cf, mut cb) = (vec![0; (2 * m + 2) as usize], vec![0; (2 * m + 2) as usize]);
        let (mut rf, mut rb) = (cf.clone(), cb.clone());
        lu_list_init(&mut cf, &mut cb, m, m + 2, None);
        lu_list_init(&mut rf, &mut rb, m, m + 2, None);
        let mut order: Vec<_> = (0..m).collect();
        random.shuffle(&mut order);
        for &i in &order {
            lu_list_add(i, column_counts[i as usize], &mut cf, &mut cb, m, None);
        }
        random.shuffle(&mut order);
        for &i in &order {
            lu_list_add(i, row_counts[i as usize], &mut rf, &mut rb, m, None);
        }
        let (mut cpp_rf, mut cpp_rb) = (rf.clone(), rb.clone());
        let search_rows = trial % 2 == 0;
        let mut probe = Markowitz {
            m,
            begin: &begin,
            end: &end,
            index: &index,
            value: &value,
            colcount_flink: &cf,
            rowcount_flink: &mut rf,
            rowcount_blink: &mut rb,
            colmax: &colmax,
            abstol: 1e-8,
            reltol: [0.05, 0.5, 0.97][trial % 3],
            maxsearch: 1 + random.integer_sup(m),
            search_rows,
            min_colnz: 1,
            min_rownz: 1,
            nsearch_pivot: 3,
        };
        let mut expected = [0, 0, probe.min_colnz, probe.min_rownz, probe.nsearch_pivot];
        // The row and column files encode the same matrix and have matching counts.
        unsafe {
            phase10a_markowitz(
                m,
                begin.as_ptr(),
                end.as_ptr(),
                index.as_ptr(),
                value.as_ptr(),
                colmax.as_ptr(),
                cf.as_ptr(),
                cpp_rf.as_mut_ptr(),
                cpp_rb.as_mut_ptr(),
                probe.abstol,
                probe.reltol,
                probe.maxsearch,
                LuInt::from(search_rows),
                expected.as_mut_ptr(),
            )
        };
        let (i, j) = lu_markowitz(&mut probe);
        assert_eq!(
            [i, j, probe.min_colnz, probe.min_rownz, probe.nsearch_pivot],
            expected,
            "trial {trial}"
        );
        assert_eq!(rf, cpp_rf, "row forward list trial {trial}");
        assert_eq!(rb, cpp_rb, "row backward list trial {trial}");
    }
}

#[repr(C)]
struct CppSingletonState {
    pinv: *mut LuInt,
    qinv: *mut LuInt,
    l_begin: *mut LuInt,
    l_index: *mut LuInt,
    l_value: *mut f64,
    u_begin: *mut LuInt,
    u_index: *mut LuInt,
    u_value: *mut f64,
    col_pivot: *mut f64,
    w_begin: *mut LuInt,
    w_index: *mut LuInt,
    w_value: *mut f64,
    iwork: *mut LuInt,
}

extern "C" {
    fn phase10a_singletons(
        m: LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        lmem: LuInt,
        umem: LuInt,
        wmem: LuInt,
        nzbias: LuInt,
        abstol: f64,
        timed_out: bool,
        state: *const CppSingletonState,
        result: *mut LuInt,
    ) -> LuInt;
}

#[derive(Clone, Debug, PartialEq)]
struct SingletonStorage {
    pinv: Vec<LuInt>,
    qinv: Vec<LuInt>,
    l_begin: Vec<LuInt>,
    l_index: Vec<LuInt>,
    l_value: Vec<f64>,
    u_begin: Vec<LuInt>,
    u_index: Vec<LuInt>,
    u_value: Vec<f64>,
    col_pivot: Vec<f64>,
    w_begin: Vec<LuInt>,
    w_index: Vec<LuInt>,
    w_value: Vec<f64>,
    iwork: Vec<LuInt>,
}

#[test]
fn basiclu_singletons_match_in_both_pivot_orders_and_on_failure() {
    use highs_rust::ipm::basiclu::lu_singletons::{
        lu_singletons, SingletonFactors, SingletonMatrix, SingletonResult, SingletonWorkspace,
    };

    let mut random = HighsRandom::new(0x1409);
    for trial in 0..32 * scale() {
        let m = 1 + random.integer_sup(11);
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for j in 0..m {
            let choose_triangle = trial % 4;
            begin.push(index.len() as LuInt);
            for i in 0..m {
                if (i == j && trial % 5 != 0)
                    || (choose_triangle != 0
                        && (choose_triangle == 1 || i < j)
                        && random.integer_sup(4) == 0)
                {
                    index.push(i);
                    let x = random.fraction() - 0.5;
                    value.push(if (i + j) % 4 == 0 { x * 1.0e-12 } else { x });
                }
            }
            end.push(index.len() as LuInt);
        }
        let nnz = index.len() as LuInt;
        let (mut lmem, mut umem, mut wmem) = (nnz, nnz, nnz);
        match trial % 8 {
            1 if nnz > 0 => index[0] = m,
            2 if nnz > 0 => end[0] = begin[0] - 1,
            3 if nnz > 0 => {
                lmem = nnz - 1;
                umem = nnz / 2;
                wmem = 0;
            }
            4 => {
                if let Some(col) = (0..m as usize).find(|&j| end[j] - begin[j] >= 2) {
                    index[begin[col] as usize + 1] = index[begin[col] as usize];
                }
            }
            _ => {}
        }
        let matrix = SingletonMatrix {
            begin: &begin,
            end: &end,
            index: &index,
            value: &value,
        };
        let dim = m as usize;
        let abstol = if trial % 3 == 0 { 0.0 } else { 1e-8 };
        let nzbias = if trial & 1 == 0 { 1 } else { -1 };
        let timed_out = trial % 8 == 5;
        let mut rust = SingletonStorage {
            pinv: vec![-9; dim],
            qinv: vec![-9; dim],
            l_begin: vec![-9; dim + 1],
            l_index: vec![-9; lmem as usize],
            l_value: vec![f64::NEG_INFINITY; lmem as usize],
            u_begin: vec![-9; dim + 1],
            u_index: vec![-9; umem as usize],
            u_value: vec![f64::NEG_INFINITY; umem as usize],
            col_pivot: vec![-5.0; dim],
            w_begin: vec![-9; dim + 1],
            w_index: vec![-9; wmem as usize],
            w_value: vec![f64::NEG_INFINITY; wmem as usize],
            iwork: vec![-9; dim * 2],
        };
        let mut cpp = rust.clone();
        let (iset, queue) = rust.iwork.split_at_mut(dim);
        let mut workspace = SingletonWorkspace {
            begin: &mut rust.w_begin,
            index: &mut rust.w_index,
            value: &mut rust.w_value,
            iset,
            queue,
        };
        let mut factors = SingletonFactors {
            pinv: &mut rust.pinv,
            qinv: &mut rust.qinv,
            l_begin_p: &mut rust.l_begin,
            l_index: &mut rust.l_index,
            l_value: &mut rust.l_value,
            u_begin: &mut rust.u_begin,
            u_index: &mut rust.u_index,
            u_value: &mut rust.u_value,
            col_pivot: &mut rust.col_pivot,
        };
        let rust_status = lu_singletons(
            &matrix,
            &mut factors,
            &mut workspace,
            nzbias,
            abstol,
            || timed_out,
        );
        let cpp_state = cpp.ffi();
        let mut report = [0; 5];
        // The layout includes room for all sentinels. The invalid cases are checked
        // by lu_singletons before using the out-of-range data.
        let status = unsafe {
            phase10a_singletons(
                m,
                begin.as_ptr(),
                end.as_ptr(),
                index.as_ptr(),
                value.as_ptr(),
                lmem,
                umem,
                wmem,
                nzbias,
                abstol,
                timed_out,
                &cpp_state,
                report.as_mut_ptr(),
            )
        };
        let [rank, matrix_nz, l, u, w] = report;
        let expected = match status {
            0 => SingletonResult::Ok { rank, matrix_nz },
            1 => SingletonResult::Reallocate { l, u, w },
            3 => SingletonResult::Timeout,
            -4 => SingletonResult::InvalidArgument,
            other => panic!("unexpected status {other} on trial {trial}"),
        };
        assert_eq!(rust_status, expected, "trial {trial}");
        assert_eq!(rust, cpp, "trial {trial}");
        for (r, c) in [
            (&rust.l_value, &cpp.l_value),
            (&rust.u_value, &cpp.u_value),
            (&rust.col_pivot, &cpp.col_pivot),
            (&rust.w_value, &cpp.w_value),
        ] {
            assert!(
                r.iter().zip(c).all(|(&x, &y)| x.to_bits() == y.to_bits()),
                "trial {trial}"
            );
        }
        if let SingletonResult::Ok { rank, matrix_nz } = rust_status {
            compare_bump_setup(&matrix, &rust, rank, matrix_nz, trial);
            compare_factor_assembly(&rust, rank, matrix_nz, trial);
        }
    }
}

extern "C" {
    fn phase10a_setup_bump(
        m: LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        rank: LuInt,
        matrix_nz: LuInt,
        wmem: LuInt,
        abstol: f64,
        pad: LuInt,
        stretch: f64,
        timed_out: bool,
        factors: *const CppSingletonState,
        w_end: *mut LuInt,
        w_flink: *mut LuInt,
        w_blink: *mut LuInt,
        counts: *mut LuInt,
        work: *mut LuInt,
        report: *mut LuInt,
    ) -> LuInt;
}

impl SingletonStorage {
    fn ffi(&mut self) -> CppSingletonState {
        CppSingletonState {
            pinv: self.pinv.as_mut_ptr(),
            qinv: self.qinv.as_mut_ptr(),
            l_begin: self.l_begin.as_mut_ptr(),
            l_index: self.l_index.as_mut_ptr(),
            l_value: self.l_value.as_mut_ptr(),
            u_begin: self.u_begin.as_mut_ptr(),
            u_index: self.u_index.as_mut_ptr(),
            u_value: self.u_value.as_mut_ptr(),
            col_pivot: self.col_pivot.as_mut_ptr(),
            w_begin: self.w_begin.as_mut_ptr(),
            w_index: self.w_index.as_mut_ptr(),
            w_value: self.w_value.as_mut_ptr(),
            iwork: self.iwork.as_mut_ptr(),
        }
    }
}

fn compare_bump_setup(
    matrix: &highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix<'_>,
    storage: &SingletonStorage,
    rank: LuInt,
    matrix_nz: LuInt,
    trial: usize,
) {
    use highs_rust::ipm::basiclu::lu_setup_bump::{
        lu_setup_bump, BumpFile, BumpInfo, BumpOptions, BumpPivots, BumpSetup, CountLists,
    };

    let m = matrix.begin.len() as LuInt;
    let dim = (2 * m + 1) as usize;
    let count_dim = dim + 1;
    let wmem = if trial % 13 == 0 {
        0
    } else {
        6 * (matrix_nz + 4 * m)
    };
    let mut store = storage.clone();
    store.w_begin.resize(dim, -7);
    store.w_index.resize(wmem as usize, -7);
    store.w_value.resize(wmem as usize, -7.0);
    let mut cpp_store = store.clone();
    let mut w_end = vec![-7; dim];
    let (mut w_flink, mut w_blink) = (w_end.clone(), w_end.clone());
    let (mut c_end, mut c_flink, mut c_blink) = (w_end.clone(), w_end.clone(), w_end.clone());
    let mut counts = vec![-2; 4 * count_dim];
    let mut c_counts = counts.clone();
    let (mut work, mut c_work) = (vec![0; m as usize], vec![0; m as usize]);

    let mut pivots = BumpPivots {
        rank,
        matrix_nz,
        pinv: &store.pinv,
        qinv: &store.qinv,
        l_begin_p: &store.l_begin,
        u_begin: &store.u_begin,
        col_pivot: &mut store.col_pivot,
    };
    let mut file = BumpFile {
        begin: &mut store.w_begin,
        end: &mut w_end,
        flink: &mut w_flink,
        blink: &mut w_blink,
        index: &mut store.w_index,
        value: &mut store.w_value,
    };
    let (cf, rest) = counts.split_at_mut(count_dim);
    let (cb, rest) = rest.split_at_mut(count_dim);
    let (rf, rb) = rest.split_at_mut(count_dim);
    let mut col = CountLists {
        flink: cf,
        blink: cb,
    };
    let mut row = CountLists {
        flink: rf,
        blink: rb,
    };
    let options = BumpOptions {
        abstol: [1e-14, 1e-9, 0.125][trial % 3],
        pad: (trial % 5) as LuInt,
        stretch: [0.0, 0.3, 0.5][trial % 3],
    };
    let timed_out = trial % 17 == 0;
    let setup = lu_setup_bump(
        matrix,
        &mut pivots,
        &mut file,
        &mut col,
        &mut row,
        &mut work,
        &options,
        || timed_out,
    );
    let cpp_state = cpp_store.ffi();
    let mut raw = [-1; 5];
    // The rank, factor starts and pivot vectors come from the singleton oracle.
    let status = unsafe {
        phase10a_setup_bump(
            m,
            matrix.begin.as_ptr(),
            matrix.end.as_ptr(),
            matrix.index.as_ptr(),
            matrix.value.as_ptr(),
            rank,
            matrix_nz,
            wmem,
            options.abstol,
            options.pad,
            options.stretch,
            timed_out,
            &cpp_state,
            c_end.as_mut_ptr(),
            c_flink.as_mut_ptr(),
            c_blink.as_mut_ptr(),
            c_counts.as_mut_ptr(),
            c_work.as_mut_ptr(),
            raw.as_mut_ptr(),
        )
    };
    let [nz, size, min_colnz, min_rownz, w] = raw;
    let expected = BumpInfo {
        nz,
        size,
        min_colnz,
        min_rownz,
    };
    let expected = match status {
        0 => BumpSetup::Ok(expected),
        1 => BumpSetup::Reallocate { w },
        3 => BumpSetup::Timeout(expected),
        _ => panic!("BasicLU setup status {status}, trial {trial}"),
    };
    assert_eq!(setup, expected, "trial {trial}");
    assert_eq!(store, cpp_store, "trial {trial}");
    assert_eq!(w_end, c_end);
    assert_eq!(w_flink, c_flink);
    assert_eq!(w_blink, c_blink);
    assert_eq!(counts, c_counts);
    assert_eq!(work, c_work);
}

extern "C" {
    fn phase10a_residual(
        f: *const CppDenseFactors,
        m: LuInt,
        rank: LuInt,
        p: *mut LuInt,
        q: *mut LuInt,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        rhs: *mut f64,
        lhs: *mut f64,
        out: *mut f64,
    );
}

#[test]
fn basiclu_residual_test_matches_reference_on_exact_and_perturbed_factors() {
    use highs_rust::ipm::basiclu::lu_residual_test::lu_residual_test;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix;

    let mut random = HighsRandom::new(0x9642);
    for trial in 0..16 * scale() {
        let f = test_factors(0);
        let mut p = [0, 2, 1, 3];
        let mut q = [0, 1, 2, 3];
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for &pv in &p {
            // Recover each column of B = L*U in the reference's mapped column
            // order independently of its test solve.
            let i_pivot = pv as usize;
            let mut u = [0.0; 4];
            u[i_pivot] = f.row_pivot[i_pivot];
            let mut loc = f.u_begin[i_pivot] as usize;
            while f.u_index[loc] >= 0 {
                u[f.u_index[loc] as usize] = f.u_value[loc];
                loc += 1;
            }
            let mut b = u;
            for k in 0..4 {
                let mut loc = f.l_begin_p[k] as usize;
                while f.l_index[loc] >= 0 {
                    b[f.l_index[loc] as usize] += u[f.p[k] as usize] * f.l_value[loc];
                    loc += 1;
                }
            }
            begin.push(index.len() as LuInt);
            for (i, &v) in b.iter().enumerate() {
                if v != 0.0 {
                    index.push(i as LuInt);
                    value.push(v);
                }
            }
            end.push(index.len() as LuInt);
        }
        let rank: LuInt = if trial % 2 == 0 {
            4
        } else {
            random.integer_sup(4)
        };
        let perturbed = trial % 4 == 2;
        if perturbed {
            value[trial % index.len()] += 0.0625 + random.fraction();
        }
        let matrix = SingletonMatrix {
            begin: &begin,
            end: &end,
            index: &index,
            value: &value,
        };
        let (mut rhs, mut lhs) = ([0.0; 4], [42.0; 4]);
        let (mut c_rhs, mut c_lhs) = (rhs, lhs);
        let cpp = cpp_factors(&f);
        let (residual, one, inf) = lu_residual_test(&matrix, &f, rank, &p, &q, &mut rhs, &mut lhs);
        let mut c = [0.0; 3];
        // Layout dimensions follow the fixed factor fixture and its dense product.
        unsafe {
            phase10a_residual(
                &cpp,
                4,
                rank,
                p.as_mut_ptr(),
                q.as_mut_ptr(),
                begin.as_ptr(),
                end.as_ptr(),
                index.as_ptr(),
                value.as_ptr(),
                c_rhs.as_mut_ptr(),
                c_lhs.as_mut_ptr(),
                c.as_mut_ptr(),
            )
        };
        assert_eq!(
            [residual, one, inf].map(f64::to_bits),
            c.map(f64::to_bits),
            "trial {trial}"
        );
        assert_eq!(rhs.map(f64::to_bits), c_rhs.map(f64::to_bits));
        assert_eq!(lhs.map(f64::to_bits), c_lhs.map(f64::to_bits));
        if rank == 4 && !perturbed {
            assert!(residual < 1e-14);
        }
        if perturbed {
            assert!(residual > 1e-6);
        }
    }
}

extern "C" {
    fn phase10a_build_factors(
        m: LuInt,
        rank: LuInt,
        lmem: LuInt,
        umem: LuInt,
        wmem: LuInt,
        pad: LuInt,
        stretch: f64,
        timed_out: bool,
        factors: *const CppSingletonState,
        indices: *mut LuInt,
        row_pivot: *mut f64,
        report: *mut LuInt,
        bounds: *mut f64,
    ) -> LuInt;
}

fn compare_factor_assembly(
    storage: &SingletonStorage,
    rank: LuInt,
    matrix_nz: LuInt,
    trial: usize,
) {
    use highs_rust::ipm::basiclu::lu_build_factors::{
        lu_build_factors, BuildFactors, FactorIndices, FactorInfo,
    };
    use highs_rust::ipm::basiclu::lu_setup_bump::BumpFile;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonFactors;

    let m = storage.pinv.len();
    let stride = m + 1;
    let ample = 8 * (matrix_nz as usize + m);
    let mut store = storage.clone();
    if trial % 7 != 0 {
        store.l_index.resize(ample, -2);
        store.l_value.resize(ample, -2.);
        store.u_index.resize(ample, -3);
        store.u_value.resize(ample, -3.);
        store.w_index.resize(ample, -4);
        store.w_value.resize(ample, -4.);
    }
    let mut c = store.clone();
    let mut raw_indices = vec![-5; 10 * stride];
    let mut c_indices = raw_indices.clone();
    let mut chunks = raw_indices.chunks_exact_mut(stride);
    let mut row_pivot = vec![-7.0; m];
    let mut c_row_pivot = row_pivot.clone();
    let mut indices = FactorIndices {
        pivotrow: chunks.next().unwrap(),
        pivotcol: chunks.next().unwrap(),
        p: chunks.next().unwrap(),
        l_begin: chunks.next().unwrap(),
        lt_begin: chunks.next().unwrap(),
        lt_begin_p: chunks.next().unwrap(),
        r_begin: chunks.next().unwrap(),
        row_pivot: &mut row_pivot,
    };
    let mut file = BumpFile {
        begin: &mut store.w_begin,
        end: chunks.next().unwrap(),
        flink: chunks.next().unwrap(),
        blink: chunks.next().unwrap(),
        index: &mut store.w_index,
        value: &mut store.w_value,
    };
    let mut factors = SingletonFactors {
        pinv: &mut store.pinv,
        qinv: &mut store.qinv,
        l_begin_p: &mut store.l_begin,
        l_index: &mut store.l_index,
        l_value: &mut store.l_value,
        u_begin: &mut store.u_begin,
        u_index: &mut store.u_index,
        u_value: &mut store.u_value,
        col_pivot: &mut store.col_pivot,
    };
    let pad = (trial % 8) as LuInt;
    let stretch = [0.0, 0.3, 0.5][trial % 3];
    let timed_out = trial % 17 == 0;
    let result = lu_build_factors(
        rank,
        &mut factors,
        &mut indices,
        &mut file,
        &mut store.iwork,
        pad,
        stretch,
        || timed_out,
    );
    let (mut c_report, mut c_bounds) = ([-1; 7], [-8.0; 2]);
    let c_state = c.ffi();
    // The FFI arrays use the already-qualified singleton factor order and
    // retain the same aliasing between the inverse permutations and pmap/qmap.
    let code = unsafe {
        phase10a_build_factors(
            m as LuInt,
            rank,
            c.l_index.len() as LuInt,
            c.u_index.len() as LuInt,
            c.w_index.len() as LuInt,
            pad,
            stretch,
            timed_out,
            &c_state,
            c_indices.as_mut_ptr(),
            c_row_pivot.as_mut_ptr(),
            c_report.as_mut_ptr(),
            c_bounds.as_mut_ptr(),
        )
    };
    let [l_nz, u_nz, r_nz, pivot_len, l, u, w] = c_report;
    let expected = FactorInfo {
        l_nz,
        u_nz,
        r_nz,
        pivot_len,
        min_pivot: c_bounds[0],
        max_pivot: c_bounds[1],
    };
    let expected = match code {
        0 => BuildFactors::Ok(expected),
        1 => BuildFactors::Reallocate { l, u, w },
        3 => BuildFactors::Timeout(expected),
        _ => panic!("BasicLU factor assembly status {code}, trial {trial}"),
    };
    assert_eq!(result, expected, "factor assembly trial {trial}");
    assert_eq!(store, c, "factor assembly trial {trial}");
    assert_eq!(raw_indices, c_indices, "factor assembly trial {trial}");
    assert!(row_pivot
        .iter()
        .zip(&c_row_pivot)
        .all(|(&x, &y)| x.to_bits() == y.to_bits()));
}

extern "C" {
    fn phase10a_eliminate(
        m: LuInt,
        lmem: LuInt,
        umem: LuInt,
        wmem: LuInt,
        pad: LuInt,
        stretch: f64,
        droptol: f64,
        abstol: f64,
        reltol: f64,
        maxsearch: LuInt,
        search_rows: bool,
        timed_out: bool,
        whole_bump: bool,
        factors: *const CppSingletonState,
        w_end: *mut LuInt,
        w_flink: *mut LuInt,
        w_blink: *mut LuInt,
        counts: *mut LuInt,
        marked: *mut LuInt,
        work0: *mut f64,
        cancellation_bits: *mut f64,
        result: *mut LuInt,
    ) -> LuInt;
}

#[derive(Clone, Debug)]
struct EliminationFixture {
    factors: SingletonStorage,
    w_end: Vec<LuInt>,
    w_flink: Vec<LuInt>,
    w_blink: Vec<LuInt>,
    counts: Vec<LuInt>,
    marked: Vec<LuInt>,
    work: Vec<f64>,
    cancelled: Vec<u64>,
    report: [LuInt; 13],
}

impl EliminationFixture {
    fn new(
        matrix: &highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix<'_>,
        lmem: usize,
        umem: usize,
        wmem: usize,
        pad: LuInt,
        stretch: f64,
        abstol: f64,
    ) -> Self {
        use highs_rust::ipm::basiclu::lu_setup_bump::{
            lu_setup_bump, BumpFile, BumpOptions, BumpPivots, BumpSetup, CountLists,
        };
        let m = matrix.begin.len();
        let stride = 2 * m + 2;
        let mut f = Self {
            factors: SingletonStorage {
                pinv: vec![-1; m],
                qinv: vec![-1; m],
                l_begin: vec![0; m + 1],
                l_index: vec![-11; lmem],
                l_value: vec![23.0; lmem],
                u_begin: vec![0; m + 1],
                u_index: vec![-12; umem],
                u_value: vec![29.0; umem],
                col_pivot: vec![-17.0; m],
                w_begin: vec![-1; 2 * m + 1],
                w_index: vec![-13; wmem],
                w_value: vec![31.0; wmem],
                iwork: vec![0; 2 * m],
            },
            w_end: vec![-1; 2 * m + 1],
            w_flink: vec![-1; 2 * m + 1],
            w_blink: vec![-1; 2 * m + 1],
            counts: vec![-2; 4 * stride],
            marked: vec![0; m],
            work: vec![0.0; m],
            cancelled: vec![0; m],
            report: [0; 13],
        };
        let stor = &mut f.factors;
        let mut pivots = BumpPivots {
            rank: 0,
            matrix_nz: matrix.index.len() as LuInt,
            pinv: &stor.pinv,
            qinv: &stor.qinv,
            l_begin_p: &stor.l_begin,
            u_begin: &stor.u_begin,
            col_pivot: &mut stor.col_pivot,
        };
        let mut file = BumpFile {
            begin: &mut stor.w_begin,
            end: &mut f.w_end,
            flink: &mut f.w_flink,
            blink: &mut f.w_blink,
            index: &mut stor.w_index,
            value: &mut stor.w_value,
        };
        let (col_flink, rest) = f.counts.split_at_mut(stride);
        let (col_blink, rest) = rest.split_at_mut(stride);
        let (row_flink, row_blink) = rest.split_at_mut(stride);
        let result = lu_setup_bump(
            matrix,
            &mut pivots,
            &mut file,
            &mut CountLists {
                flink: col_flink,
                blink: col_blink,
            },
            &mut CountLists {
                flink: row_flink,
                blink: row_blink,
            },
            &mut f.marked,
            &BumpOptions {
                abstol,
                pad,
                stretch,
            },
            || false,
        );
        let BumpSetup::Ok(info) = result else {
            panic!("setup bump: {result:?}")
        };
        f.report[..6].copy_from_slice(&[0, 0, -1, -1, info.min_colnz, info.min_rownz]);
        f
    }

    fn grow(&mut self, l: LuInt, u: LuInt, w: LuInt) {
        let f = &mut self.factors;
        f.l_index.resize(f.l_index.len() + l as usize, -11);
        f.l_value.resize(f.l_value.len() + l as usize, 23.0);
        f.u_index.resize(f.u_index.len() + u as usize, -12);
        f.u_value.resize(f.u_value.len() + u as usize, 29.0);
        f.w_index.resize(f.w_index.len() + w as usize, -13);
        f.w_value.resize(f.w_value.len() + w as usize, 31.0);
        self.w_end[2 * f.pinv.len()] = f.w_index.len() as LuInt;
    }

    fn eliminate(
        &mut self,
        options: &highs_rust::ipm::basiclu::lu_pivot::PivotOptions,
        search: &highs_rust::ipm::basiclu::lu_factorize_bump::SearchOptions,
        timed_out: bool,
        whole_bump: bool,
    ) -> (LuInt, usize) {
        use highs_rust::ipm::basiclu::lu_factorize_bump::{
            lu_factorize_bump, BumpState, BumpStatus,
        };
        use highs_rust::ipm::basiclu::lu_pivot::{
            lu_pivot, Elimination, PivotStats, PivotStatus, PivotWorkspace,
        };
        use highs_rust::ipm::basiclu::lu_setup_bump::{BumpFile, CountLists};
        use highs_rust::ipm::basiclu::lu_singletons::SingletonFactors;

        let f = &mut self.factors;
        let stride = 2 * f.pinv.len() + 2;
        let (col_flink, rest) = self.counts.split_at_mut(stride);
        let (col_blink, rest) = rest.split_at_mut(stride);
        let (row_flink, row_blink) = rest.split_at_mut(stride);
        let mut col = CountLists {
            flink: col_flink,
            blink: col_blink,
        };
        let mut row = CountLists {
            flink: row_flink,
            blink: row_blink,
        };
        let mut file = BumpFile {
            begin: &mut f.w_begin,
            end: &mut self.w_end,
            flink: &mut self.w_flink,
            blink: &mut self.w_blink,
            index: &mut f.w_index,
            value: &mut f.w_value,
        };
        let mut factors = SingletonFactors {
            pinv: &mut f.pinv,
            qinv: &mut f.qinv,
            l_begin_p: &mut f.l_begin,
            l_index: &mut f.l_index,
            l_value: &mut f.l_value,
            u_begin: &mut f.u_begin,
            u_index: &mut f.u_index,
            u_value: &mut f.u_value,
            col_pivot: &mut f.col_pivot,
        };
        let mut workspace = PivotWorkspace {
            marked: &mut self.marked,
            work: &mut self.work,
            cancelled: &mut self.cancelled,
        };
        let [rank, rankdef, pivot_row, pivot_col, min_colnz, min_rownz, nsearch_pivot, nexpand, ngarbage, factor_flops, ..] =
            self.report;
        let mut state = BumpState {
            rank,
            rankdef,
            pivot_row,
            pivot_col,
        };
        let mut stats = PivotStats {
            min_colnz,
            min_rownz,
            nsearch_pivot,
            nexpand,
            ngarbage,
            factor_flops,
        };
        let mut elimination = Elimination {
            factors: &mut factors,
            file: &mut file,
            col: &mut col,
            row: &mut row,
            workspace: &mut workspace,
            stats: &mut stats,
            options,
        };
        let mut clock_reads = 0;
        let status = if whole_bump {
            lu_factorize_bump(&mut elimination, &mut state, search, || {
                clock_reads += 1;
                timed_out
            })
        } else {
            match lu_pivot(&mut elimination, rank, pivot_row, pivot_col) {
                PivotStatus::Ok => BumpStatus::Ok,
                PivotStatus::Reallocate { l, u, w } => BumpStatus::Reallocate { l, u, w },
            }
        };
        let (code, l, u, w) = match status {
            BumpStatus::Ok => (0, 0, 0, 0),
            BumpStatus::Reallocate { l, u, w } => (1, l, u, w),
            BumpStatus::Timeout => (3, 0, 0, 0),
        };
        self.report = [
            state.rank,
            state.rankdef,
            state.pivot_row,
            state.pivot_col,
            stats.min_colnz,
            stats.min_rownz,
            stats.nsearch_pivot,
            stats.nexpand,
            stats.ngarbage,
            stats.factor_flops,
            l,
            u,
            w,
        ];
        (code, clock_reads)
    }

    fn cpp_eliminate(
        &mut self,
        options: &highs_rust::ipm::basiclu::lu_pivot::PivotOptions,
        search: &highs_rust::ipm::basiclu::lu_factorize_bump::SearchOptions,
        timed_out: bool,
        whole_bump: bool,
    ) -> LuInt {
        let f = &mut self.factors;
        let c_state = f.ffi();
        // These contiguous arrays use the layouts from lu_setup_bump and the
        // width-specific C ABI. The reference aliases an aligned f64 area to u64.
        unsafe {
            phase10a_eliminate(
                f.pinv.len() as LuInt,
                f.l_index.len() as LuInt,
                f.u_index.len() as LuInt,
                f.w_index.len() as LuInt,
                options.pad,
                options.stretch,
                options.droptol,
                options.abstol,
                search.reltol,
                search.maxsearch,
                search.search_rows,
                timed_out,
                whole_bump,
                &c_state,
                self.w_end.as_mut_ptr(),
                self.w_flink.as_mut_ptr(),
                self.w_blink.as_mut_ptr(),
                self.counts.as_mut_ptr(),
                self.marked.as_mut_ptr(),
                self.work.as_mut_ptr(),
                self.cancelled.as_mut_ptr().cast(),
                self.report.as_mut_ptr(),
            )
        }
    }

    fn compare(&self, cpp: &Self, case: &str) {
        assert_eq!(self.report, cpp.report, "report {case}");
        assert_eq!(self.w_end, cpp.w_end, "file ends {case}");
        assert_eq!(self.w_flink, cpp.w_flink, "file next {case}");
        assert_eq!(self.w_blink, cpp.w_blink, "file prev {case}");
        assert_eq!(self.counts, cpp.counts, "lists {case}");
        assert_eq!(self.marked, cpp.marked, "marks {case}");
        assert_eq!(self.cancelled, cpp.cancelled, "cancelled {case}");
        let a = &self.factors;
        let b = &cpp.factors;
        for (x, y) in [
            (&a.pinv, &b.pinv),
            (&a.qinv, &b.qinv),
            (&a.l_begin, &b.l_begin),
            (&a.u_begin, &b.u_begin),
            (&a.w_begin, &b.w_begin),
            (&a.l_index, &b.l_index),
            (&a.u_index, &b.u_index),
            (&a.w_index, &b.w_index),
        ] {
            assert!(x == y, "factor indices {case}");
        }
        for (x, y) in [
            (&a.l_value, &b.l_value),
            (&a.u_value, &b.u_value),
            (&a.w_value, &b.w_value),
            (&a.col_pivot, &b.col_pivot),
            (&self.work, &cpp.work),
        ] {
            let mismatch = x
                .iter()
                .zip(y)
                .position(|(&x, &y)| x.to_bits() != y.to_bits());
            assert!(mismatch.is_none(), "factor value at {mismatch:?}, {case}");
        }
    }
}

#[test]
fn basiclu_all_pivot_kernels_match_including_capacity_retry() {
    use highs_rust::ipm::basiclu::lu_factorize_bump::SearchOptions;
    use highs_rust::ipm::basiclu::lu_pivot::PivotOptions;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix;
    let mut random = HighsRandom::new(0x10ac);
    let search = SearchOptions {
        reltol: 0.1,
        maxsearch: 3,
        search_rows: true,
    };
    for trial in 0..(16 * scale()) {
        // Explicit pivot and row/column lengths admit each dispatch kernel.
        let kind = trial % 8;
        let m = if kind >= 5 { 70 } else { 6 };
        let pivot_row = 2;
        let pivot_col = 3;
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for j in 0..m {
            begin.push(index.len() as LuInt);
            for i in 0..m {
                let allowed = if (i, j) == (pivot_row, pivot_col) {
                    true
                } else if i == pivot_row {
                    kind != 0 && (j == 0 || j == 4 || kind == 7)
                } else if j == pivot_col {
                    match kind {
                        1 => false,
                        2 => i == 1,
                        3 => i == 1 || i == 4,
                        4 => i != 5,
                        5 => i <= 64,
                        6 => i <= 65,
                        7 => i <= 66,
                        _ => true,
                    }
                } else {
                    i == j || random.integer_sup(7) == 0
                };
                if allowed {
                    index.push(i);
                    let x = if (i, j) == (pivot_row, pivot_col) {
                        8.0
                    } else {
                        (random.integer_sup(31) as f64 - 17.0) * 0.125
                    };
                    value.push(x);
                }
            }
            end.push(index.len() as LuInt);
        }
        let matrix = SingletonMatrix {
            begin: &begin,
            end: &end,
            index: &index,
            value: &value,
        };
        let pad = (trial % 3) as LuInt;
        let stretch = [0.0, 0.25, 0.5][trial % 3];
        let need =
            2 * (index.len() as f64 + stretch * index.len() as f64 + (m * pad) as f64) as usize;
        let options = PivotOptions {
            abstol: 1e-14,
            droptol: [0.0, 1e-12, 0.15][trial % 3],
            pad,
            stretch,
        };
        let mut rust = EliminationFixture::new(&matrix, 0, 0, need, pad, stretch, options.abstol);
        rust.report[2..4].copy_from_slice(&[pivot_row, pivot_col]);
        let mut cpp = rust.clone();
        let mut retries = 0;
        for attempt in 0..5 {
            let status = rust.eliminate(&options, &search, false, false).0;
            let cpp_status = cpp.cpp_eliminate(&options, &search, false, false);
            let case = format!("trial {trial}, attempt {attempt}");
            assert_eq!(status, cpp_status, "{case}");
            rust.compare(&cpp, &case);
            if status == 0 {
                break;
            }
            assert_eq!(status, 1, "{case}");
            let [l, u, w] = rust.report[10..13].try_into().unwrap();
            assert!(l > 0 || u > 0 || w > 0, "{case}");
            rust.grow(l, u, w);
            cpp.grow(l, u, w);
            retries += 1;
        }
        assert!((1..5).contains(&retries));
        assert_eq!(
            rust.report[10..13],
            [0, 0, 0],
            "completed pivot trial {trial}"
        );
    }
}

#[test]
fn basiclu_full_bump_matches_reference_and_periodic_stop() {
    use highs_rust::ipm::basiclu::lu_factorize_bump::SearchOptions;
    use highs_rust::ipm::basiclu::lu_pivot::PivotOptions;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix;

    let mut random = HighsRandom::new(0x2a17);
    for trial in 0..(12 * scale()) {
        let timeout = trial % 4 == 0;
        let m = if timeout {
            23
        } else {
            2 + random.integer_sup(17)
        };
        let mut begin = Vec::new();
        let mut end = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for j in 0..m {
            begin.push(index.len() as LuInt);
            for i in 0..m {
                if (trial % 7 != 0 || j > 1) && (i == j || random.integer_sup(3) == 0) {
                    index.push(i);
                    value.push((random.integer_sup(34) as f64 - 15.0) * 0.25);
                }
            }
            end.push(index.len() as LuInt);
        }
        let matrix = SingletonMatrix {
            begin: &begin,
            end: &end,
            index: &index,
            value: &value,
        };
        let search = SearchOptions {
            reltol: 0.1,
            maxsearch: 1 + random.integer_sup(8),
            search_rows: trial & 1 == 0,
        };
        let options = PivotOptions {
            abstol: 1.0e-14,
            droptol: 1.0e-12,
            pad: 1,
            stretch: 0.25,
        };
        let ample = 8 * m as usize * m as usize;
        let mut rust =
            EliminationFixture::new(&matrix, ample, ample, ample, 1, 0.25, options.abstol);
        let mut cpp = rust.clone();
        let (status, clock_reads) = rust.eliminate(&options, &search, timeout, true);
        let cstatus = cpp.cpp_eliminate(&options, &search, timeout, true);
        assert_eq!(status, cstatus, "trial {trial}");
        assert_eq!(status, if timeout { 3 } else { 0 });
        assert_eq!(
            rust.report[0] + rust.report[1],
            if timeout { 20 } else { m }
        );
        assert_eq!(clock_reads, usize::from(timeout));
        rust.compare(&cpp, &format!("full bump trial {trial}"));
    }
}

type CObjectHandle = *mut std::ffi::c_void;

extern "C" {
    fn phase10a_object_new(m: LuInt, sparse: f64, compression: f64, growth: f64) -> CObjectHandle;
    fn phase10a_object_free(object: CObjectHandle);
    fn phase10a_object_factorize(
        object: CObjectHandle,
        begin: *const LuInt,
        end: *const LuInt,
        index: *const LuInt,
        value: *const f64,
        timed_out: bool,
    ) -> LuInt;
    fn phase10a_object_factors(
        object: CObjectHandle,
        row_perm: *mut LuInt,
        col_perm: *mut LuInt,
        lp: *mut LuInt,
        li: *mut LuInt,
        lx: *mut f64,
        up: *mut LuInt,
        ui: *mut LuInt,
        ux: *mut f64,
    ) -> LuInt;
    fn phase10a_object_dense(
        object: CObjectHandle,
        rhs: *const f64,
        lhs: *mut f64,
        trans: std::ffi::c_char,
    ) -> LuInt;
    fn phase10a_object_sparse(
        object: CObjectHandle,
        nrhs: LuInt,
        irhs: *const LuInt,
        xrhs: *const f64,
        trans: std::ffi::c_char,
        update: bool,
        want_solution: bool,
        nz: *mut LuInt,
        ilhs: *mut LuInt,
        lhs: *mut f64,
    ) -> LuInt;
    fn phase10a_object_update(object: CObjectHandle, tableau: f64) -> LuInt;
    fn phase10a_object_snapshot(object: CObjectHandle, out: *mut f64);
}

struct CBasicLu {
    handle: CObjectHandle,
    m: usize,
}

impl CBasicLu {
    fn new(m: usize, sparse: f64, compression: f64, growth: f64) -> Self {
        // Positive dimensions and thresholds in the public BasicLU range.
        let handle = unsafe { phase10a_object_new(m as LuInt, sparse, compression, growth) };
        assert!(!handle.is_null());
        Self { handle, m }
    }

    fn factorize(
        &mut self,
        matrix: &highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix<'_>,
        timed_out: bool,
    ) -> LuInt {
        // The FFI reads exactly m column ranges. Their referenced arrays are
        // live for the duration of this call.
        unsafe {
            phase10a_object_factorize(
                self.handle,
                matrix.begin.as_ptr(),
                matrix.end.as_ptr(),
                matrix.index.as_ptr(),
                matrix.value.as_ptr(),
                timed_out,
            )
        }
    }

    fn dense(&mut self, rhs: &[f64], trans: u8) -> (LuInt, Vec<f64>) {
        assert_eq!(rhs.len(), self.m);
        let mut lhs = vec![0.0; self.m];
        // The aliased BasicLU object is exclusively owned by this wrapper.
        let status = unsafe {
            phase10a_object_dense(
                self.handle,
                rhs.as_ptr(),
                lhs.as_mut_ptr(),
                trans as std::ffi::c_char,
            )
        };
        (status, lhs)
    }

    fn sparse(
        &mut self,
        irhs: &[LuInt],
        rhs: &[f64],
        trans: u8,
        update: bool,
        want: bool,
    ) -> (LuInt, Vec<LuInt>, Vec<f64>) {
        assert!(update && matches!(trans, b'T' | b't') || rhs.len() == irhs.len());
        let mut pattern = vec![-1; self.m];
        let mut value = vec![0.0; self.m];
        let mut nz = 0;
        // Inputs use the valid BasicLU index range. Solution buffers have m slots.
        let status = unsafe {
            phase10a_object_sparse(
                self.handle,
                irhs.len() as LuInt,
                irhs.as_ptr(),
                rhs.as_ptr(),
                trans as std::ffi::c_char,
                update,
                want,
                &mut nz,
                pattern.as_mut_ptr(),
                value.as_mut_ptr(),
            )
        };
        pattern.truncate(nz as usize);
        (status, pattern, value)
    }

    fn update(&mut self, tableau: f64) -> LuInt {
        // Both prepare calls must have succeeded to reach the update kernel.
        unsafe { phase10a_object_update(self.handle, tableau) }
    }

    fn snapshot(&self) -> [f64; 31] {
        let mut out = [0.0; 31];
        // The shim copies exactly the 31 scalar diagnostic slots.
        unsafe { phase10a_object_snapshot(self.handle, out.as_mut_ptr()) };
        out
    }
}

impl Drop for CBasicLu {
    fn drop(&mut self) {
        // The object has unique ownership and is released exactly once.
        unsafe { phase10a_object_free(self.handle) };
    }
}

type RustLu = highs_rust::ipm::basiclu::basiclu_object::BasicLu;

fn compare_snapshot(rust: &RustLu, cpp: &CBasicLu, label: &str) {
    let d = rust.diagnostics().expect("valid factorization");
    let s = rust.update_statistics();
    let expected = cpp.snapshot();
    let actual = [
        d.rank as f64,
        d.matrix_nz as f64,
        d.bump_nz as f64,
        d.bump_size as f64,
        d.info.l_nz as f64,
        d.info.u_nz as f64,
        d.info.r_nz as f64,
        d.info.min_pivot,
        d.info.max_pivot,
        d.pivot_stats.nsearch_pivot as f64,
        d.pivot_stats.nexpand as f64,
        d.pivot_stats.ngarbage as f64,
        d.pivot_stats.factor_flops as f64,
        d.nfactorize as f64,
        d.l_condition.0,
        d.l_condition.1,
        d.l_condition.2,
        d.u_condition.0,
        d.u_condition.1,
        d.u_condition.2,
        d.residual.0,
        d.residual.1,
        d.residual.2,
        rust.update_count() as f64,
        rust.forrest_update_count() as f64,
        s.nupdate_total as f64,
        s.nforrest_total as f64,
        s.nsymperm_total as f64,
        s.max_eta,
        s.pivot_error,
        rust.update_cost(),
    ];
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}, diagnostic {i}: {a} versus {b}"
        );
    }
}

fn compare_export(rust: &mut RustLu, cpp: &mut CBasicLu) {
    let m = cpp.m;
    let factors = rust.get_factors().expect("fresh factor exports");
    let mut rowperm = vec![-1; m];
    let mut colperm = vec![-1; m];
    let mut lp = vec![-1; m + 1];
    let mut li = vec![-1; factors.lower.index.len()];
    let mut lx = vec![-1.0; li.len()];
    let mut up = vec![-1; m + 1];
    let mut ui = vec![-1; factors.upper.index.len()];
    let mut ux = vec![-1.0; ui.len()];
    // The exported spans are sized using the already-matched diagnostic counts.
    let status = unsafe {
        phase10a_object_factors(
            cpp.handle,
            rowperm.as_mut_ptr(),
            colperm.as_mut_ptr(),
            lp.as_mut_ptr(),
            li.as_mut_ptr(),
            lx.as_mut_ptr(),
            up.as_mut_ptr(),
            ui.as_mut_ptr(),
            ux.as_mut_ptr(),
        )
    };
    assert_eq!(status, 0);
    assert_eq!(factors.row_perm, rowperm);
    assert_eq!(factors.col_perm, colperm);
    assert_eq!(factors.lower.start, lp);
    assert_eq!(factors.lower.index, li);
    assert_eq!(factors.upper.start, up);
    assert_eq!(factors.upper.index, ui);
    compare_bits(&factors.lower.value, &lx, "exported L");
    compare_bits(&factors.upper.value, &ux, "exported U");
}

fn compare_bits(rust: &[f64], cpp: &[f64], label: &str) {
    assert_eq!(rust.len(), cpp.len(), "{label}");
    for (i, (&a, &b)) in rust.iter().zip(cpp).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}, {i}: {a} versus {b}");
    }
}

fn check_residual(columns: &[Vec<f64>], rhs: &[f64], lhs: &[f64], trans: u8) {
    for (i, &b) in rhs.iter().enumerate() {
        let value: f64 = if trans == b'T' {
            columns[i].iter().zip(lhs).map(|(&a, &x)| a * x).sum()
        } else {
            columns.iter().zip(lhs).map(|(col, &x)| col[i] * x).sum()
        };
        let norm: f64 = lhs.iter().map(|x| x.abs()).sum();
        assert!(
            (value - b).abs() <= 2e-8 * (1.0 + norm + b.abs()),
            "residual for row {i}"
        );
    }
}

fn make_csc(columns: &[Vec<f64>]) -> (Vec<LuInt>, Vec<LuInt>, Vec<f64>) {
    let mut starts = Vec::new();
    let mut index = Vec::new();
    let mut value = Vec::new();
    for col in columns {
        starts.push(index.len() as LuInt);
        for (i, &x) in col.iter().enumerate() {
            if x != 0.0 {
                index.push(i as LuInt);
                value.push(x);
            }
        }
    }
    starts.push(index.len() as LuInt);
    (starts, index, value)
}

fn factorize_objects(
    rust: &mut RustLu,
    cpp: &mut CBasicLu,
    columns: &[Vec<f64>],
    timed_out: bool,
) -> LuInt {
    use highs_rust::ipm::basiclu::basiclu_object::FactorizationStatus;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix;

    let (starts, irhs, rhs) = make_csc(columns);
    let matrix = SingletonMatrix {
        begin: &starts[..cpp.m],
        end: &starts[1..],
        index: &irhs,
        value: &rhs,
    };
    let reference = cpp.factorize(&matrix, timed_out);
    let status = match rust.factorize(&matrix, || timed_out) {
        Ok(FactorizationStatus::Ok) => 0,
        Ok(FactorizationStatus::Singular) => 2,
        Ok(FactorizationStatus::Timeout) => 3,
        Err(e) => panic!("unexpected factorization error {e:?}"),
    };
    assert_eq!(status, reference);
    status
}

#[test]
fn basiclu_owned_factorize_export_solve_and_recover() {
    let mut random = HighsRandom::new(0xb50c);
    for trial in 0..(16 * scale()) {
        let m = 2 + random.integer_sup(11) as usize;
        let sparse = [0.0, 0.05, 0.7][trial % 3];
        let mut rust = RustLu::new(m as LuInt).unwrap();
        rust.options.sparse_threshold = sparse;
        let mut cpp = CBasicLu::new(m, sparse, 0.5, 1.5);
        let mut columns = vec![vec![0.0; m]; m];
        for (j, column) in columns.iter_mut().enumerate() {
            for (i, value) in column.iter_mut().enumerate() {
                if i == j {
                    *value = 8.0;
                } else if random.integer_sup(5) == 0 {
                    *value = (random.integer_sup(29) as f64 - 17.0) * 0.125;
                }
            }
        }
        // Replace a column to cover exported factors after a singular warning.
        if trial % 4 == 2 {
            columns[1].fill(0.0);
        }
        if trial % 3 == 1 {
            assert_eq!(factorize_objects(&mut rust, &mut cpp, &columns, true), 3);
            let mut lhs = vec![0.0; m];
            assert!(rust.solve_dense(&vec![1.0; m], &mut lhs, b'N').is_err());
        }
        let status = factorize_objects(&mut rust, &mut cpp, &columns, false);
        compare_snapshot(&rust, &cpp, "fresh");
        compare_export(&mut rust, &mut cpp);
        for trans in [b'N', b'T'] {
            let must_solve_original = status == 0;
            let rhs: Vec<_> = (0..m)
                .map(|i| if i % 2 == 0 { 0.0 } else { random.fraction() })
                .collect();
            let mut dense = vec![0.0; m];
            rust.solve_dense(&rhs, &mut dense, trans).unwrap();
            let (ok, expected) = cpp.dense(&rhs, trans);
            assert_eq!(ok, 0);
            compare_bits(&dense, &expected, "owned dense solve");
            if must_solve_original {
                check_residual(&columns, &rhs, &dense, trans);
            }
            let pattern: Vec<_> = (1..m as LuInt).step_by(2).collect();
            let sparse: Vec<_> = pattern.iter().map(|&i| rhs[i as usize]).collect();
            let (ok, order, expected) = cpp.sparse(&pattern, &sparse, trans, false, true);
            assert_eq!(ok, 0);
            let (actual_order, actual) = rust.solve_sparse(&pattern, &sparse, trans).unwrap();
            assert_eq!(actual_order, order);
            compare_bits(actual, &expected, "owned sparse solve");
        }
        compare_snapshot(&rust, &cpp, "after sparse solves");
    }
}

#[test]
fn basiclu_owned_updates_match_reordering_etas_and_singular_recovery() {
    use highs_rust::ipm::basiclu::basiclu_object::BasicLuError;

    let mut random = HighsRandom::new(0xbc7c);
    let mut reference_permuted_path = false;
    let mut reference_eta = false;
    for trial in 0..(16 * scale()) {
        let m = if trial % 4 < 2 { 2 } else { 6 };
        let sparse = [0.0, 0.05, 1.0][trial % 3];
        let mut rust = RustLu::new(m as LuInt).unwrap();
        rust.options.sparse_threshold = sparse;
        rust.options.compression_threshold = 0.05;
        // Make small allocation increments so the replay exercises retries.
        rust.options.realloc_factor = 1.0;
        let mut cpp = CBasicLu::new(m, sparse, 0.05, 1.0);
        let mut columns = vec![vec![0.0; m]; m];
        for (j, column) in columns.iter_mut().enumerate() {
            column[j] = 4.0;
            if j > 0 {
                column[j - 1] = 1.0;
            }
        }
        assert_eq!(factorize_objects(&mut rust, &mut cpp, &columns, false), 0);
        for step in 0..32 {
            if rust.forrest_update_count() == m as LuInt {
                assert_eq!(factorize_objects(&mut rust, &mut cpp, &columns, false), 0);
            }
            let j = if step == 0 {
                0
            } else {
                random.integer_sup(m as LuInt) as usize
            };
            let mut entering = columns[j].clone();
            let singular = step % 11 == 5;
            if singular {
                entering.fill(0.0);
            } else if m == 2 && step == 0 {
                entering = if trial % 4 == 0 {
                    vec![0.0, 4.0]
                } else {
                    vec![4.0, 2.0]
                };
            } else {
                for x in &mut entering {
                    *x += (random.integer_sup(5) as f64 - 2.0) * 0.0625;
                }
            }
            let (indices, values): (Vec<_>, Vec<_>) = entering
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0.0)
                .map(|(i, &x)| (i as LuInt, x))
                .unzip();
            let want_leave = step % 3 != 0;
            let (ok, order, expected) = cpp.sparse(&[j as LuInt], &[], b'T', true, want_leave);
            assert_eq!(ok, 0);
            let (actual_order, actual) =
                rust.prepare_update_leaving(j as LuInt, want_leave).unwrap();
            assert_eq!(actual_order, order);
            compare_bits(actual, &expected, "prepared leaving solve");
            let (ok, order, expected) = cpp.sparse(&indices, &values, b'N', true, true);
            assert_eq!(ok, 0);
            let (actual_order, actual) = rust
                .prepare_update_entering(&indices, &values, true)
                .unwrap();
            assert_eq!(actual_order, order);
            compare_bits(actual, &expected, "prepared entering solve");
            let tableau = actual[j];
            let expected = cpp.update(tableau);
            let result = rust.update(tableau);
            if singular {
                assert_eq!(expected, -6);
            }
            if expected == -6 {
                // Generated columns can also lose rank after earlier replacements.
                assert_eq!(result, Err(BasicLuError::SingularUpdate));
            } else {
                assert_eq!(expected, 0, "trial {trial}, step {step}");
                result.unwrap();
                columns[j] = entering;
                assert_eq!(rust.get_factors().unwrap_err(), BasicLuError::InvalidCall);
            }

            compare_snapshot(&rust, &cpp, &format!("trial {trial}, update {step}"));
            if step == 0 && m == 2 {
                let updates = rust.update_statistics();
                if trial % 4 == 0 {
                    assert_eq!(updates.nsymperm_total, 0);
                    assert_eq!(rust.forrest_update_count(), 0);
                    reference_permuted_path = true;
                } else {
                    assert_eq!(rust.forrest_update_count(), 1);
                    reference_eta = true;
                }
            }
            for trans in [b'N', b'T'] {
                let rhs: Vec<_> = (0..m).map(|_| random.fraction()).collect();
                let mut actual = vec![0.0; m];
                rust.solve_dense(&rhs, &mut actual, trans).unwrap();
                let (ok, expected) = cpp.dense(&rhs, trans);
                assert_eq!(ok, 0);
                compare_bits(&actual, &expected, "updated dense solve");
                check_residual(&columns, &rhs, &actual, trans);
            }
        }
    }
    assert!(reference_permuted_path && reference_eta);
}

extern "C" {
    fn phase10a_ipx_basis_tape(out: *mut u64, capacity: usize) -> usize;
}

#[test]
fn basiclu_ipx_starting_basis_and_kkt_column_replacement_match() {
    use highs_rust::ipm::basiclu::basiclu_get_factors::TriangularCsc;
    use highs_rust::ipm::basiclu::lu_singletons::SingletonMatrix;
    use highs_rust::ipm::ipx::basiclu_wrapper::IpxBasicLu;
    use highs_rust::ipm::ipx::sparse_matrix::SparseMatrix;

    let mut words = [0; 1024];
    // The pinned IPX shim writes only when it has room for the entire tape.
    let n = unsafe { phase10a_ipx_basis_tape(words.as_mut_ptr(), words.len()) };
    assert!(
        n > 0 && n <= words.len(),
        "pinned IPX starting basis unavailable"
    );
    let mut rest = &words[..n];
    fn take<'a>(rest: &mut &'a [u64], n: usize) -> &'a [u64] {
        let (head, tail) = rest.split_at(n);
        *rest = tail;
        head
    }
    let get_ints = |rest: &mut &[u64], n| {
        take(rest, n)
            .iter()
            .map(|&v| v as LuInt)
            .collect::<Vec<_>>()
    };
    let get_floats = |rest: &mut &[u64], n| {
        take(rest, n)
            .iter()
            .map(|&v| f64::from_bits(v))
            .collect::<Vec<_>>()
    };
    let dim = take(&mut rest, 1)[0] as usize;
    let compare_csc = |csc: &TriangularCsc, rest: &mut &[u64]| {
        let nnz = take(rest, 1)[0] as usize;
        assert_eq!(csc.start, get_ints(rest, dim + 1));
        assert_eq!(csc.index, get_ints(rest, nnz));
        compare_bits(&csc.value, &get_floats(rest, nnz), "IPX CSC values");
    };
    let nnz = take(&mut rest, 1)[0] as usize;
    let begin = get_ints(&mut rest, dim);
    let end = get_ints(&mut rest, dim);
    let index = get_ints(&mut rest, nnz);
    let value = get_floats(&mut rest, nnz);
    let matrix = SingletonMatrix {
        begin: &begin,
        end: &end,
        index: &index,
        value: &value,
    };
    let mut lu = IpxBasicLu::new(dim as LuInt).unwrap();
    lu.set_pivot_tolerance(0.0625);
    for strict in [true, false] {
        let status = lu.factorize(&matrix, strict, || false).unwrap();
        assert_eq!(status, take(&mut rest, 1)[0] as LuInt);
        assert_eq!(lu.fill_factor().to_bits(), take(&mut rest, 1)[0]);
        let (f, dependent) = lu.get_factors().unwrap();
        assert_eq!(f.row_perm, get_ints(&mut rest, dim));
        assert_eq!(f.col_perm, get_ints(&mut rest, dim));
        let ndep = take(&mut rest, 1)[0] as usize;
        assert_eq!(dependent, get_ints(&mut rest, ndep));
        compare_csc(&f.lower, &mut rest);
        compare_csc(&f.upper, &mut rest);
        let l = SparseMatrix::from_csc(dim, f.lower);
        let u = SparseMatrix::from_csc(dim, f.upper);
        for transpose in [false, true] {
            let mut x: Vec<_> = (0..dim)
                .map(|k| {
                    if k % 2 == 0 {
                        1.0 + k as f64
                    } else {
                        -1.0 - k as f64
                    }
                })
                .collect();
            if transpose {
                u.triangular_solve(&mut x, true, true, false);
                l.triangular_solve(&mut x, true, false, true);
            } else {
                l.triangular_solve(&mut x, false, false, true);
                u.triangular_solve(&mut x, false, true, false);
            }
            compare_bits(&x, &get_floats(&mut rest, dim), "IPX triangular solve");
        }
    }
    let [start, count, leaving] = *take(&mut rest, 3) else {
        unreachable!()
    };
    let span = start as usize..(start + count) as usize;
    let (pattern, dense) = lu
        .ftran_for_update(&index[span.clone()], &value[span], true)
        .unwrap();
    let n = take(&mut rest, 1)[0] as usize;
    assert_eq!(pattern, get_ints(&mut rest, n));
    compare_bits(dense, &get_floats(&mut rest, dim), "IPX entering column");
    let pivot = dense[leaving as usize];
    let (pattern, dense) = lu.btran_for_update(leaving as LuInt, true).unwrap();
    let n = take(&mut rest, 1)[0] as usize;
    assert_eq!(pattern, get_ints(&mut rest, n));
    compare_bits(dense, &get_floats(&mut rest, dim), "IPX leaving row");
    let expected = take(&mut rest, 3);
    let actual = lu.update(pivot).unwrap();
    assert_eq!(actual, expected[0] as LuInt);
    assert!(actual >= 0, "KKT replacement was rejected");
    assert_eq!(lu.updates(), expected[1] as LuInt);
    assert_eq!(lu.need_fresh_factorization(), expected[2] != 0);
    let rhs = get_floats(&mut rest, dim);
    let mut lhs = vec![0.0; dim];
    for transpose in [false, true] {
        lu.solve_dense(&rhs, &mut lhs, transpose).unwrap();
        compare_bits(&lhs, &get_floats(&mut rest, dim), "IPX updated solution");
    }
    let basis = SparseMatrix::from_columns(dim, &matrix);
    compare_csc(basis.csc(), &mut rest);
    compare_csc(basis.transpose().csc(), &mut rest);
    for transpose in [false, true] {
        lhs.fill(0.125);
        basis.multiply_add(&rhs, -0.75, &mut lhs, transpose);
        compare_bits(&lhs, &get_floats(&mut rest, dim), "IPX sparse multiply-add");
    }
    let scale: Vec<_> = (0..dim).map(|k| 0.5 + 0.375 * k as f64).collect();
    lhs.fill(-0.125);
    basis.add_normal_product(Some(&scale), &rhs, &mut lhs);
    compare_bits(&lhs, &get_floats(&mut rest, dim), "IPX normal product");
    assert!(rest.is_empty());
}
