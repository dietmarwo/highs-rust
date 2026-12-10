//! Port of `highs/mip/HighsGFkSolve.{h,cpp}`, from HiGHS (MIT).
//! The sparse elimination and sequence of basic solutions feed mod-k cuts.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::cxx::heap::{pop_heap, push_heap};
use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink, SplayNodes};

fn u(i: HighsInt) -> usize {
    i as usize
}

/// The power and inverse functions of `HighsGFk<k>`.
fn pow_k(a: u32, k: u32) -> u32 {
    match k {
        2 => a.wrapping_mul(a),
        3 => a.wrapping_mul(a).wrapping_mul(a),
        k if k & 1 == 0 => {
            let y = pow_k(a, k / 2);
            y.wrapping_mul(y)
        }
        _ => pow_k(a, k - 1).wrapping_mul(a),
    }
}

fn inverse<const K: u32>(a: u32) -> u32 {
    match K {
        2 => 1,
        3 => a,
        _ => pow_k(a, K - 2) % K,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SolutionEntry {
    pub index: HighsInt,
    pub weight: HighsUInt,
}

type ColPriority = (HighsInt, HighsInt);

fn cmp_priority(a: &ColPriority, b: &ColPriority) -> bool {
    a.0 > b.0
}

fn enqueue(queue: &mut Vec<ColPriority>, size: HighsInt, col: HighsInt) {
    queue.push((size, col));
    push_heap(queue, &mut cmp_priority);
}

#[derive(Clone, Debug, Default)]
pub struct HighsGfkSolve {
    num_col: HighsInt,
    num_row: HighsInt,
    arow: Vec<HighsInt>,
    acol: Vec<HighsInt>,
    avalue: Vec<u32>,
    rowsize: Vec<HighsInt>,
    colsize: Vec<HighsInt>,
    colhead: Vec<HighsInt>,
    anext: Vec<HighsInt>,
    aprev: Vec<HighsInt>,
    rowroot: Vec<HighsInt>,
    arleft: Vec<HighsInt>,
    arright: Vec<HighsInt>,
    rhs: Vec<u32>,
    factor_col_perm: Vec<HighsInt>,
    factor_row_perm: Vec<HighsInt>,
    col_basis_status: Vec<i8>,
    row_used: Vec<bool>,
    iterstack: Vec<HighsInt>,
    rowpositions: Vec<HighsInt>,
    rowpos_colsizes: Vec<HighsInt>,
    freeslots: BinaryHeap<Reverse<HighsInt>>,
}

impl SplayNodes for HighsGfkSolve {
    type Key = HighsInt;

    fn left(&mut self, node: HighsInt) -> &mut HighsInt {
        &mut self.arleft[u(node)]
    }

    fn right(&mut self, node: HighsInt) -> &mut HighsInt {
        &mut self.arright[u(node)]
    }

    fn key(&self, node: HighsInt) -> HighsInt {
        self.acol[u(node)]
    }
}

impl HighsGfkSolve {
    fn link(&mut self, pos: HighsInt) {
        let col = u(self.acol[u(pos)]);
        let next = self.colhead[col];
        self.anext[u(pos)] = next;
        self.aprev[u(pos)] = -1;
        self.colhead[col] = pos;
        if next != -1 {
            self.aprev[u(next)] = pos;
        }
        self.colsize[col] += 1;

        let row = u(self.arow[u(pos)]);
        let mut root = self.rowroot[row];
        highs_splay_link(pos, &mut root, self);
        self.rowroot[row] = root;
        self.rowsize[row] += 1;
    }

    fn unlink(&mut self, pos: HighsInt) {
        let next = self.anext[u(pos)];
        let prev = self.aprev[u(pos)];
        if next != -1 {
            self.aprev[u(next)] = prev;
        }
        let col = u(self.acol[u(pos)]);
        if prev != -1 {
            self.anext[u(prev)] = next;
        } else {
            self.colhead[col] = next;
        }
        self.colsize[col] -= 1;

        let row = u(self.arow[u(pos)]);
        let mut root = self.rowroot[row];
        highs_splay_unlink(pos, &mut root, self);
        self.rowroot[row] = root;
        self.rowsize[row] -= 1;
        self.avalue[u(pos)] = 0;
        self.freeslots.push(Reverse(pos));
    }

    fn drop_if_zero(&mut self, pos: HighsInt) {
        if self.avalue[u(pos)] == 0 {
            self.unlink(pos);
        }
    }

    fn store_row_positions(&mut self, pos: HighsInt) {
        if pos == -1 {
            return;
        }
        debug_assert!(self.iterstack.is_empty());
        self.iterstack.push(pos);
        while let Some(pos) = self.iterstack.pop() {
            self.rowpositions.push(pos);
            self.rowpos_colsizes
                .push(self.colsize[u(self.acol[u(pos)])]);
            if self.arleft[u(pos)] != -1 {
                self.iterstack.push(self.arleft[u(pos)]);
            }
            if self.arright[u(pos)] != -1 {
                self.iterstack.push(self.arright[u(pos)]);
            }
        }
    }

    pub fn find_nonzero(&mut self, row: HighsInt, col: HighsInt) -> HighsInt {
        let root = self.rowroot[u(row)];
        if root == -1 {
            return -1;
        }
        let root = highs_splay(col, root, self);
        self.rowroot[u(row)] = root;
        if self.acol[u(root)] == col {
            root
        } else {
            -1
        }
    }

    fn add_nonzero(&mut self, row: HighsInt, col: HighsInt, val: u32) {
        // The reference is built with NDEBUG: its lookup in an assert would
        // splay this row and change the observed ordering if evaluated here.
        let pos = if let Some(Reverse(pos)) = self.freeslots.pop() {
            self.avalue[u(pos)] = val;
            self.arow[u(pos)] = row;
            self.acol[u(pos)] = col;
            self.aprev[u(pos)] = -1;
            pos
        } else {
            let pos = self.avalue.len() as HighsInt;
            self.avalue.push(val);
            self.arow.push(row);
            self.acol.push(col);
            self.anext.push(-1);
            self.aprev.push(-1);
            self.arleft.push(-1);
            self.arright.push(-1);
            pos
        };
        self.link(pos);
    }

    pub fn get_arow(&self) -> &[HighsInt] {
        &self.arow
    }

    pub fn get_acol(&self) -> &[HighsInt] {
        &self.acol
    }

    pub fn get_avalue(&self) -> &[u32] {
        &self.avalue
    }

    pub fn num_nonzeros(&self) -> HighsInt {
        (self.avalue.len() - self.freeslots.len()) as i32 as HighsInt
    }

    /// Loads the integer CSC system and reduces its entries modulo `K`.
    pub fn from_csc<const K: u32, const NUM_RHS: usize>(
        &mut self,
        aval: &[i64],
        aindex: &[HighsInt],
        astart: &[HighsInt],
        num_row: HighsInt,
    ) {
        self.avalue.clear();
        self.acol.clear();
        self.arow.clear();
        self.freeslots.clear();
        self.num_col = (astart.len() - 1) as HighsInt;
        self.num_row = num_row;
        self.colhead.resize(u(self.num_col), -1);
        self.colhead.fill(-1);
        self.colsize.resize(u(self.num_col), 0);
        self.colsize.fill(0);
        self.rhs.resize(NUM_RHS * u(num_row), 0);
        self.rhs.fill(0);
        self.rowroot.resize(u(num_row), -1);
        self.rowroot.fill(-1);
        self.rowsize.resize(u(num_row), 0);
        self.rowsize.fill(0);
        self.avalue.reserve(aval.len());
        self.acol.reserve(aval.len());
        self.arow.reserve(aval.len());

        for col in 0..self.num_col {
            for j in u(astart[u(col)])..u(astart[u(col + 1)]) {
                let mut val = aval[j] % i64::from(K);
                if val == 0 {
                    continue;
                }
                if val < 0 {
                    val += i64::from(K);
                }
                self.avalue.push(val as u32);
                self.acol.push(col);
                self.arow.push(aindex[j]);
            }
        }
        let nnz = self.avalue.len();
        self.anext.resize(nnz, 0);
        self.aprev.resize(nnz, 0);
        self.arleft.resize(nnz, 0);
        self.arright.resize(nnz, 0);
        for pos in 0..nnz {
            self.link(pos as HighsInt);
        }
    }

    pub fn set_rhs<const K: u32, const NUM_RHS: usize>(
        &mut self,
        row: HighsInt,
        val: i64,
        rhs_index: usize,
    ) {
        self.rhs[NUM_RHS * u(row) + rhs_index] = (val.unsigned_abs() as u32) % K;
    }

    /// `solve`: enumerate the reference's initial and exchanged basic solutions.
    pub fn solve<const K: u32, const NUM_RHS: usize>(
        &mut self,
        mut report_solution: impl FnMut(&mut Vec<SolutionEntry>, usize),
    ) {
        let mut pqueue = Vec::new();
        for i in 0..self.num_col {
            enqueue(&mut pqueue, self.colsize[u(i)], i);
        }
        let max_pivot = self.num_row.min(self.num_col);
        self.factor_col_perm.clear();
        self.factor_row_perm.clear();
        self.factor_col_perm.reserve(u(max_pivot));
        self.factor_row_perm.reserve(u(max_pivot));
        self.col_basis_status.resize(u(self.num_col), 0);
        self.col_basis_status.fill(0);
        self.row_used.resize(u(self.num_row), false);
        self.row_used.fill(false);
        let mut num_pivot = 0;

        while !pqueue.is_empty() {
            pop_heap(&mut pqueue, &mut cmp_priority);
            let (old_col_size, pivot_col) = pqueue.pop().unwrap();
            if self.colsize[u(pivot_col)] == 0 {
                continue;
            }
            debug_assert_eq!(self.col_basis_status[u(pivot_col)], 0);
            if self.colsize[u(pivot_col)] != old_col_size {
                enqueue(&mut pqueue, self.colsize[u(pivot_col)], pivot_col);
                continue;
            }
            let mut pivot = -1;
            let mut pivot_row = -1;
            let mut pivot_row_len = K_HIGHS_I_INF;
            let mut coliter = self.colhead[u(pivot_col)];
            while coliter != -1 {
                let row = self.arow[u(coliter)];
                if !self.row_used[u(row)] && self.rowsize[u(row)] < pivot_row_len {
                    pivot_row_len = self.rowsize[u(row)];
                    pivot_row = row;
                    pivot = coliter;
                }
                coliter = self.anext[u(coliter)];
            }
            debug_assert!(pivot >= 0);
            let pivot_inverse = inverse::<K>(self.avalue[u(pivot)]);
            debug_assert_eq!(self.avalue[u(pivot)].wrapping_mul(pivot_inverse) % K, 1);
            self.rowpositions.clear();
            self.rowpos_colsizes.clear();
            self.store_row_positions(self.rowroot[u(pivot_row)]);
            debug_assert_eq!(u(pivot_row_len), self.rowpositions.len());

            coliter = self.colhead[u(pivot_col)];
            while coliter != -1 {
                let next = self.anext[u(coliter)];
                let row = self.arow[u(coliter)];
                if coliter != pivot && !self.row_used[u(row)] {
                    let pivot_row_scale = pivot_inverse.wrapping_mul(K - self.avalue[u(coliter)]);
                    for i in 0..NUM_RHS {
                        let target = NUM_RHS * u(row) + i;
                        let source = NUM_RHS * u(pivot_row) + i;
                        self.rhs[target] = self.rhs[target]
                            .wrapping_add(pivot_row_scale.wrapping_mul(self.rhs[source]))
                            % K;
                    }
                    for i in 0..self.rowpositions.len() {
                        let pivot_row_pos = u(self.rowpositions[i]);
                        let col = self.acol[pivot_row_pos];
                        let nonzero_pos = self.find_nonzero(row, col);
                        let update = pivot_row_scale.wrapping_mul(self.avalue[pivot_row_pos]);
                        if nonzero_pos == -1 {
                            debug_assert_ne!(col, pivot_col);
                            let val = update % K;
                            if val != 0 {
                                self.add_nonzero(row, col, val);
                            }
                        } else {
                            let value = &mut self.avalue[u(nonzero_pos)];
                            *value = value.wrapping_add(update) % K;
                            debug_assert!(col != pivot_col || *value == 0);
                            self.drop_if_zero(nonzero_pos);
                        }
                    }
                }
                coliter = next;
            }

            num_pivot += 1;
            self.factor_col_perm.push(pivot_col);
            self.factor_row_perm.push(pivot_row);
            self.col_basis_status[u(pivot_col)] = 1;
            self.row_used[u(pivot_row)] = true;
            if num_pivot == max_pivot {
                break;
            }
            for i in 0..u(pivot_row_len) {
                let col = self.acol[u(self.rowpositions[i])];
                let old_size = self.rowpos_colsizes[i];
                self.colsize[u(col)] -= 1;
                let size = self.colsize[u(col)];
                debug_assert!(size >= 0);
                if size != 0 && size < old_size {
                    debug_assert_ne!(col, pivot_col);
                    enqueue(&mut pqueue, size, col);
                }
            }
        }

        let has_solution: [bool; NUM_RHS] = std::array::from_fn(|i| {
            (0..u(self.num_row)).all(|row| self.row_used[row] || self.rhs[NUM_RHS * row + i] == 0)
        });
        if !has_solution.iter().any(|&v| v) {
            return;
        }
        let mut solution: [Vec<SolutionEntry>; NUM_RHS] = std::array::from_fn(|i| {
            Vec::with_capacity(if has_solution[i] { u(self.num_col) } else { 0 })
        });
        let num_factor_rows = self.factor_row_perm.len();
        let mut basis_swaps = Vec::new();
        debug_assert!(self.iterstack.is_empty());
        for i in (0..num_factor_rows).rev() {
            let row = self.factor_row_perm[i];
            self.iterstack.push(self.rowroot[u(row)]);
            while let Some(rowpos) = self.iterstack.pop() {
                debug_assert!(rowpos >= 0);
                if self.arleft[u(rowpos)] != -1 {
                    self.iterstack.push(self.arleft[u(rowpos)]);
                }
                if self.arright[u(rowpos)] != -1 {
                    self.iterstack.push(self.arright[u(rowpos)]);
                }
                let col = self.acol[u(rowpos)];
                if self.col_basis_status[u(col)] == 0 {
                    self.col_basis_status[u(col)] = -1;
                    basis_swaps.push((i, col));
                }
            }
        }
        let mut swaps = basis_swaps.into_iter();
        loop {
            for entries in &mut solution {
                entries.clear();
            }
            for i in (0..num_factor_rows).rev() {
                let row = self.factor_row_perm[i];
                let mut solval = [0u32; NUM_RHS];
                for rhs_index in 0..NUM_RHS {
                    if !has_solution[rhs_index] {
                        continue;
                    }
                    let mut sum = 0u32;
                    for entry in &solution[rhs_index] {
                        let pos = self.find_nonzero(row, entry.index);
                        if pos != -1 {
                            sum = sum.wrapping_add(
                                self.avalue[u(pos)].wrapping_mul(entry.weight as u32),
                            );
                        }
                    }
                    solval[rhs_index] = self.rhs[NUM_RHS * u(row) + rhs_index] + K - (sum % K);
                }
                let col = self.factor_col_perm[i];
                let pos = self.find_nonzero(row, col);
                debug_assert!(pos >= 0);
                let col_inverse = inverse::<K>(self.avalue[u(pos)]);
                for rhs_index in 0..NUM_RHS {
                    if has_solution[rhs_index] {
                        let val = solval[rhs_index].wrapping_mul(col_inverse) % K;
                        if val != 0 {
                            solution[rhs_index].push(SolutionEntry {
                                index: col,
                                weight: val as HighsUInt,
                            });
                        }
                    }
                }
            }
            for i in 0..NUM_RHS {
                if has_solution[i] {
                    report_solution(&mut solution[i], i);
                }
            }
            let Some((basis_index, entering_col)) = swaps.next() else {
                break;
            };
            let leaving_col = self.factor_col_perm[basis_index];
            debug_assert_eq!(self.col_basis_status[u(leaving_col)], 1);
            self.factor_col_perm[basis_index] = entering_col;
            self.col_basis_status[u(entering_col)] = 1;
            self.col_basis_status[u(leaving_col)] = 0;
        }
    }
}
