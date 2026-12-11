//! Sparse matrix storage for the LP presolve passes from HPresolve.cpp (MIT).

use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_matrix_slice::{TripletTreeSliceInOrder, TripletTreeSlicePreOrder};
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink, SplayNodes};

/// Keep coefficient slot order for CSC export, column links for updates,
/// and row splay trees for the reference's row visit order.
pub(super) struct PresolveMatrix {
    row: Vec<HighsInt>,
    col: Vec<HighsInt>,
    value: Vec<f64>,
    next: Vec<HighsInt>,
    prev: Vec<HighsInt>,
    left: Vec<HighsInt>,
    right: Vec<HighsInt>,
    heads: Vec<HighsInt>,
    roots: Vec<HighsInt>,
    free: Vec<usize>,
}

impl PresolveMatrix {
    pub(super) fn new(lp: &HighsLp) -> Self {
        Self::from_csc(&lp.a_matrix_, lp.num_row_ as usize, lp.num_col_ as usize)
    }

    pub(super) fn from_csc(csc: &HighsSparseMatrix, rows: usize, cols: usize) -> Self {
        let nnz = csc.value_.len();
        let mut matrix = Self {
            row: csc.index_.clone(),
            col: vec![-1; nnz],
            value: csc.value_.clone(),
            next: vec![-1; nnz],
            prev: vec![-1; nnz],
            left: vec![-1; nnz],
            right: vec![-1; nnz],
            heads: vec![-1; cols],
            roots: vec![-1; rows],
            free: Vec::new(),
        };
        for col in 0..cols {
            for slot in csc.start_[col] as usize..csc.start_[col + 1] as usize {
                matrix.col[slot] = col as HighsInt;
                matrix.link(slot);
            }
        }
        matrix
    }

    pub(super) fn entries(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.value
            .iter()
            .enumerate()
            .filter(|&(_, &a)| a != 0.0)
            .map(|(slot, _)| self.entry(slot))
    }

    pub(super) fn entry(&self, slot: usize) -> (usize, usize, f64) {
        (
            self.row[slot] as usize,
            self.col[slot] as usize,
            self.value[slot],
        )
    }

    pub(super) fn column(&self, col: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.column_head(col), |&slot| self.column_next(slot))
    }

    pub(super) fn column_head(&self, col: usize) -> Option<usize> {
        usize::try_from(self.heads[col]).ok()
    }

    pub(super) fn column_next(&self, slot: usize) -> Option<usize> {
        usize::try_from(self.next[slot]).ok()
    }

    pub(super) fn append_row(&mut self) {
        self.roots.push(-1);
    }

    pub(super) fn row_head(&self, row: usize) -> usize {
        debug_assert!(self.roots[row] >= 0);
        self.roots[row] as usize
    }

    pub(super) fn row_preorder(&self, row: usize) -> TripletTreeSlicePreOrder<'_> {
        TripletTreeSlicePreOrder::new(
            &self.col,
            &self.value,
            &self.left,
            &self.right,
            self.roots[row],
        )
    }

    pub(super) fn row_sorted(&self, row: usize) -> TripletTreeSliceInOrder<'_> {
        TripletTreeSliceInOrder::new(
            &self.col,
            &self.value,
            &self.left,
            &self.right,
            self.roots[row],
        )
    }

    pub(super) fn find(&mut self, row: usize, col: usize) -> Option<usize> {
        let root = highs_splay(col as HighsInt, self.roots[row], self);
        self.roots[row] = root;
        if root >= 0 && self.col[root as usize] == col as HighsInt {
            Some(root as usize)
        } else {
            None
        }
    }

    pub(super) fn insert(&mut self, row: usize, col: usize, value: f64) {
        let slot = if let Some(slot) = self.free.pop() {
            self.row[slot] = row as HighsInt;
            self.col[slot] = col as HighsInt;
            self.value[slot] = value;
            slot
        } else {
            let slot = self.value.len();
            self.row.push(row as HighsInt);
            self.col.push(col as HighsInt);
            self.value.push(value);
            self.next.push(-1);
            self.prev.push(-1);
            self.left.push(-1);
            self.right.push(-1);
            slot
        };
        self.link(slot);
    }

    pub(super) fn set_value(&mut self, slot: usize, value: f64) {
        self.value[slot] = value;
    }

    pub(super) fn unlink(&mut self, slot: usize) {
        let (row, col, _) = self.entry(slot);
        let next = self.next[slot];
        let prev = self.prev[slot];
        if next >= 0 {
            self.prev[next as usize] = prev;
        }
        if prev >= 0 {
            self.next[prev as usize] = next;
        } else {
            self.heads[col] = next;
        }
        let mut root = self.roots[row];
        highs_splay_unlink(slot as HighsInt, &mut root, self);
        self.roots[row] = root;
        self.value[slot] = 0.0;
        self.free.push(slot);
    }

    fn link(&mut self, slot: usize) {
        let (row, col, _) = self.entry(slot);
        let first = self.heads[col];
        self.next[slot] = first;
        self.prev[slot] = -1;
        if first >= 0 {
            self.prev[first as usize] = slot as HighsInt;
        }
        self.heads[col] = slot as HighsInt;
        self.left[slot] = -1;
        self.right[slot] = -1;
        let mut root = self.roots[row];
        highs_splay_link(slot as HighsInt, &mut root, self);
        self.roots[row] = root;
    }

    pub(super) fn write_csc(
        &self,
        csc: &mut HighsSparseMatrix,
        keep_cols: &[HighsInt],
        row_map: &[HighsInt],
        col_sizes: &[usize],
    ) {
        csc.start_.clear();
        let mut size = 0;
        let mut next = vec![usize::MAX; col_sizes.len()];
        for &col in keep_cols {
            let col = col as usize;
            csc.start_.push(size as HighsInt);
            next[col] = size;
            size += col_sizes[col];
        }
        csc.start_.push(size as HighsInt);
        csc.index_.resize(size, 0);
        csc.value_.resize(size, 0.0);
        for (slot, &value) in self.value.iter().enumerate() {
            if value != 0.0 {
                let col = self.col[slot] as usize;
                csc.index_[next[col]] = row_map[self.row[slot] as usize];
                csc.value_[next[col]] = value;
                next[col] += 1;
            }
        }
    }
}

impl SplayNodes for PresolveMatrix {
    type Key = HighsInt;
    fn left(&mut self, node: HighsInt) -> &mut HighsInt {
        &mut self.left[node as usize]
    }
    fn right(&mut self, node: HighsInt) -> &mut HighsInt {
        &mut self.right[node as usize]
    }
    fn key(&self, node: HighsInt) -> HighsInt {
        self.col[node as usize]
    }
}
