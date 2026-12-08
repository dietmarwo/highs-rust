//! Port of `highs/util/HighsMatrixSlice.h`: iterators over the nonzeros of a
//! row or column in the storage formats that presolve uses.
//!
//! Each iterator yields [`SliceNonzero`] in the order of the original:
//! storage order for compressed, indexed and position slices, list order for
//! triplet lists, and pre-order or in-order for triplet trees. `position` is
//! the node index (`iterator::position()` in C++) where the original has it.

use crate::util::highs_int::HighsInt;

/// `HighsSliceNonzero` plus the node position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceNonzero {
    pub position: HighsInt,
    pub index: HighsInt,
    pub value: f64,
}

/// `HighsMatrixSlice<HighsCompressedSlice>`: `len` consecutive entries.
pub struct CompressedSlice<'a> {
    pub index: &'a [HighsInt],
    pub value: &'a [f64],
    pos: usize,
}

impl<'a> CompressedSlice<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], len: HighsInt) -> Self {
        Self { index: &index[..len as usize], value: &value[..len as usize], pos: 0 }
    }
}

impl Iterator for CompressedSlice<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.pos == self.index.len() {
            return None;
        }
        let p = self.pos;
        self.pos += 1;
        Some(SliceNonzero { position: p as HighsInt, index: self.index[p], value: self.value[p] })
    }
}

/// `HighsMatrixSlice<HighsIndexedSlice>`: indices with values taken from a
/// dense array.
pub struct IndexedSlice<'a> {
    pub index: &'a [HighsInt],
    pub dense_values: &'a [f64],
    pos: usize,
}

impl<'a> IndexedSlice<'a> {
    pub fn new(index: &'a [HighsInt], dense_values: &'a [f64], len: HighsInt) -> Self {
        Self { index: &index[..len as usize], dense_values, pos: 0 }
    }
}

impl Iterator for IndexedSlice<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.pos == self.index.len() {
            return None;
        }
        let p = self.pos;
        self.pos += 1;
        let i = self.index[p];
        Some(SliceNonzero { position: p as HighsInt, index: i, value: self.dense_values[i as usize] })
    }
}

/// `HighsMatrixSlice<HighsTripletListSlice>`: a linked list of nodes.
pub struct TripletListSlice<'a> {
    node_index: &'a [HighsInt],
    node_value: &'a [f64],
    node_next: &'a [HighsInt],
    current: HighsInt,
}

impl<'a> TripletListSlice<'a> {
    pub fn new(node_index: &'a [HighsInt], node_value: &'a [f64], node_next: &'a [HighsInt], head: HighsInt) -> Self {
        Self { node_index, node_value, node_next, current: head }
    }
}

impl Iterator for TripletListSlice<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.current == -1 {
            return None;
        }
        let c = self.current as usize;
        self.current = self.node_next[c];
        Some(SliceNonzero { position: c as HighsInt, index: self.node_index[c], value: self.node_value[c] })
    }
}

/// `HighsMatrixSlice<HighsTripletTreeSlicePreOrder>`.
pub struct TripletTreeSlicePreOrder<'a> {
    node_index: &'a [HighsInt],
    node_value: &'a [f64],
    node_left: &'a [HighsInt],
    node_right: &'a [HighsInt],
    stack: Vec<HighsInt>,
    current: HighsInt,
}

impl<'a> TripletTreeSlicePreOrder<'a> {
    pub fn new(
        node_index: &'a [HighsInt],
        node_value: &'a [f64],
        node_left: &'a [HighsInt],
        node_right: &'a [HighsInt],
        root: HighsInt,
    ) -> Self {
        let mut stack = Vec::with_capacity(16);
        stack.push(-1);
        Self { node_index, node_value, node_left, node_right, stack, current: root }
    }
}

impl Iterator for TripletTreeSlicePreOrder<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.current == -1 {
            return None;
        }
        let c = self.current;
        let cu = c as usize;
        let item = SliceNonzero { position: c, index: self.node_index[cu], value: self.node_value[cu] };
        // operator++
        if self.node_left[cu] != -1 {
            if self.node_right[cu] != -1 {
                self.stack.push(self.node_right[cu]);
            }
            self.current = self.node_left[cu];
        } else if self.node_right[cu] != -1 {
            self.current = self.node_right[cu];
        } else {
            self.current = self.stack.pop().expect("stack");
        }
        Some(item)
    }
}

/// `HighsMatrixSlice<HighsTripletTreeSliceInOrder>`.
pub struct TripletTreeSliceInOrder<'a> {
    node_index: &'a [HighsInt],
    node_value: &'a [f64],
    node_left: &'a [HighsInt],
    node_right: &'a [HighsInt],
    stack: Vec<HighsInt>,
    current: HighsInt,
}

impl<'a> TripletTreeSliceInOrder<'a> {
    pub fn new(
        node_index: &'a [HighsInt],
        node_value: &'a [f64],
        node_left: &'a [HighsInt],
        node_right: &'a [HighsInt],
        root: HighsInt,
    ) -> Self {
        let mut stack = Vec::with_capacity(16);
        stack.push(-1);
        let mut current = root;
        if current != -1 {
            while node_left[current as usize] != -1 {
                stack.push(current);
                current = node_left[current as usize];
            }
        }
        Self { node_index, node_value, node_left, node_right, stack, current }
    }
}

impl Iterator for TripletTreeSliceInOrder<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.current == -1 {
            return None;
        }
        let c = self.current;
        let cu = c as usize;
        let item = SliceNonzero { position: c, index: self.node_index[cu], value: self.node_value[cu] };
        // operator++
        if self.node_right[cu] != -1 {
            self.current = self.node_right[cu];
            while self.node_left[self.current as usize] != -1 {
                self.stack.push(self.current);
                self.current = self.node_left[self.current as usize];
            }
        } else {
            self.current = self.stack.pop().expect("stack");
        }
        Some(item)
    }
}

/// `HighsMatrixSlice<HighsTripletPositionSlice>`: nodes listed in a position
/// array.
pub struct TripletPositionSlice<'a> {
    node_index: &'a [HighsInt],
    node_value: &'a [f64],
    node_positions: &'a [HighsInt],
    pos: usize,
}

impl<'a> TripletPositionSlice<'a> {
    pub fn new(node_index: &'a [HighsInt], node_value: &'a [f64], node_positions: &'a [HighsInt], len: HighsInt) -> Self {
        Self { node_index, node_value, node_positions: &node_positions[..len as usize], pos: 0 }
    }
}

impl Iterator for TripletPositionSlice<'_> {
    type Item = SliceNonzero;
    fn next(&mut self) -> Option<SliceNonzero> {
        if self.pos == self.node_positions.len() {
            return None;
        }
        let n = self.node_positions[self.pos];
        self.pos += 1;
        Some(SliceNonzero { position: n, index: self.node_index[n as usize], value: self.node_value[n as usize] })
    }
}
