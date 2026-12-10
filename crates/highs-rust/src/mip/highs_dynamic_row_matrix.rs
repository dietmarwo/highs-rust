//! Port of `highs/mip/HighsDynamicRowMatrix.{h,cpp}`, from HiGHS (MIT).
//!
//! Row indices are reused in deletion order from the back of the free list.
//! Storage slots are chosen by length, then by offset. Column traversal uses
//! the reference's separate positive and non-positive linked lists.

use std::collections::BTreeSet;

use crate::util::highs_int::HighsInt;

const END: HighsInt = -1;

fn u(i: HighsInt) -> usize {
    i as usize
}

#[derive(Clone, Debug)]
struct ColumnLinks {
    head: Vec<HighsInt>,
    next: Vec<HighsInt>,
    prev: Vec<HighsInt>,
}

impl ColumnLinks {
    fn new(num_cols: usize) -> Self {
        Self {
            head: vec![END; num_cols],
            next: Vec::new(),
            prev: Vec::new(),
        }
    }

    fn resize(&mut self, len: usize) {
        self.next.resize(len, END);
        self.prev.resize(len, END);
    }

    fn insert_at_head(&mut self, col: usize, slot: HighsInt) {
        let head = self.head[col];
        self.prev[u(slot)] = END;
        self.head[col] = slot;
        self.next[u(slot)] = head;
        if head != END {
            self.prev[u(head)] = slot;
        }
    }

    fn unlink(&mut self, col: usize, slot: HighsInt) {
        let prev = self.prev[u(slot)];
        let next = self.next[u(slot)];
        if next != END {
            debug_assert_eq!(self.prev[u(next)], slot);
            self.prev[u(next)] = prev;
        }
        if prev != END {
            debug_assert_eq!(self.next[u(prev)], slot);
            self.next[u(prev)] = next;
        } else {
            debug_assert_eq!(self.head[col], slot);
            self.head[col] = next;
        }
    }
}

#[derive(Clone, Debug)]
pub struct HighsDynamicRowMatrix {
    row_range: Vec<(HighsInt, HighsInt)>,
    index: Vec<HighsInt>,
    value: Vec<f64>,
    row_index: Vec<HighsInt>,
    positive: ColumnLinks,
    negative: ColumnLinks,
    cols_linked: Vec<bool>,
    free_spaces: BTreeSet<(HighsInt, HighsInt)>,
    deleted_rows: Vec<HighsInt>,
}

impl HighsDynamicRowMatrix {
    pub fn new(num_cols: HighsInt) -> Self {
        assert!(num_cols >= 0);
        Self {
            row_range: Vec::new(),
            index: Vec::new(),
            value: Vec::new(),
            row_index: Vec::new(),
            positive: ColumnLinks::new(u(num_cols)),
            negative: ColumnLinks::new(u(num_cols)),
            cols_linked: Vec::new(),
            free_spaces: BTreeSet::new(),
            deleted_rows: Vec::new(),
        }
    }

    pub fn columns_linked(&self, row: HighsInt) -> bool {
        self.cols_linked[u(row)]
    }

    /// Adds the given row in the supplied index order.
    pub fn add_row(&mut self, index: &[HighsInt], value: &[f64], link_cols: bool) -> HighsInt {
        assert_eq!(index.len(), value.len());
        debug_assert!(index
            .iter()
            .all(|&col| col >= 0 && u(col) < self.positive.head.len()));
        let len = HighsInt::try_from(index.len()).expect("row fits HighsInt");
        let free_slot = self.free_spaces.range((len, END)..).next().copied();
        let (start, end) = if let Some((free_len, start)) = free_slot {
            self.free_spaces.remove(&(free_len, start));
            let end = start + len;
            if free_len > len {
                self.free_spaces.insert((free_len - len, end));
            }
            (start, end)
        } else {
            let start = HighsInt::try_from(self.index.len()).expect("matrix fits HighsInt");
            let end = start + len;
            self.index.resize(u(end), 0);
            self.value.resize(u(end), 0.0);
            self.row_index.resize(u(end), 0);
            self.positive.resize(u(end));
            self.negative.resize(u(end));
            (start, end)
        };

        let row = if let Some(row) = self.deleted_rows.pop() {
            self.row_range[u(row)] = (start, end);
            self.cols_linked[u(row)] = link_cols;
            row
        } else {
            let row = HighsInt::try_from(self.row_range.len()).expect("row count fits HighsInt");
            self.row_range.push((start, end));
            self.cols_linked.push(link_cols);
            row
        };
        self.index[u(start)..u(end)].copy_from_slice(index);
        self.value[u(start)..u(end)].copy_from_slice(value);
        self.row_index[u(start)..u(end)].fill(row);

        if link_cols {
            for i in start..end {
                let links = if self.value[u(i)] > 0.0 {
                    &mut self.positive
                } else {
                    &mut self.negative
                };
                links.insert_at_head(u(self.index[u(i)]), i);
            }
        }
        row
    }

    pub fn unlink_columns(&mut self, row: HighsInt) {
        if self.cols_linked[u(row)] {
            self.cols_linked[u(row)] = false;
            self.unlink_entries(row);
        }
    }

    /// `removeRow` keeps the column-linked bit until the row index is reused.
    pub fn remove_row(&mut self, row: HighsInt) {
        let (start, end) = self.row_range[u(row)];
        debug_assert!(start >= 0);
        if self.cols_linked[u(row)] {
            self.unlink_entries(row);
        }
        self.deleted_rows.push(row);
        self.free_spaces.insert((end - start, start));
        self.row_range[u(row)] = (END, END);
    }

    fn unlink_entries(&mut self, row: HighsInt) {
        let (start, end) = self.row_range[u(row)];
        for i in start..end {
            let links = if self.value[u(i)] > 0.0 {
                &mut self.positive
            } else {
                &mut self.negative
            };
            links.unlink(u(self.index[u(i)]), i);
        }
    }

    pub fn nonzero_capacity(&self) -> usize {
        self.value.len()
    }

    pub fn for_each_positive_column_entry(
        &self,
        col: HighsInt,
        f: impl FnMut(HighsInt, f64) -> bool,
    ) {
        self.for_each_column_entry(col, &self.positive, f);
    }

    pub fn for_each_negative_column_entry(
        &self,
        col: HighsInt,
        f: impl FnMut(HighsInt, f64) -> bool,
    ) {
        self.for_each_column_entry(col, &self.negative, f);
    }

    fn for_each_column_entry(
        &self,
        col: HighsInt,
        links: &ColumnLinks,
        mut f: impl FnMut(HighsInt, f64) -> bool,
    ) {
        let mut i = links.head[u(col)];
        while i != END {
            if !f(self.row_index[u(i)], self.value[u(i)]) {
                break;
            }
            i = links.next[u(i)];
        }
    }

    pub fn get_num_rows(&self) -> HighsInt {
        self.row_range.len() as HighsInt
    }

    pub fn get_num_del_rows(&self) -> HighsInt {
        self.deleted_rows.len() as HighsInt
    }

    pub fn get_row_start(&self, row: HighsInt) -> HighsInt {
        self.row_range[u(row)].0
    }

    pub fn get_row_end(&self, row: HighsInt) -> HighsInt {
        self.row_range[u(row)].1
    }

    pub fn get_ar_index(&self) -> &[HighsInt] {
        &self.index
    }

    pub fn get_ar_value(&self) -> &[f64] {
        &self.value
    }
}
