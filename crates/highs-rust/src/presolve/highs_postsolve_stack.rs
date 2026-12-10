//! Primal recovery from `highs/presolve/HighsPostsolveStack.cpp` (MIT).

use crate::mip::highs_domain_change::HighsSubstitution;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrigRowType {
    Original,
    Cut,
    Appended,
}

/// Active-to-original maps from HighsPostsolveStack. Deletions compact the
/// active index space without changing the coordinates of existing records.
pub struct PostsolveIndexMaps {
    rows: Vec<HighsInt>,
    columns: Vec<HighsInt>,
    row_types: Vec<OrigRowType>,
    linearly_transformable: Vec<bool>,
}

impl PostsolveIndexMaps {
    pub fn new(rows: HighsInt, columns: HighsInt) -> Self {
        assert!(rows >= 0 && columns >= 0);
        Self {
            rows: (0..rows).collect(),
            columns: (0..columns).collect(),
            row_types: vec![OrigRowType::Original; rows as usize],
            linearly_transformable: vec![true; columns as usize],
        }
    }

    pub fn compress(&mut self, new_rows: &[HighsInt], new_columns: &[HighsInt]) {
        compress_index_map(&mut self.columns, new_columns);
        compress_index_map(&mut self.rows, new_rows);
        compress_index_map(&mut self.row_types, new_rows);
    }

    pub fn rows(&self) -> &[HighsInt] {
        &self.rows
    }

    pub fn columns(&self) -> &[HighsInt] {
        &self.columns
    }

    pub fn row_type(&self, row: HighsInt) -> OrigRowType {
        self.row_types[row as usize]
    }

    pub fn set_row_type(&mut self, row: HighsInt, kind: OrigRowType) {
        self.row_types[row as usize] = kind;
    }

    pub fn mark_parallel_columns(&mut self, col: HighsInt, duplicate: HighsInt) {
        self.linearly_transformable[self.columns[col as usize] as usize] = false;
        self.linearly_transformable[self.columns[duplicate as usize] as usize] = false;
    }

    pub fn is_col_linearly_transformable(&self, col: HighsInt) -> bool {
        self.linearly_transformable[self.columns[col as usize] as usize]
    }
}

fn compress_index_map<T: Copy>(original: &mut Vec<T>, map: &[HighsInt]) {
    assert_eq!(original.len(), map.len());
    let mut keep = 0;
    for (old, &new) in map.iter().enumerate() {
        if new != -1 {
            assert_eq!(new as usize, keep);
            original[keep] = original[old];
            keep += 1;
        }
    }
    original.truncate(keep);
}

pub(super) fn undo_doubleton_primal(rhs: f64, coef: f64, subst_coef: f64, stay: f64) -> f64 {
    ((rhs - HighsCDouble::from(coef) * stay) / subst_coef).to_f64()
}

/// Undo the rowless doubletons recorded by conflict-graph substitutions.
/// The column values and indices already use original model coordinates.
/// The reductions are supplied in the order they were applied.
pub fn undo_conflict_graph_substitutions(
    substitutions: &[HighsSubstitution],
    col_value: &mut [f64],
) {
    for sub in substitutions.iter().rev() {
        let stay = col_value[sub.staycol as usize];
        col_value[sub.substcol as usize] = undo_doubleton_primal(sub.offset, -sub.scale, 1.0, stay);
    }
}
