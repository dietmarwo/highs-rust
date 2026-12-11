//! Initial coloured incidence graph from HiGHS `HighsSymmetry.{h,cpp}` (MIT).

use crate::ext::pdqsort::pdqsort;
use crate::lp_data::hconst::HighsVarType;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use std::cmp::Ordering;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq)]
struct MatrixValue(f64);

impl Eq for MatrixValue {}

impl PartialOrd for MatrixValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MatrixValue {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).expect("numeric matrix color")
    }
}

struct MatrixColoring {
    tolerance: f64,
    colors: BTreeMap<MatrixValue, u32>,
}

impl MatrixColoring {
    fn new(tolerance: f64) -> Self {
        Self {
            tolerance,
            colors: BTreeMap::from([
                (MatrixValue(0.0), 1),
                (MatrixValue(1.0), 2),
                (MatrixValue(f64::NEG_INFINITY), 3),
                (MatrixValue(f64::INFINITY), 4),
            ]),
        }
    }

    fn color(&mut self, value: f64) -> u32 {
        let range = MatrixValue(value - self.tolerance)..=MatrixValue(value + self.tolerance);
        if let Some((_, &color)) = self.colors.range(range).next() {
            return color;
        }
        let color = self.colors.len() as u32 + 1;
        self.colors.insert(MatrixValue(value), color);
        color
    }
}

/// The initial sparse graph uses columns followed by rows as vertex IDs.
pub(crate) struct SymmetryGraph {
    starts: Vec<usize>,
    edges: Vec<(HighsInt, u32)>,
    partition: Vec<HighsInt>,
    partition_links: Vec<usize>,
    vertex_cells: Vec<usize>,
}

type ExactRow = (u64, u64, Vec<(HighsInt, u64)>);

fn swap_preserves_rows(rows: &[(usize, &ExactRow)], first: HighsInt, second: HighsInt) -> bool {
    let mut balance = BTreeMap::new();
    for &(_, original) in rows {
        *balance.entry(original.clone()).or_insert(0_i64) += 1;
        let mut swapped = original.clone();
        for (column, _) in &mut swapped.2 {
            if *column == first {
                *column = second;
            } else if *column == second {
                *column = first;
            }
        }
        swapped.2.sort_unstable();
        *balance.entry(swapped).or_insert(0) -= 1;
    }
    balance.values().all(|&count| count == 0)
}

impl SymmetryGraph {
    pub(crate) fn new(model: &HighsLp, tolerance: f64) -> Self {
        let columns = model.num_col_ as usize;
        let rows = model.num_row_ as usize;
        let vertices = columns + rows;
        let matrix = &model.a_matrix_;
        let nonzeros = matrix.index_.len();
        let mut starts = vec![0; vertices + 1];
        let mut edges = vec![(0, 0); 2 * nonzeros];
        let mut row_sizes = vec![0; rows];
        let mut coloring = MatrixColoring::new(tolerance);
        for (start, &offset) in starts[..=columns].iter_mut().zip(&matrix.start_) {
            *start = offset as usize;
        }
        for (entry, (&row, &value)) in matrix.index_.iter().zip(&matrix.value_).enumerate() {
            edges[entry] = (row + model.num_col_, coloring.color(value));
            row_sizes[row as usize] += 1;
        }
        let mut row_offset = nonzeros;
        for (i, &size) in row_sizes.iter().enumerate() {
            starts[columns + i] = row_offset;
            row_offset += size;
        }
        starts[vertices] = row_offset;
        for column in 0..columns {
            for edge in starts[column]..starts[column + 1] {
                let (vertex, color) = edges[edge];
                let row = vertex as usize - columns;
                let position = starts[vertex as usize + 1] - row_sizes[row];
                row_sizes[row] -= 1;
                edges[position] = (column as HighsInt, color);
            }
        }

        let mut vertex_cells = vec![0; vertices];
        let mut column_colors = BTreeMap::new();
        for column in 0..columns {
            let lower = model.col_lower_[column];
            let upper = model.col_upper_[column];
            let kind = model.integrality_.get(column).copied().unwrap_or(HighsVarType::Continuous);
            let signature = (
                coloring.color(model.col_cost_[column]), coloring.color(lower), coloring.color(upper),
                kind as u8, starts[column + 1] - starts[column],
            );
            let binary = lower == 0.0 && upper == 1.0 && kind != HighsVarType::Continuous;
            let next = column_colors.len() + 1 + if binary { 0 } else { columns + 1 };
            vertex_cells[column] = *column_colors.entry(signature).or_insert(next);
        }
        let mut row_colors = BTreeMap::new();
        for row in 0..rows {
            let vertex = columns + row;
            let signature = (
                coloring.color(model.row_lower_[row]), coloring.color(model.row_upper_[row]),
                starts[vertex + 1] - starts[vertex],
            );
            let next = row_colors.len() + 2 * columns + 2;
            vertex_cells[vertex] = *row_colors.entry(signature).or_insert(next);
        }
        let mut partition: Vec<_> = (0..vertices as HighsInt).collect();
        pdqsort(&mut partition, |&a, &b| vertex_cells[a as usize] < vertex_cells[b as usize]);
        let mut partition_links = vec![0; vertices];
        let mut cell = 0;
        let mut color = 0;
        for (i, &vertex) in partition.iter().enumerate() {
            let vertex = vertex as usize;
            if vertex_cells[vertex] != color {
                color = vertex_cells[vertex];
                partition_links[cell] = i;
                cell = i;
            }
            vertex_cells[vertex] = cell;
            partition_links[i] = cell;
        }
        if vertices != 0 {
            partition_links[cell] = vertices;
        }
        Self { starts, edges, partition, partition_links, vertex_cells }
    }

    /// Certify the subset of binary transpositions which leave all rows
    /// fixed. Initial colors are candidates only. Each accepted swap also
    /// has identical original coefficients, bounds, type, and cost.
    pub(crate) fn binary_twins(&self, model: &HighsLp, expired: impl Fn() -> bool) -> Vec<Vec<HighsInt>> {
        let mut result = Vec::new();
        let mut start = 0;
        while start < self.partition.len() {
            if expired() {
                break;
            }
            let end = self.partition_links[start];
            debug_assert_eq!(self.vertex_cells[self.partition[start] as usize], start);
            let first = self.partition[start] as usize;
            if first >= model.num_col_ as usize {
                break;
            }
            if end - start >= 2 && model.integrality_[first] == HighsVarType::Integer
                && model.col_lower_[first] == 0.0 && model.col_upper_[first] == 1.0
            {
                let mut equal = BTreeMap::<(u64, Vec<(HighsInt, u64)>), Vec<HighsInt>>::new();
                for &col in &self.partition[start..end] {
                    let i = col as usize;
                    if model.integrality_[i] == HighsVarType::Integer
                        && model.col_lower_[i] == 0.0 && model.col_upper_[i] == 1.0
                    {
                        let range = self.starts[i]..self.starts[i + 1];
                        let mut row_values: Vec<_> = self.edges[range.clone()].iter()
                            .zip(&model.a_matrix_.value_[range])
                            .map(|(&(row, _), &value)| (row, value.to_bits())).collect();
                        row_values.sort_unstable();
                        equal.entry((model.col_cost_[i].to_bits(), row_values)).or_default().push(col);
                    }
                }
                result.extend(equal.into_values().filter(|group| group.len() >= 2).map(|mut group| {
                    group.sort_unstable();
                    group
                }));
            }
            start = end;
        }
        result.sort_unstable_by_key(|group| group[0]);
        result
    }

    /// Extend the binary transpositions to pairs that can exchange original
    /// rows. Both row bounds and all coefficients must match after the swap.
    pub(crate) fn binary_orders(&self, model: &HighsLp, expired: impl Fn() -> bool) -> Vec<Vec<HighsInt>> {
        let mut orders = self.binary_twins(model, &expired);
        let ncols = model.num_col_ as usize;
        let mut candidates = BTreeMap::<(usize, u64, Vec<(usize, u32)>), Vec<HighsInt>>::new();
        for column in 0..ncols {
            if expired() {
                return orders;
            }
            if model.integrality_[column] != HighsVarType::Integer || model.col_lower_[column] != 0.0
                || model.col_upper_[column] != 1.0
            {
                continue;
            }
            let neighbors = &self.edges[self.starts[column]..self.starts[column + 1]];
            let mut signature: Vec<_> = neighbors.iter().map(|&(row, color)| (self.vertex_cells[row as usize], color)).collect();
            signature.sort_unstable();
            candidates.entry((self.vertex_cells[column], model.col_cost_[column].to_bits(), signature))
                .or_default().push(column as HighsInt);
        }
        let mut fixed_row_group = BTreeMap::new();
        for group in &orders {
            fixed_row_group.extend(group.iter().map(|&column| (column, group[0])));
        }
        let distinct_groups = |pair: &[HighsInt]| {
            fixed_row_group.get(&pair[0]).copied().unwrap_or(pair[0])
                != fixed_row_group.get(&pair[1]).copied().unwrap_or(pair[1])
        };
        if !candidates.values().any(|columns| columns.windows(2).any(distinct_groups)) {
            return orders;
        }
        let mut exact_rows: Vec<ExactRow> = model.row_lower_.iter().zip(&model.row_upper_)
            .map(|(&lower, &upper)| (lower.to_bits(), upper.to_bits(), Vec::new())).collect();
        let matrix = &model.a_matrix_;
        for column in 0..ncols {
            for i in matrix.start_[column] as usize..matrix.start_[column + 1] as usize {
                exact_rows[matrix.index_[i] as usize].2.push((column as HighsInt, matrix.value_[i].to_bits()));
            }
        }
        for columns in candidates.values() {
            for pair in columns.windows(2).filter(|pair| distinct_groups(pair)) {
                if expired() {
                    return orders;
                }
                let (first, second) = (pair[0], pair[1]);
                let mut affected = Vec::new();
                for column in [first as usize, second as usize] {
                    for &(vertex, _) in &self.edges[self.starts[column]..self.starts[column + 1]] {
                        let row = vertex as usize - ncols;
                        affected.push((row, &exact_rows[row]));
                    }
                }
                affected.sort_unstable_by_key(|&(index, _)| index);
                affected.dedup_by_key(|(index, _)| *index);
                if swap_preserves_rows(&affected, first, second) {
                    orders.push(vec![first, second]);
                }
            }
        }
        orders
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approximate_colors_require_exact_binary_transpositions() {
        let mut model = HighsLp::new();
        model.num_col_ = 4;
        model.num_row_ = 1;
        model.set_matrix_dimensions();
        model.col_cost_ = vec![1.0, 1.0, 1.0 + 1e-10, 1.0];
        model.col_lower_ = vec![0.0; 4];
        model.col_upper_ = vec![1.0; 4];
        model.integrality_ = vec![HighsVarType::Integer; 4];
        model.row_lower_ = vec![f64::NEG_INFINITY];
        model.row_upper_ = vec![2.0];
        model.a_matrix_.start_ = vec![0, 1, 2, 3, 4];
        model.a_matrix_.index_ = vec![0; 4];
        model.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0 + 1e-10];
        let graph = SymmetryGraph::new(&model, 1e-9);
        assert_eq!(graph.starts, [0, 1, 2, 3, 4, 8]);
        assert_eq!(graph.edges, [(4, 2), (4, 2), (4, 2), (4, 2), (0, 2), (1, 2), (2, 2), (3, 2)]);
        assert_eq!(graph.vertex_cells, [0, 0, 0, 0, 4]);
        assert_eq!(graph.binary_twins(&model, || false), [vec![0, 1]]);
        assert!(graph.binary_twins(&model, || true).is_empty());
    }

    #[test]
    fn binary_transposition_can_exchange_rows() {
        let mut model = HighsLp::new();
        model.num_col_ = 3;
        model.num_row_ = 2;
        model.set_matrix_dimensions();
        model.col_cost_ = vec![1.0, 1.0, 0.0];
        model.col_lower_ = vec![0.0; 3];
        model.col_upper_ = vec![1.0; 3];
        model.integrality_ = vec![HighsVarType::Integer, HighsVarType::Integer, HighsVarType::Continuous];
        model.row_lower_ = vec![f64::NEG_INFINITY; 2];
        model.row_upper_ = vec![1.0; 2];
        model.a_matrix_.start_ = vec![0, 1, 2, 4];
        model.a_matrix_.index_ = vec![0, 1, 0, 1];
        model.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 2.0];
        let graph = SymmetryGraph::new(&model, 1e-9);
        assert!(graph.binary_twins(&model, || false).is_empty());
        assert_eq!(graph.binary_orders(&model, || false), [vec![0, 1]]);
        model.a_matrix_.value_[3] += 1e-10;
        let graph = SymmetryGraph::new(&model, 1e-9);
        assert!(graph.binary_orders(&model, || false).is_empty());
    }
}
