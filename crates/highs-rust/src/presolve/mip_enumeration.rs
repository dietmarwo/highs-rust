//! Short binary-row enumeration from HPresolveEnumeration.cpp (MIT).

use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::mip::highs_domain::{BoundHistory, Reason};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_implications::HighsImplications;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

const MAX_ROW_SIZE: usize = 8;
const MAX_ROWS_CHECKED: usize = 400;

struct Candidate {
    row: HighsInt,
    score: f64,
    secondary: HighsInt,
    tie: HighsInt,
    signature: u64,
    columns: Vec<HighsInt>,
}

fn binary_row(matrix: &HighsSparseMatrix, row: HighsInt, domain: &BoundHistory<'_>, columns: &mut Vec<HighsInt>) -> bool {
    columns.clear();
    for pos in matrix.start_[row as usize]..matrix.start_[row as usize + 1] {
        let col = matrix.index_[pos as usize];
        if domain.fixed_value(col).is_some() {
            continue;
        }
        if !domain.is_binary(col) || columns.len() == MAX_ROW_SIZE {
            return false;
        }
        columns.push(col);
    }
    columns.sort_unstable();
    !columns.is_empty()
}

fn candidates(
    matrix: &HighsSparseMatrix, domain: &BoundHistory<'_>, cliques: &HighsCliqueTable,
    probes: &[HighsInt], seed: HighsUInt,
) -> Vec<Candidate> {
    let mut random = HighsRandom::new(seed);
    let mut rows = Vec::new();
    let mut columns = Vec::with_capacity(MAX_ROW_SIZE);
    for row in 0..matrix.num_row_ {
        if domain.is_redundant_row(row) || !binary_row(matrix, row, domain, &mut columns) {
            continue;
        }
        let mut signature = 0u64;
        let mut score = 0;
        let mut secondary = 0;
        for &col in &columns {
            let down = cliques.num_literal_implications(CliqueVar { col, val: false });
            let up = cliques.num_literal_implications(CliqueVar { col, val: true });
            score += (down as i64 * up as i64).min(5000) / (1 + probes[col as usize] as i64);
            secondary += (down + up).min(100);
            signature |= 1u64 << (HighsHashHelpers::hash(&col) >> 58);
        }
        rows.push(Candidate {
            row, score: -(score as f64 / columns.len() as f64),
            secondary: -secondary, tie: random.integer(), signature, columns: columns.clone(),
        });
    }
    rows.sort_unstable_by(|a, b| {
        a.score.partial_cmp(&b.score).unwrap()
            .then_with(|| (a.secondary, a.tie, a.row).cmp(&(b.secondary, b.tie, b.row)))
    });
    let mut considered = 0;
    for i in 0..rows.len().saturating_sub(1) {
        if rows[i].row < 0 {
            continue;
        }
        considered += 1;
        if considered >= MAX_ROWS_CHECKED {
            break;
        }
        let (prefix, rest) = rows.split_at_mut(i + 1);
        let first = &prefix[i];
        let mut remaining = 0;
        for other in rest.iter_mut().filter(|row| row.row >= 0) {
            let shorter = first.columns.len().min(other.columns.len());
            let collisions = (first.columns.len() - first.signature.count_ones() as usize)
                .min(other.columns.len() - other.signature.count_ones() as usize);
            let shared = (first.signature & other.signature).count_ones() as usize;
            if shared + collisions >= (51 * shorter).div_ceil(100) {
                let overlap = first.columns.iter().filter(|col| other.columns.binary_search(col).is_ok()).count();
                if 100 * overlap / shorter > 50 {
                    other.row = -1;
                    continue;
                }
            }
            remaining += 1;
        }
        if remaining <= 1 {
            break;
        }
    }
    rows.retain(|row| row.row >= 0);
    rows.truncate(MAX_ROWS_CHECKED);
    rows
}

#[derive(Default)]
struct Assignments {
    points: Vec<u8>,
    worst_bounds: Vec<(HighsInt, [f64; 2])>,
}

impl Assignments {
    fn save(&mut self, columns: &[HighsInt], domain: &BoundHistory<'_>, baseline: (&[f64], &[f64])) {
        let (lower, upper) = domain.bounds();
        if self.points.is_empty() {
            self.worst_bounds.extend(domain.changed_cols().iter().map(|&col| {
                let i = col as usize;
                (col, [lower[i], upper[i]])
            }));
        } else {
            let mut k = 0;
            while k < self.worst_bounds.len() {
                let (col, bound) = &mut self.worst_bounds[k];
                let i = *col as usize;
                if domain.is_changed_col(*col) {
                    bound[0] = bound[0].min(lower[i]);
                    bound[1] = bound[1].max(upper[i]);
                    if bound[0] > baseline.0[i] || bound[1] < baseline.1[i] {
                        k += 1;
                        continue;
                    }
                }
                self.worst_bounds.swap_remove(k);
            }
        }
        let point = columns.iter().enumerate().fold(0u8, |bits, (i, &col)| {
            bits | (u8::from(lower[col as usize] != 0.0) << i)
        });
        self.points.push(point);
    }
}

fn branch(
    domain: &mut BoundHistory<'_>, col: HighsInt, up: bool,
    cliques: &HighsCliqueTable, implications: &HighsImplications,
) {
    let (boundtype, boundval) = if up { (HighsBoundType::Lower, 1.0) } else { (HighsBoundType::Upper, 0.0) };
    domain.change_bound_with_implications(
        HighsDomainChange { column: col, boundtype, boundval },
        Reason::branching(), cliques, Some(implications),
    );
}

fn enumerate_row(
    columns: &[HighsInt], domain: &mut BoundHistory<'_>, cliques: &HighsCliqueTable,
    implications: &HighsImplications, baseline: (&[f64], &[f64]),
) -> Assignments {
    let mut assignments = Assignments::default();
    let mut levels = Vec::with_capacity(columns.len());
    loop {
        if !domain.infeasible() {
            if let Some(&col) = columns.iter().find(|&&col| domain.fixed_value(col).is_none()) {
                levels.push(domain.changed_cols().len());
                branch(domain, col, false, cliques, implications);
                continue;
            }
            domain.propagate_model_rows(cliques, Some(implications));
            if !domain.infeasible() {
                assignments.save(columns, domain, baseline);
            }
        }
        let mut opposite = None;
        while let Some(mark) = levels.pop() {
            let previous = domain.backtrack().expect("enumeration branch");
            domain.clear_changed_cols(mark);
            if previous.boundtype == HighsBoundType::Upper {
                opposite = Some((previous.column, mark));
                break;
            }
        }
        let Some((col, mark)) = opposite else { break };
        levels.push(mark);
        branch(domain, col, true, cliques, implications);
    }
    assignments
}

fn analyse(
    assignments: Assignments, columns: &[HighsInt], domain: &mut BoundHistory<'_>,
    cliques: &mut HighsCliqueTable, implications: &HighsImplications,
) {
    let mut literals = Vec::with_capacity(columns.len());
    let cardinality = assignments.points.iter().map(|point| point.count_ones() as usize);
    let min = cardinality.clone().min().expect("nonempty enumeration");
    let max = cardinality.max().expect("nonempty enumeration");
    if max == 1 || min == columns.len() - 1 {
        literals.extend(columns.iter().map(|&col| CliqueVar { col, val: max == 1 }));
        cliques.add_clique(domain, &mut literals, max == min, K_HIGHS_I_INF, Some(implications));
        if domain.infeasible() {
            return;
        }
    }
    for (column, [lo, hi]) in assignments.worst_bounds {
        for (boundtype, boundval) in [(HighsBoundType::Lower, lo), (HighsBoundType::Upper, hi)] {
            domain.change_bound_with_implications(
                HighsDomainChange { column, boundtype, boundval }, Reason::unspecified(), cliques, Some(implications),
            );
            if domain.infeasible() {
                return;
            }
        }
    }
    for (i, &first) in columns.iter().enumerate() {
        for (j, &second) in columns.iter().enumerate().skip(i + 1) {
            let different = |point: u8| ((point >> i) ^ (point >> j)) & 1;
            let delta = different(assignments.points[0]);
            if assignments.points.iter().all(|&point| different(point) == delta) {
                literals.clear();
                literals.push(CliqueVar { col: first, val: false });
                literals.push(CliqueVar { col: second, val: delta == 0 });
                cliques.add_clique(domain, &mut literals, true, K_HIGHS_I_INF, Some(implications));
                if domain.infeasible() {
                    return;
                }
            }
        }
    }
}

/// Traverse short binary rows after probing preparation. The caller owns
/// transferring the global bound and clique changes back to presolve.
pub fn enumerate_binary_rows(
    matrix: &HighsSparseMatrix, domain: &mut BoundHistory<'_>, cliques: &mut HighsCliqueTable,
    implications: &HighsImplications, probes: &[HighsInt], seed: HighsUInt, interrupted: impl Fn() -> bool,
) -> bool {
    let rows = candidates(matrix, domain, cliques, probes, seed);
    let mut fails = 0;
    let mut columns = Vec::with_capacity(MAX_ROW_SIZE);
    let (lower, upper) = domain.bounds();
    let (mut lower, mut upper) = (lower.to_vec(), upper.to_vec());
    for candidate in rows {
        if interrupted() {
            return false;
        }
        if domain.is_redundant_row(candidate.row) || !binary_row(matrix, candidate.row, domain, &mut columns) {
            continue;
        }
        let assignments = enumerate_row(&columns, domain, cliques, implications, (&lower, &upper));
        if assignments.points.is_empty() {
            domain.mark_infeasible(Reason::unspecified());
            return true;
        }
        let before = (domain.changed_cols().len(), cliques.num_cliques(), cliques.substitutions().len());
        analyse(assignments, &columns, domain, cliques, implications);
        if domain.infeasible() {
            return true;
        }
        let (lo, hi) = domain.bounds();
        for &col in domain.changed_cols() {
            let col = col as usize;
            lower[col] = lo[col];
            upper[col] = hi[col];
        }
        let after = (domain.changed_cols().len(), cliques.num_cliques(), cliques.substitutions().len());
        domain.clear_changed_cols(0);
        fails = if after == before { fails + 1 } else { 0 };
        if fails > 6 {
            break;
        }
    }
    true
}
