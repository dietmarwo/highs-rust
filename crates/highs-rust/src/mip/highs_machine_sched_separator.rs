//! Single-machine scheduling separator from HiGHS v1.16.1 (MIT).

use super::highs_clique_table::{CliqueVar, HighsCliqueTable};
use super::highs_cut_generation::Cut;
use super::highs_domain::BoundHistory;
use super::highs_implications::HighsImplications;
use crate::ext::pdqsort::pdqsort;
use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_hash::{CxxPair, CxxTuple3, HighsHashTable};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

type JobPair = CxxPair<HighsInt, HighsInt>;
type JobOrder = CxxTuple3<HighsInt, HighsInt, HighsInt>;

#[derive(Clone, Copy, Default)]
struct Precedence {
    delay: f64,
    binary: HighsInt,
    when_one: bool,
}

pub(super) fn separate_schedule(
    model: &HighsLp,
    domain: &mut BoundHistory<'_>,
    cliques: &mut HighsCliqueTable,
    implications: &HighsImplications,
    point: &[f64],
) -> Vec<Cut> {
    let maximum_rows = model.num_row_.saturating_mul(2).min(50000);
    let mut adjacency: HighsHashTable<JobPair, Precedence> =
        HighsHashTable::with_capacity((maximum_rows + 2) as u64);
    let mut binaries: HighsHashTable<JobPair, Vec<HighsInt>> = HighsHashTable::new();
    let mut orders: HighsHashTable<JobOrder, u8> = HighsHashTable::new();
    let mut degrees = vec![0; model.num_col_ as usize];
    let mut largest = (-1, 0);
    let (lower, _) = domain.bounds();
    let mut rows = HighsSparseMatrix::default();
    rows.create_rowwise(&model.a_matrix_);
    let mut active_rows = 0;
    for row in 0..model.num_row_ as usize {
        let (row_lo, row_hi) = (model.row_lower_[row], model.row_upper_[row]);
        let entries = rows.start_[row] as usize..rows.start_[row + 1] as usize;
        if row_lo == row_hi || entries.len() != 3 {
            continue;
        }
        let mut positive = None;
        let mut negative = None;
        let mut binary = None;
        for entry in entries {
            let column = rows.index_[entry];
            let value = rows.value_[entry];
            if lower[column as usize] == f64::NEG_INFINITY {
                break;
            }
            if domain.is_binary(column) {
                if binary.is_some() {
                    break;
                }
                binary = Some((column, value));
            } else if value == 1.0 && positive.is_none() {
                positive = Some(column);
            } else if value == -1.0 && negative.is_none() {
                negative = Some(column);
            } else {
                break;
            }
        }
        let (Some(pos), Some(neg), Some((bin, value))) = (positive, negative, binary) else {
            continue;
        };
        for (source, target, when_zero, when_one) in [
            (pos, neg, -row_hi, -row_hi + value),
            (neg, pos, row_lo, row_lo - value),
        ] {
            let delay = when_zero.max(when_one);
            if delay <= 0.0 {
                continue;
            }
            let arc = JobPair::new(source, target);
            let precedence = Precedence {
                delay,
                binary: bin,
                when_one: when_one >= when_zero,
            };
            if let Some(old) = adjacency.find_mut(&arc) {
                if old.delay < delay {
                    *old = precedence;
                }
            } else {
                let degree = &mut degrees[target as usize];
                *degree += 1;
                if *degree > largest.1 || (*degree == largest.1 && target < largest.0) {
                    largest = (target, *degree);
                }
                adjacency.insert(arc, precedence);
            }
            let pair = JobPair::new(source.min(target), source.max(target));
            let order = JobOrder::new(pair.first, pair.second, bin);
            let bit = u8::from(precedence.when_one) + if source < target { 0 } else { 2 };
            *orders.get_or_insert(&order) |= 1 << bit;
            if source < target {
                binaries.get_or_insert(&pair).push(bin);
            }
            active_rows += 1;
        }
        if active_rows >= maximum_rows {
            break;
        }
    }

    let mut clique = Vec::with_capacity(2);
    for entry in binaries.iter() {
        let mut first: Option<CliqueVar> = None;
        for &binary in entry.value() {
            let &mask = orders
                .find(&JobOrder::new(entry.key().first, entry.key().second, binary))
                .unwrap();
            let when_one = match mask {
                mask if mask & 9 == 9 => false,
                mask if mask & 6 == 6 => true,
                _ => continue,
            };
            let literal = CliqueVar {
                col: binary,
                val: when_one,
            };
            let Some(reference) = first else {
                first = Some(literal);
                continue;
            };
            if reference.col == binary {
                continue;
            }
            for (a, b) in [
                (reference, literal.complement()),
                (reference.complement(), literal),
            ] {
                clique.clear();
                clique.extend([a, b]);
                cliques.add_clique(
                    domain,
                    &mut clique,
                    false,
                    K_HIGHS_I_INF,
                    Some(implications),
                );
            }
            if domain.infeasible() {
                return Vec::new();
            }
        }
    }
    if active_rows <= 5 {
        return Vec::new();
    }

    let mut candidates: Vec<_> = adjacency
        .iter()
        .filter_map(|entry| (entry.key().second == largest.0).then_some(entry.key().first))
        .collect();
    pdqsort(&mut candidates, |&a, &b| {
        degrees[a as usize] > degrees[b as usize]
    });
    let mut jobs = vec![largest.0];
    let mut processing = vec![f64::INFINITY];
    let (lower, _) = domain.bounds();
    let mut release = lower[largest.0 as usize];
    for candidate in candidates {
        let pairs: Option<Vec<_>> = jobs
            .iter()
            .map(|&job| {
                let from = adjacency.find(&JobPair::new(candidate, job))?;
                let to = adjacency.find(&JobPair::new(job, candidate))?;
                (from.binary == to.binary && from.when_one != to.when_one)
                    .then_some((from.delay, to.delay))
            })
            .collect();
        let Some(pairs) = pairs else { continue };
        let mut delay = f64::INFINITY;
        for (&(from, to), incumbent) in pairs.iter().zip(&mut processing) {
            delay = delay.min(from);
            *incumbent = incumbent.min(to);
        }
        release = release.min(lower[candidate as usize]);
        jobs.push(candidate);
        processing.push(delay);
    }
    if jobs.len() < 3 {
        return Vec::new();
    }

    let mut cuts = Vec::new();
    let mut positions = vec![None; model.num_col_ as usize];
    let tolerance = domain.feasibility_tolerance();
    for &job in &jobs {
        let mut cut = Cut {
            columns: Vec::new(),
            values: Vec::new(),
            rhs: 0.0 - release,
            integral: false,
        };
        for (&other, &delay) in jobs.iter().zip(&processing) {
            if job == other {
                continue;
            }
            let arc = adjacency.find(&JobPair::new(other, job)).unwrap();
            let coefficient = if arc.when_one {
                delay
            } else {
                cut.rhs -= delay;
                -delay
            };
            let position = &mut positions[arc.binary as usize];
            if let Some(position) = *position {
                cut.values[position] += coefficient;
            } else {
                *position = Some(cut.columns.len());
                cut.columns.push(arc.binary);
                cut.values.push(coefficient);
            }
        }
        let mut index = 0;
        while index < cut.columns.len() {
            positions[cut.columns[index] as usize] = None;
            if cut.values[index] == 0.0 {
                cut.columns.swap_remove(index);
                cut.values.swap_remove(index);
            } else {
                index += 1;
            }
        }
        cut.columns.push(job);
        cut.values.push(-1.0);
        let mut violation = -cut.rhs;
        for (&column, &coefficient) in cut.columns.iter().zip(&cut.values) {
            violation += point[column as usize] * coefficient;
        }
        if violation >= 10.0 * tolerance {
            cuts.push(cut);
        }
    }
    cuts
}
