//! Default sliced maximum-volume basis update from IPX `maxvolume.cc` (MIT).

use super::basis::{Basis, BasisError};
use super::model::Model;
use crate::ext::pdqsort::pdqsort;

pub(super) const PIVOT_ZERO: f64 = 1e-7;

pub(super) fn improve_basis(
    model: &Model,
    basis: &mut Basis<'_>,
    scale: &[f64],
    timed_out: &mut impl FnMut() -> bool,
) -> Result<(), BasisError> {
    let m = model.num_rows;
    let slices = (5 + m / 10000).min(m);
    let mut inv_basic: Vec<_> = basis
        .columns
        .iter()
        .map(|&j| {
            if basis.status(j) == 0 {
                1.0 / scale[j]
            } else {
                0.0
            }
        })
        .collect();
    let mut nonbasic_scale: Vec<_> = scale
        .iter()
        .enumerate()
        .map(|(j, &s)| if basis.status(j) == -1 { s } else { 0.0 })
        .collect();
    let mut perm: Vec<_> = (0..m).collect();
    pdqsort(&mut perm, |&i, &j| (inv_basic[i], i) < (inv_basic[j], j));
    let mut used = vec![false; m];
    for slice in 0..slices {
        used.fill(false);
        for &p in perm.iter().skip(slice).step_by(slices) {
            used[p] = true;
        }
        let rhs: Vec<_> = (0..m)
            .map(|p| if used[p] { inv_basic[p] } else { 0.0 })
            .collect();
        let work = basis.solve(&rhs, true)?;
        let mut weights: Vec<_> = nonbasic_scale
            .iter()
            .enumerate()
            .map(|(j, &s)| {
                if s != 0.0 {
                    model.ai.dot_column(j, &work) * s
                } else {
                    0.0
                }
            })
            .collect();
        let mut candidates = Vec::new();
        let mut skipped = 0;
        loop {
            if candidates.is_empty() {
                candidates.extend(find_top_two(&weights));
            }
            let enter = *candidates.last().unwrap();
            if weights[enter] == 0.0 {
                break;
            }
            if timed_out() {
                return Err(BasisError::TimeLimit);
            }
            let (mut ftran, order) = basis.ftran(enter)?;
            let mut max = 0.0;
            let mut p = 0;
            for &i in &order {
                let a = ftran[i];
                let scaled = a * nonbasic_scale[enter] * inv_basic[i];
                if scaled.abs() > max && a.abs() > PIVOT_ZERO {
                    max = scaled.abs();
                    p = i;
                }
                ftran[i] = scaled;
            }
            if max <= 2.0 {
                weights[enter] = 0.0;
                nonbasic_scale[enter] = 0.0;
                candidates.pop();
                skipped += 1;
                if skipped > 10 {
                    break;
                }
                continue;
            }
            let weight: f64 = order.iter().filter(|&&i| used[i]).map(|&i| ftran[i]).sum();
            let leave = basis.columns[p];
            let (row, row_order, _, _) = basis.tableau(p, true)?;
            let pivot = row[enter];
            if !basis.exchange_stable(p, enter, pivot, 0, timed_out)? {
                continue;
            }
            let entering_scale = nonbasic_scale[enter];
            let leaving_inv_scale = inv_basic[p];
            nonbasic_scale[leave] = 1.0 / leaving_inv_scale;
            inv_basic[p] = 1.0 / entering_scale;
            nonbasic_scale[enter] = 0.0;
            let flag = f64::from(u8::from(used[p]));
            let alpha = (flag - weight) / (entering_scale * pivot);
            for j in row_order {
                weights[j] += alpha * row[j] * nonbasic_scale[j];
            }
            weights[leave] = flag + alpha / leaving_inv_scale;
            weights[enter] = 0.0;
            candidates.clear();
        }
    }
    Ok(())
}

fn find_top_two(weights: &[f64]) -> [usize; 2] {
    let mut best = 0;
    let mut second = 0;
    let mut max = 0.0;
    let mut runner_up = 0.0;
    for (j, weight) in weights.iter().enumerate() {
        let magnitude = weight.abs();
        if magnitude > max {
            runner_up = max;
            max = magnitude;
            second = best;
            best = j;
        } else if magnitude > runner_up {
            runner_up = magnitude;
            second = j;
        }
    }
    [second, best]
}
