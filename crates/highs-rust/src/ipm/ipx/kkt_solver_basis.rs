//! Basis-preconditioned KKT solves from IPX `kkt_solver_basis.cc` and
//! `splitted_normal_matrix.cc` in HiGHS v1.16.1 (MIT).

use super::basis::{make_fixed, Basis, BasisError};
use super::conjugate_residuals::{self, dot, CrStatus};
use super::iterate::{Iterate, VariableState};
use super::kkt_solver_diag::KktSolution;
use super::maxvolume::{improve_basis, PIVOT_ZERO};
use super::model::Model;
use super::sparse_matrix::SparseMatrix;
use crate::ipm::basiclu::basiclu_get_factors::TriangularCsc;
use crate::ipm::basiclu::LuInt;
use crate::util::highs_cdouble::HighsCDouble;

pub struct BasisKkt<'a> {
    model: &'a Model,
    basis: Basis<'a>,
    scale: Vec<f64>,
    normal: Option<SplitNormal>,
    precise: bool,
}

impl<'a> BasisKkt<'a> {
    pub fn new(model: &'a Model, basis: Basis<'a>) -> Self {
        Self {
            model,
            basis,
            scale: Vec::new(),
            normal: None,
            precise: false,
        }
    }

    pub fn factorize(
        &mut self,
        point: &mut Iterate,
        mut timed_out: impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        self.scale = point
            .state
            .iter()
            .enumerate()
            .map(|(j, state)| match state {
                VariableState::Fixed => 0.0,
                VariableState::Free
                | VariableState::ImpliedEquality
                | VariableState::ImpliedLower
                | VariableState::ImpliedUpper => f64::INFINITY,
                _ => 1.0 / (point.zl[j] / point.xl[j] + point.zu[j] / point.xu[j]).sqrt(),
            })
            .collect();
        let evaluation = point.evaluate(self.model);
        if evaluation.primal_objective >= evaluation.dual_objective {
            self.drop_primal(point, &mut timed_out)?;
            self.drop_dual(point, &mut timed_out)?;
        }
        improve_basis(self.model, &mut self.basis, &self.scale, &mut timed_out)?;
        self.normal = Some(SplitNormal::prepare(
            self.model,
            &mut self.basis,
            &self.scale,
            &mut timed_out,
        )?);
        Ok(())
    }

    fn drop_primal(
        &mut self,
        point: &mut Iterate,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let candidates: Vec<_> = self
            .basis
            .columns
            .iter()
            .enumerate()
            .filter_map(|(p, &j)| {
                let (x, z) = if point.xl[j] <= point.xu[j] {
                    (point.xl[j], point.zl[j])
                } else {
                    (point.xu[j], point.zu[j])
                };
                (self.basis.status(j) == 0 && x < 0.01 * z && x <= 1e-9).then_some((p, j))
            })
            .collect();
        for (p, j) in candidates.into_iter().rev() {
            loop {
                let (row, order, _, _) = self.basis.tableau(p, true)?;
                let inv = 1.0 / self.scale[j];
                let mut max = 2.0;
                let mut enter = None;
                for k in order {
                    let a = row[k].abs();
                    let v = a * self.scale[k] * inv;
                    if a > PIVOT_ZERO && v > max {
                        max = v;
                        enter = Some(k);
                    }
                }
                if let Some(k) = enter {
                    if !self.basis.exchange_stable(p, k, row[k], 1, timed_out)? {
                        continue;
                    }
                } else {
                    point.state[j] = if point.zl[j] / point.xl[j] > point.zu[j] / point.xu[j] {
                        VariableState::ImpliedLower
                    } else {
                        VariableState::ImpliedUpper
                    };
                    point.xl[j] = f64::INFINITY;
                    point.xu[j] = f64::INFINITY;
                    self.basis.free_basic(j);
                    self.scale[j] = f64::INFINITY;
                }
                break;
            }
        }
        Ok(())
    }

    fn drop_dual(
        &mut self,
        point: &mut Iterate,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let candidates: Vec<_> = (0..point.x.len())
            .filter(|&j| {
                let (x, z) = if point.zl[j] >= point.zu[j] {
                    (point.xl[j], point.zl[j])
                } else {
                    (point.xu[j], point.zu[j])
                };
                self.basis.status(j) == -1 && z < 0.01 * x && z <= 1e-9
            })
            .collect();
        for j in candidates.into_iter().rev() {
            loop {
                let (ftran, order) = self.basis.ftran(j)?;
                let mut max = 2.0;
                let mut leave = None;
                for p in order {
                    let a = ftran[p].abs();
                    let v = a * (1.0 / self.scale[self.basis.columns[p]]) * self.scale[j];
                    if a > PIVOT_ZERO && v > max {
                        max = v;
                        leave = Some(p);
                    }
                }
                if let Some(p) = leave {
                    if !self.basis.exchange_stable(p, j, ftran[p], -1, timed_out)? {
                        continue;
                    }
                } else {
                    make_fixed(point, j, point.x[j]);
                    self.basis.fix_nonbasic(j);
                    self.scale[j] = 0.0;
                }
                break;
            }
        }
        Ok(())
    }

    pub fn solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        tol: f64,
        max_iter: Option<usize>,
        timed_out: impl Fn() -> bool,
    ) -> Result<KktSolution, BasisError> {
        let normal = self
            .normal
            .as_ref()
            .expect("basis factorized before KKT solve");
        let m = self.model.num_rows;
        let matrix = &self.model.ai;
        let mut work = vec![0.0; m];
        let mut any_free = false;
        for (p, &j) in self.basis.columns.iter().enumerate() {
            if self.basis.status(j) == 1 {
                any_free = true;
                work[p] = a[j];
            }
        }
        if any_free {
            work = self.basis.solve(&work, true)?;
        }
        let mut rhs = vec![0.0; m];
        for (j, &aj) in a.iter().enumerate() {
            if self.basis.status(j) == -1 {
                let d2 = self.scale[j] * self.scale[j];
                let alpha = if any_free {
                    (aj - matrix.dot_column(j, &work)) * d2
                } else {
                    d2 * aj
                };
                matrix.scatter_column(j, alpha, &mut rhs);
            }
        }
        rhs = self.basis.solve(&rhs, false)?;
        work = self.basis.solve(b, false)?;
        for (p, &j) in self.basis.columns.iter().enumerate() {
            let d = self.scale[j];
            rhs[p] = if self.basis.status(j) == 0 {
                (rhs[p] - work[p]) / d + a[j] * d
            } else {
                0.0
            };
        }
        for (k, &p) in normal.perm.iter().enumerate() {
            work[k] = rhs[p];
        }
        let mut lhs = vec![0.0; m];
        let limit = max_iter.unwrap_or(m + 100);
        let (mut status, mut iterations) = conjugate_residuals::solve(
            |r, l| normal.apply(r, l, self.precise),
            &work,
            tol,
            limit,
            &mut lhs,
            &timed_out,
        );
        if !self.precise
            && matches!(
                status,
                CrStatus::IterationLimit | CrStatus::MatrixNotPositiveDefinite
            )
        {
            self.precise = true;
            lhs.fill(0.0);
            let (next, work_used) = conjugate_residuals::solve(
                |r, l| normal.apply(r, l, true),
                &work,
                tol,
                limit,
                &mut lhs,
                &timed_out,
            );
            status = next;
            iterations += work_used;
        }
        for (k, &p) in normal.perm.iter().enumerate() {
            rhs[p] = lhs[k];
        }
        for (p, &j) in self.basis.columns.iter().enumerate() {
            rhs[p] = if self.basis.status(j) == 0 {
                rhs[p] / self.scale[j]
            } else {
                a[j]
            };
        }
        let y = self.basis.solve(&rhs, true)?;
        work.copy_from_slice(b);
        let mut x = vec![0.0; a.len()];
        for (j, value) in x.iter_mut().enumerate() {
            if self.basis.status(j) == -1 {
                *value = (a[j] - matrix.dot_column(j, &y)) * (self.scale[j] * self.scale[j]);
                matrix.scatter_column(j, -*value, &mut work);
            }
        }
        let basic_x = self.basis.solve(&work, false)?;
        for (&j, value) in self.basis.columns.iter().zip(basic_x) {
            x[j] = value;
        }
        Ok(KktSolution {
            x,
            y,
            status,
            iterations,
        })
    }
}

struct SplitNormal {
    lower: SparseMatrix,
    upper: SparseMatrix,
    nonbasic: SparseMatrix,
    perm: Vec<usize>,
    free: Vec<usize>,
}

impl SplitNormal {
    fn prepare(
        model: &Model,
        basis: &mut Basis<'_>,
        scale: &[f64],
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<Self, BasisError> {
        let m = model.num_rows;
        let mut factors = basis.factors(timed_out)?;
        let perm: Vec<_> = factors.col_perm.iter().map(|&p| p as usize).collect();
        let mut inv_row = vec![0; m];
        let mut free = Vec::new();
        for (k, &p) in perm.iter().enumerate() {
            let j = basis.columns[p];
            if basis.status(j) == 1 {
                free.push(k);
            } else {
                let upper = &mut factors.upper;
                for a in &mut upper.value[upper.start[k] as usize..upper.start[k + 1] as usize] {
                    *a *= scale[j];
                }
            }
            inv_row[factors.row_perm[k] as usize] = k as LuInt;
        }
        let mut nonbasic = TriangularCsc {
            start: vec![0],
            index: Vec::new(),
            value: Vec::new(),
        };
        for (j, &d) in scale.iter().enumerate() {
            if basis.status(j) == -1 {
                let (idx, val) = model.ai.column(j);
                nonbasic
                    .index
                    .extend(idx.iter().map(|&i| inv_row[i as usize]));
                nonbasic.value.extend(val.iter().map(|&a| a * d));
                nonbasic.start.push(nonbasic.index.len() as LuInt);
            }
        }
        Ok(Self {
            lower: SparseMatrix::from_csc(m, factors.lower),
            upper: SparseMatrix::from_csc(m, factors.upper),
            nonbasic: SparseMatrix::from_csc(m, nonbasic),
            perm,
            free,
        })
    }

    fn apply(&self, rhs: &[f64], lhs: &mut [f64], precise: bool) -> f64 {
        if precise {
            return self.apply_precise(rhs, lhs);
        }
        let mut work = rhs.to_vec();
        self.upper.triangular_solve(&mut work, true, true, false);
        self.lower.triangular_solve(&mut work, true, false, true);
        lhs.fill(0.0);
        self.nonbasic.add_normal_product(None, &work, lhs);
        self.lower.triangular_solve(lhs, false, false, true);
        self.upper.triangular_solve(lhs, false, true, false);
        for (l, r) in lhs.iter_mut().zip(rhs) {
            *l += r;
        }
        for &p in &self.free {
            lhs[p] = 0.0;
        }
        dot(rhs, lhs)
    }

    fn apply_precise(&self, rhs: &[f64], lhs: &mut [f64]) -> f64 {
        let mut w: Vec<_> = rhs.iter().copied().map(HighsCDouble::from).collect();
        let mut z = vec![HighsCDouble::default(); rhs.len()];
        precise_triangular(&self.upper, &mut w, true, true, false);
        precise_triangular(&self.lower, &mut w, true, false, true);
        let mut energy = HighsCDouble::default();
        for j in 0..self.nonbasic.column_count() {
            let (indices, coeff) = self.nonbasic.column(j);
            let mut d = HighsCDouble::default();
            for (&i, &v) in indices.iter().zip(coeff) {
                d += w[i as usize] * v;
            }
            d.renormalize();
            energy += d * d;
            for (&i, &v) in indices.iter().zip(coeff) {
                z[i as usize] += d * v;
            }
        }
        precise_triangular(&self.lower, &mut z, false, false, true);
        precise_triangular(&self.upper, &mut z, false, true, false);
        for (i, &r) in rhs.iter().enumerate() {
            lhs[i] = f64::from(z[i] + r);
            energy += HighsCDouble::from(r) * r;
        }
        for &p in &self.free {
            lhs[p] = 0.0;
        }
        f64::from(energy)
    }
}

fn precise_triangular(
    matrix: &SparseMatrix,
    x: &mut [HighsCDouble],
    transpose: bool,
    upper: bool,
    unit: bool,
) {
    for k in 0..x.len() {
        let j = if transpose == upper {
            k
        } else {
            x.len() - 1 - k
        };
        let (rows, coeff) = matrix.column(j);
        let skip = usize::from(!unit);
        let (start, end, diag) = if upper {
            (0, rows.len() - skip, rows.len() - skip)
        } else {
            (skip, rows.len(), 0)
        };
        let entries = rows[start..end].iter().zip(&coeff[start..end]);
        if transpose {
            let mut sum = HighsCDouble::default();
            for (&i, &a) in entries.clone() {
                sum += x[i as usize] * a;
            }
            x[j] -= sum;
        }
        if !unit {
            x[j] /= coeff[diag];
        }
        if !transpose {
            let xj = x[j];
            for (&i, &a) in entries {
                x[i as usize] -= xj * a;
            }
        }
    }
}
