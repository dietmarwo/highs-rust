//! KKT solver with a diagonal preconditioner from HiGHS v1.16.1
//! ipm/ipx/{kkt_solver_diag,normal_matrix,diagonal_precond}.cc (MIT).

use super::conjugate_residuals::{dot, solve_preconditioned, CrStatus};
use super::model::{InteriorIterate, Model};

pub struct DiagonalKkt<'a> {
    model: &'a Model,
    weights: Vec<f64>,
    residual_scale: Vec<f64>,
    diagonal: Vec<f64>,
}

pub struct KktSolution {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub status: CrStatus,
    pub iterations: usize,
}

impl<'a> DiagonalKkt<'a> {
    /// With no iterate, the (1,1) block is the identity for the initial
    /// projection solves. Otherwise replace free-variable weights using
    /// the complementarity measure and the smallest nonzero barrier term.
    pub fn factorize(model: &'a Model, barrier: Option<(InteriorIterate<'_>, f64)>) -> Self {
        let m = model.num_rows;
        let n = model.num_cols;
        let mut weights = vec![1.0; n + m];
        if let Some((point, mut regularization)) = barrier {
            for (j, weight) in weights.iter_mut().enumerate() {
                let g = point.zl[j] / point.xl[j] + point.zu[j] / point.xu[j];
                if g != 0.0 && g < regularization {
                    regularization = g;
                }
                *weight = 1.0 / g;
            }
            for weight in &mut weights {
                if weight.is_infinite() {
                    *weight = 1.0 / regularization;
                }
            }
        }
        let residual_scale = weights[n..]
            .iter()
            .map(|weight| 1.0 / weight.sqrt())
            .collect();
        let mut diagonal = weights[n..].to_vec();
        for (j, &weight) in weights[..n].iter().enumerate() {
            let (rows, values) = model.ai.column(j);
            for (&row, &value) in rows.iter().zip(values) {
                diagonal[row as usize] += value * weight * value;
            }
        }
        Self {
            model,
            weights,
            residual_scale,
            diagonal,
        }
    }

    pub fn solve(
        &self,
        a: &[f64],
        b: &[f64],
        tolerance: f64,
        iteration_limit: Option<usize>,
        time_limit: impl Fn() -> bool,
    ) -> KktSolution {
        let m = self.model.num_rows;
        let n = self.model.num_cols;
        assert_eq!(a.len(), n + m);
        assert_eq!(b.len(), m);
        let ai = &self.model.ai;
        let mut rhs: Vec<_> = b.iter().map(|&x| -x).collect();
        for (j, (&a, &weight)) in a.iter().zip(&self.weights).enumerate() {
            ai.scatter_column(j, weight * a, &mut rhs);
        }
        let normal = |rhs: &[f64], lhs: &mut [f64]| {
            for (i, out) in lhs.iter_mut().enumerate() {
                *out = rhs[i] * self.weights[n + i];
            }
            for (j, &weight) in self.weights[..n].iter().enumerate() {
                ai.scatter_column(j, ai.dot_column(j, rhs) * weight, lhs);
            }
            dot(rhs, lhs)
        };
        let precondition = |rhs: &[f64], lhs: &mut [f64]| {
            let mut dot = 0.0;
            for (i, out) in lhs.iter_mut().enumerate() {
                *out = rhs[i] / self.diagonal[i];
                dot += *out * rhs[i];
            }
            dot
        };
        let mut y = vec![0.0; m];
        let (status, iterations) = solve_preconditioned(
            normal,
            precondition,
            &rhs,
            tolerance,
            &self.residual_scale,
            iteration_limit.unwrap_or(m + 100),
            &mut y,
            time_limit,
        );
        let mut x = vec![0.0; n + m];
        let (structural, slack) = x.split_at_mut(n);
        slack.copy_from_slice(b);
        for (j, out) in structural.iter_mut().enumerate() {
            *out = self.weights[j] * (a[j] - ai.dot_column(j, &y));
            let (rows, values) = ai.column(j);
            for (&row, &value) in rows.iter().zip(values) {
                slack[row as usize] -= *out * value;
            }
        }
        KktSolution {
            x,
            y,
            status,
            iterations,
        }
    }
}
