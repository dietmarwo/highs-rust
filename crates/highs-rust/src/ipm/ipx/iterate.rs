//! Interior-point iterate state and residuals from HiGHS v1.16.1
//! ipm/ipx/iterate.cc (MIT).

use super::conjugate_residuals::dot;
use super::model::{inf_norm, InteriorIterate, Model};

const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VariableState {
    Fixed,
    Free,
    BarrierLower,
    BarrierUpper,
    BarrierBoxed,
    ImpliedLower,
    ImpliedUpper,
    ImpliedEquality,
}

impl VariableState {
    pub fn lower_barrier(self) -> bool {
        matches!(self, Self::BarrierLower | Self::BarrierBoxed)
    }

    pub fn upper_barrier(self) -> bool {
        matches!(self, Self::BarrierUpper | Self::BarrierBoxed)
    }

    pub fn implied(self) -> bool {
        matches!(
            self,
            Self::ImpliedLower | Self::ImpliedUpper | Self::ImpliedEquality
        )
    }
}

#[derive(Clone)]
pub struct Iterate {
    pub x: Vec<f64>,
    pub xl: Vec<f64>,
    pub xu: Vec<f64>,
    pub y: Vec<f64>,
    pub zl: Vec<f64>,
    pub zu: Vec<f64>,
    pub state: Vec<VariableState>,
}

pub struct Residuals {
    pub equality: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub dual: Vec<f64>,
}

pub struct Evaluation {
    pub residuals: Residuals,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub primal_objective: f64,
    pub dual_objective: f64,
    pub offset: f64,
    pub complementarity: f64,
    pub mu: f64,
    pub mu_min: f64,
    pub mu_max: f64,
}

impl Iterate {
    /// Boundary state is derived from the computational model, including
    /// equality-bound columns that begin with two positive barrier terms.
    pub fn new(model: &Model) -> Self {
        let variables = model.lower.len();
        let mut iterate = Self {
            x: vec![0.0; variables],
            xl: Vec::with_capacity(variables),
            xu: Vec::with_capacity(variables),
            y: vec![0.0; model.num_rows],
            zl: Vec::with_capacity(variables),
            zu: Vec::with_capacity(variables),
            state: Vec::with_capacity(variables),
        };
        for (&lower, &upper) in model.lower.iter().zip(&model.upper) {
            let has_lower = lower.is_finite();
            let has_upper = upper.is_finite();
            let state = match (has_lower, has_upper) {
                (true, true) => VariableState::BarrierBoxed,
                (true, false) => VariableState::BarrierLower,
                (false, true) => VariableState::BarrierUpper,
                (false, false) => VariableState::Free,
            };
            iterate.state.push(state);
            iterate.xl.push(if has_lower { 1.0 } else { INF });
            iterate.xu.push(if has_upper { 1.0 } else { INF });
            iterate.zl.push(if has_lower { 1.0 } else { 0.0 });
            iterate.zu.push(if has_upper { 1.0 } else { 0.0 });
        }
        iterate
    }

    pub fn view(&self) -> InteriorIterate<'_> {
        InteriorIterate {
            x: &self.x,
            xl: &self.xl,
            xu: &self.xu,
            y: &self.y,
            zl: &self.zl,
            zu: &self.zu,
        }
    }

    /// Restore the model's slacks and duals after IPX eliminated or implied
    /// variables during its basis and interior iterations.
    pub fn postprocess(&mut self, model: &Model) {
        for (j, &state) in self.state.iter().enumerate() {
            let (lo, hi) = (model.lower[j], model.upper[j]);
            if state == VariableState::Fixed {
                self.xl[j] = self.x[j] - lo;
                self.xu[j] = hi - self.x[j];
                if lo == hi {
                    let reduced_cost = model.c[j] - model.ai.dot_column(j, &self.y);
                    if reduced_cost >= 0.0 { self.zl[j] = reduced_cost; }
                    else { self.zu[j] = -reduced_cost; }
                }
            } else if state.implied() {
                let reduced_cost = model.c[j] - model.ai.dot_column(j, &self.y);
                let lower = state == VariableState::ImpliedLower
                    || (state == VariableState::ImpliedEquality && reduced_cost >= 0.0);
                (self.zl[j], self.zu[j]) = if lower { (reduced_cost, 0.0) } else { (0.0, -reduced_cost) };
                self.x[j] = if state == VariableState::ImpliedUpper { hi } else { lo };
                self.xl[j] = self.x[j] - lo;
                self.xu[j] = hi - self.x[j];
            }
        }
    }

    pub fn evaluate(&self, model: &Model) -> Evaluation {
        let mut equality = model.b.clone();
        model.ai.multiply_add(&self.x, -1.0, &mut equality, false);
        let mut dual: Vec<_> = (0..self.x.len())
            .map(|j| model.c[j] - self.zl[j] + self.zu[j])
            .collect();
        model.ai.multiply_add(&self.y, -1.0, &mut dual, true);
        let mut lower = vec![0.0; self.x.len()];
        let mut upper = vec![0.0; self.x.len()];
        let mut primal_objective = model.offset;
        let mut dual_objective = model.offset + dot(&model.b, &self.y);
        let mut offset = 0.0;
        for (j, &state) in self.state.iter().enumerate() {
            if state == VariableState::Fixed {
                dual[j] = 0.0;
                offset += model.c[j] * self.x[j];
                dual_objective -= self.x[j] * model.ai.dot_column(j, &self.y);
            } else {
                primal_objective += model.c[j] * self.x[j];
            }
            if state.implied() {
                let objective_shift = (self.zl[j] - self.zu[j]) * self.x[j];
                primal_objective -= objective_shift;
                offset += objective_shift;
            }
            if state.lower_barrier() {
                lower[j] = model.lower[j] - self.x[j] + self.xl[j];
                dual_objective += model.lower[j] * self.zl[j];
            }
            if state.upper_barrier() {
                upper[j] = model.upper[j] - self.x[j] - self.xu[j];
                dual_objective -= model.upper[j] * self.zu[j];
            }
        }
        let mut complementarity = 0.0;
        let mut mu_min = INF;
        let mut mu_max = 0.0_f64;
        let mut finite = 0;
        let lower_products = (0..self.x.len())
            .filter(|&j| self.state[j].lower_barrier())
            .map(|j| self.xl[j] * self.zl[j]);
        let upper_products = (0..self.x.len())
            .filter(|&j| self.state[j].upper_barrier())
            .map(|j| self.xu[j] * self.zu[j]);
        for product in lower_products.chain(upper_products) {
            complementarity += product;
            mu_min = mu_min.min(product);
            mu_max = mu_max.max(product);
            finite += 1;
        }
        let mu = if finite == 0 {
            mu_min = 0.0;
            0.0
        } else {
            complementarity / f64::from(finite)
        };
        Evaluation {
            primal_residual: inf_norm(&equality)
                .max(inf_norm(&lower))
                .max(inf_norm(&upper)),
            dual_residual: inf_norm(&dual),
            residuals: Residuals {
                equality,
                lower,
                upper,
                dual,
            },
            primal_objective,
            dual_objective,
            offset,
            complementarity,
            mu,
            mu_min,
            mu_max,
        }
    }
}
