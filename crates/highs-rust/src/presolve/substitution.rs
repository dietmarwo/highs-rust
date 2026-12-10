//! Continuous-column undo records from HiGHS HighsPostsolveStack.cpp (MIT).

use crate::lp_data::hconst::HighsBasisStatus as Basis;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::util::highs_cdouble::HighsCDouble;

#[derive(Clone, Debug)]
pub(crate) struct ZeroCostSingleton {
    pub row: usize,
    pub col: usize,
    pub original: [f64; 2],
    pub projected: [f64; 2],
    pub bounds: [f64; 2],
    pub coef: f64,
    pub entries: Vec<(usize, f64)>,
}

impl ZeroCostSingleton {
    pub(super) fn undo(
        &self,
        options: &HighsOptions,
        sol: &mut HighsSolution,
        basis: &mut HighsBasis,
    ) {
        let Self {
            row,
            col,
            original: [row_lo, row_hi],
            projected: [new_lo, new_hi],
            bounds: [lo, hi],
            coef,
            ref entries,
        } = *self;
        let tol = options.primal_feasibility_tolerance;
        sol.col_value[col] = 0.0;
        let mut activity = HighsCDouble::default();
        for &(c, a) in entries {
            activity += a * sol.col_value[c];
        }
        let mut at_lower = (basis.valid && basis.row_status[row] == Basis::Lower)
            || f64::from(activity - tol) <= new_lo;
        let at_upper = (basis.valid && basis.row_status[row] == Basis::Upper)
            || f64::from(activity + tol) >= new_hi;
        let feasible_row = |bound| {
            let a = f64::from(activity + coef * bound);
            a >= row_lo - tol && a <= row_hi + tol
        };
        let col_side = if at_lower {
            Some(if coef > 0.0 {
                Basis::Upper
            } else {
                Basis::Lower
            })
        } else if at_upper {
            Some(if coef > 0.0 {
                Basis::Lower
            } else {
                Basis::Upper
            })
        } else if feasible_row(lo) {
            Some(Basis::Lower)
        } else if feasible_row(hi) {
            Some(Basis::Upper)
        } else {
            None
        };
        if let Some(side) = col_side {
            sol.col_value[col] = if side == Basis::Lower { lo } else { hi };
            if sol.dual_valid {
                sol.col_dual[col] = -coef * sol.row_dual[row];
            }
            if basis.valid {
                basis.col_status[col] = side;
            }
        } else {
            let on_lower = f64::from((row_lo - activity) / coef);
            let on_upper = f64::from((row_hi - activity) / coef);
            let feasible_col = |v| v >= lo - tol && v <= hi + tol;
            sol.col_value[col] = if feasible_col(on_lower) {
                at_lower = true;
                on_lower
            } else if feasible_col(on_upper) {
                on_upper
            } else {
                f64::INFINITY
            };
            if sol.dual_valid {
                sol.col_dual[col] = 0.0;
                sol.row_dual[row] = 0.0;
            }
            if basis.valid {
                basis.row_status[row] = if at_lower { Basis::Lower } else { Basis::Upper };
                basis.col_status[col] = Basis::Basic;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FreeColumn {
    pub row: usize,
    pub col: usize,
    pub rhs: f64,
    pub cost: f64,
    pub coef: f64,
    pub side: Option<Basis>,
    pub row_entries: Vec<(usize, f64)>,
    pub col_entries: Vec<(usize, f64)>,
}

impl FreeColumn {
    pub(super) fn undo(&self, sol: &mut HighsSolution, basis: &mut HighsBasis) {
        let mut activity = HighsCDouble::default();
        for &(col, value) in &self.row_entries {
            if col != self.col {
                activity += value * sol.col_value[col];
            }
        }
        sol.col_value[self.col] = f64::from((self.rhs - activity) / self.coef);
        if !sol.dual_valid {
            return;
        }
        sol.row_dual[self.row] = 0.0;
        let mut dual = HighsCDouble::from(self.cost);
        for &(row, value) in &self.col_entries {
            dual -= value * sol.row_dual[row];
        }
        let row_dual = f64::from(dual / self.coef);
        sol.row_dual[self.row] = row_dual;
        sol.col_dual[self.col] = 0.0;
        if basis.valid {
            basis.col_status[self.col] = Basis::Basic;
            basis.row_status[self.row] = self.side.unwrap_or(if row_dual < 0.0 {
                Basis::Upper
            } else {
                Basis::Lower
            });
        }
    }
}
