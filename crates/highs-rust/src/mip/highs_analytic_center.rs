//! Serial analytic centre task from HighsMipSolverData.cpp (MIT).

use super::highs_clique_table::HighsCliqueTable;
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange};
use super::highs_implications::HighsImplications;
use crate::highs::Highs;
use crate::lp_data::hconst::{
    HighsModelStatus, K_CALLBACK_IPM_INTERRUPT, K_CENTRING_STATUS_SUCCESS,
};
use crate::lp_data::highs_callback::HighsCallbackFunctionType;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

pub struct PendingAnalyticCenter(HighsLp);

pub struct AnalyticCenter {
    pub status: HighsModelStatus,
    pub values: Vec<f64>,
    pub iterations: HighsInt,
}

impl PendingAnalyticCenter {
    pub fn start(model: &HighsLp) -> Self {
        let mut snapshot = model.clone();
        snapshot.col_cost_.fill(0.0);
        snapshot.integrality_.clear();
        Self(snapshot)
    }

    /// The serial task runs at synchronization. Only a centred point can
    /// authorize fixing, even when the zero-objective LP is feasible.
    pub fn finish(
        self,
        remaining_time: f64,
        interrupt: Option<HighsCallbackFunctionType>,
    ) -> AnalyticCenter {
        let ncol = self.0.num_col_ as usize;
        let mut ipm = Highs::new();
        ipm.set_option_value_bool("output_flag", false);
        ipm.set_option_value_int("threads", 1);
        ipm.set_option_value_string("presolve", "off");
        ipm.set_option_value_string("solver", "ipx");
        ipm.set_option_value_int("ipm_iteration_limit", 200);
        ipm.set_option_value_string("run_crossover", "off");
        ipm.set_option_value_bool("run_centring", true);
        ipm.set_option_value_double("time_limit", remaining_time.max(0.0));
        if ipm.pass_model_lp(self.0) != HighsStatus::Error {
            if let Some(interrupt) = interrupt {
                ipm.set_callback(Some(interrupt));
                ipm.start_callback(K_CALLBACK_IPM_INTERRUPT);
            }
            ipm.run();
        }
        let values = &ipm.get_solution().col_value;
        let status = if values.len() == ncol
            && ipm.get_info().centring_status == HighsInt::from(K_CENTRING_STATUS_SUCCESS)
        {
            *ipm.get_model_status()
        } else {
            HighsModelStatus::Unknown
        };
        AnalyticCenter {
            status,
            values: if values.len() == ncol { values.clone() } else { Vec::new() },
            iterations: ipm.get_info().ipm_iteration_count,
        }
    }
}

impl AnalyticCenter {
    pub fn apply_fixings(
        &self,
        model: &HighsLp,
        domain: &mut BoundHistory<'_>,
        cliques: &HighsCliqueTable,
        implications: Option<&HighsImplications>,
        presolve: bool,
    ) {
        if !presolve || self.status != HighsModelStatus::Optimal || domain.infeasible() {
            return;
        }
        let feastol = domain.feasibility_tolerance() / 10.0;
        for (col, &value) in self.values.iter().enumerate() {
            let (lower, upper) = domain.bounds();
            let range = upper[col] - lower[col];
            if range == 0.0 {
                continue;
            }
            let tolerance = feastol * range.min(1.0);
            let (boundtype, boundval) = if value <= model.col_lower_[col] + tolerance {
                (HighsBoundType::Upper, model.col_lower_[col])
            } else if value >= model.col_upper_[col] - tolerance {
                (HighsBoundType::Lower, model.col_upper_[col])
            } else {
                continue;
            };
            domain.change_bound_with_implications(
                HighsDomainChange { column: col as HighsInt, boundtype, boundval },
                Reason::unspecified(),
                cliques,
                implications,
            );
            if domain.infeasible() {
                return;
            }
        }
        domain.propagate_model_rows(cliques, implications);
    }
}
