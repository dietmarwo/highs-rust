//! Port of `highs/simplex/HEkkControl.cpp`: the run-time control of the
//! dual simplex (densities, DSE weight errors, the switch to Devex).

use crate::cxx::libm::log;
use crate::cxx::max;
use crate::cxx::printf::Arg;
use crate::lp_data::hconst::*;
use crate::simplex::hekk::HEkk;
use crate::simplex::simplex_const::*;
use crate::util::highs_int::HIGHSINT_FORMAT;

impl HEkk {
    /// `initialiseControl()`.
    pub fn initialise_control(&mut self) {
        let (strategy, threshold) = {
            let o = self.opt();
            (o.simplex_dual_edge_weight_strategy, o.dual_steepest_edge_weight_log_error_threshold)
        };
        let info = &mut self.info_;
        info.allow_dual_steepest_edge_to_devex_switch = strategy == K_SIMPLEX_EDGE_WEIGHT_STRATEGY_CHOOSE;
        info.dual_steepest_edge_weight_log_error_threshold = threshold;
        info.control_iteration_count0 = self.iteration_count_;
        info.col_aq_density = 0.0;
        info.row_ep_density = 0.0;
        info.row_ap_density = 0.0;
        info.row_dse_density = 0.0;
        info.col_steepest_edge_density = 0.0;
        info.col_basic_feasibility_change_density = 0.0;
        info.row_basic_feasibility_change_density = 0.0;
        info.col_bfrt_density = 0.0;
        info.primal_col_density = 0.0;
        info.dual_col_density = 1.0;
        info.costly_dse_frequency = 0.0;
        info.num_costly_dse_iteration = 0;
        info.costly_dse_measure = 0.0;
        info.average_log_low_dse_weight_error = 0.0;
        info.average_log_high_dse_weight_error = 0.0;
    }

    /// `updateOperationResultDensity(local_density, density)`.
    pub fn update_operation_result_density(&self, local_density: f64, density: &mut f64) {
        *density = (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * *density + K_RUNNING_AVERAGE_MULTIPLIER * local_density;
    }

    /// `assessDSEWeightError(computed_edge_weight, updated_edge_weight)`.
    pub fn assess_dse_weight_error(&mut self, computed_edge_weight: f64, updated_edge_weight: f64) {
        self.edge_weight_error_ = (updated_edge_weight - computed_edge_weight).abs() / max(1.0, computed_edge_weight);
        let tolerance = self.opt().dual_steepest_edge_weight_error_tolerance;
        if self.edge_weight_error_ > tolerance {
            self.log_dev(HighsLogType::Info, "Dual steepest edge weight error is %g\n", &[Arg::F(self.edge_weight_error_)]);
        }
        if updated_edge_weight < computed_edge_weight {
            let weight_relative_deviation = computed_edge_weight / updated_edge_weight;
            self.info_.average_log_low_dse_weight_error =
                0.99 * self.info_.average_log_low_dse_weight_error + 0.01 * log(weight_relative_deviation);
        } else {
            let weight_relative_deviation = updated_edge_weight / computed_edge_weight;
            self.info_.average_log_high_dse_weight_error =
                0.99 * self.info_.average_log_high_dse_weight_error + 0.01 * log(weight_relative_deviation);
        }
    }

    /// `switchToDevex()`.
    pub fn switch_to_devex(&mut self) -> bool {
        let k_costly_dse_measure_limit = 1000.0;
        let k_costly_dse_minimum_density = 0.01;
        let k_costly_dse_fraction_num_total_iteration_before_switch = 0.1;
        let k_costly_dse_fraction_num_costly_dse_iteration_before_switch = 0.05;
        let mut switch_to_devex = false;
        let info = &mut self.info_;
        let denominator = max(max(info.row_ep_density, info.col_aq_density), info.row_ap_density);
        if denominator > 0.0 {
            info.costly_dse_measure = info.row_dse_density / denominator;
            info.costly_dse_measure = info.costly_dse_measure * info.costly_dse_measure;
        } else {
            info.costly_dse_measure = 0.0;
        }
        let costly_dse_iteration = info.costly_dse_measure > k_costly_dse_measure_limit && info.row_dse_density > k_costly_dse_minimum_density;
        info.costly_dse_frequency = (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * info.costly_dse_frequency;
        if costly_dse_iteration {
            info.num_costly_dse_iteration += 1;
            info.costly_dse_frequency += K_RUNNING_AVERAGE_MULTIPLIER * 1.0;
            let local_iteration_count = self.iteration_count_ - info.control_iteration_count0;
            let local_num_tot = self.lp_.num_col_ + self.lp_.num_row_;
            switch_to_devex = info.allow_dual_steepest_edge_to_devex_switch
                && (info.num_costly_dse_iteration as f64
                    > local_iteration_count as f64 * k_costly_dse_fraction_num_costly_dse_iteration_before_switch)
                && (local_iteration_count as f64 > k_costly_dse_fraction_num_total_iteration_before_switch * local_num_tot as f64);
            if switch_to_devex {
                let f = HIGHSINT_FORMAT;
                let args = [
                    Arg::I(info.num_costly_dse_iteration as i64),
                    Arg::I(local_iteration_count as i64),
                    Arg::F(info.col_aq_density),
                    Arg::F(info.row_ep_density),
                    Arg::F(info.row_ap_density),
                    Arg::F(info.row_dse_density),
                ];
                self.log_dev(
                    HighsLogType::Info,
                    &format!(
                        "Switch from DSE to Devex after %{f} costly DSE iterations of %{f} with densities C_Aq = %11.4g; R_Ep = %11.4g; R_Ap = %11.4g; DSE = %11.4g\n"
                    ),
                    &args,
                );
            }
        }
        if !switch_to_devex {
            let info = &self.info_;
            let local_measure = info.average_log_low_dse_weight_error + info.average_log_high_dse_weight_error;
            let local_threshold = info.dual_steepest_edge_weight_log_error_threshold;
            switch_to_devex = info.allow_dual_steepest_edge_to_devex_switch && local_measure > local_threshold;
            if switch_to_devex {
                self.log_dev(
                    HighsLogType::Info,
                    "Switch from DSE to Devex with log error measure of %g > %g = threshold\n",
                    &[Arg::F(local_measure), Arg::F(local_threshold)],
                );
            }
        }
        switch_to_devex
    }
}

