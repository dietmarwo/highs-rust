//! Port of `simplex/HEkkDualRHS.cpp`: the dual simplex optimality test
//! (CHUZR) and the updates of the primal values and their infeasibilities.
//!
//! The original keeps a reference to the `HEkk` instance and a pointer to
//! its analysis; the port takes the instance as an argument.

use crate::cxx::algo::nth_element;
use crate::ext::pdqsort::pdqsort;
use crate::lp_data::hconst::{K_EXCESSIVE_PRIMAL_VALUE, K_HIGHS_ZERO};
use crate::simplex::hekk::{u, HEkk};
use crate::simplex::simplex_timer::{CHUZR_DUAL_CLOCK, UPDATE_PRIMAL_CLOCK};
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_type::HighsBool;
use crate::util::hvector::HVector;

#[derive(Clone, Debug, Default)]
pub struct HEkkDualRHS {
    /// Limit for a row to be in the list of the greatest primal
    /// infeasibilities.
    pub work_cutoff: f64,
    /// Number of rows in that list (negative: dense mode, `-num_row`).
    pub work_count: HighsInt,
    pub work_mark: Vec<HighsBool>,
    pub work_index: Vec<HighsInt>,
    pub work_infeasibility: Vec<f64>,
    pub part_num: HighsInt,
    pub part_num_row: HighsInt,
    pub part_num_col: HighsInt,
    pub part_num_cut: HighsInt,
    pub part_switch: HighsInt,
    pub work_partition: Vec<HighsInt>,
}

/// The primal infeasibility of `value` in `[lower, upper]` beyond the
/// tolerance `tp`, as the work arrays store it.
fn infeasibility(ekk: &HEkk, value: f64, lower: f64, upper: f64, tp: f64) -> f64 {
    let mut primal_infeasibility = 0.0;
    if value < lower - tp {
        primal_infeasibility = lower - value;
    } else if value > upper + tp {
        primal_infeasibility = value - upper;
    }
    if ekk.info_.store_squared_primal_infeasibility {
        primal_infeasibility * primal_infeasibility
    } else {
        primal_infeasibility.abs()
    }
}

impl HEkkDualRHS {
    /// `setup()`.
    pub fn setup(&mut self, ekk: &HEkk) {
        let num_row = u(ekk.lp_.num_row_);
        self.work_mark.resize(num_row, 0);
        self.work_index.resize(num_row, 0);
        self.work_infeasibility.resize(num_row, 0.0);
        self.part_num = 0;
        self.part_switch = 0;
    }

    /// `chooseNormal(chIndex)`.
    pub fn choose_normal(&mut self, ekk: &mut HEkk, ch_index: &mut HighsInt) {
        if self.work_count == 0 {
            *ch_index = -1;
            return;
        }
        // chooseNormal calls itself: the clock runs once.
        let keep_timer_running = ekk.analysis_.simplex_timer_running(CHUZR_DUAL_CLOCK, 0);
        if !keep_timer_running {
            ekk.analysis_.simplex_timer_start(CHUZR_DUAL_CLOCK, 0);
        }
        if self.work_count < 0 {
            // DENSE mode
            let num_row = -self.work_count;
            let random_start = ekk.random_.integer_sup(num_row);
            let edge_weight = &ekk.dual_edge_weight_;
            let mut best_merit = 0.0;
            let mut best_index: HighsInt = -1;
            for section in 0..2 {
                let start = if section == 0 { random_start } else { 0 };
                let end = if section == 0 { num_row } else { random_start };
                for i_row in start..end {
                    let r = u(i_row);
                    if self.work_infeasibility[r] > K_HIGHS_ZERO {
                        let my_infeas = self.work_infeasibility[r];
                        let my_weight = edge_weight[r];
                        if best_merit * my_weight < my_infeas {
                            best_merit = my_infeas / my_weight;
                            best_index = i_row;
                        }
                    }
                }
            }
            *ch_index = best_index;
        } else {
            // SPARSE mode
            let random_start = ekk.random_.integer_sup(self.work_count);
            let mut best_merit = 0.0;
            let mut best_index: HighsInt = -1;
            {
                let edge_weight = &ekk.dual_edge_weight_;
                for section in 0..2 {
                    let start = if section == 0 { random_start } else { 0 };
                    let end = if section == 0 { self.work_count } else { random_start };
                    for i in start..end {
                        let i_row = self.work_index[u(i)];
                        let r = u(i_row);
                        if self.work_infeasibility[r] > K_HIGHS_ZERO {
                            let my_infeas = self.work_infeasibility[r];
                            let my_weight = edge_weight[r];
                            if best_merit * my_weight < my_infeas {
                                best_merit = my_infeas / my_weight;
                                best_index = i_row;
                            }
                        }
                    }
                }
            }
            let mut create_list_again = false;
            if best_index == -1 {
                create_list_again = self.work_cutoff > 0.0;
            } else if best_merit <= self.work_cutoff * 0.99 {
                create_list_again = true;
            }
            if create_list_again {
                self.create_infeas_list(ekk, 0.0);
                self.choose_normal(ekk, &mut best_index);
            }
            *ch_index = best_index;
        }
        if !keep_timer_running {
            ekk.analysis_.simplex_timer_stop(CHUZR_DUAL_CLOCK, 0);
        }
    }

    /// `chooseMultiGlobal(chIndex, chCount, chLimit)`.
    pub fn choose_multi_global(&mut self, ekk: &mut HEkk, ch_index: &mut [HighsInt], ch_count: &mut HighsInt, ch_limit: HighsInt) {
        ekk.analysis_.simplex_timer_start(CHUZR_DUAL_CLOCK, 0);
        for i in 0..u(ch_limit) {
            ch_index[i] = -1;
        }
        let choose_check: HighsUInt = (ch_limit * 2) as HighsUInt;
        let mut set_p: Vec<(f64, HighsInt)> = Vec::with_capacity(choose_check as usize);
        let less = |a: &(f64, HighsInt), b: &(f64, HighsInt)| a < b;
        if self.work_count < 0 {
            // DENSE mode
            let num_row = -self.work_count;
            let random_start = ekk.random_.integer_sup(num_row);
            let edge_weight = &ekk.dual_edge_weight_;
            let mut cutoff_merit = 0.0;
            for section in 0..2 {
                let start = if section == 0 { random_start } else { 0 };
                let end = if section == 0 { num_row } else { random_start };
                for i_row in start..end {
                    let r = u(i_row);
                    if self.work_infeasibility[r] > K_HIGHS_ZERO {
                        let my_infeas = self.work_infeasibility[r];
                        let my_weight = edge_weight[r];
                        if cutoff_merit * my_weight < my_infeas {
                            set_p.push((-my_infeas / my_weight, i_row));
                            if set_p.len() as HighsUInt >= choose_check {
                                pdqsort(&mut set_p, less);
                                set_p.truncate(u(ch_limit));
                                cutoff_merit = -set_p.last().unwrap().0;
                            }
                        }
                    }
                }
            }
        } else {
            // SPARSE mode
            let random_start = if self.work_count != 0 { ekk.random_.integer_sup(self.work_count) } else { 0 };
            let edge_weight = &ekk.dual_edge_weight_;
            let mut cutoff_merit = 0.0;
            for section in 0..2 {
                let start = if section == 0 { random_start } else { 0 };
                let end = if section == 0 { self.work_count } else { random_start };
                for i in start..end {
                    let i_row = self.work_index[u(i)];
                    let r = u(i_row);
                    if self.work_infeasibility[r] > K_HIGHS_ZERO {
                        let my_infeas = self.work_infeasibility[r];
                        let my_weight = edge_weight[r];
                        if cutoff_merit * my_weight < my_infeas {
                            set_p.push((-my_infeas / my_weight, i_row));
                            if set_p.len() as HighsUInt >= choose_check {
                                pdqsort(&mut set_p, less);
                                set_p.truncate(u(ch_limit));
                                cutoff_merit = -set_p.last().unwrap().0;
                            }
                        }
                    }
                }
            }
        }
        pdqsort(&mut set_p, less);
        if set_p.len() as HighsInt > ch_limit {
            set_p.truncate(u(ch_limit));
        }
        *ch_count = set_p.len() as HighsInt;
        for (i, p) in set_p.iter().enumerate() {
            ch_index[i] = p.1;
        }
        ekk.analysis_.simplex_timer_stop(CHUZR_DUAL_CLOCK, 0);
    }

    /// `chooseMultiHyperGraphAuto(chIndex, chCount, chLimit)`.
    pub fn choose_multi_hyper_graph_auto(&mut self, ekk: &mut HEkk, ch_index: &mut [HighsInt], ch_count: &mut HighsInt, ch_limit: HighsInt) {
        if self.part_switch != 0 {
            self.choose_multi_hyper_graph_part(ekk, ch_index, ch_count, ch_limit);
        } else {
            self.choose_multi_global(ekk, ch_index, ch_count, ch_limit);
        }
    }

    /// `chooseMultiHyperGraphPart(chIndex, chCount, chLimit)`.
    pub fn choose_multi_hyper_graph_part(&mut self, ekk: &mut HEkk, ch_index: &mut [HighsInt], ch_count: &mut HighsInt, ch_limit: HighsInt) {
        ekk.analysis_.simplex_timer_start(CHUZR_DUAL_CLOCK, 0);
        if self.part_num != ch_limit {
            self.choose_multi_global(ekk, ch_index, ch_count, ch_limit);
            self.part_switch = 0;
            ekk.analysis_.simplex_timer_stop(CHUZR_DUAL_CLOCK, 0);
            return;
        }
        for i in 0..u(ch_limit) {
            ch_index[i] = -1;
        }
        *ch_count = 0;
        let (num, use_index) = if self.work_count < 0 {
            (-self.work_count, false)
        } else {
            if self.work_count == 0 {
                ekk.analysis_.simplex_timer_stop(CHUZR_DUAL_CLOCK, 0);
                return;
            }
            (self.work_count, true)
        };
        let random_start = ekk.random_.integer_sup(num);
        let mut best_merit = vec![0.0; u(ch_limit)];
        let mut best_index = vec![-1 as HighsInt; u(ch_limit)];
        let edge_weight = &ekk.dual_edge_weight_;
        for section in 0..2 {
            let start = if section == 0 { random_start } else { 0 };
            let end = if section == 0 { num } else { random_start };
            for i in start..end {
                let i_row = if use_index { self.work_index[u(i)] } else { i };
                let r = u(i_row);
                if self.work_infeasibility[r] > K_HIGHS_ZERO {
                    let i_part = u(self.work_partition[r]);
                    let my_infeas = self.work_infeasibility[r];
                    let my_weight = edge_weight[r];
                    if best_merit[i_part] * my_weight < my_infeas {
                        best_merit[i_part] = my_infeas / my_weight;
                        best_index[i_part] = i_row;
                    }
                }
            }
        }
        let mut count: HighsInt = 0;
        for i in 0..u(ch_limit) {
            if best_index[i] != -1 {
                ch_index[u(count)] = best_index[i];
                count += 1;
            }
        }
        *ch_count = count;
        ekk.analysis_.simplex_timer_stop(CHUZR_DUAL_CLOCK, 0);
    }

    /// `updatePrimal(column, theta)`: false if excessive values are created.
    pub fn update_primal(&mut self, ekk: &mut HEkk, column: &HVector, theta: f64) -> bool {
        ekk.analysis_.simplex_timer_start(UPDATE_PRIMAL_CLOCK, 0);
        let num_row = ekk.lp_.num_row_;
        let column_count = column.count;
        let tp = ekk.opt().primal_feasibility_tolerance;
        let mut num_excessive_primal: HighsInt = 0;
        let update_primal_in_dense = column_count < 0 || column_count as f64 > 0.4 * num_row as f64;
        let to_entry = if update_primal_in_dense { num_row } else { column_count };
        for i_entry in 0..to_entry {
            let i_row = u(if update_primal_in_dense { i_entry } else { column.index[u(i_entry)] });
            ekk.info_.base_value_[i_row] -= theta * column.array[i_row];
            let value = ekk.info_.base_value_[i_row];
            let (lower, upper) = (ekk.info_.base_lower_[i_row], ekk.info_.base_upper_[i_row]);
            self.work_infeasibility[i_row] = infeasibility(ekk, value, lower, upper, tp);
            if value <= -K_EXCESSIVE_PRIMAL_VALUE || value >= K_EXCESSIVE_PRIMAL_VALUE {
                num_excessive_primal += 1;
            }
        }
        ekk.analysis_.simplex_timer_stop(UPDATE_PRIMAL_CLOCK, 0);
        num_excessive_primal == 0
    }

    /// `updatePivots(iRow, value)`: the primal value of the row of the
    /// basis change, and its infeasibility.
    pub fn update_pivots(&mut self, ekk: &mut HEkk, i_row: HighsInt, value: f64) {
        let tp = ekk.opt().primal_feasibility_tolerance;
        let r = u(i_row);
        ekk.info_.base_value_[r] = value;
        let (lower, upper) = (ekk.info_.base_lower_[r], ekk.info_.base_upper_[r]);
        self.work_infeasibility[r] = infeasibility(ekk, value, lower, upper, tp);
    }

    /// `updateInfeasList(column)`.
    pub fn update_infeas_list(&mut self, ekk: &HEkk, column: &HVector) {
        let column_count = column.count;
        // DENSE mode: disabled
        if self.work_count < 0 {
            return;
        }
        ekk.analysis_.simplex_timer_start(UPDATE_PRIMAL_CLOCK, 0);
        let edge_weight = &ekk.dual_edge_weight_;
        if self.work_cutoff <= 0.0 {
            // The regular sparse way
            for i in 0..u(column_count.max(0)) {
                let i_row = column.index[i];
                let r = u(i_row);
                if self.work_mark[r] == 0 && self.work_infeasibility[r] != 0.0 {
                    self.work_index[u(self.work_count)] = i_row;
                    self.work_count += 1;
                    self.work_mark[r] = 1;
                }
            }
        } else {
            // The hyper sparse way
            for i in 0..u(column_count.max(0)) {
                let i_row = column.index[i];
                let r = u(i_row);
                if self.work_mark[r] == 0 && self.work_infeasibility[r] > edge_weight[r] * self.work_cutoff {
                    self.work_index[u(self.work_count)] = i_row;
                    self.work_count += 1;
                    self.work_mark[r] = 1;
                }
            }
        }
        ekk.analysis_.simplex_timer_stop(UPDATE_PRIMAL_CLOCK, 0);
    }

    /// `createArrayOfPrimalInfeasibilities()`.
    pub fn create_array_of_primal_infeasibilities(&mut self, ekk: &HEkk) {
        let tp = ekk.opt().primal_feasibility_tolerance;
        let info = &ekk.info_;
        for i in 0..u(ekk.lp_.num_row_) {
            self.work_infeasibility[i] = infeasibility(ekk, info.base_value_[i], info.base_lower_[i], info.base_upper_[i], tp);
        }
    }

    /// `createInfeasList(columnDensity)`. The sparse path uses the
    /// scattered edge weights as a work array (`std::nth_element` leaves
    /// them in libstdc++'s order).
    pub fn create_infeas_list(&mut self, ekk: &mut HEkk, column_density: f64) {
        let num_row = ekk.lp_.num_row_;
        let nr = u(num_row);
        // 1. Build the full list
        self.work_mark[..nr].fill(0);
        self.work_count = 0;
        self.work_cutoff = 0.0;
        for i_row in 0..nr {
            if self.work_infeasibility[i_row] != 0.0 {
                self.work_mark[i_row] = 1;
                self.work_index[u(self.work_count)] = i_row as HighsInt;
                self.work_count += 1;
            }
        }
        // 2. See if it's worth trying to go sparse
        let edge_weight = &ekk.dual_edge_weight_;
        if self.work_count as f64 > crate::cxx::max(num_row as f64 * 0.01, 500.0) && column_density < 0.05 {
            let icutoff = crate::cxx::cast::f64_to_highs_int(crate::cxx::max(self.work_count as f64 * 0.001, 500.0));
            let mut max_merit = 0.0;
            let dwork = &mut ekk.scattered_dual_edge_weight_;
            let mut i_put = 0usize;
            for i_row in 0..nr {
                if self.work_mark[i_row] != 0 {
                    let my_merit = self.work_infeasibility[i_row] / edge_weight[i_row];
                    if max_merit < my_merit {
                        max_merit = my_merit;
                    }
                    dwork[i_put] = -my_merit;
                    i_put += 1;
                }
            }
            nth_element(&mut dwork[..u(self.work_count)], u(icutoff), |a: &f64, b: &f64| a < b);
            let cut_merit = -dwork[u(icutoff)];
            self.work_cutoff = crate::cxx::min(max_merit * 0.99999, cut_merit * 1.00001);
            // Create again
            self.work_mark[..nr].fill(0);
            self.work_count = 0;
            for i_row in 0..nr {
                if self.work_infeasibility[i_row] >= edge_weight[i_row] * self.work_cutoff {
                    self.work_index[u(self.work_count)] = i_row as HighsInt;
                    self.work_count += 1;
                    self.work_mark[i_row] = 1;
                }
            }
            // Reduce by dropping smaller ones
            if self.work_count as f64 > icutoff as f64 * 1.5 {
                let full_count = self.work_count;
                self.work_count = icutoff;
                for i in icutoff..full_count {
                    let i_row = self.work_index[u(i)];
                    let r = u(i_row);
                    if self.work_infeasibility[r] > edge_weight[r] * cut_merit {
                        self.work_index[u(self.work_count)] = i_row;
                        self.work_count += 1;
                    } else {
                        self.work_mark[r] = 0;
                    }
                }
            }
        }
        // 3. If there are still too many candidates: disable them
        if self.work_count as f64 > 0.2 * num_row as f64 {
            self.work_count = -num_row;
            self.work_cutoff = 0.0;
        }
    }

    /// `assessOptimality()` (not called by the solver).
    pub fn assess_optimality(&self, ekk: &mut HEkk) {
        use crate::cxx::printf::{printf, Arg};
        let mut num_work_infeasibilities: HighsInt = 0;
        let mut max_work_infeasibility = 0.0;
        let num_row = ekk.lp_.num_row_;
        for i_row in 0..u(num_row) {
            if self.work_infeasibility[i_row] > K_HIGHS_ZERO {
                num_work_infeasibilities += 1;
                max_work_infeasibility = crate::cxx::max(self.work_infeasibility[i_row], max_work_infeasibility);
            }
        }
        ekk.compute_simplex_primal_infeasible();
        let num_primal_infeasibilities = ekk.info_.num_primal_infeasibilities;
        let max_primal_infeasibility = ekk.info_.max_primal_infeasibility;
        let regular_report = false;
        if regular_report || (num_work_infeasibilities != 0 && num_primal_infeasibilities == 0) {
            printf(
                "assessOptimality: %6d rows; workCount = %4d (%6.4f) num / max infeasibilities: work = %4d / %11.4g; simplex = %4d / %11.4g: %s\n",
                &[
                    Arg::I(num_row as i32 as i64),
                    Arg::I(self.work_count as i32 as i64),
                    Arg::F(if self.work_count > 0 { self.work_count as f64 / num_row as f64 } else { 0.0 }),
                    Arg::I(num_work_infeasibilities as i32 as i64),
                    Arg::F(max_work_infeasibility),
                    Arg::I(num_primal_infeasibilities as i32 as i64),
                    Arg::F(max_primal_infeasibility),
                    Arg::S(if num_primal_infeasibilities == 0 { b"Optimal" } else { b"" }),
                ],
            );
            if num_work_infeasibilities != 0 && num_primal_infeasibilities == 0 {
                printf(
                    "assessOptimality: call %d; tick %d; iter %d\n",
                    &[
                        Arg::I(ekk.debug_solve_call_num_ as i32 as i64),
                        Arg::I(ekk.debug_initial_build_synthetic_tick_ as i32 as i64),
                        Arg::I(ekk.iteration_count_ as i32 as i64),
                    ],
                );
            }
        }
    }
}
