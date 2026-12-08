//! Port of `simplex/HEkkDualMulti.cpp`: the PAMI iteration of the dual
//! simplex (several rows chosen at once, minor iterations on them, then one
//! major update).
//!
//! `highs::parallel::for_each` runs its chunks in ascending order with one
//! thread, so the port loops in that order (R11). The original's
//! `MFinish::row_ep`, `col_aq` and `col_BFRT` point into one `MChoice`; the
//! port keeps the choice's index.

use crate::cxx::printf::{printf, Arg};
use crate::cxx::max;
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::hconst::*;
use crate::simplex::hekk::{h47, u};
use crate::simplex::hekk_dual::{HEkkDual, VecSel};
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::hfactor_const::{
    K_MULTI_BUILD_SYNTHETIC_TICK_MU, K_MULTI_NUMERICAL_TROUBLE_TOLERANCE, K_MULTI_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT,
};
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};
use crate::util::hvector::HVector;

impl<'a> HEkkDual<'a> {
    /// `iterateMulti()`.
    pub fn iterate_multi(&mut self) {
        self.slice_price = 1;
        self.major_choose_row();
        self.minor_choose_row();
        if self.row_out == K_NO_ROW_CHOSEN {
            self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_OPTIMAL;
            return;
        }
        let k = self.multi_finish[u(self.multi_n_finish)].choice;
        if 1.0 * self.multi_choice[k].row_ep.count as f64 / (self.solver_num_row as f64) < 0.01 {
            self.slice_price = 0;
        }
        if self.slice_price != 0 {
            self.choose_column_slice(VecSel::ChoiceRowEp(k));
        } else {
            self.choose_column(VecSel::ChoiceRowEp(k));
        }
        if self.rebuild_reason != 0 {
            if self.multi_n_finish != 0 {
                self.major_update();
            } else {
                let hf = HIGHSINT_FORMAT;
                self.ekk.log_dev(
                    HighsLogType::Warning,
                    &format!("PAMI skipping majorUpdate() due to multi_nFinish = %{hf}; rebuild_reason = %{hf}\n"),
                    &[Arg::I(self.multi_n_finish as i64), Arg::I(self.rebuild_reason as i64)],
                );
            }
            return;
        }
        self.minor_update();
        self.major_update();
    }

    /// Port only (H47): `majorChooseRow` and `majorUpdate` read
    /// `multi_chooseAgain`, which has no initialiser, before any statement
    /// sets it when the first major iteration finds `update_count` above
    /// zero (and no rebuild reason). Where the solver's frame holds what
    /// earlier calls left, the original reads an indeterminate value there
    /// (seen in valgrind; in a gate run the reference then loops in
    /// `majorChooseRow`): noted.
    fn note_multi_choose_again(&self) {
        if !self.multi_choose_again_set && (self.nested || self.ekk.solve_frame_indeterminate_) {
            crate::cxx::ub::note("H47: HEkkDual reads multi_chooseAgain before setting it (PAMI)");
        }
    }

    /// `majorChooseRow()`.
    pub fn major_choose_row(&mut self) {
        // 0. Whether to choose again
        if self.ekk.info_.update_count == 0 {
            self.multi_choose_again = 1;
            self.multi_choose_again_set = true;
        }
        self.note_multi_choose_again();
        if self.multi_choose_again == 0 {
            return;
        }
        self.multi_choose_again = 0;
        self.multi_choose_again_set = true;
        self.multi_iteration += 1;
        let multi_num = self.multi_num;
        let mut choice_index = vec![0 as HighsInt; u(multi_num)];
        let mut passes: u32 = 0;
        loop {
            // Port only: see `stalled` (H48).
            passes += 1;
            if passes > 10_000 {
                crate::cxx::ub::endless("H48: HEkkDual::majorChooseRow repeats without end");
                return;
            }
            // 1. Multiple CHUZR (partSwitch is 0, so the global choice)
            let mut initial_count: HighsInt = 0;
            self.dual_rhs.choose_multi_hyper_graph_auto(self.ekk, &mut choice_index, &mut initial_count, multi_num);
            if initial_count == 0 && self.dual_rhs.work_cutoff == 0.0 {
                // OPTIMAL
                return;
            }
            // 2. Shrink the set by the cutoff
            let mut choice_count: HighsInt = 0;
            for i in 0..u(initial_count) {
                let i_row = choice_index[i];
                let r = u(i_row);
                if self.dual_rhs.work_infeasibility[r] / self.ekk.dual_edge_weight_[r] >= self.dual_rhs.work_cutoff {
                    choice_index[u(choice_count)] = i_row;
                    choice_count += 1;
                }
            }
            if initial_count == 0 || choice_count <= initial_count / 3 {
                // Make the list again
                let d = self.ekk.info_.col_aq_density;
                self.dual_rhs.create_infeas_list(self.ekk, d);
                continue;
            }
            // 3. Store the choices
            for ich in 0..u(multi_num) {
                self.multi_choice[ich].row_out = K_NO_ROW_CHOSEN;
            }
            for ich in 0..u(choice_count) {
                self.multi_choice[ich].row_out = choice_index[ich];
            }
            // 4. BTRAN and the weights
            self.major_choose_row_btran();
            // 5. The row densities
            for ich in 0..u(multi_num) {
                if self.multi_choice[ich].row_out >= 0 {
                    let local_row_ep_density = self.multi_choice[ich].row_ep.count as f64 / self.solver_num_row as f64;
                    let mut d = self.ekk.info_.row_ep_density;
                    self.ekk.update_operation_result_density(local_row_ep_density, &mut d);
                    self.ekk.info_.row_ep_density = d;
                }
            }
            if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
                // 6. Updated against computed weights
                let mut count_wrong_ed_wt: HighsInt = 0;
                for i in 0..u(multi_num) {
                    let i_row = self.multi_choice[i].row_out;
                    if i_row < 0 {
                        continue;
                    }
                    let r = u(i_row);
                    let updated_edge_weight = self.ekk.dual_edge_weight_[r];
                    let computed = self.multi_choice[i].infeas_ed_wt;
                    self.ekk.dual_edge_weight_[r] = computed;
                    self.computed_edge_weight = computed;
                    if !self.accept_dual_steepest_edge_weight(updated_edge_weight) {
                        self.multi_choice[i].row_out = K_NO_ROW_CHOSEN;
                        count_wrong_ed_wt += 1;
                    }
                }
                if count_wrong_ed_wt <= choice_count / 3 {
                    break;
                }
            } else {
                break;
            }
        }
        // 6. The other information of the choices
        self.multi_chosen = 0;
        const K_PAMI_CUTOFF: f64 = 0.95;
        for i in 0..u(multi_num) {
            let i_row = self.multi_choice[i].row_out;
            if i_row < 0 {
                continue;
            }
            let r = u(i_row);
            self.multi_chosen += 1;
            let info = &self.ekk.info_;
            let infeasibility = self.dual_rhs.work_infeasibility[r];
            let weight = self.ekk.dual_edge_weight_[r];
            let c = &mut self.multi_choice[i];
            c.base_value = info.base_value_[r];
            c.base_lower = info.base_lower_[r];
            c.base_upper = info.base_upper_[r];
            c.infeas_value = infeasibility;
            c.infeas_ed_wt = weight;
            c.infeas_limit = infeasibility / weight;
            c.infeas_limit *= K_PAMI_CUTOFF;
        }
        // 6. Finish count
        self.multi_n_finish = 0;
    }

    /// `majorChooseRowBtran()`.
    pub fn major_choose_row_btran(&mut self) {
        self.ekk.analysis_.simplex_timer_start(BTRAN_CLOCK, 0);
        // 4.1. The BTRAN tasks
        let mut multi_i_row: Vec<HighsInt> = Vec::new();
        let mut multi_iwhich: Vec<usize> = Vec::new();
        for ich in 0..u(self.multi_num) {
            if self.multi_choice[ich].row_out >= 0 {
                multi_i_row.push(self.multi_choice[ich].row_out);
                multi_iwhich.push(ich);
            }
        }
        let multi_ntasks = multi_i_row.len();
        if self.ekk.analysis_.analyse_simplex_summary_data {
            let d = self.ekk.info_.row_ep_density;
            for _ in 0..multi_ntasks {
                self.ekk.analysis_.operation_record_before(K_SIMPLEX_NLA_BTRAN_EP, 1, d);
            }
        }
        // 4.2 BTRAN (for_each: in order)
        let mut multi_ed_wt = vec![0.0; multi_ntasks];
        for i in 0..multi_ntasks {
            let i_row = multi_i_row[i];
            let work_ep = &mut self.multi_choice[multi_iwhich[i]].row_ep;
            work_ep.clear();
            work_ep.count = 1;
            work_ep.index[0] = i_row;
            work_ep.array[u(i_row)] = 1.0;
            work_ep.pack_flag = true;
            let e = &*self.ekk;
            e.simplex_nla_.btran(&e.lp_, &e.basis_.basic_index_, work_ep, e.info_.row_ep_density, e.analysis_.get_thread_factor_timer_clock_pointer());
            if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
                // The exact weight is the 2-norm of work_ep
                multi_ed_wt[i] = work_ep.norm2();
            } else {
                // Devex and Dantzig take the updated weight
                multi_ed_wt[i] = e.dual_edge_weight_[u(i_row)];
            }
        }
        if self.ekk.analysis_.analyse_simplex_summary_data {
            for i in 0..multi_ntasks {
                let count = self.multi_choice[multi_iwhich[i]].row_ep.count;
                self.ekk.analysis_.operation_record_after(K_SIMPLEX_NLA_BTRAN_EP, count);
            }
        }
        // 4.3 The edge weights of the chosen rows
        for i in 0..multi_ntasks {
            self.multi_choice[multi_iwhich[i]].infeas_ed_wt = multi_ed_wt[i];
        }
        self.ekk.analysis_.simplex_timer_stop(BTRAN_CLOCK, 0);
    }

    /// `minorChooseRow()`.
    pub fn minor_choose_row(&mut self) {
        // 1. The best choice
        self.multi_i_choice = -1;
        let mut best_merit = 0.0;
        for ich in 0..u(self.multi_num) {
            let c = &self.multi_choice[ich];
            if c.row_out < 0 {
                continue;
            }
            let infeas_merit = c.infeas_value / c.infeas_ed_wt;
            if best_merit < infeas_merit {
                best_merit = infeas_merit;
                self.multi_i_choice = ich as HighsInt;
            }
        }
        // 2. Its information for the minor iteration
        self.row_out = K_NO_ROW_CHOSEN;
        self.set |= h47::ROW_OUT;
        if self.multi_i_choice != -1 {
            let k = u(self.multi_i_choice);
            self.row_out = self.multi_choice[k].row_out;
            self.set |= h47::ROW_OUT;
            self.variable_out = self.ekk.basis_.basic_index_[u(self.row_out)];
            self.set |= h47::VARIABLE_OUT;
            let value_out = self.multi_choice[k].base_value;
            let lower_out = self.multi_choice[k].base_lower;
            let upper_out = self.multi_choice[k].base_upper;
            self.delta_primal = value_out - if value_out < lower_out { lower_out } else { upper_out };
            self.set |= h47::DELTA_PRIMAL;
            self.move_out = if self.delta_primal < 0.0 { -1 } else { 1 };
            let ed_wt = self.multi_choice[k].infeas_ed_wt;
            let finish = &mut self.multi_finish[u(self.multi_n_finish)];
            finish.row_out = self.row_out;
            finish.variable_out = self.variable_out;
            finish.choice = k;
            // The edge weight: over-written later when using Devex
            finish.ed_wt = ed_wt;
            // Disable the row
            self.multi_choice[k].row_out = K_NO_ROW_CHOSEN;
        }
    }

    /// `minorUpdate()`.
    pub fn minor_update(&mut self) {
        // The roll back data
        {
            let n = u(self.multi_n_finish);
            let move_in = self.ekk.basis_.nonbasic_move_[u(self.variable_in)];
            let shift_out = self.ekk.info_.work_shift_[u(self.variable_out)];
            let flip_list: Vec<HighsInt> = self.dual_row.work_data[..u(self.dual_row.work_count)].iter().map(|p| p.0).collect();
            let finish = &mut self.multi_finish[n];
            finish.move_in = move_in;
            finish.shift_out = shift_out;
            finish.flip_list = flip_list;
        }
        self.minor_update_dual();
        self.minor_update_primal();
        self.minor_update_pivots();
        self.minor_update_rows();
        if self.minor_new_devex_framework {
            self.minor_initialise_devex_framework();
        }
        self.multi_n_finish += 1;
        self.iteration_analysis_minor();
        // Whether to choose again
        let mut count_remain: HighsInt = 0;
        for i in 0..u(self.multi_num) {
            let c = &self.multi_choice[i];
            if c.row_out < 0 {
                continue;
            }
            count_remain += (c.infeas_value / c.infeas_ed_wt > c.infeas_limit) as HighsInt;
        }
        if count_remain == 0 {
            self.multi_choose_again = 1;
            self.multi_choose_again_set = true;
        }
    }

    /// `minorUpdateDual()`.
    pub fn minor_update_dual(&mut self) {
        // 1. The dual values
        let vi = u(self.variable_in);
        if self.theta_dual == 0.0 {
            let amount = -self.ekk.info_.work_dual_[vi];
            self.shift_cost(self.variable_in, amount);
        } else {
            self.dual_row.update_dual(self.ekk, self.theta_dual);
            if self.slice_price != 0 {
                for i in 0..u(self.slice_num) {
                    self.slice_dual_row[i].update_dual(self.ekk, self.theta_dual);
                }
            }
        }
        self.ekk.info_.work_dual_[vi] = 0.0;
        self.ekk.info_.work_dual_[u(self.variable_out)] = -self.theta_dual;
        self.shift_back(self.variable_out);
        // 2. The global bound flips
        let k = self.multi_finish[u(self.multi_n_finish)].choice;
        self.dual_row.update_flip(self.ekk, &mut self.multi_choice[k].col_bfrt);
        // 3. The local bound flips
        for ich in 0..u(self.multi_num) {
            if ich as HighsInt == self.multi_i_choice || self.multi_choice[ich].row_out >= 0 {
                for i in 0..u(self.dual_row.work_count) {
                    let (col, change) = self.dual_row.work_data[i];
                    let dot = self.ekk.lp_.a_matrix_.compute_dot_hvector(&self.multi_choice[ich].row_ep, col);
                    self.multi_choice[ich].base_value -= change * dot;
                }
            }
        }
    }

    /// `minorUpdatePrimal()`.
    pub fn minor_update_primal(&mut self) {
        let k = u(self.multi_i_choice);
        let n = u(self.multi_n_finish);
        let value_out = self.multi_choice[k].base_value;
        let lower_out = self.multi_choice[k].base_lower;
        let upper_out = self.multi_choice[k].base_upper;
        if self.delta_primal < 0.0 {
            self.theta_primal = (value_out - lower_out) / self.alpha_row;
            self.set |= h47::THETA_PRIMAL;
            self.multi_finish[n].basic_bound = lower_out;
        }
        if self.delta_primal > 0.0 {
            self.theta_primal = (value_out - upper_out) / self.alpha_row;
            self.set |= h47::THETA_PRIMAL;
            self.multi_finish[n].basic_bound = upper_out;
        }
        self.multi_finish[n].theta_primal = self.theta_primal;
        if self.edge_weight_mode == EdgeWeightMode::Devex && !self.new_devex_framework {
            if self.row_out < 0 {
                printf(
                    &format!("ERROR: row_out = %{} in minorUpdatePrimal\n", HIGHSINT_FORMAT),
                    &[Arg::I(self.row_out as i64)],
                );
            }
            let updated_edge_weight = self.ekk.dual_edge_weight_[u(self.row_out)];
            self.new_devex_framework = self.new_devex_framework(updated_edge_weight);
            self.minor_new_devex_framework = self.new_devex_framework;
            // The weight of the pivotal row after the update
            let mut new_pivotal_edge_weight = self.computed_edge_weight / (self.alpha_row * self.alpha_row);
            new_pivotal_edge_weight = max(1.0, new_pivotal_edge_weight);
            self.multi_finish[n].ed_wt = new_pivotal_edge_weight;
        }
        // 5. The other primal values, by the pivot
        let tp = self.tp;
        for ich in 0..u(self.multi_num) {
            if self.multi_choice[ich].row_out >= 0 {
                let dot = self.ekk.lp_.a_matrix_.compute_dot_hvector(&self.multi_choice[ich].row_ep, self.variable_in);
                let new_pivotal_edge_weight = self.multi_finish[n].ed_wt;
                let c = &mut self.multi_choice[ich];
                c.base_value -= self.theta_primal * dot;
                let value = c.base_value;
                let lower = c.base_lower;
                let upper = c.base_upper;
                let mut infeas = 0.0;
                if value < lower - tp {
                    infeas = value - lower;
                }
                if value > upper + tp {
                    infeas = value - upper;
                }
                infeas *= infeas;
                c.infeas_value = infeas;
                if self.edge_weight_mode == EdgeWeightMode::Devex {
                    // The other Devex weights
                    let aa_i_row = dot;
                    c.infeas_ed_wt = max(c.infeas_ed_wt, new_pivotal_edge_weight * aa_i_row * aa_i_row);
                }
            }
        }
    }

    /// `minorUpdatePivots()`.
    pub fn minor_update_pivots(&mut self) {
        let n = u(self.multi_n_finish);
        self.ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge {
            // The weight of the pivotal row after the update
            self.multi_finish[n].ed_wt /= self.alpha_row * self.alpha_row;
        }
        self.multi_finish[n].basic_value = self.ekk.info_.work_value_[u(self.variable_in)] + self.theta_primal;
        self.ekk.update_matrix(self.variable_in, self.variable_out);
        self.multi_finish[n].variable_in = self.variable_in;
        self.multi_finish[n].alpha_row = self.alpha_row;
        // numericalTrouble is set in majorUpdate only: an illegal value so
        // that its distribution is not updated
        self.numerical_trouble = -1.0;
        self.set |= h47::NUMERICAL_TROUBLE;
        self.ekk.iteration_count_ += 1;
    }

    /// `minorUpdateRows()`.
    pub fn minor_update_rows(&mut self) {
        self.ekk.analysis_.simplex_timer_start(UPDATE_ROW_CLOCK, 0);
        let k = self.multi_finish[u(self.multi_n_finish)].choice;
        // The chosen row's choice is disabled, so the others are distinct
        let row = std::mem::take(&mut self.multi_choice[k].row_ep);
        let update_rows_in_dense = row.count < 0 || row.count as f64 > 0.1 * self.solver_num_row as f64;
        let steepest_edge = self.edge_weight_mode == EdgeWeightMode::SteepestEdge;
        if update_rows_in_dense {
            // Collect the tasks, then do them (for_each: in order)
            let mut tasks: Vec<(usize, f64)> = Vec::new();
            for ich in 0..u(self.multi_num) {
                if self.multi_choice[ich].row_out >= 0 {
                    let pivot_x = self.ekk.lp_.a_matrix_.compute_dot_hvector(&self.multi_choice[ich].row_ep, self.variable_in);
                    if pivot_x.abs() < K_HIGHS_TINY {
                        continue;
                    }
                    tasks.push((ich, -pivot_x / self.alpha_row));
                }
            }
            for t in tasks.iter_mut() {
                let next_ep = &mut self.multi_choice[t.0].row_ep;
                next_ep.saxpy(t.1, &row);
                next_ep.tight();
                if steepest_edge {
                    t.1 = next_ep.norm2();
                }
            }
            if steepest_edge {
                for t in &tasks {
                    self.multi_choice[t.0].infeas_ed_wt = t.1;
                }
            }
        } else {
            // Sparse mode: in sequence
            for ich in 0..u(self.multi_num) {
                if self.multi_choice[ich].row_out >= 0 {
                    let pivot_x = self.ekk.lp_.a_matrix_.compute_dot_hvector(&self.multi_choice[ich].row_ep, self.variable_in);
                    if pivot_x.abs() < K_HIGHS_TINY {
                        continue;
                    }
                    let c = &mut self.multi_choice[ich];
                    c.row_ep.saxpy(-pivot_x / self.alpha_row, &row);
                    c.row_ep.tight();
                    if steepest_edge {
                        c.infeas_ed_wt = c.row_ep.norm2();
                    }
                }
            }
        }
        self.multi_choice[k].row_ep = row;
        self.ekk.analysis_.simplex_timer_stop(UPDATE_ROW_CLOCK, 0);
    }

    /// `minorInitialiseDevexFramework()`.
    pub fn minor_initialise_devex_framework(&mut self) {
        for i in 0..u(self.multi_num) {
            self.multi_choice[i].infeas_ed_wt = 1.0;
        }
        self.minor_new_devex_framework = false;
    }

    /// `majorUpdate()`.
    pub fn major_update(&mut self) {
        // 0. Whether to do a major update
        if self.rebuild_reason != 0 {
            self.multi_choose_again = 1;
            self.multi_choose_again_set = true;
        }
        self.note_multi_choose_again();
        if self.multi_choose_again == 0 {
            return;
        }
        // The FTRANs
        self.major_update_ftran_prepare();
        self.major_update_ftran_parallel();
        self.major_update_ftran_final();
        // Roll back on numerical trouble
        for i_fn in 0..u(self.multi_n_finish) {
            let (k, i_row_out, alpha_row) = {
                let f = &self.multi_finish[i_fn];
                (f.choice, f.row_out, f.alpha_row)
            };
            let alpha_from_col = self.multi_choice[k].col_aq.array[u(i_row_out)];
            let mut trouble = self.numerical_trouble;
            let reinvert = self.ekk.reinvert_on_numerical_trouble(
                "HEkkDual::majorUpdate",
                &mut trouble,
                alpha_from_col,
                alpha_row,
                K_MULTI_NUMERICAL_TROUBLE_TOLERANCE,
            );
            self.numerical_trouble = trouble;
            self.set |= h47::NUMERICAL_TROUBLE;
            if reinvert {
                self.rebuild_reason = K_REBUILD_REASON_POSSIBLY_SINGULAR_BASIS;
                self.major_rollback();
                return;
            }
        }
        // The primal values and the factor
        self.major_update_primal();
        self.major_update_factor();
        if self.new_devex_framework {
            self.initialise_devex_framework();
        }
        self.iteration_analysis_major();
    }

    /// `majorUpdateFtranPrepare()`.
    pub fn major_update_ftran_prepare(&mut self) {
        // The FTRAN-BFRT buffer
        self.col_bfrt.clear();
        for i_fn in 0..u(self.multi_n_finish) {
            let (k, variable_in, theta_primal) = {
                let f = &self.multi_finish[i_fn];
                (f.choice, f.variable_in, f.theta_primal)
            };
            let mut vec = std::mem::take(&mut self.multi_choice[k].col_bfrt);
            self.ekk.lp_.a_matrix_.collect_aj(&mut vec, variable_in, theta_primal);
            // By the earlier row_ep
            for j_fn in (0..i_fn).rev() {
                let (jk, j_alpha_row, j_variable_in, j_variable_out) = {
                    let f = &self.multi_finish[j_fn];
                    (f.choice, f.alpha_row, f.variable_in, f.variable_out)
                };
                let j_row_ep_array = &self.multi_choice[jk].row_ep.array;
                let mut pivot_x = 0.0;
                for kk in 0..u(vec.count) {
                    let i_row = u(vec.index[kk]);
                    pivot_x += vec.array[i_row] * j_row_ep_array[i_row];
                }
                if pivot_x.abs() > K_HIGHS_TINY {
                    pivot_x /= j_alpha_row;
                    self.ekk.lp_.a_matrix_.collect_aj(&mut vec, j_variable_in, -pivot_x);
                    self.ekk.lp_.a_matrix_.collect_aj(&mut vec, j_variable_out, pivot_x);
                }
            }
            self.col_bfrt.saxpy(1.0, &vec);
            self.multi_choice[k].col_bfrt = vec;
        }
        // The regular FTRAN buffers
        for i_fn in 0..u(self.multi_n_finish) {
            let (k, variable_in) = (self.multi_finish[i_fn].choice, self.multi_finish[i_fn].variable_in);
            let col = &mut self.multi_choice[k].col_aq;
            col.clear();
            col.pack_flag = true;
            self.ekk.lp_.a_matrix_.collect_aj(col, variable_in, 1.0);
        }
    }

    /// `majorUpdateFtranParallel()`: BFRT, then DSE, then the columns (in
    /// order, with the densities as they were before).
    pub fn major_update_ftran_parallel(&mut self) {
        self.ekk.analysis_.simplex_timer_start(FTRAN_MIX_PAR_CLOCK, 0);
        let n = u(self.multi_n_finish);
        let summary = self.ekk.analysis_.analyse_simplex_summary_data;
        let col_aq_density = self.ekk.info_.col_aq_density;
        let row_dse_density = self.ekk.info_.row_dse_density;
        let steepest_edge = self.edge_weight_mode == EdgeWeightMode::SteepestEdge;
        if summary {
            self.ekk.analysis_.operation_record_before(K_SIMPLEX_NLA_FTRAN_BFRT, self.col_bfrt.count, col_aq_density);
        }
        if steepest_edge && summary {
            for i_fn in 0..n {
                let count = self.multi_choice[self.multi_finish[i_fn].choice].row_ep.count;
                self.ekk.analysis_.operation_record_before(K_SIMPLEX_NLA_FTRAN_DSE, count, row_dse_density);
            }
        }
        if summary {
            for i_fn in 0..n {
                let count = self.multi_choice[self.multi_finish[i_fn].choice].col_aq.count;
                self.ekk.analysis_.operation_record_before(K_SIMPLEX_NLA_FTRAN, count, col_aq_density);
            }
        }
        {
            let e = &*self.ekk;
            let clock = e.analysis_.get_thread_factor_timer_clock_pointer();
            e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, &mut self.col_bfrt, col_aq_density, clock);
            if steepest_edge {
                for i_fn in 0..n {
                    let k = self.multi_finish[i_fn].choice;
                    e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, &mut self.multi_choice[k].row_ep, row_dse_density, clock);
                }
            }
            for i_fn in 0..n {
                let k = self.multi_finish[i_fn].choice;
                e.simplex_nla_.ftran(&e.lp_, &e.basis_.basic_index_, &mut self.multi_choice[k].col_aq, col_aq_density, clock);
            }
        }
        // The ticks
        for i_fn in 0..n {
            let c = &self.multi_choice[self.multi_finish[i_fn].choice];
            self.ekk.total_synthetic_tick_ += c.col_aq.synthetic_tick;
            self.ekk.total_synthetic_tick_ += c.row_ep.synthetic_tick;
        }
        // The densities
        if summary {
            self.ekk.analysis_.operation_record_after(K_SIMPLEX_NLA_FTRAN_BFRT, self.col_bfrt.count);
        }
        for i_fn in 0..n {
            let k = self.multi_finish[i_fn].choice;
            let (col_count, row_count) = (self.multi_choice[k].col_aq.count, self.multi_choice[k].row_ep.count);
            let local_col_aq_density = col_count as f64 / self.solver_num_row as f64;
            let mut d = self.ekk.info_.col_aq_density;
            self.ekk.update_operation_result_density(local_col_aq_density, &mut d);
            self.ekk.info_.col_aq_density = d;
            if summary {
                self.ekk.analysis_.operation_record_after(K_SIMPLEX_NLA_FTRAN, col_count);
            }
            if steepest_edge {
                let local_row_dse_density = row_count as f64 / self.solver_num_row as f64;
                let mut d = self.ekk.info_.row_dse_density;
                self.ekk.update_operation_result_density(local_row_dse_density, &mut d);
                self.ekk.info_.row_dse_density = d;
                if summary {
                    self.ekk.analysis_.operation_record_after(K_SIMPLEX_NLA_FTRAN_DSE, row_count);
                }
            }
        }
        self.ekk.analysis_.simplex_timer_stop(FTRAN_MIX_PAR_CLOCK, 0);
    }

    /// `majorUpdateFtranFinal()`.
    pub fn major_update_ftran_final(&mut self) {
        self.ekk.analysis_.simplex_timer_start(FTRAN_MIX_FINAL_CLOCK, 0);
        let n = u(self.multi_n_finish);
        let num_row = u(self.solver_num_row);
        let update_ftran_in_dense = self.dual_rhs.work_count < 0;
        for i_fn in 0..n {
            let k = self.multi_finish[i_fn].choice;
            let mut col = std::mem::take(&mut self.multi_choice[k].col_aq);
            let mut row = std::mem::take(&mut self.multi_choice[k].row_ep);
            if update_ftran_in_dense {
                col.count = -1;
                row.count = -1;
            }
            for j_fn in 0..i_fn {
                let (jk, pivot_row, pivot_alpha) = {
                    let f = &self.multi_finish[j_fn];
                    (f.choice, u(f.row_out), f.alpha_row)
                };
                let j_col = &self.multi_choice[jk].col_aq;
                if update_ftran_in_dense {
                    let pivot_x1 = col.array[pivot_row];
                    let pivot_x2 = row.array[pivot_row];
                    // The FTRAN buffer (for_each in chunks of 100: in order)
                    if pivot_x1.abs() > K_HIGHS_TINY {
                        let pivot = pivot_x1 / pivot_alpha;
                        for i in 0..num_row {
                            col.array[i] -= pivot * j_col.array[i];
                        }
                        col.array[pivot_row] = pivot;
                    }
                    // The FTRAN-DSE buffer
                    if pivot_x2.abs() > K_HIGHS_TINY {
                        let pivot = pivot_x2 / pivot_alpha;
                        for i in 0..num_row {
                            row.array[i] -= pivot * j_col.array[i];
                        }
                        row.array[pivot_row] = pivot;
                    }
                } else {
                    let mut pivot_x1 = col.array[pivot_row];
                    if pivot_x1.abs() > K_HIGHS_TINY {
                        pivot_x1 /= pivot_alpha;
                        col.saxpy(-pivot_x1, j_col);
                        col.array[pivot_row] = pivot_x1;
                    }
                    let mut pivot_x2 = row.array[pivot_row];
                    if pivot_x2.abs() > K_HIGHS_TINY {
                        pivot_x2 /= pivot_alpha;
                        row.saxpy(-pivot_x2, j_col);
                        row.array[pivot_row] = pivot_x2;
                    }
                }
            }
            self.multi_choice[k].col_aq = col;
            self.multi_choice[k].row_ep = row;
        }
        self.ekk.analysis_.simplex_timer_stop(FTRAN_MIX_FINAL_CLOCK, 0);
    }

    /// `majorUpdatePrimal()`.
    pub fn major_update_primal(&mut self) {
        let n = u(self.multi_n_finish);
        let num_row = u(self.solver_num_row);
        let update_primal_in_dense = self.dual_rhs.work_count < 0;
        let steepest_edge = self.edge_weight_mode == EdgeWeightMode::SteepestEdge;
        let devex_on = self.edge_weight_mode == EdgeWeightMode::Devex && !self.new_devex_framework;
        if update_primal_in_dense {
            // Dense update of the primal values, infeasibilities and the
            // weights of the rows that were not pivotal
            let tp = self.tp;
            let store_squared = self.ekk.info_.store_squared_primal_infeasibility;
            for i_row in 0..num_row {
                let info = &mut self.ekk.info_;
                info.base_value_[i_row] -= self.col_bfrt.array[i_row];
                let value = info.base_value_[i_row];
                let less = info.base_lower_[i_row] - value;
                let more = value - info.base_upper_[i_row];
                let infeas = if less > tp {
                    less
                } else if more > tp {
                    more
                } else {
                    0.0
                };
                self.dual_rhs.work_infeasibility[i_row] = if store_squared { infeas * infeas } else { infeas.abs() };
            }
            if steepest_edge || devex_on {
                for i_fn in 0..n {
                    let (k, new_pivotal_edge_weight, alpha_row) = {
                        let f = &self.multi_finish[i_fn];
                        (f.choice, f.ed_wt, f.alpha_row)
                    };
                    let c = &self.multi_choice[k];
                    let edge_weight = &mut self.ekk.dual_edge_weight_;
                    if steepest_edge {
                        let kai = -2.0 / alpha_row;
                        for i_row in 0..num_row {
                            let aa_i_row = c.col_aq.array[i_row];
                            edge_weight[i_row] += aa_i_row * (new_pivotal_edge_weight * aa_i_row + kai * c.row_ep.array[i_row]);
                            edge_weight[i_row] = max(K_MIN_DUAL_STEEPEST_EDGE_WEIGHT, edge_weight[i_row]);
                        }
                    } else {
                        for i_row in 0..num_row {
                            let aa_i_row = c.col_aq.array[i_row];
                            edge_weight[i_row] = max(edge_weight[i_row], new_pivotal_edge_weight * aa_i_row * aa_i_row);
                        }
                    }
                }
            }
        } else {
            // Sparse update of the primal values, the list and the weights
            self.dual_rhs.update_primal(self.ekk, &self.col_bfrt, 1.0);
            self.dual_rhs.update_infeas_list(self.ekk, &self.col_bfrt);
            // The weights of the rows pivotal in these minor iterations are
            // over-written below
            for i_fn in 0..n {
                let (k, row_out, variable_in, new_pivotal_edge_weight, alpha_row) = {
                    let f = &self.multi_finish[i_fn];
                    (f.choice, f.row_out, f.variable_in, f.ed_wt, f.alpha_row)
                };
                let c = &self.multi_choice[k];
                if steepest_edge {
                    let kai = -2.0 / alpha_row;
                    self.ekk.update_dual_steepest_edge_weights(row_out, variable_in, &c.col_aq, new_pivotal_edge_weight, kai, &c.row_ep.array);
                } else if devex_on {
                    self.ekk.update_dual_devex_weights(&c.col_aq, new_pivotal_edge_weight);
                }
                self.dual_rhs.update_infeas_list(self.ekk, &c.col_aq);
            }
        }
        // The primal values of the rows pivotal in these minor iterations
        for i_fn in 0..n {
            let (i_row, basic_bound, basic_value) = {
                let f = &self.multi_finish[i_fn];
                (f.row_out, f.basic_bound, f.basic_value)
            };
            let value = self.ekk.info_.base_value_[u(i_row)] - basic_bound + basic_value;
            self.dual_rhs.update_pivots(self.ekk, i_row, value);
        }
        // Their edge weights, from the computed values
        if steepest_edge || devex_on {
            for i_fn in 0..n {
                let (k, i_row, new_pivotal_edge_weight, alpha_row) = {
                    let f = &self.multi_finish[i_fn];
                    (f.choice, u(f.row_out), f.ed_wt, f.alpha_row)
                };
                let c = &self.multi_choice[k];
                let edge_weight = &mut self.ekk.dual_edge_weight_;
                if steepest_edge {
                    let kai = -2.0 / alpha_row;
                    for j_fn in 0..i_fn {
                        let j_row = u(self.multi_finish[j_fn].row_out);
                        let value = c.col_aq.array[j_row];
                        edge_weight[j_row] += value * (new_pivotal_edge_weight * value + kai * c.row_ep.array[j_row]);
                        edge_weight[j_row] = max(K_MIN_DUAL_STEEPEST_EDGE_WEIGHT, edge_weight[j_row]);
                    }
                    edge_weight[i_row] = new_pivotal_edge_weight;
                } else {
                    for j_fn in 0..i_fn {
                        let j_row = u(self.multi_finish[j_fn].row_out);
                        let value = c.col_aq.array[j_row];
                        edge_weight[j_row] = max(edge_weight[j_row], new_pivotal_edge_weight * value * value);
                    }
                    edge_weight[i_row] = new_pivotal_edge_weight;
                    self.num_devex_iterations += 1;
                }
            }
        }
        self.check_non_unit_weight_error("999");
    }

    /// `majorUpdateFactor()`: one update for all the minor iterations.
    pub fn major_update_factor(&mut self) {
        let n = u(self.multi_n_finish);
        let i_rows: Vec<HighsInt> = (0..n).map(|i| self.multi_finish[i].row_out).collect();
        // The original chains the vectors through `next`
        for i_ch in 0..n.saturating_sub(1) {
            let k = self.multi_finish[i_ch].choice;
            self.multi_choice[k].row_ep.next_set = true;
            self.multi_choice[k].col_aq.next_set = true;
        }
        if n > 0 {
            let choices: Vec<usize> = (0..n).map(|i| self.multi_finish[i].choice).collect();
            let cols: Vec<&HVector> = choices.iter().map(|&k| &self.multi_choice[k].col_aq).collect();
            let eps: Vec<&HVector> = choices.iter().map(|&k| &self.multi_choice[k].row_ep).collect();
            let mut rebuild_reason = self.rebuild_reason;
            self.ekk.update_factor_chain(&cols, &eps, &i_rows, &mut rebuild_reason);
            self.rebuild_reason = rebuild_reason;
        }
        // Whether to reinvert by the synthetic clock
        let use_build_synthetic_tick = self.ekk.build_synthetic_tick_ * K_MULTI_BUILD_SYNTHETIC_TICK_MU;
        let reinvert_synthetic_clock = self.ekk.total_synthetic_tick_ >= use_build_synthetic_tick;
        let performed_min_updates = self.ekk.info_.update_count >= K_MULTI_SYNTHETIC_TICK_REINVERSION_MIN_UPDATE_COUNT;
        if reinvert_synthetic_clock && performed_min_updates {
            self.rebuild_reason = K_REBUILD_REASON_SYNTHETIC_CLOCK_SAYS_INVERT;
        }
    }

    /// `majorRollback()`.
    pub fn major_rollback(&mut self) {
        for i_fn in (0..u(self.multi_n_finish)).rev() {
            let f = self.multi_finish[i_fn].clone();
            let (vi, vo) = (u(f.variable_in), u(f.variable_out));
            // 1. The pivot
            self.ekk.basis_.nonbasic_move_[vi] = f.move_in;
            self.ekk.basis_.nonbasic_flag_[vi] = 1;
            self.ekk.basis_.nonbasic_move_[vo] = 0;
            self.ekk.basis_.nonbasic_flag_[vo] = 0;
            self.ekk.basis_.basic_index_[u(f.row_out)] = f.variable_out;
            // 2. The matrix
            self.ekk.update_matrix(f.variable_out, f.variable_in);
            // 3. The flips
            for &var in &f.flip_list {
                self.ekk.flip_bound(var);
            }
            // 4. The cost
            self.ekk.info_.work_shift_[vi] = 0.0;
            self.ekk.info_.work_shift_[vo] = f.shift_out;
            // 5. The iteration count
            self.ekk.iteration_count_ -= 1;
        }
    }

    /// `checkNonUnitWeightError(message)`.
    pub fn check_non_unit_weight_error(&self, message: &str) -> bool {
        let mut error_found = false;
        if self.edge_weight_mode == EdgeWeightMode::Dantzig {
            let mut unit_wt_error = 0.0;
            for i_row in 0..u(self.solver_num_row) {
                unit_wt_error += (self.ekk.dual_edge_weight_[i_row] - 1.0).abs();
            }
            error_found = unit_wt_error > 1e-4;
            if error_found {
                printf("Non-unit Edge weight error of %g: %s\n", &[Arg::F(unit_wt_error), Arg::S(message.as_bytes())]);
            }
        }
        error_found
    }

    /// `iterationAnalysisMinorData()`.
    pub fn iteration_analysis_minor_data(&mut self) {
        let a = &mut self.ekk.analysis_;
        a.multi_iteration_count = self.multi_iteration;
        a.multi_chosen = self.multi_chosen;
        a.multi_finished = self.multi_n_finish;
    }

    /// `iterationAnalysisMinor()`.
    pub fn iteration_analysis_minor(&mut self) {
        // PAMI uses alpha_row where the serial solver uses alpha
        self.alpha_col = self.alpha_row;
        self.set = (self.set & !h47::ALPHA_COL) | if self.set & h47::ALPHA_ROW != 0 { h47::ALPHA_COL } else { 0 };
        self.iteration_analysis_data();
        self.iteration_analysis_minor_data();
        self.ekk.analysis_.iteration_report();
        if self.ekk.analysis_.analyse_simplex_summary_data {
            self.ekk.analysis_.iteration_record();
        }
    }

    /// `iterationAnalysisMajorData()`.
    pub fn iteration_analysis_major_data(&mut self) {
        let info = &self.ekk.info_;
        let a = &mut self.ekk.analysis_;
        a.numerical_trouble = self.numerical_trouble;
        a.min_concurrency = info.min_concurrency;
        a.num_concurrency = info.num_concurrency;
        a.max_concurrency = info.max_concurrency;
    }

    /// `iterationAnalysisMajor()`.
    pub fn iteration_analysis_major(&mut self) {
        self.iteration_analysis_major_data();
        if self.edge_weight_mode == EdgeWeightMode::SteepestEdge && self.ekk.switch_to_devex() {
            self.edge_weight_mode = EdgeWeightMode::Devex;
            self.initialise_devex_framework();
        }
        if self.ekk.analysis_.analyse_simplex_summary_data {
            self.ekk.analysis_.iteration_record();
            self.ekk.analysis_.iteration_record_major();
        }
    }
}
