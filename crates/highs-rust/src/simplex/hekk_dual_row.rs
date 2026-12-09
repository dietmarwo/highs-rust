//! Port of `simplex/HEkkDualRow.cpp`: the dual simplex ratio test (CHUZC)
//! with bound flipping (BFRT), and the dual and flip updates.
//!
//! The original keeps a reference to the `HEkk` instance and pointers into
//! its arrays (moves, duals, ranges, Devex index, the variable permutation),
//! taken when the row is set up; the port reads the instance's arrays,
//! which it takes as an argument. The solver does not resize them during a
//! solve, so the two read the same values.

use crate::cxx::printf::{printf, Arg};
use crate::cxx::{max, min};
use crate::ext::pdqsort::pdqsort;
use crate::lp_data::hconst::*;
use crate::simplex::hekk::{u, HEkk};
use crate::simplex::hsimplex_debug::{debug_dual_chuzc_fail_heap, debug_dual_chuzc_fail_quad0, debug_dual_chuzc_fail_quad1};
use crate::simplex::simplex_timer::*;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sort::maxheapsort_ix;
use crate::util::highs_utils::highs_is_infinity;
use crate::util::hvector::HVector;
use std::collections::BTreeSet;

pub const K_INITIAL_TOTAL_CHANGE: f64 = 1e-12;
pub const K_INITIAL_REMAIN_THETA: f64 = 1e100;
pub const K_MAX_SELECT_THETA: f64 = 1e18;

#[derive(Clone, Debug)]
pub struct HEkkDualRow {
    pub work_size: HighsInt,
    /// The original's free list (`std::set`, ascending).
    pub free_list: BTreeSet<HighsInt>,
    pub pack_count: HighsInt,
    pub pack_index: Vec<HighsInt>,
    pub pack_value: Vec<f64>,
    pub computed_edge_weight: f64,
    pub work_delta: f64,
    pub work_alpha: f64,
    pub work_theta: f64,
    pub work_pivot: HighsInt,
    pub work_count: HighsInt,
    pub work_data: Vec<(HighsInt, f64)>,
    pub work_group: Vec<HighsInt>,
    pub alt_work_count: HighsInt,
    pub original_work_data: Vec<(HighsInt, f64)>,
    pub sorted_work_data: Vec<(HighsInt, f64)>,
    pub alt_work_group: Vec<HighsInt>,
}

impl Default for HEkkDualRow {
    fn default() -> Self {
        HEkkDualRow {
            work_size: -1,
            free_list: BTreeSet::new(),
            pack_count: 0,
            pack_index: Vec::new(),
            pack_value: Vec::new(),
            computed_edge_weight: 0.0,
            work_delta: 0.0,
            work_alpha: 0.0,
            work_theta: 0.0,
            work_pivot: 0,
            work_count: 0,
            work_data: Vec::new(),
            work_group: Vec::new(),
            alt_work_count: 0,
            original_work_data: Vec::new(),
            sorted_work_data: Vec::new(),
            alt_work_group: Vec::new(),
        }
    }
}

/// The step tolerance of CHUZC by the number of updates.
fn pivot_tolerance(ekk: &HEkk) -> f64 {
    let update_count = ekk.info_.update_count;
    if update_count < 10 {
        1e-9
    } else if update_count < 20 {
        3e-8
    } else {
        1e-6
    }
}

impl HEkkDualRow {
    /// `setupSlice(size)`.
    pub fn setup_slice(&mut self, size: HighsInt) {
        self.work_size = size;
        self.pack_count = 0;
        self.pack_index.resize(u(size), 0);
        self.pack_value.resize(u(size), 0.0);
        self.work_count = 0;
        self.work_data.resize(u(size), (0, 0.0));
    }

    /// `setup()`.
    pub fn setup(&mut self, ekk: &HEkk) {
        let num_tot = ekk.lp_.num_col_ + ekk.lp_.num_row_;
        self.setup_slice(num_tot);
        // deleteFreelist() is called in both phases, but the list is only
        // created in phase 2, so it starts empty.
        self.free_list.clear();
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.pack_count = 0;
        self.work_count = 0;
    }

    /// `chooseMakepack(row, offset)`.
    pub fn choose_makepack(&mut self, row: &HVector, offset: HighsInt) {
        for i in 0..u(row.count.max(0)) {
            let index = row.index[i];
            let value = row.array[u(index)];
            self.pack_index[u(self.pack_count)] = index + offset;
            self.pack_value[u(self.pack_count)] = value;
            self.pack_count += 1;
        }
    }

    /// `choosePossible()`.
    pub fn choose_possible(&mut self, ekk: &HEkk) {
        let ta = pivot_tolerance(ekk);
        let td = ekk.opt().dual_feasibility_tolerance;
        let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
        let work_move = &ekk.basis_.nonbasic_move_;
        let work_dual = &ekk.info_.work_dual_;
        self.work_theta = K_HIGHS_INF;
        self.work_count = 0;
        for i in 0..u(self.pack_count) {
            let i_col = self.pack_index[i];
            let mv = work_move[u(i_col)] as HighsInt;
            let alpha = self.pack_value[i] * move_out as f64 * mv as f64;
            if alpha > ta {
                self.work_data[u(self.work_count)] = (i_col, alpha);
                self.work_count += 1;
                let relax = work_dual[u(i_col)] * mv as f64 + td;
                if self.work_theta * alpha > relax {
                    self.work_theta = relax / alpha;
                }
            }
        }
    }

    /// `chooseJoinpack(otherRow)`.
    pub fn choose_joinpack(&mut self, other_row: &HEkkDualRow) {
        let other_count = u(other_row.work_count);
        let wc = u(self.work_count);
        self.work_data[wc..wc + other_count].copy_from_slice(&other_row.work_data[..other_count]);
        self.work_count += other_row.work_count;
        self.work_theta = min(self.work_theta, other_row.work_theta);
    }

    /// `chooseFinal()`: 0, or −1 if the ratio test fails.
    pub fn choose_final(&mut self, ekk: &mut HEkk) -> HighsInt {
        // 1. Reduce by large step BFRT
        ekk.analysis_.simplex_timer_start(CHUZC3_CLOCK, 0);
        let mut report_bfrt = false;
        let debug_bfrt_report_on = false;
        if ekk.debug_iteration_report_ {
            report_bfrt = debug_bfrt_report_on;
            if report_bfrt {
                printf("HEkkDualRow::chooseFinal Check iter = %d\n", &[Arg::I(ekk.iteration_count_ as i32 as i64)]);
            }
        }
        let mut full_count = self.work_count;
        self.work_count = 0;
        let mut total_change = 0.0;
        let total_delta = self.work_delta.abs();
        let mut select_theta = 10.0 * self.work_theta + 1e-7;
        {
            let work_move = &ekk.basis_.nonbasic_move_;
            let work_dual = &ekk.info_.work_dual_;
            let work_range = &ekk.info_.work_range_;
            loop {
                let count_before_pass = self.work_count;
                let theta_of_pass = select_theta;
                for i in self.work_count..full_count {
                    let (i_col, alpha) = self.work_data[u(i)];
                    let tight = work_move[u(i_col)] as f64 * work_dual[u(i_col)];
                    if alpha * select_theta >= tight {
                        self.work_data.swap(u(self.work_count), u(i));
                        self.work_count += 1;
                        total_change += work_range[u(i_col)] * alpha;
                    }
                }
                select_theta *= 10.0;
                if total_change >= total_delta || self.work_count == full_count {
                    break;
                }
                // Port only: a pass at an infinite (or NaN) step that takes
                // nothing is repeated without end by the original (a NaN
                // dual or pivot, H48); the port stops.
                if !theta_of_pass.is_finite() && self.work_count == count_before_pass {
                    crate::cxx::ub::endless("H48: HEkkDualRow::chooseFinal repeats its large-step pass without end");
                    break;
                }
            }
        }
        ekk.analysis_.simplex_timer_stop(CHUZC3_CLOCK, 0);
        // 2. Choose by small step BFRT: the quadratic sort is used (a
        // constant in the original); the heap-based sort is kept.
        let use_quad_sort = true;
        let use_heap_sort = !use_quad_sort;
        {
            let a = &mut ekk.analysis_;
            if use_quad_sort {
                a.num_quad_chuzc += 1;
                a.sum_quad_chuzc_size += self.work_count as f64;
                a.max_quad_chuzc_size = max(self.work_count, a.max_quad_chuzc_size);
            } else {
                a.num_heap_chuzc += 1;
                a.sum_heap_chuzc_size += self.work_count as f64;
                a.max_heap_chuzc_size = max(self.work_count, a.max_heap_chuzc_size);
            }
        }
        if use_heap_sort {
            printf("CHUZC: Using heap sort\n", &[]);
            self.original_work_data = self.work_data.clone();
            self.alt_work_count = self.work_count;
        }
        ekk.analysis_.simplex_timer_start(CHUZC4_CLOCK, 0);
        let mut choose_ok = false;
        if use_quad_sort {
            ekk.analysis_.simplex_timer_start(CHUZC4A0_CLOCK, 0);
            choose_ok = self.choose_final_work_group_quad(ekk);
            ekk.analysis_.simplex_timer_stop(CHUZC4A0_CLOCK, 0);
        }
        if use_heap_sort {
            ekk.analysis_.simplex_timer_start(CHUZC4A1_CLOCK, 0);
            choose_ok = self.choose_final_work_group_heap(ekk);
            ekk.analysis_.simplex_timer_stop(CHUZC4A1_CLOCK, 0);
        }
        if !choose_ok {
            ekk.analysis_.simplex_timer_stop(CHUZC4_CLOCK, 0);
            return -1;
        }
        // 3. Choose large alpha
        ekk.analysis_.simplex_timer_start(CHUZC4B_CLOCK, 0);
        let mut break_index: HighsInt = -1;
        let mut break_group: HighsInt = -1;
        let mut alt_break_index: HighsInt = -1;
        let mut alt_break_group: HighsInt = -1;
        if use_quad_sort {
            self.choose_final_large_alpha(ekk, &mut break_index, &mut break_group, self.work_count, &self.work_data, &self.work_group);
        }
        if use_heap_sort {
            self.choose_final_large_alpha(ekk, &mut alt_break_index, &mut alt_break_group, self.alt_work_count, &self.sorted_work_data, &self.alt_work_group);
        }
        ekk.analysis_.simplex_timer_stop(CHUZC4B_CLOCK, 0);
        if !use_quad_sort {
            break_index = alt_break_index;
            break_group = alt_break_group;
        }
        ekk.analysis_.simplex_timer_start(CHUZC4C_CLOCK, 0);
        let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
        {
            let work_move = &ekk.basis_.nonbasic_move_;
            let work_dual = &ekk.info_.work_dual_;
            let (pivot, value) = if use_quad_sort { self.work_data[u(break_index)] } else { self.sorted_work_data[u(break_index)] };
            self.work_pivot = pivot;
            self.work_alpha = value * move_out as f64 * work_move[u(pivot)] as f64;
            if work_dual[u(pivot)] * work_move[u(pivot)] as f64 > 0.0 {
                self.work_theta = work_dual[u(pivot)] / self.work_alpha;
            } else {
                self.work_theta = 0.0;
            }
        }
        ekk.analysis_.simplex_timer_stop(CHUZC4C_CLOCK, 0);
        ekk.analysis_.simplex_timer_start(CHUZC4D_CLOCK, 0);
        // 4. Determine BFRT flip index: flip all
        full_count = break_index;
        let _ = full_count;
        self.work_count = 0;
        if use_quad_sort {
            if report_bfrt {
                printf(
                    "CHUZC(%d) breakGroup = %d/%d; breakIndex = %d/%d; workPivot = %d; workCount = %d\n",
                    &[
                        Arg::I(ekk.iteration_count_ as i32 as i64),
                        Arg::I(break_group as i32 as i64),
                        Arg::I(self.work_group.len() as i32 as i64),
                        Arg::I(break_index as i32 as i64),
                        // workGroup[workGroup.size()]: one past the end.
                        Arg::I(0),
                        Arg::I(self.work_pivot as i32 as i64),
                        Arg::I(self.work_count as i32 as i64),
                    ],
                );
                self.debug_report_bfrt_var(ekk, -1, &self.work_data);
            }
            let end = self.work_group[u(break_group)];
            for i in 0..end {
                if report_bfrt {
                    self.debug_report_bfrt_var(ekk, i, &self.work_data);
                }
                let i_col = self.work_data[u(i)].0;
                let mv = ekk.basis_.nonbasic_move_[u(i_col)] as HighsInt;
                self.work_data[u(self.work_count)] = (i_col, mv as f64 * ekk.info_.work_range_[u(i_col)]);
                self.work_count += 1;
            }
            for i in self.work_group[u(break_group)]..self.work_group[u(break_group) + 1] {
                if report_bfrt {
                    self.debug_report_bfrt_var(ekk, i, &self.work_data);
                }
            }
        } else {
            printf(
                "DebugHeapSortCHUZC: Pivot = %4d; alpha = %11.4g; theta = %11.4g\n",
                &[Arg::I(self.work_pivot as i32 as i64), Arg::F(self.work_alpha), Arg::F(self.work_theta)],
            );
            self.debug_report_bfrt_var(ekk, -1, &self.sorted_work_data);
            for i in 0..self.alt_work_group[u(break_group)] {
                let i_col = self.sorted_work_data[u(i)].0;
                let mv = ekk.basis_.nonbasic_move_[u(i_col)] as HighsInt;
                self.debug_report_bfrt_var(ekk, i, &self.sorted_work_data);
                self.work_data[u(self.work_count)] = (i_col, mv as f64 * ekk.info_.work_range_[u(i_col)]);
                self.work_count += 1;
            }
            let to_i = self.alt_work_group[u(break_group) + 1];
            let td = ekk.opt().dual_feasibility_tolerance;
            for i in self.alt_work_group[u(break_group)]..to_i {
                self.debug_report_bfrt_var(ekk, i, &self.sorted_work_data);
                let (i_col, value) = self.sorted_work_data[u(i)];
                let mv = ekk.basis_.nonbasic_move_[u(i_col)] as HighsInt;
                let dual = ekk.info_.work_dual_[u(i_col)];
                let new_dual = dual - move_out as f64 * mv as f64 * self.work_theta * value;
                let new_dual_infeasibility = mv as f64 * new_dual;
                let infeasible = new_dual_infeasibility < -td;
                if infeasible {
                    self.work_data[u(self.work_count)] = (i_col, mv as f64 * ekk.info_.work_range_[u(i_col)]);
                    self.work_count += 1;
                }
            }
        }
        if self.work_theta == 0.0 {
            self.work_count = 0;
        }
        ekk.analysis_.simplex_timer_stop(CHUZC4D_CLOCK, 0);
        ekk.analysis_.simplex_timer_start(CHUZC4E_CLOCK, 0);
        // Sort workData by column so that the matrix columns are read in
        // order
        pdqsort(&mut self.work_data[..u(self.work_count)], |a: &(HighsInt, f64), b: &(HighsInt, f64)| a < b);
        ekk.analysis_.simplex_timer_stop(CHUZC4E_CLOCK, 0);
        ekk.analysis_.simplex_timer_stop(CHUZC4_CLOCK, 0);
        0
    }

    /// `chooseFinalWorkGroupQuad()`.
    pub fn choose_final_work_group_quad(&mut self, ekk: &HEkk) -> bool {
        let td = ekk.opt().dual_feasibility_tolerance;
        let full_count = self.work_count;
        self.work_count = 0;
        let mut total_change = K_INITIAL_TOTAL_CHANGE;
        let mut select_theta = self.work_theta;
        let total_delta = self.work_delta.abs();
        self.work_group.clear();
        self.work_group.push(0);
        let mut prev_work_count = self.work_count;
        let mut prev_remain_theta = K_INITIAL_REMAIN_THETA;
        let mut prev_select_theta = select_theta;
        let work_move = &ekk.basis_.nonbasic_move_;
        let work_dual = &ekk.info_.work_dual_;
        let work_range = &ekk.info_.work_range_;
        while select_theta < K_MAX_SELECT_THETA {
            let mut remain_theta = K_INITIAL_REMAIN_THETA;
            for i in self.work_count..full_count {
                let (i_col, value) = self.work_data[u(i)];
                let dual = work_move[u(i_col)] as f64 * work_dual[u(i_col)];
                if dual <= select_theta * value {
                    self.work_data.swap(u(self.work_count), u(i));
                    self.work_count += 1;
                    total_change += value * work_range[u(i_col)];
                } else if dual + td < remain_theta * value {
                    remain_theta = (dual + td) / value;
                }
            }
            self.work_group.push(self.work_count);
            select_theta = remain_theta;
            // No change in this pass: prevent an infinite loop
            if self.work_count == prev_work_count && prev_select_theta == select_theta && prev_remain_theta == remain_theta {
                let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
                debug_dual_chuzc_fail_quad0(&ekk.opt(), self.work_count, &self.work_data, num_var, work_dual, select_theta, remain_theta, true);
                return false;
            }
            prev_work_count = self.work_count;
            prev_remain_theta = remain_theta;
            prev_select_theta = select_theta;
            if total_change >= total_delta || self.work_count == full_count {
                break;
            }
        }
        if self.work_group.len() <= 1 {
            let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
            debug_dual_chuzc_fail_quad1(&ekk.opt(), self.work_count, &self.work_data, num_var, work_dual, select_theta, true);
            return false;
        }
        true
    }

    /// `quadChooseFinalWorkGroupQuad()` (its call is commented out in the
    /// original).
    pub fn quad_choose_final_work_group_quad(&mut self, ekk: &HEkk) -> bool {
        let td = HighsCDouble::from(ekk.opt().dual_feasibility_tolerance);
        let full_count = self.work_count;
        self.work_count = 0;
        let mut total_change = HighsCDouble::from(K_INITIAL_TOTAL_CHANGE);
        let mut select_theta = HighsCDouble::from(self.work_theta);
        let total_delta = HighsCDouble::from(self.work_delta.abs());
        self.work_group.clear();
        self.work_group.push(0);
        let mut prev_work_count = self.work_count;
        let mut prev_remain_theta = HighsCDouble::from(K_INITIAL_REMAIN_THETA);
        let mut prev_select_theta = select_theta;
        let work_move = &ekk.basis_.nonbasic_move_;
        let work_dual = &ekk.info_.work_dual_;
        let work_range = &ekk.info_.work_range_;
        while select_theta < K_MAX_SELECT_THETA {
            let mut remain_theta = HighsCDouble::from(K_INITIAL_REMAIN_THETA);
            for i in self.work_count..full_count {
                let (i_col, v) = self.work_data[u(i)];
                let value = HighsCDouble::from(v);
                let dual = HighsCDouble::from(work_move[u(i_col)] as f64 * work_dual[u(i_col)]);
                if dual <= select_theta * value {
                    self.work_data.swap(u(self.work_count), u(i));
                    self.work_count += 1;
                    total_change += value * work_range[u(i_col)];
                } else if dual + td < remain_theta * value {
                    remain_theta = (dual + td) / value;
                }
            }
            self.work_group.push(self.work_count);
            select_theta = remain_theta;
            if self.work_count == prev_work_count && prev_select_theta == select_theta && prev_remain_theta == remain_theta {
                let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
                debug_dual_chuzc_fail_quad0(
                    &ekk.opt(),
                    self.work_count,
                    &self.work_data,
                    num_var,
                    work_dual,
                    f64::from(select_theta),
                    f64::from(remain_theta),
                    true,
                );
                return false;
            }
            prev_work_count = self.work_count;
            prev_remain_theta = remain_theta;
            prev_select_theta = select_theta;
            if total_change >= total_delta || self.work_count == full_count {
                break;
            }
        }
        if self.work_group.len() <= 1 {
            let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
            debug_dual_chuzc_fail_quad1(&ekk.opt(), self.work_count, &self.work_data, num_var, work_dual, f64::from(select_theta), true);
            return false;
        }
        true
    }

    /// `chooseFinalWorkGroupHeap()` (not used: the quadratic sort is a
    /// constant choice).
    pub fn choose_final_work_group_heap(&mut self, ekk: &HEkk) -> bool {
        let td = ekk.opt().dual_feasibility_tolerance;
        let full_count = self.alt_work_count;
        let mut total_change = K_INITIAL_TOTAL_CHANGE;
        let mut select_theta = self.work_theta;
        let total_delta = self.work_delta.abs();
        let work_move = &ekk.basis_.nonbasic_move_;
        let work_dual = &ekk.info_.work_dual_;
        let work_range = &ekk.info_.work_range_;
        let mut heap_num_en: HighsInt = 0;
        let mut heap_i = vec![0 as HighsInt; u(full_count) + 1];
        let mut heap_v = vec![0.0f64; u(full_count) + 1];
        for i in 0..full_count {
            let (i_col, value) = self.original_work_data[u(i)];
            let dual = work_move[u(i_col)] as f64 * work_dual[u(i_col)];
            let ratio = dual / value;
            if ratio < K_MAX_SELECT_THETA {
                heap_num_en += 1;
                heap_i[u(heap_num_en)] = i;
                heap_v[u(heap_num_en)] = ratio;
            }
        }
        maxheapsort_ix(&mut heap_v, &mut heap_i, heap_num_en);
        self.alt_work_count = 0;
        self.alt_work_group.clear();
        self.alt_work_group.push(self.alt_work_count);
        if heap_num_en <= 0 {
            let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
            debug_dual_chuzc_fail_heap(&ekk.opt(), self.alt_work_count, &self.original_work_data, num_var, work_dual, select_theta, true);
            return false;
        }
        let mut this_group_first_entry = self.alt_work_count;
        self.sorted_work_data.resize(u(heap_num_en), (0, 0.0));
        for en in 1..=heap_num_en {
            let i = heap_i[u(en)];
            let (i_col, value) = self.original_work_data[u(i)];
            let dual = work_move[u(i_col)] as f64 * work_dual[u(i_col)];
            if dual > select_theta * value {
                self.alt_work_group.push(self.alt_work_count);
                this_group_first_entry = self.alt_work_count;
                select_theta = (dual + td) / value;
                if total_change >= total_delta {
                    break;
                }
            }
            self.sorted_work_data[u(self.alt_work_count)] = (i_col, value);
            total_change += value * work_range[u(i_col)];
            self.alt_work_count += 1;
        }
        if self.alt_work_count > this_group_first_entry {
            self.alt_work_group.push(self.alt_work_count);
        }
        true
    }

    /// `chooseFinalLargeAlpha(breakIndex, breakGroup, workCount, workData,
    /// workGroup)`.
    pub fn choose_final_large_alpha(
        &self,
        ekk: &HEkk,
        break_index: &mut HighsInt,
        break_group: &mut HighsInt,
        pass_work_count: HighsInt,
        pass_work_data: &[(HighsInt, f64)],
        pass_work_group: &[HighsInt],
    ) {
        let work_num_tot_permutation = &ekk.info_.num_tot_permutation_;
        let mut final_compare = 0.0;
        for i in 0..u(pass_work_count) {
            final_compare = max(final_compare, pass_work_data[i].1);
        }
        final_compare = min(0.1 * final_compare, 1.0);
        let count_group = pass_work_group.len() as HighsInt - 1;
        *break_group = -1;
        *break_index = -1;
        let mut i_group = count_group - 1;
        while i_group >= 0 {
            let mut d_max_final = 0.0;
            let mut i_max_final: HighsInt = -1;
            for i in pass_work_group[u(i_group)]..pass_work_group[u(i_group) + 1] {
                let value = pass_work_data[u(i)].1;
                if d_max_final < value {
                    d_max_final = value;
                    i_max_final = i;
                } else if d_max_final == value {
                    // (iMaxFinal is -1 here only for a group whose first
                    // value is zero: the original reads workData[-1].)
                    if i_max_final < 0 {
                        crate::cxx::ub::note("HEkkDualRow::chooseFinalLargeAlpha reads workData[-1]");
                        return;
                    }
                    let j_col = pass_work_data[u(i_max_final)].0;
                    let i_col = pass_work_data[u(i)].0;
                    if work_num_tot_permutation[u(i_col)] < work_num_tot_permutation[u(j_col)] {
                        i_max_final = i;
                    }
                }
            }
            if i_max_final < 0 {
                // An empty group, or one without a positive value: the
                // original reads workData[-1].
                crate::cxx::ub::note("HEkkDualRow::chooseFinalLargeAlpha reads workData[-1]");
                return;
            }
            if pass_work_data[u(i_max_final)].1 > final_compare {
                *break_index = i_max_final;
                *break_group = i_group;
                break;
            }
            i_group -= 1;
        }
    }

    /// `updateFlip(bfrtColumn)`.
    pub fn update_flip(&self, ekk: &mut HEkk, bfrt_column: &mut HVector) {
        let mut dual_objective_value_change = 0.0;
        bfrt_column.clear();
        for i in 0..u(self.work_count) {
            let (i_col, change) = self.work_data[i];
            let mut local_dual_objective_change = change * ekk.info_.work_dual_[u(i_col)];
            local_dual_objective_change *= ekk.cost_scale_;
            dual_objective_value_change += local_dual_objective_change;
            ekk.flip_bound(i_col);
            ekk.lp_.a_matrix_.collect_aj(bfrt_column, i_col, change);
        }
        ekk.info_.updated_dual_objective_value += dual_objective_value_change;
    }

    /// `updateDual(theta)`.
    pub fn update_dual(&self, ekk: &mut HEkk, theta: f64) {
        ekk.analysis_.simplex_timer_start(UPDATE_DUAL_CLOCK, 0);
        let mut dual_objective_value_change = 0.0;
        for i in 0..u(self.pack_count) {
            let i_col = u(self.pack_index[i]);
            ekk.info_.work_dual_[i_col] -= theta * self.pack_value[i];
            let delta_dual = theta * self.pack_value[i];
            let local_value = ekk.info_.work_value_[i_col];
            let mut local_dual_objective_change = ekk.basis_.nonbasic_flag_[i_col] as f64 * (-local_value * delta_dual);
            local_dual_objective_change *= ekk.cost_scale_;
            dual_objective_value_change += local_dual_objective_change;
        }
        ekk.info_.updated_dual_objective_value += dual_objective_value_change;
        ekk.analysis_.simplex_timer_stop(UPDATE_DUAL_CLOCK, 0);
    }

    /// `createFreelist()`.
    pub fn create_freelist(&mut self, ekk: &HEkk) {
        self.free_list.clear();
        for i in 0..ekk.lp_.num_col_ + ekk.lp_.num_row_ {
            let v = u(i);
            if ekk.basis_.nonbasic_flag_[v] != 0 && highs_is_infinity(-ekk.info_.work_lower_[v]) && highs_is_infinity(ekk.info_.work_upper_[v]) {
                self.free_list.insert(i);
            }
        }
    }

    /// `createFreemove(row_ep)`.
    pub fn create_freemove(&self, ekk: &mut HEkk, row_ep: &HVector) {
        if !self.free_list.is_empty() {
            let ta = pivot_tolerance(ekk);
            let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
            for &i_var in &self.free_list {
                let alpha = ekk.lp_.a_matrix_.compute_dot_hvector(row_ep, i_var);
                if alpha.abs() > ta {
                    ekk.basis_.nonbasic_move_[u(i_var)] = if alpha * move_out as f64 > 0.0 { 1 } else { -1 };
                }
            }
        }
    }

    /// `deleteFreemove()`.
    pub fn delete_freemove(&self, ekk: &mut HEkk) {
        for &i_var in &self.free_list {
            ekk.basis_.nonbasic_move_[u(i_var)] = 0;
        }
    }

    /// `deleteFreelist(iVar)`.
    pub fn delete_freelist(&mut self, i_var: HighsInt) {
        if !self.free_list.is_empty() {
            self.free_list.remove(&i_var);
        }
    }

    /// `computeDevexWeight(slice)` (default −1).
    pub fn compute_devex_weight(&mut self, ekk: &HEkk, slice: HighsInt) {
        let rp_computed_edge_weight = false;
        self.computed_edge_weight = 0.0;
        let work_devex_index = &ekk.info_.devex_index_;
        for el_n in 0..u(self.pack_count) {
            let vr_n = u(self.pack_index[el_n]);
            if ekk.basis_.nonbasic_flag_[vr_n] == 0 {
                continue;
            }
            let pv = work_devex_index[vr_n] as f64 * self.pack_value[el_n];
            if pv != 0.0 {
                self.computed_edge_weight += pv * pv;
            }
        }
        if rp_computed_edge_weight && slice >= 0 {
            let f = crate::util::highs_int::HIGHSINT_FORMAT;
            printf(
                &format!("HEkkDualRow::computeDevexWeight: Slice %1{f}; computed_edge_weight = %11.4g\n"),
                &[Arg::I(slice as i64), Arg::F(self.computed_edge_weight)],
            );
        }
    }

    /// `debugFindInWorkData(iCol, count, workData)`.
    pub fn debug_find_in_work_data(&self, i_col: HighsInt, count: HighsInt, work_data: &[(HighsInt, f64)]) -> HighsInt {
        for ix in 0..count {
            if work_data[u(ix)].0 == i_col {
                return ix;
            }
        }
        -1
    }

    /// `debugChooseColumnInfeasibilities()`.
    pub fn debug_choose_column_infeasibilities(&self, ekk: &HEkk) -> HighsInt {
        let mut num_infeasibility: HighsInt = 0;
        if ekk.opt().highs_debug_level < K_HIGHS_DEBUG_LEVEL_CHEAP as HighsInt {
            return num_infeasibility;
        }
        let lp = &ekk.lp_;
        let mut unpack_value = vec![0.0; u(lp.num_col_ + lp.num_row_)];
        for ix in 0..u(self.pack_count) {
            unpack_value[u(self.pack_index[ix])] = self.pack_value[ix];
        }
        let td = ekk.opt().dual_feasibility_tolerance;
        for i in 0..u(self.work_count) {
            let i_col = self.work_data[i].0;
            let value = unpack_value[u(i_col)];
            let mv = ekk.basis_.nonbasic_move_[u(i_col)] as HighsInt;
            let dual = ekk.info_.work_dual_[u(i_col)];
            let delta_dual = (self.work_theta * value).abs();
            let new_dual = dual - self.work_theta * value;
            let infeasibility_after_flip = -mv as f64 * new_dual;
            let infeasible = infeasibility_after_flip < -td;
            if infeasible {
                printf(
                    "%3d: iCol = %4d; dual = %11.4g; value = %11.4g; move = %2d; delta = %11.4g; new_dual = %11.4g; infeasibility = %11.4g: %d\n",
                    &[
                        Arg::I(i as i64),
                        Arg::I(i_col as i32 as i64),
                        Arg::F(dual),
                        Arg::F(value),
                        Arg::I(mv as i64),
                        Arg::F(delta_dual),
                        Arg::F(new_dual),
                        Arg::F(infeasibility_after_flip),
                        Arg::I(infeasible as i64),
                    ],
                );
                num_infeasibility += 1;
            }
        }
        num_infeasibility
    }

    /// `debugReportBfrtVar(ix, workData)`.
    pub fn debug_report_bfrt_var(&self, ekk: &HEkk, ix: HighsInt, pass_work_data: &[(HighsInt, f64)]) {
        if ix < 0 {
            printf(
                "Ix iCol Mv       Lower      Primal       Upper       Value        Dual       Ratio      NwDual Ifs\n",
                &[],
            );
            return;
        }
        let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
        let td = ekk.opt().dual_feasibility_tolerance;
        let (i_col, value) = pass_work_data[u(ix)];
        let mv = ekk.basis_.nonbasic_move_[u(i_col)] as HighsInt;
        let dual = ekk.info_.work_dual_[u(i_col)];
        let new_dual = dual - move_out as f64 * mv as f64 * self.work_theta * value;
        let new_dual_infeasibility = mv as f64 * new_dual;
        let infeasible = new_dual_infeasibility < -td;
        let c = u(i_col);
        printf(
            "%2d %4d %2d %11.4g %11.4g %11.4g %11.4g %11.4g %11.4g %11.4g %3d\n",
            &[
                Arg::I(ix as i32 as i64),
                Arg::I(i_col as i32 as i64),
                Arg::I(mv as i64),
                Arg::F(ekk.info_.work_lower_[c]),
                Arg::F(ekk.info_.work_value_[c]),
                Arg::F(ekk.info_.work_upper_[c]),
                Arg::F(value),
                Arg::F(dual),
                Arg::F((dual / value).abs()),
                Arg::F(new_dual),
                Arg::I(infeasible as i64),
            ],
        );
    }
}
