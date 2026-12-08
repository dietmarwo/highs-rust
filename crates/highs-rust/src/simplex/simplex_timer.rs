//! Port of `highs/simplex/SimplexTimer.h`: the profiling clocks of the
//! simplex solver. As with the factor clocks, timing never changes what the
//! solver computes; the reports print times and so are not gated.

use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::highs_int::HighsInt;

pub const SIMPLEX_TOTAL_CLOCK: HighsInt = 0;
pub const SIMPLEX_IZ_DSE_WT_CLOCK: HighsInt = 1;
pub const SIMPLEX_DUAL_PHASE1_CLOCK: HighsInt = 2;
pub const SIMPLEX_DUAL_PHASE2_CLOCK: HighsInt = 3;
pub const SIMPLEX_PRIMAL_PHASE1_CLOCK: HighsInt = 4;
pub const SIMPLEX_PRIMAL_PHASE2_CLOCK: HighsInt = 5;
pub const GROUP1_CLOCK: HighsInt = 6;
pub const ITERATE_CLOCK: HighsInt = 7;
pub const ITERATE_DUAL_REBUILD_CLOCK: HighsInt = 8;
pub const ITERATE_PRIMAL_REBUILD_CLOCK: HighsInt = 9;
pub const ITERATE_CHUZR_CLOCK: HighsInt = 10;
pub const ITERATE_CHUZC_CLOCK: HighsInt = 11;
pub const ITERATE_FTRAN_CLOCK: HighsInt = 12;
pub const ITERATE_VERIFY_CLOCK: HighsInt = 13;
pub const ITERATE_DUAL_CLOCK: HighsInt = 14;
pub const ITERATE_PRIMAL_CLOCK: HighsInt = 15;
pub const ITERATE_DEVEX_IZ_CLOCK: HighsInt = 16;
pub const ITERATE_PIVOTS_CLOCK: HighsInt = 17;
pub const INITIALISE_SIMPLEX_LP_BASIS_AND_FACTOR_CLOCK: HighsInt = 18;
pub const SCALE_CLOCK: HighsInt = 19;
pub const CRASH_CLOCK: HighsInt = 20;
pub const BASIS_CONDITION_CLOCK: HighsInt = 21;
pub const MATRIX_SETUP_CLOCK: HighsInt = 22;
pub const SET_NONBASIC_MOVE_CLOCK: HighsInt = 23;
pub const ALLOCATE_SIMPLEX_ARRAYS_CLOCK: HighsInt = 24;
pub const INITIALISE_SIMPLEX_COST_BOUNDS_CLOCK: HighsInt = 25;
pub const DSE_IZ_CLOCK: HighsInt = 26;
pub const INVERT_CLOCK: HighsInt = 27;
pub const PERM_WT_CLOCK: HighsInt = 28;
pub const COMPUTE_DUAL_CLOCK: HighsInt = 29;
pub const CORRECT_DUAL_CLOCK: HighsInt = 30;
pub const COLLECT_PR_IFS_CLOCK: HighsInt = 31;
pub const COMPUTE_PR_IFS_CLOCK: HighsInt = 32;
pub const COMPUTE_DU_IFS_CLOCK: HighsInt = 33;
pub const COMPUTE_PRIMAL_CLOCK: HighsInt = 34;
pub const COMPUTE_DU_OBJ_CLOCK: HighsInt = 35;
pub const COMPUTE_PR_OBJ_CLOCK: HighsInt = 36;
pub const REPORT_REBUILD_CLOCK: HighsInt = 37;
pub const CHUZR_DUAL_CLOCK: HighsInt = 38;
pub const CHUZR1_CLOCK: HighsInt = 39;
pub const CHUZR2_CLOCK: HighsInt = 40;
pub const CHUZC_PRIMAL_CLOCK: HighsInt = 41;
pub const CHUZC_HYPER_INITIALISEL_CLOCK: HighsInt = 42;
pub const CHUZC_HYPER_BASIC_FEASIBILITY_CHANGE_CLOCK: HighsInt = 43;
pub const CHUZC_HYPER_DUAL_CLOCK: HighsInt = 44;
pub const CHUZC_HYPER_CLOCK: HighsInt = 45;
pub const CHUZC0_CLOCK: HighsInt = 46;
pub const PRICE_CHUZC1_CLOCK: HighsInt = 47;
pub const CHUZC1_CLOCK: HighsInt = 48;
pub const CHUZC2_CLOCK: HighsInt = 49;
pub const CHUZC3_CLOCK: HighsInt = 50;
pub const CHUZC4_CLOCK: HighsInt = 51;
pub const CHUZC4A0_CLOCK: HighsInt = 52;
pub const CHUZC4A1_CLOCK: HighsInt = 53;
pub const CHUZC4B_CLOCK: HighsInt = 54;
pub const CHUZC4C_CLOCK: HighsInt = 55;
pub const CHUZC4D_CLOCK: HighsInt = 56;
pub const CHUZC4E_CLOCK: HighsInt = 57;
pub const CHUZC5_CLOCK: HighsInt = 58;
pub const DEVEX_WT_CLOCK: HighsInt = 59;
pub const BTRAN_CLOCK: HighsInt = 60;
pub const BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK: HighsInt = 61;
pub const BTRAN_FULL_CLOCK: HighsInt = 62;
pub const PRICE_CLOCK: HighsInt = 63;
pub const PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK: HighsInt = 64;
pub const PRICE_FULL_CLOCK: HighsInt = 65;
pub const FTRAN_CLOCK: HighsInt = 66;
pub const FTRAN_DSE_CLOCK: HighsInt = 67;
pub const BTRAN_PSE_CLOCK: HighsInt = 68;
pub const FTRAN_MIX_PAR_CLOCK: HighsInt = 69;
pub const FTRAN_MIX_FINAL_CLOCK: HighsInt = 70;
pub const FTRAN_BFRT_CLOCK: HighsInt = 71;
pub const UPDATE_ROW_CLOCK: HighsInt = 72;
pub const UPDATE_DUAL_CLOCK: HighsInt = 73;
pub const UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK: HighsInt = 74;
pub const UPDATE_PRIMAL_CLOCK: HighsInt = 75;
pub const DEVEX_IZ_CLOCK: HighsInt = 76;
pub const DEVEX_UPDATE_WEIGHT_CLOCK: HighsInt = 77;
pub const DSE_UPDATE_WEIGHT_CLOCK: HighsInt = 78;
pub const UPDATE_PIVOTS_CLOCK: HighsInt = 79;
pub const UPDATE_FACTOR_CLOCK: HighsInt = 80;
pub const UPDATE_MATRIX_CLOCK: HighsInt = 81;
pub const UPDATE_ROW_EP_CLOCK: HighsInt = 82;
pub const SIMPLEX_NUM_CLOCK: HighsInt = 83;

/// `SimplexTimer`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimplexTimer;

impl SimplexTimer {
    /// `initialiseSimplexClocks(simplex_timer_clock)`.
    pub fn initialise_simplex_clocks(&self, simplex_timer_clock: &mut HighsTimerClock) {
        let t = simplex_timer_clock.timer_pointer_.clone().expect("timer_pointer_");
        let mut timer = t.borrow_mut();
        let clock = &mut simplex_timer_clock.clock_;
        clock.resize(SIMPLEX_NUM_CLOCK as usize, 0);
        clock[SIMPLEX_TOTAL_CLOCK as usize] = timer.clock_def("Simplex total");
        clock[SIMPLEX_IZ_DSE_WT_CLOCK as usize] = timer.clock_def("Iz DSE Wt");
        clock[SIMPLEX_DUAL_PHASE1_CLOCK as usize] = timer.clock_def("Dual Phase 1");
        clock[SIMPLEX_DUAL_PHASE2_CLOCK as usize] = timer.clock_def("Dual Phase 2");
        clock[SIMPLEX_PRIMAL_PHASE1_CLOCK as usize] = timer.clock_def("Primal Phase 1");
        clock[SIMPLEX_PRIMAL_PHASE2_CLOCK as usize] = timer.clock_def("Primal Phase 2");
        clock[GROUP1_CLOCK as usize] = timer.clock_def("GROUP1");
        clock[ITERATE_CLOCK as usize] = timer.clock_def("ITERATE");
        clock[ITERATE_DUAL_REBUILD_CLOCK as usize] = timer.clock_def("DUAL REBUILD");
        clock[ITERATE_PRIMAL_REBUILD_CLOCK as usize] = timer.clock_def("PRIMAL REBUILD");
        clock[ITERATE_CHUZR_CLOCK as usize] = timer.clock_def("CHUZR");
        clock[ITERATE_CHUZC_CLOCK as usize] = timer.clock_def("CHUZC");
        clock[ITERATE_FTRAN_CLOCK as usize] = timer.clock_def("FTRAN");
        clock[ITERATE_VERIFY_CLOCK as usize] = timer.clock_def("VERIFY");
        clock[ITERATE_DUAL_CLOCK as usize] = timer.clock_def("DUAL");
        clock[ITERATE_PRIMAL_CLOCK as usize] = timer.clock_def("PRIMAL");
        clock[ITERATE_DEVEX_IZ_CLOCK as usize] = timer.clock_def("DEVEX_IZ");
        clock[ITERATE_PIVOTS_CLOCK as usize] = timer.clock_def("PIVOTS");
        clock[INITIALISE_SIMPLEX_LP_BASIS_AND_FACTOR_CLOCK as usize] = timer.clock_def("IZ_SIMPLEX_LP_DEF");
        clock[ALLOCATE_SIMPLEX_ARRAYS_CLOCK as usize] = timer.clock_def("ALLOC_SIMPLEX_ARRS");
        clock[INITIALISE_SIMPLEX_COST_BOUNDS_CLOCK as usize] = timer.clock_def("IZ_SIMPLEX_CO_BD");
        clock[SCALE_CLOCK as usize] = timer.clock_def("SCALE");
        clock[CRASH_CLOCK as usize] = timer.clock_def("CRASH");
        clock[BASIS_CONDITION_CLOCK as usize] = timer.clock_def("BASIS_CONDITION");
        clock[MATRIX_SETUP_CLOCK as usize] = timer.clock_def("MATRIX_SETUP");
        clock[SET_NONBASIC_MOVE_CLOCK as usize] = timer.clock_def("SET_NONBASICMOVE");
        clock[DSE_IZ_CLOCK as usize] = timer.clock_def("DSE_IZ");
        clock[INVERT_CLOCK as usize] = timer.clock_def("INVERT");
        clock[PERM_WT_CLOCK as usize] = timer.clock_def("PERM_WT");
        clock[COMPUTE_DUAL_CLOCK as usize] = timer.clock_def("COMPUTE_DUAL");
        clock[CORRECT_DUAL_CLOCK as usize] = timer.clock_def("CORRECT_DUAL");
        clock[COMPUTE_PRIMAL_CLOCK as usize] = timer.clock_def("COMPUTE_PRIMAL");
        clock[COLLECT_PR_IFS_CLOCK as usize] = timer.clock_def("COLLECT_PR_IFS");
        clock[COMPUTE_PR_IFS_CLOCK as usize] = timer.clock_def("COMPUTE_PR_IFS");
        clock[COMPUTE_DU_IFS_CLOCK as usize] = timer.clock_def("COMPUTE_DU_IFS");
        clock[COMPUTE_DU_OBJ_CLOCK as usize] = timer.clock_def("COMPUTE_DU_OBJ");
        clock[COMPUTE_PR_OBJ_CLOCK as usize] = timer.clock_def("COMPUTE_PR_OBJ");
        clock[REPORT_REBUILD_CLOCK as usize] = timer.clock_def("REPORT_REBUILD");
        clock[CHUZR_DUAL_CLOCK as usize] = timer.clock_def("CHUZR_DUAL");
        clock[CHUZR1_CLOCK as usize] = timer.clock_def("CHUZR1");
        clock[CHUZR2_CLOCK as usize] = timer.clock_def("CHUZR2");
        clock[CHUZC_PRIMAL_CLOCK as usize] = timer.clock_def("CHUZC_PRIMAL");
        clock[CHUZC_HYPER_INITIALISEL_CLOCK as usize] = timer.clock_def("CHUZC_HYPER_IZ");
        clock[CHUZC_HYPER_BASIC_FEASIBILITY_CHANGE_CLOCK as usize] = timer.clock_def("CHUZC_HYPER_FEAS");
        clock[CHUZC_HYPER_DUAL_CLOCK as usize] = timer.clock_def("CHUZC_HYPER_DUAL");
        clock[CHUZC_HYPER_CLOCK as usize] = timer.clock_def("CHUZC_HYPER");
        clock[CHUZC0_CLOCK as usize] = timer.clock_def("CHUZC0");
        clock[PRICE_CHUZC1_CLOCK as usize] = timer.clock_def("PRICE_CHUZC1");
        clock[CHUZC1_CLOCK as usize] = timer.clock_def("CHUZC1");
        clock[CHUZC2_CLOCK as usize] = timer.clock_def("CHUZC2");
        clock[CHUZC3_CLOCK as usize] = timer.clock_def("CHUZC3");
        clock[CHUZC4_CLOCK as usize] = timer.clock_def("CHUZC4");
        clock[CHUZC4A0_CLOCK as usize] = timer.clock_def("CHUZC4a0");
        clock[CHUZC4A1_CLOCK as usize] = timer.clock_def("CHUZC4a1");
        clock[CHUZC4B_CLOCK as usize] = timer.clock_def("CHUZC4b");
        clock[CHUZC4C_CLOCK as usize] = timer.clock_def("CHUZC4c");
        clock[CHUZC4D_CLOCK as usize] = timer.clock_def("CHUZC4d");
        clock[CHUZC4E_CLOCK as usize] = timer.clock_def("CHUZC4e");
        clock[CHUZC5_CLOCK as usize] = timer.clock_def("CHUZC5");
        clock[DEVEX_WT_CLOCK as usize] = timer.clock_def("DEVEX_WT");
        clock[BTRAN_CLOCK as usize] = timer.clock_def("BTRAN");
        clock[BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK as usize] = timer.clock_def("BTRAN_FEAS");
        clock[BTRAN_FULL_CLOCK as usize] = timer.clock_def("BTRAN_FULL");
        clock[PRICE_CLOCK as usize] = timer.clock_def("PRICE");
        clock[PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK as usize] = timer.clock_def("PRICE_FEAS");
        clock[PRICE_FULL_CLOCK as usize] = timer.clock_def("PRICE_FULL");
        clock[FTRAN_CLOCK as usize] = timer.clock_def("FTRAN");
        clock[FTRAN_DSE_CLOCK as usize] = timer.clock_def("FTRAN_DSE");
        clock[BTRAN_PSE_CLOCK as usize] = timer.clock_def("BTRAN_PSE");
        clock[FTRAN_MIX_PAR_CLOCK as usize] = timer.clock_def("FTRAN_MIX_PAR");
        clock[FTRAN_MIX_FINAL_CLOCK as usize] = timer.clock_def("FTRAN_MIX_FINAL");
        clock[FTRAN_BFRT_CLOCK as usize] = timer.clock_def("FTRAN_BFRT");
        clock[UPDATE_ROW_CLOCK as usize] = timer.clock_def("UPDATE_ROW");
        clock[UPDATE_DUAL_CLOCK as usize] = timer.clock_def("UPDATE_DUAL");
        clock[UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK as usize] = timer.clock_def("UPDATE_DUAL_FEAS");
        clock[UPDATE_PRIMAL_CLOCK as usize] = timer.clock_def("UPDATE_PRIMAL");
        clock[DEVEX_IZ_CLOCK as usize] = timer.clock_def("DEVEX_IZ");
        clock[DEVEX_UPDATE_WEIGHT_CLOCK as usize] = timer.clock_def("UPDATE_DVX_WEIGHT");
        clock[DSE_UPDATE_WEIGHT_CLOCK as usize] = timer.clock_def("UPDATE_DSE_WEIGHT");
        clock[UPDATE_PIVOTS_CLOCK as usize] = timer.clock_def("UPDATE_PIVOTS");
        clock[UPDATE_FACTOR_CLOCK as usize] = timer.clock_def("UPDATE_FACTOR");
        clock[UPDATE_MATRIX_CLOCK as usize] = timer.clock_def("UPDATE_MATRIX");
        clock[UPDATE_ROW_EP_CLOCK as usize] = timer.clock_def("UPDATE_ROW_EP");
    }

    /// `reportSimplexClockList(grepStamp, list, simplex_timer_clock,
    /// tolerance_percent_report)`; a negative tolerance means 1e-8.
    pub fn report_simplex_clock_list(&self, grep_stamp: &str, simplex_clock_list: &[HighsInt], simplex_timer_clock: &HighsTimerClock, tolerance_percent_report_: f64) -> bool {
        let t = simplex_timer_clock.timer_pointer_.clone().expect("timer_pointer_");
        let mut timer = t.borrow_mut();
        let clock = &simplex_timer_clock.clock_;
        let clock_list: Vec<HighsInt> = simplex_clock_list.iter().map(|&c| clock[c as usize]).collect();
        let ideal_sum_time = timer.clock_time[clock[SIMPLEX_TOTAL_CLOCK as usize] as usize];
        let tolerance_percent_report = if tolerance_percent_report_ >= 0.0 { tolerance_percent_report_ } else { 1e-8 };
        timer.report_on_tolerance(grep_stamp, &clock_list, ideal_sum_time, tolerance_percent_report)
    }

    /// `reportChuzc4ClockList(list, simplex_timer_clock)`.
    pub fn report_chuzc4_clock_list(&self, simplex_clock_list: &[HighsInt], simplex_timer_clock: &HighsTimerClock) {
        let t = simplex_timer_clock.timer_pointer_.clone().expect("timer_pointer_");
        let mut timer = t.borrow_mut();
        let clock = &simplex_timer_clock.clock_;
        let clock_list: Vec<HighsInt> = simplex_clock_list.iter().map(|&c| clock[c as usize]).collect();
        let ideal_sum_time = timer.read(clock[CHUZC4_CLOCK as usize]);
        crate::cxx::printf::printf("reportChuzc4ClockList: ideal_sum_time = %g\n", &[crate::cxx::printf::Arg::F(ideal_sum_time)]);
        timer.report_on_tolerance("CHUZC4:", &clock_list, ideal_sum_time, 1e-8);
    }

    /// `reportSimplexTotalClock`.
    pub fn report_simplex_total_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [SIMPLEX_TOTAL_CLOCK];
        self.report_simplex_clock_list("SimplexTotal", &list, simplex_timer_clock, -1.0);
    }

    /// `reportSimplexPhasesClock`.
    pub fn report_simplex_phases_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [SIMPLEX_IZ_DSE_WT_CLOCK, SIMPLEX_DUAL_PHASE1_CLOCK, SIMPLEX_DUAL_PHASE2_CLOCK, SIMPLEX_PRIMAL_PHASE2_CLOCK];
        self.report_simplex_clock_list("SimplexPhases", &list, simplex_timer_clock, -1.0);
    }

    /// `reportDualSimplexIterateClock`.
    pub fn report_dual_simplex_iterate_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [ITERATE_CLOCK];
        self.report_simplex_clock_list("SimplexIterate", &list, simplex_timer_clock, -1.0);
    }

    /// `reportDualSimplexOuterClock`.
    pub fn report_dual_simplex_outer_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [ITERATE_DUAL_REBUILD_CLOCK, ITERATE_CHUZR_CLOCK, ITERATE_CHUZC_CLOCK, ITERATE_FTRAN_CLOCK, ITERATE_VERIFY_CLOCK, ITERATE_DUAL_CLOCK, ITERATE_PRIMAL_CLOCK, ITERATE_DEVEX_IZ_CLOCK, ITERATE_PIVOTS_CLOCK];
        self.report_simplex_clock_list("SimplexOuter", &list, simplex_timer_clock, -1.0);
    }

    /// `reportSimplexInnerClock`.
    pub fn report_simplex_inner_clock(&self, simplex_timer_clock: &HighsTimerClock, tolerance_percent_report_: f64) -> bool {
        let list = [INITIALISE_SIMPLEX_LP_BASIS_AND_FACTOR_CLOCK, ALLOCATE_SIMPLEX_ARRAYS_CLOCK, INITIALISE_SIMPLEX_COST_BOUNDS_CLOCK, SET_NONBASIC_MOVE_CLOCK, DEVEX_IZ_CLOCK, DSE_IZ_CLOCK, COMPUTE_DUAL_CLOCK, CORRECT_DUAL_CLOCK, COMPUTE_PRIMAL_CLOCK, COLLECT_PR_IFS_CLOCK, COMPUTE_PR_IFS_CLOCK, COMPUTE_DU_IFS_CLOCK, COMPUTE_DU_OBJ_CLOCK, COMPUTE_PR_OBJ_CLOCK, INVERT_CLOCK, REPORT_REBUILD_CLOCK, PERM_WT_CLOCK, CHUZC_PRIMAL_CLOCK, CHUZC_HYPER_INITIALISEL_CLOCK, CHUZC_HYPER_BASIC_FEASIBILITY_CHANGE_CLOCK, CHUZC_HYPER_DUAL_CLOCK, CHUZC_HYPER_CLOCK, CHUZC0_CLOCK, CHUZC1_CLOCK, CHUZC2_CLOCK, CHUZC3_CLOCK, CHUZC4_CLOCK, CHUZC5_CLOCK, FTRAN_CLOCK, CHUZR_DUAL_CLOCK, CHUZR1_CLOCK, CHUZR2_CLOCK, BTRAN_CLOCK, PRICE_CLOCK, BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK, PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK, UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK, FTRAN_BFRT_CLOCK, FTRAN_DSE_CLOCK, BTRAN_PSE_CLOCK, BTRAN_FULL_CLOCK, PRICE_FULL_CLOCK, DEVEX_WT_CLOCK, DEVEX_UPDATE_WEIGHT_CLOCK, DSE_UPDATE_WEIGHT_CLOCK, UPDATE_PRIMAL_CLOCK, UPDATE_DUAL_CLOCK, UPDATE_PIVOTS_CLOCK, UPDATE_FACTOR_CLOCK, UPDATE_MATRIX_CLOCK];
        self.report_simplex_clock_list("SimplexInner", &list, simplex_timer_clock, tolerance_percent_report_)
    }

    /// `reportSimplexChuzc4Clock`.
    pub fn report_simplex_chuzc4_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [CHUZC4A0_CLOCK, CHUZC4A1_CLOCK, CHUZC4B_CLOCK, CHUZC4C_CLOCK, CHUZC4D_CLOCK, CHUZC4E_CLOCK];
        self.report_chuzc4_clock_list(&list, simplex_timer_clock);
    }

    /// `reportSimplexMultiInnerClock`.
    pub fn report_simplex_multi_inner_clock(&self, simplex_timer_clock: &HighsTimerClock) {
        let list = [SCALE_CLOCK, CRASH_CLOCK, BASIS_CONDITION_CLOCK, DSE_IZ_CLOCK, INVERT_CLOCK, PERM_WT_CLOCK, COMPUTE_DUAL_CLOCK, CORRECT_DUAL_CLOCK, COMPUTE_PRIMAL_CLOCK, COLLECT_PR_IFS_CLOCK, COMPUTE_PR_IFS_CLOCK, COMPUTE_DU_IFS_CLOCK, COMPUTE_DU_OBJ_CLOCK, COMPUTE_PR_OBJ_CLOCK, REPORT_REBUILD_CLOCK, CHUZR_DUAL_CLOCK, CHUZR1_CLOCK, CHUZR2_CLOCK, BTRAN_CLOCK, BTRAN_BASIC_FEASIBILITY_CHANGE_CLOCK, BTRAN_FULL_CLOCK, PRICE_CLOCK, PRICE_BASIC_FEASIBILITY_CHANGE_CLOCK, PRICE_FULL_CLOCK, CHUZC_PRIMAL_CLOCK, CHUZC_HYPER_INITIALISEL_CLOCK, CHUZC_HYPER_CLOCK, CHUZC0_CLOCK, PRICE_CHUZC1_CLOCK, CHUZC1_CLOCK, CHUZC2_CLOCK, CHUZC3_CLOCK, CHUZC4_CLOCK, CHUZC5_CLOCK, DEVEX_WT_CLOCK, FTRAN_CLOCK, FTRAN_BFRT_CLOCK, FTRAN_DSE_CLOCK, BTRAN_PSE_CLOCK, FTRAN_MIX_PAR_CLOCK, FTRAN_MIX_FINAL_CLOCK, UPDATE_ROW_CLOCK, UPDATE_DUAL_CLOCK, UPDATE_DUAL_BASIC_FEASIBILITY_CHANGE_CLOCK, UPDATE_PRIMAL_CLOCK, DEVEX_UPDATE_WEIGHT_CLOCK, DSE_UPDATE_WEIGHT_CLOCK, DEVEX_IZ_CLOCK, UPDATE_PIVOTS_CLOCK, UPDATE_FACTOR_CLOCK, UPDATE_MATRIX_CLOCK];
        self.report_simplex_clock_list("SimplexMultiInner", &list, simplex_timer_clock, -1.0);
    }

}
