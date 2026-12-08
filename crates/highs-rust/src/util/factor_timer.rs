//! Port of `highs/util/FactorTimer.h`: the profiling clocks of `HFactor`.
//!
//! A clock is only started or stopped when the caller passes a
//! `HighsTimerClock` (the original's non-null `factor_timer_clock_pointer`);
//! the timing never changes what the factorization computes.

use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::highs_int::HighsInt;

pub const FACTOR_INVERT: HighsInt = 0;
pub const FACTOR_INVERT_SIMPLE: HighsInt = 1;
pub const FACTOR_INVERT_KERNEL: HighsInt = 2;
pub const FACTOR_INVERT_DEFICIENT: HighsInt = 3;
pub const FACTOR_INVERT_FINISH: HighsInt = 4;
pub const FACTOR_FTRAN: HighsInt = 5;
pub const FACTOR_FTRAN_LOWER: HighsInt = 6;
pub const FACTOR_FTRAN_LOWER_APF: HighsInt = 7;
pub const FACTOR_FTRAN_LOWER_DSE: HighsInt = 8;
pub const FACTOR_FTRAN_LOWER_SPS: HighsInt = 9;
pub const FACTOR_FTRAN_LOWER_HYPER: HighsInt = 10;
pub const FACTOR_FTRAN_UPPER: HighsInt = 11;
pub const FACTOR_FTRAN_UPPER_FT: HighsInt = 12;
pub const FACTOR_FTRAN_UPPER_MPF: HighsInt = 13;
pub const FACTOR_FTRAN_UPPER_DSE: HighsInt = 14;
pub const FACTOR_FTRAN_UPPER_SPS0: HighsInt = 15;
pub const FACTOR_FTRAN_UPPER_SPS1: HighsInt = 16;
pub const FACTOR_FTRAN_UPPER_SPS2: HighsInt = 17;
pub const FACTOR_FTRAN_UPPER_HYPER0: HighsInt = 18;
pub const FACTOR_FTRAN_UPPER_HYPER1: HighsInt = 19;
pub const FACTOR_FTRAN_UPPER_HYPER2: HighsInt = 20;
pub const FACTOR_FTRAN_UPPER_HYPER3: HighsInt = 21;
pub const FACTOR_FTRAN_UPPER_HYPER4: HighsInt = 22;
pub const FACTOR_FTRAN_UPPER_HYPER5: HighsInt = 23;
pub const FACTOR_FTRAN_UPPER_PF: HighsInt = 24;
pub const FACTOR_BTRAN: HighsInt = 25;
pub const FACTOR_BTRAN_LOWER: HighsInt = 26;
pub const FACTOR_BTRAN_LOWER_DSE: HighsInt = 27;
pub const FACTOR_BTRAN_LOWER_SPS: HighsInt = 28;
pub const FACTOR_BTRAN_LOWER_HYPER: HighsInt = 29;
pub const FACTOR_BTRAN_LOWER_APF: HighsInt = 30;
pub const FACTOR_BTRAN_UPPER: HighsInt = 31;
pub const FACTOR_BTRAN_UPPER_PF: HighsInt = 32;
pub const FACTOR_BTRAN_UPPER_DSE: HighsInt = 33;
pub const FACTOR_BTRAN_UPPER_SPS: HighsInt = 34;
pub const FACTOR_BTRAN_UPPER_HYPER: HighsInt = 35;
pub const FACTOR_BTRAN_UPPER_FT: HighsInt = 36;
pub const FACTOR_BTRAN_UPPER_MPF: HighsInt = 37;
pub const FACTOR_REINVERT: HighsInt = 38;
pub const FACTOR_NUM_CLOCK: HighsInt = 39;

/// `FactorTimer`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FactorTimer;

impl FactorTimer {
    pub fn start(&self, factor_clock: HighsInt, clock: Option<&HighsTimerClock>) {
        if let Some(c) = clock {
            let t = c.timer_pointer_.as_ref().expect("timer_pointer_");
            t.borrow_mut().start(c.clock_[factor_clock as usize]);
        }
    }

    pub fn stop(&self, factor_clock: HighsInt, clock: Option<&HighsTimerClock>) {
        if let Some(c) = clock {
            let t = c.timer_pointer_.as_ref().expect("timer_pointer_");
            t.borrow_mut().stop(c.clock_[factor_clock as usize]);
        }
    }

    pub fn read(&self, factor_clock: HighsInt, clock: Option<&HighsTimerClock>) -> f64 {
        let mut argument = 0.0;
        if let Some(c) = clock {
            let t = c.timer_pointer_.as_ref().expect("timer_pointer_");
            argument = t.borrow().read(c.clock_[factor_clock as usize]);
        }
        argument
    }

    /// `initialiseFactorClocks(factor_timer_clock)`.
    pub fn initialise_factor_clocks(&self, factor_timer_clock: &mut HighsTimerClock) {
        let t = factor_timer_clock.timer_pointer_.clone().expect("timer_pointer_");
        let mut timer = t.borrow_mut();
        let clock = &mut factor_timer_clock.clock_;
        clock.resize(FACTOR_NUM_CLOCK as usize, 0);
        let names: [(HighsInt, &str); 39] = [
            (FACTOR_INVERT, "INVERT"),
            (FACTOR_INVERT_SIMPLE, "INVERT Simple"),
            (FACTOR_INVERT_KERNEL, "INVERT Kernel"),
            (FACTOR_INVERT_DEFICIENT, "INVERT Deficient"),
            (FACTOR_INVERT_FINISH, "INVERT Finish"),
            (FACTOR_FTRAN, "FTRAN"),
            (FACTOR_FTRAN_LOWER, "FTRAN Lower"),
            (FACTOR_FTRAN_LOWER_APF, "FTRAN Lower APF"),
            (FACTOR_FTRAN_LOWER_DSE, "FTRAN Lower Dse"),
            (FACTOR_FTRAN_LOWER_SPS, "FTRAN Lower Sps"),
            (FACTOR_FTRAN_LOWER_HYPER, "FTRAN Lower Hyper"),
            (FACTOR_FTRAN_UPPER, "FTRAN Upper"),
            (FACTOR_FTRAN_UPPER_FT, "FTRAN Upper FT"),
            (FACTOR_FTRAN_UPPER_MPF, "FTRAN Upper MPF"),
            (FACTOR_FTRAN_UPPER_DSE, "FTRAN Upper Dse"),
            (FACTOR_FTRAN_UPPER_SPS0, "FTRAN Upper Sps0"),
            (FACTOR_FTRAN_UPPER_SPS1, "FTRAN Upper Sps1"),
            (FACTOR_FTRAN_UPPER_SPS2, "FTRAN Upper Sps2"),
            (FACTOR_FTRAN_UPPER_HYPER0, "FTRAN Upper Hyper0"),
            (FACTOR_FTRAN_UPPER_HYPER1, "FTRAN Upper Hyper1"),
            (FACTOR_FTRAN_UPPER_HYPER2, "FTRAN Upper Hyper2"),
            (FACTOR_FTRAN_UPPER_HYPER3, "FTRAN Upper Hyper3"),
            (FACTOR_FTRAN_UPPER_HYPER4, "FTRAN Upper Hyper4"),
            (FACTOR_FTRAN_UPPER_HYPER5, "FTRAN Upper Hyper5"),
            (FACTOR_FTRAN_UPPER_PF, "FTRAN Upper PF"),
            (FACTOR_BTRAN, "BTRAN"),
            (FACTOR_BTRAN_LOWER, "BTRAN Lower"),
            (FACTOR_BTRAN_LOWER_DSE, "BTRAN Lower Dse"),
            (FACTOR_BTRAN_LOWER_SPS, "BTRAN Lower Sps"),
            (FACTOR_BTRAN_LOWER_HYPER, "BTRAN Lower Hyper"),
            (FACTOR_BTRAN_LOWER_APF, "BTRAN Lower APF"),
            (FACTOR_BTRAN_UPPER, "BTRAN Upper"),
            (FACTOR_BTRAN_UPPER_PF, "BTRAN Upper PF"),
            (FACTOR_BTRAN_UPPER_DSE, "BTRAN Upper Dse"),
            (FACTOR_BTRAN_UPPER_SPS, "BTRAN Upper Sps"),
            (FACTOR_BTRAN_UPPER_HYPER, "BTRAN Upper Hyper"),
            (FACTOR_BTRAN_UPPER_FT, "BTRAN Upper FT"),
            // The original names this clock "MPS".
            (FACTOR_BTRAN_UPPER_MPF, "BTRAN Upper MPS"),
            (FACTOR_REINVERT, "ReINVERT"),
        ];
        for (i, name) in names {
            clock[i as usize] = timer.clock_def(name);
        }
    }

    /// `reportFactorClockList(grepStamp, factor_timer_clock, list)`.
    pub fn report_factor_clock_list(&self, grep_stamp: &str, factor_timer_clock: &HighsTimerClock, factor_clock_list: &[HighsInt]) {
        let t = factor_timer_clock.timer_pointer_.clone().expect("timer_pointer_");
        let mut timer = t.borrow_mut();
        let clock = &factor_timer_clock.clock_;
        let clock_list: Vec<HighsInt> = factor_clock_list.iter().map(|&c| clock[c as usize]).collect();
        let mut ideal_sum_time = 0.0;
        ideal_sum_time += timer.read(clock[FACTOR_INVERT as usize]);
        ideal_sum_time += timer.read(clock[FACTOR_FTRAN as usize]);
        ideal_sum_time += timer.read(clock[FACTOR_BTRAN as usize]);
        timer.report_on_tolerance(grep_stamp, &clock_list, ideal_sum_time, 1e-8);
    }

    pub fn report_factor_level0_clock(&self, c: &HighsTimerClock) {
        self.report_factor_clock_list("FactorLevel0", c, &[FACTOR_INVERT, FACTOR_REINVERT, FACTOR_FTRAN, FACTOR_BTRAN]);
    }

    pub fn report_factor_level1_clock(&self, c: &HighsTimerClock) {
        self.report_factor_clock_list(
            "FactorLevel1",
            c,
            &[
                FACTOR_INVERT_SIMPLE,
                FACTOR_INVERT_KERNEL,
                FACTOR_INVERT_DEFICIENT,
                FACTOR_INVERT_FINISH,
                FACTOR_FTRAN_LOWER,
                FACTOR_FTRAN_UPPER,
                FACTOR_BTRAN_LOWER,
                FACTOR_BTRAN_UPPER,
            ],
        );
    }

    pub fn report_factor_level2_clock(&self, c: &HighsTimerClock) {
        self.report_factor_clock_list(
            "FactorLevel2",
            c,
            &[
                FACTOR_INVERT_SIMPLE,
                FACTOR_INVERT_KERNEL,
                FACTOR_INVERT_DEFICIENT,
                FACTOR_INVERT_FINISH,
                FACTOR_FTRAN_LOWER_APF,
                FACTOR_FTRAN_LOWER_DSE,
                FACTOR_FTRAN_LOWER_SPS,
                FACTOR_FTRAN_LOWER_HYPER,
                FACTOR_FTRAN_UPPER_FT,
                FACTOR_FTRAN_UPPER_MPF,
                FACTOR_FTRAN_UPPER_DSE,
                FACTOR_FTRAN_UPPER_SPS0,
                FACTOR_FTRAN_UPPER_SPS1,
                FACTOR_FTRAN_UPPER_SPS2,
                FACTOR_FTRAN_UPPER_HYPER0,
                FACTOR_FTRAN_UPPER_HYPER1,
                FACTOR_FTRAN_UPPER_HYPER2,
                FACTOR_FTRAN_UPPER_HYPER3,
                FACTOR_FTRAN_UPPER_HYPER4,
                FACTOR_FTRAN_UPPER_HYPER5,
                FACTOR_FTRAN_UPPER_PF,
                FACTOR_BTRAN_LOWER_DSE,
                FACTOR_BTRAN_LOWER_SPS,
                FACTOR_BTRAN_LOWER_HYPER,
                FACTOR_BTRAN_LOWER_APF,
                FACTOR_BTRAN_UPPER_PF,
                FACTOR_BTRAN_UPPER_DSE,
                FACTOR_BTRAN_UPPER_SPS,
                FACTOR_BTRAN_UPPER_HYPER,
                FACTOR_BTRAN_UPPER_FT,
                FACTOR_BTRAN_UPPER_MPF,
            ],
        );
    }

    pub fn report_factor_clock(&self, c: &HighsTimerClock) {
        self.report_factor_level0_clock(c);
        self.report_factor_level1_clock(c);
        self.report_factor_level2_clock(c);
    }
}
