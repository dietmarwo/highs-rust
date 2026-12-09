//! Port of `highs/util/HighsTimer.h`: named clocks with call counts.
//!
//! The original reads `std::chrono::steady_clock`; the port reads the same
//! clock (`CLOCK_MONOTONIC`) by default. A virtual clock can be installed
//! instead (hazard H10): trace gates use it so that time-dependent decisions
//! are reproducible in both implementations.
//!
//! `resetHighsTimer` keeps the old `clock_time` entries, as in the original
//! (it clears every vector except `clock_time`), so the times of clocks
//! defined after a reset are offset. The port reproduces this.

use crate::cxx::printf::{format, Arg};
use crate::util::highs_int::HighsInt;
use std::cell::Cell;
use std::io::Write;
use std::rc::Rc;

pub const CHECK_CLOCK: HighsInt = -46;
pub const SIMPLEX_NO_BASIS_CLOCK: HighsInt = 8;
pub const HIPO_ANALYTIC_CENTRE_CLOCK: HighsInt = 9;
pub const IPX_ANALYTIC_CENTRE_CLOCK: HighsInt = 10;
pub const K_NO_CLOCK_CALLS: bool = false;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}
extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}
const CLOCK_MONOTONIC: i32 = 1;

/// Source of `getWallTime()`.
#[derive(Clone, Debug)]
pub enum WallClock {
    /// `std::chrono::steady_clock`.
    Steady,
    /// A shared virtual clock in seconds, advanced by the caller.
    Virtual(Rc<Cell<f64>>),
}

pub struct HighsTimer {
    pub initial_clock_start: f64,
    pub num_clock: HighsInt,
    pub clock_num_call: Vec<HighsInt>,
    pub clock_start: Vec<f64>,
    pub clock_time: Vec<f64>,
    pub clock_names: Vec<String>,
    pub presolve_clock: HighsInt,
    pub solve_clock: HighsInt,
    pub postsolve_clock: HighsInt,
    pub printf_flag: bool,
    pub wall_clock: WallClock,
    /// Where `printf` output goes; `None` is standard output.
    pub out: Option<Box<dyn Write>>,
}

impl Default for HighsTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl HighsTimer {
    pub fn new() -> Self {
        let mut t = Self {
            initial_clock_start: 1.0,
            num_clock: 0,
            clock_num_call: Vec::new(),
            clock_start: Vec::new(),
            clock_time: Vec::new(),
            clock_names: Vec::new(),
            presolve_clock: 0,
            solve_clock: 0,
            postsolve_clock: 0,
            printf_flag: true,
            wall_clock: WallClock::Steady,
            out: None,
        };
        let i_clock = t.clock_def("Run HiGHS");
        debug_assert!(i_clock == 0);
        t.presolve_clock = t.clock_def("Presolve");
        t.solve_clock = t.clock_def("Solve");
        t.postsolve_clock = t.clock_def("Postsolve");
        t.printf_flag = true;
        t
    }

    fn print(&mut self, s: &str) {
        match self.out.as_mut() {
            Some(w) => {
                let _ = w.write_all(s.as_bytes());
            }
            None => print!("{s}"),
        }
    }

    pub fn set_printf_flag(&mut self, output_flag: bool, log_to_console: bool) {
        self.printf_flag = if output_flag { log_to_console } else { false };
    }

    pub fn clock_def(&mut self, name: &str) -> HighsInt {
        let i_clock = self.num_clock;
        self.clock_num_call.push(0);
        self.clock_start.push(self.initial_clock_start);
        self.clock_time.push(0.0);
        self.clock_names.push(name.to_string());
        self.num_clock += 1;
        i_clock
    }

    pub fn reset_highs_timer(&mut self) {
        self.num_clock = 0;
        self.clock_num_call.clear();
        self.clock_start.clear();
        self.clock_names.clear();
        let i_clock = self.clock_def("Run HiGHS");
        debug_assert!(i_clock == 0);
        self.presolve_clock = self.clock_def("Presolve");
        self.solve_clock = self.clock_def("Solve");
        self.postsolve_clock = self.clock_def("Postsolve");
        self.printf_flag = true;
    }

    pub fn zero_all_clocks(&mut self) {
        for i in 0..self.num_clock as usize {
            self.clock_num_call[i] = 0;
            self.clock_start[i] = self.initial_clock_start;
            self.clock_time[i] = 0.0;
        }
    }

    pub fn write_all_clocks(&mut self) {
        for i in 0..self.num_clock as usize {
            if self.clock_num_call[i] != 0 && self.printf_flag {
                let s = format(
                    "Time %7.5f for %9d calls of clock %3d: %s\n",
                    &[
                        Arg::F(self.clock_time[i]),
                        Arg::I(self.clock_num_call[i] as i64),
                        Arg::I(i as i64),
                        Arg::S(self.clock_names[i].as_bytes()),
                    ],
                );
                self.print(&s);
            }
        }
    }

    pub fn start(&mut self, i_clock: HighsInt) {
        let i = i_clock as usize;
        let clock_stopped = self.clock_start[i] > 0.0;
        if i_clock != HIPO_ANALYTIC_CENTRE_CLOCK && i_clock != IPX_ANALYTIC_CENTRE_CLOCK {
            if !clock_stopped && self.printf_flag {
                let s = format("Clock %d - %s - still running\n", &[Arg::I(i_clock as i64), Arg::S(self.clock_names[i].as_bytes())]);
                self.print(&s);
            }
            debug_assert!(clock_stopped);
        }
        self.clock_start[i] = -self.get_wall_time();
    }

    pub fn stop(&mut self, i_clock: HighsInt) {
        let i = i_clock as usize;
        let clock_stopped = self.clock_start[i] > 0.0;
        if clock_stopped && self.printf_flag {
            let s = format("Clock %d - %s - not running\n", &[Arg::I(i_clock as i64), Arg::S(self.clock_names[i].as_bytes())]);
            self.print(&s);
        }
        debug_assert!(!clock_stopped);
        let wall_time = self.get_wall_time();
        let call_clock_times = wall_time + self.clock_start[i];
        self.clock_time[i] += call_clock_times;
        self.clock_num_call[i] += 1;
        self.clock_start[i] = wall_time;
    }

    pub fn read(&self, i_clock: HighsInt) -> f64 {
        let i = i_clock as usize;
        if self.clock_start[i] < 0.0 {
            let wall_time = self.get_wall_time();
            self.clock_time[i] + wall_time + self.clock_start[i]
        } else {
            self.clock_time[i]
        }
    }

    pub fn running(&self, i_clock: HighsInt) -> bool {
        self.clock_start[i_clock as usize] < 0.0
    }

    pub fn num_call(&self, i_clock: HighsInt) -> HighsInt {
        self.clock_num_call[i_clock as usize]
    }

    pub fn add(&mut self, i_clock: HighsInt, num_call: HighsInt, time: f64) {
        let i = i_clock as usize;
        self.clock_num_call[i] += num_call;
        self.clock_time[i] += time;
    }

    pub fn report(&mut self, grep_stamp: &str, clock_list: &[HighsInt], ideal_sum_time: f64) -> bool {
        self.report_on_tolerance(grep_stamp, clock_list, ideal_sum_time, 1.0)
    }

    pub fn report_on_tolerance(
        &mut self,
        grep_stamp: &str,
        clock_list: &[HighsInt],
        ideal_sum_time: f64,
        tolerance_percent_report: f64,
    ) -> bool {
        let n = clock_list.len();
        let current_run_highs_time = self.read(0);
        let mut non_null_report = false;
        if !self.printf_flag {
            return non_null_report;
        }
        let mut sum_calls: HighsInt = 0;
        let mut sum_clock_times = 0.0f64;
        for &i_clock in clock_list {
            let i = i_clock as usize;
            let clock_stopped = self.clock_start[i] > 0.0;
            if i_clock != HIPO_ANALYTIC_CENTRE_CLOCK && i_clock != IPX_ANALYTIC_CENTRE_CLOCK {
                if !clock_stopped {
                    let s = format("Clock %d - %s - still running\n", &[Arg::I(i_clock as i64), Arg::S(self.clock_names[i].as_bytes())]);
                    self.print(&s);
                }
                debug_assert!(clock_stopped);
            }
            sum_calls += self.clock_num_call[i];
            sum_clock_times += self.clock_time[i];
        }
        if sum_calls == 0 {
            return non_null_report;
        }
        if sum_clock_times < 0.0 {
            return non_null_report;
        }
        let mut percent_sum_clock_times = vec![0.0f64; n];
        let mut max_percent_sum_clock_times = 0.0f64;
        for (k, &i_clock) in clock_list.iter().enumerate() {
            percent_sum_clock_times[k] = 100.0 * self.clock_time[i_clock as usize] / sum_clock_times;
            max_percent_sum_clock_times = crate::cxx::max(percent_sum_clock_times[k], max_percent_sum_clock_times);
        }
        if max_percent_sum_clock_times < tolerance_percent_report {
            return non_null_report;
        }
        non_null_report = true;
        let stamp = grep_stamp.as_bytes();
        let mut s = format("\n%s-time  Operation                       :    Time     ( Total", &[Arg::S(stamp)]);
        if ideal_sum_time > 0.0 {
            s.push_str(";  Ideal");
        }
        s.push_str(";  Local):    Calls  Time/Call\n");
        let mut sum_time = 0.0f64;
        for (k, &i_clock) in clock_list.iter().enumerate() {
            let i = i_clock as usize;
            let time = self.clock_time[i];
            let percent_run_highs = 100.0 * time / current_run_highs_time;
            if self.clock_num_call[i] > 0 {
                let time_per_call = time / self.clock_num_call[i] as f64;
                let report_time = if tolerance_percent_report > 0.0 {
                    percent_sum_clock_times[k] >= tolerance_percent_report
                } else {
                    self.clock_num_call[i] > 0
                };
                if report_time {
                    s.push_str(&format(
                        "%s-time  %-32s: %11.4e (%5.1f%%",
                        &[Arg::S(stamp), Arg::S(self.clock_names[i].as_bytes()), Arg::F(time), Arg::F(percent_run_highs)],
                    ));
                    if ideal_sum_time > 0.0 {
                        let percent_ideal = 100.0 * time / ideal_sum_time;
                        s.push_str(&format("; %5.1f%%", &[Arg::F(percent_ideal)]));
                    }
                    s.push_str(&format(
                        "; %5.1f%%):%9ld %11.4e\n",
                        &[Arg::F(percent_sum_clock_times[k]), Arg::I(self.clock_num_call[i] as i64), Arg::F(time_per_call)],
                    ));
                }
            }
            sum_time += time;
        }
        let percent_sum_clock_times_all = 100.0f64;
        debug_assert!(sum_time == sum_clock_times);
        let percent_run_highs = 100.0 * sum_time / current_run_highs_time;
        s.push_str(&format(
            "%s-time  SUM                             : %11.4e (%5.1f%%",
            &[Arg::S(stamp), Arg::F(sum_time), Arg::F(percent_run_highs)],
        ));
        if ideal_sum_time > 0.0 {
            let percent_ideal = 100.0 * sum_time / ideal_sum_time;
            s.push_str(&format("; %5.1f%%", &[Arg::F(percent_ideal)]));
        }
        s.push_str(&format("; %5.1f%%)\n", &[Arg::F(percent_sum_clock_times_all)]));
        s.push_str(&format(
            "%s-time  TOTAL                           : %11.4e\n",
            &[Arg::S(stamp), Arg::F(current_run_highs_time)],
        ));
        self.print(&s);
        non_null_report
    }

    /// `getWallTime()`: seconds of the steady clock (or the virtual clock).
    pub fn get_wall_time(&self) -> f64 {
        if K_NO_CLOCK_CALLS {
            return 0.0;
        }
        match &self.wall_clock {
            WallClock::Virtual(c) => c.get(),
            WallClock::Steady => {
                let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
                unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
                // duration_cast<duration<double>>(nanoseconds)
                let ns = ts.tv_sec as i128 * 1_000_000_000 + ts.tv_nsec as i128;
                (ns as i64) as f64 / 1e9
            }
        }
    }
}

/// `HighsClockScope`: starts a clock and stops it when dropped.
pub struct HighsClockScope<'a> {
    clocks: &'a mut HighsTimer,
    clock: HighsInt,
    active: bool,
}

impl<'a> HighsClockScope<'a> {
    pub fn new(clocks: &'a mut HighsTimer, clock: HighsInt, active: bool) -> Self {
        if active {
            clocks.start(clock);
        }
        Self { clocks, clock, active }
    }
}

impl Drop for HighsClockScope<'_> {
    fn drop(&mut self) {
        if self.active {
            self.clocks.stop(self.clock);
        }
    }
}
