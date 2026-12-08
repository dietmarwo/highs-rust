//! Port of `highs/lp_data/HighsAnalysis.h`: a timer and its clock indices,
//! for the analysis code of the solvers.

use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;
use std::cell::RefCell;
use std::rc::Rc;

/// `HighsTimerClock`: the shared timer (`HighsTimer*`, possibly null) and
/// the clocks of one analysis.
#[derive(Clone, Default)]
pub struct HighsTimerClock {
    pub timer_pointer_: Option<Rc<RefCell<HighsTimer>>>,
    pub clock_: Vec<HighsInt>,
}
