//! Port of `highs/lp_data/HighsLpSolverObject.h`: the instances that an LP
//! solver works on, collected for one call.
//!
//! # Differences in form (not in behaviour)
//!
//! The original holds eight references. Here the LP, basis, solution, info
//! and the `HEkk` instance are exclusive borrows; the callback, options and
//! timer are the shared handles that `HEkk` keeps of them (`HEkk::move_lp`,
//! `set_pointers`), so that a solve changes the options the solver reads,
//! as `solveLpSimplex` does. The profiling pointer is an optional shared
//! handle; `None` is the original's null pointer.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::lp_data::hconst::HighsModelStatus;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::simplex::hekk::HEkk;
use crate::util::highs_timer::HighsTimer;
use std::cell::RefCell;
use std::rc::Rc;

/// `HighsLpSolverObject`.
pub struct HighsLpSolverObject<'a> {
    pub lp_: &'a mut HighsLp,
    pub basis_: &'a mut HighsBasis,
    pub solution_: &'a mut HighsSolution,
    pub highs_info_: &'a mut HighsInfo,
    pub ekk_instance_: &'a mut HEkk,
    pub callback_: Rc<RefCell<HighsCallback>>,
    pub options_: Rc<RefCell<HighsOptions>>,
    pub timer_: Rc<RefCell<HighsTimer>>,
    pub profiling_: Option<Rc<RefCell<HighsProfiling>>>,
    pub model_status_: HighsModelStatus,
}

impl<'a> HighsLpSolverObject<'a> {
    /// The constructor: no profiling, model status not set.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lp: &'a mut HighsLp,
        basis: &'a mut HighsBasis,
        solution: &'a mut HighsSolution,
        highs_info: &'a mut HighsInfo,
        ekk_instance: &'a mut HEkk,
        callback: Rc<RefCell<HighsCallback>>,
        options: Rc<RefCell<HighsOptions>>,
        timer: Rc<RefCell<HighsTimer>>,
    ) -> Self {
        HighsLpSolverObject {
            lp_: lp,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
            ekk_instance_: ekk_instance,
            callback_: callback,
            options_: options,
            timer_: timer,
            profiling_: None,
            model_status_: HighsModelStatus::Notset,
        }
    }

    /// `setProfiling(profiling)` (the original asserts non-null).
    pub fn set_profiling(&mut self, profiling: Rc<RefCell<HighsProfiling>>) {
        self.profiling_ = Some(profiling);
    }

    /// `HEkk::moveLp(*this)`: moves the LP into the `HEkk` instance and
    /// points it at this object's callback, options and timer.
    pub fn move_lp_to_ekk(&mut self) {
        self.ekk_instance_.move_lp(self.lp_, self.callback_.clone(), self.options_.clone(), self.timer_.clone());
    }
}
