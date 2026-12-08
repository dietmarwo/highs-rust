//! Port of `highs/lp_data/HighsQpSolverObject.h`: the instances that a QP
//! solver works on, collected for one call.
//!
//! Form as `HighsLpSolverObject`: the model, basis, solution and info are
//! exclusive borrows; the callback, options and timer are shared handles;
//! the profiling pointer is an optional shared handle (`None` is the
//! original's null pointer).
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::lp_data::hconst::HighsModelStatus;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::hstruct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::model::highs_model::HighsModel;
use crate::util::highs_timer::HighsTimer;
use std::cell::RefCell;
use std::rc::Rc;

/// `HighsQpSolverObject`.
pub struct HighsQpSolverObject<'a> {
    pub model_: &'a mut HighsModel,
    pub basis_: &'a mut HighsBasis,
    pub solution_: &'a mut HighsSolution,
    pub highs_info_: &'a mut HighsInfo,
    pub callback_: Rc<RefCell<HighsCallback>>,
    pub options_: Rc<RefCell<HighsOptions>>,
    pub timer_: Rc<RefCell<HighsTimer>>,
    pub profiling_: Option<Rc<RefCell<HighsProfiling>>>,
    pub model_status_: HighsModelStatus,
}

impl<'a> HighsQpSolverObject<'a> {
    /// The constructor: no profiling, model status not set.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a mut HighsModel,
        basis: &'a mut HighsBasis,
        solution: &'a mut HighsSolution,
        highs_info: &'a mut HighsInfo,
        callback: Rc<RefCell<HighsCallback>>,
        options: Rc<RefCell<HighsOptions>>,
        timer: Rc<RefCell<HighsTimer>>,
    ) -> Self {
        HighsQpSolverObject {
            model_: model,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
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
}
