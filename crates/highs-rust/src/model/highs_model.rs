//! Port of `highs/model/HighsModel.{h,cpp}`.

use crate::cxx::printf::Arg;
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_hessian::HighsHessian;

/// `HighsModel`.
#[derive(Clone, Debug, Default)]
pub struct HighsModel {
    pub lp_: HighsLp,
    pub hessian_: HighsHessian,
}

impl HighsModel {
    /// Default construction (`HighsLp()` and `HighsHessian()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.lp_.clear();
        self.hessian_.clear();
    }

    /// `isQp()`.
    pub fn is_qp(&self) -> bool {
        self.hessian_.dim_ != 0 || self.hessian_.is_oracle()
    }

    /// `isMip()`.
    pub fn is_mip(&self) -> bool {
        self.lp_.is_mip()
    }

    /// `isEmpty()`.
    pub fn is_empty(&self) -> bool {
        self.lp_.num_col_ == 0 && self.lp_.num_row_ == 0
    }

    /// `equalButForNames(model)`.
    pub fn equal_but_for_names(&self, model: &HighsModel) -> bool {
        let equal = self.lp_.equal_but_for_names(&model.lp_);
        self.hessian_ == model.hessian_ && equal
    }

    /// `lpHessianDimensionsCompatible(log_options)`.
    pub fn lp_hessian_dimensions_compatible(&self, log_options: &HighsLogOptions) -> HighsStatus {
        if self.hessian_.dim() > 0 && self.lp_.num_col_ < self.hessian_.dim() {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "HighsModel: LP column dimension = %d is less than Hessian dimension = %d\n",
                &[Arg::I(self.lp_.num_col_ as i32 as i64), Arg::I(self.hessian_.dim() as i32 as i64)],
            );
            return HighsStatus::Error;
        }
        HighsStatus::Ok
    }

    /// `assess(options)`.
    pub fn assess(&mut self, options: &HighsOptions) -> HighsStatus {
        let lp_status = self.lp_.assess(options);
        let hessian_status = self.hessian_.assess(options, None);
        if lp_status == HighsStatus::Error
            || hessian_status == HighsStatus::Error
            || self.lp_hessian_dimensions_compatible(&options.log_options) == HighsStatus::Error
        {
            return HighsStatus::Error;
        }
        if lp_status == HighsStatus::Warning || hessian_status == HighsStatus::Warning {
            return HighsStatus::Warning;
        }
        HighsStatus::Ok
    }

    /// `objectiveValue(solution)`: the Hessian term plus the linear one.
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        self.hessian_.objective_value(solution) + self.lp_.objective_value(solution)
    }

    /// `objectiveGradient(solution, gradient)`: `Q x + c`.
    pub fn objective_gradient(&self, solution: &[f64], gradient: &mut Vec<f64>) {
        if self.is_qp() {
            self.hessian_.product(solution, gradient);
        } else {
            gradient.clear();
            gradient.resize(self.lp_.num_col_ as usize, 0.0);
        }
        for c in 0..self.lp_.num_col_ as usize {
            gradient[c] += self.lp_.col_cost_[c];
        }
    }

    /// `flipObjectiveAndSense()`.
    pub fn flip_objective_and_sense(&mut self) {
        self.lp_.flip_objective_and_sense();
        self.hessian_.negate();
    }
}

/// `HighsModel::operator==`: equal but for names, and equal LP names.
impl PartialEq for HighsModel {
    fn eq(&self, model: &HighsModel) -> bool {
        let equal = self.equal_but_for_names(model);
        self.lp_.equal_names(&model.lp_) && equal
    }
}
