//! Port of `highs/lp_data/HighsCallback.{h,cpp}`, moved from Phase 8 to
//! Phase 7 because `HEkk::bailout` calls it.
//!
//! # Differences in form
//!
//! - The `Highs*` back pointers are left out: `clear` sizes the input's
//!   `user_solution` for no columns (`highs == nullptr` in the original),
//!   and `clear_for_num_col` (stage 8c, called by `Highs::setCallback`)
//!   for the object's columns. `setSolution`/`repairSolution`, which need
//!   the `Highs` object, come with the MIP solver (Phase 11).
//! - `user_callback` (a `std::function` taking the user data as a
//!   `void*`) is a shared closure; the closure captures what the user data
//!   would carry.
//! - The C views (`operator HighsCallbackDataOut`/`DataIn`) come with the
//!   C API in Phase 15.

use crate::lp_data::hconst::*;
use crate::util::highs_int::HighsInt;
use std::rc::Rc;

/// `ExternalMipSolutionQueryOrigin`: `kExternalMipSolutionQueryOriginAfterSetup`
/// is 0.
pub const K_EXTERNAL_MIP_SOLUTION_QUERY_ORIGIN_AFTER_SETUP: HighsInt = 0;

/// `HighsCallbackOutput`. Members without initialisers start at zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsCallbackOutput {
    pub log_type: HighsInt,
    pub running_time: f64,
    pub simplex_iteration_count: HighsInt,
    pub ipm_iteration_count: HighsInt,
    pub pdlp_iteration_count: HighsInt,
    pub qpasm_iteration_count: HighsInt,
    pub objective_function_value: f64,
    pub mip_node_count: i64,
    pub mip_total_lp_iterations: i64,
    pub mip_primal_bound: f64,
    pub mip_dual_bound: f64,
    pub mip_gap: f64,
    pub mip_solution: Vec<f64>,
    pub cutpool_num_col: HighsInt,
    pub cutpool_num_cut: HighsInt,
    pub cutpool_start: Vec<HighsInt>,
    pub cutpool_index: Vec<HighsInt>,
    pub cutpool_value: Vec<f64>,
    pub cutpool_lower: Vec<f64>,
    pub cutpool_upper: Vec<f64>,
    pub qp_solution: Vec<f64>,
    pub external_solution_query_origin: HighsInt,
}

/// `HighsCallbackInput`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsCallbackInput {
    pub user_interrupt: bool,
    pub user_has_solution: bool,
    pub user_solution: Vec<f64>,
}

/// `HighsCallbackFunctionType`: (callback type, message, output, input).
pub type HighsCallbackFunctionType = Rc<dyn Fn(i32, &[u8], &HighsCallbackOutput, &mut HighsCallbackInput)>;

/// `HighsCallback`.
#[derive(Clone)]
pub struct HighsCallback {
    pub user_callback: Option<HighsCallbackFunctionType>,
    pub active: Vec<bool>,
    pub data_out: HighsCallbackOutput,
    pub data_in: HighsCallbackInput,
    /// Port only (H47, stage 8e): `clearHighsCallbackOutput` leaves
    /// `mip_total_lp_iterations`, `cutpool_num_col` and `cutpool_num_cut`
    /// as they are, and nothing else sets them for an LP. In a `Highs`
    /// object that the original builds on the stack (`HighsIis::compute`)
    /// they are indeterminate, and the user callback receives them.
    pub data_out_indeterminate: bool,
}

impl Default for HighsCallback {
    /// `HighsCallback(nullptr)`: the constructor clears.
    fn default() -> Self {
        let mut c = HighsCallback {
            user_callback: None,
            active: Vec::new(),
            data_out: HighsCallbackOutput::default(),
            data_in: HighsCallbackInput::default(),
            data_out_indeterminate: false,
        };
        c.clear();
        c
    }
}

impl HighsCallback {
    pub fn new() -> Self {
        Self::default()
    }

    /// `clearHighsCallbackOutput()`.
    pub fn clear_highs_callback_output(&mut self) {
        let d = &mut self.data_out;
        d.log_type = HighsLogType::Info as HighsInt;
        d.running_time = -1.0;
        d.simplex_iteration_count = -1;
        d.ipm_iteration_count = -1;
        d.pdlp_iteration_count = -1;
        d.qpasm_iteration_count = -1;
        d.objective_function_value = -K_HIGHS_INF;
        d.mip_node_count = -1;
        d.mip_primal_bound = K_HIGHS_INF;
        d.mip_dual_bound = -K_HIGHS_INF;
        d.mip_gap = -1.0;
        d.mip_solution.clear();
        d.cutpool_start.clear();
        d.cutpool_index.clear();
        d.cutpool_value.clear();
        d.cutpool_lower.clear();
        d.cutpool_upper.clear();
        d.qp_solution.clear();
        d.external_solution_query_origin = K_EXTERNAL_MIP_SOLUTION_QUERY_ORIGIN_AFTER_SETUP;
    }

    /// `clearHighsCallbackInput()` with no `Highs` object (no columns).
    pub fn clear_highs_callback_input(&mut self) {
        self.data_in.user_solution.clear();
        self.data_in.user_interrupt = false;
        self.data_in.user_has_solution = false;
    }

    /// `clear()` of a `Highs` object's callback: `clearHighsCallbackInput`
    /// sizes `user_solution` by the object's columns (`highs->getNumCol()`),
    /// with undefined values.
    pub fn clear_for_num_col(&mut self, num_col: HighsInt) {
        self.user_callback = None;
        self.active = vec![false; K_NUM_CALLBACK_TYPE as usize];
        self.clear_highs_callback_output();
        self.data_in.user_solution = vec![K_HIGHS_UNDEFINED; num_col.max(0) as usize];
        self.data_in.user_interrupt = false;
        self.data_in.user_has_solution = false;
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.user_callback = None;
        self.active = vec![false; K_NUM_CALLBACK_TYPE as usize];
        self.clear_highs_callback_output();
        self.clear_highs_callback_input();
    }

    /// `callbackActive(callback_type)`.
    pub fn callback_active(&self, callback_type: i32) -> bool {
        if self.user_callback.is_none() {
            return false;
        }
        let callback_type_ok = (K_CALLBACK_MIN..=K_CALLBACK_MAX).contains(&callback_type);
        if !callback_type_ok {
            return false;
        }
        self.active[callback_type as usize]
    }

    /// `callbackAction(callback_type, message)`: whether the user asked to
    /// interrupt.
    pub fn callback_action(&mut self, callback_type: i32, message: &[u8]) -> bool {
        if !self.callback_active(callback_type) {
            return false;
        }
        if self.data_out_indeterminate {
            crate::cxx::ub::note("H47: the user callback receives indeterminate output members (a Highs object on the stack in HighsIis::compute)");
        }
        let f = self.user_callback.clone().expect("user_callback");
        f(callback_type, message, &self.data_out, &mut self.data_in);
        self.data_in.user_interrupt
    }
}
