//! Port of `highs/lp_data/HighsCallbackStruct.h`: the C structs passed to
//! user callbacks, with the C layout (`#[repr(C)]`, checked against the
//! reference's `offsetof` and `sizeof` in the Phase 5 gate), and the C
//! function pointer types.

use crate::util::highs_int::HighsInt;
use std::os::raw::{c_char, c_int, c_void};

/// `HighsCallbackDataOut`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HighsCallbackDataOut {
    pub cbdata: *mut c_void,
    pub log_type: c_int,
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
    pub mip_solution: *mut f64,
    pub mip_solution_size: HighsInt,
    pub cutpool_num_col: HighsInt,
    pub cutpool_num_cut: HighsInt,
    pub cutpool_num_nz: HighsInt,
    pub cutpool_start: *mut HighsInt,
    pub cutpool_index: *mut HighsInt,
    pub cutpool_value: *mut f64,
    pub cutpool_lower: *mut f64,
    pub cutpool_upper: *mut f64,
    pub qp_solution: *mut f64,
    pub qp_solution_size: HighsInt,
    pub external_solution_query_origin: HighsInt,
}

/// `HighsCallbackDataIn`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HighsCallbackDataIn {
    pub user_interrupt: c_int,
    pub user_solution: *mut f64,
    pub cbdata: *mut c_void,
    pub user_has_solution: c_int,
    pub user_solution_size: HighsInt,
}

/// `HighsCCallbackType`.
pub type HighsCCallbackType =
    Option<unsafe extern "C" fn(c_int, *const c_char, *const HighsCallbackDataOut, *mut HighsCallbackDataIn, *mut c_void)>;

/// `HighsCHessianFunctionType`.
pub type HighsCHessianFunctionType = Option<
    unsafe extern "C" fn(
        HighsInt,
        *const HighsInt,
        *const HighsInt,
        *const f64,
        *mut HighsInt,
        *mut HighsInt,
        *mut f64,
        *mut c_void,
    ) -> HighsInt,
>;

/// The field offsets and sizes, for the layout check of the gate.
pub fn layout() -> String {
    macro_rules! off {
        ($s:ident, $t:ty, $f:ident) => {
            $s.push_str(&format!("{}.{}={}\n", stringify!($t), stringify!($f), std::mem::offset_of!($t, $f)));
        };
    }
    let mut s = String::new();
    s.push_str(&format!("HighsCallbackDataOut.size={}\n", std::mem::size_of::<HighsCallbackDataOut>()));
    off!(s, HighsCallbackDataOut, cbdata);
    off!(s, HighsCallbackDataOut, log_type);
    off!(s, HighsCallbackDataOut, running_time);
    off!(s, HighsCallbackDataOut, simplex_iteration_count);
    off!(s, HighsCallbackDataOut, ipm_iteration_count);
    off!(s, HighsCallbackDataOut, pdlp_iteration_count);
    off!(s, HighsCallbackDataOut, qpasm_iteration_count);
    off!(s, HighsCallbackDataOut, objective_function_value);
    off!(s, HighsCallbackDataOut, mip_node_count);
    off!(s, HighsCallbackDataOut, mip_total_lp_iterations);
    off!(s, HighsCallbackDataOut, mip_primal_bound);
    off!(s, HighsCallbackDataOut, mip_dual_bound);
    off!(s, HighsCallbackDataOut, mip_gap);
    off!(s, HighsCallbackDataOut, mip_solution);
    off!(s, HighsCallbackDataOut, mip_solution_size);
    off!(s, HighsCallbackDataOut, cutpool_num_col);
    off!(s, HighsCallbackDataOut, cutpool_num_cut);
    off!(s, HighsCallbackDataOut, cutpool_num_nz);
    off!(s, HighsCallbackDataOut, cutpool_start);
    off!(s, HighsCallbackDataOut, cutpool_index);
    off!(s, HighsCallbackDataOut, cutpool_value);
    off!(s, HighsCallbackDataOut, cutpool_lower);
    off!(s, HighsCallbackDataOut, cutpool_upper);
    off!(s, HighsCallbackDataOut, qp_solution);
    off!(s, HighsCallbackDataOut, qp_solution_size);
    off!(s, HighsCallbackDataOut, external_solution_query_origin);
    s.push_str(&format!("HighsCallbackDataIn.size={}\n", std::mem::size_of::<HighsCallbackDataIn>()));
    off!(s, HighsCallbackDataIn, user_interrupt);
    off!(s, HighsCallbackDataIn, user_solution);
    off!(s, HighsCallbackDataIn, cbdata);
    off!(s, HighsCallbackDataIn, user_has_solution);
    off!(s, HighsCallbackDataIn, user_solution_size);
    s
}
