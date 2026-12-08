//! Port of the data structs of `highs/lp_data/HStruct.h` that the LP and
//! model layers hold: `HighsScale`, `HighsLpMods`, `HighsNameHash` and
//! `HessianOracle`.
//!
//! Their methods beyond `clear` (name-hash forming, semi-variable mods,
//! Hessian oracle calls) are ported with the layers that use them.

use std::collections::HashMap;
use std::rc::Rc;

use crate::lp_data::hconst::HighsVarType;
use crate::util::highs_int::HighsInt;

/// `HighsScale`. The original leaves the scalars uninitialised until
/// `HighsLp::clearScale()` sets them; every `HighsLp` constructor calls it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsScale {
    pub strategy: HighsInt,
    pub has_scaling: bool,
    pub num_col: HighsInt,
    pub num_row: HighsInt,
    pub cost: f64,
    pub col: Vec<f64>,
    pub row: Vec<f64>,
}

/// `HighsLpMods`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsLpMods {
    pub save_non_semi_variable_index: Vec<HighsInt>,
    pub save_inconsistent_semi_variable_index: Vec<HighsInt>,
    pub save_inconsistent_semi_variable_lower_bound_value: Vec<f64>,
    pub save_inconsistent_semi_variable_upper_bound_value: Vec<f64>,
    pub save_inconsistent_semi_variable_type: Vec<HighsVarType>,
    pub save_relaxed_semi_variable_lower_bound_index: Vec<HighsInt>,
    pub save_relaxed_semi_variable_lower_bound_value: Vec<f64>,
    pub save_tightened_semi_variable_upper_bound_index: Vec<HighsInt>,
    pub save_tightened_semi_variable_upper_bound_value: Vec<f64>,
    pub save_inf_cost_variable_index: Vec<HighsInt>,
    pub save_inf_cost_variable_cost: Vec<f64>,
    pub save_inf_cost_variable_lower: Vec<f64>,
    pub save_inf_cost_variable_upper: Vec<f64>,
}

impl HighsLpMods {
    /// `clear()`.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// `isClear()`. As in the original, the four `save_inf_cost_*` vectors
    /// are not consulted.
    pub fn is_clear(&self) -> bool {
        self.save_non_semi_variable_index.is_empty()
            && self.save_inconsistent_semi_variable_index.is_empty()
            && self.save_inconsistent_semi_variable_lower_bound_value.is_empty()
            && self.save_inconsistent_semi_variable_upper_bound_value.is_empty()
            && self.save_inconsistent_semi_variable_type.is_empty()
            && self.save_relaxed_semi_variable_lower_bound_index.is_empty()
            && self.save_relaxed_semi_variable_lower_bound_value.is_empty()
            && self.save_tightened_semi_variable_upper_bound_index.is_empty()
            && self.save_tightened_semi_variable_upper_bound_value.is_empty()
    }
}

/// `HighsNameHash`: `std::unordered_map<std::string, int>`. Only lookups and
/// the size are observable, so a `HashMap` is equivalent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsNameHash {
    pub name2index: HashMap<Vec<u8>, i32>,
}

impl HighsNameHash {
    /// `size()`.
    pub fn size(&self) -> usize {
        self.name2index.len()
    }
    /// `clear()`.
    pub fn clear(&mut self) {
        self.name2index.clear();
    }

    /// `emplace(name, index)` with the duplicate count: a name seen `k > 1`
    /// times maps to `1 - k`. Returns whether the name was there already.
    fn emplace_counting(&mut self, name: &[u8], index: i32) -> bool {
        match self.name2index.get_mut(name) {
            Some(v) => {
                if *v >= 0 {
                    *v = -1;
                } else {
                    *v -= 1;
                }
                true
            }
            None => {
                self.name2index.insert(name.to_vec(), index);
                false
            }
        }
    }

    /// `form(names)`.
    pub fn form(&mut self, names: &[Vec<u8>]) {
        self.clear();
        for (index, name) in names.iter().enumerate() {
            self.emplace_counting(name, index as i32);
        }
    }

    /// `hasDuplicate(names)`: leaves the hash empty.
    pub fn has_duplicate(&mut self, names: &[Vec<u8>]) -> bool {
        self.clear();
        let mut has_duplicate = false;
        for (index, name) in names.iter().enumerate() {
            has_duplicate = self.name2index.contains_key(name.as_slice());
            if has_duplicate {
                break;
            }
            self.name2index.insert(name.clone(), index as i32);
        }
        self.clear();
        has_duplicate
    }

    /// `addName(index, name)`: only into a hash that is in use.
    pub fn add_name(&mut self, index: HighsInt, name: &[u8]) {
        if self.size() == 0 {
            return;
        }
        self.add_name_finds_duplicate(index, name);
    }

    /// `addNameFindsDuplicate(index, name)`.
    pub fn add_name_finds_duplicate(&mut self, index: HighsInt, name: &[u8]) -> bool {
        self.emplace_counting(name, index as i32)
    }

    /// `updateFindsDuplicate(index, old_name, new_name)`. A duplicated old
    /// name has its count raised by one; at the last duplicate this leaves
    /// 0, which reads as index 0, as in the original.
    pub fn update_finds_duplicate(&mut self, index: HighsInt, old_name: &[u8], new_name: &[u8]) -> bool {
        if let Some(v) = self.name2index.get_mut(old_name) {
            if *v < 0 {
                *v += 1;
            } else {
                self.name2index.remove(old_name);
            }
        }
        self.add_name_finds_duplicate(index, new_name)
    }

    /// `ok(names)`: the hash records each name of `names` with its index or
    /// its duplicate count.
    pub fn ok(&self, names: &[Vec<u8>]) -> bool {
        let unique: std::collections::HashSet<&[u8]> = names.iter().map(|n| n.as_slice()).collect();
        for unique_name in unique {
            let Some(&found) = self.name2index.get(unique_name) else { return false };
            let count = names.iter().filter(|n| n.as_slice() == unique_name).count() as i64;
            if (count == 1 && found < 0) || (count > 1 && count != 1 - found as i64) {
                return false;
            }
        }
        true
    }
}

/// The pointer arguments of a Hessian oracle call, `None` for `nullptr`.
/// The original passes bare pointers; here each buffer is a slice over the
/// whole buffer the caller provides (a single value for an index or an
/// entry).
pub struct HessianOracleArgs<'a> {
    /// `x_num_entries`: the number of indexed entries of a sparse product.
    pub x_num_entries: Option<HighsInt>,
    /// `x_index`: the indices of a sparse product, or the column (entry and
    /// column calls).
    pub x_index: Option<&'a [HighsInt]>,
    /// `x_value`: the full-length vector to multiply.
    pub x_value: Option<&'a [f64]>,
    /// `hessian_x_num_entries`: where a column call stores its length.
    pub hessian_x_num_entries: Option<&'a mut HighsInt>,
    /// `hessian_x_index`: the row of an entry call (an input), or where a
    /// column call stores its indices.
    pub hessian_x_index: Option<&'a mut [HighsInt]>,
    /// `hessian_x_value`: where the result goes.
    pub hessian_x_value: Option<&'a mut [f64]>,
}

/// `HighsHessianFunctionType`: `std::function<HighsInt(call_type,
/// x_num_entries, x_index, x_value, hessian_x_num_entries, hessian_x_index,
/// hessian_x_value, data)>`. The `void* data` argument becomes the closure's
/// own state. A nonzero return means the call type is not supported.
pub type HighsHessianFunctionType = Rc<dyn Fn(HighsInt, HessianOracleArgs<'_>) -> HighsInt>;

pub const K_HESSIAN_ORACLE_CALL_TYPE_ENTRY: HighsInt = 0;
pub const K_HESSIAN_ORACLE_CALL_TYPE_COLUMN: HighsInt = 1;
pub const K_HESSIAN_ORACLE_CALL_TYPE_PRODUCT: HighsInt = 2;

/// `HessianOracle`.
#[derive(Clone)]
pub struct HessianOracle {
    pub dim_: HighsInt,
    pub multiplier_: f64,
    pub shift_: f64,
    pub call_: Option<HighsHessianFunctionType>,
}

impl Default for HessianOracle {
    fn default() -> Self {
        HessianOracle { dim_: 0, multiplier_: 1.0, shift_: 0.0, call_: None }
    }
}

impl std::fmt::Debug for HessianOracle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HessianOracle")
            .field("dim_", &self.dim_)
            .field("multiplier_", &self.multiplier_)
            .field("shift_", &self.shift_)
            .field("call_", &self.call_.is_some())
            .finish()
    }
}

impl HessianOracle {
    /// `clear()`.
    pub fn clear(&mut self) {
        self.dim_ = 0;
        self.multiplier_ = 1.0;
        self.shift_ = 0.0;
        self.call_ = None;
    }
}

impl HessianOracle {
    fn call(&self) -> &HighsHessianFunctionType {
        self.call_.as_ref().expect("Hessian oracle without a call")
    }

    /// `isValid()`.
    pub fn is_valid(&self) -> bool {
        self.has_product_call()
    }

    /// `hasProductCall()`: a product call with no entries succeeds. The
    /// original passes the same variable as `x_value` and
    /// `hessian_x_value`; here they are two copies of it.
    pub fn has_product_call(&self) -> bool {
        let Some(call) = self.call_.as_ref() else { return false };
        let index: [HighsInt; 1] = [0];
        let x_value: [f64; 1] = [0.0];
        let mut value: [f64; 1] = [0.0];
        call(
            K_HESSIAN_ORACLE_CALL_TYPE_PRODUCT,
            HessianOracleArgs {
                x_num_entries: Some(0),
                x_index: Some(&index),
                x_value: Some(&x_value),
                hessian_x_num_entries: None,
                hessian_x_index: None,
                hessian_x_value: Some(&mut value),
            },
        ) == 0
    }

    /// `diagonal(i)`.
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        self.entry(i, i)
    }

    /// `entry(i, j)`: from an entry call, or else from the scattered
    /// column `i`; then scaled and shifted.
    pub fn entry(&self, i: HighsInt, j: HighsInt) -> f64 {
        let mut entry = [0.0f64];
        let mut hessian_x_index: [HighsInt; 1] = [j];
        let x_index: [HighsInt; 1] = [i];
        let status = self.call()(
            K_HESSIAN_ORACLE_CALL_TYPE_ENTRY,
            HessianOracleArgs {
                x_num_entries: None,
                x_index: Some(&x_index),
                x_value: None,
                hessian_x_num_entries: None,
                hessian_x_index: Some(&mut hessian_x_index),
                hessian_x_value: Some(&mut entry),
            },
        );
        let mut entry = entry[0];
        if status != 0 {
            let mut num_entries: HighsInt = 0;
            let mut index: Vec<HighsInt> = vec![0; self.dim_ as usize];
            let mut value: Vec<f64> = vec![0.0; self.dim_ as usize];
            self.get_scattered_column(i, &mut num_entries, &mut index, &mut value);
            entry = value[j as usize];
        }
        entry *= self.multiplier_;
        if i == j {
            entry += self.shift_;
        }
        entry
    }

    /// `getPackedColumn(col, col_num_entries, col_index, col_value)`: from a
    /// column call, or else from the product with the unit vector, packed;
    /// then scaled and shifted. In the fallback the product is already
    /// scaled and shifted, and is scaled and shifted again, as in the
    /// original.
    pub fn get_packed_column(
        &self,
        col: HighsInt,
        col_num_entries: &mut HighsInt,
        col_index: &mut [HighsInt],
        col_value: &mut [f64],
    ) {
        let x_index: [HighsInt; 1] = [col];
        let status = self.call()(
            K_HESSIAN_ORACLE_CALL_TYPE_COLUMN,
            HessianOracleArgs {
                x_num_entries: None,
                x_index: Some(&x_index),
                x_value: None,
                hessian_x_num_entries: Some(col_num_entries),
                hessian_x_index: Some(&mut *col_index),
                hessian_x_value: Some(&mut *col_value),
            },
        );
        if status != 0 {
            let mut x_value: Vec<f64> = vec![0.0; self.dim_ as usize];
            x_value[col as usize] = 1.0;
            self.product_sparse(1, Some(&x_index), &x_value, col_value);
            *col_num_entries = 0;
            for i_row in 0..self.dim_ {
                if col_value[i_row as usize] == 0.0 {
                    continue;
                }
                let n = *col_num_entries as usize;
                col_value[n] = col_value[i_row as usize];
                col_index[n] = i_row;
                *col_num_entries += 1;
            }
        }
        if self.multiplier_ != 1.0 {
            for i_x in 0..*col_num_entries as usize {
                col_value[i_x] *= self.multiplier_;
            }
        }
        if self.shift_ != 0.0 {
            let mut found = false;
            for i_x in 0..*col_num_entries as usize {
                if col_index[i_x] == col {
                    col_value[i_x] += self.shift_;
                    found = true;
                    break;
                }
            }
            if !found {
                let n = *col_num_entries as usize;
                col_index[n] = col;
                col_value[n] = self.shift_;
                *col_num_entries += 1;
            }
        }
    }

    /// `getScatteredColumn(col, col_num_entries, col_index, col_value)`.
    pub fn get_scattered_column(
        &self,
        col: HighsInt,
        col_num_entries: &mut HighsInt,
        col_index: &mut [HighsInt],
        col_value: &mut [f64],
    ) {
        self.get_packed_column(col, col_num_entries, col_index, col_value);
        let n = *col_num_entries as usize;
        let mut col_packed = vec![0.0; n];
        for i_el in 0..n {
            col_packed[i_el] = col_value[i_el];
            col_value[i_el] = 0.0;
        }
        for i_el in 0..n {
            col_value[col_index[i_el] as usize] = col_packed[i_el];
        }
    }

    /// `product(x_value, hessian_x_value)`: the dense product, scaled and
    /// shifted.
    pub fn product_dense(&self, x_value: &[f64], hessian_x_value: &mut [f64]) {
        self.call()(
            K_HESSIAN_ORACLE_CALL_TYPE_PRODUCT,
            HessianOracleArgs {
                x_num_entries: None,
                x_index: None,
                x_value: Some(x_value),
                hessian_x_num_entries: None,
                hessian_x_index: None,
                hessian_x_value: Some(&mut *hessian_x_value),
            },
        );
        self.scale_and_shift(None, None, x_value, hessian_x_value);
    }

    /// `product(x_num_entries, x_index, x_value, hessian_x_value)`: sparse
    /// if there is an index, dense otherwise; nothing for no entries.
    pub fn product_sparse(
        &self,
        x_num_entries: HighsInt,
        x_index: Option<&[HighsInt]>,
        x_value: &[f64],
        hessian_x_value: &mut [f64],
    ) {
        if x_num_entries == 0 {
            return;
        }
        match x_index {
            Some(index) => {
                self.call()(
                    K_HESSIAN_ORACLE_CALL_TYPE_PRODUCT,
                    HessianOracleArgs {
                        x_num_entries: Some(x_num_entries),
                        x_index: Some(index),
                        x_value: Some(x_value),
                        hessian_x_num_entries: None,
                        hessian_x_index: None,
                        hessian_x_value: Some(&mut *hessian_x_value),
                    },
                );
                self.scale_and_shift(Some(x_num_entries), Some(index), x_value, hessian_x_value);
            }
            None => self.product_dense(x_value, hessian_x_value),
        }
    }

    /// `scaleAndShift(x_num_entries, x_index, x_value, hessian_x_value)`.
    pub fn scale_and_shift(
        &self,
        x_num_entries: Option<HighsInt>,
        x_index: Option<&[HighsInt]>,
        x_value: &[f64],
        hessian_x_value: &mut [f64],
    ) {
        if self.multiplier_ != 1.0 {
            for i_row in 0..self.dim_ as usize {
                hessian_x_value[i_row] *= self.multiplier_;
            }
        }
        if self.shift_ != 0.0 {
            match x_index {
                Some(index) => {
                    for i_x in 0..x_num_entries.unwrap_or(0) as usize {
                        let i_row = index[i_x] as usize;
                        hessian_x_value[i_row] += self.shift_ * x_value[i_row];
                    }
                }
                None => {
                    for i_row in 0..self.dim_ as usize {
                        hessian_x_value[i_row] += self.shift_ * x_value[i_row];
                    }
                }
            }
        }
    }
}

// ------------------------------------------- data structures (Phase 5) --
//
// The structs of HStruct.h whose methods are defined elsewhere: HighsSolution,
// HighsBasis and HighsObjectiveSolution in HighsSolution.cpp (stage 5d),
// HighsUserScaleData in HighsLpUtils.cpp (5c), RefactorInfo with the
// factorisation, HighsSimplexStats with the simplex, HighsPresolveLog with
// presolve, HighsLinearObjective, HighsIllConditioning and HighsProfiling
// with the Highs class. Fields without an initialiser in the original are
// zero here.

use crate::lp_data::hconst::HighsBasisStatus;

/// `HighsSolution`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsSolution {
    pub value_valid: bool,
    pub dual_valid: bool,
    pub col_value: Vec<f64>,
    pub col_dual: Vec<f64>,
    pub row_value: Vec<f64>,
    pub row_dual: Vec<f64>,
}

/// `HighsObjectiveSolution`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsObjectiveSolution {
    pub objective: f64,
    pub col_value: Vec<f64>,
}

/// `RefactorInfo`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RefactorInfo {
    pub use_: bool,
    pub pivot_row: Vec<HighsInt>,
    pub pivot_var: Vec<HighsInt>,
    pub pivot_type: Vec<i8>,
    pub build_synthetic_tick: f64,
}

/// `HotStart`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HotStart {
    pub valid: bool,
    pub refactor_info: RefactorInfo,
    pub nonbasic_move: Vec<i8>,
}

/// `HighsBasis`.
#[derive(Clone, Debug, PartialEq)]
pub struct HighsBasis {
    pub valid: bool,
    pub alien: bool,
    pub useful: bool,
    pub was_alien: bool,
    pub debug_id: HighsInt,
    pub debug_update_count: HighsInt,
    pub debug_origin_name: Vec<u8>,
    pub col_status: Vec<HighsBasisStatus>,
    pub row_status: Vec<HighsBasisStatus>,
}

impl HighsObjectiveSolution {
    /// `HighsObjectiveSolution::clear()`: the objective is kept.
    pub fn clear(&mut self) {
        self.col_value.clear();
    }
}

impl HighsSolution {
    /// `HighsSolution::hasUndefined()`: a column value is `kHighsUndefined`.
    pub fn has_undefined(&self) -> bool {
        self.col_value.iter().any(|&v| v == crate::lp_data::hconst::K_HIGHS_UNDEFINED)
    }

    /// `HighsSolution::invalidate()`.
    pub fn invalidate(&mut self) {
        self.value_valid = false;
        self.dual_valid = false;
    }

    /// `HighsSolution::clear()`.
    pub fn clear(&mut self) {
        self.invalidate();
        self.col_value.clear();
        self.row_value.clear();
        self.col_dual.clear();
        self.row_dual.clear();
    }
}

impl HighsBasis {
    /// `HighsBasis::invalidate()`.
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.alien = true;
        self.useful = false;
        self.was_alien = true;
        self.debug_id = -1;
        self.debug_update_count = -1;
        self.debug_origin_name = b"None".to_vec();
    }

    /// `HighsBasis::clear()`.
    pub fn clear(&mut self) {
        self.invalidate();
        self.row_status.clear();
        self.col_status.clear();
    }
}

impl Default for HighsBasis {
    fn default() -> Self {
        HighsBasis {
            valid: false,
            alien: true,
            useful: false,
            was_alien: true,
            debug_id: -1,
            debug_update_count: -1,
            debug_origin_name: b"None".to_vec(),
            col_status: Vec::new(),
            row_status: Vec::new(),
        }
    }
}

/// `HighsPresolveRuleLog`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsPresolveRuleLog {
    pub call: HighsInt,
    pub col_removed: HighsInt,
    pub row_removed: HighsInt,
}

/// `HighsPresolveLog`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsPresolveLog {
    pub rule: Vec<HighsPresolveRuleLog>,
}

/// `HighsIllConditioningRecord`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsIllConditioningRecord {
    pub index: HighsInt,
    pub multiplier: f64,
}

/// `HighsIllConditioning`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsIllConditioning {
    pub record: Vec<HighsIllConditioningRecord>,
}

/// `HighsLinearObjective`.
#[derive(Clone, Debug, PartialEq)]
pub struct HighsLinearObjective {
    pub weight: f64,
    pub offset: f64,
    pub coefficients: Vec<f64>,
    pub abs_tolerance: f64,
    pub rel_tolerance: f64,
    pub priority: HighsInt,
}

impl Default for HighsLinearObjective {
    fn default() -> Self {
        HighsLinearObjective {
            weight: 0.0,
            offset: 0.0,
            coefficients: Vec::new(),
            abs_tolerance: -1.0,
            rel_tolerance: -1.0,
            priority: 0,
        }
    }
}

/// `HighsProfilingRecord`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsProfilingRecord {
    pub num_call: Vec<HighsInt>,
    pub run_time: Vec<f64>,
    pub start_time: Vec<f64>,
}

/// `HighsProfiling`: the profiling clocks of the solvers, per thread. Its
/// methods are in `HighsInterface.cpp` (`lp_data::highs_interface`); stage
/// 7f ports those that the LP solver object uses. `timer` is the shared
/// handle of the original's pointer.
#[derive(Clone)]
pub struct HighsProfiling {
    pub timer: Option<std::rc::Rc<std::cell::RefCell<crate::util::highs_timer::HighsTimer>>>,
    pub multi_threaded: bool,
    pub model_name_: Vec<u8>,
    pub sub_solver_: bool,
    pub mip_: bool,
    pub num_profiling_clock_: HighsInt,
    pub name: Vec<Vec<u8>>,
    pub submip: Vec<crate::util::highs_type::HighsBool>,
    pub record: Vec<HighsProfilingRecord>,
    pub submip_record: Vec<HighsProfilingRecord>,
    pub initialized: bool,
}

impl Default for HighsProfiling {
    /// The original's member initialisers.
    fn default() -> Self {
        HighsProfiling {
            timer: None,
            multi_threaded: true,
            model_name_: Vec::new(),
            sub_solver_: false,
            mip_: false,
            num_profiling_clock_: -1,
            name: Vec::new(),
            submip: Vec::new(),
            record: Vec::new(),
            submip_record: Vec::new(),
            initialized: false,
        }
    }
}

/// `HighsSimplexStats`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsSimplexStats {
    pub valid: bool,
    pub iteration_count: HighsInt,
    pub num_invert: HighsInt,
    pub last_invert_num_el: HighsInt,
    pub last_factored_basis_num_el: HighsInt,
    pub col_aq_density: f64,
    pub row_ep_density: f64,
    pub row_ap_density: f64,
    pub row_dse_density: f64,
}

/// `HighsUserScaleData`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsUserScaleData {
    pub user_objective_scale: HighsInt,
    pub user_bound_scale: HighsInt,
    pub infinite_cost: f64,
    pub infinite_bound: f64,
    pub small_matrix_value: f64,
    pub large_matrix_value: f64,
    pub num_infinite_costs: HighsInt,
    pub num_infinite_hessian_values: HighsInt,
    pub num_infinite_col_bounds: HighsInt,
    pub num_infinite_row_bounds: HighsInt,
    pub num_small_matrix_values: HighsInt,
    pub num_large_matrix_values: HighsInt,
    pub suggested_user_objective_scale: HighsInt,
    pub suggested_user_bound_scale: HighsInt,
    pub applied: bool,
}

/// `StatusString`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StatusString {
    pub full_: Vec<u8>,
    pub s2_: Vec<u8>,
}
