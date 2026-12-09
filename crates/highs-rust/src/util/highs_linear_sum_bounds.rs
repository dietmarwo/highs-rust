//! Port of `highs/util/HighsLinearSumBounds.h` and `.cpp`: activity bounds of
//! linear sums (rows) in presolve, with counts of infinite contributions.
//!
//! The original keeps raw pointers to presolve's bound arrays
//! (`setBoundArrays`). Rust cannot hold those borrows across presolve's
//! mutations, so every method that reads bounds takes a [`BoundArrays`]
//! view instead. The arithmetic is unchanged.

use crate::cxx;
use crate::lp_data::hconst::K_HIGHS_INF;
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_int::HighsInt;

/// The six arrays passed to `setBoundArrays`.
#[derive(Clone, Copy)]
pub struct BoundArrays<'a> {
    pub var_lower: &'a [f64],
    pub var_upper: &'a [f64],
    pub impl_var_lower: &'a [f64],
    pub impl_var_upper: &'a [f64],
    pub impl_var_lower_source: &'a [HighsInt],
    pub impl_var_upper_source: &'a [HighsInt],
}

#[derive(Clone, Debug, Default)]
pub struct HighsLinearSumBounds {
    pub sum_lower_orig: Vec<HighsCDouble>,
    pub sum_upper_orig: Vec<HighsCDouble>,
    pub num_inf_sum_lower_orig: Vec<HighsInt>,
    pub num_inf_sum_upper_orig: Vec<HighsInt>,
    pub sum_lower: Vec<HighsCDouble>,
    pub sum_upper: Vec<HighsCDouble>,
    pub num_inf_sum_lower: Vec<HighsInt>,
    pub num_inf_sum_upper: Vec<HighsInt>,
}

#[derive(Clone, Copy)]
enum Which {
    LowerOrig,
    UpperOrig,
    Lower,
    Upper,
}

/// `update(numInfs, activity, direction, bound, coefficient)`.
#[inline]
fn update_dir(num_infs: &mut HighsInt, activity: &mut HighsCDouble, direction: HighsInt, bound: f64, coefficient: f64) {
    if bound.abs() != K_HIGHS_INF {
        *activity += HighsCDouble::new(bound) * (direction as f64) * coefficient;
    } else {
        *num_infs += direction;
    }
}

/// `update(numInfs, activity, oldBound, newBound, coefficient)`.
#[inline]
fn update_change(num_infs: &mut HighsInt, activity: &mut HighsCDouble, old_bound: f64, new_bound: f64, coefficient: f64) {
    if old_bound == new_bound {
        return;
    }
    update_dir(num_infs, activity, -1, old_bound, coefficient);
    update_dir(num_infs, activity, 1, new_bound, coefficient);
}

/// `residual(numInfs, activity, varBound, coefficient, boundVar, ...)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn residual(
    num_infs: &mut HighsInt,
    activity: &mut HighsCDouble,
    var_bound: f64,
    coefficient: f64,
    bound_var: HighsInt,
    bound_var_coefficient: f64,
    old_bound_var_bound: f64,
    new_bound_var_bound: f64,
) {
    update_dir(num_infs, activity, -1, var_bound, coefficient);
    if bound_var != -1 {
        update_change(num_infs, activity, old_bound_var_bound, new_bound_var_bound, bound_var_coefficient);
    }
}

impl HighsLinearSumBounds {
    pub fn set_num_sums(&mut self, num_sums: HighsInt) {
        let n = num_sums as usize;
        self.num_inf_sum_lower.resize(n, 0);
        self.num_inf_sum_upper.resize(n, 0);
        self.sum_lower.resize(n, HighsCDouble::default());
        self.sum_upper.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower_orig.resize(n, 0);
        self.num_inf_sum_upper_orig.resize(n, 0);
        self.sum_lower_orig.resize(n, HighsCDouble::default());
        self.sum_upper_orig.resize(n, HighsCDouble::default());
    }

    pub fn sum_scaled(&mut self, sum: HighsInt, scale: f64) {
        let s = sum as usize;
        self.sum_lower_orig[s] *= scale;
        self.sum_upper_orig[s] *= scale;
        self.sum_lower[s] *= scale;
        self.sum_upper[s] *= scale;
        if scale < 0.0 {
            std::mem::swap(&mut self.sum_lower[s], &mut self.sum_upper[s]);
            std::mem::swap(&mut self.sum_lower_orig[s], &mut self.sum_upper_orig[s]);
            let (a, b) = (self.num_inf_sum_lower[s], self.num_inf_sum_upper[s]);
            self.num_inf_sum_lower[s] = b;
            self.num_inf_sum_upper[s] = a;
            let (a, b) = (self.num_inf_sum_lower_orig[s], self.num_inf_sum_upper_orig[s]);
            self.num_inf_sum_lower_orig[s] = b;
            self.num_inf_sum_upper_orig[s] = a;
        }
    }

    fn update_in(&mut self, w: Which, sum: HighsInt, direction: HighsInt, bound: f64, coefficient: f64) {
        let s = sum as usize;
        let (n, a) = match w {
            Which::LowerOrig => (&mut self.num_inf_sum_lower_orig[s], &mut self.sum_lower_orig[s]),
            Which::UpperOrig => (&mut self.num_inf_sum_upper_orig[s], &mut self.sum_upper_orig[s]),
            Which::Lower => (&mut self.num_inf_sum_lower[s], &mut self.sum_lower[s]),
            Which::Upper => (&mut self.num_inf_sum_upper[s], &mut self.sum_upper[s]),
        };
        update_dir(n, a, direction, bound, coefficient);
    }

    fn handle_var_upper(&mut self, sum: HighsInt, coefficient: f64, my_var_upper: f64, direction: HighsInt) {
        let w = if coefficient > 0.0 { Which::UpperOrig } else { Which::LowerOrig };
        self.update_in(w, sum, direction, my_var_upper, coefficient);
    }

    fn handle_var_lower(&mut self, sum: HighsInt, coefficient: f64, my_var_lower: f64, direction: HighsInt) {
        let w = if coefficient > 0.0 { Which::LowerOrig } else { Which::UpperOrig };
        self.update_in(w, sum, direction, my_var_lower, coefficient);
    }

    fn handle_impl_var_upper(&mut self, sum: HighsInt, coefficient: f64, my_impl_var_upper: f64, direction: HighsInt) {
        let w = if coefficient > 0.0 { Which::Upper } else { Which::Lower };
        self.update_in(w, sum, direction, my_impl_var_upper, coefficient);
    }

    fn handle_impl_var_lower(&mut self, sum: HighsInt, coefficient: f64, my_impl_var_lower: f64, direction: HighsInt) {
        let w = if coefficient > 0.0 { Which::Lower } else { Which::Upper };
        self.update_in(w, sum, direction, my_impl_var_lower, coefficient);
    }

    pub fn add(&mut self, b: &BoundArrays, sum: HighsInt, var: HighsInt, coefficient: f64) {
        let v = var as usize;
        self.handle_var_upper(sum, coefficient, b.var_upper[v], 1);
        self.handle_var_lower(sum, coefficient, b.var_lower[v], 1);
        let u = self.get_impl_var_upper(b, sum, var);
        self.handle_impl_var_upper(sum, coefficient, u, 1);
        let l = self.get_impl_var_lower(b, sum, var);
        self.handle_impl_var_lower(sum, coefficient, l, 1);
    }

    pub fn remove(&mut self, b: &BoundArrays, sum: HighsInt, var: HighsInt, coefficient: f64) {
        let v = var as usize;
        self.handle_var_upper(sum, coefficient, b.var_upper[v], -1);
        self.handle_var_lower(sum, coefficient, b.var_lower[v], -1);
        let u = self.get_impl_var_upper(b, sum, var);
        self.handle_impl_var_upper(sum, coefficient, u, -1);
        let l = self.get_impl_var_lower(b, sum, var);
        self.handle_impl_var_lower(sum, coefficient, l, -1);
    }

    pub fn updated_var_upper(&mut self, b: &BoundArrays, sum: HighsInt, var: HighsInt, coefficient: f64, old_var_upper: f64) {
        let v = var as usize;
        self.handle_var_upper(sum, coefficient, old_var_upper, -1);
        self.handle_var_upper(sum, coefficient, b.var_upper[v], 1);
        self.updated_impl_var_upper_full(b, sum, var, coefficient, old_var_upper, b.impl_var_upper[v], b.impl_var_upper_source[v]);
    }

    pub fn updated_var_lower(&mut self, b: &BoundArrays, sum: HighsInt, var: HighsInt, coefficient: f64, old_var_lower: f64) {
        let v = var as usize;
        self.handle_var_lower(sum, coefficient, old_var_lower, -1);
        self.handle_var_lower(sum, coefficient, b.var_lower[v], 1);
        self.updated_impl_var_lower_full(b, sum, var, coefficient, old_var_lower, b.impl_var_lower[v], b.impl_var_lower_source[v]);
    }

    pub fn updated_impl_var_upper(
        &mut self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        old_impl_var_upper: f64,
        old_impl_var_upper_source: HighsInt,
    ) {
        let vu = b.var_upper[var as usize];
        self.updated_impl_var_upper_full(b, sum, var, coefficient, vu, old_impl_var_upper, old_impl_var_upper_source);
    }

    pub fn updated_impl_var_lower(
        &mut self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        old_impl_var_lower: f64,
        old_impl_var_lower_source: HighsInt,
    ) {
        let vl = b.var_lower[var as usize];
        self.updated_impl_var_lower_full(b, sum, var, coefficient, vl, old_impl_var_lower, old_impl_var_lower_source);
    }

    #[allow(clippy::too_many_arguments)]
    fn updated_impl_var_upper_full(
        &mut self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        old_var_upper: f64,
        old_impl_var_upper: f64,
        old_impl_var_upper_source: HighsInt,
    ) {
        let old_v_upper = Self::impl_var_upper(sum, old_var_upper, old_impl_var_upper, old_impl_var_upper_source);
        let v_upper = self.get_impl_var_upper(b, sum, var);
        if v_upper == old_v_upper {
            return;
        }
        self.handle_impl_var_upper(sum, coefficient, old_v_upper, -1);
        self.handle_impl_var_upper(sum, coefficient, v_upper, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn updated_impl_var_lower_full(
        &mut self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        old_var_lower: f64,
        old_impl_var_lower: f64,
        old_impl_var_lower_source: HighsInt,
    ) {
        let old_v_lower = Self::impl_var_lower(sum, old_var_lower, old_impl_var_lower, old_impl_var_lower_source);
        let v_lower = self.get_impl_var_lower(b, sum, var);
        if v_lower == old_v_lower {
            return;
        }
        self.handle_impl_var_lower(sum, coefficient, old_v_lower, -1);
        self.handle_impl_var_lower(sum, coefficient, v_lower, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_residual_sum_lower(
        &self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        bound_var: HighsInt,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let s = sum as usize;
        let mut activity = self.sum_lower[s];
        let mut num_infs = self.num_inf_sum_lower[s];
        let vb = if coefficient > 0.0 { self.get_impl_var_lower(b, sum, var) } else { self.get_impl_var_upper(b, sum, var) };
        let old_bvb = if bound_var != -1 {
            if bound_var_coefficient > 0.0 {
                self.get_impl_var_lower(b, sum, bound_var)
            } else {
                self.get_impl_var_upper(b, sum, bound_var)
            }
        } else {
            K_HIGHS_INF
        };
        residual(&mut num_infs, &mut activity, vb, coefficient, bound_var, bound_var_coefficient, old_bvb, bound_var_value);
        if num_infs == 0 {
            activity.to_f64()
        } else {
            -K_HIGHS_INF
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_residual_sum_upper(
        &self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        bound_var: HighsInt,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let s = sum as usize;
        let mut activity = self.sum_upper[s];
        let mut num_infs = self.num_inf_sum_upper[s];
        let vb = if coefficient < 0.0 { self.get_impl_var_lower(b, sum, var) } else { self.get_impl_var_upper(b, sum, var) };
        let old_bvb = if bound_var != -1 {
            if bound_var_coefficient < 0.0 {
                self.get_impl_var_lower(b, sum, bound_var)
            } else {
                self.get_impl_var_upper(b, sum, bound_var)
            }
        } else {
            K_HIGHS_INF
        };
        residual(&mut num_infs, &mut activity, vb, coefficient, bound_var, bound_var_coefficient, old_bvb, bound_var_value);
        if num_infs == 0 {
            activity.to_f64()
        } else {
            K_HIGHS_INF
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_residual_sum_lower_orig(
        &self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        bound_var: HighsInt,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let s = sum as usize;
        let mut activity = self.sum_lower_orig[s];
        let mut num_infs = self.num_inf_sum_lower_orig[s];
        let vb = if coefficient > 0.0 { b.var_lower[var as usize] } else { b.var_upper[var as usize] };
        let old_bvb = if bound_var != -1 {
            if bound_var_coefficient > 0.0 {
                b.var_lower[bound_var as usize]
            } else {
                b.var_upper[bound_var as usize]
            }
        } else {
            K_HIGHS_INF
        };
        residual(&mut num_infs, &mut activity, vb, coefficient, bound_var, bound_var_coefficient, old_bvb, bound_var_value);
        if num_infs == 0 {
            activity.to_f64()
        } else {
            -K_HIGHS_INF
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_residual_sum_upper_orig(
        &self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        coefficient: f64,
        bound_var: HighsInt,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let s = sum as usize;
        let mut activity = self.sum_upper_orig[s];
        let mut num_infs = self.num_inf_sum_upper_orig[s];
        let vb = if coefficient < 0.0 { b.var_lower[var as usize] } else { b.var_upper[var as usize] };
        let old_bvb = if bound_var != -1 {
            if bound_var_coefficient < 0.0 {
                b.var_lower[bound_var as usize]
            } else {
                b.var_upper[bound_var as usize]
            }
        } else {
            K_HIGHS_INF
        };
        residual(&mut num_infs, &mut activity, vb, coefficient, bound_var, bound_var_coefficient, old_bvb, bound_var_value);
        if num_infs == 0 {
            activity.to_f64()
        } else {
            K_HIGHS_INF
        }
    }

    /// `getSumLowerOrig<T>(sum, offset)` with a double or `HighsCDouble`
    /// offset.
    pub fn get_sum_lower_orig<O: Into<HighsCDouble>>(&self, sum: HighsInt, offset: O) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_lower_orig[s] == 0 {
            (self.sum_lower_orig[s] + offset.into()).to_f64()
        } else {
            -K_HIGHS_INF
        }
    }

    pub fn get_sum_upper_orig<O: Into<HighsCDouble>>(&self, sum: HighsInt, offset: O) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_upper_orig[s] == 0 {
            (self.sum_upper_orig[s] + offset.into()).to_f64()
        } else {
            K_HIGHS_INF
        }
    }

    pub fn get_sum_lower<O: Into<HighsCDouble>>(&self, sum: HighsInt, offset: O) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_lower[s] == 0 {
            (self.sum_lower[s] + offset.into()).to_f64()
        } else {
            -K_HIGHS_INF
        }
    }

    pub fn get_sum_upper<O: Into<HighsCDouble>>(&self, sum: HighsInt, offset: O) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_upper[s] == 0 {
            (self.sum_upper[s] + offset.into()).to_f64()
        } else {
            K_HIGHS_INF
        }
    }

    pub fn get_num_inf_sum_lower(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_lower[sum as usize]
    }
    pub fn get_num_inf_sum_upper(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_upper[sum as usize]
    }
    pub fn get_num_inf_sum_lower_orig(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_lower_orig[sum as usize]
    }
    pub fn get_num_inf_sum_upper_orig(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_upper_orig[sum as usize]
    }

    pub fn shrink(&mut self, new_indices: &[HighsInt], new_size: HighsInt) {
        for (i, &ni) in new_indices.iter().enumerate() {
            if ni != -1 {
                let n = ni as usize;
                self.sum_lower[n] = self.sum_lower[i];
                self.sum_upper[n] = self.sum_upper[i];
                self.num_inf_sum_lower[n] = self.num_inf_sum_lower[i];
                self.num_inf_sum_upper[n] = self.num_inf_sum_upper[i];
                self.sum_lower_orig[n] = self.sum_lower_orig[i];
                self.sum_upper_orig[n] = self.sum_upper_orig[i];
                self.num_inf_sum_lower_orig[n] = self.num_inf_sum_lower_orig[i];
                self.num_inf_sum_upper_orig[n] = self.num_inf_sum_upper_orig[i];
            }
        }
        let n = new_size as usize;
        self.sum_lower.resize(n, HighsCDouble::default());
        self.sum_upper.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower.resize(n, 0);
        self.num_inf_sum_upper.resize(n, 0);
        self.sum_lower_orig.resize(n, HighsCDouble::default());
        self.sum_upper_orig.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower_orig.resize(n, 0);
        self.num_inf_sum_upper_orig.resize(n, 0);
    }

    pub fn get_impl_var_upper(&self, b: &BoundArrays, sum: HighsInt, var: HighsInt) -> f64 {
        let v = var as usize;
        Self::impl_var_upper(sum, b.var_upper[v], b.impl_var_upper[v], b.impl_var_upper_source[v])
    }

    pub fn get_impl_var_lower(&self, b: &BoundArrays, sum: HighsInt, var: HighsInt) -> f64 {
        let v = var as usize;
        Self::impl_var_lower(sum, b.var_lower[v], b.impl_var_lower[v], b.impl_var_lower_source[v])
    }

    fn impl_var_upper(sum: HighsInt, my_var_upper: f64, my_impl_var_upper: f64, my_impl_var_upper_source: HighsInt) -> f64 {
        if my_impl_var_upper_source == sum {
            my_var_upper
        } else {
            cxx::min(my_impl_var_upper, my_var_upper)
        }
    }

    fn impl_var_lower(sum: HighsInt, my_var_lower: f64, my_impl_var_lower: f64, my_impl_var_lower_source: HighsInt) -> f64 {
        if my_impl_var_lower_source == sum {
            my_var_lower
        } else {
            cxx::max(my_impl_var_lower, my_var_lower)
        }
    }

    pub fn impl_bnds_valid_after_coef_change(
        &mut self,
        b: &BoundArrays,
        sum: HighsInt,
        var: HighsInt,
        old_coef: f64,
        new_coef: f64,
    ) -> bool {
        let s = sum as usize;
        let old_num_inf_lower = self.num_inf_sum_lower[s];
        let old_sum_lower = self.sum_lower[s];
        let old_num_inf_upper = self.num_inf_sum_upper[s];
        let old_sum_upper = self.sum_upper[s];
        if old_coef != 0.0 {
            self.remove(b, sum, var, old_coef);
        }
        if new_coef != 0.0 {
            self.add(b, sum, var, new_coef);
        }
        self.num_inf_sum_lower[s] <= old_num_inf_lower
            && self.sum_lower[s] >= old_sum_lower
            && self.num_inf_sum_upper[s] <= old_num_inf_upper
            && self.sum_upper[s] <= old_sum_upper
    }
}
