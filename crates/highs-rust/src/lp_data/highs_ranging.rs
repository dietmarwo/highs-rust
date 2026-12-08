//! Port of `highs/lp_data/HighsRanging.{h,cpp}`: the ranging records, their
//! invalidation, `getRangingData` (on the simplex solver's state, ported
//! with it in stage 7f) and the ranging file.
//!
//! LP-IP-craft API: public (PLAN.md §10).

use crate::cxx::printf::{format_bytes, stdout_write, Arg};
use crate::cxx::{max, min, ub};
use crate::io::highs_io::{highs_double_to_string, highs_log_user, LogStream};
use crate::lp_data::hconst::{HighsLogType, HighsModelStatus, ObjSense, K_HIGHS_INF, K_RANGING_VALUE_TO_STRING_TOLERANCE, K_SOLUTION_STYLE_PRETTY};
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::hekk::HEkk;
use crate::util::hvector::HVector;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_model_utils::status_to_string;
use crate::lp_data::hstruct::{HighsBasis, HighsSolution};
use crate::util::highs_int::HighsInt;

#[inline]
fn u(i: HighsInt) -> usize {
    i as usize
}

/// `HighsRangingRecord`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsRangingRecord {
    pub value_: Vec<f64>,
    pub objective_: Vec<f64>,
    pub in_var_: Vec<HighsInt>,
    pub ou_var_: Vec<HighsInt>,
}

impl HighsRangingRecord {
    fn clear(&mut self) {
        self.value_.clear();
        self.objective_.clear();
        self.in_var_.clear();
        self.ou_var_.clear();
    }
}

/// `HighsRanging`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsRanging {
    pub valid: bool,
    pub col_cost_up: HighsRangingRecord,
    pub col_cost_dn: HighsRangingRecord,
    pub col_bound_up: HighsRangingRecord,
    pub col_bound_dn: HighsRangingRecord,
    pub row_bound_up: HighsRangingRecord,
    pub row_bound_dn: HighsRangingRecord,
}

impl HighsRanging {
    /// `invalidate()`.
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.invalidate();
        for r in [
            &mut self.col_cost_up,
            &mut self.col_cost_dn,
            &mut self.col_bound_up,
            &mut self.col_bound_dn,
            &mut self.row_bound_up,
            &mut self.row_bound_dn,
        ] {
            r.clear();
        }
    }
}

/// `infProduct(value)`: zero for zero, otherwise `value * kHighsInf`.
pub fn inf_product(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value * K_HIGHS_INF
    }
}

/// `possInfProduct(poss_inf, value)`: zero for a zero value.
pub fn poss_inf_product(poss_inf: f64, value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        poss_inf * value
    }
}

/// `getRangingData(ranging, solver_object)`: cost and bound ranging from an
/// optimal simplex basis (unscaling the simplex data first). The FTRANs
/// use the NLA's LP: the incumbent after `solveLpSimplex`
/// (`HEkk::nla_lp_incumbent_`), else the solver's own. With
/// `log_dev_level` set, the ranging file is printed to standard output; it
/// reads the LP's names and the solver object's basis and solution, so
/// shorter vectors are outside the domain (a `cxx::ub` note; the file is
/// then not printed).
pub fn get_ranging_data(ranging: &mut HighsRanging, solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    ranging.clear();
    if solver_object.model_status_ != HighsModelStatus::Optimal {
        highs_log_user(&solver_object.options_.borrow().log_options, HighsLogType::Error, "Cannot get ranging without an optimal solution\n", &[]);
        return HighsStatus::Error;
    }
    if !solver_object.ekk_instance_.status_.initialised_for_solve {
        highs_log_user(&solver_object.options_.borrow().log_options, HighsLogType::Error, "Cannot get ranging without a valid Simplex instance\n", &[]);
        return HighsStatus::Error;
    }
    let use_lp: &HighsLp = solver_object.lp_;

    // Unscale the simplex data if the LP has been solved in the scaled space
    solver_object.ekk_instance_.unscale_simplex(use_lp);
    let ekk_instance: &HEkk = solver_object.ekk_instance_;

    // Aliases
    let simplex_info = &ekk_instance.info_;
    let simplex_basis = &ekk_instance.basis_;
    let value_ = &simplex_info.work_value_;
    let dual_ = &simplex_info.work_dual_;
    let cost_ = &simplex_info.work_cost_;
    let lower_ = &simplex_info.work_lower_;
    let upper_ = &simplex_info.work_upper_;
    let bvalue_ = &simplex_info.base_value_;
    let blower_ = &simplex_info.base_lower_;
    let bupper_ = &simplex_info.base_upper_;
    let nflag_ = &simplex_basis.nonbasic_flag_;
    let nmove_ = &simplex_basis.nonbasic_move_;
    let bindex_ = &simplex_basis.basic_index_;
    let matrix = &use_lp.a_matrix_;
    let nla_lp: &HighsLp = if ekk_instance.nla_lp_incumbent_ { use_lp } else { &ekk_instance.lp_ };

    // Local copies of scalars

    let num_row = use_lp.num_row_;
    let num_col = use_lp.num_col_;
    let num_total = num_col + num_row;
    let (nr, nt) = (u(num_row), u(num_total));
    const H_TT: f64 = 1e-13;
    const H_INF: f64 = K_HIGHS_INF;
    let objective = solver_object.highs_info_.objective_function_value;

    // Code written for minimization problems. Maximization problems are
    // solved by using negated costs in the simplex solver and minimizing.
    // Thus dual information in the simplex solver is negated for
    // maximization problems. The objective has the right sign, though.
    // Maximization problems are, thus, accommodated by applying the sign
    // multiplier to dual information.
    let mut sense: HighsInt = 1;
    if use_lp.sense_ == ObjSense::Maximize {
        sense = -1;
    }
    let sense_f = sense as f64;

    let mut i_work_: Vec<HighsInt> = vec![0; nt];
    let mut d_work_: Vec<f64> = vec![0.0; nt];
    let mut column = HVector::default();
    column.setup(num_row);

    let mut xi: Vec<f64> = bvalue_.clone();
    for i in 0..nr {
        xi[i] = max(xi[i], blower_[i]);
        xi[i] = min(xi[i], bupper_[i]);
    }
    let mut dj: Vec<f64> = dual_.clone();
    for j in 0..nt {
        if nflag_[j] != 0 && (lower_[j] != upper_[j]) {
            if value_[j] == lower_[j] {
                dj[j] = max(dj[j], 0.0);
            }
            if value_[j] == upper_[j] {
                dj[j] = min(dj[j], 0.0);
            }
            if lower_[j] == -H_INF && upper_[j] == H_INF {
                dj[j] = 0.0;
            }
        }
    }
    //
    // Ranging 1.2. prepare "delta" space
    //
    let mut dxi_inc: Vec<f64> = vec![0.0; nr];
    let mut dxi_dec: Vec<f64> = vec![0.0; nr];
    for i in 0..nr {
        dxi_inc[i] = bupper_[i] - xi[i];
        dxi_dec[i] = blower_[i] - xi[i];
    }

    let mut ddj_inc: Vec<f64> = vec![0.0; nt];
    let mut ddj_dec: Vec<f64> = vec![0.0; nt];
    for j in 0..nt {
        if nflag_[j] != 0 {
            ddj_inc[j] = if value_[j] == lower_[j] { H_INF } else { -dj[j] };
            ddj_dec[j] = if value_[j] == upper_[j] { -H_INF } else { -dj[j] };
        }
    }

    //
    // Ranging 1.3. prepare "theta" space
    //
    const TOL_A: f64 = 1e-9;
    let theta_inf = H_INF / 1e40;

    let mut txj_inc: Vec<f64> = vec![theta_inf; nt]; // theta
    let mut axj_inc: Vec<f64> = vec![0.0; nt]; // alpha
    let mut ixj_inc: Vec<HighsInt> = vec![-1; nt]; // i-out
    let mut wxj_inc: Vec<HighsInt> = vec![0; nt]; // which bound is limiting
    let mut jxj_inc: Vec<HighsInt> = vec![-1; nt]; // j = n(i), (with bound flip)

    let mut txj_dec: Vec<f64> = vec![-theta_inf; nt];
    let mut axj_dec: Vec<f64> = vec![0.0; nt];
    let mut ixj_dec: Vec<HighsInt> = vec![-1; nt];
    let mut wxj_dec: Vec<HighsInt> = vec![0; nt];
    let mut jxj_dec: Vec<HighsInt> = vec![-1; nt];

    let mut tci_inc: Vec<f64> = vec![theta_inf; nr]; // theta
    let mut aci_inc: Vec<f64> = vec![0.0; nr]; // alpha
    let mut jci_inc: Vec<HighsInt> = vec![-1; nr]; // column index

    let mut tci_dec: Vec<f64> = vec![-theta_inf; nr];
    let mut aci_dec: Vec<f64> = vec![0.0; nr];
    let mut jci_dec: Vec<HighsInt> = vec![-1; nr];

    // Major "theta" loop
    for j in 0..num_total {
        let ju = u(j);
        // Skip basic column
        if nflag_[ju] == 0 {
            continue;
        }

        // Form updated column
        column.clear();
        matrix.collect_aj(&mut column, j, 1.0);

        let expected_density = ekk_instance.info_.col_aq_density;
        ekk_instance.simplex_nla_.ftran(nla_lp, bindex_, &mut column, expected_density, ekk_instance.factor_clock());
        let mut n_work: usize = 0;
        for k in 0..column.count.max(0) as usize {
            let i_row = column.index[k];
            let alpha = column.array[u(i_row)];
            if alpha.abs() > TOL_A {
                i_work_[n_work] = i_row;
                d_work_[n_work] = alpha;
                n_work += 1;
            }
        }
        // Standard primal ratio test
        let mut myt_inc = theta_inf;
        let mut myt_dec = -theta_inf;
        let mut myk_inc: isize = -1;
        let mut myk_dec: isize = -1;
        for k in 0..n_work {
            let i = u(i_work_[k]);
            let alpha = d_work_[k];
            let theta_inc = (if alpha < 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            let theta_dec = (if alpha > 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            if myt_inc > theta_inc {
                myt_inc = theta_inc;
                myk_inc = k as isize;
            }
            if myt_dec < theta_dec {
                myt_dec = theta_dec;
                myk_dec = k as isize;
            }
        }

        if myk_inc != -1 {
            let i = i_work_[myk_inc as usize];
            let alpha = d_work_[myk_inc as usize];
            ixj_inc[ju] = i;
            axj_inc[ju] = alpha;
            txj_inc[ju] = (if alpha < 0.0 { dxi_inc[u(i)] } else { dxi_dec[u(i)] }) / -alpha;
            wxj_inc[ju] = if alpha < 0.0 { 1 } else { -1 };
        }

        if myk_dec != -1 {
            let i = i_work_[myk_dec as usize];
            let alpha = d_work_[myk_dec as usize];
            ixj_dec[ju] = i;
            axj_dec[ju] = alpha;
            txj_dec[ju] = (if alpha > 0.0 { dxi_inc[u(i)] } else { dxi_dec[u(i)] }) / -alpha;
            wxj_dec[ju] = if alpha > 0.0 { 1 } else { -1 };
        }

        // Accumulated dual ratio test
        let myd_inc = ddj_inc[ju];
        let myd_dec = ddj_dec[ju];
        for k in 0..n_work {
            let i = u(i_work_[k]);
            let alpha = d_work_[k];
            let theta_inc = (if alpha < 0.0 { myd_inc } else { myd_dec }) / -alpha;
            let theta_dec = (if alpha > 0.0 { myd_inc } else { myd_dec }) / -alpha;
            if tci_inc[i] > theta_inc {
                tci_inc[i] = theta_inc;
                aci_inc[i] = alpha;
                jci_inc[i] = j;
            }
            if tci_dec[i] < theta_dec {
                tci_dec[i] = theta_dec;
                aci_dec[i] = alpha;
                jci_dec[i] = j;
            }
        }
    }

    // Additional j-out for primal ratio test (considering bound flip)
    for j in 0..num_total {
        let ju = u(j);
        if nflag_[ju] != 0 {
            // J-out for x_j = l_j
            if nmove_[ju] == 1 {
                let value = value_[ju] + txj_inc[ju];
                if ixj_inc[ju] != -1 && value <= upper_[ju] {
                    jxj_inc[ju] = bindex_[u(ixj_inc[ju])];
                } else if value > upper_[ju] {
                    jxj_inc[ju] = j;
                }
            }
            // J-out for x_j = u_j
            if nmove_[ju] == -1 {
                let value = value_[ju] + txj_dec[ju];
                if ixj_dec[ju] != -1 && value >= lower_[ju] {
                    jxj_dec[ju] = bindex_[u(ixj_dec[ju])];
                } else if value < lower_[ju] {
                    jxj_dec[ju] = j;
                }
            }
            // J-out for free variable
            if lower_[ju] == -H_INF && upper_[ju] == H_INF {
                if ixj_inc[ju] != -1 {
                    jxj_dec[ju] = bindex_[u(ixj_inc[ju])];
                    jxj_inc[ju] = jxj_dec[ju];
                }
                if ixj_dec[ju] != -1 {
                    jxj_dec[ju] = bindex_[u(ixj_dec[ju])];
                    jxj_inc[ju] = jxj_dec[ju];
                }
            }
        }
    }

    //
    // Ranging 2. cost ranging
    //
    let mut c_up_c: Vec<f64> = vec![0.0; nt];
    let mut c_dn_c: Vec<f64> = vec![0.0; nt];
    let mut c_up_f: Vec<f64> = vec![0.0; nt];
    let mut c_dn_f: Vec<f64> = vec![0.0; nt];
    let mut c_up_e: Vec<HighsInt> = vec![0; nt];
    let mut c_dn_e: Vec<HighsInt> = vec![0; nt];
    let mut c_up_l: Vec<HighsInt> = vec![0; nt];
    let mut c_dn_l: Vec<HighsInt> = vec![0; nt];

    //
    // Ranging 2.1. nonbasic cost ranging
    //
    for j in 0..num_col {
        let ju = u(j);
        if nflag_[ju] != 0 {
            // Primal value and its sign
            let value = value_[ju];
            let vsign = if value > 0.0 { 1.0 } else if value < 0.0 { -1.0 } else { 0.0 };

            // Increase c_j
            if ddj_inc[ju] != H_INF {
                c_up_c[ju] = cost_[ju] + ddj_inc[ju];
                c_up_f[ju] = objective + sense_f * poss_inf_product(ddj_inc[ju], value);
                c_up_e[ju] = j;
                c_up_l[ju] = jxj_dec[ju];
            } else {
                c_up_c[ju] = H_INF;
                c_up_f[ju] = objective + sense_f * inf_product(vsign);
                c_up_e[ju] = -1;
                c_up_l[ju] = -1;
            }

            // Decrease c_j
            if ddj_dec[ju] != H_INF {
                c_dn_c[ju] = cost_[ju] + ddj_dec[ju];
                c_dn_f[ju] = objective + sense_f * poss_inf_product(ddj_dec[ju], value);
                c_dn_e[ju] = j;
                c_dn_l[ju] = jxj_inc[ju];
            } else {
                // (The original writes the "up" values here.)
                c_up_c[ju] = -H_INF;
                c_up_f[ju] = objective - sense_f * inf_product(vsign);
                c_up_e[ju] = -1;
                c_up_l[ju] = -1;
            }
        }
    }

    //
    // Ranging 2.2. basic cost ranging
    //
    for i in 0..nr {
        if bindex_[i] < num_col {
            // Primal variable and its sign
            let j = u(bindex_[i]);
            let value = xi[i];
            let vsign = if value > 0.0 { 1.0 } else if value < 0.0 { -1.0 } else { 0.0 };

            // Increase c_i
            if jci_inc[i] != -1 {
                c_up_c[j] = cost_[j] + tci_inc[i];
                c_up_f[j] = objective + sense_f * poss_inf_product(tci_inc[i], value);
                let je = jci_inc[i];
                c_up_e[j] = je;
                c_up_l[j] = if nmove_[u(je)] > 0 { jxj_inc[u(je)] } else { jxj_dec[u(je)] };
            } else {
                c_up_c[j] = H_INF;
                c_up_f[j] = objective + sense_f * inf_product(vsign);
                c_up_e[j] = -1;
                c_up_l[j] = -1;
            }

            // Decrease c_i
            if jci_dec[i] != -1 {
                c_dn_c[j] = cost_[j] + tci_dec[i];
                c_dn_f[j] = objective + sense_f * poss_inf_product(tci_dec[i], value);
                let je = jci_dec[i];
                c_dn_e[j] = je;
                c_dn_l[j] = if nmove_[u(je)] > 0 { jxj_inc[u(je)] } else { jxj_dec[u(je)] };
            } else {
                c_dn_c[j] = -H_INF;
                c_dn_f[j] = objective - sense_f * inf_product(vsign);
                c_dn_e[j] = -1;
                c_dn_l[j] = -1;
            }
        }
    }

    //
    // Ranging 3. bounds ranging
    //
    let mut b_up_b: Vec<f64> = vec![0.0; nt];
    let mut b_dn_b: Vec<f64> = vec![0.0; nt];
    let mut b_up_f: Vec<f64> = vec![0.0; nt];
    let mut b_dn_f: Vec<f64> = vec![0.0; nt];
    let mut b_up_e: Vec<HighsInt> = vec![0; nt];
    let mut b_dn_e: Vec<HighsInt> = vec![0; nt];
    let mut b_up_l: Vec<HighsInt> = vec![0; nt];
    let mut b_dn_l: Vec<HighsInt> = vec![0; nt];

    //
    // Ranging 3.1. nonbasic bounds ranging
    //
    for j in 0..num_total {
        let ju = u(j);
        if nflag_[ju] != 0 {
            // FREE variable
            if lower_[ju] == -H_INF && upper_[ju] == H_INF {
                b_up_b[ju] = H_INF;
                b_up_f[ju] = objective;
                b_up_e[ju] = -1;
                b_up_l[ju] = -1;
                b_dn_b[ju] = -H_INF;
                b_dn_f[ju] = objective;
                b_dn_e[ju] = -1;
                b_dn_l[ju] = -1;
                continue;
            }

            // Dual value and its sign
            let dualv = dj[ju];
            let dsign = if dualv > 0.0 { 1.0 } else if dualv < 0.0 { -1.0 } else { 0.0 };

            // Increase x_j
            if ixj_inc[ju] != -1 {
                let i = u(ixj_inc[ju]);
                b_up_b[ju] = value_[ju] + txj_inc[ju];
                b_up_f[ju] = objective + sense_f * poss_inf_product(txj_inc[ju], dualv);
                b_up_e[ju] = if wxj_inc[ju] > 0 { jci_inc[i] } else { jci_dec[i] };
                b_up_l[ju] = bindex_[i];
            } else {
                b_up_b[ju] = H_INF;
                b_up_f[ju] = objective + sense_f * inf_product(dsign);
                b_up_e[ju] = -1;
                b_up_l[ju] = -1;
            }

            // Check if b_up_b > upper
            if value_[ju] != upper_[ju] && b_up_b[ju] > upper_[ju] {
                b_up_b[ju] = upper_[ju];
                // (The lower bound is finite: asserted.)
                b_up_f[ju] = objective + sense_f * (upper_[ju] - lower_[ju]) * dualv;
                b_up_e[ju] = j;
                b_up_l[ju] = j;
            }

            // Decrease x_j
            if ixj_dec[ju] != -1 {
                let i = u(ixj_dec[ju]);
                b_dn_b[ju] = value_[ju] + txj_dec[ju];
                b_dn_f[ju] = objective + sense_f * poss_inf_product(txj_dec[ju], dualv);
                b_dn_e[ju] = if wxj_dec[ju] > 0 { jci_inc[i] } else { jci_dec[i] };
                b_dn_l[ju] = bindex_[i];
            } else {
                b_dn_b[ju] = -H_INF;
                b_dn_f[ju] = objective - sense_f * inf_product(dsign);
                b_dn_e[ju] = -1;
                b_dn_l[ju] = -1;
            }

            // Check if b_dn_b < lower
            if value_[ju] != lower_[ju] && b_dn_b[ju] < lower_[ju] {
                b_dn_b[ju] = lower_[ju];
                // (The upper bound is finite: asserted.)
                b_dn_f[ju] = objective + sense_f * (lower_[ju] - upper_[ju]) * dualv;
                b_dn_e[ju] = j;
                b_dn_l[ju] = j;
            }
        }
    }

    //
    // Ranging 3.2. basic bounds ranging
    //
    for i in 0..nr {
        let mut dir: HighsInt = -1;
        while dir <= 1 {
            let j = u(bindex_[i]);
            let (newx, newf, j_enter, j_leave);

            let j_in = if dir == -1 { jci_inc[i] } else { jci_dec[i] };
            let a_in = if dir == -1 { aci_inc[i] } else { aci_dec[i] };
            if j_in != -1 {
                let jin = u(j_in);
                let jmove = nmove_[jin] as HighsInt;
                let i_out = if jmove > 0 { ixj_inc[jin] } else { ixj_dec[jin] };
                let j_out = if jmove > 0 { jxj_inc[jin] } else { jxj_dec[jin] };
                let w_out = if jmove > 0 { wxj_inc[jin] } else { wxj_dec[jin] };
                let tt = if jmove > 0 { txj_inc[jin] } else { txj_dec[jin] };
                if j_out == j_in {
                    // Bound flip
                    let delta = jmove as f64 * (upper_[jin] - lower_[jin]);
                    newx = xi[i] - delta * a_in;
                    newf = objective + sense_f * delta * dual_[jin];
                    j_enter = j_in;
                    j_leave = j_out;
                } else if j_out != -1 {
                    // Regular
                    //
                    // (A nonbasic free variable, whose move is zero, takes
                    // its leaving variable from the increasing primal ratio
                    // test but its row from the decreasing one: when only
                    // the former found a row, i_out is -1 and the original
                    // reads dxi_inc[-1] or dxi_dec[-1] (H54). The port uses
                    // zero there.)
                    let delta = if i_out < 0 {
                        ub::note("H54: getRangingData reads dxi_inc[-1] or dxi_dec[-1]");
                        0.0
                    } else if w_out > 0 {
                        dxi_inc[u(i_out)]
                    } else {
                        dxi_dec[u(i_out)]
                    };
                    let a_out = if jmove > 0 { axj_inc[jin] } else { axj_dec[jin] };
                    newx = xi[i] + delta * a_in / a_out;
                    newf = objective + sense_f * tt * dual_[jin];
                    j_enter = j_in;
                    j_leave = j_out;
                } else {
                    // Primal ratio test failed - change unlimitedly
                    //
                    // While still limited by its own bounds
                    //
                    // Its own bounds could just be inf
                    newx = if dir == -1 { lower_[j] } else { upper_[j] };
                    newf = objective;
                    j_enter = -1;
                    j_leave = -1;
                }
            } else {
                // Dual ratio test failed - just stay
                newx = xi[i];
                newf = objective;
                j_enter = -1;
                j_leave = -1;
            }
            if dir == -1 {
                b_dn_b[j] = newx;
                b_dn_f[j] = newf;
                b_dn_e[j] = j_enter;
                b_dn_l[j] = j_leave;
            } else {
                b_up_b[j] = newx;
                b_up_f[j] = newf;
                b_up_e[j] = j_enter;
                b_up_l[j] = j_leave;
            }
            dir += 2;
        }
    }

    //
    // Ranging 4.1.1 Trim small value to zero
    //

    for j in 0..u(num_col) {
        if c_up_c[j].abs() < H_TT {
            c_up_c[j] = 0.0;
        }
        if c_dn_c[j].abs() < H_TT {
            c_dn_c[j] = 0.0;
        }
        if b_up_b[j].abs() < H_TT {
            b_up_b[j] = 0.0;
        }
        if b_dn_b[j].abs() < H_TT {
            b_dn_b[j] = 0.0;
        }
    }
    for j in u(num_col)..nt {
        if b_up_b[j].abs() < H_TT {
            b_up_b[j] = 0.0;
        }
        if b_dn_b[j].abs() < H_TT {
            b_dn_b[j] = 0.0;
        }
    }

    //
    // Ranging 4.2. Put to output buffer
    //

    if sense > 0 {
        ranging.col_cost_up.value_ = c_up_c;
        ranging.col_cost_dn.value_ = c_dn_c;
        ranging.col_cost_up.objective_ = c_up_f;
        ranging.col_cost_dn.objective_ = c_dn_f;
        ranging.col_cost_up.in_var_ = c_up_e;
        ranging.col_cost_dn.in_var_ = c_dn_e;
        ranging.col_cost_up.ou_var_ = c_up_l;
        ranging.col_cost_dn.ou_var_ = c_dn_l;
    } else {
        // For maximization problems, flip data and negate the cost values
        ranging.col_cost_up.value_ = c_dn_c;
        ranging.col_cost_dn.value_ = c_up_c;
        ranging.col_cost_up.objective_ = c_dn_f;
        ranging.col_cost_dn.objective_ = c_up_f;
        ranging.col_cost_up.in_var_ = c_dn_e;
        ranging.col_cost_dn.in_var_ = c_up_e;
        ranging.col_cost_up.ou_var_ = c_dn_l;
        ranging.col_cost_dn.ou_var_ = c_up_l;
        for v in ranging.col_cost_up.value_.iter_mut() {
            *v = -*v;
        }
        for v in ranging.col_cost_dn.value_.iter_mut() {
            *v = -*v;
        }
    }

    let nc = u(num_col);
    ranging.col_bound_up.value_ = b_up_b[..nc].to_vec();
    ranging.col_bound_dn.value_ = b_dn_b[..nc].to_vec();
    ranging.col_bound_up.objective_ = b_up_f[..nc].to_vec();
    ranging.col_bound_dn.objective_ = b_dn_f[..nc].to_vec();
    ranging.col_bound_up.in_var_ = b_up_e[..nc].to_vec();
    ranging.col_bound_dn.in_var_ = b_dn_e[..nc].to_vec();
    ranging.col_bound_up.ou_var_ = b_up_l[..nc].to_vec();
    ranging.col_bound_dn.ou_var_ = b_dn_l[..nc].to_vec();

    // Flip all data and negate the row bound values
    ranging.row_bound_up.value_ = b_dn_b[nc..nt].iter().map(|v| -v).collect();
    ranging.row_bound_dn.value_ = b_up_b[nc..nt].iter().map(|v| -v).collect();

    ranging.row_bound_up.objective_ = b_dn_f[nc..nt].to_vec();
    ranging.row_bound_dn.objective_ = b_up_f[nc..nt].to_vec();
    ranging.row_bound_up.in_var_ = b_dn_e[nc..nt].to_vec();
    ranging.row_bound_dn.in_var_ = b_up_e[nc..nt].to_vec();
    ranging.row_bound_up.ou_var_ = b_dn_l[nc..nt].to_vec();
    ranging.row_bound_dn.ou_var_ = b_up_l[nc..nt].to_vec();

    ranging.valid = true;
    if solver_object.options_.borrow().log_dev_level.get() != 0 {
        let basis = &*solver_object.basis_;
        let solution = &*solver_object.solution_;
        let in_domain = use_lp.col_names_.len() >= nc
            && use_lp.row_names_.len() >= nr
            && basis.col_status.len() >= nc
            && basis.row_status.len() >= nr
            && solution.col_value.len() >= nc
            && solution.row_value.len() >= nr;
        if in_domain {
            write_ranging_file(
                &LogStream::Stdout,
                use_lp,
                solver_object.highs_info_.objective_function_value,
                basis,
                solution,
                ranging,
                K_SOLUTION_STYLE_PRETTY as HighsInt,
            );
        } else {
            ub::note("writeRangingFile reads past the LP's names, the basis or the solution");
        }
    }
    HighsStatus::Ok
}

/// `fprintf(file, format, ...)`.
fn fprintf(file: &LogStream, format: &str, args: &[Arg]) {
    let b = format_bytes(format, args);
    match file {
        LogStream::Stdout => stdout_write(&b),
        LogStream::Writer(_) | LogStream::File(_) => file.write_all(&b),
    }
}

/// `writeRangingFile(file, lp, objective_function_value, basis, solution,
/// ranging, style)`: the cost and bound ranging, raw or pretty. Domain:
/// names, statuses, values and ranging records of the LP's dimensions.
pub fn write_ranging_file(
    file: &LogStream,
    lp: &HighsLp,
    objective_function_value: f64,
    basis: &HighsBasis,
    solution: &HighsSolution,
    ranging: &HighsRanging,
    style: HighsInt,
) {
    if !ranging.valid {
        fprintf(file, "None\n", &[]);
        return;
    }
    fprintf(file, "Valid\n", &[]);
    let pretty = style == K_SOLUTION_STYLE_PRETTY as HighsInt;
    const PRETTY_COST: &str = "%6d   %4s  %-10.4g %-10.4g            %-10.4g            %-10.4g %-10.4g %-s\n";
    const RAW: &str = "%-s %s %s %s %s\n";
    const PRETTY_BOUND: &str = "%6d   %4s  %-10.4g %-10.4g %-10.4g %-10.4g %-10.4g %-10.4g %-10.4g %-s\n";
    let t = K_RANGING_VALUE_TO_STRING_TOLERANCE;
    let s = |v: f64| highs_double_to_string(v, t);
    let objective = s(objective_function_value);
    fprintf(file, "Objective %s\n", &[Arg::S(objective.as_bytes())]);
    if pretty {
        fprintf(
            file,
            "\n                                            Cost ranging\nColumn Status  DownObj    Down                  Value                 Up         UpObj      Name\n",
            &[],
        );
    } else {
        fprintf(file, "\n# Cost ranging\n", &[]);
    }
    let raw_line = |name: &[u8], r_dn: &HighsRangingRecord, r_up: &HighsRangingRecord, i: usize| {
        let (dn_objective, up_objective) = (s(r_dn.objective_[i]), s(r_up.objective_[i]));
        let (dn_value, up_value) = (s(r_dn.value_[i]), s(r_up.value_[i]));
        fprintf(
            file,
            RAW,
            &[
                Arg::S(name),
                Arg::S(dn_objective.as_bytes()),
                Arg::S(dn_value.as_bytes()),
                Arg::S(up_value.as_bytes()),
                Arg::S(up_objective.as_bytes()),
            ],
        );
    };
    for c in 0..lp.num_col_ as usize {
        let name = &lp.col_names_[c];
        if pretty {
            fprintf(
                file,
                PRETTY_COST,
                &[
                    Arg::I(c as i32 as i64),
                    Arg::S(status_to_string(basis.col_status[c], lp.col_lower_[c], lp.col_upper_[c]).as_bytes()),
                    Arg::F(ranging.col_cost_dn.objective_[c]),
                    Arg::F(ranging.col_cost_dn.value_[c]),
                    Arg::F(lp.col_cost_[c]),
                    Arg::F(ranging.col_cost_up.value_[c]),
                    Arg::F(ranging.col_cost_up.objective_[c]),
                    Arg::S(name),
                ],
            );
        } else {
            raw_line(name, &ranging.col_cost_dn, &ranging.col_cost_up, c);
        }
    }
    if pretty {
        fprintf(
            file,
            "\n                                            Bound ranging\nColumn Status  DownObj    Down       Lower      Value      Upper      Up         UpObj      Name\n",
            &[],
        );
    } else {
        fprintf(file, "\n# Bound ranging\n# Columns\n", &[]);
    }
    for c in 0..lp.num_col_ as usize {
        let name = &lp.col_names_[c];
        if pretty {
            fprintf(
                file,
                PRETTY_BOUND,
                &[
                    Arg::I(c as i32 as i64),
                    Arg::S(status_to_string(basis.col_status[c], lp.col_lower_[c], lp.col_upper_[c]).as_bytes()),
                    Arg::F(ranging.col_bound_dn.objective_[c]),
                    Arg::F(ranging.col_bound_dn.value_[c]),
                    Arg::F(lp.col_lower_[c]),
                    Arg::F(solution.col_value[c]),
                    Arg::F(lp.col_upper_[c]),
                    Arg::F(ranging.col_bound_up.value_[c]),
                    Arg::F(ranging.col_bound_up.objective_[c]),
                    Arg::S(name),
                ],
            );
        } else {
            raw_line(name, &ranging.col_bound_dn, &ranging.col_bound_up, c);
        }
    }
    if pretty {
        fprintf(
            file,
            "                                            Bound ranging\n   Row Status  DownObj    Down       Lower      Value      Upper      Up         UpObj      Name\n",
            &[],
        );
    } else {
        fprintf(file, "# Rows\n", &[]);
    }
    for r in 0..lp.num_row_ as usize {
        let name = &lp.row_names_[r];
        if pretty {
            fprintf(
                file,
                PRETTY_BOUND,
                &[
                    Arg::I(r as i32 as i64),
                    Arg::S(status_to_string(basis.row_status[r], lp.row_lower_[r], lp.row_upper_[r]).as_bytes()),
                    Arg::F(ranging.row_bound_dn.objective_[r]),
                    Arg::F(ranging.row_bound_dn.value_[r]),
                    Arg::F(lp.row_lower_[r]),
                    Arg::F(solution.row_value[r]),
                    Arg::F(lp.row_upper_[r]),
                    Arg::F(ranging.row_bound_up.value_[r]),
                    Arg::F(ranging.row_bound_up.objective_[r]),
                    Arg::S(name),
                ],
            );
        } else {
            raw_line(name, &ranging.row_bound_dn, &ranging.row_bound_up, r);
        }
    }
}
