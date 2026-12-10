//! Numeric basis storage for the serial LP embedding path.

use super::hekk::HEkk;
use super::hsimplex_nla::HSimplexNla;
use super::simplex_const::{
    LpAction, K_MIN_DUAL_STEEPEST_EDGE_WEIGHT, K_NONBASIC_MOVE_DN, K_NONBASIC_MOVE_UP,
    K_NONBASIC_MOVE_ZE,
};
use super::simplex_struct::SimplexBasis;
use crate::lp_data::hconst::HighsBasisStatus;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::hstruct::HighsBasis;
use crate::util::hfactor::FactorMatrix;
use crate::util::hfactor_const::K_UPDATE_METHOD_FT;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::hvector::HVector;

const MAX_SNAPSHOTS: usize = 4;
const MAX_INVERT_ENTRIES: HighsInt = 100_000;

const MAX_NODE_DELTAS: usize = 16;

#[derive(Default)]
pub(super) struct NodeBoundChanges {
    values: [(usize, f64); MAX_NODE_DELTAS],
    count: usize,
}

impl NodeBoundChanges {
    pub(super) fn push(&mut self, column: usize, delta: f64) {
        if let Some(value) = self.values.get_mut(self.count) {
            *value = (column, delta);
        }
        self.count += 1;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(super) fn as_slice(&self) -> Option<&[(usize, f64)]> {
        self.values.get(..self.count)
    }
}

#[derive(Clone, Default)]
pub(crate) struct NodeReoptStats {
    pub primal_reuses: u64,
    pub dual_reuses: u64,
    pub primal_rebuilds: u64,
    pub dual_rebuilds: u64,
    pub delta_ftrans: u64,
    pub sibling_restores: u64,
    pub first_rebuilds_saved: u64,
    pub edge_weight_btrans: u64,
    pub factorizations: u64,
    pub prepared_snapshots: u64,
    pub factor_checks: u64,
    pub factor_checks_reused: u64,
    pub optimal_checks: u64,
    pub clean_kkt_checks: u64,
}

#[derive(Clone)]
struct NodeValues {
    cost: Vec<f64>,
    nonbasic_values: Vec<f64>,
    reduced_costs: Vec<f64>,
    basic_values: Vec<f64>,
    delta_count: u8,
}

#[derive(Clone)]
pub(super) struct NodeBasis {
    basis: SimplexBasis,
    nla: HSimplexNla,
    ar_matrix: Option<HighsSparseMatrix>,
    in_scaled_space: bool,
    update_count: HighsInt,
    build_ticks: f64,
    total_ticks: f64,
    fresh: bool,
    factor_error: Option<f64>,
    edge_strategy: HighsInt,
    edge_weights: Vec<f64>,
    values: Option<NodeValues>,
}

fn matches(basis: &SimplexBasis, requested: &HighsBasis) -> bool {
    let sides = requested.col_status.iter().chain(&requested.row_status);
    basis.nonbasic_flag_.len() == requested.col_status.len() + requested.row_status.len()
        && basis
            .nonbasic_flag_
            .iter()
            .zip(sides)
            .all(|(&flag, &side)| (flag == 0) == (side == HighsBasisStatus::Basic))
}

impl HEkk {
    pub(crate) fn clear_node_bases(&mut self) {
        self.node_bases.clear();
        self.node_scaled_coefficients.clear();
        self.keep_parent_basis = false;
    }

    /// Keep a small incoming factor before a child can pivot away from it.
    /// Both the prices and basic values match the saved factor. The child
    /// bounds can differ from the eventual sibling's bounds.
    pub(super) fn remember_prepared_node(&mut self) {
        let lp = &self.lp_;
        let factor = &self.simplex_nla_.factor_;
        if lp.num_row_ > 2048
            || factor.invert_num_el > MAX_INVERT_ENTRIES
            || self.node_bases.iter().any(|node| {
                node.basis.hash == self.basis_.hash
                    && node.basis.nonbasic_flag_ == self.basis_.nonbasic_flag_
            })
        {
            return;
        }
        let mut nla = self.simplex_nla_.clone();
        nla.simplex_iterate_.clear();
        let node = NodeBasis {
            basis: self.basis_.clone(),
            nla,
            ar_matrix: None,
            in_scaled_space: self.simplex_in_scaled_space_,
            update_count: self.info_.update_count,
            build_ticks: self.build_synthetic_tick_,
            total_ticks: self.total_synthetic_tick_,
            fresh: self.status_.has_fresh_invert,
            factor_error: self.node_factor_error,
            edge_strategy: self.info_.dual_edge_weight_strategy,
            edge_weights: if self.status_.has_dual_steepest_edge_weights {
                self.dual_edge_weight_.clone()
            } else {
                Vec::new()
            },
            values: Some(NodeValues {
                cost: self.info_.work_cost_.clone(),
                nonbasic_values: self.info_.work_value_.clone(),
                reduced_costs: self.info_.work_dual_.clone(),
                basic_values: self.info_.base_value_.clone(),
                delta_count: self.node_delta_count,
            }),
        };
        if self.node_bases.len() == MAX_SNAPSHOTS {
            self.node_bases.pop_front();
        }
        self.node_bases.push_back(node);
        self.node_reopt_stats.prepared_snapshots += 1;
    }

    pub(crate) fn set_node_basis(
        &mut self,
        lp: &HighsLp,
        requested: &HighsBasis,
        edge_strategy: HighsInt,
    ) {
        let usable = self.nla_lp_incumbent_
            && self.status_.has_invert
            && !self.status_.is_dualized
            && !self.status_.is_permuted;
        if usable && matches(&self.basis_, requested) {
            let has_rowwise = self.status_.has_ar_matrix;
            let exact = self.exact_node_values;
            self.update_status(LpAction::Backtracking);
            self.status_.has_ar_matrix = has_rowwise;
            self.exact_node_values = exact;
            self.clear_ray_records();
            self.set_node_moves(lp, requested);
            return;
        }
        self.keep_parent_basis = false;
        let saved = self
            .node_bases
            .iter()
            .position(|node| matches(&node.basis, requested));
        let saved = saved.and_then(|index| self.node_bases.remove(index));
        if saved.is_none() && usable && self.try_node_exchange(lp, requested, edge_strategy) {
            return;
        }

        // The public single-iterate slot belongs to the solver, independently
        // of which numeric factorization is live.
        let public_iterate = std::mem::take(&mut self.simplex_nla_.simplex_iterate_);
        if usable
            && self.status_.has_invert
            && self.simplex_nla_.factor_.invert_num_el <= MAX_INVERT_ENTRIES
        {
            let edge_weights = if self.status_.has_dual_steepest_edge_weights {
                std::mem::take(&mut self.dual_edge_weight_)
            } else {
                Vec::new()
            };
            let evicted = if self.node_bases.len() == MAX_SNAPSHOTS {
                self.node_bases.pop_front()
            } else {
                None
            };
            self.node_bases.push_back(NodeBasis {
                basis: std::mem::take(&mut self.basis_),
                nla: std::mem::take(&mut self.simplex_nla_),
                ar_matrix: (self.status_.has_ar_matrix
                    && lp.a_matrix_.num_nz() <= MAX_INVERT_ENTRIES)
                    .then(|| std::mem::take(&mut self.ar_matrix_)),
                in_scaled_space: self.simplex_in_scaled_space_,
                update_count: self.info_.update_count,
                build_ticks: self.build_synthetic_tick_,
                total_ticks: self.total_synthetic_tick_,
                fresh: self.status_.has_fresh_invert,
                factor_error: self.node_factor_error,
                edge_strategy: self.info_.dual_edge_weight_strategy,
                edge_weights,
                values: self.exact_node_values.then(|| NodeValues {
                    cost: std::mem::take(&mut self.info_.work_cost_),
                    nonbasic_values: std::mem::take(&mut self.info_.work_value_),
                    reduced_costs: std::mem::take(&mut self.info_.work_dual_),
                    basic_values: std::mem::take(&mut self.info_.base_value_),
                    delta_count: self.node_delta_count,
                }),
            });
            if let Some(evicted) = evicted.filter(|_| saved.is_none()) {
                // Reuse the factor's buffers. Setup and invert still build
                // a fresh factor of the requested basis.
                self.simplex_nla_ = evicted.nla;
                self.simplex_nla_.factor_.refactor_info_.clear();
            }
            self.status_.has_nla = false;
            self.nla_lp_incumbent_ = false;
        }
        self.invalidate_basis();
        if let Some(node) = saved {
            self.basis_ = node.basis;
            self.simplex_nla_ = node.nla;
            self.simplex_in_scaled_space_ = node.in_scaled_space;
            if let Some(matrix) = node.ar_matrix {
                self.ar_matrix_ = matrix;
                self.status_.has_ar_matrix = true;
            }
            self.info_.update_count = node.update_count;
            self.build_synthetic_tick_ = node.build_ticks;
            self.total_synthetic_tick_ = node.total_ticks;
            self.status_.has_invert = true;
            self.status_.has_fresh_invert = node.fresh;
            self.node_factor_error = node.factor_error;
            self.status_.has_nla = true;
            self.status_.has_basis = true;
            self.nla_lp_incumbent_ = true;
            if node.edge_strategy == edge_strategy && !node.edge_weights.is_empty() {
                self.dual_edge_weight_ = node.edge_weights;
                self.status_.has_dual_steepest_edge_weights = true;
            }
            if let Some(values) = node.values {
                self.info_.work_cost_ = values.cost;
                self.info_.work_value_ = values.nonbasic_values;
                self.info_.work_dual_ = values.reduced_costs;
                self.info_.base_value_ = values.basic_values;
                self.node_delta_count = values.delta_count;
                self.exact_node_values = true;
                self.node_reopt_stats.sibling_restores += 1;
            }
            self.set_node_moves(lp, requested);
        }
        self.simplex_nla_.simplex_iterate_ = public_iterate;
    }

    /// Reinstall a nearby basis using at most three stable Forrest–Tomlin
    /// exchanges. Fall back to the requested basis's ordinary factorization
    /// if any exchange is numerically weak.
    fn try_node_exchange(
        &mut self,
        lp: &HighsLp,
        requested: &HighsBasis,
        edge_strategy: HighsInt,
    ) -> bool {
        const MAX_EXCHANGES: usize = 3;
        let factor = &self.simplex_nla_.factor_;
        if factor.update_method != K_UPDATE_METHOD_FT
            || self.simplex_nla_.update_.valid_
            || factor.u_total_x > factor.u_merit_x
            || self.basis_.nonbasic_flag_.len()
                != requested.col_status.len() + requested.row_status.len()
        {
            return false;
        }
        let mut enter = [0; MAX_EXCHANGES];
        let mut leave = [0; MAX_EXCHANGES];
        let (mut num_enter, mut num_leave) = (0, 0);
        for (j, (&flag, &side)) in self
            .basis_
            .nonbasic_flag_
            .iter()
            .zip(requested.col_status.iter().chain(&requested.row_status))
            .enumerate()
        {
            if (flag == 0) != (side == HighsBasisStatus::Basic) {
                let (variables, count) = if flag == 0 {
                    (&mut leave, &mut num_leave)
                } else {
                    (&mut enter, &mut num_enter)
                };
                if *count == MAX_EXCHANGES {
                    return false;
                }
                variables[*count] = j;
                *count += 1;
            }
        }
        if num_enter == 0
            || num_leave != num_enter
            || self.info_.update_count + num_enter as HighsInt >= self.info_.update_limit.min(17)
        {
            return false;
        }
        let mut remaining = [usize::MAX; MAX_EXCHANGES];
        for (row, &basic) in self.basis_.basic_index_.iter().enumerate() {
            if let Some(slot) = leave[..num_leave].iter().position(|&j| j == basic as usize) {
                remaining[slot] = row;
            }
        }
        if remaining[..num_leave].contains(&usize::MAX) {
            return false;
        }
        let keep_weights = self.status_.has_dual_steepest_edge_weights
            && self.info_.dual_edge_weight_strategy == edge_strategy;
        let (mut column, mut ep, mut dse) =
            (HVector::default(), HVector::default(), HVector::default());
        for (done, &j) in enter[..num_enter].iter().enumerate() {
            let Some(chosen) = self.exchange_basis_column(
                lp,
                j,
                &remaining[..num_leave],
                (&mut column, &mut ep),
                keep_weights.then_some(&mut dse),
            ) else {
                if done > 0 {
                    self.invalidate_basis();
                }
                return false;
            };
            num_leave -= 1;
            remaining.swap(chosen, num_leave);
        }
        self.update_status(LpAction::Backtracking);
        self.status_.has_fresh_invert = false;
        self.status_.has_dual_steepest_edge_weights &= keep_weights;
        self.clear_ray_records();
        self.set_node_moves(lp, requested);
        true
    }

    fn exchange_basis_column(
        &mut self,
        lp: &HighsLp,
        enter: usize,
        rows: &[usize],
        (column, ep): (&mut HVector, &mut HVector),
        dse: Option<&mut HVector>,
    ) -> Option<usize> {
        column.reset_rhs(lp.num_row_);
        column.pack_flag = true;
        lp.a_matrix_.collect_aj(column, enter as HighsInt, 1.0);
        let nla = &mut self.simplex_nla_;
        let basis = &mut self.basis_;
        nla.ftran(lp, &basis.basic_index_, column, 0.0, None);
        let (chosen, &row) = rows
            .iter()
            .enumerate()
            .max_by(|(_, &a), (_, &b)| column.array[a].abs().total_cmp(&column.array[b].abs()))?;
        let alpha = column.array[row];
        let largest = column
            .array
            .iter()
            .fold(1.0_f64, |large, v| large.max(v.abs()));
        if !largest.is_finite()
            || !alpha.is_finite()
            || alpha.abs() <= 1e-7 * largest
            || column.pack_count == 0
        {
            return None;
        }
        ep.reset_rhs(lp.num_row_);
        ep.pack_flag = true;
        ep.index[0] = row as HighsInt;
        ep.array[row] = 1.0;
        ep.count = 1;
        nla.btran(lp, &basis.basic_index_, ep, 0.0, None);
        // Verify the pivot with a transpose solve before changing the factor.
        let other_alpha = if enter < lp.num_col_ as usize {
            let from = lp.a_matrix_.start_[enter] as usize;
            let to = lp.a_matrix_.start_[enter + 1] as usize;
            (from..to)
                .map(|k| lp.a_matrix_.value_[k] * ep.array[lp.a_matrix_.index_[k] as usize])
                .sum()
        } else {
            ep.array[enter - lp.num_col_ as usize]
        };
        if !other_alpha.is_finite()
            || (alpha - other_alpha).abs() > 1e-8 * alpha.abs().max(other_alpha.abs())
        {
            return None;
        }
        let scaled_alpha = nla.pivot_in_scaled_space(
            lp,
            &basis.basic_index_,
            column,
            enter as HighsInt,
            row as HighsInt,
        );
        if !scaled_alpha.is_finite() || scaled_alpha.abs() < 1e-9 {
            return None;
        }
        if let Some(dse) = dse.filter(|_| self.status_.has_dual_steepest_edge_weights) {
            dse.reset_rhs(lp.num_row_);
            dse.copy_from(ep);
            nla.unapply_basis_matrix_row_scale(lp, dse);
            let leaving_scale =
                nla.basic_col_scale_factor(lp, &basis.basic_index_, row as HighsInt);
            let weight = dse.norm2() / (leaving_scale * scaled_alpha).powi(2);
            nla.ftran_in_scaled_space(dse, 0.0, None);
            let entering_scale = nla.variable_scale_factor(lp, enter as HighsInt);
            let coefficient = -2.0 / (leaving_scale * scaled_alpha);
            let weights = &mut self.dual_edge_weight_;
            self.status_.has_dual_steepest_edge_weights = weight.is_finite()
                && weight > 0.0
                && weights.iter_mut().zip(&basis.basic_index_).enumerate().all(
                    |(i, (w, &basic))| {
                        let scale = nla.variable_scale_factor(lp, basic);
                        let a = column.array[i] * entering_scale / scale;
                        let next = *w + a * (weight * a + coefficient * dse.array[i]);
                        *w = next.max(K_MIN_DUAL_STEEPEST_EDGE_WEIGHT);
                        next.is_finite()
                    },
                );
            weights[row] = weight;
        }
        nla.transform_for_update(
            lp,
            &basis.basic_index_,
            column,
            ep,
            enter as HighsInt,
            row as HighsInt,
        );
        self.node_factor_error = None;
        let leave = basis.basic_index_[row] as usize;
        basis.basic_index_[row] = enter as HighsInt;
        basis.nonbasic_flag_[enter] = 0;
        basis.nonbasic_flag_[leave] = 1;
        HighsHashHelpers::sparse_inverse_combine_index(&mut basis.hash, leave as HighsInt);
        HighsHashHelpers::sparse_combine_index(&mut basis.hash, enter as HighsInt);
        let mut hint = 0;
        nla.update(
            lp,
            column,
            ep,
            row as HighsInt,
            &mut hint,
            FactorMatrix::of(&lp.a_matrix_),
            &basis.basic_index_,
        );
        debug_assert_eq!(hint, 0, "Forrest–Tomlin has no reinvert hint");
        self.info_.update_count += 1;
        self.info_.num_basic_logicals += HighsInt::from(enter >= lp.num_col_ as usize)
            - HighsInt::from(leave >= lp.num_col_ as usize);
        self.total_synthetic_tick_ += column.synthetic_tick + ep.synthetic_tick;
        Some(chosen)
    }

    fn set_node_moves(&mut self, lp: &HighsLp, requested: &HighsBasis) {
        let column_moves = requested
            .col_status
            .iter()
            .zip(lp.col_lower_.iter().zip(&lp.col_upper_))
            .map(|(&side, (&lo, &hi))| node_move(side, lo < hi, false));
        let row_moves = requested
            .row_status
            .iter()
            .zip(lp.row_lower_.iter().zip(&lp.row_upper_))
            .map(|(&side, (&lo, &hi))| node_move(side, lo < hi, true));
        for (movement, next) in self
            .basis_
            .nonbasic_move_
            .iter_mut()
            .zip(column_moves.chain(row_moves))
        {
            *movement = next;
        }
    }
}

fn node_move(side: HighsBasisStatus, ranged: bool, logical: bool) -> i8 {
    if !ranged {
        return K_NONBASIC_MOVE_ZE;
    }
    match (side, logical) {
        (HighsBasisStatus::Lower, false) | (HighsBasisStatus::Upper, true) => K_NONBASIC_MOVE_UP,
        (HighsBasisStatus::Upper, false) | (HighsBasisStatus::Lower, true) => K_NONBASIC_MOVE_DN,
        _ => K_NONBASIC_MOVE_ZE,
    }
}

#[cfg(test)]
mod tests {
    use super::{FactorMatrix, HVector, HighsInt, K_UPDATE_METHOD_FT};
    use crate::highs::Highs;
    use crate::lp_data::hconst::{HighsModelStatus, MatrixFormat};
    use crate::lp_data::highs_lp::HighsLp;
    use crate::lp_data::highs_status::HighsStatus;
    use crate::util::highs_sparse_matrix::HighsSparseMatrix;

    fn node_solver(scale: f64) -> Highs {
        let mut highs = Highs::new();
        for (key, value) in [("output_flag", false), ("rust_node_reoptimization", true)] {
            assert_eq!(highs.set_option_value_bool(key, value), HighsStatus::Ok);
        }
        for (key, value) in [
            ("solver", "simplex"),
            ("presolve", "off"),
            ("parallel", "off"),
        ] {
            assert_eq!(highs.set_option_value_string(key, value), HighsStatus::Ok);
        }
        for (key, value) in [("threads", 1), ("simplex_strategy", 1)] {
            assert_eq!(highs.set_option_value_int(key, value), HighsStatus::Ok);
        }
        assert_eq!(
            highs.pass_model_lp(HighsLp {
                num_col_: 3,
                num_row_: 2,
                col_cost_: vec![1., 3., 1.],
                col_lower_: vec![0.; 3],
                col_upper_: vec![10.; 3],
                row_lower_: vec![5. * scale, 4.],
                row_upper_: vec![5. * scale, 4.],
                a_matrix_: HighsSparseMatrix {
                    format_: MatrixFormat::Colwise,
                    num_col_: 3,
                    num_row_: 2,
                    start_: vec![0, 1, 3, 4],
                    index_: vec![0, 0, 1, 1],
                    value_: vec![scale, scale, 1., 1.],
                    ..HighsSparseMatrix::default()
                },
                ..HighsLp::default()
            }),
            HighsStatus::Ok
        );
        highs
    }

    #[test]
    fn sibling_factor_is_restored_and_coefficient_edits_invalidate_it() {
        let mut highs = node_solver(1.);
        let solve = |highs: &mut Highs, expected: &[f64]| {
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::Optimal);
            assert_eq!(highs.get_solution().col_value, expected);
        };
        solve(&mut highs, &[5., 0., 4.]);
        let parent = highs.get_basis().clone();
        assert_eq!(highs.change_col_bounds(0, 0., 2.), HighsStatus::Ok);
        solve(&mut highs, &[2., 3., 1.]);
        let child = highs.get_basis().clone();
        assert_eq!(highs.change_col_bounds(0, 0., 10.), HighsStatus::Ok);
        let update_limit = highs.ekk_instance_.info_.update_limit;
        highs.ekk_instance_.info_.update_limit = 1;
        assert_eq!(highs.set_basis(&parent, b"parent"), HighsStatus::Ok);
        assert!(!highs.has_invert());
        highs.ekk_instance_.info_.update_limit = update_limit;
        solve(&mut highs, &[5., 0., 4.]);

        assert_eq!(highs.change_col_bounds(0, 0., 2.), HighsStatus::Ok);
        assert_eq!(highs.set_basis(&child, b"child"), HighsStatus::Ok);
        assert!(highs.ekk_instance_.status_.has_invert);
        assert!(highs.ekk_instance_.node_reopt_stats.sibling_restores > 0);
        let before = highs.ekk_instance_.node_reopt_stats.clone();
        solve(&mut highs, &[2., 3., 1.]);
        assert_eq!(highs.get_info().simplex_iteration_count, 0);
        assert_eq!(
            highs.ekk_instance_.node_reopt_stats.dual_reuses,
            before.dual_reuses + 1
        );

        assert_eq!(highs.change_coeff(0, 0, 2.), HighsStatus::Ok);
        assert_eq!(highs.set_basis(&child, b"new-matrix"), HighsStatus::Ok);
        assert!(!highs.ekk_instance_.status_.has_invert);
        solve(&mut highs, &[2., 1., 3.]);
    }

    #[test]
    fn warm_bound_deltas_reuse_values_and_prices() {
        for scale in [1., 1024.] {
            let mut highs = node_solver(scale);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(highs.get_solution().col_value, [5., 0., 4.]);
            let root = highs.ekk_instance_.node_reopt_stats.clone();

            assert_eq!(highs.change_col_bounds(0, 0., 8.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(highs.get_info().simplex_iteration_count, 0);
            let basic_edit = highs.ekk_instance_.node_reopt_stats.clone();
            assert_eq!(basic_edit.primal_reuses, root.primal_reuses + 1);
            assert_eq!(basic_edit.dual_reuses, root.dual_reuses + 1);
            assert_eq!(basic_edit.delta_ftrans, root.delta_ftrans);

            assert_eq!(highs.change_col_bounds(1, 0.25, 10.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(highs.get_info().simplex_iteration_count, 0);
            assert_eq!(highs.get_solution().col_value, [4.75, 0.25, 3.75]);
            let nonbasic_edit = highs.ekk_instance_.node_reopt_stats.clone();
            assert_eq!(nonbasic_edit.primal_reuses, basic_edit.primal_reuses + 1);
            assert_eq!(nonbasic_edit.dual_reuses, basic_edit.dual_reuses + 1);
            assert_eq!(nonbasic_edit.delta_ftrans, basic_edit.delta_ftrans + 1);

            assert_eq!(highs.change_col_bounds(0, 0., 2.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert!(highs.get_info().simplex_iteration_count > 0);
            assert_eq!(highs.get_solution().col_value, [2., 3., 1.]);
            let child = highs.ekk_instance_.node_reopt_stats.clone();
            assert_eq!(
                child.first_rebuilds_saved,
                nonbasic_edit.first_rebuilds_saved + 1
            );
            assert_eq!(highs.change_col_bounds(2, 0., 9.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(highs.get_info().simplex_iteration_count, 0);
            assert_eq!(highs.get_solution().col_value, [2., 3., 1.]);
            let after_pivot = &highs.ekk_instance_.node_reopt_stats;
            assert_eq!(after_pivot.primal_reuses, child.primal_reuses + 1);
            assert_eq!(after_pivot.dual_reuses, child.dual_reuses + 1);
        }
    }

    #[test]
    fn queued_parent_restores_a_checkpoint_after_a_child_pivots() {
        for scale in [1., 1024.] {
            let mut highs = node_solver(scale);
            assert_eq!(highs.run(), HighsStatus::Ok);
            let parent = highs.get_basis().clone();
            assert_eq!(
                highs.set_option_value_bool("rust_node_keep_parent_basis", true),
                HighsStatus::Ok,
            );
            assert_eq!(highs.change_col_bounds(0, 0., 2.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert!(highs.get_info().simplex_iteration_count > 0);
            assert_eq!(highs.get_solution().col_value, [2., 3., 1.]);
            let child = highs.ekk_instance_.node_reopt_stats.clone();
            assert_eq!(child.prepared_snapshots, 1);

            assert_eq!(highs.change_col_bounds(0, 3., 10.), HighsStatus::Ok);
            assert_eq!(highs.set_basis(&parent, b"queued-parent"), HighsStatus::Ok);
            assert_eq!(highs.ekk_instance_.node_reopt_stats.sibling_restores, 1);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(highs.get_info().simplex_iteration_count, 0);
            assert_eq!(highs.get_solution().col_value, [5., 0., 4.]);
            let sibling = &highs.ekk_instance_.node_reopt_stats;
            assert_eq!(sibling.primal_reuses, child.primal_reuses + 1);
            assert_eq!(sibling.dual_reuses, child.dual_reuses + 1);
            assert_eq!(sibling.delta_ftrans, child.delta_ftrans);
        }
    }

    #[test]
    fn objective_changes_rebuild_prices_on_the_retained_factor() {
        for scale in [1., 1024.] {
            let mut highs = node_solver(scale);
            assert_eq!(highs.run(), HighsStatus::Ok);
            let old = highs.ekk_instance_.node_reopt_stats.clone();
            assert_eq!(highs.change_col_cost(0, -5.), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::Optimal);
            assert_eq!(highs.get_solution().col_value, [5., 0., 4.]);
            assert_eq!(highs.get_info().simplex_iteration_count, 0);
            let new = &highs.ekk_instance_.node_reopt_stats;
            assert_eq!(new.primal_reuses, old.primal_reuses + 1);
            assert_eq!(new.dual_rebuilds, old.dual_rebuilds + 1);
            assert_eq!(new.dual_reuses, old.dual_reuses);
            assert_eq!(new.factorizations, old.factorizations);
        }
    }

    #[test]
    fn batched_pricing_weights_match_individual_transpose_solves() {
        use crate::util::hfactor::HFactor;

        let n: HighsInt = 13;
        let mut start = vec![0];
        let mut index = Vec::new();
        let mut value = Vec::new();
        for col in 0..n {
            index.extend([col, (col + 1) % n, (col + n - 2) % n]);
            value.extend([2.0 + f64::from(col as i32) / 9.0, -0.25, 0.125]);
            start.push(index.len() as HighsInt);
        }
        let matrix = FactorMatrix {
            start: &start,
            index: &index,
            value: &value,
        };
        let mut factor = HFactor::new();
        factor.setup(n, n, matrix, 0.1, 1e-10, 0, None, true, K_UPDATE_METHOD_FT);
        let mut basis = (0..n).collect::<Vec<_>>();
        assert_eq!(factor.build(matrix, &mut basis, None), 0);
        let mut computed = vec![0.0; n as usize];
        assert!(factor.small_inverse_row_norms(&mut computed).is_some());
        let mut rhs = HVector::default();
        rhs.setup(n);
        for (row, weight) in computed.into_iter().enumerate() {
            rhs.clear();
            rhs.array[row] = 1.0;
            rhs.index[0] = row as HighsInt;
            rhs.count = 1;
            factor.btran_call(&mut rhs, 1.0, None);
            let expected = rhs.norm2();
            assert!((weight - expected).abs() <= 1e-12 * expected);
        }
    }

    #[test]
    fn restoring_a_nearby_basis_updates_scaled_steepest_edge_weights() {
        use super::{HVector, HighsBasisStatus};

        for scale in [1., 1024.] {
            let mut highs = node_solver(scale);
            assert_eq!(highs.run(), HighsStatus::Ok);
            let parent = highs.get_basis().clone();
            assert_eq!(highs.clear_solver(), HighsStatus::Ok);
            assert_eq!(highs.set_basis(&parent, b"fresh-parent"), HighsStatus::Ok);
            assert_eq!(highs.run(), HighsStatus::Ok);
            let mut child = parent;
            child.col_status[0] = HighsBasisStatus::Upper;
            child.col_status[1] = HighsBasisStatus::Basic;

            let rebuilt_weights = |solver: &Highs| {
                (0..2)
                    .map(|row| {
                        let mut ep = HVector::default();
                        ep.setup(2);
                        ep.index[0] = row as _;
                        ep.array[row] = 1.;
                        ep.count = 1;
                        solver
                            .ekk_instance_
                            .simplex_nla_
                            .btran_in_scaled_space(&mut ep, 0., None);
                        ep.norm2()
                    })
                    .collect::<Vec<_>>()
            };
            highs.ekk_instance_.dual_edge_weight_ = rebuilt_weights(&highs);
            highs.ekk_instance_.status_.has_dual_steepest_edge_weights = true;
            assert_eq!(highs.change_col_bounds(0, 0., 2.), HighsStatus::Ok);
            assert_eq!(highs.set_basis(&child, b"adjacent-child"), HighsStatus::Ok);
            assert!(highs.has_invert(), "scale={scale}");
            let expected = rebuilt_weights(&highs);
            for (&actual, &wanted) in highs.get_dual_edge_weights().unwrap().iter().zip(&expected) {
                assert!(
                    (actual - wanted).abs() <= 1e-8 * wanted.max(1.),
                    "{actual} != {wanted}"
                );
            }
            assert_eq!(highs.run(), HighsStatus::Ok);
            let x = &highs.get_solution().col_value;
            assert!((x[0] - 2.).abs() <= 1e-10);
            assert!((x[1] - 3.).abs() <= 1e-10);
            assert!((x[2] - 1.).abs() <= 1e-10);
        }
    }
}
