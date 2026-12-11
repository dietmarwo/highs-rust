//! Cached implications and variable bounds from
//! `highs/mip/HighsImplications.{h,cpp}` (MIT).

use crate::cxx::{max, min};
use crate::lp_data::hconst::{HighsVarType, K_HIGHS_INF, K_HIGHS_TINY};
use crate::util::highs_cdouble::HighsCDouble;
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::HighsInt;

use super::highs_clique_table::{CliqueVar, HighsCliqueTable};
use super::highs_cut_pool::HighsCutPool;
use super::highs_domain::{BoundHistory, Reason};
use super::highs_domain_change::{HighsBoundType, HighsDomainChange, HighsSubstitution};

mod probing;
mod selection;

#[derive(Clone, Copy, Debug)]
pub struct Implication {
    pub lb: f64,
    pub ub: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct VarBound {
    pub coef: f64,
    pub constant: f64,
    pub origin: HighsInt,
}

impl VarBound {
    pub fn min_value(self) -> f64 {
        let v = min(self.coef, 0.0);
        if self.constant.abs() >= K_HIGHS_INF || v.abs() >= K_HIGHS_INF {
            return self.constant + v;
        }
        (HighsCDouble::new(self.constant) + v).to_f64()
    }

    pub fn max_value(self) -> f64 {
        let v = max(self.coef, 0.0);
        if self.constant.abs() >= K_HIGHS_INF || v.abs() >= K_HIGHS_INF {
            return self.constant + v;
        }
        (HighsCDouble::new(self.constant) + v).to_f64()
    }
}

pub struct HighsImplications {
    implications: Vec<HighsHashTree<HighsInt, Implication>>,
    reverse: Vec<HighsHashTree<HighsInt, bool>>,
    num_implications: i64,
    num_varbounds: i64,
    max_varbounds: i64,
    vubs: Vec<HighsHashTree<HighsInt, VarBound>>,
    vlbs: Vec<HighsHashTree<HighsInt, VarBound>>,
    row_to_varbounds: Vec<HighsHashTree<HighsInt, HighsInt>>,
    substitutions: Vec<HighsSubstitution>,
    has_probed: Vec<bool>,
}

impl HighsImplications {
    pub fn new(ncols: usize, nrows: usize) -> Self {
        Self {
            implications: vec![HighsHashTree::default(); 2 * ncols],
            reverse: vec![HighsHashTree::default(); ncols],
            num_implications: 0,
            num_varbounds: 0,
            max_varbounds: 5_000_000 + 10 * ncols as i64,
            vubs: vec![HighsHashTree::default(); ncols],
            vlbs: vec![HighsHashTree::default(); ncols],
            row_to_varbounds: vec![HighsHashTree::default(); nrows],
            substitutions: Vec::new(),
            has_probed: vec![false; 2 * ncols],
        }
    }

    /// Rebuild the implication stores after HPresolve::shrinkProblem. The
    /// bounds and transformability tests use the newly compressed model.
    pub fn rebuild(
        &mut self,
        new_col: &[HighsInt],
        new_row: &[HighsInt],
        index_maps: &crate::presolve::highs_postsolve_stack::PostsolveIndexMaps,
        domain: &BoundHistory<'_>,
    ) {
        let (lo, hi) = domain.bounds();
        let mut next = Self::new(lo.len(), index_maps.rows().len());
        next.max_varbounds = self.max_varbounds;
        let feastol = domain.feasibility_tolerance();
        let is_integer = |col| domain.variable_type(col) != HighsVarType::Continuous;
        let keep = |col| col != -1 && index_maps.is_col_linearly_transformable(col);
        let map_origin = |old| if old == -1 { -1 } else { new_row[old as usize] };
        assert_eq!(new_col.len(), self.vubs.len());
        for (old, &col) in new_col.iter().enumerate() {
            if !keep(col) {
                continue;
            }
            self.vubs[old].for_each(|&bin, &bound| {
                let bin = new_col[bin as usize];
                if keep(bin) && domain.is_binary(bin) {
                    next.add_vub(
                        col,
                        bin,
                        VarBound {
                            origin: map_origin(bound.origin),
                            ..bound
                        },
                        hi[col as usize],
                        is_integer(col),
                        feastol,
                    );
                }
                false
            });
            self.vlbs[old].for_each(|&bin, &bound| {
                let bin = new_col[bin as usize];
                if keep(bin) && domain.is_binary(bin) {
                    next.add_vlb(
                        col,
                        bin,
                        VarBound {
                            origin: map_origin(bound.origin),
                            ..bound
                        },
                        lo[col as usize],
                        is_integer(col),
                        feastol,
                    );
                }
                false
            });
            if domain.is_binary(col) {
                for val in [false, true] {
                    let old_trigger = CliqueVar {
                        col: old as HighsInt,
                        val,
                    };
                    self.implications[old_trigger.index()].for_each(|&affected, &implic| {
                        let affected = new_col[affected as usize];
                        if keep(affected) {
                            next.add_implication(CliqueVar { col, val }, affected, implic);
                        }
                        false
                    });
                }
            }
        }
        *self = next;
    }

    pub fn num_implications(&self) -> HighsInt {
        self.num_implications as HighsInt
    }

    /// Separate cached binary implications in the serial LP's fractional order.
    pub fn separate_cached_bounds(
        &self,
        fractional: &[(HighsInt, f64)],
        point: &[f64],
        global: &BoundHistory<'_>,
        cuts: &mut HighsCutPool,
        model_rows: HighsInt,
        model_nonzeros: HighsInt,
    ) -> usize {
        let (lower, upper) = global.bounds();
        let tolerance = global.feasibility_tolerance();
        let mut added = 0;
        for &(bin, _) in fractional {
            if !global.is_binary(bin) {
                continue;
            }
            for val in [false, true] {
                let trigger = CliqueVar { col: bin, val };
                self.implications[trigger.index()].for_each(|&col, &implication| {
                    let i = col as usize;
                    let integral = global.variable_type(col) != HighsVarType::Continuous;
                    let mut add = |coefficient: f64, slope: f64, rhs: f64| {
                        if slope.is_finite() && rhs.is_finite()
                            && point[i] * coefficient + point[bin as usize] * slope - rhs > tolerance
                        {
                            let cut = cuts.add_cut(model_rows, model_nonzeros, &mut [col, bin],
                                                   &mut [coefficient, slope], rhs, integral, false, false);
                            added += usize::from(cut.is_some());
                        }
                    };
                    if implication.ub + tolerance < upper[i] {
                        let (slope, rhs) = if val { (upper[i] - implication.ub, upper[i]) }
                        else { (implication.ub - upper[i], implication.ub) };
                        add(1.0, slope, rhs);
                    }
                    if implication.lb - tolerance > lower[i] {
                        let (slope, rhs) = if val { (implication.lb - lower[i], -lower[i]) }
                        else { (lower[i] - implication.lb, -implication.lb) };
                        add(-1.0, slope, rhs);
                    }
                    false
                });
            }
        }
        added
    }

    pub fn too_many_var_bounds(&self) -> bool {
        self.num_varbounds >= self.max_varbounds
    }

    pub fn num_var_bounds(&self) -> i64 {
        self.num_varbounds
    }

    pub fn substitutions(&self) -> &[HighsSubstitution] {
        &self.substitutions
    }

    pub fn add_implication(&mut self, trigger: CliqueVar, col: HighsInt, implic: Implication) {
        let (old, inserted) = self.implications[trigger.index()].insert_or_get(col, implic);
        if !inserted {
            if old.lb == -K_HIGHS_INF && implic.lb != -K_HIGHS_INF {
                self.num_implications += 1;
            }
            if old.ub == K_HIGHS_INF && implic.ub != K_HIGHS_INF {
                self.num_implications += 1;
            }
            old.lb = max(implic.lb, old.lb);
            old.ub = min(implic.ub, old.ub);
        } else {
            self.num_implications += i64::from(implic.lb != -K_HIGHS_INF);
            self.num_implications += i64::from(implic.ub != K_HIGHS_INF);
        }
        self.reverse[col as usize].insert(trigger.col, false);
    }

    pub fn strengthen_var_bound(bound: &mut VarBound, multiplier: HighsInt) {
        if bound.coef.abs() == K_HIGHS_INF || bound.constant.abs() == K_HIGHS_INF {
            return;
        }
        let multiplier = multiplier as f64;
        let down_rhs = (multiplier * bound.constant).floor();
        let f0 = multiplier * bound.constant - down_rhs;
        if f0 < 0.005 || f0 > 0.995 {
            return;
        }
        let down_aj = (-multiplier * bound.coef + K_HIGHS_TINY).floor();
        let fj = -multiplier * bound.coef - down_aj;
        bound.constant = multiplier * down_rhs;
        bound.coef = -multiplier * (down_aj + max(fj - f0, 0.0) / (1.0 - f0));
    }

    pub fn row_modified(&mut self, row: HighsInt) {
        let origins = &mut self.row_to_varbounds[row as usize];
        origins.for_each(|&col, &binary| {
            if let Some(vb) = self.vlbs[col as usize].find_mut(&binary) {
                if vb.origin == row {
                    vb.origin = -1;
                }
            }
            if let Some(vb) = self.vubs[col as usize].find_mut(&binary) {
                if vb.origin == row {
                    vb.origin = -1;
                }
            }
            false
        });
        origins.clear();
    }

    pub fn add_vub(
        &mut self,
        col: HighsInt,
        binary: HighsInt,
        mut bound: VarBound,
        col_upper: f64,
        integral: bool,
        feastol: f64,
    ) {
        debug_assert!(bound.coef.abs() != K_HIGHS_INF || bound.constant.abs() != K_HIGHS_INF);
        if self.num_varbounds >= self.max_varbounds {
            return;
        }
        if integral {
            Self::strengthen_var_bound(&mut bound, 1);
            if bound.coef == 0.0 {
                return;
            }
        }
        let min_bound = bound.min_value();
        if min_bound >= col_upper - feastol {
            return;
        }
        let (current, added) = self.vubs[col as usize].insert_or_get(binary, bound);
        if added {
            self.num_varbounds += 1;
        } else if min_bound < current.min_value() - feastol {
            *current = bound;
        }
        if bound.origin >= 0 {
            self.row_to_varbounds[bound.origin as usize].insert(col, binary);
        }
    }

    pub fn add_vlb(
        &mut self,
        col: HighsInt,
        binary: HighsInt,
        mut bound: VarBound,
        col_lower: f64,
        integral: bool,
        feastol: f64,
    ) {
        debug_assert!(bound.coef.abs() != K_HIGHS_INF || bound.constant.abs() != K_HIGHS_INF);
        if self.num_varbounds >= self.max_varbounds {
            return;
        }
        if integral {
            Self::strengthen_var_bound(&mut bound, -1);
            if bound.coef == 0.0 {
                return;
            }
        }
        let max_bound = bound.max_value();
        if max_bound <= col_lower + feastol {
            return;
        }
        let (current, added) = self.vlbs[col as usize].insert_or_get(binary, bound);
        if added {
            self.num_varbounds += 1;
        } else if max_bound > current.max_value() + feastol {
            *current = bound;
        }
        if bound.origin >= 0 {
            self.row_to_varbounds[bound.origin as usize].insert(col, binary);
        }
    }

    pub fn reindex_rows(&mut self, nrows: usize, new_row_index: &[HighsInt]) {
        self.row_to_varbounds.clear();
        self.row_to_varbounds
            .resize_with(nrows, HighsHashTree::default);
        for col in 0..self.vlbs.len() {
            for bounds in [&mut self.vlbs[col], &mut self.vubs[col]] {
                bounds.for_each_mut(|&binary, v| {
                    if v.origin >= 0 {
                        v.origin = new_row_index[v.origin as usize];
                        if v.origin >= 0 {
                            self.row_to_varbounds[v.origin as usize]
                                .insert(col as HighsInt, binary);
                        }
                    }
                });
            }
        }
    }

    pub fn column_transformed(&mut self, col: HighsInt, scale: f64, constant: f64) {
        self.reverse[col as usize].for_each(|&binary, _| {
            for val in [false, true] {
                let trigger = CliqueVar { col: binary, val };
                if let Some(implc) = self.implications[trigger.index()].find_mut(&col) {
                    if scale < 0.0 {
                        std::mem::swap(&mut implc.lb, &mut implc.ub);
                    }
                    implc.lb -= constant;
                    implc.lb /= scale;
                    implc.ub -= constant;
                    implc.ub /= scale;
                }
            }
            false
        });

        let index = col as usize;
        if scale < 0.0 {
            std::mem::swap(&mut self.vubs[index], &mut self.vlbs[index]);
        }
        for bounds in [&mut self.vlbs[index], &mut self.vubs[index]] {
            bounds.for_each_mut(|_, bound| {
                bound.constant -= constant;
                bound.constant /= scale;
                bound.coef /= scale;
            });
        }

        for s in &mut self.substitutions {
            if s.substcol == col {
                s.offset -= constant;
                s.offset /= scale;
                s.scale /= scale;
            }
        }
    }

    pub fn vlbs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vlbs[col as usize]
    }

    pub fn vubs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vubs[col as usize]
    }

    pub fn row_varbounds(&self, row: HighsInt) -> &HighsHashTree<HighsInt, HighsInt> {
        &self.row_to_varbounds[row as usize]
    }

    pub fn apply_implications(
        &self,
        domain: &mut BoundHistory<'_>,
        fixed: CliqueVar,
        cliques: &HighsCliqueTable,
    ) {
        let reason = Reason {
            kind: Reason::CLIQUE_TABLE,
            index: fixed.index() as HighsInt,
        };
        let feastol = domain.feasibility_tolerance();
        self.implications[fixed.index()].for_each(|&column, implication| {
            let col = column as usize;
            let (lower, upper) = domain.bounds();
            if lower[col] == upper[col] {
                return false;
            }
            let integral = domain.variable_type(column) != HighsVarType::Continuous;
            if (!integral && implication.lb > upper[col] - feastol)
                || (integral && implication.lb > lower[col] + feastol)
            {
                domain.change_bound_with_implications(
                    HighsDomainChange {
                        column,
                        boundval: implication.lb,
                        boundtype: HighsBoundType::Lower,
                    },
                    reason,
                    cliques,
                    Some(self),
                );
                if domain.infeasible() {
                    return true;
                }
            }
            let (lower, upper) = domain.bounds();
            if (!integral && implication.ub < lower[col] + feastol)
                || (integral && implication.ub < upper[col] - feastol)
            {
                domain.change_bound_with_implications(
                    HighsDomainChange {
                        column,
                        boundval: implication.ub,
                        boundtype: HighsBoundType::Upper,
                    },
                    reason,
                    cliques,
                    Some(self),
                );
            }
            domain.infeasible()
        });
    }
}
