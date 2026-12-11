//! Variable-bound selection for cut transformations, HighsImplications.cpp (MIT).

use super::*;
use crate::lp_data::hstruct::HighsSolution;
use crate::mip::highs_node_queue::HighsNodeQueue;

impl HighsImplications {
    pub fn best_variable_bound(
        &self,
        col: HighsInt,
        is_upper: bool,
        point: &HighsSolution,
        base: &mut f64,
        domain: &BoundHistory<'_>,
        queue: &HighsNodeQueue,
    ) -> Option<(HighsInt, VarBound)> {
        let col = col as usize;
        let tolerance = domain.feasibility_tolerance();
        let (lo, hi) = domain.bounds();
        let width = hi[col] - lo[col];
        let scale = if width == K_HIGHS_INF {
            1.0
        } else {
            1.0 / width
        };
        let direction = if is_upper { 1.0 } else { -1.0 };
        let bounds = if is_upper {
            &self.vubs[col]
        } else {
            &self.vlbs[col]
        };
        let mut best = None::<(HighsInt, VarBound)>;
        let mut best_distance = K_HIGHS_INF;
        let mut best_nodes = 0;
        let mut best_endpoint = *base;
        bounds.for_each(|&bin, &bound| {
            if direction * bound.coef == K_HIGHS_INF || domain.fixed_value(bin).is_some() {
                return false;
            }
            debug_assert!(domain.is_binary(bin));
            let x = point.col_value[bin as usize];
            let value = x * bound.coef + bound.constant;
            let mut distance = max(0.0, direction * (value - point.col_value[col]));
            let branch_upper = (bound.coef > 0.0) == is_upper;
            let weakest_distance = tolerance + if branch_upper { 1.0 - x } else { x };
            let norm_square = 1.0 + bound.coef * bound.coef;
            if distance * distance > weakest_distance * weakest_distance * norm_square {
                return false;
            }
            distance *= scale;
            if distance > best_distance + tolerance {
                return false;
            }

            let endpoint = if is_upper {
                bound.min_value()
            } else {
                bound.max_value()
            };
            let nodes = queue.num_bound_changes(bin as usize, branch_upper);
            let better = if distance < best_distance - tolerance {
                true
            } else if nodes != best_nodes {
                nodes > best_nodes
            } else if direction * endpoint < direction * best_endpoint - tolerance {
                true
            } else if direction * endpoint > direction * best_endpoint + tolerance {
                false
            } else if let Some((best_bin, best_bound)) = best {
                let dual_change = point.col_dual[bin as usize] / bound.coef
                    - point.col_dual[best_bin as usize] / best_bound.coef;
                direction * dual_change > tolerance
            } else {
                false
            };
            if better {
                *base = value;
                best_endpoint = endpoint;
                best_distance = distance;
                best_nodes = nodes;
                best = Some((bin, bound));
            }
            false
        });
        best
    }
}
