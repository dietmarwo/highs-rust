//! Two-sided implication probing from HighsImplications.cpp (MIT).

use super::*;
use crate::cxx::algo::partition;
use crate::ext::pdqsort::pdqsort;
use crate::lp_data::hconst::K_HIGHS_I_INF;
use crate::mip::highs_pseudocost::HighsPseudocost;
use std::collections::BTreeMap;

#[derive(Default)]
struct TentativeFixings {
    order: Vec<HighsInt>,
    directions: BTreeMap<HighsInt, [Option<bool>; 2]>,
}

impl TentativeFixings {
    fn record(&mut self, trigger: CliqueVar, change: HighsDomainChange) {
        let flags = self.directions.entry(change.column).or_default();
        if *flags == [None, None] {
            self.order.push(change.column);
        }
        flags[usize::from(trigger.val)].get_or_insert(change.boundtype == HighsBoundType::Lower);
    }
}

impl HighsImplications {
    fn compute_implications(
        &mut self,
        trigger: CliqueVar,
        domain: &mut BoundHistory<'_>,
        cliques: &mut HighsCliqueTable,
        pseudocost: &mut HighsPseudocost,
        max_clique_entries: HighsInt,
        mut tentative: Option<&mut TentativeFixings>,
    ) -> Option<Vec<HighsDomainChange>> {
        domain.propagate_model_rows(cliques, Some(self));
        if domain.infeasible() || domain.fixed_value(trigger.col).is_some() {
            return None;
        }
        let mark = domain.changed_cols().len();
        let implication_start = domain.changes().len() + 1;
        if tentative.is_some() {
            domain.begin_dual_fix_probe();
        }
        let (boundtype, boundval) = if trigger.val {
            (HighsBoundType::Lower, 1.0)
        } else {
            (HighsBoundType::Upper, 0.0)
        };
        domain.change_bound_with_implications(
            HighsDomainChange {
                column: trigger.col,
                boundtype,
                boundval,
            },
            Reason::branching(),
            cliques,
            Some(self),
        );
        domain.propagate_model_rows(cliques, Some(self));
        let safe_end = if tentative.is_some() {
            domain.end_dual_fix_probe()
        } else {
            usize::MAX
        };
        if domain.infeasible() {
            domain.backtrack();
            domain.clear_changed_cols(mark);
            cliques.vertex_infeasible(domain, trigger, Some(self));
            return None;
        }
        let stack = &domain.changes()[implication_start..];
        let reasons = &domain.reasons()[implication_start..];
        pseudocost.add_inference_observation(
            trigger.col as usize,
            stack.len() as HighsInt,
            trigger.val,
        );
        let entries = cliques.num_entries();
        let original_stack = tentative.as_ref().map(|_| stack.to_vec());
        let mut implication_stack = Vec::with_capacity(stack.len());
        let mut safe_len = 0;
        for (index, (&change, reason)) in stack.iter().zip(reasons).enumerate() {
            if reason.kind == Reason::CLIQUE_TABLE
                && ((reason.index >> 1) == trigger.col || entries >= max_clique_entries)
            {
                continue;
            }
            implication_stack.push(change);
            safe_len += usize::from(implication_start + index < safe_end);
        }
        domain.backtrack();
        domain.clear_changed_cols(mark);
        if let (Some(tentative), Some(original_stack)) = (&mut tentative, original_stack) {
            for change in original_stack {
                if domain.is_binary(change.column) {
                    tentative.record(trigger, change);
                }
            }
        }
        let unsafe_nonbinary = partition(&mut implication_stack[safe_len..], |change| {
            !domain.is_binary(change.column)
        });
        implication_stack.truncate(safe_len + unsafe_nonbinary);
        let nonbinary = partition(&mut implication_stack[..safe_len], |change| {
            !domain.is_binary(change.column)
        });
        let mut clique = Vec::with_capacity(2);
        for &change in &implication_stack[nonbinary..safe_len] {
            clique.clear();
            clique.push(trigger);
            clique.push(CliqueVar {
                col: change.column,
                val: change.boundtype == HighsBoundType::Upper,
            });
            cliques.add_clique(domain, &mut clique, false, K_HIGHS_I_INF, Some(self));
            if domain.infeasible() || domain.fixed_value(trigger.col).is_some() {
                return None;
            }
        }
        implication_stack.drain(nonbinary..safe_len);
        let (lower, upper) = domain.bounds();
        let tolerance = domain.feasibility_tolerance();
        for change in &implication_stack[..nonbinary] {
            let col = change.column;
            let (on_lower, anchor) = match change.boundtype {
                HighsBoundType::Lower => (true, lower[col as usize]),
                HighsBoundType::Upper => (false, upper[col as usize]),
            };
            let integral = domain.variable_type(col) != HighsVarType::Continuous;
            if anchor.is_finite() || !trigger.val {
                let (coef, constant) = if trigger.val {
                    (change.boundval - anchor, anchor)
                } else {
                    (anchor - change.boundval, change.boundval)
                };
                let bound = VarBound {
                    coef,
                    constant,
                    origin: -1,
                };
                if on_lower {
                    self.add_vlb(col, trigger.col, bound, anchor, integral, tolerance);
                } else {
                    self.add_vub(col, trigger.col, bound, anchor, integral, tolerance);
                }
            }
        }
        self.has_probed[trigger.index()] = true;
        for change in &implication_stack[..nonbinary] {
            let mut implication = Implication {
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
            };
            match change.boundtype {
                HighsBoundType::Lower => implication.lb = change.boundval,
                HighsBoundType::Upper => implication.ub = change.boundval,
            }
            self.add_implication(trigger, change.column, implication);
        }
        pdqsort(&mut implication_stack, |a, b| a.column < b.column);
        Some(implication_stack)
    }

    /// Probe both literals and keep only their sound implications in the cache.
    pub fn probe(
        &mut self,
        col: HighsInt,
        domain: &mut BoundHistory<'_>,
        cliques: &mut HighsCliqueTable,
        pseudocost: &mut HighsPseudocost,
        nonzeros: HighsInt,
        dual_fixes: bool,
    ) -> Option<HighsInt> {
        let up = CliqueVar { col, val: true };
        let down = up.complement();
        if !domain.is_binary(col)
            || self.has_probed[up.index()]
            || self.has_probed[down.index()]
            || cliques.substitution(col).is_some()
        {
            return None;
        }
        let max_entries = nonzeros.saturating_add(100_000);
        let mut tentative = dual_fixes.then(TentativeFixings::default);
        let Some(up_changes) = self.compute_implications(
            up,
            domain,
            cliques,
            pseudocost,
            max_entries,
            tentative.as_mut(),
        ) else {
            return Some(0);
        };
        if cliques.substitution(col).is_some() {
            return Some(0);
        }
        let Some(down_changes) = self.compute_implications(
            down,
            domain,
            cliques,
            pseudocost,
            max_entries,
            tentative.as_mut(),
        ) else {
            return Some(0);
        };
        if cliques.substitution(col).is_some() {
            return Some(0);
        }
        if let Some(tentative) = tentative {
            for target in tentative.order {
                if !domain.is_binary(target)
                    || self.substitutions.iter().any(|sub| sub.substcol == target)
                {
                    continue;
                }
                let [Some(down_value), Some(up_value)] = tentative.directions[&target] else {
                    continue;
                };
                if down_value == up_value {
                    domain.fix_col_with_model_rows(
                        target,
                        f64::from(u8::from(down_value)),
                        cliques,
                        Some(self),
                    );
                } else if !cliques.is_full() {
                    for (literal, impossible) in [(up, !up_value), (down, !down_value)] {
                        let mut clique = vec![
                            literal,
                            CliqueVar {
                                col: target,
                                val: impossible,
                            },
                        ];
                        cliques.add_clique(domain, &mut clique, false, K_HIGHS_I_INF, Some(self));
                    }
                }
                if domain.infeasible() {
                    return Some(0);
                }
            }
        }
        let mut reductions: HighsInt = 0;
        let (mut u, mut d) = (0, 0);
        while u < up_changes.len() && d < down_changes.len() {
            let up_col = up_changes[u].column;
            let down_col = down_changes[d].column;
            if up_col < down_col {
                u += 1;
                continue;
            }
            if down_col < up_col {
                d += 1;
                continue;
            }
            let target = up_col;
            let index = target as usize;
            let (lo, hi) = domain.bounds();
            let mut up_bounds = [lo[index], hi[index]];
            let mut down_bounds = up_bounds;
            for (bounds, changes, cursor) in [
                (&mut down_bounds, &down_changes, &mut d),
                (&mut up_bounds, &up_changes, &mut u),
            ] {
                while let Some(change) = changes.get(*cursor).filter(|c| c.column == target) {
                    match change.boundtype {
                        HighsBoundType::Lower => bounds[0] = bounds[0].max(change.boundval),
                        HighsBoundType::Upper => bounds[1] = bounds[1].min(change.boundval),
                    }
                    *cursor += 1;
                }
            }
            if self.substitutions.iter().any(|sub| sub.substcol == target) || lo[index] == hi[index]
            {
                continue;
            }
            let scale = up_bounds[0] - down_bounds[0];
            if up_bounds[0] == up_bounds[1]
                && down_bounds[0] == down_bounds[1]
                && scale.abs() > domain.feasibility_tolerance()
            {
                self.substitutions.push(HighsSubstitution {
                    substcol: target,
                    staycol: col,
                    offset: down_bounds[0],
                    scale,
                });
                reductions += 1;
            } else {
                for (boundtype, boundval, tighter) in [
                    (
                        HighsBoundType::Lower,
                        up_bounds[0].min(down_bounds[0]),
                        up_bounds[0].min(down_bounds[0]) > lo[index],
                    ),
                    (
                        HighsBoundType::Upper,
                        up_bounds[1].max(down_bounds[1]),
                        up_bounds[1].max(down_bounds[1]) < hi[index],
                    ),
                ] {
                    if tighter {
                        domain.change_bound_with_implications(
                            HighsDomainChange {
                                column: target,
                                boundtype,
                                boundval,
                            },
                            Reason::unspecified(),
                            cliques,
                            Some(self),
                        );
                        reductions += 1;
                        if domain.infeasible() {
                            return Some(reductions);
                        }
                    }
                }
            }
        }
        Some(reductions)
    }
}
