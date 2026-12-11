//! Crash basis construction and dependency handling from IPX `basis.cc` and
//! `starting_basis.cc` in HiGHS v1.16.1 (MIT).

use super::basiclu_wrapper::{IpxBasicLu, TIME_INTERRUPT};
use super::guess_basis::guess_basis;
use super::iterate::{Iterate, VariableState};
use super::model::Model;
use crate::ipm::basiclu::basiclu_get_factors::ExportedFactors;
use crate::ipm::basiclu::basiclu_object::BasicLuError;
use crate::ipm::basiclu::lu_singletons::SingletonMatrix;
use crate::ipm::basiclu::LuInt;

const DEPENDENCY_TOLERANCE: f64 = 1e-6;
const SPARSE_THRESHOLD: f64 = 0.1;

#[derive(Debug, PartialEq, Eq)]
pub enum BasisError {
    TimeLimit,
    Singular,
    IllConditioned,
    Factor(BasicLuError),
}

impl From<BasicLuError> for BasisError {
    fn from(error: BasicLuError) -> Self {
        Self::Factor(error)
    }
}

#[derive(Default)]
pub struct BasisInfo {
    pub repairs: i32,
    pub dependencies_rows: usize,
    pub dependencies_cols: usize,
    pub rows_inconsistent: bool,
    pub cols_inconsistent: bool,
    pub updates_start: usize,
}

pub struct Basis<'a> {
    model: &'a Model,
    pub columns: Vec<usize>,
    column_status: Vec<LuInt>,
    lu: IpxBasicLu,
    fresh: bool,
    pub factorizations: usize,
    pub updates: usize,
}

impl<'a> Basis<'a> {
    pub fn starting(
        model: &'a Model,
        point: &mut Iterate,
        mut timed_out: impl FnMut() -> bool,
    ) -> Result<(Self, BasisInfo), BasisError> {
        let mut info = BasisInfo::default();
        let weights: Vec<_> = (0..point.x.len())
            .map(|j| {
                if model.lower[j] == model.upper[j] {
                    0.0
                } else if point.state[j] == VariableState::Free {
                    f64::INFINITY
                } else {
                    1.0 / (point.zl[j] / point.xl[j] + point.zu[j] / point.xu[j]).sqrt()
                }
            })
            .collect();
        let mut basis = Self {
            model,
            columns: Vec::new(),
            column_status: vec![-1; weights.len()],
            lu: IpxBasicLu::new(model.num_rows as LuInt)?,
            fresh: false,
            factorizations: 0,
            updates: 0,
        };
        basis.lu.set_pivot_tolerance(0.0625);
        basis.to_slack()?;
        let guess = guess_basis(model, &weights, &mut timed_out).ok_or(BasisError::TimeLimit)?;
        basis.set_columns(guess);
        basis.factorize(true, &mut timed_out)?;
        basis.repair(&mut info, &mut timed_out)?;
        if info.repairs < 0 {
            basis.to_slack()?;
        }
        basis.pivot_free(&weights, &mut info, &mut timed_out)?;
        basis.pivot_fixed(&weights, &mut info, &mut timed_out)?;

        for (j, weight) in weights.into_iter().enumerate() {
            if weight == 0.0 || weight.is_infinite() {
                if basis.column_status[j] >= 0 {
                    basis.column_status[j] += model.num_rows as LuInt;
                } else {
                    basis.column_status[j] = -2;
                    if model.lower[j] == model.upper[j] {
                        make_fixed(point, j, model.lower[j]);
                    }
                }
            }
        }
        basis.postprocess(point, &info)?;
        Ok((basis, info))
    }

    pub fn status(&self, col: usize) -> i32 {
        let position = self.column_status[col];
        if position < 0 {
            position as i32
        } else {
            i32::from(position as usize >= self.model.num_rows)
        }
    }

    pub fn solve(&mut self, rhs: &[f64], transpose: bool) -> Result<Vec<f64>, BasisError> {
        let mut lhs = vec![0.0; rhs.len()];
        self.lu.solve_dense(rhs, &mut lhs, transpose)?;
        Ok(lhs)
    }

    fn to_slack(&mut self) -> Result<(), BasisError> {
        let n = self.model.num_cols;
        self.set_columns((n..n + self.model.num_rows).collect());
        self.factorize(false, &mut || false)
    }

    fn set_columns(&mut self, columns: Vec<usize>) {
        self.columns = columns;
        self.column_status.fill(-1);
        for (p, &j) in self.columns.iter().enumerate() {
            self.column_status[j] = p as LuInt;
        }
    }

    fn factorize(
        &mut self,
        crash: bool,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let csc = self.model.ai.csc();
        let begin: Vec<_> = self.columns.iter().map(|&j| csc.start[j]).collect();
        let end: Vec<_> = self.columns.iter().map(|&j| csc.start[j + 1]).collect();
        let matrix = SingletonMatrix {
            begin: &begin,
            end: &end,
            index: &csc.index,
            value: &csc.value,
        };
        loop {
            if timed_out() {
                return Err(BasisError::TimeLimit);
            }
            let flag = self.lu.factorize(&matrix, crash, &mut *timed_out)?;
            if flag == TIME_INTERRUPT {
                return Err(BasisError::TimeLimit);
            }
            self.factorizations += 1;
            self.fresh = true;
            if flag & 2 != 0 {
                let (factors, dependent) = self.lu.get_factors()?;
                for k in dependent {
                    let p = factors.col_perm[k as usize] as usize;
                    let j = self.model.num_cols + factors.row_perm[k as usize] as usize;
                    self.exchange_columns(p, j);
                }
                return if crash {
                    Ok(())
                } else {
                    Err(BasisError::Singular)
                };
            }
            if crash || flag & 1 == 0 || !self.tighten() {
                return Ok(());
            }
        }
    }

    fn tighten(&mut self) -> bool {
        let tolerance = self.lu.pivot_tolerance();
        let tighter = if tolerance <= 0.05 {
            0.1
        } else if tolerance <= 0.25 {
            0.3
        } else if tolerance <= 0.5 {
            0.9
        } else {
            return false;
        };
        self.lu.set_pivot_tolerance(tighter);
        true
    }

    fn exchange_columns(&mut self, p: usize, enter: usize) {
        let leave = std::mem::replace(&mut self.columns[p], enter);
        self.column_status[leave] = -1;
        self.column_status[enter] = p as LuInt;
    }

    fn exchange(
        &mut self,
        p: usize,
        col: usize,
        pivot: f64,
        crash: bool,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<bool, BasisError> {
        let flag = self.lu.update(pivot)?;
        if !crash && flag != 0 {
            if self.fresh && !self.tighten() {
                return Err(BasisError::IllConditioned);
            }
            self.factorize(false, timed_out)?;
            return Ok(false);
        }
        self.exchange_columns(p, col);
        self.updates += 1;
        self.fresh = false;
        if flag != 0 || self.lu.need_fresh_factorization() {
            self.factorize(crash, timed_out)?;
        }
        Ok(true)
    }

    fn repair(
        &mut self,
        info: &mut BasisInfo,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let m = self.model.num_rows;
        loop {
            if timed_out() {
                return Err(BasisError::TimeLimit);
            }
            let mut work: Vec<_> = (1..=m).map(|p| 1.0 / p as f64).collect();
            let mut previous = 0.0;
            let (p, row, pivot) = loop {
                let ftran = self.solve(&work, false)?;
                if ftran.iter().any(|a| !a.is_finite()) {
                    info.repairs = -1;
                    return Ok(());
                }
                let p = first_max(&ftran);
                work.fill(0.0);
                work[p] = 1.0;
                let btran = self.solve(&work, true)?;
                if btran.iter().any(|a| !a.is_finite()) {
                    info.repairs = -1;
                    return Ok(());
                }
                let row = first_max(&btran);
                let value = btran[row];
                if value.abs() <= 2.0 * previous {
                    break (p, row, value);
                }
                previous = value.abs();
                work[p] = 0.0;
                work[row] = 1.0;
            };
            if pivot.abs() < 1e5 {
                return Ok(());
            }
            let j = self.model.num_cols + row;
            if self.column_status[j] >= 0 {
                info.repairs = -2;
                return Ok(());
            }
            if info.repairs >= 200 {
                info.repairs = -3;
                return Ok(());
            }
            self.lu.btran_for_update(p as LuInt, false)?;
            let (rows, values) = self.model.ai.column(j);
            self.lu.ftran_for_update(rows, values, false)?;
            self.exchange(p, j, pivot, true, timed_out)?;
            info.repairs += 1;
        }
    }

    fn pivot_free(
        &mut self,
        weights: &[f64],
        info: &mut BasisInfo,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let mut remaining: Vec<_> = (0..weights.len())
            .filter(|&j| weights[j].is_infinite() && self.column_status[j] < 0)
            .collect();
        while let Some(&j) = remaining.last() {
            if timed_out() {
                return Err(BasisError::TimeLimit);
            }
            let (rows, values) = self.model.ai.column(j);
            let (indices, ftran) = self.lu.ftran_for_update(rows, values, true)?;
            let order = vector_order(indices, ftran.len());
            let best = largest(&order, ftran, |_, _| true);
            let nonfree = largest(&order, ftran, |p, _| {
                !weights[self.columns[p]].is_infinite()
            });
            let max_free = best.map_or(0.0, |p| ftran[p].abs());
            let max_nonfree = nonfree.map_or(0.0, |p| ftran[p].abs());
            let swap_free = max_free > 4.0 && max_nonfree < 1.0;
            let p = if swap_free {
                best.unwrap()
            } else if max_nonfree <= DEPENDENCY_TOLERANCE {
                let mut change = self.model.c[j];
                for &p in &order {
                    let basic = self.columns[p];
                    if weights[basic].is_infinite() {
                        change -= self.model.c[basic] * ftran[p];
                    }
                }
                info.cols_inconsistent |= change.abs() > DEPENDENCY_TOLERANCE;
                info.dependencies_cols += 1;
                remaining.pop();
                continue;
            } else {
                nonfree.unwrap()
            };
            let pivot = ftran[p];
            let leave = self.columns[p];
            self.lu.btran_for_update(p as LuInt, false)?;
            if self.exchange(p, j, pivot, false, timed_out)? {
                remaining.pop();
                if swap_free {
                    remaining.push(leave);
                }
                info.updates_start += 1;
            }
        }
        Ok(())
    }

    fn pivot_fixed(
        &mut self,
        weights: &[f64],
        info: &mut BasisInfo,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<(), BasisError> {
        let n = self.model.num_cols;
        let mut rhs = self.model.b.clone();
        let mut remaining = Vec::new();
        for (j, &weight) in weights.iter().enumerate() {
            let value = self.model.lower[j];
            if value == self.model.upper[j] && value != 0.0 {
                self.model.ai.scatter_column(j, -value, &mut rhs);
            }
            if j >= n && weight == 0.0 && self.column_status[j] >= 0 {
                remaining.push(j);
            }
        }
        while let Some(&j) = remaining.last() {
            if timed_out() {
                return Err(BasisError::TimeLimit);
            }
            let p = self.column_status[j] as usize;
            let (row, row_order, btran, order) = self.tableau(p, false)?;
            let best = largest(&row_order, &row, |k, _| k >= n || weights[k] != 0.0);
            let nonfixed = largest(&row_order, &row, |k, _| weights[k] != 0.0);
            let max = best.map_or(0.0, |k| row[k].abs());
            let max_nonfixed = nonfixed.map_or(0.0, |k| row[k].abs());
            let swap_fixed = max > 4.0 && max_nonfixed < 1.0;
            let enter = if swap_fixed {
                best.unwrap()
            } else if max_nonfixed <= DEPENDENCY_TOLERANCE {
                let change: f64 = order.iter().map(|&i| btran[i] * rhs[i]).sum();
                info.rows_inconsistent |= change.abs() > DEPENDENCY_TOLERANCE;
                info.dependencies_rows += 1;
                remaining.pop();
                continue;
            } else {
                let mut best = nonfixed.unwrap();
                let mut max_weight = 0.0;
                for k in row_order {
                    let value = row[k].abs();
                    let weight = value * weights[k];
                    if value >= 0.1 * max_nonfixed && weight > max_weight {
                        max_weight = weight;
                        best = k;
                    }
                }
                best
            };
            let (indices, values) = self.model.ai.column(enter);
            self.lu.ftran_for_update(indices, values, false)?;
            if self.exchange(p, enter, row[enter], false, timed_out)? {
                remaining.pop();
                if swap_fixed {
                    remaining.push(enter);
                }
                info.updates_start += 1;
            }
        }
        Ok(())
    }

    pub(super) fn tableau(
        &mut self,
        p: usize,
        ignore_fixed: bool,
    ) -> Result<(Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>), BasisError> {
        let n = self.model.num_cols;
        let variables = self.column_status.len();
        let cutoff = if ignore_fixed { -1 } else { -2 };
        let (indices, btran) = self.lu.btran_for_update(p as LuInt, true)?;
        let order = vector_order(indices, btran.len());
        let transpose = &self.model.ait;
        let entries = order
            .iter()
            .map(|&i| transpose.column(i).0.len())
            .sum::<usize>()
            / 2;
        let sparse = indices.len() as f64 <= SPARSE_THRESHOLD * btran.len() as f64
            && entries as f64 <= SPARSE_THRESHOLD * n as f64;
        let mut row = vec![0.0; variables];
        let mut pattern = Vec::new();
        if sparse {
            let mut marked = vec![false; variables];
            for &i in &order {
                let (columns, values) = transpose.column(i);
                for (&column, &value) in columns.iter().zip(values) {
                    let k = column as usize;
                    if self.column_status[k] < 0 && self.column_status[k] >= cutoff {
                        if !std::mem::replace(&mut marked[k], true) {
                            pattern.push(column);
                        }
                        row[k] += btran[i] * value;
                    }
                }
            }
        } else {
            for (k, value) in row.iter_mut().enumerate() {
                if self.column_status[k] < 0 && self.column_status[k] >= cutoff {
                    *value = self.model.ai.dot_column(k, btran);
                }
            }
        }
        let row_order = if sparse {
            vector_order(&pattern, row.len())
        } else {
            (0..row.len()).collect()
        };
        Ok((row, row_order, btran.to_vec(), order))
    }

    pub(super) fn ftran(&mut self, col: usize) -> Result<(Vec<f64>, Vec<usize>), BasisError> {
        let (rows, values) = self.model.ai.column(col);
        let (pattern, solution) = self.lu.ftran_for_update(rows, values, true)?;
        Ok((solution.to_vec(), vector_order(pattern, solution.len())))
    }

    pub(super) fn exchange_stable(
        &mut self,
        p: usize,
        col: usize,
        value: f64,
        prepare: i32,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<bool, BasisError> {
        if prepare > 0 {
            let (rows, values) = self.model.ai.column(col);
            self.lu.ftran_for_update(rows, values, false)?;
        } else if prepare < 0 {
            self.lu.btran_for_update(p as LuInt, false)?;
        }
        self.exchange(p, col, value, false, timed_out)
    }

    pub(super) fn factors(
        &mut self,
        timed_out: &mut impl FnMut() -> bool,
    ) -> Result<ExportedFactors, BasisError> {
        if !self.fresh {
            self.factorize(false, timed_out)?;
        }
        Ok(self.lu.get_factors()?.0)
    }

    pub(super) fn free_basic(&mut self, col: usize) {
        self.column_status[col] += self.model.num_rows as LuInt;
    }

    pub(super) fn fix_nonbasic(&mut self, col: usize) {
        self.column_status[col] = -2;
    }

    fn postprocess(&mut self, point: &mut Iterate, info: &BasisInfo) -> Result<(), BasisError> {
        let n = self.model.num_cols;
        let m = self.model.num_rows;
        let mut dx = vec![0.0; point.x.len()];
        let mut dy = vec![0.0; m];
        let mut redundant_columns = Vec::new();
        let mut redundant_rows = Vec::new();
        if info.dependencies_cols > 0 {
            let mut rhs = vec![0.0; m];
            for j in 0..n {
                if self.column_status[j] == -2 && point.state[j] == VariableState::Free {
                    dx[j] = -point.x[j];
                    self.model.ai.scatter_column(j, point.x[j], &mut rhs);
                    redundant_columns.push(j);
                }
            }
            let adjustment = self.solve(&rhs, false)?;
            for (&j, value) in self.columns.iter().zip(adjustment) {
                dx[j] = value;
            }
        }
        if info.dependencies_rows > 0 {
            for (p, &j) in self.columns.iter().enumerate() {
                if j >= n && self.model.lower[j] == self.model.upper[j] {
                    dy[p] = -point.y[j - n];
                    redundant_rows.push(j - n);
                }
            }
            dy = self.solve(&dy, true)?;
            for &i in &redundant_rows {
                dy[i] = -point.y[i];
            }
        }
        for (value, delta) in point.x.iter_mut().zip(dx).chain(point.y.iter_mut().zip(dy)) {
            *value += delta;
        }
        for j in redundant_columns {
            make_fixed(point, j, 0.0);
        }
        for i in redundant_rows {
            let j = n + i;
            point.xl[j] = f64::INFINITY;
            point.xu[j] = f64::INFINITY;
            point.zl[j] = 0.0;
            point.zu[j] = 0.0;
            point.state[j] = VariableState::ImpliedEquality;
        }
        Ok(())
    }
}

pub(super) fn make_fixed(point: &mut Iterate, j: usize, value: f64) {
    point.x[j] = value;
    point.xl[j] = 0.0;
    point.xu[j] = 0.0;
    point.zl[j] = 0.0;
    point.zu[j] = 0.0;
    point.state[j] = VariableState::Fixed;
}

fn vector_order(pattern: &[LuInt], dimension: usize) -> Vec<usize> {
    if pattern.len() as f64 <= SPARSE_THRESHOLD * dimension as f64 {
        pattern.iter().map(|&i| i as usize).collect()
    } else {
        (0..dimension).collect()
    }
}

fn largest(
    order: &[usize],
    values: &[f64],
    mut eligible: impl FnMut(usize, f64) -> bool,
) -> Option<usize> {
    let mut best = None;
    let mut maximum = 0.0;
    for &i in order {
        let magnitude = values[i].abs();
        if magnitude > maximum && eligible(i, magnitude) {
            best = Some(i);
            maximum = magnitude;
        }
    }
    best
}

fn first_max(values: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i].abs() > values[best].abs() {
            best = i;
        }
    }
    best
}
