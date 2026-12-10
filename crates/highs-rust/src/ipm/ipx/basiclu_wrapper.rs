//! Numerical adapter in `highs/ipm/ipx/basiclu_wrapper.cc` and `lu_update.cc`.

use super::super::basiclu::basiclu_get_factors::ExportedFactors;
use super::super::basiclu::basiclu_object::{BasicLu, BasicLuError, FactorizationStatus};
use super::super::basiclu::lu_singletons::SingletonMatrix;
use super::super::basiclu::LuInt;
use super::sparse_matrix::remove_diagonal;

const LU_DEPENDENCY_TOL: f64 = 1e-3;
const LU_STABILITY_THRESHOLD: f64 = 1e-12;
const FT_DIAG_ERROR_TOL: f64 = 1e-8;

pub const TIME_INTERRUPT: LuInt = 999;

pub struct IpxBasicLu {
    kernel: BasicLu,
    dim: LuInt,
    updates: LuInt,
    fill_factor: f64,
}

impl IpxBasicLu {
    pub fn new(dim: LuInt) -> Result<Self, BasicLuError> {
        Ok(Self {
            kernel: BasicLu::with_initial_memory(dim, 1)?,
            dim,
            updates: 0,
            fill_factor: 0.0,
        })
    }

    pub fn factorize(
        &mut self,
        matrix: &SingletonMatrix<'_>,
        strict_abs_pivottol: bool,
        timed_out: impl FnMut() -> bool,
    ) -> Result<LuInt, BasicLuError> {
        self.updates = 0;
        // The reference also sets BASICLU_REMOVE_COLUMNS, whose slot is
        // unused by the factorization routines at this revision.
        self.kernel.options.abstol = if strict_abs_pivottol {
            LU_DEPENDENCY_TOL
        } else {
            1e-14
        };
        let status = self.kernel.factorize(matrix, timed_out)?;
        if status == FactorizationStatus::Timeout {
            return Ok(TIME_INTERRUPT);
        }
        let d = self.kernel.diagnostics().expect("completed factorization");
        self.fill_factor = (d.info.l_nz + d.info.u_nz + self.dim) as f64 / d.matrix_nz as f64;
        Ok(LuInt::from(d.residual.0 > LU_STABILITY_THRESHOLD)
            | (LuInt::from(status == FactorizationStatus::Singular) << 1))
    }

    /// Returns strict L, U, the row and column permutations and the dependent
    /// column positions in that permutation.
    pub fn get_factors(&mut self) -> Result<(ExportedFactors, Vec<LuInt>), BasicLuError> {
        let mut factors = self.kernel.get_factors()?;
        let removed = remove_diagonal(&mut factors.lower);
        debug_assert_eq!(removed, self.dim as usize);
        let rank = self.kernel.diagnostics().expect("fresh factors").rank;
        Ok((factors, (rank..self.dim).collect()))
    }

    pub fn solve_dense(
        &mut self,
        rhs: &[f64],
        lhs: &mut [f64],
        transpose: bool,
    ) -> Result<(), BasicLuError> {
        self.kernel
            .solve_dense(rhs, lhs, if transpose { b'T' } else { b'N' })
    }

    pub fn ftran_for_update(
        &mut self,
        index: &[LuInt],
        value: &[f64],
        solution: bool,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        self.kernel.prepare_update_entering(index, value, solution)
    }

    pub fn btran_for_update(
        &mut self,
        col: LuInt,
        solution: bool,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        self.kernel.prepare_update_leaving(col, solution)
    }

    pub fn update(&mut self, pivot: f64) -> Result<LuInt, BasicLuError> {
        self.updates += 1;
        match self.kernel.update(pivot) {
            Ok(()) => Ok(LuInt::from(
                self.kernel.update_statistics().pivot_error > FT_DIAG_ERROR_TOL,
            )),
            Err(BasicLuError::SingularUpdate) => Ok(-1),
            Err(err) => Err(err),
        }
    }

    pub fn need_fresh_factorization(&self) -> bool {
        self.kernel.forrest_update_count() == self.dim || self.kernel.update_cost() > 1.0
    }

    pub fn fill_factor(&self) -> f64 {
        self.fill_factor
    }

    pub fn pivot_tolerance(&self) -> f64 {
        self.kernel.options.reltol
    }

    pub fn set_pivot_tolerance(&mut self, tolerance: f64) {
        self.kernel.options.reltol = tolerance;
    }

    pub fn updates(&self) -> LuInt {
        self.updates
    }
}
