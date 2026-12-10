//! Owned BasicLU storage and operations corresponding to `basiclu_object.c`
//! and the typed state loaded by `lu_internal.c` (MIT).

use crate::cxx::cast::f64_to_highs_int;

use super::lu_build_factors::{lu_build_factors, BuildFactors, FactorIndices, FactorInfo};
use super::lu_condest::{lu_condest, TriangularMatrix};
use super::lu_factorize_bump::{lu_factorize_bump, BumpState, BumpStatus, SearchOptions};
use super::lu_garbage_perm::PivotHistory;
use super::lu_pivot::{Elimination, PivotOptions, PivotStats, PivotWorkspace};
use super::lu_residual_test::lu_residual_test;
use super::lu_setup_bump::{
    lu_setup_bump, BumpFile, BumpOptions, BumpPivots, BumpSetup, CountLists,
};
use super::lu_singletons::{lu_singletons, SingletonFactors, SingletonMatrix, SingletonResult};
use super::lu_solve_dense::{lu_solve_dense, DenseFactors};
use super::lu_solve_sparse::{lu_solve_sparse, SparseFactors, SparseSolveWorkspace};
use super::{u, LuInt};

pub struct BasicLuOptions {
    pub droptol: f64,
    pub abstol: f64,
    pub reltol: f64,
    pub nzbias: LuInt,
    pub maxsearch: LuInt,
    pub pad: LuInt,
    pub stretch: f64,
    pub compression_threshold: f64,
    pub sparse_threshold: f64,
    pub search_rows: bool,
    pub realloc_factor: f64,
}

impl Default for BasicLuOptions {
    fn default() -> Self {
        Self {
            droptol: 1e-20,
            abstol: 1e-14,
            reltol: 0.1,
            nzbias: 1,
            maxsearch: 3,
            pad: 4,
            stretch: 0.3,
            compression_threshold: 0.5,
            sparse_threshold: 0.05,
            search_rows: true,
            realloc_factor: 1.5,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BasicLuError {
    InvalidArgument,
    InvalidCall,
    MaximumUpdates,
    SingularUpdate,
    OutOfMemory,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FactorizationStatus {
    Ok,
    Singular,
    Timeout,
}

#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    pub rank: LuInt,
    pub matrix_nz: LuInt,
    pub bump_nz: LuInt,
    pub bump_size: LuInt,
    pub info: FactorInfo,
    pub pivot_stats: PivotStats,
    pub nfactorize: LuInt,
    pub l_condition: (f64, f64, f64),
    pub u_condition: (f64, f64, f64),
    pub residual: (f64, f64, f64),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FactorTask {
    None,
    Singletons,
    SetupBump,
    FactorizeBump,
    BuildFactors,
}

pub(super) struct IndexValue {
    pub index: Vec<LuInt>,
    pub value: Vec<f64>,
}

impl IndexValue {
    fn new(capacity: usize) -> Result<Self, BasicLuError> {
        Ok(Self {
            index: allocate(capacity)?,
            value: allocate(capacity)?,
        })
    }

    pub(super) fn grow(&mut self, additional: LuInt, factor: f64) -> Result<(), BasicLuError> {
        if additional <= 0 {
            return Ok(());
        }
        let current = self.index.len();
        let need = current
            .checked_add(u(additional))
            .ok_or(BasicLuError::OutOfMemory)?;
        let scaled = need as f64 * factor.max(1.0);
        if !scaled.is_finite() || scaled >= LuInt::MAX as f64 {
            return Err(BasicLuError::OutOfMemory);
        }
        let n = u(f64_to_highs_int(scaled));
        self.index
            .try_reserve_exact(n - current)
            .map_err(|_| BasicLuError::OutOfMemory)?;
        self.value
            .try_reserve_exact(n - current)
            .map_err(|_| BasicLuError::OutOfMemory)?;
        self.index.resize(n, 0);
        self.value.resize(n, 0.0);
        Ok(())
    }
}

pub(super) struct FactorMemory {
    pub l: IndexValue,
    pub u: IndexValue,
    pub l_begin_p: Vec<LuInt>,
    pub u_begin: Vec<LuInt>,
    pub pmap: Vec<LuInt>,
    pub qmap: Vec<LuInt>,
    pub col_pivot: Vec<f64>,
}

impl FactorMemory {
    fn borrow(&mut self) -> SingletonFactors<'_> {
        SingletonFactors {
            pinv: &mut self.pmap,
            qinv: &mut self.qmap,
            l_begin_p: &mut self.l_begin_p,
            u_begin: &mut self.u_begin,
            l_index: &mut self.l.index,
            l_value: &mut self.l.value,
            u_index: &mut self.u.index,
            u_value: &mut self.u.value,
            col_pivot: &mut self.col_pivot,
        }
    }
}

pub(super) struct FileMemory {
    pub data: IndexValue,
    pub begin: Vec<LuInt>,
    pub end: Vec<LuInt>,
    pub flink: Vec<LuInt>,
    pub blink: Vec<LuInt>,
}

impl FileMemory {
    pub(super) fn borrow(&mut self) -> BumpFile<'_> {
        BumpFile {
            begin: &mut self.begin,
            end: &mut self.end,
            flink: &mut self.flink,
            blink: &mut self.blink,
            index: &mut self.data.index,
            value: &mut self.data.value,
        }
    }
}

struct FactorCounts {
    col_flink: Vec<LuInt>,
    col_blink: Vec<LuInt>,
    row_flink: Vec<LuInt>,
    row_blink: Vec<LuInt>,
}

impl FactorCounts {
    fn borrow(&mut self) -> (CountLists<'_>, CountLists<'_>) {
        (
            CountLists {
                flink: &mut self.col_flink,
                blink: &mut self.col_blink,
            },
            CountLists {
                flink: &mut self.row_flink,
                blink: &mut self.row_blink,
            },
        )
    }
}

pub(super) struct Basis {
    pub factors: FactorMemory,
    pub file: FileMemory,
    counts: FactorCounts,
    pub pivots_row: Vec<LuInt>,
    pub pivots_col: Vec<LuInt>,
    pub p: Vec<LuInt>,
    pub l_begin: Vec<LuInt>,
    pub lt_begin: Vec<LuInt>,
    pub lt_begin_p: Vec<LuInt>,
    pub r_begin: Vec<LuInt>,
    pub row_pivot: Vec<f64>,
    pub eta_row: Vec<LuInt>,
}

impl Basis {
    pub(super) fn dense_factors(&self, nforrest: LuInt) -> DenseFactors<'_> {
        DenseFactors {
            p: &self.p,
            eta_row: &self.eta_row[..u(nforrest)],
            l_begin_p: &self.factors.l_begin_p,
            lt_begin_p: &self.lt_begin_p,
            u_begin: &self.factors.u_begin,
            r_begin: &self.r_begin,
            w_begin: &self.file.begin,
            w_end: &self.file.end,
            col_pivot: &self.factors.col_pivot,
            row_pivot: &self.row_pivot,
            l_index: &self.factors.l.index,
            l_value: &self.factors.l.value,
            u_index: &self.factors.u.index,
            u_value: &self.factors.u.value,
            w_index: &self.file.data.index,
            w_value: &self.file.data.value,
        }
    }
}

pub(super) struct SolveMemory {
    pub iwork1: Vec<LuInt>,
    pub stack: Vec<LuInt>,
    pub work0: Vec<f64>,
    pub work1: Vec<f64>,
    pub marked: Vec<LuInt>,
    pub cancelled: Vec<u64>,
    pub marker: LuInt,
    pub lhs: Vec<f64>,
    pub ilhs: Vec<LuInt>,
    pub nzlhs: LuInt,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateStatistics {
    pub nupdate_total: LuInt,
    pub nforrest_total: LuInt,
    pub nsymperm_total: LuInt,
    pub max_eta: f64,
    pub pivot_error: f64,
}

pub struct BasicLu {
    pub options: BasicLuOptions,
    pub(super) dim: LuInt,
    pub(super) basis: Basis,
    pub(super) memory: SolveMemory,
    pub(super) task: FactorTask,
    pub(super) bump: BumpState,
    pub(super) diagnostics: Option<Diagnostics>,
    pub(super) nfactorize: LuInt,
    pub(super) nupdate: LuInt,
    pub(super) updates: UpdateStatistics,
    pub(super) nforrest: LuInt,
    pub(super) pivot_len: LuInt,
    pub(super) ftran_for_update: LuInt,
    pub(super) btran_for_update: LuInt,
    pub(super) l_flops: f64,
    pub(super) u_flops: f64,
    pub(super) r_flops: f64,
    pub(super) update_cost_numer: f64,
    pub(super) update_cost_denom: f64,
}

pub(super) fn allocate<T: Default + Clone>(n: usize) -> Result<Vec<T>, BasicLuError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(n)
        .map_err(|_| BasicLuError::OutOfMemory)?;
    buffer.resize(n, T::default());
    Ok(buffer)
}

impl BasicLu {
    pub fn new(dim: LuInt) -> Result<Self, BasicLuError> {
        Self::with_initial_memory(dim, dim)
    }

    pub(crate) fn with_initial_memory(dim: LuInt, initial: LuInt) -> Result<Self, BasicLuError> {
        if dim < 0 || dim > (LuInt::MAX - 2) / 2 {
            return Err(BasicLuError::InvalidArgument);
        }
        let m = u(dim);
        let initial = u(initial);
        Ok(Self {
            options: BasicLuOptions::default(),
            dim,
            basis: Basis {
                factors: FactorMemory {
                    l: IndexValue::new(initial)?,
                    u: IndexValue::new(initial)?,
                    l_begin_p: allocate(m + 1)?,
                    u_begin: allocate(m + 1)?,
                    pmap: allocate(m)?,
                    qmap: allocate(m)?,
                    col_pivot: allocate(m)?,
                },
                file: FileMemory {
                    data: IndexValue::new(initial)?,
                    begin: allocate(2 * m + 1)?,
                    end: allocate(2 * m + 1)?,
                    flink: allocate(2 * m + 1)?,
                    blink: allocate(2 * m + 1)?,
                },
                counts: FactorCounts {
                    col_flink: allocate(2 * m + 2)?,
                    col_blink: allocate(2 * m + 2)?,
                    row_flink: allocate(2 * m + 2)?,
                    row_blink: allocate(2 * m + 2)?,
                },
                pivots_row: allocate(2 * m)?,
                pivots_col: allocate(2 * m)?,
                p: allocate(m)?,
                l_begin: allocate(m)?,
                lt_begin: allocate(m)?,
                lt_begin_p: allocate(m)?,
                r_begin: allocate(m + 1)?,
                row_pivot: allocate(m)?,
                eta_row: allocate(m)?,
            },
            memory: SolveMemory {
                iwork1: allocate(2 * m)?,
                stack: allocate(m)?,
                work0: allocate(m)?,
                work1: allocate(m)?,
                marked: allocate(m)?,
                cancelled: allocate(m)?,
                marker: 0,
                lhs: allocate(m)?,
                ilhs: allocate(m)?,
                nzlhs: 0,
            },
            task: FactorTask::None,
            bump: BumpState::new(0),
            diagnostics: None,
            nfactorize: 0,
            nupdate: -1,
            updates: UpdateStatistics::default(),
            nforrest: 0,
            pivot_len: 0,
            ftran_for_update: -1,
            btran_for_update: -1,
            l_flops: 0.0,
            u_flops: 0.0,
            r_flops: 0.0,
            update_cost_numer: 0.0,
            update_cost_denom: 1.0,
        })
    }

    pub fn reset(&mut self) {
        self.task = FactorTask::None;
        self.bump = BumpState::new(0);
        self.diagnostics = None;
        self.nupdate = -1;
        self.updates.max_eta = 0.0;
        self.updates.pivot_error = 0.0;
        self.nforrest = 0;
        self.pivot_len = 0;
        self.ftran_for_update = -1;
        self.btran_for_update = -1;
        self.l_flops = 0.0;
        self.u_flops = 0.0;
        self.r_flops = 0.0;
        self.update_cost_numer = 0.0;
        self.update_cost_denom = 1.0;
        self.memory.marker = 0;
        self.memory.marked.fill(0);
        self.memory.work0.fill(0.0);
    }

    pub fn update_statistics(&self) -> UpdateStatistics {
        self.updates
    }

    pub fn update_count(&self) -> LuInt {
        self.nupdate
    }

    pub fn forrest_update_count(&self) -> LuInt {
        self.nforrest
    }

    pub fn update_cost(&self) -> f64 {
        self.update_cost_numer / self.update_cost_denom
    }

    pub fn diagnostics(&self) -> Option<&Diagnostics> {
        self.diagnostics.as_ref()
    }

    pub fn factorize(
        &mut self,
        matrix: &SingletonMatrix<'_>,
        mut timed_out: impl FnMut() -> bool,
    ) -> Result<FactorizationStatus, BasicLuError> {
        self.reset();
        if self.dim == 0 {
            return Err(BasicLuError::InvalidCall);
        }
        self.validate_matrix(matrix)?;
        let m = self.dim;
        self.task = FactorTask::Singletons;
        let mut matrix_nz = 0;
        let mut bump_info = None;
        let mut stats = PivotStats::default();
        let info = loop {
            let storage = &mut self.basis;
            let file = &mut storage.file;
            let factors = &mut storage.factors;
            let work = &mut self.memory;
            let (l, u_add, w) = match self.task {
                FactorTask::Singletons => {
                    let (iset, queue) = work.iwork1.split_at_mut(u(m));
                    let mut workspace = super::lu_singletons::SingletonWorkspace {
                        begin: &mut file.begin,
                        index: &mut file.data.index,
                        value: &mut file.data.value,
                        iset,
                        queue,
                    };
                    match lu_singletons(
                        matrix,
                        &mut factors.borrow(),
                        &mut workspace,
                        self.options.nzbias,
                        self.options.abstol,
                        &mut timed_out,
                    ) {
                        SingletonResult::Ok {
                            rank,
                            matrix_nz: nnz,
                        } => {
                            self.bump = BumpState::new(rank);
                            matrix_nz = nnz;
                            self.task = FactorTask::SetupBump;
                            continue;
                        }
                        SingletonResult::Reallocate { l, u, w } => (l, u, w),
                        SingletonResult::InvalidArgument => {
                            return Err(BasicLuError::InvalidArgument)
                        }
                        SingletonResult::Timeout => return Ok(FactorizationStatus::Timeout),
                    }
                }
                FactorTask::SetupBump => {
                    let mut pivots = BumpPivots {
                        rank: self.bump.rank,
                        matrix_nz,
                        pinv: &factors.pmap,
                        qinv: &factors.qmap,
                        l_begin_p: &factors.l_begin_p,
                        u_begin: &factors.u_begin,
                        col_pivot: &mut factors.col_pivot,
                    };
                    let (mut col, mut row) = storage.counts.borrow();
                    let options = BumpOptions {
                        abstol: self.options.abstol,
                        pad: self.options.pad,
                        stretch: self.options.stretch,
                    };
                    match lu_setup_bump(
                        matrix,
                        &mut pivots,
                        &mut file.borrow(),
                        &mut col,
                        &mut row,
                        &mut work.marked,
                        &options,
                        &mut timed_out,
                    ) {
                        BumpSetup::Ok(info) => {
                            stats.min_colnz = info.min_colnz;
                            stats.min_rownz = info.min_rownz;
                            bump_info = Some(info);
                            self.task = FactorTask::FactorizeBump;
                            continue;
                        }
                        BumpSetup::Reallocate { w } => (0, 0, w),
                        BumpSetup::Timeout(_) => return Ok(FactorizationStatus::Timeout),
                    }
                }
                FactorTask::FactorizeBump => {
                    let (mut col, mut row) = storage.counts.borrow();
                    let mut view = factors.borrow();
                    let mut file = file.borrow();
                    let mut workspace = PivotWorkspace {
                        marked: &mut work.marked,
                        work: &mut work.work0,
                        cancelled: &mut work.cancelled,
                    };
                    let options = PivotOptions {
                        abstol: self.options.abstol,
                        droptol: self.options.droptol,
                        pad: self.options.pad,
                        stretch: self.options.stretch,
                    };
                    let search = SearchOptions {
                        maxsearch: self.options.maxsearch,
                        reltol: self.options.reltol,
                        search_rows: self.options.search_rows,
                    };
                    let mut elimination = Elimination {
                        factors: &mut view,
                        file: &mut file,
                        col: &mut col,
                        row: &mut row,
                        workspace: &mut workspace,
                        options: &options,
                        stats: &mut stats,
                    };
                    match lu_factorize_bump(
                        &mut elimination,
                        &mut self.bump,
                        &search,
                        &mut timed_out,
                    ) {
                        BumpStatus::Ok => {
                            self.task = FactorTask::BuildFactors;
                            continue;
                        }
                        BumpStatus::Reallocate { l, u, w } => (l, u, w),
                        BumpStatus::Timeout => return Ok(FactorizationStatus::Timeout),
                    }
                }
                FactorTask::BuildFactors => {
                    let mut indices = FactorIndices {
                        pivotrow: &mut storage.pivots_row,
                        pivotcol: &mut storage.pivots_col,
                        p: &mut storage.p,
                        l_begin: &mut storage.l_begin,
                        lt_begin: &mut storage.lt_begin,
                        lt_begin_p: &mut storage.lt_begin_p,
                        r_begin: &mut storage.r_begin,
                        row_pivot: &mut storage.row_pivot,
                    };
                    match lu_build_factors(
                        self.bump.rank,
                        &mut factors.borrow(),
                        &mut indices,
                        &mut file.borrow(),
                        &mut work.iwork1,
                        self.options.pad,
                        self.options.stretch,
                        &mut timed_out,
                    ) {
                        BuildFactors::Ok(summary) => break summary,
                        BuildFactors::Reallocate { l, u, w } => (l, u, w),
                        BuildFactors::Timeout(_) => return Ok(FactorizationStatus::Timeout),
                    }
                }
                FactorTask::None => unreachable!("a task remains until factors are built"),
            };
            factors.l.grow(l, self.options.realloc_factor)?;
            factors.u.grow(u_add, self.options.realloc_factor)?;
            file.data.grow(w, self.options.realloc_factor)?;
            file.end[u(2 * m)] = file.data.index.len() as LuInt;
        };
        self.finish_factorization(
            matrix,
            matrix_nz,
            bump_info.expect("bump setup"),
            info,
            stats,
        );
        if self.bump.rank == m {
            Ok(FactorizationStatus::Ok)
        } else {
            Ok(FactorizationStatus::Singular)
        }
    }

    fn validate_matrix(&self, matrix: &SingletonMatrix<'_>) -> Result<(), BasicLuError> {
        let n = u(self.dim);
        if matrix.begin.len() != n
            || matrix.end.len() != n
            || matrix.index.len() != matrix.value.len()
            || matrix.index.len() > u(LuInt::MAX)
        {
            return Err(BasicLuError::InvalidArgument);
        }
        if matrix
            .begin
            .iter()
            .zip(matrix.end)
            .any(|(&begin, &end)| begin < 0 || end < begin || u(end) > matrix.index.len())
        {
            return Err(BasicLuError::InvalidArgument);
        }
        Ok(())
    }

    fn finish_factorization(
        &mut self,
        matrix: &SingletonMatrix<'_>,
        matrix_nz: LuInt,
        bump: super::lu_setup_bump::BumpInfo,
        info: FactorInfo,
        stats: PivotStats,
    ) {
        self.task = FactorTask::None;
        self.nupdate = 0;
        self.nfactorize += 1;
        self.pivot_len = info.pivot_len;
        let b = &self.basis;
        let f = b.dense_factors(0);
        let l_condition = lu_condest(
            &TriangularMatrix {
                begin: &b.l_begin,
                index: f.l_index,
                value: f.l_value,
                pivot: None,
                perm: Some(f.p),
                upper: false,
            },
            &mut self.memory.work1,
        );
        let u_condition = lu_condest(
            &TriangularMatrix {
                begin: &f.u_begin[..u(self.dim)],
                index: f.u_index,
                value: f.u_value,
                pivot: Some(f.row_pivot),
                perm: Some(f.p),
                upper: true,
            },
            &mut self.memory.work1,
        );
        let residual = lu_residual_test(
            matrix,
            &f,
            self.bump.rank,
            &b.pivots_row,
            &b.pivots_col,
            &mut self.memory.work0,
            &mut self.memory.work1,
        );
        let factor_cost = 0.04 * self.dim as f64
            + 0.07 * matrix_nz as f64
            + 0.20 * bump.nz as f64
            + 0.20 * stats.nsearch_pivot as f64
            + 0.008 * stats.factor_flops as f64;
        self.update_cost_denom = factor_cost * 250.0;
        self.diagnostics = Some(Diagnostics {
            rank: self.bump.rank,
            matrix_nz,
            bump_nz: bump.nz,
            bump_size: bump.size,
            info,
            pivot_stats: stats,
            nfactorize: self.nfactorize,
            l_condition,
            u_condition,
            residual,
        });
    }

    pub fn solve_dense(
        &mut self,
        rhs: &[f64],
        lhs: &mut [f64],
        trans: u8,
    ) -> Result<(), BasicLuError> {
        let m = u(self.dim);
        if self.nupdate < 0 {
            return Err(BasicLuError::InvalidCall);
        }
        if rhs.len() != m || lhs.len() != m {
            return Err(BasicLuError::InvalidArgument);
        }
        let b = &mut self.basis;
        // The factor view borrows the numerical stores, never the pivot trail.
        let mut row = std::mem::take(&mut b.pivots_row);
        let mut col = std::mem::take(&mut b.pivots_col);
        let mut history = PivotHistory {
            col: &mut col,
            row: &mut row,
            marked: &mut self.memory.marked,
            len: self.pivot_len,
            marker: self.memory.marker,
        };
        lu_solve_dense(
            &b.dense_factors(self.nforrest),
            &mut history,
            &mut self.memory.work1,
            rhs,
            lhs,
            trans,
        );
        self.pivot_len = history.len;
        self.memory.marker = history.marker;
        b.pivots_row = row;
        b.pivots_col = col;
        Ok(())
    }

    pub(super) fn clear_lhs(&mut self) {
        let work = &mut self.memory;
        let nz = u(work.nzlhs);
        if nz > 0 {
            let sparse_count = f64_to_highs_int(self.options.sparse_threshold * self.dim as f64);
            if work.nzlhs <= sparse_count {
                for &i in &work.ilhs[..nz] {
                    work.lhs[u(i)] = 0.0;
                }
            } else {
                work.lhs.fill(0.0);
            }
            work.nzlhs = 0;
        }
    }

    pub fn solve_sparse(
        &mut self,
        pattern: &[LuInt],
        rhs: &[f64],
        trans: u8,
    ) -> Result<(&[LuInt], &[f64]), BasicLuError> {
        let m = u(self.dim);
        if self.nupdate < 0 {
            return Err(BasicLuError::InvalidCall);
        }
        if rhs.len() != pattern.len()
            || pattern.len() > m
            || pattern.iter().any(|&i| i < 0 || u(i) >= m)
        {
            return Err(BasicLuError::InvalidArgument);
        }
        self.clear_lhs();
        let b = &self.basis;
        let factors = SparseFactors {
            dense: b.dense_factors(self.nforrest),
            l_begin: &b.l_begin,
            lt_begin: &b.lt_begin,
            pmap: &b.factors.pmap,
            qmap: &b.factors.qmap,
            pivotcol: &b.pivots_col[..u(self.pivot_len)],
            pivotrow: &b.pivots_row[..u(self.pivot_len)],
            sparse_threshold: self.options.sparse_threshold,
            droptol: self.options.droptol,
        };
        let work = &mut self.memory;
        let mut scratch = SparseSolveWorkspace {
            indices: &mut work.iwork1,
            stack: &mut work.stack,
            work: &mut work.work0,
            marked: &mut work.marked,
            marker: &mut work.marker,
            l_flops: &mut self.l_flops,
            u_flops: &mut self.u_flops,
            r_flops: &mut self.r_flops,
            update_cost_numer: &mut self.update_cost_numer,
        };
        work.nzlhs = lu_solve_sparse(
            &factors,
            &mut scratch,
            pattern,
            rhs,
            &mut work.ilhs,
            &mut work.lhs,
            trans,
        );
        Ok((&work.ilhs[..u(work.nzlhs)], &work.lhs))
    }
}
