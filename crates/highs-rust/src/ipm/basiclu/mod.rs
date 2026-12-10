//! BasicLU (Copyright (C) 2016-2018 ERGO-Code), as bundled in HiGHS (MIT).

pub mod basiclu_get_factors;
pub mod basiclu_object;
pub mod lu_build_factors;
pub mod lu_condest;
pub mod lu_dfs;
pub mod lu_factorize_bump;
pub mod lu_file;
pub mod lu_garbage_perm;
pub mod lu_list;
pub mod lu_markowitz;
pub mod lu_matrix_norm;
pub mod lu_pivot;
pub mod lu_residual_test;
pub mod lu_setup_bump;
pub mod lu_singletons;
pub mod lu_solve_dense;
pub mod lu_solve_for_update;
pub mod lu_solve_sparse;
pub mod lu_solve_symbolic;
pub mod lu_solve_triangular;
pub mod lu_update;

pub type LuInt = crate::util::highs_int::HighsInt;

fn u(i: LuInt) -> usize {
    i as usize
}
