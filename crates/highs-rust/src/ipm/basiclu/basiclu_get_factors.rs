//! Export a fresh BasicLU factorization as sorted CSC L and U, as in
//! `basiclu_get_factors.c` (MIT).

use super::basiclu_object::{allocate, BasicLu, BasicLuError};
use super::{u, LuInt};

#[derive(Debug)]
pub struct TriangularCsc {
    pub start: Vec<LuInt>,
    pub index: Vec<LuInt>,
    pub value: Vec<f64>,
}

impl TriangularCsc {
    fn new(m: usize, nz: usize) -> Result<Self, BasicLuError> {
        Ok(Self {
            start: allocate(m + 1)?,
            index: allocate(nz)?,
            value: allocate(nz)?,
        })
    }
}

/// `matrix[row_perm, col_perm] = lower * upper`, with BasicLU's unit
/// replacements for dependent columns if the factorization was singular.
#[derive(Debug)]
pub struct ExportedFactors {
    pub row_perm: Vec<LuInt>,
    pub col_perm: Vec<LuInt>,
    pub lower: TriangularCsc,
    pub upper: TriangularCsc,
}

impl BasicLu {
    pub fn get_factors(&mut self) -> Result<ExportedFactors, BasicLuError> {
        if self.nupdate != 0 {
            return Err(BasicLuError::InvalidCall);
        }
        let m = u(self.dim);
        let b = &self.basis;
        let info = self.diagnostics.expect("fresh valid factors").info;
        let mut row_perm = allocate(m)?;
        let mut col_perm = allocate(m)?;
        row_perm.copy_from_slice(&b.pivots_row[..m]);
        col_perm.copy_from_slice(&b.pivots_col[..m]);
        let mut lower = TriangularCsc::new(m, m + u(info.l_nz))?;
        let mut upper = TriangularCsc::new(m, m + u(info.u_nz))?;
        let f = b.dense_factors(0);
        let colptr = &mut self.memory.iwork1[..m];
        let mut put = 0;
        for k in 0..m {
            lower.start[k] = put as LuInt;
            lower.index[put] = k as LuInt;
            lower.value[put] = 1.0;
            put += 1;
            colptr[u(f.p[k])] = put as LuInt;
            put += u(f.l_begin_p[k + 1] - f.l_begin_p[k] - 1);
        }
        lower.start[m] = put as LuInt;
        for k in 0..m {
            let mut pos = u(f.lt_begin_p[k]);
            while f.l_index[pos] >= 0 {
                let ptr = &mut colptr[u(f.l_index[pos])];
                lower.index[u(*ptr)] = k as LuInt;
                lower.value[u(*ptr)] = f.l_value[pos];
                *ptr += 1;
                pos += 1;
            }
        }

        colptr.fill(0);
        for j in 0..m {
            for pos in u(f.w_begin[j])..u(f.w_end[j]) {
                colptr[u(f.w_index[pos])] += 1;
            }
        }
        put = 0;
        for k in 0..m {
            let j = u(col_perm[k]);
            upper.start[k] = put as LuInt;
            put += u(colptr[j]);
            colptr[j] = upper.start[k];
            upper.index[put] = k as LuInt;
            upper.value[put] = f.col_pivot[j];
            put += 1;
        }
        upper.start[m] = put as LuInt;
        for k in 0..m {
            let j = u(col_perm[k]);
            for pos in u(f.w_begin[j])..u(f.w_end[j]) {
                let ptr = &mut colptr[u(f.w_index[pos])];
                upper.index[u(*ptr)] = k as LuInt;
                upper.value[u(*ptr)] = f.w_value[pos];
                *ptr += 1;
            }
        }
        Ok(ExportedFactors {
            row_perm,
            col_perm,
            lower,
            upper,
        })
    }
}
