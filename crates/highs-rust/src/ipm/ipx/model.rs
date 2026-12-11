//! Computational-form model and interior postsolve from HiGHS v1.16.1
//! ipm/ipx/model.cc (MIT). Crossover uses a separate basic-solution path.

use super::sparse_matrix::SparseMatrix;
use crate::cxx::math::{frexp, ldexp};
use crate::ipm::basiclu::basiclu_get_factors::TriangularCsc;
use crate::ipm::basiclu::lu_singletons::SingletonMatrix;
use crate::ipm::basiclu::LuInt;
use crate::ipm::ipx_wrapper::IpxData;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy)]
pub enum Dualize {
    Never,
    Always,
    Lukas,
    Filippo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
    Dimension,
    Vector,
    Matrix,
}

pub struct Model {
    pub ai: SparseMatrix,
    pub ait: SparseMatrix,
    pub num_rows: usize,
    pub num_cols: usize,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub offset: f64,
    pub dualized: bool,
    pub dense_columns: usize,
    pub dense_threshold: usize,
    pub norm_c: f64,
    pub norm_bounds: f64,
    scaled_lower: Vec<f64>,
    row_type: Vec<u8>,
    boxed: Vec<usize>,
    flipped: Vec<usize>,
    col_scale: Vec<f64>,
    row_scale: Vec<f64>,
}

pub struct InteriorIterate<'a> {
    pub x: &'a [f64],
    pub xl: &'a [f64],
    pub xu: &'a [f64],
    pub y: &'a [f64],
    pub zl: &'a [f64],
    pub zu: &'a [f64],
}

pub struct InteriorPoint {
    pub x: Vec<f64>,
    pub lower_slack: Vec<f64>,
    pub upper_slack: Vec<f64>,
    pub slack: Vec<f64>,
    pub y: Vec<f64>,
    pub lower_dual: Vec<f64>,
    pub upper_dual: Vec<f64>,
}

impl Model {
    pub fn load(data: &IpxData, scale: bool, dualize: Dualize) -> Result<Self, LoadError> {
        let m = data.rhs.len();
        let n = data.cost.len();
        check_input(data, m, n)?;
        let starts = &data.matrix.start;
        let a = SparseMatrix::from_columns(
            m,
            &SingletonMatrix {
                begin: &starts[..n],
                end: &starts[1..],
                index: &data.matrix.index,
                value: &data.matrix.value,
            },
        );
        let mut a = a.into_csc();
        let mut cost = data.cost.clone();
        let mut rhs = data.rhs.clone();
        let mut lower = data.lower.clone();
        let mut upper = data.upper.clone();
        let mut flipped = Vec::new();
        let mut boxed = Vec::new();
        for col in 0..n {
            if upper[col].is_finite() {
                if lower[col].is_infinite() {
                    lower[col] = -upper[col];
                    upper[col] = INF;
                    let range = a.start[col] as usize..a.start[col + 1] as usize;
                    for coefficient in &mut a.value[range] {
                        *coefficient *= -1.0;
                    }
                    cost[col] *= -1.0;
                    flipped.push(col);
                } else {
                    boxed.push(col);
                }
            }
        }
        let (col_scale, row_scale) = if scale {
            equilibrate_matrix(&mut a, n, m)
        } else {
            (Vec::new(), Vec::new())
        };
        for (col, &scale) in col_scale.iter().enumerate() {
            cost[col] *= scale;
            lower[col] /= scale;
            upper[col] /= scale;
        }
        for (value, &scale) in rhs.iter_mut().zip(&row_scale) {
            *value *= scale;
        }
        let dualized = match dualize {
            Dualize::Never | Dualize::Filippo => false,
            Dualize::Always => true,
            Dualize::Lukas => m > n.saturating_mul(2),
        };
        let a = SparseMatrix::from_csc(m, a);
        let scaled_lower = lower.clone();
        let (num_rows, num_cols, ai, b, c, lower, upper) = if dualized {
            let mut ai = a.transpose().into_csc();
            for &col in &boxed {
                append_unit_column(&mut ai, col, -1.0);
            }
            for col in 0..n {
                append_unit_column(&mut ai, col, 1.0);
            }
            let num_cols = m + boxed.len();
            let mut c = Vec::with_capacity(num_cols + n);
            c.extend(rhs.iter().map(|&x| -x));
            c.extend(boxed.iter().map(|&col| upper[col]));
            c.extend(lower.iter().map(|&x| if x.is_finite() { -x } else { 0.0 }));
            let mut lb = Vec::with_capacity(num_cols + n);
            let mut ub = Vec::with_capacity(num_cols + n);
            for &kind in &data.row_type {
                lb.push(if kind == b'>' { 0.0 } else { -INF });
                ub.push(if kind == b'<' { 0.0 } else { INF });
            }
            lb.resize(num_cols + n, 0.0);
            ub.resize(num_cols, INF);
            ub.extend(lower.iter().map(|x| if x.is_finite() { INF } else { 0.0 }));
            (n, num_cols, SparseMatrix::from_csc(n, ai), cost, c, lb, ub)
        } else {
            let mut ai = a.into_csc();
            for (row, &kind) in data.row_type.iter().enumerate() {
                append_unit_column(&mut ai, row, 1.0);
                lower.push(if kind == b'>' { -INF } else { 0.0 });
                upper.push(if kind == b'<' { INF } else { 0.0 });
            }
            cost.resize(n + m, 0.0);
            (m, n, SparseMatrix::from_csc(m, ai), rhs, cost, lower, upper)
        };
        let ait = ai.transpose();
        let (dense_columns, dense_threshold) = find_dense_columns(&ai, num_rows, num_cols);
        let norm_bounds = b
            .iter()
            .chain(&lower)
            .chain(&upper)
            .filter(|value| value.is_finite())
            .fold(0.0_f64, |norm, value| norm.max(value.abs()));
        Ok(Self {
            ai,
            ait,
            num_rows,
            num_cols,
            norm_c: inf_norm(&c),
            b,
            c,
            lower,
            upper,
            offset: data.offset,
            dualized,
            dense_columns,
            dense_threshold,
            norm_bounds,
            scaled_lower,
            row_type: data.row_type.clone(),
            boxed,
            flipped,
            col_scale,
            row_scale,
        })
    }

    pub fn recover_interior(&self, iterate: InteriorIterate<'_>) -> InteriorPoint {
        let InteriorIterate {
            x,
            xl,
            xu,
            y,
            zl,
            zu,
        } = iterate;
        let m = self.row_type.len();
        let n = self.scaled_lower.len();
        let mut point = if self.dualized {
            let slack_start = self.num_cols;
            let mut point = InteriorPoint {
                x: y.iter().map(|&value| -value).collect(),
                lower_slack: (0..n)
                    .map(|j| {
                        if self.scaled_lower[j].is_finite() {
                            zl[slack_start + j]
                        } else {
                            INF
                        }
                    })
                    .collect(),
                upper_slack: vec![INF; n],
                slack: Vec::with_capacity(m),
                y: Vec::with_capacity(m),
                lower_dual: (0..n)
                    .map(|j| {
                        if self.scaled_lower[j].is_finite() {
                            xl[slack_start + j]
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                upper_dual: vec![0.0; n],
            };
            for (row, &kind) in self.row_type.iter().enumerate() {
                let (dual, slack) = match kind {
                    b'<' => (-xu[row], zu[row]),
                    b'>' => (xl[row], -zl[row]),
                    _ => (x[row], 0.0),
                };
                point.y.push(dual);
                point.slack.push(slack);
            }
            for (k, &col) in self.boxed.iter().enumerate() {
                point.upper_slack[col] = zl[m + k];
                point.upper_dual[col] = xl[m + k];
            }
            point
        } else {
            let mut point = InteriorPoint {
                x: x[..n].to_vec(),
                lower_slack: xl[..n].to_vec(),
                upper_slack: xu[..n].to_vec(),
                slack: Vec::with_capacity(m),
                y: Vec::with_capacity(m),
                lower_dual: zl[..n].to_vec(),
                upper_dual: zu[..n].to_vec(),
            };
            for (row, &kind) in self.row_type.iter().enumerate() {
                let (dual, slack) = match kind {
                    b'<' => (-zl[n + row], xl[n + row]),
                    b'>' => (zu[n + row], -xu[n + row]),
                    _ => (y[row], 0.0),
                };
                point.y.push(dual);
                point.slack.push(slack);
            }
            point
        };
        for (col, &scale) in self.col_scale.iter().enumerate() {
            point.x[col] *= scale;
            point.lower_slack[col] *= scale;
            point.upper_slack[col] *= scale;
            point.lower_dual[col] /= scale;
            point.upper_dual[col] /= scale;
        }
        for (row, &scale) in self.row_scale.iter().enumerate() {
            point.y[row] *= scale;
            point.slack[row] /= scale;
        }
        for &col in &self.flipped {
            point.x[col] *= -1.0;
            point.upper_slack[col] = point.lower_slack[col];
            point.lower_slack[col] = INF;
            point.upper_dual[col] = point.lower_dual[col];
            point.lower_dual[col] = 0.0;
        }
        point
    }
}

pub(super) fn inf_norm(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs()))
}

fn check_input(data: &IpxData, rows: usize, cols: usize) -> Result<(), LoadError> {
    if cols == 0 {
        return Err(LoadError::Dimension);
    }
    if data.row_type.len() != rows
        || data.lower.len() != cols
        || data.upper.len() != cols
        || !data
            .rhs
            .iter()
            .chain(&data.cost)
            .all(|value| value.is_finite())
        || !data
            .row_type
            .iter()
            .all(|kind| matches!(kind, b'=' | b'<' | b'>'))
        || data.lower.iter().zip(&data.upper).any(|(&lower, &upper)| {
            lower.is_nan() || upper.is_nan() || lower == INF || upper == -INF || lower > upper
        })
    {
        return Err(LoadError::Vector);
    }
    let matrix = &data.matrix;
    if matrix.start.len() != cols + 1
        || matrix.start[0] != 0
        || matrix.start[cols] as usize != matrix.index.len()
        || matrix.index.len() != matrix.value.len()
        || matrix.start.windows(2).any(|pair| pair[0] > pair[1])
        || !matrix.value.iter().all(|value| value.is_finite())
    {
        return Err(LoadError::Matrix);
    }
    let mut marked = vec![usize::MAX; rows];
    for (col, pair) in matrix.start.windows(2).enumerate() {
        for &row in &matrix.index[pair[0] as usize..pair[1] as usize] {
            let Some(seen) = marked.get_mut(row as usize) else {
                return Err(LoadError::Matrix);
            };
            if *seen == col {
                return Err(LoadError::Matrix);
            }
            *seen = col;
        }
    }
    Ok(())
}

fn append_unit_column(matrix: &mut TriangularCsc, row: usize, value: f64) {
    matrix.index.push(row as LuInt);
    matrix.value.push(value);
    matrix.start.push(matrix.index.len() as LuInt);
}

fn equilibration_factor(magnitude: f64) -> f64 {
    let (_, exponent) = frexp(magnitude);
    if exponent < 0 {
        ldexp(1.0, (-exponent + 1) / 2)
    } else if exponent > 3 {
        ldexp(1.0, -((exponent - 3 + 1) / 2))
    } else {
        1.0
    }
}

fn equilibrate_matrix(
    matrix: &mut TriangularCsc,
    cols: usize,
    rows: usize,
) -> (Vec<f64>, Vec<f64>) {
    if matrix
        .value
        .iter()
        .all(|&x| (0..=3).contains(&frexp(x.abs()).1))
    {
        return (Vec::new(), Vec::new());
    }
    let mut col_scale = vec![1.0; cols];
    let mut row_scale = vec![1.0; rows];
    let mut col_max = vec![0.0_f64; cols];
    let mut row_max = vec![0.0_f64; rows];
    for _ in 0..10 {
        row_max.fill(0.0);
        for (col, max) in col_max.iter_mut().enumerate() {
            *max = 0.0;
            for k in matrix.start[col] as usize..matrix.start[col + 1] as usize {
                let row = matrix.index[k] as usize;
                let value = matrix.value[k].abs();
                *max = max.max(value);
                row_max[row] = row_max[row].max(value);
            }
        }
        let mut rescale = false;
        for (max, scale) in row_max
            .iter_mut()
            .zip(&mut row_scale)
            .chain(col_max.iter_mut().zip(&mut col_scale))
        {
            *max = equilibration_factor(*max);
            if *max != 1.0 {
                *scale *= *max;
                rescale = true;
            }
        }
        if !rescale {
            break;
        }
        for (col, &scale) in col_max.iter().enumerate() {
            for k in matrix.start[col] as usize..matrix.start[col + 1] as usize {
                matrix.value[k] *= scale;
                matrix.value[k] *= row_max[matrix.index[k] as usize];
            }
        }
    }
    (col_scale, row_scale)
}

fn find_dense_columns(ai: &SparseMatrix, rows: usize, cols: usize) -> (usize, usize) {
    let mut counts: Vec<_> = (0..cols).map(|col| ai.column(col).0.len()).collect();
    counts.sort_unstable();
    for (index, pair) in counts.windows(2).enumerate() {
        if pair[1] > 40.max(10 * pair[0]) {
            let dense = cols - index - 1;
            if dense <= 1000 {
                return (dense, pair[1]);
            }
            break;
        }
    }
    (0, rows + 1)
}
