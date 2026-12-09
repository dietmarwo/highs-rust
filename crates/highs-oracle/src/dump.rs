//! Canonical dumps of HiGHS data structures: the Rust twin of
//! `shim/oracle_dump.h`. Integers in decimal, doubles as the 16 hex digits
//! of their bit pattern, strings and vectors with their lengths.

use highs_rust::model::highs_model::HighsModel;
use highs_rust::util::highs_sparse_matrix::HighsSparseMatrix;
/// The Rust twin of the shim's `Dump`.
#[derive(Default)]
pub struct Dump {
    pub s: Vec<u8>,
}

impl Dump {
    pub fn key(&mut self, k: &str) {
        self.s.extend_from_slice(k.as_bytes());
    }
    pub fn i(&mut self, k: &str, v: i64) {
        self.key(k);
        self.s.push(b'=');
        self.s.extend_from_slice(v.to_string().as_bytes());
        self.s.push(b'\n');
    }
    pub fn hex(&mut self, v: f64) {
        self.s.extend_from_slice(format!("{:016x}", v.to_bits()).as_bytes());
    }
    pub fn d(&mut self, k: &str, v: f64) {
        self.key(k);
        self.s.push(b'=');
        self.hex(v);
        self.s.push(b'\n');
    }
    pub fn str(&mut self, k: &str, v: &[u8]) {
        self.key(k);
        self.s.extend_from_slice(format!("({})=", v.len()).as_bytes());
        self.s.extend_from_slice(v);
        self.s.push(b'\n');
    }
    pub fn vi<T: Copy + Into<i64>>(&mut self, k: &str, v: &[T]) {
        self.key(k);
        self.s.extend_from_slice(format!("[{}]=", v.len()).as_bytes());
        for &x in v {
            let x: i64 = x.into();
            self.s.extend_from_slice(x.to_string().as_bytes());
            self.s.push(b',');
        }
        self.s.push(b'\n');
    }
    pub fn vd(&mut self, k: &str, v: &[f64]) {
        self.key(k);
        self.s.extend_from_slice(format!("[{}]=", v.len()).as_bytes());
        for &x in v {
            self.hex(x);
            self.s.push(b',');
        }
        self.s.push(b'\n');
    }
    pub fn vs(&mut self, k: &str, v: &[Vec<u8>]) {
        self.key(k);
        self.s.extend_from_slice(format!("[{}]=", v.len()).as_bytes());
        for x in v {
            self.s.extend_from_slice(format!("({})", x.len()).as_bytes());
            self.s.extend_from_slice(x);
            self.s.push(b',');
        }
        self.s.push(b'\n');
    }
}

pub fn dump_matrix(o: &mut Dump, p: &str, m: &HighsSparseMatrix) {
    o.str(&format!("{p}name_"), &m.name_);
    o.i(&format!("{p}format_"), m.format_ as i32 as i64);
    o.i(&format!("{p}num_col_"), m.num_col_ as i64);
    o.i(&format!("{p}num_row_"), m.num_row_ as i64);
    o.vi(&format!("{p}start_"), &m.start_);
    o.vi(&format!("{p}p_end_"), &m.p_end_);
    o.vi(&format!("{p}index_"), &m.index_);
    o.vd(&format!("{p}value_"), &m.value_);
}

pub fn dump_model(model: &HighsModel) -> Vec<u8> {
    let mut o = Dump::default();
    let lp = &model.lp_;
    o.i("num_col_", lp.num_col_ as i64);
    o.i("num_row_", lp.num_row_ as i64);
    o.vd("col_cost_", &lp.col_cost_);
    o.vd("col_lower_", &lp.col_lower_);
    o.vd("col_upper_", &lp.col_upper_);
    o.vd("row_lower_", &lp.row_lower_);
    o.vd("row_upper_", &lp.row_upper_);
    dump_matrix(&mut o, "a_matrix_.", &lp.a_matrix_);
    o.i("sense_", lp.sense_ as i32 as i64);
    o.d("offset_", lp.offset_);
    o.str("model_name_", &lp.model_name_);
    o.str("origin_name_", &lp.origin_name_);
    o.str("objective_name_", &lp.objective_name_);
    o.str("col_name_prefix_", &lp.col_name_prefix_);
    o.str("row_name_prefix_", &lp.row_name_prefix_);
    o.i("col_name_suffix_", lp.col_name_suffix_ as i64);
    o.i("row_name_suffix_", lp.row_name_suffix_ as i64);
    o.vs("col_names_", &lp.col_names_);
    o.vs("row_names_", &lp.row_names_);
    let integrality: Vec<i64> = lp.integrality_.iter().map(|&t| t as u8 as i64).collect();
    o.vi("integrality_", &integrality);
    o.i("col_hash_.size", lp.col_hash_.size() as i64);
    o.i("row_hash_.size", lp.row_hash_.size() as i64);
    o.i("scale_.strategy", lp.scale_.strategy as i64);
    o.i("scale_.has_scaling", lp.scale_.has_scaling as i64);
    o.i("scale_.num_col", lp.scale_.num_col as i64);
    o.i("scale_.num_row", lp.scale_.num_row as i64);
    o.d("scale_.cost", lp.scale_.cost);
    o.vd("scale_.col", &lp.scale_.col);
    o.vd("scale_.row", &lp.scale_.row);
    o.i("is_scaled_", lp.is_scaled_ as i64);
    o.i("is_moved_", lp.is_moved_ as i64);
    o.i("cost_row_location_", lp.cost_row_location_ as i64);
    o.i("has_infinite_cost_", lp.has_infinite_cost_ as i64);
    o.i("fme_obj_col_", lp.fme_obj_col_ as i64);
    let m = &lp.mods_;
    o.vi("mods_.save_non_semi_variable_index", &m.save_non_semi_variable_index);
    o.vi("mods_.save_inconsistent_semi_variable_index", &m.save_inconsistent_semi_variable_index);
    o.vd(
        "mods_.save_inconsistent_semi_variable_lower_bound_value",
        &m.save_inconsistent_semi_variable_lower_bound_value,
    );
    o.vd(
        "mods_.save_inconsistent_semi_variable_upper_bound_value",
        &m.save_inconsistent_semi_variable_upper_bound_value,
    );
    let types: Vec<i64> = m.save_inconsistent_semi_variable_type.iter().map(|&t| t as u8 as i64).collect();
    o.vi("mods_.save_inconsistent_semi_variable_type", &types);
    o.vi("mods_.save_relaxed_semi_variable_lower_bound_index", &m.save_relaxed_semi_variable_lower_bound_index);
    o.vd("mods_.save_relaxed_semi_variable_lower_bound_value", &m.save_relaxed_semi_variable_lower_bound_value);
    o.vi("mods_.save_tightened_semi_variable_upper_bound_index", &m.save_tightened_semi_variable_upper_bound_index);
    o.vd("mods_.save_tightened_semi_variable_upper_bound_value", &m.save_tightened_semi_variable_upper_bound_value);
    o.vi("mods_.save_inf_cost_variable_index", &m.save_inf_cost_variable_index);
    o.vd("mods_.save_inf_cost_variable_cost", &m.save_inf_cost_variable_cost);
    o.vd("mods_.save_inf_cost_variable_lower", &m.save_inf_cost_variable_lower);
    o.vd("mods_.save_inf_cost_variable_upper", &m.save_inf_cost_variable_upper);
    let h = &model.hessian_;
    o.str("hessian_.name_", &h.name_);
    o.i("hessian_.dim_", h.dim_ as i64);
    o.i("hessian_.format_", h.format_ as i32 as i64);
    o.vi("hessian_.start_", &h.start_);
    o.vi("hessian_.index_", &h.index_);
    o.vd("hessian_.value_", &h.value_);
    o.i("hessian_.oracle_.dim_", h.oracle_.dim_ as i64);
    o.d("hessian_.oracle_.multiplier_", h.oracle_.multiplier_);
    o.d("hessian_.oracle_.shift_", h.oracle_.shift_);
    o.i("hessian_.oracle_.call_", h.oracle_.call_.is_some() as i64);
    o.s
}

/// The first differing line of two dumps, for the failure message.
pub fn first_diff(a: &[u8], b: &[u8]) -> String {
    let la: Vec<&[u8]> = a.split(|&c| c == b'\n').collect();
    let lb: Vec<&[u8]> = b.split(|&c| c == b'\n').collect();
    for (x, y) in la.iter().zip(lb.iter()) {
        if x != y {
            let cut = |s: &[u8]| String::from_utf8_lossy(&s[..s.len().min(300)]).into_owned();
            return format!("\n  C++ : {}\n  Rust: {}", cut(x), cut(y));
        }
    }
    format!("\n  lengths {} vs {}", la.len(), lb.len())
}
