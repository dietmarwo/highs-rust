//! Dumps of the factorization state, shared by the Phase 6 and Phase 7
//! gates: mirrors of `shim/nla_dump.h`.

#![allow(dead_code)]

use highs_oracle::dump::Dump;
use highs_rust::simplex::hsimplex_nla::HSimplexNla;
use highs_rust::util::hfactor::{HFactor, InvertibleRepresentation};
use highs_rust::util::hvector::HVector;
use std::cell::Cell;
use std::rc::Rc;

/// Mirror of the shim's `dump_hvector`.
pub fn dump_hvector(o: &mut Dump, p: &str, v: &HVector) {
    o.i(&format!("{p}.size"), v.size as i64);
    o.i(&format!("{p}.count"), v.count as i64);
    o.vi(&format!("{p}.index"), &v.index);
    o.vd(&format!("{p}.array"), &v.array);
    o.d(&format!("{p}.synthetic_tick"), v.synthetic_tick);
    o.i(&format!("{p}.cwork_marks"), v.cwork.iter().filter(|&&c| c != 0).count() as i64);
    o.vi(&format!("{p}.iwork"), &v.iwork);
    o.i(&format!("{p}.packFlag"), v.pack_flag as i64);
    o.i(&format!("{p}.packCount"), v.pack_count as i64);
    o.vi(&format!("{p}.packIndex"), &v.pack_index);
    o.vd(&format!("{p}.packValue"), &v.pack_value);
}

pub fn dump_invert(o: &mut Dump, v: &InvertibleRepresentation) {
    o.vi("inv.l_pivot_index", &v.l_pivot_index);
    o.vi("inv.l_pivot_lookup", &v.l_pivot_lookup);
    o.vi("inv.l_start", &v.l_start);
    o.vi("inv.l_index", &v.l_index);
    o.vd("inv.l_value", &v.l_value);
    o.vi("inv.lr_start", &v.lr_start);
    o.vi("inv.lr_index", &v.lr_index);
    o.vd("inv.lr_value", &v.lr_value);
    o.vi("inv.u_pivot_lookup", &v.u_pivot_lookup);
    o.vi("inv.u_pivot_index", &v.u_pivot_index);
    o.vd("inv.u_pivot_value", &v.u_pivot_value);
    o.vi("inv.u_start", &v.u_start);
    o.vi("inv.u_last_p", &v.u_last_p);
    o.vi("inv.u_index", &v.u_index);
    o.vd("inv.u_value", &v.u_value);
    o.vi("inv.ur_start", &v.ur_start);
    o.vi("inv.ur_lastp", &v.ur_lastp);
    o.vi("inv.ur_space", &v.ur_space);
    o.vi("inv.ur_index", &v.ur_index);
    o.vd("inv.ur_value", &v.ur_value);
    o.vi("inv.pf_start", &v.pf_start);
    o.vi("inv.pf_index", &v.pf_index);
    o.vd("inv.pf_value", &v.pf_value);
    o.vi("inv.pf_pivot_index", &v.pf_pivot_index);
    o.vd("inv.pf_pivot_value", &v.pf_pivot_value);
}

pub fn cell_or<T: Copy + Into<i64>>(c: &Option<Rc<Cell<T>>>) -> i64 {
    c.as_ref().map(|c| c.get().into()).unwrap_or(-1)
}

/// Mirror of the shim's `dump_factor`.
pub fn dump_factor(o: &mut Dump, f: &HFactor) {
    o.d("build_synthetic_tick", f.build_synthetic_tick);
    o.i("rank_deficiency", f.rank_deficiency as i64);
    o.vi("row_with_no_pivot", &f.row_with_no_pivot);
    o.vi("col_with_no_pivot", &f.col_with_no_pivot);
    o.vi("var_with_no_pivot", &f.var_with_no_pivot);
    let r = &f.refactor_info_;
    o.i("refactor.use", r.use_ as i64);
    o.vi("refactor.pivot_row", &r.pivot_row);
    o.vi("refactor.pivot_var", &r.pivot_var);
    o.vi("refactor.pivot_type", &r.pivot_type);
    o.d("refactor.build_synthetic_tick", r.build_synthetic_tick);
    o.i("basis_matrix_num_el", f.basis_matrix_num_el as i64);
    o.i("invert_num_el", f.invert_num_el as i64);
    o.i("kernel_dim", f.kernel_dim as i64);
    o.i("kernel_num_el", f.kernel_num_el as i64);
    o.i("num_active_nz_", f.num_active_nz_ as i64);
    if f.time_limit_ < f64::INFINITY {
        o.i("min_time_bound_timed", (f.min_time_bound_ != f64::INFINITY) as i64);
        o.i("max_time_bound_timed", (f.max_time_bound_ != 0.0) as i64);
    } else {
        o.d("min_time_bound_", f.min_time_bound_);
        o.d("max_time_bound_", f.max_time_bound_);
    }
    o.i("num_row", f.num_row as i64);
    o.i("num_col", f.num_col as i64);
    o.i("num_basic", f.num_basic as i64);
    o.d("inv_num_row", f.inv_num_row);
    o.i("a_matrix_valid", f.a_matrix_valid as i64);
    o.d("pivot_threshold", f.pivot_threshold);
    o.d("pivot_tolerance", f.pivot_tolerance);
    o.i("highs_debug_level", f.highs_debug_level as i64);
    o.d("time_limit_", f.time_limit_);
    o.i("log.output_flag", cell_or(&f.log_options.output_flag));
    o.i("log.log_to_console", cell_or(&f.log_options.log_to_console));
    o.i("log.log_dev_level", cell_or(&f.log_options.log_dev_level));
    o.i("use_original_HFactor_logic", f.use_original_hfactor_logic as i64);
    o.i("debug_report_", f.debug_report_ as i64);
    o.i("basis_matrix_limit_size", f.basis_matrix_limit_size as i64);
    o.i("update_method", f.update_method as i64);
    o.i("nwork", f.nwork as i64);
    o.vi("iwork", &f.iwork);
    o.vd("dwork", &f.dwork);
    o.vi("b_var", &f.b_var);
    o.vi("b_start", &f.b_start);
    o.vi("b_index", &f.b_index);
    o.vd("b_value", &f.b_value);
    o.vi("permute", &f.permute);
    o.vi("mc_var", &f.mc_var);
    o.vi("mc_start", &f.mc_start);
    o.vi("mc_count_a", &f.mc_count_a);
    o.vi("mc_count_n", &f.mc_count_n);
    o.vi("mc_space", &f.mc_space);
    o.vi("mc_index", &f.mc_index);
    o.vd("mc_value", &f.mc_value);
    o.vd("mc_min_pivot", &f.mc_min_pivot);
    o.vi("mr_start", &f.mr_start);
    o.vi("mr_count", &f.mr_count);
    o.vi("mr_space", &f.mr_space);
    o.vi("mr_count_before", &f.mr_count_before);
    o.vi("mr_index", &f.mr_index);
    o.vi("mwz_column_index", &f.mwz_column_index);
    o.vi("mwz_column_mark", &f.mwz_column_mark);
    o.vd("mwz_column_array", &f.mwz_column_array);
    o.vi("col_link_first", &f.col_link_first);
    o.vi("col_link_next", &f.col_link_next);
    o.vi("col_link_last", &f.col_link_last);
    o.vi("row_link_first", &f.row_link_first);
    o.vi("row_link_next", &f.row_link_next);
    o.vi("row_link_last", &f.row_link_last);
    o.i("u_merit_x", f.u_merit_x as i64);
    o.i("u_total_x", f.u_total_x as i64);
    dump_invert(o, &f.get_invert());
    dump_hvector(o, "rhs_", &f.rhs_);
}

pub fn dump_nla(o: &mut Dump, n: &HSimplexNla) {
    o.i("scale_set", n.scale_set as i64);
    o.i("report_", n.report_ as i64);
    o.d("build_synthetic_tick_", n.build_synthetic_tick_);
    let u = &n.update_;
    o.i("update.valid_", u.valid_ as i64);
    o.i("update.num_row_", u.num_row_ as i64);
    o.i("update.update_count_", u.update_count_ as i64);
    o.vi("update.pivot_index_", &u.pivot_index_);
    o.vd("update.pivot_value_", &u.pivot_value_);
    o.vi("update.start_", &u.start_);
    o.vi("update.index_", &u.index_);
    o.vd("update.value_", &u.value_);
    let it = &n.simplex_iterate_;
    o.i("iterate.valid_", it.valid_ as i64);
    o.vi("iterate.basis.basicIndex_", &it.basis_.basic_index_);
    o.vi("iterate.basis.nonbasicFlag_", &it.basis_.nonbasic_flag_);
    o.vi("iterate.basis.nonbasicMove_", &it.basis_.nonbasic_move_);
    o.i("iterate.basis.hash", it.basis_.hash as i64);
    o.i("iterate.basis.debug_id", it.basis_.debug_id as i64);
    o.i("iterate.basis.debug_update_count", it.basis_.debug_update_count as i64);
    o.str("iterate.basis.debug_origin_name", &it.basis_.debug_origin_name);
    dump_invert(o, &it.invert_);
    o.vd("iterate.dual_edge_weight_", &it.dual_edge_weight_);
    dump_factor(o, &n.factor_);
}

