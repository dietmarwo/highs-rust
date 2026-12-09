// Dumps of the factorization state, shared by the Phase 6 and Phase 7
// shims: HVector, HFactor (every member, public and private) and
// HSimplexNla. The including file must have included HFactor.h and
// HSimplexNla.h with `private` defined as `public` (see phase6.cpp).

#ifndef HIGHS_ORACLE_NLA_DUMP_H
#define HIGHS_ORACLE_NLA_DUMP_H

#include "oracle_dump.h"

namespace {

void dump_hvector(Dump& o, const char* p, const HVector& v) {
  std::string k(p);
  o.i((k + ".size").c_str(), v.size);
  o.i((k + ".count").c_str(), v.count);
  o.vi((k + ".index").c_str(), v.index);
  o.vd((k + ".array").c_str(), v.array);
  o.d((k + ".synthetic_tick").c_str(), v.synthetic_tick);
  HighsInt marks = 0;
  for (HighsBool c : v.cwork) marks += c != 0;
  o.i((k + ".cwork_marks").c_str(), marks);
  o.vi((k + ".iwork").c_str(), v.iwork);
  o.i((k + ".packFlag").c_str(), v.packFlag);
  o.i((k + ".packCount").c_str(), v.packCount);
  o.vi((k + ".packIndex").c_str(), v.packIndex);
  o.vd((k + ".packValue").c_str(), v.packValue);
}

void dump_refactor(Dump& o, const RefactorInfo& r) {
  o.i("refactor.use", r.use);
  o.vi("refactor.pivot_row", r.pivot_row);
  o.vi("refactor.pivot_var", r.pivot_var);
  std::vector<HighsInt> t(r.pivot_type.begin(), r.pivot_type.end());
  o.vi("refactor.pivot_type", t);
  o.d("refactor.build_synthetic_tick", r.build_synthetic_tick);
}

void dump_invert(Dump& o, const InvertibleRepresentation& v) {
  o.vi("inv.l_pivot_index", v.l_pivot_index);
  o.vi("inv.l_pivot_lookup", v.l_pivot_lookup);
  o.vi("inv.l_start", v.l_start);
  o.vi("inv.l_index", v.l_index);
  o.vd("inv.l_value", v.l_value);
  o.vi("inv.lr_start", v.lr_start);
  o.vi("inv.lr_index", v.lr_index);
  o.vd("inv.lr_value", v.lr_value);
  o.vi("inv.u_pivot_lookup", v.u_pivot_lookup);
  o.vi("inv.u_pivot_index", v.u_pivot_index);
  o.vd("inv.u_pivot_value", v.u_pivot_value);
  o.vi("inv.u_start", v.u_start);
  o.vi("inv.u_last_p", v.u_last_p);
  o.vi("inv.u_index", v.u_index);
  o.vd("inv.u_value", v.u_value);
  o.vi("inv.ur_start", v.ur_start);
  o.vi("inv.ur_lastp", v.ur_lastp);
  o.vi("inv.ur_space", v.ur_space);
  o.vi("inv.ur_index", v.ur_index);
  o.vd("inv.ur_value", v.ur_value);
  o.vi("inv.pf_start", v.pf_start);
  o.vi("inv.pf_index", v.pf_index);
  o.vd("inv.pf_value", v.pf_value);
  o.vi("inv.pf_pivot_index", v.pf_pivot_index);
  o.vd("inv.pf_pivot_value", v.pf_pivot_value);
}

// Every member of HFactor, public and private.
void dump_factor(Dump& o, const HFactor& f) {
  o.d("build_synthetic_tick", f.build_synthetic_tick);
  o.i("rank_deficiency", f.rank_deficiency);
  o.vi("row_with_no_pivot", f.row_with_no_pivot);
  o.vi("col_with_no_pivot", f.col_with_no_pivot);
  o.vi("var_with_no_pivot", f.var_with_no_pivot);
  dump_refactor(o, f.refactor_info_);
  o.i("basis_matrix_num_el", f.basis_matrix_num_el);
  o.i("invert_num_el", f.invert_num_el);
  o.i("kernel_dim", f.kernel_dim);
  o.i("kernel_num_el", f.kernel_num_el);
  o.i("num_active_nz_", f.num_active_nz_);
  // With a finite time limit buildKernel records wall-clock bounds: only
  // whether they still hold their initial values is compared.
  if (f.time_limit_ < kHighsInf) {
    o.i("min_time_bound_timed", f.min_time_bound_ != kHighsInf);
    o.i("max_time_bound_timed", f.max_time_bound_ != 0);
  } else {
    o.d("min_time_bound_", f.min_time_bound_);
    o.d("max_time_bound_", f.max_time_bound_);
  }
  o.i("num_row", f.num_row);
  o.i("num_col", f.num_col);
  o.i("num_basic", f.num_basic);
  o.d("inv_num_row", f.inv_num_row);
  o.i("a_matrix_valid", f.a_matrix_valid);
  o.d("pivot_threshold", f.pivot_threshold);
  o.d("pivot_tolerance", f.pivot_tolerance);
  o.i("highs_debug_level", f.highs_debug_level);
  o.d("time_limit_", f.time_limit_);
  o.i("log.output_flag", f.log_options.output_flag ? *f.log_options.output_flag : -1);
  o.i("log.log_to_console", f.log_options.log_to_console ? *f.log_options.log_to_console : -1);
  o.i("log.log_dev_level", f.log_options.log_dev_level ? *f.log_options.log_dev_level : -1);
  o.i("use_original_HFactor_logic", f.use_original_HFactor_logic);
  o.i("debug_report_", f.debug_report_);
  o.i("basis_matrix_limit_size", f.basis_matrix_limit_size);
  o.i("update_method", f.update_method);
  o.i("nwork", f.nwork);
  o.vi("iwork", f.iwork);
  o.vd("dwork", f.dwork);
  o.vi("b_var", f.b_var);
  o.vi("b_start", f.b_start);
  o.vi("b_index", f.b_index);
  o.vd("b_value", f.b_value);
  o.vi("permute", f.permute);
  o.vi("mc_var", f.mc_var);
  o.vi("mc_start", f.mc_start);
  o.vi("mc_count_a", f.mc_count_a);
  o.vi("mc_count_n", f.mc_count_n);
  o.vi("mc_space", f.mc_space);
  o.vi("mc_index", f.mc_index);
  o.vd("mc_value", f.mc_value);
  o.vd("mc_min_pivot", f.mc_min_pivot);
  o.vi("mr_start", f.mr_start);
  o.vi("mr_count", f.mr_count);
  o.vi("mr_space", f.mr_space);
  o.vi("mr_count_before", f.mr_count_before);
  o.vi("mr_index", f.mr_index);
  o.vi("mwz_column_index", f.mwz_column_index);
  std::vector<HighsInt> mark(f.mwz_column_mark.begin(), f.mwz_column_mark.end());
  o.vi("mwz_column_mark", mark);
  o.vd("mwz_column_array", f.mwz_column_array);
  o.vi("col_link_first", f.col_link_first);
  o.vi("col_link_next", f.col_link_next);
  o.vi("col_link_last", f.col_link_last);
  o.vi("row_link_first", f.row_link_first);
  o.vi("row_link_next", f.row_link_next);
  o.vi("row_link_last", f.row_link_last);
  o.i("u_merit_x", f.u_merit_x);
  o.i("u_total_x", f.u_total_x);
  dump_invert(o, f.getInvert());
  dump_hvector(o, "rhs_", f.rhs_);
}

void dump_nla(Dump& o, const HSimplexNla& n) {
  o.i("scale_set", n.scale_ != nullptr);
  o.i("report_", n.report_);
  o.d("build_synthetic_tick_", n.build_synthetic_tick_);
  const ProductFormUpdate& u = n.update_;
  o.i("update.valid_", u.valid_);
  o.i("update.num_row_", u.num_row_);
  o.i("update.update_count_", u.update_count_);
  o.vi("update.pivot_index_", u.pivot_index_);
  o.vd("update.pivot_value_", u.pivot_value_);
  o.vi("update.start_", u.start_);
  o.vi("update.index_", u.index_);
  o.vd("update.value_", u.value_);
  const SimplexIterate& it = n.simplex_iterate_;
  o.i("iterate.valid_", it.valid_);
  o.vi("iterate.basis.basicIndex_", it.basis_.basicIndex_);
  std::vector<HighsInt> f(it.basis_.nonbasicFlag_.begin(), it.basis_.nonbasicFlag_.end());
  std::vector<HighsInt> m(it.basis_.nonbasicMove_.begin(), it.basis_.nonbasicMove_.end());
  o.vi("iterate.basis.nonbasicFlag_", f);
  o.vi("iterate.basis.nonbasicMove_", m);
  o.i("iterate.basis.hash", (long long)it.basis_.hash);
  o.i("iterate.basis.debug_id", it.basis_.debug_id);
  o.i("iterate.basis.debug_update_count", it.basis_.debug_update_count);
  o.str("iterate.basis.debug_origin_name", it.basis_.debug_origin_name);
  dump_invert(o, it.invert_);
  o.vd("iterate.dual_edge_weight_", it.dual_edge_weight_);
  dump_factor(o, n.factor_);
}

}  // namespace

#endif
