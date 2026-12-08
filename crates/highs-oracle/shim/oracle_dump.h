// Canonical dump of HiGHS data structures, shared by the oracle shims.
// Integers in decimal, doubles as the 16 hex digits of their bit pattern,
// strings and vectors with their lengths. The Rust twin is
// highs_oracle::dump.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/HighsModel.h"
#include "util/HighsSparseMatrix.h"

namespace {

struct Dump {
  std::string s;
  void key(const char* k) { s += k; }
  void i(const char* k, long long v) {
    key(k);
    s += '=';
    s += std::to_string(v);
    s += '\n';
  }
  void hex(double v) {
    uint64_t b;
    memcpy(&b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%016llx", (unsigned long long)b);
    s += buf;
  }
  void d(const char* k, double v) {
    key(k);
    s += '=';
    hex(v);
    s += '\n';
  }
  void str(const char* k, const std::string& v) {
    key(k);
    s += '(';
    s += std::to_string(v.size());
    s += ")=";
    s += v;
    s += '\n';
  }
  template <class T>
  void vi(const char* k, const std::vector<T>& v) {
    key(k);
    s += '[';
    s += std::to_string(v.size());
    s += "]=";
    for (const auto& x : v) {
      s += std::to_string((long long)x);
      s += ',';
    }
    s += '\n';
  }
  void vd(const char* k, const std::vector<double>& v) {
    key(k);
    s += '[';
    s += std::to_string(v.size());
    s += "]=";
    for (double x : v) {
      hex(x);
      s += ',';
    }
    s += '\n';
  }
  void vs(const char* k, const std::vector<std::string>& v) {
    key(k);
    s += '[';
    s += std::to_string(v.size());
    s += "]=";
    for (const auto& x : v) {
      s += '(';
      s += std::to_string(x.size());
      s += ')';
      s += x;
      s += ',';
    }
    s += '\n';
  }
};

void dump_matrix(Dump& o, const char* p, const HighsSparseMatrix& m) {
  std::string q(p);
  o.str((q + "name_").c_str(), m.name_);
  o.i((q + "format_").c_str(), (long long)m.format_);
  o.i((q + "num_col_").c_str(), m.num_col_);
  o.i((q + "num_row_").c_str(), m.num_row_);
  o.vi((q + "start_").c_str(), m.start_);
  o.vi((q + "p_end_").c_str(), m.p_end_);
  o.vi((q + "index_").c_str(), m.index_);
  o.vd((q + "value_").c_str(), m.value_);
}

void dump_model(Dump& o, const HighsModel& model) {
  const HighsLp& lp = model.lp_;
  o.i("num_col_", lp.num_col_);
  o.i("num_row_", lp.num_row_);
  o.vd("col_cost_", lp.col_cost_);
  o.vd("col_lower_", lp.col_lower_);
  o.vd("col_upper_", lp.col_upper_);
  o.vd("row_lower_", lp.row_lower_);
  o.vd("row_upper_", lp.row_upper_);
  dump_matrix(o, "a_matrix_.", lp.a_matrix_);
  o.i("sense_", (long long)lp.sense_);
  o.d("offset_", lp.offset_);
  o.str("model_name_", lp.model_name_);
  o.str("origin_name_", lp.origin_name_);
  o.str("objective_name_", lp.objective_name_);
  o.str("col_name_prefix_", lp.col_name_prefix_);
  o.str("row_name_prefix_", lp.row_name_prefix_);
  o.i("col_name_suffix_", lp.col_name_suffix_);
  o.i("row_name_suffix_", lp.row_name_suffix_);
  o.vs("col_names_", lp.col_names_);
  o.vs("row_names_", lp.row_names_);
  std::vector<int> integrality;
  for (auto t : lp.integrality_) integrality.push_back(int(t));
  o.vi("integrality_", integrality);
  o.i("col_hash_.size", (long long)lp.col_hash_.name2index.size());
  o.i("row_hash_.size", (long long)lp.row_hash_.name2index.size());
  o.i("scale_.strategy", lp.scale_.strategy);
  o.i("scale_.has_scaling", lp.scale_.has_scaling);
  o.i("scale_.num_col", lp.scale_.num_col);
  o.i("scale_.num_row", lp.scale_.num_row);
  o.d("scale_.cost", lp.scale_.cost);
  o.vd("scale_.col", lp.scale_.col);
  o.vd("scale_.row", lp.scale_.row);
  o.i("is_scaled_", lp.is_scaled_);
  o.i("is_moved_", lp.is_moved_);
  o.i("cost_row_location_", lp.cost_row_location_);
  o.i("has_infinite_cost_", lp.has_infinite_cost_);
  o.i("fme_obj_col_", lp.fme_obj_col_);
  const HighsLpMods& m = lp.mods_;
  o.vi("mods_.save_non_semi_variable_index", m.save_non_semi_variable_index);
  o.vi("mods_.save_inconsistent_semi_variable_index",
       m.save_inconsistent_semi_variable_index);
  o.vd("mods_.save_inconsistent_semi_variable_lower_bound_value",
       m.save_inconsistent_semi_variable_lower_bound_value);
  o.vd("mods_.save_inconsistent_semi_variable_upper_bound_value",
       m.save_inconsistent_semi_variable_upper_bound_value);
  std::vector<int> types;
  for (auto t : m.save_inconsistent_semi_variable_type) types.push_back(int(t));
  o.vi("mods_.save_inconsistent_semi_variable_type", types);
  o.vi("mods_.save_relaxed_semi_variable_lower_bound_index",
       m.save_relaxed_semi_variable_lower_bound_index);
  o.vd("mods_.save_relaxed_semi_variable_lower_bound_value",
       m.save_relaxed_semi_variable_lower_bound_value);
  o.vi("mods_.save_tightened_semi_variable_upper_bound_index",
       m.save_tightened_semi_variable_upper_bound_index);
  o.vd("mods_.save_tightened_semi_variable_upper_bound_value",
       m.save_tightened_semi_variable_upper_bound_value);
  o.vi("mods_.save_inf_cost_variable_index", m.save_inf_cost_variable_index);
  o.vd("mods_.save_inf_cost_variable_cost", m.save_inf_cost_variable_cost);
  o.vd("mods_.save_inf_cost_variable_lower", m.save_inf_cost_variable_lower);
  o.vd("mods_.save_inf_cost_variable_upper", m.save_inf_cost_variable_upper);
  const HighsHessian& h = model.hessian_;
  o.str("hessian_.name_", h.name_);
  o.i("hessian_.dim_", h.dim_);
  o.i("hessian_.format_", (long long)h.format_);
  o.vi("hessian_.start_", h.start_);
  o.vi("hessian_.index_", h.index_);
  o.vd("hessian_.value_", h.value_);
  o.i("hessian_.oracle_.dim_", h.oracle_.dim_);
  o.d("hessian_.oracle_.multiplier_", h.oracle_.multiplier_);
  o.d("hessian_.oracle_.shift_", h.oracle_.shift_);
  o.i("hessian_.oracle_.call_", h.oracle_.call_ != nullptr);
}

}  // namespace
