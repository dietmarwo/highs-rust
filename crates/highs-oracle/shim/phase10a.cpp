// Test plumbing for the BasicLU storage routines in pinned HiGHS.
#include "ipm/basiclu/lu_def.h"
#include "ipm/basiclu/lu_list.h"

#include <vector>

extern "C" void phase10a_list_op(int op, lu_int elem, lu_int other,
                                  lu_int nelem, lu_int* flink, lu_int* blink,
                                  lu_int* min_list) {
  switch (op) {
    case 0: lu_list_init(flink, blink, nelem, other, min_list); break;
    case 1: lu_list_add(elem, other, flink, blink, nelem, min_list); break;
    case 2: lu_list_remove(flink, blink, elem); break;
    case 3: lu_list_move(elem, other, flink, blink, nelem, min_list); break;
    case 4: lu_list_swap(flink, blink, elem, other); break;
  }
}

extern "C" {
#define this lu_state
#include "ipm/basiclu/lu_internal.h"
#undef this
}

namespace {
struct DenseFactors {
  const lu_int *p, *eta_row, *l_begin_p, *lt_begin_p, *u_begin, *r_begin;
  const lu_int *w_begin, *w_end;
  const double *col_pivot, *row_pivot;
  const lu_int* l_index;
  const double* l_value;
  const lu_int* u_index;
  const double* u_value;
  const lu_int* w_index;
  const double* w_value;
};
} // namespace

namespace {
struct lu load_dense(const DenseFactors* f, lu_int m, lu_int nforrest) {
  struct lu state{};
  state.m = m;
  state.nforrest = nforrest;
  state.p = const_cast<lu_int*>(f->p);
  state.eta_row = const_cast<lu_int*>(f->eta_row);
  state.Lbegin_p = const_cast<lu_int*>(f->l_begin_p);
  state.Ltbegin_p = const_cast<lu_int*>(f->lt_begin_p);
  state.Ubegin = const_cast<lu_int*>(f->u_begin);
  state.Rbegin = const_cast<lu_int*>(f->r_begin);
  state.Wbegin = const_cast<lu_int*>(f->w_begin);
  state.Wend = const_cast<lu_int*>(f->w_end);
  state.col_pivot = const_cast<double*>(f->col_pivot);
  state.row_pivot = const_cast<double*>(f->row_pivot);
  state.Lindex = const_cast<lu_int*>(f->l_index);
  state.Lvalue = const_cast<double*>(f->l_value);
  state.Uindex = const_cast<lu_int*>(f->u_index);
  state.Uvalue = const_cast<double*>(f->u_value);
  state.Windex = const_cast<lu_int*>(f->w_index);
  state.Wvalue = const_cast<double*>(f->w_value);
  return state;
}
} // namespace

extern "C" void phase10a_dense_solve(const DenseFactors* f, lu_int m,
                                      lu_int nforrest, lu_int* pivotcol,
                                      lu_int* pivotrow, lu_int* marked,
                                      lu_int* pivotlen, lu_int* marker,
                                      double* work, const double* rhs,
                                      double* lhs, char trans) {
  struct lu state = load_dense(f, m, nforrest);
  state.pivotcol = const_cast<lu_int*>(pivotcol);
  state.pivotrow = const_cast<lu_int*>(pivotrow);
  state.marked = marked;
  state.pivotlen = *pivotlen;
  state.marker = *marker;
  state.work1 = work;
  lu_solve_dense(&state, rhs, lhs, trans);
  *pivotlen = state.pivotlen;
  *marker = state.marker;
}

extern "C" lu_int phase10a_sparse_solve(
    const DenseFactors* f, lu_int m, lu_int nforrest, const lu_int* l_begin,
    const lu_int* lt_begin, const lu_int* pmap, const lu_int* qmap,
    const lu_int* pivotcol, const lu_int* pivotrow, double sparse_thres, double droptol, lu_int* iwork,
    lu_int* marked, lu_int* marker, double* work0, double* counts,
    lu_int nrhs, const lu_int* irhs, const double* xrhs, lu_int* ilhs,
    double* xlhs, char trans) {
  struct lu state = load_dense(f, m, nforrest);
  std::vector<double> work1(m);
  state.Lbegin = const_cast<lu_int*>(l_begin);
  state.Ltbegin = const_cast<lu_int*>(lt_begin);
  state.pmap = const_cast<lu_int*>(pmap);
  state.qmap = const_cast<lu_int*>(qmap);
  state.pivotcol = const_cast<lu_int*>(pivotcol);
  state.pivotrow = const_cast<lu_int*>(pivotrow);
  state.pivotlen = m;
  state.sparse_thres = sparse_thres;
  state.droptol = droptol;
  state.iwork1 = iwork;
  state.marked = marked;
  state.marker = *marker;
  state.work0 = work0;
  state.work1 = work1.data();
  state.Lflops = counts[0];
  state.Uflops = counts[1];
  state.Rflops = counts[2];
  state.update_cost_numer = counts[3];
  lu_int nlhs;
  lu_solve_sparse(&state, nrhs, irhs, xrhs, &nlhs, ilhs, xlhs, trans);
  *marker = state.marker;
  counts[0] = state.Lflops;
  counts[1] = state.Uflops;
  counts[2] = state.Rflops;
  counts[3] = state.update_cost_numer;
  return nlhs;
}

extern "C" void phase10a_norm(
    lu_int m, lu_int rank, const lu_int* p, const lu_int* q, const lu_int* begin,
    const lu_int* end, const lu_int* index, const double* value, double* rowsum,
    double* norms) {
  struct lu state{};
  state.m = m;
  state.rank = rank;
  state.pivotrow = const_cast<lu_int*>(p);
  state.pivotcol = const_cast<lu_int*>(q);
  state.work1 = rowsum;
  lu_matrix_norm(&state, begin, end, index, value);
  norms[0] = state.onenorm;
  norms[1] = state.infnorm;
}

extern "C" void phase10a_markowitz(
    lu_int m, const lu_int* begin, const lu_int* end, const lu_int* index,
    const double* value, const double* colmax, const lu_int* col_flink,
    lu_int* row_flink, lu_int* row_blink, double abstol, double reltol,
    lu_int maxsearch, lu_int search_rows, lu_int* result) {
  struct lu state{};
  state.m = m;
  state.Wbegin = const_cast<lu_int*>(begin);
  state.Wend = const_cast<lu_int*>(end);
  state.Windex = const_cast<lu_int*>(index);
  state.Wvalue = const_cast<double*>(value);
  state.col_pivot = const_cast<double*>(colmax);
  state.colcount_flink = const_cast<lu_int*>(col_flink);
  state.rowcount_flink = row_flink;
  state.rowcount_blink = row_blink;
  state.abstol = abstol;
  state.reltol = reltol;
  state.maxsearch = maxsearch;
  state.search_rows = search_rows;
  state.min_colnz = result[2];
  state.min_rownz = result[3];
  state.nsearch_pivot = result[4];
  lu_markowitz(&state);
  result[0] = state.pivot_row;
  result[1] = state.pivot_col;
  result[2] = state.min_colnz;
  result[3] = state.min_rownz;
  result[4] = state.nsearch_pivot;
}

namespace {
struct SingletonState {
  lu_int* pinv;
  lu_int* qinv;
  lu_int* l_begin;
  lu_int* l_index;
  double* l_value;
  lu_int* u_begin;
  lu_int* u_index;
  double* u_value;
  double* col_pivot;
  lu_int* w_begin;
  lu_int* w_index;
  double* w_value;
  lu_int* iwork;
};
} // namespace

extern "C" lu_int phase10a_singletons(
    lu_int m, const lu_int* begin, const lu_int* end, const lu_int* index,
    const double* value, lu_int lmem, lu_int umem, lu_int wmem,
    lu_int nzbias, double abstol, bool timed_out, const SingletonState* s,
    lu_int* result) {
  struct lu state{};
  state.m = m;
  state.pinv = s->pinv;
  state.qinv = s->qinv;
  state.Lbegin_p = s->l_begin;
  state.Lindex = s->l_index;
  state.Lvalue = s->l_value;
  state.Ubegin = s->u_begin;
  state.Uindex = s->u_index;
  state.Uvalue = s->u_value;
  state.col_pivot = s->col_pivot;
  state.Wbegin = s->w_begin;
  state.Windex = s->w_index;
  state.Wvalue = s->w_value;
  state.iwork1 = s->iwork;
  state.Lmem = lmem;
  state.Umem = umem;
  state.Wmem = wmem;
  state.nzbias = nzbias;
  state.abstol = abstol;
  state.basiclu_time_limit = timed_out ? -1.0 : LU_DOUBLE_INFINITY;
  const lu_int status = lu_singletons(&state, begin, end, index, value);
  result[0] = state.rank;
  result[1] = state.matrix_nz;
  result[2] = state.addmemL;
  result[3] = state.addmemU;
  result[4] = state.addmemW;
  return status;
}

extern "C" lu_int phase10a_setup_bump(
    lu_int m, const lu_int* begin, const lu_int* end, const lu_int* index,
    const double* value, lu_int rank, lu_int matrix_nz, lu_int wmem,
    double abstol, lu_int pad, double stretch, bool timed_out,
    const SingletonState* s, lu_int* w_end, lu_int* w_flink,
    lu_int* w_blink, lu_int* counts, lu_int* work, lu_int* report) {
  struct lu state{};
  state.m = m;
  state.rank = rank;
  state.matrix_nz = matrix_nz;
  state.Wmem = wmem;
  state.abstol = abstol;
  state.pad = pad;
  state.stretch = stretch;
  state.basiclu_time_limit = timed_out ? -1.0 : LU_DOUBLE_INFINITY;
  state.pinv = s->pinv;
  state.qinv = s->qinv;
  state.Lbegin_p = s->l_begin;
  state.Ubegin = s->u_begin;
  state.col_pivot = s->col_pivot;
  state.Wbegin = s->w_begin;
  state.Wend = w_end;
  state.Wflink = w_flink;
  state.Wblink = w_blink;
  state.Windex = s->w_index;
  state.Wvalue = s->w_value;
  state.colcount_flink = counts;
  state.colcount_blink = counts + 2 * m + 2;
  state.rowcount_flink = counts + 2 * (2 * m + 2);
  state.rowcount_blink = counts + 3 * (2 * m + 2);
  state.iwork0 = work;
  const lu_int status = lu_setup_bump(&state, begin, end, index, value);
  report[0] = state.bump_nz;
  report[1] = state.bump_size;
  report[2] = state.min_colnz;
  report[3] = state.min_rownz;
  report[4] = state.addmemW;
  return status;
}

extern "C" void phase10a_residual(
    const DenseFactors* f, lu_int m, lu_int rank, lu_int* p, lu_int* q,
    const lu_int* begin, const lu_int* end, const lu_int* index,
    const double* value, double* rhs, double* lhs, double* out) {
  struct lu state = load_dense(f, m, 0);
  state.rank = rank;
  state.pivotrow = p;
  state.pivotcol = q;
  state.work0 = rhs;
  state.work1 = lhs;
  lu_residual_test(&state, begin, end, index, value);
  out[0] = state.residual_test;
  out[1] = state.onenorm;
  out[2] = state.infnorm;
}

extern "C" lu_int phase10a_build_factors(
    lu_int m, lu_int rank, lu_int lmem, lu_int umem, lu_int wmem,
    lu_int pad, double stretch, bool timed_out, const SingletonState* s,
    lu_int* indices, double* row_pivot, lu_int* report, double* bounds) {
  struct lu state{};
  state.m = m;
  state.rank = rank;
  state.Lmem = lmem;
  state.Umem = umem;
  state.Wmem = wmem;
  state.pad = pad;
  state.stretch = stretch;
  state.basiclu_time_limit = timed_out ? -1.0 : LU_DOUBLE_INFINITY;
  state.pinv = state.pmap = s->pinv;
  state.qinv = state.qmap = s->qinv;
  state.Lbegin_p = s->l_begin;
  state.Lindex = s->l_index;
  state.Lvalue = s->l_value;
  state.Ubegin = s->u_begin;
  state.Uindex = s->u_index;
  state.Uvalue = s->u_value;
  state.col_pivot = s->col_pivot;
  state.Wbegin = s->w_begin;
  state.Windex = s->w_index;
  state.Wvalue = s->w_value;
  state.iwork1 = s->iwork;
  const lu_int stride = m + 1;
  state.pivotrow = indices;
  state.pivotcol = indices + stride;
  state.p = indices + 2 * stride;
  state.Lbegin = indices + 3 * stride;
  state.Ltbegin = indices + 4 * stride;
  state.Ltbegin_p = indices + 5 * stride;
  state.Rbegin = indices + 6 * stride;
  state.Wend = indices + 7 * stride;
  state.Wflink = indices + 8 * stride;
  state.Wblink = indices + 9 * stride;
  state.row_pivot = row_pivot;
  const lu_int status = lu_build_factors(&state);
  report[0] = state.Lnz;
  report[1] = state.Unz;
  report[2] = state.Rnz;
  report[3] = state.pivotlen;
  report[4] = state.addmemL;
  report[5] = state.addmemU;
  report[6] = state.addmemW;
  bounds[0] = state.min_pivot;
  bounds[1] = state.max_pivot;
  return status;
}

extern "C" lu_int phase10a_eliminate(
    lu_int m, lu_int lmem, lu_int umem, lu_int wmem, lu_int pad,
    double stretch, double droptol, double abstol, double reltol,
    lu_int maxsearch, bool search_rows, bool timed_out, bool whole_bump,
    const SingletonState* s, lu_int* w_end, lu_int* w_flink,
    lu_int* w_blink, lu_int* counts, lu_int* marked, double* work0,
    double* cancellation_bits, lu_int* report) {
  struct lu state{};
  state.m = m;
  state.Lmem = lmem;
  state.Umem = umem;
  state.Wmem = wmem;
  state.pad = pad;
  state.stretch = stretch;
  state.droptol = droptol;
  state.abstol = abstol;
  state.reltol = reltol;
  state.maxsearch = maxsearch;
  state.search_rows = search_rows;
  state.basiclu_time_limit = timed_out ? -1.0 : LU_DOUBLE_INFINITY;
  state.pinv = s->pinv;
  state.qinv = s->qinv;
  state.Lbegin_p = s->l_begin;
  state.Lindex = s->l_index;
  state.Lvalue = s->l_value;
  state.Ubegin = s->u_begin;
  state.Uindex = s->u_index;
  state.Uvalue = s->u_value;
  state.col_pivot = s->col_pivot;
  state.Wbegin = s->w_begin;
  state.Wend = w_end;
  state.Wflink = w_flink;
  state.Wblink = w_blink;
  state.Windex = s->w_index;
  state.Wvalue = s->w_value;
  state.colcount_flink = counts;
  state.colcount_blink = counts + 2 * m + 2;
  state.rowcount_flink = counts + 2 * (2 * m + 2);
  state.rowcount_blink = counts + 3 * (2 * m + 2);
  state.iwork0 = marked;
  state.work0 = work0;
  state.row_pivot = cancellation_bits;
  state.rank = report[0];
  state.rankdef = report[1];
  state.pivot_row = report[2];
  state.pivot_col = report[3];
  state.min_colnz = report[4];
  state.min_rownz = report[5];
  state.nsearch_pivot = report[6];
  state.nexpand = report[7];
  state.ngarbage = report[8];
  state.factor_flops = report[9];

  const lu_int status = whole_bump ? lu_factorize_bump(&state) : lu_pivot(&state);
  report[0] = state.rank;
  report[1] = state.rankdef;
  report[2] = state.pivot_row;
  report[3] = state.pivot_col;
  report[4] = state.min_colnz;
  report[5] = state.min_rownz;
  report[6] = state.nsearch_pivot;
  report[7] = state.nexpand;
  report[8] = state.ngarbage;
  report[9] = state.factor_flops;
  report[10] = state.addmemL;
  report[11] = state.addmemU;
  report[12] = state.addmemW;
  return status;
}

extern "C" basiclu_object* phase10a_object_new(lu_int m, double sparse,
                                               double compression, double growth) {
  basiclu_object* obj = new basiclu_object{};
  if (basiclu_obj_initialize(obj, m) != BASICLU_OK) {
    delete obj;
    return nullptr;
  }
  obj->xstore[BASICLU_SPARSE_THRESHOLD] = sparse;
  obj->xstore[BASICLU_COMPRESSION_THRESHOLD] = compression;
  obj->realloc_factor = growth;
  return obj;
}

extern "C" void phase10a_object_free(basiclu_object* obj) {
  basiclu_obj_free(obj);
  delete obj;
}

extern "C" lu_int phase10a_object_factorize(
    basiclu_object* obj, const lu_int* begin, const lu_int* end,
    const lu_int* index, const double* value, bool timed_out) {
  obj->xstore[BASICLU_TIME_LIMIT] = timed_out ? -1.0 : LU_DOUBLE_INFINITY;
  return basiclu_obj_factorize(obj, begin, end, index, value);
}

extern "C" lu_int phase10a_object_factors(
    basiclu_object* obj, lu_int* rowperm, lu_int* colperm, lu_int* lp, lu_int* li,
    double* lx, lu_int* up, lu_int* ui, double* ux) {
  return basiclu_obj_get_factors(obj, rowperm, colperm, lp, li, lx, up, ui, ux);
}

extern "C" lu_int phase10a_object_dense(basiclu_object* obj, const double* b,
                                         double* x, char trans) {
  return basiclu_obj_solve_dense(obj, b, x, trans);
}

extern "C" lu_int phase10a_object_sparse(
    basiclu_object* obj, lu_int nrhs, const lu_int* irhs, const double* xrhs,
    char trans, bool update, bool want_solution, lu_int* nz, lu_int* ilhs,
    double* lhs) {
  const lu_int status =
      update ? basiclu_obj_solve_for_update(obj, nrhs, irhs, xrhs, trans, want_solution)
             : basiclu_obj_solve_sparse(obj, nrhs, irhs, xrhs, trans);
  if (status == BASICLU_OK) {
    *nz = obj->nzlhs;
    std::copy(obj->ilhs, obj->ilhs + obj->nzlhs, ilhs);
    std::copy(obj->lhs, obj->lhs + static_cast<lu_int>(obj->xstore[BASICLU_DIM]), lhs);
  }
  return status;
}

extern "C" lu_int phase10a_object_update(basiclu_object* obj, double tableau) {
  return basiclu_obj_update(obj, tableau);
}

extern "C" void phase10a_object_snapshot(const basiclu_object* obj, double* out) {
  const int slots[] = {
      BASICLU_RANK, BASICLU_MATRIX_NZ, BASICLU_BUMP_NZ, BASICLU_BUMP_SIZE,
      BASICLU_LNZ, BASICLU_UNZ, BASICLU_RNZ, BASICLU_MIN_PIVOT, BASICLU_MAX_PIVOT,
      BASICLU_NSEARCH_PIVOT, BASICLU_NEXPAND, BASICLU_NGARBAGE, BASICLU_FACTOR_FLOPS,
      BASICLU_NFACTORIZE, BASICLU_CONDEST_L, BASICLU_NORM_L, BASICLU_NORMEST_LINV,
      BASICLU_CONDEST_U, BASICLU_NORM_U, BASICLU_NORMEST_UINV,
      BASICLU_RESIDUAL_TEST, BASICLU_MATRIX_ONENORM, BASICLU_MATRIX_INFNORM,
      BASICLU_NUPDATE, BASICLU_NFORREST, BASICLU_NUPDATE_TOTAL,
      BASICLU_NFORREST_TOTAL, BASICLU_NSYMPERM_TOTAL, BASICLU_MAX_ETA,
      BASICLU_PIVOT_ERROR, BASICLU_UPDATE_COST,
  };
  for (int i = 0; i < int(sizeof(slots) / sizeof(slots[0])); ++i)
    out[i] = obj->xstore[slots[i]];
}

#include "ipm/ipx/basiclu_wrapper.h"
#include "ipm/ipx/lp_solver.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using IpxWords = std::vector<std::uint64_t>;

void ipx_doubles(IpxWords& tape, const double* values, ipx::Int n) {
  for (ipx::Int j = 0; j < n; ++j) {
    std::uint64_t bits;
    std::memcpy(&bits, values + j, sizeof(bits));
    tape.push_back(bits);
  }
}

void ipx_indices(IpxWords& tape, const ipx::Int* index, ipx::Int n) {
  for (ipx::Int j = 0; j < n; ++j) tape.push_back(index[j]);
}

void ipx_factor(IpxWords& tape, const ipx::SparseMatrix& a) {
  tape.push_back(a.entries());
  ipx_indices(tape, a.colptr(), a.cols() + 1);
  ipx_indices(tape, a.rowidx(), a.entries());
  ipx_doubles(tape, a.values(), a.entries());
}
}  // namespace

// Obtain the starting basic set and KKT matrix from the live IPX route.
// Refactor the returned basis in ascending solver-column order and replay
// one replacement using another column from the same KKT matrix.
extern "C" std::size_t phase10a_ipx_basis_tape(std::uint64_t* out,
                                               std::size_t capacity) {
  using I = ipx::Int;
  const I n = 6, m = 5;
  const double cost[n] = {1, -3, 5, -1, 0.1, 2};
  const double lo[n] = {0, 0, 0, 0, 0, 0};
  const double hi[n] = {7, 7, 7, 7, 7, 7};
  const I start[n + 1] = {0, 3, 6, 8, 10, 12, 14};
  const I index[14] = {0, 1, 3, 0, 2, 4, 1, 3, 0, 4, 2, 4, 0, 3};
  const double value[14] = {1, 2, 1, 1, 1, -1, 2, -1, 2, 1, 1, 3, 1, 1};
  const double rhs[m] = {5, 6, 1, 1, 0};
  const char type[m] = {'=', '<', '>', '=', '>'};
  ipx::Parameters param;
  param.display = 0;
  param.highs_logging = 0;
  param.run_crossover = 0;
  param.stop_at_switch = 1;
  param.dualize = 0;
  ipx::LpSolver solver;
  solver.SetParameters(param);
  if (solver.LoadModel(n, 0, cost, lo, hi, m, start, index, value, rhs, type))
    return 0;
  solver.Solve();
  const auto info = solver.GetInfo();
  if (info.num_cols_solver != n + m || info.num_rows_solver != m) return 0;
  I rstat[m], cstat[n];
  if (solver.GetBasis(rstat, cstat)) return 0;
  I ap[n + m + 1];
  std::vector<I> ai(info.num_entries_solver);
  std::vector<double> ax(ai.size());
  if (solver.GetKKTMatrix(ap, ai.data(), ax.data(), nullptr)) return 0;
  std::vector<I> begin, end;
  I entering = -1;
  for (I j = 0; j < n + m; ++j) {
    if ((j < n ? cstat[j] : rstat[j - n]) == IPX_basic) {
      begin.push_back(ap[j]);
      end.push_back(ap[j + 1]);
    } else if (entering == -1 && ap[j] != ap[j + 1]) {
      entering = j;
    }
  }
  if (begin.size() != m || entering < 0) return 0;

  ipx::Control control;
  control.parameters(param);
  ipx::BasicLu lu(control, m);
  lu.timeLimit(INFINITY);
  lu.pivottol(param.lu_pivottol);
  IpxWords tape{m, ai.size()};
  ipx_indices(tape, begin.data(), m);
  ipx_indices(tape, end.data(), m);
  ipx_indices(tape, ai.data(), ai.size());
  ipx_doubles(tape, ax.data(), ax.size());
  for (bool strict : {true, false}) {
    tape.push_back(lu.Factorize(begin.data(), end.data(), ai.data(), ax.data(), strict));
    const double fill = lu.fill_factor();
    ipx_doubles(tape, &fill, 1);
    ipx::SparseMatrix l, u;
    I p[m], q[m];
    std::vector<I> dependent;
    lu.GetFactors(&l, &u, p, q, &dependent);
    ipx_indices(tape, p, m);
    ipx_indices(tape, q, m);
    tape.push_back(dependent.size());
    ipx_indices(tape, dependent.data(), dependent.size());
    ipx_factor(tape, l);
    ipx_factor(tape, u);
    for (bool trans : {false, true}) {
      ipx::Vector x(m);
      for (I k = 0; k < m; ++k) x[k] = (k % 2 == 0 ? 1 : -1) * (1.0 + k);
      if (trans)
        ipx::BackwardSolve(l, u, x);
      else
        ipx::ForwardSolve(l, u, x);
      ipx_doubles(tape, &x[0], m);
    }
  }
  const I from = ap[entering], count = ap[entering + 1] - from;
  ipx::IndexedVector ftran(m), btran(m);
  lu.FtranForUpdate(count, ai.data() + from, ax.data() + from, ftran);
  I leaving = 0;
  for (I k = 1; k < m; ++k)
    if (std::abs(ftran.elements()[k]) > std::abs(ftran.elements()[leaving]))
      leaving = k;
  lu.BtranForUpdate(leaving, btran);
  tape.insert(tape.end(), {static_cast<std::uint64_t>(from),
                           static_cast<std::uint64_t>(count),
                           static_cast<std::uint64_t>(leaving)});
  for (const auto* v : {&ftran, &btran}) {
    tape.push_back(v->nnz());
    ipx_indices(tape, v->pattern(), v->nnz());
    ipx_doubles(tape, v->elements(), m);
  }
  tape.push_back(lu.Update(ftran.elements()[leaving]));
  tape.push_back(lu.updates());
  tape.push_back(lu.NeedFreshFactorization());
  ipx::Vector b(m), x(m);
  for (I k = 0; k < m; ++k) b[k] = (k % 2 == 0 ? 1 : -1) * (1.0 + k);
  ipx_doubles(tape, &b[0], m);
  for (char trans : {'N', 'T'}) {
    lu.SolveDense(b, x, trans);
    ipx_doubles(tape, &x[0], m);
  }
  ipx::SparseMatrix basis;
  basis.LoadFromArrays(m, m, begin.data(), end.data(), ai.data(), ax.data());
  ipx_factor(tape, basis);
  ipx_factor(tape, ipx::Transpose(basis));
  for (char trans : {'N', 'T'}) {
    x = 0.125;
    ipx::MultiplyAdd(basis, b, -0.75, x, trans);
    ipx_doubles(tape, &x[0], m);
  }
  std::vector<double> scale(m);
  for (I k = 0; k < m; ++k) scale[k] = 0.5 + 0.375 * k;
  x = -0.125;
  ipx::AddNormalProduct(basis, scale.data(), b, x);
  ipx_doubles(tape, &x[0], m);
  if (capacity >= tape.size()) std::copy(tape.begin(), tape.end(), out);
  return tape.size();
}
