// Oracle shim for Phase 4 (MPS reading) and the Phase 3 sparse-matrix
// format layer. Everything here calls into the reference library itself
// (reference/install-*/lib/libhighs.so).
//
// Results are returned as a canonical text dump whose format the Rust tests
// reproduce field for field: integers in decimal, doubles as the 16 hex
// digits of their bit pattern, strings and vectors with their lengths.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <utility>
#include <vector>

#include "io/Filereader.h"
#include "io/FilereaderLp.h"
#include "io/FilereaderMps.h"
#include "io/HMPSIO.h"
#include "io/HMpsFF.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"
#include "model/HighsModel.h"
#include "util/HighsMatrixPic.h"
#include "util/HighsSparseMatrix.h"

#include "oracle_dump.h"

namespace {

std::string g_log4;

void log_cb4(HighsLogType type, const char* msg, void*) {
  g_log4 += std::to_string(int(type));
  g_log4 += '|';
  g_log4 += msg;
  g_log4 += '\x1f';
}

char* to_malloc(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(malloc(s.size() + 1));
  memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *len = s.size();
  return p;
}

}  // namespace

extern "C" {

void oracle_free(void* p) { free(p); }

// Reads `path` (mode 0: HMpsFF::loadProblem; mode 1:
// FilereaderMps::readModelFromFile with mps_parser_type_free; modes 2-4: the
// same with the fixed-format reader and keep_n_rows = mode - 3) into a
// default-constructed HighsModel. Returns the return code; the model dump
// and the captured log ("type|message\x1f" per call) are malloc'd.
int32_t oracle_mps_read(const char* path, int32_t mode, int32_t log_dev_level,
                        char** dump, size_t* dump_len, char** log,
                        size_t* log_len) {
  HighsOptions options;
  // log_dev_level -1: output off, so nothing is formatted (hazard H23).
  options.output_flag = log_dev_level >= 0;
  options.log_to_console = false;
  options.log_dev_level = log_dev_level >= 0 ? log_dev_level : 0;
  options.log_options.user_log_callback = log_cb4;
  g_log4.clear();
  HighsModel model;
  int32_t rc;
  if (mode == 0) {
    free_format_parser::HMpsFF parser(options.log_options);
    rc = int32_t(parser.loadProblem(std::string(path), model));
    rc = rc * 2 + (parser.warning_issued_ ? 1 : 0);
  } else {
    // mode 1: free format (with hand-over); modes 2, 3, 4: fixed format with
    // keep_n_rows = -1, 0, 1.
    options.mps_parser_type_free = mode == 1;
    if (mode >= 2) options.keep_n_rows = mode - 3;
    rc = int32_t(
        FilereaderMps().readModelFromFile(options, std::string(path), model));
  }
  Dump o;
  dump_model(o, model);
  *dump = to_malloc(o.s, dump_len);
  *log = to_malloc(g_log4, log_len);
  return rc;
}

// Reads `in_path` with FilereaderMps (free format with hand-over, output
// off), then writes the model to `out_path` with writeModelAsMps (output on
// at `log_dev_level`). Returns the write status, or 100 + the read return
// code when the read fails. The write log is malloc'd.
int32_t oracle_mps_write(const char* in_path, const char* out_path,
                         int32_t free_format, int32_t log_dev_level,
                         char** log, size_t* log_len) {
  HighsOptions options;
  options.output_flag = false;
  options.log_to_console = false;
  options.log_options.user_log_callback = log_cb4;
  HighsModel model;
  FilereaderRetcode rc =
      FilereaderMps().readModelFromFile(options, std::string(in_path), model);
  g_log4.clear();
  int32_t status;
  if (rc != FilereaderRetcode::kOk && rc != FilereaderRetcode::kWarning) {
    status = 100 + int32_t(rc);
  } else {
    options.output_flag = true;
    options.log_dev_level = log_dev_level;
    status = int32_t(writeModelAsMps(options, std::string(out_path), model,
                                     free_format != 0));
  }
  *log = to_malloc(g_log4, log_len);
  return status;
}

// Reads `path` into a default-constructed model. mode 0:
// FilereaderLp::readModelFromFile; mode 1: Filereader::getFilereader, its
// readModelFromFile (or -1 when it gives NULL), then
// interpretFilereaderRetcode. Dump and log as for oracle_mps_read.
int32_t oracle_file_read(const char* path, int32_t mode, int32_t log_dev_level,
                         char** dump, size_t* dump_len, char** log,
                         size_t* log_len) {
  HighsOptions options;
  options.output_flag = log_dev_level >= 0;
  options.log_to_console = false;
  options.log_dev_level = log_dev_level >= 0 ? log_dev_level : 0;
  options.log_options.user_log_callback = log_cb4;
  g_log4.clear();
  HighsModel model;
  int32_t rc;
  if (mode == 0) {
    rc = int32_t(FilereaderLp().readModelFromFile(options, std::string(path),
                                                   model));
  } else {
    Filereader* reader =
        Filereader::getFilereader(options.log_options, std::string(path));
    if (reader == NULL) {
      rc = -1;
    } else {
      FilereaderRetcode code =
          reader->readModelFromFile(options, std::string(path), model);
      interpretFilereaderRetcode(options.log_options, std::string(path), code);
      rc = int32_t(code);
      delete reader;
    }
  }
  Dump o;
  dump_model(o, model);
  *dump = to_malloc(o.s, dump_len);
  *log = to_malloc(g_log4, log_len);
  return rc;
}

// Reads `in_path` through getFilereader (output off), then writes the
// model to `out_path` through getFilereader(out_path) (so by the output
// extension: .mps or .lp) with output on. Returns the write status, 100 +
// the read code when the read fails, -1/-2 when no reader/writer exists.
int32_t oracle_file_write(const char* in_path, const char* out_path,
                          int32_t log_dev_level, char** log, size_t* log_len) {
  HighsOptions options;
  options.output_flag = false;
  options.log_to_console = false;
  options.log_options.user_log_callback = log_cb4;
  HighsModel model;
  Filereader* reader =
      Filereader::getFilereader(options.log_options, std::string(in_path));
  int32_t status;
  if (reader == NULL) {
    status = -1;
  } else {
    FilereaderRetcode rc =
        reader->readModelFromFile(options, std::string(in_path), model);
    delete reader;
    g_log4.clear();
    if (rc != FilereaderRetcode::kOk && rc != FilereaderRetcode::kWarning) {
      status = 100 + int32_t(rc);
    } else {
      // As Highs::passModel does before any write: the MPS readers leave
      // the matrix dimensions at 0, and the LP writer transposes by them.
      model.lp_.setMatrixDimensions();
      options.output_flag = true;
      options.log_dev_level = log_dev_level;
      Filereader* writer =
          Filereader::getFilereader(options.log_options, std::string(out_path));
      if (writer == NULL) {
        status = -2;
      } else {
        status = int32_t(
            writer->writeModelToFile(options, std::string(out_path), model));
        delete writer;
      }
    }
  }
  *log = to_malloc(g_log4, log_len);
  return status;
}

// Reads `in_path` through getFilereader (output off; the matrix dimensions
// set as Highs does), then writes the picture of the constraint matrix
// (which 0) or the Hessian (which 1) to `prefix`.pbm. Returns the status, or
// 100 + the read code when the read fails.
int32_t oracle_matrix_pic(const char* in_path, const char* prefix,
                          int32_t which, char** log, size_t* log_len) {
  HighsOptions options;
  options.output_flag = false;
  options.log_to_console = false;
  options.log_options.user_log_callback = log_cb4;
  HighsModel model;
  Filereader* reader =
      Filereader::getFilereader(options.log_options, std::string(in_path));
  FilereaderRetcode rc =
      reader->readModelFromFile(options, std::string(in_path), model);
  delete reader;
  g_log4.clear();
  int32_t status;
  if (rc != FilereaderRetcode::kOk && rc != FilereaderRetcode::kWarning) {
    status = 100 + int32_t(rc);
  } else {
    model.lp_.setMatrixDimensions();
    options.output_flag = true;
    status = int32_t(which == 0 ? writeLpMatrixPicToFile(options, prefix,
                                                         model.lp_)
                                : writeHessianPicToFile(options, prefix,
                                                        model.hessian_));
  }
  *log = to_malloc(g_log4, log_len);
  return status;
}

// extractModelName(name), copied into out (capacity cap); returns length.
size_t oracle_extract_model_name(const char* name, char* out, size_t cap) {
  std::string r = extractModelName(std::string(name));
  size_t n = r.size() < cap ? r.size() : cap;
  memcpy(out, r.data(), n);
  return r.size();
}

// std::sort on (key, tag) pairs by key only; writes the resulting tags.
void oracle_std_sort_pairs(int64_t n, const int64_t* keys, int64_t* tags) {
  std::vector<std::pair<int64_t, int64_t>> v(n);
  for (int64_t i = 0; i < n; i++) v[i] = std::make_pair(keys[i], tags[i]);
  std::sort(v.begin(), v.end(),
            [](const std::pair<int64_t, int64_t>& a,
               const std::pair<int64_t, int64_t>& b) {
              return a.first < b.first;
            });
  for (int64_t i = 0; i < n; i++) tags[i] = v[i].second;
}

// std::nth_element on (key, tag) pairs by key only; writes the resulting
// tags (used by HEkkDualRHS::createInfeasList on doubles).
void oracle_std_nth_element_pairs(int64_t n, int64_t nth, const int64_t* keys,
                                  int64_t* tags) {
  std::vector<std::pair<int64_t, int64_t>> v(n);
  for (int64_t i = 0; i < n; i++) v[i] = std::make_pair(keys[i], tags[i]);
  std::nth_element(v.begin(), v.begin() + nth, v.end(),
                   [](const std::pair<int64_t, int64_t>& a,
                      const std::pair<int64_t, int64_t>& b) {
                     return a.first < b.first;
                   });
  for (int64_t i = 0; i < n; i++) tags[i] = v[i].second;
}

// Sparse-matrix format layer. The input matrix is built field by field (as
// a reader would), then `op` is applied:
//   0 ensureColwise  1 ensureRowwise  2 createRowwise into a fresh matrix
//   3 createColwise into a fresh matrix  4 getRowwise  5 getColwise
//   6 exactResize  7 setEmptyColwise(num_col)  8 clear
//   9 setFormat(colwise)  10 setFormat(rowwise)  11 range from (1e300, 0)
// The dump is that of the resulting matrix (and, for 11, the range).
int32_t oracle_matrix_op(int32_t op, int32_t format, int64_t num_col,
                         int64_t num_row, const int64_t* start,
                         int64_t start_len, const int64_t* index,
                         const double* value, int64_t nnz, const char* name,
                         char** dump, size_t* dump_len) {
  HighsSparseMatrix m;
  m.name_ = name;
  m.format_ = MatrixFormat(format);
  m.num_col_ = HighsInt(num_col);
  m.num_row_ = HighsInt(num_row);
  m.start_.assign(start, start + start_len);
  m.index_.assign(index, index + nnz);
  m.value_.assign(value, value + nnz);
  Dump o;
  switch (op) {
    case 0:
      m.ensureColwise();
      break;
    case 1:
      m.ensureRowwise();
      break;
    case 2: {
      HighsSparseMatrix t;
      t.createRowwise(m);
      m = t;
      break;
    }
    case 3: {
      HighsSparseMatrix t;
      t.createColwise(m);
      m = t;
      break;
    }
    case 4:
      m = m.getRowwise();
      break;
    case 5:
      m = m.getColwise();
      break;
    case 6:
      m.exactResize();
      break;
    case 7:
      m.setEmptyColwise(HighsInt(num_col));
      break;
    case 8:
      m.clear();
      break;
    case 9:
      m.setFormat(MatrixFormat::kColwise);
      break;
    case 10:
      m.setFormat(MatrixFormat::kRowwise);
      break;
    case 11: {
      double lo = 1e300, hi = 0;
      m.range(lo, hi);
      o.d("range.min", lo);
      o.d("range.max", hi);
      break;
    }
  }
  dump_matrix(o, "", m);
  *dump = to_malloc(o.s, dump_len);
  return 0;
}

}  // extern "C"

#ifdef ORACLE_ZLIB
#include <zlib.h>
extern "C" {
// Compresses the file `in` into `out` with zlib: format 0 gzip, 1 zlib,
// 2 raw deflate (not detected by zstr). Returns 0 on success.
int32_t oracle_zcompress(const char* in, const char* out, int32_t format,
                         int32_t level) {
  FILE* fi = fopen(in, "rb");
  if (!fi) return -1;
  std::string data;
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, fi)) > 0) data.append(buf, n);
  fclose(fi);
  z_stream zs;
  memset(&zs, 0, sizeof zs);
  const int window_bits = format == 0 ? 15 + 16 : format == 1 ? 15 : -15;
  if (deflateInit2(&zs, level, Z_DEFLATED, window_bits, 8,
                   Z_DEFAULT_STRATEGY) != Z_OK)
    return -2;
  std::string result(deflateBound(&zs, data.size()) + 64, '\0');
  zs.next_in = reinterpret_cast<Bytef*>(&data[0]);
  zs.avail_in = uInt(data.size());
  zs.next_out = reinterpret_cast<Bytef*>(&result[0]);
  zs.avail_out = uInt(result.size());
  int ret = deflate(&zs, Z_FINISH);
  deflateEnd(&zs);
  if (ret != Z_STREAM_END) return -3;
  result.resize(zs.total_out);
  FILE* fo = fopen(out, "wb");
  if (!fo) return -4;
  fwrite(result.data(), 1, result.size(), fo);
  fclose(fo);
  return 0;
}
}
#endif
