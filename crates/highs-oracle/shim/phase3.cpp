// Oracle shim for Phase 3: data model, options and logging. These parts are
// called in the reference library itself (reference/install-*/lib/
// libhighs.so), so the oracle is the compiled HiGHS, not a recompilation.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"
#include "lp_data/HighsStatus.h"
#include "model/HighsModel.h"
#include "util/HighsSparseMatrix.h"

namespace {

void put_escaped(FILE* f, const std::string& s) {
  for (unsigned char c : s) {
    if (c == '\\')
      fputs("\\\\", f);
    else if (c == '\t')
      fputs("\\t", f);
    else if (c == '\n')
      fputs("\\n", f);
    else
      fputc(c, f);
  }
}

std::string g_log;
void log_cb(HighsLogType type, const char* msg, void*) {
  g_log += std::to_string(int(type));
  g_log += '|';
  g_log += msg;
  g_log += '\x1f';
}

struct OptionsHandle {
  HighsOptions options;
};

}  // namespace

extern "C" {

// Writes every option record of a default HighsOptions object as a line:
// index, type, name, advanced, description, default, lower, upper (doubles
// as 16 hex digits of their bits).
int32_t oracle_options_dump(const char* path) {
  HighsOptions options;
  FILE* f = fopen(path, "w");
  if (!f) return -1;
  for (size_t i = 0; i < options.records.size(); ++i) {
    OptionRecord* r = options.records[i];
    fprintf(f, "%zu\t%d\t%s\t%d\t", i, int(r->type), r->name.c_str(),
            int(r->advanced));
    put_escaped(f, r->description);
    fputc('\t', f);
    if (r->type == HighsOptionType::kBool) {
      OptionRecordBool* b = static_cast<OptionRecordBool*>(r);
      fprintf(f, "%d\t\t", int(b->default_value));
    } else if (r->type == HighsOptionType::kInt) {
      OptionRecordInt* b = static_cast<OptionRecordInt*>(r);
      fprintf(f, "%lld\t%lld\t%lld", (long long)b->default_value,
              (long long)b->lower_bound, (long long)b->upper_bound);
    } else if (r->type == HighsOptionType::kDouble) {
      OptionRecordDouble* b = static_cast<OptionRecordDouble*>(r);
      uint64_t d, l, u;
      std::memcpy(&d, &b->default_value, 8);
      std::memcpy(&l, &b->lower_bound, 8);
      std::memcpy(&u, &b->upper_bound, 8);
      fprintf(f, "%016llx\t%016llx\t%016llx", (unsigned long long)d,
              (unsigned long long)l, (unsigned long long)u);
    } else {
      OptionRecordString* b = static_cast<OptionRecordString*>(r);
      put_escaped(f, b->default_value);
      fputs("\t\t", f);
    }
    fputc('\n', f);
  }
  fclose(f);
  return int32_t(options.records.size());
}

// ---- options through the library: handles, setting, reporting ----
void* oracle_opts_new() {
  OptionsHandle* h = new OptionsHandle;
  h->options.output_flag = true;
  h->options.log_to_console = false;
  h->options.log_options.user_log_callback = log_cb;
  return h;
}
void oracle_opts_free(void* h) { delete static_cast<OptionsHandle*>(h); }
// setLocalOptionValue(..., const std::string&) on the handle's records.
int32_t oracle_opts_set(void* hv, const char* name, const char* value) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  return int32_t(setLocalOptionValue(h->options.log_options, name,
                                     h->options.log_options,
                                     h->options.records, std::string(value)));
}
int32_t oracle_opts_set_typed(void* hv, const char* name, int32_t kind,
                              int64_t i, double d) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  std::string n(name);
  if (kind == 0)
    return int32_t(setLocalOptionValue(h->options.log_options, n,
                                       h->options.records, i != 0));
  if (kind == 1)
    return int32_t(setLocalOptionValue(h->options.log_options, n,
                                       h->options.records, HighsInt(i)));
  return int32_t(
      setLocalOptionValue(h->options.log_options, n, h->options.records, d));
}
// Current value of record `index` as text: bools 0/1, ints decimal, doubles
// as 16 hex digits of the bits, strings raw.
size_t oracle_opts_get(void* hv, size_t index, char* out, size_t cap) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  OptionRecord* r = h->options.records[index];
  std::string v;
  char buf[64];
  if (r->type == HighsOptionType::kBool) {
    v = *static_cast<OptionRecordBool*>(r)->value ? "1" : "0";
  } else if (r->type == HighsOptionType::kInt) {
    snprintf(buf, sizeof buf, "%lld",
             (long long)*static_cast<OptionRecordInt*>(r)->value);
    v = buf;
  } else if (r->type == HighsOptionType::kDouble) {
    uint64_t b;
    std::memcpy(&b, static_cast<OptionRecordDouble*>(r)->value, 8);
    snprintf(buf, sizeof buf, "%016llx", (unsigned long long)b);
    v = buf;
  } else {
    v = *static_cast<OptionRecordString*>(r)->value;
  }
  size_t n = std::min(v.size(), cap);
  std::memcpy(out, v.data(), n);
  return n;
}
int32_t oracle_opts_pass(void* from, void* to) {
  OptionsHandle* f = static_cast<OptionsHandle*>(from);
  OptionsHandle* t = static_cast<OptionsHandle*>(to);
  return int32_t(passLocalOptions(t->options.log_options, f->options, t->options));
}
void oracle_opts_reset(void* hv) {
  resetLocalOptions(static_cast<OptionsHandle*>(hv)->options.records);
}
int32_t oracle_opts_check(void* hv) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  return int32_t(checkOptions(h->options.log_options, h->options.records));
}
int32_t oracle_opts_write(void* hv, const char* path, int32_t deviations,
                          int32_t file_type) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  FILE* f = fopen(path, "w");
  if (!f) return -9;
  HighsStatus s = writeOptionsToFile(f, h->options.log_options,
                                     h->options.records, deviations != 0,
                                     HighsFileType(file_type));
  fclose(f);
  return int32_t(s);
}
// Captured log messages ("type|message" separated by 0x1f); clears them.
size_t oracle_log_take(char* out, size_t cap) {
  size_t n = std::min(g_log.size(), cap);
  std::memcpy(out, g_log.data(), n);
  g_log.clear();
  return n;
}
// ---- HighsIO helpers ----
size_t oracle_double_to_string(double v, double tol, char* out) {
  std::array<char, 32> s = highsDoubleToString(v, tol);
  size_t n = strnlen(s.data(), 32);
  std::memcpy(out, s.data(), n);
  return n;
}
size_t oracle_gap_to_string(double gap, char* out) {
  std::array<char, 32> s = highsGapToString(gap);
  size_t n = strnlen(s.data(), 32);
  std::memcpy(out, s.data(), n);
  return n;
}
size_t oracle_io_strings(int32_t op, int64_t i, double d, const char* str,
                         char* out, size_t cap) {
  std::string r;
  switch (op) {
    case 0: r = highsBoolToString(i & 1, HighsInt(i >> 1)); break;
    case 1: r = highsIntToPlural(HighsInt(i), false); break;
    case 2: r = highsIntToPlural(HighsInt(i), true); break;
    case 3: r = highsIntToBe(HighsInt(i)); break;
    case 4: r = highsTimeToString(d); break;
    case 5: r = highsTimeSecondToString(d); break;
    case 6: r = highsInsertMdEscapes(str); break;
    case 7: r = highsInsertMdId(str); break;
    case 8: r = getFilenameExt(str); break;
    case 9: r = highsStatusToString(HighsStatus(i)); break;
    case 10: r = std::to_string(int(worseStatus(HighsStatus(i % 3 - 1),
                                                 HighsStatus(i / 3 % 3 - 1))));
      break;
  }
  size_t n = std::min(r.size(), cap);
  std::memcpy(out, r.data(), n);
  return n;
}
// highsLogUser / highsLogDev with one of a fixed set of formats.
void oracle_log_call(void* hv, int32_t dev, int32_t type, int32_t fmt,
                     int64_t i, double d, const char* str) {
  OptionsHandle* h = static_cast<OptionsHandle*>(hv);
  const HighsLogOptions& lo = h->options.log_options;
  HighsLogType t = HighsLogType(type);
#define ORACLE_LOG(...)                 \
  do {                                  \
    if (dev)                            \
      highsLogDev(lo, t, __VA_ARGS__);  \
    else                                \
      highsLogUser(lo, t, __VA_ARGS__); \
  } while (0)
  switch (fmt) {
    case 0: ORACLE_LOG("Value %d and %g with %s\n", int(i), d, str); break;
    case 1: ORACLE_LOG("%s", str); break;
    case 2: ORACLE_LOG("%-12s|%12.4e|%+.3f|%5d%%\n", str, d, d, int(i)); break;
    case 3: ORACLE_LOG("Plain message\n"); break;
  }
#undef ORACLE_LOG
}

}  // extern "C"
