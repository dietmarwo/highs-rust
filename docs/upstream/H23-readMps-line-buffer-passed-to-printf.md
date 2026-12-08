# Draft issue for ERGO-Code/HiGHS: fixed-format MPS reader passes `std::array` to `%s` (crash or garbage)

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port. Not yet reported.*

## Title

Fixed-format MPS reader segfaults when an RHS entry names an unknown row (`std::array` passed to `%s`)

## Summary

Four diagnostics in `readMps` (`highs/io/HMPSIO.cpp`, v1.16.1 = `ae2dc9ee98`, lines 203, 257, 345 and 411) pass the line buffer to a `%s` conversion as the `std::array<char, 128>` object `line`, not as `line.data()`. A class object passed through `...` is copied onto the stack, so `%s` takes whatever pointer happens to be in the next argument register. Depending on that register, HiGHS prints an empty string, prints `(null)`, or crashes in `strlen`.

The RHS variant goes through `highsLogUser` at Info level, so it is formatted with default options. The other three use `highsLogDev` and are formatted only with `log_dev_level > 0`.

## Reproduction

`h23-crash.mps` (5 lines) and an options file with `mps_parser_type_free = false`:

```
$ printf 'mps_parser_type_free = false\n' > fixed.opt
$ highs --options_file fixed.opt h23-crash.mps
...
No objective row found
RHS     section contains row C0000058 not in ROWS    section, line:
Segmentation fault (core dumped)          # exit status 139
```

Backtrace (`highs` built from v1.16.1 with the default Release flags, GCC 13.3, glibc 2.39, x86-64):

```
#0  __strlen_evex ()
#1  __printf_buffer ()                     stdio-common/vfprintf-process-arg.c:435
#2  __vfprintf_internal (format="RHS     section contains row %-8s not in ROWS    section, line: %s\n")
#3  highsLogUser(HighsLogOptions const&, HighsLogType, char const*, ...)
#4  readMps(...)
#5  FilereaderMps::readModelFromFile(...)
#6  Highs::readModel(...)
```

The fixed-format reader is also reached with **default** options whenever the free-format reader hands over because of a name with spaces. `h23-garbage.mps` does that: it runs to completion, but the message shows nothing after `line:`.

```
$ highs h23-garbage.mps
WARNING: Free format reader has detected row name with spaces: switching to fixed format parser
RHS     section contains row NOSUCHRW not in ROWS    section, line:
```

## Cause and fix

In each of the four calls, the last argument is `line` (the `std::array`). Passing `line.data()` fixes all four. Declaring `highsLogUser`/`highsLogDev` with `__attribute__((format(printf, 3, 4)))` under GCC/Clang would let the compiler flag such calls.

## Related observations (same reader, for the maintainers' judgement)

- `h23-crash.mps` has no RHS lines, but its BOUNDS entries end up in that message. The reader treats whatever section follows COLUMNS as the RHS section, so a fixed-format file without an RHS section loses its bounds.
- With `ZLIB=ON`, the fixed-format reader hangs on a corrupt compressed file: a gzip of `check/instances/adlittle.mps` with one bit flipped was still running after 15 s, while the free-format reader stops with a parser error. The stream opened with `zstr::ifstream::open` has no exceptions enabled, `load_mpsLine` clears the bad state, and the next read fails again.
