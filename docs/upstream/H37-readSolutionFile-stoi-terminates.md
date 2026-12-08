# Draft issue for ERGO-Code/HiGHS: `readSolutionFile` terminates on a sparse solution file with CRLF line endings or a trailing space

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port. Not yet reported.*

## Title

Reading a sparse/partial solution file with Windows line endings (or a trailing space) aborts with `std::invalid_argument: stoi`

## Summary

In the sparse and partial branches of `readSolutionFile` (`highs/lp_data/HighsLpUtils.cpp`, v1.16.1 = `ae2dc9ee98`), each column line goes to `readSolutionFileColumnLineOk`. After the value has been read, the function looks for an optional column index:

```cpp
  if (!column_section_line_ss.eof()) {
    std::string index_string;
    column_section_line_ss >> index_string;
    if (index_string[std::strspn(index_string.c_str(), kLegalIntegerCharacters)])
      return false;
    index = std::stoi(index_string);
  }
```

If anything but the end of the line follows the value, the stream is not at its end. That includes the `\r` of a CRLF line, which `std::getline` keeps, and a trailing space. `>> index_string` then skips the whitespace, reaches the end and extracts nothing, so `index_string` stays empty. The legal-character test looks at `index_string[0]`, which is the terminating `'\0'`, so it passes. `std::stoi("")` throws `std::invalid_argument`. Nothing catches it, so the program terminates.

A sparse solution file written by HiGHS on Windows (or edited there) therefore cannot be read back, and the user gets an abort instead of an error status.

The same pattern is in `readSolutionFileHashKeywordIntLineOk` and `readSolutionFileColumnHeaderLineOk`. There a missing count reaches `std::stoi("")`, for example a section header `# Columns` with nothing after it. A count that has only legal characters but does not convert (`e`, `+-1`) or overflows `int` also throws. So does a column index like that.

## Reproduction

`h37-crlf-sparse.sol` (CRLF line endings) and `h37-trailing-space.sol` (one trailing space after the value) are both read by `h37-repro.cpp`, which builds a two-column LP with names `x0`, `x1` and calls `readSolutionFile` with the default style:

```
$ g++ -std=c++11 -O2 -DNDEBUG -I<build> -I<install>/include/highs -I<src>/highs -I<src>/extern \
      h37-repro.cpp -L<install>/lib -lhighs -o h37-repro
$ ./h37-repro c      # CRLF file
terminate called after throwing an instance of 'std::invalid_argument'
  what():  stoi
Aborted (core dumped)                   # exit status 134
$ ./h37-repro s      # trailing space
terminate called after throwing an instance of 'std::invalid_argument'
  what():  stoi
Aborted (core dumped)
```

The command-line program aborts the same way, here with a two-column LP model `m.lp` whose columns are `x0` and `x1`:

```
$ highs --read_solution_file h37-crlf-sparse.sol m.lp
...
Set option read_solution_file to "h37-crlf-sparse.sol"
terminate called after throwing an instance of 'std::invalid_argument'
  what():  stoi
Aborted (core dumped)
```

## Suggested fix

- Read the optional index only if `>> index_string` succeeds:

  ```cpp
  if (column_section_line_ss >> index_string) { ...check and convert... }
  ```

  Or test for an empty string before `std::stoi`.
- In all three helpers, catch `std::invalid_argument` and `std::out_of_range` from `std::stoi`, and return `false` so that the caller reports an error.

## Environment

HiGHS v1.16.1 (`ae2dc9ee98`), Release build (GCC 13.3, glibc 2.39, x86-64 Linux), `HighsInt` 32 and 64 bit.
