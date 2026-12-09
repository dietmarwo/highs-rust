# Draft issue for ERGO-Code/HiGHS: `readSolutionFile` hangs when a file ends with an `Objective_bound` line

*Draft for Dietmar to file. Found by the differential tests of the highs-rust port. Not yet reported.*

## Title

`--read_solution_file` never returns when the file ends with an `Objective_bound` or `MIP_rel_gap` line that has no newline

## Summary

`readSolutionFile` (`highs/lp_data/HighsLpUtils.cpp`, v1.16.1 = `ae2dc9ee98`) looks for the `# Columns` header after the objective line, skipping `Objective_bound` and `MIP_rel_gap` lines:

```cpp
    std::string column_section_line;
    for (;;) {
      std::getline(in_file, column_section_line);
      std::stringstream column_section_line_ss(column_section_line);
      if (!readSolutionFileColumnHeaderLineOk(hash, keyword, value_string,
                                              num_col, qualifier_string,
                                              column_section_line_ss)) {
        if (hash != "#") {
          if (hash == "Objective_bound" || hash == "MIP_rel_gap") continue;
        }
        ...error...
      }
      break;
    }
```

`column_section_line` is declared outside the loop. Suppose the last line of the file is `Objective_bound 0.5` with no newline. `std::getline` reads it and sets eofbit. On the next pass `std::getline` fails before it clears the string, so the line is still `Objective_bound 0.5` and the loop `continue`s. That repeats for ever. The same happens with `MIP_rel_gap`, and whenever the stream has failed by the time such a line is the current one.

## Reproduction

`h35-objective-bound-hang.sol` is a raw solution file cut after its `Objective_bound` line, with no final newline. `m.lp` is any small model:

```
$ timeout 10 highs --read_solution_file h35-objective-bound-hang.sol m.lp
...
Set option read_solution_file to "h35-objective-bound-hang.sol"
$ echo $?
124                                    # killed by timeout; it does not stop by itself
```

## Suggested fix

Leave the loop when `std::getline` fails:

```cpp
      if (!std::getline(in_file, column_section_line)) {
        highsLogUser(log_options, HighsLogType::kError,
                     "readSolutionFile: No column section found\n");
        return readSolutionFileErrorReturn(in_file);
      }
```

Or declare `column_section_line` inside the loop, so that a failed read leaves it empty and the existing error path is taken.

## Environment

HiGHS v1.16.1 (`ae2dc9ee98`), Release build (GCC 13.3, glibc 2.39, x86-64 Linux).
