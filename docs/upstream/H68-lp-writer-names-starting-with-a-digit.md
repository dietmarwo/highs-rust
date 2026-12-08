# Draft issue for ERGO-Code/HiGHS: the LP writer writes names its reader rejects

*Draft for Dietmar to file. Found by the command-line tests of the highs-rust port (stage 8f). Not yet reported.*

Reference: v1.16.1 (`ae2dc9ee98`).

**To reproduce** with the unmodified `highs` program:

```
highs --presolve off --write_model_file m.lp check/instances/25fv47.mps
highs m.lp
```

The first run solves and writes `m.lp`. The second ends with

```
  = help: `5C0ST` looks like a name, but names cannot start with a digit
ERROR:   Parser error reading m.lp
Error loading file
```

25fv47 has row and column names such as `2SF145` and `5C0ST`. The LP writer accepts them: `highs/lp_data/HighsModelUtils.h:17` allows a digit as the first character of a name, and its comment says HiGHS can read such names. The LP reader does not (`highs/io/LpReader.cpp:905`).

**Suggested fix:** either let the writer treat a leading digit as an illegal name (it then writes generated names and warns, as it does for names with spaces), or let the reader accept it.
