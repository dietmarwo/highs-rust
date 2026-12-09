// Does readSolutionFile terminate on a sparse solution file with CRLF lines?
#include <cstdio>
#include <fstream>
#include "Highs.h"
#include "lp_data/HighsLpUtils.h"

int main(int argc, char** argv) {
  const char* text = argv[1][0] == 'c'
      ? "Model status\r\nOptimal\r\n\r\n# Primal solution values\r\nFeasible\r\nObjective 0.5\r\n# Columns -1\r\nx1 2.5\r\n"
      : "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 0.5\n# Columns -1\nx1 2.5 \n";
  { std::ofstream f("sol.txt", std::ios::binary); f << text; }
  HighsLp lp;
  lp.num_col_ = 2; lp.num_row_ = 0;
  lp.col_cost_ = {0, 0}; lp.col_lower_ = {0, 0}; lp.col_upper_ = {1, 1};
  lp.a_matrix_.num_col_ = 2; lp.a_matrix_.start_ = {0, 0, 0};
  lp.col_names_ = {"x0", "x1"};
  HighsOptions options;
  HighsBasis basis; HighsSolution solution;
  HighsStatus s = readSolutionFile("sol.txt", options, lp, basis, solution, kSolutionStyleRaw);
  printf("returned %d, x1 = %g\n", int(s), solution.col_value.size() > 1 ? solution.col_value[1] : -1.0);
  return 0;
}
