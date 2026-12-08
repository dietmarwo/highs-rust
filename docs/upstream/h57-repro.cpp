// H57: solveMip sets objective_bound to infinity and does not restore it.
// Build: g++ -O2 -std=c++11 h57-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h57
#include <cstdio>
#include "Highs.h"
int main() {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  // max x + y  s.t.  x + 2y <= 3.5,  x, y integer in [0, 3]
  highs.addVar(0, 3);
  highs.addVar(0, 3);
  highs.changeColCost(0, 1);
  highs.changeColCost(1, 1);
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  highs.changeColIntegrality(1, HighsVarType::kInteger);
  const HighsInt index[2] = {0, 1};
  const double value[2] = {1, 2};
  highs.addRow(-kHighsInf, 3.5, 2, index, value);
  highs.changeObjectiveSense(ObjSense::kMaximize);
  highs.setOptionValue("objective_bound", 10.0);
  double before, after;
  highs.getOptionValue("objective_bound", before);
  highs.run();
  highs.getOptionValue("objective_bound", after);
  std::printf("objective_bound before run: %g, after run: %g\n", before, after);
  return 0;
}
