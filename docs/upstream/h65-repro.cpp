// H65: a failed run with user scaling deletes Hessian entries for good.
// Build: g++ -O2 -std=c++11 h65-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h65
#include <cstdio>
#include "Highs.h"
int main() {
  Highs highs;
  // min x + y + 0.5 * 1e-8 * (x^2 + y^2)  s.t.  x + y >= 1,  x, y >= 0
  highs.addVar(0, kHighsInf);
  highs.addVar(0, kHighsInf);
  highs.changeColCost(0, 1);
  highs.changeColCost(1, 1);
  const HighsInt index[2] = {0, 1};
  const double value[2] = {1, 1};
  highs.addRow(1, kHighsInf, 2, index, value);
  const HighsInt q_start[2] = {0, 1};
  const HighsInt q_index[2] = {0, 1};
  const double q_value[2] = {1e-8, 1e-8};
  highs.passHessian(2, 2, (HighsInt)HessianFormat::kTriangular, q_start, q_index, q_value);
  std::printf("Hessian nonzeros before: %d\n", (int)highs.getHessianNumNz());
  highs.setOptionValue("user_objective_scale", -4);
  HighsStatus status = highs.run();
  std::printf("run with user_objective_scale = -4: %s; Hessian nonzeros after: %d\n",
              highs.highsStatusToString(status).c_str(), (int)highs.getHessianNumNz());
  highs.setOptionValue("user_objective_scale", 0);
  status = highs.run();
  std::printf("run with user_objective_scale = 0: %s, model status: %s\n",
              highs.highsStatusToString(status).c_str(),
              highs.modelStatusToString(highs.getModelStatus()).c_str());
  return 0;
}
