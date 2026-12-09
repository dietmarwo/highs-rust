// H67: a warning from a file option makes Highs::run return without solving.
// Build: g++ -O2 -std=c++11 h67-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h67
#include <cstdio>
#include "Highs.h"
int main() {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  // min x + y  s.t.  x + y >= 1,  x, y >= 0   (no column or row names)
  highs.addVar(0, kHighsInf);
  highs.addVar(0, kHighsInf);
  highs.changeColCost(0, 1);
  highs.changeColCost(1, 1);
  const HighsInt index[2] = {0, 1};
  const double value[2] = {1, 1};
  highs.addRow(1, kHighsInf, 2, index, value);
  highs.setOptionValue("write_model_file", "h67-model.lp");
  HighsStatus status = highs.run();
  std::printf("run: %s, model status: %s\n",
              highs.highsStatusToString(status).c_str(),
              highs.modelStatusToString(highs.getModelStatus()).c_str());
  highs.setOptionValue("write_model_file", "");
  status = highs.run();
  std::printf("run without write_model_file: %s, model status: %s\n",
              highs.highsStatusToString(status).c_str(),
              highs.modelStatusToString(highs.getModelStatus()).c_str());
  return 0;
}
