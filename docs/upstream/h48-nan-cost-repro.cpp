// A NaN cost passes passModel/changeColCost; what does run do?
#include <cmath>
#include <cstdio>
#include "Highs.h"
int main(int argc, char** argv) {
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("time_limit", 5.0);
  if (argc > 2) highs.setOptionValue("simplex_strategy", atoi(argv[2]));
  highs.readModel(argv[1]);
  HighsStatus s = highs.changeColCost(0, std::nan(""));
  std::printf("changeColCost(NaN): %s\n", highs.highsStatusToString(s).c_str());
  s = highs.run();
  std::printf("run: %s, model status: %s, simplex iterations: %d, run time %.1f\n",
              highs.highsStatusToString(s).c_str(),
              highs.modelStatusToString(highs.getModelStatus()).c_str(),
              (int)highs.getInfo().simplex_iteration_count, highs.getRunTime());
  return 0;
}
