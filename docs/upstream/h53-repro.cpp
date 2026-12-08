// H53: debugRetainedDataOk reads through the NLA's pointer to a moved-from LP.
// Build: g++ -O2 -std=c++11 h53.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h53
// Run:   ./h53 check/instances/afiro.mps
#include <cstdio>
#include <vector>
#include "Highs.h"
int main(int argc, char** argv) {
  // An optimal (non-logical) basis of the model
  HighsBasis basis;
  {
    Highs first;
    first.setOptionValue("output_flag", false);
    if (first.readModel(argv[1]) != HighsStatus::kOk) return 2;
    first.run();
    basis = first.getBasis();
  }
  Highs highs;
  highs.setOptionValue("highs_debug_level", 2);
  highs.setOptionValue("presolve", "off");
  highs.readModel(argv[1]);
  std::printf("setBasis: %d\n", (int)highs.setBasis(basis));
  std::vector<HighsInt> basic(highs.getNumRow());
  std::printf("getBasicVariables: %d\n", (int)highs.getBasicVariables(basic.data()));
  std::fflush(stdout);
  HighsStatus s = highs.run();
  std::printf("run: %d, model status %s\n", (int)s,
              highs.modelStatusToString(highs.getModelStatus()).c_str());
  return 0;
}
