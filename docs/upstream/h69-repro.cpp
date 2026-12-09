// H69: the basis functions write through a null pointer.
// Build: g++ -O2 -std=c++11 h69-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h69
// Run:   ./h69 1   (getBasisInverseRow with indices but no count)
//        ./h69 2   (getReducedRow with a count but no indices)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "Highs.h"
int main(int argc, char** argv) {
  const int which = argc > 1 ? std::atoi(argv[1]) : 1;
  Highs h;
  h.setOptionValue("output_flag", false);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {4, 3};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 2};
  h.passModel(lp);
  h.run();
  std::vector<double> v(2);
  std::vector<HighsInt> idx(2);
  HighsInt nnz = 0;
  std::printf("calling\n");
  std::fflush(stdout);
  if (which == 1) h.getBasisInverseRow(0, v.data(), nullptr, idx.data());
  if (which == 2) h.getReducedRow(0, v.data(), &nnz, nullptr);
  std::printf("returned\n");
  return 0;
}
