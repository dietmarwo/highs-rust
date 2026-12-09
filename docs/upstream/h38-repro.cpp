// H38: assessMatrix swaps the name vectors for a rowwise matrix.
// One row, five columns, a rowwise matrix with a duplicate entry for column 4.
#include "Highs.h"
#include <cstdio>
int main(int argc, char** argv) {
  const int num_col = argc > 1 ? atoi(argv[1]) : 5;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 1;
  lp.col_cost_.assign(num_col, 1.0);
  lp.col_lower_.assign(num_col, 0.0);
  lp.col_upper_.assign(num_col, 1.0);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1.0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.num_col_ = num_col;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {num_col - 1, num_col - 1};
  lp.a_matrix_.value_ = {1.0, 2.0};
  for (int c = 0; c < num_col; c++) lp.col_names_.push_back("x" + std::to_string(c));
  lp.row_names_ = {"only_row"};
  Highs highs;
  HighsStatus status = highs.passModel(lp);
  printf("passModel returned %d\n", int(status));
  return 0;
}
