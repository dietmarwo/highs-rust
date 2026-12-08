// H61: readOptions writes an error through a log file stream that it has closed.
// Build: g++ -O2 -std=c++11 h61-repro.cpp -I<install>/include/highs -L<install>/lib -lhighs -o h61
#include <cstdio>
#include "Highs.h"
int main() {
  // An options file that changes the log file and then has an unknown option
  FILE* f = std::fopen("h61.opt", "w");
  std::fputs("log_file = second.log\nno_such_option = 1\n", f);
  std::fclose(f);
  Highs highs;
  highs.setOptionValue("log_file", "first.log");  // a log file is open
  HighsStatus s = highs.readOptions("h61.opt");
  std::printf("readOptions: %d\n", (int)s);
  return 0;
}
