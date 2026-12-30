// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef GAPMINER_CRT_OFFSET_COMMAND_H
#define GAPMINER_CRT_OFFSET_COMMAND_H

#include <iosfwd>

class Opts;

class CrtOffsetCommand {
 public:
  /*
   * Modern implementation of --calc-ctr.
   * With --crt INPUT it refines an existing file; otherwise it builds the
   * requested --ctr-primes/--ctr-merit instance from scratch.
   */
  static void run(Opts* opts, std::ostream& out);
};

#endif
