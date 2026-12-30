// SPDX-License-Identifier: GPL-3.0-or-later
// Reopen TPI-8 only under the spill-free direct/small-power W5 precondition.
#define E03D_CGBN_CONTROL_TPI 8u
#define E03D_CGBN_CONTROL_ACTIVE_W5 1
#include "e03d-cgbn-full-corpus-control.cu"
