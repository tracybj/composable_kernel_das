// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/kernel/w4a8_int8_nt_wasp_adapter.hpp"

namespace ck_tile::w4a8_nt_instances {

using W4WaspWidePrefill    = W4WaspPackedOutput<W4WaspProblem<256, 4, 12, false, 1, true>>;
using W4WaspCompactPrefill = W4WaspPackedOutput<W4WaspProblem<256, 4, 8, false, 1, true>>;
using W4WaspNarrowPrefill  = W4WaspPackedOutput<W4WaspProblem<256, 2, 8, false, 1, true>>;
using W4WaspM128N384       = W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>;

using W4WaspM128P4_W8  = W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true, false, false, false, 0, false, 4>>;
using W4WaspM128P4_W12 = W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true, false, false, false, 0, false, 4>>;
using W4WaspM128P4_W4  = W4WaspPackedOutput<W4WaspProblem<128, 2, 4, false, 1, true, false, false, false, 0, false, 4>>;

using W4WaspM64_B4_P4    = W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true, false, false, false, 4, false, 4>>;
using W4WaspM64_P2_W8_B4 = W4WaspPackedOutput<W4WaspProblem<64, 2, 8, false, 1, true, false, false, false, 4, false, 2>>;
using W4WaspM32N64       = W4WaspPackedOutput<W4WaspProblem<32, 2, 2, false, 1, true>>;

} // namespace ck_tile::w4a8_nt_instances
