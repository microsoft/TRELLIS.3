#pragma once

#include "cumesh.h"

namespace cumesh {
// Exact boundary-only preparation; falls back for unusually high vertex degree.
void fill_holes_fast(CuMesh& mesh, float max_hole_perimeter);
}
