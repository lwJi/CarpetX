#include "sphericalsurface.hxx"

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <algorithm>
#include <limits>

namespace SphericalSurface {

extern "C" void SphericalSurface_CheckState(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_CheckState;
  DECLARE_CCTK_PARAMETERS;

  for (int n = 0; n < nsurfaces; ++n) {

    if (sf_valid[n] > 0 && sf_active[n] == 0) {

      CCTK_VWarn(CCTK_WARN_ABORT, __LINE__, __FILE__, CCTK_THORNSTRING,
                 "Surface #%d has sf_valid set to a positive value, but does "
                 "not have sf_active set.  This is an error in the thorn "
                 "which calculated this surface",
                 n);
    }
  }
}

extern "C" void SphericalSurface_MeasureRadiusRange(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_MeasureRadiusRange;
  DECLARE_CCTK_PARAMETERS;

  for (int n = 0; n < nsurfaces; ++n) {
    if (sf_active[n] == 0) {
      sf_grid_min_radius[n] = 0;
      sf_grid_max_radius[n] = 0;
      continue;
    }

    const AngleGrid grid = angle_grid(cctkGH, n);
    CCTK_REAL min_radius = std::numeric_limits<CCTK_REAL>::infinity();
    CCTK_REAL max_radius = -std::numeric_limits<CCTK_REAL>::infinity();
    for (int j = grid.nghostsphi; j < grid.nphi - grid.nghostsphi; ++j) {
      for (int i = grid.nghoststheta; i < grid.ntheta - grid.nghoststheta;
           ++i) {
        const CCTK_REAL radius = sf_radius[i + maxntheta * (j + maxnphi * n)];
        min_radius = std::min(min_radius, radius);
        max_radius = std::max(max_radius, radius);
      }
    }
    sf_grid_min_radius[n] = min_radius;
    sf_grid_max_radius[n] = max_radius;
  }
}

} // namespace SphericalSurface
