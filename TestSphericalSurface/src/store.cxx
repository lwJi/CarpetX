#include <sphericalsurface.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <algorithm>
#include <cmath>

namespace TestSphericalSurface {

extern "C" void TestSphericalSurface_Store(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_TestSphericalSurface_Store;
  DECLARE_CCTK_PARAMETERS;

  using std::cos, std::sin, std::sqrt;

  const int n = stored_surface;
  if (n >= nsurfaces)
    CCTK_VERROR("TestSphericalSurface::stored_surface is %d, and there is no "
                "such surface; SphericalSurface::nsurfaces is %d",
                n, int(nsurfaces));

  if (cctk_iteration > 0) {
    sf_valid[n] = 0;
    return;
  }

  const SphericalSurface::AngleGrid grid =
      SphericalSurface::angle_grid(cctkGH, n);

  for (int j = 0; j < grid.nphi; ++j) {
    for (int i = 0; i < grid.ntheta; ++i) {
      const CCTK_REAL theta = grid.theta(i);
      const CCTK_REAL phi = grid.phi(j);
      const CCTK_REAL x_over_rx = sin(theta) * cos(phi) / stored_radius_x;
      const CCTK_REAL y_over_ry = sin(theta) * sin(phi) / stored_radius_y;
      const CCTK_REAL z_over_rz = cos(theta) / stored_radius_z;
      sf_radius[i + maxntheta * (j + maxnphi * n)] =
          1 / sqrt(x_over_rx * x_over_rx + y_over_ry * y_over_ry +
                   z_over_rz * z_over_rz);
    }
  }

  sf_origin_x[n] = stored_origin_x;
  sf_origin_y[n] = stored_origin_y;
  sf_origin_z[n] = stored_origin_z;

  sf_centroid_x[n] = stored_origin_x;
  sf_centroid_y[n] = stored_origin_y;
  sf_centroid_z[n] = stored_origin_z;

  sf_min_radius[n] =
      std::min({stored_radius_x, stored_radius_y, stored_radius_z});
  sf_max_radius[n] =
      std::max({stored_radius_x, stored_radius_y, stored_radius_z});

  sf_min_x[n] = stored_origin_x - stored_radius_x;
  sf_min_y[n] = stored_origin_y - stored_radius_y;
  sf_min_z[n] = stored_origin_z - stored_radius_z;
  sf_max_x[n] = stored_origin_x + stored_radius_x;
  sf_max_y[n] = stored_origin_y + stored_radius_y;
  sf_max_z[n] = stored_origin_z + stored_radius_z;

  sf_active[n] = 1;
  sf_valid[n] = 1;
}

} // namespace TestSphericalSurface
