#include "sphericalsurface.hxx"

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <algorithm>
#include <cmath>

namespace SphericalSurface {

extern "C" void SphericalSurface_Set(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_Set;
  DECLARE_CCTK_PARAMETERS;

  using std::cos, std::pow, std::sin, std::sqrt;

  CCTK_REAL const pi = 3.1415926535897932384626433832795028841971693993751;

  for (int n = 0; n < nsurfaces; ++n) {

    sf_active[n] = 0;
    sf_valid[n] = 0;

    for (int j = 0; j < maxnphi; ++j) {
      for (int i = 0; i < maxntheta; ++i) {
        int const ind = i + maxntheta * (j + maxnphi * n);
        sf_radius[ind] = 0.0;
      }
    }

    if (!set_spherical[n] && !set_elliptic[n]) {
      sf_area[n] = 0.0;
      sf_mean_radius[n] = 0.0;
      sf_centroid_x[n] = 0.0;
      sf_centroid_y[n] = 0.0;
      sf_centroid_z[n] = 0.0;
      sf_quadrupole_xx[n] = 0.0;
      sf_quadrupole_xy[n] = 0.0;
      sf_quadrupole_xz[n] = 0.0;
      sf_quadrupole_yy[n] = 0.0;
      sf_quadrupole_yz[n] = 0.0;
      sf_quadrupole_zz[n] = 0.0;
      sf_min_radius[n] = 0.0;
      sf_max_radius[n] = 0.0;
      sf_min_x[n] = 0.0;
      sf_min_y[n] = 0.0;
      sf_min_z[n] = 0.0;
      sf_max_x[n] = 0.0;
      sf_max_y[n] = 0.0;
      sf_max_z[n] = 0.0;
      sf_origin_x[n] = 0.0;
      sf_origin_y[n] = 0.0;
      sf_origin_z[n] = 0.0;
      continue;
    }

    const AngleGrid grid = angle_grid(cctkGH, n);

    if (set_spherical[n]) {

      sf_active[n] = +1;
      sf_valid[n] = +1;

      sf_area[n] = 4 * pi * pow(radius[n], 2);

      sf_mean_radius[n] = radius[n];

      sf_centroid_x[n] = origin_x[n];
      sf_centroid_y[n] = origin_y[n];
      sf_centroid_z[n] = origin_z[n];

      sf_quadrupole_xx[n] = 0.0;
      sf_quadrupole_xy[n] = 0.0;
      sf_quadrupole_xz[n] = 0.0;
      sf_quadrupole_yy[n] = 0.0;
      sf_quadrupole_yz[n] = 0.0;
      sf_quadrupole_zz[n] = 0.0;

      sf_min_radius[n] = radius[n];
      sf_max_radius[n] = radius[n];

      sf_min_x[n] = origin_x[n] - radius[n];
      sf_min_y[n] = origin_y[n] - radius[n];
      sf_min_z[n] = origin_z[n] - radius[n];
      sf_max_x[n] = origin_x[n] + radius[n];
      sf_max_y[n] = origin_y[n] + radius[n];
      sf_max_z[n] = origin_z[n] + radius[n];

      for (int j = 0; j < grid.nphi; ++j) {
        for (int i = 0; i < grid.ntheta; ++i) {
          int const ind = i + maxntheta * (j + maxnphi * n);
          sf_radius[ind] = radius[n];
        }
      }

      sf_origin_x[n] = origin_x[n];
      sf_origin_y[n] = origin_y[n];
      sf_origin_z[n] = origin_z[n];

    } else if (set_elliptic[n]) {

      CCTK_REAL const rx2 = pow(radius_x[n], 2);
      CCTK_REAL const ry2 = pow(radius_y[n], 2);
      CCTK_REAL const rz2 = pow(radius_z[n], 2);

      sf_active[n] = +1;
      sf_valid[n] = +1;

      sf_area[n] = 0 * 4 * pi * pow(radius[n], 2);

      sf_mean_radius[n] = 0 * radius[n];

      sf_centroid_x[n] = origin_x[n];
      sf_centroid_y[n] = origin_y[n];
      sf_centroid_z[n] = origin_z[n];

      sf_quadrupole_xx[n] = 1.0 / rz2;
      sf_quadrupole_xy[n] = 0.0;
      sf_quadrupole_xz[n] = 0.0;
      sf_quadrupole_yy[n] = 1.0 / ry2;
      sf_quadrupole_yz[n] = 0.0;
      sf_quadrupole_zz[n] = 1.0 / rx2;

      sf_min_radius[n] = std::min({radius_x[n], radius_y[n], radius_z[n]});
      sf_max_radius[n] = std::max({radius_x[n], radius_y[n], radius_z[n]});

      sf_min_x[n] = origin_x[n] - radius_x[n];
      sf_min_y[n] = origin_y[n] - radius_y[n];
      sf_min_z[n] = origin_z[n] - radius_z[n];
      sf_max_x[n] = origin_x[n] + radius_x[n];
      sf_max_y[n] = origin_y[n] + radius_y[n];
      sf_max_z[n] = origin_z[n] + radius_z[n];

      for (int j = 0; j < grid.nphi; ++j) {
        for (int i = 0; i < grid.ntheta; ++i) {
          int const ind = i + maxntheta * (j + maxnphi * n);
          CCTK_REAL const theta = grid.theta(i);
          CCTK_REAL const phi = grid.phi(j);
          CCTK_REAL const x2 = pow(sin(theta) * cos(phi), 2);
          CCTK_REAL const y2 = pow(sin(theta) * sin(phi), 2);
          CCTK_REAL const z2 = pow(cos(theta), 2);
          sf_radius[ind] = 1.0 / sqrt(x2 / rx2 + y2 / ry2 + z2 / rz2);
        }
      }

      sf_origin_x[n] = origin_x[n];
      sf_origin_y[n] = origin_y[n];
      sf_origin_z[n] = origin_z[n];

    } else {

      sf_active[n] = 0;
      sf_valid[n] = 0;

      sf_area[n] = 0.0;

      sf_mean_radius[n] = 0.0;

      sf_centroid_x[n] = 0.0;
      sf_centroid_y[n] = 0.0;
      sf_centroid_z[n] = 0.0;

      sf_quadrupole_xx[n] = 0.0;
      sf_quadrupole_xy[n] = 0.0;
      sf_quadrupole_xz[n] = 0.0;
      sf_quadrupole_yy[n] = 0.0;
      sf_quadrupole_yz[n] = 0.0;
      sf_quadrupole_zz[n] = 0.0;

      sf_min_radius[n] = 0.0;
      sf_max_radius[n] = 0.0;

      sf_min_x[n] = 0.0;
      sf_min_y[n] = 0.0;
      sf_min_z[n] = 0.0;
      sf_max_x[n] = 0.0;
      sf_max_y[n] = 0.0;
      sf_max_z[n] = 0.0;

      for (int j = 0; j < maxnphi; ++j) {
        for (int i = 0; i < maxntheta; ++i) {
          int const ind = i + maxntheta * (j + maxnphi * n);
          sf_radius[ind] = 0.0;
        }
      }

      sf_origin_x[n] = 0.0;
      sf_origin_y[n] = 0.0;
      sf_origin_z[n] = 0.0;
    }
  }
}

} // namespace SphericalSurface
