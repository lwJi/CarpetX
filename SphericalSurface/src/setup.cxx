#include "sphericalsurface.hxx"

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <cassert>
#include <cmath>

namespace SphericalSurface {

static bool all_sf_names_are_unique(CCTK_INT warnlevel);

extern "C" CCTK_INT SphericalSurface_IdFromName(CCTK_INT fallbackid,
                                                CCTK_POINTER_TO_CONST sfname) {
  DECLARE_CCTK_PARAMETERS;
  CCTK_INT retval = -1;

  if (!all_sf_names_are_unique(CCTK_WARN_ALERT))
    CCTK_WARN(CCTK_WARN_ABORT, "Not all spherical surface names are unique.");

  if (CCTK_Equals(static_cast<CCTK_STRING>(sfname), "")) {

    retval = fallbackid;
  } else {

    for (CCTK_INT n = 0; n < nsurfaces; ++n) {

      if (CCTK_Equals(static_cast<CCTK_STRING>(sfname), name[n])) {

        retval = n;
        break;
      }
    }

    if (retval == -1) {
      CCTK_VWarn(CCTK_WARN_ALERT, __LINE__, __FILE__, CCTK_THORNSTRING,
                 "Did not find spherical surface with name '%s'.",
                 static_cast<CCTK_STRING>(sfname));
    }
  }

  return retval;
}

static bool all_sf_names_are_unique(CCTK_INT warnlevel) {
  DECLARE_CCTK_PARAMETERS;
  bool all_unique = true;

  for (int i = 0; i < nsurfaces; ++i) {
    if (CCTK_Equals(static_cast<CCTK_STRING>(name[i]), ""))
      continue;
    for (int j = i + 1; j < nsurfaces; ++j) {
      if (CCTK_Equals(static_cast<CCTK_STRING>(name[i]),
                      static_cast<CCTK_STRING>(name[j]))) {
        CCTK_VWarn(warnlevel, __LINE__, __FILE__, CCTK_THORNSTRING,
                   "Duplicate names for spherical surfaces %d and %d: %s == %s",
                   i, j, name[i], name[j]);
        all_unique = false;
      }
    }
  }

  return all_unique;
}

extern "C" void SphericalSurface_ParamCheck(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_ParamCheck;

  if (!all_sf_names_are_unique(CCTK_WARN_ALERT)) {
    CCTK_PARAMWARN("Not all spherical surface names are unique.");
  }
}

static AngleGrid angle_grid_from_parameters(const int n) {
  DECLARE_CCTK_PARAMETERS;

  CCTK_REAL const pi = 4 * std::atan(CCTK_REAL(1.0));

  if (ntheta[n] < 3 * nghoststheta[n] || ntheta[n] > maxntheta)
    CCTK_VERROR("Surface %d: ntheta = %d must be at least 3 * nghoststheta = "
                "%d and at most maxntheta = %d",
                n, int(ntheta[n]), int(3 * nghoststheta[n]), int(maxntheta));
  if (nphi[n] < 3 * nghostsphi[n] || nphi[n] > maxnphi)
    CCTK_VERROR("Surface %d: nphi = %d must be at least 3 * nghostsphi = %d "
                "and at most maxnphi = %d",
                n, int(nphi[n]), int(3 * nghostsphi[n]), int(maxnphi));

  AngleGrid grid;
  grid.ntheta = ntheta[n];
  grid.nphi = nphi[n];
  grid.nghoststheta = nghoststheta[n];
  grid.nghostsphi = nghostsphi[n];

  if (symmetric_z[n]) {

    grid.delta_theta = pi / 2 / (grid.ntheta - 2 * nghoststheta[n] - 0.5);
    grid.origin_theta = -(nghoststheta[n] - 0.5) * grid.delta_theta;

  } else {

    grid.delta_theta = pi / (grid.ntheta - 2 * nghoststheta[n]);
    grid.origin_theta = -(nghoststheta[n] - 0.5) * grid.delta_theta;
  }

  if (symmetric_x[n]) {
    if (symmetric_y[n]) {

      assert(grid.nphi - 2 * nghostsphi[n] >= 1);
      grid.delta_phi = pi / 2 / (grid.nphi - 2 * nghostsphi[n] - 1);
      grid.origin_phi = -nghostsphi[n] * grid.delta_phi;

    } else {

      assert(grid.nphi - 2 * nghostsphi[n] >= 2);
      grid.delta_phi = pi / (grid.nphi - 2 * nghostsphi[n] - 1);
      grid.origin_phi = -pi / 2 - nghostsphi[n] * grid.delta_phi;
    }
  } else {
    if (symmetric_y[n]) {

      assert(grid.nphi - 2 * nghostsphi[n] >= 2);
      grid.delta_phi = pi / (grid.nphi - 2 * nghostsphi[n] - 1);
      grid.origin_phi = -nghostsphi[n] * grid.delta_phi;

    } else {

      assert(grid.nphi - 2 * nghostsphi[n] >= 4);
      grid.delta_phi = 2 * pi / (grid.nphi - 2 * nghostsphi[n]);
      grid.origin_phi = -nghostsphi[n] * grid.delta_phi;
    }
  }

  return grid;
}

AngleGrid angle_grid(const cGH *const cctkGH, const int surface) {
  DECLARE_CCTK_PARAMETERS;

  assert(surface >= 0 && surface < nsurfaces);

  const auto stored = [&](const char *const first_variable_of_member) {
    const void *const member =
        CCTK_VarDataPtr(cctkGH, 0, first_variable_of_member);
    assert(member);
    return static_cast<const CCTK_REAL *>(member)[surface];
  };

  AngleGrid grid;
  grid.ntheta = int(stored("SphericalSurface::sf_ntheta[0]"));
  grid.nphi = int(stored("SphericalSurface::sf_nphi[0]"));
  grid.nghoststheta = int(stored("SphericalSurface::sf_nghoststheta[0]"));
  grid.nghostsphi = int(stored("SphericalSurface::sf_nghostsphi[0]"));
  grid.origin_theta = stored("SphericalSurface::sf_origin_theta[0]");
  grid.delta_theta = stored("SphericalSurface::sf_delta_theta[0]");
  grid.origin_phi = stored("SphericalSurface::sf_origin_phi[0]");
  grid.delta_phi = stored("SphericalSurface::sf_delta_phi[0]");
  return grid;
}

extern "C" void SphericalSurface_Setup(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_Setup;
  DECLARE_CCTK_PARAMETERS;

  for (int n = 0; n < nsurfaces; ++n) {

    const AngleGrid grid = angle_grid_from_parameters(n);

    sf_ntheta[n] = grid.ntheta;
    sf_nphi[n] = grid.nphi;
    sf_nghoststheta[n] = grid.nghoststheta;
    sf_nghostsphi[n] = grid.nghostsphi;
    sf_origin_theta[n] = grid.origin_theta;
    sf_delta_theta[n] = grid.delta_theta;
    sf_origin_phi[n] = grid.origin_phi;
    sf_delta_phi[n] = grid.delta_phi;

    if (verbose) {
      CCTK_VInfo(
          CCTK_THORNSTRING,
          "SphericalSurface[%d]: sf_delta_theta = %.6f, sf_delta_phi = %.6f\n",
          n, sf_delta_theta[n], sf_delta_phi[n]);
    }

    sf_active[n] = 0;
    sf_valid[n] = 0;

    sf_area[n] = 0;
    sf_mean_radius[n] = 0;
    sf_centroid_x[n] = 0;
    sf_centroid_y[n] = 0;
    sf_centroid_z[n] = 0;
    sf_quadrupole_xx[n] = 0;
    sf_quadrupole_xy[n] = 0;
    sf_quadrupole_xz[n] = 0;
    sf_quadrupole_yy[n] = 0;
    sf_quadrupole_yz[n] = 0;
    sf_quadrupole_zz[n] = 0;
    sf_min_radius[n] = 0;
    sf_max_radius[n] = 0;
    sf_min_x[n] = 0;
    sf_min_y[n] = 0;
    sf_min_z[n] = 0;
    sf_max_x[n] = 0;
    sf_max_y[n] = 0;
    sf_max_z[n] = 0;

    sf_origin_x[n] = 0;
    sf_origin_y[n] = 0;
    sf_origin_z[n] = 0;

    for (int j = 0; j < maxnphi; ++j)
      for (int i = 0; i < maxntheta; ++i)
        sf_radius[i + maxntheta * (j + maxnphi * n)] = 0;
  }
}

} // namespace SphericalSurface
