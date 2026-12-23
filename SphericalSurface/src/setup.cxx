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

extern "C" void SphericalSurface_Setup(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_SphericalSurface_Setup;
  DECLARE_CCTK_PARAMETERS;

  CCTK_REAL const pi = 4 * std::atan(CCTK_REAL(1.0));

  int ierr;

  if (nsurfaces == 0)
    return;

  int const group = CCTK_GroupIndex("SphericalSurface::sf_radius");
  assert(group >= 0);
  cGroup groupinfo;
  ierr = CCTK_GroupData(group, &groupinfo);
  assert(!ierr);
  cGroupDynamicData groupdata;
  ierr = CCTK_GroupDynamicData(cctkGH, group, &groupdata);
  assert(!ierr);

  for (int n = 0; n < nsurfaces; ++n) {

    assert(groupdata.dim == 2);
    assert(groupdata.gsh[0] >= ntheta[n]);
    assert(groupdata.gsh[1] >= nphi[n]);

    assert(ntheta[n] >= 3 * nghoststheta[n] && ntheta[n] <= maxntheta);
    assert(nphi[n] >= 3 * nghostsphi[n] && nphi[n] <= maxnphi);

    sf_ntheta[n] = ntheta[n];
    sf_nphi[n] = nphi[n];
    sf_nghoststheta[n] = nghoststheta[n];
    sf_nghostsphi[n] = nghostsphi[n];

    if (symmetric_z[n]) {

      sf_delta_theta[n] = pi / 2 / (sf_ntheta[n] - 2 * nghoststheta[n] - 0.5);
      sf_origin_theta[n] = -(nghoststheta[n] - 0.5) * sf_delta_theta[n];

    } else {

      sf_delta_theta[n] = pi / (sf_ntheta[n] - 2 * nghoststheta[n]);
      sf_origin_theta[n] = -(nghoststheta[n] - 0.5) * sf_delta_theta[n];
    }

    if (symmetric_x[n]) {
      if (symmetric_y[n]) {

        assert(sf_nphi[n] - 2 * nghostsphi[n] >= 1);
        sf_delta_phi[n] = pi / 2 / (sf_nphi[n] - 2 * nghostsphi[n] - 1);
        sf_origin_phi[n] = -nghostsphi[n] * sf_delta_phi[n];

      } else {

        assert(sf_nphi[n] - 2 * nghostsphi[n] >= 2);
        sf_delta_phi[n] = pi / (sf_nphi[n] - 2 * nghostsphi[n] - 1);
        sf_origin_phi[n] = -pi / 2 - nghostsphi[n] * sf_delta_phi[n];
      }
    } else {
      if (symmetric_y[n]) {

        assert(sf_nphi[n] - 2 * nghostsphi[n] >= 2);
        sf_delta_phi[n] = pi / (sf_nphi[n] - 2 * nghostsphi[n] - 1);
        sf_origin_phi[n] = -nghostsphi[n] * sf_delta_phi[n];

      } else {

        assert(sf_nphi[n] - 2 * nghostsphi[n] >= 4);
        sf_delta_phi[n] = 2 * pi / (sf_nphi[n] - 2 * nghostsphi[n]);
        sf_origin_phi[n] = -nghostsphi[n] * sf_delta_phi[n];
      }
    }

    if (verbose) {
      CCTK_VInfo(
          CCTK_THORNSTRING,
          "SphericalSurface[%d]: sf_delta_theta = %.6f, sf_delta_phi = %.6f\n",
          n, sf_delta_theta[n], sf_delta_phi[n]);
    }

    sf_active[n] = 0;
    sf_valid[n] = 0;
  }
}

} // namespace SphericalSurface
