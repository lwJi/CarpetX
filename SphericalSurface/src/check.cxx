#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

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

} // namespace SphericalSurface
