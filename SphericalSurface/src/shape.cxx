#include "sphericalsurface.hxx"

#include <cctk.h>
#include <cctk_Parameters.h>

#include <cassert>

namespace SphericalSurface {

Shape shape(const cGH *const cctkGH, const int surface) {
  DECLARE_CCTK_PARAMETERS;

  if (surface < 0 || surface >= nsurfaces)
    CCTK_VERROR(
        "SphericalSurface::shape: there is no surface %d; nsurfaces is %d",
        surface, int(nsurfaces));
  if (symmetric_x[surface] || symmetric_y[surface] || symmetric_z[surface])
    CCTK_VERROR("SphericalSurface::shape: surface %d has symmetric_x, "
                "symmetric_y or symmetric_z set and covers part of the "
                "sphere; a kernel can ask only a full surface",
                surface);

  const auto of_surface_0 = [&](const char *const variable_of_surface_0) {
    const void *const data = CCTK_VarDataPtr(cctkGH, 0, variable_of_surface_0);
    assert(data);
    return static_cast<const CCTK_REAL *>(data);
  };

  Shape result;
  result.holds_shape_ =
      of_surface_0("SphericalSurface::sf_active[0]")[surface] != 0;
  result.origin_ = {of_surface_0("SphericalSurface::sf_origin_x[0]")[surface],
                    of_surface_0("SphericalSurface::sf_origin_y[0]")[surface],
                    of_surface_0("SphericalSurface::sf_origin_z[0]")[surface]};
  result.grid_ = angle_grid(cctkGH, surface);
  result.maxntheta_ = maxntheta;
  result.radius_ = of_surface_0("SphericalSurface::sf_radius[0]") +
                   maxntheta * maxnphi * surface;
  result.min_radius_ =
      of_surface_0("SphericalSurface::sf_grid_min_radius[0]")[surface];
  result.max_radius_ =
      of_surface_0("SphericalSurface::sf_grid_max_radius[0]")[surface];
  return result;
}

} // namespace SphericalSurface
