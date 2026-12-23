#include <sphericalsurface.hxx>
#include <vect.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <cmath>

namespace TestSphericalSurface {
using Arith::vect;

extern "C" void TestSphericalSurface_CheckView(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTS_TestSphericalSurface_CheckView;
  DECLARE_CCTK_PARAMETERS;

  using std::cos, std::sin;

  const int n = stored_surface;
  const SphericalSurface::Shape shape = SphericalSurface::shape(cctkGH, n);
  if (!shape.holds_shape())
    CCTK_VERROR("TestSphericalSurface_CheckView: surface %d holds no shape at "
                "iteration %d",
                n, cctk_iteration);

  const SphericalSurface::AngleGrid grid =
      SphericalSurface::angle_grid(cctkGH, n);
  const vect<CCTK_REAL, 3> origin{sf_origin_x[n], sf_origin_y[n],
                                  sf_origin_z[n]};
  const CCTK_REAL just_inside = 0.99;
  const CCTK_REAL just_outside = 1.01;
  const CCTK_REAL unscaled = 1.0;
  const CCTK_REAL scaled_to_half = 0.5;

  for (int j = grid.nghostsphi; j < grid.nphi - grid.nghostsphi; ++j) {
    for (int i = grid.nghoststheta; i < grid.ntheta - grid.nghoststheta; ++i) {
      const CCTK_REAL theta = grid.theta(i);
      const CCTK_REAL phi = grid.phi(j);
      const vect<CCTK_REAL, 3> direction{sin(theta) * cos(phi),
                                         sin(theta) * sin(phi), cos(theta)};
      const CCTK_REAL stored_radius =
          sf_radius[i + maxntheta * (j + maxnphi * n)];

      const CCTK_REAL viewed_radius = shape.radius(direction);
      if (viewed_radius != stored_radius)
        CCTK_VERROR("TestSphericalSurface_CheckView: at interior point (%d, "
                    "%d) of surface %d Shape::radius gives %.17g, and "
                    "sf_radius holds %.17g",
                    i, j, n, double(viewed_radius), double(stored_radius));

      for (const CCTK_REAL factor : {unscaled, scaled_to_half}) {
        const CCTK_REAL scaled_radius = factor * stored_radius;
        if (!shape.contains(origin + just_inside * scaled_radius * direction,
                            factor))
          CCTK_VERROR("TestSphericalSurface_CheckView: along interior point "
                      "(%d, %d) of surface %d, the point at %g of the radius "
                      "%.17g is not inside the surface scaled by %g",
                      i, j, n, double(just_inside), double(scaled_radius),
                      double(factor));
        if (shape.contains(origin + just_outside * scaled_radius * direction,
                           factor))
          CCTK_VERROR("TestSphericalSurface_CheckView: along interior point "
                      "(%d, %d) of surface %d, the point at %g of the radius "
                      "%.17g is inside the surface scaled by %g",
                      i, j, n, double(just_outside), double(scaled_radius),
                      double(factor));
      }
    }
  }
}

} // namespace TestSphericalSurface
