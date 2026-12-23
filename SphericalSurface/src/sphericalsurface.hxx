#ifndef CARPETX_SPHERICALSURFACE_SPHERICALSURFACE_HXX
#define CARPETX_SPHERICALSURFACE_SPHERICALSURFACE_HXX

#include <loop.hxx>

#include <cctk.h>

#include <cmath>

namespace SphericalSurface {

struct AngleGrid {
  int ntheta, nphi;
  int nghoststheta, nghostsphi;
  CCTK_REAL origin_theta, delta_theta;
  CCTK_REAL origin_phi, delta_phi;

  CCTK_DEVICE CCTK_HOST CCTK_REAL theta(const int i) const {
    return origin_theta + i * delta_theta;
  }

  CCTK_DEVICE CCTK_HOST CCTK_REAL phi(const int j) const {
    return origin_phi + j * delta_phi;
  }

  CCTK_DEVICE CCTK_HOST int
  nearest_interior_theta(const CCTK_REAL theta) const {
    using std::lrint;
    const int nearest = int(lrint((theta - origin_theta) / delta_theta));
    const int first_interior = nghoststheta;
    const int last_interior = ntheta - nghoststheta - 1;
    return nearest < first_interior  ? first_interior
           : nearest > last_interior ? last_interior
                                     : nearest;
  }

  CCTK_DEVICE CCTK_HOST int nearest_interior_phi(const CCTK_REAL phi) const {
    using std::lrint;
    const int period = nphi - 2 * nghostsphi;
    const int steps_from_first_interior =
        int(lrint((phi - origin_phi) / delta_phi)) - nghostsphi;
    return nghostsphi + (steps_from_first_interior % period + period) % period;
  }
};

AngleGrid angle_grid(const cGH *cctkGH, int surface);

} // namespace SphericalSurface

#endif
