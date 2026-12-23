#ifndef CARPETX_SPHERICALSURFACE_SPHERICALSURFACE_HXX
#define CARPETX_SPHERICALSURFACE_SPHERICALSURFACE_HXX

#include <loop.hxx>
#include <vect.hxx>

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

class Shape {
public:
  CCTK_DEVICE CCTK_HOST bool holds_shape() const { return holds_shape_; }

  CCTK_DEVICE CCTK_HOST CCTK_REAL
  radius(const Arith::vect<CCTK_REAL, 3> &direction) const {
    using std::atan2, std::hypot;
    const CCTK_REAL theta =
        atan2(hypot(direction[0], direction[1]), direction[2]);
    const CCTK_REAL phi = atan2(direction[1], direction[0]);
    return radius_[grid_.nearest_interior_theta(theta) +
                   maxntheta_ * grid_.nearest_interior_phi(phi)];
  }

  CCTK_DEVICE CCTK_HOST bool contains(const Arith::vect<CCTK_REAL, 3> &point,
                                      const CCTK_REAL factor) const {
    if (!holds_shape_)
      return false;
    const Arith::vect<CCTK_REAL, 3> offset = point - origin_;
    const CCTK_REAL distance_squared =
        offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
    const CCTK_REAL inner = factor * min_radius_;
    const CCTK_REAL outer = factor * max_radius_;
    if (distance_squared <= inner * inner)
      return true;
    if (distance_squared > outer * outer)
      return false;
    const CCTK_REAL scaled = factor * radius(offset);
    return distance_squared <= scaled * scaled;
  }

private:
  friend Shape shape(const cGH *cctkGH, int surface);

  bool holds_shape_;
  Arith::vect<CCTK_REAL, 3> origin_;
  AngleGrid grid_;
  int maxntheta_;
  const CCTK_REAL *radius_;
  CCTK_REAL min_radius_, max_radius_;
};

Shape shape(const cGH *cctkGH, int surface);

} // namespace SphericalSurface

#endif
