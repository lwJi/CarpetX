#include <loop_device.hxx>
#include <sphericalsurface.hxx>
#include <vect.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

namespace CarpetXMask {
using Arith::vect;
using Loop::dim;

constexpr int num_slots = 10;

extern "C" void CarpetXMask_Reset(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_CarpetXMask_Reset;

  grid.loop_all_device<1, 1, 1>(
      grid.nghostzones,
      [=] CCTK_DEVICE(const Loop::PointDesc &p)
          CCTK_ATTRIBUTE_ALWAYS_INLINE { excluded(p.I) = 0; });
}

extern "C" void CarpetXMask_Spheres(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_CarpetXMask_Spheres;
  DECLARE_CCTK_PARAMETERS;

  const auto slot_is_on = vect<bool, num_slots>::make(
      [&](int slot) { return excluded_radius[slot] >= 0; });
  const auto centres =
      vect<vect<CCTK_REAL, dim>, num_slots>::make([&](int slot) {
        return vect<CCTK_REAL, dim>{excluded_centre_x[slot],
                                    excluded_centre_y[slot],
                                    excluded_centre_z[slot]};
      });
  const auto radii_squared = vect<CCTK_REAL, num_slots>::make(
      [&](int slot) { return excluded_radius[slot] * excluded_radius[slot]; });
  const auto exterior_is_excluded = vect<bool, num_slots>::make(
      [&](int slot) { return bool(exclude_exterior[slot]); });

  grid.loop_int_device<1, 1, 1>(
      grid.nghostzones,
      [=] CCTK_DEVICE(const Loop::PointDesc &p) CCTK_ATTRIBUTE_ALWAYS_INLINE {
        for (int slot = 0; slot < num_slots; ++slot) {
          if (slot_is_on[slot]) {
            const vect<CCTK_REAL, dim> offset = p.X - centres[slot];
            const CCTK_REAL distance_squared = offset[0] * offset[0] +
                                               offset[1] * offset[1] +
                                               offset[2] * offset[2];
            const bool cell_is_excluded =
                exterior_is_excluded[slot]
                    ? distance_squared >= radii_squared[slot]
                    : distance_squared <= radii_squared[slot];
            if (cell_is_excluded)
              excluded(p.I) = 1;
          }
        }
      });
}

extern "C" void CarpetXMask_Surfaces(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_CarpetXMask_Surfaces;
  DECLARE_CCTK_PARAMETERS;

  for (int slot = 0; slot < num_slots; ++slot) {
    if (excluded_surface[slot] < 0)
      continue;
    const SphericalSurface::Shape shape =
        SphericalSurface::shape(cctkGH, excluded_surface[slot]);
    if (!shape.holds_shape())
      continue;
    const CCTK_REAL factor = excluded_surface_factor[slot];

    grid.loop_int_device<1, 1, 1>(grid.nghostzones,
                                  [=] CCTK_DEVICE(const Loop::PointDesc &p)
                                      CCTK_ATTRIBUTE_ALWAYS_INLINE {
                                        if (shape.contains(p.X, factor))
                                          excluded(p.I) = 1;
                                      });
  }
}

} // namespace CarpetXMask
