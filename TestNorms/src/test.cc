#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#include <carpetx.hxx>

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <sstream>

#include "loop.hxx"

namespace TestNorms {
using namespace std;

CCTK_REAL fun1d(const CCTK_REAL x, const CCTK_REAL dx, const bool avgx,
                const int order) {
  if (!avgx)
    return pow(x, order);
  else
    return (pow(x + dx / 2, order + 1) - pow(x - dx / 2, order + 1)) /
           ((order + 1) * dx);
}

// The grid stores the average values of the underlying function (x*y*z)**n
// which amounts to storing differences of the anti-derivative 1/(n+1)**3 *
// (x*y*z)**(n+1)
CCTK_REAL fun(const Loop::PointDesc &p, const bool avgx, const bool avgy,
              const bool avgz, const int order) {
  return fun1d(p.x, p.dx, avgx, order) * fun1d(p.y, p.dy, avgy, order) *
         fun1d(p.z, p.dz, avgz, order);
}

extern "C" void TestNorms_SetError(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_TestNorms_SetError;
  DECLARE_CCTK_PARAMETERS;

  Loop::loop_int<1, 1, 1>(cctkGH, [&](const Loop::PointDesc &p) {
    const bool is_in_notch = refined_region_has_notch && p.x > 0 && p.y > 0;
    if (fabs(p.x) <= refined_radius && fabs(p.y) <= refined_radius &&
        fabs(p.z) <= refined_radius && !is_in_notch) {
      regrid_error(p.I) = 1;
    } else {
      regrid_error(p.I) = 0;
    }
  });
}

extern "C" void TestNorms_Set(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_TestNorms_Set;
  DECLARE_CCTK_PARAMETERS;

  const int order = 3; // an order that is higher than linear so that the value
                       // at the cell center is not the same as the average
                       // over the cell

  Loop::loop_all<0, 0, 0>(cctkGH, [&](const Loop::PointDesc &p) {
    gf000(p.I) = fun(p, 0, 0, 0, order);
  });
  Loop::loop_all<0, 0, 1>(cctkGH, [&](const Loop::PointDesc &p) {
    gf001(p.I) = fun(p, 0, 0, 1, order);
  });
  Loop::loop_all<0, 1, 0>(cctkGH, [&](const Loop::PointDesc &p) {
    gf010(p.I) = fun(p, 0, 1, 0, order);
  });
  Loop::loop_all<0, 1, 1>(cctkGH, [&](const Loop::PointDesc &p) {
    gf011(p.I) = fun(p, 0, 1, 1, order);
  });
  Loop::loop_all<1, 0, 0>(cctkGH, [&](const Loop::PointDesc &p) {
    gf100(p.I) = fun(p, 1, 0, 0, order);
  });
  Loop::loop_all<1, 0, 1>(cctkGH, [&](const Loop::PointDesc &p) {
    gf101(p.I) = fun(p, 1, 0, 1, order);
  });
  Loop::loop_all<1, 1, 0>(cctkGH, [&](const Loop::PointDesc &p) {
    gf110(p.I) = fun(p, 1, 1, 0, order);
  });
  Loop::loop_all<1, 1, 1>(cctkGH, [&](const Loop::PointDesc &p) {
    gf111(p.I) = fun(p, 1, 1, 1, order);
  });
}

extern "C" void TestNorms_CheckVolumes(CCTK_ARGUMENTS) {
  struct centering_volume_t {
    const char *group_name;
    CCTK_REAL volume;
  };
  std::array<centering_volume_t, 8> centerings{{
      {.group_name = "TestNorms::gf000", .volume = 0},
      {.group_name = "TestNorms::gf001", .volume = 0},
      {.group_name = "TestNorms::gf010", .volume = 0},
      {.group_name = "TestNorms::gf011", .volume = 0},
      {.group_name = "TestNorms::gf100", .volume = 0},
      {.group_name = "TestNorms::gf101", .volume = 0},
      {.group_name = "TestNorms::gf110", .volume = 0},
      {.group_name = "TestNorms::gf111", .volume = 0},
  }};

  const CarpetX::vi_t only_variable{0};
  const CarpetX::tl_t current_timelevel{0};
  for (centering_volume_t &centering : centerings) {
    const int group_index = CCTK_GroupIndex(centering.group_name);
    if (group_index < 0)
      CCTK_VERROR("There is no group %s to reduce", centering.group_name);
    centering.volume = CarpetX::reduce(CarpetX::gi_t{group_index},
                                       only_variable, current_timelevel)
                           .vol;
  }

  const auto [smallest, largest] = std::minmax_element(
      centerings.begin(), centerings.end(),
      [](const centering_volume_t &a, const centering_volume_t &b) {
        return a.volume < b.volume;
      });
  const CCTK_REAL roundoff_of_the_sums =
      1000 * std::numeric_limits<CCTK_REAL>::epsilon();
  const bool volumes_agree = largest->volume - smallest->volume <=
                             roundoff_of_the_sums * largest->volume;
  if (!volumes_agree) {
    std::ostringstream reported;
    reported.precision(std::numeric_limits<CCTK_REAL>::max_digits10);
    for (const centering_volume_t &centering : centerings)
      reported << " " << centering.group_name << "=" << centering.volume;
    CCTK_VERROR("The eight centerings report different volumes:%s",
                reported.str().c_str());
  }
  CCTK_VINFO("all eight centerings report volume %g", double(largest->volume));
}

} // namespace TestNorms
