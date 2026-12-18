#include <loop.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>

namespace TestSharedPoints {
using namespace Loop;

constexpr int max_points_per_box = 1 << 20;

int box_that_wrote(const CCTK_REAL copy) {
  return int(copy) / max_points_per_box;
}

extern "C" void TestSharedPoints_Init(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_TestSharedPoints_Init;

  const vect<int, dim> points_in_box = grid.lsh;
  if (points_in_box[0] * points_in_box[1] * points_in_box[2] >
      max_points_per_box)
    CCTK_VERROR("Box %d on level %d has %d x %d x %d points, more than the %d "
                "that TestSharedPoints can number within one box",
                cctk_component, cctk_level, points_in_box[0], points_in_box[1],
                points_in_box[2], max_points_per_box);

  const auto unique_to_this_copy = [&](const PointDesc &p) {
    const int index_within_box =
        p.I[0] + points_in_box[0] * (p.I[1] + points_in_box[1] * p.I[2]);
    return CCTK_REAL(cctk_component) * max_points_per_box + index_within_box;
  };

  grid.loop_int<0, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    u_vvv(p.I) = unique_to_this_copy(p);
    lev_vvv(p.I) = cctk_level;
  });
  grid.loop_int<0, 1, 1>(grid.nghostzones, [&](const PointDesc &p) {
    u_vcc(p.I) = unique_to_this_copy(p);
    lev_vcc(p.I) = cctk_level;
  });
  grid.loop_int<1, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    u_cvv(p.I) = unique_to_this_copy(p);
    lev_cvv(p.I) = cctk_level;
  });
}

extern "C" void TestSharedPoints_Shift(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_TestSharedPoints_Shift;

  for (int d = 0; d < dim; ++d)
    if (grid.nghostzones[d] < 1)
      CCTK_VERROR("TestSharedPoints reads one ghost point in every direction, "
                  "but direction %d has %d",
                  d, grid.nghostzones[d]);

  grid.loop_int<0, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    hi_vvv_x(p.I) = u_vvv(p.I + p.DI[0]);
    hi_vvv_y(p.I) = u_vvv(p.I + p.DI[1]);
    hi_vvv_z(p.I) = u_vvv(p.I + p.DI[2]);
  });
  grid.loop_int<0, 1, 1>(grid.nghostzones, [&](const PointDesc &p) {
    hi_vcc_x(p.I) = u_vcc(p.I + p.DI[0]);
  });
  grid.loop_int<1, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    hi_cvv_y(p.I) = u_cvv(p.I + p.DI[1]);
    hi_cvv_z(p.I) = u_cvv(p.I + p.DI[2]);
  });
}

extern "C" void TestSharedPoints_Check(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_TestSharedPoints_Check;

  int num_mismatches = 0;
  const char *first_group = nullptr;
  int first_direction = -1;
  vect<int, dim> first_index_on_level{0, 0, 0};
  CCTK_REAL first_own_copy = 0;
  CCTK_REAL first_neighbour_copy = 0;

  const auto compare = [&](const char *const group, const int direction,
                           const PointDesc &p, const auto &u, const auto &hi,
                           const auto &lev) {
    const vect<int, dim> below = p.I - p.DI[direction];
    if (lev(below) != cctk_level)
      return;
    const CCTK_REAL own_copy = u(p.I);
    const CCTK_REAL neighbour_copy = hi(below);
    if (neighbour_copy == own_copy)
      return;
    if (num_mismatches == 0) {
      first_group = group;
      first_direction = direction;
      first_index_on_level = grid.lbnd + p.I - grid.nghostzones;
      first_own_copy = own_copy;
      first_neighbour_copy = neighbour_copy;
    }
    ++num_mismatches;
  };

  grid.loop_int<0, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    compare("u_vvv", 0, p, u_vvv, hi_vvv_x, lev_vvv);
    compare("u_vvv", 1, p, u_vvv, hi_vvv_y, lev_vvv);
    compare("u_vvv", 2, p, u_vvv, hi_vvv_z, lev_vvv);
  });
  grid.loop_int<0, 1, 1>(grid.nghostzones, [&](const PointDesc &p) {
    compare("u_vcc", 0, p, u_vcc, hi_vcc_x, lev_vcc);
  });
  grid.loop_int<1, 0, 0>(grid.nghostzones, [&](const PointDesc &p) {
    compare("u_cvv", 1, p, u_cvv, hi_cvv_y, lev_cvv);
    compare("u_cvv", 2, p, u_cvv, hi_cvv_z, lev_cvv);
  });

  if (num_mismatches != 0) {
#pragma omp critical(TestSharedPoints_Check)
    CCTK_VERROR("Group TestSharedPoints::%s on level %d: box %d holds %.17g "
                "(written by box %d) at the point with index [%d,%d,%d], but "
                "the box that holds the point below it in direction %d holds "
                "%.17g (written by box %d) there; a sync must leave every copy "
                "of a point equal. %d mismatches on this tile",
                first_group, cctk_level, cctk_component, double(first_own_copy),
                box_that_wrote(first_own_copy), first_index_on_level[0],
                first_index_on_level[1], first_index_on_level[2],
                first_direction, double(first_neighbour_copy),
                box_that_wrote(first_neighbour_copy), num_mismatches);
  }
}

} // namespace TestSharedPoints
