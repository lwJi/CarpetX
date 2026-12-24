#include "hierarchy/model.hxx"
#include "ops/interp.hxx"
#include "util/mpi_types.hxx"
#include "ops/reduction.hxx"
#include "hierarchy/grid.hxx"
#include "hierarchy/modes.hxx"

#include <defs.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Functions.h>
#include <cctk_Parameters.h>

#include <AMReX_AmrParticles.H>
#include <AMReX_Particles.H>

#include <algorithm>
#include <array>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace CarpetX {
using Arith::pown;
using Arith::vect;
using Loop::GridDescBase;

template <typename T>
inline AMREX_GPU_HOST_DEVICE std::array<T, 4> cubic_weights(const T x) {
  const T xx = x * x;
  const T xxx = xx * x;
  return {-1 / T(16) + x * (1 / T(24)) + xx * (1 / T(4)) - xxx * (1 / T(6)),
          9 / T(16) - x * (9 / T(8)) - xx * (1 / T(4)) + xxx * (1 / T(2)),
          9 / T(16) + x * (9 / T(8)) - xx * (1 / T(4)) - xxx * (1 / T(2)),
          -1 / T(16) - x * (1 / T(24)) + xx * (1 / T(4)) + xxx * (1 / T(6))};
}

#if defined(AMREX_USE_GPU) && defined(__CUDACC__) && !defined(CCTK_DEBUG)
// Particle routing stays with AMReX. Gather the irregular 4^3 stencils
// where the grid lives and bring back one contiguous array of samples.
template <typename Particle>
bool cubic_samples(const Particle *const points,
                   const amrex::Array4<const CCTK_REAL> field, const int comp,
                   const vect<CCTK_REAL, 3> x0, const vect<CCTK_REAL, 3> dx,
                   const vect<int, 3> shape, std::vector<CCTK_REAL> &result) {
  DECLARE_CCTK_PARAMETERS;
  if (!probe_device_gather)
    return false;
  const int np = int(result.size());
  const auto lo = amrex::lbound(field);
  const amrex::Box box(amrex::IntVect(0, 0, 0), amrex::IntVect(np-1, 0, 0));
  amrex::FArrayBox samples(box, 1, amrex::The_Managed_Arena());
  auto *const out = samples.dataPtr();
  const CCTK_REAL invalid = std::numeric_limits<CCTK_REAL>::quiet_NaN();
  amrex::ParallelFor<128>(
      box, [=] AMREX_GPU_DEVICE(int n, int, int) noexcept {
        int i[3];
        std::array<CCTK_REAL, 4> w[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const CCTK_REAL q = (points[n].rdata(d) - x0[d]) / dx[d];
          i[d] = int(::nearbyint(q - CCTK_REAL(1.5)));
          if (i[d] < 0 || i[d] >= shape[d]-3) {
            out[n] = invalid;
            return;
          }
          w[d] = cubic_weights((q - i[d]) - CCTK_REAL(1.5));
        }
        CCTK_REAL value = 0;
        for (int z = 0; z < 4; ++z) {
          CCTK_REAL plane = 0;
          for (int y = 0; y < 4; ++y) {
            CCTK_REAL row = 0;
#pragma unroll
            for (int x = 0; x < 4; ++x)
              row += w[0][x] * field(lo.x+i[0]+x, lo.y+i[1]+y, lo.z+i[2]+z, comp);
            plane += w[1][y] * row;
          }
          value += w[2][z] * plane;
        }
        out[n] = value;
      });
  amrex::Gpu::streamSynchronize();
  for (int n = 0; n < np; ++n) {
    if (!std::isfinite(out[n]))
      return false; // Use the regular anchor adjustment and error reporting.
    result[n] = out[n];
  }
  return true;
}
#endif

namespace {

template <typename T, int order, int centering> struct interpolator {
  static constexpr vect<bool, dim> indextype{(centering & 0b100) != 0,
                                             (centering & 0b010) != 0,
                                             (centering & 0b001) != 0};

  const GridDescBase &grid;
#ifdef CCTK_DEBUG
  const gi_t gi;
#endif
  const vi_t vi;
#ifdef CCTK_DEBUG
  const level_t level;
#endif
  const amrex::Array4<const T> &vars;
  const vect<int, dim> &derivs;
  // Allow outer boundaries as interpolation sources
  const vect<vect<bool, dim>, 2> allowed_boundaries;

  interpolator(const GridDescBase &grid, CCTK_ATTRIBUTE_UNUSED const gi_t gi,
               const vi_t vi, const level_t level,
               const amrex::Array4<const T> &vars, const vect<int, dim> &derivs,
               const vect<vect<bool, dim>, 2> &allowed_boundaries)
      : grid(grid),
#ifdef CCTK_DEBUG
        gi(gi),
#endif
        vi(vi),
#ifdef CCTK_DEBUG
        level(level),
#endif
        vars(vars), derivs(derivs), allowed_boundaries(allowed_boundaries) {
  }

  static constexpr T eps() {
    using std::pow;
    return pow(std::numeric_limits<T>::epsilon(), T(3) / 4);
  }

  // TODO: Check whether interpolated variables are valid

  template <int dir>
  std::enable_if_t<(dir == -1), T>
  interpolate(const vect<int, dim> &i, const vect<CCTK_REAL, dim> &di) const {
    const amrex::Dim3 vlo = amrex::lbound(vars);
    const amrex::IntVect j(i[0] + vlo.x, i[1] + vlo.y, i[2] + vlo.z);
#ifdef CCTK_DEBUG
    assert(vars.contains(j[0], j[1], j[2]));
#endif
    const T val = vars(j, vi.index());
#ifdef CCTK_DEBUG
    using std::isfinite;
    if (!(isfinite(val))) {
      std::cerr << "!isfinite gi=" << gi
                << " groupname=" << CCTK_FullGroupName(gi.index())
                << " vi=" << vi << " i=" << i << " di=" << di << " val=" << val
                << "\n";
      for (int c = -1; c <= +1; ++c)
        for (int b = -1; b <= +1; ++b)
          for (int a = -1; a <= +1; ++a)
            if (vars.contains(j[0] + a, j[1] + b, j[2] + c))
              std::cerr << "  val[" << a << "," << b << "," << c << "]="
                        << vars(j[0] + a, j[1] + b, j[2] + c, vi.index())
                        << "\n";
    }
    assert(isfinite(val));
#endif
    return val;
  }

  // General case: interpolate in one direction, then recurse
  template <int dir>
  std::enable_if_t<(dir >= 0), T>
  interpolate(const vect<int, dim> &i, const vect<CCTK_REAL, dim> &di) const {
    static_assert(dir < dim);
    const auto DI = vect<int, dim>::unit(dir);

    // Ignore the centering for interpolation
    // switch ((centering >> (2 - dir)) & 1)

    const T x = di[dir] - order / T(2);

    switch (order) {
    case 0: {
      const T y0 = interpolate<dir - 1>(i, di);
      switch (derivs[dir]) {
      case 0:
        return y0;
      case 1:
        return 0;
      case 2:
        return 0;
      }
    }
    case 1: {
      const T y0 = interpolate<dir - 1>(i, di);
      const T y1 = interpolate<dir - 1>(i + DI, di);
      switch (derivs[dir]) {
      case 0:
        return (1 / T(2) - x) * y0 + (1 / T(2) + x) * y1;
      case 1:
        return (-y0 + y1) / grid.dx[dir];
      case 2:
        return 0;
      }
    }
    case 2: {
      const T y0 = interpolate<dir - 1>(i, di);
      const T y1 = interpolate<dir - 1>(i + DI, di);
      const T y2 = interpolate<dir - 1>(i + 2 * DI, di);
      switch (derivs[dir]) {
      case 0:
        return (-1 / T(2) * x + 1 / T(2) * pown(x, 2)) * y0 +
               (1 - pown(x, 2)) * y1 +
               (1 / T(2) * x + 1 / T(2) * pown(x, 2)) * y2;
      case 1:
        return ((-1 / T(2) + x) * y0 - 2 * x * y1 + (1 / T(2) + x) * y2) /
               grid.dx[dir];
      case 2:
        return (y0 - 2 * y1 + y2) / pown(grid.dx[dir], 2);
      }
    }
    case 3: {
      const T y0 = interpolate<dir - 1>(i, di);
      const T y1 = interpolate<dir - 1>(i + DI, di);
      const T y2 = interpolate<dir - 1>(i + 2 * DI, di);
      const T y3 = interpolate<dir - 1>(i + 3 * DI, di);
      switch (derivs[dir]) {
      case 0: {
        const auto w = cubic_weights(x);
        return w[0]*y0 + w[1]*y1 + w[2]*y2 + w[3]*y3;
      }
      case 1:
        return ((1 / T(24) + 1 / T(2) * x - 1 / T(2) * pown(x, 2)) * y0 +
                (-9 / T(8) - 1 / T(2) * x + 3 / T(2) * pown(x, 2)) * y1 +
                (9 / T(8) - 1 / T(2) * x - 3 / T(2) * pown(x, 2)) * y2 +
                (-1 / T(24) + 1 / T(2) * x + 1 / T(2) * pown(x, 2)) * y3) /
               grid.dx[dir];
      case 2:
        return ((1 / T(2) - x) * y0 + (-1 / T(2) + 3 * x) * y1 +
                (-1 / T(2) - 3 * x) * y2 + (1 / T(2) + x) * y3) /
               pown(grid.dx[dir], 2);
      }
    }
    case 4: {
      const T y0 = interpolate<dir - 1>(i, di);
      const T y1 = interpolate<dir - 1>(i + DI, di);
      const T y2 = interpolate<dir - 1>(i + 2 * DI, di);
      const T y3 = interpolate<dir - 1>(i + 3 * DI, di);
      const T y4 = interpolate<dir - 1>(i + 4 * DI, di);
      switch (derivs[dir]) {
      case 0:
        return (1 / T(12) * x - 1 / T(24) * pown(x, 2) -
                1 / T(12) * pown(x, 3) + 1 / T(24) * pown(x, 4)) *
                   y0 +
               (-2 / T(3) * x + 2 / T(3) * pown(x, 2) + 1 / T(6) * pown(x, 3) -
                1 / T(6) * pown(x, 4)) *
                   y1 +
               (1 - 5 / T(4) * pown(x, 2) + 1 / T(4) * pown(x, 4)) * y2 +
               (2 / T(3) * x + 2 / T(3) * pown(x, 2) - 1 / T(6) * pown(x, 3) -
                1 / T(6) * pown(x, 4)) *
                   y3 +
               (-1 / T(12) * x - 1 / T(24) * pown(x, 2) +
                1 / T(12) * pown(x, 3) + 1 / T(24) * pown(x, 4)) *
                   y4;
      case 1:
        return ((1 / T(12) - 1 / T(12) * x - 1 / T(4) * pown(x, 2) +
                 1 / T(6) * pown(x, 3)) *
                    y0 +
                (-2 / T(3) + 4 / T(3) * x + 1 / T(2) * pown(x, 2) -
                 2 / T(3) * pown(x, 3)) *
                    y1 +
                (-5 / T(2) * x + pown(x, 3)) * y2 +
                (2 / T(3) + 4 / T(3) * x - 1 / T(2) * pown(x, 2) -
                 2 / T(3) * pown(x, 3)) *
                    y3 +
                (-1 / T(12) - 1 / T(12) * x + 1 / T(4) * pown(x, 2) +
                 1 / T(6) * pown(x, 3)) *
                    y4) /
               grid.dx[dir];
      case 2:
        return ((-1 / T(12) - 1 / T(2) * x + 1 / T(2) * pown(x, 2)) * y0 +
                (4 / T(3) + x - 2 * pown(x, 2)) * y1 +
                (-5 / T(2) + 3 * pown(x, 2)) * y2 +
                (4 / T(3) - x - 2 * pown(x, 2)) * y3 +
                (-1 / T(12) + 1 / T(2) * x + 1 / T(2) * pown(x, 2)) * y4) /
               pown(grid.dx[dir], 2);
      }
    }
    default:
      assert(0);
    } // switch order
  }

  template <typename Particles>
  void interpolate3d(const Particles &particles,
                     std::vector<T> &varresult) const {
    const auto x0 = grid.x0 + (2 * grid.lbnd - !indextype) * grid.dx / 2;
    const auto dx = grid.dx;

    assert(amrex::ubound(vars).x - amrex::lbound(vars).x + 1 ==
           grid.lsh[0] - indextype[0]);
    assert(amrex::ubound(vars).y - amrex::lbound(vars).y + 1 ==
           grid.lsh[1] - indextype[1]);
    assert(amrex::ubound(vars).z - amrex::lbound(vars).z + 1 ==
           grid.lsh[2] - indextype[2]);

    // We assume that the input is synchronized, i.e. that all ghost
    // zones are valid, but all outer boundaries are invalid.

    // The allowed index range is [i0, i1)
    const auto i0_allowed = !allowed_boundaries[0] * grid.nghostzones;
    const auto i1_allowed =
        grid.lsh - (!allowed_boundaries[1] * grid.nghostzones + order);

    const int np = int(varresult.size());

#if defined(AMREX_USE_GPU) && defined(__CUDACC__) && !defined(CCTK_DEBUG)
    if constexpr (order == 3 && centering == 0) {
      if (np >= 128 && all(derivs == 0) &&
          all(allowed_boundaries[0]) && all(allowed_boundaries[1]) &&
          cubic_samples(&particles[0], vars, vi.index(), x0, dx, grid.lsh,
                        varresult))
        return;
    }
#endif

#pragma omp parallel for simd if(np > 8)
    for (int n = 0; n < np; ++n) {
      const vect<T, dim> x{particles[n].rdata(0), particles[n].rdata(1),
                           particles[n].rdata(2)};

      // Find stencil anchor (i.e. the leftmost stencil point)
      const auto qi = (x - x0) / dx;
      const auto lrint1 = [](auto a) {
        using std::lrint;
        return int(lrint(a));
      };
      auto i = fmap(lrint1, qi - order / T(2));
      auto di = qi - i;
      // Consistency check
      assert(all(i >= 0 && i + order < grid.lsh));

      // Push point away from boundaries if they are just a little outside
      for (int d = 0; d < dim; ++d) {
        if (i[d] + order / 2 < i0_allowed[d] &&
            di[d] - order / T(2) >= +T(0.5) - eps()) {
          i[d] += 1;
          di[d] -= 1;
        }
        if (i[d] >= i1_allowed[d] && di[d] - order / T(2) <= -T(0.5) + eps()) {
          i[d] -= 1;
          di[d] += 1;
        }
      }

      // Avoid points on boundaries
      const bool is_allowed = all(i >= i0_allowed && i < i1_allowed);

      if (!is_allowed) {
        CCTK_VERROR("Interpolation anchor is not allowed, as it lies outside "
                    "of the interior region: "
                    "patch = %d "
                    "n = %d "
                    "i = (%d, %d, %d) "
                    "i0_allowed = (%d, %d, %d) "
                    "i1_allowed = (%d, %d, %d) "
                    "x = (%f, %f, %f).",
                    grid.patch, n, i[0], i[1], i[2], i0_allowed[0],
                    i0_allowed[1], i0_allowed[2], i1_allowed[0], i1_allowed[1],
                    i1_allowed[2], x[0], x[1], x[2]);
      }

      assert(is_allowed);

      const T res = !is_allowed ? -2 : interpolate<dim - 1>(i, di);

      varresult[n] = res;
    }
  }
};

} // namespace

// For a few queries on the finest level, broadcast positions instead of
// building and redistributing a hierarchy of particle tiles. The boxes and
// their owners are replicated. Select by cell (not vertex) as for particles,
// then use the ordinary interpolation routine, including its anchor rules.
bool interpolate_small(const cGH *cctkGH, int npoints, const CCTK_REAL *x,
                       const CCTK_REAL *y, const CCTK_REAL *z, int nvars,
                       const CCTK_INT *varinds, const CCTK_INT *operations,
                       CCTK_POINTER results) {
  DECLARE_CCTK_PARAMETERS;
  assert(in_global_mode(cctkGH));
  const GHExt &ext = driver();
  static const bool multipatch = CCTK_IsFunctionAliased("MultiPatch_GlobalToLocal2");
  if (!probe_interpolate_small || multipatch || ext.num_patches() != 1 ||
      interpolation_order != 3 ||
      reflection_x || reflection_y || reflection_z || reflection_upper_x ||
      reflection_upper_y || reflection_upper_z)
    return false;
  constexpr int cap = 8;
  const int rank = amrex::ParallelDescriptor::MyProc();
  const auto comm = amrex::ParallelDescriptor::Communicator();
  const auto datatype = mpi_datatype<CCTK_REAL>::value;
  const int local = rank == 0 || npoints == 0 ? npoints : cap+1;
  int count = 0;
  MPI_Allreduce(&local, &count, 1, MPI_INT, MPI_MAX, comm);
  if (count < 1 || count > cap || nvars < 1 || nvars > cap)
    return false;
  const auto &patch = ext.patch(patch_t{0});
  const auto &core = patch.amrcore();
  const int lev = core.finestLevel();
  const auto &geom = core.Geom(lev);
  const auto &boxes = core.boxArray(lev);
  const auto &owners = core.DistributionMap(lev);
  const level_t level{patch_t{0}, lev};
  const auto &data = patch.level(level);
  std::vector<variable_t> fields;
  for (int v = 0; v < nvars; ++v) {
    fields.push_back(variable(var_t{int(varinds[v])}));
    if (operations[v] != 0 ||
        indextype(group_t{level, fields.back().gi}) != std::array<int, 3>{0, 0, 0})
      return false;
  }
  CCTK_REAL xyz[cap*3];
  for (int n = 0; n < npoints; ++n) {
    xyz[3*n] = x[n];
    xyz[3*n+1] = y[n];
    xyz[3*n+2] = z[n];
  }
  MPI_Bcast(xyz, count*3, datatype, 0, comm);
  int index[cap];
  for (int n = 0; n < count; ++n) {
    amrex::IntVect cell(0, 0, 0);
    for (int d = 0; d < 3; ++d) {
      const auto p = xyz[3*n+d];
      const auto margin = core.Geom(0).CellSize()[d] / 2;
      if (!(p > geom.ProbLo()[d] + margin && p < geom.ProbHi()[d] - margin))
        return false;
      cell[d] = geom.Domain().smallEnd(d) +
                int(std::floor((p-geom.ProbLo()[d])*geom.InvCellSize()[d]));
    }
    const auto hits = boxes.intersections(amrex::Box(cell, cell));
    if (hits.size() != 1)
      return false;
    index[n] = hits.front().first;
  }
  CCTK_REAL partial[cap*cap]{}, gathered[cap*cap];
  const vect<int, dim> derivs{0, 0, 0};
  const vect<vect<bool, dim>, 2> allowed{{{true, true, true}, {true, true, true}}};
  std::vector<CCTK_REAL> result(1);
  for (int n = 0; n < count; ++n) {
    if (owners[index[n]] != rank)
      continue;
    const GridDesc grid(data, component_t{index[n]});
    amrex::Particle<3, 2> point;
    for (int d = 0; d < 3; ++d)
      point.rdata(d) = xyz[3*n+d];
    for (int v = 0; v < nvars; ++v) {
      const auto field = fields[v];
      const auto vars = data.group(field.gi).timelevel(tl_t{0}).mfab().const_array(index[n]);
      const interpolator<CCTK_REAL, 3, 0> interp{
          grid, field.gi, field.vi, level, vars, derivs, allowed};
      interp.interpolate3d(&point, result);
      partial[n*nvars+v] = result[0];
    }
  }
  MPI_Reduce(partial, gathered, count*nvars, datatype, MPI_SUM, 0, comm);
  auto out = static_cast<CCTK_REAL *const *>(results);
  for (int n = 0; n < npoints; ++n)
    for (int v = 0; v < nvars; ++v)
      out[v][n] = gathered[n*nvars+v];
  return true;
}

int InterpLocalUniform(int /*N_dims*/, int /*param_table_handle*/,
                       /***** coordinate system *****/
                       const CCTK_REAL /*coord_origin*/[],
                       const CCTK_REAL /*coord_delta*/[],
                       /***** interpolation points *****/
                       int /*N_interp_points*/, int /*interp_coords_type_code*/,
                       const void *const /*interp_coords*/[],
                       /***** input arrays *****/
                       int /*N_input_arrays*/,
                       const CCTK_INT /*input_array_dims*/[],
                       const CCTK_INT /*input_array_type_codes*/[],
                       const void *const /*input_arrays*/[],
                       int /*N_output_arrays*/,
                       const CCTK_INT /*output_array_type_codes*/[],
                       void *const /*output_arrays*/[]) {
  CCTK_ERROR("CarpetX implements no local interpolator; its \"CarpetX\" "
             "handle serves only grid-array interpolation");
}

CarpetX::InterpolationSetup::InterpolationSetup(
    CCTK_ATTRIBUTE_UNUSED const cGH *restrict const cctkGH,
    const CCTK_INT npoints, const CCTK_REAL *restrict const globalsx,
    const CCTK_REAL *restrict const globalsy,
    const CCTK_REAL *restrict const globalsz)
    : npoints(npoints) {
  DECLARE_CCTK_PARAMETERS;
  assert(in_global_mode(cctkGH));

  static const bool have_MultiPatch_GlobalToLocal2 =
      CCTK_IsFunctionAliased("MultiPatch_GlobalToLocal2");

  // Convert global to patch-local coordinates
  // TODO: Call this only if there is a non-trivial patch system
  // TODO: Don't call this for multipatch interpolation, precalculate this
  // instead
  std::vector<CCTK_INT> patches(npoints);
  std::vector<CCTK_REAL> localsx(npoints);
  std::vector<CCTK_REAL> localsy(npoints);
  std::vector<CCTK_REAL> localsz(npoints);

  if (have_MultiPatch_GlobalToLocal2) {
    MultiPatch_GlobalToLocal2(npoints, globalsx, globalsy, globalsz,
                              patches.data(), localsx.data(), localsy.data(),
                              localsz.data());
  } else {
    for (int n = 0; n < npoints; ++n) {
      patches.at(n) = 0;
    }

    for (int n = 0; n < npoints; ++n) {
      localsx.at(n) = globalsx[n];
    }

    for (int n = 0; n < npoints; ++n) {
      localsy.at(n) = globalsy[n];
    }

    for (int n = 0; n < npoints; ++n) {
      localsz.at(n) = globalsz[n];
    }
  }

  // Apply symmetries to coordinates
  assert(!reflection_x);
  assert(!reflection_y);
  assert(!reflection_upper_x);
  assert(!reflection_upper_y);
  assert(!reflection_upper_z);

  const GHExt &ext = driver();
  if (reflection_z) {
    symmetry_reflected_z.resize(npoints);
    assert(ext.num_patches() == 1);
    constexpr patch_t patch{0};
    const amrex::Geometry &geom = ext.patch(patch).amrcore().Geom(0);
    const CCTK_REAL *restrict const xmin = geom.ProbLo();
#pragma omp simd
    for (int n = 0; n < npoints; ++n) {
      const auto refl = localsz[n] < xmin[2];
      symmetry_reflected_z[n] = refl;
      if (refl) {
        localsz[n] = 2 * xmin[2] - localsz[n];
      }
    }
  }

  // Project particles into the domain for AMReX's distribution
  // AMReX silently drops particles that are outside the domain. We
  // can't have this. We thus push them back into the domain. Of
  // course, these modified coordinates are not useful for
  // interpolating, so we have both the `local` (true) and the `pos`
  // (AMReX) coordinates.
  std::vector<CCTK_REAL> posx(npoints);
  std::vector<CCTK_REAL> posy(npoints);
  std::vector<CCTK_REAL> posz(npoints);

#pragma omp simd
  for (int n = 0; n < npoints; ++n) {
    const patch_t patch{patches.at(n)};
    const amrex::Geometry &geom = ext.patch(patch).amrcore().Geom(0);
    const CCTK_REAL *restrict const xmin = geom.ProbLo();
    const CCTK_REAL *restrict const xmax = geom.ProbHi();
    const CCTK_REAL *restrict const dx = geom.CellSize();
    using std::clamp;
    // Push the particle at least 1/2 grid spacing into the domain
    // TODO: push by less because 1/2 is too much if there are many AMR levels
    posx[n] = clamp(localsx[n], xmin[0] + dx[0] / 2, xmax[0] - dx[0] / 2);
    posy[n] = clamp(localsy[n], xmin[1] + dx[1] / 2, xmax[1] - dx[1] / 2);
    posz[n] = clamp(localsz[n], xmin[2] + dx[2] / 2, xmax[2] - dx[2] / 2);
  }

  std::vector<PinnedParticleTile> pinned_particle_tiles(ext.num_patches());
  for (const patch_t patch : ext.patch_handles()) {
    PinnedParticleTile &pinned_particle_tile =
        pinned_particle_tiles.at(patch.index());
    // here the two slots represents components in the structure-of-arrays (SoA)
    // layout
    pinned_particle_tile.define(0, 0);
  }

  const int proc = amrex::ParallelDescriptor::MyProc();
  for (int n = 0; n < npoints; ++n) {
    const patch_t patch{patches.at(n)};
    amrex::Particle<3, 2> p;
    p.id() = Particle::NextID();
    p.cpu() = proc;
    p.pos(0) = posx[n]; // AMReX distribution position
    p.pos(1) = posy[n];
    p.pos(2) = posz[n];
    p.rdata(0) = localsx[n]; // actual particle coordinate
    p.rdata(1) = localsy[n];
    p.rdata(2) = localsz[n];
    p.idata(0) = proc; // source process
    p.idata(1) = n;    // source index
    pinned_particle_tiles.at(patch.index()).push_back(p);
  }

  containers.resize(ext.num_patches());
  for (const patch_t patch : ext.patch_handles()) {
    const PinnedParticleTile &pinned_particle_tile =
        pinned_particle_tiles.at(patch.index());

    const auto &restrict patchdata = ext.patch(patch);
    const amrex::AmrCore &core = patchdata.amrcore();
    const int nlevels = core.finestLevel() + 1;
    amrex::Vector<amrex::Geometry> geoms;
    amrex::Vector<amrex::DistributionMapping> dms;
    amrex::Vector<amrex::BoxArray> bas;
    amrex::Vector<amrex::IntVect> ref_ratios;
    for (int lev = 0; lev < nlevels; ++lev) {
      geoms.push_back(core.Geom(lev));
      dms.push_back(core.DistributionMap(lev));
      bas.push_back(core.boxArray(lev));
      if (lev + 1 < nlevels)
        ref_ratios.push_back(core.refRatio(lev));
    }
    containers.at(patch.index()) = Container(geoms, dms, bas, ref_ratios);
    const level_t level{patchdata.patch, 0};
    const auto &restrict leveldata = patchdata.level(level);
    const amrex::MFIter mfi(*leveldata.fab);
    // The mfi can be invalid if the number of processes does not evenly divide
    // the number of blocks
    if (!mfi.isValid()) {
      continue;
    }

    ParticleTile &particle_tile =
        containers.at(patch.index())
            .GetParticles(level.index())[std::make_pair(mfi.index(),
                                                        mfi.LocalTileIndex())];

    const auto old_np = particle_tile.numParticles();
    const auto new_np = old_np + pinned_particle_tile.numParticles();
    particle_tile.resize(new_np);
    amrex::copyParticles(particle_tile, pinned_particle_tile, 0, old_np,
                         pinned_particle_tile.numParticles());
  }

  for (auto &container : containers) {
#ifdef CCTK_DEBUG
    const patch_t patch{int(&container - containers.data())};

    std::size_t old_nparticles = 0;
    std::set<int> oldids;
    {
      const auto &levels = container.GetParticles();
      for (const auto &level : levels) {
        const int lev = int(&level - levels.data());
        for (amrex::ParConstIter<3, 2> pti(container, lev); pti.isValid();
             ++pti) {
          const auto &particles = pti.GetArrayOfStructs();
          const component_t component = MFPointer(pti).index();
          for (const auto &particle : particles)
            oldids.insert(particle.id());
          old_nparticles += particles.size();
        }
      }
      const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
      MPI_Allreduce(MPI_IN_PLACE, &old_nparticles, 1,
                    mpi_datatype<std::size_t>::value, MPI_SUM, comm);
    }
#endif

    container.Redistribute();

#ifdef CCTK_DEBUG
    std::size_t new_nparticles = 0;
    std::set<int> newids;
    {
      const auto &levels = container.GetParticles();
      for (const auto &level : levels) {
        const int lev = int(&level - levels.data());
        for (amrex::ParConstIter<3, 2> pti(container, lev); pti.isValid();
             ++pti) {
          const component_t component = MFPointer(pti).index();
          const auto &particles = pti.GetArrayOfStructs();
          for (const auto &particle : particles)
            newids.insert(particle.id());
          new_nparticles += particles.size();
        }
      }
      const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
      MPI_Allreduce(MPI_IN_PLACE, &new_nparticles, 1,
                    mpi_datatype<std::size_t>::value, MPI_SUM, comm);
    }
    if (new_nparticles != old_nparticles) {
      for (const auto oldid : oldids)
        if (!newids.count(oldid))
          CCTK_VWARN(CCTK_WARN_ALERT, "old id %d not present in new ids",
                     oldid);
      for (const auto newid : newids)
        if (!oldids.count(newid))
          CCTK_VWARN(CCTK_WARN_ALERT, "new id %d not present in old ids",
                     newid);
      CCTK_VERROR(
          "We lost interpolation points on patch %d. Before redistributing: "
          "%zu particles, after redistributing: %zu particles",
          patch.index(), old_nparticles, new_nparticles);
    }
#endif
  }
}

void CarpetX::InterpolationSetup::Interpolate(
    CCTK_ATTRIBUTE_UNUSED const cGH *restrict const cctkGH,
    const CCTK_INT nvars, const CCTK_INT *restrict const varinds,
    const CCTK_INT *restrict const operations,
    const std::vector<Arith::vect<Arith::vect<bool, 3>, 2> >
        &allowed_boundaries, //  [patch][face][direction]
    const CCTK_POINTER resultptrs_) const {
  DECLARE_CCTK_PARAMETERS;

  // Define result variables
  const int nprocs = amrex::ParallelDescriptor::NProcs();
  std::vector<std::vector<CCTK_REAL> > results(nprocs); // [nprocs]

  constexpr tl_t tl{0};
  std::vector<variable_t> givis;
  givis.reserve(nvars);
  for (int v = 0; v < nvars; ++v)
    givis.push_back(variable(var_t{varinds[v]}));

  rat64 min_level_iteration_used = -1;
  rat64 max_level_iteration_used = -1;
  const GHExt &ext = driver();
  for (const auto &patchdata : ext.patches()) {
    const patch_t patch = patchdata.patch;
    for (const auto &leveldata : patchdata.levels()) {
      const level_t level = leveldata.level;

      for (amrex::ParConstIter<3, 2> pti(containers.at(patch.index()),
                                         level.index());
           pti.isValid(); ++pti) {
        const MFPointer mfp(pti);
        const GridDesc grid(leveldata, mfp);

        min_level_iteration_used =
            min_level_iteration_used != -1
                ? std::min(min_level_iteration_used, leveldata.iteration())
                : leveldata.iteration();
        max_level_iteration_used =
            max_level_iteration_used != -1
                ? std::max(max_level_iteration_used, leveldata.iteration())
                : leveldata.iteration();

        vect<vect<bool, dim>, 2> patch_allowed_boundaries;
        for (int f = 0; f < 2; ++f)
          for (int d = 0; d < dim; ++d)
            patch_allowed_boundaries[f][d] =
                grid.bbox[f][d] ? allowed_boundaries.at(patch.index())[f][d]
                                : true;

        const int np = pti.numParticles();
        const auto &particles = pti.GetArrayOfStructs();

        std::vector<std::vector<CCTK_REAL> > varresults(nvars);

        for (int v = 0; v < nvars; ++v) {
          const gi_t gi = givis.at(v).gi;
          const vi_t vi = givis.at(v).vi;
          const auto &restrict groupdata = leveldata.group(gi);
          const GHExt::GroupRecord::grid_function_t &grid_function =
              groupdata.grid_function;
          const int centering = grid_function.indextype[0] * 0b100 +
                                grid_function.indextype[1] * 0b010 +
                                grid_function.indextype[2] * 0b001;
          assert(all(grid_function.nghostzones == grid.nghostzones));
          const amrex::Array4<const CCTK_REAL> &vars =
              groupdata.timelevel(tl).mfab().array(pti);
          vect<int, dim> derivs;
          int op = operations[v];
          while (op > 0) {
            const int dir = op % 10 - 1;
            if (dir >= 0) {
              assert(dir >= 0 && dir < dim);
              ++derivs[dir];
            }
            op /= 10;
          }
          auto &varresult = varresults.at(v);
          varresult.resize(np);

          switch (centering) {
          case 0b000: {
            // Vertex centering

            switch (interpolation_order) {
            case 0: {
              const interpolator<CCTK_REAL, 0, 0b000> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 1: {
              const interpolator<CCTK_REAL, 1, 0b000> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 2: {
              const interpolator<CCTK_REAL, 2, 0b000> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 3: {
              const interpolator<CCTK_REAL, 3, 0b000> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 4: {
              const interpolator<CCTK_REAL, 4, 0b000> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            default:
              CCTK_VERROR("Interpolation order %d for centering [%d,%d,%d] not "
                          "yet supported",
                          int(interpolation_order), grid_function.indextype[0],
                          grid_function.indextype[1],
                          grid_function.indextype[2]);
            } // switch interpolation_order
            break;
          } // case 0b000

          case 0b111: {
            // Cell centering

            switch (interpolation_order) {
            case 0: {
              const interpolator<CCTK_REAL, 0, 0b111> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 1: {
              const interpolator<CCTK_REAL, 1, 0b111> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 2: {
              const interpolator<CCTK_REAL, 2, 0b111> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 3: {
              const interpolator<CCTK_REAL, 3, 0b111> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            case 4: {
              const interpolator<CCTK_REAL, 4, 0b111> interp{
                  grid, gi, vi, level, vars, derivs, patch_allowed_boundaries};
              interp.interpolate3d(particles, varresult);
              break;
            }
            default:
              CCTK_VERROR("Interpolation order %d for centering [%d,%d,%d] not "
                          "yet supported",
                          int(interpolation_order), grid_function.indextype[0],
                          grid_function.indextype[1],
                          grid_function.indextype[2]);
            } // switch interpolation_order
            break;
          } // case 0b111

          default:
            CCTK_VERROR("Centering [%d,%d,%d] not yet supported",
                        grid_function.indextype[0], grid_function.indextype[1],
                        grid_function.indextype[2]);
          } // switch centering

        } // for var

        for (int n = 0; n < np; ++n) {
          const int proc = particles[n].idata(0);
          const int id = particles[n].idata(1);
          auto &result = results.at(proc);
          result.push_back(id);
          for (int v = 0; v < nvars; ++v)
            result.push_back(varresults.at(v).at(n));
        }
      }
    }
  }

  const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();

  if (ext.use_subcycling) {
    const double local_iteration_used[2] = {
        min_level_iteration_used != -1
            ? -double(min_level_iteration_used)
            : -std::numeric_limits<double>::infinity(),
        max_level_iteration_used != -1
            ? +double(max_level_iteration_used)
            : -std::numeric_limits<double>::infinity()};
    double global_iteration_used[2] = {0.};
    MPI_Allreduce(local_iteration_used, global_iteration_used, 2, MPI_DOUBLE,
                  MPI_MAX, comm);
    const double min_iteration_used = -global_iteration_used[0];
    const double max_iteration_used = +global_iteration_used[1];
    if (min_iteration_used <= max_iteration_used &&
        min_iteration_used != max_iteration_used) {
      const GHExt::run_clock_t &run_clock = ext.run_clock();
      const bool not_stepped_since_recovery =
          run_clock.recovered_iteration &&
          run_clock.iteration <= *run_clock.recovered_iteration;
      const char *const recovery_hint =
          not_stepped_since_recovery
              ? " This run is recovering from a mid-cycle checkpoint, where "
                "levels are at different times. Results that read across "
                "levels cannot be recomputed in "
                "CCTK_POST_RECOVER_VARIABLES; checkpoint them instead."
              : "";
      CCTK_VERROR("Interpolation in time required when interpolating %s at "
                  "iteration %d: points used refinement levels at subcycling "
                  "iterations %g through %g. Schedule interpolation only when "
                  "all levels are time-aligned (e.g. every "
                  "2^(max_num_levels-1) iterations).%s",
                  nvars > 0 ? CCTK_FullVarName(varinds[0]) : "no variable",
                  cctkGH->cctk_iteration, min_iteration_used,
                  max_iteration_used, recovery_hint);
    }
  }

  // Collect particles back
  const MPI_Datatype datatype = mpi_datatype<CCTK_REAL>::value;

  std::vector<int> sendcounts(nprocs);
  std::vector<int> senddispls(nprocs);
  int total_sendcount = 0;
  for (int p = 0; p < nprocs; ++p) {
    const auto &result = results.at(p);
    sendcounts.at(p) = result.size();
    senddispls.at(p) = total_sendcount;
    total_sendcount += sendcounts.at(p);
  }
  std::vector<int> recvcounts(nprocs);
  MPI_Alltoall(sendcounts.data(), 1, MPI_INT, recvcounts.data(), 1, MPI_INT,
               comm);
  std::vector<int> recvdispls(nprocs);
  int total_recvcount = 0;
  for (int p = 0; p < nprocs; ++p) {
    recvdispls.at(p) = total_recvcount;
    total_recvcount += recvcounts.at(p);
  }

  std::vector<CCTK_REAL> sendbuf(total_sendcount);
  for (int p = 0; p < nprocs; ++p) {
    // TODO: Don't copy, store data here right away
    assert(p >= 0);
    assert(p < int(results.size()));
    const auto &result = results.at(p);
    assert(sendcounts.at(p) == int(result.size()));
    assert(p >= 0);
    assert(p < int(senddispls.size()));
    assert(senddispls.at(p) >= 0);
    assert(senddispls.at(p) + sendcounts.at(p) <= int(sendbuf.size()));
    std::copy(result.begin(), result.end(), sendbuf.data() + senddispls.at(p));
  }
  std::vector<CCTK_REAL> recvbuf(total_recvcount);
  MPI_Alltoallv(sendbuf.data(), sendcounts.data(), senddispls.data(), datatype,
                recvbuf.data(), recvcounts.data(), recvdispls.data(), datatype,
                comm);
#ifdef CCTK_DEBUG
  // Check consistency of received ids
  std::vector<bool> idxs(npoints, false);
  for (int n = 0; n < npoints; ++n) {
    const int offset = (nvars + 1) * n;
    const int idx = int(recvbuf.at(offset));
    assert(!idxs.at(idx));
    idxs.at(idx) = true;
  }
  for (int n = 0; n < npoints; ++n)
    assert(idxs.at(n));
#endif

  // Set result
  CCTK_REAL *const restrict *const restrict resultptrs =
      static_cast<CCTK_REAL *const *>(resultptrs_);
  if (int(recvbuf.size()) != (nvars + 1) * npoints)
    CCTK_ERROR("Internal error");
  for (int n = 0; n < npoints; ++n) {
    const int offset = (nvars + 1) * n;
    const int idx = int(recvbuf.at(offset));
    for (int v = 0; v < nvars; ++v)
      resultptrs[v][idx] = recvbuf.at(offset + 1 + v);
  }

  // Apply symmetries to interpolated values
  assert(!reflection_x);
  assert(!reflection_y);
  assert(!reflection_upper_x);
  assert(!reflection_upper_y);
  assert(!reflection_upper_z);

  if (reflection_z) {
    // The code below is only valid for Psi4
    assert(nvars == 2);
    assert(varinds[0] == CCTK_VarIndex("Weyl::Psi4re"));
    assert(varinds[1] == CCTK_VarIndex("Weyl::Psi4im"));
    // l^a = et^a + er^a
    // n^a = et^a - er^a
    // m^a = etheta^a + i ephi^a
    // Psi4 = C_abcd m-bar^b n^b m-bar^c n^d
    for (int n = 0; n < npoints; ++n) {
      if (symmetry_reflected_z[n]) {
        resultptrs[0][n] = -resultptrs[0][n];
        resultptrs[1][n] = +resultptrs[1][n];
      }
    }
  }
}

} // namespace CarpetX
