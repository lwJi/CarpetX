#include "hierarchy/model.hxx"
#include "util/mpi_types.hxx"
#include "ops/reduction.hxx"
#include "hierarchy/scopes.hxx"

#include <cctk_Parameters.h>

#include <AMReX_Functional.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Orientation.H>
#include <AMReX_ParReduce.H>

#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace CarpetX {

using Arith::vect;

template <typename T, int D> MPI_Datatype reduction_mpi_datatype() {
  static MPI_Datatype datatype = MPI_DATATYPE_NULL;
  if (datatype == MPI_DATATYPE_NULL) {
    MPI_Type_contiguous(sizeof(reduction<T, D>) / sizeof(T),
                        mpi_datatype<T>::value, &datatype);
    char name[MPI_MAX_OBJECT_NAME];
    int namelen;
    MPI_Type_get_name(mpi_datatype<T>::value, name, &namelen);
    std::ostringstream buf;
    buf << "reduction<" << name << "," << D << ">";
    std::string newname = buf.str();
    MPI_Type_set_name(datatype, newname.c_str());
    MPI_Type_commit(&datatype);
  }
  return datatype;
}

MPI_Datatype reduction_mpi_datatype_CCTK_REAL() {
  return reduction_mpi_datatype<CCTK_REAL, dim>();
}

namespace {
template <typename T>
void mpi_reduce_typed(const void *restrict x0, void *restrict y0,
                      const int *restrict length) {
  const T *restrict x = static_cast<const T *>(x0);
  T *restrict y = static_cast<T *>(y0);
#pragma omp simd
  for (int i = 0; i < *length; ++i)
    y[i] += x[i];
}

void mpi_reduce(void *restrict x, void *restrict y, int *restrict length,
                MPI_Datatype *restrict datatype) {
  // Analyze MPI datatype
  int num_integers, num_addresses, num_datatypes, combiner;
  MPI_Type_get_envelope(*datatype, &num_integers, &num_addresses,
                        &num_datatypes, &combiner);
  assert(combiner == MPI_COMBINER_CONTIGUOUS);
  assert(num_integers == 1);
  assert(num_datatypes == 1);
  std::vector<int> integers(num_integers);
  std::vector<MPI_Aint> addresses(num_addresses);
  std::vector<MPI_Datatype> datatypes(num_datatypes);
  MPI_Type_get_contents(*datatype, num_integers, num_addresses, num_datatypes,
                        integers.data(), addresses.data(), datatypes.data());
  MPI_Datatype inner_datatype = datatypes.at(0);
  if (inner_datatype == MPI_FLOAT)
    return mpi_reduce_typed<reduction<float, dim> >(x, y, length);
  if (inner_datatype == MPI_DOUBLE)
    return mpi_reduce_typed<reduction<double, dim> >(x, y, length);
  if (inner_datatype == MPI_LONG_DOUBLE)
    return mpi_reduce_typed<reduction<long double, dim> >(x, y, length);
  CCTK_ERROR("Unsupported MPI datatype");
}
} // namespace

MPI_Op reduction_mpi_op() {
  static MPI_Op op = MPI_OP_NULL;
  if (op == MPI_OP_NULL)
    MPI_Op_create(mpi_reduce, 1 /*commutes*/, &op);
  return op;
}

////////////////////////////////////////////////////////////////////////////////

namespace {

template <typename Counted>
CCTK_DEVICE CCTK_HOST CCTK_ATTRIBUTE_ALWAYS_INLINE inline int
counted_octants(const vect<int, dim> &ipos, const vect<int, dim> &indextype,
                const Counted &cell_is_counted) {
  int count = 0;
  for (int b = 0; b < 8; ++b) {
    vect<int, dim> cell_of_octant = ipos;
    for (int d = 0; d < dim; ++d) {
      const bool octant_is_on_upper_side = (b >> d) & 1;
      if (indextype[d] == 0 && !octant_is_on_upper_side)
        cell_of_octant[d] -= 1;
    }
    if (cell_is_counted(cell_of_octant))
      ++count;
  }
  return count;
}

amrex::iMultiFab cells_counted_on_level(
    const GHExt::PatchData::LevelData &leveldata,
    const GHExt::PatchData::LevelData *const finer_leveldata,
    const amrex::MultiFab *const excluded_mfab) {
  const amrex::BoxArray &cells = leveldata.fab->boxArray();
  const amrex::DistributionMapping &dm = leveldata.fab->DistributionMap();
  const amrex::IntVect one_ghost(1);
  const int counted = 1;
  const int not_counted = 0;

  amrex::iMultiFab counted_cells;
  if (finer_leveldata) {
    const amrex::IntVect reffact{2, 2, 2};
    counted_cells = amrex::makeFineMask(
        cells, dm, one_ghost, finer_leveldata->fab->boxArray(), reffact,
        amrex::Periodicity::NonPeriodic(), counted, not_counted);
  } else {
    counted_cells.define(cells, dm, 1, one_ghost);
    counted_cells.setVal(counted);
  }
  counted_cells.setBndry(not_counted);

  if (excluded_mfab) {
    assert(excluded_mfab->nComp() == 1);
    assert(excluded_mfab->boxArray() == cells);
    const amrex::MultiArray4<const CCTK_REAL> excluded_ma =
        excluded_mfab->const_arrays();
    const amrex::MultiArray4<int> counted_ma = counted_cells.arrays();
    amrex::ParallelFor(counted_cells,
                       [=] CCTK_DEVICE(const int b, const int i, const int j,
                                       const int k) noexcept {
                         if (excluded_ma[b](i, j, k) != 0)
                           counted_ma[b](i, j, k) = not_counted;
                       });
    amrex::Gpu::streamSynchronize();
  }
  return counted_cells;
}

template <typename T>
reduction<T, dim>
reduce_array(const amrex::Array4<const T> &restrict vars, const int n,
             const vect<int, dim> &tmin, const vect<int, dim> &tmax,
             const vect<int, dim> &indextype,
             const amrex::Array4<const int> &restrict counted_cells,
             const vect<T, dim> &x0, const vect<T, dim> &dx) {
  const auto cell_is_counted = [&](const vect<int, dim> &cell) {
    return counted_cells(cell[0], cell[1], cell[2]) != 0;
  };

  const CCTK_REAL dV = prod(dx);

  // Use per-loop reduction objects to reduce round-off error
  reduction<T, dim> redk;
  for (int k = tmin[2]; k < tmax[2]; ++k) {
    reduction<T, dim> redj;
    for (int j = tmin[1]; j < tmax[1]; ++j) {
      reduction<T, dim> redi;
      for (int i = tmin[0]; i < tmax[0]; ++i) {
        const vect<int, dim> ipos = {i, j, k};

        const int nactive = counted_octants(ipos, indextype, cell_is_counted);
        if (nactive > 0) {
          const T W = nactive / T(8);

          const vect<T, dim> x = x0 + ipos * dx;
          redi += reduction<T, dim>(x, W * dV, vars(i, j, k, n));
        }
      }
      redj += redi;
    }
    redk += redj;
  }
  return redk;
}
} // namespace

reduction<CCTK_REAL, dim> reduce(const gi_t gi, const vi_t vi, const tl_t tl) {
  DECLARE_CCTK_PARAMETERS;

  assert(driver().record(gi).kind == group_kind::grid_function);

  std::optional<gi_t> excluded_gi;
  if (CCTK_IsThornActive("CarpetXMask")) {
    excluded_gi = gi_t{CCTK_GroupIndex("CarpetXMask::excluded")};
    assert(excluded_gi->index() >= 0);
  }
  const vi_t excluded_vi{0};
  const tl_t excluded_tl{0};

  reduction<CCTK_REAL, dim> red;
  for (auto &restrict patchdata : driver().patches()) {
    for (auto &restrict leveldata : patchdata.levels()) {
      const auto &restrict groupdata = leveldata.group(gi);
      const amrex::MultiFab &mfab = groupdata.timelevel(tl).mfab();

      warn(window_t::one_level(leveldata.level), {.gi = gi,
                                                  .tl = tl,
                                                  .vi = vi,
                                                  .where = make_valid_int(),
                                                  .event = "Before reduction"});

      const amrex::MultiFab *excluded_mfab = nullptr;
      if (excluded_gi) {
        require(window_t::one_level(leveldata.level),
                {.gi = *excluded_gi,
                 .tl = excluded_tl,
                 .vi = excluded_vi,
                 .where = make_valid_int(),
                 .event = "Before reduction"});
        excluded_mfab =
            &leveldata.group(*excluded_gi).timelevel(excluded_tl).mfab();
      }

      const vect<int, dim> indextype = groupdata.grid_function.indextype;

      const auto &restrict geom =
          patchdata.amrcore().Geom(leveldata.level.index());
      const CCTK_REAL *restrict const x01 = geom.ProbLo();
      const CCTK_REAL *restrict const dx1 = geom.CellSize();
      const vect<CCTK_REAL, dim> dx = {dx1[0], dx1[1], dx1[2]};
      const vect<CCTK_REAL, dim> x0v = {x01[0], x01[1], x01[2]};
      const auto x0 = x0v + indextype * dx / 2;

      const std::optional<level_t> finer_level = leveldata.level.child();
      const amrex::iMultiFab counted_cells = cells_counted_on_level(
          leveldata, finer_level ? &patchdata.level(*finer_level) : nullptr,
          excluded_mfab);

#ifndef AMREX_USE_GPU
      // CPU

      auto mfitinfo = amrex::MFItInfo().SetDynamic(true).EnableTiling();
#ifdef __NVCOMPILER
#pragma omp parallel
      {
        auto &outer = red;
        reduction<CCTK_REAL, dim> red;
#else
#pragma omp parallel reduction(reduction : red)
#endif
        for (amrex::MFIter mfi(mfab, mfitinfo); mfi.isValid(); ++mfi) {
          const amrex::Box &bx = mfi.tilebox(); // current tile (without ghosts)
          const vect<int, dim> tmin{bx.smallEnd(0), bx.smallEnd(1),
                                    bx.smallEnd(2)};
          const vect<int, dim> tmax{bx.bigEnd(0) + 1, bx.bigEnd(1) + 1,
                                    bx.bigEnd(2) + 1};
          const amrex::Array4<const CCTK_REAL> &vars = mfab.array(mfi);
          const amrex::Array4<const int> counted =
              counted_cells.const_array(mfi);

          red += reduce_array(vars, vi.index(), tmin, tmax, indextype, counted,
                              x0, dx);
        }
#ifdef __NVCOMPILER
#pragma omp critical(CarpetX_reduce)
        outer += red;
      }
#endif

#else
      // GPU
      //
      // Reduce over all boxes of the level in a single kernel launch.
      // `amrex::ParReduce` iterates over all local boxes of the `MultiFab`
      // and passes the local box index as first argument.

      using tuple_type = reduction<CCTK_REAL, dim>::tuple_type;

      const amrex::MultiArray4<const CCTK_REAL> data_ma = mfab.const_arrays();
      const amrex::MultiArray4<const int> counted_ma =
          counted_cells.const_arrays();

      const CCTK_REAL dV = prod(dx);
      const int vi1 = vi.index();
      const vect<int, dim> indextype1 = indextype;

      reduction<CCTK_REAL, dim> level_red = amrex::ParReduce(
          amrex::TypeList<
              amrex::ReduceOpMin, amrex::ReduceOpMax, amrex::ReduceOpSum,
              amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMax,
              amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
              amrex::ReduceOpSum, amrex::ReduceOpSum>{},
          amrex::TypeList<CCTK_REAL, CCTK_REAL, CCTK_REAL, CCTK_REAL, CCTK_REAL,
                          CCTK_REAL, CCTK_REAL, CCTK_REAL, CCTK_REAL, CCTK_REAL,
                          CCTK_REAL>{},
          mfab,
          amrex::IntVect(0), // interior region, without ghosts
          [=] CCTK_DEVICE(const int b, const int i, const int j,
                          const int k) noexcept -> tuple_type {
            const amrex::Array4<const CCTK_REAL> &restrict vars = data_ma[b];
            const auto cell_is_counted = [=](const vect<int, dim> &cell) {
              return counted_ma[b](cell[0], cell[1], cell[2]) != 0;
            };

            const vect<int, dim> ipos{i, j, k};
            const int nactive =
                counted_octants(ipos, indextype1, cell_is_counted);
            if (nactive == 0)
              return tuple_type(reduction<CCTK_REAL, dim>());
            const CCTK_REAL W = nactive / CCTK_REAL(8);

            const vect<CCTK_REAL, dim> x = x0 + ipos * dx;
            return tuple_type(
                reduction<CCTK_REAL, dim>(x, W * dV, vars(i, j, k, vi1)));
          });

      if (level_red.vol > 0) {
        // The index space holding all valid points of this level
        const amrex::Box lvlbox = mfab.boxArray().minimalBox();
        const amrex::Dim3 blo = amrex::lbound(lvlbox);
        const amrex::Long nx = lvlbox.length(0);
        const amrex::Long ny = lvlbox.length(1);
        constexpr amrex::Long noindex = std::numeric_limits<amrex::Long>::max();

        // If the data contain nans then no point compares equal to the
        // extremum, and the locations remain unknown (nan)
        const CCTK_REAL lmin = level_red.min;
        const CCTK_REAL lmax = level_red.max;

        const amrex::GpuTuple<amrex::Long, amrex::Long> locs = amrex::ParReduce(
            amrex::TypeList<amrex::ReduceOpMin, amrex::ReduceOpMin>{},
            amrex::TypeList<amrex::Long, amrex::Long>{}, mfab,
            amrex::IntVect(0), // interior region, without ghosts
            [=] CCTK_DEVICE(const int b, const int i, const int j,
                            const int k) noexcept
                -> amrex::GpuTuple<amrex::Long, amrex::Long> {
              const amrex::Array4<const CCTK_REAL> &restrict vars = data_ma[b];
              const auto cell_is_counted = [=](const vect<int, dim> &cell) {
                return counted_ma[b](cell[0], cell[1], cell[2]) != 0;
              };

              const vect<int, dim> ipos{i, j, k};
              const int nactive =
                  counted_octants(ipos, indextype1, cell_is_counted);
              if (nactive == 0)
                return {noindex, noindex};

              const amrex::Long idx =
                  (amrex::Long(k - blo.z) * ny + (j - blo.y)) * nx +
                  (i - blo.x);
              const CCTK_REAL val = vars(i, j, k, vi1);
              return {val == lmin ? idx : noindex, val == lmax ? idx : noindex};
            });

        const auto decode = [&](const amrex::Long idx) {
          if (idx == noindex)
            return vect<CCTK_REAL, dim>::pure(0.0 / 0.0);
          const vect<int, dim> ipos{int(idx % nx) + blo.x,
                                    int(idx / nx % ny) + blo.y,
                                    int(idx / (nx * ny)) + blo.z};
          return x0 + ipos * dx;
        };
        level_red.minloc = decode(amrex::get<0>(locs));
        level_red.maxloc = decode(amrex::get<1>(locs));
      }

      red += level_red;

#endif
    }
  }

  MPI_Datatype datatype = reduction_mpi_datatype<CCTK_REAL, dim>();
  MPI_Op op = reduction_mpi_op();
  MPI_Allreduce(MPI_IN_PLACE, &red, 1, datatype, op, MPI_COMM_WORLD);

  if (excluded_gi && red.vol == 0)
    CCTK_ERROR("CarpetX::reduce: CarpetXMask::excluded leaves no cell to "
               "reduce over");

  return red;
}

} // namespace CarpetX
