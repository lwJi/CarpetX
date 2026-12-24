#include "state.hxx"

#include "rk_tableau.hxx"

#include <carpetx.hxx>
#include <carpetx_rk.hxx>

#include <cctk.h>

#include <div.hxx>

#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Version.H>

#if defined _OPENMP || defined __HIPCC__
#include <omp.h>
#else
static inline int omp_get_max_threads() { return 1; }
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace ODESolvers {
namespace {
constexpr CarpetX::tl_t current_timelevel{0};

template <std::size_t N>
void lincomb(
    const std::vector<amrex::MultiFab *> &dstmfabs, const CCTK_REAL scale,
    const std::array<CCTK_REAL, N> &factors,
    const std::vector<std::array<const amrex::MultiFab *, N> > &srcmfabs) {
  const std::size_t size = dstmfabs.size();
  assert(srcmfabs.size() == size);
  for (std::size_t m = 0; m < size; ++m) {
    const auto ncomp = dstmfabs.at(m)->nComp();
    const auto ngrowvect = dstmfabs.at(m)->nGrowVect();
    for (std::size_t n = 0; n < N; ++n) {
      assert(srcmfabs.at(m)[n]->nComp() == ncomp);
      assert(srcmfabs.at(m)[n]->nGrowVect() == ngrowvect);
    }
  }

  using std::isfinite;
  assert(isfinite(scale));
  const bool read_dst = scale != 0;
  for (std::size_t n = 0; n < N; ++n)
    assert(isfinite(factors[n]));

#ifndef AMREX_USE_GPU
  std::vector<std::function<void()> > tasks;
#endif

  for (std::size_t m = 0; m < size; ++m) {
    amrex::MultiFab &dstmfab = *dstmfabs.at(m);
    const std::ptrdiff_t ncomps = dstmfab.nComp();
    const auto mfitinfo = amrex::MFItInfo().DisableDeviceSync();
    for (amrex::MFIter mfi(dstmfab, mfitinfo); mfi.isValid(); ++mfi) {
      const amrex::Array4<CCTK_REAL> dstvar = dstmfab.array(mfi);
      std::array<amrex::Array4<const CCTK_REAL>, N> srcvars;
      for (std::size_t n = 0; n < N; ++n)
        srcvars[n] = srcmfabs.at(m)[n]->const_array(mfi);
#if AMREX_RELEASE_NUMBER >= 260200
      for (std::size_t n = 0; n < N; ++n) {
        assert(srcvars[n].template get_stride<1>() == dstvar.get_stride<1>());
        assert(srcvars[n].template get_stride<2>() == dstvar.get_stride<2>());
        assert(srcvars[n].template get_stride<3>() == dstvar.get_stride<3>());
      }
      const std::ptrdiff_t nstride = dstvar.get_stride<3>();
#else
      for (std::size_t n = 0; n < N; ++n) {
        assert(srcvars[n].jstride == dstvar.jstride);
        assert(srcvars[n].kstride == dstvar.kstride);
        assert(srcvars[n].nstride == dstvar.nstride);
      }
      const std::ptrdiff_t nstride = dstvar.nstride;
#endif
      const std::ptrdiff_t npoints = nstride * ncomps;

      CCTK_REAL *restrict const dstptr = dstvar.dataPtr();
      std::array<const CCTK_REAL *restrict, N> srcptrs;
      for (std::size_t n = 0; n < N; ++n)
        srcptrs[n] = srcvars[n].dataPtr();

#ifndef AMREX_USE_GPU
      const std::ptrdiff_t ntiles = omp_get_max_threads();
      const std::ptrdiff_t tile_size = Arith::align_ceil(
          Arith::div_ceil(npoints, ntiles), std::ptrdiff_t(64));

      for (std::ptrdiff_t imin = 0; imin < npoints; imin += tile_size) {
        using std::min;
        const std::ptrdiff_t imax = min(npoints, imin + tile_size);

        if (!read_dst && N == 1 && factors[0] == 1) {
          auto task = [=]() {
            std::memcpy(&dstptr[imin], &srcptrs[0][imin],
                        (imax - imin) * sizeof *dstptr);
          };
          tasks.push_back(std::move(task));

        } else if (!read_dst && N >= 1 && factors[0] == 1) {
          auto task = [=]() {
#pragma omp simd
            for (std::ptrdiff_t i = imin; i < imax; ++i) {
              CCTK_REAL accum = srcptrs[0][i];
              for (std::size_t n = 1; n < N; ++n)
                accum += factors[n] * srcptrs[n][i];
              dstptr[i] = accum;
            }
          };
          tasks.push_back(std::move(task));

        } else if (!read_dst) {
          auto task = [=]() {
#pragma omp simd
            for (std::ptrdiff_t i = imin; i < imax; ++i) {
              CCTK_REAL accum = 0;
              for (std::size_t n = 0; n < N; ++n)
                accum += factors[n] * srcptrs[n][i];
              dstptr[i] = accum;
            }
          };
          tasks.push_back(std::move(task));

        } else if (scale == 1) {
          auto task = [=]() {
#pragma omp simd
            for (std::ptrdiff_t i = imin; i < imax; ++i) {
              CCTK_REAL accum = dstptr[i];
              for (std::size_t n = 0; n < N; ++n)
                accum += factors[n] * srcptrs[n][i];
              dstptr[i] = accum;
            }
          };
          tasks.push_back(std::move(task));

        } else {
          auto task = [=]() {
#pragma omp simd
            for (std::ptrdiff_t i = imin; i < imax; ++i) {
              CCTK_REAL accum = scale * dstptr[i];
              for (std::size_t n = 0; n < N; ++n)
                accum += factors[n] * srcptrs[n][i];
              dstptr[i] = accum;
            }
          };
          tasks.push_back(std::move(task));
        }
      }

#else
      const CCTK_REAL scale1 = scale;
      assert(npoints < INT_MAX);
      const amrex::Box box(
          amrex::IntVect(0, 0, 0), amrex::IntVect(npoints - 1, 0, 0),
          amrex::IntVect(amrex::IndexType::CELL, amrex::IndexType::CELL,
                         amrex::IndexType::CELL));

      if (!read_dst) {
        amrex::launch(
            box,
            [=] CCTK_DEVICE(const amrex::Box &box)
                __attribute__((__always_inline__, __flatten__)) {
                  const int i = box.smallEnd()[0];
                  CCTK_REAL accum = 0;
                  const CCTK_REAL *restrict const factors_ptr = factors.data();
                  const CCTK_REAL *restrict const *restrict const srcptrs_ptr =
                      srcptrs.data();
                  for (std::size_t n = 0; n < N; ++n)
                    accum += factors_ptr[n] * srcptrs_ptr[n][i];
                  dstptr[i] = accum;
                });

      } else {
        amrex::launch(
            box,
            [=] CCTK_DEVICE(const amrex::Box &box)
                __attribute__((__always_inline__, __flatten__)) {
                  const int i = box.smallEnd()[0];
                  CCTK_REAL accum = scale1 * dstptr[i];
                  const CCTK_REAL *restrict const factors_ptr = factors.data();
                  const CCTK_REAL *restrict const *restrict const srcptrs_ptr =
                      srcptrs.data();
                  for (std::size_t n = 0; n < N; ++n)
                    accum += factors_ptr[n] * srcptrs_ptr[n][i];
                  dstptr[i] = accum;
                });
      }

#endif
    }
  }

#ifndef AMREX_USE_GPU
#pragma omp parallel for schedule(dynamic)
  for (std::size_t i = 0; i < tasks.size(); ++i)
    tasks[i]();
#else
  amrex::Gpu::synchronize();
  AMREX_GPU_ERROR_CHECK();
#endif
}

template <std::size_t N>
void combine_exactly(const std::vector<amrex::MultiFab *> &dstmfabs,
                     const CCTK_REAL scale,
                     const std::vector<const term_t *> &terms) {
  assert(terms.size() == N);
  std::array<CCTK_REAL, N> factors;
  std::vector<std::array<const amrex::MultiFab *, N> > srcmfabs(
      dstmfabs.size());
  for (std::size_t n = 0; n < N; ++n) {
    factors[n] = terms[n]->factor;
    assert(terms[n]->mfabs.size() == dstmfabs.size());
    for (std::size_t m = 0; m < dstmfabs.size(); ++m)
      srcmfabs[m][n] = terms[n]->mfabs[m];
  }
  lincomb(dstmfabs, scale, factors, srcmfabs);
}

constexpr std::size_t max_terms = max_stages + 1;

template <std::size_t... Ns>
bool combine_up_to(std::index_sequence<Ns...>,
                   const std::vector<amrex::MultiFab *> &dstmfabs,
                   const CCTK_REAL scale,
                   const std::vector<const term_t *> &terms) {
  return ((terms.size() == Ns &&
           (combine_exactly<Ns>(dstmfabs, scale, terms), true)) ||
          ...);
}

void combine(const std::vector<amrex::MultiFab *> &dstmfabs,
             const CCTK_REAL scale, const std::span<const term_t> terms) {
  std::vector<const term_t *> nonzero;
  nonzero.reserve(terms.size());
  for (const term_t &term : terms)
    if (term.factor != 0)
      nonzero.push_back(&term);
  if (!combine_up_to(std::make_index_sequence<max_terms + 1>(), dstmfabs, scale,
                     nonzero))
    CCTK_VERROR("ODESolvers: a linear combination of %d terms is not "
                "supported; a stage of an RK step reads at most %d, the old "
                "state and %d stage right-hand sides",
                int(nonzero.size()), int(max_terms), max_stages);
}

} // namespace

mfabs_t grid_state_t::mfabs() const {
  mfabs_t mfabs;
  mfabs.reserve(groups.size());
  for (const CarpetX::group_t &group : groups)
    mfabs.push_back(&CarpetX::data(group, current_timelevel));
  return mfabs;
}

mfabs_t scratch_state_t::mfabs() const {
  mfabs_t mfabs;
  mfabs.reserve(scratch_.size());
  for (const CarpetX::scratch_t &scratch : scratch_)
    mfabs.push_back(&scratch.mfab());
  return mfabs;
}

std::vector<amrex::MultiFab *> scratch_state_t::destinations() {
  std::vector<amrex::MultiFab *> dstmfabs;
  dstmfabs.reserve(scratch_.size());
  for (CarpetX::scratch_t &scratch : scratch_)
    dstmfabs.push_back(&scratch.mfab());
  return dstmfabs;
}

scratch_state_t scratch_state_t::allocate(const grid_state_t &src) {
  scratch_state_t result;
  result.scratch_.reserve(src.groups.size());
  for (const CarpetX::group_t &group : src.groups)
    result.scratch_.push_back(CarpetX::scratch(group));
  return result;
}

scratch_state_t scratch_state_t::scaled(const grid_state_t &src,
                                        const CCTK_REAL factor) {
  scratch_state_t result = allocate(src);
  const term_t terms[] = {{factor, src.mfabs()}};
  combine(result.destinations(), 0, terms);
  return result;
}

void scratch_state_t::add(const CCTK_REAL factor, const grid_state_t &src) {
  const term_t terms[] = {{factor, src.mfabs()}};
  combine(destinations(), 1, terms);
}

void scratch_state_t::retain_slope(const grid_state_t &rhs) {
  assert(rhs.groups.size() == 1 && scratch_.size() == 1);
  auto dst = CarpetX::write(rhs.groups.front(), current_timelevel,
                            CarpetX::valid_t{}, "ODESolvers retained k1");
  scratch_.front().exchange(dst);
}

// Peeling a direction at a time assigns multiply covered edges only once.
template <typename F>
static void shell(amrex::Box rest, const amrex::Box &core, const F &apply) {
  for (int d = 2; d >= 0; --d) {
    if (rest.smallEnd(d) < core.smallEnd(d)) {
      amrex::Box face = rest;
      face.setBig(d, core.smallEnd(d) - 1);
      apply(face);
      rest.setSmall(d, core.smallEnd(d));
    }
    if (rest.bigEnd(d) > core.bigEnd(d)) {
      amrex::Box face = rest;
      face.setSmall(d, core.bigEnd(d) + 1);
      apply(face);
      rest.setBig(d, core.bigEnd(d));
    }
  }
  assert(rest == core);
}

// Include the shared vertex as well as the halo width on the sending
// side. A corner neighbor needs just one separating cut.
static amrex::Box exchange_core(const amrex::MultiFab &u, const int index,
                                const amrex::Geometry &geom) {
  if (geom.isPeriodic(0) || geom.isPeriodic(1) || geom.isPeriodic(2))
    return amrex::Box();
  const auto &boxes = u.boxArray();
  const amrex::Box b = boxes[index];
  amrex::Box core = b;
  for (const auto &hit : boxes.intersections(amrex::grow(b, u.nGrowVect()))) {
    if (hit.first == index)
      continue;
    const amrex::Box neighbor = boxes[hit.first];
    int d = 2;
    for (; d >= 0; --d) {
      if (neighbor.bigEnd(d) <= b.smallEnd(d)) {
        core.setSmall(d, b.smallEnd(d) + u.nGrow(d) + 1);
        break;
      }
      if (neighbor.smallEnd(d) >= b.bigEnd(d)) {
        core.setBig(d, b.bigEnd(d) - u.nGrow(d) - 1);
        break;
      }
    }
    if (d < 0 || !core.ok())
      return amrex::Box();
  }
  return core;
}

std::optional<face_exchange_t>
face_exchange_t::create(const grid_state_t &state, const grid_state_t &rhs) {
  if (state.groups.size() != 1 || rhs.groups.size() != 1)
    return {};
  const auto group = state.groups.front();
  const auto &u = CarpetX::data(group, current_timelevel);
  const auto &f = CarpetX::data(rhs.groups.front(), current_timelevel);
  const auto &geom = CarpetX::geometry(group.level);
  const int nr = amrex::ParallelDescriptor::NProcs();
  const auto &boxes = u.boxArray();
  if (nr < 2 || nr > 32 || int(boxes.size()) != nr ||
      geom.isPeriodic(0) || geom.isPeriodic(1) || geom.isPeriodic(2) ||
      CarpetX::indextype(group) != std::array<int, 3>{0, 0, 0} ||
      !(boxes == f.boxArray()) || !(u.DistributionMap() == f.DistributionMap()) ||
      !(u.nGrowVect() == f.nGrowVect()) || u.nComp() != f.nComp())
    return {};
  const auto domain = amrex::convert(geom.Domain(), u.ixType());
  const int rank = amrex::ParallelDescriptor::MyProc();
  int mine = -1;
  amrex::Box core;
  std::array<bool, 32> assigned{};
  for (int b = 0; b < nr; ++b) {
    const int owner = u.DistributionMap()[b];
    if (owner < 0 || owner >= nr || assigned[owner])
      return {};
    assigned[owner] = true;
    const auto box = boxes[b];
    const auto extent = amrex::grow(box, u.nGrowVect());
    if (!domain.contains(extent))
      return {};
    for (int d = 0; d < 3; ++d)
      if (u.nGrow(d) == 0 || box.length(d) <= 2*u.nGrow(d))
        return {};
    const auto interior = exchange_core(u, b, geom);
    if (!interior.ok() || interior == box)
      return {};
    if (owner == rank) {
      mine = b;
      core = interior;
    }
  }
  assert(mine >= 0);
  face_exchange_t plan{CarpetX::scratch(group), mine, core, {}, {}};
  const amrex::Box box = boxes[mine];
  shell(box, core, [&](const amrex::Box &part) { plan.faces.push_back(part); });
  shell(amrex::grow(box, u.nGrowVect()), box, [&](const amrex::Box &part) {
    // Only values with a same-level donor are initialized by FillBoundary.
    // Never copy a valid shared node or a coarse-fine ghost from the buffer.
    for (const auto &hit : boxes.intersections(part))
      plan.ghosts.push_back(hit.second);
  });
  return std::optional<face_exchange_t>{std::move(plan)};
}

static void predict_face(const amrex::Box &face, const amrex::FArrayBox &base,
                         const amrex::FArrayBox &f, amrex::FArrayBox &scratch,
                         const CCTK_REAL inc) {
  const auto u = base.const_array();
  const auto slope = f.const_array();
  const auto out = scratch.array();
  amrex::ParallelFor(
      face, scratch.nComp(), [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        out(i, j, k, n) = u(i, j, k, n) + inc * slope(i, j, k, n);
      });
}

void face_exchange_t::rhs(const cGH *gh, const CCTK_REAL t,
                          const CarpetX::group_t var, const CarpetX::group_t slope,
                          const amrex::MultiFab &old, const amrex::MultiFab &sum,
                          const int s, const CCTK_REAL inc) {
  const auto &u = CarpetX::data(var, current_timelevel);
  const auto &f = CarpetX::data(slope, current_timelevel);
  auto &buf = buffer.mfab();
  const auto box = u.boxArray()[index];
  const auto period = CarpetX::geometry(var.level).periodicity();
  bool sent = false, received = false;
  const auto send = [&] {
    if (sent)
      return;
    const auto &base = s == 0 ? u : s == 3 ? sum : old;
    for (const auto &face : faces)
      predict_face(face, base[index], f[index], buf[index], inc);
    CarpetX::synchronize();
    buf.FillBoundary_nowait(0, buf.nComp(), buf.nGrowVect(), period);
    sent = true;
  };
  const auto receive = [&] {
    if (sent && !received) {
      buf.FillBoundary_finish();
      received = true;
    }
  };
  CarpetX::rhs_face_t hint{f[index].dataPtr(), {}, {}, {}, send, receive};
  for (int d = 0; d < 3; ++d) {
    hint.shape[d] = box.length(d);
    hint.lower[d] = core.smallEnd(d) - box.smallEnd(d);
    hint.upper[d] = box.bigEnd(d) - core.bigEnd(d);
  }
  assert(!CarpetX::rhs_face_hint());
  CarpetX::rhs_face_hint() = &hint;
  CarpetX::run_schedule_group_at(gh, "ODESolvers_RHS", t, gh->cctk_delta_time);
  CarpetX::rhs_face_hint() = nullptr;
  send();
  receive();
  const auto fab = u[index].box();
  project = s < 3 && fab.numPts() <= INT_MAX / u.nComp() &&
            f[index].box() == fab && old[index].box() == fab &&
            sum[index].box() == fab ? hint.project : nullptr;
}

void face_exchange_t::fill(amrex::MultiFab &u) const {
  const auto src = buffer.mfab()[index].const_array();
  const auto dst = u[index].array();
  for (const auto &ghost : ghosts)
    amrex::ParallelFor(
        ghost, u.nComp(), [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
          dst(i, j, k, n) = src(i, j, k, n);
        });
}

template <int phase>
inline AMREX_GPU_DEVICE CCTK_ATTRIBUTE_ALWAYS_INLINE void
rk4_element(CCTK_REAL &dst, const CCTK_REAL v, CCTK_REAL &old,
            CCTK_REAL &sum, const CCTK_REAL dt, const CCTK_REAL increment,
            const CCTK_REAL weight) noexcept {
  dst = CarpetX::rk4_advance<phase>(dst, v, old, sum, dt, increment, weight);
}

template <int phase>
void rk4_box(const amrex::Box &box, const amrex::MFIter &mfi,
             amrex::MultiFab &u, const amrex::MultiFab &f,
             amrex::MultiFab &start, amrex::MultiFab &acc,
             const CCTK_REAL dt, const CCTK_REAL increment,
             const CCTK_REAL weight) {
  const auto Y = u.array(mfi);
  const auto F = f.const_array(mfi);
  const auto U = start.array(mfi);
  const auto A = acc.array(mfi);
#if defined(AMREX_USE_GPU) && !defined(CCTK_DEBUG)
  const amrex::Box fab = mfi.fabbox();
  const int nc = u.nComp();
  if (nc >= 8 && fab.numPts() <= INT_MAX / nc &&
      f[mfi].box() == fab && start[mfi].box() == fab && acc[mfi].box() == fab) {
    CCTK_REAL *const dst = Y.dataPtr();
    const CCTK_REAL *const src = F.dataPtr();
    CCTK_REAL *const init = U.dataPtr();
    CCTK_REAL *const sum = A.dataPtr();
    const int sx = fab.length(0), sy = fab.length(1);
    const int i0 = fab.smallEnd(0), j0 = fab.smallEnd(1);
    const int k0 = box.smallEnd(2) - fab.smallEnd(2);
    const int stride = int(fab.numPts());
    amrex::Box launch = box;
    launch.setSmall(2, 0);
    launch.setBig(2, 8 * box.length(2) - 1);
    amrex::ParallelFor(
        launch, [=] AMREX_GPU_DEVICE(int i, int j, int kn) noexcept {
          const int q = i - i0 + sx * (j - j0 + sy * (k0 + (kn >> 3)));
          for (int n = kn & 7; n < nc; n += 8) {
            const int p = q + n * stride;
            rk4_element<phase>(dst[p], src[p], init[p], sum[p],
                               dt, increment, weight);
          }
        });
    return;
  }
#endif
  amrex::ParallelFor(
      box, u.nComp(),
      [Y, F, U, A, dt, increment, weight]
      AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        rk4_element<phase>(Y(i, j, k, n), F(i, j, k, n), U(i, j, k, n),
                           A(i, j, k, n), dt, increment, weight);
      });
}

void scratch_state_t::rk4_update(
    const grid_state_t &state, const grid_state_t &rhs, scratch_state_t &old,
    scratch_state_t &sum, const int s, const CCTK_REAL dt,
    const CCTK_REAL increment, const CCTK_REAL weight, face_exchange_t *early) {
  std::vector<CarpetX::write_t> writes;
  writes.reserve(state.groups.size());
  const bool rotate = early && early->rotate;
  const int phase = rotate && s == 0 ? CarpetX::rk4_saved_base :
                    rotate && s == 1 ? CarpetX::rk4_saved_slope : s;
  for (std::size_t m = 0; m < state.groups.size(); ++m) {
    const auto valid = early ? ~CarpetX::make_valid_coarse_fine()
                             : CarpetX::make_valid_int();
    writes.push_back(CarpetX::write(state.groups[m], current_timelevel, valid,
                                    "ODESolvers::rk4_update"));
    if (rotate) {
      // Save Y0 without copying it. The exchange buffer already contains
      // the correct same-level ghosts; replace just its interior below.
      if (s == 0)
        old.scratch_[m].exchange(writes.back());
      early->buffer.exchange(writes.back());
    }
    amrex::MultiFab &u = writes.back().mfab();
    const amrex::MultiFab &f = CarpetX::data(rhs.groups[m], current_timelevel);
    amrex::MultiFab &start = old.scratch_[m].mfab();
    amrex::MultiFab &acc = sum.scratch_[m].mfab();
    const auto &geom = CarpetX::geometry(state.groups[m].level);
    const auto apply = [&](const amrex::MFIter &mfi, const amrex::Box &b) {
      if (phase == CarpetX::rk4_saved_base)
        rk4_box<CarpetX::rk4_saved_base>(b, mfi, u, f, start, acc, dt, increment, weight);
      else if (phase == CarpetX::rk4_saved_slope)
        rk4_box<CarpetX::rk4_saved_slope>(b, mfi, u, f, start, acc, dt, increment, weight);
      else if (s == 0)
        rk4_box<0>(b, mfi, u, f, start, acc, dt, increment, weight);
      else if (s == 1)
        rk4_box<1>(b, mfi, u, f, start, acc, dt, increment, weight);
      else if (s == 2)
        rk4_box<2>(b, mfi, u, f, start, acc, dt, increment, weight);
      else
        rk4_box<3>(b, mfi, u, f, start, acc, dt, increment, weight);
    };
    const auto info = amrex::MFItInfo().DisableDeviceSync();
    if (early) {
      if (early->project) {
        const int b = early->index;
        early->project(u.boxArray()[b], u[b], f[b], start[b], acc[b],
                       phase, dt, increment, weight);
      } else {
        for (amrex::MFIter mfi(u, info); mfi.isValid(); ++mfi)
          apply(mfi, mfi.validbox());
      }
      if (!rotate)
        early->fill(u);
      continue;
    }
    std::vector<amrex::Box> cores(u.size());
    for (amrex::MFIter mfi(u, info); mfi.isValid(); ++mfi) {
      amrex::Box rest = mfi.validbox();
      const auto core = exchange_core(u, mfi.index(), geom);
      cores[mfi.index()] = core;
      if (!core.ok()) {
        apply(mfi, rest);
        continue;
      }
      shell(rest, core, [&](const amrex::Box &face) { apply(mfi, face); });
    }
    CarpetX::synchronize();
    if (u.nGrowVect().max() > 0)
      u.FillBoundary_nowait(0, u.nComp(), u.nGrowVect(), geom.periodicity());
    for (amrex::MFIter mfi(u, info); mfi.isValid(); ++mfi)
      if (cores[mfi.index()].ok())
        apply(mfi, cores[mfi.index()]);
  }
  // With rotation, poison checking is off, and only the interior is
  // still being written. FillRKBoundary fills disjoint coarse-fine
  // ghosts and waits for all streams before projection or another swap.
  if (!rotate)
    CarpetX::synchronize();
}

void update(const grid_state_t &dst, const CCTK_REAL scale,
            const std::span<const term_t> terms,
            const CarpetX::valid_t leaves_valid) {
  std::vector<CarpetX::write_t> writes;
  std::vector<amrex::MultiFab *> dstmfabs;
  writes.reserve(dst.groups.size());
  dstmfabs.reserve(dst.groups.size());
  for (const CarpetX::group_t &group : dst.groups) {
    writes.push_back(CarpetX::write(group, current_timelevel, leaves_valid,
                                    "ODESolvers::update"));
    dstmfabs.push_back(&writes.back().mfab());
  }
  combine(dstmfabs, scale, terms);
}

} // namespace ODESolvers
