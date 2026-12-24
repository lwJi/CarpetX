#include "comm/fillpatch.hxx"
#include "comm/fillpatch_inside.hxx"
#include "comm/boundary_conditions_inside.hxx"
#include "comm/prolongate_3d_rf2_inside.hxx"

#include <cctk.h>
#include <cctk_Parameters.h>

#include <cassert>
#include <memory>
#include <utility>
#include <vector>

#include <AMReX_BCRec.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_MultiFabUtil.H>

namespace CarpetX {

using namespace amrex;
using namespace amrex::detail;

// The code in this file is written in a "coroutine style"
// <https://en.wikipedia.org/wiki/Coroutine>. That is, each function
// returns another function that describes what to do next. This
// allows the caller to interleave many function calls, for example to
// schedule many calls to `MPI_Irecv` and `MPI_Isend` simultaneously.
//
// This programming style is obviously quite tedious. C++20 will have
// special support for this via `co_yield` etc.
// <https://en.cppreference.com/w/cpp/coroutine>, and the functions in
// this file will then look like normal functions.
//
// Coroutines were popularized in the "Modula" language in the 1980s.
// Welcome to the future, C++, you're only 40 years behind.

namespace {
Vector<BCRec>
bcrecs_of(const GHExt::PatchData::LevelData::GroupData &groupdata) {
  const GHExt::PatchData &patchdata = driver().patch(groupdata.level.patch());
  BCRec bcrec;
  for (int f = 0; f < 2; ++f) {
    for (int d = 0; d < dim; ++d) {
      const auto bc = patchdata.symmetries[f][d] == symmetry_t::periodic
                          ? BCType::int_dir
                          : BCType::ext_dir;
      if (f == 0)
        bcrec.setLo(d, bc);
      else
        bcrec.setHi(d, bc);
    }
  }
  return Vector<BCRec>(groupdata.record.numvars, bcrec);
}

#if defined(AMREX_USE_GPU) && !defined(CCTK_DEBUG)
// Decide from replicated metadata: all ranks must agree whether to
// allocate the fine patch MultiFab. With a single destination per rank
// each local band can be interpolated directly into that fab's ghosts.
bool prolongate_direct(const GHExt::PatchData::LevelData::GroupData &groupdata,
                       MultiFab &mfab, MultiFab &crse_patch,
                       const BoxArray &boxes, const DistributionMapping &owners,
                       const Geometry &fgeom, const Geometry &cgeom) {
  DECLARE_CCTK_PARAMETERS;
  Interpolater *const mapper = interpolator_of(groupdata.record);
  const int nranks = ParallelDescriptor::NProcs();
  if (!probe_prolongate_direct || int(mfab.size()) != nranks ||
      mapper != prolongate_ddf_3d_rf2.at(5)[0] ||
      !convert(cgeom.Domain(), mfab.ixType())
           .contains(crse_patch.boxArray().minimalBox()))
    return false;
  std::vector<bool> used(nranks, false);
  for (int b = 0; b < nranks; ++b) {
    const int owner = mfab.DistributionMap()[b];
    if (owner < 0 || owner >= nranks || used[owner])
      return false;
    used[owner] = true;
  }
  const int rank = ParallelDescriptor::MyProc();
  const auto bcrecs = bcrecs_of(groupdata);
  for (MFIter mfi(mfab); mfi.isValid(); ++mfi)
    for (const auto &[b, region] : boxes.intersections(mfi.fabbox())) {
      if (owners[b] != rank)
        continue;
      if (!prolongate_spatial_vc5(crse_patch[b], mfab[mfi], region))
        mapper->interp(crse_patch[b], 0, mfab[mfi], 0, mfab.nComp(), region,
                       IntVect{2, 2, 2}, cgeom, fgeom, bcrecs, 0, 0,
                       RunOn::Device);
    }
  return true;
}
#endif
} // namespace

void FillPatch_Sync(task_manager &tasks2, MultiFab &mfab,
                    const Geometry &geom) {
  mfab.FillBoundary_nowait(0, mfab.nComp(), mfab.nGrowVect(),
                           geom.periodicity());
  tasks2.submit_serially([&mfab]() { mfab.FillBoundary_finish(); });
}

void FillPatch_Prolongate(
    task_manager &tasks2,
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GHExt::PatchData::LevelData::GroupData &coarsegroupdata,
    MultiFab &mfab, const MultiFab &cmfab, const coarse_fine_layout_t &layout,
    const Geometry &fgeom, const Geometry &cgeom, const bool do_sync,
    const MultiFab *const cmfab_old, const CCTK_REAL w_new) {
  assert(mfab.nGrowVect().max() > 0);

  // Time-blend: when an old coarse snapshot is provided and the weight is not
  // unity, the coarse patch is filled as w_new*cmfab + (1-w_new)*cmfab_old
  // before the spatial interpolation.
  const bool do_blend = cmfab_old && w_new != CCTK_REAL(1);

  const int ncomps = mfab.nComp();
  assert(!layout.crse.empty());
  assert(layout.keeps_crse_caches && layout.keeps_fine_caches);
  std::shared_ptr<MultiFab> crse_patch_ptr =
      std::make_shared<MultiFab>(layout.crse, layout.owner, ncomps, 0);
  std::shared_ptr<MultiFab> crse_patch_old =
      do_blend
          ? std::make_shared<MultiFab>(layout.crse, layout.owner, ncomps, 0)
          : nullptr;
  MultiFab &crse_patch = *crse_patch_ptr;

  // Same-level ghost exchange (only when do_sync)
  if (do_sync)
    mfab.FillBoundary_nowait(0, mfab.nComp(), mfab.nGrowVect(),
                             fgeom.periodicity());

  mf_set_domain_bndry(crse_patch, cgeom);

  crse_patch.ParallelCopy_nowait(cmfab, 0, 0, ncomps, IntVect{0},
                                 crse_patch.nGrowVect(), cgeom.periodicity());

  if (do_blend) {
    mf_set_domain_bndry(*crse_patch_old, cgeom);
    crse_patch_old->ParallelCopy_nowait(*cmfab_old, 0, 0, ncomps, IntVect{0},
                                        crse_patch_old->nGrowVect(),
                                        cgeom.periodicity());
  }

  tasks2.submit_serially([&groupdata, &coarsegroupdata, &mfab, &cgeom, &fgeom,
                          fine_boxes = layout.fine, owner = layout.owner,
                          crse_patch_ptr, crse_patch_old, w_new,
                          do_sync]() mutable {
    const int ncomps = mfab.nComp();
    MultiFab &crse_patch = *crse_patch_ptr;

    // Finish same-level sync (only when do_sync)
    if (do_sync)
      mfab.FillBoundary_finish();

    crse_patch.ParallelCopy_finish();

    if (crse_patch_old) {
      crse_patch_old->ParallelCopy_finish();
      const CCTK_REAL w_old = CCTK_REAL(1) - w_new;
      MultiFab::LinComb(crse_patch, w_new, crse_patch, 0, w_old,
                        *crse_patch_old, 0, 0, ncomps, IntVect{0});
      crse_patch_old.reset();
    }

#if defined(AMREX_USE_GPU) && !defined(CCTK_DEBUG)
    if (prolongate_direct(groupdata, mfab, crse_patch, fine_boxes, owner,
                          fgeom, cgeom)) {
      crse_patch_ptr.reset();
      return;
    }
#endif
    MultiFab fine_patch(fine_boxes, owner, ncomps, 0);
    Prolongate_WithinRank(groupdata, coarsegroupdata, mfab, crse_patch,
                          fine_patch, fgeom, cgeom);
    crse_patch_ptr.reset();
  });
}

namespace {
void interpolate_to_fine_patch(
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GHExt::PatchData::LevelData::GroupData &coarsegroupdata,
    const MultiFab &mfab, MultiFab &crse_patch, MultiFab &fine_patch,
    const Geometry &fgeom, const Geometry &cgeom) {
  Interpolater *const mapper = interpolator_of(groupdata.record);
  const Vector<BCRec> bcrecs = bcrecs_of(groupdata);

  const IntVect &nghosts = mfab.nGrowVect();
  const int ncomps = mfab.nComp();
  const IntVect ratio{2, 2, 2};
  assert(crse_patch.nComp() == ncomps);
  assert(fine_patch.nComp() == ncomps);
  // `FillPatchInterp` walks the fine buffer and indexes the coarse buffer box
  // by box
  assert(crse_patch.DistributionMap() == fine_patch.DistributionMap());
  assert(crse_patch.size() == fine_patch.size());

  apply_boundary_conditions(coarsegroupdata, crse_patch);

  // Interpolate coarse buffer into fine buffer (in space, local)
  FillPatchInterp(fine_patch, 0, crse_patch, 0, ncomps,
                  IntVect{0} /* don't add any new ghosts */, cgeom, fgeom,
                  grow(convert(fgeom.Domain(), mfab.ixType()), nghosts), ratio,
                  mapper, bcrecs, 0);
}

void copy_within_rank(MultiFab &mfab, const MultiFab &fine_patch) {
  const BoxArray &fine_patch_boxes = fine_patch.boxArray();
  const DistributionMapping &owner = fine_patch.DistributionMap();
  const int this_rank = ParallelDescriptor::MyProc();
  const int ncomps = mfab.nComp();
  for (MFIter mfi(mfab); mfi.isValid(); ++mfi) {
    const Array4<CCTK_REAL> child = mfab.array(mfi);
    for (const auto &[b, ghosts] :
         fine_patch_boxes.intersections(mfi.fabbox())) {
      if (owner[b] != this_rank)
        continue;
      const Array4<const CCTK_REAL> band = fine_patch.const_array(b);
      ParallelFor(ghosts, ncomps,
                  [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                    child(i, j, k, n) = band(i, j, k, n);
                  });
    }
  }
}
} // namespace

void Prolongate_WithinRank(
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GHExt::PatchData::LevelData::GroupData &coarsegroupdata,
    MultiFab &mfab, MultiFab &crse_patch, MultiFab &fine_patch,
    const Geometry &fgeom, const Geometry &cgeom) {
#if defined(AMREX_USE_GPU) && !defined(CCTK_DEBUG)
  if (prolongate_direct(groupdata, mfab, crse_patch, fine_patch.boxArray(),
                        fine_patch.DistributionMap(), fgeom, cgeom))
    return;
#endif
  interpolate_to_fine_patch(groupdata, coarsegroupdata, mfab, crse_patch,
                            fine_patch, fgeom, cgeom);
  copy_within_rank(mfab, fine_patch);
}

void FillPatch_NewLevel(
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GHExt::PatchData::LevelData::GroupData &coarsegroupdata,
    MultiFab &mfab, const MultiFab &cmfab, const Geometry &cgeom,
    const Geometry &fgeom) {
  Interpolater *const mapper = interpolator_of(groupdata.record);
  const Vector<BCRec> bcrecs = bcrecs_of(groupdata);

  const int ncomps = mfab.nComp();
  const IntVect ratio{2, 2, 2};
  const IntVect &nghosts = mfab.nGrowVect();

  const InterpolaterBoxCoarsener &coarsener = mapper->BoxCoarsener(ratio);

  const BoxArray &ba = mfab.boxArray();
  const DistributionMapping &dm = mfab.DistributionMap();

  const IndexType &ixtype = ba.ixType();
  assert(ixtype == cmfab.boxArray().ixType());

  // Suffix `_g` is for "with ghosts added"
  Box fdomain_g(amrex::convert(fgeom.Domain(), mfab.ixType()));
  for (int d = 0; d < dim; ++d)
    if (fgeom.isPeriodic(d))
      fdomain_g.grow(d, nghosts[d]);

  const int nboxes = ba.size();
  BoxArray cba_g(nboxes);
  for (int i = 0; i < nboxes; ++i) {
    Box box = amrex::convert(amrex::grow(ba[i], nghosts), ixtype);
    box &= fdomain_g;
    cba_g.set(i, coarsener.doit(box));
  }
  MultiFab cmfab_g(cba_g, dm, ncomps, 0);
  mf_set_domain_bndry(cmfab_g, cgeom);

  cmfab_g.ParallelCopy(cmfab, 0, 0, ncomps, cgeom.periodicity());

  apply_boundary_conditions(coarsegroupdata, cmfab_g);

  FillPatchInterp(mfab, 0, cmfab_g, 0, ncomps, nghosts, cgeom, fgeom, fdomain_g,
                  ratio, mapper, bcrecs, 0);

  apply_boundary_conditions(groupdata, mfab);
}

void FillPatch_RemakeLevel(
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GHExt::PatchData::LevelData::GroupData &coarsegroupdata,
    MultiFab &mfab, const MultiFab &cmfab, const MultiFab &fmfab,
    const Geometry &cgeom, const Geometry &fgeom) {
  Interpolater *const mapper = interpolator_of(groupdata.record);
  const Vector<BCRec> bcrecs = bcrecs_of(groupdata);

  const int ncomps = mfab.nComp();
  const IntVect ratio{2, 2, 2};
  const IntVect &nghosts = mfab.nGrowVect();
  const EB2::IndexSpace *const index_space = nullptr;

  const InterpolaterBoxCoarsener &coarsener = mapper->BoxCoarsener(ratio);

  const FabArrayBase::FPinfo &fpc = FabArrayBase::TheFPinfo(
      fmfab, mfab, nghosts, coarsener, fgeom, cgeom, index_space);

  if (!fpc.ba_crse_patch.empty()) {
    MultiFab mfab_crse_patch = make_mf_crse_patch<MultiFab>(fpc, ncomps);
    mf_set_domain_bndry(mfab_crse_patch, cgeom);

    mfab_crse_patch.ParallelCopy(
        cmfab, 0, 0, ncomps, IntVect{0} /* don't use coarse ghosts */,
        mfab_crse_patch.nGrowVect(), cgeom.periodicity());
    apply_boundary_conditions(coarsegroupdata, mfab_crse_patch);

    MultiFab mfab_fine_patch = make_mf_fine_patch<MultiFab>(fpc, ncomps);

    // In space, local
    FillPatchInterp(mfab_fine_patch, 0, mfab_crse_patch, 0, ncomps,
                    IntVect{0} /* don't add any new ghosts */, cgeom, fgeom,
                    grow(convert(fgeom.Domain(), mfab.ixType()), nghosts),
                    ratio, mapper, bcrecs, 0);

    mfab.ParallelCopy_nowait(
        mfab_fine_patch, 0, 0, ncomps,
        IntVect{0} /* don't use any ghosts from the buffer */, nghosts);
    mfab.ParallelCopy_finish();
  }

  mfab.ParallelCopy(fmfab, 0, 0, ncomps, IntVect{0} /* don't use old ghosts */,
                    nghosts, fgeom.periodicity());
  apply_boundary_conditions(groupdata, mfab);
}

} // namespace CarpetX
