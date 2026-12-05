#include "comm/coarse_fine_placement_inside.hxx"

#include <carpetx.hxx>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <cassert>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <utility>

namespace CarpetX {

namespace {

struct rank_cut_t {
  amrex::BoxArray fine;
  amrex::DistributionMapping owner;
};

rank_cut_t cut_by_child_rank(const amrex::BoxArray &gba,
                             const amrex::DistributionMapping &dm,
                             const amrex::IntVect &nghost,
                             const amrex::Box &domain,
                             const amrex::Periodicity &period) {
  std::map<int, amrex::BoxList> child_boxes_of;
  for (int k = 0; k < int(gba.size()); ++k)
    child_boxes_of.try_emplace(dm[k], gba.ixType())
        .first->second.push_back(gba[k]);
  const amrex::BoxArray level = gba.simplified();
  amrex::BoxList fine(gba.ixType());
  amrex::Vector<int> owner;
  for (const auto &[rank, child_boxes] : child_boxes_of) {
    const amrex::BoxArray mine = amrex::BoxArray(child_boxes).simplified();
    for (int m = 0; m < int(mine.size()); ++m)
      for (const amrex::Box &ghosts_outside_level_and_its_periodic_images :
           level.complementIn(amrex::grow(mine[m], nghost) & domain, period)) {
        fine.push_back(ghosts_outside_level_and_its_periodic_images);
        owner.push_back(rank);
      }
  }
  return {amrex::BoxArray(std::move(fine)),
          amrex::DistributionMapping(std::move(owner))};
}

[[maybe_unused]] bool cut_holds_footprint_outside_periodic_images_of_level(
    const amrex::BoxArray &cut, const amrex::BoxArray &amrex_footprint,
    const amrex::BoxArray &gba, const amrex::Periodicity &period) {
  const amrex::BoxArray level = gba.simplified();
  for (int b = 0; b < int(amrex_footprint.size()); ++b)
    for (const amrex::Box &outside_periodic_images_of_level :
         level.complementIn(amrex_footprint[b], period))
      if (!cut.contains(outside_periodic_images_of_level))
        return false;
  return true;
}

std::shared_ptr<const amrex::MultiFab>
without_data(const amrex::BoxArray &boxes,
             const amrex::DistributionMapping &owner) {
  return std::make_shared<const amrex::MultiFab>(
      boxes, owner, 1, 0, amrex::MFInfo().SetAlloc(false));
}

amrex::BoxArray coarsened(const amrex::BoxArray &fine,
                          const amrex::BoxConverter &coarsener) {
  amrex::BoxList crse(fine.ixType());
  for (int b = 0; b < int(fine.size()); ++b)
    crse.push_back(coarsener.doit(fine[b]));
  return amrex::BoxArray(std::move(crse));
}

} // namespace

const amrex::FabArrayBase::FPinfo &
coarse_fine_fpinfo(const amrex::FabArrayBase &fine,
                   amrex::Interpolater *const interpolator,
                   const amrex::Geometry &fgeom, const amrex::Geometry &cgeom) {
  const amrex::IntVect ratio{2, 2, 2};
  const amrex::EB2::IndexSpace *const index_space = nullptr;
  const amrex::InterpolaterBoxCoarsener &coarsener =
      interpolator->BoxCoarsener(ratio);
  return amrex::FabArrayBase::TheFPinfo(fine, fine, fine.nGrowVect(), coarsener,
                                        fgeom, cgeom, index_space);
}

std::optional<coarse_fine_layout_t> coarse_fine_cuts_t::layout_of(
    const amrex::FabArrayBase::FPinfo &fp, const amrex::BoxArray &gba,
    const amrex::DistributionMapping &dm, const amrex::IntVect &nghost,
    const amrex::Periodicity &period) {
  assert(!fp.ba_crse_patch.empty());
  assert(fp.ba_crse_patch.size() == fp.ba_fine_patch.size());
  assert(
      dynamic_cast<const amrex::FArrayBoxFactory *>(fp.fact_crse_patch.get()));
  assert(
      dynamic_cast<const amrex::FArrayBoxFactory *>(fp.fact_fine_patch.get()));
  assert(fp.ba_fine_patch.ixType() == gba.ixType());
  assert(dm.size() == gba.size());
  assert(fp.m_coarsener);
  assert(fp.m_dstng == nghost);
  const amrex::Box &domain = fp.m_dstdomain;
  auto cut = std::find_if(cuts_.begin(), cuts_.end(), [&](const cut_t &made) {
    return made.gba == gba && made.dm == dm && made.nghost == nghost &&
           made.domain == domain;
  });
  if (cut == cuts_.end()) {
    const rank_cut_t by_rank =
        cut_by_child_rank(gba, dm, nghost, domain, period);
    assert(by_rank.owner.size() == by_rank.fine.size());
    const bool no_coarse_fine_ghosts = by_rank.fine.empty();
    assert(no_coarse_fine_ghosts || fp.ba_fine_patch.contains(by_rank.fine));
    assert(cut_holds_footprint_outside_periodic_images_of_level(
        by_rank.fine, fp.ba_fine_patch, gba, period));
    cuts_.push_back({gba,
                     dm,
                     nghost,
                     domain,
                     by_rank.fine,
                     by_rank.owner,
                     no_coarse_fine_ghosts
                         ? nullptr
                         : without_data(by_rank.fine, by_rank.owner),
                     {}});
    cut = std::prev(cuts_.end());
  }
  if (cut->fine.empty())
    return std::nullopt;
  assert(cut->keeps_fine_caches);
  const amrex::BoxArray made = coarsened(cut->fine, *fp.m_coarsener);
  assert(made.size() == cut->fine.size());
  auto crse =
      std::find_if(cut->crse_handed_out.begin(), cut->crse_handed_out.end(),
                   [&](const cut_t::crse_t &handed_out) {
                     return handed_out.boxes == made;
                   });
  if (crse == cut->crse_handed_out.end()) {
    cut->crse_handed_out.push_back({made, without_data(made, cut->owner)});
    crse = std::prev(cut->crse_handed_out.end());
  }
  return coarse_fine_layout_t{crse->boxes, cut->fine, cut->owner,
                              crse->keeps_caches, cut->keeps_fine_caches};
}

coarse_fine_patches_t::coarse_fine_patches_t(const coarse_fine_layout_t &layout,
                                             const int numvars)
    : crse(layout.crse, layout.owner, numvars, 0),
      fine(layout.fine, layout.owner, numvars, 0) {
  assert(!layout.crse.empty());
}

} // namespace CarpetX
