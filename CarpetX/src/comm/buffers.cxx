#include "comm/buffers.hxx"
#include "comm/buffers_inside.hxx"

#include "comm/integrator_inside.hxx"
#include "comm/prolongate_3d_rf2_inside.hxx"
#include "comm/reflux_inside.hxx"
#include "comm/coarse_fine_placement_inside.hxx"
#include "hierarchy/model.hxx"
#include <carpetx.hxx>

#include <cctk.h>

#include <AMReX_FabArrayBase.H>
#include <AMReX_FluxRegister.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>

#include <array>
#include <cassert>
#include <memory>
#include <optional>
#include <source_location>
#include <utility>

namespace CarpetX {

flux_buffers_t::flux_buffers_t(const amrex::BoxArray &ba,
                               const amrex::DistributionMapping &dm,
                               const amrex::IntVect &ratio,
                               const int fine_level, const int numvars)
    : reg(ba, dm, ratio, fine_level, numvars),
      scratch(ba, dm, ratio, fine_level, numvars) {
  reg.setVal(0);
  scratch.setVal(0);
}

namespace {

void record_coarse_fine_ghosts(group_buffers_t &group,
                               const GHExt::GroupRecord &record,
                               const level_t level, const amrex::BoxArray &ba,
                               const amrex::DistributionMapping &dm,
                               coarse_fine_cuts_t &level_cuts) {
  const GHExt &ext = driver();
  assert(group.amrex_footprint.empty());
  assert(!group.coarse_fine);
  if (level.index() == 0)
    return;
  const amrex::IntVect nghost(record.grid_function().nghostzones);
  if (nghost.max() == 0)
    return;
  const std::array<int, dim> &indextype = record.grid_function().indextype;
  const amrex::BoxArray gba = convert(
      ba, amrex::IndexType(
              indextype[0] ? amrex::IndexType::CELL : amrex::IndexType::NODE,
              indextype[1] ? amrex::IndexType::CELL : amrex::IndexType::NODE,
              indextype[2] ? amrex::IndexType::CELL : amrex::IndexType::NODE));
  const amrex::MultiFab probe(gba, dm, record.numvars, nghost,
                              amrex::MFInfo().SetAlloc(false));
  const amrex::AmrCore &amrcore = ext.patch(level.patch()).amrcore();
  const amrex::FabArrayBase::FPinfo &fp = coarse_fine_fpinfo(
      probe, interpolator_of(record), amrcore.Geom(level.index()),
      amrcore.Geom(level.parent().index()));
  group.amrex_footprint = fp.ba_fine_patch;
  if (fp.ba_crse_patch.empty())
    return;
  group.coarse_fine = level_cuts.layout_of(
      fp, gba, dm, nghost, amrcore.Geom(level.index()).periodicity());
}

std::optional<amrex::MultiFab>
cell_volume_of(const level_t level, const amrex::BoxArray &ba,
               const amrex::DistributionMapping &dm) {
  const GHExt &ext = driver();
  if (!ext.do_reflux)
    return std::nullopt;
  bool any_flux_register = false;
  for (const gi_t gi : index_range<gi_t>(gi_t{0}, gi_t{CCTK_NumGroups()}))
    any_flux_register = any_flux_register || group_has_flux_register(gi);
  if (!any_flux_register)
    return std::nullopt;
  assert(ba.ixType().cellCentered());
  const amrex::Geometry &geom =
      ext.patch(level.patch()).amrcore().Geom(level.index());
  std::optional<amrex::MultiFab> cell_volume(std::in_place);
  geom.GetVolume(*cell_volume, ba, dm, 0);
  return cell_volume;
}
} // namespace

level_buffers_ptr make_level_buffers(const level_t level,
                                     const amrex::BoxArray &ba,
                                     const amrex::DistributionMapping &dm) {
  std::unique_ptr<level_buffers_t> buffers =
      std::make_unique<level_buffers_t>();
  const int numgroups = CCTK_NumGroups();
  buffers->groups.resize(numgroups);
  coarse_fine_cuts_t level_cuts;
  const amrex::MultiFab keeps_fpinfo_cached_between_groups(
      ba, dm, 1, 0, amrex::MFInfo().SetAlloc(false));
  for (const gi_t gi : index_range<gi_t>(gi_t{0}, gi_t{numgroups})) {
    const GHExt::GroupRecord &record = driver().record(gi);
    if (record.kind != group_kind::grid_function)
      continue;
    if (!interpolator_of(record))
      CCTK_VERROR("Group %s has no prolongation operator",
                  record.groupname.c_str());
    group_buffers_t &group = buffers->groups.at(gi.index());
    if (level.index() > 0 && group_has_flux_register(gi))
      group.flux.emplace(std::in_place, ba, dm,
                         driver()
                             .patch(level.patch())
                             .amrcore()
                             .refRatio(level.parent().index()),
                         level.index(), record.numvars);
    record_coarse_fine_ghosts(group, record, level, ba, dm, level_cuts);
    if (group.coarse_fine && driver().use_subcycling && group_is_integrated(gi))
      group.rk.emplace(*group.coarse_fine, record.numvars, registered_stages());
  }
  buffers->cell_volume = cell_volume_of(level, ba, dm);
  return level_buffers_ptr(buffers.release(),
                           [](const level_buffers_t *const p) { delete p; });
}

const level_buffers_t &
buffers_of(const GHExt::PatchData::LevelData &leveldata) {
  assert(leveldata.buffers);
  return *leveldata.buffers;
}

const group_buffers_t &buffers_of(const GHExt::PatchData::LevelData &leveldata,
                                  const gi_t gi,
                                  const std::source_location site) {
  leveldata.group(gi, site);
  return buffers_of(leveldata).groups.at(gi.index());
}

bool amrex_footprint_as_recorded(const group_buffers_t &buffers,
                                 const amrex::FabArrayBase::FPinfo &fp) {
  if (buffers.amrex_footprint.empty())
    return fp.ba_crse_patch.empty() && !buffers.coarse_fine;
  return buffers.amrex_footprint == fp.ba_fine_patch;
}

} // namespace CarpetX
