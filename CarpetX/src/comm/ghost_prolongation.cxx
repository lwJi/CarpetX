#include "comm/ghost_prolongation.hxx"
#include "comm/ghost_prolongation_inside.hxx"

#include "hierarchy/loops.hxx"
#include "hierarchy/model.hxx"
#include "comm/buffers_inside.hxx"
#include "comm/coarse_fine_placement_inside.hxx"
#include "comm/fillpatch_inside.hxx"
#include "comm/integrator_inside.hxx"
#include "comm/outer_boundary_inside.hxx"
#include "comm/prolongate_3d_rf2_inside.hxx"
#include "comm/substeps.hxx"
#include "comm/group_selection_inside.hxx"
#include "comm/level_runs_inside.hxx"
#include "comm/timelevels.hxx"
#include "util/task_manager.hxx"
#include <carpetx.hxx>
#include "hierarchy/scopes.hxx"

#include <cctk.h>
#include <cctk_Parameters.h>

#include <AMReX_AmrCore.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <cassert>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace CarpetX {

void error_if_parent_invalid(const GHExt::PatchData::LevelData &leveldata,
                             const gi_t gi, const tl_t tl,
                             const char *const label) {
  const auto &restrict coarseleveldata =
      driver().level(leveldata.level.parent());
  const auto &restrict coarsegroupdata = coarseleveldata.group(gi);
  const std::optional<int> recovered = driver().run_clock().recovered_iteration;
  const bool recovering =
      recovered && coarseleveldata.last_finalized_iteration() <= *recovered;

  const std::function<std::string()> hint = [&coarsegroupdata, tl,
                                             recovering]() -> std::string {
    if (coarsegroupdata.record.do_checkpoint)
      return "";
    if (tl > tl_t{0})
      return "  Group " + coarsegroupdata.record.groupname +
             " is not checkpointed, so a recovery, or a regrid that remakes "
             "its level, can lose its past timelevels, which no routine can "
             "recompute.\n"
             "  Past timelevels read by another level must be checkpointed.\n";
    if (recovering)
      return "  This run was recovered and group " +
             coarsegroupdata.record.groupname +
             " is not checkpointed.\n"
             "  Groups read by another level must be checkpointed or "
             "recomputed in CCTK_POST_RECOVER_VARIABLES.\n";
    return "";
  };
  require(window_t::one_level(coarseleveldata.level),
          {.gi = gi,
           .tl = tl,
           .where = make_valid_int(),
           .event = label,
           .hint = hint});
}

void prolongate_from_parent(task_manager &tasks2,
                            const GHExt::PatchData::LevelData &leveldata,
                            const gi_t gi, const tl_t tl, amrex::MultiFab &mfab,
                            const bool do_sync,
                            const amrex::MultiFab *const cmfab_old,
                            const CCTK_REAL w_new) {
  const GHExt &ext = driver();
  const level_t level = leveldata.level;
  assert(level.index() > 0);
  const auto &groupdata = leveldata.group(gi);
  const auto &coarsegroupdata = ext.level(level.parent()).group(gi);
  assert(coarsegroupdata.record.numvars == groupdata.record.numvars);
  const amrex::AmrCore &amrcore = ext.patch(level.patch()).amrcore();
  const amrex::Geometry &fgeom = amrcore.Geom(level.index());
  const amrex::Geometry &cgeom = amrcore.Geom(level.parent().index());

  if (mfab.nGrowVect().max() == 0)
    return;

  const std::optional<coarse_fine_buffers_t> &coarse_fine =
      buffers_of(leveldata, gi).coarse_fine;
  assert(layout_matches_footprint(
      coarse_fine, coarse_fine_fpinfo(mfab, interpolator_of(groupdata.record),
                                      fgeom, cgeom)));
  if (!coarse_fine) {
    if (do_sync)
      FillPatch_Sync(tasks2, mfab, fgeom);
    return;
  }

  const coarse_fine_layout_t &layout = coarse_fine->layout;
  const int ncomps = mfab.nComp();
  const bool blend = cmfab_old && w_new != CCTK_REAL(1);
  std::shared_ptr<coarse_fine_patches_t> patches =
      std::make_shared<coarse_fine_patches_t>(layout, ncomps);
  std::shared_ptr<amrex::MultiFab> crse_patch_old =
      blend ? std::make_shared<amrex::MultiFab>(layout.crse, layout.owner,
                                                ncomps, 0)
            : nullptr;

  FillPatch_Prolongate(tasks2, groupdata, coarsegroupdata, mfab,
                       coarsegroupdata.timelevel(tl).mfab(), patches->crse,
                       patches->fine, crse_patch_old.get(), fgeom, cgeom,
                       do_sync, cmfab_old, w_new);
  tasks2.submit_serially(
      [patches = std::move(patches),
       crse_patch_old = std::move(crse_patch_old)]() mutable {
        patches.reset();
        crse_patch_old.reset();
      });
}

static std::vector<gi_t> reprolongate_groups() {
  const GHExt &ext = driver();
  std::vector<gi_t> groups;
  groups.reserve(CCTK_NumGroups());
  for (const auto &group : ext.records(group_kind::grid_function))
    if (group.do_restrict ||
        (ext.use_subcycling && group_is_integrated(group.groupindex)))
      groups.push_back(group.groupindex);
  return groups;
}

static std::vector<level_run_t> ProlongateGhosts_impl(
    const window_t window, const std::span<const gi_t> groups0,
    const bool prolongate_on_same_iteration, const timelevels_t tls) {
  DECLARE_CCTK_PARAMETERS;

  const GHExt &ext = driver();

  error_if_sync_nested();

  static Timer timer("ProlongateGhosts");
  Interval interval(timer);

  const char *const label = "ProlongateGhosts";
  const std::string prolongation_label =
      std::string(label) + " on coarse level before prolongation";

  sync_log_groups(label, groups0);

  std::vector<gi_t> groups = sync_filter_groups(groups0);

  const auto prolongates_into =
      [&ext, prolongate_on_same_iteration](
          const GHExt::PatchData::LevelData &leveldata) {
        if (leveldata.level.index() == 0)
          return false;
        if (ext.use_subcycling && prolongate_on_same_iteration)
          return aligned_with_parent(leveldata.level);
        return true;
      };
  const std::vector<level_run_t> runs = split_levels(window, prolongates_into);
  write_scopes_t scopes;
  for (const gi_t gi : groups) {
    const tl_range fill_tls = tls.range(ext.record(gi));
    for (const level_run_t &run : runs) {
      if (!run.value)
        continue;
      for (const tl_t tl : fill_tls) {
        scopes.open(run.levels, {.gi = gi,
                                 .tl = tl,
                                 .fills = make_valid_coarse_fine(),
                                 .keeps = make_valid_all(),
                                 .event = label});
      }
    }
  }

  task_manager tasks1;
  task_manager tasks2;

  for (const gi_t gi : groups) {
    loop_serially(window, [&](auto &restrict leveldata) {
      auto &restrict groupdata = leveldata.group(gi);

      const tl_range fill_tls = tls.range(groupdata.record);

      if (!prolongates_into(leveldata))
        return;

      for (const tl_t tl : fill_tls) {
        error_if_parent_invalid(leveldata, gi, tl, prolongation_label.c_str());
        tasks1.submit_serially([&tasks2, &leveldata, &scopes, gi, tl]() {
          prolongate_from_parent(tasks2, leveldata, gi, tl,
                                 scopes.mfab(leveldata.level, gi, tl), false);
        });
      }
    });
  }

  tasks1.run_tasks_serially();
  synchronize();
  tasks2.run_tasks_serially();
  synchronize();

  scopes.close();
  return runs;
}

void ProlongateGhosts(const window_t window,
                      const std::span<const gi_t> groups0,
                      const timelevels_t tls) {
  ProlongateGhosts_impl(window, groups0, false, tls);
}

void ProlongateAligned(const window_t window,
                       const std::span<const gi_t> groups0,
                       const timelevels_t tls) {
  ProlongateGhosts_impl(window, groups0, true, tls);
}

void ProlongateAfterRestriction(const window_t window) {
  const std::vector<gi_t> groups = sync_filter_groups(reprolongate_groups());
  const timelevels_t tls = timelevels_t::all_but_oldest();
  const std::vector<level_run_t> runs =
      ProlongateGhosts_impl(window, groups, true, tls);
  for (const level_run_t &run : runs)
    if (run.value)
      fill_outer_boundary(run.levels, groups, tls,
                          "ProlongateAfterRestriction applies the boundary "
                          "condition after the prolongation and reads the "
                          "interior and both ghost regions");
}

} // namespace CarpetX
