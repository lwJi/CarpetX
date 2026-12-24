#include "hierarchy/loops.hxx"
#include "config/stages.hxx"
#include "hierarchy/model.hxx"
#include "comm/fillpatch_inside.hxx"
#include "comm/ghost_prolongation_inside.hxx"
#include "comm/integrator_inside.hxx"
#include "comm/outer_boundary_inside.hxx"
#include "comm/restrict_inside.hxx"
#include "comm/substeps_inside.hxx"
#include "comm/sync.hxx"
#include "comm/group_selection_inside.hxx"
#include "comm/level_runs_inside.hxx"
#include "comm/timelevels.hxx"
#include "util/refuse.hxx"
#include "util/task_manager.hxx"
#include <carpetx.hxx>
#include "hierarchy/scopes.hxx"

#include <cctk.h>
#include <cctk_Parameters.h>

#include <algorithm>
#include <cassert>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace CarpetX {

static std::vector<gi_t> sync_restrict_groups(const std::vector<gi_t> &groups) {
  std::vector<gi_t> restrict_groups;
  restrict_groups.reserve(groups.size());
  for (const gi_t gi : groups)
    if (driver().record(gi).restrict_on_sync)
      restrict_groups.push_back(gi);
  return restrict_groups;
}

// =======================================================================
// Sync entry points
// =======================================================================

static void SyncGroupsLockstep(const window_t window,
                               const std::span<const gi_t> groups0,
                               const requested_sync_t &) {
  DECLARE_CCTK_PARAMETERS;

  const GHExt &ext = driver();

  error_if_sync_nested();

  const char *const label = "SyncGroupsLockstep";
  const std::string sync_label = std::string(label) + " before syncing";
  const std::string prolongation_label =
      std::string(label) + " on coarse level before prolongation";
  const std::string boundary_label =
      std::string(label) + " applies the boundary condition after the ghost "
                           "fill and reads the interior and both ghost regions";

  sync_log_groups(label, groups0);

  std::vector<gi_t> groups = sync_filter_groups(groups0);

  if (CCTK_EQUALS(presync_mode, "presync-only")) {
    loop_serially(window, [&](auto &restrict leveldata) {
      std::vector<gi_t> new_groups;
      for (const gi_t gi : groups) {
        auto &restrict groupdata = leveldata.group(gi);
        bool need_sync = false;
        for (const tl_t tl : groupdata.record.timelevels()) {
          if (need_sync)
            break;
          for (const vi_t vi : groupdata.record.variables()) {
            if (need_sync)
              break;
            const valid_t have = groupdata.timelevel(tl).valid(vi);
            if ((~have & (make_valid_ghosts() | make_valid_outer()))
                    .valid_any()) {
              need_sync = true;
            }
          }
        }
        if (need_sync) {
          new_groups.push_back(gi);
        }
      }
      groups = new_groups;
    });
    if (groups.size() == 0) {
      return;
    }
  }

  if (restrict_during_sync) {
    const std::vector<gi_t> restrict_groups = sync_restrict_groups(groups);
    loop_fine_to_coarse(
        window, [&](const GHExt::PatchData::LevelData &leveldata) {
          assert(do_restrict || !leveldata.level.child());
          restrict_level(leveldata.level, restrict_groups, make_valid_int());
        });
  }

  write_scopes_t scopes;
  for (const gi_t gi : groups) {
    const tl_range sync_tls =
        timelevels_t::all_but_oldest().range(ext.record(gi));
    for (const tl_t tl : sync_tls) {
      require(
          window,
          {.gi = gi, .tl = tl, .where = make_valid_int(), .event = sync_label});
      scopes.open(window, {.gi = gi,
                           .tl = tl,
                           .fills = make_valid_ghosts(),
                           .keeps = make_valid_int() | make_valid_outer(),
                           .event = label});
    }
  }

  task_manager tasks1;
  task_manager tasks2;

  for (const gi_t gi : groups) {
    loop_serially(window, [&](auto &restrict leveldata) {
      auto &restrict groupdata = leveldata.group(gi);

      const tl_range sync_tls =
          timelevels_t::all_but_oldest().range(groupdata.record);

      if (leveldata.level.index() == 0) {

        for (const tl_t tl : sync_tls) {
          tasks1.submit_serially(
              [&tasks2, &leveldata, &scopes, gi, tl, &ext]() {
                FillPatch_Sync(tasks2, scopes.mfab(leveldata.level, gi, tl),
                               ext.patch(leveldata.level.patch())
                                   .amrcore()
                                   .Geom(leveldata.level.index()));
              });
        }

      } else {

        for (const tl_t tl : sync_tls) {
          error_if_parent_invalid(leveldata, gi, tl,
                                  prolongation_label.c_str());
          tasks1.submit_serially([&tasks2, &leveldata, &scopes, gi, tl]() {
            prolongate_from_parent(tasks2, leveldata, gi, tl,
                                   scopes.mfab(leveldata.level, gi, tl), true);
          });
        }
      }
    });
  }

  tasks1.run_tasks_serially();
  synchronize();
  tasks2.run_tasks_serially();
  synchronize();

  scopes.close();
  fill_outer_boundary(window, groups, timelevels_t::all_but_oldest(),
                      boundary_label.c_str());
}

thread_local bool in_postrestrict = false;

// Restriction writes the interior of every level except the finest.
// Aligned prolongation has refreshed only the coarse-fine ghosts there.
// Use replicated geometry and validity, so all ranks make the same cut.
static bool finest_halos_ready(const window_t window, const gi_t gi) {
  if (driver().num_patches() != 1 ||
      window.level_bounds().max - window.level_bounds().min < 2)
    return false;
  const level_t level = window.finest();
  const auto &ld = driver().level(level);
  if (level.child() || !integrator_owns_coarse_fine_ghosts(ld, gi))
    return false;
  const auto &g = ld.group(gi);
  if (g.num_timelevels() != 1)
    return false;
  const auto &tl = g.timelevel(tl_t{0});
  for (const vi_t vi : g.record.variables())
    if (!tl.valid(vi).valid_all())
      return false;
  const auto &mf = tl.mfab();
  const auto &geom = driver().patch(level.patch()).amrcore().Geom(level.index());
  return amrex::convert(geom.Domain(), mf.ixType())
      .contains(amrex::grow(mf.boxArray().minimalBox(), mf.nGrowVect()));
}

static void SyncGroupsSubcycling(window_t window,
                                 const std::span<const gi_t> groups0,
                                 const requested_sync_t &) {
  DECLARE_CCTK_PARAMETERS;

  const GHExt &ext = driver();

  error_if_sync_nested();

  const char *const label = "SyncGroupsSubcycling";
  const std::string sync_label = std::string(label) + " before syncing";
  const std::string prolongation_label =
      std::string(label) + " on coarse level before prolongation";
  const std::string boundary_label =
      std::string(label) + " applies the boundary condition after the ghost "
                           "fill and reads the interior and both ghost regions";

  sync_log_groups(label, groups0);

  std::vector<gi_t> groups = sync_filter_groups(groups0);

  // An integrator can finish the last same-level exchange along with
  // dense output. Only elide an entire SYNC within the stage traversal.
  if (probe_drop_stage_sync && ext.shown_stage() &&
      window.level_bounds().min > 0) {
    std::erase_if(groups, [&](const gi_t gi) {
      if (!group_is_integrated(gi))
        return false;
      bool ready = true;
      loop_serially(window, [&](const auto &leveldata) {
        const auto &g = leveldata.group(gi);
        for (const tl_t tl : timelevels_t::all_but_oldest().range(g.record))
          for (const vi_t vi : g.record.variables())
            ready &= g.timelevel(tl).valid(vi).valid_all();
      });
      return ready;
    });
    if (groups.empty())
      return;
  }

  if (reuse_finest_halos && in_postrestrict && groups.size() == 1 &&
      finest_halos_ready(window, groups.front()))
    window = window.narrow(window.level_bounds().min, window.level_bounds().max - 1);

  write_scopes_t scopes;
  for (const gi_t gi : groups) {
    const tl_range sync_tls =
        timelevels_t::all_but_oldest().range(ext.record(gi));
    const std::vector<level_run_t> runs = split_levels(
        window, [gi](const GHExt::PatchData::LevelData &leveldata) {
          return integrator_owns_coarse_fine_ghosts(leveldata, gi);
        });
    for (const level_run_t &run : runs) {
      const valid_t fills =
          run.value ? make_valid_same_level() : make_valid_ghosts();
      const valid_t keeps = run.value ? ~make_valid_same_level()
                                      : make_valid_int() | make_valid_outer();
      for (const tl_t tl : sync_tls) {
        scopes.open(run.levels, {.gi = gi,
                                 .tl = tl,
                                 .fills = fills,
                                 .keeps = keeps,
                                 .event = label});
      }
    }
  }

  task_manager tasks1;
  task_manager tasks2;

  for (const gi_t gi : groups) {
    loop_serially(window, [&](auto &restrict leveldata) {
      auto &restrict groupdata = leveldata.group(gi);

      const tl_range sync_tls =
          timelevels_t::all_but_oldest().range(groupdata.record);

      if (leveldata.level.index() == 0) {
        for (const tl_t tl : sync_tls) {
          require(window_t::one_level(leveldata.level),
                  {.gi = gi,
                   .tl = tl,
                   .where = make_valid_int(),
                   .event = sync_label});
          tasks1.submit_serially(
              [&tasks2, &leveldata, &scopes, gi, tl, &ext]() {
                FillPatch_Sync(tasks2, scopes.mfab(leveldata.level, gi, tl),
                               ext.patch(leveldata.level.patch())
                                   .amrcore()
                                   .Geom(leveldata.level.index()));
              });
        }

      } else {

        const auto &restrict coarseleveldata =
            ext.level(leveldata.level.parent());
        auto &restrict coarsegroupdata = coarseleveldata.group(gi);
        assert(coarsegroupdata.record.numvars == groupdata.record.numvars);

        const bool integrated_subiter =
            integrator_owns_coarse_fine_ghosts(leveldata, gi);

        if (integrated_subiter) {
          for (const tl_t tl : sync_tls) {
            require(window_t::one_level(leveldata.level),
                    {.gi = gi,
                     .tl = tl,
                     .where = make_valid_int(),
                     .event = sync_label});
            tasks1.submit_serially(
                [&tasks2, &leveldata, &scopes, gi, tl, &ext]() {
                  FillPatch_Sync(tasks2, scopes.mfab(leveldata.level, gi, tl),
                                 ext.patch(leveldata.level.patch())
                                     .amrcore()
                                     .Geom(leveldata.level.index()));
                });
          }
        } else {
          const substep_t substep = substep_of_parent_step(leveldata.level);
          const bool blend =
              !substep.aligned() && coarsegroupdata.num_timelevels() >= 2;
          const CCTK_REAL w_new = CCTK_REAL(substep.end);

          for (const tl_t tl : sync_tls) {
            const bool do_blend = blend && tl == tl_t{0};
            require(window_t::one_level(leveldata.level),
                    {.gi = gi,
                     .tl = tl,
                     .where = make_valid_int(),
                     .event = sync_label});
            error_if_parent_invalid(leveldata, gi, tl,
                                    prolongation_label.c_str());
            if (do_blend)
              error_if_parent_invalid(leveldata, gi, tl_t{1},
                                      prolongation_label.c_str());
            const amrex::MultiFab *const cmfab_old =
                do_blend ? &coarsegroupdata.timelevel(tl_t{1}).mfab() : nullptr;
            const CCTK_REAL tl_w_new = do_blend ? w_new : CCTK_REAL(1);
            tasks1.submit_serially(
                [&tasks2, &leveldata, &scopes, gi, tl, cmfab_old, tl_w_new]() {
                  prolongate_from_parent(tasks2, leveldata, gi, tl,
                                         scopes.mfab(leveldata.level, gi, tl),
                                         true, cmfab_old, tl_w_new);
                });
          }
        }
      }
    });
  }

  tasks1.run_tasks_serially();
  synchronize();
  tasks2.run_tasks_serially();
  synchronize();

  scopes.close();
  fill_outer_boundary(window, groups, timelevels_t::all_but_oldest(),
                      boundary_label.c_str());
}

void SyncGroups(const window_t window, const std::span<const gi_t> groups,
                const requested_sync_t &requested) {
  static Timer timer("Sync");
  Interval interval(timer);

  if (driver().use_subcycling)
    SyncGroupsSubcycling(window, groups, requested);
  else
    SyncGroupsLockstep(window, groups, requested);
}

void SyncGhostsOnly(const window_t window, const std::span<const gi_t> groups0,
                    const timelevels_t tls, const public_ghost_only_t &) {
  DECLARE_CCTK_PARAMETERS;

  const GHExt &ext = driver();

  error_if_sync_nested();

  static Timer timer("SyncGhostsOnly");
  Interval interval(timer);

  const char *const label = "SyncGhostsOnly";
  const std::string sync_label = std::string(label) + " before syncing";

  sync_log_groups(label, groups0);

  std::vector<gi_t> groups = sync_filter_groups(groups0);

  write_scopes_t scopes;
  for (const gi_t gi : groups) {
    for (const tl_t tl : tls.range(ext.record(gi))) {
      require(
          window,
          {.gi = gi, .tl = tl, .where = make_valid_int(), .event = sync_label});
      scopes.open(window, {.gi = gi,
                           .tl = tl,
                           .fills = make_valid_same_level(),
                           .keeps = ~make_valid_same_level(),
                           .event = label});
    }
  }

  task_manager tasks1;
  task_manager tasks2;

  for (const gi_t gi : groups) {
    loop_serially(window, [&](auto &restrict leveldata) {
      auto &restrict groupdata = leveldata.group(gi);

      for (const tl_t tl : tls.range(groupdata.record)) {
        tasks1.submit_serially([&tasks2, &leveldata, &scopes, gi, tl, &ext]() {
          FillPatch_Sync(tasks2, scopes.mfab(leveldata.level, gi, tl),
                         ext.patch(leveldata.level.patch())
                             .amrcore()
                             .Geom(leveldata.level.index()));
        });
      }
    });
  }

  tasks1.run_tasks_serially();
  synchronize();
  tasks2.run_tasks_serially();
  synchronize();

  scopes.close();
}

} // namespace CarpetX
