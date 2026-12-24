#include "schedule/schedule.hxx"
#include "schedule/checksums.hxx"
#include "schedule/clauses.hxx"
#include "hierarchy/clock.hxx"
#include "hierarchy/model.hxx"
#include "hierarchy/loops.hxx"
#include "hierarchy/modes.hxx"
#include "hierarchy/scopes.hxx"
#include "traversal/traversal.hxx"
#include <carpetx.hxx>

#include <cctk.h>
#include <cctk_Parameters.h>
#include <cctk_Schedule.h>

#include <cassert>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace CarpetX {

namespace {
struct scheduled_access_t {
  clause_t first;
  valid_t need;
  std::optional<vi_t> component;
};

struct scheduled_accesses_t {
  std::vector<clause_t> reads, writes, invalids;
  std::set<gi_t> touched;
  std::vector<scheduled_access_t> inputs, outputs;

  explicit scheduled_accesses_t(const cFunctionData *attr)
      : reads(decode_clauses(attr, rdwr_t::read)),
        writes(decode_clauses(attr, rdwr_t::write)),
        invalids(decode_clauses(attr, rdwr_t::invalid)) {
    const auto key = [](clause_t cl) {
      cl.valid = valid_t();
      return cl;
    };
    std::map<clause_t, valid_t> needs;
    for (const auto &cl : reads) {
      assert(!needs.count(key(cl)));
      needs[key(cl)] = cl.valid;
    }
    const auto collect = [&](const std::vector<clause_t> &clauses,
                             std::vector<scheduled_access_t> &result) {
      for (std::size_t i = 0; i < clauses.size();) {
        const auto &cl = clauses[i];
        touched.insert(cl.gi);
        const auto need = needs[key(cl)];
        const int count = CCTK_NumVarsInGroupI(cl.gi.index());
        bool all = count > 1 && cl.vi.index() == 0 && i + count <= clauses.size()
                   && CCTK_GroupTypeI(cl.gi.index()) == CCTK_GF;
        for (int v = 1; all && v < count; ++v) {
          const auto &part = clauses[i + v];
          all = part.gi == cl.gi && part.tl == cl.tl && part.vi.index() == v &&
                part.valid == cl.valid && needs[key(part)] == need;
        }
        result.push_back({cl, need, cl.vi});
        if (all)
          result.back().component.reset();
        i += all ? count : 1;
      }
    };
    collect(reads, inputs);
    collect(writes, outputs);
    for (int n = 0; n < attr->n_SyncGroups; ++n)
      touched.insert(gi_t{attr->SyncGroups[n]});
  }
};
} // namespace

int CallFunction(void *function, cFunctionData *restrict attribute,
                 void *data) {
  DECLARE_CCTK_PARAMETERS;

  assert(function);
  assert(attribute);
  assert(data);

  cGH *restrict const cctkGH = static_cast<cGH *>(data);

  if (verbose)
#pragma omp critical
    CCTK_VINFO("CallFunction iteration %d %s: %s::%s", cctkGH->cctk_iteration,
               attribute->where, attribute->thorn, attribute->routine);

  const routine_scope_t routine_scope(attribute);

  const std::string routine =
      std::string(attribute->thorn) + "::" + attribute->routine;
  const std::string event =
      std::string("CallFunction ") + attribute->where + ": " + routine;

  const auto require_clock_kept = [&routine, attribute](const cGH *const lent) {
    if (hierarchy_exists())
      require_current_clock(driver(), lent, [&routine, attribute]() {
        return routine + " in " + attribute->where;
      });
  };

  static std::map<cFunctionData *restrict, Timer> timers;

  std::map<cFunctionData *restrict, Timer>::iterator timer_iter;
#pragma omp critical(CarpetX_CallFunction)
  {
    timer_iter = timers.find(attribute);
    if (timer_iter == timers.end())
      timer_iter = std::get<0>(timers.emplace(attribute, event));
  }
  Timer &timer = timer_iter->second;
  Interval interval(timer);

  const window_t window = scheduled_window(routine.c_str());

  {
    static std::unordered_set<cFunctionData *> validated;
    cFunctionData *const key = attribute;
    bool needs_check;
#pragma omp critical(CarpetX_CallFunction)
    {
      needs_check = validated.insert(key).second;
    }
    if (needs_check)
      check_storage_clauses(attribute);
  }

  static thread_local std::map<const cFunctionData *, scheduled_accesses_t> plans;
  const cFunctionData *const key = attribute;
  const auto &plan = plans.try_emplace(key, key).first->second;

  if (CCTK_EQUALS(presync_mode, "presync-only")) {
    std::set<gi_t> sync_set;
    for (const auto &rd : plan.reads) {
      if (CCTK_GroupTypeI(rd.gi.index()) == CCTK_GF) {

        loop_serially(window, [&](const auto &restrict leveldata) {
          const valid_t &need = rd.valid;
          const valid_t have =
              leveldata.group(rd.gi).timelevel(rd.tl).valid(rd.vi);
          if ((need & ~have & make_valid_ghosts()).valid_any() &&
              have.valid_int)
            sync_set.insert(rd.gi);
        });
      }
    }
    if (!sync_set.empty()) {
      const std::vector<gi_t> sync_vec(sync_set.begin(), sync_set.end());
      SyncRequested(window, sync_vec);
    }
  }

  {
    for (const gi_t gi : plan.touched) {
      const auto &group = driver().record(gi);
      if (group.kind != group_kind::grid_function || !group.has_storage())
        continue;
      loop_serially(window, [&](const auto &restrict leveldata) {
        const auto &restrict groupdata = leveldata.group(gi);
        const int open_writes = groupdata.open_write_count();
        if (open_writes > 0)
          CCTK_VERROR("CallFunction iteration %d %s: %s::%s reads, writes or "
                      "syncs group %s, which has %d open write scope%s "
                      "(CarpetX::write) on patch %d, refinement level %d; "
                      "destroy the write_t before scheduling the function",
                      cctkGH->cctk_iteration, attribute->where,
                      attribute->thorn, attribute->routine,
                      groupdata.record.groupname.c_str(), open_writes,
                      open_writes == 1 ? "" : "s",
                      groupdata.level.patch().index(), groupdata.level.index());
      });
    }
  }

  {
    for (const auto &access : plan.inputs) {
      const auto &rd = access.first;
      if (!driver().record(rd.gi).has_storage())
        continue;
      const require_spec_t spec{.gi = rd.gi,
                                .tl = rd.tl,
                                .vi = access.component,
                                .where = rd.valid,
                                .event = event + " checking input"};
      if (CCTK_GroupTypeI(rd.gi.index()) == CCTK_GF)
        require(window, spec);
      else
        require_array(spec);
    }
  }

  std::vector<write_scope_t> write_scopes;
  std::vector<array_write_scope_t> array_write_scopes;
  {
    write_scopes.reserve(plan.outputs.size());
    for (const auto &access : plan.outputs) {
      const auto &wr = access.first;
      const GHExt::GroupRecord &record = driver().record(wr.gi);
      if (!record.has_storage())
        continue;
      if (!record.timelevels().contains(wr.tl))
        CCTK_VERROR("Accessing non-existent timelevel %d of variable %s",
                    wr.tl.index(), CCTK_FullVarName(record.var(wr.vi).index()));
      const write_spec_t spec{.gi = wr.gi,
                              .tl = wr.tl,
                              .vi = access.component,
                              .fills = wr.valid,
                              .keeps = ~(wr.valid & ~access.need),
                              .event = event};
      if (CCTK_GroupTypeI(wr.gi.index()) == CCTK_GF)
        write_scopes.push_back(open_write(window, spec));
      else
        array_write_scopes.push_back(open_array_write(spec));
    }
  }

  checksums_t checksums;
  if (poison_undefined_values) {
    const std::vector<clause_t> &writes = plan.writes;
    const int numgroups = CCTK_NumGroups();
    std::vector<std::vector<std::vector<valid_t> > > gfs(numgroups);
    for (const gi_t gi : index_range<gi_t>(gi_t{0}, gi_t{numgroups})) {
      const int numvars = CCTK_NumVarsInGroupI(gi.index());
      gfs.at(gi.index()).resize(numvars);
      for (const vi_t vi : index_range<vi_t>(vi_t{0}, vi_t{numvars})) {
        const int numtimelevels = 1;
        gfs.at(gi.index()).at(vi.index()).resize(numtimelevels);
      }
    }
    for (const auto &wr : writes) {
      if (wr.tl.index() >= int(gfs.at(wr.gi.index()).at(wr.vi.index()).size()))
        gfs.at(wr.gi.index()).at(wr.vi.index()).resize(wr.tl.index() + 1);
      gfs.at(wr.gi.index()).at(wr.vi.index()).at(wr.tl.index()) |= wr.valid;
    }

    checksums = calculate_checksums(window, gfs);
  }

  const mode_t mode = decode_mode(attribute);
  switch (mode) {
  case mode_t::local:
    loop_parallel(window, [&](const GHExt::PatchData::LevelData &leveldata,
                              const tile_t tile, const cGH *) {
      cGH *const local_cctkGH = leveldata.get_local_cctkGH(tile);
      CCTK_CallFunction(function, attribute, local_cctkGH);
      require_clock_kept(local_cctkGH);
    });
    synchronize();
    break;

  case mode_t::meta:
  case mode_t::global:
  case mode_t::level:
    CCTK_CallFunction(function, attribute, cctkGH);
    require_clock_kept(cctkGH);
    break;

  default:
    assert(0);
  }

  if (poison_undefined_values)
    check_checksums(window, checksums,
                    [event, iteration = cctkGH->cctk_iteration]() {
                      return event + " checking output (iteration " +
                             std::to_string(iteration) + ")";
                    });

  write_scopes.clear();
  array_write_scopes.clear();

  {
    for (const auto &inv : plan.invalids) {
      const invalidate_spec_t spec{.gi = inv.gi,
                                   .tl = inv.tl,
                                   .vi = inv.vi,
                                   .where = inv.valid,
                                   .event = event};
      if (CCTK_GroupTypeI(inv.gi.index()) == CCTK_GF)
        invalidate(window, spec);
      else
        invalidate_array(spec);
    }
  }

  constexpr int didsync = 0;
  return didsync;
}

} // namespace CarpetX
