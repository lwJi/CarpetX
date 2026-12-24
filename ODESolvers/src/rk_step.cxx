#include "rk_step.hxx"

#include <carpetx_rk.hxx>

#include <cctk_Parameters.h>

#include <cassert>
#include <chrono>
#include <map>
#include <optional>
#include <variant>
#include <vector>

namespace ODESolvers {

namespace {

// A fused projection saves a full state traversal but accesses more
// components per thread. Compare both implementations on this device.
struct projection_tuning {
  using clock = std::chrono::steady_clock;
  int trial = 0;
  double best[2]{};
  bool sampling() const { return trial < 20; }
  bool fused() const {
    return sampling() ? bool(trial % 2) : best[1] < best[0];
  }
  void record(clock::time_point start) {
    const double time = std::chrono::duration<double>(clock::now()-start).count();
    double &t = best[trial % 2];
    if (trial >= 4 && (t == 0.0 || time < t))
      t = time;
    ++trial;
  }
};

void step_explicit(const cGH *const cctkGH, const tableau_t &tableau,
                   const CarpetX::window_t window, const grid_state_t &var,
                   const grid_state_t &rhs,
                   const std::span<const CarpetX::gi_t> invalidated_by_update) {
  DECLARE_CCTK_PARAMETERS;

  static CarpetX::Timer timer_lincomb("ODESolvers::Solve::lincomb");
  static CarpetX::Timer timer_rhs("ODESolvers::Solve::rhs");
  static CarpetX::Timer timer_poststep("ODESolvers::Solve::poststep");

  const int nstages = tableau.nstages;
  const storage_plan_t plan = storage_plan(tableau);
  assert(plan.needs_old || nstages == 1);

  const CCTK_REAL dt = cctkGH->cctk_delta_time / cctkGH->cctk_timefac;
  const CCTK_REAL old_time = cctkGH->cctk_time - dt;
  CCTK_REAL t = old_time;

  const bool use_project =
      use_poststage && use_subcycling && window.level_bounds().min > 0;
  const bool fused = use_project && CCTK_EQUALS(method, "RK4");
  std::optional<scratch_state_t> old;
  if (plan.needs_old)
    old.emplace(fused ? scratch_state_t::allocate(var)
                      : scratch_state_t::copy(var));

  CarpetX::rk_step_t rk_step = CarpetX::open_rk_step(window);

  std::optional<scratch_state_t> acc;
  if (fused)
    acc.emplace(scratch_state_t::allocate(rhs));
  auto early = fused && overlap_rhs_face
                   ? face_exchange_t::create(var, rhs)
                   : std::optional<face_exchange_t>{};
  if (early)
    early->rotate = rotate_rk_buffers && CarpetX::can_rotate_rk_buffers();

  const auto calcrhs = [&](const int n) {
    CarpetX::Interval interval_rhs(timer_rhs);
    if (verbose)
      CCTK_VINFO("Calculating RHS #%d at t=%g", n, double(t));
    if (early) {
      const int s = n - 1;
      early->rhs(cctkGH, t, var.groups.front(), rhs.groups.front(),
                 *old->mfabs().front(), *acc->mfabs().front(), s,
                 plan.reads[s].stage[s] * dt);
    } else {
      CarpetX::run_schedule_group_at(cctkGH, "ODESolvers_RHS", t,
                                     cctkGH->cctk_delta_time);
    }
    rk_step.rhs_computed(use_project);
  };
  const auto calcpoststep = [&](const int n, const CCTK_REAL c) {
    const bool project = use_project && n < nstages;
    const auto invalidate = [&] {
      CarpetX::invalidate(window, invalidated_by_update, CarpetX::tl_t{0},
                          "ODESolvers updated the state vector");
    };
    if (!use_project)
      invalidate();
    rk_step.state_updated(use_project && !early, fused && !early);
    // The child's stage-band copy has finished; k1 is no longer borrowed.
    if (n == 1 && early && early->rotate)
      acc->retain_slope(rhs);
    if (use_project)
      invalidate();
    CarpetX::Interval interval_poststep(timer_poststep);
    t = old_time + c;
    if (early && early->project) {
      const auto &u = CarpetX::data(var.groups.front(), CarpetX::tl_t{0});
      CarpetX::projected_interior() = u[early->index].dataPtr();
    }
    CarpetX::run_schedule_group_at(cctkGH, project ? "ODESolvers_PostStage"
                                                   : "ODESolvers_PostStep", t,
                                   cctkGH->cctk_delta_time);
    CarpetX::projected_interior() = nullptr;
    if (verbose)
      CCTK_VINFO("Calculated new state #%d at t=%g", n, double(t));
  };

  std::vector<std::optional<scratch_state_t> > ks(nstages);

  for (int s = 0; s < nstages; ++s) {
    calcrhs(s + 1);

    const int row = s + 1;
    const bool last = row == nstages;
    const row_reads_t &reads = plan.reads[s];

    if (fused) {
      assert(nstages == 4 && reads.acc == (last ? 1 : 0));
      projection_tuning *measure = nullptr;
      projection_tuning::clock::time_point start;
      if (early && early->project) {
        static thread_local std::map<int, projection_tuning> plans;
        auto &tuning = plans[4*window.level_bounds().min+s];
        if (!tuning.fused())
          early->project = nullptr;
        if (tuning.sampling()) {
          start = projection_tuning::clock::now();
          measure = &tuning;
        }
      }
      {
        CarpetX::Interval interval_lincomb(timer_lincomb);
        scratch_state_t::rk4_update(var, rhs, *old, *acc, s, dt,
                                    reads.stage[s] * dt, tableau.b[s],
                                    early ? &*early : nullptr);
      }
      calcpoststep(row, last ? dt : tableau.c[row] * dt);
      if (measure)
        measure->record(start);
      continue;
    }

    if (plan.keep_until[s] >= 0)
      ks[s].emplace(scratch_state_t::copy(rhs));

    std::vector<term_t> terms;
    if (old)
      terms.push_back({1, old->mfabs()});
    if (last)
      assert(plan.needs_acc == bool(acc));
    if (reads.acc != 0) {
      assert(acc);
      terms.push_back({reads.acc * dt, acc->mfabs()});
    }
    for (int i = 0; i < s; ++i) {
      if (reads.stage[i] == 0)
        continue;
      assert(ks[i]);
      terms.push_back({reads.stage[i] * dt, ks[i]->mfabs()});
    }
    if (reads.stage[s] != 0)
      terms.push_back({reads.stage[s] * dt, rhs.mfabs()});
    {
      CarpetX::Interval interval_lincomb(timer_lincomb);
      update(var, old ? 0 : 1, terms, CarpetX::make_valid_int());
      if (!last && tableau.b[s] != 0) {
        if (acc)
          acc->add(tableau.b[s], rhs);
        else
          acc.emplace(scratch_state_t::scaled(rhs, tableau.b[s]));
      }
    }
    calcpoststep(row, last ? dt : tableau.c[row] * dt);

    for (int i = 0; i < row; ++i)
      if (plan.keep_until[i] == row)
        ks[i].reset();
  }
}

} // namespace

void step(const cGH *const cctkGH, const rk_method_t &method,
          const CarpetX::window_t window, const grid_state_t &var,
          const grid_state_t &rhs,
          const std::span<const CarpetX::gi_t> invalidated_by_update) {
  std::visit(overloaded{[](const frozen_t &) {},
                        [&](const explicit_rk_t &scheme) {
                          step_explicit(cctkGH, scheme.tableau, window, var,
                                        rhs, invalidated_by_update);
                        }},
             method.scheme);
}

} // namespace ODESolvers
