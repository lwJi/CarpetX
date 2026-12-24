#ifndef CARPETX_CARPETX_INCLUDE_CARPETX_RK_HXX
#define CARPETX_CARPETX_INCLUDE_CARPETX_RK_HXX

#include <carpetx.hxx>

#include <cctk.h>

#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace CarpetX {

struct rk_dense_output_method_t {
  int nstages, order;
  std::array<std::array<CCTK_REAL, 4>, 4> a;
  std::array<CCTK_REAL, 4> b, c;
};

constexpr rk_dense_output_method_t
rk_dense_output_method(const rk_dense_output_t dense_output) {
  switch (dense_output) {
  case rk_dense_output_t::ssprk3:
    return {3,
            3,
            {{{}, {1}, {1.0 / 4, 1.0 / 4}}},
            {1.0 / 6, 1.0 / 6, 2.0 / 3},
            {0, 1, 1.0 / 2}};
  case rk_dense_output_t::rk4:
    return {4,
            4,
            {{{}, {1.0 / 2}, {0, 1.0 / 2}, {0, 0, 1}}},
            {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6},
            {0, 1.0 / 2, 1.0 / 2, 1}};
  default:
    return {};
  }
}

constexpr int rk_dense_output_stages(const rk_dense_output_t dense_output) {
  return rk_dense_output_method(dense_output).nstages;
}

struct rk_pair_t {
  gi_t state, rhs;
};

void register_integrator(rk_dense_output_t dense_output,
                         const std::vector<rk_pair_t> &integrated);
void register_integrator(const std::vector<CCTK_REAL> &b,
                         const std::vector<rk_pair_t> &integrated);

void run_schedule_group_at(const cGH *cctkGH, const char *group, CCTK_REAL time,
                           CCTK_REAL delta_time);

// A producer may offer its intermediate pointwise projection fused
// with the integrator's update. The solver owns the write scope, and
// identifies the projected interior only during the ensuing PostStage.
using rk4_project_t = void(const amrex::Box &, amrex::FArrayBox &,
                           const amrex::FArrayBox &, amrex::FArrayBox &,
                           amrex::FArrayBox &, int, CCTK_REAL, CCTK_REAL,
                           CCTK_REAL);

// Alternate first two kernels for a rotated old state and unscaled k1.
constexpr int rk4_saved_base = 4, rk4_saved_slope = 5;
bool can_rotate_rk_buffers();

template <int phase>
inline AMREX_GPU_DEVICE CCTK_ATTRIBUTE_ALWAYS_INLINE CCTK_REAL
rk4_advance(const CCTK_REAL &current, const CCTK_REAL v, CCTK_REAL &old,
            CCTK_REAL &sum, const CCTK_REAL dt, const CCTK_REAL increment,
            const CCTK_REAL weight) noexcept {
  const CCTK_REAL y = phase == 0 ? current : phase == 3 ? sum : old;
  if constexpr (phase == 0) {
    old = y;
    sum = weight * v;
  } else if constexpr (phase == rk4_saved_slope) {
    const CCTK_REAL first = (CCTK_REAL(1) / CCTK_REAL(6)) * sum;
    sum = first + weight * v;
  } else if constexpr (phase == 1) {
    sum += weight * v;
  } else if constexpr (phase == 2) {
    // Both operands are already in registers. Finish the partial
    // step now, so stage 4 and its outgoing faces need no old state.
    const CCTK_REAL partial = sum + weight * v;
    sum = y + dt * partial;
  }
  return y + increment * v;
}

struct rhs_face_t {
  const CCTK_REAL *rhs;
  std::array<int, 3> shape, lower, upper;
  std::function<void()> send, receive;
  mutable rk4_project_t *project = nullptr;
};
const rhs_face_t *&rhs_face_hint();
const CCTK_REAL *&projected_interior();

class [[nodiscard]] rk_step_t {
public:
  rk_step_t(rk_step_t &&other) noexcept;
  rk_step_t(const rk_step_t &) = delete;
  rk_step_t &operator=(const rk_step_t &) = delete;
  rk_step_t &operator=(rk_step_t &&) = delete;
  ~rk_step_t();

  void rhs_computed(bool keep_rhs_until_update = false);
  // sync_started transfers ownership of a FillBoundary_nowait on each
  // fine state with ghosts. Its finish is part of the RK boundary fill.
  void state_updated(bool sync_fine_ghosts = false, bool sync_started = false);

private:
  struct impl;
  std::unique_ptr<impl> p;
  explicit rk_step_t(std::unique_ptr<impl> p) noexcept;
  friend rk_step_t open_rk_step(window_t window);
};

rk_step_t open_rk_step(window_t window);

} // namespace CarpetX

#endif
