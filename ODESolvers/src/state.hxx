#ifndef CARPETX_ODESOLVERS_STATE_HXX
#define CARPETX_ODESOLVERS_STATE_HXX

#include <carpetx.hxx>
#include <carpetx_rk.hxx>

#include <cctk.h>

#include <AMReX_MultiFab.H>

#include <optional>
#include <span>
#include <vector>

namespace ODESolvers {

using mfabs_t = std::vector<const amrex::MultiFab *>;

struct grid_state_t {
  std::vector<CarpetX::group_t> groups;

  mfabs_t mfabs() const;
};

struct face_exchange_t {
  CarpetX::scratch_t buffer;
  int index;
  amrex::Box core;
  std::vector<amrex::Box> faces, ghosts;
  CarpetX::rk4_project_t *project = nullptr;
  bool rotate = false;

  static std::optional<face_exchange_t> create(const grid_state_t &state,
                                                const grid_state_t &rhs);
  void rhs(const cGH *gh, CCTK_REAL t, CarpetX::group_t var,
           CarpetX::group_t slope, const amrex::MultiFab &old,
           const amrex::MultiFab &sum, int s, CCTK_REAL inc);
  void fill(amrex::MultiFab &state) const;
};

class scratch_state_t {
public:
  static scratch_state_t allocate(const grid_state_t &src);
  static scratch_state_t scaled(const grid_state_t &src, CCTK_REAL factor);
  static scratch_state_t copy(const grid_state_t &src) {
    return scaled(src, 1);
  }

  void add(CCTK_REAL factor, const grid_state_t &src);
  void retain_slope(const grid_state_t &rhs);

  static void rk4_update(const grid_state_t &state, const grid_state_t &rhs,
                         scratch_state_t &old, scratch_state_t &sum, int s,
                         CCTK_REAL dt, CCTK_REAL increment, CCTK_REAL weight,
                         face_exchange_t *early);

  mfabs_t mfabs() const;

private:
  scratch_state_t() = default;
  std::vector<amrex::MultiFab *> destinations();

  std::vector<CarpetX::scratch_t> scratch_;
};

struct term_t {
  CCTK_REAL factor;
  mfabs_t mfabs;
};

void update(const grid_state_t &dst, CCTK_REAL scale,
            std::span<const term_t> terms, CarpetX::valid_t leaves_valid);

} // namespace ODESolvers

#endif
