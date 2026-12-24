#ifndef CARPETX_CARPETX_COMM_RK_BANDS_INSIDE_HXX
#define CARPETX_CARPETX_COMM_RK_BANDS_INSIDE_HXX

#include "internal.hxx"

#include "config/stages.hxx"
#include "comm/coarse_fine_placement_inside.hxx"
#include <carpetx.hxx>

#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include <optional>
#include <source_location>
#include <span>
#include <vector>

namespace CarpetX {

class task_manager;

struct fill_site_t {
  level_t level;
  gi_t gi;
};

class rk_sources_t {
public:
  rk_sources_t(const coarse_fine_layout_t &layout, int numvars,
               stage_range stages);

  struct store_t {
    rk_sources_t &bands;
    const amrex::MultiFab &src;
  };
  static void store_old(std::span<const store_t> stores,
                        const amrex::Periodicity &period, rat64 parent_step,
                        task_manager *pending = nullptr);
  static void store_stage(std::span<const store_t> stores, stage_t stage,
                          const amrex::Periodicity &period,
                          std::source_location site,
                          task_manager *pending = nullptr);

  struct sources_t {
    const amrex::MultiFab &old;
    std::span<const amrex::MultiFab> ks;
  };
  sources_t sources(rat64 parent_step, const fill_site_t &where) const;

  struct slots_t {
    amrex::MultiFab &old;
    std::span<amrex::MultiFab> ks;
  };
  std::optional<sources_t> stored(rat64 parent_step) const;
  slots_t restore(rat64 parent_step);

private:
  bool holds(rat64 parent_step) const;
  amrex::MultiFab &next_stage_band(stage_t stage, std::source_location site);

  amrex::MultiFab old_source_;
  std::vector<amrex::MultiFab> ks_source_;
  std::optional<rat64> parent_step_;
  int stages_stored_ = 0;
};

} // namespace CarpetX

#endif
