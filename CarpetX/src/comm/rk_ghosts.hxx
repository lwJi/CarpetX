#ifndef CARPETX_CARPETX_COMM_RK_GHOSTS_HXX
#define CARPETX_CARPETX_COMM_RK_GHOSTS_HXX

#include "internal.hxx"

#include "config/stages.hxx"
#include <carpetx.hxx>

#include <span>
#include <string>

namespace CarpetX {

inline constexpr tl_t rk_tl{0};

class task_manager;

void StoreRKOldState(level_t level, std::span<const gi_t> var_groups, tl_t tl,
                     task_manager *pending = nullptr);

void StoreRKStage(level_t level, std::span<const gi_t> var_groups,
                  std::span<const gi_t> rhs_groups, stage_t stage,
                  task_manager *pending = nullptr);

void FillRKBoundary(level_t child, std::span<const gi_t> states,
                    stage_t completed, const std::string &event,
                    bool sync_fine_ghosts = false, bool sync_started = false);

void RecoverRKBoundary(window_t window);

} // namespace CarpetX

#endif
