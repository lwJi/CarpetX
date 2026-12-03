#ifndef CARPETX_CARPETX_COMM_GHOST_PROLONGATION_INSIDE_HXX
#define CARPETX_CARPETX_COMM_GHOST_PROLONGATION_INSIDE_HXX

#include "internal.hxx"

#include "hierarchy/model.hxx"
#include "util/task_manager.hxx"
#include <carpetx.hxx>

#include <cctk.h>

#include <AMReX_MultiFab.H>

namespace CarpetX {

void error_if_parent_invalid(const GHExt::PatchData::LevelData &leveldata,
                             gi_t gi, tl_t tl, const char *label);

void prolongate_from_parent(task_manager &tasks2, task_manager &tasks3,
                            const GHExt::PatchData::LevelData &leveldata,
                            gi_t gi, tl_t tl, amrex::MultiFab &mfab,
                            bool do_sync,
                            const amrex::MultiFab *cmfab_old = nullptr,
                            CCTK_REAL w_new = 1);

} // namespace CarpetX

#endif
