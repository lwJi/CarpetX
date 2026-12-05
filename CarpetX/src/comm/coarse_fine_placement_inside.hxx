#ifndef CARPETX_CARPETX_COMM_COARSE_FINE_PLACEMENT_INSIDE_HXX
#define CARPETX_CARPETX_COMM_COARSE_FINE_PLACEMENT_INSIDE_HXX

#include "internal.hxx"

#include <carpetx.hxx>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include <memory>
#include <vector>

namespace CarpetX {

struct coarse_fine_layout_t {
  amrex::BoxArray crse, fine;
  amrex::DistributionMapping owner;
  amrex::BoxArray footprint;
  std::shared_ptr<const amrex::MultiFab> keeps_crse_caches, keeps_fine_caches;
};

class coarse_fine_cuts_t {
public:
  coarse_fine_layout_t layout_of(const amrex::FabArrayBase::FPinfo &fp,
                                 const amrex::BoxArray &gba,
                                 const amrex::DistributionMapping &dm,
                                 const amrex::IntVect &nghost,
                                 const amrex::Periodicity &period);

private:
  struct cut_t {
    amrex::BoxArray gba;
    amrex::DistributionMapping dm;
    amrex::IntVect nghost;
    amrex::Box domain;
    amrex::BoxArray fine;
    amrex::DistributionMapping owner;
    std::shared_ptr<const amrex::MultiFab> keeps_fine_caches;
    struct crse_t {
      amrex::BoxArray boxes;
      std::shared_ptr<const amrex::MultiFab> keeps_caches;
    };
    std::vector<crse_t> crse_handed_out;
  };
  std::vector<cut_t> cuts_;
};

struct coarse_fine_patches_t {
  coarse_fine_patches_t(const coarse_fine_layout_t &layout, int numvars);

  amrex::MultiFab crse, fine;
};

const amrex::FabArrayBase::FPinfo &
coarse_fine_fpinfo(const amrex::FabArrayBase &fine,
                   amrex::Interpolater *interpolator,
                   const amrex::Geometry &fgeom, const amrex::Geometry &cgeom);

} // namespace CarpetX

#endif
