#ifndef CARPETX_CARPETX_COMM_COARSE_FINE_PLACEMENT_INSIDE_HXX
#define CARPETX_CARPETX_COMM_COARSE_FINE_PLACEMENT_INSIDE_HXX

#include "internal.hxx"

#include <carpetx.hxx>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_FabFactory.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>

#include <vector>

namespace CarpetX {

struct coarse_fine_layout_t {
  amrex::BoxArray crse, fine;
  amrex::DistributionMapping owner;
  const amrex::FabFactory<amrex::FArrayBox> &crse_factory, &fine_factory;
  amrex::BoxArray footprint;
};

class coarse_fine_cuts_t {
public:
  coarse_fine_layout_t layout_of(const amrex::FabArrayBase::FPinfo &fp,
                                 const amrex::BoxArray &gba,
                                 const amrex::DistributionMapping &dm,
                                 const amrex::IntVect &nghost);

private:
  struct cut_t {
    amrex::BoxArray gba;
    amrex::DistributionMapping dm;
    amrex::IntVect nghost;
    amrex::Box domain;
    amrex::BoxArray fine;
    amrex::DistributionMapping owner;
  };
  std::vector<cut_t> cuts_;
};

struct coarse_fine_patches_t {
  coarse_fine_patches_t(const coarse_fine_layout_t &layout, int numvars);

  amrex::MultiFab crse, fine;
  amrex::BoxArray footprint;
};

const amrex::FabArrayBase::FPinfo &
coarse_fine_fpinfo(const amrex::FabArrayBase &fine,
                   amrex::Interpolater *interpolator,
                   const amrex::Geometry &fgeom, const amrex::Geometry &cgeom);

} // namespace CarpetX

#endif
