#include "hierarchy/binding.hxx"
#include "hierarchy/model.hxx"
#include "hierarchy/grid.hxx"
#include "hierarchy/loops.hxx"
#include "hierarchy/modes.hxx"
#include "hierarchy/scopes.hxx"
#include "hierarchy/writers.hxx"

#include <cctk.h>

#include <cassert>

namespace CarpetX {

namespace {

void *array_ptr(const GHExt::GroupRecord &group, const tl_t tl, const vi_t vi) {
  const auto &restrict arraygroupdata = group.array();
  return const_cast<void *>(arraygroupdata.timelevel(tl).data().data_at(
      vi.index() * arraygroupdata.array_size));
}

void bind_array_group(cGH *const cctkGH, const gi_t gi) {
  assert(cctkGH);
  const GHExt::GroupRecord &group = driver().record(gi);
  for (const tl_t tl : group.timelevels())
    for (const vi_t vi : group.variables())
      cctkGH->data[group.var(vi).index()][tl.index()] =
          array_ptr(group, tl, vi);
}

void unbind_array_group(cGH *const cctkGH, const gi_t gi) {
  assert(cctkGH);
  const GHExt::GroupRecord &group = driver().record(gi);
  for (const tl_t tl : group.timelevels())
    for (const vi_t vi : group.variables())
      cctkGH->data[group.var(vi).index()][tl.index()] = nullptr;
}

void assert_array_group_bound(const cGH *const cctkGH, const gi_t gi) {
  assert(cctkGH);
  const GHExt::GroupRecord &group = driver().record(gi);
  for (const tl_t tl : group.timelevels())
    for (const vi_t vi : group.variables())
      assert(cctkGH->data[group.var(vi).index()][tl.index()] ==
             array_ptr(group, tl, vi));
}

void bind_grid_group(cGH *const cctkGH,
                     const GHExt::PatchData::LevelData::GroupData &groupdata,
                     const GridPtrDesc1 &grid1, const component_t component) {
  assert(cctkGH);
  for (const tl_t tl : groupdata.record.timelevels()) {
    const amrex::Array4<const CCTK_REAL> vars =
        groupdata.timelevel(tl).mfab().array(component.index());
    for (const vi_t vi : groupdata.record.variables())
      cctkGH->data[groupdata.record.var(vi).index()][tl.index()] =
          const_cast<CCTK_REAL *>(grid1.ptr(vars, vi));
  }
}

void assert_grid_group_bound(
    const cGH *const cctkGH,
    const GHExt::PatchData::LevelData::GroupData &groupdata,
    const GridPtrDesc1 &grid1, const component_t component) {
  assert(cctkGH);
  for (const tl_t tl : groupdata.record.timelevels()) {
    const amrex::Array4<const CCTK_REAL> vars =
        groupdata.timelevel(tl).mfab().array(component.index());
    for (const vi_t vi : groupdata.record.variables())
      assert(cctkGH->data[groupdata.record.var(vi).index()][tl.index()] ==
             grid1.ptr(vars, vi));
  }
}

} // namespace

void scratch_writer_t::exchange(const group_t group, const std::size_t slot,
                                write_scope_t &scope) {
  auto &pool = ext.group(group).sealed_scratch_pool().open(*this).slots;
  assert(pool.at(slot).in_use);
  scope.exchange(group, pool.at(slot).mfab);
}

void write_scope_t::exchange(const group_t group,
                             const_propagating_ptr<amrex::MultiFab> &buffer) {
  if (!live || epoch != driver().epoch() || spec.gi != group.gi || spec.vi ||
      spec.tl != tl_t{0} || !(window == window_t::one_level(group.level)))
    CCTK_ERROR("Buffer exchange requires a current write on the entire group");
  const auto &leveldata = driver().level(group.level);
  const auto &groupdata = leveldata.group(group.gi);
  auto &current = groupdata.sealed_timelevel(spec.tl).open(*this).mfab_;
  assert(current->boxArray() == buffer->boxArray() &&
         current->DistributionMap() == buffer->DistributionMap() &&
         current->nGrowVect() == buffer->nGrowVect() &&
         current->nComp() == buffer->nComp());
  std::swap(current, buffer);
  for (const auto &local : leveldata.local_cctkGHs) {
    cGH *const gh = local.get();
    const component_t component{gh->cctk_component};
    const GridPtrDesc1 grid(leveldata, groupdata, component);
    bind_grid_group(gh, groupdata, grid, component);
    assert_grid_group_bound(gh, groupdata, grid, component);
  }
}

void cctkGH_binding::bind_arrays(cGH *const cctkGH) {
  for (const auto &group : driver().records()) {
    if (group.kind == group_kind::grid_function)
      continue;
    bind_array_group(cctkGH, group.groupindex);
  }
}

void cctkGH_binding::unbind_arrays(cGH *const cctkGH) {
  for (const auto &group : driver().records()) {
    if (group.kind == group_kind::grid_function)
      continue;
    unbind_array_group(cctkGH, group.groupindex);
  }
}

void cctkGH_binding::bind_local(cGH *const cctkGH,
                                const GHExt::PatchData::LevelData &leveldata,
                                const MFPointer &mfp) {
  assert(in_local_mode(cctkGH));
  assert(cctkGH->cctk_component == mfp.index().index());
  for (const auto &groupdata : leveldata.groups()) {
    const GridPtrDesc1 grid1(leveldata, groupdata, mfp);
    bind_grid_group(cctkGH, groupdata, grid1, mfp.index());
  }
}

void cctkGH_binding::unbind_local(cGH *const cctkGH,
                                  const GHExt::PatchData::LevelData &leveldata,
                                  const MFPointer &mfp) {
  assert(in_local_mode(cctkGH));
  assert(cctkGH->cctk_component == mfp.index().index());
  for (const auto &groupdata : leveldata.groups())
    for (const tl_t tl : groupdata.record.timelevels())
      for (const vi_t vi : groupdata.record.variables())
        cctkGH->data[groupdata.record.var(vi).index()][tl.index()] = nullptr;
}

void cctkGH_binding::rotate(const GHExt &ext, const window_t window,
                            const gi_t gi) {
  const int ntls0 = ext.record(gi).num_timelevels();
  loop_serially(window, [&](const GHExt::PatchData::LevelData &leveldata) {
    const auto &restrict groupdata = leveldata.group(gi);
    const int ntls = groupdata.num_timelevels();
    assert(ntls == ntls0);
    if (ntls > 1) {
      groupdata.sealed_ring().open(cctkGH_binding{}).rotate_timelevels();
      for (const auto &local_cctkGH_ptr : leveldata.local_cctkGHs) {
        cGH *const local_cctkGH = local_cctkGH_ptr.get();
        const component_t component{local_cctkGH->cctk_component};
        const GridPtrDesc1 grid1(leveldata, groupdata, component);
        bind_grid_group(local_cctkGH, groupdata, grid1, component);
        assert_grid_group_bound(local_cctkGH, groupdata, grid1, component);
      }
    }
  });
}

void cctkGH_binding::rotate(const GHExt &ext, const gi_t gi) {
  assert(ext.flesh_cctkGH());
  ext.record(gi)
      .array()
      .sealed_ring()
      .open(cctkGH_binding{})
      .rotate_timelevels();
  bind_array_group(ext.flesh_cctkGH(), gi);
  ext.for_each_cctkGH([&](cGH *const copy) { bind_array_group(copy, gi); });
  assert_array_group_bound(ext.flesh_cctkGH(), gi);
  ext.for_each_cctkGH(
      [&](const cGH *const copy) { assert_array_group_bound(copy, gi); });
}

} // namespace CarpetX
