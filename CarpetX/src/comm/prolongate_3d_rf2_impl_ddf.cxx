#include "comm/prolongate_3d_rf2_impl.hxx"

#include <loop_device.hxx>

#include <limits>

namespace CarpetX {

#if defined(AMREX_USE_GPU) && !defined(CCTK_DEBUG)
#if defined(__CUDACC__)
inline AMREX_GPU_DEVICE CCTK_ATTRIBUTE_ALWAYS_INLINE CCTK_REAL
vc5_midpoint(const CCTK_REAL *p, const int stride) {
  return interp1d<VC, POLY, 5>()(
      [&](int off) { return p[off*stride]; }, 0, 1);
}

template <bool spatial>
inline AMREX_GPU_DEVICE CCTK_ATTRIBUTE_ALWAYS_INLINE CCTK_REAL
rk4_sample(const CCTK_REAL *src, const std::array<const CCTK_REAL *, 4> &slopes,
           const std::array<CCTK_REAL, 4> &weights, const int p, const bool one) {
  if constexpr (spatial)
    return src[p];
  CCTK_REAL delta = weights[0]*slopes[0][p];
  if (!one)
    delta += weights[1]*slopes[1][p] + weights[2]*slopes[2][p] +
             weights[3]*slopes[3][p];
  return src[p] + delta;
}

template <int a, int b, int c, bool spatial = false>
void rk4_vc5_tile(const amrex::FArrayBox &old,
                  const std::array<const CCTK_REAL *, 4> slopes,
                  const std::array<CCTK_REAL, 4> weights,
                  amrex::FArrayBox &dst, const amrex::Box &band) {
  const auto coarse = old.box();
  const int strides[] = {1, coarse.length(0), coarse.length(0)*coarse.length(1)};
  const int sa = strides[a], sb = strides[b], sc = strides[c];
  const int sn = int(coarse.numPts());
  const int nb = coarse.length(b), nc = coarse.length(c);
  const int fb = band.length(b), fc = band.length(c);
  const int ia = band.smallEnd(a), ib = band.smallEnd(b), ic = band.smallEnd(c);
  const int pa = ia & 1, pb = ib & 1, pc = ic & 1;
  const int tb = (fb+21)/22, tc = (fc+21)/22;
  const CCTK_REAL *const src = old.dataPtr();
  const auto out = dst.array();
  const bool one = weights[1] == 0 && weights[2] == 0 && weights[3] == 0;
  const amrex::Box launch(amrex::IntVect(0, 0, 0),
                          amrex::IntVect(255, tb*tc-1, dst.nComp()-1));
  amrex::ParallelFor<256>(
      launch, [=] AMREX_GPU_DEVICE(int lane, int tile, int n) noexcept {
        __shared__ CCTK_REAL normal[4*16*16];
        __shared__ CCTK_REAL tangent[7*16*16];
        const int b0 = 11*(a == 0 ? tile%tb : tile/tc);
        const int c0 = 11*(a == 0 ? tile/tb : tile%tc);
        const int start = n*sn + b0*sb + c0*sc;
        const int bi = a == 0 ? lane%16 : lane/16;
        const int ci = a == 0 ? lane/16 : lane%16;
        if (a == 0) {
          for (int q = lane; q < 7*16*16; q += 256) {
            const int j = (q/7)%16, k = q/(7*16);
            if (b0+j < nb && c0+k < nc)
              tangent[q] = rk4_sample<spatial>(src, slopes, weights,
                                                start + j*sb + k*sc + q%7, one);
          }
          __syncthreads();
        }
        if (b0+bi < nb && c0+ci < nc) {
          CCTK_REAL v[7];
#pragma unroll
          for (int r = 0; r < 7; ++r) {
            if (a == 0)
              v[r] = tangent[7*lane+r];
            else
              v[r] = rk4_sample<spatial>(src, slopes, weights,
                                          start + bi*sb + ci*sc + r*sa, one);
          }
          constexpr int da = a == 0 ? 1 : 16*16;
          CCTK_REAL *const f = normal + (a == 0 ? 4*lane : lane);
          f[pa*da] = v[2+pa];
          f[(1-pa)*da] = vc5_midpoint(v+2, 1);
          f[(2+pa)*da] = v[3+pa];
          f[(3-pa)*da] = vc5_midpoint(v+3, 1);
        }
        __syncthreads();
        for (int q = lane; q < 4*11*16; q += 256) {
          const int i = a == 0 ? q%4 : q/(11*16);
          const int j = a == 0 ? (q/4)%11 : (q/16)%11;
          const int k = a == 0 ? q/(4*11) : q%16;
          if (2*(b0+j) >= fb || c0+k >= nc)
            continue;
          constexpr int db = a == 0 ? 4 : 16;
          const int s = a == 0 ? (k*16+j+2)*4+i : (i*16+j+2)*16+k;
          const int d = a == 0 ? (k*22+2*j)*4+i : (i*22+2*j)*16+k;
          if (2*(b0+j)+pb < fb)
            tangent[d+pb*db] = normal[s+pb*db];
          if (2*(b0+j)+1-pb < fb)
            tangent[d+(1-pb)*db] = vc5_midpoint(normal+s, db);
        }
        __syncthreads();
        for (int q = lane; q < 4*22*11; q += 256) {
          const int i = a == 0 ? q%4 : q/(22*11);
          const int j = a == 0 ? (q/4)%22 : (q/11)%22;
          const int k = a == 0 ? q/(4*22) : q%11;
          if (2*b0+j >= fb || 2*(c0+k) >= fc)
            continue;
          constexpr int dc = a == 0 ? 4*22 : 1;
          const int s = a == 0 ? ((k+2)*22+j)*4+i : (i*22+j)*16+k+2;
          const int u = ia+i, v = ib+2*b0+j, w = ic+2*(c0+k);
#pragma unroll
          for (int odd = 0; odd < 2; ++odd) {
            const int t = pc ^ odd;
            if (2*(c0+k)+t < fc) {
              const auto value = odd ? vc5_midpoint(tangent+s, dc)
                                     : tangent[s+pc*dc];
              out(a == 0 ? u : w+t, a == 1 ? u : v,
                  a == 0 ? w+t : a == 1 ? v : u, n) = value;
            }
          }
        }
        __syncthreads();
      });
}
#endif

bool prolongate_spatial_vc5(const amrex::FArrayBox &src, amrex::FArrayBox &dst,
                            const amrex::Box &band) {
#if defined(__CUDACC__)
  static const bool blocks = Loop::check_linear_blocks<256>();
  const auto coarse = src.box();
  if (!blocks || dst.nComp() != src.nComp() || !dst.box().contains(band) ||
      coarse.numPts() > std::numeric_limits<int>::max() / src.nComp())
    return false;
  int normal = -1;
  for (int d = 0; d < 3; ++d) {
    if (band.length(d) == 4 && normal < 0)
      normal = d;
    else if (band.length(d) < 16)
      return false;
    if (coarse.smallEnd(d) != (band.smallEnd(d) >> 1) - 2 ||
        coarse.bigEnd(d) != (band.bigEnd(d) >> 1) + (band.bigEnd(d) & 1) + 2)
      return false;
  }
  if (normal < 0)
    return false;
  const auto fill = normal == 0 ? rk4_vc5_tile<0, 1, 2, true>
                  : normal == 1 ? rk4_vc5_tile<1, 2, 0, true>
                                : rk4_vc5_tile<2, 1, 0, true>;
  fill(src, {}, {}, dst, band);
  return true;
#else
  return false;
#endif
}

template <int a, int b, int c>
void rk4_vc5_band(const amrex::FArrayBox &old,
                  const std::array<const CCTK_REAL *, 4> slopes,
                  const std::array<CCTK_REAL, 4> weights,
                  amrex::FArrayBox &dst, const amrex::Box &band) {
  amrex::Box work = old.box();
  const int ncomp = dst.nComp();
  assert(band.length(a) == 4 && work.length(a) == 7);
  assert(work.smallEnd(a) == (band.smallEnd(a) >> 1) - 2);
  assert(old.nComp() == ncomp);
#if defined(__CUDACC__)
  static const bool blocks = Loop::check_linear_blocks<256>();
  if (blocks && band.length(b) >= 16 && band.length(c) >= 16) {
    rk4_vc5_tile<a, b, c>(old, slopes, weights, dst, band);
    return;
  }
#endif
  int stride = 1, rows = ncomp;
  for (int d = 0; d < a; ++d)
    stride *= work.length(d);
  for (int d = a + 1; d < 3; ++d)
    rows *= work.length(d);
  work.setSmall(a, band.smallEnd(a));
  work.setBig(a, band.bigEnd(a));
  amrex::FArrayBox first(work, ncomp, amrex::The_Async_Arena());
  const CCTK_REAL *const src = old.dataPtr();
  CCTK_REAL *const out = first.dataPtr();
  const int parity = band.smallEnd(a) & 1;
  const bool one = weights[1] == 0 && weights[2] == 0 && weights[3] == 0;
  const amrex::Box launch(amrex::IntVect(0, 0, 0),
                          amrex::IntVect(stride - 1, rows - 1, 0));
  amrex::ParallelFor(
      launch, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
        CCTK_REAL v[7];
#pragma unroll
        for (int r = 0; r < 7; ++r) {
          const int p = (7*j + r)*stride + i;
          CCTK_REAL delta = weights[0]*slopes[0][p];
          if (!one)
            delta += weights[1]*slopes[1][p] + weights[2]*slopes[2][p] +
                     weights[3]*slopes[3][p];
          v[r] = src[p] + delta;
        }
        const auto odd0 = interp1d<VC, POLY, 5>()(
            [&](int off) { return v[2 + off]; }, 0, 1);
        const auto odd1 = interp1d<VC, POLY, 5>()(
            [&](int off) { return v[3 + off]; }, 0, 1);
        CCTK_REAL *const f = out + (4*j)*stride + i;
        f[0] = parity ? odd0 : v[2];
        f[stride] = parity ? v[3] : odd0;
        f[2*stride] = parity ? odd1 : v[3];
        f[3*stride] = parity ? v[4] : odd1;
      });
  work.setSmall(b, band.smallEnd(b));
  work.setBig(b, band.bigEnd(b));
  amrex::FArrayBox second(work, ncomp, amrex::The_Async_Arena());
  prolongate_vc5_axis<b>(first, 0, second, 0, work, ncomp);
  prolongate_vc5_axis<c>(second, 0, dst, 0, band, ncomp);
}

void prolongate_rk4_vc5(const amrex::FArrayBox &old,
                         const std::array<const CCTK_REAL *, 4> &slopes,
                         const std::array<CCTK_REAL, 4> &weights,
                         amrex::FArrayBox &dst, const amrex::Box &band) {
  const auto fill = band.length(0) == 4 ? rk4_vc5_band<0, 1, 2>
                  : band.length(1) == 4 ? rk4_vc5_band<1, 2, 0>
                                        : rk4_vc5_band<2, 1, 0>;
  fill(old, slopes, weights, dst, band);
}
#endif

// DDF interpolation

static prolongate_3d_rf2<VC, VC, VC, POLY, POLY, POLY, 1, 1, 1, FB_NONE>
    prolongate_ddf_3d_rf2_c000_o1;
static prolongate_3d_rf2<VC, VC, CC, POLY, POLY, CONS, 1, 1, 0, FB_NONE>
    prolongate_ddf_3d_rf2_c001_o1;
static prolongate_3d_rf2<VC, CC, VC, POLY, CONS, POLY, 1, 0, 1, FB_NONE>
    prolongate_ddf_3d_rf2_c010_o1;
static prolongate_3d_rf2<VC, CC, CC, POLY, CONS, CONS, 1, 0, 0, FB_NONE>
    prolongate_ddf_3d_rf2_c011_o1;
static prolongate_3d_rf2<CC, VC, VC, CONS, POLY, POLY, 0, 1, 1, FB_NONE>
    prolongate_ddf_3d_rf2_c100_o1;
static prolongate_3d_rf2<CC, VC, CC, CONS, POLY, CONS, 0, 1, 0, FB_NONE>
    prolongate_ddf_3d_rf2_c101_o1;
static prolongate_3d_rf2<CC, CC, VC, CONS, CONS, POLY, 0, 0, 1, FB_NONE>
    prolongate_ddf_3d_rf2_c110_o1;
static prolongate_3d_rf2<CC, CC, CC, CONS, CONS, CONS, 0, 0, 0, FB_NONE>
    prolongate_ddf_3d_rf2_c111_o1;

static prolongate_3d_rf2<VC, VC, VC, POLY, POLY, POLY, 3, 3, 3, FB_NONE>
    prolongate_ddf_3d_rf2_c000_o3;
static prolongate_3d_rf2<VC, VC, CC, POLY, POLY, CONS, 3, 3, 2, FB_NONE>
    prolongate_ddf_3d_rf2_c001_o3;
static prolongate_3d_rf2<VC, CC, VC, POLY, CONS, POLY, 3, 2, 3, FB_NONE>
    prolongate_ddf_3d_rf2_c010_o3;
static prolongate_3d_rf2<VC, CC, CC, POLY, CONS, CONS, 3, 2, 2, FB_NONE>
    prolongate_ddf_3d_rf2_c011_o3;
static prolongate_3d_rf2<CC, VC, VC, CONS, POLY, POLY, 2, 3, 3, FB_NONE>
    prolongate_ddf_3d_rf2_c100_o3;
static prolongate_3d_rf2<CC, VC, CC, CONS, POLY, CONS, 2, 3, 2, FB_NONE>
    prolongate_ddf_3d_rf2_c101_o3;
static prolongate_3d_rf2<CC, CC, VC, CONS, CONS, POLY, 2, 2, 3, FB_NONE>
    prolongate_ddf_3d_rf2_c110_o3;
static prolongate_3d_rf2<CC, CC, CC, CONS, CONS, CONS, 2, 2, 2, FB_NONE>
    prolongate_ddf_3d_rf2_c111_o3;

static prolongate_3d_rf2<VC, VC, VC, POLY, POLY, POLY, 5, 5, 5, FB_NONE>
    prolongate_ddf_3d_rf2_c000_o5;
static prolongate_3d_rf2<VC, VC, CC, POLY, POLY, CONS, 5, 5, 4, FB_NONE>
    prolongate_ddf_3d_rf2_c001_o5;
static prolongate_3d_rf2<VC, CC, VC, POLY, CONS, POLY, 5, 4, 5, FB_NONE>
    prolongate_ddf_3d_rf2_c010_o5;
static prolongate_3d_rf2<VC, CC, CC, POLY, CONS, CONS, 5, 4, 4, FB_NONE>
    prolongate_ddf_3d_rf2_c011_o5;
static prolongate_3d_rf2<CC, VC, VC, CONS, POLY, POLY, 4, 5, 5, FB_NONE>
    prolongate_ddf_3d_rf2_c100_o5;
static prolongate_3d_rf2<CC, VC, CC, CONS, POLY, CONS, 4, 5, 4, FB_NONE>
    prolongate_ddf_3d_rf2_c101_o5;
static prolongate_3d_rf2<CC, CC, VC, CONS, CONS, POLY, 4, 4, 5, FB_NONE>
    prolongate_ddf_3d_rf2_c110_o5;
static prolongate_3d_rf2<CC, CC, CC, CONS, CONS, CONS, 4, 4, 4, FB_NONE>
    prolongate_ddf_3d_rf2_c111_o5;

static prolongate_3d_rf2<VC, VC, VC, POLY, POLY, POLY, 7, 7, 7, FB_NONE>
    prolongate_ddf_3d_rf2_c000_o7;
static prolongate_3d_rf2<VC, VC, CC, POLY, POLY, CONS, 7, 7, 6, FB_NONE>
    prolongate_ddf_3d_rf2_c001_o7;
static prolongate_3d_rf2<VC, CC, VC, POLY, CONS, POLY, 7, 6, 7, FB_NONE>
    prolongate_ddf_3d_rf2_c010_o7;
static prolongate_3d_rf2<VC, CC, CC, POLY, CONS, CONS, 7, 6, 6, FB_NONE>
    prolongate_ddf_3d_rf2_c011_o7;
static prolongate_3d_rf2<CC, VC, VC, CONS, POLY, POLY, 6, 7, 7, FB_NONE>
    prolongate_ddf_3d_rf2_c100_o7;
static prolongate_3d_rf2<CC, VC, CC, CONS, POLY, CONS, 6, 7, 6, FB_NONE>
    prolongate_ddf_3d_rf2_c101_o7;
static prolongate_3d_rf2<CC, CC, VC, CONS, CONS, POLY, 6, 6, 7, FB_NONE>
    prolongate_ddf_3d_rf2_c110_o7;
static prolongate_3d_rf2<CC, CC, CC, CONS, CONS, CONS, 6, 6, 6, FB_NONE>
    prolongate_ddf_3d_rf2_c111_o7;

const std::map<int, std::array<amrex::Interpolater *, 8> >
    prolongate_ddf_3d_rf2{
        {1,
         {
             &prolongate_ddf_3d_rf2_c000_o1,
             &prolongate_ddf_3d_rf2_c001_o1,
             &prolongate_ddf_3d_rf2_c010_o1,
             &prolongate_ddf_3d_rf2_c011_o1,
             &prolongate_ddf_3d_rf2_c100_o1,
             &prolongate_ddf_3d_rf2_c101_o1,
             &prolongate_ddf_3d_rf2_c110_o1,
             &prolongate_ddf_3d_rf2_c111_o1,
         }},
        {3,
         {
             &prolongate_ddf_3d_rf2_c000_o3,
             &prolongate_ddf_3d_rf2_c001_o3,
             &prolongate_ddf_3d_rf2_c010_o3,
             &prolongate_ddf_3d_rf2_c011_o3,
             &prolongate_ddf_3d_rf2_c100_o3,
             &prolongate_ddf_3d_rf2_c101_o3,
             &prolongate_ddf_3d_rf2_c110_o3,
             &prolongate_ddf_3d_rf2_c111_o3,
         }},
        {5,
         {
             &prolongate_ddf_3d_rf2_c000_o5,
             &prolongate_ddf_3d_rf2_c001_o5,
             &prolongate_ddf_3d_rf2_c010_o5,
             &prolongate_ddf_3d_rf2_c011_o5,
             &prolongate_ddf_3d_rf2_c100_o5,
             &prolongate_ddf_3d_rf2_c101_o5,
             &prolongate_ddf_3d_rf2_c110_o5,
             &prolongate_ddf_3d_rf2_c111_o5,
         }},
        {7,
         {
             &prolongate_ddf_3d_rf2_c000_o7,
             &prolongate_ddf_3d_rf2_c001_o7,
             &prolongate_ddf_3d_rf2_c010_o7,
             &prolongate_ddf_3d_rf2_c011_o7,
             &prolongate_ddf_3d_rf2_c100_o7,
             &prolongate_ddf_3d_rf2_c101_o7,
             &prolongate_ddf_3d_rf2_c110_o7,
             &prolongate_ddf_3d_rf2_c111_o7,
         }},
    };

} // namespace CarpetX
