// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_dispatch.hpp"

extern "C" int ck_tile_w4a8_int8_nt_launch_wasp_private(
    unsigned, unsigned, const void*, const void*, int, int, int, int, hipStream_t);
extern "C" int ck_tile_w4a8_int8_nt_launch_wideb_private(
    unsigned, unsigned, const void*, const void*, int, int, int, int, hipStream_t);

extern "C" int ck_tile_w4a8_int8_nt_launch_private(unsigned output,
                                                   unsigned instance,
                                                   const void* args,
                                                   const void* scales,
                                                   int g,
                                                   int m,
                                                   int n,
                                                   int k,
                                                   hipStream_t stream)
{
    const auto key = static_cast<ck_tile::W4a8NtInstanceKey>(instance);
    switch(key)
    {
#define CK_W4A8_NT_KIND_WASP(name, ...) \
    case ck_tile::W4a8NtInstanceKey::name: \
        return ck_tile_w4a8_int8_nt_launch_wasp_private(output, instance, args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_KIND_WIDEB(name, ...) \
    case ck_tile::W4a8NtInstanceKey::name: \
        return ck_tile_w4a8_int8_nt_launch_wideb_private(output, instance, args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_KIND_WAVE_KPART(name, ...) \
    case ck_tile::W4a8NtInstanceKey::name: \
        return output == ck_tile::w4a8_output_types::Fp16 \
                   ? ck_tile::dispatch_w4a8_int8_nt_decode_instance<false>(instance, args, scales, g, m, n, k, stream) \
                   : ck_tile::dispatch_w4a8_int8_nt_decode_instance<true>(instance, args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_KIND_DECODE(name, ...) CK_W4A8_NT_KIND_WAVE_KPART(name, __VA_ARGS__)
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) CK_W4A8_NT_KIND_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
#undef CK_W4A8_NT_KIND_DECODE
#undef CK_W4A8_NT_KIND_WAVE_KPART
#undef CK_W4A8_NT_KIND_WIDEB
#undef CK_W4A8_NT_KIND_WASP
    case ck_tile::W4a8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

namespace {

int probe_w4a8_wasp(int bm, int k, int max_stride_a, int max_stride_b, int max_stride_c,
                    bool mask_rows, bool allow_k_tail, int fixed_k, int uniform, int m)
{
    if(uniform && !mask_rows && m % bm != 0)
        return 0;
    if(fixed_k > 0 && k != fixed_k)
        return 0;
    if(!allow_k_tail && k % 128 != 0)
        return 0;
    const int packed_k = (k + 1) / 2;
    if(max_stride_a < k || max_stride_b < packed_k || max_stride_c <= 0)
        return 0;
    return 1;
}

template <class P, bool /*VectorEpi*/, bool AllowPackedTail>
int probe_w4a8_wasp_t(int g, int m, int n, int k, int sa, int sb, int sc, int uniform)
{
    if(g <= 0 || g > 65535 || m <= 0 || n <= 0 || k <= 0)
        return 0;
    // Each team consumes an equal number of whole 128-element stages.
    if constexpr(P::Pipeline::KTeamCount > 1)
    {
        if(k % (P::Pipeline::KTeamCount * P::Pipeline::kStageK) != 0)
            return 0;
    }
    if(!P::MaskNTail && n % P::BN != 0)
        return 0;
    return probe_w4a8_wasp(P::BM, k, sa, sb, sc, P::MaskRows, AllowPackedTail,
                           ck_tile::W4WaspFixedKValue<P>::value, uniform, m);
}

template <int Overlap, int Xpose = 0, int Schedule = 0, int EarlyB = 0,
          bool SwizzleA = false, int FixedStages = 0, int OutputRows = 16>
int probe_w4a8_wideb(int bm, int waves_n, int kp, int n16_tiles, int bk, bool mask_rows, bool allow_k_tail,
                     bool mask_n_tail, int g, int m, int n, int k, int sa, int sb, int sc, int uniform)
{
    if(g <= 0 || g > 65535 || m <= 0 || n <= 0 || k <= 0)
        return 0;
    static_assert(Overlap != 6 || FixedStages > 0);
    static_assert(FixedStages == 0 || Overlap == 1 || Overlap == 5 || Overlap == 6 ||
                  Overlap == 9);
    if((OutputRows < 16 && m > OutputRows) ||
       (Overlap == 11 && (k <= 4 * bk || k > 5 * bk)) ||
       (FixedStages > 0 && k != ck_tile::w4a8_wideb_fixed_k(bk, kp, FixedStages, allow_k_tail)))
        return 0;
    const int bn = waves_n * 16 * n16_tiles;
    if(sa % 16 != 0 || sb % 8 != 0 || sc % 4 != 0)
        return 0;
    if(uniform && !mask_rows && m % bm != 0)
        return 0;
    if(!mask_n_tail && n % bn != 0)
        return 0;
    if(allow_k_tail ? (k % 16 != 0) : (k % bk != 0))
        return 0;
    return 1;
}

template <bool ParallelReduce = false, int StagesPerWave = 0, int OutputRows = 16>
int probe_w4a8_wave_kparts(int kp, int bm, int n16_tiles, int bk, bool mask_rows, bool allow_k_tail,
                           bool mask_n_tail, int g, int m, int n, int k, int sa, int sb, int sc, int uniform)
{
    if(g <= 0 || g > 65535 || m <= 0 || n <= 0 || k <= 0)
        return 0;
    if(OutputRows < 16 && m > OutputRows)
        return 0;
    if(!ck_tile::w4a8_wave_stages_match(k, bk * kp, StagesPerWave, allow_k_tail))
        return 0;
    const int bn = 16 * n16_tiles;
    if(sa % 16 != 0 || sb % 8 != 0 || sc % 4 != 0)
        return 0;
    if(uniform && !mask_rows && m % bm != 0)
        return 0;
    if(!mask_n_tail && n % bn != 0)
        return 0;
    if(allow_k_tail ? (k % 16 != 0) : (k % bk != 0))
        return 0;
    return 1;
}

int probe_w4a8_decode(ck_tile::W4a8NtInstanceKey key, int m, int n, int k)
{
    using Key = ck_tile::W4a8NtInstanceKey;
    switch(key)
    {
    // Compact reduction allocates only the rows it writes. Require whole
    // columns and complete K chunks for these unmasked register kernels.
    case Key::Reg_Tile4_K128: return k % 128 == 0 && n % 32 == 0;
    case Key::Reg_Narrow_K256:
    case Key::Reg_Tile4_K256: return k % 256 == 0 && n % 32 == 0;
    case Key::Reg_Tile4_K1024: return k % 1024 == 0 && n % 32 == 0;
    case Key::Reg_N64_K512: return k % 512 == 0 && n % 64 == 0;
    case Key::CompactM2_N2_K256_P9:
    case Key::CompactM2_N2_K256: return m <= 2 && n % 32 == 0 && k % 256 == 0;
    case Key::CompactM4_N2_K256_P9:
    case Key::CompactM4_N2_K256: return m <= 4 && n % 32 == 0 && k % 256 == 0;
    case Key::CompactM8_N2_K256_P12:
    case Key::CompactM8_N2_K256: return m <= 8 && n % 32 == 0 && k % 256 == 0;
    case Key::CompactM2_N2_K512:
    case Key::CompactM2_N2_K512_DirectB: return m <= 2 && n % 32 == 0 && k % 512 == 0;
    case Key::CompactM4_N4_K512: return m <= 4 && n % 64 == 0 && k % 512 == 0;
    case Key::CompactM8_N4_K512: return m <= 8 && n % 64 == 0 && k % 512 == 0;
    case Key::CompactM8_N4_K256_P9: return m <= 8 && n % 64 == 0 && k % 256 == 0;
    case Key::CompactM2_N2_K256_NTail: return m <= 2 && n % 16 == 0 && k % 256 == 0;
    case Key::CompactM4_N2_K256_NTail: return m <= 4 && n % 16 == 0 && k % 256 == 0;
    case Key::CompactM8_N2_K256_NTail: return m <= 8 && n % 16 == 0 && k % 256 == 0;
    case Key::Fallback_Elem: return 1;
    case Key::OneRow_K8W2:
    case Key::OneRow_K16W4:
    case Key::OneRow_K16W2:
    case Key::OneRowStep16_K16W2U4: return (m == 1 && k % 16 == 0) ? 1 : 0;
    case Key::Dot_M1_K16:
    case Key::Dot_M1_K32: return (m == 1 && k % 16 == 0) ? 1 : 0;
    default: return (k % 16 == 0) ? 1 : 0;
    }
}

} // namespace

extern "C" int ck_tile_w4a8_int8_nt_probe_private(unsigned instance,
                                                  int g,
                                                  int m,
                                                  int n,
                                                  int k,
                                                  int max_stride_a,
                                                  int max_stride_b,
                                                  int max_stride_c,
                                                  int uniform,
                                                  int /*dense*/)
{
    if(g <= 0 || g > 65535 || m <= 0 || n <= 0 || k <= 0)
        return 0;
    using namespace ck_tile::w4a8_nt_instances;
    using namespace ck_tile;
    const auto key = static_cast<W4a8NtInstanceKey>(instance);
    switch(key)
    {
#define CK_W4A8_NT_PROBE_WASP(name, ...) \
    case W4a8NtInstanceKey::name: \
        return probe_w4a8_wasp_t<__VA_ARGS__>( \
            g, m, n, k, max_stride_a, max_stride_b, max_stride_c, uniform);
#define CK_W4A8_NT_PROBE_WIDEB(name, bm, wn, kp, n16, bk, sk, mr, kt, nt, ...) \
    case W4a8NtInstanceKey::name: \
        return probe_w4a8_wideb<__VA_ARGS__>(bm, wn, kp, n16, bk, mr, kt, nt, g, m, n, k, max_stride_a, max_stride_b, max_stride_c, uniform);
#define CK_W4A8_NT_PROBE_WAVE_KPART(name, bm, kp, n16, bk, mr, kt, nt, ...) \
    case W4a8NtInstanceKey::name: \
        return probe_w4a8_wave_kparts<__VA_ARGS__>(kp, bm, n16, bk, mr, kt, nt, g, m, n, k, max_stride_a, max_stride_b, max_stride_c, uniform);
#define CK_W4A8_NT_PROBE_DECODE(name, ...) \
    case W4a8NtInstanceKey::name: return probe_w4a8_decode(key, m, n, k);
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) CK_W4A8_NT_PROBE_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
#undef CK_W4A8_NT_PROBE_DECODE
#undef CK_W4A8_NT_PROBE_WAVE_KPART
#undef CK_W4A8_NT_PROBE_WIDEB
#undef CK_W4A8_NT_PROBE_WASP
    case W4a8NtInstanceKey::none:
    default: return 0;
    }
}
#endif
