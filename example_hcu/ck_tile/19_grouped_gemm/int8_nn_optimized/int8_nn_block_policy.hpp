// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include <cstdint>

namespace ck_tile {

// Stateless hardware-primitive policy for gfx936 INT8 NN GEMM pipelines:
// SRD resource descriptors, Direct-to-LDS loads, matrix LDS reads, and buffer stores.
struct Int8NNBlockPolicy
{
    using U4 = ext_vector_t<unsigned, 4>;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    template <int BSwizzleMask, bool V7Schedule>
    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & BSwizzleMask;
        if constexpr (V7Schedule)
            return (((p & 3) << 1) | ((p >> 2) & 1)) * 16;
        else
            return p * 16;
    }

    CK_TILE_DEVICE static V4 matrix_read(const unsigned char* p)
    {
        V4 v;
        const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
        asm volatile("ds_read_m32x32_b8 %0, %1" : "=v"(v) : "v"(address) : "memory");
        return v;
    }

    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }

    CK_TILE_DEVICE static void direct_load(V4 r, unsigned vaddr, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %2\n\tbuffer_load_dwordx4 %0, %1, 0 offen lds"
                     :
                     : "v"(vaddr), "s"(r), "s"(base)
                     : "memory");
    }

    CK_TILE_DEVICE static void
    direct_load_indexed(V4 r, uint64_t pair, unsigned base)
    {
        const unsigned soff = static_cast<unsigned>(pair >> 32);
        const unsigned voff = static_cast<unsigned>(pair);
        asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                     :
                     : "v"(voff), "s"(r), "s"(soff), "s"(base)
                     : "memory");
    }

    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
        else
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
    }

    template <bool Slc = true>
    CK_TILE_DEVICE static void
    direct_load_indexed_ring4(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            const unsigned soff = static_cast<unsigned>(pair >> 32) + soffset;
            const unsigned voff = static_cast<unsigned>(pair);
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(voff), "s"(r), "s"(soff), "s"(base)
                         : "memory");
        }
        else
        {
            const unsigned soff = static_cast<unsigned>(pair >> 32) + soffset;
            const unsigned voff = static_cast<unsigned>(pair);
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(voff), "s"(r), "s"(soff), "s"(base)
                         : "memory");
        }
    }

    CK_TILE_DEVICE static void load_a_vgpr(V2& dst, V4 r, unsigned vaddr, unsigned soffset)
    {
        asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                     : "=v"(dst)
                     : "v"(vaddr), "s"(r), "s"(soffset)
                     : "memory");
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void
    buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
        else
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void
    buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_short %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
        else
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
    }
};

} // namespace ck_tile
