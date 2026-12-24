// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace ck_tile {

enum class W4a8NtInstanceKey : std::uint32_t
{
    none = 0,
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) name = value,
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
};

constexpr std::uint32_t W4a8NtInstanceBase = 0x02000000u;
constexpr std::uint32_t W4a8NtFp16Bit      = 0x00100000u;
constexpr std::uint32_t W4a8NtKeyMask      = 0x0003ffffu;

constexpr std::uint32_t w4a8_nt_public_id(W4a8NtInstanceKey key, bool fp16)
{
    return key == W4a8NtInstanceKey::none
               ? 0u
               : W4a8NtInstanceBase | (fp16 ? W4a8NtFp16Bit : 0u) |
                     static_cast<std::uint32_t>(key);
}

constexpr W4a8NtInstanceKey w4a8_nt_instance_key(std::uint32_t id)
{
    constexpr auto valid_bits = W4a8NtInstanceBase | W4a8NtFp16Bit | W4a8NtKeyMask;
    if((id & W4a8NtInstanceBase) == 0 || (id & ~valid_bits) != 0)
        return W4a8NtInstanceKey::none;
    return static_cast<W4a8NtInstanceKey>(id & W4a8NtKeyMask);
}

constexpr const char* w4a8_nt_instance_name(W4a8NtInstanceKey key)
{
    switch(key)
    {
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) case W4a8NtInstanceKey::name: return #name;
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
    case W4a8NtInstanceKey::none:
    default: return nullptr;
    }
}

constexpr W4a8NtInstanceKey w4a8_nt_instance_keys[] = {
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) W4a8NtInstanceKey::name,
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
};

namespace w4a8_output_types {
constexpr unsigned Bf16 = 1u;
constexpr unsigned Fp16 = 2u;
} // namespace w4a8_output_types

} // namespace ck_tile
