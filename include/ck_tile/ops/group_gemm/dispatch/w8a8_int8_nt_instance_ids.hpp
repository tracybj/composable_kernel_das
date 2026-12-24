// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace ck_tile {

enum class Int8NtInstanceKey : std::uint32_t
{
    none = 0,
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) name = value,
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
};

enum class W8a8NtDataType : std::uint8_t
{
    int8     = 0,
    fp8_e4m3 = 1,
    fp8_e5m2 = 2,
};

constexpr std::uint32_t Int8NtInstanceBase     = 0x01000000;
constexpr std::uint32_t Fp8E4m3NtInstanceBase  = 0x02000000;
constexpr std::uint32_t Fp8E5m2NtInstanceBase  = 0x04000000;
constexpr std::uint32_t W8a8NtBaseMask         =
    Int8NtInstanceBase | Fp8E4m3NtInstanceBase | Fp8E5m2NtInstanceBase;
constexpr std::uint32_t Int8NtFp16Bit          = 0x00100000;
constexpr std::uint32_t Int8NtKeyMask          = 0x0003ffff;

constexpr std::uint32_t w8a8_nt_dtype_base(W8a8NtDataType dtype)
{
    switch(dtype)
    {
    case W8a8NtDataType::fp8_e4m3: return Fp8E4m3NtInstanceBase;
    case W8a8NtDataType::fp8_e5m2: return Fp8E5m2NtInstanceBase;
    case W8a8NtDataType::int8:
    default: return Int8NtInstanceBase;
    }
}

// Reserve 0x10100..0x101ff for gfx938 E4M3/BF16-only NT instances.
constexpr bool is_gfx938_e4m3_nt_key(std::uint32_t key)
{
    return key >= 0x10100 && key < 0x10200;
}

constexpr std::uint32_t w8a8_nt_public_id(Int8NtInstanceKey key, W8a8NtDataType dtype, bool fp16)
{
    if(is_gfx938_e4m3_nt_key(static_cast<std::uint32_t>(key)) &&
       (dtype != W8a8NtDataType::fp8_e4m3 || fp16))
        return 0;
    return key == Int8NtInstanceKey::none
               ? 0
               : w8a8_nt_dtype_base(dtype) | (fp16 ? Int8NtFp16Bit : 0) |
                     static_cast<std::uint32_t>(key);
}

constexpr std::uint32_t int8_nt_public_id(Int8NtInstanceKey key, bool fp16)
{
    return w8a8_nt_public_id(key, W8a8NtDataType::int8, fp16);
}

constexpr W8a8NtDataType w8a8_nt_instance_dtype(std::uint32_t id)
{
    if((id & W8a8NtBaseMask) == Fp8E4m3NtInstanceBase)
        return W8a8NtDataType::fp8_e4m3;
    if((id & W8a8NtBaseMask) == Fp8E5m2NtInstanceBase)
        return W8a8NtDataType::fp8_e5m2;
    return W8a8NtDataType::int8;
}

constexpr Int8NtInstanceKey w8a8_nt_instance_key(std::uint32_t id)
{
    constexpr auto valid_bits = W8a8NtBaseMask | Int8NtFp16Bit | Int8NtKeyMask;
    const auto base           = id & W8a8NtBaseMask;
    if((base != Int8NtInstanceBase && base != Fp8E4m3NtInstanceBase &&
        base != Fp8E5m2NtInstanceBase) ||
       (id & ~valid_bits) != 0)
        return Int8NtInstanceKey::none;
    if(is_gfx938_e4m3_nt_key(id & Int8NtKeyMask) &&
       (base != Fp8E4m3NtInstanceBase || (id & Int8NtFp16Bit)))
        return Int8NtInstanceKey::none;
    return static_cast<Int8NtInstanceKey>(id & Int8NtKeyMask);
}

constexpr Int8NtInstanceKey int8_nt_instance_key(std::uint32_t id)
{
    if((id & W8a8NtBaseMask) != Int8NtInstanceBase)
        return Int8NtInstanceKey::none;
    return w8a8_nt_instance_key(id);
}

constexpr const char* int8_nt_instance_name(Int8NtInstanceKey key)
{
    switch(key)
    {
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) case Int8NtInstanceKey::name: return #name;
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
    case Int8NtInstanceKey::none:
    default: return nullptr;
    }
}

constexpr Int8NtInstanceKey int8_nt_instance_keys[] = {
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) Int8NtInstanceKey::name,
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
};

namespace int8_output_types {
constexpr unsigned Bf16 = 1u;
constexpr unsigned Fp16 = 2u;
} // namespace int8_output_types

} // namespace ck_tile
