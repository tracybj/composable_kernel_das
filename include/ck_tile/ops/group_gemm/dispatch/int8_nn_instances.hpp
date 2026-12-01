// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace ck_tile {

enum class Int8NNInstanceId : int
{
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) Symbol = Id,
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
};

struct Int8NNInstance
{
    Int8NNInstanceId id;
    const char* trace_name;
};

inline constexpr Int8NNInstance int8_nn_instances[] = {
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) {Int8NNInstanceId::Symbol, Name},
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
};

constexpr const Int8NNInstance* find_int8_nn_instance(std::uint32_t id)
{
    for (const auto& instance : int8_nn_instances)
        if (static_cast<std::uint32_t>(instance.id) == id)
            return &instance;
    return nullptr;
}

} // namespace ck_tile
