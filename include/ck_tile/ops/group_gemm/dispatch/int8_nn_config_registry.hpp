// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.hpp"

namespace ck_tile {

inline const char* int8_nn_instance_name(Int8NNInstanceId id)
{
    const auto* instance = find_int8_nn_instance(static_cast<std::uint32_t>(id));
    return instance ? instance->trace_name : "invalid";
}

template <typename OutDataType = bf16_t, class Args>
inline float launch_int8_nn_instance(Int8NNInstanceId id, const Args& args, const stream_config& s)
{
    switch (id)
    {
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) \
    case Int8NNInstanceId::Symbol: { __VA_ARGS__ }
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
    }
    return launch_int8_nn_mmac<OutDataType>(args, s);
}

} // namespace ck_tile
