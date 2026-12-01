# BF16 NN Decode pipeline organization

The 881 production Decode cases use three framework-facing pipeline templates:

| Pipeline | Dataflow | Production instance IDs |
|---|---|---|
| `Bf16NNMatrixPipeline<Schedule>` | CTA-shared A/B LDS rings, per-wave MMAC output ownership | 5005, 5006, 5007, 5008, 5009, 5013–5019, 6114 |
| `Bf16NNCooperativePipeline<Schedule>` | Cooperative A/B loading and complete-K output ownership | 6032, 6113 |
| `Bf16NNWavePrivatePipeline<Schedule>` | A in registers, wave-private B LDS, in-CTA K reduction | 6110 |

`gemm_pipeline_bf16_nn_pipeline.hpp` owns the shared framework traits. Legacy
`GemmPipelineV7*` and provider `Decode*Pipeline` names remain compatibility aliases;
they select the common entry type and do not add runtime dispatch. Instance IDs,
shape routing, tile geometry, wait counts, prefetch distance and epilogues stay
unchanged.

This is not a claim that all instruction schedules are identical. There are 14
internal compile-time schedule implementations (11 matrix, 2 cooperative, 1
wave-private), and 22 main structural configurations. Fixed stages/strides,
FullTile, direct output, EarlyB, operand representation and CTA traversal can add
further template specializations. Historical/manual experiment paths remain
separate from this default-production inventory.

The former Tail128 and Tail256 bodies are actually deduplicated into
`gemm_pipeline_bf16_nn_tail.hpp`. `TileN` selects wave layout and A load width;
the main loop, refill discipline and drain are shared. Separate 8 B/16 B A loads
and all original synchronization are retained. No runtime branch is introduced.

Do not collapse distinct wait/read/refill schedules without GPU ISA/resource
comparison and affected-shape correctness and paired performance validation.
The fixed archival and validation evidence live in the parent BF16 workspace,
not in this source directory.
