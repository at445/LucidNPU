# Lowering contract

The file numbers describe artifacts, not a mandatory linear pass pipeline.
Multibuffering and pipelining are optional schedule optimizations; promotion
is the common local-tile preparation step before Perf lowering.

## Baseline

```text
1_matmul_input
  -> 2_tiled
  -> 3_bufferized
  -> 3.1_singlebuffer_promoted
  -> 3.2_singlebuffer_perf
```

This path uses a single local tile per operand. It is a valid Perf lowering
path even without overlap between DMA and array execution.

## Optimized schedules

```text
1_matmul_input
  -> 2_tiled
  -> 3_bufferized
  -> 4_multibuffer
  -> 4.1_multibuffer_promoted
  -> 4.2_multibuffer_perf

1_matmul_input
  -> 2_tiled
  -> 3_bufferized
  -> 5_pipeline
  -> 5.1_pipeline_promoted
  -> 5.2_pipeline_perf
```

The stage-4/5 handwritten files show the desired static buffer and schedule
contract, not a requirement to first promote a single-buffer IR and rewrite
its copies again. The eventual transform should choose slots and lifetimes
from the bufferized IR and then materialize the selected plan during promote.

## Artifact map

| Route | Schedule | Promoted memref | Macro Perf |
| --- | --- | --- | --- |
| Single-buffer baseline | `3_bufferized` | `3.1_singlebuffer_promoted` | `3.2_singlebuffer_perf` |
| Synchronous multibuffer | `4_multibuffer` | `4.1_multibuffer_promoted` | `4.2_multibuffer_perf` |
| Retimed pipeline | `5_pipeline` | `5.1_pipeline_promoted` | `5.2_pipeline_perf` |

The Perf files are macro Perf IR, before array-instruction splitting.

## Responsibilities

- **Bufferization**: tensor/memref conversion only; no local memory promotion.
- **Multibuffer / pipeline**: optional buffer-count, slot and schedule choices.
- **Promote**: materialize local A/B/C allocations, copy-in/zero-seed and
  copy-out, plus local deallocation where lifetimes are block-local.
- **Perf lowering**: SPAD/ACC placement and capacity checks, DMA operations,
  and explicit token dependences. Array instruction splitting is a later step.

The static `scf.if` slot selection in stages 4/5 is intentional. Memref
ping-pong `iter_args` and dynamic memref selects are not required, and would
add analysis complexity without providing additional scheduling information.
