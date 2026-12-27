#ifndef LUCID_CONVERSION_LOWER_TO_PERF_H
#define LUCID_CONVERSION_LOWER_TO_PERF_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace lucid::conversion {

/// Creates the macro Perf lowering pass: promoted memref Linalg matmul IR is
/// lowered to macro Perf IR (`perf.alloc`, `perf.dma_load`, `perf.dma_store`,
/// `perf.matmul`, explicit `!perf.token` dependences and final `perf.fence`).
///
/// Pipeline inside the pass (per function):
///   BufferInfo -> LivenessPlan -> CapacityPlan -> AllocationPlan -> Perf IR.
///
/// Stops at macro Perf IR (array micro-instruction splitting is a later step).
std::unique_ptr<mlir::Pass> createLowerToPerfPass();

/// Registers the `--lower-to-perf` pass with MLIR pass registry.
void registerLowerToPerfPass();

} // namespace lucid::conversion

#endif // LUCID_CONVERSION_LOWER_TO_PERF_H
