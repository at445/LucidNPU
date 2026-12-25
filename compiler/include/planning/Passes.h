#ifndef LUCID_PLANNING_PASSES_H
#define LUCID_PLANNING_PASSES_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace lucid::planning {

/// Creates macro-tiling followed by one-shot module bufferization.
std::unique_ptr<mlir::Pass> createMacroTilingPass();

/// Creates the bufferizing pass with explicit tile sizes along M and N.
std::unique_ptr<mlir::Pass> createMacroTilingPass(int64_t tileM, int64_t tileN);

/// Creates independent local A/B/C tiles for memref Linalg matmuls.
std::unique_ptr<mlir::Pass> createPromotePass();

/// Registers the local-tile promotion pass.
void registerPromotePass();

/// Hoists reusable local tile allocations and their deallocations.
std::unique_ptr<mlir::Pass> createHoistAllocationsPass();

/// Registers the local allocation placement pass.
void registerHoistAllocationsPass();

/// Creates the combined match-and-pipeline pass.
std::unique_ptr<mlir::Pass> createJPipelinePass();

/// Registers the combined j-pipeline pass.
void registerJPipelinePass();

/// Registers the planning passes with mlir-opt-style command-line tools.
void registerPlanningPasses();

} // namespace lucid::planning

#endif // LUCID_PLANNING_PASSES_H
