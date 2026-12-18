#ifndef LUCID_PLANNING_PASSES_H
#define LUCID_PLANNING_PASSES_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace lucid::planning {

/// Creates the target-independent macro-tiling pass with 128 x 128 tiles.
std::unique_ptr<mlir::Pass> createMacroTilingPass();

/// Creates the pass with explicit tile sizes along M and N.
std::unique_ptr<mlir::Pass> createMacroTilingPass(int64_t tileM, int64_t tileN);

/// Marks inner macro-tiled matmul loops that match the j-pipeline pattern.
std::unique_ptr<mlir::Pass> createMatchJPipelinePass();

/// Registers the PDL-based j-pipeline matcher.
void registerMatchJPipelinePass();

/// Registers the planning passes with mlir-opt-style command-line tools.
void registerPlanningPasses();

} // namespace lucid::planning

#endif // LUCID_PLANNING_PASSES_H
