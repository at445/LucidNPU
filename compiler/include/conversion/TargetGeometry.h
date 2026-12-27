#ifndef LUCID_CONVERSION_TARGET_GEOMETRY_H
#define LUCID_CONVERSION_TARGET_GEOMETRY_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"
#include "perf/dialect/PerfOps.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <string>

namespace mlir {
class MLIRContext;
template <typename OpTy>
class OwningOpRef;
} // namespace mlir

namespace perf {
class TargetDefOp;
} // namespace perf

namespace lucid::conversion {

/// Physical geometry of one on-chip memory space (e.g. spad, acc), extracted
/// from a `#perf.sram` entry of `perf.target_def`.
struct SramSpaceGeometry {
  std::string name;
  int64_t capacityKiB = 0;
  int64_t rowWidthBytes = 0;
  int64_t capacityRows = 0;
  int64_t banks = 0;
  std::string interleave;
  llvm::SmallVector<std::string, 4> executorKinds;
};

/// Resolved hardware target context shared by CapacityPlan, AllocationPlan
/// and LowerToPerf.
struct ResolvedTarget {
  /// Owned MLIRContext and parsed module when loaded from an external target
  /// file (-target-file=...). Kept alive alongside targetDef.
  std::shared_ptr<mlir::MLIRContext> ownedContext;
  std::shared_ptr<mlir::OwningOpRef<mlir::ModuleOp>> ownedTargetModule;
  perf::TargetDefOp targetDef;
  llvm::SmallVector<SramSpaceGeometry, 4> spaces;

  const SramSpaceGeometry *findSpace(llvm::StringRef name) const;
  int64_t getRowWidth(llvm::StringRef name) const;
  int64_t getCapacityRows(llvm::StringRef name) const;
  /// Return executor kind name ("dma_read", "dma_write", "array") for resource
  /// placement of this target, or nullptr if absent.
  std::string getExecutorKind(llvm::StringRef kind) const;
};

/// Resolve target hardware configuration for `moduleOp`:
/// 1. If `targetFile` is non-empty: parse that standalone .mlir file and find
///    exactly one `perf.target_def` in it (error if none or multiple).
/// 2. Otherwise: search `moduleOp` itself for `perf.target_def` (error if none
///    or more than one).
/// Emits error diagnostics and returns failure on any invalid condition.
mlir::FailureOr<ResolvedTarget> resolveTarget(mlir::ModuleOp moduleOp,
                                              llvm::StringRef targetFile);

} // namespace lucid::conversion

#endif // LUCID_CONVERSION_TARGET_GEOMETRY_H
