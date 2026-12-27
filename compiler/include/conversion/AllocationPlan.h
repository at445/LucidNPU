#ifndef LUCID_CONVERSION_ALLOCATION_PLAN_H
#define LUCID_CONVERSION_ALLOCATION_PLAN_H

#include "conversion/CapacityPlan.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <string>

namespace mlir {
class Pass;
}

namespace lucid::conversion {

/// Physical row placement for one root local buffer: occupies contiguous rows
/// `[baseRow, baseRow + rows)` in `#perf.space<spaceName, baseRow, rows>`.
struct BufferPlacement {
  unsigned bufferIndex = 0;
  mlir::Operation *rootAlloc = nullptr;
  std::string spaceName;
  int64_t baseRow = -1;
  int64_t rows = 0;

  int64_t endRow() const { return baseRow + rows; }
};

/// Address assignment plan produced after LivenessPlan and CapacityPlan.
///
/// Uses lifetime-aware best-fit allocation: buffers are ordered by priority
/// (larger row footprint and longer lifetime span first), and each is placed
/// in the smallest free contiguous row interval that avoids every buffer
/// whose live intervals overlap its own.
///
/// Failure modes are distinguished explicitly (per strategy §7.4):
///  - total capacity insufficient (rejected earlier by CapacityPlan, also
///    defended here); or
///  - external fragmentation: total free rows suffice, but no single free
///    contiguous interval of the requested size exists for that assignment
///    order.
class AllocationPlanAnalysis {
public:
  static mlir::FailureOr<AllocationPlanAnalysis>
  create(mlir::ModuleOp module,
         const lucid::analysis::BufferInfoAnalysis &bufferInfo,
         const lucid::analysis::LivenessPlanAnalysis &liveness,
         const CapacityPlanData &capacity);

  llvm::ArrayRef<BufferPlacement> getPlacements() const { return placements; }
  const BufferPlacement *getPlacement(unsigned bufferIndex) const;
  const BufferPlacement *getPlacement(mlir::Operation *rootAlloc) const;
  int64_t getHighWaterRows(llvm::StringRef spaceName) const;

  void print(llvm::raw_ostream &os) const;

private:
  llvm::SmallVector<BufferPlacement, 8> placements;
  llvm::SmallVector<mlir::Operation *, 8> allRootAllocs;
};

std::unique_ptr<mlir::Pass> createAllocationPlanPass();
void registerAllocationPlanPass();

} // namespace lucid::conversion

#endif // LUCID_CONVERSION_ALLOCATION_PLAN_H
