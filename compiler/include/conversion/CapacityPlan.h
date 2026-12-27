#ifndef LUCID_CONVERSION_CAPACITY_PLAN_H
#define LUCID_CONVERSION_CAPACITY_PLAN_H

#include "analysis/BufferInfo.h"
#include "analysis/LivenessPlan.h"
#include "conversion/TargetGeometry.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>

namespace mlir {
class Pass;
}

namespace lucid::conversion {

/// Per-buffer footprint in its target pool after converting bytes to SRAM
/// rows using the target's `row_width_bytes`.
struct PoolBufferFootprint {
  unsigned bufferIndex = 0;
  mlir::Operation *rootAlloc = nullptr;
  std::string spaceName;       // e.g. "spad" or "acc"
  int64_t bytes = 0;
  int64_t rowWidthBytes = 0;
  int64_t rows = 0;
  int64_t rowAlignedBytes = 0; // rows * rowWidthBytes (actual occupied bytes)
};

/// Peak occupancy summary for one independent memory space pool.
struct SpacePeakSummary {
  std::string spaceName;
  int64_t rowWidthBytes = 0;
  int64_t capacityRows = 0;
  int64_t capacityKiB = 0;

  int64_t peakRows = 0;
  int64_t peakBytes = 0;        // sum of row-aligned bytes of peak active set
  int64_t peakLogicalBytes = 0; // sum of raw buffer bytes in peak active set
  int64_t peakStart = 0;
  int64_t peakEnd = 0;
  llvm::SmallVector<unsigned, 8> peakActiveBufferIndices;
};

/// Result of capacity planning across independent pools (SPAD and ACC are
/// never pooled together).
struct CapacityPlanData {
  llvm::SmallVector<PoolBufferFootprint, 8> footprints; // indexed by bufferIndex
  llvm::SmallVector<SpacePeakSummary, 2> spaces;

  const SpacePeakSummary *findSpaceSummary(llvm::StringRef name) const;
  int64_t getRows(unsigned bufferIndex) const {
    return footprints[bufferIndex].rows;
  }
};

/// Capacity planning analysis (hardware-dependent).
///
/// Consumes BufferInfo (role/bytes) + LivenessPlan (live intervals) and a
/// resolved perf.target_def. It converts bytes to rows per target space row
/// width, assigns roles to independent pools (A/B -> "spad", C -> "acc"),
/// computes peak occupancy with a sweep-line (exits processed before entries
/// at the same coordinate), and fails with diagnostics if peak exceeds pool
/// capacity.
///
/// Scope note: total-capacity validity only; contiguous interval availability
/// is AllocationPlan's job and per-bank peak (R5) is a later stage.
class CapacityPlanAnalysis {
public:
  static mlir::FailureOr<CapacityPlanAnalysis>
  create(mlir::ModuleOp module,
         const lucid::analysis::BufferInfoAnalysis &bufferInfo,
         const lucid::analysis::LivenessPlanAnalysis &liveness,
         const ResolvedTarget &target);

  const CapacityPlanData &getPlan() const { return plan; }
  const ResolvedTarget &getTarget() const { return *target; }

  void print(llvm::raw_ostream &os) const;

private:
  CapacityPlanData plan;
  const ResolvedTarget *target = nullptr;
};

std::unique_ptr<mlir::Pass> createCapacityPlanPass();
void registerCapacityPlanPass();

} // namespace lucid::conversion

#endif // LUCID_CONVERSION_CAPACITY_PLAN_H
