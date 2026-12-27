#ifndef LUCID_ANALYSIS_LIVENESS_PLAN_H
#define LUCID_ANALYSIS_LIVENESS_PLAN_H

#include "analysis/BufferInfo.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>

namespace mlir {
class Pass;
}

namespace lucid::analysis {

/// Half-open live interval [start, end) in LivenessPlan's dense memory-access
/// position coordinate system: the M leaf memory statements touching local
/// tile roots are numbered 0..M-1 in lexical order, and statement s occupies
/// slot [s, s+1). Pure SSA ops (constants, subviews) do not create slots.
struct LiveInterval {
  int64_t start = 0;
  int64_t end = 0;

  bool overlaps(const LiveInterval &other) const {
    return start < other.end && other.start < end;
  }
};

/// Lifetime facts for one root buffer (parallel to BufferInfoAnalysis::getBuffers()
/// via `bufferIndex`). Unlike a single min/max bounding box, a buffer may have
/// multiple disjoint intervals separated by dead intervals that are safe for
/// other buffers to reuse.
struct BufferLiveness {
  unsigned bufferIndex = 0;
  mlir::Operation *rootAlloc = nullptr;

  /// Sorted, disjoint, non-touching half-open intervals. Adjacent or touching
  /// intervals are merged because they have identical physical occupancy.
  llvm::SmallVector<LiveInterval, 2> intervals;

  /// Loops across whose back-edge this buffer's value is live (cross-iteration
  /// carry, i.e. next iteration reads the value produced/kept in a prior one).
  llvm::SmallVector<mlir::scf::ForOp, 2> carriedByLoops;
};

/// Lifetime analysis computed on top of BufferInfo facts.
///
/// Input contract: BufferInfo has already run (which requires `promote`).
/// Uses BufferInfo's AccessEvent table (no re-tracing of memref aliases) and
/// structured control flow (scf.for / scf.if) with backward dataflow iteration:
///   - `use`/`def` and kill/gen rules distinguish pure overwrite (Write) from
///     accumulate read+write (ReadWrite, e.g. loaded-seed matmul on C);
///   - loop back-edges are handled by fixed-point iteration, so cross-iteration
///     values remain live across the whole loop body instead of being cut off
///     by a lexical min/max box;
///   - scf.if branches propagate their own post-branch demand separately so
///     mutually exclusive branch-local buffers do not pollute each other.
///
/// Hardware-independent: does not read perf.target_def or compute row counts.
/// CapacityPlan / AllocationPlan consume the intervals and canShareMemory().
class LivenessPlanAnalysis {
public:
  static mlir::FailureOr<LivenessPlanAnalysis>
  create(mlir::Operation *scope, const BufferInfoAnalysis &bufferInfo);

  llvm::ArrayRef<BufferLiveness> getBufferLiveness() const { return liveness; }

  const BufferLiveness *getLiveness(unsigned bufferIndex) const;
  const BufferLiveness *getLiveness(mlir::Operation *rootAlloc) const;

  /// True if the two root buffers may be simultaneously live in some execution.
  bool mayBeCoLive(unsigned indexA, unsigned indexB) const;

  /// True if no intervals of the two root buffers overlap, so they may be
  /// assigned overlapping physical row intervals (when synchronous execution
  /// and matching token WAR/WAW constraints for physical reuse are emitted).
  bool canShareMemory(unsigned indexA, unsigned indexB) const;

  /// True if this buffer is live across at least one loop back-edge.
  bool isLoopCarried(unsigned bufferIndex) const;

  void print(llvm::raw_ostream &os) const;

private:
  const BufferInfoAnalysis *bufferInfo = nullptr;
  llvm::SmallVector<BufferLiveness, 8> liveness;
};

std::unique_ptr<mlir::Pass> createLivenessPlanPass();
void registerLivenessPlanPass();

} // namespace lucid::analysis

#endif // LUCID_ANALYSIS_LIVENESS_PLAN_H
