#include "conversion/AllocationPlan.h"

#include "analysis/BufferInfo.h"
#include "analysis/LivenessPlan.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <vector>

namespace {

using lucid::analysis::BufferInfo;
using lucid::analysis::LiveInterval;
using lucid::analysis::LivenessPlanAnalysis;
using lucid::conversion::AllocationPlanAnalysis;
using lucid::conversion::BufferPlacement;
using lucid::conversion::CapacityPlanData;

struct RowSpan {
  int64_t start;
  int64_t end;
};

/// Merge overlapping/adjacent physical row spans into a sorted disjoint list.
std::vector<RowSpan> mergeSpans(std::vector<RowSpan> spans) {
  llvm::sort(spans, [](const RowSpan &a, const RowSpan &b) {
    return a.start < b.start;
  });
  std::vector<RowSpan> merged;
  for (const RowSpan &s : spans) {
    if (merged.empty() || merged.back().end < s.start) {
      merged.push_back(s);
    } else {
      merged.back().end = std::max(merged.back().end, s.end);
    }
  }
  return merged;
}

/// Find whether two buffers' live interval lists overlap anywhere in time.
bool intervalsOverlap(const llvm::SmallVectorImpl<LiveInterval> &a,
                      const llvm::SmallVectorImpl<LiveInterval> &b) {
  for (const LiveInterval &ia : a)
    for (const LiveInterval &ib : b)
      if (ia.overlaps(ib))
        return true;
  return false;
}

int64_t totalFreeRowsInRange(const std::vector<RowSpan> &used, int64_t capacityRows) {
  int64_t freeRows = 0;
  int64_t cursor = 0;
  for (const RowSpan &s : used) {
    if (s.start > cursor)
      freeRows += (std::min(s.start, capacityRows) - cursor);
    cursor = std::max(cursor, s.end);
    if (cursor >= capacityRows)
      break;
  }
  if (cursor < capacityRows)
    freeRows += (capacityRows - cursor);
  return freeRows;
}

/// Compute total occupied live rows at the moment of peak concurrency, to
/// distinguish "genuinely overlapping live demand exceeds capacity" from
/// placement-order external fragmentation when allocation fails.
int64_t maxConcurrentRowsForGroup(
    const std::vector<unsigned> &placedGroupIndices,
    const llvm::SmallVectorImpl<lucid::conversion::PoolBufferFootprint> &footprints,
    const LivenessPlanAnalysis &liveness) {
  struct IdxEv { int64_t p; int64_t d; unsigned id; };
  llvm::SmallVector<IdxEv, 32> iev;
  for (unsigned idx : placedGroupIndices) {
    for (const LiveInterval &iv : liveness.getLiveness(idx)->intervals) {
      iev.push_back({iv.start, footprints[idx].rows, idx});
      iev.push_back({iv.end, -footprints[idx].rows, idx});
    }
  }
  llvm::sort(iev, [](const IdxEv &a, const IdxEv &b) {
    if (a.p != b.p) return a.p < b.p;
    return a.d < b.d;
  });
  int64_t cur = 0, peak = 0;
  llvm::DenseMap<unsigned, int> cnt;
  for (size_t i = 0; i < iev.size();) {
    int64_t t = iev[i].p;
    while (i < iev.size() && iev[i].p == t) {
      if (iev[i].d > 0) {
        if (cnt[iev[i].id]++ == 0) cur += iev[i].d;
      } else {
        if (--cnt[iev[i].id] == 0) cur += iev[i].d;
      }
      ++i;
    }
    peak = std::max(peak, cur);
  }
  return peak;
}

} // namespace

namespace lucid::conversion {

mlir::FailureOr<AllocationPlanAnalysis>
AllocationPlanAnalysis::create(mlir::ModuleOp module,
                               const lucid::analysis::BufferInfoAnalysis &bufferInfo,
                               const LivenessPlanAnalysis &liveness,
                               const CapacityPlanData &capacity) {
  AllocationPlanAnalysis result;
  result.placements.resize(capacity.footprints.size());
  result.allRootAllocs.resize(capacity.footprints.size(), nullptr);

  llvm::ArrayRef<BufferInfo> bufs = bufferInfo.getBuffers();

  // Group buffer indices by target space pool (SPAD, ACC...).
  llvm::StringMap<llvm::SmallVector<unsigned, 8>> poolIndices;
  for (const PoolBufferFootprint &fp : capacity.footprints)
    poolIndices[fp.spaceName].push_back(fp.bufferIndex);

  // Track placements per pool (filled progressively).
  llvm::DenseMap<unsigned, BufferPlacement> assigned;

  for (auto &poolEntry : poolIndices) {
    const std::string spaceName = poolEntry.getKey().str();
    const SpacePeakSummary *peakSummary = capacity.findSpaceSummary(spaceName);
    if (!peakSummary)
      continue;
    int64_t capacityRows = peakSummary->capacityRows;

    llvm::SmallVector<unsigned, 8> order = poolEntry.getValue();

    // Strategy priority: larger `rows` first, then longer total live span
    // first, then deterministic input buffer index order for ties.
    llvm::sort(order, [&](unsigned a, unsigned b) {
      int64_t ra = capacity.footprints[a].rows;
      int64_t rb = capacity.footprints[b].rows;
      if (ra != rb)
        return ra > rb;
      auto spanSum = [&](unsigned idx) {
        int64_t s = 0;
        for (const LiveInterval &iv : liveness.getLiveness(idx)->intervals)
          s += (iv.end - iv.start);
        return s;
      };
      int64_t sa = spanSum(a), sb = spanSum(b);
      if (sa != sb)
        return sa > sb;
      return a < b;
    });

    std::vector<unsigned> placedInPool;

    for (unsigned idx : order) {
      int64_t rowsNeeded = capacity.footprints[idx].rows;
      const auto &myIntervals = liveness.getLiveness(idx)->intervals;

      // Collect physical row spans occupied by already-placed buffers whose
      // live intervals overlap mine (and therefore cannot share memory with me).
      std::vector<RowSpan> conflictingSpans;
      for (unsigned otherIdx : placedInPool) {
        const BufferPlacement &other = assigned[otherIdx];
        const auto &otherIntervals =
            liveness.getLiveness(otherIdx)->intervals;
        if (intervalsOverlap(myIntervals, otherIntervals))
          conflictingSpans.push_back(RowSpan{other.baseRow, other.endRow()});
      }
      std::vector<RowSpan> used = mergeSpans(conflictingSpans);

      // Best-fit search over free intervals in [0, capacityRows):
      // pick the smallest hole that fits `rowsNeeded` (tie-break by lowest
      // starting address for determinism).
      int64_t bestStart = -1;
      int64_t bestHoleSize = -1;
      int64_t cursor = 0;
      auto tryHole = [&](int64_t hStart, int64_t hEnd) {
        int64_t hSize = hEnd - hStart;
        if (hSize >= rowsNeeded) {
          if (bestStart < 0 || hSize < bestHoleSize ||
              (hSize == bestHoleSize && hStart < bestStart)) {
            bestStart = hStart;
            bestHoleSize = hSize;
          }
        }
      };
      for (const RowSpan &s : used) {
        if (s.start > cursor)
          tryHole(cursor, std::min(s.start, capacityRows));
        cursor = std::max(cursor, s.end);
      }
      if (cursor < capacityRows)
        tryHole(cursor, capacityRows);

      if (bestStart < 0) {
        // Allocation failed to find a contiguous interval. Classify cause:
        // 1) total concurrent live demand exceeds pool capacity, or
        // 2) external fragmentation in this greedy assignment order.
        std::vector<unsigned> group = placedInPool;
        group.push_back(idx);
        int64_t concurrentDemand = maxConcurrentRowsForGroup(
            group, capacity.footprints, liveness);
        int64_t freeTotal =
            totalFreeRowsInRange(used, capacityRows);

        std::string holesDesc;
        llvm::raw_string_ostream holesOs(holesDesc);
        int64_t cursor2 = 0;
        bool firstHole = true;
        holesOs << "available hole sizes: [";
        auto emitHole = [&](int64_t hs, int64_t he) {
          if (he > hs) {
            if (!firstHole)
              holesOs << ", ";
            holesOs << (he - hs);
            firstHole = false;
          }
        };
        for (const RowSpan &s : used) {
          emitHole(cursor2, std::min(s.start, capacityRows));
          cursor2 = std::max(cursor2, s.end);
        }
        emitHole(cursor2, capacityRows);
        holesOs << "]";

        std::string failMsg;
        llvm::raw_string_ostream os(failMsg);
        if (concurrentDemand > capacityRows) {
          os << "total capacity insufficient for overlapping live buffers";
        } else {
          os << "external fragmentation: concurrent demand (" << concurrentDemand
             << " rows) fits capacity (" << capacityRows
             << " rows), but no contiguous interval of "
             << rowsNeeded << " rows is free; " << holesDesc;
        }
        (void)freeTotal;

        bufs[idx].alloc->emitError("AllocationPlan failed for space '")
            << spaceName << "' (" << rowsNeeded << " rows requested): "
            << failMsg;
        return mlir::failure();
      }

      BufferPlacement bp;
      bp.bufferIndex = idx;
      bp.rootAlloc = capacity.footprints[idx].rootAlloc;
      bp.spaceName = spaceName;
      bp.baseRow = bestStart;
      bp.rows = rowsNeeded;
      assigned[idx] = bp;
      placedInPool.push_back(idx);
    }
  }

  for (size_t i = 0; i < result.placements.size(); ++i)
    result.placements[i] = assigned[static_cast<unsigned>(i)];

  // Sanity check: no two overlapping-in-time buffers share any physical row.
  for (size_t i = 0; i < result.placements.size(); ++i) {
    for (size_t j = i + 1; j < result.placements.size(); ++j) {
      const BufferPlacement &a = result.placements[i];
      const BufferPlacement &b = result.placements[j];
      if (a.spaceName != b.spaceName)
        continue;
      bool spaceOverlap = (a.baseRow < b.endRow() && b.baseRow < a.endRow());
      if (!spaceOverlap)
        continue;
      if (intervalsOverlap(liveness.getLiveness(a.bufferIndex)->intervals,
                           liveness.getLiveness(b.bufferIndex)->intervals)) {
        module.emitError("internal AllocationPlan invariant violated: overlapping lifetimes share rows");
        return mlir::failure();
      }
    }
  }

  return result;
}

const BufferPlacement *
AllocationPlanAnalysis::getPlacement(unsigned bufferIndex) const {
  if (bufferIndex >= placements.size())
    return nullptr;
  return &placements[bufferIndex];
}

const BufferPlacement *
AllocationPlanAnalysis::getPlacement(mlir::Operation *rootAlloc) const {
  for (const BufferPlacement &p : placements)
    if (p.rootAlloc == rootAlloc)
      return &p;
  return nullptr;
}

int64_t AllocationPlanAnalysis::getHighWaterRows(llvm::StringRef spaceName) const {
  int64_t high = 0;
  for (const BufferPlacement &p : placements)
    if (p.spaceName == spaceName)
      high = std::max(high, p.endRow());
  return high;
}

void AllocationPlanAnalysis::print(llvm::raw_ostream &os) const {
  os << "AllocationPlan: placements=" << placements.size() << '\n';
  for (const BufferPlacement &p : placements) {
    os << "  buffer #" << p.bufferIndex
       << " space=" << p.spaceName
       << " base_row=" << p.baseRow
       << " rows=" << p.rows << '\n';
  }
}

namespace {

class AllocationPlanInspectPass
    : public mlir::PassWrapper<AllocationPlanInspectPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AllocationPlanInspectPass)

  mlir::Pass::Option<std::string> targetFile{
      *this, "target-file", llvm::cl::init(""),
      llvm::cl::desc("Path to standalone MLIR file containing perf.target_def")};

  AllocationPlanInspectPass() = default;
  AllocationPlanInspectPass(const AllocationPlanInspectPass &other)
      : PassWrapper(other) {
    targetFile = other.targetFile.getValue();
  }

  llvm::StringRef getArgument() const override { return "allocation-plan"; }

  llvm::StringRef getDescription() const override {
    return "Run lifetime-aware SPAD/ACC address allocation planning";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto target = lucid::conversion::resolveTarget(module, targetFile.getValue());
    if (mlir::failed(target)) {
      signalPassFailure();
      return;
    }

    for (mlir::func::FuncOp func : module.getOps<mlir::func::FuncOp>()) {
      auto bi = lucid::analysis::BufferInfoAnalysis::create(func);
      if (mlir::failed(bi)) {
        signalPassFailure();
        return;
      }
      auto lp = lucid::analysis::LivenessPlanAnalysis::create(func, *bi);
      if (mlir::failed(lp)) {
        signalPassFailure();
        return;
      }
      auto cp = CapacityPlanAnalysis::create(module, *bi, *lp, *target);
      if (mlir::failed(cp)) {
        signalPassFailure();
        return;
      }
      auto ap = AllocationPlanAnalysis::create(module, *bi, *lp, cp->getPlan());
      if (mlir::failed(ap)) {
        signalPassFailure();
        return;
      }
      llvm::outs() << "Function @" << func.getName() << ": ";
      ap->print(llvm::outs());
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createAllocationPlanPass() {
  return std::make_unique<AllocationPlanInspectPass>();
}

void registerAllocationPlanPass() {
  mlir::PassRegistration<AllocationPlanInspectPass>();
}

} // namespace lucid::conversion
