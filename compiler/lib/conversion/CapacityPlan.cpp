#include "conversion/CapacityPlan.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

namespace {

using lucid::analysis::BufferInfo;
using lucid::analysis::BufferRole;
using lucid::analysis::LiveInterval;
using lucid::conversion::CapacityPlanAnalysis;
using lucid::conversion::CapacityPlanData;
using lucid::conversion::PoolBufferFootprint;
using lucid::conversion::ResolvedTarget;
using lucid::conversion::SpacePeakSummary;

std::string poolForRole(BufferRole role) {
  return role == BufferRole::C ? "acc" : "spad";
}

struct SweepEvent {
  int64_t pos;
  // delta = +rows on interval start, -rows on interval end.
  int64_t delta;
  unsigned bufferIndex;
};

/// Run sweep-line on a single pool (selected buffer indices) using their
/// interval lists from LivenessPlan. Returns the peak summary and whether a
/// buffer is present in any interval simultaneously with itself from multiple
/// entries (deduplicated by active set tracking).
SpacePeakSummary computePoolPeak(
    const std::string &spaceName, const ResolvedTarget &target,
    const llvm::SmallVectorImpl<PoolBufferFootprint> &footprints,
    const llvm::SmallVectorImpl<unsigned> &poolIndices,
    const lucid::analysis::LivenessPlanAnalysis &liveness) {
  SpacePeakSummary summary;
  summary.spaceName = spaceName;
  const lucid::conversion::SramSpaceGeometry *geom = target.findSpace(spaceName);
  summary.rowWidthBytes = geom->rowWidthBytes;
  summary.capacityRows = geom->capacityRows;
  summary.capacityKiB = geom->capacityKiB;

  llvm::SmallVector<SweepEvent, 32> events;
  for (unsigned idx : poolIndices) {
    const auto *bl = liveness.getLiveness(idx);
    int64_t rows = footprints[idx].rows;
    for (const LiveInterval &iv : bl->intervals) {
      if (iv.end <= iv.start)
        continue;
      events.push_back(SweepEvent{iv.start, rows, idx});
      events.push_back(SweepEvent{iv.end, -rows, idx});
    }
  }

  // Sort: primary by position ascending; secondary exits (delta < 0) BEFORE
  // entries (delta > 0) at the same coordinate so touching half-open intervals
  // [0, 2) and [2, 4) never produce a false simultaneous peak.
  llvm::sort(events, [](const SweepEvent &a, const SweepEvent &b) {
    if (a.pos != b.pos)
      return a.pos < b.pos;
    bool aExit = a.delta < 0, bExit = b.delta < 0;
    if (aExit != bExit)
      return aExit; // exits first
    return a.delta < b.delta;
  });

  llvm::DenseMap<unsigned, int> activeCounts;
  llvm::SmallVector<unsigned, 8> currentActive;
  int64_t currentRows = 0;

  size_t i = 0;
  while (i < events.size()) {
    int64_t t = events[i].pos;

    // Process all events at coordinate t (already sorted with exits first).
    size_t j = i;
    while (j < events.size() && events[j].pos == t) {
      int64_t delta = events[j].delta;
      unsigned idx = events[j].bufferIndex;
      if (delta > 0) {
        if (activeCounts[idx]++ == 0) {
          currentActive.push_back(idx);
          currentRows += delta;
        }
      } else {
        auto it = activeCounts.find(idx);
        if (it != activeCounts.end() && it->second > 0) {
          if (--it->second == 0) {
            currentActive.erase(llvm::find(currentActive, idx));
            currentRows += delta;
          }
        }
      }
      ++j;
    }
    llvm::sort(currentActive);

    // Record peak strictly inside or after this time boundary. Since exits at
    // t already removed buffers whose interval ended at t, the state after
    // processing coordinate t applies to the open interval (t, nextT).
    if (j < events.size() && events[j].pos > t && currentRows > summary.peakRows) {
      summary.peakRows = currentRows;
      summary.peakStart = t;
      summary.peakEnd = events[j].pos;
      summary.peakActiveBufferIndices = currentActive;
      summary.peakBytes = 0;
      summary.peakLogicalBytes = 0;
      for (unsigned idx : currentActive) {
        summary.peakBytes += footprints[idx].rowAlignedBytes;
        summary.peakLogicalBytes += footprints[idx].bytes;
      }
    }
    // Handle trailing non-empty active state (intervals shouldn't leave any).
    if (j == events.size() && currentRows > summary.peakRows) {
      summary.peakRows = currentRows;
      summary.peakStart = t;
      summary.peakEnd = t + 1;
      summary.peakActiveBufferIndices = currentActive;
    }
    i = j;
  }
  return summary;
}

} // namespace

namespace lucid::conversion {

const SpacePeakSummary *
CapacityPlanData::findSpaceSummary(llvm::StringRef name) const {
  for (const SpacePeakSummary &s : spaces)
    if (s.spaceName == name)
      return &s;
  return nullptr;
}

mlir::FailureOr<CapacityPlanAnalysis>
CapacityPlanAnalysis::create(mlir::ModuleOp module,
                             const lucid::analysis::BufferInfoAnalysis &bufferInfo,
                             const lucid::analysis::LivenessPlanAnalysis &liveness,
                             const ResolvedTarget &target) {
  CapacityPlanAnalysis result;
  result.target = &target;

  llvm::SmallVector<BufferInfo> bufs(bufferInfo.getBuffers().begin(),
                                     bufferInfo.getBuffers().end());
  result.plan.footprints.resize(bufs.size());
  llvm::StringMap<llvm::SmallVector<unsigned, 8>> poolBuffers;

  for (unsigned i = 0; i < bufs.size(); ++i) {
    const BufferInfo &b = bufs[i];
    std::string pool = poolForRole(b.role);
    const SramSpaceGeometry *geom = target.findSpace(pool);
    if (!geom) {
      b.alloc->emitError("target has no memory space '")
          << pool << "' required for local tile role";
      return mlir::failure();
    }
    PoolBufferFootprint fp;
    fp.bufferIndex = i;
    fp.rootAlloc = b.alloc;
    fp.spaceName = pool;
    fp.bytes = b.bytes;
    fp.rowWidthBytes = geom->rowWidthBytes;
    fp.rows = (b.bytes + geom->rowWidthBytes - 1) / geom->rowWidthBytes;
    fp.rowAlignedBytes = fp.rows * geom->rowWidthBytes;
    result.plan.footprints[i] = fp;
    poolBuffers[pool].push_back(i);
  }

  // Compute per-pool peak and check against that pool's capacity.
  bool capacityExceeded = false;
  for (auto &entry : poolBuffers) {
    SpacePeakSummary summary = computePoolPeak(
        entry.getKey().str(), target, result.plan.footprints,
        entry.getValue(), liveness);
    result.plan.spaces.push_back(summary);

    if (summary.peakRows > summary.capacityRows) {
      mlir::Location diagLoc = bufs[summary.peakActiveBufferIndices.empty()
                                       ? 0
                                       : summary.peakActiveBufferIndices.front()]
                                     .alloc->getLoc();
      auto diag = mlir::emitError(diagLoc)
                  << "SPAD/ACC capacity exceeded in space '" << summary.spaceName
                  << "': peak requires " << summary.peakRows << " rows ("
                  << (summary.peakRows * summary.rowWidthBytes) << " B aligned / "
                  << summary.peakLogicalBytes << " B raw), capacity is "
                  << summary.capacityRows << " rows (" << summary.capacityKiB
                  << " KiB), missing "
                  << (summary.peakRows - summary.capacityRows) << " rows";
      diag << "; see attached notes for peak active buffers";
      for (size_t k = 0; k < summary.peakActiveBufferIndices.size(); ++k) {
        unsigned bi = summary.peakActiveBufferIndices[k];
        diag.attachNote(bufs[bi].alloc->getLoc())
            << "peak active buffer #" << k << ": role "
            << (bufs[bi].role == BufferRole::A ? "A" : bufs[bi].role == BufferRole::B ? "B" : "C")
            << ", " << result.plan.footprints[bi].rows << " rows ("
            << result.plan.footprints[bi].bytes << " B)";
      }
      capacityExceeded = true;
    }
  }
  if (capacityExceeded)
    return mlir::failure();

  // Also fail if individual pre-checked target pool missing (already handled).
  return result;
}

void CapacityPlanAnalysis::print(llvm::raw_ostream &os) const {
  os << "CapacityPlan: spaces=" << plan.spaces.size() << '\n';
  for (const SpacePeakSummary &s : plan.spaces) {
    os << "  space=" << s.spaceName
       << " peak_rows=" << s.peakRows
       << " capacity_rows=" << s.capacityRows
       << " peak_bytes=" << s.peakBytes
       << " peak_active=[";
    for (size_t i = 0; i < s.peakActiveBufferIndices.size(); ++i) {
      if (i)
        os << ", ";
      os << "#" << s.peakActiveBufferIndices[i];
    }
    os << "] ok=" << (s.peakRows <= s.capacityRows ? "yes" : "no") << '\n';
  }
  for (const PoolBufferFootprint &fp : plan.footprints) {
    os << "  buffer #" << fp.bufferIndex
       << " space=" << fp.spaceName
       << " bytes=" << fp.bytes
       << " row_bytes=" << fp.rowWidthBytes
       << " rows=" << fp.rows << '\n';
  }
}

namespace {

class CapacityPlanInspectPass
    : public mlir::PassWrapper<CapacityPlanInspectPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CapacityPlanInspectPass)

  mlir::Pass::Option<std::string> targetFile{
      *this, "target-file", llvm::cl::init(""),
      llvm::cl::desc("Path to standalone MLIR file containing perf.target_def")};

  CapacityPlanInspectPass() = default;
  CapacityPlanInspectPass(const CapacityPlanInspectPass &other)
      : PassWrapper(other) {
    targetFile = other.targetFile.getValue();
  }

  llvm::StringRef getArgument() const override { return "capacity-plan"; }

  llvm::StringRef getDescription() const override {
    return "Run BufferInfo, LivenessPlan and SPAD/ACC capacity planning";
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
      llvm::outs() << "Function @" << func.getName() << ": ";
      cp->print(llvm::outs());
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createCapacityPlanPass() {
  return std::make_unique<CapacityPlanInspectPass>();
}

void registerCapacityPlanPass() {
  mlir::PassRegistration<CapacityPlanInspectPass>();
}

} // namespace lucid::conversion
