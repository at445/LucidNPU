#ifndef LUCID_ANALYSIS_BUFFER_INFO_H
#define LUCID_ANALYSIS_BUFFER_INFO_H

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>

namespace mlir {
class Pass;
} // namespace mlir

namespace lucid::analysis {

/// Which local tile role a promoted root buffer plays in linalg.matmul.
enum class BufferRole { A, B, C };

/// Where a local tile's initial value comes from before its matmul.
enum class SeedKind { Zero, Loaded };

/// How a single operation accesses a local root buffer's contents.
/// Write is a pure overwrite (does not read prior data in that buffer, e.g.
/// linalg.copy destination or linalg.fill); ReadWrite reads prior data and
/// overwrites it (e.g. linalg.matmul's accumulator output `C = C + A*B`).
enum class AccessKind { Read, Write, ReadWrite };

/// One read/write access to a tracked local root buffer, recorded by BufferInfo
/// so downstream consumers (e.g. LivenessPlan) never need to re-run alias or
/// root-tracing analysis on the IR.
struct AccessEvent {
  mlir::Operation *op = nullptr;
  /// Index of the target root in BufferInfoAnalysis::getBuffers().
  unsigned bufferIndex = 0;
  /// Lexical program-event coordinate (same coordinate system as
  /// BufferInfo::firstUse / lastUse; event occupies [pos, pos + 1)).
  int64_t pos = -1;
  AccessKind kind = AccessKind::Read;

  bool reads() const {
    return kind == AccessKind::Read || kind == AccessKind::ReadWrite;
  }
  bool writes() const {
    return kind == AccessKind::Write || kind == AccessKind::ReadWrite;
  }
};

/// Hardware-independent facts for one local root allocation (the root
/// memref::AllocOp, never a view). Target-dependent facts (SPAD/ACC pool
/// choice, row width, row count, capacity and placement) are intentionally
/// deferred to capacity checking and allocation planning.
struct BufferInfo {
  mlir::Operation *alloc = nullptr;
  /// True when this root allocation was created by `--promote` (tagged with
  /// `lucid.promoted`), false when it existed in the input IR before promote.
  bool isPromoted = false;
  BufferRole role = BufferRole::A;
  SeedKind seedKind = SeedKind::Loaded;

  int64_t bytes = 0;

  /// Conservative live interval [firstUse, lastUse) in program-event positions.
  /// Event `pos` occupies [pos, pos + 1). Adjacent half-open intervals such as
  /// [0, 2) and [2, 4) do not overlap.
  int64_t firstUse = -1;
  int64_t lastUse = -1;

  /// Nearest enclosing scf.for of the alloc site, or nullptr when the alloc
  /// is outside any scf.for within the analyzed scope.
  mlir::scf::ForOp owningLoop;

  /// External -> root copies (DMA load candidates).
  llvm::SmallVector<mlir::Operation *, 4> copyIn;
  /// Root -> external copies (DMA store candidates).
  llvm::SmallVector<mlir::Operation *, 4> copyOut;
  /// Writes that initialize this root before matmul (copy or fill). Excludes
  /// self-copies and matmul accumulation itself.
  llvm::SmallVector<mlir::Operation *, 4> initializers;
};

/// Read-only analysis of local tile buffers produced by `promote`.
///
/// Input contract: callers must run `promote` first (optionally followed by
/// `hoist-allocations`). The analysis does not promote or mutate IR, and does
/// not read perf.target_def. It records one BufferInfo per root local tile
/// allocation that feeds linalg.matmul (role, bytes, seed, live interval,
/// owning loop and copy bridges).
class BufferInfoAnalysis {
public:
  /// Analyze promoted local tiles inside `scope` (typically a func.func).
  /// Emits diagnostics and returns failure on unpromoted or inconsistent IR.
  static mlir::FailureOr<BufferInfoAnalysis>
  create(mlir::Operation *scope);

  llvm::ArrayRef<BufferInfo> getBuffers() const { return buffers; }
  /// All local-root memory accesses in lexical program order (sorted by pos).
  llvm::ArrayRef<AccessEvent> getAccesses() const { return accesses; }

  const BufferInfo *findByAlloc(mlir::Operation *alloc) const;
  /// Resolve any memref value (including views) back to its local tile record.
  const BufferInfo *findByValue(mlir::Value value) const;
  /// Index of the root in getBuffers(), or std::nullopt if not a tracked root.
  std::optional<unsigned> getBufferIndex(mlir::Operation *alloc) const;

  /// Print a human-readable summary (stdout/testing).
  void print(llvm::raw_ostream &os, bool showAccesses = false) const;

private:
  llvm::SmallVector<BufferInfo, 8> buffers;
  llvm::DenseMap<mlir::Operation *, unsigned> allocToIndex;
  llvm::SmallVector<AccessEvent, 32> accesses;
};

/// Creates the read-only `--buffer-info` inspection pass (module pass).
std::unique_ptr<mlir::Pass> createBufferInfoPass();

/// Registers the read-only `--buffer-info` inspection pass.
void registerBufferInfoPass();

} // namespace lucid::analysis

#endif // LUCID_ANALYSIS_BUFFER_INFO_H
