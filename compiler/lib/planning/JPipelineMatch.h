#ifndef LUCID_PLANNING_JPIPELINE_MATCH_H
#define LUCID_PLANNING_JPIPELINE_MATCH_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"

#include <algorithm>

namespace lucid::planning {

/// Non-owning handles captured during matching. Consume them before mutating
/// any operation referenced by this record.
struct JPipelineMatch {
  mlir::scf::ForOp outer;
  mlir::scf::ForOp inner;
  mlir::tensor::ExtractSliceOp aSlice;
  mlir::tensor::ExtractSliceOp bSlice;
  mlir::tensor::ExtractSliceOp cSlice;
  mlir::linalg::MatmulOp matmul;
  mlir::tensor::InsertSliceOp insert;
};

/// Publishes captures from the matching pass to the transform pass.
class JPipelineMatchAnalysis {
public:
  explicit JPipelineMatchAnalysis(mlir::Operation *operation);

  llvm::ArrayRef<JPipelineMatch> getMatches() const { return matches; }
  void setMatches(llvm::ArrayRef<JPipelineMatch> captures) {
    JPipelineMatch *storage = arena.Allocate<JPipelineMatch>(captures.size());
    std::uninitialized_copy(captures.begin(), captures.end(), storage);
    matches = {storage, captures.size()};
  }

private:
  // Only the lightweight match records live here. MLIR operations continue
  // to be owned by their MLIRContext, not by this arena.
  llvm::BumpPtrAllocator arena;
  llvm::ArrayRef<JPipelineMatch> matches;
};

} // namespace lucid::planning

#endif // LUCID_PLANNING_JPIPELINE_MATCH_H
