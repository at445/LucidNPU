#include "planning/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace {

/// Reuses independent local tile storage across loop iterations. Allocation
/// placement and invariant matmul-input initialization are separate decisions:
/// an allocation may move farther than the writes that initialize its contents.
class HoistAllocationsPass
    : public mlir::PassWrapper<HoistAllocationsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HoistAllocationsPass)

  mlir::StringRef getArgument() const override { return "hoist-allocations"; }

  mlir::StringRef getDescription() const override {
    return "Hoist reusable local tile storage and invariant matmul inputs";
  }

private:
  void runOnOperation() override {
    llvm::SmallVector<mlir::scf::ForOp, 8> loops;
    getOperation().walk(
        [&](mlir::scf::ForOp loop) { loops.push_back(loop); });

    // Hoisting moves operations between existing loops; it never creates or
    // erases a loop, so this list remains valid throughout the fixed point.
    bool changed;
    do {
      changed = false;

      // Post-order performs the whole canonical i/j transformation in one
      // round. The outer fixed-point loop also handles less regular nesting.
      for (mlir::scf::ForOp loop : llvm::reverse(loops)) {
        if (mlir::failed(hoistStorage(loop, changed))) {
          signalPassFailure();
          return;
        }
        while (hoistInvariantInputs(loop))
          changed = true;
      }
    } while (changed);

    if (mlir::failed(mlir::verify(getOperation())))
      signalPassFailure();
  }

  mlir::FailureOr<mlir::memref::DeallocOp>
  getUniqueDealloc(mlir::memref::AllocOp alloc) {
    mlir::memref::DeallocOp result;
    for (mlir::Operation *user : alloc->getUsers()) {
      auto dealloc = llvm::dyn_cast<mlir::memref::DeallocOp>(user);
      if (!dealloc)
        continue;
      if (result)
        return alloc.emitError(
            "local tile allocation must have exactly one deallocation");
      result = dealloc;
    }
    if (!result)
      return alloc.emitError("local tile allocation has no deallocation");
    return result;
  }

  bool isSupportedTileUse(mlir::Operation *user, mlir::Value buffer) {
    if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(user))
      return copy.getDpsInputOperand(0)->get() == buffer ||
             copy.getDpsInitOperand(0)->get() == buffer;
    if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(user))
      return fill.getDpsInitOperand(0)->get() == buffer;
    return llvm::isa<mlir::linalg::MatmulOp>(user);
  }

  bool canExtendStorageLifetime(mlir::memref::AllocOp alloc,
                                mlir::memref::DeallocOp dealloc,
                                mlir::scf::ForOp loop) {
    if (dealloc->getBlock() != loop.getBody() || !alloc.getDynamicSizes().empty())
      return false;

    for (mlir::Operation *user : alloc->getUsers()) {
      if (user == dealloc.getOperation())
        continue;
      if (!loop->isProperAncestor(user) || !isSupportedTileUse(user, alloc))
        return false;
      if (user->getBlock() == loop.getBody() &&
          dealloc->isBeforeInBlock(user))
        return false;
    }
    return true;
  }

  mlir::LogicalResult hoistStorage(mlir::scf::ForOp loop, bool &changed) {
    llvm::SmallVector<mlir::memref::AllocOp, 4> allocations;
    for (auto alloc : loop.getBody()->getOps<mlir::memref::AllocOp>())
      allocations.push_back(alloc);

    for (auto alloc : allocations) {
      auto dealloc = getUniqueDealloc(alloc);
      if (mlir::failed(dealloc))
        return mlir::failure();
      if (!canExtendStorageLifetime(alloc, *dealloc, loop))
        continue;

      alloc->moveBefore(loop);
      (*dealloc)->moveAfter(loop);
      changed = true;
    }
    return mlir::success();
  }

  /// Collects in-loop subviews whose full operand dependencies are invariant.
  /// Values defined outside the loop need no collection. Any other in-loop
  /// definition, including an induction-variable block argument, is rejected.
  bool collectInvariantSubviews(
      mlir::Value value, mlir::scf::ForOp loop,
      llvm::SmallPtrSetImpl<mlir::Operation *> &visited,
      llvm::SmallVectorImpl<mlir::memref::SubViewOp> &invariants) {
    mlir::Region *valueRegion = value.getParentRegion();
    if (valueRegion != &loop.getRegion() &&
        !loop.getRegion().isAncestor(valueRegion))
      return true;

    auto subview = value.getDefiningOp<mlir::memref::SubViewOp>();
    if (!subview || !loop->isProperAncestor(subview) ||
        !visited.insert(subview).second)
      return false;
    for (mlir::Value operand : subview->getOperands())
      if (!collectInvariantSubviews(operand, loop, visited, invariants))
        return false;
    invariants.push_back(subview);
    return true;
  }

  mlir::linalg::MatmulOp
  getSingleMatmulInputUse(mlir::Value buffer, mlir::scf::ForOp loop) {
    mlir::linalg::MatmulOp result;
    for (mlir::Operation *user : buffer.getUsers()) {
      if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(user)) {
        if (copy.getDpsInitOperand(0)->get() != buffer)
          return {};
        continue;
      }
      if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(user)) {
        if (fill.getDpsInitOperand(0)->get() != buffer)
          return {};
        continue;
      }
      if (llvm::isa<mlir::memref::DeallocOp>(user))
        continue;

      auto matmul = llvm::dyn_cast<mlir::linalg::MatmulOp>(user);
      if (!matmul || result || !loop->isProperAncestor(matmul) ||
          (matmul.getDpsInputOperand(0)->get() != buffer &&
           matmul.getDpsInputOperand(1)->get() != buffer))
        return {};
      result = matmul;
    }
    return result;
  }

  bool isInvariantScalar(mlir::Value value, mlir::scf::ForOp loop) {
    mlir::Region *region = value.getParentRegion();
    return region != &loop.getRegion() && !loop.getRegion().isAncestor(region);
  }

  bool hoistInputInitialization(mlir::Value buffer, mlir::scf::ForOp loop) {
    auto alloc = buffer.getDefiningOp<mlir::memref::AllocOp>();
    if (!alloc || alloc->getBlock() != loop->getBlock())
      return false;
    auto matmul = getSingleMatmulInputUse(buffer, loop);
    if (!matmul)
      return false;

    // Start at the last write before this matmul. Other inputs' copies may
    // separate the initializations; they are not part of this buffer's group.
    llvm::SmallVector<mlir::Operation *, 4> initialization;
    bool foundLastWrite = false;
    auto it = mlir::Block::iterator(matmul);
    while (it != loop.getBody()->begin()) {
      mlir::Operation *candidate = &*std::prev(it);
      it = mlir::Block::iterator(candidate);
      bool writesBuffer = false;
      if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(candidate))
        writesBuffer = copy.getDpsInitOperand(0)->get() == buffer;
      else if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(candidate))
        writesBuffer = fill.getDpsInitOperand(0)->get() == buffer;
      if (!writesBuffer)
        continue;
      foundLastWrite = true;
      initialization.push_back(candidate);
    }
    if (!foundLastWrite)
      return false;
    std::reverse(initialization.begin(), initialization.end());

    llvm::SmallPtrSet<mlir::Operation *, 4> visited;
    llvm::SmallVector<mlir::memref::SubViewOp, 4> invariants;
    for (mlir::Operation *op : initialization) {
      if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(op)) {
        mlir::Value source = copy.getDpsInputOperand(0)->get();
        if (!collectInvariantSubviews(source, loop, visited, invariants))
          return false;
      } else {
        auto fill = llvm::cast<mlir::linalg::FillOp>(op);
        if (!isInvariantScalar(fill.getDpsInputOperand(0)->get(), loop))
          return false;
      }
    }

    // Keep the complete numerical initialization sequence intact. For example,
    // copy followed by fill is moved as copy followed by fill, not as two
    // independent LICM candidates. Either A or B can use this path.
    for (auto subview : invariants)
      subview->moveBefore(loop);
    for (mlir::Operation *op : initialization)
      op->moveBefore(loop);
    return true;
  }

  bool hoistInvariantInputs(mlir::scf::ForOp loop) {
    llvm::SmallVector<mlir::linalg::MatmulOp, 2> matmuls;
    for (auto matmul : loop.getBody()->getOps<mlir::linalg::MatmulOp>())
      matmuls.push_back(matmul);
    for (auto matmul : matmuls)
      for (mlir::OpOperand *input : matmul.getDpsInputOperands())
        if (hoistInputInitialization(input->get(), loop))
          return true;
    return false;
  }
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createHoistAllocationsPass() {
  return std::make_unique<HoistAllocationsPass>();
}

void lucid::planning::registerHoistAllocationsPass() {
  mlir::PassRegistration<HoistAllocationsPass>();
}
