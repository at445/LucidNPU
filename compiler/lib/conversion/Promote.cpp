#include "planning/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace {

mlir::MemRefType getLocalTileType(mlir::MemRefType sourceType) {
  return mlir::MemRefType::get(sourceType.getShape(),
                               sourceType.getElementType(),
                               mlir::MemRefLayoutAttrInterface{},
                               sourceType.getMemorySpace());
}

/// Find a unique copy/fill that initializes the value before the matmul.
/// Initialization is independent of storage provenance: a function argument
/// can be filled too. The caller separately decides whether that storage is a
/// reusable local tile or still needs promotion.
mlir::Operation *findInitializer(mlir::linalg::MatmulOp matmul,
                                 mlir::Value tile,
                                 const mlir::DominanceInfo &dominance) {
  // A pre-allocated slot (multibuffer / pipeline) may have multiple writes
  // across prologue, epilogue and conditional branches. Among writes that
  // strictly dominate this matmul, all lie on a single dominator chain, so
  // picking the one not dominated by any other candidate yields the closest
  // (most recent) dominating initializer.
  mlir::Operation *closest = nullptr;
  for (mlir::Operation *user : tile.getUsers()) {
    if (llvm::isa<mlir::memref::DeallocOp>(user))
      continue;
    bool isInitializer = false;
    if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(user)) {
      isInitializer = copy.getDpsInitOperand(0)->get() == tile;
    } else if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(user)) {
      isInitializer = fill.getDpsInitOperand(0)->get() == tile;
    } else if (auto copy = llvm::dyn_cast<mlir::memref::CopyOp>(user)) {
      isInitializer = copy.getTarget() == tile;
    } else if (llvm::isa<mlir::linalg::MatmulOp>(user)) {
      continue;
    } else {
      // Arbitrary writes, escapes and loop-carried uses need alias/lifetime
      // analysis that is intentionally outside this first promote subset.
      return nullptr;
    }

    if (!isInitializer || !dominance.properlyDominates(user, matmul))
      continue;
    if (!closest || dominance.properlyDominates(closest, user))
      closest = user;
  }
  return closest;
}

bool isZero(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto attr = llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue()))
    return attr.getValue().isZero();
  if (auto attr = llvm::dyn_cast<mlir::FloatAttr>(constant.getValue()))
    return attr.getValue().isZero();
  return false;
}

mlir::Value getMemrefRoot(mlir::Value value,
                          llvm::SmallPtrSetImpl<mlir::Value> &visited) {
  if (!visited.insert(value).second)
    return {};
  if (auto view = value.getDefiningOp<mlir::ViewLikeOpInterface>())
    return getMemrefRoot(view.getViewSource(), visited);
  if (auto arg = llvm::dyn_cast<mlir::BlockArgument>(value)) {
    auto loop = llvm::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getOwner() != loop.getBody() || arg.getArgNumber() == 0)
      return {};
    // Follow the initial value of this iter_arg. A yielded value is a loop
    // result, not the block argument itself, so comparing the two would stop
    // at every outer loop boundary.
    return getMemrefRoot(loop.getInitArgs()[arg.getArgNumber() - 1], visited);
  }
  return value;
}

bool isZeroFilled(mlir::Value value, mlir::linalg::MatmulOp matmul,
                  const mlir::DominanceInfo &dominance) {
  llvm::SmallPtrSet<mlir::Value, 8> visited;
  mlir::Value root = getMemrefRoot(value, visited);
  if (!root || !root.getDefiningOp<mlir::memref::AllocOp>())
    return false;
  return llvm::any_of(root.getUsers(), [&](mlir::Operation *user) {
    auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(user);
    return fill && fill.getDpsInitOperand(0)->get() == root &&
           isZero(fill.getDpsInputOperand(0)->get()) &&
           dominance.properlyDominates(fill, matmul);
  });
}

bool sameViewGeometry(mlir::Value lhs, mlir::Value rhs) {
  if (lhs == rhs)
    return true;
  auto lhsView = lhs.getDefiningOp<mlir::memref::SubViewOp>();
  auto rhsView = rhs.getDefiningOp<mlir::memref::SubViewOp>();
  return lhsView && rhsView && lhsView.getSource() == rhsView.getSource() &&
         lhsView.getMixedOffsets() == rhsView.getMixedOffsets() &&
         lhsView.getMixedSizes() == rhsView.getMixedSizes() &&
         lhsView.getMixedStrides() == rhsView.getMixedStrides() &&
         lhsView.getType() == rhsView.getType();
}

bool hasWriteback(mlir::linalg::MatmulOp matmul, mlir::Value local,
                  mlir::Value original) {
  for (mlir::Operation *op = matmul->getNextNode(); op;
       op = op->getNextNode()) {
    mlir::Value source, destination;
    if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(op)) {
      source = copy.getDpsInputOperand(0)->get();
      destination = copy.getDpsInitOperand(0)->get();
    } else if (auto copy = llvm::dyn_cast<mlir::memref::CopyOp>(op)) {
      source = copy.getSource();
      destination = copy.getTarget();
    } else {
      continue;
    }
    if (source == local && sameViewGeometry(destination, original))
      return true;
  }
  return false;
}

void emitWriteback(mlir::linalg::MatmulOp matmul, mlir::Value local,
                   mlir::Value original) {
  mlir::IRRewriter rewriter(matmul->getContext());
  rewriter.setInsertionPointAfter(matmul);
  mlir::linalg::CopyOp::create(rewriter, matmul.getLoc(),
                               mlir::ValueRange{local},
                               mlir::ValueRange{original});
}

class PromotePass
    : public mlir::PassWrapper<PromotePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromotePass)

  mlir::StringRef getArgument() const override { return "promote"; }

  mlir::StringRef getDescription() const override {
    return "Promote tiled Linalg matmul operands to independent local tiles";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::linalg::LinalgDialect,
                    mlir::memref::MemRefDialect>();
  }

private:
  void runOnOperation() override {
    llvm::SmallVector<mlir::linalg::MatmulOp> matmuls;
    getOperation().walk([&](mlir::linalg::MatmulOp op) {
      matmuls.push_back(op);
    });

    mlir::DominanceInfo dominance(getOperation());
    for (mlir::linalg::MatmulOp matmul : matmuls) {
      if (mlir::failed(promoteInput(matmul, matmul.getDpsInputOperand(0), dominance)) ||
          mlir::failed(promoteInput(matmul, matmul.getDpsInputOperand(1), dominance))) {
        signalPassFailure();
        return;
      }
      promoteAccumulator(matmul, dominance);
    }

    removeSelfCopies();
    emitLocalDeallocs();
  }

  mlir::memref::AllocOp allocateLocal(mlir::linalg::MatmulOp matmul,
                                      mlir::MemRefType sourceType) {
    mlir::IRRewriter rewriter(matmul);
    auto local = mlir::memref::AllocOp::create(rewriter, matmul.getLoc(),
                                               getLocalTileType(sourceType));
    // Distinguish staging tiles created by promote from pre-existing user or
    // schedule allocations (multibuffer slots, loop accumulators) that promote
    // merely reuses. Lowering treats the two with distinct lifetime/DMA rules.
    local->setAttr("lucid.promoted", rewriter.getBoolAttr(true));
    localAllocs.insert(local.getOperation());
    return local;
  }

  void createZeroInit(mlir::linalg::MatmulOp matmul, mlir::Value local) {
    auto type = llvm::cast<mlir::MemRefType>(local.getType());
    matmul->setAttr("lucid.seed",
                    mlir::StringAttr::get(matmul->getContext(), "zero"));
    mlir::IRRewriter rewriter(matmul);
    auto zero = mlir::arith::ConstantOp::create(
        rewriter, matmul.getLoc(), rewriter.getZeroAttr(type.getElementType()));
    mlir::linalg::FillOp::create(rewriter, matmul.getLoc(),
                                 mlir::ValueRange{zero},
                                 mlir::ValueRange{local});
  }

  mlir::LogicalResult promoteInput(mlir::linalg::MatmulOp matmul,
                                   mlir::OpOperand *operand,
                                   const mlir::DominanceInfo &dominance) {
    mlir::Value source = operand->get();
    auto type = llvm::dyn_cast<mlir::MemRefType>(source.getType());
    if (!type || !type.hasStaticShape())
      return mlir::success();

    if (source.getDefiningOp<mlir::memref::AllocOp>()) {
      auto *initializer = findInitializer(matmul, source, dominance);
      if (!initializer)
        return matmul.emitError()
               << "matmul input buffer is allocated but not initialized";
      if (llvm::isa<mlir::linalg::CopyOp, mlir::memref::CopyOp>(initializer))
        return mlir::success();
    }

    mlir::memref::AllocOp local = allocateLocal(matmul, type);
    mlir::IRRewriter rewriter(matmul);
    mlir::linalg::CopyOp::create(rewriter, matmul.getLoc(),
                                 mlir::ValueRange{source},
                                 mlir::ValueRange{local.getResult()});
    operand->set(local.getResult());
    return mlir::success();
  }

  void removeSelfCopies() {
    getOperation().walk([&](mlir::memref::CopyOp copy) {
      if (copy.getSource() == copy.getTarget())
        copy.erase();
    });
  }

  void emitCInit(mlir::linalg::MatmulOp matmul, mlir::Value original,
                 mlir::Value local) {
    matmul->setAttr("lucid.seed",
                    mlir::StringAttr::get(matmul->getContext(), "loaded"));
    mlir::IRRewriter rewriter(matmul);
    mlir::linalg::CopyOp::create(rewriter, matmul.getLoc(),
                                 mlir::ValueRange{original},
                                 mlir::ValueRange{local});
  }

  void promoteAccumulator(mlir::linalg::MatmulOp matmul,
                          const mlir::DominanceInfo &dominance) {
    mlir::Value original = matmul.getDpsInitOperand(0)->get();
    auto type = llvm::dyn_cast<mlir::MemRefType>(original.getType());
    if (!type || !type.hasStaticShape())
      return;

    // 1. Select or create the local C storage bridge.
    mlir::Value local = original;
    if (!original.getDefiningOp<mlir::memref::AllocOp>())
      local = allocateLocal(matmul, type).getResult();
    const bool createdLocal = local != original;

    // 2. Reuse an existing local initialization, or provide a zero/loaded seed.
    if (auto *initializer = findInitializer(matmul, local, dominance)) {
      bool isFill = llvm::isa<mlir::linalg::FillOp>(initializer);
      if (isFill) {
        auto fillOp = llvm::cast<mlir::linalg::FillOp>(initializer);
        if (!isZero(fillOp.getDpsInputOperand(0)->get())) {
          matmul.emitError(
              "non-zero fill initializer for C is not supported; only zero "
              "fill (zero seed) or external copy-in (loaded seed) is supported");
          signalPassFailure();
          return;
        }
      }
      llvm::StringRef seed = isFill ? "zero" : "loaded";
      matmul->setAttr("lucid.seed",
                      mlir::StringAttr::get(matmul->getContext(), seed));
    } else if (isZeroFilled(original, matmul, dominance)) {
      createZeroInit(matmul, local);
    } else {
      emitCInit(matmul, original, local);
    }
    matmul.getDpsInitOperand(0)->set(local);

    // 3. Only a newly created staging C needs a new output bridge.
    if (createdLocal && !hasWriteback(matmul, local, original))
      emitWriteback(matmul, local, original);
  }

  void emitLocalDeallocs() {
    for (mlir::Operation *operation : localAllocs) {
      auto alloc = llvm::cast<mlir::memref::AllocOp>(operation);
      if (alloc->use_empty())
        continue;
      mlir::Block *block = alloc->getBlock();
      bool hasDealloc = false;
      bool escapes = false;
      mlir::Operation *lastUser = nullptr;
      for (mlir::Operation *user : alloc->getUsers()) {
        if (user->getBlock() != block) {
          escapes = true;
          break;
        }
        if (auto dealloc = llvm::dyn_cast<mlir::memref::DeallocOp>(user)) {
          hasDealloc = true;
          continue;
        }
        if (!lastUser || lastUser->isBeforeInBlock(user))
          lastUser = user;
      }
      // A cross-block lifetime belongs to multibuffer/pipeline or a later
      // ownership pass. Do not guess an early deallocation point for it.
      if (escapes || hasDealloc || !lastUser)
        continue;
      mlir::IRRewriter rewriter(alloc->getContext());
      rewriter.setInsertionPointAfter(lastUser);
      mlir::memref::DeallocOp::create(rewriter, alloc.getLoc(),
                                      alloc.getResult());
    }
    localAllocs.clear();
  }

  llvm::SmallPtrSet<mlir::Operation *, 8> localAllocs;
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createPromotePass() {
  return std::make_unique<PromotePass>();
}

void lucid::planning::registerPromotePass() {
  mlir::PassRegistration<PromotePass>();
}
