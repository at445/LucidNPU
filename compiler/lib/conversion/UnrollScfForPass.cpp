#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

namespace {

/// Test/verification helper pass: fully unrolls constant-bound scf.for loops
/// and runs canonicalization patterns so index expressions (divui/remui/cmpi)
/// fold to arith.constant and constant-condition scf.if ops simplify.
/// Useful for feeding SCF programs to simulators/verifiers that expand
/// static scf.for / constant scf.if into straight-line IR.
class UnrollScfForPass
    : public mlir::PassWrapper<UnrollScfForPass, mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnrollScfForPass)

  llvm::StringRef getArgument() const override { return "unroll-scf-for"; }
  llvm::StringRef getDescription() const override {
    return "Fully unroll constant-bound scf.for loops and fold index constants";
  }

  void runOnOperation() override {
    mlir::ModuleOp mod = getOperation();
    bool changed = true;
    int rounds = 0;
    while (changed && rounds++ < 20) {
      changed = false;
      llvm::SmallVector<mlir::scf::ForOp, 16> loops;
      mod.walk([&](mlir::scf::ForOp op) { loops.push_back(op); });
      for (mlir::scf::ForOp loop : loops) {
        if (!loop->getParentOp())
          continue;
        if (mlir::succeeded(mlir::loopUnrollFull(loop)))
          changed = true;
      }
      mlir::RewritePatternSet patterns(&getContext());
      for (mlir::Dialect *d : getContext().getLoadedDialects())
        if (d)
          d->getCanonicalizationPatterns(patterns);
      if (mlir::failed(mlir::applyPatternsGreedily(mod, std::move(patterns)))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

namespace lucid::conversion {
void registerUnrollScfForPass() {
  mlir::PassRegistration<UnrollScfForPass>();
}
}
