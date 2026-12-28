#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "DCE.h"
#include "planning/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "mlir/Transforms/RegionUtils.h"

namespace {

/// Splits a supported whole GEMM into target-independent macro-tiles, then
/// crosses the tensor/memref boundary with one-shot module bufferization.
///
/// This pass deliberately does not perform software pipelining, micro-tiling,
/// local-tile promotion, or Perf lowering.
class MacroTilingPass
    : public mlir::PassWrapper<MacroTilingPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MacroTilingPass)

  MacroTilingPass() = default;
  MacroTilingPass(int64_t tileM, int64_t tileN) {
    this->tileM = tileM;
    this->tileN = tileN;
  }
  MacroTilingPass(const MacroTilingPass &other)
      : MacroTilingPass(other.tileM, other.tileN) {}

  mlir::Pass::Option<int64_t> tileM{
      *this, "tile-m", llvm::cl::init(128),
      llvm::cl::desc("Macro-tile size along the M dimension")};
  mlir::Pass::Option<int64_t> tileN{
      *this, "tile-n", llvm::cl::init(128),
      llvm::cl::desc("Macro-tile size along the N dimension")};

  llvm::StringRef getArgument() const override {
    return "macro-tiling";
  }

  llvm::StringRef getDescription() const override {
    return "Tile a static Linalg GEMM and bufferize the tiled module";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect,
                    mlir::bufferization::BufferizationDialect,
                    mlir::linalg::LinalgDialect, mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect, mlir::tensor::TensorDialect>();
  }

private:
  void runOnOperation() override {
    // Snapshot the roots first. A later exercise could match tiled matmuls
    // again if they were discovered while walking newly created loops.
    llvm::SmallVector<mlir::linalg::MatmulOp> roots;
    getOperation().walk(
        [&](mlir::linalg::MatmulOp op) { roots.push_back(op); });

    for (mlir::linalg::MatmulOp op : roots)
      tileMatmul(op);

    // Bufferization is the tensor/memref boundary, not memory promotion.
    // Use identity layouts for a stable function-boundary ABI. One-Shot
    // Analysis still decides which writes may reuse their input buffers.
    mlir::bufferization::OneShotBufferizationOptions options;
    options.bufferizeFunctionBoundaries = true;
    options.setFunctionBoundaryTypeConversion(
        mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
    options.unknownTypeConverterFn =
        [](mlir::TensorType type, mlir::Attribute memorySpace,
           const mlir::bufferization::BufferizationOptions &) {
          // Temporary allocations own their storage and therefore use compact
          // row-major layouts. Only function boundaries retain strided ABI
          // layouts; an allocation with a strided result would require runtime
          // shape operands that this static-tile pipeline does not have.
          return mlir::MemRefType::get(
              type.getShape(), type.getElementType(),
              mlir::MemRefLayoutAttrInterface{}, memorySpace);
        };
    // runOneShotModuleBufferize only sees the functions directly inside the
    // module it is given. The input may carry code in nested modules (e.g.
    // alongside a top-level perf.target_def), so bufferize every module.
    llvm::SmallVector<mlir::ModuleOp> modules;
    getOperation().walk([&](mlir::ModuleOp op) { modules.push_back(op); });
    for (mlir::ModuleOp op : modules) {
      mlir::bufferization::BufferizationState state;
      if (mlir::failed(
              mlir::bufferization::runOneShotModuleBufferize(op, options,
                                                             state))) {
        signalPassFailure();
        return;
      }
    }

    // After bufferization, memref iter_args that simply forward the same
    // buffer every iteration are dead SSA plumbing: drop them.
    removeRedundantIterArgs();

    mlir::IRRewriter rewriter(&getContext());
    lucid::planning::runDCE(rewriter, getOperation().getRegion());
  }

  /// Drop `scf.for` iter_args whose yielded value is the corresponding block
  /// argument itself. After bufferization these args just forward the same
  /// memref every iteration; removing them also lets DCE clean up the
  /// loop-carried subview/copy scaffolding that only existed to keep the
  /// value-semantics accumulator alive.
  void removeRedundantIterArgs() {
    // Collect inner loops first (post-order). Rebuilding an outer loop
    // invalidates pointers to loops inside it, so process innermost loops
    // before their parents.
    llvm::SmallVector<mlir::scf::ForOp> loops;
    getOperation().walk<mlir::WalkOrder::PostOrder>(
        [&](mlir::scf::ForOp op) { loops.push_back(op); });

    for (mlir::scf::ForOp op : loops) {
      mlir::Block *body = op.getBody();
      auto yield = llvm::cast<mlir::scf::YieldOp>(body->getTerminator());
      unsigned numIterArgs = op.getInitArgs().size();

      // An iter_arg is redundant when the loop always yields the block
      // argument itself (the same buffer is forwarded every iteration).
      llvm::BitVector redundant(numIterArgs, false);
      for (unsigned i = 0; i < numIterArgs; ++i)
        if (yield.getOperand(i) == body->getArgument(1 + i))
          redundant.set(i);
      if (redundant.none())
        continue;

      mlir::IRRewriter rewriter(op);
      mlir::ValueRange initArgs = op.getInitArgs();

      llvm::SmallVector<mlir::Value> keptInit;
      for (unsigned i = 0; i < numIterArgs; ++i)
        if (!redundant.test(i))
          keptInit.push_back(initArgs[i]);

      rewriter.setInsertionPoint(op);
      auto newLoop = mlir::scf::ForOp::create(
          rewriter, op.getLoc(), op.getLowerBound(), op.getUpperBound(),
          op.getStep(), keptInit);
      mlir::Block *newBody = newLoop.getBody();
      // ForOp::create inserts a default (empty) yield terminator; drop it so
      // the cloned body can provide the real one.
      newBody->getTerminator()->erase();

      // Map old block args: induction var -> new induction var; a redundant
      // iter_arg -> its init value (same buffer every iteration); a kept
      // iter_arg -> the new body's corresponding block argument.
      mlir::IRMapping mapping;
      mapping.map(body->getArgument(0), newBody->getArgument(0));
      unsigned keptIdx = 0;
      for (unsigned i = 0; i < numIterArgs; ++i) {
        if (redundant.test(i))
          mapping.map(body->getArgument(1 + i), initArgs[i]);
        else
          mapping.map(body->getArgument(1 + i),
                      newBody->getArgument(1 + keptIdx++));
      }

      // Clone the body ops into the new loop, rewriting the yield for the
      // kept iter_args only.
      rewriter.setInsertionPointToStart(newBody);
      for (mlir::Operation &inner : *body) {
        if (auto innerYield = llvm::dyn_cast<mlir::scf::YieldOp>(&inner)) {
          llvm::SmallVector<mlir::Value> keptYield;
          for (unsigned i = 0; i < numIterArgs; ++i)
            if (!redundant.test(i))
              keptYield.push_back(
                  mapping.lookupOrDefault(innerYield.getOperand(i)));
          mlir::scf::YieldOp::create(rewriter, innerYield.getLoc(), keptYield);
        } else {
          rewriter.clone(inner, mapping);
        }
      }

      // Replace uses of the old loop results: a redundant result forwards its
      // init value; a kept result comes from the new loop. The old op then has
      // no uses left and can be erased.
      keptIdx = 0;
      for (unsigned i = 0; i < numIterArgs; ++i) {
        if (redundant.test(i))
          rewriter.replaceAllUsesWith(op->getResult(i), initArgs[i]);
        else
          rewriter.replaceAllUsesWith(op->getResult(i),
                                      newLoop.getResult(keptIdx++));
      }
      rewriter.eraseOp(op);
    }
  }

  void tileMatmul(mlir::linalg::MatmulOp op) {
    const int64_t kTileM = tileM;
    const int64_t kTileN = tileN;
    if (kTileM <= 0 || kTileN <= 0) {
      op.emitError() << "macro-tile sizes must be positive, got tile-m="
                     << kTileM << ", tile-n=" << kTileN;
      signalPassFailure();
      return;
    }

    mlir::Value aOperand = op.getDpsInputOperand(0)->get();
    mlir::Value bOperand = op.getDpsInputOperand(1)->get();
    mlir::Value initOperand = op.getDpsInitOperand(0)->get();

    auto aType = llvm::dyn_cast<mlir::RankedTensorType>(aOperand.getType());
    auto bType = llvm::dyn_cast<mlir::RankedTensorType>(bOperand.getType());
    auto cType = llvm::dyn_cast<mlir::RankedTensorType>(initOperand.getType());
    if (!aType || !bType || !cType ||
        !aType.hasStaticShape() || !bType.hasStaticShape() ||
        !cType.hasStaticShape())
      return;

    const int64_t m = aType.getDimSize(0);
    const int64_t k = aType.getDimSize(1);
    const int64_t n = bType.getDimSize(1);
    if (aType.getRank() != 2 || bType.getRank() != 2 ||
        cType.getRank() != 2 || bType.getDimSize(0) != k ||
        cType.getDimSize(0) != m || cType.getDimSize(1) != n ||
        m / kTileM <= 1 || n / kTileN <= 1 ||
        m % kTileM != 0 || n % kTileN != 0)
      return;

    
    mlir::IRRewriter rewriter(op);
    mlir::Location loc = op.getLoc();
    auto index = [&](int64_t value) {
      return mlir::arith::ConstantIndexOp::create(rewriter, loc, value);
    };
    auto c0 = index(0);
    auto cM = index(m);
    auto cK = index(k);
    auto cN = index(n);
    auto cTm = index(kTileM);
    auto cTn = index(kTileN);
    auto aTiledType = mlir::RankedTensorType::get({kTileM, k}, aType.getElementType());
    auto bTiledType = mlir::RankedTensorType::get({k, kTileN}, aType.getElementType());
    auto cTiledType = mlir::RankedTensorType::get({kTileM, kTileN}, cType.getElementType());
    auto cZero = mlir::arith::ConstantOp::create(
        rewriter, loc, rewriter.getZeroAttr(cType.getElementType()));
    auto indexAttrOne = rewriter.getOneAttr(cType.getElementType());
    auto outer = mlir::scf::ForOp::create(
        rewriter, loc, c0, cM, cTm, mlir::ValueRange{initOperand},
        [&](mlir::OpBuilder &builder, mlir::Location bodyLoc, mlir::Value i,
            mlir::ValueRange outerArgs) {
                auto aTile = mlir::tensor::ExtractSliceOp::create(builder, loc, 
                            aTiledType, aOperand,
                            {i, c0.getResult()}, 
                            {builder.getIndexAttr(kTileM), builder.getIndexAttr(k)}, 
                            {indexAttrOne, indexAttrOne});

                auto inner = mlir::scf::ForOp::create(
                    builder, bodyLoc, c0, cN, cTn, outerArgs,
                    [&](mlir::OpBuilder &builder, mlir::Location innerLoc, mlir::Value j,
                        mlir::ValueRange innerArgs) {
                        auto bTile = mlir::tensor::ExtractSliceOp::create(builder, loc, 
                                    bTiledType, bOperand,
                                    {c0.getResult(), j}, 
                                    {builder.getIndexAttr(k), builder.getIndexAttr(kTileN)}, 
                                    {indexAttrOne, indexAttrOne});
                        
                        auto tileInit = mlir::tensor::ExtractSliceOp::create(builder, loc, 
                                    cTiledType, innerArgs[0],
                                    {i, j}, 
                                    {builder.getIndexAttr(kTileM), builder.getIndexAttr(kTileN)}, 
                                    {indexAttrOne, indexAttrOne});

                        mlir::linalg::MatmulOp tileResult = mlir::linalg::MatmulOp::create(
                            builder, innerLoc,
                            mlir::ValueRange{aTile.getResult(), bTile.getResult()},
                            mlir::ValueRange{tileInit.getResult()});

                        auto nextC = mlir::tensor::InsertSliceOp::create(
                            builder, innerLoc,
                            tileResult->getResult(0),
                            innerArgs[0],
                            {i, j},
                            {builder.getIndexAttr(kTileM), builder.getIndexAttr(kTileN)},
                            {builder.getIndexAttr(1), builder.getIndexAttr(1)});

                        mlir::scf::YieldOp::create(builder, innerLoc,
                                                mlir::ValueRange{nextC});
                });

          mlir::scf::YieldOp::create(builder, bodyLoc, inner.getResults());
        });

    rewriter.replaceOp(op, outer.getResults());
  }
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createMacroTilingPass() {
  return std::make_unique<MacroTilingPass>();
}

std::unique_ptr<mlir::Pass>
lucid::planning::createMacroTilingPass(int64_t tileM, int64_t tileN) {
  return std::make_unique<MacroTilingPass>(tileM, tileN);
}

void lucid::planning::registerPlanningPasses() {
  mlir::PassRegistration<MacroTilingPass>();
  registerPromotePass();
  registerHoistAllocationsPass();
  registerJPipelinePass();
}
