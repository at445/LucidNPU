#include "JPipelineMatch.h"
#include "DCE.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "planning/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace {

/// Result positions shared by the steady-state yield and the epilogue.
enum SteadyResult : unsigned {
  kBCur,
  kBNext,
  kTilePrev,
  kCInner
};

/// IR-building helpers for the pipeline exercise. Scheduling decisions remain
/// in buildPipeline(); these helpers only remove OpBuilder boilerplate.
mlir::Value emitIndex(mlir::OpBuilder &builder, mlir::Location loc,
                      int64_t value) {
  return mlir::arith::ConstantIndexOp::create(builder, loc, value);
}

mlir::Value emitIndexOffset(mlir::OpBuilder &builder, mlir::Location loc,
                            mlir::Value base, int64_t offset) {
  if (offset == 0)
    return base;
  auto delta = emitIndex(builder, loc, offset);
  return mlir::arith::AddIOp::create(builder, loc, base, delta);
}

mlir::Value extractTile(mlir::OpBuilder &builder, mlir::Location loc,
                        mlir::tensor::ExtractSliceOp original,
                        mlir::Value source, mlir::Value first,
                        mlir::Value second) {
  llvm::SmallVector<mlir::OpFoldResult> offsets = {first, second};
  llvm::SmallVector<mlir::OpFoldResult> sizes = original.getMixedSizes();
  llvm::SmallVector<mlir::OpFoldResult> strides = original.getMixedStrides();
  return mlir::tensor::ExtractSliceOp::create(
             builder, loc, original.getResultType(), source, offsets, sizes,
             strides)
      .getResult();
}

mlir::Value computeTile(mlir::OpBuilder &builder, mlir::Location loc,
                        lucid::planning::JPipelineMatch match,
                        mlir::Value bTile, mlir::Value cSource,
                        mlir::Value j) {
  mlir::Value cInit = extractTile(builder, loc, match.cSlice, cSource,
                                  match.outer.getInductionVar(), j);
  return mlir::linalg::MatmulOp::create(
             builder, loc, mlir::ValueRange{match.aSlice.getResult(), bTile},
             mlir::ValueRange{cInit})
      .getResult(0);
}

mlir::Value insertTile(mlir::OpBuilder &builder, mlir::Location loc,
                       lucid::planning::JPipelineMatch match,
                       mlir::Value tile, mlir::Value cSource, mlir::Value j) {
  llvm::SmallVector<mlir::OpFoldResult> offsets = {
      match.outer.getInductionVar(), j};
  llvm::SmallVector<mlir::OpFoldResult> sizes = match.insert.getMixedSizes();
  llvm::SmallVector<mlir::OpFoldResult> strides = match.insert.getMixedStrides();
  return mlir::tensor::InsertSliceOp::create(builder, loc, tile, cSource,
                                             offsets, sizes, strides)
      .getResult();
}


mlir::FailureOr<mlir::scf::ForOp>
buildPipeline(mlir::IRRewriter &rewriter,
              lucid::planning::JPipelineMatch match) {
  mlir::Location loc = match.inner.getLoc();
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  
  rewriter.setInsertionPoint(match.outer);

  auto tn = mlir::getConstantIntValue(match.inner.getStep());
  auto n = mlir::getConstantIntValue(match.inner.getUpperBound());
  if (!tn || !n)
    return mlir::failure();
  mlir::Value c0 = match.inner.getLowerBound();
  mlir::Value cN = match.inner.getUpperBound();
  mlir::Value cTn = match.inner.getStep();
  mlir::Value cInput = match.inner.getInitArgs()[0];

  auto bTileType = match.bSlice.getResultType();
  auto b0 = mlir::tensor::EmptyOp::create(
      rewriter, loc, bTileType, mlir::ValueRange{});
  auto b1 = mlir::tensor::EmptyOp::create(
      rewriter, loc, bTileType, mlir::ValueRange{});

  rewriter.setInsertionPoint(match.inner);
  mlir::Value c2Tn = emitIndex(rewriter, loc, 2 * *tn);
  mlir::Value epilogueTn = emitIndex(rewriter, loc, *n - *tn);
  mlir::Value steadyUb = emitIndex(rewriter, loc, *n - 2 * *tn);

  auto b0_extrac_src = extractTile(rewriter, loc, match.bSlice,
    match.bSlice.getSource(), c0, c0);
  auto b0_fill = mlir::linalg::CopyOp::create(rewriter, loc,
    mlir::ValueRange{b0_extrac_src}, mlir::ValueRange{b0});

  auto b1_extrac_src = extractTile(rewriter, loc, match.bSlice,
    match.bSlice.getSource(), c0, cTn);
  auto b1_fill = mlir::linalg::CopyOp::create(rewriter, loc,
    mlir::ValueRange{b1_extrac_src}, mlir::ValueRange{b1});

  mlir::Value c_init0 = extractTile(rewriter, loc, match.cSlice, 
    match.outer.getRegionIterArg(0),match.outer.getInductionVar(), c0);
  auto tile0 =  mlir::linalg::MatmulOp::create( rewriter, loc, 
    mlir::ValueRange{match.aSlice.getResult(), b0_fill->getResults()[0]}, mlir::ValueRange{c_init0});

  llvm::SmallVector<mlir::Value> initArgs = {
    b1_fill.getResult(0),
    b0_fill.getResult(0),
    tile0.getResult(0),
    match.outer.getRegionIterArg(0)};

  auto inner = mlir::scf::ForOp::create(
    rewriter, loc, c0, steadyUb, cTn, initArgs,
    [&](mlir::OpBuilder &builder, mlir::Location innerLoc, mlir::Value j, mlir::ValueRange iterArgs) {
      mlir::Value bCur = iterArgs[kBCur];
      mlir::Value bNext = iterArgs[kBNext];
      mlir::Value tilePrev = iterArgs[kTilePrev];
      mlir::Value cInner = iterArgs[kCInner];
      // Stage 0: prepare next B used by the next compute.
      auto j_prefetch = mlir::arith::AddIOp::create(builder, loc, j, c2Tn);
      auto b_src_next = extractTile(rewriter, loc, match.bSlice,
        match.bSlice.getSource(), c0, j_prefetch);
      auto b_next_ready = mlir::linalg::CopyOp::create(rewriter, loc,
        mlir::ValueRange{b_src_next}, mlir::ValueRange{bNext});
      
      // Stage 1: compute current C with the B tile prepared one iteration ago.
      auto j_compute = mlir::arith::AddIOp::create(builder, loc, j, cTn);
      mlir::Value c_init = extractTile(rewriter, loc, match.cSlice, 
        cInner,match.outer.getInductionVar(), j_compute);
      auto tile =  mlir::linalg::MatmulOp::create( rewriter, loc, 
        mlir::ValueRange{match.aSlice.getResult(), bCur}, mlir::ValueRange{c_init});

      mlir::Value cNext = insertTile(
        builder, innerLoc, match, tilePrev, cInner, j);

      mlir::scf::YieldOp::create(builder, innerLoc,
                                {b_next_ready->getResult(0), bCur, tile->getResult(0), cNext});
    });

  // Epilogue: use the last prepared B to compute the final C tile. Result
  // kTilePrev holds the pending tile at N-2*TN; kCInner is the full C tensor.
  mlir::Value lastTile = computeTile(
      rewriter, loc, match, inner.getResult(kBCur), inner.getResult(kCInner),
      epilogueTn);
  mlir::Value cPending = insertTile(rewriter, loc, match,
                                    inner.getResult(kTilePrev),
                                    inner.getResult(kCInner), steadyUb);
  mlir::Value finalC = insertTile(rewriter, loc, match, lastTile, cPending,
                                  epilogueTn);

  // All captured handles into the old inner loop are dead after this point.
  rewriter.replaceOp(match.inner, finalC);
  return match.outer;
}

class JPipelinePass
    : public mlir::PassWrapper<JPipelinePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(JPipelinePass)

  mlir::StringRef getArgument() const override { return "lucid-j-pipeline"; }

  mlir::StringRef getDescription() const override {
    return "Match macro-tiled GEMMs and construct a three-stage j-pipeline";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::linalg::LinalgDialect,
                    mlir::pdl::PDLDialect, mlir::pdl_interp::PDLInterpDialect,
                    mlir::scf::SCFDialect, mlir::tensor::TensorDialect>();
  }

private:
  void runOnOperation() override {
    auto &matcher = getAnalysis<lucid::planning::JPipelineMatchAnalysis>();
    mlir::IRRewriter rewriter(&getContext());

    // The captured matches are disjoint because the matcher rejects nesting.
    // Do not use the handles of an inner loop after its successful rewrite.
    for (lucid::planning::JPipelineMatch match : matcher.getMatches()) {
      if (mlir::failed(buildPipeline(rewriter, match))) {
        match.inner.emitError("j-pipeline construction is not implemented");
        signalPassFailure();
        return;
      }
    }

    lucid::planning::runDCE(rewriter, getOperation().getRegion());
  }
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createJPipelinePass() {
  return std::make_unique<JPipelinePass>();
}

void lucid::planning::registerJPipelinePass() {
  mlir::PassRegistration<JPipelinePass>();
}
