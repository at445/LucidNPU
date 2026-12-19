#include "planning/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"

namespace {

#include "JPipelinePatterns.inc"

constexpr llvm::StringLiteral kCandidateAttr = "lucid.pipeline_candidate";

/// Typed handles captured while the complete macro-tiled data flow is matched.
/// These are non-owning IR handles and must be consumed before mutating the IR.
struct JPipelineMatch {
  mlir::scf::ForOp outer;
  mlir::scf::ForOp inner;
  mlir::tensor::ExtractSliceOp aSlice;
  mlir::tensor::ExtractSliceOp bSlice;
  mlir::tensor::ExtractSliceOp cSlice;
  mlir::linalg::MatmulOp matmul;
  mlir::tensor::InsertSliceOp insert;
};

bool isValueOffset(mlir::OpFoldResult actual, mlir::Value expected) {
  auto value = actual.dyn_cast<mlir::Value>();
  return value && value == expected;
}

bool isConstantOffset(mlir::OpFoldResult actual, int64_t expected) {
  return mlir::getConstantIntValue(actual) == expected;
}

template <typename SliceOp>
bool hasSliceGeometry(SliceOp slice, mlir::Value first, mlir::Value second,
                      llvm::ArrayRef<int64_t> sizes) {
  llvm::SmallVector<mlir::OpFoldResult> offsets = slice.getMixedOffsets();
  return offsets.size() == 2 && isValueOffset(offsets[0], first) &&
         isValueOffset(offsets[1], second) &&
         slice.getStaticSizes() == sizes &&
         llvm::all_of(slice.getMixedStrides(), [](mlir::OpFoldResult stride) {
           return mlir::getConstantIntValue(stride) == 1;
         });
}

template <typename SliceOp>
bool hasSliceGeometry(SliceOp slice, int64_t first, mlir::Value second,
                      llvm::ArrayRef<int64_t> sizes) {
  llvm::SmallVector<mlir::OpFoldResult> offsets = slice.getMixedOffsets();
  return offsets.size() == 2 && isConstantOffset(offsets[0], first) &&
         isValueOffset(offsets[1], second) &&
         slice.getStaticSizes() == sizes &&
         llvm::all_of(slice.getMixedStrides(), [](mlir::OpFoldResult stride) {
           return mlir::getConstantIntValue(stride) == 1;
         });
}

template <typename SliceOp>
bool hasSliceGeometry(SliceOp slice, mlir::Value first, int64_t second,
                      llvm::ArrayRef<int64_t> sizes) {
  llvm::SmallVector<mlir::OpFoldResult> offsets = slice.getMixedOffsets();
  return offsets.size() == 2 && isValueOffset(offsets[0], first) &&
         isConstantOffset(offsets[1], second) &&
         slice.getStaticSizes() == sizes &&
         llvm::all_of(slice.getMixedStrides(), [](mlir::OpFoldResult stride) {
           return mlir::getConstantIntValue(stride) == 1;
         });
}

mlir::RankedTensorType getStaticMatrix(mlir::Value value) {
  auto type = llvm::dyn_cast<mlir::RankedTensorType>(value.getType());
  return type && type.hasStaticShape() && type.getRank() == 2 ? type : nullptr;
}

/// PDL captures the matmul-to-insert edge. Recover the slice producers and
/// their surrounding loops before checking each independent structural rule.
JPipelineMatch getJPipelineMatch(mlir::linalg::MatmulOp matmul,
                                 mlir::tensor::InsertSliceOp insert) {
  auto aSlice = matmul.getDpsInputOperand(0)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  auto bSlice = matmul.getDpsInputOperand(1)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  auto cSlice = matmul.getDpsInitOperand(0)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  if (!aSlice || !bSlice || !cSlice ||
      aSlice.getSource().getDefiningOp<mlir::tensor::ExtractSliceOp>())
    return {};

  auto inner = llvm::dyn_cast<mlir::scf::ForOp>(insert->getParentOp());
  if (!inner)
    return {};
  auto outer = llvm::dyn_cast<mlir::scf::ForOp>(inner->getParentOp());
  if (!outer)
    return {};

  return {outer, inner, aSlice, bSlice, cSlice, matmul, insert};
}

bool hasCanonicalLoopStructure(JPipelineMatch match) {
  return match.inner.getBody() == match.insert->getBlock() &&
         match.inner.getInitArgs().size() == 1 &&
         match.inner.getNumResults() == 1 &&
         match.inner.getBody()->getOperations().size() == 5 &&
         match.inner->getBlock() == match.outer.getBody() &&
         match.outer.getInitArgs().size() == 1 &&
         match.outer.getNumResults() == 1 &&
         match.aSlice->getBlock() == match.outer.getBody() &&
         match.inner.getInitArgs()[0] == match.outer.getRegionIterArg(0) &&
         match.cSlice.getSource() == match.inner.getRegionIterArg(0) &&
         match.insert.getDest() == match.inner.getRegionIterArg(0);
}

bool hasMacroTileCoordinates(JPipelineMatch match) {
  mlir::Value i = match.outer.getInductionVar();
  mlir::Value j = match.inner.getInductionVar();
  return hasSliceGeometry(match.aSlice, i, int64_t{0},
                          match.aSlice.getResultType().getShape()) &&
         hasSliceGeometry(match.bSlice, int64_t{0}, j,
                          match.bSlice.getResultType().getShape()) &&
         hasSliceGeometry(match.cSlice, i, j,
                          match.cSlice.getResultType().getShape()) &&
         hasSliceGeometry(match.insert, i, j,
                          match.insert.getSourceType().getShape());
}

bool hasSupportedLoopBounds(JPipelineMatch match) {
  auto outerLb = mlir::getConstantIntValue(match.outer.getLowerBound());
  auto outerUb = mlir::getConstantIntValue(match.outer.getUpperBound());
  auto outerStep = mlir::getConstantIntValue(match.outer.getStep());
  auto innerLb = mlir::getConstantIntValue(match.inner.getLowerBound());
  auto innerUb = mlir::getConstantIntValue(match.inner.getUpperBound());
  auto innerStep = mlir::getConstantIntValue(match.inner.getStep());
  const int64_t m = match.cSlice.getSourceType().getDimSize(0);
  const int64_t n = match.cSlice.getSourceType().getDimSize(1);
  const int64_t tm = match.cSlice.getResultType().getDimSize(0);
  const int64_t tn = match.cSlice.getResultType().getDimSize(1);

  return outerLb == 0 && outerUb == m && outerStep == tm && innerLb == 0 &&
         innerUb == n && innerStep == tn && tm > 0 && tn > 0 && m % tm == 0 &&
         n == 4 * tn;
}

bool hasGemmShapes(JPipelineMatch match) {
  auto aType = getStaticMatrix(match.aSlice.getSource());
  auto bType = getStaticMatrix(match.bSlice.getSource());
  auto cType = getStaticMatrix(match.cSlice.getSource());
  auto aTile = getStaticMatrix(match.aSlice.getResult());
  auto bTile = getStaticMatrix(match.bSlice.getResult());
  auto cTile = getStaticMatrix(match.cSlice.getResult());
  if (!aType || !bType || !cType || !aTile || !bTile || !cTile)
    return false;

  const int64_t m = cType.getDimSize(0);
  const int64_t n = cType.getDimSize(1);
  const int64_t k = aType.getDimSize(1);
  const int64_t tm = cTile.getDimSize(0);
  const int64_t tn = cTile.getDimSize(1);
  return aType.getShape() == llvm::ArrayRef<int64_t>{m, k} &&
         bType.getShape() == llvm::ArrayRef<int64_t>{k, n} &&
         aTile.getShape() == llvm::ArrayRef<int64_t>{tm, k} &&
         bTile.getShape() == llvm::ArrayRef<int64_t>{k, tn} &&
         match.insert.getSourceType() == mlir::Type(cTile) &&
         match.insert.getResultType() == mlir::Type(cType);
}

bool yieldsLoopCarriedC(JPipelineMatch match) {
  auto innerYield = llvm::dyn_cast<mlir::scf::YieldOp>(
      match.inner.getBody()->getTerminator());
  auto outerYield = llvm::dyn_cast<mlir::scf::YieldOp>(
      match.outer.getBody()->getTerminator());
  return innerYield && outerYield && innerYield.getNumOperands() == 1 &&
         innerYield.getOperand(0) == match.insert.getResult() &&
         outerYield.getNumOperands() == 1 &&
         outerYield.getOperand(0) == match.inner.getResult(0);
}

/// Accept the same form as MacroTilingPass for the initial four-column
/// pipeline exercise. PDL itself does not model loop regions or block args.
mlir::LogicalResult
matchMacroTiledJMatmul(mlir::linalg::MatmulOp matmul,
                       mlir::tensor::InsertSliceOp insert,
                       llvm::SmallVectorImpl<JPipelineMatch> &matches) {
  JPipelineMatch match = getJPipelineMatch(matmul, insert);
  if (!match.outer || !hasCanonicalLoopStructure(match) ||
      !hasMacroTileCoordinates(match) || !hasGemmShapes(match) ||
      !hasSupportedLoopBounds(match) || !yieldsLoopCarriedC(match))
    return mlir::failure();

  matches.push_back(match);
  return mlir::success();
}

class MatchJPipelinePass
    : public mlir::PassWrapper<MatchJPipelinePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MatchJPipelinePass)

  MatchJPipelinePass() = default;
  MatchJPipelinePass(const MatchJPipelinePass &other) : patterns(other.patterns) {}

  mlir::StringRef getArgument() const override {
    return "lucid-match-j-pipeline";
  }

  mlir::StringRef getDescription() const override {
    return "Match macro-tiled GEMMs suitable for the j-axis pipeline";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::pdl::PDLDialect,
                    mlir::pdl_interp::PDLInterpDialect>();
  }

  mlir::LogicalResult initialize(mlir::MLIRContext *context) override {
    if (patterns.getPDLByteCode())
      return mlir::success();

    mlir::OwningOpRef<mlir::ModuleOp> pdlModule =
        mlir::parseSourceString<mlir::ModuleOp>(
            llvm::StringRef(
                reinterpret_cast<const char *>(kJPipelinePatterns),
                kJPipelinePatternsSize),
            mlir::ParserConfig(context), "JPipelinePatterns.mlir");
    if (!pdlModule)
      return mlir::failure();

    mlir::RewritePatternSet patternList(context);
    mlir::PDLPatternModule &pdlPatterns = patternList.getPDLPatterns();
    pdlPatterns.registerConstraintFunction(
        "is_macro_tiled_j_matmul",
        [this](mlir::PatternRewriter &rewriter, mlir::PDLResultList &,
               llvm::ArrayRef<mlir::PDLValue> args) -> mlir::LogicalResult {
          auto matmul = llvm::dyn_cast_or_null<mlir::linalg::MatmulOp>(
              args[0].cast<mlir::Operation *>());
          auto insert = llvm::dyn_cast_or_null<mlir::tensor::InsertSliceOp>(
              args[1].cast<mlir::Operation *>());
          if (!matmul || !insert)
            return mlir::failure();
          return matchMacroTiledJMatmul(matmul, insert, matches);
        });
    pdlPatterns.registerRewriteFunction(
        "keep_matched_ir",
        [](mlir::PatternRewriter &, mlir::PDLResultList &,
           llvm::ArrayRef<mlir::PDLValue>) { return mlir::success(); });
    patternList.add(mlir::PDLPatternModule(std::move(pdlModule)));
    patterns = mlir::FrozenRewritePatternSet(std::move(patternList));
    return mlir::success();
  }

  void runOnOperation() override {
    matches.clear();
    // Do not fold or canonicalize the structure being recognized.
    mlir::GreedyRewriteConfig config;
    config.enableFolding(false).enableConstantCSE(false);
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    (void)mlir::applyPatternsGreedily(getOperation(), patterns, config);
    for (const JPipelineMatch &match : matches)
      match.inner->setAttr(kCandidateAttr,
                           mlir::UnitAttr::get(&getContext()));
  }

private:
  mlir::FrozenRewritePatternSet patterns;
  llvm::SmallVector<JPipelineMatch> matches;
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createMatchJPipelinePass() {
  return std::make_unique<MatchJPipelinePass>();
}

void lucid::planning::registerMatchJPipelinePass() {
  mlir::PassRegistration<MatchJPipelinePass>();
}
