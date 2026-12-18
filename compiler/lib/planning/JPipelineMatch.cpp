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

/// PDL captures the matmul-to-insert edge. This checks the slice producers
/// and loop regions, which PDL does not model directly. Accept the same form
/// as MacroTilingPass for the initial four-column pipeline exercise.
mlir::LogicalResult isMacroTiledJMatmul(
    mlir::PatternRewriter &, mlir::linalg::MatmulOp matmul,
    mlir::tensor::InsertSliceOp insert,
    llvm::SmallVectorImpl<mlir::scf::ForOp> &candidates) {
  auto aSlice = matmul.getDpsInputOperand(0)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  auto bSlice = matmul.getDpsInputOperand(1)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  auto cSlice = matmul.getDpsInitOperand(0)
                    ->get().getDefiningOp<mlir::tensor::ExtractSliceOp>();
  if (!aSlice || !bSlice || !cSlice ||
      aSlice.getSource().getDefiningOp<mlir::tensor::ExtractSliceOp>())
    return mlir::failure();

  auto inner = llvm::dyn_cast<mlir::scf::ForOp>(insert->getParentOp());
  if (!inner || inner.getBody() != insert->getBlock() ||
      inner.getInitArgs().size() != 1 || inner.getNumResults() != 1 ||
      inner.getBody()->getOperations().size() != 5)
    return mlir::failure();

  auto outer = llvm::dyn_cast<mlir::scf::ForOp>(inner->getParentOp());
  if (!outer || inner->getBlock() != outer.getBody() ||
      outer.getInitArgs().size() != 1 || outer.getNumResults() != 1 ||
      aSlice->getBlock() != outer.getBody() ||
      inner.getInitArgs()[0] != outer.getRegionIterArg(0) ||
      cSlice.getSource() != inner.getRegionIterArg(0) ||
      insert.getDest() != inner.getRegionIterArg(0))
    return mlir::failure();

  mlir::Value i = outer.getInductionVar();
  mlir::Value j = inner.getInductionVar();
  if (!hasSliceGeometry(aSlice, i, int64_t{0},
                        {aSlice.getResultType().getDimSize(0),
                         aSlice.getResultType().getDimSize(1)}) ||
      !hasSliceGeometry(bSlice, int64_t{0}, j,
                        {bSlice.getResultType().getDimSize(0),
                         bSlice.getResultType().getDimSize(1)}) ||
      !hasSliceGeometry(cSlice, i, j,
                        {cSlice.getResultType().getDimSize(0),
                         cSlice.getResultType().getDimSize(1)}) ||
      !hasSliceGeometry(insert, i, j,
                        {insert.getSourceType().getDimSize(0),
                         insert.getSourceType().getDimSize(1)}))
    return mlir::failure();

  auto aType = getStaticMatrix(aSlice.getSource());
  auto bType = getStaticMatrix(bSlice.getSource());
  auto cType = getStaticMatrix(cSlice.getSource());
  auto aTile = getStaticMatrix(aSlice.getResult());
  auto bTile = getStaticMatrix(bSlice.getResult());
  auto cTile = getStaticMatrix(cSlice.getResult());
  if (!aType || !bType || !cType || !aTile || !bTile || !cTile)
    return mlir::failure();

  const int64_t m = cType.getDimSize(0);
  const int64_t n = cType.getDimSize(1);
  const int64_t k = aType.getDimSize(1);
  const int64_t tm = cTile.getDimSize(0);
  const int64_t tn = cTile.getDimSize(1);
  if (aType.getShape() != llvm::ArrayRef<int64_t>{m, k} ||
      bType.getShape() != llvm::ArrayRef<int64_t>{k, n} ||
      aTile.getShape() != llvm::ArrayRef<int64_t>{tm, k} ||
      bTile.getShape() != llvm::ArrayRef<int64_t>{k, tn} ||
      insert.getSourceType() != mlir::Type(cTile) ||
      insert.getResultType() != mlir::Type(cType))
    return mlir::failure();

  auto outerLb = mlir::getConstantIntValue(outer.getLowerBound());
  auto outerUb = mlir::getConstantIntValue(outer.getUpperBound());
  auto outerStep = mlir::getConstantIntValue(outer.getStep());
  auto innerLb = mlir::getConstantIntValue(inner.getLowerBound());
  auto innerUb = mlir::getConstantIntValue(inner.getUpperBound());
  auto innerStep = mlir::getConstantIntValue(inner.getStep());
  if (outerLb != 0 || outerUb != m || outerStep != tm || innerLb != 0 ||
      innerUb != n || innerStep != tn || tm <= 0 || tn <= 0 || m % tm != 0 ||
      n != 4 * tn)
    return mlir::failure();

  auto innerYield =
      llvm::dyn_cast<mlir::scf::YieldOp>(inner.getBody()->getTerminator());
  auto outerYield =
      llvm::dyn_cast<mlir::scf::YieldOp>(outer.getBody()->getTerminator());
  if (!innerYield || !outerYield || innerYield.getNumOperands() != 1 ||
      innerYield.getOperand(0) != insert.getResult() ||
      outerYield.getNumOperands() != 1 ||
      outerYield.getOperand(0) != inner.getResult(0))
    return mlir::failure();

  candidates.push_back(inner);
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
          return isMacroTiledJMatmul(rewriter, matmul, insert, candidates);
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
    candidates.clear();
    // Do not fold or canonicalize the structure being recognized.
    mlir::GreedyRewriteConfig config;
    config.enableFolding(false).enableConstantCSE(false);
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    (void)mlir::applyPatternsGreedily(getOperation(), patterns, config);
    for (mlir::scf::ForOp candidate : candidates)
      candidate->setAttr(kCandidateAttr, mlir::UnitAttr::get(&getContext()));
  }

private:
  mlir::FrozenRewritePatternSet patterns;
  llvm::SmallVector<mlir::scf::ForOp> candidates;
};

} // namespace

std::unique_ptr<mlir::Pass> lucid::planning::createMatchJPipelinePass() {
  return std::make_unique<MatchJPipelinePass>();
}

void lucid::planning::registerMatchJPipelinePass() {
  mlir::PassRegistration<MatchJPipelinePass>();
}
