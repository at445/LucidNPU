#include "conversion/ExpandMicroMatmul.h"

#include "conversion/TargetGeometry.h"
#include "perf/dialect/PerfOps.h"
#include "perf/dialect/PerfAttrs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <tuple>

namespace lucid::conversion {

namespace {

struct ArrayLimits {
  int64_t mLim = 0;
  int64_t nLim = 0;
  int64_t kLim = 0;
};

std::optional<ArrayLimits> findArrayLimits(perf::TargetDefOp targetDef) {
  perf::TargetAttr config = targetDef.getConfig();
  for (mlir::Attribute attr : config.getExecutors()) {
    auto exec = llvm::cast<perf::ExecutorFamilyAttr>(attr);
    if (exec.getKind() != "array")
      continue;
    auto array = llvm::dyn_cast<perf::ArrayAttr>(exec.getConfig());
    if (!array)
      return std::nullopt;
    int64_t tileRows = array.getTileRows() > 0 ? array.getTileRows() : 1;
    int64_t tileCols = array.getTileCols() > 0 ? array.getTileCols() : 1;
    ArrayLimits lim;
    lim.mLim = array.getMeshRows() * tileRows;
    lim.nLim = array.getMeshCols() * tileCols;
    lim.kLim = array.getMeshRows() * tileRows;
    if (lim.mLim > 0 && lim.nLim > 0 && lim.kLim > 0)
      return lim;
  }
  return std::nullopt;
}

mlir::Value makeIndexConst(mlir::OpBuilder &b, mlir::Location loc, int64_t v) {
  return mlir::arith::ConstantOp::create(
      b, loc, b.getIndexAttr(v));
}

/// Create a static 2D subview `[off0, off1] x [size0, size1]` inheriting the
/// root buffer's #perf.space (no new capacity is allocated for micro tiles).
static mlir::OpFoldResult foldIndexAttr(mlir::OpBuilder &b, mlir::Value v) {
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>())
    if (auto ia = llvm::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
      return b.getIndexAttr(ia.getInt());
  return v;
}

mlir::Value subview2d(mlir::OpBuilder &b, mlir::Location loc, mlir::Value src,
                      mlir::Value off0, mlir::Value off1, int64_t size0,
                      int64_t size1) {
  llvm::SmallVector<mlir::OpFoldResult, 2> offsets = {foldIndexAttr(b, off0),
                                                      foldIndexAttr(b, off1)};
  llvm::SmallVector<mlir::OpFoldResult, 2> sizes = {
      b.getIndexAttr(size0), b.getIndexAttr(size1)};
  llvm::SmallVector<mlir::OpFoldResult, 2> strides = {
      b.getIndexAttr(1), b.getIndexAttr(1)};
  return mlir::memref::SubViewOp::create(b, loc, src, offsets, sizes, strides)
      .getResult();
}

/// Emit the micro-instruction schedule for one macro matmul body.
/// `deps` are the incoming dependency tokens; returns the final token after
/// all micro-matmuls complete. All loops have constant bounds and 1-step
/// induction variables over tile counts, so the IR stays friendly to
/// downstream loop unrolling.
mlir::Value emitMicroMatmulBody(
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value a, mlir::Value bVal,
    mlir::Value c, mlir::Value d, mlir::ValueRange deps, int64_t m, int64_t n,
    int64_t k, const ArrayLimits &lim, perf::ResRefAttr arrayRes,
    mlir::StringAttr activation, mlir::FloatAttr scale,
    mlir::StringAttr dataflow) {
  auto tokenType = perf::TokenType::get(b.getContext());
  mlir::Value c0 = makeIndexConst(b, loc, 0);
  mlir::Value one = makeIndexConst(b, loc, 1);
  int64_t numK = k / lim.kLim;
  auto i64 = [&](int64_t v) { return b.getI64IntegerAttr(v); };
  auto str = [&](llvm::StringRef s) { return b.getStringAttr(s); };

  auto makeMicro = [&](mlir::OpBuilder &eb, mlir::Value aSub, mlir::Value bSub,
                       mlir::Value cSub, mlir::Value dSub, mlir::ValueRange ed,
                       bool fresh, bool writeback) -> mlir::Value {
    return perf::MatmulOp::create(
               eb, loc, tokenType, aSub, bSub, cSub, dSub, ed,
               i64(lim.mLim), i64(lim.nLim), i64(lim.kLim),
               str(fresh ? "fresh" : "continue"), eb.getBoolAttr(writeback),
               activation, scale, dataflow, arrayRes, nullptr)
        .getToken();
  };

  // Emit one output tile's K-chain depending on `entryDeps` (the macro
  // matmul's input tokens) and returning its final token.
  auto emitKChain = [&](mlir::OpBuilder &kb, mlir::Value miOff,
                        mlir::Value niOff, mlir::Value prevTileTok) -> mlir::Value {
    mlir::Value cSub = subview2d(kb, loc, c, miOff, niOff, lim.mLim, lim.nLim);
    mlir::Value dSub =
        d ? subview2d(kb, loc, d, miOff, niOff, lim.mLim, lim.nLim)
          : mlir::Value();

    mlir::Value a0 = subview2d(kb, loc, a, miOff, c0, lim.mLim, lim.kLim);
    mlir::Value b0 = subview2d(kb, loc, bVal, c0, niOff, lim.kLim, lim.nLim);
    llvm::SmallVector<mlir::Value, 8> deps0;
    if (prevTileTok)
      deps0.push_back(prevTileTok);
    for (mlir::Value t : deps)
      if (!llvm::is_contained(deps0, t))
        deps0.push_back(t);

    mlir::Value prevTok = makeMicro(kb, a0, b0, cSub, dSub, deps0,
                                    /*fresh=*/true,
                                    /*writeback=*/(numK == 1));
    if (numK <= 1)
      return prevTok;

    if (numK > 2) {
      mlir::Value ubMid = makeIndexConst(kb, loc, numK - 1);
      mlir::Value kLimC = makeIndexConst(kb, loc, lim.kLim);
      auto forMid = mlir::scf::ForOp::create(kb, loc, one, ubMid, one,
                                             mlir::ValueRange{prevTok});
      mlir::Block *body = forMid.getBody();
      mlir::OpBuilder ib(body, std::prev(body->end()));
      mlir::Value kOff = mlir::arith::MulIOp::create(ib, loc,
                                                     forMid.getInductionVar(),
                                                     kLimC);
      mlir::Value aM = subview2d(ib, loc, a, miOff, kOff, lim.mLim, lim.kLim);
      mlir::Value bM = subview2d(ib, loc, bVal, kOff, niOff, lim.kLim, lim.nLim);
      mlir::Value tMid = makeMicro(ib, aM, bM, cSub, mlir::Value(),
                                   mlir::ValueRange{body->getArgument(1)},
                                   /*fresh=*/false, /*writeback=*/false);
      mlir::scf::YieldOp::create(ib, loc, mlir::ValueRange{tMid});
      prevTok = forMid.getResult(0);
    }

    mlir::Value lastK = makeIndexConst(kb, loc, (numK - 1) * lim.kLim);
    mlir::Value aL = subview2d(kb, loc, a, miOff, lastK, lim.mLim, lim.kLim);
    mlir::Value bL = subview2d(kb, loc, bVal, lastK, niOff, lim.kLim, lim.nLim);
    return makeMicro(kb, aL, bL, cSub, mlir::Value(),
                     mlir::ValueRange{prevTok},
                     /*fresh=*/false, /*writeback=*/true);
  };

  int64_t numM = m / lim.mLim;
  int64_t numN = n / lim.nLim;
  mlir::Value mUpper = makeIndexConst(b, loc, numM);
  mlir::Value nUpper = makeIndexConst(b, loc, numN);
  mlir::Value mLimC = makeIndexConst(b, loc, lim.mLim);
  mlir::Value nLimC = makeIndexConst(b, loc, lim.nLim);

  // Carry the last micro-matmul token through m/n loops via a single token
  // iter_arg so every fresh slice depends on the previous output tile's
  // writeback (preserves R6 on in-order arrays without joining unrelated roots).
  mlir::Value initTok =
      deps.empty()
          ? perf::TokenInitOp::create(b, loc, tokenType).getResult()
          : deps.front();

  auto mFor = mlir::scf::ForOp::create(b, loc, c0, mUpper, one,
                                       mlir::ValueRange{initTok});
  mlir::Block *mBody = mFor.getBody();
  mlir::OpBuilder mb(mBody, std::prev(mBody->end()));
  mlir::Value miOff =
      mlir::arith::MulIOp::create(mb, loc, mFor.getInductionVar(), mLimC);
  auto nFor = mlir::scf::ForOp::create(mb, loc, c0, nUpper, one,
                                       mlir::ValueRange{mBody->getArgument(1)});
  mlir::Block *nBody = nFor.getBody();
  mlir::OpBuilder nb(nBody, std::prev(nBody->end()));
  mlir::Value niOff =
      mlir::arith::MulIOp::create(nb, loc, nFor.getInductionVar(), nLimC);
  mlir::Value tileTok = emitKChain(nb, miOff, niOff, nBody->getArgument(1));
  mlir::scf::YieldOp::create(nb, loc, mlir::ValueRange{tileTok});
  mlir::scf::YieldOp::create(mb, loc, mlir::ValueRange{nFor.getResult(0)});
  return mFor.getResult(0);
}

class ExpandMicroMatmulPass
    : public mlir::PassWrapper<ExpandMicroMatmulPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandMicroMatmulPass)

  mlir::Pass::Option<std::string> targetFile{
      *this, "target-file", llvm::cl::init(""),
      llvm::cl::desc("Path to standalone MLIR file containing perf.target_def")};
  mlir::Pass::Option<bool> keepMicroFunc{
      *this, "keep-micro-func", llvm::cl::init(false),
      llvm::cl::desc("Keep each micro-matmul expansion in a helper func.func "
                     "invoked via func.call instead of inlining it")};

  ExpandMicroMatmulPass() = default;
  ExpandMicroMatmulPass(const ExpandMicroMatmulPass &other) : PassWrapper(other) {
    targetFile = other.targetFile.getValue();
    keepMicroFunc = other.keepMicroFunc.getValue();
  }

  llvm::StringRef getArgument() const override { return "expand-micro-matmul"; }
  llvm::StringRef getDescription() const override {
    return "Expand macro perf.matmul into array-sized micro matmul instructions";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<perf::PerfDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect, mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto target = resolveTarget(module, targetFile.getValue());
    if (mlir::failed(target)) {
      signalPassFailure();
      return;
    }
    auto lim = findArrayLimits(target->targetDef);
    if (!lim) {
      module.emitError("expand-micro-matmul: target has no valid 'array' executor");
      signalPassFailure();
      return;
    }

    llvm::SmallVector<perf::MatmulOp, 32> macroMats;
    module.walk([&](perf::MatmulOp op) {
      auto cTy = llvm::dyn_cast<mlir::MemRefType>(op.getC().getType());
      if (cTy && cTy.getRank() == 2 &&
          (op.getM() > lim->mLim || op.getN() > lim->nLim ||
           op.getK() > lim->kLim))
        macroMats.push_back(op);
    });

    llvm::StringMap<mlir::func::FuncOp> funcCache;
    unsigned nextFuncId = 0;

    for (perf::MatmulOp op : macroMats) {
      mlir::Location loc = op.getLoc();
      int64_t m = op.getM();
      int64_t n = op.getN();
      int64_t k = op.getK();
      if (m <= 0 || n <= 0 || k <= 0 || m % lim->mLim != 0 ||
          n % lim->nLim != 0 || k % lim->kLim != 0) {
        op.emitError("macro matmul dims (m=")
            << m << ", n=" << n << ", k=" << k
            << ") must be positive and divisible by array instruction limits ("
            << lim->mLim << ", " << lim->nLim << ", " << lim->kLim << ")";
        signalPassFailure();
        return;
      }

      mlir::Type aTy = op.getA().getType();
      mlir::Type bTy = op.getB().getType();
      mlir::Type cTy = op.getC().getType();
      mlir::Value dVal = op.getD();
      mlir::Type dTy = dVal ? dVal.getType() : mlir::Type();
      auto aTTy = llvm::dyn_cast<mlir::MemRefType>(aTy);
      auto bTTy = llvm::dyn_cast<mlir::MemRefType>(bTy);
      auto cTTy = llvm::dyn_cast<mlir::MemRefType>(cTy);
      if (!aTTy || !bTTy || !cTTy || aTTy.getRank() != 2 ||
          bTTy.getRank() != 2 || cTTy.getRank() != 2 ||
          (dVal && (!llvm::isa<mlir::MemRefType>(dTy) ||
                    llvm::cast<mlir::MemRefType>(dTy).getRank() != 2))) {
        op.emitError("expand-micro-matmul expects rank-2 memref operands");
        signalPassFailure();
        return;
      }

      mlir::Type tokenType = perf::TokenType::get(module.getContext());
      mlir::Value outTok;

      if (keepMicroFunc.getValue()) {
        unsigned numDeps = op.getDeps().empty() ? 1 : op.getDeps().size();
        std::string key;
        llvm::raw_string_ostream ks(key);
        ks << m << 'x' << n << 'x' << k << " deps=" << numDeps;
        for (mlir::Type t : {aTy, bTy, cTy, dTy})
          if (t) { ks << ' '; t.print(ks); }
        ks << " res=" << op.getResource() << " act=";
        if (op.getActivationAttr()) op.getActivationAttr().print(ks);
        ks << " scale=";
        if (op.getScaleAttr()) op.getScaleAttr().print(ks);
        ks << " df=";
        if (op.getDataflowAttr()) op.getDataflowAttr().print(ks);
        ks.flush();
        auto it = funcCache.find(key);
        mlir::func::FuncOp helper;
        if (it != funcCache.end()) {
          helper = it->second;
        } else {
          std::string name = "__micro_matmul_" + std::to_string(nextFuncId++);
          llvm::SmallVector<mlir::Type, 5> argTypes{aTy, bTy, cTy};
          if (dVal)
            argTypes.push_back(dTy);
          for (unsigned t = 0; t < numDeps; ++t)
            argTypes.push_back(tokenType);

          mlir::OpBuilder fb(module.getContext());
          fb.setInsertionPointToEnd(module.getBody());
          helper = mlir::func::FuncOp::create(
              fb, loc, name,
              mlir::FunctionType::get(module.getContext(), argTypes,
                                      mlir::TypeRange{tokenType}));
          helper.setPrivate();

          mlir::Block *entry = helper.addEntryBlock();
          mlir::OpBuilder hb(entry, entry->end());
          unsigned idx = 0;
          mlir::Value ha = entry->getArgument(idx++);
          mlir::Value hbVal = entry->getArgument(idx++);
          mlir::Value hc = entry->getArgument(idx++);
          mlir::Value hd =
              dVal ? entry->getArgument(idx++) : mlir::Value();
          mlir::ValueRange hts =
              entry->getArguments().drop_front(entry->getNumArguments() - numDeps);
          mlir::Value res = emitMicroMatmulBody(
              hb, loc, ha, hbVal, hc, hd, hts, m, n, k, *lim,
              op.getResource(), op.getActivationAttr(), op.getScaleAttr(),
              op.getDataflowAttr());
          mlir::func::ReturnOp::create(hb, loc, mlir::ValueRange{res});
          funcCache.try_emplace(key, helper);
        }

        mlir::OpBuilder cb(op);
        llvm::SmallVector<mlir::Value, 5> callArgs{op.getA(), op.getB(), op.getC()};
        if (dVal)
          callArgs.push_back(dVal);
        llvm::SmallVector<mlir::Value, 4> deps(op.getDeps().begin(),
                                               op.getDeps().end());
        if (deps.empty())
          deps.push_back(
              perf::TokenInitOp::create(cb, loc, tokenType).getResult());
        callArgs.append(deps.begin(), deps.end());

        auto call = mlir::func::CallOp::create(
            cb, loc, helper.getSymNameAttr(), mlir::TypeRange{tokenType},
            callArgs);
        outTok = call.getResult(0);
      } else {
        mlir::OpBuilder ob(op);
        outTok = emitMicroMatmulBody(
            ob, loc, op.getA(), op.getB(), op.getC(), dVal, op.getDeps(), m, n, k,
            *lim, op.getResource(), op.getActivationAttr(), op.getScaleAttr(),
            op.getDataflowAttr());
      }

      op.getToken().replaceAllUsesWith(outTok);
      op.erase();
    }
  }
};

} // namespace

void registerExpandMicroMatmulPass() {
  mlir::PassRegistration<ExpandMicroMatmulPass>();
}

} // namespace lucid::conversion
