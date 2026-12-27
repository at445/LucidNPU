#include "conversion/LowerToPerf.h"

#include "analysis/BufferInfo.h"
#include "analysis/LivenessPlan.h"
#include "conversion/AllocationPlan.h"
#include "conversion/CapacityPlan.h"
#include "conversion/TargetGeometry.h"
#include "perf/dialect/PerfAttrs.h"
#include "perf/dialect/PerfDialect.h"
#include "perf/dialect/PerfOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>
#include <vector>

namespace {

using lucid::analysis::BufferInfo;
using lucid::analysis::BufferInfoAnalysis;
using lucid::analysis::BufferRole;
using lucid::analysis::LivenessPlanAnalysis;
using lucid::analysis::SeedKind;
using lucid::conversion::AllocationPlanAnalysis;
using lucid::conversion::BufferPlacement;
using lucid::conversion::CapacityPlanAnalysis;
using lucid::conversion::ResolvedTarget;

bool isZeroScalar(mlir::Value value) {
  auto cst = value.getDefiningOp<mlir::arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto ia = llvm::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
    return ia.getValue().isZero();
  if (auto fa = llvm::dyn_cast<mlir::FloatAttr>(cst.getValue()))
    return fa.getValue().isZero();
  return false;
}

/// Same physical region for two external memrefs if identical value or
/// identical subview geometry over the same (already mapped) source.
bool sameExternalRegion(mlir::Value a, mlir::Value b) {
  if (a == b)
    return true;
  auto sa = a.getDefiningOp<mlir::memref::SubViewOp>();
  auto sb = b.getDefiningOp<mlir::memref::SubViewOp>();
  return sa && sb && sa.getSource() == sb.getSource() &&
         sa.getMixedOffsets() == sb.getMixedOffsets() &&
         sa.getMixedSizes() == sb.getMixedSizes() &&
         sa.getMixedStrides() == sb.getMixedStrides();
}

/// Follow a memref value through views back to its non-view base value.
mlir::Value traceViewSource(mlir::Value value) {
  llvm::SmallPtrSet<mlir::Value, 8> seen;
  mlir::Value cur = value;
  while (seen.insert(cur).second) {
    if (auto viewLike = cur.getDefiningOp<mlir::ViewLikeOpInterface>())
      cur = viewLike.getViewSource();
    else
      break;
  }
  return cur;
}

int64_t byteSizeOfType(mlir::Type type) {
  auto memRefType = llvm::cast<mlir::MemRefType>(type);
  int64_t elemBytes = (memRefType.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  int64_t numElems = 1;
  for (int64_t d : memRefType.getShape())
    numElems *= d;
  return numElems * elemBytes;
}

/// Per-scope token bookkeeping. `lastTok[r]` is the latest completion token
/// touching root `r` (so waiting on `lastTok[r]` orders both WAW/WAR after a
/// writer and RAW after a DMA load). `lastArrayTok` tracks the latest matmul so
/// readers that cannot overlap on the array are serialized.
/// `lastArrayTok` chains `fresh` matmuls on the array (R6).
struct TokenState {
  /// Latest completion token touching each local root buffer (write or read).
  /// Waiting on lastTok[r] orders after the previous writer (WAW) and after
  /// the previous readers (WAR), because every reader of r also records its
  /// own completion token into lastTok[r]. For single-use-per-phase tile IR
  /// this yields one compact token per live buffer instead of read/write pairs.
  llvm::SmallVector<mlir::Value, 8> lastTok;
  mlir::Value lastArrayTok;
};

struct FunctionLowering {
  mlir::func::FuncOp func;
  const ResolvedTarget &target;

  BufferInfoAnalysis bufferInfo;
  LivenessPlanAnalysis liveness;
  CapacityPlanAnalysis capacityPlan;
  AllocationPlanAnalysis allocationPlan;

  llvm::DenseMap<unsigned, mlir::Value> rootPerfAlloc;
  llvm::DenseMap<mlir::Value, mlir::Value> valueMap;

  mlir::Value freeToken;
  mlir::Type tokenType;
  perf::ResRefAttr dmaReadRes;
  perf::ResRefAttr dmaWriteRes;
  perf::ResRefAttr arrayRes;

  // Token dependency graph nodes for transitive reduction of emitted edges.
  unsigned nextNodeId = 0;
  llvm::DenseMap<unsigned, std::vector<unsigned>> nodeDeps;
  llvm::DenseMap<mlir::Value, unsigned> tokenNode;

  FunctionLowering(mlir::func::FuncOp f, const ResolvedTarget &t,
                   BufferInfoAnalysis bi, LivenessPlanAnalysis lp,
                   CapacityPlanAnalysis cp, AllocationPlanAnalysis ap)
      : func(f), target(t), bufferInfo(std::move(bi)), liveness(std::move(lp)),
        capacityPlan(std::move(cp)), allocationPlan(std::move(ap)) {}

  mlir::Value lookup(mlir::Value v) const {
    auto it = valueMap.find(v);
    return it != valueMap.end() ? it->second : v;
  }

  unsigned registerNode(const llvm::SmallVectorImpl<mlir::Value> &depTokens) {
    unsigned id = nextNodeId++;
    std::vector<unsigned> deps;
    for (mlir::Value t : depTokens) {
      auto it = tokenNode.find(t);
      if (it != tokenNode.end())
        deps.push_back(it->second);
    }
    nodeDeps[id] = std::move(deps);
    return id;
  }

  bool reaches(unsigned from, unsigned target) const {
    if (from == target)
      return true;
    llvm::SmallPtrSet<mlir::Operation *, 32> dummy; (void)dummy;
    std::vector<unsigned> visited(nextNodeId, 0);
    std::vector<unsigned> stack = {from};
    if (from < visited.size())
      visited[from] = 1;
    while (!stack.empty()) {
      unsigned cur = stack.back();
      stack.pop_back();
      auto it = nodeDeps.find(cur);
      if (it == nodeDeps.end())
        continue;
      for (unsigned next : it->second) {
        if (next == target)
          return true;
        if (next < visited.size() && !visited[next]) {
          visited[next] = 1;
          stack.push_back(next);
        }
      }
    }
    return false;
  }

  /// Deduplicate tokens and drop tokens that happen-before another candidate
  /// in the list (transitive reduction of direct dependency edges).
  llvm::SmallVector<mlir::Value, 4>
  minimize(const llvm::SmallVectorImpl<mlir::Value> &cands) const {
    llvm::SmallVector<mlir::Value, 4> uniq;
    for (mlir::Value v : cands)
      if (v && v != freeToken && !llvm::is_contained(uniq, v))
        uniq.push_back(v);

    llvm::SmallVector<mlir::Value, 4> out;
    for (size_t i = 0; i < uniq.size(); ++i) {
      mlir::Value vi = uniq[i];
      bool redundant = false;
      auto idIt = tokenNode.find(vi);
      if (idIt != tokenNode.end()) {
        for (size_t j = 0; j < uniq.size(); ++j) {
          if (i == j)
            continue;
          auto otherIt = tokenNode.find(uniq[j]);
          // `reaches(x, y)` walks predecessor edges, so it holds iff y ≺ x.
          // If vi ≺ vj (reaches(id(vj), id(vi))), then any user waiting on vj
          // already transitively waits on vi, so direct edge vi -> user is
          // redundant.
          if (otherIt != tokenNode.end() &&
              reaches(otherIt->second, idIt->second)) {
            redundant = true;
            break;
          }
        }
      }
      if (!redundant)
        out.push_back(vi);
    }
    return out;
  }

  std::optional<unsigned> rootIndexOf(mlir::Value v) const {
    mlir::Value base = traceViewSource(v);
    auto alloc = base.getDefiningOp<mlir::memref::AllocOp>();
    if (!alloc)
      return std::nullopt;
    llvm::ArrayRef<BufferInfo> all = bufferInfo.getBuffers();
    for (unsigned i = 0; i < all.size(); ++i)
      if (all[i].alloc == alloc.getOperation())
        return i;
    return std::nullopt;
  }

  llvm::SmallVector<unsigned, 8> collectTouchedRoots(mlir::Region &region) const {
    std::vector<unsigned> mark(bufferInfo.getBuffers().size(), 0);
    for (const auto &ev : bufferInfo.getAccesses()) {
      mlir::Region *parentReg = ev.op->getParentRegion();
      if (parentReg == &region || region.isAncestor(parentReg))
        mark[ev.bufferIndex] = 1;
    }
    llvm::SmallVector<unsigned, 8> out;
    for (unsigned i = 0; i < mark.size(); ++i)
      if (mark[i])
        out.push_back(i);
    llvm::sort(out);
    return out;
  }

  bool regionHasMatmul(mlir::Region &region) const {
    bool found = false;
    region.walk([&](mlir::linalg::MatmulOp) { found = true; });
    return found;
  }

  bool validateRootUses() {
    llvm::ArrayRef<BufferInfo> all = bufferInfo.getBuffers();
    for (unsigned i = 0; i < all.size(); ++i) {
      mlir::Value rootVal = all[i].alloc->getResult(0);
      llvm::SmallVector<mlir::Value, 16> worklist = {rootVal};
      llvm::SmallPtrSet<mlir::Value, 16> visited = {rootVal};
      while (!worklist.empty()) {
        mlir::Value v = worklist.pop_back_val();
        for (mlir::Operation *user : v.getUsers()) {
          if (llvm::isa<mlir::memref::DeallocOp>(user))
            continue;
          if (auto view = llvm::dyn_cast<mlir::ViewLikeOpInterface>(user)) {
            if (view.getViewSource() == v && user->getNumResults() == 1) {
              if (visited.insert(user->getResult(0)).second)
                worklist.push_back(user->getResult(0));
              continue;
            }
          }
          if (llvm::isa<mlir::linalg::MatmulOp>(user))
            continue;
          if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(user)) {
            if (fill.getDpsInitOperand(0)->get() == v)
              continue;
          }
          if (auto lc = llvm::dyn_cast<mlir::linalg::CopyOp>(user)) {
            mlir::Value src = lc.getDpsInputOperand(0)->get();
            mlir::Value dst = lc.getDpsInitOperand(0)->get();
            if (src == v && dst != v) {
              if (rootIndexOf(dst).has_value()) {
                all[i].alloc->emitError("local-to-local copy between local tiles is unsupported");
                return false;
              }
              continue;
            }
            if (dst == v && !rootIndexOf(src).has_value())
              continue;
          }
          if (auto mc = llvm::dyn_cast<mlir::memref::CopyOp>(user)) {
            if (mc.getSource() == v && !rootIndexOf(mc.getTarget()).has_value())
              continue;
            if (mc.getTarget() == v && !rootIndexOf(mc.getSource()).has_value())
              continue;
          }
          all[i].alloc->emitError("local tile root escapes through unsupported op '")
              << user->getName().getStringRef() << "'";
          return false;
        }
      }
    }
    return true;
  }

  mlir::MemRefType withSpace(mlir::MemRefType orig, mlir::Attribute space) {
    return mlir::MemRefType::get(orig.getShape(), orig.getElementType(),
                                 orig.getLayout(), space);
  }

  mlir::LogicalResult lowerFunction(mlir::OpBuilder &entryBuilder) {
    mlir::ModuleOp module = llvm::cast<mlir::ModuleOp>(func->getParentOp());
    tokenType = perf::TokenType::get(module.getContext());
    dmaReadRes = perf::ResRefAttr::get(
        module.getContext(), target.getExecutorKind("dma_read"), 0);
    dmaWriteRes = perf::ResRefAttr::get(
        module.getContext(), target.getExecutorKind("dma_write"), 0);
    arrayRes = perf::ResRefAttr::get(
        module.getContext(), target.getExecutorKind("array"), 0);

    if (target.getExecutorKind("dma_read").empty() ||
        target.getExecutorKind("dma_write").empty() ||
        target.getExecutorKind("array").empty()) {
      module.emitError("target must define dma_read, dma_write and array executors");
      return mlir::failure();
    }

    if (!validateRootUses())
      return mlir::failure();

    mlir::Block &block = func.getBody().front();
    entryBuilder.setInsertionPointToStart(&block);
    mlir::Location loc = func.getLoc();
    perf::TokenInitOp initOp =
        perf::TokenInitOp::create(entryBuilder, loc, tokenType);
    freeToken = initOp.getResult();

    unsigned numRoots = bufferInfo.getBuffers().size();
    TokenState state;
    state.lastTok.assign(numRoots, freeToken);
    state.lastArrayTok = freeToken;

    // Emit all tracked local tile `perf.alloc`s at function entry.
    for (unsigned i = 0; i < numRoots; ++i) {
      const BufferPlacement *place = allocationPlan.getPlacement(i);
      mlir::Operation *allocOp = bufferInfo.getBuffers()[i].alloc;
      auto origTy = llvm::cast<mlir::MemRefType>(allocOp->getResult(0).getType());
      auto spaceAttr = perf::SpaceAttr::get(module.getContext(), place->spaceName,
                                            place->baseRow, place->rows);
      auto perfAlloc = perf::AllocOp::create(
          entryBuilder, allocOp->getLoc(), withSpace(origTy, spaceAttr));
      rootPerfAlloc[i] = perfAlloc.getResult();
      valueMap[allocOp->getResult(0)] = perfAlloc.getResult();
    }

    llvm::SmallVector<mlir::Operation *, 32> ops;
    for (mlir::Operation &op : block)
      if (!op.hasTrait<mlir::OpTrait::IsTerminator>() &&
          !llvm::isa<perf::TokenInitOp, perf::AllocOp>(op))
        ops.push_back(&op);

    for (mlir::Operation *op : ops) {
      // Insert before the next original op; newly created ops appear in order.
      mlir::OpBuilder opBuilder(op);
      if (mlir::failed(lowerOp(op, state, opBuilder)))
        return mlir::failure();
    }

    mlir::Operation *term = block.getTerminator();
    entryBuilder.setInsertionPoint(term);

    llvm::SmallVector<mlir::Value, 16> fenceCands;
    for (unsigned i = 0; i < numRoots; ++i)
      fenceCands.push_back(state.lastTok[i]);
    fenceCands.push_back(state.lastArrayTok);
    auto fenceDeps = minimize(fenceCands);
    if (!fenceDeps.empty())
      perf::FenceOp::create(entryBuilder, term->getLoc(), fenceDeps);

    if (auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(term)) {
      llvm::SmallVector<mlir::Value, 4> mappedRet;
      for (mlir::Value v : ret.getOperands())
        mappedRet.push_back(lookup(v));
      mlir::func::ReturnOp::create(entryBuilder, term->getLoc(), mappedRet);
    } else {
      term->emitError("expected func.return terminator");
      return mlir::failure();
    }
    return mlir::success();
  }

  void clonePureOp(mlir::Operation *op, mlir::OpBuilder &builder) {
    mlir::IRMapping mapping;
    for (mlir::Value operand : op->getOperands())
      mapping.map(operand, lookup(operand));
    mlir::Operation *cloned = builder.clone(*op, mapping);
    for (auto [oldR, newR] : llvm::zip(op->getResults(), cloned->getResults()))
      valueMap[oldR] = newR;
  }

  mlir::LogicalResult lowerOp(mlir::Operation *op, TokenState &state,
                              mlir::OpBuilder &builder) {
    mlir::Location loc = op->getLoc();

    // Pure index / arithmetic ops: clone with mapped operands.
    if (!llvm::isa<mlir::linalg::LinalgOp, mlir::memref::AllocOp,
                   mlir::memref::DeallocOp, mlir::memref::CopyOp,
                   mlir::memref::SubViewOp, mlir::memref::ViewOp,
                   mlir::scf::ForOp, mlir::scf::IfOp>(op) &&
        !op->getRegions().size()) {
      clonePureOp(op, builder);
      return mlir::success();
    }

    if (auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(op)) {
      if (rootIndexOf(alloc.getResult()).has_value()) {
        // Already mapped to its perf.alloc at entry.
        return mlir::success();
      }
      // Non-local staging buffer (e.g. bufferization DRAM temporary): keep it.
      llvm::SmallVector<mlir::Value, 4> dynamicSizes;
      for (mlir::Value ds : alloc.getDynamicSizes())
        dynamicSizes.push_back(lookup(ds));
      auto newAlloc = mlir::memref::AllocOp::create(
          builder, loc, alloc.getType(), dynamicSizes, alloc->getAttrs());
      valueMap[alloc.getResult()] = newAlloc.getResult();
      return mlir::success();
    }

    if (auto dealloc = llvm::dyn_cast<mlir::memref::DeallocOp>(op)) {
      if (!rootIndexOf(dealloc.getMemref()).has_value())
        mlir::memref::DeallocOp::create(builder, loc, lookup(dealloc.getMemref()));
      return mlir::success();
    }

    if (auto subview = llvm::dyn_cast<mlir::memref::SubViewOp>(op)) {
      mlir::Value src = lookup(subview.getSource());
      llvm::SmallVector<mlir::OpFoldResult, 4> offsets, sizes, strides;
      for (mlir::OpFoldResult ofr : subview.getMixedOffsets())
        offsets.push_back(mapFoldResult(ofr));
      for (mlir::OpFoldResult ofr : subview.getMixedSizes())
        sizes.push_back(mapFoldResult(ofr));
      for (mlir::OpFoldResult ofr : subview.getMixedStrides())
        strides.push_back(mapFoldResult(ofr));
      auto origTy = llvm::cast<mlir::MemRefType>(subview.getResult().getType());
      auto srcTy = llvm::cast<mlir::MemRefType>(src.getType());
      auto newTy = withSpace(origTy, srcTy.getMemorySpace());
      auto sv = mlir::memref::SubViewOp::create(builder, loc, newTy, src,
                                                offsets, sizes, strides);
      valueMap[subview.getResult()] = sv.getResult();
      return mlir::success();
    }

    if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(op)) {
      mlir::Value dst = fill.getDpsInitOperand(0)->get();
      if (auto idx = rootIndexOf(dst)) {
        // Local zero-seed C fill is subsumed by hardware zero seed: eliminate.
        // A/B tiles have copy seeds; an unexpected non-zero local fill is an
        // error (BufferInfo marks zero-filled A/B with SeedKind::Zero too).
        (void)isZeroScalar;
        return mlir::success();
      }
      // External DRAM zero fill (bufferization temp initialization): local C
      // tiles are fully computed and stored back by tile, and zero-seed tiles
      // do not read prior DRAM C, so host-side pre-zeroing is unnecessary and
      // Perf IR has no host fill op. Non-zero external fill is unsupported.
      if (isZeroScalar(fill.getDpsInputOperand(0)->get()))
        return mlir::success();
      op->emitError("non-zero DRAM fill is not supported in macro Perf lowering");
      return mlir::failure();
    }

    if (llvm::isa<mlir::linalg::CopyOp, mlir::memref::CopyOp>(op)) {
      mlir::Value src, dst;
      if (auto lc = llvm::dyn_cast<mlir::linalg::CopyOp>(op)) {
        src = lc.getDpsInputOperand(0)->get();
        dst = lc.getDpsInitOperand(0)->get();
      } else {
        auto mc = llvm::cast<mlir::memref::CopyOp>(op);
        src = mc.getSource();
        dst = mc.getTarget();
      }
      std::optional<unsigned> sIdx = rootIndexOf(src);
      std::optional<unsigned> dIdx = rootIndexOf(dst);
      mlir::Value mappedSrc = lookup(src);
      mlir::Value mappedDst = lookup(dst);

      if (dIdx && !sIdx) {
        int64_t bytes = byteSizeOfType(src.getType());
        auto deps = minimize(llvm::SmallVector<mlir::Value, 4>{state.lastTok[*dIdx]});
        auto load = perf::DmaLoadOp::create(
            builder, loc, tokenType, mappedSrc, mappedDst, deps,
            builder.getI64IntegerAttr(bytes), dmaReadRes,
            nullptr, nullptr, nullptr, nullptr);
        tokenNode[load.getToken()] = registerNode(deps);
        state.lastTok[*dIdx] = load.getToken();
        return mlir::success();
      }
      if (sIdx && !dIdx) {
        int64_t bytes = byteSizeOfType(dst.getType());
        auto deps = minimize(llvm::SmallVector<mlir::Value, 4>{state.lastTok[*sIdx]});
        auto store = perf::DmaStoreOp::create(
            builder, loc, tokenType, mappedSrc, mappedDst, deps,
            builder.getI64IntegerAttr(bytes), dmaWriteRes,
            nullptr, nullptr, nullptr, nullptr);
        tokenNode[store.getToken()] = registerNode(deps);
        state.lastTok[*sIdx] = store.getToken();
        return mlir::success();
      }
      // Pure external DRAM copy: drop self-copies over the same region.
      if (!sameExternalRegion(mappedSrc, mappedDst)) {
        if (llvm::isa<mlir::memref::CopyOp>(op))
          mlir::memref::CopyOp::create(builder, loc, mappedSrc, mappedDst);
        else
          mlir::linalg::CopyOp::create(builder, loc, mappedSrc, mappedDst);
      }
      return mlir::success();
    }

    if (auto mm = llvm::dyn_cast<mlir::linalg::MatmulOp>(op)) {
      mlir::Value a = mm.getDpsInputOperand(0)->get();
      mlir::Value b = mm.getDpsInputOperand(1)->get();
      mlir::Value c = mm.getDpsInitOperand(0)->get();
      auto aIdx = rootIndexOf(a), bIdx = rootIndexOf(b), cIdx = rootIndexOf(c);
      if (!aIdx || !bIdx || !cIdx) {
        mm.emitError("expected promoted local tile operands for matmul");
        return mlir::failure();
      }
      auto aTy = llvm::cast<mlir::MemRefType>(a.getType());
      auto bTy = llvm::cast<mlir::MemRefType>(b.getType());
      int64_t m = aTy.getDimSize(0), k = aTy.getDimSize(1), n = bTy.getDimSize(1);
      bool loadedSeed = bufferInfo.getBuffers()[*cIdx].seedKind == SeedKind::Loaded;

      llvm::SmallVector<mlir::Value, 8> cands = {
          state.lastTok[*aIdx], state.lastTok[*bIdx], state.lastTok[*cIdx],
          state.lastArrayTok};
      // Note: lastTok[cIdx] is needed for loaded seed (RAW on C init) and also
      // as WAR protection for zero seed (do not overwrite C before prior store).
      auto deps = minimize(cands);
      mlir::Value dVal = loadedSeed ? lookup(c) : mlir::Value();
      auto mmOp = perf::MatmulOp::create(
          builder, loc, tokenType, lookup(a), lookup(b), lookup(c), dVal, deps,
          builder.getI64IntegerAttr(m), builder.getI64IntegerAttr(n),
          builder.getI64IntegerAttr(k), builder.getStringAttr("fresh"),
          builder.getBoolAttr(true), nullptr, nullptr, nullptr, arrayRes, nullptr);
      tokenNode[mmOp.getToken()] = registerNode(deps);

      state.lastTok[*aIdx] = mmOp.getToken();
      state.lastTok[*bIdx] = mmOp.getToken();
      state.lastTok[*cIdx] = mmOp.getToken();
      state.lastArrayTok = mmOp.getToken();
      return mlir::success();
    }

    if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(op))
      return lowerForOp(forOp, state, builder);

    if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(op))
      return lowerIfOp(ifOp, state, builder);

    op->emitError("unsupported op in macro Perf lowering: ") << op->getName().getStringRef();
    return mlir::failure();
  }

  mlir::OpFoldResult mapFoldResult(mlir::OpFoldResult ofr) {
    if (auto v = llvm::dyn_cast<mlir::Value>(ofr))
      return mlir::OpFoldResult(lookup(v));
    return ofr;
  }

  /// Build new scf.for with extra loop-carried token arguments for every
  /// local root touched inside the body (plus array token if matmul present).
  mlir::LogicalResult lowerForOp(mlir::scf::ForOp forOp, TokenState &state,
                                 mlir::OpBuilder &builder) {
    mlir::Location loc = forOp.getLoc();
    llvm::SmallVector<unsigned, 8> touched = collectTouchedRoots(forOp.getRegion());
    bool hasMatmul = regionHasMatmul(forOp.getRegion());

    llvm::SmallVector<mlir::Value, 8> initVals;
    llvm::SmallVector<int, 8> oldIterArgToNewIdx(forOp.getInitArgs().size(), -1);
    mlir::Operation *origYieldOp = forOp.getBody()->getTerminator();
    for (unsigned i = 0; i < forOp.getInitArgs().size(); ++i) {
      mlir::Value initV = forOp.getInitArgs()[i];
      mlir::BlockArgument iterArg = forOp.getRegionIterArg(i);
      // Fold identity-carried external memref iter_args: if the loop yields the
      // iter_arg itself unchanged and its init is not a local tile root, keep
      // referring to the external memref directly (avoids DRAM temp plumbing
      // and loop-carried DRAM pointers in macro Perf IR).
      bool identityCarry = false;
      if (llvm::isa<mlir::MemRefType>(iterArg.getType()) &&
          !rootIndexOf(initV).has_value() && origYieldOp &&
          origYieldOp->getNumOperands() == forOp.getInitArgs().size() &&
          origYieldOp->getOperand(i) == iterArg) {
        identityCarry = true;
      }
      if (identityCarry) {
        valueMap[iterArg] = lookup(initV);
        continue;
      }
      oldIterArgToNewIdx[i] = static_cast<int>(initVals.size());
      initVals.push_back(lookup(initV));
      valueMap[iterArg] = initVals.back();
    }
    for (unsigned idx : touched)
      initVals.push_back(state.lastTok[idx]);
    if (hasMatmul)
      initVals.push_back(state.lastArrayTok);

    auto newFor = mlir::scf::ForOp::create(
        builder, loc, lookup(forOp.getLowerBound()), lookup(forOp.getUpperBound()),
        lookup(forOp.getStep()), initVals);

    // Populate new body block before its implicit terminator.
    mlir::Block *body = newFor.getBody();
    unsigned numOldBodyArgs = forOp.getBody()->getNumArguments();
    // Map induction variable (always body argument 0).
    valueMap[forOp.getBody()->getArgument(0)] = body->getArgument(0);
    // Map non-folded old iter_args to their corresponding new block arguments.
    unsigned nextArg = 1;
    for (unsigned i = 0; i < forOp.getInitArgs().size(); ++i) {
      if (oldIterArgToNewIdx[i] >= 0)
        valueMap[forOp.getRegionIterArg(i)] = body->getArgument(nextArg++);
    }

    TokenState bodyState = state;
    // Token iter_args follow induction var + surviving (non-folded) old iter_args.
    unsigned argBase = nextArg;
    for (unsigned k = 0; k < touched.size(); ++k)
      bodyState.lastTok[touched[k]] = body->getArgument(argBase + k);
    if (hasMatmul)
      bodyState.lastArrayTok = body->getArgument(argBase + touched.size());

    llvm::SmallVector<mlir::Operation *, 16> bodyOps;
    for (mlir::Operation &inner : *forOp.getBody())
      if (!inner.hasTrait<mlir::OpTrait::IsTerminator>())
        bodyOps.push_back(&inner);

    mlir::Operation *oldYield = forOp.getBody()->getTerminator();
    mlir::Operation *preEraseTerm =
        (!body->empty() && body->back().hasTrait<mlir::OpTrait::IsTerminator>())
            ? &body->back()
            : nullptr;
    for (mlir::Operation *innerOp : bodyOps) {
      mlir::OpBuilder innerBuilder(func.getContext());
      innerBuilder.setInsertionPoint(
          body, preEraseTerm ? preEraseTerm->getIterator() : body->end());
      if (mlir::failed(lowerOp(innerOp, bodyState, innerBuilder)))
        return mlir::failure();
    }

    llvm::SmallVector<mlir::Value, 16> yieldVals;
    for (unsigned i = 0; i < oldYield->getNumOperands(); ++i)
      if (oldIterArgToNewIdx[i] >= 0)
        yieldVals.push_back(lookup(oldYield->getOperand(i)));
    for (unsigned idx : touched)
      yieldVals.push_back(bodyState.lastTok[idx]);
    if (hasMatmul)
      yieldVals.push_back(bodyState.lastArrayTok);

    if (preEraseTerm && preEraseTerm->getBlock() == body)
      preEraseTerm->erase();
    mlir::OpBuilder yb(func.getContext());
    yb.setInsertionPoint(body, body->end());
    mlir::scf::YieldOp::create(yb, loc, yieldVals);

    unsigned resCursor = 0;
    for (unsigned i = 0; i < forOp.getNumResults(); ++i) {
      if (oldIterArgToNewIdx[i] >= 0)
        valueMap[forOp.getResult(i)] = newFor.getResult(resCursor++);
      else
        valueMap[forOp.getResult(i)] = lookup(forOp.getInitArgs()[i]);
    }

    unsigned resBase = resCursor;
    for (unsigned k = 0; k < touched.size(); ++k)
      state.lastTok[touched[k]] = newFor.getResult(resBase + k);
    if (hasMatmul)
      state.lastArrayTok = newFor.getResult(resBase + touched.size());
    return mlir::success();
  }

  mlir::LogicalResult lowerIfOp(mlir::scf::IfOp ifOp, TokenState &state,
                                mlir::OpBuilder &builder) {
    mlir::Location loc = ifOp.getLoc();
    llvm::SmallVector<unsigned, 8> touched =
        collectTouchedRoots(ifOp->getRegion(0));
    for (mlir::Region &reg : ifOp->getRegions()) {
      if (&reg != &ifOp->getRegion(0)) {
        for (unsigned r : collectTouchedRoots(reg))
          if (!llvm::is_contained(touched, r))
            touched.push_back(r);
      }
    }
    llvm::sort(touched);
    bool hasMatmul = false;
    for (mlir::Region &reg : ifOp->getRegions())
      if (regionHasMatmul(reg))
        hasMatmul = true;

    llvm::SmallVector<mlir::Type, 8> resultTypes;
    for (mlir::Type t : ifOp.getResultTypes())
      resultTypes.push_back(t);
    for (unsigned i = 0; i < touched.size() + (hasMatmul ? 1 : 0); ++i)
      resultTypes.push_back(tokenType);

    bool hasElse = ifOp->getRegion(1).empty() == false && ifOp.elseBlock() != nullptr;
    auto newIf = mlir::scf::IfOp::create(builder, loc, resultTypes,
                                         lookup(ifOp.getCondition()), hasElse);

    auto buildBranch = [&](mlir::Region &srcRegion, mlir::Block *dstBlock)
        -> mlir::LogicalResult {
      TokenState branchState = state;
      llvm::SmallVector<mlir::Operation *, 16> ops;
      for (mlir::Operation &inner : srcRegion.front())
        if (!inner.hasTrait<mlir::OpTrait::IsTerminator>())
          ops.push_back(&inner);
      mlir::Operation *preTerm =
          (!dstBlock->empty() &&
           dstBlock->back().hasTrait<mlir::OpTrait::IsTerminator>())
              ? &dstBlock->back()
              : nullptr;
      for (mlir::Operation *innerOp : ops) {
        mlir::OpBuilder innerBuilder(func.getContext());
        innerBuilder.setInsertionPoint(
            dstBlock, preTerm ? preTerm->getIterator() : dstBlock->end());
        if (mlir::failed(lowerOp(innerOp, branchState, innerBuilder)))
          return mlir::failure();
      }
      llvm::SmallVector<mlir::Value, 16> yieldVals;
      if (auto y = llvm::dyn_cast<mlir::scf::YieldOp>(srcRegion.front().getTerminator()))
        for (mlir::Value yv : y.getOperands())
          yieldVals.push_back(lookup(yv));
      for (unsigned idx : touched)
        yieldVals.push_back(branchState.lastTok[idx]);
      if (hasMatmul)
        yieldVals.push_back(branchState.lastArrayTok);
      if (preTerm && preTerm->getBlock() == dstBlock)
        preTerm->erase();
      mlir::OpBuilder yb(func.getContext());
      yb.setInsertionPoint(dstBlock, dstBlock->end());
      mlir::scf::YieldOp::create(yb, loc, yieldVals);
      return mlir::success();
    };

    if (mlir::failed(buildBranch(ifOp.getThenRegion(), newIf.thenBlock())))
      return mlir::failure();

    if (hasElse) {
      if (mlir::failed(buildBranch(ifOp->getRegion(1), newIf.elseBlock())))
        return mlir::failure();
    } else {
      // No else branch: pass incoming token state through unchanged.
      mlir::Block *elseB = newIf.elseBlock();
      llvm::SmallVector<mlir::Value, 16> yieldVals;
      for (unsigned i = 0; i < ifOp.getNumResults(); ++i)
        yieldVals.push_back(lookup(ifOp.getResult(i)));
      for (unsigned idx : touched)
        yieldVals.push_back(state.lastTok[idx]);
      if (hasMatmul)
        yieldVals.push_back(state.lastArrayTok);
      if (!elseB->empty() &&
          elseB->back().hasTrait<mlir::OpTrait::IsTerminator>())
        elseB->back().erase();
      mlir::OpBuilder yb(func.getContext());
      yb.setInsertionPoint(elseB, elseB->end());
      mlir::scf::YieldOp::create(yb, loc, yieldVals);
    }

    for (unsigned i = 0; i < ifOp.getNumResults(); ++i)
      valueMap[ifOp.getResult(i)] = newIf.getResult(i);

    unsigned resBase = ifOp.getNumResults();
    for (unsigned k = 0; k < touched.size(); ++k)
      state.lastTok[touched[k]] = newIf.getResult(resBase + k);
    if (hasMatmul)
      state.lastArrayTok = newIf.getResult(resBase + touched.size());
    return mlir::success();
  }
};

} // namespace

namespace lucid::conversion {

class LowerToPerfPass
    : public mlir::PassWrapper<LowerToPerfPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToPerfPass)

  mlir::Pass::Option<std::string> targetFile{
      *this, "target-file", llvm::cl::init(""),
      llvm::cl::desc("Path to standalone MLIR file containing perf.target_def")};

  LowerToPerfPass() = default;
  LowerToPerfPass(const LowerToPerfPass &other) : PassWrapper(other) {
    targetFile = other.targetFile.getValue();
  }

  llvm::StringRef getArgument() const override { return "lower-to-perf"; }

  llvm::StringRef getDescription() const override {
    return "Lower promoted local-tile Linalg IR to macro Perf IR";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<perf::PerfDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect, mlir::linalg::LinalgDialect,
                    mlir::memref::MemRefDialect, mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto target = lucid::conversion::resolveTarget(module, targetFile.getValue());
    if (mlir::failed(target)) {
      signalPassFailure();
      return;
    }

    // Keep output self-contained: ensure the module carries perf.target_def.
    // Clone across contexts by round-tripping the target config attribute so
    // all attribute storage belongs to this module's MLIRContext.
    if (target->ownedTargetModule) {
      std::string attrStr;
      llvm::raw_string_ostream attrOs(attrStr);
      attrOs << target->targetDef->getAttr("config");
      mlir::Attribute parsedAttr =
          mlir::parseAttribute(attrStr, module.getContext());
      if (!parsedAttr) {
        module.emitError("failed to import target config attribute into module context");
        signalPassFailure();
        return;
      }
      mlir::OpBuilder modBuilder(module.getContext());
      modBuilder.setInsertionPointToStart(module.getBody());
      perf::TargetDefOp::create(
          modBuilder, module.getLoc(), target->targetDef.getSymName(),
          llvm::cast<perf::TargetAttr>(parsedAttr));
    }

    llvm::SmallVector<mlir::func::FuncOp, 4> funcs;
    for (mlir::func::FuncOp f : module.getOps<mlir::func::FuncOp>())
      funcs.push_back(f);

    for (mlir::func::FuncOp f : funcs) {
      bool hasMatmul = false;
      f.walk([&](mlir::linalg::MatmulOp) { hasMatmul = true; });
      if (!hasMatmul)
        continue;

      // Snapshot TOP-LEVEL original statements only (erasing a statement
      // recursively erases its nested regions; never erase both parent and
      // child raw pointers).
      std::vector<mlir::Operation *> originalTopOps;
      mlir::Block &origBlock = f.getBody().front();
      for (mlir::Operation &op : origBlock)
        if (!op.hasTrait<mlir::OpTrait::IsTerminator>())
          originalTopOps.push_back(&op);
      mlir::Operation *origTerm = origBlock.getTerminator();

      auto bi = BufferInfoAnalysis::create(f);
      if (mlir::failed(bi)) {
        signalPassFailure();
        return;
      }
      auto lp = LivenessPlanAnalysis::create(f, *bi);
      if (mlir::failed(lp)) {
        signalPassFailure();
        return;
      }
      auto cp = CapacityPlanAnalysis::create(module, *bi, *lp, *target);
      if (mlir::failed(cp)) {
        signalPassFailure();
        return;
      }
      auto ap = AllocationPlanAnalysis::create(module, *bi, *lp, cp->getPlan());
      if (mlir::failed(ap)) {
        signalPassFailure();
        return;
      }

      FunctionLowering lowering(f, *target, std::move(*bi), std::move(*lp),
                                std::move(*cp), std::move(*ap));
      mlir::OpBuilder entryBuilder(f.getContext());
      entryBuilder.setInsertionPointToStart(&f.getBody().front());
      if (mlir::failed(lowering.lowerFunction(entryBuilder))) {
        signalPassFailure();
        return;
      }

      // Erase original top-level statements in reverse program order so
      // later users of SSA results are removed before their producers.
      for (mlir::Operation *op : llvm::reverse(originalTopOps)) {
        op->dropAllDefinedValueUses();
        op->erase();
      }
      if (origTerm && origTerm->getBlock() == &f.getBody().front())
        origTerm->erase();
    }

    if (mlir::failed(mlir::verify(module))) {
      signalPassFailure();
      return;
    }
  }
};

std::unique_ptr<mlir::Pass> createLowerToPerfPass() {
  return std::make_unique<LowerToPerfPass>();
}

void registerLowerToPerfPass() {
  mlir::PassRegistration<LowerToPerfPass>();
}

} // namespace lucid::conversion
