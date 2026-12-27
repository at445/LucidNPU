#include "analysis/BufferInfo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/IR/AsmState.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

namespace {

using lucid::analysis::AccessEvent;
using lucid::analysis::AccessKind;
using lucid::analysis::BufferInfo;
using lucid::analysis::BufferRole;
using lucid::analysis::SeedKind;

/// Follow a memref value through views, casts and scf loop-carried arguments
/// back to its root memref::AllocOp (nullptr for function arguments).
mlir::memref::AllocOp traceRootAlloc(mlir::Value value,
                                     llvm::SmallPtrSetImpl<mlir::Value> &seen) {
  if (!seen.insert(value).second)
    return {};

  if (auto alloc = value.getDefiningOp<mlir::memref::AllocOp>())
    return alloc;

  if (auto viewLike = value.getDefiningOp<mlir::ViewLikeOpInterface>())
    return traceRootAlloc(viewLike.getViewSource(), seen);
  if (auto cast = value.getDefiningOp<mlir::CastOpInterface>())
    return traceRootAlloc(cast->getOperand(0), seen);

  if (auto arg = llvm::dyn_cast<mlir::BlockArgument>(value)) {
    if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(
            arg.getOwner()->getParentOp())) {
      if (arg.getOwner() == loop.getBody() && arg.getArgNumber() > 0) {
        unsigned iterIndex = arg.getArgNumber() - 1;
        if (iterIndex < loop.getInitArgs().size())
          return traceRootAlloc(loop.getInitArgs()[iterIndex], seen);
      }
    }
  }
  return {};
}

mlir::memref::AllocOp traceRootAlloc(mlir::Value value) {
  llvm::SmallPtrSet<mlir::Value, 8> seen;
  return traceRootAlloc(value, seen);
}

/// Collect memory-effecting operations that touch memrefs in lexical program
/// order. Structured control flow (scf.for / scf.if) is traversed transparently
/// so program points can be compared across nested loop levels.
void collectMemoryEvents(mlir::Region &region,
                         llvm::SmallVectorImpl<mlir::Operation *> &events) {
  for (mlir::Block &block : region) {
    for (mlir::Operation &op : block) {
      if (llvm::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op)) {
        for (mlir::Region &inner : op.getRegions())
          collectMemoryEvents(inner, events);
        continue;
      }
      if (llvm::isa<mlir::MemoryEffectOpInterface>(op))
        events.push_back(&op);
    }
  }
}

bool isLocalCopy(mlir::Operation *op) {
  return llvm::isa<mlir::linalg::CopyOp, mlir::memref::CopyOp>(op);
}

void getCopySrcDst(mlir::Operation *op, mlir::Value &src, mlir::Value &dst) {
  if (auto copy = llvm::dyn_cast<mlir::linalg::CopyOp>(op)) {
    src = copy.getDpsInputOperand(0)->get();
    dst = copy.getDpsInitOperand(0)->get();
    return;
  }
  auto copy = llvm::cast<mlir::memref::CopyOp>(op);
  src = copy.getSource();
  dst = copy.getTarget();
}

bool isZeroConstant(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue()))
    return intAttr.getValue().isZero();
  if (auto floatAttr = llvm::dyn_cast<mlir::FloatAttr>(constant.getValue()))
    return floatAttr.getValue().isZero();
  return false;
}

llvm::StringRef roleName(BufferRole role) {
  switch (role) {
  case BufferRole::A:
    return "A";
  case BufferRole::B:
    return "B";
  case BufferRole::C:
    return "C";
  }
  llvm_unreachable("unknown buffer role");
}

llvm::StringRef seedName(SeedKind kind) {
  switch (kind) {
  case SeedKind::Zero:
    return "zero";
  case SeedKind::Loaded:
    return "loaded";
  }
  llvm_unreachable("unknown seed kind");
}

llvm::StringRef accessKindName(AccessKind kind) {
  switch (kind) {
  case AccessKind::Read:
    return "R";
  case AccessKind::Write:
    return "W";
  case AccessKind::ReadWrite:
    return "RW";
  }
  llvm_unreachable("unknown access kind");
}

} // namespace

namespace lucid::analysis {

mlir::FailureOr<BufferInfoAnalysis>
BufferInfoAnalysis::create(mlir::Operation *scope) {
  BufferInfoAnalysis result;

  // ------------------------------------------------------------------
  // 1. Collect local root allocations feeding linalg.matmul.
  //    Function arguments / non-promoted inputs are rejected up front so the
  //    precondition (promote must run first) fails loudly, not silently.
  // ------------------------------------------------------------------
  llvm::DenseMap<mlir::Operation *, BufferRole> roles;
  llvm::DenseMap<mlir::Operation *, SeedKind> seeds;
  llvm::SmallVector<mlir::memref::AllocOp, 8> allocs;

  scope->walk([&](mlir::memref::AllocOp alloc) { allocs.push_back(alloc); });

  auto registerOperandRole = [&](mlir::Value operand, BufferRole role,
                                 mlir::linalg::MatmulOp matmul)
      -> mlir::LogicalResult {
    mlir::memref::AllocOp alloc = traceRootAlloc(operand);
    if (!alloc) {
      matmul.emitError("matmul operand ")
          << roleName(role)
          << " is not backed by a local memref.alloc; run --promote before "
             "BufferInfo analysis";
      return mlir::failure();
    }

    if (auto it = roles.find(alloc.getOperation()); it != roles.end() &&
        it->second != role) {
      alloc.emitError("root buffer has conflicting matmul roles ")
          << roleName(it->second) << " and " << roleName(role);
      return mlir::failure();
    }
    roles[alloc.getOperation()] = role;

    if (role == BufferRole::C) {
      auto seedAttr = matmul->getAttrOfType<mlir::StringAttr>("lucid.seed");
      if (!seedAttr || (seedAttr.getValue() != "zero" &&
                        seedAttr.getValue() != "loaded")) {
        matmul.emitError("expected 'lucid.seed' = \"zero\" or \"loaded\" on "
                         "matmul; run --promote before BufferInfo");
        return mlir::failure();
      }
      SeedKind seed = seedAttr.getValue() == "zero" ? SeedKind::Zero
                                                   : SeedKind::Loaded;
      if (auto it = seeds.find(alloc.getOperation()); it != seeds.end() &&
          it->second != seed) {
        alloc.emitError("C root is used with conflicting lucid.seed values");
        return mlir::failure();
      }
      seeds[alloc.getOperation()] = seed;
    }
    return mlir::success();
  };

  llvm::SmallVector<mlir::linalg::MatmulOp, 8> matmuls;
  scope->walk([&](mlir::linalg::MatmulOp matmul) { matmuls.push_back(matmul); });

  for (mlir::linalg::MatmulOp matmul : matmuls) {
    if (mlir::failed(registerOperandRole(matmul.getDpsInputOperand(0)->get(),
                                         BufferRole::A, matmul)) ||
        mlir::failed(registerOperandRole(matmul.getDpsInputOperand(1)->get(),
                                         BufferRole::B, matmul)) ||
        mlir::failed(registerOperandRole(matmul.getDpsInitOperand(0)->get(),
                                         BufferRole::C, matmul)))
      return mlir::failure();
  }

  for (mlir::memref::AllocOp alloc : allocs) {
    auto it = roles.find(alloc.getOperation());
    if (it == roles.end())
      continue; // Not a local matmul tile (e.g. an outer bufferization temp).

    auto memRefType = llvm::dyn_cast<mlir::MemRefType>(alloc.getType());
    if (!memRefType || !memRefType.hasStaticShape()) {
      alloc.emitError("local tile root must have a static memref shape");
      return mlir::failure();
    }

    BufferInfo info;
    info.alloc = alloc.getOperation();
    info.role = it->second;
    if (info.role == BufferRole::C)
      info.seedKind = seeds[alloc.getOperation()];

    int64_t elemBits = memRefType.getElementType().getIntOrFloatBitWidth();
    int64_t elemBytes = elemBits > 0 ? (elemBits + 7) / 8 : 1;
    int64_t elements = 1;
    for (int64_t dim : memRefType.getShape())
      elements *= dim;
    info.bytes = elements * elemBytes;

    // Nearest enclosing scf.for of the alloc site (scoped to `scope`).
    for (mlir::Operation *parent = alloc->getParentOp(); parent && parent != scope;
         parent = parent->getParentOp()) {
      if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(parent)) {
        info.owningLoop = forOp;
        break;
      }
    }

    result.allocToIndex[alloc.getOperation()] = result.buffers.size();
    result.buffers.push_back(info);
  }

  // ------------------------------------------------------------------
  // 2. Program-event positions over memory-touching ops.
  //    Each event at position p spans [p, p + 1); a buffer's half-open
  //    interval is [minPos, maxPos + 1).
  // ------------------------------------------------------------------
  llvm::SmallVector<mlir::Operation *, 64> events;
  for (mlir::Region &region : scope->getRegions())
    collectMemoryEvents(region, events);

  auto rootIndexOf = [&](mlir::Value value) -> std::optional<unsigned> {
    if (!llvm::isa<mlir::MemRefType>(value.getType()))
      return std::nullopt;
    mlir::memref::AllocOp alloc = traceRootAlloc(value);
    if (!alloc)
      return std::nullopt;
    auto it = result.allocToIndex.find(alloc.getOperation());
    if (it == result.allocToIndex.end())
      return std::nullopt;
    return it->second;
  };

  auto touch = [&](unsigned index, int64_t pos) {
    BufferInfo &info = result.buffers[index];
    info.firstUse = info.firstUse < 0 ? pos : std::min(info.firstUse, pos);
    info.lastUse = std::max(info.lastUse, pos);
  };

  auto recordAccess = [&](mlir::Operation *op, unsigned index, int64_t pos,
                          AccessKind kind) {
    result.accesses.push_back(AccessEvent{op, index, pos, kind});
  };

  for (size_t i = 0; i < events.size(); ++i) {
    mlir::Operation *event = events[i];
    int64_t pos = static_cast<int64_t>(i);

    // Alloc/dealloc manage storage lifetime, not tile data reads/writes.
    // In particular, hoisted deallocs at function exit must not stretch
    // the conservative data live interval to the end of the function.
    if (llvm::isa<mlir::memref::AllocOp, mlir::memref::DeallocOp>(event))
      continue;

    if (auto matmul = llvm::dyn_cast<mlir::linalg::MatmulOp>(event)) {
      // Matmul A and B are pure reads; C (outs) is read+write in promoted IR
      // (loaded seed accumulates onto initial C; zero seed accumulates after
      // an explicit local zero fill, which is itself a Write access).
      mlir::Value a = matmul.getDpsInputOperand(0)->get();
      mlir::Value b = matmul.getDpsInputOperand(1)->get();
      mlir::Value c = matmul.getDpsInitOperand(0)->get();
      std::optional<unsigned> aIdx = rootIndexOf(a);
      std::optional<unsigned> bIdx = rootIndexOf(b);
      std::optional<unsigned> cIdx = rootIndexOf(c);

      for (std::optional<unsigned> idx : {aIdx, bIdx, cIdx})
        if (idx)
          touch(*idx, pos);
      if (aIdx)
        recordAccess(event, *aIdx, pos, AccessKind::Read);
      if (bIdx)
        recordAccess(event, *bIdx, pos, AccessKind::Read);
      if (cIdx)
        recordAccess(event, *cIdx, pos,
                     result.buffers[*cIdx].seedKind == SeedKind::Loaded
                         ? AccessKind::ReadWrite
                         : AccessKind::Write);
      continue;
    }

    if (auto fill = llvm::dyn_cast<mlir::linalg::FillOp>(event)) {
      mlir::Value dst = fill.getDpsInitOperand(0)->get();
      if (auto idx = rootIndexOf(dst)) {
        BufferInfo &info = result.buffers[*idx];
        touch(*idx, pos);
        recordAccess(event, *idx, pos, AccessKind::Write);
        info.initializers.push_back(event);
        if (info.role != BufferRole::C && isZeroConstant(
                                              fill.getDpsInputOperand(0)->get()))
          info.seedKind = SeedKind::Zero;
      }
      continue;
    }

    if (isLocalCopy(event)) {
      mlir::Value src, dst;
      getCopySrcDst(event, src, dst);
      std::optional<unsigned> srcIdx = rootIndexOf(src);
      std::optional<unsigned> dstIdx = rootIndexOf(dst);

      if (srcIdx)
        touch(*srcIdx, pos);
      if (dstIdx)
        touch(*dstIdx, pos);

      // Record source read before destination write on self-copy (self-copies
      // are typically removed by promote, but keep ordering well-defined).
      if (srcIdx)
        recordAccess(event, *srcIdx, pos, AccessKind::Read);
      if (dstIdx)
        recordAccess(event, *dstIdx, pos, AccessKind::Write);

      if (dstIdx && (!srcIdx || *srcIdx != *dstIdx)) {
        BufferInfo &info = result.buffers[*dstIdx];
        info.initializers.push_back(event);
        if (!srcIdx) {
          // Source is external (function argument or non-local global buffer).
          info.copyIn.push_back(event);
          if (info.role != BufferRole::C)
            info.seedKind = SeedKind::Loaded;
        }
      }
      if (srcIdx && (!dstIdx || *dstIdx != *srcIdx)) {
        BufferInfo &info = result.buffers[*srcIdx];
        // Store out of a local tile: destination is not another tracked root.
        info.copyOut.push_back(event);
      }
      continue;
    }

    // Conservative fallback for any other op touching local buffers.
    llvm::SmallVector<unsigned, 4> touchedIdx;
    for (mlir::Value operand : event->getOperands()) {
      if (auto idx = rootIndexOf(operand)) {
        touch(*idx, pos);
        if (!llvm::is_contained(touchedIdx, *idx)) {
          touchedIdx.push_back(*idx);
          recordAccess(event, *idx, pos, AccessKind::ReadWrite);
        }
      }
    }
  }

  // Include alloc position conservatively when alloc precedes its first
  // memory access (which is always true by dominance, but allocs without
  // explicit memory effects are not in `events`).
  for (BufferInfo &info : result.buffers) {
    if (info.firstUse < 0) {
      info.alloc->emitError("local matmul tile buffer is never used");
      return mlir::failure();
    }
    info.lastUse += 1; // half-open [firstUse, lastUse)

    // Validate A/B inputs have an initializer (promote normally guarantees this).
    if (info.role != BufferRole::C && info.initializers.empty()) {
      info.alloc->emitError("local matmul input buffer has no initializer");
      return mlir::failure();
    }
  }

  return result;
}

const BufferInfo *
BufferInfoAnalysis::findByAlloc(mlir::Operation *alloc) const {
  auto it = allocToIndex.find(alloc);
  return it == allocToIndex.end() ? nullptr : &buffers[it->second];
}

const BufferInfo *BufferInfoAnalysis::findByValue(mlir::Value value) const {
  mlir::memref::AllocOp alloc = traceRootAlloc(value);
  return alloc ? findByAlloc(alloc.getOperation()) : nullptr;
}

std::optional<unsigned>
BufferInfoAnalysis::getBufferIndex(mlir::Operation *alloc) const {
  auto it = allocToIndex.find(alloc);
  if (it == allocToIndex.end())
    return std::nullopt;
  return it->second;
}

void BufferInfoAnalysis::print(llvm::raw_ostream &os, bool showAccesses) const {
  os << "BufferInfo: buffers=" << buffers.size() << '\n';
  for (const BufferInfo &info : buffers) {
    mlir::AsmState state(info.alloc->getParentOp());
    os << "  root=";
    info.alloc->getResult(0).printAsOperand(os, state);
    os << " role=" << roleName(info.role)
       << " bytes=" << info.bytes
       << " seed=" << seedName(info.seedKind)
       << " live=[" << info.firstUse << ", " << info.lastUse << ")"
       << " owning_loop=" << (info.owningLoop ? "scf.for" : "none")
       << " copy_in=" << info.copyIn.size()
       << " copy_out=" << info.copyOut.size()
       << " initializers=" << info.initializers.size() << '\n';
  }
  if (showAccesses && !buffers.empty()) {
    os << "AccessEvents: count=" << accesses.size() << '\n';
    mlir::Operation *scopeRoot = buffers.front().alloc;
    while (scopeRoot->getParentOp() &&
           !llvm::isa<mlir::func::FuncOp, mlir::ModuleOp>(scopeRoot))
      scopeRoot = scopeRoot->getParentOp();
    mlir::AsmState state(scopeRoot);
    for (const AccessEvent &acc : accesses) {
      os << "  pos=" << acc.pos
         << " buf=" << acc.bufferIndex
         << "(role=" << roleName(buffers[acc.bufferIndex].role) << ")"
         << " kind=" << accessKindName(acc.kind)
         << " op=" << acc.op->getName().getStringRef()
         << " root=";
      buffers[acc.bufferIndex].alloc->getResult(0).printAsOperand(os, state);
      os << '\n';
    }
  }
}

namespace {

class BufferInfoInspectPass
    : public mlir::PassWrapper<BufferInfoInspectPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferInfoInspectPass)

  BufferInfoInspectPass() = default;
  BufferInfoInspectPass(const BufferInfoInspectPass &other) : PassWrapper(other) {
    showAccesses = other.showAccesses.getValue();
  }

  llvm::StringRef getArgument() const override { return "buffer-info"; }

  mlir::Pass::Option<bool> showAccesses{
      *this, "show-accesses", llvm::cl::init(false),
      llvm::cl::desc("Also print the per-root read/write AccessEvent table")};

  llvm::StringRef getDescription() const override {
    return "Compute and print BufferInfo facts for promoted local tiles";
  }

  void runOnOperation() override {
    // Run sequentially on each function so stdout ordering is deterministic.
    for (mlir::func::FuncOp func : getOperation().getOps<mlir::func::FuncOp>()) {
      auto analysis = BufferInfoAnalysis::create(func);
      if (mlir::failed(analysis)) {
        signalPassFailure();
        return;
      }
      llvm::outs() << "Function @" << func.getName() << ": ";
      analysis->print(llvm::outs(), showAccesses.getValue());
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createBufferInfoPass() {
  return std::make_unique<BufferInfoInspectPass>();
}

void registerBufferInfoPass() {
  mlir::PassRegistration<BufferInfoInspectPass>();
}

} // namespace lucid::analysis
