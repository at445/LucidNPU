#include "conversion/TargetGeometry.h"

#include "perf/dialect/PerfAttrs.h"
#include "perf/dialect/PerfDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"

/// Standalone top-level `--target-file` option, independent of any specific
/// pass. It exists mainly as a CI convenience so test pipelines can inject a
/// target without editing the input IR. When omitted, the target is resolved
/// silently from the `perf.target_def` inside the input module, which is the
/// canonical workflow.
static llvm::cl::opt<std::string> globalTargetFile(
    "target-file", llvm::cl::init(""),
    llvm::cl::desc(
        "Path to a standalone .mlir file containing exactly one "
        "perf.target_def. Intended as a CI convenience; the canonical "
        "workflow keeps the target inline in the input module."));

namespace {

using lucid::conversion::SramSpaceGeometry;

mlir::FailureOr<perf::TargetDefOp>
extractSingleTargetDef(mlir::Operation *root, llvm::StringRef originDesc,
                       mlir::Location fallbackLoc) {
  llvm::SmallVector<perf::TargetDefOp, 4> targets;
  root->walk([&](perf::TargetDefOp op) { targets.push_back(op); });
  if (targets.empty()) {
    mlir::OpBuilder builder(root);
    (void)builder;
    mlir::emitError(fallbackLoc, "no perf.target_def found in " + originDesc +
                                     "; provide one in the input module or "
                                     "pass -target-file=<file.mlir>");
    return mlir::failure();
  }
  if (targets.size() > 1) {
    targets[1].emitError("expected exactly one perf.target_def in ")
        << originDesc << ", found " << targets.size();
    return mlir::failure();
  }
  return targets.front();
}

mlir::LogicalResult
collectSpaceGeometry(perf::TargetDefOp targetDef,
                     llvm::SmallVectorImpl<SramSpaceGeometry> &out) {
  for (mlir::Attribute attr : targetDef.getConfig().getMemorySpaces()) {
    auto sram = llvm::dyn_cast<perf::MemSpaceAttr>(attr);
    if (!sram) {
      targetDef.emitError("memory_spaces entry is not #perf.sram");
      return mlir::failure();
    }
    if (sram.getRowWidthBytes() <= 0 || sram.getCapacityKib() <= 0) {
      targetDef.emitError("target memory space ")
          << sram.getName() << " must have positive row_width_bytes and capacity_kib";
      return mlir::failure();
    }
    SramSpaceGeometry space;
    space.name = sram.getName().str();
    space.capacityKiB = sram.getCapacityKib();
    space.rowWidthBytes = sram.getRowWidthBytes();
    space.capacityRows = (sram.getCapacityKib() * 1024) / sram.getRowWidthBytes();
    space.banks = sram.getBanks();
    space.interleave = sram.getInterleave().str();
    out.push_back(space);
  }

  for (mlir::Attribute execAttr : targetDef.getConfig().getExecutors()) {
    auto exec = llvm::dyn_cast<perf::ExecutorFamilyAttr>(execAttr);
    if (!exec)
      continue;
    for (mlir::Attribute spName : exec.getSpaces()) {
      auto nameAttr = llvm::dyn_cast<mlir::StringAttr>(spName);
      if (!nameAttr)
        continue;
      for (SramSpaceGeometry &space : out)
        if (space.name == nameAttr.getValue())
          space.executorKinds.push_back(exec.getKind().str());
    }
  }
  return mlir::success();
}

} // namespace

namespace lucid::conversion {

const SramSpaceGeometry *ResolvedTarget::findSpace(llvm::StringRef name) const {
  for (const SramSpaceGeometry &space : spaces)
    if (space.name == name)
      return &space;
  return nullptr;
}

int64_t ResolvedTarget::getRowWidth(llvm::StringRef name) const {
  const SramSpaceGeometry *s = findSpace(name);
  return s ? s->rowWidthBytes : 0;
}

int64_t ResolvedTarget::getCapacityRows(llvm::StringRef name) const {
  const SramSpaceGeometry *s = findSpace(name);
  return s ? s->capacityRows : 0;
}

std::string ResolvedTarget::getExecutorKind(llvm::StringRef kind) const {
  auto targetAttr = targetDef->getAttrOfType<perf::TargetAttr>("config");
  if (!targetAttr)
    return {};
  for (mlir::Attribute execAttr : targetAttr.getExecutors()) {
    if (auto exec = llvm::dyn_cast<perf::ExecutorFamilyAttr>(execAttr))
      if (exec.getKind() == kind)
        return exec.getKind().str();
  }
  return {};
}

mlir::FailureOr<ResolvedTarget> resolveTarget(mlir::ModuleOp moduleOp) {
  ResolvedTarget result;

  // The top-level --target-file (CI convenience) overrides the inline target.
  llvm::StringRef effectiveFile = globalTargetFile.getValue();

  if (!effectiveFile.empty()) {
    mlir::DialectRegistry registry;
    registry.insert<perf::PerfDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect, mlir::memref::MemRefDialect>();
    auto context = std::make_shared<mlir::MLIRContext>(registry);
    context->loadAllAvailableDialects();

    auto parsed = std::make_shared<mlir::OwningOpRef<mlir::ModuleOp>>(
        mlir::parseSourceFile<mlir::ModuleOp>(effectiveFile.str(),
                                              context.get()));
    if (!*parsed || !parsed->get()) {
      moduleOp.emitError("failed to parse target MLIR file '")
          << effectiveFile << "'";
      return mlir::failure();
    }
    mlir::Operation *parsedRoot = parsed->get().getOperation();
    auto td =
        extractSingleTargetDef(parsedRoot, effectiveFile, moduleOp.getLoc());
    if (mlir::failed(td))
      return mlir::failure();

    result.ownedContext = context;
    result.ownedTargetModule = parsed;
    result.targetDef = *td;
    if (mlir::failed(collectSpaceGeometry(result.targetDef, result.spaces)))
      return mlir::failure();
    return result;
  }

  mlir::Location inlineLoc = moduleOp.getLoc();
  if (!moduleOp.getBodyRegion().front().empty())
    inlineLoc = moduleOp.getBodyRegion().front().front().getLoc();
  auto td = extractSingleTargetDef(moduleOp, "input module", inlineLoc);
  if (mlir::failed(td))
    return mlir::failure();
  result.targetDef = *td;
  if (mlir::failed(collectSpaceGeometry(result.targetDef, result.spaces)))
    return mlir::failure();
  return result;
}

} // namespace lucid::conversion
