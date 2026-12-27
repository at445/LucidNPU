#include "analysis/BufferInfo.h"
#include "analysis/LivenessPlan.h"
#include "conversion/AllocationPlan.h"
#include "conversion/CapacityPlan.h"
#include "conversion/ExpandMicroMatmul.h"
#include "conversion/LowerToPerf.h"
#include "perf/dialect/PerfDialect.h"
#include "planning/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/AllInterfaces.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

namespace lucid::conversion {
void registerUnrollScfForPass();
}


int main(int argc, char **argv) {
  lucid::conversion::registerUnrollScfForPass();
  lucid::planning::registerPlanningPasses();
  lucid::analysis::registerBufferInfoPass();
  lucid::analysis::registerLivenessPlanPass();
  lucid::conversion::registerCapacityPlanPass();
  lucid::conversion::registerAllocationPlanPass();
  lucid::conversion::registerLowerToPerfPass();
  lucid::conversion::registerExpandMicroMatmulPass();

  mlir::DialectRegistry registry;
  registry.insert<perf::PerfDialect, mlir::arith::ArithDialect,
                  mlir::func::FuncDialect, mlir::linalg::LinalgDialect,
                  mlir::memref::MemRefDialect, mlir::pdl::PDLDialect,
                  mlir::scf::SCFDialect, mlir::tensor::TensorDialect>();
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::
      registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerAllDialectInterfaceImplementations(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "LucidNPU optimizer driver\n", registry));
}