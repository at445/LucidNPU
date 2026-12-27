add_mlir_library(MLIRLucidConversion
  Promote.cpp
  HoistAllocations.cpp
  TargetGeometry.cpp
  CapacityPlan.cpp
  AllocationPlan.cpp
  LowerToPerf.cpp
  ExpandMicroMatmul.cpp
  UnrollScfForPass.cpp

  DEPENDS
  MLIRPerfOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRAffineDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRPass
  MLIRPerfDialect
  MLIRRewrite
  MLIRSCFDialect
  MLIRSCFUtils
  MLIRTransformUtils
)

target_include_directories(MLIRLucidConversion PUBLIC
  ${PROJECT_SOURCE_DIR}/compiler/include
  ${PROJECT_BINARY_DIR}/compiler/include
)
