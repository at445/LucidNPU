add_mlir_library(MLIRLucidConversion
  Promote.cpp
  HoistAllocations.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRRewrite
  MLIRSCFDialect
  MLIRTransformUtils
)

target_include_directories(MLIRLucidConversion PUBLIC
  ${PROJECT_SOURCE_DIR}/compiler/include
)
