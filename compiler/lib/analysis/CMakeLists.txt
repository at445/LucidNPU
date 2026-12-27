add_mlir_library(MLIRLucidAnalysis
  BufferInfo.cpp
  LivenessPlan.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
)

target_include_directories(MLIRLucidAnalysis PUBLIC
  ${PROJECT_SOURCE_DIR}/compiler/include
  ${PROJECT_BINARY_DIR}/compiler/include
)
