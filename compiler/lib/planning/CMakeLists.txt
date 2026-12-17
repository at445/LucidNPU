add_mlir_library(MLIRLucidPlanning
  MacroTiling.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRPass
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransformUtils
)

target_include_directories(MLIRLucidPlanning PUBLIC
  ${PROJECT_SOURCE_DIR}/compiler/include
)
