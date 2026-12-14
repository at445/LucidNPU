add_mlir_dialect_library(MLIRPerfDialect
  PerfAttrs.cpp
  PerfDialect.cpp
  PerfOps.cpp

  DEPENDS
  MLIRPerfOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
)

target_include_directories(MLIRPerfDialect PUBLIC
  ${PROJECT_BINARY_DIR}/compiler/include
)
