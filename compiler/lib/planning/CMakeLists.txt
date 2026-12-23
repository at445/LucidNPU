set(J_PIPELINE_PDL ${CMAKE_CURRENT_SOURCE_DIR}/JPipelinePatterns.mlir)
file(READ ${J_PIPELINE_PDL} J_PIPELINE_PDL_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, "
       J_PIPELINE_PDL_BYTES "${J_PIPELINE_PDL_HEX}")
configure_file(JPipelinePatterns.inc.in JPipelinePatterns.inc @ONLY)
set_source_files_properties(JPipelineMatch.cpp PROPERTIES
  OBJECT_DEPENDS ${J_PIPELINE_PDL})

add_mlir_library(MLIRLucidPlanning
  JPipeline.cpp
  JPipelineMatch.cpp
  MacroTiling.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRArithTransforms
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMemRefDialect
  MLIRParser
  MLIRPass
  MLIRPDLDialect
  MLIRPDLInterpDialect
  MLIRPDLToPDLInterp
  MLIRRewrite
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTransformUtils
)

target_include_directories(MLIRLucidPlanning PUBLIC
  ${PROJECT_SOURCE_DIR}/compiler/include
)
target_include_directories(MLIRLucidPlanning PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}
)
