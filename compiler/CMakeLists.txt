set(TARGET_NAME lucid-opt)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
add_subdirectory(include/perf/dialect)
add_subdirectory(lib/perf/dialect)

set(${TARGET_NAME}_LIBS
    MLIRPerfDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIROptLib
    MLIRIR
    MLIRParser
    MLIRPass
    MLIRSupport
)

add_llvm_executable(${TARGET_NAME}
    tools/lucid-opt/lucid-opt.cpp
)

llvm_update_compile_flags(${TARGET_NAME})

target_include_directories(${TARGET_NAME} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/include
)
target_link_libraries(${TARGET_NAME} PRIVATE ${${TARGET_NAME}_LIBS})

add_subdirectory(test)
