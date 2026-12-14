# FileCheck-based compiler acceptance tests.

find_program(FILECHECK_EXECUTABLE FileCheck PATHS ${LLVM_TOOLS_BINARY_DIR} NO_DEFAULT_PATH)
if(NOT FILECHECK_EXECUTABLE)
  find_program(FILECHECK_EXECUTABLE FileCheck)
endif()

if(FILECHECK_EXECUTABLE)
  file(GLOB_RECURSE COMPILER_MLIR_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.mlir")

  foreach(test_file IN LISTS COMPILER_MLIR_TESTS)
    file(RELATIVE_PATH test_rel ${CMAKE_CURRENT_SOURCE_DIR} ${test_file})
    string(REPLACE "/" "_" test_id ${test_rel})
    string(REPLACE ".mlir" "" test_id ${test_id})

    add_test(NAME CompilerMLIRSuite.${test_id}
      COMMAND bash -c
        "set -o pipefail; \
         \"$<TARGET_FILE:lucid-opt>\" \"${test_file}\" 2>&1 \
         | \"${FILECHECK_EXECUTABLE}\" \"${test_file}\"")
    set_tests_properties(CompilerMLIRSuite.${test_id} PROPERTIES
      LABELS "compiler;compiler-mlir"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
  endforeach()

  add_custom_target(check-compiler
    COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_BINARY_DIR}
            ${CMAKE_CTEST_COMMAND} --output-on-failure -L compiler
    DEPENDS lucid-opt
    USES_TERMINAL
    COMMENT "Run compiler MLIR acceptance tests")
else()
  message(WARNING "FileCheck not found. Compiler acceptance tests are disabled.")
endif()
