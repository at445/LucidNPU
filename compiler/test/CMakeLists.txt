# FileCheck-based compiler acceptance tests.

find_program(FILECHECK_EXECUTABLE FileCheck PATHS ${LLVM_TOOLS_BINARY_DIR} NO_DEFAULT_PATH)
if(NOT FILECHECK_EXECUTABLE)
  find_program(FILECHECK_EXECUTABLE FileCheck)
endif()

if(FILECHECK_EXECUTABLE)
  file(GLOB_RECURSE COMPILER_MLIR_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.mlir")

  foreach(test_file IN LISTS COMPILER_MLIR_TESTS)
    file(RELATIVE_PATH test_rel_check ${CMAKE_CURRENT_SOURCE_DIR} ${test_file})
    if(test_rel_check MATCHES "^conversion/Inputs/")
      continue()
    endif()
    file(READ "${test_file}" test_contents)
    if(test_contents MATCHES "(^|\n)// UNSUPPORTED:")
      continue()
    endif()
    string(REGEX MATCH "(^|\n)// RUN: ([^\n]+)" run_match "${test_contents}")
    if(NOT run_match)
      message(FATAL_ERROR "${test_file} has no // RUN: line")
    endif()
    set(run_line "${CMAKE_MATCH_2}")
    set(run_command "${run_line}")
    string(REPLACE "%inputs" "${CMAKE_CURRENT_SOURCE_DIR}/conversion/Inputs"
      run_command "${run_command}")
    string(REPLACE "%s" "${test_file}" run_command "${run_command}")
    string(REPLACE "lucid-opt" "$<TARGET_FILE:lucid-opt>"
      run_command "${run_command}")
    string(REPLACE "FileCheck" "${FILECHECK_EXECUTABLE}"
      run_command "${run_command}")

    file(RELATIVE_PATH test_rel ${CMAKE_CURRENT_SOURCE_DIR} ${test_file})
    string(REPLACE "/" "_" test_id ${test_rel})
    string(REPLACE ".mlir" "" test_id ${test_id})

    add_test(NAME CompilerMLIRSuite.${test_id}
      COMMAND bash -c "set -o pipefail; ${run_command}")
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
