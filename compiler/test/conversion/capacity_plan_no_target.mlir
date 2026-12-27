// CapacityPlan requires a perf.target_def either inline or via target-file;
// absence must produce an explicit error.
// RUN: lucid-opt %s --promote --capacity-plan --verify-diagnostics

// expected-error @+1 {{no perf.target_def found in input module}}
func.func @f(%A: memref<16x16xi8>, %B: memref<16x16xi8>, %C: memref<16x16xi32>) {
  linalg.matmul ins(%A, %B : memref<16x16xi8>, memref<16x16xi8>)
      outs(%C : memref<16x16xi32>)
  return
}
