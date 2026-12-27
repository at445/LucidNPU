// LowerToPerf: a missing perf.target_def (neither inline nor target-file) is a
// hard error before lowering begins.
// RUN: lucid-opt %s --promote --lower-to-perf --verify-diagnostics

// expected-error @+1 {{no perf.target_def found in input module; provide one in the input module or pass -target-file=<file.mlir>}}
func.func @no_target(%A: memref<16x16xi8>, %B: memref<16x16xi8>,
                     %C: memref<16x16xi32>) {
  linalg.matmul ins(%A, %B : memref<16x16xi8>, memref<16x16xi8>)
      outs(%C : memref<16x16xi32>)
  return
}
